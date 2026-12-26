"""Board step: two independent image readings per key frame, then a block with speech."""

import base64
import difflib
import json
import os
import re
import threading
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Literal, TypeVar

import cv2
from dotenv import find_dotenv, load_dotenv
from openai import APIConnectionError, APIError, APIStatusError, OpenAI
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lecture import prompts, storage
from lecture.config import PROJECT_ROOT, Config, Context
from lecture.errors import LectureError
from lecture.models import Block, Blocks, Frame, Frames, Issue, Segment, Transcript

KEY_NAME = "POLZA_API_KEY"
STUB = "stub"
AUTH_ERRORS = {
    401: "неверный ключ API",
    402: "на счёте polza.ai кончились деньги",
    403: "нет доступа к API или модели",
}
PHOTO_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".heic"}
PHOTO_MAX_SIDE = 2048
FIGURE = "Схема: "
SAME_FIGURE = 0.9
NOTHING_NEW = "Новых строк не распознано, схемы и детали на фото"
TABLE_SEPARATOR = re.compile(r"^\s*\|?[\s:|-]*-[\s:|-]*\|[\s:|-]*$")
# Tokens that an unreadable symbol must not stand for: digits, variables and signs.
SIGNIFICANT = r"(?:\d|[A-Za-z]|[-+=<>!^_]|\\(?:le|ge|ne|times|cdot))(?![^ ])"
UNCLEAR = "[ ? ]"
UNCLEAR_CONTEXT = 4  # tokens that must be read for an unclear line to count as old


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_url: str = "https://polza.ai/api/v1"
    model: str = "google/gemini-3.8-flash"
    reasoning_effort: str = "low"
    timeout: float = 180
    retries: int = Field(5, ge=0)
    retry_pause: float = Field(2, ge=0)
    max_requests: int = Field(200, ge=1)
    concurrency: int = Field(4, ge=1, le=4)
    seeds: list[int] = Field(default=[11, 23], min_length=2, max_length=2)
    # Set by the command line flags.
    mock: bool = False
    limit: int | None = Field(None, ge=1)


Where = Literal[
    "левый верх", "верх", "правый верх",
    "слева", "центр", "справа",
    "левый низ", "низ", "правый низ",
]  # fmt: skip


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Line(Answer):
    where: Where
    text: str
    figure: bool = False  # a label inside a drawing


class Reading(Answer):
    lines: list[Line]
    figures: list[str]


class Note(Answer):
    type: Literal["mismatch", "inaudible"]
    where: str
    t: float | None
    t_end: float | None
    board: str | None
    speech: str | None


class Correction(Answer):
    old: str
    new: str


class Draft(Answer):
    title: str
    board_md: str
    speech_md: str
    issues: list[Note]
    new_figures: list[int] = []
    corrections: list[Correction] = []


AnswerT = TypeVar("AnswerT", bound=Answer)


class Stop(LectureError):
    """The whole run cannot go on."""


class BadAnswer(Exception):
    """The model answered twice with something unusable."""


def load_settings(config: Config) -> Settings:
    try:
        return Settings.model_validate((config.model_extra or {}).get("board", {}))
    except ValidationError as error:
        fields = ", ".join(str(e["loc"][0]) for e in error.errors() if e["loc"])
        raise LectureError(f"Неверные настройки в секции [board]: {fields}") from error


def load_key() -> str:
    if path := find_dotenv(usecwd=True):
        load_dotenv(path)
    key = os.environ.get(KEY_NAME, "").strip()
    if not key:
        raise LectureError(
            f"Нет ключа {KEY_NAME}. Впишите его в файл .env или добавьте флаг --mock."
        )
    return key


def make_client(settings: Settings, key: str) -> Any:
    return OpenAI(
        api_key=key, base_url=settings.base_url, timeout=settings.timeout, max_retries=0
    )


def json_schema(model: type[Answer]) -> dict[str, Any]:
    """Pydantic schema with `$ref` inlined, which not every provider resolves.

    Every property is required, as strict mode demands; defaults only soften parsing.
    """
    schema = model.model_json_schema()
    definitions = schema.pop("$defs", {})

    def inline(node: Any) -> Any:
        if isinstance(node, list):
            return [inline(item) for item in node]
        if not isinstance(node, dict):
            return node
        if "$ref" in node:
            return inline(definitions[node["$ref"].rsplit("/", 1)[-1]])
        node = {name: inline(value) for name, value in node.items() if name != "default"}
        if node.get("type") == "object":
            node["required"] = list(node["properties"])
        return node

    return inline(schema)


class Api:
    """Requests to the model with retries, a shared request limit and the cost."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.key = load_key()
        self.client = make_client(settings, self.key)
        self.requests = 0
        self.cost = 0.0
        self.stopped: Stop | None = None
        self.lock = threading.Lock()

    def take(self) -> None:
        with self.lock:
            if self.stopped:
                raise self.stopped
            if self.requests >= self.settings.max_requests:
                raise Stop(
                    f"Достигнут предел запросов за запуск ({self.settings.max_requests}). "
                    "Готовые блоки сохранены, повторный запуск продолжит."
                )
            self.requests += 1

    def stop(self, message: str) -> Stop:
        error = Stop(message.replace(self.key, "***"))
        with self.lock:
            self.stopped = self.stopped or error
        return error

    def send(self, **params: Any) -> str | None:
        for attempt in range(self.settings.retries + 1):
            self.take()
            try:
                response = self.client.chat.completions.create(**params)
            except APIStatusError as error:
                code = error.status_code
                if code in AUTH_ERRORS:
                    raise self.stop(f"API отказал ({code}): {AUTH_ERRORS[code]}.") from None
                if code != 408 and code != 429 and code < 500:
                    detail = str(error.message).replace(self.key, "***")[:300]
                    raise LectureError(f"API отклонил запрос ({code}): {detail}") from None
                failure = f"код {code}"
            except APIConnectionError:
                failure = "нет связи или превышено время ожидания"
            except APIError:
                failure = "ошибка в ответе API"
            else:
                self.charge(response)
                choices = response.choices
                return choices[0].message.content if choices else None
            if attempt < self.settings.retries:
                time.sleep(self.settings.retry_pause * 2**attempt)
        raise self.stop(
            f"API не отвечает ({failure}) после {self.settings.retries} повторов. "
            "Готовые блоки сохранены, повторный запуск продолжит."
        )

    def charge(self, response: Any) -> None:
        cost = getattr(response.usage, "cost_rub", None)
        if isinstance(cost, int | float):
            with self.lock:
                self.cost += cost

    def ask(
        self,
        answer: type[AnswerT],
        system: str,
        content: str | list[dict[str, Any]],
        seed: int,
        texts: Callable[[AnswerT], list[str]],
    ) -> AnswerT:
        for attempt in range(2):
            reply = self.send(
                model=self.settings.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": content},
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": answer.__name__.lower(),
                        "strict": True,
                        "schema": json_schema(answer),
                    },
                },
                seed=seed + 1000 * attempt,
                extra_body={
                    "provider": {"require_parameters": True},
                    "reasoning": {"effort": self.settings.reasoning_effort},
                },
            )
            try:
                parsed = answer.model_validate_json(reply or "")
            except ValidationError:
                problem = "ответ не соответствует формату"
                continue
            problem = next(filter(None, map(latex_problem, texts(parsed))), None)
            if problem is None:
                return parsed
        raise BadAnswer(problem)

    def read(self, image: bytes, seed: int) -> Reading:
        url = f"data:image/jpeg;base64,{base64.b64encode(image).decode('ascii')}"
        content = [
            {"type": "text", "text": "Перепиши доску на фотографии."},
            {"type": "image_url", "image_url": {"url": url}},
        ]
        return self.ask(
            Reading,
            prompts.load("read"),
            content,
            seed,
            lambda reading: [line.text for line in reading.lines],
        )

    def read_twice(self, image: bytes, pool: ThreadPoolExecutor) -> list[Reading]:
        futures = [pool.submit(self.read, image, seed) for seed in self.settings.seeds]
        return [future.result() for future in futures]

    def report(self) -> None:
        print(f"[board] запросов к API: {self.requests}, стоимость: {self.cost:.2f} ₽")


# --- LaTeX ---

MATH = re.compile(
    r"(?<!\\)\$\$(.+?)(?<!\\)\$\$|(?<!\\)\$(.+?)(?<!\\)\$|\\\((.+?)\\\)|\\\[(.+?)\\\]", re.DOTALL
)
SYMBOLS = {
    "−": "-", "–": "-", "—": "-", "×": r"\times ", "·": r"\cdot ", "≤": r"\le ",
    "≥": r"\ge ", "≠": r"\ne ", "∀": r"\forall ", "∃": r"\exists ", "∈": r"\in ",
    "⇒": r"\Rightarrow ", "→": r"\to ", "∑": r"\sum ", "…": r"\dots ", "...": r"\dots ",
}  # fmt: skip
SYNONYMS = {
    "leq": "le", "geq": "ge", "neq": "ne", "rightarrow": "to", "implies": "Rightarrow",
    "Longrightarrow": "Rightarrow", "dfrac": "frac", "tfrac": "frac", "ldots": "dots",
    "cdots": "dots", "dotsc": "dots", "dotsb": "dots", "lvert": "|", "rvert": "|",
    "vert": "|", "mid": "|", "leqslant": "le", "geqslant": "ge",
}  # fmt: skip
SPACING = re.compile(
    r"\\(?:left|right|quad|qquad|displaystyle|limits)(?![A-Za-z])|\\[,;:! ]|~|\$|\\[()\[\]]"
)
WRAPPERS = re.compile(r"\\(?:text|mathrm|mathit|operatorname)\s*\{([^{}]*)\}")
SINGLE = re.compile(r"([\^_])\s*\{\s*(\\[A-Za-z]+|[^{}\\\s])\s*\}")
DECORATION = re.compile(r"\\(?:underline|boxed)\s*\{")
UNDERBRACE = re.compile(r"\\underbrace\s*\{")
SUBSTACK = re.compile(r"\\substack\s*\{")
LEFT_ARRAY = re.compile(r"\\begin\s*\{array\}\s*\{\s*l+\s*\}")
# "Т." at the start of a line: the Cyrillic letter looks the same as the Latin one.
CYRILLIC_THEOREM = re.compile(r"^([\s$]*)Т(?=[\s$]*\.)")
DOTS_LABEL = re.compile(r"^\s*_\s*(?:\{\s*(?:\\[cl]?dots|…|\.\.\.)\s*\}|\\[cl]?dots)")
TOKEN = re.compile(r"\\[A-Za-z]+|\\.|[А-Яа-яЁё]+|\S")
SUPERSCRIPTS = str.maketrans("⁰¹²³⁴⁵⁶⁷⁸⁹ⁿᵏ", "0123456789nk")
SUBSCRIPTS = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")


def strip_decorations(text: str, pattern: re.Pattern[str] = DECORATION) -> str:
    """Remove underlines and boxes, which do not change what is written."""
    while match := pattern.search(text):
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        inner = text[match.end() : end - 1 if not depth else end]
        tail = text[end:]
        if pattern is UNDERBRACE:
            tail = DOTS_LABEL.sub("", tail)
        text = f"{text[: match.start()]} {inner} {tail}"
    return text


def unwrap(text: str) -> str:
    """Drop underline and box wrappers outside formulas: markdown would show them as is."""
    position = 0
    while match := DECORATION.search(text, position):
        if any(m.start() < match.start() < m.end() for m in MATH.finditer(text)):
            position = match.end()
            continue
        depth, end = 1, match.end()
        while end < len(text) and depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        inner = text[match.end() : end - 1 if not depth else end]
        text = text[: match.start()] + inner + text[end:]
        position = match.start()
    return text


def normalize(text: str) -> str:
    """Key that ignores spacing and equivalent ways to write the same LaTeX."""
    text = re.sub(r"[⁰¹²³⁴⁵⁶⁷⁸⁹ⁿᵏ]+", lambda m: "^{%s}" % m[0].translate(SUPERSCRIPTS), text)
    text = re.sub(r"[₀₁₂₃₄₅₆₇₈₉]+", lambda m: "_{%s}" % m[0].translate(SUBSCRIPTS), text)
    for symbol, command in SYMBOLS.items():
        text = text.replace(symbol, command)
    text = strip_decorations(SPACING.sub(" ", text)).replace(r"\#", "#")
    text = re.sub(r"\\([A-Za-z]+)", lambda m: _synonym(m[1]), text)
    text = WRAPPERS.sub(r"\1", text)
    text = SINGLE.sub(r"\1\2", text)
    return " ".join(TOKEN.findall(text))


def _synonym(name: str) -> str:
    name = SYNONYMS.get(name, name)
    return name if name == "|" else f"\\{name}"


def latex_problem(text: str) -> str | None:
    if re.search(r"[\x08\x0c\t\r]", text):
        return "испорченные команды LaTeX"
    bare = text.replace("\\\\", " ")
    if len(re.findall(r"(?<!\\)\$", MATH.sub(" ", bare))):
        return "непарные $"
    if bare.count(r"\(") != bare.count(r"\)") or bare.count(r"\[") != bare.count(r"\]"):
        return "непарные разделители формул"
    depth = 0
    for brace in re.findall(r"(?<!\\)[{}]", bare):
        depth += 1 if brace == "{" else -1
        if depth < 0:
            break
    if depth:
        return "непарные фигурные скобки"
    opened: list[str] = []
    for action, name in re.findall(r"\\(begin|end)\s*\{([^{}]*)\}", bare):
        if action == "begin":
            opened.append(name)
        elif not opened or opened.pop() != name:
            return r"непарные \begin и \end"
    if opened:
        return r"непарные \begin и \end"
    for match in MATH.finditer(bare):
        body = next(group for group in match.groups() if group is not None)
        body = re.sub(r"\\(?:left|right)\s*\.", "", body)
        # Counted together, so that half-open intervals pass.
        if body.count("(") + body.count("[") != body.count(")") + body.count("]"):
            return "непарные скобки в формуле"
    return None


def formulas(text: str) -> list[str]:
    """Delimited formulas, plus whole lines with math written without delimiters."""
    found = [next(g for g in m.groups() if g is not None) for m in MATH.finditer(text)]
    rest = MATH.sub(" ", text)
    found += [line for line in rest.splitlines() if re.search(r"[=<>^_\\≤≥≠∑]", line)]
    return [formula.strip() for formula in found]


def known_parts(texts: list[str]) -> set[str]:
    """Keys of the lines and of the formulas inside them."""
    return {
        normalize(part)
        for text in texts
        for part in (text, *text.splitlines(), *formulas(text))
    }


def unread_formulas(board_md: str, readings: list[Reading]) -> list[str]:
    known = known_parts([line.text for reading in readings for line in reading.lines])
    return [f for f in formulas(board_md) if normalize(_strip_marker(f)) not in known]


def _strip_marker(line: str) -> str:
    return re.sub(r"^\s*(?:[-*]\s+|#+\s+)", "", line)


# --- comparison of readings ---


def rows(reading: Reading) -> list[Line]:
    """Non-empty lines, with every markdown table split into its rows."""
    found = []
    for line in reading.lines:
        parts = line.text.splitlines()
        if not any(TABLE_SEPARATOR.match(part) for part in parts):
            parts = [line.text]
        found += [
            line.model_copy(update={"text": part})
            for part in parts
            if part.strip() and not TABLE_SEPARATOR.match(part)
        ]
    return found


def compare(first: Reading, second: Reading) -> list[tuple[str, list[str]]]:
    """Places where the readings differ or are uncertain, as (where, variants)."""
    left = [(line, normalize(line.text)) for line in rows(first)]
    right = [(line, normalize(line.text)) for line in rows(second)]
    common = Counter(key for _, key in left) & Counter(key for _, key in right)
    found = [(line.where, [line.text]) for line, key in left if "[?]" in line.text and common[key]]

    def rest(lines: list[tuple[Line, str]]) -> list[tuple[Line, str]]:
        matched, remaining = common.copy(), []
        for line, key in lines:
            if matched[key]:
                matched[key] -= 1
            else:
                remaining.append((line, key))
        return remaining

    left, right = rest(left), rest(right)
    # The same text split into lines differently is not a disagreement.
    if " ".join(key for _, key in left) == " ".join(key for _, key in right):
        return found
    for line, key in left:
        scores = [difflib.SequenceMatcher(None, key, other).ratio() for _, other in right]
        if scores and max(scores) > 0.3:
            other, _ = right.pop(scores.index(max(scores)))
            found.append((line.where, [line.text, other.text]))
        else:
            found.append((line.where, [line.text, ""]))
    found += [(line.where, ["", line.text]) for line, _ in right]
    return found


# --- minor marks, drawings and corrections ---


def loose(text: str) -> str:
    """Key that also ignores differences which cannot change the meaning."""
    text = CYRILLIC_THEOREM.sub(r"\1T", text)
    text = LEFT_ARRAY.sub(r"\\begin{matrix}", text)
    text = re.sub(r"\\end\s*\{array\}", r"\\end{matrix}", text)
    text = re.sub(r"(?<!\.)\.\.(?!\.)", r" \\dots ", text)
    text = re.sub(r"\\Sigma(?![A-Za-z])|Σ", r" \\sum ", text)
    # Two ways to stack the limits of a sum.
    text = strip_decorations(text, SUBSTACK)
    text = re.sub(r"\\atop(?![A-Za-z])|\\\\", r" \\newline ", text)
    key = normalize(strip_decorations(text, UNDERBRACE))
    key = re.sub(r", (?=\\dots)|(?<=\\dots) ,", "", key)
    # Hyphens and spaces between words; a minus between variables stays.
    key = re.sub(r"(?<=[А-Яа-яЁё]) - (?=[А-Яа-яЁё])", "", key)
    # A period or a comma after a word; inside formulas they follow no word.
    key = re.sub(r"(?<=[А-Яа-яЁё]{2})(?: [.,])+(?![^ ])", "", key)
    key = re.sub(r"(?<=[А-Яа-яЁё]) (?=[А-Яа-яЁё])", "", key)
    key = re.sub(r"(?<=[А-Яа-яЁё]) -$", "", key)
    return re.sub(r"(?:(?:^| )[.,;])+$", "", key)


def is_label(line: Line) -> bool:
    """A drawing label: nothing but numbers, single letters and ellipses."""
    if not line.figure:
        return False
    text = re.sub(r"\\[,;:! ]|\\q?quad(?![A-Za-z])|\\[()\[\]]|[$~]", " ", line.text)
    text = re.sub(r"\\[vcld]?dots[a-z]?(?![A-Za-z])|[…⋮⋯]|\.{2,}", " ", text)
    words = re.split(r"[\s,{}]+", text)
    return all(re.fullmatch(r"\d+|[A-Za-zА-Яа-яЁё]|\.", word) for word in words if word)


def is_old_but_unclear(variant: str, old: set[str]) -> bool:
    """A line with [?] whose readable part repeats an old line."""
    parts = loose(variant).split(UNCLEAR)
    if len(parts) < 2 or len(" ".join(parts).split()) < UNCLEAR_CONTEXT:
        return False
    pattern = rf"(?!{SIGNIFICANT})\S+".join(re.escape(part) for part in parts)
    return any(re.fullmatch(pattern, line) for line in old)


def resplit(differences: list[tuple[str, list[str]]], readings: list[Reading]) -> set[int]:
    """Differences that only come from one text split into neighbouring lines differently."""
    found: set[int] = set()
    for side in (0, 1):
        texts = [line.text for line in rows(readings[1 - side])]
        for index, (_, variants) in enumerate(differences):
            if len(variants) != 2 or not variants[side]:
                continue
            # The other reading's lines that may be pieces of this one.
            pieces = {
                other[1 - side]: number
                for number, (_, other) in enumerate(differences)
                if len(other) == 2 and other[1 - side] and (number == index or not other[side])
            }
            whole = loose(variants[side])
            for start in range(len(texts)):
                for end in range(start + 2, len(texts) + 1):
                    window = texts[start:end]
                    if not all(text in pieces for text in window):
                        break
                    if variants[1 - side] and variants[1 - side] not in window:
                        continue
                    pattern = r"(?: [.,;])? ?".join(re.escape(loose(text)) for text in window)
                    if re.fullmatch(pattern, whole):
                        found |= {index, *(pieces[text] for text in window)}
    return found


def is_minor(variants: list[str], previous: list[str], readings: list[Reading]) -> bool:
    """Whether an unclear place may be left out of the text and kept in the table only."""
    if len(variants) > 1 and len({loose(v) for v in variants}) == 1:
        return True
    old = {loose(part) for line in previous for part in (line, *line.splitlines())} - {""}
    if any(loose(v) in old or is_old_but_unclear(v, old) for v in variants):
        return True
    labels = {normalize(line.text) for r in readings for line in r.lines if is_label(line)}
    filled = [v for v in variants if v.strip()]
    return bool(filled) and all(normalize(v) in labels for v in filled)


def previous_lines(previous: Block | None) -> list[str]:
    """Everything read on the previous frame; old blocks only have their new text."""
    if previous is None:
        return []
    if previous.board_lines:
        return previous.board_lines
    return [s for s in previous.board_md.splitlines() if s.strip() and s != NOTHING_NEW]


def text_lines(reading: Reading) -> list[str]:
    return [line.text for line in reading.lines if not is_label(line)]


def figure_lines(reading: Reading) -> list[str]:
    found = []
    for figure in reading.figures:
        text = " ".join(unwrap(figure).split())
        if text:
            found.append(FIGURE + (text.replace("$", "") if latex_problem(text) else text))
    # Labels must not disappear without a trace.
    if not found and any(is_label(line) for line in reading.lines):
        found.append(f"{FIGURE}рисунок с подписями, см. фото")
    return found


def new_figures(current: list[str], previous: list[str], numbers: list[int] | None) -> list[str]:
    """Drawings that the previous block did not have; `numbers` is the model's choice.

    If there are more drawings than before and the model named too few of them,
    the ones least like the old drawings are added.
    """
    old = [normalize(line) for line in previous if line.startswith(FIGURE)]
    if not old:
        return current
    likeness = [
        max(difflib.SequenceMatcher(None, normalize(line), other).ratio() for other in old)
        for line in current
    ]
    chosen = {
        i
        for i in range(len(current))
        if (numbers is None or i + 1 in numbers) and likeness[i] < SAME_FIGURE
    }
    missing = len(current) - len(old) - len(chosen)
    if missing > 0:
        rest = sorted(set(range(len(current))) - chosen, key=lambda i: likeness[i])
        chosen.update(rest[:missing])
    return [current[i] for i in sorted(chosen)]


def without_labels(board_md: str, reading: Reading) -> str:
    """Drop labels and drawing lines that the model added on its own."""
    written = {normalize(text) for text in text_lines(reading)}
    labels = {normalize(line.text) for line in reading.lines if is_label(line)} - written - {""}
    kept = []
    for line in board_md.splitlines():
        key = normalize(_strip_marker(line))
        invented = line.lstrip().startswith(FIGURE.strip()) and normalize(line) not in written
        if key not in labels and not invented:
            kept.append(line)
    return "\n".join(kept).strip()


def is_continuation(old: str, new: str) -> bool:
    """Whether `new` is `old` with something written after it."""
    if not new.startswith(f"{old} "):
        return False
    # A longer number is another number.
    return not (old[-1].isdigit() and new[len(old) + 1].isdigit())


def confirmed_by_speech(old: str, previous: Block) -> bool:
    """Whether the previous block already has a mismatch about this formula."""
    return any(
        issue.type == "mismatch" and issue.board and normalize(old) in known_parts([issue.board])
        for issue in previous.issues
    )


def accepted_corrections(
    pairs: list[Correction], previous: list[str], reading: Reading
) -> list[tuple[str, str, str]]:
    """Keep the pairs that the two readings confirm, as (where, old, new)."""
    before = known_parts(previous)
    now = known_parts([line.text for line in reading.lines])
    found: dict[tuple[str, str], tuple[str, str, str]] = {}
    for pair in pairs:
        old, new = normalize(pair.old), normalize(pair.new)
        if not old or not new or old not in before or new not in now or old in now:
            continue
        if is_continuation(old, new):
            continue
        where = next(
            line.where for line in reading.lines if new in known_parts([line.text])
        )
        found[old, new] = (where, pair.old, pair.new)
    return list(found.values())


# --- speech and blocks ---


def split_speech(frames: list[Frame], segments: list[Segment]) -> dict[str, list[Segment]]:
    """Give each segment to the frame written to most recently before it starts."""
    speech: dict[str, list[Segment]] = {frame.id: [] for frame in frames}
    if not frames:
        return speech
    for segment in segments:
        owner, latest = frames[0], float("-inf")
        for frame in frames:
            times = [w for w in (frame.writes or [frame.t]) if w <= segment.start]
            if times and max(times) > latest:
                owner, latest = frame, max(times)
        speech[owner.id].append(segment)
    return speech


def occluded_where(zones: list[str], rows: int, cols: int) -> str:
    names = []
    for zone in zones:
        row, col = (int(n) for n in re.findall(r"\d+", zone))
        vertical = ("верх", "середина", "низ")[min(3 * row // rows, 2)]
        horizontal = ("слева", "по центру", "справа")[min(int(3 * (col + 0.5) / cols), 2)]
        names.append(f"{vertical} {horizontal}")
    return ", ".join(dict.fromkeys(names))


def block_request(
    reading: Reading,
    differences: list[tuple[str, list[str]]],
    previous: Block | None,
    speech: list[Segment],
    glossary: str,
) -> str:
    labels = {line.text for line in reading.lines if is_label(line)}
    parts = {
        "Чтение доски": "\n".join(text_lines(reading)),
        "Схемы на доске": "\n".join(
            f"{number}. {line.removeprefix(FIGURE)}"
            for number, line in enumerate(figure_lines(reading), 1)
        ),
        "Расхождения двух чтений": "\n".join(
            " | ".join(v) for _, v in differences if not {x for x in v if x} <= labels
        ),
        "Предыдущий блок этой доски": (
            "\n".join([previous.title, *previous_lines(previous)]) if previous else ""
        ),
        "Речь": "\n".join(f"[{s.start:.1f}–{s.end:.1f}] {s.text}" for s in speech),
        "Глоссарий": glossary,
    }
    return "\n\n".join(f"## {name}\n{text or '(нет)'}" for name, text in parts.items())


def make_block(
    api: Api,
    ctx: Context,
    frame: Frame,
    speech: list[Segment],
    previous: Block | None,
    glossary: str,
    pool: ThreadPoolExecutor,
) -> tuple[Block, list[Issue]]:
    """Return the block and the corrections it brings to the previous one."""
    grid = (ctx.config.model_extra or {}).get("frames", {})
    issues: list[Issue] = []

    def issue(kind: str, where: str, variants: list[str] | None = None, **extra: Any) -> None:
        fields = {"t": frame.t, "t_end": None, "board": None, "speech": None} | extra
        fields |= {k: unwrap(v) for k, v in fields.items() if isinstance(v, str)}
        variants = [unwrap(v) for v in variants or []]
        issues.append(
            Issue(type=kind, frame=frame.id, where=where, variants=variants, **fields)
        )

    if frame.occluded_zones:
        rows, cols = grid.get("grid_rows", 3), grid.get("grid_cols", 4)
        issue("occluded", occluded_where(frame.occluded_zones, rows, cols))
    photo = f"[Фото доски]({frame.file})"
    raw_speech = " ".join(s.text for s in speech)

    before = previous_lines(previous)
    board_lines: list[str] = []
    corrected: list[Issue] = []

    def block(title: str, board_md: str, speech_md: str) -> tuple[Block, list[Issue]]:
        made = Block(
            frame=frame.id,
            t=frame.t,
            from_=frame.from_,
            title=unwrap(title),
            board_md=unwrap(board_md),
            speech_md=unwrap(speech_md),
            issues=issues,
            board_lines=board_lines,
        )
        return made, corrected

    path = ctx.lecture_dir / frame.file
    if not path.is_file():
        raise LectureError(f"Нет файла кадра: {path}. Сначала выполните шаг frames.")
    try:
        readings = api.read_twice(path.read_bytes(), pool)
    except BadAnswer:
        issue("failed", frame.file)
        return block("Кадр не обработан", photo, raw_speech)
    first = readings[0]
    figures = figure_lines(first)
    board_lines = [line.text for line in first.lines if line.text.strip()] + figures
    differences = compare(*readings)
    pieces = resplit(differences, readings)
    for number, (where, variants) in enumerate(differences):
        minor = number in pieces or is_minor(variants, before, readings)
        issue("unreadable", where, variants, minor=minor)

    try:
        draft = api.ask(
            Draft,
            prompts.load("block"),
            block_request(first, differences, previous, speech, glossary),
            api.settings.seeds[0],
            lambda d: [d.board_md, d.speech_md],
        )
    except BadAnswer:
        issue("failed", frame.file)
        board_md = "\n".join(text_lines(first) + new_figures(figures, before, None))
        return block("Кадр не обработан", f"{board_md}\n\n{photo}".strip(), raw_speech)

    board_md = without_labels(draft.board_md, first)
    for formula in unread_formulas(board_md, readings):
        minor = is_minor([formula], before, readings)
        issue("unreadable", "формула не совпадает с чтением доски", [formula], minor=minor)
    for where, old, new in accepted_corrections(draft.corrections, before, first):
        corrected.append(
            Issue(
                type="corrected", t=frame.t, t_end=None, frame=frame.id, where=where,
                variants=[unwrap(old), unwrap(new)], board=None, speech=None,
                minor=not (previous and confirmed_by_speech(old, previous)),
            )
        )  # fmt: skip
    for note in draft.issues:
        known = speech and note.t is not None and speech[0].start <= note.t <= speech[-1].end
        issue(
            note.type,
            note.where,
            t=note.t if known else frame.t,
            t_end=note.t_end if known else None,
            board=note.board,
            speech=note.speech,
        )
    drawings = new_figures(figures, before, draft.new_figures)
    board_md = "\n".join(filter(None, [board_md, *drawings])) or NOTHING_NEW
    return block(draft.title, board_md, draft.speech_md)


def read_glossary(subject: str) -> str:
    path = PROJECT_ROOT / "glossaries" / f"{subject}.txt"
    return path.read_text(encoding="utf-8").strip() if path.is_file() else ""


def selected_frames(ctx: Context, settings: Settings) -> list[Frame]:
    return storage.read_model(ctx.frames_path, Frames).frames[: settings.limit]


def ready_blocks(ctx: Context, frames: list[Frame]) -> tuple[dict[str, Block], int]:
    """Saved real blocks that still match their frames, and the requests spent on them."""
    if not storage.is_valid(ctx.blocks_path, Blocks):
        return {}, 0
    saved = storage.read_model(ctx.blocks_path, Blocks)
    if saved.model == STUB:
        return {}, 0
    times = {frame.id: (frame.t, frame.from_) for frame in frames}
    ready = {b.frame: b for b in saved.blocks if times.get(b.frame) == (b.t, b.from_)}
    return ready, saved.requests


def is_complete(ctx: Context) -> bool:
    if not storage.is_valid(ctx.blocks_path, Blocks):
        return False
    if not storage.is_valid(ctx.frames_path, Frames):
        return False
    settings = load_settings(ctx.config)
    saved = storage.read_model(ctx.blocks_path, Blocks)
    if saved.model == STUB and not settings.mock:
        return False
    done = {block.frame for block in saved.blocks}
    return all(frame.id in done for frame in selected_frames(ctx, settings))


def write_stub(ctx: Context, frames: list[Frame]) -> None:
    if storage.is_valid(ctx.blocks_path, Blocks):
        saved = storage.read_model(ctx.blocks_path, Blocks)
        if saved.model != STUB and saved.blocks:
            raise LectureError(
                f"--mock затёр бы настоящие блоки. Сначала удалите {ctx.blocks_path}."
            )
    blocks = [
        Block(
            frame=frame.id,
            t=frame.t,
            from_=frame.from_,
            title="Заглушка",
            board_md="",
            speech_md="",
            issues=[],
        )
        for frame in frames
    ]
    storage.write_model(ctx.blocks_path, Blocks(model=STUB, requests=0, blocks=blocks))


def run(ctx: Context) -> None:
    settings = load_settings(ctx.config)
    frames = storage.read_model(ctx.frames_path, Frames).frames
    selected = frames[: settings.limit]
    if settings.mock:
        write_stub(ctx, selected)
        return
    ready, spent = ready_blocks(ctx, frames)
    api = Api(settings)
    transcript = storage.read_model(ctx.transcript_path, Transcript)
    speech = split_speech(frames, transcript.segments)
    glossary = read_glossary(ctx.meta.subject)

    def save() -> None:
        blocks = [ready[frame.id] for frame in frames if frame.id in ready]
        result = Blocks(model=settings.model, requests=spent + api.requests, blocks=blocks)
        storage.write_model(ctx.blocks_path, result)

    previous: dict[str, Block] = {}
    try:
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            for number, frame in enumerate(selected, 1):
                if frame.id not in ready:
                    print(f"[board] кадр {frame.id} ({number} из {len(selected)})")
                    before = previous.get(frame.board)
                    ready[frame.id], corrected = make_block(
                        api, ctx, frame, speech[frame.id], before, glossary, pool
                    )
                    # A recomputed frame replaces whatever it had corrected before.
                    for other in ready.values():
                        other.issues = [
                            i for i in other.issues if (i.type, i.frame) != ("corrected", frame.id)
                        ]
                    if before:
                        before.issues += corrected
                    save()
                previous[frame.board] = ready[frame.id]
        if not selected:
            save()
    finally:
        if ready:
            save()  # keeps the request count of an interrupted run
        api.report()
        marks = sum(len(block.issues) for block in ready.values())
        print(f"[board] готовых блоков: {len(ready)}, помеченных мест: {marks}")


# --- photos without video ---


def load_photo(path: Path) -> bytes | None:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        return None
    scale = PHOTO_MAX_SIDE / max(image.shape[:2])
    if scale < 1:
        image = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    done, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return data.tobytes() if done else None


def photo_markdown(path: Path, subject: str, readings: list[Reading]) -> str:
    text = [f"# {path.name}", "", f"Предмет: {subject}", ""]
    text += [f"{unwrap(line.text)}\n" for line in readings[0].lines]
    for where, variants in compare(*readings):
        options = " / ".join(unwrap(v) or "(нет)" for v in variants)
        text.append(f"[НЕРАЗБОРЧИВО | {where} | варианты: {options}]\n")
    return "\n".join(text)


def read_photos(config: Config, folder: Path, subject: str) -> int:
    """Write a `.md` next to every photo; return the number of photos that failed."""
    settings = load_settings(config)
    folder = folder.expanduser().resolve()
    if not folder.is_dir():
        raise LectureError(f"Папка с фото не найдена: {folder}")
    photos = sorted(
        p
        for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in PHOTO_SUFFIXES and not p.name.startswith(".")
    )
    if not photos:
        raise LectureError(f"В папке нет фото: {folder}")
    stems = Counter(p.stem for p in photos)
    api = None if settings.mock else Api(settings)
    failed = 0
    try:
        with ThreadPoolExecutor(max_workers=settings.concurrency) as pool:
            for path in photos[: settings.limit]:
                name = path.stem if stems[path.stem] == 1 else path.name
                target = path.with_name(f"{name}.md")
                if target.exists():
                    print(f"[read-photos] {target.name} уже есть, пропуск")
                    continue
                image = load_photo(path)
                if image is None:
                    print(f"[read-photos] не удалось открыть фото: {path.name}")
                    failed += 1
                    continue
                try:
                    if api is None:
                        text = f"# {path.name}\n\nЗаглушка\n"
                    else:
                        text = photo_markdown(path, subject, api.read_twice(image, pool))
                except BadAnswer:
                    text = f"# {path.name}\n\n[НЕ ОБРАБОТАНО]\n\n![фото]({path.name})\n"
                    failed += 1
                except Stop:
                    raise
                except LectureError as error:
                    print(f"[read-photos] {path.name}: {error}")
                    failed += 1
                    continue
                storage.write_text(target, text)
                print(f"[read-photos] {target.name}")
    finally:
        if api is not None:
            api.report()
    return failed
