"""Chapter step: a textbook chapter in PDF from the whole speech and every board frame."""

import base64
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path
from typing import Any

import httpx2
from openai import APIConnectionError, APIError, APIStatusError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lecture import board, prompts, storage
from lecture.assemble import SUBJECTS, timecode
from lecture.config import PROJECT_ROOT, Config, Context
from lecture.errors import LectureError
from lecture.models import Blocks, Chapter, Frames, Transcript

DOUBTS = "===СОМНЕНИЯ==="
STAMP_SECONDS = 30  # a time mark in the speech at least this often
RETRIES = 2  # only for requests refused before the answer began
RETRY_PAUSE = 5
BUILD_SECONDS = 180


class ChapterConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "anthropic/claude-sonnet-5.6"
    reasoning_effort: str = "medium"
    max_tokens: int = Field(48000, ge=1)
    timeout: float = 900
    style_dir: Path = Path("style")


class Connection(BaseModel):
    base_url: str
    timeout: float


def chapter_config(config: Config) -> ChapterConfig:
    try:
        settings = ChapterConfig.model_validate((config.model_extra or {}).get("chapter", {}))
    except ValidationError as error:
        raise LectureError("Неверная секция [chapter] в config.toml.") from error
    settings.style_dir = PROJECT_ROOT / settings.style_dir.expanduser()
    return settings


def saved_answer(ctx: Context) -> Chapter | None:
    if not storage.is_valid(ctx.chapter_answer_path, Chapter):
        return None
    return storage.read_model(ctx.chapter_answer_path, Chapter)


def is_complete(ctx: Context) -> bool:
    saved = saved_answer(ctx)
    if saved is None or not ctx.chapter_tex_path.is_file():
        return False
    if saved.model == board.STUB:
        return board.load_settings(ctx.config).mock
    return ctx.chapter_pdf_path.is_file()


def read_style(folder: Path, name: str) -> str:
    try:
        return (folder / name).read_text(encoding="utf-8")
    except OSError as error:
        raise LectureError(f"Нет файла стиля {folder / name}.") from error


def speech_text(path: Path) -> str:
    parts: list[str] = []
    last = -float("inf")
    for segment in storage.read_model(path, Transcript).segments:
        if segment.start - last >= STAMP_SECONDS:
            parts.append(f"\n[{timecode(segment.start)}]")
            last = segment.start
        parts.append(segment.text)
    return " ".join(parts).strip()


def build_messages(ctx: Context, settings: ChapterConfig) -> list[dict[str, Any]]:
    folder = settings.style_dir
    task = prompts.load("chapter").replace(
        "{subject}", SUBJECTS.get(ctx.meta.subject, ctx.meta.subject)
    )
    system = [
        task,
        "# Правила стиля учебника\n" + read_style(folder, "style.md"),
        "# Преамбула\n" + read_style(folder, "preamble.tex"),
        "# Образец: кусок учебника. Бери отсюда тон и подробность, а не содержание\n"
        + read_style(folder, "example.tex"),
    ]
    if glossary := board.read_glossary(ctx.meta.subject):
        system.append("# Термины предмета\n" + glossary)

    speech = "# Расшифровка 1, по паузам\n" + speech_text(ctx.transcript_path)
    if ctx.transcript_windows_path.is_file():
        speech += "\n\n# Расшифровка 2, окнами внахлёст\n" + speech_text(
            ctx.transcript_windows_path
        )
    content: list[dict[str, Any]] = [{"type": "text", "text": speech + "\n\n# Доска"}]
    files = {f.id: f.file for f in storage.read_model(ctx.frames_path, Frames).frames}
    blocks = storage.read_model(ctx.blocks_path, Blocks).blocks
    for block in sorted(blocks, key=lambda item: item.t):
        lines = "\n".join(block.board_lines) or block.board_md
        text = f"Кадр {block.frame}, доска в момент {timecode(block.t)}. Машинное чтение:\n{lines}"
        image = (ctx.lecture_dir / files[block.frame]).read_bytes()
        url = "data:image/jpeg;base64," + base64.b64encode(image).decode("ascii")
        content += [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": url}},
        ]
    content.append({"type": "text", "text": "Напиши главу."})
    return [
        {"role": "system", "content": "\n\n".join(system)},
        {"role": "user", "content": content},
    ]


def request(client: Any, key: str, **params: Any) -> Any:
    """Open the answer stream; a request that was refused is not paid for, so it is repeated."""
    for attempt in range(RETRIES + 1):
        try:
            return client.chat.completions.create(**params)
        except APIStatusError as error:
            code = error.status_code
            if code in board.AUTH_ERRORS:
                raise LectureError(f"API отказал ({code}): {board.AUTH_ERRORS[code]}.") from None
            if code != 429 and code < 500:
                detail = str(error.message).replace(key, "***")[:300]
                raise LectureError(f"API отклонил запрос ({code}): {detail}") from None
            failure = f"код {code}"
        except APIConnectionError:
            # The request may have reached the model, so repeating it could cost twice.
            raise LectureError(
                "Нет связи с API или превышено время ожидания. Глава не написана."
            ) from None
        if attempt < RETRIES:
            time.sleep(RETRY_PAUSE * 2**attempt)
    raise LectureError(f"API не отвечает ({failure}). Глава не написана.")


def write_answer(ctx: Context, settings: ChapterConfig) -> Chapter:
    """Ask the model for the chapter and save the paid answer before anything else."""
    messages = build_messages(ctx, settings)
    key = board.load_key()
    connection = Connection(
        base_url=board.load_settings(ctx.config).base_url, timeout=settings.timeout
    )
    client = board.make_client(connection, key)
    print(f"[chapter] {settings.model} пишет главу, это несколько минут")
    stream = request(
        client,
        key,
        model=settings.model,
        max_tokens=settings.max_tokens,
        reasoning_effort=settings.reasoning_effort,
        stream=True,
        stream_options={"include_usage": True},
        messages=messages,
    )
    pieces: list[str] = []
    finish: str | None = None
    cost: float | None = None
    try:
        for chunk in stream:
            value = getattr(chunk.usage, "cost_rub", None)
            if isinstance(value, int | float):
                cost = float(value)
            for choice in chunk.choices:
                pieces.append(choice.delta.content or "")
                finish = choice.finish_reason or finish
    except (APIError, httpx2.HTTPError, OSError):
        finish = "interrupted"
    finally:
        answer = Chapter(model=settings.model, finish=finish, cost=cost, text="".join(pieces))
        storage.write_model(ctx.chapter_answer_path, answer)
        print(f"[chapter] стоимость: {'неизвестна' if cost is None else f'{cost:.2f} ₽'}")
    return answer


def split_answer(text: str) -> tuple[str, str]:
    body, _, doubts = text.partition(DOUBTS)
    # Anything before the chapter itself is talk or a code fence.
    body = body[body.find("\\chapter") :] if "\\chapter" in body else ""
    return body.strip().removesuffix("```").strip(), doubts.strip().removesuffix("```").strip()


def document(body: str, preamble: str, subject: str) -> str:
    name = SUBJECTS.get(subject, subject)
    return (
        "\\documentclass[11pt,a4paper,oneside,openany]{book}\n"
        f"{preamble.strip()}\n"
        f"\\fancyhead[L]{{\\small\\color{{black!55}}{name[:1].upper()}{name[1:]}}}\n"
        f"\\begin{{document}}\n{body}\n\\end{{document}}\n"
    )


def build_pdf(source: Path, target: Path) -> list[str]:
    """Compile the chapter; return LaTeX complaints that did not prevent the PDF."""
    with tempfile.TemporaryDirectory() as name:
        folder = Path(name)
        shutil.copy(source, folder / "chapter.tex")
        # The text comes from a model: it gets neither a shell nor files outside the folder.
        environment = {**os.environ, "openin_any": "p", "openout_any": "p", "max_print_line": "500"}
        command = ["latexmk", "-norc", "-pdf", "-f", "-interaction=nonstopmode"]
        command += ["-latexoption=-no-shell-escape", "chapter.tex"]
        try:
            subprocess.run(
                command, cwd=folder, env=environment, capture_output=True, timeout=BUILD_SECONDS
            )
        except subprocess.TimeoutExpired:
            raise LectureError(f"LaTeX не закончил сборку, проверьте {source}.") from None
        log = folder / "chapter.log"
        text = log.read_text(encoding="utf-8", errors="replace") if log.is_file() else ""
        problems = re.findall(r"^! (.+)$", text, re.MULTILINE)
        problems += re.findall(r"^LaTeX Warning: ((?:Reference|Citation) .+ undefined)", text, re.M)
        problems = list(dict.fromkeys(problems))
        result = folder / "chapter.pdf"
        if not result.is_file():
            detail = "; ".join(problems[:3]) or "нет подробностей"
            raise LectureError(f"PDF не собрался: {detail}. Исправьте {source}.")
        with storage.atomic_path(target) as temp:
            shutil.copyfile(result, temp)
    return problems


def write_stub(ctx: Context) -> None:
    saved = saved_answer(ctx)
    if saved is not None and saved.model != board.STUB:
        raise LectureError(
            f"--mock затёр бы настоящую главу. Сначала удалите {ctx.chapter_answer_path}."
        )
    stub = Chapter(model=board.STUB, finish="stop", cost=0, text="")
    storage.write_model(ctx.chapter_answer_path, stub)
    storage.write_text(ctx.chapter_tex_path, "% Заглушка (--mock)\n")


def run(ctx: Context) -> None:
    settings = chapter_config(ctx.config)
    if board.load_settings(ctx.config).mock:
        write_stub(ctx)
        return
    frames = storage.read_model(ctx.frames_path, Frames).frames
    result = storage.read_model(ctx.blocks_path, Blocks)
    if result.model == board.STUB or {f.id for f in frames} - {b.frame for b in result.blocks}:
        print("[chapter] прочитаны не все кадры доски, глава не пишется")
        return
    # Everything that can fail for free is checked before the paid request.
    if shutil.which("latexmk") is None:
        raise LectureError("Не найден latexmk. Установите MacTeX, он нужен для сборки PDF.")
    preamble = read_style(settings.style_dir, "preamble.tex")

    answer = saved_answer(ctx)
    if answer is None or answer.finish != "stop":
        answer = write_answer(ctx, settings)
    else:
        print("[chapter] текст уже написан, собирается только PDF")
    body, doubts = split_answer(answer.text)
    if answer.finish != "stop" or not body:
        reason = "не хватило max_tokens" if answer.finish == "length" else "ответ неполный"
        raise LectureError(
            f"Глава не дописана ({reason}). Что пришло, лежит в {ctx.chapter_answer_path}. "
            "Флаг --from chapter напишет главу заново, это платно."
        )
    storage.write_text(ctx.chapter_tex_path, document(body, preamble, ctx.meta.subject))
    problems = build_pdf(ctx.chapter_tex_path, ctx.chapter_pdf_path)
    notes = ["# Что проверить в главе", "", doubts or "Модель не назвала сомнительных мест."]
    if problems:
        notes += ["", "## Ошибки LaTeX", "", *(f"- {problem}" for problem in problems)]
        print(f"[chapter] PDF собран с ошибками LaTeX: {len(problems)}, см. chapter_notes.md")
    storage.write_text(ctx.chapter_notes_path, "\n".join(notes) + "\n")
    print(f"[chapter] глава: {ctx.chapter_pdf_path}")
