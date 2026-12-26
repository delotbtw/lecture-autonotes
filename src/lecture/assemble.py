"""Assemble step: `lecture.md` with blocks, marks, speech left outside blocks and a mark table."""

import re
from pathlib import Path
from typing import TypeVar

from pydantic import BaseModel

from lecture import board, storage
from lecture.config import Context
from lecture.models import Block, Blocks, Frame, Frames, Issue, Segment, Transcript

SUBJECTS = {"algo": "алгоритмы", "dm": "дискретная математика"}
MARKS = {
    "unreadable": "НЕРАЗБОРЧИВО",
    "inaudible": "НЕ СЛЫШНО",
    "mismatch": "РАСХОЖДЕНИЕ",
    "occluded": "ЗАКРЫТО",
    "failed": "НЕ ОБРАБОТАНО",
}
SPEECH_ISSUES = ("inaudible", "mismatch")
PHOTO_LINK = re.compile(r"^\[Фото доски\]\([^)]*\)$", re.MULTILINE)

HEADING = re.compile(r"^#+[ \t]+(.+?)[ \t]*$", re.MULTILINE)

ModelT = TypeVar("ModelT", bound=BaseModel)


def timecode(seconds: float) -> str:
    minutes, seconds = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def one_line(text: str | None) -> str:
    return " ".join((text or "").split()) or "(нет)"


def time_range(issue: Issue) -> str:
    if issue.type == "inaudible" and issue.t_end is not None:
        return f"{timecode(issue.t)}–{timecode(issue.t_end)}"
    return timecode(issue.t)


def variants(issue: Issue) -> str:
    if issue.type == "mismatch":
        speech = one_line(issue.speech).strip("«»")
        return f"доска: {one_line(issue.board)} | речь: «{speech}»"
    return ", ".join(one_line(v) for v in issue.variants)


def mark(issue: Issue) -> str:
    parts = [MARKS[issue.type], time_range(issue)]
    if issue.type != "inaudible" and issue.frame:
        parts.append(f"кадр {issue.frame}")
    if issue.type in ("unreadable", "occluded"):
        parts.append(one_line(issue.where))
    if issue.type == "unreadable":
        parts.append(f"варианты: {variants(issue)}")
    if issue.type == "mismatch":
        parts.append(variants(issue))
    return f"[{' | '.join(parts)}]"


def paragraphs(text: str) -> str:
    """Keep the line breaks of the source, which markdown would otherwise join."""
    return "\n".join(f"{line.rstrip()}  " if line.strip() else "" for line in text.split("\n"))


def block_lines(
    ctx: Context, number: int, block: Block, frame: Frame | None, speech: list[Segment]
) -> list[str]:
    where = f"кадр {block.frame}" + (f", доска {frame.board}" if frame else "")
    heard = f", речь {timecode(speech[0].start)}–{timecode(speech[-1].end)}" if speech else ""
    lines = [f"## {number}. {one_line(block.title)}", ""]
    lines += [f"Таймкод: {timecode(block.t)} ({where}{heard})", ""]

    board_md = HEADING.sub(r"**\1**", PHOTO_LINK.sub("", block.board_md)).strip()
    if board_md:
        lines += ["### На доске", "", paragraphs(board_md), ""]
    for issue in block.issues:
        if issue.type not in SPEECH_ISSUES:
            lines += [mark(issue), ""]

    if block.speech_md.strip():
        lines += ["### Пояснение", "", block.speech_md.strip(), ""]
    for issue in block.issues:
        if issue.type in SPEECH_ISSUES:
            lines += [mark(issue), ""]

    file = frame.file if frame else f"frames/{block.frame}.jpg"
    if (ctx.lecture_dir / file).is_file():
        lines += [f"![Доска, кадр {block.frame}]({file})", ""]
    else:
        lines += [f"Фото кадра не найдено: {file}", ""]
    return lines


def table_lines(issues: list[Issue]) -> list[str]:
    lines = ["## Все пометки", ""]
    if not issues:
        return lines + ["Пометок нет.", ""]
    lines += ["| № | Время | Тип | Кадр | Варианты | Решение |", "|---|---|---|---|---|---|"]
    for number, issue in enumerate(issues, 1):
        cells = [
            str(number),
            time_range(issue),
            MARKS[issue.type],
            issue.frame or "",
            variants(issue),
            "",
        ]
        lines.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    return lines + [""]


def load(path: Path, schema: type[ModelT], empty: ModelT) -> ModelT:
    return storage.read_model(path, schema) if path.is_file() else empty


def run(ctx: Context) -> None:
    frames = load(ctx.frames_path, Frames, Frames(frames=[])).frames
    transcript = load(ctx.transcript_path, Transcript, Transcript(model="", segments=[]))
    result = load(ctx.blocks_path, Blocks, Blocks(model="", requests=0, blocks=[]))
    blocks = sorted(result.blocks, key=lambda block: (block.t, block.frame))
    known = {frame.id: frame for frame in frames}
    speech = board.split_speech(frames, transcript.segments)

    # Speech of a block without an explanation would vanish from the notes.
    explained = [s for b in blocks if b.speech_md.strip() for s in speech.get(b.frame, [])]
    covered = {id(segment) for segment in explained}
    left = sorted(
        (s for s in transcript.segments if id(s) not in covered), key=lambda s: s.start
    )
    issues = [issue for block in blocks for issue in block.issues]

    frame_count = f"Кадров: {len(frames)}"
    if len(blocks) != len(frames):
        frame_count += f", в конспекте блоков: {len(blocks)}"
    lines = [
        f"# Конспект: {SUBJECTS.get(ctx.meta.subject, ctx.meta.subject)}",
        "",
        f"- Предмет: {SUBJECTS.get(ctx.meta.subject, ctx.meta.subject)}",
        f"- Файл: {ctx.video_path.name}",
        f"- Длительность: {timecode(ctx.meta.duration)}",
        f"- {frame_count}",
        f"- Сомнительных мест: {len(issues)}",
        "",
    ]
    if result.model == board.STUB:
        lines += ["Чтение доски заменено заглушкой (--mock).", ""]
    if not frames:
        lines += ["Кадров доски нет.", ""]
    if not transcript.segments:
        lines += ["Речи нет.", ""]

    for number, block in enumerate(blocks, 1):
        heard = speech.get(block.frame, []) if block.speech_md.strip() else []
        lines += block_lines(ctx, number, block, known.get(block.frame), heard)

    if left:
        lines += ["## Речь вне блоков", ""]
        for segment in left:
            span = f"{timecode(segment.start)}–{timecode(segment.end)}"
            lines += [f"**{span}** {one_line(segment.text)}", ""]

    lines += table_lines(issues)
    storage.write_text(ctx.lecture_path, "\n".join(lines))
