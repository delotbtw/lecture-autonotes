"""Lecture folder preparation and step orchestration."""

import tempfile
import time
from collections.abc import Sequence
from pathlib import Path

from scipy.io import wavfile

from lecture import assemble, audio, board, board_region, chapter, frames, speech, storage
from lecture.config import Config, Context
from lecture.errors import LectureError
from lecture.models import Blocks, Frames, Meta, Region, Sync, Transcript

STEPS = ("region", "audio", "speech", "frames", "board", "assemble", "chapter")
MODULES = {
    "audio": audio,
    "speech": speech,
    "frames": frames,
    "board": board,
    "assemble": assemble,
    "chapter": chapter,
}


def outputs(ctx: Context, step: str) -> list[Path]:
    return {
        "region": [ctx.region_path],
        "audio": [ctx.sync_path, ctx.audio_path],
        "speech": [ctx.transcript_path, ctx.transcript_windows_path],
        "frames": [ctx.frames_path],
        "board": [ctx.blocks_path],
        "assemble": [ctx.lecture_path],
        "chapter": [
            ctx.chapter_answer_path,
            ctx.chapter_tex_path,
            ctx.chapter_pdf_path,
            ctx.chapter_notes_path,
        ],
    }[step]


def is_done(ctx: Context, step: str) -> bool:
    if step == "region":
        return storage.is_valid(ctx.region_path, Region)
    if step == "audio":
        if not storage.is_valid(ctx.sync_path, Sync):
            return False
        try:
            rate, samples = wavfile.read(ctx.audio_path, mmap=True)
        except (OSError, ValueError):
            return False
        return rate == audio.SAMPLE_RATE and samples.ndim == 1
    if step == "speech":
        return storage.is_valid(ctx.transcript_path, Transcript)
    if step == "frames":
        if not storage.is_valid(ctx.frames_path, Frames):
            return False
        saved = storage.read_model(ctx.frames_path, Frames)
        return all((ctx.lecture_dir / frame.file).is_file() for frame in saved.frames)
    if step == "board":
        return board.is_complete(ctx)
    if step == "chapter":
        return chapter.is_complete(ctx)
    return ctx.lecture_path.is_file() and ctx.lecture_path.stat().st_size > 0


def invalidate(ctx: Context, steps: Sequence[str]) -> None:
    """Drop results, so that an interrupted recompute does not leave stale files."""
    for step in steps:
        for path in outputs(ctx, step):
            path.unlink(missing_ok=True)


def run_step(ctx: Context, step: str, corners: Sequence[str] | None = None) -> None:
    print(f"[{step}] выполняется")
    if step == "board":
        invalidate(ctx, ("assemble", "chapter"))
    if step == "region":
        board_region.run(ctx, corners)
    else:
        MODULES[step].run(ctx)


def saved_requests(ctx: Context) -> int:
    """Requests recorded in `blocks.json`; they add up over the runs that filled it."""
    if not storage.is_valid(ctx.blocks_path, Blocks):
        return 0
    return storage.read_model(ctx.blocks_path, Blocks).requests


def report(ctx: Context, durations: dict[str, float | None], before: int) -> None:
    times = ", ".join(
        f"{step} {'пропуск' if seconds is None else f'{seconds:.1f} с'}"
        for step, seconds in durations.items()
    )
    total = saved_requests(ctx)
    print(f"[итог] время шагов: {times}")
    print(f"[итог] запросов к API: за этот запуск {total - before}, всего по лекции {total}")
    print(f"[итог] черновик с пометками: {ctx.lecture_path}")
    if ctx.chapter_pdf_path.is_file():
        print(f"[итог] конспект: {ctx.chapter_pdf_path}")


def read_meta(video: Path, external: Path | None, subject: str) -> Meta:
    info = audio.probe(video)
    streams = [
        s
        for s in info.get("streams", [])
        if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
    ]
    if not streams:
        raise LectureError(f"В файле нет видеодорожки: {video}")
    if not audio.has_audio(info):
        raise LectureError(f"В видео нет звука: {video}")
    if external is not None and not audio.has_audio(audio.probe(external)):
        raise LectureError(f"В файле внешней записи нет звука: {external}")
    stream = streams[0]
    try:
        duration = float(stream.get("duration") or info["format"]["duration"])
        numerator, denominator = stream["avg_frame_rate"].split("/")
        fps = float(numerator) / float(denominator)
        width, height = int(stream["width"]), int(stream["height"])
        rotation = next(
            (int(d["rotation"]) for d in stream.get("side_data_list", []) if "rotation" in d), 0
        )
        # ffmpeg applies the rotation tag, so sizes must match the displayed picture.
        if abs(rotation) % 180 == 90:
            width, height = height, width
        return Meta(
            video=str(video),
            external_audio=None if external is None else str(external),
            subject=subject,
            duration=duration,
            width=width,
            height=height,
            fps=fps,
        )
    except (KeyError, ValueError, ZeroDivisionError) as error:
        raise LectureError(f"Не удалось определить параметры видео: {video}") from error


def prepare_dir(path: Path) -> None:
    try:
        path.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=path):
            pass
    except OSError as error:
        raise LectureError(f"Папка результатов недоступна для записи: {path}") from error


def stale_steps(old: Meta, new: Meta) -> Sequence[str]:
    """Steps whose results no longer match the inputs of a repeated run."""
    shape = ("duration", "width", "height", "fps")
    if any(getattr(old, name) != getattr(new, name) for name in shape):
        return STEPS
    if old.external_audio != new.external_audio:
        return [s for s in STEPS if s not in ("region", "frames")]
    if old.subject != new.subject:
        return ("board", "assemble", "chapter")
    return ()


def run_pipeline(
    config: Config,
    video: Path,
    subject: str,
    external: Path | None = None,
    out: Path | None = None,
    from_step: str | None = None,
    force: bool = False,
    corners: Sequence[str] | None = None,
) -> Path:
    audio.require_ffmpeg()
    video = video.expanduser().resolve()
    audio.require_file(video)
    lecture_dir = (out.expanduser().resolve() if out else config.output_root) / video.stem
    prepare_dir(lecture_dir)

    meta_path = lecture_dir / "meta.json"
    old = storage.read_model(meta_path, Meta) if storage.is_valid(meta_path, Meta) else None
    if external is not None:
        external = external.expanduser().resolve()
    elif old is not None and old.external_audio is not None and not force:
        external = Path(old.external_audio)
    meta = read_meta(video, external, subject)
    ctx = Context(lecture_dir, meta, config)

    stale = set(stale_steps(old, meta)) if old else set()
    if force:
        stale.update(STEPS)
    elif from_step is not None:
        stale.update(STEPS[STEPS.index(from_step) :])
    if corners:
        parsed = [board_region.parse_corners(text) for text in corners]
        region = board_region.build_region(parsed, meta.width, meta.height)
        if is_done(ctx, "region") and storage.read_model(ctx.region_path, Region) != region:
            stale.update(("region", "frames", "board", "assemble", "chapter"))

    invalidate(ctx, [s for s in STEPS if s in stale])
    storage.write_model(ctx.meta_path, meta)
    before = saved_requests(ctx)
    durations: dict[str, float | None] = {}
    for step in STEPS:
        if is_done(ctx, step):
            print(f"[{step}] готово, пропуск")
            durations[step] = None
        else:
            started = time.perf_counter()
            run_step(ctx, step, corners)
            durations[step] = time.perf_counter() - started
    report(ctx, durations, before)
    return lecture_dir


def run_single(
    config: Config, step: str, lecture_dir: Path, corners: Sequence[str] | None = None
) -> None:
    lecture_dir = lecture_dir.expanduser().resolve()
    if not lecture_dir.is_dir():
        raise LectureError(f"Папка лекции не найдена: {lecture_dir}")
    meta = storage.read_model(lecture_dir / "meta.json", Meta)
    prepare_dir(lecture_dir)
    run_step(Context(lecture_dir, meta, config), step, corners)
