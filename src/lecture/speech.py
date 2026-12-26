"""Speech step: local GigaAM transcription of `audio.wav` with word timestamps.

The audio is recognized twice: split by pauses, and in overlapping windows that skip
nothing. The words the first pass missed between its segments are added to it; the whole
second pass is saved as well, because its wording inside the segments may be better.
"""

import os
import ssl
import re
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError
from scipy.io import wavfile

from lecture import storage
from lecture.config import Config, Context
from lecture.errors import LectureError
from lecture.models import Segment, Transcript, Word

SYSTEM_CA_FILE = Path("/etc/ssl/cert.pem")
# Second pass, in seconds. Only the middle of a window is kept: words at its edges are cut.
WINDOW = 20.0
MARGIN = 4.0
EDGE_SHIFT = 0.5  # how far the time of one word may differ between two windows
SEGMENT_PAUSE = 0.8  # a longer pause starts a new segment
SEGMENT_EDGE = 0.2  # a word this close to a segment belongs to it
REPEAT_SECONDS = 1.0  # the same word starting this close to a gap is not a missed one


class SpeechConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model: str = "v4_rnnt"


def speech_config(config: Config) -> SpeechConfig:
    try:
        return SpeechConfig.model_validate((config.model_extra or {}).get("speech", {}))
    except ValidationError as error:
        raise LectureError("Неверная секция [speech] в config.toml.") from error


def warn(message: str) -> None:
    print(f"Предупреждение: {message}", file=sys.stderr)


def mps_available() -> bool:
    import torch

    return torch.backends.mps.is_available()


@contextmanager
def system_certificates() -> Iterator[None]:
    """Use the macOS CA bundle when Python has none (python.org builds)."""
    missing = "SSL_CERT_FILE" not in os.environ and ssl.get_default_verify_paths().cafile is None
    if not (missing and SYSTEM_CA_FILE.is_file()):
        yield
        return
    os.environ["SSL_CERT_FILE"] = str(SYSTEM_CA_FILE)
    try:
        yield
    finally:
        del os.environ["SSL_CERT_FILE"]


def load_model(name: str, device: str) -> Any:
    """Load the ASR and VAD weights, downloading them on the first run."""
    import gigaam
    from gigaam.vad_utils import get_vad_model

    with system_certificates():
        model = gigaam.load_model(name, device=device)
        # `transcribe_longform` takes the VAD from this cache; loading it here keeps
        # download and load time out of the recognition speed.
        get_vad_model(model._device, model_path=None)
    return model


def to_segments(result: Any) -> list[Segment]:
    """Convert a longform result; times are already counted from the file start."""
    # Dual-head models (v4_rnnt) return one result per head, others a single one.
    if isinstance(result, dict):
        result = result["e2e"]
    segments = [
        Segment(
            start=round(float(item.start), 3),
            end=round(float(item.end), 3),
            text=item.text,
            words=[
                Word(w=word.text, start=float(word.start), end=float(word.end))
                for word in item.words or []
            ],
        )
        for item in result.segments
        # Noise picked up by the VAD can decode to nothing.
        if item.text.strip()
    ]
    return sorted(segments, key=lambda segment: segment.start)


def middle(word: Word) -> float:
    return (word.start + word.end) / 2


def group_words(words: list[Word]) -> list[Segment]:
    """Split words into segments at pauses and after the end of a sentence."""
    groups: list[list[Word]] = []
    for word in words:
        last = groups[-1][-1] if groups else None
        if (
            last is None
            or word.start - last.end > SEGMENT_PAUSE
            or last.w.endswith((".", "!", "?"))
        ):
            groups.append([])
        groups[-1].append(word)
    return [
        Segment(start=g[0].start, end=g[-1].end, text=" ".join(w.w for w in g), words=g)
        for g in groups
    ]


def recognize_windows(model: Any, path: Path) -> list[Segment]:
    """Recognize the whole file in overlapping windows, without looking for pauses."""
    rate, samples = wavfile.read(path, mmap=True)
    duration = len(samples) / rate
    words: list[Word] = []
    start = 0.0
    with tempfile.TemporaryDirectory() as folder:
        piece = Path(folder) / "window.wav"
        while True:
            final = start + WINDOW >= duration
            wavfile.write(
                piece, rate, np.array(samples[int(start * rate) : int((start + WINDOW) * rate)])
            )
            result = model.transcribe(str(piece), word_timestamps=True)
            if isinstance(result, dict):
                result = result["e2e"]
            since = start + MARGIN - EDGE_SHIFT if start else 0.0
            until = duration + WINDOW if final else start + WINDOW - MARGIN
            for item in result.words or []:
                word = Word(
                    w=item.text,
                    start=round(start + float(item.start), 3),
                    end=round(start + float(item.end), 3),
                )
                repeated = words and middle(word) < words[-1].end
                if since <= middle(word) < until and not repeated:
                    words.append(word)
            if final:
                return group_words(words)
            start += WINDOW - 2 * MARGIN


def add_missed(segments: list[Segment], windows: list[Segment]) -> tuple[list[Segment], int]:
    """Add the words of the second pass that start outside every segment of the first one.

    Only starts are compared: the end of a word before a pause may be seconds late.
    """

    def key(word: Word) -> str:
        return re.sub(r"\W", "", word.w.lower())

    known = [word for segment in segments for word in segment.words]
    missed = [
        word
        for segment in windows
        for word in segment.words
        if not any(
            s.start - SEGMENT_EDGE <= word.start <= s.end + SEGMENT_EDGE for s in segments
        )
        and not any(
            key(word) == key(other) and abs(word.start - other.start) <= REPEAT_SECONDS
            for other in known
        )
    ]
    # A segment must not run over a segment of the first pass.
    groups: list[list[Word]] = []
    for word in missed:
        last = groups[-1][-1] if groups else None
        if last is None or any(last.end <= s.start + SEGMENT_EDGE <= word.end for s in segments):
            groups.append([])
        groups[-1].append(word)
    added = [segment for group in groups for segment in group_words(group)]
    return sorted([*segments, *added], key=lambda segment: segment.start), len(missed)


def recognize(name: str, path: Path) -> tuple[list[Segment], list[Segment], str, float]:
    """Return both passes, the device used and the recognition time without loading."""
    devices = ["mps", "cpu"] if mps_available() else ["cpu"]
    if devices == ["cpu"]:
        warn("mps недоступен, распознавание идёт на cpu.")
    for device in devices:
        try:
            model = load_model(name, device)
            started = time.perf_counter()
            result = model.transcribe_longform(str(path), word_timestamps=True)
            windows = recognize_windows(model, path)
            return to_segments(result), windows, device, time.perf_counter() - started
        except OSError as error:
            # Download and file errors do not depend on the device.
            raise LectureError(f"Не удалось загрузить модель или звук. {error}") from error
        except Exception as error:
            detail = f"{type(error).__name__}: {error}"
            if device == devices[-1]:
                raise LectureError(f"Не удалось распознать речь. {detail}") from error
            warn(f"ошибка на {device}, повтор на cpu ({detail}).")
    raise AssertionError("unreachable")


def run(ctx: Context) -> None:
    name = speech_config(ctx.config).model
    if not ctx.audio_path.is_file():
        raise LectureError(f"Нет файла {ctx.audio_path}. Сначала выполните шаг audio.")
    rate, samples = wavfile.read(ctx.audio_path, mmap=True)
    duration = len(samples) / rate

    first, windows, device, elapsed = recognize(name, ctx.audio_path)
    segments, missed = add_missed(first, windows)
    storage.write_model(ctx.transcript_windows_path, Transcript(model=name, segments=windows))
    storage.write_model(ctx.transcript_path, Transcript(model=name, segments=segments))

    speed = duration / elapsed if elapsed > 0 else 0.0
    print(
        f"[speech] {duration:.0f} с звука за {elapsed:.1f} с "
        f"({speed:.1f}x реального времени, {device}), сегментов: {len(segments)}, "
        f"слов добавил второй проход: {missed}"
    )
