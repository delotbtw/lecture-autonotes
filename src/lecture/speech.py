"""Speech step: local GigaAM transcription of `audio.wav` with word timestamps."""

import os
import ssl
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError
from scipy.io import wavfile

from lecture import storage
from lecture.config import Config, Context
from lecture.errors import LectureError
from lecture.models import Segment, Transcript, Word

SYSTEM_CA_FILE = Path("/etc/ssl/cert.pem")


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


def recognize(name: str, path: Path) -> tuple[list[Segment], str, float]:
    """Return segments, the device used and the recognition time without loading."""
    devices = ["mps", "cpu"] if mps_available() else ["cpu"]
    if devices == ["cpu"]:
        warn("mps недоступен, распознавание идёт на cpu.")
    for device in devices:
        try:
            model = load_model(name, device)
            started = time.perf_counter()
            result = model.transcribe_longform(str(path), word_timestamps=True)
            return to_segments(result), device, time.perf_counter() - started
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

    segments, device, elapsed = recognize(name, ctx.audio_path)
    storage.write_model(ctx.transcript_path, Transcript(model=name, segments=segments))

    speed = duration / elapsed if elapsed > 0 else 0.0
    print(
        f"[speech] {duration:.0f} с звука за {elapsed:.1f} с "
        f"({speed:.1f}x реального времени, {device}), сегментов: {len(segments)}"
    )
