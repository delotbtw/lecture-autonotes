"""Audio step: ffmpeg helpers, track extraction and external recording sync."""

import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy import ndimage, signal
from scipy.io import wavfile

from lecture import storage
from lecture.config import Context
from lecture.errors import LectureError
from lecture.models import Sync

SAMPLE_RATE = 16_000

# Correlation works on loudness envelopes: they survive different microphones and
# clock drift inside a window, which destroys waveform correlation.
ENVELOPE_RATE = 200
WINDOW_SECONDS = 30.0
MIN_WINDOW_SECONDS = 5.0
MAX_WINDOWS_PER_SIDE = 20
MIN_CORRELATION = 0.4
MIN_PEAK_RATIO = 1.3
MAX_DRIFT = 0.003
RENDER_CHUNK = SAMPLE_RATE * 60


def require_ffmpeg() -> None:
    missing = [tool for tool in ("ffmpeg", "ffprobe") if shutil.which(tool) is None]
    if missing:
        raise LectureError(
            f"Не найдено: {', '.join(missing)}. Установите ffmpeg (brew install ffmpeg)."
        )


def run_tool(command: list[str], failure: str) -> bytes:
    require_ffmpeg()
    result = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, check=False)
    if result.returncode != 0:
        lines = result.stderr.decode(errors="replace").strip().splitlines()
        detail = f" Сообщение ffmpeg: {lines[-1]}" if lines else ""
        raise LectureError(f"{failure}{detail}")
    return result.stdout


def require_file(path: Path) -> None:
    if not path.is_file():
        raise LectureError(f"Файл не найден: {path}")


def probe(path: Path) -> dict:
    require_file(path)
    command = ["ffprobe", "-v", "error", "-print_format", "json"]
    command += ["-show_format", "-show_streams", str(path)]
    return json.loads(run_tool(command, f"Не удалось прочитать файл {path}."))


def has_audio(info: dict) -> bool:
    return any(stream.get("codec_type") == "audio" for stream in info.get("streams", []))


def decode(path: Path, duration: float | None = None) -> np.ndarray:
    """Decode the first audio track as mono 16 kHz, aligned to the file timeline.

    With `duration` the result is padded or cut to exactly that length.
    """
    require_file(path)
    filters = "aresample=async=1:first_pts=0"
    if duration is not None:
        filters += ",apad"
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path), "-map", "0:a:0"]
    command += ["-af", filters, "-ac", "1", "-ar", str(SAMPLE_RATE)]
    if duration is not None:
        command += ["-t", f"{duration:.6f}"]
    command += ["-f", "s16le", "-"]
    raw = run_tool(command, f"Не удалось извлечь звук из файла {path}.")
    samples = np.frombuffer(raw, dtype=np.int16)
    if duration is None:
        return samples
    length = round(duration * SAMPLE_RATE)
    return np.pad(samples[:length], (0, max(0, length - len(samples))))


def envelope(samples: np.ndarray) -> np.ndarray:
    hop = SAMPLE_RATE // ENVELOPE_RATE
    count = len(samples) // hop
    energy = np.empty(count)
    for start in range(0, count, 100_000):
        stop = min(start + 100_000, count)
        block = samples[start * hop : stop * hop].reshape(-1, hop).astype(np.float32)
        energy[start:stop] = np.mean(block * block, axis=1)
    loudness = np.log1p(np.sqrt(energy))
    # Remove slow level changes (gain control, distance to the speaker).
    return loudness - ndimage.uniform_filter1d(loudness, 2 * ENVELOPE_RATE)


def find_window(template: np.ndarray, track: np.ndarray) -> tuple[float, float, float]:
    """Return (position in envelope frames, correlation, ratio to the second peak)."""
    size = len(template)
    if len(track) < size:
        return 0.0, 0.0, 0.0
    centered = template - template.mean()
    norm = np.sqrt(np.sum(centered**2))
    if norm < 1e-6:
        return 0.0, 0.0, 0.0
    product = signal.oaconvolve(track, centered[::-1], mode="valid")
    sums = np.concatenate(([0.0], np.cumsum(track)))
    squares = np.concatenate(([0.0], np.cumsum(track**2)))
    mean_sum = sums[size:] - sums[:-size]
    variance = np.maximum(squares[size:] - squares[:-size] - mean_sum**2 / size, 0.0)
    valid = variance > 1e-6 * size
    scores = np.zeros_like(product)
    scores[valid] = product[valid] / (norm * np.sqrt(variance[valid]))

    best = int(np.argmax(scores))
    peak = float(scores[best])
    outside = scores.copy()
    outside[max(0, best - ENVELOPE_RATE) : best + ENVELOPE_RATE + 1] = -np.inf
    second = max(float(outside.max()), 0.0) if np.isfinite(outside.max()) else 0.0
    ratio = peak / second if second > 0 else np.inf

    position = float(best)
    if 0 < best < len(scores) - 1:
        left, right = scores[best - 1], scores[best + 1]
        curve = left - 2 * peak + right
        if curve < 0:
            position += float(0.5 * (left - right) / curve)
    return position, peak, float(ratio)


@dataclass(frozen=True)
class Alignment:
    """external_time = offset + (1 + drift) * video_time"""

    offset: float
    drift: float
    confidence: float
    accepted: bool


def align(video: np.ndarray, external: np.ndarray) -> Alignment:
    """Match windows from the start and the end of the video against the external track."""
    reference, track = envelope(video), envelope(external)
    duration = len(reference) / ENVELOPE_RATE
    window = min(WINDOW_SECONDS, duration / 3)
    rejected = Alignment(0.0, 0.0, 0.0, False)
    if window < MIN_WINDOW_SECONDS:
        return rejected
    size = int(window * ENVELOPE_RATE)
    count = min(MAX_WINDOWS_PER_SIDE, max(1, int(duration / 2 // window)))
    last = len(reference) - size

    matches: list[tuple[float, float, float]] = []  # video centre, external centre, score
    best_score = 0.0
    for starts in ([i * size for i in range(count)], [last - i * size for i in range(count)]):
        for start in starts:
            position, score, ratio = find_window(reference[start : start + size], track)
            best_score = max(best_score, score)
            if score >= MIN_CORRELATION and ratio >= MIN_PEAK_RATIO:
                centre = window / 2
                matches.append(
                    (start / ENVELOPE_RATE + centre, position / ENVELOPE_RATE + centre, score)
                )
                break
    if len(matches) < 2:
        return Alignment(0.0, 0.0, best_score, False)

    (video_a, external_a, score_a), (video_b, external_b, score_b) = matches
    confidence = min(score_a, score_b)
    if video_b - video_a < window:
        return Alignment(0.0, 0.0, confidence, False)
    drift = (external_b - external_a) / (video_b - video_a) - 1
    if abs(drift) > MAX_DRIFT:
        return Alignment(0.0, 0.0, confidence, False)
    offset = external_a - (1 + drift) * video_a
    return Alignment(float(offset), float(drift), confidence, True)


def render(video: np.ndarray, external: np.ndarray, alignment: Alignment) -> tuple[np.ndarray, float]:
    """Resample the external track onto the video timeline.

    Parts the recorder did not capture keep the video sound. Returns the track and
    the share of it taken from the external recording.
    """
    output = video.copy()
    covered = 0
    step = 1 + alignment.drift
    for start in range(0, len(video), RENDER_CHUNK):
        index = np.arange(start, min(start + RENDER_CHUNK, len(video)))
        positions = alignment.offset * SAMPLE_RATE + step * index
        inside = (positions >= 0) & (positions <= len(external) - 1)
        if not inside.any():
            continue
        wanted = positions[inside]
        low = max(0, int(wanted[0]) - 16)
        high = min(len(external), int(wanted[-1]) + 17)
        values = ndimage.map_coordinates(
            external[low:high].astype(np.float64), [wanted - low], order=3, mode="nearest"
        )
        output[index[inside]] = np.clip(np.rint(values), -32768, 32767).astype(np.int16)
        covered += len(wanted)
    return output, covered / max(1, len(video))


def warn(message: str) -> None:
    print(f"Предупреждение: {message}", file=sys.stderr)


def run(ctx: Context) -> None:
    require_ffmpeg()
    if not has_audio(probe(ctx.video_path)):
        raise LectureError(f"В видео нет звука: {ctx.video_path}")
    track = decode(ctx.video_path, ctx.meta.duration)
    sync = Sync(source="video", offset=0.0, drift=0.0, confidence=1.0)

    if ctx.meta.external_audio is not None:
        path = Path(ctx.meta.external_audio)
        if not has_audio(probe(path)):
            raise LectureError(f"В файле внешней записи нет звука: {path}")
        external = decode(path)
        alignment = align(track, external)
        confidence = round(alignment.confidence, 4)
        if alignment.accepted:
            track, coverage = render(track, external, alignment)
            sync = Sync(
                source="external",
                offset=alignment.offset,
                drift=alignment.drift,
                confidence=confidence,
            )
            if coverage < 0.99:
                warn(
                    f"внешняя запись покрывает {coverage:.0%} видео, "
                    "в остальных местах оставлен звук видео."
                )
        else:
            warn(
                f"не удалось уверенно совместить внешнюю запись {path.name} с видео, "
                "используется звук из видео."
            )
            sync = Sync(source="video", offset=0.0, drift=0.0, confidence=confidence)

    ctx.sync_path.unlink(missing_ok=True)
    with storage.atomic_path(ctx.audio_path) as temp:
        wavfile.write(temp, SAMPLE_RATE, track)
    storage.write_model(ctx.sync_path, sync)
