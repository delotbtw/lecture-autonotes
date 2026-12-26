import subprocess
from pathlib import Path

import numpy as np
import pytest
from scipy import signal
from scipy.io import wavfile

RATE = 16_000
CORNERS = "10,10 150,10 150,90 10,90"


def speech_like(seconds: float, seed: int) -> np.ndarray:
    """Band-limited noise with random syllables and pauses."""
    rng = np.random.default_rng(seed)
    length = round(seconds * RATE)
    noise = rng.standard_normal(length).astype(np.float32)
    sos = signal.butter(4, [150, 3800], "bandpass", fs=RATE, output="sos")
    carrier = signal.sosfilt(sos, noise)
    times, levels, t = [0.0], [0.0], 0.0
    while t < seconds:
        t += rng.uniform(0.06, 0.25)
        times.append(t)
        levels.append(0.02 if rng.random() < 0.25 else rng.uniform(0.2, 1.0))
    envelope = np.interp(np.arange(length) / RATE, times, levels)
    return (carrier * envelope).astype(np.float32)


def write_wav(path: Path, samples: np.ndarray) -> Path:
    peak = float(np.max(np.abs(samples))) or 1.0
    wavfile.write(path, RATE, (samples / peak * 20000).astype(np.int16))
    return path


def make_video(path: Path, seconds: float, audio_file: Path | None) -> Path:
    command = ["ffmpeg", "-v", "error", "-y", "-f", "lavfi"]
    command += ["-i", f"color=c=darkgreen:s=160x100:r=5:d={seconds}"]
    if audio_file is not None:
        command += ["-i", str(audio_file), "-c:a", "aac", "-b:a", "96k"]
    command += ["-c:v", "mpeg4", "-t", str(seconds), str(path)]
    subprocess.run(command, check=True, capture_output=True)
    return path


@pytest.fixture(autouse=True)
def isolated_cwd(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "config.toml").write_text('output_root = "results"\n')
    monkeypatch.chdir(tmp_path)


@pytest.fixture
def video(tmp_path: Path) -> Path:
    track = write_wav(tmp_path / "track.wav", speech_like(8, seed=1))
    return make_video(tmp_path / "lesson.mp4", 8, track)
