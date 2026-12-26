from pathlib import Path

import numpy as np
import pytest
from scipy import ndimage, signal
from scipy.io import wavfile

from conftest import CORNERS, RATE, make_video, speech_like, write_wav
from lecture import cli, speech
from lecture.models import Segment, Sync

DURATION = 600.0
OFFSET = 7.3
DRIFT = 0.5 / 600


@pytest.fixture(autouse=True)
def fake_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the speech model out of the tests."""
    segment = Segment(start=1.0, end=2.0, text="Проверка.", words=[])
    monkeypatch.setattr(speech, "recognize", lambda name, path: ([segment], [segment], "fake", 0.0))


@pytest.fixture(scope="module")
def lesson(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray]:
    folder = tmp_path_factory.mktemp("sync")
    clean = speech_like(DURATION, seed=10)
    track = write_wav(folder / "track.wav", clean)
    return make_video(folder / "long.mp4", DURATION, track), clean


def recording(clean: np.ndarray, offset: float, drift: float) -> np.ndarray:
    """External recorder: recorded_time = offset + (1 + drift) * video_time, plus own noise."""
    rng = np.random.default_rng(99)
    length = round((offset + (1 + drift) * DURATION + 5) * RATE)
    video_time = (np.arange(length) / RATE - offset) / (1 + drift)
    signal_part = ndimage.map_coordinates(clean, [video_time * RATE], order=3, mode="constant")
    level = np.std(clean)
    return 0.5 * signal_part + 0.1 * level * rng.standard_normal(length)


def process(tmp_path: Path, video: Path, external: np.ndarray) -> tuple[Sync, np.ndarray]:
    path = write_wav(tmp_path / "recorder.wav", external)
    code = cli.main(
        ["run", str(video), "--subject", "dm", "--corners", CORNERS, "--audio", str(path), "--mock"]
    )
    assert code == 0
    folder = tmp_path / "results" / video.stem
    sync = Sync.model_validate_json((folder / "sync.json").read_bytes())
    rate, samples = wavfile.read(folder / "audio.wav")
    assert rate == RATE and samples.ndim == 1
    assert abs(len(samples) / rate - DURATION) <= 0.1
    return sync, samples.astype(np.float32)


def waveform_lag(output: np.ndarray, clean: np.ndarray, start: float) -> float:
    """Residual shift of the output against the true signal around `start`, seconds."""
    first, size, margin = round(start * RATE), 2 * RATE, RATE
    reference = clean[first : first + size]
    piece = output[first - margin : first + size + margin]
    scores = signal.correlate(piece, reference, mode="valid")
    return (int(np.argmax(scores)) - margin) / RATE


@pytest.mark.parametrize("offset", [OFFSET, -12.4])
def test_external_track_is_aligned(
    tmp_path: Path, lesson: tuple[Path, np.ndarray], offset: float
) -> None:
    video, clean = lesson
    sync, output = process(tmp_path, video, recording(clean, offset, DRIFT))

    assert sync.source == "external"
    for t in (0.0, DURATION):
        error = (sync.offset + (1 + sync.drift) * t) - (offset + (1 + DRIFT) * t)
        assert abs(error) <= 0.1, f"t={t}: {error:.3f}"
    for start in (20.0, DURATION - 10):
        assert abs(waveform_lag(output, clean, start)) <= 0.1


def test_unrelated_track_is_rejected(
    tmp_path: Path, lesson: tuple[Path, np.ndarray], capsys: pytest.CaptureFixture[str]
) -> None:
    video, clean = lesson
    sync, output = process(tmp_path, video, speech_like(DURATION + 30, seed=2024))

    assert sync.source == "video"
    assert (sync.offset, sync.drift) == (0.0, 0.0)
    assert "Предупреждение" in capsys.readouterr().err
    assert abs(waveform_lag(output, clean, 20.0)) <= 0.1
