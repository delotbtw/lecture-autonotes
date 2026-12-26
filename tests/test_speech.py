import re
import subprocess
import warnings
from difflib import SequenceMatcher
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.io import wavfile

from lecture import speech, storage
from lecture.config import Config, Context
from lecture.errors import LectureError
from lecture.models import Meta, Transcript

RATE = 16_000
PHRASE = (
    "Сегодня на лекции мы обсудим сочетания и перестановки. "
    "Количество способов выбрать несколько предметов зависит от порядка."
)

# The marker is not registered in pyproject.toml; silence only that warning.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", pytest.PytestUnknownMarkWarning)
    slow = pytest.mark.slow


def make_context(folder: Path, samples: np.ndarray, **speech_section: str) -> Context:
    wavfile.write(folder / "audio.wav", RATE, samples.astype(np.int16))
    meta = Meta(
        video="lesson.mp4",
        external_audio=None,
        subject="dm",
        duration=len(samples) / RATE,
        width=160,
        height=100,
        fps=5,
    )
    section = {"speech": speech_section} if speech_section else {}
    return Context(folder, meta, Config(**section))


def transcribe(folder: Path, samples: np.ndarray) -> Transcript:
    ctx = make_context(folder, samples)
    speech.run(ctx)
    return storage.read_model(ctx.transcript_path, Transcript)


def item(text: str, start: float, end: float) -> SimpleNamespace:
    word = SimpleNamespace(text=text, start=start, end=end)
    return SimpleNamespace(text=text, start=start, end=end, words=[word] if text else [])


class FakeModel:
    def __init__(self, result: object) -> None:
        self.result = result

    def transcribe_longform(self, path: str, word_timestamps: bool = False) -> object:
        assert word_timestamps
        return self.result


def fake_loader(monkeypatch: pytest.MonkeyPatch, result: object, failing: set[str] = frozenset()):
    calls: list[tuple[str, str]] = []

    def load(name: str, device: str) -> FakeModel:
        calls.append((name, device))
        if device in failing:
            raise RuntimeError("device failure")
        return FakeModel(result)

    monkeypatch.setattr(speech, "load_model", load)
    monkeypatch.setattr(speech, "mps_available", lambda: True)
    return calls


def test_takes_e2e_head_sorted_without_empty_segments(tmp_path, monkeypatch):
    e2e = SimpleNamespace(
        segments=[item("Второй.", 70.0, 71.0), item("", 30.0, 31.0), item("Первый,", 1.0, 2.0)]
    )
    raw = SimpleNamespace(segments=[item("raw", 0.0, 1.0)])
    calls = fake_loader(monkeypatch, {"e2e": e2e, "raw": raw})

    transcript = transcribe(tmp_path, np.zeros(RATE))

    assert calls == [("v4_rnnt", "mps")]
    assert transcript.model == "v4_rnnt"
    assert [s.text for s in transcript.segments] == ["Первый,", "Второй."]
    assert transcript.segments[1].words[0].start == 70.0


def test_single_result_model_from_config(tmp_path, monkeypatch):
    calls = fake_loader(monkeypatch, SimpleNamespace(segments=[item("Да.", 0.0, 0.5)]))
    ctx = make_context(tmp_path, np.zeros(RATE), model="v3_e2e_rnnt")

    speech.run(ctx)

    assert calls == [("v3_e2e_rnnt", "mps")]
    assert storage.read_model(ctx.transcript_path, Transcript).segments[0].text == "Да."


def test_falls_back_to_cpu_with_warning(tmp_path, monkeypatch, capsys):
    calls = fake_loader(monkeypatch, SimpleNamespace(segments=[]), failing={"mps"})

    assert transcribe(tmp_path, np.zeros(RATE)).segments == []

    assert [device for _, device in calls] == ["mps", "cpu"]
    captured = capsys.readouterr()
    assert "повтор на cpu" in captured.err
    assert "cpu), сегментов: 0" in captured.out


def test_failure_on_both_devices_leaves_no_transcript(tmp_path, monkeypatch):
    fake_loader(monkeypatch, None, failing={"mps", "cpu"})
    ctx = make_context(tmp_path, np.zeros(RATE))

    with pytest.raises(LectureError):
        speech.run(ctx)

    assert not ctx.transcript_path.exists()


def test_rejects_unknown_config_key(tmp_path):
    with pytest.raises(LectureError):
        speech.run(make_context(tmp_path, np.zeros(RATE), modle="v4_rnnt"))


def say(folder: Path, text: str) -> np.ndarray:
    voices = subprocess.run(["say", "-v", "?"], capture_output=True, text=True, check=True).stdout
    if not re.search(r"^Milena\b.*\bru_RU\b", voices, re.MULTILINE):
        pytest.skip("no Russian `say` voice installed")
    path = folder / "say.wav"
    command = ["say", "-v", "Milena", "-o", str(path), "--data-format=LEI16@16000", text]
    subprocess.run(command, check=True)
    return wavfile.read(path)[1]


def silence(seconds: float) -> np.ndarray:
    return np.zeros(round(seconds * RATE), dtype=np.int16)


def words_of(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower().replace("ё", "е"))


def check_order(transcript: Transcript) -> None:
    previous = 0.0
    for segment in transcript.segments:
        assert previous <= segment.start < segment.end
        previous = segment.start
        for word in segment.words:
            assert segment.start - 0.3 <= word.start <= word.end <= segment.end + 0.3


@slow
def test_recognizes_russian_phrase(tmp_path):
    transcript = transcribe(tmp_path, say(tmp_path, PHRASE))

    check_order(transcript)
    expected = words_of(PHRASE)
    heard = words_of(" ".join(s.text for s in transcript.segments))
    matched = SequenceMatcher(a=expected, b=heard, autojunk=False).get_matching_blocks()
    assert sum(block.size for block in matched) >= 0.8 * len(expected), heard


@slow
def test_time_after_long_silence(tmp_path):
    phrase = say(tmp_path, PHRASE)
    # `say` adds its own silence around the phrase.
    loud = np.flatnonzero(np.abs(phrase.astype(np.int32)) > 500)
    phrase = phrase[loud[0] : loud[-1] + 1]
    onset, length = 65.0, len(phrase) / RATE

    transcript = transcribe(tmp_path, np.concatenate([silence(onset), phrase, silence(3)]))

    check_order(transcript)
    words = [word for segment in transcript.segments for word in segment.words]
    assert abs(transcript.segments[0].start - onset) <= 1
    assert abs(words[0].start - onset) <= 1
    assert abs(words[-1].end - (onset + length)) <= 1


@slow
def test_silence_gives_no_segments(tmp_path):
    assert transcribe(tmp_path, silence(40)).segments == []


@slow
def test_ten_minutes_within_limit(tmp_path):
    phrase = np.concatenate([say(tmp_path, PHRASE), silence(0.5)])
    track = np.tile(phrase, 600 * RATE // len(phrase) + 1)[: 600 * RATE]
    ctx = make_context(tmp_path, track)

    segments, device, elapsed = speech.recognize("v4_rnnt", ctx.audio_path)

    print(f"600 s of audio: {elapsed:.1f} s on {device}, {len(segments)} segments")
    assert segments[-1].end > 590
    assert elapsed <= 100
