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
from lecture.models import Meta, Segment, Transcript, Word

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
    def __init__(self, result: object, windows: list[list[SimpleNamespace]] = ()) -> None:
        self.result = result
        self.windows = iter(windows)

    def transcribe(self, path: str, word_timestamps: bool = False) -> object:
        assert word_timestamps
        assert wavfile.read(path)[1].size <= speech.WINDOW * RATE
        words = next(self.windows, [])
        return {"e2e": SimpleNamespace(words=words), "raw": SimpleNamespace(words=[])}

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


def heard(text: str, start: float, end: float) -> SimpleNamespace:
    return SimpleNamespace(text=text, start=start, end=end)


def test_windows_keep_every_word_once(tmp_path):
    ctx = make_context(tmp_path, np.zeros(30 * RATE))
    # Windows start at 0 and 12 s and hand over at 16 s.
    first = [
        heard("раз", 1.0, 1.4),
        heard("два", 15.7, 16.2),  # middle before 16 s: kept, its copy is dropped
        heard("три", 16.2, 16.6),  # left to the next window
        heard("обр", 19.8, 20.0),
    ]
    second = [
        heard("аз", 0.0, 0.2),
        heard("два", 3.8, 4.3),
        heard("три", 4.2, 4.6),
        heard("конец", 17.6, 18.0),
    ]

    segments = speech.recognize_windows(FakeModel(None, [first, second]), ctx.audio_path)

    words = [(w.w, w.start) for s in segments for w in s.words]
    assert words == [("раз", 1.0), ("два", 15.7), ("три", 16.2), ("конец", 29.6)]


def test_word_on_the_border_seen_differently_is_not_lost(tmp_path):
    ctx = make_context(tmp_path, np.zeros(30 * RATE))
    first, second = [heard("слово", 15.9, 16.3)], [heard("слово", 3.7, 4.1)]

    segments = speech.recognize_windows(FakeModel(None, [first, second]), ctx.audio_path)

    assert [s.text for s in segments] == ["слово"]


def test_missed_words_fill_only_the_gaps():
    def segment(*words: tuple[str, float, float]) -> Segment:
        items = [Word(w=w, start=a, end=b) for w, a, b in words]
        text = " ".join(w for w, *_ in words)
        return Segment(start=items[0].start, end=items[-1].end, text=text, words=items)

    first = [segment(("Тание.", 5.0, 6.0)), segment(("Дальше", 10.0, 11.0))]
    windows = [
        segment(
            ("про", 3.0, 3.4),
            ("сочетание", 5.0, 6.0),
            ("из", 7.0, 7.2),
            ("эн", 7.3, 7.6),
            ("дальше,", 9.3, 9.7),
            ("вот", 12.0, 12.3),
        )
    ]

    merged, missed = speech.add_missed(first, windows)

    assert [s.text for s in merged] == ["про", "Тание.", "из эн", "Дальше", "вот"]
    assert missed == 4
    assert [s.text for s in first] == ["Тание.", "Дальше"]


def test_word_stretched_into_a_pause_is_not_missed():
    known = Word(w="порядка.", start=5.0, end=5.5)
    late = Word(w="порядка.", start=5.1, end=9.0)
    first = [Segment(start=4.0, end=5.5, text="порядка.", words=[known])]
    windows = [Segment(start=5.1, end=9.0, text="порядка.", words=[late])]

    assert speech.add_missed(first, windows) == (first, 0)


def test_both_passes_are_saved(tmp_path, monkeypatch):
    result = SimpleNamespace(segments=[item("Первый", 1.0, 2.0)])
    model = FakeModel(result, [[heard("Первые", 1.0, 2.0), heard("ещё", 5.0, 5.5)]])
    monkeypatch.setattr(speech, "load_model", lambda name, device: model)
    ctx = make_context(tmp_path, np.zeros(10 * RATE))

    speech.run(ctx)

    merged = storage.read_model(ctx.transcript_path, Transcript)
    windows = storage.read_model(ctx.transcript_windows_path, Transcript)
    assert [s.text for s in merged.segments] == ["Первый", "ещё"]
    assert [s.text for s in windows.segments] == ["Первые", "ещё"]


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

    segments, _, device, elapsed = speech.recognize("v4_rnnt", ctx.audio_path)

    print(f"600 s of audio: {elapsed:.1f} s on {device}, {len(segments)} segments")
    assert segments[-1].end > 590
    assert elapsed <= 100
