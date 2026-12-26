from pathlib import Path

import pytest
from scipy.io import wavfile

from conftest import CORNERS, make_video
from lecture import board, cli, speech
from lecture.models import Blocks, Frames, Meta, Region, Segment, Sync, Transcript

SCHEMAS = {
    "meta.json": Meta,
    "region.json": Region,
    "sync.json": Sync,
    "transcript.json": Transcript,
    "frames.json": Frames,
    "blocks.json": Blocks,
}
STUB_FILES = ["transcript.json", "frames.json", "blocks.json", "lecture.md", "chapter.tex"]


@pytest.fixture(autouse=True)
def fake_speech(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the speech model out of the tests."""
    segment = Segment(start=1.0, end=2.0, text="Проверка.", words=[])
    monkeypatch.setattr(speech, "recognize", lambda name, path: ([segment], [segment], "fake", 0.0))


def run(video: Path, *extra: str) -> int:
    return cli.main(["run", str(video), "--subject", "algo", "--corners", CORNERS, "--mock", *extra])


def stamps(folder: Path) -> dict[str, int]:
    return {p.name: p.stat().st_mtime_ns for p in folder.iterdir() if p.is_file()}


def test_full_run_creates_contract_files(tmp_path: Path, video: Path) -> None:
    assert run(video) == 0

    folder = tmp_path / "results" / "lesson"
    for name, schema in SCHEMAS.items():
        schema.model_validate_json((folder / name).read_bytes())
    assert (folder / "lecture.md").read_text()
    frames = Frames.model_validate_json((folder / "frames.json").read_bytes())
    assert all((folder / frame.file).is_file() for frame in frames.frames)
    assert '"from"' in (folder / "frames.json").read_text()
    assert not list(folder.glob(".*"))


def test_audio_is_mono_16k_with_video_duration(tmp_path: Path, video: Path) -> None:
    assert run(video, "--out", str(tmp_path / "other")) == 0

    folder = tmp_path / "other" / "lesson"
    rate, samples = wavfile.read(folder / "audio.wav")
    meta = Meta.model_validate_json((folder / "meta.json").read_bytes())
    assert rate == 16_000
    assert samples.ndim == 1
    assert abs(len(samples) / rate - meta.duration) <= 0.1
    assert abs(meta.duration - 8) <= 0.1


def test_repeated_run_skips_and_from_recomputes(tmp_path: Path, video: Path) -> None:
    folder = tmp_path / "results" / "lesson"
    assert run(video) == 0
    first = stamps(folder)

    assert run(video) == 0
    second = stamps(folder)
    assert {k: v for k, v in second.items() if k != "meta.json"} == {
        k: v for k, v in first.items() if k != "meta.json"
    }

    assert run(video, "--from", "frames") == 0
    third = stamps(folder)
    for name in ["region.json", "audio.wav", "sync.json", "transcript.json"]:
        assert third[name] == second[name], name
    for name in ["frames.json", "blocks.json", "lecture.md"]:
        assert third[name] != second[name], name


@pytest.mark.parametrize("extra", [(), ("--from", "frames")])
def test_next_run_resumes_from_failed_board(
    tmp_path: Path,
    video: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    extra: tuple[str, ...],
) -> None:
    folder = tmp_path / "results" / "lesson"
    if extra:
        assert run(video) == 0

    def fail(ctx: object) -> None:
        raise RuntimeError("boom")

    with monkeypatch.context() as patch:
        patch.setattr(board, "run", fail)
        assert run(video, *extra) == 1
    assert "Traceback" not in capsys.readouterr().err
    assert not (folder / "blocks.json").exists()
    assert not (folder / "lecture.md").exists()
    before = stamps(folder)

    assert run(video) == 0
    output = capsys.readouterr().out
    assert "[frames] готово" in output
    assert "[board] выполняется" in output
    assert stamps(folder)["frames.json"] == before["frames.json"]
    assert all((folder / name).is_file() for name in STUB_FILES)


def test_step_command_and_several_boards(tmp_path: Path, video: Path) -> None:
    assert run(video, "--corners", "20,20 60,20 60,60 20,60") == 0
    folder = tmp_path / "results" / "lesson"
    region = Region.model_validate_json((folder / "region.json").read_bytes())
    assert [b.id for b in region.boards] == ["b1", "b2"]
    (folder / "transcript.json").unlink()

    assert cli.main(["step", "speech", str(folder)]) == 0
    assert (folder / "transcript.json").is_file()


def check_error(capsys: pytest.CaptureFixture[str], code: int, text: str) -> None:
    error = capsys.readouterr().err
    assert code != 0
    assert text in error
    assert "Traceback" not in error


def test_error_no_ffmpeg(
    video: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("PATH", "")
    check_error(capsys, run(video), "Установите ffmpeg")


def test_error_missing_files(
    tmp_path: Path, video: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    check_error(capsys, run(tmp_path / "absent.mp4"), "Файл не найден")
    check_error(capsys, run(video, "--audio", str(tmp_path / "absent.wav")), "Файл не найден")


def test_error_video_without_audio(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    silent = make_video(tmp_path / "silent.mp4", 2, None)
    check_error(capsys, run(silent), "В видео нет звука")


def test_error_unavailable_output(
    tmp_path: Path, video: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    blocker = tmp_path / "blocker"
    blocker.write_text("file, not a folder")
    check_error(capsys, run(video, "--out", str(blocker)), "Папка результатов недоступна")

    readonly = tmp_path / "readonly"
    readonly.mkdir(mode=0o500)
    try:
        check_error(capsys, run(video, "--out", str(readonly)), "Папка результатов недоступна")
    finally:
        readonly.chmod(0o700)


@pytest.mark.parametrize(
    "corners", ["1,1 2,2", "10,10 10,90 150,90 150,10", "0,0 999,0 999,99 0,99"]
)
def test_error_bad_corners(
    video: Path, capsys: pytest.CaptureFixture[str], corners: str
) -> None:
    code = cli.main(["run", str(video), "--subject", "algo", "--corners", corners, "--mock"])
    check_error(capsys, code, "Ошибка")
