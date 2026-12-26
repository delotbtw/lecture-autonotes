"""Full run over a synthetic lecture: real audio and frames, fake speech and board models."""

import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from conftest import speech_like, write_wav
from lecture import board, cli, speech
from lecture.models import Blocks, Frames, Segment
from synthetic_board import ONE_BOARD, Block, Scene, render

DURATION = 120
SPOKEN = ["до записи", "первая формула", "вторая формула", "конец лекции"]


@pytest.fixture(autouse=True)
def fakes(monkeypatch: pytest.MonkeyPatch) -> None:
    segments = [
        Segment(start=t, end=t + 3, text=text, words=[])
        for t, text in zip((1.0, 30.0, 80.0, 115.0), SPOKEN, strict=True)
    ]
    monkeypatch.setattr(speech, "recognize", lambda name, path: (segments, segments, "fake", 0.0))
    monkeypatch.setattr(board, "find_dotenv", lambda **_: "")
    monkeypatch.setenv(board.KEY_NAME, "test-key")

    def create(**params: object) -> SimpleNamespace | list[SimpleNamespace]:
        if params.get("stream"):
            text = "\\chapter{Проба}\nФормула $x^2$.\n===СОМНЕНИЯ===\n- нет"
            choice = SimpleNamespace(delta=SimpleNamespace(content=text), finish_reason="stop")
            return [SimpleNamespace(choices=[choice], usage=SimpleNamespace(cost_rub=50.0))]
        if params["response_format"]["json_schema"]["name"] == "reading":
            reply = {"lines": [{"where": "центр", "text": "$x^2$"}], "figures": []}
        else:
            note = {
                "type": "mismatch",
                "where": "центр",
                "t": None,
                "t_end": None,
                "board": "x",
                "speech": "игрек",
            }
            reply = {"title": "Блок", "board_md": "$x^2$", "speech_md": "Текст.", "issues": [note]}
        message = SimpleNamespace(content=json.dumps(reply, ensure_ascii=False))
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(cost_rub=0.1)
        )

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    monkeypatch.setattr(board, "make_client", lambda settings, key: client)


def lecture_video(folder: Path) -> Path:
    scene = Scene(
        DURATION,
        [
            Block("x1 + x2 = x3", 30, 60, 5, 20, erased=60),
            Block("y = a * b + c", 30, 160, 65, 85),
        ],
    )
    silent = render(scene, folder / "silent.mp4")
    track = write_wav(folder / "track.wav", speech_like(DURATION, seed=3))
    path = folder / "lecture.mp4"
    command = ["ffmpeg", "-v", "error", "-y", "-i", str(silent), "-i", str(track)]
    command += ["-c:v", "copy", "-c:a", "aac", str(path)]
    subprocess.run(command, check=True, capture_output=True)
    return path


def test_one_command_builds_the_notes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    video = lecture_video(tmp_path)
    corners = " ".join(f"{x},{y}" for x, y in ONE_BOARD[0])
    command = ["run", str(video), "--subject", "dm", "--corners", corners]

    assert cli.main(command) == 0
    output = capsys.readouterr().out

    folder = tmp_path / "results" / "lecture"
    frames = Frames.model_validate_json((folder / "frames.json").read_bytes()).frames
    blocks = Blocks.model_validate_json((folder / "blocks.json").read_bytes())
    text = (folder / "lecture.md").read_text(encoding="utf-8")
    assert len(frames) >= 2
    assert [b.frame for b in blocks.blocks] == [f.id for f in frames]
    assert text.count("### На доске") == len(frames)
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert len(links) == len(frames)
    assert all((folder / link).is_file() for link in links)
    marks = sum(len(b.issues) for b in blocks.blocks)
    assert len(re.findall(r"^\[РАСХОЖДЕНИЕ \|", text, re.M)) == marks
    assert len(re.findall(r"^\| \d+ \|", text, re.M)) == marks
    assert f"за этот запуск {blocks.requests}" in output
    for step in ("region", "audio", "speech", "frames", "board", "assemble", "chapter"):
        assert re.search(rf"{step} \d+\.\d с", output), step
    assert f"[итог] конспект: {folder / 'chapter.pdf'}" in output
    assert (folder / "chapter.pdf").read_bytes().startswith(b"%PDF")

    assert cli.main(command) == 0
    assert "за этот запуск 0" in capsys.readouterr().out
