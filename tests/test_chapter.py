import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx2
import numpy as np
import pytest
from openai import APIConnectionError, APIStatusError

from lecture import board, chapter, pipeline, storage
from lecture.config import Config, Context
from lecture.errors import LectureError
from lecture.models import Block, Blocks, Chapter, Frame, Frames, Meta, Segment, Transcript

GOOD = """Вот глава.
\\chapter{Проба}\\label{ch:x}
\\begin{definition}[имя]{def:a}
Число $n$.
\\end{definition}
См. определение~\\ref{def:a}.
===СОМНЕНИЯ===
- 00:10: слово не разобрано
"""
needs_latex = pytest.mark.skipif(shutil.which("latexmk") is None, reason="no latexmk")


def transcript(text: str) -> Transcript:
    return Transcript(model="m", segments=[Segment(start=5, end=6, text=text, words=[])])


@pytest.fixture
def ctx(tmp_path: Path) -> Context:
    folder = tmp_path / "lecture"
    (folder / "frames").mkdir(parents=True)
    meta = Meta(
        video="v.mp4", external_audio=None, subject="dm", duration=60, width=16, height=9, fps=30
    )
    context = Context(folder, meta, Config())
    cv2.imwrite(str(folder / "frames/k001.jpg"), np.zeros((9, 16, 3), np.uint8))
    frame = Frame(
        id="k001", board="b1", t=30, from_=0, reason="written", zones=[], occluded_zones=[],
        file="frames/k001.jpg",
    )  # fmt: skip
    block = Block(
        frame="k001", t=30, from_=0, title="", board_md="", speech_md="", issues=[],
        board_lines=["$k^n$"],
    )  # fmt: skip
    storage.write_model(context.frames_path, Frames(frames=[frame]))
    storage.write_model(context.blocks_path, Blocks(model="m", requests=3, blocks=[block]))
    storage.write_model(context.transcript_path, transcript("первый проход"))
    storage.write_model(context.transcript_windows_path, transcript("второй проход"))
    return context


class Api:
    def __init__(self, *replies: object) -> None:
        self.replies = list(replies)
        self.calls: list[dict] = []

    def create(self, **params: object):
        self.calls.append(params)
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def chunks(text: str, finish: str | None = "stop", broken: bool = False):
    half = len(text) // 2
    for part, reason in ((text[:half], None), (text[half:], finish)):
        choice = SimpleNamespace(delta=SimpleNamespace(content=part), finish_reason=reason)
        yield SimpleNamespace(choices=[choice], usage=None)
        if broken:
            raise httpx2.RemoteProtocolError("closed")
    yield SimpleNamespace(choices=[], usage=SimpleNamespace(cost_rub=51.89))


@pytest.fixture
def api(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(board, "find_dotenv", lambda **_: "")
    monkeypatch.setenv(board.KEY_NAME, "secret-key")
    monkeypatch.setattr(chapter, "RETRY_PAUSE", 0)

    def use(*replies: object) -> Api:
        fake = Api(*replies)
        client = SimpleNamespace(chat=SimpleNamespace(completions=fake))
        monkeypatch.setattr(board, "make_client", lambda settings, key: client)
        return fake

    return use


def status(code: int) -> APIStatusError:
    response = httpx2.Response(code, request=httpx2.Request("POST", "http://x"))
    return APIStatusError("bad secret-key", response=response, body=None)


@needs_latex
def test_writes_pdf_once_and_rebuilds_for_free(ctx, api, capsys):
    fake = api(chunks(GOOD))

    chapter.run(ctx)

    assert ctx.chapter_pdf_path.read_bytes().startswith(b"%PDF")
    assert "00:10: слово не разобрано" in ctx.chapter_notes_path.read_text()
    assert "Ошибки LaTeX" not in ctx.chapter_notes_path.read_text()
    source = ctx.chapter_tex_path.read_text()
    assert "Вот глава" not in source and "СОМНЕНИЯ" not in source
    assert "Дискретная математика" in source
    assert "51.89 ₽" in capsys.readouterr().out
    assert chapter.is_complete(ctx)

    ctx.chapter_pdf_path.unlink()
    assert not chapter.is_complete(ctx)
    chapter.run(ctx)
    assert chapter.is_complete(ctx)
    assert len(fake.calls) == 1


def test_request_has_both_transcripts_board_photo_and_style(ctx, api, monkeypatch):
    monkeypatch.setattr(chapter, "build_pdf", lambda source, target: [])
    fake = api(chunks(GOOD))

    chapter.run(ctx)

    system, user = (message["content"] for message in fake.calls[0]["messages"])
    texts = json.dumps([p.get("text") for p in user], ensure_ascii=False)
    assert "первый проход" in texts and "второй проход" in texts and "$k^n$" in texts
    assert sum(part["type"] == "image_url" for part in user) == 1
    assert "«дискретная математика»" in system
    assert "\\newstmt{theorem}" in system and "Функция Эйлера" in system
    assert "secret-key" not in system + texts


def test_works_without_the_second_transcript(ctx):
    ctx.transcript_windows_path.unlink()
    messages = chapter.build_messages(ctx, chapter.chapter_config(ctx.config))
    assert "Расшифровка 2" not in messages[1]["content"][0]["text"]


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (lambda: chunks(GOOD, finish="length"), "max_tokens"),
        (lambda: chunks(GOOD, broken=True), "не дописана"),
        (lambda: chunks("Не могу."), "не дописана"),
    ],
)
def test_unfinished_answer_is_kept_but_gives_no_chapter(ctx, api, reply, message):
    api(reply())

    with pytest.raises(LectureError, match=message):
        chapter.run(ctx)

    assert storage.read_model(ctx.chapter_answer_path, Chapter).text
    assert not ctx.chapter_tex_path.exists()
    assert not chapter.is_complete(ctx)


def test_refused_request_is_repeated_and_lost_connection_is_not(ctx, api, monkeypatch):
    monkeypatch.setattr(chapter, "build_pdf", lambda source, target: [])
    fake = api(status(503), chunks(GOOD))
    chapter.run(ctx)
    assert len(fake.calls) == 2

    ctx.chapter_answer_path.unlink()
    fake = api(APIConnectionError(request=httpx2.Request("POST", "http://x")))
    with pytest.raises(LectureError, match="Нет связи"):
        chapter.run(ctx)
    assert len(fake.calls) == 1


def test_error_text_hides_the_key(ctx, api):
    api(status(400))
    with pytest.raises(LectureError) as error:
        chapter.run(ctx)
    assert "secret-key" not in str(error.value)


def test_nothing_is_paid_without_latex_or_with_unread_frames(ctx, api, monkeypatch, capsys):
    fake = api()
    with monkeypatch.context() as patch:
        patch.setattr(chapter.shutil, "which", lambda name: None)
        with pytest.raises(LectureError, match="latexmk"):
            chapter.run(ctx)

    storage.write_model(ctx.blocks_path, Blocks(model="m", requests=0, blocks=[]))
    chapter.run(ctx)
    assert "не все кадры" in capsys.readouterr().out
    assert fake.calls == []


def test_mock_does_not_replace_a_real_chapter(ctx):
    ctx.config.model_extra["board"] = {"mock": True}
    chapter.run(ctx)
    assert chapter.is_complete(ctx)
    ctx.config.model_extra["board"] = {}
    assert not chapter.is_complete(ctx)

    real = Chapter(model="m", finish="stop", cost=50, text=GOOD)
    storage.write_model(ctx.chapter_answer_path, real)
    ctx.config.model_extra["board"] = {"mock": True}
    with pytest.raises(LectureError, match="затёр"):
        chapter.run(ctx)
    assert storage.read_model(ctx.chapter_answer_path, Chapter) == real


def test_new_board_reading_drops_the_chapter(ctx, monkeypatch):
    storage.write_text(ctx.chapter_answer_path, "{}")
    monkeypatch.setattr(board, "run", lambda context: None)
    pipeline.run_step(ctx, "board")
    assert not ctx.chapter_answer_path.exists()


@needs_latex
def test_latex_errors_are_reported_and_files_outside_are_safe(ctx, tmp_path):
    outside = tmp_path / "outside.txt"
    body = (
        "\\chapter{Проба}\n\\begin{remark}Текст\\end{remark} \\ref{no}\n"
        "\\immediate\\write18{touch " + str(outside) + "}\n"
        "\\newwrite\\f\\immediate\\openout\\f=" + str(outside) + "\\immediate\\write\\f{x}\n"
    )
    preamble = chapter.read_style(chapter.chapter_config(ctx.config).style_dir, "preamble.tex")
    storage.write_text(ctx.chapter_tex_path, chapter.document(body, preamble, "dm"))
    try:
        problems = chapter.build_pdf(ctx.chapter_tex_path, ctx.chapter_pdf_path)
        assert any("remark" in problem for problem in problems)
    except LectureError as error:
        assert "remark" in str(error)
    assert not outside.exists()
