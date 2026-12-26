import json
import threading
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import cv2
import httpx2
import numpy as np
import pytest
from openai import APIConnectionError, APIStatusError

from lecture import board, cli
from lecture.config import PROJECT_ROOT, Config, Context
from lecture.errors import LectureError
from lecture.models import Blocks, Frame, Frames, Meta, Segment, Transcript

KEY = "secret-test-key-123"
REAL_FIND_DOTENV = board.find_dotenv

# Registered here: live tests run only when `-m live` asks for them.
with warnings.catch_warnings():
    warnings.simplefilter("ignore", pytest.PytestUnknownMarkWarning)
    live = pytest.mark.live


@pytest.fixture(autouse=True)
def no_real_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(board, "find_dotenv", lambda **_: "")
    monkeypatch.setenv(board.KEY_NAME, KEY)


def reading(*lines: str) -> dict:
    return {"lines": [{"where": "центр", "text": line} for line in lines], "figures": []}


def draft(board_md: str = "", title: str = "Блок", speech_md: str = "", issues=()) -> dict:
    return {"title": title, "board_md": board_md, "speech_md": speech_md, "issues": list(issues)}


def http_error(code: int) -> APIStatusError:
    response = httpx2.Response(code, request=httpx2.Request("POST", "https://test"))
    return APIStatusError(f"error {code} {KEY}", response=response, body=None)


class Fake:
    """Stands for the OpenAI client; `answer(kind, seed, number)` returns a dict or raises."""

    def __init__(self, answer: Callable | None = None) -> None:
        self.answer = answer or (
            lambda kind, seed, number: reading("$x^2$") if kind == "reading" else draft("$x^2$")
        )
        self.calls: list[tuple[str, dict]] = []
        self.lock = threading.Lock()
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **params):
        kind = params["response_format"]["json_schema"]["name"]
        with self.lock:
            self.calls.append((kind, params))
            number = len(self.calls)
        reply = self.answer(kind, params["seed"], number)
        content = reply if isinstance(reply, str) else json.dumps(reply, ensure_ascii=False)
        message = SimpleNamespace(content=content)
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message)], usage=SimpleNamespace(cost_rub=0.5)
        )

    def of(self, kind: str) -> list[dict]:
        return [params for name, params in self.calls if name == kind]


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch) -> Fake:
    client = Fake()
    monkeypatch.setattr(board, "make_client", lambda settings, key: client)
    return client


def make_lecture(
    tmp_path: Path,
    frames: list[tuple[str, str, float, list[float]]] | None = None,
    segments: list[tuple[float, float, str]] | None = None,
    **settings: object,
) -> Context:
    folder = tmp_path / "lesson"
    (folder / "frames").mkdir(parents=True)
    saved = []
    for name, board_id, t, writes in frames or [("k001", "b1", 10.0, [5.0])]:
        cv2.imwrite(str(folder / "frames" / f"{name}.jpg"), np.full((20, 30, 3), 200, np.uint8))
        saved.append(
            Frame(
                id=name, board=board_id, t=t, from_=0, reason="written", zones=[],
                occluded_zones=[], writes=writes, file=f"frames/{name}.jpg",
            )
        )  # fmt: skip
    meta = Meta(
        video="v.mp4", external_audio=None, subject="dm", duration=100,
        width=30, height=20, fps=5,
    )  # fmt: skip
    speech = [Segment(start=a, end=b, text=text, words=[]) for a, b, text in segments or []]
    (folder / "meta.json").write_text(meta.model_dump_json())
    (folder / "frames.json").write_text(Frames(frames=saved).model_dump_json())
    (folder / "transcript.json").write_text(
        Transcript(model="m", segments=speech).model_dump_json()
    )
    config = Config.model_validate({"board": {"retry_pause": 0} | settings})
    return Context(folder, meta, config)


def result(ctx: Context) -> Blocks:
    return Blocks.model_validate_json(ctx.blocks_path.read_bytes())


THREE = [("k001", "b1", 10.0, [5.0]), ("k002", "b1", 20.0, [15.0]), ("k003", "b1", 30.0, [25.0])]


def test_equal_readings_give_no_marks(tmp_path: Path, fake: Fake) -> None:
    variants = {11: r"$a \leq b_{1}$  и  $n^2$", 23: r"$a≤b_1$ и $n^{2}$"}
    fake.answer = lambda kind, seed, n: (
        reading(variants[seed]) if kind == "reading" else draft(variants[11])
    )
    ctx = make_lecture(tmp_path)
    board.run(ctx)

    block = result(ctx).blocks[0]
    assert block.issues == []
    assert block.board_md == variants[11]
    assert result(ctx).requests == 3


def test_different_readings_give_both_variants(tmp_path: Path, fake: Fake) -> None:
    variants = {11: "$S(n,k)=1$", 23: "$S(n,n)=1$"}
    fake.answer = lambda kind, seed, n: (
        reading("Заголовок", variants[seed]) if kind == "reading" else draft("Заголовок")
    )
    ctx = make_lecture(tmp_path)
    board.run(ctx)

    [issue] = result(ctx).blocks[0].issues
    assert issue.type == "unreadable"
    assert issue.variants == ["$S(n,k)=1$", "$S(n,n)=1$"]


def test_line_splitting_is_not_a_difference() -> None:
    first = board.Reading.model_validate(reading("Урновые схемы", "$n=4$"))
    second = board.Reading.model_validate(reading("Урновые", "схемы", "$n = 4$"))
    assert board.compare(first, second) == []


@pytest.mark.parametrize(
    "first, second",
    [
        (r"$a_i \leqslant k$", r"$a_i \le k$"),
        (r"\underline{Биекция}", "Биекция"),
        (r"$\underline{\underline{n=4}}$", "$n=4$"),
        (r"$\boxed{\frac{k!}{(k-n)!}}$", r"$\frac{k!}{(k-n)!}$"),
        (r"\# разбиений", "# разбиений"),
    ],
)
def test_decorations_and_synonyms_are_equal(first: str, second: str) -> None:
    assert board.normalize(first) == board.normalize(second)


def test_unclear_symbol_is_marked_even_when_equal() -> None:
    same = board.Reading.model_validate(reading("$x_[?]$"))
    assert board.compare(same, same) == [("центр", ["$x_[?]$"])]


def test_reading_requests_have_no_speech_and_glossary(tmp_path: Path, fake: Fake) -> None:
    ctx = make_lecture(tmp_path, segments=[(6, 7, "тайная речь")])
    board.run(ctx)

    reads = fake.of("reading")
    assert [p["seed"] for p in reads] in ([11, 23], [23, 11])
    for params in reads:
        sent = json.dumps(params, ensure_ascii=False)
        assert "тайная речь" not in sent
        assert "рекуррентная" not in sent and "Глоссарий" not in sent
        assert "data:image/jpeg;base64," in sent
        assert params["extra_body"] == {
            "provider": {"require_parameters": True},
            "reasoning": {"effort": "low"},
        }
        assert "temperature" not in params
    assert "тайная речь" in fake.of("draft")[0]["messages"][1]["content"]


@pytest.mark.parametrize("invented", ["Итого $k^n$", "k^n = 5"])
def test_formula_absent_from_reading_is_marked(
    tmp_path: Path, fake: Fake, invented: str
) -> None:
    fake.answer = lambda kind, seed, n: (
        reading("$n^k$") if kind == "reading" else draft(f"$n^k$\n{invented}")
    )
    ctx = make_lecture(tmp_path)
    board.run(ctx)

    [issue] = result(ctx).blocks[0].issues
    assert issue.type == "unreadable"
    assert "k^n" in issue.variants[0]


@pytest.mark.parametrize(
    "text",
    ["$x", "$x_{1$", r"\begin{cases} a", "$f(x$", "$\frac{1}{2}$", r"\(x"],
)
def test_broken_latex_is_detected(text: str) -> None:
    assert board.latex_problem(text)


@pytest.mark.parametrize(
    "text",
    ["1) пункт", "$[0, 1)$", r"$$\begin{cases} a \\ b \end{cases}$$", r"$\{1\}$", "цена \\$5"],
)
def test_valid_latex_passes(text: str) -> None:
    assert board.latex_problem(text) is None


def test_broken_latex_retries_once_then_fails(tmp_path: Path, fake: Fake) -> None:
    broken = []

    def answer(kind: str, seed: int, number: int) -> dict:
        if kind == "draft":
            return draft("$x$")
        # The first frame is processed first: its four reading requests are broken.
        if len(broken) < 4:
            broken.append(seed)
            return reading("$x")
        return reading("$x$")

    fake.answer = answer
    ctx = make_lecture(tmp_path, THREE[:2], segments=[(6, 7, "речь")])
    board.run(ctx)

    first, second = result(ctx).blocks
    assert sorted(broken) == [11, 23, 1011, 1023]
    assert [i.type for i in first.issues] == ["failed"]
    assert first.issues[0].where == "frames/k001.jpg"
    assert "(frames/k001.jpg)" in first.board_md
    assert first.speech_md == "речь"
    assert second.issues == [] and second.board_md == "$x$"


def test_broken_third_answer_keeps_the_reading(tmp_path: Path, fake: Fake) -> None:
    fake.answer = lambda kind, seed, n: reading("$x$") if kind == "reading" else "not json"
    ctx = make_lecture(tmp_path)
    board.run(ctx)

    block = result(ctx).blocks[0]
    assert [i.type for i in block.issues] == ["failed"]
    assert "$x$" in block.board_md
    assert len(fake.of("draft")) == 2


@pytest.mark.parametrize("failure", [429, 500, 408, None])
def test_temporary_errors_are_retried(tmp_path: Path, fake: Fake, failure: int | None) -> None:
    def answer(kind: str, seed: int, number: int) -> dict:
        if number == 1:
            if failure is None:
                raise APIConnectionError(request=httpx2.Request("POST", "https://test"))
            raise http_error(failure)
        return reading("a") if kind == "reading" else draft("a")

    fake.answer = answer
    ctx = make_lecture(tmp_path)
    board.run(ctx)

    assert len(fake.calls) == 4
    assert result(ctx).requests == 4


def test_retries_are_limited(tmp_path: Path, fake: Fake) -> None:
    def answer(kind: str, seed: int, number: int) -> dict:
        raise http_error(503)

    fake.answer = answer
    ctx = make_lecture(tmp_path)
    with pytest.raises(LectureError, match="503"):
        board.run(ctx)
    # Each of the two readings gets one attempt and at most five retries.
    assert 6 <= len(fake.calls) <= 12
    assert not ctx.blocks_path.exists()


@pytest.mark.parametrize("code", [401, 402, 403])
def test_auth_errors_stop_at_once_and_keep_blocks(
    tmp_path: Path, fake: Fake, code: int
) -> None:
    def answer(kind: str, seed: int, number: int) -> dict:
        if number > 3:
            raise http_error(code)
        return reading("a") if kind == "reading" else draft("a", title="первый")

    fake.answer = answer
    ctx = make_lecture(tmp_path, THREE, concurrency=1)
    with pytest.raises(LectureError, match=str(code)) as error:
        board.run(ctx)
    assert KEY not in str(error.value)
    assert len(fake.calls) == 4
    assert [b.frame for b in result(ctx).blocks] == ["k001"]
    assert not board.is_complete(ctx)

    fake.answer = lambda kind, seed, n: reading("b") if kind == "reading" else draft("b")
    fake.calls.clear()
    board.run(ctx)
    assert len(fake.calls) == 6
    assert [b.frame for b in result(ctx).blocks] == ["k001", "k002", "k003"]
    assert result(ctx).blocks[0].title == "первый"
    assert "первый" in fake.of("draft")[0]["messages"][1]["content"]
    assert board.is_complete(ctx)


def test_request_limit_counts_retries(
    tmp_path: Path, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    def answer(kind: str, seed: int, number: int) -> dict:
        if number == 1:
            raise http_error(429)
        return reading("a") if kind == "reading" else draft("a")

    fake.answer = answer
    ctx = make_lecture(tmp_path, THREE, max_requests=5)
    with pytest.raises(LectureError, match="предел запросов"):
        board.run(ctx)

    assert len(fake.calls) == 5
    assert [b.frame for b in result(ctx).blocks] == ["k001"]
    assert result(ctx).requests == 5
    assert "запросов к API: 5, стоимость: 2.00 ₽" in capsys.readouterr().out


def test_limit_flag_processes_first_frames(
    tmp_path: Path, fake: Fake, capsys: pytest.CaptureFixture[str]
) -> None:
    ctx = make_lecture(tmp_path, THREE)
    assert cli.main(["step", "board", str(ctx.lecture_dir), "--limit", "2"]) == 0
    assert [b.frame for b in result(ctx).blocks] == ["k001", "k002"]
    assert "стоимость: 3.00 ₽" in capsys.readouterr().out

    ctx.lecture_path.write_text("old")
    fake.calls.clear()
    assert cli.main(["step", "board", str(ctx.lecture_dir)]) == 0
    assert len(fake.calls) == 3
    assert len(result(ctx).blocks) == 3
    assert not ctx.lecture_path.exists()


def test_mock_flag_needs_no_key(
    tmp_path: Path, fake: Fake, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(board.KEY_NAME)
    ctx = make_lecture(tmp_path, THREE)
    assert cli.main(["step", "board", str(ctx.lecture_dir), "--mock", "--limit", "2"]) == 0
    assert result(ctx).model == "stub"
    assert len(result(ctx).blocks) == 2
    assert not board.is_complete(ctx)  # stubs do not count for a real run
    assert fake.calls == []


def test_mock_does_not_overwrite_real_blocks(tmp_path: Path, fake: Fake) -> None:
    ctx = make_lecture(tmp_path)
    board.run(ctx)
    saved = ctx.blocks_path.read_bytes()

    assert cli.main(["step", "board", str(ctx.lecture_dir), "--mock"]) == 1
    assert ctx.blocks_path.read_bytes() == saved


def test_missing_key_stops_with_message(
    tmp_path: Path,
    fake: Fake,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv(board.KEY_NAME)
    ctx = make_lecture(tmp_path)
    assert cli.main(["step", "board", str(ctx.lecture_dir)]) == 1
    error = capsys.readouterr().err
    assert "POLZA_API_KEY" in error and "--mock" in error
    assert "Traceback" not in error
    assert fake.calls == []


@pytest.mark.parametrize("code", [400, 401, None])
def test_key_never_shows_up(
    tmp_path: Path,
    fake: Fake,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
    code: int | None,
) -> None:
    # The key comes from a `.env` file, as in a real run.
    monkeypatch.delenv(board.KEY_NAME)
    dotenv = tmp_path / ".env"
    dotenv.write_text(f"{board.KEY_NAME}={KEY}\n")
    monkeypatch.setattr(board, "find_dotenv", lambda **_: str(dotenv))
    keys = []
    monkeypatch.setattr(board, "make_client", lambda settings, key: keys.append(key) or fake)

    def answer(kind: str, seed: int, number: int) -> dict:
        if code:
            raise http_error(code)
        return reading("a") if kind == "reading" else draft("a")

    fake.answer = answer
    ctx = make_lecture(tmp_path)
    cli.main(["step", "board", str(ctx.lecture_dir)])

    output = capsys.readouterr()
    assert keys == [KEY]
    assert KEY not in output.out + output.err + caplog.text
    assert all(KEY.encode() not in p.read_bytes() for p in ctx.lecture_dir.rglob("*") if p.is_file())


def test_real_client_settings() -> None:
    client = board.make_client(board.Settings(), KEY)
    assert str(client.base_url) == "https://polza.ai/api/v1/"
    assert client.max_retries == 0
    assert client.timeout == 180
    assert client.api_key == KEY


def test_read_photos(tmp_path: Path, fake: Fake, capsys: pytest.CaptureFixture[str]) -> None:
    photos = tmp_path / "photos"
    photos.mkdir()
    for name in ("a.jpg", "c.png"):
        cv2.imwrite(str(photos / name), np.zeros((10, 10, 3), np.uint8))
    (photos / "b.jpg").write_text("not an image")

    assert cli.main(["read-photos", str(photos), "--subject", "dm"]) == 1

    assert "$x^2$" in (photos / "a.md").read_text()
    assert "$x^2$" in (photos / "c.md").read_text()
    assert not (photos / "b.md").exists()
    assert "b.jpg" in capsys.readouterr().out
    assert [kind for kind, _ in fake.calls] == ["reading"] * 4


def test_third_request_gets_speech_unchanged(tmp_path: Path, fake: Fake) -> None:
    text = "это конкурентная формула а тут 3 элементов"
    fake.answer = lambda kind, seed, n: (
        reading("$n$ элементов") if kind == "reading" else draft("$n$ элементов")
    )
    ctx = make_lecture(tmp_path, segments=[(6, 7, text)])
    before = ctx.transcript_path.read_bytes()
    board.run(ctx)

    system, user = (m["content"] for m in fake.of("draft")[0]["messages"])
    assert text in user
    assert "$n$ элементов" in user
    assert "рекуррентная формула" in user
    assert "конкурентная" in system
    assert ctx.transcript_path.read_bytes() == before


def test_each_segment_goes_to_one_request(tmp_path: Path, fake: Fake) -> None:
    frames = [
        ("k001", "b1", 40.0, [10.0, 30.0]),
        ("k002", "b2", 50.0, [20.0]),
        ("k003", "b1", 80.0, []),
        ("k004", "b2", 90.0, [60.0]),
    ]
    starts = {
        1: "k001", 15: "k001", 20: "k002", 29: "k002",
        35: "k001", 65: "k004", 85: "k003",
    }  # fmt: skip
    segments = [(float(s), s + 1.0, f"сегмент-{s}.") for s in starts]
    ctx = make_lecture(tmp_path, frames, segments)
    board.run(ctx)

    requests = [p["messages"][1]["content"] for p in fake.of("draft")]
    for start, owner in starts.items():
        found = [i for i, text in enumerate(requests) if f"сегмент-{start}." in text]
        assert found == [int(owner[1:]) - 1], start


def test_occluded_zones_become_issues(tmp_path: Path, fake: Fake) -> None:
    ctx = make_lecture(tmp_path)
    frames = Frames.model_validate_json(ctx.frames_path.read_bytes())
    frames.frames[0].occluded_zones = ["r0c0", "r1c2"]
    ctx.frames_path.write_text(frames.model_dump_json())
    board.run(ctx)

    [issue] = result(ctx).blocks[0].issues
    assert issue.type == "occluded"
    assert issue.where == "верх слева, середина по центру"


@live
def test_live_known_formula(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest
) -> None:
    if "live" not in request.config.getoption("markexpr"):
        pytest.skip("runs only with -m live")
    monkeypatch.delenv(board.KEY_NAME)
    monkeypatch.setattr(board, "find_dotenv", REAL_FIND_DOTENV)
    monkeypatch.chdir(PROJECT_ROOT)
    # Two readings and at most one more request.
    settings = board.Settings(max_requests=3, retries=1, concurrency=1)
    try:
        api = board.Api(settings)
    except LectureError:
        pytest.skip("no API key")

    image = np.full((200, 640, 3), 255, np.uint8)
    cv2.putText(image, "E = m c", (60, 140), cv2.FONT_HERSHEY_SIMPLEX, 2.5, (0, 0, 0), 4)
    cv2.putText(image, "2", (375, 95), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (0, 0, 0), 3)  # superscript
    data = cv2.imencode(".jpg", image)[1].tobytes()
    readings = [api.read(data, seed) for seed in settings.seeds]

    (tmp_path / "image.jpg").write_bytes(data)
    dump = {"requests": api.requests, "cost_rub": api.cost}
    dump["readings"] = [r.model_dump() for r in readings]
    (tmp_path / "readings.json").write_text(json.dumps(dump, ensure_ascii=False, indent=2))
    api.report()
    for found in readings:
        text = board.normalize(" ".join(line.text for line in found.lines))
        assert board.normalize("E=mc^2") in text


def test_wrappers_outside_math_are_removed(tmp_path: Path, fake: Fake) -> None:
    raw = r"\underline{Биекция} \boxed{$n!$} $\boxed{k^n} + \underline{a}$ \underline{\boxed{x}}"
    clean = r"Биекция $n!$ $\boxed{k^n} + \underline{a}$ x"
    assert board.unwrap(raw) == clean

    answer = board.Reading.model_validate(reading(raw))
    other = board.Reading.model_validate(reading(r"\underline{Инъекция}"))
    photo = board.photo_markdown(tmp_path / "a.jpg", "dm", [answer, other])
    assert clean in photo and "Инъекция" in photo
    assert r"\underline{Б" not in photo and r"\underline{И" not in photo
