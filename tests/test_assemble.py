import json
import re
from pathlib import Path

from lecture import assemble, storage
from lecture.config import Config, Context
from lecture.models import Block, Blocks, Frame, Frames, Issue, Meta, Segment, Transcript

MARK = re.compile(r"^\[(?:НЕРАЗБОРЧИВО|НЕ СЛЫШНО|РАСХОЖДЕНИЕ|ЗАКРЫТО|НЕ ОБРАБОТАНО|ИСПРАВЛЕНО ПОЗЖЕ) \|.*\]$", re.M)
ROW = re.compile(r"^\| \d+ \|", re.M)


def frame(number: int, t: float) -> Frame:
    return Frame(
        id=f"k00{number}",
        board="b1",
        t=t,
        from_=0,
        reason="written",
        zones=[],
        occluded_zones=[],
        writes=[t - 50],
        file=f"frames/k00{number}.jpg",
    )


def issue(kind: str, t: float, frame_id: str, **extra: object) -> Issue:
    fields = {"t_end": None, "where": "центр", "variants": [], "board": None, "speech": None}
    return Issue(type=kind, t=t, frame=frame_id, **(fields | extra))


def block(number: int, t: float, speech_md: str = "Пояснение.", issues: tuple = ()) -> Block:
    return Block(
        frame=f"k00{number}",
        t=t,
        from_=0,
        title=f"Блок {number}",
        board_md="$x_1$\n$x_2$",
        speech_md=speech_md,
        issues=list(issues),
    )


def segment(start: float, text: str) -> Segment:
    return Segment(start=start, end=start + 3, text=text, words=[])


def build(
    folder: Path,
    frames: list[Frame] | None = None,
    blocks: list[Block] | None = None,
    segments: list[Segment] | None = None,
) -> str:
    meta = Meta(
        video="/videos/lesson.mp4",
        external_audio=None,
        subject="dm",
        duration=3723,
        width=640,
        height=360,
        fps=20,
    )
    ctx = Context(folder, meta, Config())
    for item in frames or []:
        path = folder / item.file
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(b"jpg")
    if frames is not None:
        storage.write_model(ctx.frames_path, Frames(frames=frames))
    if blocks is not None:
        storage.write_model(ctx.blocks_path, Blocks(model="m", requests=0, blocks=blocks))
    if segments is not None:
        storage.write_model(ctx.transcript_path, Transcript(model="m", segments=segments))
    assemble.run(ctx)
    return ctx.lecture_path.read_text(encoding="utf-8")


def test_blocks_in_time_order_with_working_links(tmp_path: Path) -> None:
    text = build(
        tmp_path,
        [frame(1, 100), frame(2, 3700)],
        [block(2, 3700), block(1, 100)],
        [],
    )

    assert text.index("Блок 1") < text.index("Блок 2")
    assert "Таймкод: 01:01:40" in text
    assert "- Длительность: 01:02:03" in text
    assert "- Файл: lesson.mp4" in text
    assert "- Кадров: 2" in text
    assert "$x_1$  \n$x_2$" in text
    links = re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
    assert links == ["frames/k001.jpg", "frames/k002.jpg"]
    assert all((tmp_path / link).is_file() for link in links)


def test_marks_have_exact_format_and_match_table(tmp_path: Path) -> None:
    issues = (
        issue("unreadable", 2052, "k001", where="правый верх", variants=["x_i", "x_j"]),
        issue("inaudible", 2465, "k001", t_end=2469.0, speech="эм"),
        issue("mismatch", 3150, "k001", board="$|X|$", speech="эн минус один"),
        issue("occluded", 3310, "k001"),
        issue("failed", 3480, "k001", where="frames/k001.jpg"),
    )
    text = build(tmp_path, [frame(1, 100)], [block(1, 100, issues=issues)], [])

    assert MARK.findall(text) == [
        "[НЕРАЗБОРЧИВО | 00:34:12 | кадр k001 | правый верх | варианты: x_i, x_j]",
        "[ЗАКРЫТО | 00:55:10 | кадр k001 | центр]",
        "[НЕ ОБРАБОТАНО | 00:58:00 | кадр k001]",
        "[НЕ СЛЫШНО | 00:41:05–00:41:09]",
        "[РАСХОЖДЕНИЕ | 00:52:30 | кадр k001 | доска: $|X|$ | речь: «эн минус один»]",
    ]
    assert len(ROW.findall(text)) == len(issues)
    assert "- Сомнительных мест: 5, ещё мелких: 0" in text
    assert "## Мелкие пометки" not in text
    assert "доска: $\\|X\\|$ \\| речь: «эн минус один»" in text


def test_speech_outside_blocks_is_kept(tmp_path: Path) -> None:
    frames = [frame(1, 100), frame(2, 200), frame(3, 300)]
    segments = [segment(60, "первый"), segment(160, "второй"), segment(260, "третий")]
    text = build(tmp_path, frames, [block(1, 100), block(2, 200, speech_md="")], segments)

    rest = text.split("## Речь вне блоков")[1]
    assert "первый" not in rest
    assert "**00:02:40–00:02:43** второй" in rest
    assert "**00:04:20–00:04:23** третий" in rest
    assert "Кадров: 3, в конспекте блоков: 2" in text


def test_without_frames(tmp_path: Path) -> None:
    text = build(tmp_path, [], [], [segment(5, "только речь")])

    assert "Кадров доски нет." in text
    assert "только речь" in text
    assert "Пометок нет." in text


def test_without_speech(tmp_path: Path) -> None:
    text = build(tmp_path, [frame(1, 100)], [block(1, 100, speech_md="")])

    assert "Речи нет." in text
    assert "Блок 1" in text
    assert "## Речь вне блоков" not in text


def test_failed_block_shows_photo_once(tmp_path: Path) -> None:
    failed = block(1, 100)
    failed.board_md = "[Фото доски](frames/k001.jpg)"
    text = build(tmp_path, [frame(1, 100)], [failed], [])

    assert text.count("frames/k001.jpg") == 1


def test_board_headings_do_not_break_structure(tmp_path: Path) -> None:
    written = block(1, 100)
    written.board_md = "# Тема\n## Подтема"
    text = build(tmp_path, [frame(1, 100)], [written], [])

    assert "**Тема**" in text and "**Подтема**" in text
    assert "\n## Подтема" not in text


def test_minor_marks_and_corrections(tmp_path: Path) -> None:
    issues = (
        issue("unreadable", 100, "k001", variants=["мелко.", "мелко"], minor=True),
        issue("unreadable", 100, "k001", variants=["x_i", "x_j"]),
        issue("corrected", 3303, "k002", variants=["n^k", "k^n"]),
    )
    text = build(tmp_path, [frame(1, 100)], [block(1, 100, issues=issues)], [])

    assert MARK.findall(text) == [
        "[ИСПРАВЛЕНО ПОЗЖЕ | 00:55:03 | кадр k002 | было: n^k | стало: k^n]",
        "[НЕРАЗБОРЧИВО | 00:01:40 | кадр k001 | центр | варианты: x_i, x_j]",
    ]
    assert "- Сомнительных мест: 2, ещё мелких: 1" in text
    important, minor = text.split("## Все пометки")[1].split("## Мелкие пометки")
    assert re.findall(r"^\| (\d+) \|", important, re.M) == ["1", "2"]
    assert re.findall(r"^\| (\d+) \|", minor, re.M) == ["3"]
    assert "мелко., мелко" in minor


def test_old_blocks_file_is_assembled(tmp_path: Path) -> None:
    old = {
        "frame": "k001", "t": 100.0, "from": 0.0, "title": "Старый", "board_md": "$x$",
        "speech_md": "", "issues": [
            {
                "type": "unreadable", "t": 100.0, "t_end": None, "frame": "k001",
                "where": "центр", "variants": ["a", "b"], "board": None, "speech": None,
            }
        ],
    }  # fmt: skip
    saved = Blocks.model_validate({"model": "m", "requests": 1, "blocks": [old]})
    assert saved.blocks[0].board_lines == [] and not saved.blocks[0].issues[0].minor

    (tmp_path / "blocks.json").write_text(json.dumps({"model": "m", "requests": 1, "blocks": [old]}))
    text = build(tmp_path, [frame(1, 100)])
    assert "Старый" in text and "- Сомнительных мест: 1, ещё мелких: 0" in text
