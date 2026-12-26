from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pytest

import synthetic_board as synth
from lecture import frames as step
from lecture import storage
from lecture.config import PROJECT_ROOT, Context, load_config
from lecture.models import Board, Frame, Frames, Meta, Region

CONFIG = PROJECT_ROOT / "config.toml"


@dataclass
class Result:
    scene: synth.Scene
    folder: Path
    frames: list[Frame]

    def image(self, frame: Frame) -> np.ndarray:
        """The saved frame resized to the board canvas."""
        image = cv2.imread(str(self.folder / frame.file))
        return cv2.resize(image, synth.BOARD, interpolation=cv2.INTER_LINEAR)

    def reasons(self) -> list[str]:
        return [f.reason for f in self.frames]


def process(scene: synth.Scene, folder: Path) -> Result:
    video = synth.render(scene, folder / "lesson.mp4")
    meta = Meta(
        video=str(video),
        external_audio=None,
        subject="dm",
        duration=scene.duration,
        width=synth.SIZE[0],
        height=synth.SIZE[1],
        fps=synth.FPS,
    )
    ctx = Context(folder, meta, load_config(CONFIG))
    boards = [Board(id=f"b{n}", corners=c) for n, c in enumerate(scene.boards, start=1)]
    storage.write_model(ctx.region_path, Region(boards=boards))
    step.run(ctx)
    return Result(scene, folder, storage.read_model(ctx.frames_path, Frames).frames)


def ink_of(image: np.ndarray) -> np.ndarray:
    """Independent stroke detector for the checks: difference from the local background."""
    kernel = np.ones((15, 15), np.uint8)
    closed = cv2.morphologyEx(image, cv2.MORPH_CLOSE, kernel).astype(np.float32)
    opened = cv2.morphologyEx(image, cv2.MORPH_OPEN, kernel).astype(np.float32)
    pixels = image.astype(np.float32)
    light = np.median(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)) > 110
    difference = (closed - pixels) if light else (pixels - opened)
    return difference.max(axis=2) > (20 if light else 35)


def recall(result: Result, block: synth.Block) -> float:
    """Best share of the block's strokes found on a saved frame of its board."""
    strokes = block.strokes()
    best = 0.0
    for frame in result.frames:
        if frame.board == f"b{block.board + 1}":
            found = cv2.dilate(ink_of(result.image(frame)).astype(np.uint8), np.ones((5, 5)))
            best = max(best, float(found[strokes].mean()))
    return best


def figure_share(result: Result, frame: Frame) -> float:
    image = result.image(frame).astype(np.float32)
    light = result.scene.style == "light"
    level = np.percentile(image.reshape(-1, 3), 75 if light else 25, axis=0)
    # The figure differs from the dark board much less than from the light one.
    solid = (np.abs(image - level).max(axis=2) > (35 if light else 11)).astype(np.uint8)
    return float(cv2.morphologyEx(solid, cv2.MORPH_OPEN, np.ones((11, 11))).mean())


LESSON = [
    synth.Block("A: n! = 1*2*...*n", 20, 50, 20, 50, erased=265),
    synth.Block("B: C(n,k) = n!/k!", 300, 140, 90, 120, erased=265, color="blue"),
    synth.Block("C: 2^n subsets", 260, 250, 160, 190, erased=220),
    synth.Block("D: |A u B| = 7", 40, 180, 300, 330),
]
# two wipes that lose text and the last state of the board
EXPECTED_FRAMES = 3


def check_lesson(result: Result, expected: int) -> None:
    for block in result.scene.blocks:
        assert recall(result, block) >= 0.9, block.text
    assert len(result.frames) <= 1.3 * expected, result.reasons()
    for frame in result.frames:
        assert figure_share(result, frame) <= 0.02, frame.id


@pytest.fixture(scope="module", params=["light", "dark"])
def lesson(request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory) -> Result:
    scene = synth.Scene(400, LESSON, style=request.param)
    return process(scene, tmp_path_factory.mktemp(request.param))


def test_written_text_is_kept_without_extra_frames_or_figure(lesson: Result) -> None:
    """3.1-3.4: light and dark board, noise, 20% brightness drift."""
    check_lesson(lesson, EXPECTED_FRAMES)


def test_frame_records_follow_the_contract(lesson: Result) -> None:
    times = [f.t for f in lesson.frames]
    assert times == sorted(times)
    assert [f.from_ for f in lesson.frames] == [0.0, *times[:-1]]
    assert all(not f.occluded_zones for f in lesson.frames)
    for frame in lesson.frames:
        assert frame.writes == sorted(frame.writes)
        assert all(0 <= time <= frame.t for time in frame.writes)
    assert "before_erase" in lesson.reasons()
    saved = sorted(p.name for p in (lesson.folder / "frames").iterdir())
    assert saved == [f"{f.id}.jpg" for f in lesson.frames]


def test_motionless_figure_marks_occluded_zones(tmp_path: Path) -> None:
    """3.5"""
    block = synth.Block("visible part", 20, 60, 10, 30)
    scene = synth.Scene(90, [block], walker=False, standing=(430, 560))

    result = process(scene, tmp_path)

    assert recall(result, block) >= 0.9
    for frame in result.frames:
        assert {"r0c2", "r1c2", "r2c2"} <= set(frame.occluded_zones), frame.occluded_zones
        assert "r1c0" not in frame.occluded_zones


@pytest.mark.parametrize("style", ["light", "dark"])
def test_empty_board_gives_no_text_frames(tmp_path: Path, style: str) -> None:
    """3b.3"""
    result = process(synth.Scene(720, style=style), tmp_path)

    assert not {"written", "before_erase"} & set(result.reasons()), result.reasons()
    assert result.frames[-1].t >= 700


def test_two_boards_are_told_apart(tmp_path: Path) -> None:
    """3.7"""
    first = synth.Block("left board", 60, 80, 15, 40)
    second = synth.Block("right board", 200, 200, 80, 105, board=1)
    scene = synth.Scene(180, [first, second], boards=synth.TWO_BOARDS)

    result = process(scene, tmp_path)

    assert {f.board for f in result.frames} == {"b1", "b2"}
    assert recall(result, first) >= 0.9
    assert recall(result, second) >= 0.9
    assert recall(result, replace(first, board=1)) < 0.5
    assert recall(result, replace(second, board=0)) < 0.5


HARD = [
    synth.Block("old line one", 30, 60, 15, 40, erased=200),
    synth.Block("pale red note", 300, 130, 55, 80, erased=200, color="red"),
    synth.Block("old line two", 60, 230, 90, 115, erased=200, color="blue"),
    # the whole content is replaced at once
    synth.Block("new line three", 40, 90, 200, 200),
    synth.Block("another red one", 280, 180, 200, 200, color="red"),
    synth.Block("and a fourth", 100, 270, 200, 200),
]


@pytest.mark.parametrize("style", ["light", "dark"])
def test_smudges_pale_ink_sponge_and_instant_replacement(tmp_path: Path, style: str) -> None:
    """3.9"""
    moves = ((0, 480, 20), (130, 480, 240), (260, 250, 20))
    scene = synth.Scene(330, HARD, style=style, smudges=True, sponge_moves=moves)

    result = process(scene, tmp_path)

    for block in HARD:
        assert recall(result, block) >= 0.9, block.text
    # three records, the wipe and the state after it: nothing for the sponge or smudges
    assert len(result.frames) <= 5, list(zip(result.reasons(), [f.t for f in result.frames]))
    erased = [result.image(f) for f in result.frames if f.reason == "before_erase"]
    assert erased, result.reasons()
    for block in HARD[:3]:
        strokes = block.strokes()
        assert max(ink_of(image)[strokes].mean() for image in erased) >= 0.7, block.text


def test_small_note_written_where_other_text_was_wiped_is_kept(tmp_path: Path) -> None:
    old = synth.Block("MMMMMMMM MMMM", 40, 160, 10, 40, erased=90)
    note = synth.Block("n=3", 60, 160, 110, 120, erased=200, color="red")
    scene = synth.Scene(260, [old, note])

    result = process(scene, tmp_path)

    assert recall(result, old) >= 0.9
    assert recall(result, note) >= 0.9


@pytest.mark.parametrize("style", ["light", "dark"])
def test_block_written_in_three_parts_gives_one_frame(tmp_path: Path, style: str) -> None:
    """3b.4: one board line extended three times, with pauses in between."""
    starts = (30, 120, 210)
    parts = [
        synth.Block("first part,", 20, 100, starts[0], 45),
        synth.Block("then second,", 200, 100, starts[1], 135, color="blue"),
        synth.Block("and third", 390, 100, starts[2], 225),
    ]

    result = process(synth.Scene(300, parts, style=style), tmp_path)

    assert len(result.frames) == 1, list(zip(result.reasons(), [f.t for f in result.frames]))
    assert all(recall(result, part) >= 0.9 for part in parts)
    writes = result.frames[0].writes
    assert len(writes) == 3, writes
    assert all(abs(time - start) <= 10 for time, start in zip(writes, starts)), writes


@pytest.mark.parametrize("style", ["light", "dark"])
def test_text_replaced_in_place_is_kept_in_both_versions(tmp_path: Path, style: str) -> None:
    """3b.5"""
    old = synth.Block("S = a + b + c", 80, 140, 20, 45, erased=150)
    new = synth.Block("P = x * y * z", 80, 140, 153, 180)

    result = process(synth.Scene(260, [old, new], style=style), tmp_path)

    assert recall(result, old) >= 0.9
    assert recall(result, new) >= 0.9
    assert len(result.frames) == 2, list(zip(result.reasons(), [f.t for f in result.frames]))
    assert result.frames[0].reason == "before_erase"


def test_project_config_is_accepted() -> None:
    section = load_config(CONFIG).model_extra["frames"]
    assert step.Settings.model_validate(section).sample_seconds == 3


class BoldBlock(synth.Block):
    """Large handwriting that stays readable on a board only 150 pixels wide."""

    def draw(self, canvas: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
        if text:
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(canvas, text, (self.x, self.y), font, 2.0, color, 4, cv2.LINE_AA)


SMALL_BOARD = [[[240, 100], [390, 100], [390, 180], [240, 180]]]


def test_small_board_keeps_every_state(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """3v.1 and the narrow board warning."""
    blocks = [
        BoldBlock("ALPHA 123", 40, 90, 10, 30, erased=100),
        BoldBlock("sum x = 7", 60, 180, 110, 130, erased=200),
        BoldBlock("END OF IT", 40, 260, 210, 230),
    ]
    scene = synth.Scene(300, blocks, boards=SMALL_BOARD, walker=False)

    result = process(scene, tmp_path)

    for block in blocks:
        assert recall(result, block) >= 0.9, block.text
    assert len(result.frames) == 3, list(zip(result.reasons(), [f.t for f in result.frames]))
    assert "снимайте крупнее" in capsys.readouterr().err


def dotted_board(samples: int, tmp_path: Path) -> step.BoardTrack:
    """A board whose strokes are all too small to be kept in the state."""
    settings = step.load_settings(Context(tmp_path, None, load_config(CONFIG)))
    settings = settings.model_copy(update={"min_component_pixels": 100})  # dots are specks
    corners = [[0, 0], [640, 0], [640, 360], [0, 360]]
    track = step.BoardTrack("b1", corners, settings, tmp_path)
    image = np.full((360, 640, 3), 232, np.uint8)
    for x in range(60, 580, 20):
        image[180:183, x : x + 3] = 40
    for _ in range(samples):
        track.add_flat(image)
    track.finish()
    return track


def test_strokes_that_leave_no_state_are_reported(tmp_path: Path) -> None:
    """3v.2: nothing is lost silently."""
    track = dotted_board(30, tmp_path)

    assert not any(track.state_at(i).any() for i in range(30))
    assert track.silent == [(0, 29)]


def test_short_gap_in_the_state_is_not_reported(tmp_path: Path) -> None:
    assert dotted_board(10, tmp_path).silent == []


def test_readable_board_is_not_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    block = synth.Block("plain readable text", 40, 150, 10, 30)

    process(synth.Scene(150, [block]), tmp_path)

    assert "Предупреждение" not in capsys.readouterr().err
