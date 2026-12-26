from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True, serialize_by_alias=True)


Point = Annotated[list[float], Field(min_length=2, max_length=2)]
Zone = Annotated[str, Field(pattern=r"^r\d+c\d+$")]


class Meta(Contract):
    video: str
    external_audio: str | None
    subject: str
    duration: float = Field(gt=0)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    fps: float = Field(gt=0)


class Board(Contract):
    id: str
    corners: list[Point] = Field(min_length=4, max_length=4)


class Region(Contract):
    boards: list[Board] = Field(min_length=1)


class Sync(Contract):
    source: Literal["video", "external"]
    offset: float
    drift: float
    confidence: float


class Word(Contract):
    w: str
    start: float
    end: float


class Segment(Contract):
    start: float
    end: float
    text: str
    words: list[Word]


class Transcript(Contract):
    model: str
    segments: list[Segment]


class Frame(Contract):
    id: str
    board: str
    t: float
    from_: float = Field(alias="from")
    reason: Literal["written", "before_erase", "control"]
    zones: list[Zone]
    occluded_zones: list[Zone]
    writes: list[float] = []
    file: str


class Frames(Contract):
    frames: list[Frame]


class Issue(Contract):
    type: Literal["unreadable", "inaudible", "mismatch", "occluded", "failed", "corrected"]
    minor: bool = False
    t: float
    t_end: float | None
    frame: str | None
    where: str
    variants: list[str]
    board: str | None
    speech: str | None


class Block(Contract):
    frame: str
    t: float
    from_: float = Field(alias="from")
    title: str
    board_md: str
    speech_md: str
    issues: list[Issue]
    board_lines: list[str] = []


class Blocks(Contract):
    model: str
    requests: int = Field(ge=0)
    blocks: list[Block]


class Chapter(Contract):
    model: str
    finish: str | None
    cost: float | None
    text: str
