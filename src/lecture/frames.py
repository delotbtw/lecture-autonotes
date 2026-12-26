"""Frames step: the smallest set of board images that keeps everything written on it.

The video is decoded once. For every sample each board is rectified and turned into two
maps: stroke contrast and occluders (a person, a sponge). A sliding median over the
unoccluded samples gives the board state; events in the state series propose candidate
frames. Only candidates whose text is not on another kept frame survive. Saved images
are medians of the least occluded samples that show the same text.
"""

import subprocess
import tempfile
import zlib
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from lecture import audio, storage
from lecture.config import Context
from lecture.errors import LectureError
from lecture.models import Frame, Frames, Region

Reason = Literal["written", "before_erase", "control"]


class Settings(BaseModel):
    """`[frames]` section of config.toml. Pixel counts refer to the processing width."""

    model_config = ConfigDict(extra="forbid")

    sample_seconds: float = Field(3.0, gt=0)
    median_samples: int = Field(9, ge=1)
    min_visible_samples: int = Field(3, ge=1)
    grid_rows: int = Field(3, ge=1)
    grid_cols: int = Field(4, ge=1)
    settle_seconds: float = 15.0
    merge_seconds: float = 15.0
    control_seconds: float = Field(300.0, gt=0)
    confirm_samples: int = Field(2, ge=1)

    process_width: int = Field(640, ge=64)
    min_process_width: int = Field(320, ge=64)
    silent_samples: int = Field(20, ge=1)
    silent_min_pixels: int = Field(150, ge=1)
    board_polarity: Literal["auto", "light", "dark"] = "auto"
    light_board_level: int = 110
    border_fraction: float = 0.012
    ink_contrast_light: float = 0.08
    ink_contrast_dark: float = 0.25
    ink_kernel_fraction: float = 0.025
    min_component_pixels: int = 12
    sharp_kernel_fraction: float = 0.014
    sharp_ratio: float = Field(0.75, ge=0, le=1)
    solid_kernel_fraction: float = 0.014
    edge_fraction: float = 0.04

    occluder_contrast_light: float = 0.25
    occluder_contrast_dark: float = 0.28
    motion_contrast: float = 0.12
    occluder_kernel_fraction: float = 0.028
    occluder_margin_fraction: float = 0.02

    tolerance_pixels: int = Field(2, ge=0)
    noise_pixels: int = 15
    write_min_pixels: int = Field(50, ge=1)
    erase_min_pixels: int = Field(50, ge=1)
    occluded_fraction: float = 0.2

    presence_ratio: float = Field(0.55, gt=0, le=1)
    lost_samples: int = Field(3, ge=1)
    text_min_pixels: int = Field(30, ge=1)
    text_gap_fraction: float = 0.012
    wipe_seconds: float = Field(60.0, gt=0)
    wipe_residue_share: float = Field(0.2, ge=0, le=1)

    composite_samples: int = Field(5, ge=1)
    obstructed_fraction: float = Field(0.05, ge=0, le=1)
    jpeg_quality: int = Field(95, ge=50, le=100)


def load_settings(ctx: Context) -> Settings:
    try:
        return Settings.model_validate((ctx.config.model_extra or {}).get("frames", {}))
    except ValidationError as error:
        names = ", ".join(str(e["loc"][0]) for e in error.errors() if e["loc"])
        raise LectureError(f"Неверные настройки в секции [frames]: {names}.") from error


def pack(mask: np.ndarray) -> bytes:
    return zlib.compress(np.packbits(mask).tobytes(), 1)


def unpack(data: bytes, shape: tuple[int, int]) -> np.ndarray:
    bits = np.frombuffer(zlib.decompress(data), dtype=np.uint8)
    return np.unpackbits(bits, count=shape[0] * shape[1]).reshape(shape).astype(bool)


def square(size: int) -> np.ndarray:
    return np.ones((size, size), np.uint8)


def odd(value: float) -> int:
    return max(3, int(round(value)) | 1)


def drop_specks(mask: np.ndarray, min_pixels: int) -> np.ndarray:
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= min_pixels
    keep[0] = False
    return keep[labels] if count > 1 else np.zeros_like(mask, dtype=bool)


def edge_pieces(mask: np.ndarray, band: int) -> np.ndarray:
    """Components that lie wholly in the outer band: the board's rail and its shadow."""
    _, labels = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
    inner = np.unique(labels[band:-band, band:-band])
    return mask & ~np.isin(labels, inner)


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    if radius <= 0:
        return mask
    return cv2.dilate(mask.astype(np.uint8), square(2 * radius + 1)).astype(bool)


def missing(content: np.ndarray, other: np.ndarray, settings: Settings) -> np.ndarray:
    """Strokes of `content` that `other` does not have, ignoring edge jitter and specks."""
    difference = content & ~dilate(other, settings.tolerance_pixels)
    return drop_specks(difference, settings.min_component_pixels)


def largest_group(mask: np.ndarray, settings: Settings, gap: int) -> np.ndarray:
    """The largest group of nearby strokes; scattered noise does not add up."""
    mask = drop_specks(mask, settings.min_component_pixels)
    if not mask.any():
        return mask
    _, labels = cv2.connectedComponents(dilate(mask, gap).astype(np.uint8), connectivity=8)
    return mask & (labels == np.bincount(labels[mask]).argmax())


def text_size(mask: np.ndarray, settings: Settings, gap: int) -> int:
    return int(largest_group(mask, settings, gap).sum())


# Contrast maps are stored as bytes in which this value is the ink threshold.
INK_LEVEL = 100


class BoardTrack:
    """Per-sample masks and the voted state of one board."""

    def __init__(self, board_id: str, corners: list[list[float]], settings: Settings, temp: Path):
        points = np.array(corners, dtype=np.float32)
        top, right, bottom, left = (
            float(np.linalg.norm(points[i] - points[(i + 1) % 4])) for i in range(4)
        )
        self.id = board_id
        self.settings = settings
        self.size = (max(8, round(max(top, bottom))), max(8, round(max(left, right))))
        width, height = self.size
        target = np.array([[0, 0], [width, 0], [width, height], [0, height]], dtype=np.float32)
        self.transform = cv2.getPerspectiveTransform(points, target)
        # A board small in the video is enlarged: its strokes would break into specks.
        self.narrow = width < settings.min_process_width
        scale = max(min(width, settings.process_width), settings.min_process_width) / width
        self.shape = (max(8, round(height * scale)), max(8, round(width * scale)))
        self.directory = temp / board_id
        self.directory.mkdir()
        self.light: bool | None = None
        self.previous: np.ndarray | None = None
        self.gap = max(1, round(self.shape[1] * settings.text_gap_fraction))
        self.masks: list[bytes] = []
        self.hidden: list[bytes] = []
        self.states: list[bytes] = []
        self.levels: list[bytes] = []
        self.fresh: list[bytes] = []
        self.window: deque[tuple[np.ndarray, np.ndarray]] = deque()
        self.silent: list[tuple[int, int]] = []  # runs of samples whose strokes left no state
        self.silent_run: list[int] = []
        self.level = np.zeros(self.shape, dtype=np.uint8)
        self.nearby: dict[int, np.ndarray] = {}  # flattened, filled when frames are compared

    def add(self, image: np.ndarray) -> None:
        flat = cv2.warpPerspective(image, self.transform, self.size, flags=cv2.INTER_LINEAR)
        self.add_flat(flat)

    def add_flat(self, flat: np.ndarray) -> None:
        """Take the next sample of the already rectified board."""
        settings = self.settings
        index = len(self.masks)
        quality = [cv2.IMWRITE_JPEG_QUALITY, settings.jpeg_quality]
        if not cv2.imwrite(str(self.directory / f"{index}.jpg"), flat, quality):
            raise LectureError("Не удалось записать временный кадр. Проверьте свободное место.")
        interpolation = cv2.INTER_CUBIC if self.narrow else cv2.INTER_AREA
        small = cv2.resize(flat, self.shape[::-1], interpolation=interpolation)
        level, occluder = self.analyse(cv2.GaussianBlur(small, (3, 3), 0))
        self.masks.append(pack(level >= INK_LEVEL))
        self.hidden.append(pack(occluder))
        self.window.append((level, ~occluder))
        if index >= settings.median_samples // 2:
            self.vote()

    def finish(self) -> None:
        while len(self.states) < len(self.masks):
            self.vote()
        self.end_silent_run()

    def watch_silence(self, state: np.ndarray) -> None:
        """Note samples that show strokes on the open board while its state has no text."""
        settings = self.settings
        index = len(self.states)
        visible = self.visible(index)
        strokes = int((self.mask(index) & visible).sum())
        if strokes >= settings.silent_min_pixels:
            if text_size(state, settings, self.gap) < settings.text_min_pixels:
                self.silent_run.append(index)
            else:
                self.end_silent_run()
        elif (~visible).mean() <= settings.occluded_fraction:  # a hidden board tells nothing
            self.end_silent_run()

    def end_silent_run(self) -> None:
        if len(self.silent_run) >= self.settings.silent_samples:
            self.silent.append((self.silent_run[0], self.silent_run[-1]))
        self.silent_run = []

    def vote(self) -> None:
        """Append the state of the oldest sample that does not have one yet."""
        half = self.settings.median_samples // 2
        newest = len(self.masks) - 1
        first = newest - len(self.window) + 1
        while first < len(self.states) - half:
            self.window.popleft()
            first += 1
        levels = np.stack([level for level, _ in self.window])
        seen = np.stack([visible for _, visible in self.window])
        count = seen.sum(axis=0)
        enough = count >= min(self.settings.min_visible_samples, len(self.window))
        # Lower median of the visible samples: hidden ones are sorted to the end.
        ordered = np.sort(np.where(seen, levels, 255), axis=0)
        median = np.take_along_axis(ordered, np.maximum(count - 1, 0)[None] // 2, axis=0)[0]
        # Pixels hidden for most of the window keep what was last seen there.
        self.level = np.where(enough, median, self.level)
        state = drop_specks(self.level >= INK_LEVEL, self.settings.min_component_pixels)
        self.watch_silence(state)
        self.states.append(pack(state))
        self.fresh.append(pack(enough))
        self.levels.append(zlib.compress(self.level.tobytes(), 1))

    def contrast(self, small: np.ndarray, kernel_fraction: float) -> np.ndarray:
        """Stroke contrast against the local background, in units of the ink threshold."""
        settings = self.settings
        kernel = square(odd(self.shape[1] * kernel_fraction))
        pixels = small.astype(np.float32)
        if self.light:
            background = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel).astype(np.float32)
            contrast = (background - pixels) / np.maximum(background, 60.0)
            return contrast.max(axis=2) / settings.ink_contrast_light
        background = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel).astype(np.float32)
        contrast = (pixels - background) / np.maximum(background, 80.0)
        return contrast.max(axis=2) / settings.ink_contrast_dark

    def analyse(self, small: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        settings = self.settings
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        if self.light is None:
            self.light = (
                settings.board_polarity == "light"
                if settings.board_polarity != "auto"
                else float(np.median(gray)) > settings.light_board_level
            )
        width = self.shape[1]
        pixels = small.astype(np.float32)
        if self.light:
            level = np.percentile(pixels.reshape(-1, 3), 75, axis=0)
            floor, threshold = 60.0, settings.occluder_contrast_light
        else:
            level = np.percentile(pixels.reshape(-1, 3), 25, axis=0)
            floor, threshold = 50.0, settings.occluder_contrast_dark
        strength = self.contrast(small, settings.ink_kernel_fraction)
        # A marker stroke stands out against a small neighbourhood too, a wiping smear does not.
        narrow = self.contrast(small, settings.sharp_kernel_fraction)
        strength[narrow < settings.sharp_ratio * strength] = 0
        strength = np.clip(strength * INK_LEVEL, 0, 255).astype(np.uint8)
        border = max(1, round(width * settings.border_fraction))
        strength[:border], strength[-border:] = 0, 0
        strength[:, :border], strength[:, -border:] = 0, 0
        # Strokes are thin: a solid patch is a sponge or a smear left by wiping.
        thick = square(odd(width * settings.solid_kernel_fraction))
        patches = cv2.morphologyEx((strength >= INK_LEVEL).astype(np.uint8), cv2.MORPH_OPEN, thick)
        strength[dilate(patches.astype(bool), 1)] = 0
        band = max(1, round(width * settings.edge_fraction))
        strength[edge_pieces(strength >= INK_LEVEL, band)] = 0

        # Strokes are thin; anything that survives a wide opening is a body or a sponge.
        wide = square(odd(width * settings.occluder_kernel_fraction))
        scale = np.maximum(level, floor).astype(np.float32)
        solid = (np.abs(pixels - level.astype(np.float32)) / scale).max(axis=2) > threshold
        occluder = cv2.morphologyEx(solid.astype(np.uint8), cv2.MORPH_OPEN, wide)
        brightness = float(np.median(gray))
        normalised = gray.astype(np.float32) / max(brightness, floor)
        if self.previous is not None:
            moved = np.abs(normalised - self.previous) > settings.motion_contrast
            occluder |= cv2.morphologyEx(moved.astype(np.uint8), cv2.MORPH_OPEN, wide)
        self.previous = normalised
        margin = max(1, round(width * settings.occluder_margin_fraction))
        return strength, dilate(occluder.astype(bool), margin)

    def mask(self, index: int) -> np.ndarray:
        return unpack(self.masks[index], self.shape)

    def visible(self, index: int) -> np.ndarray:
        return ~unpack(self.hidden[index], self.shape)

    def state_at(self, index: int) -> np.ndarray:
        return unpack(self.states[index], self.shape)

    def level_at(self, index: int) -> np.ndarray:
        data = zlib.decompress(self.levels[index])
        return np.frombuffer(data, dtype=np.uint8).reshape(self.shape)

    def lacking(self, content: np.ndarray, level: np.ndarray, index: int) -> np.ndarray:
        """Strokes of `content` (contrast `level`) that the state at `index` does not show."""
        pixels = np.flatnonzero(content)
        result = np.zeros(content.size, dtype=bool)
        result[pixels] = self.faded(pixels, self.settings.presence_ratio * level.flat[pixels], index)
        return result.reshape(content.shape)

    def faded(self, pixels: np.ndarray, limits: np.ndarray, index: int) -> np.ndarray:
        """Which of the flat `pixels` have less contrast than `limits` around them at `index`."""
        nearby = self.nearby.get(index)
        if nearby is None:
            radius = 2 * self.settings.tolerance_pixels + 1
            nearby = cv2.dilate(self.level_at(index), square(radius)).ravel()
            self.nearby[index] = nearby
        return nearby[pixels] < limits

    def image(self, index: int) -> np.ndarray:
        image = cv2.imread(str(self.directory / f"{index}.jpg"), cv2.IMREAD_COLOR)
        if image is None:
            raise LectureError("Не удалось прочитать временный кадр.")
        return image

    def zone_slices(self) -> dict[str, tuple[slice, slice]]:
        rows = np.linspace(0, self.shape[0], self.settings.grid_rows + 1).astype(int)
        cols = np.linspace(0, self.shape[1], self.settings.grid_cols + 1).astype(int)
        return {
            f"r{r}c{c}": (slice(rows[r], rows[r + 1]), slice(cols[c], cols[c + 1]))
            for r in range(self.settings.grid_rows)
            for c in range(self.settings.grid_cols)
        }


@dataclass
class Event:
    reason: Reason
    index: int  # sample that shows the content
    found: int  # sample at which the event was detected
    zones: set[str]
    final: bool = False


@dataclass
class ZoneState:
    peak_clean: int = 0  # last sample with nothing lost
    peak_ok: int = 0  # last sample with less than an erasure lost
    losing: int = 0
    quiet: int = 0


def widen(area: tuple[slice, slice], shape: tuple[int, int]) -> tuple[slice, slice]:
    """Grow a zone by half of its size in every direction."""
    rows, cols = (
        slice(max(0, part.start - half), min(limit, part.stop + half))
        for part, limit in zip(area, shape)
        for half in [(part.stop - part.start) // 2]
    )
    return rows, cols


def find_events(track: BoardTrack) -> list[Event]:
    """`written` when new strokes settle, `before_erase` when old strokes disappear."""
    settings = track.settings
    zones = track.zone_slices()
    states = {name: ZoneState() for name in zones}
    peak = np.zeros(track.shape, dtype=bool)  # everything seen since the last erasure
    recorded = np.zeros(track.shape, dtype=bool)  # content already given a `written` event
    previous = np.zeros(track.shape, dtype=bool)
    settle = max(1, round(settings.settle_seconds / settings.sample_seconds))
    events: list[Event] = []

    for i in range(len(track.states)):
        state = track.state_at(i)
        lost = missing(peak, state, settings)
        added = missing(state, recorded, settings)
        step = missing(state, previous, settings) | missing(previous, state, settings)
        for name, area in zones.items():
            zone = states[name]
            gone = int(lost[area].sum())
            if gone >= settings.erase_min_pixels:
                zone.losing += 1
                if zone.losing >= settings.confirm_samples:
                    # A slow wipe loses a few strokes before the threshold is reached.
                    recent = zone.peak_ok - zone.peak_clean <= settle
                    index = zone.peak_clean if recent else zone.peak_ok
                    events.append(Event("before_erase", index, i, {name}))
                    peak[area] = state[area]
                    recorded[area] &= state[area]
                    zone.peak_clean = zone.peak_ok = i
                    zone.losing = 0
                    zone.quiet = 0
                continue
            zone.losing = 0
            zone.peak_ok = i
            if gone <= settings.noise_pixels:
                zone.peak_clean = i
            peak[area] |= state[area] & previous[area]
            # A line often runs into the next zone: wait until the surroundings settle too.
            busy = step[widen(area, track.shape)].sum() >= settings.write_min_pixels // 2
            zone.quiet = 0 if busy else zone.quiet + 1
            if zone.quiet >= settle and added[area].sum() >= settings.write_min_pixels:
                events.append(Event("written", i, i, {name}))
                recorded[area] = state[area]
        previous = state
    return events


def merge_events(track: BoardTrack, events: list[Event]) -> list[Event]:
    """Join events of different zones that happen within `merge_seconds`."""
    settings = track.settings
    slices = track.zone_slices()
    reach = settings.merge_seconds / settings.sample_seconds
    merged: list[Event] = []
    for reason in ("written", "before_erase"):
        group: list[Event] = []
        for event in sorted((e for e in events if e.reason == reason), key=lambda e: e.found):
            if group:
                joint = group[-1]
                if event.found - group[0].found <= reach:
                    if reason == "written":
                        group[-1] = replace(
                            joint,
                            index=max(joint.index, event.index),
                            found=event.found,
                            zones=joint.zones | event.zones,
                        )
                        continue
                    early, late = sorted((joint, event), key=lambda e: e.index)
                    content = track.state_at(early.index)
                    lost = missing(track.state_at(late.index), content, settings)
                    if all(lost[slices[z]].sum() < settings.erase_min_pixels for z in late.zones):
                        group[-1] = replace(early, zones=joint.zones | event.zones)
                        continue
                merged.extend(group)
                group = []
            group.append(event)
        merged.extend(group)
    return sorted(merged, key=lambda e: (e.index, e.found))


@dataclass(eq=False)  # shots are compared by identity: their arrays have no truth value
class Shot:
    event: Event
    track: BoardTrack = field(kw_only=True)
    content: np.ndarray = field(init=False)
    level: np.ndarray = field(init=False)
    samples: list[int] = field(default_factory=list)
    seen: np.ndarray = field(init=False)
    writes: list[float] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Strokes held over from before the board was hidden may be long gone: they are
        # left to the candidates that actually saw them.
        fresh = unpack(self.track.fresh[self.event.index], self.track.shape)
        self.content = self.track.state_at(self.event.index) & fresh
        self.level = self.track.level_at(self.event.index)

    def size(self, mask: np.ndarray) -> int:
        return text_size(mask, self.track.settings, self.track.gap)


def mid_wipe(earlier: Shot, shot: Shot) -> bool:
    """Whether the shot was taken while the board `earlier` shows was being wiped.

    Text of `earlier` was still there shortly before the shot, and more of the shot
    disappears shortly after it.
    """
    track = shot.track
    settings = track.settings
    reach = round(settings.wipe_seconds / settings.sample_seconds)
    start, index = earlier.event.index, shot.event.index
    if start >= index:
        return False
    wiped = track.lacking(earlier.content, earlier.level, index)
    before = track.lacking(earlier.content, earlier.level, max(start, index - reach))
    if 2 * (wiped & ~before).sum() < wiped.sum() or shot.size(wiped) < settings.text_min_pixels:
        return False
    after = track.lacking(shot.content, shot.level, min(len(track.states) - 1, index + reach))
    return shot.size(after) >= settings.text_min_pixels


def covers(other: Shot, shot: Shot) -> bool:
    """Whether `other` shows all text of `shot` and it was never erased in between.

    A frame taken mid-wipe is also covered when only a small share of it, the smears,
    is not on the frame before the wipe.
    """
    track = shot.track
    settings = track.settings
    limit = settings.text_min_pixels
    wiping = mid_wipe(other, shot)
    unmatched = track.lacking(shot.content, shot.level, other.event.index)
    if not wiping and shot.size(unmatched) >= limit:
        return False
    first, last = sorted((shot.event.index, other.event.index))
    run = np.zeros(track.shape, dtype=np.int32)
    for index in range(first, last + 1):
        gone = track.lacking(shot.content, shot.level, index)
        run = np.where(gone, run + 1, 0)
        # A pale stroke that flickers is missing for a sample or two, an erased one for good.
        if wiping:
            unmatched |= run >= settings.lost_samples
        elif (run == settings.lost_samples).any():
            if shot.size(run >= settings.lost_samples) >= limit:
                return False
    if wiping:
        return unmatched.sum() <= settings.wipe_residue_share * shot.content.sum()
    return True


def shown(other: Shot, shot: Shot) -> np.ndarray:
    """Strokes of `shot` that `other` also shows and that were never erased in between."""
    track = shot.track
    # Only the pixels of the shot are followed: this is called for very many pairs.
    pixels = np.flatnonzero(shot.content)
    limits = track.settings.presence_ratio * shot.level.flat[pixels]
    gone = track.faded(pixels, limits, other.event.index)
    first, last = sorted((shot.event.index, other.event.index))
    run = np.zeros(pixels.size, dtype=np.int32)
    for index in range(first, last + 1):
        run = (run + 1) * track.faded(pixels, limits, index)
        gone |= run >= track.settings.lost_samples
    result = np.zeros(shot.content.size, dtype=bool)
    result[pixels[~gone]] = True
    return result.reshape(track.shape)


def obstructed(shot: Shot) -> bool:
    """Whether the saved image of the shot would still have someone in front of the board."""
    if not shot.samples:
        pick_samples(shot)
    return (~shot.seen).mean() > shot.track.settings.obstructed_fraction


def unobstruct(kept: list[Shot], shots: list[Shot]) -> list[Shot]:
    """Replace an obstructed frame when unobstructed ones together have all of its text."""
    for shot in sorted(kept, key=lambda s: int(s.content.sum())):
        if shot.event.final or not obstructed(shot):
            continue
        need = shot.content.copy()
        for other in kept:
            if other is not shot:
                need &= ~shown(other, shot)
        parts = {s: shown(s, shot) for s in shots if s not in kept} if need.any() else {}
        added: list[Shot] = []
        while shot.size(need) >= shot.track.settings.text_min_pixels:
            useful = sorted(parts, key=lambda s: -int((need & parts[s]).sum()))
            best = next((s for s in useful if (need & parts[s]).any() and not obstructed(s)), None)
            if best is None:
                break
            need &= ~parts.pop(best)
            added.append(best)
        if shot.size(need) < shot.track.settings.text_min_pixels:
            kept = [s for s in kept if s is not shot] + added
    return sorted(kept, key=lambda s: s.event.index)


def final_states(shots: list[Shot]) -> list[Shot]:
    """Keep the fullest states: a shot goes if another kept one has all of its text."""
    limit = shots[0].track.settings.text_min_pixels
    order = sorted(
        shots,
        key=lambda s: (not s.event.final, -int(s.content.sum()), -s.event.index),
    )
    kept: list[Shot] = []
    for shot in order:
        if not shot.event.final and shot.size(shot.content) < limit:
            continue
        if any(covers(other, shot) for other in kept):
            continue
        kept.append(shot)
    for shot in sorted(kept, key=lambda s: int(s.content.sum())):
        if not shot.event.final and any(covers(o, shot) for o in kept if o is not shot):
            kept.remove(shot)
    return sorted(kept, key=lambda s: s.event.index)


def stable_range(shot: Shot) -> range:
    """Samples around the shot during which the text of the board did not change."""
    track, index = shot.track, shot.event.index

    def same(j: int) -> bool:
        if shot.size(track.lacking(shot.content, shot.level, j)) >= track.settings.text_min_pixels:
            return False
        added = track.lacking(track.state_at(j), track.level_at(j), index)
        return shot.size(added) < track.settings.text_min_pixels

    first = last = index
    while first > 0 and same(first - 1):
        first -= 1
    while last + 1 < len(track.states) and same(last + 1):
        last += 1
    return range(first, last + 1)


def pick_samples(shot: Shot) -> None:
    """Choose the least obstructed samples of the whole stable range."""
    track = shot.track
    settings = track.settings
    tolerance = settings.tolerance_pixels
    scores: dict[int, int] = {}
    for j in stable_range(shot):
        visible = track.visible(j)
        lacking = shot.content & visible & ~dilate(track.mask(j), tolerance)
        hidden_text = shot.content & ~visible
        # Covered text matters most, then missing strokes, then any other obstruction.
        scores[j] = int(20 * hidden_text.sum() + 10 * lacking.sum() + (~visible).sum())
    ranked = sorted(scores, key=lambda j: (scores[j], abs(j - shot.event.index)))
    shot.samples = ranked[: settings.composite_samples]
    seen = np.logical_or.reduce([track.visible(j) for j in shot.samples])
    for j in ranked:  # add whatever is still hidden on all chosen samples
        new = track.visible(j) & ~seen
        if new[shot.content].any() or new.sum() > 0.02 * new.size:
            shot.samples.append(j)
            seen |= new
    shot.seen = seen


def compose(shot: Shot) -> np.ndarray:
    """Per-pixel median over the samples where the pixel is not occluded."""
    track = shot.track
    images = [track.image(j) for j in shot.samples]
    height, width = images[0].shape[:2]
    masks = [
        cv2.resize(
            track.visible(j).astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
        ).astype(bool)
        for j in shot.samples
    ]
    # Fill hidden pixels from the best sample that shows them.
    base = images[0].copy()
    filled = masks[0].copy()
    for image, mask in zip(images[1:], masks[1:]):
        new = mask & ~filled
        base[new] = image[new]
        filled |= new
    stack = np.stack([np.where(mask[..., None], image, base) for image, mask in zip(images, masks)])
    middle = len(stack) // 2
    return np.partition(stack, middle, axis=0)[middle]


def appearance(track: BoardTrack, index: int, new: np.ndarray) -> int:
    """Sample at which the strokes `new`, on the board at `index`, started to show up.

    It is the one right after the last sample that clearly showed the place still empty.
    Unvoted samples are used: the voted state lags when the text was partly hidden.
    """
    for j in range(index, -1, -1):
        visible = new & track.visible(j)
        if visible.sum() < 0.8 * new.sum():
            continue  # too much is hidden to tell that the place was empty
        shown = visible & dilate(track.mask(j), track.settings.tolerance_pixels)
        if shown.sum() < 0.1 * visible.sum():
            return min(j + 1, index)
    return 0


def write_samples(track: BoardTrack, events: list[Event]) -> list[tuple[int, int]]:
    """(sample of the event, sample where its text appeared) for every `written` event."""
    result = []
    done: list[Event] = []
    reach = round(track.settings.merge_seconds / track.settings.sample_seconds)
    recorded = np.zeros(track.shape, dtype=np.uint8)
    previous = 0
    for event in sorted((e for e in events if e.reason == "written"), key=lambda e: e.index):
        level = track.level_at(event.index)
        area = np.zeros(track.shape, dtype=bool)
        for name, zone in track.zone_slices().items():
            area[zone] = name in event.zones
        radius = 2 * track.settings.tolerance_pixels + 1
        older = cv2.dilate(track.level_at(previous), square(radius)) if previous else recorded
        new = track.state_at(event.index) & (older < track.settings.presence_ratio * level)
        new = drop_specks(new & area, track.settings.min_component_pixels)
        if new.any():
            # Strokes of a zone that already had an event appeared after that event.
            earlier = [e.index - reach for e in done if e.zones & event.zones]
            started = max(appearance(track, event.index, new), *earlier, 0)
            result.append((event.index, min(started, event.index)))
        done.append(event)
        previous = event.index
    return result


def control_events(track: BoardTrack, events: list[Event]) -> list[Event]:
    """One candidate per `control_seconds` without events."""
    period = max(1, round(track.settings.control_seconds / track.settings.sample_seconds))
    result: list[Event] = []
    last = 0
    for index in sorted({e.index for e in events} | {len(track.states) - 1}):
        while index - last > period:
            last += period
            result.append(Event("control", last, last, set()))
        last = index
    return result


def board_shots(track: BoardTrack) -> list[Shot]:
    events = merge_events(track, find_events(track))
    end = len(track.masks) - 1
    candidates = [e for e in events + control_events(track, events) if e.index < end]
    candidates.append(Event("control", end, end, set(), final=True))
    shots = [Shot(event, track=track) for event in candidates]
    kept = unobstruct(final_states(shots), shots)

    # Every writing time belongs to the first kept frame that has its text.
    for index, started in write_samples(track, events):
        source = Shot(Event("written", index, index, set()), track=track)
        later = [s for s in kept if s.event.index >= index] or kept[-1:]
        owner = next((s for s in later if covers(s, source)), None)
        if owner is None:  # no frame has all of it: take the one that has the most
            owner = max(later, key=lambda s: int(shown(s, source).sum()))
        owner.writes.append(started * track.settings.sample_seconds)

    before = np.zeros(track.shape, dtype=bool)
    previous = -1
    for shot in kept:
        new = drop_specks(shot.content & ~dilate(before, track.settings.tolerance_pixels), 12)
        has_new = shot.size(new) >= track.settings.text_min_pixels
        since = previous * track.settings.sample_seconds
        if has_new and not any(time > since for time in shot.writes):
            # Text too small for a `written` event still gets the time it appeared.
            group = largest_group(new, settings=track.settings, gap=track.gap)
            started = max(appearance(track, shot.event.index, group), previous, 0)
            shot.writes.append(started * track.settings.sample_seconds)
        previous = shot.event.index
        if not has_new:
            shot.event.reason = "control"
        elif shot.event.final:
            shot.event.reason = "written"
        else:
            shot.event.reason = "before_erase"
        shot.event.zones = {n for n, area in track.zone_slices().items() if new[area].any()}
        before = shot.content
        if not shot.samples:
            pick_samples(shot)
    return kept


def occluded_zones(shot: Shot) -> list[str]:
    limit = shot.track.settings.occluded_fraction
    return [n for n, area in shot.track.zone_slices().items() if (~shot.seen[area]).mean() > limit]


def sample_video(ctx: Context, step: float) -> Iterator[np.ndarray]:
    """Yield one BGR frame every `step` seconds without keeping the video in memory."""
    width, height = ctx.meta.width, ctx.meta.height
    command = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(ctx.video_path), "-map", "0:v:0"]
    command += ["-vf", f"fps=1/{step}:round=up,scale={width}:{height}"]
    command += ["-pix_fmt", "bgr24", "-f", "rawvideo", "-"]
    size = width * height * 3
    with tempfile.TemporaryFile() as errors:
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=errors) as process:
            try:
                while len(data := process.stdout.read(size)) == size:
                    yield np.frombuffer(data, dtype=np.uint8).reshape(height, width, 3)
            finally:
                if process.poll() is None and process.stdout.read(1):
                    process.kill()
        if process.returncode != 0:
            raise LectureError(f"Не удалось прочитать видео: {ctx.video_path}")


def save(ctx: Context, shots: list[Shot], step: float) -> None:
    last_time: dict[str, float] = {}
    frames = []
    for number, shot in enumerate(sorted(shots, key=lambda s: (s.event.index, s.track.id)), 1):
        frame_id = f"k{number:03d}"
        file = f"frames/{frame_id}.jpg"
        quality = [cv2.IMWRITE_JPEG_QUALITY, shot.track.settings.jpeg_quality]
        with storage.atomic_path(ctx.lecture_dir / file) as temp:
            if not cv2.imwrite(str(temp), compose(shot), quality):
                raise LectureError(f"Не удалось сохранить кадр {file}.")
        t = min(shot.event.index * step, ctx.meta.duration)
        frames.append(
            Frame(
                id=frame_id,
                board=shot.track.id,
                t=t,
                from_=last_time.get(shot.track.id, 0.0),
                reason=shot.event.reason,
                zones=sorted(shot.event.zones),
                occluded_zones=occluded_zones(shot),
                writes=sorted({min(w, t) for w in shot.writes}),
                file=file,
            )
        )
        last_time[shot.track.id] = t
    storage.write_model(ctx.frames_path, Frames(frames=frames))
    saved = {ctx.lecture_dir / frame.file for frame in frames}
    for old in ctx.frames_dir.glob("k*.jpg"):
        if old not in saved:
            old.unlink()


def run(ctx: Context) -> None:
    settings = load_settings(ctx)
    audio.require_ffmpeg()
    audio.require_file(ctx.video_path)
    region = storage.read_model(ctx.region_path, Region)
    with tempfile.TemporaryDirectory(prefix="lecture-frames-") as temp:
        tracks = [BoardTrack(b.id, b.corners, settings, Path(temp)) for b in region.boards]
        for track in tracks:
            if track.narrow:
                audio.warn(
                    f"доска {track.id} занимает в кадре всего {track.size[0]} пикселей по ширине "
                    f"(меньше {settings.min_process_width}): текст может не прочитаться, "
                    "снимайте крупнее."
                )
        for image in sample_video(ctx, settings.sample_seconds):
            for track in tracks:
                track.add(image)
        if not tracks[0].masks:
            raise LectureError(f"В видео нет кадров: {ctx.video_path}")
        shots = []
        for track in tracks:
            track.finish()
            for first, last in track.silent:
                audio.warn(
                    f"доска {track.id}, {first * settings.sample_seconds:.0f}–"
                    f"{last * settings.sample_seconds:.0f} с: штрихи видны, но текст не выделяется, "
                    "записи могли потеряться. Проверьте видео."
                )
            shots += board_shots(track)
        save(ctx, shots, settings.sample_seconds)
    print(f"[frames] сохранено кадров: {len(shots)}")
