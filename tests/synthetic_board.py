"""Synthetic lecture video with ground truth: boards, writing, erasing, a moving figure."""

import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

FPS = 1
SIZE = (640, 360)
BOARD = (560, 300)  # board canvas: width, height

LIGHT = (232, 234, 236)
DARK = (48, 62, 44)
FIGURE = (70, 45, 60)
INKS = {
    "light": {"black": (45, 40, 40), "blue": (170, 80, 30), "red": (150, 150, 232)},
    "dark": {"black": (225, 228, 230), "blue": (225, 195, 150), "red": (140, 150, 210)},
}

ONE_BOARD = [[[40, 34], [602, 26], [596, 330], [48, 322]]]
TWO_BOARDS = [
    [[14, 60], [312, 54], [310, 300], [18, 306]],
    [[330, 54], [626, 62], [622, 304], [332, 298]],
]


@dataclass
class Block:
    """Text written character by character from `start` to `end`, wiped at `erased`."""

    text: str
    x: int
    y: int
    start: float
    end: float
    erased: float = float("inf")
    color: str = "black"
    board: int = 0

    def shown(self, t: float) -> str:
        if not self.start <= t < self.erased:
            return ""
        share = min(1.0, (t - self.start) / max(self.end - self.start, 1e-9))
        return self.text[: max(1, round(share * len(self.text)))]

    def draw(self, canvas: np.ndarray, text: str, color: tuple[int, int, int]) -> None:
        if text:
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(canvas, text, (self.x, self.y), font, 0.7, color, 2, cv2.LINE_AA)

    def strokes(self) -> np.ndarray:
        """Pixels of the finished block on the board canvas."""
        canvas = np.zeros((BOARD[1], BOARD[0]), np.uint8)
        self.draw(canvas, self.text, 255)
        return canvas > 160


@dataclass
class Scene:
    duration: float
    blocks: list[Block] = field(default_factory=list)
    boards: list[list[list[int]]] = field(default_factory=lambda: ONE_BOARD)
    style: str = "light"
    walker: bool = True
    standing: tuple[int, int] | None = None  # horizontal extent of a motionless figure
    smudges: bool = False
    sponge_moves: tuple[tuple[float, int, int], ...] = ()  # (from time, x, y)
    drift: float = 0.2
    noise: float = 3.0

    def board_canvas(self, board: int, t: float) -> np.ndarray:
        paint = LIGHT if self.style == "light" else DARK
        canvas = np.full((BOARD[1], BOARD[0], 3), paint, np.uint8)
        if self.smudges:
            self.draw_smudges(canvas, t)
        for block in self.blocks:
            if block.board == board:
                block.draw(canvas, block.shown(t), INKS[self.style][block.color])
        if board == 0:
            position = None
            for since, x, y in self.sponge_moves:
                if t >= since:
                    position = (x, y)
            if position:
                x, y = position
                cv2.rectangle(canvas, (x, y), (x + 44, y + 22), (160, 90, 20), -1)
                cv2.rectangle(canvas, (x, y + 24), (x + 44, y + 38), (60, 140, 40), -1)
        return canvas

    def draw_smudges(self, canvas: np.ndarray, t: float) -> None:
        """Faint traces: always some, more after every wipe."""
        rng = np.random.default_rng(7)
        layer = np.zeros(canvas.shape[:2], np.float32)
        wipes = sum(1 for moment in {b.erased for b in self.blocks} if moment <= t)
        for _ in range(12 + 10 * wipes):
            center = (int(rng.integers(30, BOARD[0] - 30)), int(rng.integers(30, BOARD[1] - 30)))
            axes = (int(rng.integers(20, 70)), int(rng.integers(4, 14)))
            cv2.ellipse(layer, center, axes, float(rng.uniform(0, 180)), 0, 360, 1.0, -1)
        layer = cv2.GaussianBlur(layer, (0, 0), 4)
        sign = -1 if self.style == "light" else 1
        canvas[:] = np.clip(canvas + sign * 16 * layer[..., None], 0, 255).astype(np.uint8)

    def frame(self, t: float, rng: np.random.Generator) -> np.ndarray:
        image = np.full((SIZE[1], SIZE[0], 3), (120, 135, 140), np.uint8)
        source = np.float32([[0, 0], [BOARD[0], 0], [BOARD[0], BOARD[1]], [0, BOARD[1]]])
        for number, corners in enumerate(self.boards):
            transform = cv2.getPerspectiveTransform(source, np.float32(corners))
            canvas = self.board_canvas(number, t)
            cv2.warpPerspective(
                canvas, transform, SIZE, dst=image, borderMode=cv2.BORDER_TRANSPARENT
            )
        if self.standing:
            left, right = self.standing
            cv2.rectangle(image, (left, 20), (right, SIZE[1]), FIGURE, -1)
        if self.walker:
            # Goes back and forth and stops for a while, never longer than 15 s.
            moving = (t // 45) * 30 + min(t % 45, 30)
            phase = (moving * 17) % (2 * SIZE[0])
            x = int(phase if phase < SIZE[0] else 2 * SIZE[0] - phase)
            cv2.circle(image, (x, 120), 28, FIGURE, -1)
            cv2.rectangle(image, (x - 40, 150), (x + 40, SIZE[1]), FIGURE, -1)
        light = 1.0 - self.drift * t / self.duration
        noisy = image.astype(np.float32) * light + rng.normal(0, self.noise, image.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)


def render(scene: Scene, path: Path) -> Path:
    command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24"]
    command += ["-s", f"{SIZE[0]}x{SIZE[1]}", "-r", str(FPS), "-i", "-"]
    command += ["-c:v", "mpeg4", "-q:v", "3", "-pix_fmt", "yuv420p", str(path)]
    rng = np.random.default_rng(1)
    with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
        for number in range(int(scene.duration * FPS)):
            process.stdin.write(scene.frame(number / FPS, rng).tobytes())
        process.stdin.close()
    if process.returncode != 0:
        raise RuntimeError("ffmpeg failed to encode the synthetic video")
    return path
