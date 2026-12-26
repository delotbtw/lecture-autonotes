"""Region step: board corners from the command line or clicked in a window."""

from collections.abc import Sequence

import cv2
import numpy as np

from lecture import audio, storage
from lecture.config import Context
from lecture.errors import LectureError
from lecture.models import Board, Region

WINDOW = "lecture: board corners"
MAX_VIEW = (1600, 900)
ENTER_KEYS = (10, 13)
ESCAPE_KEY = 27
UNDO_KEYS = (8, 127)

Corners = list[list[float]]


def check_corners(corners: Corners, width: int, height: int) -> None:
    """Require a convex quadrilateral: top-left, top-right, bottom-right, bottom-left."""
    if len(corners) != 4:
        raise LectureError("Для каждой доски нужны ровно 4 угла.")
    if any(not (0 <= x <= width and 0 <= y <= height) for x, y in corners):
        raise LectureError(f"Углы доски должны лежать внутри кадра {width}x{height}.")
    for i in range(4):
        (ax, ay), (bx, by), (cx, cy) = (corners[(i + k) % 4] for k in range(3))
        if (bx - ax) * (cy - by) - (by - ay) * (cx - bx) <= 0:
            raise LectureError(
                "Неверный порядок углов. Нужно: левый верх, правый верх, "
                "правый низ, левый низ."
            )


def parse_corners(text: str) -> Corners:
    try:
        corners = [[float(value) for value in pair.split(",")] for pair in text.split()]
    except ValueError:
        corners = []
    if len(corners) != 4 or any(len(point) != 2 for point in corners):
        raise LectureError(f'Неверный формат --corners: "{text}". Нужно "x1,y1 x2,y2 x3,y3 x4,y4".')
    return corners


def build_region(boards: Sequence[Corners], width: int, height: int) -> Region:
    for corners in boards:
        check_corners(corners, width, height)
    return Region(boards=[Board(id=f"b{n}", corners=c) for n, c in enumerate(boards, start=1)])


def middle_frame(ctx: Context) -> np.ndarray:
    command = ["ffmpeg", "-v", "error", "-nostdin", "-ss", f"{ctx.meta.duration / 2:.3f}"]
    command += ["-i", str(ctx.video_path), "-frames:v", "1", "-f", "image2pipe", "-c:v", "png", "-"]
    data = audio.run_tool(command, "Не удалось взять кадр из видео.")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR) if data else None
    if image is None:
        raise LectureError("Не удалось взять кадр из середины видео.")
    return image


def click_boards(ctx: Context) -> list[Corners]:
    image = middle_frame(ctx)
    height, width = image.shape[:2]
    scale = min(1.0, MAX_VIEW[0] / width, MAX_VIEW[1] / height)
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    boards: list[Corners] = []
    points: Corners = []

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        if event == cv2.EVENT_LBUTTONDOWN and len(points) < 4:
            points.append([min(x / scale, width), min(y / scale, height)])

    print(
        "Кликните 4 угла доски: левый верх, правый верх, правый низ, левый низ.\n"
        "Следующую доску отмечайте так же. Enter: готово, Backspace: отменить, Esc: выход."
    )
    try:
        cv2.namedWindow(WINDOW)
        cv2.setMouseCallback(WINDOW, on_mouse)
        while True:
            if len(points) == 4:
                try:
                    check_corners(points, width, height)
                    boards.append(list(points))
                except LectureError as error:
                    print(error)
                points.clear()
            canvas = view.copy()
            for corners in [*boards, points]:
                pixels = [(round(x * scale), round(y * scale)) for x, y in corners]
                for pixel in pixels:
                    cv2.circle(canvas, pixel, 5, (0, 0, 255), -1)
                if len(pixels) > 1:
                    cv2.polylines(canvas, [np.array(pixels)], len(pixels) == 4, (0, 255, 0), 2)
            cv2.imshow(WINDOW, canvas)
            key = cv2.waitKey(30) & 0xFF
            if key in ENTER_KEYS and boards and not points:
                return boards
            if key in UNDO_KEYS:
                if points:
                    points.pop()
                elif boards:
                    boards.pop()
            closed = cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1
            if key == ESCAPE_KEY or closed:
                raise LectureError("Разметка доски отменена.")
    except cv2.error as error:
        raise LectureError("Не удалось открыть окно разметки. Задайте --corners.") from error
    finally:
        cv2.destroyAllWindows()
        cv2.waitKey(1)


def run(ctx: Context, corners: Sequence[str] | None = None) -> None:
    boards = [parse_corners(text) for text in corners] if corners else click_boards(ctx)
    storage.write_model(ctx.region_path, build_region(boards, ctx.meta.width, ctx.meta.height))
