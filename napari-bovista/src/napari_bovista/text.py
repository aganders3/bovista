"""Text, drawn by Qt into images."""

from __future__ import annotations

import numpy as np
from napari.settings import get_settings
from qtpy.QtCore import QRectF, Qt
from qtpy.QtGui import QFont, QFontMetricsF, QGuiApplication, QImage, QPainter

ATLAS_WIDTH = 2048
MAX_ATLAS = 4096  # pixels along a side; GPUs may not have more than 8192
MAX_FONT_PIXELS = 400
ALIGN = {
    'left': Qt.AlignmentFlag.AlignLeft,
    'center': Qt.AlignmentFlag.AlignHCenter,
    'right': Qt.AlignmentFlag.AlignRight,
}


def default_font_size() -> float:
    """In points, from napari's settings."""
    return get_settings().appearance.font_size


def make_font(points: float, pixel_ratio: float = 1, *, bold: bool = False) -> QFont:
    """napari's font. Like in the rest of its window, 72 points are 96 pixels."""
    font = QFont(QGuiApplication.font())
    font.setPixelSize(int(np.clip(round(points * 96 / 72 * pixel_ratio), 1, MAX_FONT_PIXELS)))
    font.setBold(bold)
    return font


def text_size(text: str, font: QFont) -> tuple[float, float]:
    size = QFontMetricsF(font).size(0, text)
    return size.width(), size.height()


def draw_text(painter: QPainter, x: float, y: float, w: float, h: float, text: str, align: str = 'left') -> None:
    flags = ALIGN[align] | Qt.AlignmentFlag.AlignVCenter | Qt.TextFlag.TextDontClip
    painter.drawText(QRectF(x, y, w, h), flags, text)


def new_image(width: int, height: int) -> QImage:
    image = QImage(width, height, QImage.Format.Format_RGBA8888_Premultiplied)
    image.fill(0)
    return image


def image_to_array(image: QImage) -> np.ndarray:
    """(h, w, 4) uint8, premultiplied."""
    pointer = image.constBits()
    if hasattr(pointer, 'setsize'):  # PyQt
        pointer.setsize(image.sizeInBytes())
    return np.frombuffer(pointer, np.uint8).reshape(image.height(), image.width(), 4).copy()


def render_strings(strings: list[str], font: QFont) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """White strings in one image, how large they are, and where each one is.

    Returns an (h, w, 4) premultiplied image, (n, 2) widths and heights in pixels, and
    (n, 4) boxes: left, top, width and height as fractions of the image. If there's too
    much for one image, they're smaller in it than they should be shown.
    """
    metrics = QFontMetricsF(font)
    # room for what sticks out of the nominal size, like italics
    sizes = [np.ceil([(s := metrics.size(0, string)).width(), s.height()]) + 2 for string in strings]
    # wide enough for all, and about square if that's a lot
    atlas_width = max(ATLAS_WIDTH, *(w for w, _ in sizes), np.sqrt(sum(w * h for w, h in sizes)))
    boxes = np.zeros((len(strings), 4))
    x = y = row_height = 0
    for box, (w, h) in zip(boxes, sizes, strict=True):
        if x + w > atlas_width:
            x, y, row_height = 0, y + row_height, 0
        box[:] = x, y, w, h
        x, row_height = x + w, max(row_height, h)
    size = np.array([boxes[:, [0, 2]].sum(axis=1).max(), y + row_height])
    scale = min(1, MAX_ATLAS / size.max())
    image = new_image(*(int(n) for n in np.ceil(size * scale).clip(1, MAX_ATLAS)))
    painter = QPainter(image)
    painter.scale(scale, scale)
    painter.setFont(font)
    painter.setPen(Qt.GlobalColor.white)
    for string, box in zip(strings, boxes, strict=True):
        draw_text(painter, *box, string, 'center')
    painter.end()
    return image_to_array(image), boxes[:, 2:], boxes * scale / np.tile([image.width(), image.height()], 2)
