"""Overlays that stay in place on the canvas."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import numpy as np
import pint
from napari.layers.intensity_mixin import IntensityVisualizationMixin
from napari.settings import get_settings
from napari.utils._units import compute_nice_ticks
from napari.utils.color import _readable_color
from napari.utils.colormaps.colormap_utils import _representative_color
from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QFontMetricsF, QImage, QPen, QPolygonF

from napari_bovista.camera import camera_frame_xyz
from napari_bovista.overlays.base import CanvasOverlay, FreeCanvasOverlay, circle, qcolor
from napari_bovista.text import draw_text, text_size


# -- text -----------------------------------------------------------------------------
class TextOverlay(CanvasOverlay):
    bold = False

    def text(self) -> str:
        return self.overlay.text

    def color(self) -> Any:
        return self.foreground_color() if self.overlay.color is None else self.overlay.color

    def measure(self) -> tuple[float, float]:
        return text_size(self.text(), self.font(bold=self.bold))

    def paint(self, painter: Any) -> None:
        painter.setFont(self.font(bold=self.bold))
        painter.setPen(qcolor(self.color()))
        side = str(self.overlay.position).rpartition('_')[2]
        draw_text(painter, 0, 0, *self.size, self.text(), side)


class LayerNameOverlay(TextOverlay):
    bold = True

    def text(self) -> str:
        return self.layer.name

    def color(self) -> Any:
        if self.overlay.color is None and isinstance(self.layer, IntensityVisualizationMixin):
            color = _representative_color(self.layer.colormap, 1.0)
            if np.ptp(color[:3]) > 0.01:  # not gray
                return _readable_color(color, self.background_color())
        return super().color()


class CurrentSliceOverlay(TextOverlay):
    def text(self) -> str:
        dims = self.viewer.dims
        return '\n'.join(f'{dims.axis_labels[d]} = {dims.point[d]:.5g}' for d in dims.not_displayed)


class DimsDisplayedOverlay(TextOverlay):
    def text(self) -> str:
        dims = self.viewer.dims
        return ' '.join(dims.axis_labels[d] for d in dims.displayed)


# -- scale bar --------------------------------------------------------------------------
class ScaleBarOverlay(CanvasOverlay):
    MIN_LENGTH = 75

    def _length_and_label(self) -> tuple[float, str]:
        from napari._vispy.overlays.scale_bar import VispyScaleBarOverlay

        units = self.viewer.layers.extent.units
        if units is None:
            unit = pint.get_application_registry()('dimensionless')
        else:
            unit = units[self.viewer.dims.displayed[-1]]
        zoom = self.viewer.scene.camera.zoom
        if self.overlay.length is not None:
            length, quantity = self.overlay.length, self.overlay.length * (unit * 1).units
        else:
            wanted = max(self.canvas.size[1] / 4, self.MIN_LENGTH) / zoom
            # only needs a unit, not the vispy visual
            length, quantity = VispyScaleBarOverlay._calculate_best_length(SimpleNamespace(_unit=unit * 1), wanted)
        return length * zoom, f'{quantity:g~#P}'

    def measure(self) -> tuple[float, float]:
        self._length, self._label = self._length_and_label()
        thickness = max(sum(self.canvas.size) // 700, 3)
        self._thickness = thickness + (thickness + 1) % 2
        self._tick = max(self._thickness * 3, 11) if self.overlay.ticks else 0
        text_width, text_height = text_size(self._label, self.font())
        text_height = np.ceil(text_height)
        below = (self._tick + self._thickness) / 2
        self._line_y = text_height + max(below, text_height * 0.2)
        return max(self._length + self._thickness, text_width), self._line_y + below

    def paint(self, painter: Any) -> None:
        color = qcolor(self.overlay.color if self.overlay.colored else self.foreground_color())
        w, _ = self.size
        painter.setFont(self.font())
        painter.setPen(color)
        draw_text(painter, 0, 0, w, text_size(self._label, self.font())[1], self._label, 'center')
        left, right, y, t = (w - self._length) / 2, (w + self._length) / 2, self._line_y, self._thickness
        painter.fillRect(QRectF(left - t / 2, y - t / 2, right - left + t, t), color)
        if self._tick:
            for x in (left, right):
                painter.fillRect(QRectF(x - t / 2, y - self._tick / 2, t, self._tick), color)


# -- color bar --------------------------------------------------------------------------
class ColorBarOverlay(CanvasOverlay):
    LABEL_MARGIN = 4

    def _source(self) -> tuple[Any, Any, float]:
        """Contrast limits, colormap and gamma."""
        attribute = self.overlay.colormanager_attribute
        if attribute is None:
            return self.layer.contrast_limits, self.layer.colormap, self.layer.gamma
        manager = getattr(self.layer, attribute)
        return manager.contrast_limits, manager.continuous_colormap, 1

    def is_shown(self) -> bool:
        # colors that don't come from a colormap have no contrast limits
        return super().is_shown() and self._source()[0] is not None

    def measure(self) -> tuple[float, float]:
        (low, high), _, _ = self._source()
        line = text_size('0', self.font())[1]
        ticks, decimals = compute_nice_ticks(low, high, target_ticks=max(int(self.overlay.size[1] / line / 1.4), 2))
        self._ticks = [(t, np.format_float_positional(t, decimals, trim='-')) for t in ticks if low <= t <= high]
        sizes = [text_size(label, self.font()) for _, label in self._ticks] or [(0, 0)]
        text_width, self._line_height = np.max(sizes, axis=0)
        w, h = self.overlay.size
        return w + self.overlay.tick_length + self.LABEL_MARGIN + text_width, h + self._line_height

    def paint(self, painter: Any) -> None:
        (low, high), colormap, gamma = self._source()
        w, h = self.overlay.size
        top = self._line_height / 2  # half of the highest label
        colors = np.asarray(colormap.map(np.linspace(1, 0, 256) ** gamma))
        pixels = np.ascontiguousarray(np.round(colors * 255).clip(0, 255).astype(np.uint8).reshape(256, 1, 4))
        image = QImage(pixels.data, 1, 256, 4, QImage.Format.Format_RGBA8888)
        box = QRectF(0, top, w, h)
        painter.drawImage(box, image)

        color = qcolor(self.foreground_color() if self.overlay.color is None else self.overlay.color)
        painter.setFont(self.font())
        painter.setPen(QPen(color, 1))
        painter.drawRect(box)
        tick_end = w + self.overlay.tick_length
        for value, label in self._ticks:
            y = top + h * (high - value) / ((high - low) or 1)
            painter.setPen(QPen(color, 2))
            painter.drawLine(QPointF(w, y), QPointF(tick_end, y))
            draw_text(
                painter, tick_end + self.LABEL_MARGIN, y - self._line_height / 2, 0, self._line_height, label
            )


# -- axes -------------------------------------------------------------------------------
def axes_colors(viewer: Any, colored: bool, background: Any) -> list[Any]:
    """Colors of the displayed axes, in xyz order."""
    from napari._vispy.visuals.axes import AXES_COLORS

    dims = viewer.dims
    displayed = dims.displayed[::-1]
    if colored:
        return [AXES_COLORS[(dims.ndim - 1 - axis) % len(AXES_COLORS)] for axis in displayed]
    color = 1 - np.asarray(background)
    color[3] = 1
    return [color] * len(displayed)


def axis_dashes(axis: int, dashed: bool) -> np.ndarray:
    """(n, 2) stretches of the unit axis to draw: x is solid, y dashed, z dotted."""
    n = {0: 1, 1: 4, 2: 8}[axis] if dashed else 1
    return np.linspace(0, 1, 2 * n).reshape(n, 2)


class CanvasAxesOverlay(CanvasOverlay):
    LENGTH = 50

    def measure(self) -> tuple[float, float]:
        # the size napari's vispy backend uses, whatever the model says
        return (100, 100) if self.viewer.dims.ndisplay == 2 else (170, 170)

    def paint(self, painter: Any) -> None:
        ndisplay = self.viewer.dims.ndisplay
        frame = camera_frame_xyz(self.viewer.scene.camera, ndisplay)
        basis = np.stack([frame['right'], -frame['up'], frame['back']], axis=1)  # to x, y down, towards the viewer
        axes = np.eye(3)[:ndisplay] @ basis
        middle = 0.65 * axes.sum(axis=0) if ndisplay == 2 else np.zeros(3)

        def project(points: Any) -> list[QPointF]:
            xy = (np.atleast_2d(points) @ basis - middle)[:, :2] * self.LENGTH + self.size[0] / 2
            return [QPointF(*p) for p in xy]

        background = super().background_color()
        colors = axes_colors(self.viewer, self.overlay.colored, background)
        labels = [self.viewer.dims.axis_labels[d] for d in self.viewer.dims.displayed[::-1]]
        painter.setFont(self.font())
        for axis in np.argsort(axes[:, 2]):  # farthest first
            color = qcolor(colors[axis])
            unit = np.eye(3)[axis]
            painter.setPen(QPen(color, 3, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            for start, end in axis_dashes(axis, self.overlay.dashed):
                painter.drawLine(*project([start * unit, end * unit]))
            if self.overlay.arrows:
                painter.setPen(QPen(color, 0.5))
                painter.setBrush(color)
                tip, ring = arrow_head(axis, 24)
                (tip,), ring = project(tip), project(ring)
                painter.drawPolygon(QPolygonF(ring))
                for a, b in zip(ring, ring[1:] + ring[:1], strict=True):
                    painter.drawPolygon(QPolygonF([tip, a, b]))
            if self.overlay.labels:
                painter.setPen(color)
                (at,) = project(unit * (1.45 if ndisplay == 3 else 1.3))
                draw_text(painter, at.x(), at.y(), 0, 0, labels[axis], 'center')


def arrow_head(axis: int, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Tip and base of a cone at the end of a unit axis."""
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = np.full((n, 3), 0.9)
    others = [i for i in range(3) if i != axis]
    ring[:, others] = 0.1 * np.stack([np.cos(angles), np.sin(angles)], axis=1)
    return 1.02 * np.eye(3)[axis], ring


# -- anywhere on the canvas -----------------------------------------------------------------
class ZoomOverlay(FreeCanvasOverlay):
    def update(self, gpu: Any) -> list[Any]:
        highlight = get_settings().appearance.highlight
        (top, left), (bottom, right) = self.overlay.position
        corners = np.array([[left, top, 0], [right, top, 0], [right, bottom, 0], [left, bottom, 0], [left, top, 0]])
        return self.segments(
            gpu, 'box', corners[:-1], corners[1:], np.asarray(highlight.highlight_color), highlight.highlight_thickness
        )


class BrushCircleOverlay(FreeCanvasOverlay):
    """The outline of a round brush, instead of a cursor."""

    def is_shown(self) -> bool:
        return super().is_shown() and (self.viewer.mouse_over_canvas or self.overlay.position_is_frozen)

    def update(self, gpu: Any) -> list[Any]:
        radius = self.overlay.size / 2
        center = self.overlay.position
        return [
            *self.segments(gpu, 'white', *circle(center, radius), 'white', 1),
            *self.segments(gpu, 'black', *circle(center, radius - 1), 'black', 1),
        ]
