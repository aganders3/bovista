"""Base adapter: napari overlay model -> bovista visuals.

Overlays are cheap, so they are drawn from the model again for every frame.
Nothing is kept in sync in between.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from napari.utils.color import ColorValue, _contrasting_color, _readable_color

from napari_bovista.text import default_font_size, image_to_array, make_font, new_image
from napari_bovista.visuals import VisualSet, blend_mode, to_f32

if TYPE_CHECKING:
    from qtpy.QtGui import QPainter

    from napari_bovista.canvas import BovistaCanvas


class BovistaOverlay:
    """Draws one overlay of the viewer, or of a layer."""

    priority = 0
    """Which of the overlays with the same ``order`` go on top."""

    def __init__(self, canvas: BovistaCanvas, overlay: Any, layer: Any = None) -> None:
        self.canvas = canvas
        self.overlay = overlay
        self.layer = layer
        self.visuals = VisualSet()
        overlay.events.connect(self._on_change)
        overlay.events.visible.connect(canvas.update)

    def _on_change(self, event: Any = None) -> None:
        # napari also moves overlays that it doesn't show, such as the brush with every mouse move
        if self.overlay.visible:
            self.canvas.update()

    def is_shown(self) -> bool:
        return self.overlay.visible and (self.layer is None or self.layer.visible)

    def draw(self, gpu: Any) -> list[Any]:
        """Bring the visuals up to date and return those to draw, bottom first."""
        raise NotImplementedError

    def close(self) -> None:
        self.overlay.events.disconnect(self._on_change)
        self.overlay.events.visible.disconnect(self.canvas.update)
        self.visuals.clear()

    # -- helpers -----------------------------------------------------------------
    @property
    def viewer(self) -> Any:
        return self.canvas.viewer

    @property
    def world_per_pixel(self) -> float:
        return 1 / self.viewer.scene.camera.zoom

    def background_color(self) -> ColorValue:
        return self.viewer.canvas.background_color

    def foreground_color(self) -> ColorValue:
        background = self.background_color()
        return _readable_color(_contrasting_color(background), background)

    def font(self, scale: float = 1, *, bold: bool = False, pixel_ratio: float = 1) -> Any:
        points = getattr(self.overlay, 'font_size', None)
        if points is None:
            points = default_font_size()
        return make_font(points * scale, pixel_ratio, bold=bold)

    def segments(self, gpu: Any, name: str, starts: Any, ends: Any, color: Any, width: float) -> list[Any]:
        return self.visuals.segments(gpu, name, starts, ends, color, width, self.canvas.pixel_ratio)

    def handles(self, gpu: Any, name: str, centers: Any, size: float, face: Any, **kwargs: Any) -> list[Any]:
        return self.visuals.handles(
            gpu, name, centers, size, face, self.canvas.pixel_ratio, world_per_pixel=self.world_per_pixel, **kwargs
        )


class SceneOverlay(BovistaOverlay):
    """Lives in the world, or in the data coordinates of its layer."""

    def draw(self, gpu: Any) -> list[Any]:
        visuals = self.update(gpu)
        mode = blend_mode(self.overlay.blending, self.viewer.dims.ndisplay == 3)
        matrix = np.eye(4).tolist() if self.layer is None else self.canvas.layer_to_visual[self.layer]._model_matrix()
        for visual in visuals:
            visual.set_blend_mode(mode)
            visual.set_opacity(self.overlay.opacity)
            visual.set_transform(matrix)
        return visuals

    def update(self, gpu: Any) -> list[Any]:
        """Bring the visuals up to date; positions are xyz."""
        raise NotImplementedError


class CanvasOverlay(BovistaOverlay):
    """A picture that Qt paints, in a corner of the canvas or along an edge.

    Subclasses return their size from :meth:`measure`, in logical pixels, which
    is always followed by :meth:`paint`.
    """

    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self.size = (0.0, 0.0)
        self._painted = b''

    @property
    def in_viewbox(self) -> bool:
        """Whether this is part of the viewboxes of a grid, not of the whole canvas."""
        canvas = self.viewer.canvas
        return canvas.grid.enabled and len(self.viewer.layers) > 0 and (self.layer is not None or self.overlay.gridded)

    @property
    def area(self) -> tuple[float, float]:
        """(height, width) of the canvas, or of a viewbox if this is in one."""
        if self.in_viewbox:
            return tuple(self.viewer.canvas.viewbox_size(self.viewer.layers))
        return self.canvas.size

    def measure(self) -> tuple[float, float]:
        raise NotImplementedError

    def paint(self, painter: QPainter) -> None:
        raise NotImplementedError

    def background_color(self) -> ColorValue:
        if self.overlay.box and self.overlay.box_color is not None:
            return self.overlay.box_color
        return super().background_color()

    def draw_at(self, gpu: Any, x: float, y: float) -> list[Any]:
        """Draw with the top left corner at a position on the canvas."""
        from qtpy.QtCore import QRectF
        from qtpy.QtGui import QPainter

        overlay = self.overlay
        ratio = self.canvas.pixel_ratio
        pad_x, pad_y = (0.4 * p for p in self.viewer.canvas.overlay_tiling.padding)
        w, h = self.size[0] + 2 * pad_x, self.size[1] + 2 * pad_y
        image = new_image(max(int(np.ceil(w * ratio)), 1), max(int(np.ceil(h * ratio)), 1))
        painter = QPainter(image)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.scale(ratio, ratio)
        if overlay.box:
            color = np.array(self.background_color())
            if overlay.box_color is None:
                color[3] *= 0.8
            painter.fillRect(QRectF(0, 0, w, h), qcolor(color))
        painter.translate(pad_x, pad_y)
        try:
            self.paint(painter)
        finally:
            painter.end()

        visual = self.visuals.get(gpu, 'picture', 'Sprites')
        pixels = image_to_array(image)
        painted = pixels.shape[:2], pixels.tobytes()
        if painted != self._painted:
            self._painted = painted
            visual.set_texture(pixels)
        visual.set_screen_space(True)
        visual.set_data(
            to_f32([[(x - pad_x) * ratio, (y - pad_y) * ratio, 0]]),
            to_f32([[0, 0, image.width(), image.height()]]),
            to_f32([[0, 0, 1, 1]]),
            to_f32([[1, 1, 1, 1]]),
            to_f32([0]),
        )
        visual.set_opacity(overlay.opacity)
        visual.set_blend_mode(blend_mode(overlay.blending, in_3d=False))
        return [visual]


class FreeCanvasOverlay(BovistaOverlay):
    """Drawn anywhere on the canvas; positions are logical pixels (x, y, 0)."""

    def _on_change(self, event: Any = None) -> None:
        if self.canvas.is_main:
            super()._on_change(event)

    def is_shown(self) -> bool:
        return self.canvas.is_main and super().is_shown()

    def draw(self, gpu: Any) -> list[Any]:
        visuals = self.update(gpu)
        ratio = self.canvas.pixel_ratio
        for visual in visuals:
            visual.set_screen_space(True)
            visual.set_transform(np.diag([ratio, ratio, 1, 1]).tolist())
            visual.set_opacity(self.overlay.opacity)
            visual.set_blend_mode(blend_mode(self.overlay.blending, in_3d=False))
        return visuals

    def update(self, gpu: Any) -> list[Any]:
        raise NotImplementedError


def qcolor(color: Any) -> Any:
    from qtpy.QtGui import QColor

    return QColor.fromRgbF(*(float(c) for c in np.clip(color, 0, 1)))


def circle(center: Any, radii: Any, n: int = 64) -> tuple[np.ndarray, np.ndarray]:
    """Starts and ends of the lines around a circle, in xyz."""
    angles = np.linspace(0, 2 * np.pi, n + 1)
    points = np.zeros((n + 1, 3))
    points[:, 0] = center[0] + np.broadcast_to(radii, 2)[0] * np.cos(angles)
    points[:, 1] = center[1] + np.broadcast_to(radii, 2)[1] * np.sin(angles)
    points[-1] = points[0]
    return points[:-1], points[1:]
