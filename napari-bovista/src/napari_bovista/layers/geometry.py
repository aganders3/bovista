"""Shared base for layers made of points, lines and triangles."""

from __future__ import annotations

from typing import Any

import numpy as np
from napari.settings import get_settings

from napari_bovista.layers.base import BovistaBaseLayer
from napari_bovista.text import default_font_size, make_font
from napari_bovista.visuals import VisualSet, blend_mode, set_clipping_planes, zyx_to_xyz


class BovistaGeometryLayer(BovistaBaseLayer):
    """Rebuilds its visuals before a frame if the layer changed since the last.

    Subclasses connect the events they care about to ``_on_data_change``, and
    draw their selection in :meth:`_update_highlight`.
    """

    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        self._visuals = VisualSet()
        self._drawn: list[Any] = []
        self._drawn_highlight: list[Any] = []
        self._drawn_text: list[Any] = []
        self._data_changed = True
        self._highlight_changed = True
        self._highlight_zoom: float | None = None
        self._pixel_ratio = 1.0

    # -- subclass hooks --------------------------------------------------------
    def _update_data(self, gpu: Any) -> list[Any]:
        """Bring the visuals for the data up to date; return those to draw."""
        raise NotImplementedError

    def _update_highlight(self, gpu: Any) -> list[Any]:
        """The same for what marks the selection. It's drawn on top."""
        return []

    def _update_text(self, gpu: Any) -> list[Any]:
        """The same for text. It's drawn over the data, but below highlights."""
        return []

    def _text_follows_zoom(self) -> bool:
        return False

    def _text_blending(self) -> Any:
        return 'translucent_no_depth'

    # -- model -------------------------------------------------------------------
    def _on_data_change(self, event: Any = None) -> None:
        self._data_changed = True
        self._on_highlight_change()

    def _on_highlight_change(self, event: Any = None) -> None:
        self._highlight_changed = True
        self.update()

    # -- drawing -------------------------------------------------------------------
    def draw(self, gpu: Any) -> list[Any]:
        layer = self.layer
        if not layer.visible:
            return []
        ratio = self._canvas.pixel_ratio
        if ratio != self._pixel_ratio:
            self._pixel_ratio = ratio
            self._data_changed = self._highlight_changed = True
        if self._data_changed:
            self._drawn = self._update_data(gpu)
        zoom = self._canvas.viewer.scene.camera.zoom
        zoomed = zoom != self._highlight_zoom
        if self._data_changed or (zoomed and self._text_follows_zoom()):
            self._drawn_text = self._update_text(gpu)
        self._data_changed = False
        # highlights keep their size on screen
        if self._highlight_changed or zoomed:
            self._drawn_highlight = self._update_highlight(gpu)
            self._highlight_changed = False
            self._highlight_zoom = zoom

        from bovista import BlendMode

        matrix = self._model_matrix()
        planes = self._clipping_planes()
        mode, opacity = self._blend_mode_and_opacity()
        text_mode = blend_mode(self._text_blending(), layer._slice_input.ndisplay == 3)
        visuals = []
        for group, group_mode, group_opacity in (
            (self._drawn, mode, opacity),
            (self._drawn_text, text_mode, opacity),
            (self._drawn_highlight, BlendMode.NormalNoDepth, 1.0),
        ):
            for visual in group:
                visual.set_transform(matrix)
                visual.set_blend_mode(group_mode)
                visual.set_opacity(group_opacity)
                set_clipping_planes(visual, planes)
            visuals += group
        return visuals

    def _blend_mode_and_opacity(self) -> tuple[Any, float]:
        from bovista import BlendMode

        if self.first_visible and str(self.layer.blending) in {'additive', 'minimum'}:
            # Not combining with the canvas color means covering it. Unlike
            # images, geometry has soft edges, which need to blend with it.
            return BlendMode.NormalNoDepth, float(self.layer.opacity)
        return super()._blend_mode_and_opacity()

    def close(self) -> None:
        super().close()
        self._visuals.clear()
        self._drawn, self._drawn_text, self._drawn_highlight = [], [], []

    # -- helpers -------------------------------------------------------------------
    def _world_per_pixel(self) -> float:
        """Not the layer's ``scale_factor``, since a spectator's canvas has another zoom."""
        return 1 / self._canvas.viewer.scene.camera.zoom

    def _world_size_scale(self) -> float:
        """World units per unit of napari's sizes, which follow the last axis (#5582)."""
        return abs(float(self.layer.scale[-1])) * self._units_scale[-1]

    def _segments(self, gpu: Any, name: str, starts: Any, ends: Any, color: Any, width: float) -> list[Any]:
        return self._visuals.segments(gpu, name, starts, ends, color, width, self._pixel_ratio)


class BovistaTextLayer(BovistaGeometryLayer):
    """Base for the layers with a ``text``: points and shapes."""

    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        layer.text.events.connect(self._on_data_change)
        get_settings().appearance.events.font_size.connect(self._on_data_change)  # the default size

    def _text_blending(self) -> Any:
        return self.layer.text.blending

    def _text_follows_zoom(self) -> bool:
        return self.layer.text.visible and self.layer.text.scaling

    def _update_text(self, gpu: Any) -> list[Any]:
        layer = self.layer
        text = layer.text
        if not text.visible or len(layer._view_indices) == 0:
            return []
        strings = np.atleast_1d(layer._view_text)
        if not any(strings):
            return []
        coords, side_x, side_y = layer._view_text_coords
        size = text.size or default_font_size()
        if text.scaling:
            size *= self._units_scale[-1] / self._world_per_pixel()
        return self._visuals.text(
            gpu, 'text', zyx_to_xyz(coords), np.broadcast_to(strings, len(coords)), layer._view_text_color,
            make_font(size, self._pixel_ratio),
            # napari's 'top' puts text above the anchor
            align=(side_x, {'top': 'bottom', 'bottom': 'top'}.get(side_y, side_y)),
            rotation=text.rotation,
        )

    def close(self) -> None:
        self.layer.text.events.disconnect(self)
        get_settings().appearance.events.font_size.disconnect(self._on_data_change)
        super().close()
