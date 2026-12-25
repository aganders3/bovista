"""Points layer adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
from napari.settings import get_settings
from napari.utils.events import disconnect_events

from napari_bovista.layers.geometry import BovistaGeometryLayer, rgba, to_f32, zyx_to_xyz


class BovistaPointsLayer(BovistaGeometryLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (
            events.symbol, events.border_width, events.border_width_is_relative,
            events.border_color, events.face_color, events.shading, events.antialiasing,
            events.canvas_size_limits,
            layer._border.events.colors, layer._border.events.color_properties,
            layer._face.events.colors, layer._face.events.color_properties,
        ):
            emitter.connect(self._on_data_change)
        # sizes are in world units, unlike positions
        events.scale.connect(self._on_data_change)
        events.highlight.connect(self._on_highlight_change)

    def _update_units_scale(self, event: Any = None) -> None:
        super()._update_units_scale(event)
        self._on_data_change()

    def _update_data(self, gpu: Any) -> list[Any]:
        layer = self.layer
        n = len(layer._view_indices)
        if n == 0:
            return []
        scale = self._world_size_scale()
        size = np.asarray(layer._view_size) * scale
        width = np.asarray(layer._view_border_width)
        # wider than the point makes no sense, and looks strange
        width = width * size if layer.border_width_is_relative else np.minimum(width * scale, size)
        return [
            self._set_markers(
                gpu, 'points', layer._view_data, size, layer._view_symbol,
                layer._view_face_color, layer._view_border_color, width, extra_pixels=0,
            )
        ]

    def _update_highlight(self, gpu: Any) -> list[Any]:
        layer = self.layer
        highlight = get_settings().appearance.highlight
        thickness = highlight.highlight_thickness
        color = np.asarray(highlight.highlight_color)
        visuals = []
        if len(layer._highlight_index) > 0:
            in_view = layer._highlight_index
            indices = layer._view_indices[in_view]
            size = np.asarray(layer._view_size_with_border[in_view]) * self._world_size_scale()
            visuals.append(
                self._set_markers(
                    gpu, 'selected', layer.data[np.ix_(indices, layer._slice_input.displayed)], size,
                    layer.symbol[indices], (0, 0, 0, 0), color,
                    2 * np.minimum(thickness * layer.scale_factor, size), extra_pixels=thickness,
                )
            )
        box = layer._highlight_box
        if box is not None and 0 not in box.shape:
            corners = zyx_to_xyz(box)
            visuals += self._set_segments(gpu, 'box', corners[:-1], corners[1:], color, thickness)
        return visuals

    def _set_markers(
        self, gpu: Any, name: str, data: Any, size: Any, symbol: Any, face: Any, border: Any,
        border_width: Any, extra_pixels: float,
    ) -> Any:
        layer = self.layer
        n = len(data)
        visual = self._visual(gpu, name, 'Markers')
        visual.set_data(
            zyx_to_xyz(data), to_f32(np.broadcast_to(size, n)), rgba(face, n), rgba(border, n),
            to_f32(np.broadcast_to(border_width, n)), symbol_numbers(symbol),
        )
        low, high = (limit + extra_pixels for limit in layer.canvas_size_limits)
        visual.set_size_limits(low * self._pixel_ratio, high * self._pixel_ratio)
        visual.set_antialias(float(layer.antialiasing) * self._pixel_ratio)
        visual.set_spherical(str(layer.shading) == 'spherical')
        return visual

    def close(self) -> None:
        for manager in (self.layer._border, self.layer._face):
            disconnect_events(manager.events, self)
        super().close()


def symbol_numbers(symbols: Any) -> np.ndarray:
    """bovista's numbers for napari symbols."""
    import bovista

    numbers = {name: i for i, name in enumerate(bovista.Markers.symbols())}
    return np.array([numbers[str(s)] for s in symbols], dtype=np.uint32)

