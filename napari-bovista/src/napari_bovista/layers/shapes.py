"""Shapes layer adapter. napari triangulates the shapes; this draws triangles."""

from __future__ import annotations

from typing import Any

from napari.settings import get_settings

from napari_bovista.layers.geometry import BovistaTextLayer
from napari_bovista.visuals import pad_xyz, zyx_to_xyz


class BovistaShapesLayer(BovistaTextLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (events.edge_width, events.edge_color, events.face_color):
            emitter.connect(self._on_data_change)
        events.highlight.connect(self._on_highlight_change)

    def _update_data(self, gpu: Any) -> list[Any]:
        mesh = self.layer._data_view._mesh
        if mesh.vertices is None or len(mesh.vertices) == 0:
            return []
        return self._visuals.triangles(
            gpu, 'shapes', zyx_to_xyz(mesh.vertices), mesh.displayed_triangles, mesh.displayed_triangles_colors
        )

    def _update_highlight(self, gpu: Any) -> list[Any]:
        layer = self.layer
        highlight = get_settings().appearance.highlight
        thickness = highlight.highlight_thickness
        layer._highlight_width = thickness
        layer._highlight_color = highlight.highlight_color

        # napari returns these in xy(z) order already
        visuals = []
        vertices, faces = layer._outline_shapes()
        if vertices is not None:
            visuals += self._visuals.triangles(gpu, 'outline', pad_xyz(vertices), faces, highlight.highlight_color)

        vertices, face_color, edge_color, box, _ = layer._compute_vertices_and_box()
        if box is not None and len(box) > 0:
            corners = pad_xyz(box)
            visuals += self._segments(gpu, 'box', corners[:-1], corners[1:], edge_color, thickness)
        if vertices is not None and len(vertices) > 0:
            visuals += self._visuals.handles(
                gpu, 'handles', pad_xyz(vertices), layer._vertex_size, face_color, self._pixel_ratio,
                edge=edge_color, edge_width=thickness, symbol='square', world_per_pixel=self._world_per_pixel(),
            )
        return visuals
