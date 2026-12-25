"""Shapes layer adapter. napari triangulates the shapes; this draws triangles."""

from __future__ import annotations

from typing import Any

import numpy as np
from napari.settings import get_settings

from napari_bovista.layers.geometry import BovistaGeometryLayer, pad_xyz, rgba, to_f32, zyx_to_xyz
from napari_bovista.layers.points import symbol_numbers


class BovistaShapesLayer(BovistaGeometryLayer):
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
        return self._set_triangles(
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
            visuals += self._set_triangles(gpu, 'outline', pad_xyz(vertices), faces, highlight.highlight_color)

        vertices, face_color, edge_color, box, _ = layer._compute_vertices_and_box()
        if box is not None and len(box) > 0:
            corners = pad_xyz(box)
            visuals += self._set_segments(gpu, 'box', corners[:-1], corners[1:], edge_color, thickness)
        if vertices is not None and len(vertices) > 0:
            n = len(vertices)
            handles = self._visual(gpu, 'handles', 'Markers')
            handles.set_data(
                pad_xyz(vertices),
                to_f32(np.full(n, layer._vertex_size * layer.scale_factor)),
                rgba(face_color, n),
                rgba(edge_color, n),
                to_f32(np.full(n, thickness * layer.scale_factor)),
                symbol_numbers(['square'] * n),
            )
            handles.set_antialias(self._pixel_ratio)
            visuals.append(handles)
        return visuals
