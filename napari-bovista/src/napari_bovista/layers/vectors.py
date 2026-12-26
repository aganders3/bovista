"""Vectors layer adapter. napari turns vectors into triangles."""

from __future__ import annotations

from typing import Any

from napari_bovista.layers.geometry import BovistaGeometryLayer
from napari_bovista.visuals import zyx_to_xyz


class BovistaVectorsLayer(BovistaGeometryLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (events.edge_color, events.edge_width, events.length, events.vector_style):
            emitter.connect(self._on_data_change)

    def _update_data(self, gpu: Any) -> list[Any]:
        # plain numpy, despite where it lives
        from napari._vispy.layers.vectors import generate_vector_meshes

        layer = self.layer
        if len(layer._view_data) == 0:
            return []
        vertices, faces = generate_vector_meshes(
            layer._view_data, layer.edge_width, layer.length, layer.vector_style
        )
        return self._visuals.triangles(gpu, 'vectors', zyx_to_xyz(vertices), faces, layer._view_face_color)
