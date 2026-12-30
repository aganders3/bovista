"""Surface layer adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

from napari_bovista.camera import camera_frame_xyz
from napari_bovista.layers.geometry import BovistaGeometryLayer
from napari_bovista.layers.image import colormap_table, to_uint8
from napari_bovista.visuals import rgba, to_f32, zyx_to_xyz


class BovistaSurfaceLayer(BovistaGeometryLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (
            events.colormap, events.contrast_limits, events.gamma, events.shading,
            events.texture, events.texcoords, *self._emitter_groups(),
        ):
            emitter.connect(self._on_data_change)

    def _emitter_groups(self) -> tuple[Any, ...]:
        layer = self.layer
        return layer.wireframe.events, layer.normals.face.events, layer.normals.vertex.events

    def draw(self, gpu: Any) -> list[Any]:
        visuals = super().draw(gpu)
        if 'surface' in self._visuals:
            self._visuals.get(gpu, 'surface', 'Mesh').set_light(self._light() if self._is_lit() else None)
        return visuals

    def _is_lit(self) -> bool:
        return self.layer._slice_input.ndisplay == 3 and str(self.layer.shading) != 'none'

    def _light(self) -> tuple[float, ...]:
        """Direction towards napari's light: behind the viewer, up and to the side."""
        viewer = self._canvas.viewer
        frame = camera_frame_xyz(viewer.scene.camera, viewer.dims.ndisplay)
        up, view = frame['up'], -frame['back']
        return tuple((up - view + np.cross(up, view)).tolist())

    def _update_data(self, gpu: Any) -> list[Any]:
        layer = self.layer
        if len(layer._view_vertices) == 0 or len(layer._view_faces) == 0:
            return []
        vertices = zyx_to_xyz(layer._view_vertices)
        faces = np.asarray(layer._view_faces)[:, ::-1]  # keeps the handedness
        colors, uvs, texture = self._colors(len(vertices))
        in_3d = layer._slice_input.ndisplay == 3
        shading = str(layer.shading) if self._is_lit() else 'none'
        face_normals = vertex_normals = None  # these take long for large meshes
        if shading != 'none' or (in_3d and (layer.normals.face.visible or layer.normals.vertex.visible)):
            face_normals = np.cross(
                vertices[faces[:, 1]] - vertices[faces[:, 0]], vertices[faces[:, 2]] - vertices[faces[:, 0]]
            )
        if shading == 'smooth' or (in_3d and layer.normals.vertex.visible):
            vertex_normals = _sum_by_vertex(face_normals, faces, len(vertices))

        surface = self._visuals.get(gpu, 'surface', 'Mesh')
        surface.set_texture(texture)
        if shading == 'flat':
            corners = faces.ravel()  # no sharing, since each triangle has its own normal
            surface.set_data(
                vertices[corners], np.arange(len(corners), dtype=np.uint32).reshape(-1, 3),
                colors[corners], to_f32(np.repeat(face_normals, 3, axis=0)), uvs[corners],
            )
        else:
            normals = None if vertex_normals is None else to_f32(vertex_normals)
            surface.set_data(vertices, np.ascontiguousarray(faces, np.uint32), colors, normals, uvs)
        visuals = [surface]

        if layer.wireframe.visible:
            edges = _unique_edges(faces, len(vertices))
            visuals += self._segments(
                gpu, 'wireframe', vertices[edges[:, 0]], vertices[edges[:, 1]],
                layer.wireframe.color, layer.wireframe.width,
            )
        if in_3d and layer.normals.face.visible:
            origins = vertices[faces].mean(axis=1)
            visuals += self._normals(gpu, 'face normals', layer.normals.face, origins, face_normals)
        if in_3d and layer.normals.vertex.visible:
            visuals += self._normals(gpu, 'vertex normals', layer.normals.vertex, vertices, vertex_normals)
        return visuals

    def _normals(self, gpu: Any, name: str, model: Any, origins: np.ndarray, normals: np.ndarray) -> list[Any]:
        length = np.linalg.norm(normals, axis=1, keepdims=True)
        ends = origins + normals / np.maximum(length, 1e-12) * model.length
        return self._segments(gpu, name, origins, ends, model.color, model.width)

    def _colors(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray | None]:
        """Vertex colors, texture coordinates and texture."""
        layer = self.layer
        low, high = (float(c) for c in layer.contrast_limits)
        if layer._view_vertex_colors is not None:
            position, colors = np.zeros(n), rgba(layer._view_vertex_colors, n)
        else:
            position = (np.asarray(layer._view_vertex_values, dtype=float) - low) / ((high - low) or 1.0)
            colors = None

        if layer.texture is not None and layer._view_texcoords is not None:
            if colors is None:
                colors = rgba(layer.colormap.map(position.clip(0, 1) ** layer.gamma), n)
            # napari's texture coordinates start at the bottom, as in OpenGL
            return colors, to_f32(layer._view_texcoords), texture_to_rgba8(layer.texture)[::-1].copy()
        if colors is not None:
            return colors, np.zeros((n, 2), np.float32), None
        # The colormap as the texture: values are interpolated, not colors.
        uvs = np.stack([(position * 255 + 0.5) / 256, np.full(n, 0.5)], axis=1)
        return rgba((1, 1, 1, 1), n), to_f32(uvs), colormap_table(layer.colormap, layer.gamma).reshape(1, 256, 4)

    def close(self) -> None:
        for group in self._emitter_groups():
            group.disconnect(self)
        super().close()


def _unique_edges(faces: np.ndarray, n: int) -> np.ndarray:
    """(m, 2) pairs of the ``n`` vertices that share an edge, each once."""
    pairs = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2).astype(np.int64), axis=1)
    # as one number each, which is much faster than ``np.unique`` of rows
    return np.stack(np.divmod(np.unique(pairs[:, 0] * n + pairs[:, 1]), n), axis=1)


def _sum_by_vertex(values: np.ndarray, faces: np.ndarray, n: int) -> np.ndarray:
    """For each of ``n`` vertices, the sum of its faces' (x, y, z) values."""
    corners = faces.ravel()
    return np.stack([np.bincount(corners, np.repeat(axis, 3), n) for axis in values.T], axis=1)


def texture_to_rgba8(texture: np.ndarray) -> np.ndarray:
    """(h, w[, 1, 3 or 4]) texture -> (h, w, 4) uint8."""
    texture = to_uint8(np.atleast_3d(texture))
    if texture.shape[2] == 1:
        texture = np.repeat(texture, 3, axis=2)
    if texture.shape[2] == 3:
        texture = np.dstack([texture, np.full(texture.shape[:2], 255, np.uint8)])
    return texture
