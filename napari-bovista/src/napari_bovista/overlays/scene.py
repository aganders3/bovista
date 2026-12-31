"""Overlays that are part of the scene."""

from __future__ import annotations

from itertools import product
from typing import Any

import numpy as np
from napari.layers.utils.interaction_box import generate_interaction_box_vertices
from napari.utils._units import compute_nice_ticks

from napari_bovista.camera import camera_frame_xyz
from napari_bovista.overlays.base import SceneOverlay
from napari_bovista.overlays.canvas import arrow_head, axes_colors, axis_dashes
from napari_bovista.visuals import pad_xyz, zyx_to_xyz


class SceneAxesOverlay(SceneOverlay):
    LENGTH = 80  # pixels

    def update(self, gpu: Any) -> list[Any]:
        overlay = self.overlay
        length = self.LENGTH * self.world_per_pixel
        colors = np.asarray(axes_colors(self.viewer, overlay.colored, self.background_color()), float)
        lines, line_colors, triangles, triangle_colors = [], [], [], []
        for axis, color in enumerate(colors):
            for stretch in axis_dashes(axis, overlay.dashed):
                lines.append(stretch[:, None] * np.eye(3)[axis])
                line_colors.append(color)
            if overlay.arrows:
                tip, ring = arrow_head(axis, 32)
                base = np.full_like(ring, 0.9 * np.eye(3)[axis])
                following = np.roll(ring, -1, axis=0)
                for point in (np.broadcast_to(tip, ring.shape), base):
                    triangles.append(np.stack([point, ring, following], axis=1))
                    triangle_colors.append(np.tile(color, (len(ring), 1)))
        lines = np.array(lines) * length
        visuals = self.segments(gpu, 'lines', lines[:, 0], lines[:, 1], np.array(line_colors), 3)
        if triangles:
            vertices = np.concatenate(triangles).reshape(-1, 3) * length
            visuals += self.visuals.triangles(
                gpu, 'arrows', vertices, np.arange(len(vertices)).reshape(-1, 3), np.concatenate(triangle_colors)
            )
        if overlay.labels:
            labels = [self.viewer.dims.axis_labels[d] for d in self.viewer.dims.displayed[::-1]]
            visuals += self.visuals.text(
                gpu, 'labels', np.eye(3)[: len(labels)] * 1.3 * length, labels, colors,
                self.font(pixel_ratio=self.canvas.pixel_ratio),
            )
        return visuals


class BoundingBoxOverlay(SceneOverlay):
    def update(self, gpu: Any) -> list[Any]:
        layer, overlay = self.layer, self.overlay
        displayed = list(layer._slice_input.displayed)
        if layer.multiscale:
            # all of it, not just what's loaded
            bounds = layer._display_bounding_box_at_level(displayed, 0) + np.array([[-0.5, 0.5]])
        else:
            bounds = layer._display_bounding_box_augmented_data_level(displayed)
        corners = np.array(list(product(*bounds[::-1])), dtype=float)
        if len(corners) == 4:
            edges = [(0, 1), (1, 3), (3, 2), (2, 0)]
        else:
            edges = [(i, i | bit) for bit in (1, 2, 4) for i in range(8) if not i & bit]
        starts, ends = np.array(edges).T
        corners = pad_xyz(corners)
        visuals = []
        if overlay.lines:
            visuals += self.segments(
                gpu, 'lines', corners[starts], corners[ends], overlay.line_color, overlay.line_thickness
            )
        if overlay.points:
            visuals += self.handles(gpu, 'points', corners, overlay.point_size, overlay.point_color)
        return visuals


class InteractionBox(SceneOverlay):
    """A box with handles, only in 2D."""

    priority = 1
    COLOR = (0, 0, 1, 1)
    WIDTH = 2
    SYMBOLS = ('square',) * 4 + ('diamond',) * 4 + ('disc',)
    EDGES = ((0, 1), (1, 3), (3, 2), (2, 0), (4, 8))

    def is_shown(self) -> bool:
        return super().is_shown() and self.layer._slice_input.ndisplay == 2

    def box(self, gpu: Any, bounds: Any, handles: bool, selected: Any) -> list[Any]:
        top_left, bottom_right = (tuple(np.asarray(corner)[::-1]) for corner in bounds)
        vertices = generate_interaction_box_vertices(top_left, bottom_right, handles=handles)
        starts, ends = np.array(self.EDGES if handles else self.EDGES[:4]).T
        points = pad_xyz(vertices)
        visuals = self.segments(gpu, 'lines', points[starts], points[ends], self.COLOR, self.WIDTH)
        if handles:
            edge_width = np.zeros(len(points))
            if selected is not None:
                edge_width[selected] = self.WIDTH
            visuals += self.handles(
                gpu, 'handles', points, 10, 'white', edge=self.COLOR, edge_width=edge_width, symbol=self.SYMBOLS
            )
        return visuals


class SelectionBoxOverlay(InteractionBox):
    def update(self, gpu: Any) -> list[Any]:
        return self.box(gpu, self.overlay.bounds, self.overlay.handles, self.overlay.selected_handle)


class TransformBoxOverlay(InteractionBox):
    def update(self, gpu: Any) -> list[Any]:
        from napari.layers.utils.interaction_box import InteractionBoxHandle

        # of the whole layer, which is where napari looks for the handles
        bounds = self.layer._display_bounding_box_augmented(list(self.layer._slice_input.displayed))
        selected = self.overlay.selected_handle
        if selected == InteractionBoxHandle.INSIDE:
            selected = slice(None)
        return self.box(gpu, bounds.T, True, selected)


class CrosshairOverlay(SceneOverlay):
    def update(self, gpu: Any) -> list[Any]:
        viewer, overlay = self.viewer, self.overlay
        dims = viewer.dims
        position = np.asarray(viewer.cursor.position, float)
        if len(position) != dims.ndim:
            return []  # until the mouse moves
        (center,) = zyx_to_xyz(position[None, list(dims.displayed)])

        color = overlay.color
        if color is None:
            colors = axes_colors(viewer, True, None)
        elif isinstance(color, tuple):
            colors = list(color)[::-1]  # to xyz
        else:
            colors = [color] * 3

        back = camera_frame_xyz(viewer.scene.camera, dims.ndisplay)['back']
        lines, line_colors = [], []
        # past the edges of the canvas and of everything in the scene
        far = 2 * sum(self.canvas.size) * self.world_per_pixel
        for axis in range(len(dims.displayed)):  # 2D data has no third one, also in 3D
            seen_length = np.sqrt(max(1 - back[axis] ** 2, 0))
            if seen_length < 1e-3:
                continue  # looking along this axis
            gap = overlay.gap / 2 * self.world_per_pixel / seen_length
            for side in (-1, 1):
                direction = side * np.eye(3)[axis]
                lines.append([center + gap * direction, center + max(far / seen_length, gap) * direction])
                line_colors.append(colors[axis])
        if not lines:
            return []
        lines = np.array(lines)
        width = getattr(overlay, 'width', 2)  # new in napari 0.10.1
        return self.segments(gpu, 'lines', lines[:, 0], lines[:, 1], np.array(line_colors, float), width)


class CoordinateGridOverlay(SceneOverlay):
    """Grid lines with labels, behind the data."""

    def update(self, gpu: Any) -> list[Any]:
        viewer, overlay = self.viewer, self.overlay
        dims = viewer.dims
        displayed = dims.displayed[::-1]  # xyz from here on
        n = len(displayed)
        low, high = np.zeros(3), np.zeros(3)
        low[:n] = [dims.range[d].start for d in displayed]
        high[:n] = [dims.range[d].stop for d in displayed]
        ticks = [compute_nice_ticks(low[a], high[a], target_ticks=overlay.n_ticks) for a in range(n)]
        color = self.foreground_color() if overlay.color is None else overlay.color
        back = camera_frame_xyz(viewer.scene.camera, dims.ndisplay)['back']
        far = np.where(back > 0, low, high) if n == 3 else low

        # one plane per pair of axes, on the far side
        lines = []
        planes = [(0, 1)] if n == 2 else [(0, 1), (1, 2), (2, 0)]
        for plane in planes:
            for axis, across in (plane, plane[::-1]):
                for value in np.unique([low[axis], *ticks[axis][0], high[axis]]):
                    line = np.tile(far, (2, 1))
                    line[:, axis] = value
                    line[:, across] = low[across], high[across]
                    lines.append(line)
        lines = np.array(lines)
        visuals = self.segments(gpu, 'lines', lines[:, 0], lines[:, 1], np.multiply(color, [1, 1, 1, 0.6]), 1)

        font_pixels = self.font().pixelSize()
        units = viewer.layers.extent.units
        positions, texts, title_positions, titles = [], [], [], []
        for axis in range(n):
            edge = self._label_edge(axis, n, low, high, far, back)
            # on screen, across the edge and away from the box
            outward = np.cross(back, np.eye(3)[axis])
            outward /= max(np.linalg.norm(outward), 1e-6)
            if outward @ (edge - (low + high) / 2) < 0:
                outward = -outward
            outward *= font_pixels * self.world_per_pixel
            values, decimals = ticks[axis]
            for value in values:
                position = edge + 1.5 * outward
                position[axis] += value - edge[axis]
                positions.append(position)
                texts.append(np.format_float_positional(value, decimals, trim='-'))
            title = edge + 4.5 * outward
            title[axis] += (low[axis] + high[axis]) / 2 - edge[axis]
            title_positions.append(title)
            unit = '' if units is None else f' ({units[displayed[axis]]:~#P})'
            titles.append(f'{dims.axis_labels[displayed[axis]]}{unit}')
        ratio = self.canvas.pixel_ratio
        if overlay.tick_labels and texts:
            visuals += self.visuals.text(gpu, 'ticks', positions, texts, color, self.font(pixel_ratio=ratio))
        if overlay.axis_labels:
            visuals += self.visuals.text(gpu, 'titles', title_positions, titles, color, self.font(1.5, pixel_ratio=ratio))
        return visuals

    @staticmethod
    def _label_edge(axis: int, n: int, low: Any, high: Any, far: Any, back: Any) -> Any:
        """A point on the edge of the box where an axis has its labels."""
        point = far.copy()
        if n == 3:
            # An edge on the silhouette: on the far side in one direction and
            # on the near side in the other. Labels there are over the background.
            first, second = (a for a in range(3) if a != axis)
            near = first if abs(back[first]) < abs(back[second]) else second
            point[near] = low[near] + high[near] - far[near]
        return point
