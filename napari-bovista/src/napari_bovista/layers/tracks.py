"""Tracks layer adapter: lines that fade with their distance in time."""

from __future__ import annotations

from typing import Any

import numpy as np

from napari_bovista.layers.geometry import BovistaGeometryLayer
from napari_bovista.text import make_font
from napari_bovista.visuals import rgba, to_f32

# Opacity in the future of tracks without a head.
NOT_YET = -1000


class BovistaTracksLayer(BovistaGeometryLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (
            events.tail_width, events.tail_length, events.head_length, events.display_tail,
            events.display_graph, events.color_by, events.colormap, events.hide_completed_tracks,
            events.rebuild_tracks, events.rebuild_graph, events.display_id,
        ):
            emitter.connect(self._on_data_change)

    def _update_data(self, gpu: Any) -> list[Any]:
        layer = self.layer
        visuals = []
        if layer.display_tail and layer.track_colors is not None:
            visuals += self._set_lines(
                gpu, 'tracks', layer._view_data, layer.track_connex, layer.track_times, layer.track_colors
            )
        if layer.display_graph and layer._view_graph is not None:
            visuals += self._set_lines(
                gpu, 'graph', layer._view_graph, layer.graph_connex, layer.graph_times, 'white'
            )
        return visuals

    def _update_text(self, gpu: Any) -> list[Any]:
        layer = self.layer
        if not layer.display_id:
            return []
        labels, positions = layer.track_labels
        if not labels:
            return []
        return self._visuals.text(gpu, 'ids', positions, labels, 'white', make_font(8, self._pixel_ratio))

    def _set_lines(self, gpu: Any, name: str, points: Any, connected: Any, times: Any, colors: Any) -> list[Any]:
        if points is None or len(points) < 2:
            return []
        colors = rgba(colors, len(points)).copy()
        colors[:, 3] *= self._fade(np.asarray(times, dtype=np.float32).ravel())
        starts = np.flatnonzero(np.asarray(connected, dtype=bool)[: len(points) - 1])
        # skip what's entirely invisible, which is most of a long recording
        ends = np.stack([colors[starts, 3], colors[starts + 1, 3]])
        # or would be if lines didn't have round ends: tracks that just began
        starts = starts[(ends.max(axis=0) > 0) & (ends.min(axis=0) > NOT_YET / 2)]
        if len(starts) == 0:
            return []
        points = to_f32(points)  # in xyz order already
        visual = self._visuals.get(gpu, name, 'Segments')
        visual.set_data(points[starts], points[starts + 1], colors[starts], colors[starts + 1])
        visual.set_width(float(self.layer.tail_width) * self._pixel_ratio)
        return [visual]

    def _fade(self, times: np.ndarray) -> np.ndarray:
        """Opacity at each time, the way napari's vispy shader computes it."""
        layer = self.layer
        if not layer.use_fade:
            return np.ones_like(times)
        now, head, tail = float(layer.current_time), layer.head_length, layer.tail_length
        alpha = np.clip(1 - (head + now - times) / max(tail + head, 1e-6), 0, 1)
        # Opacity is interpolated along each line, so this makes tracks without
        # a head stop right at the current time.
        alpha[times > now + head] = NOT_YET if head == 0 else 0
        return alpha
