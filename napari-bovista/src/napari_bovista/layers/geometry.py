"""Shared base for layers made of points, lines and triangles."""

from __future__ import annotations

from typing import Any

import numpy as np

from napari_bovista.layers.base import BovistaBaseLayer


class BovistaGeometryLayer(BovistaBaseLayer):
    """Rebuilds its visuals before a frame if the layer changed since the last.

    Subclasses connect the events they care about to ``_on_data_change``, and
    draw their selection in :meth:`_draw_highlight`.
    """

    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        self._visuals: dict[str, Any] = {}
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
            self._data_changed = False
        # highlights keep their size on screen
        if self._highlight_changed or layer.scale_factor != self._highlight_zoom:
            self._drawn_highlight = self._update_highlight(gpu)
            self._highlight_changed = False
            self._highlight_zoom = layer.scale_factor

        import bovista

        matrix = self._model_matrix()
        mode, opacity = self._blend_mode_and_opacity()
        for visual in self._drawn:
            visual.set_transform(matrix)
            visual.set_blend_mode(mode)
            visual.set_opacity(opacity)
        for visual in self._drawn_highlight:
            visual.set_transform(matrix)
            visual.set_blend_mode(bovista.BlendMode.NormalNoDepth)
        return self._drawn + self._drawn_highlight

    def _visual(self, gpu: Any, name: str, class_name: str) -> Any:
        """This layer's visual called ``name``, created the first time."""
        if name not in self._visuals:
            import bovista

            self._visuals[name] = getattr(bovista, class_name)(gpu)
        return self._visuals[name]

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
        self._drawn = self._drawn_highlight = []

    # -- helpers -------------------------------------------------------------------
    def _world_size_scale(self) -> float:
        """World units per unit of napari's sizes, which follow the last axis (#5582)."""
        return abs(float(self.layer.scale[-1])) * self._units_scale[-1]

    def _set_segments(
        self, gpu: Any, name: str, starts: np.ndarray, ends: np.ndarray, color: Any, width: float
    ) -> list[Any]:
        """Lines of one color. ``starts`` and ``ends`` are (n, 3) xyz."""
        if len(starts) == 0 or width <= 0:
            return []
        colors = rgba(color, len(starts))
        visual = self._visual(gpu, name, 'Segments')
        visual.set_data(to_f32(starts), to_f32(ends), colors, colors)
        visual.set_width(float(width) * self._pixel_ratio)
        return [visual]

    def _set_triangles(self, gpu: Any, name: str, vertices: np.ndarray, faces: np.ndarray, colors: Any) -> list[Any]:
        """Triangles of one color each. ``vertices`` are (n, 3) xyz."""
        if vertices is None or faces is None or len(vertices) == 0 or len(faces) == 0:
            return []
        colors = np.repeat(rgba(colors, len(faces)), 3, axis=0)
        visual = self._visual(gpu, name, 'Mesh')
        visual.set_data(
            to_f32(vertices[np.asarray(faces).ravel()]),
            np.arange(3 * len(faces), dtype=np.uint32).reshape(-1, 3),
            colors,
        )
        return [visual]


def to_f32(array: Any) -> np.ndarray:
    return np.ascontiguousarray(array, dtype=np.float32)


def rgba(colors: Any, n: int) -> np.ndarray:
    """(n, 4) float32 colors from one color of any kind, or an array of them."""
    if isinstance(colors, str):
        from napari.utils.colormaps.standardize_color import transform_color

        colors = transform_color(colors)
    colors = np.atleast_2d(np.asarray(colors, dtype=np.float32))
    if colors.shape[1] == 3:
        colors = np.pad(colors, ((0, 0), (0, 1)), constant_values=1)
    return to_f32(np.broadcast_to(colors, (n, 4)))


def pad_xyz(points: np.ndarray) -> np.ndarray:
    """(n, 2 or 3) xy(z) -> (n, 3) xyz."""
    points = np.asarray(points, dtype=np.float32)
    return np.pad(points, ((0, 0), (0, 3 - points.shape[1])))


def zyx_to_xyz(points: np.ndarray) -> np.ndarray:
    """(n, 2 or 3) napari points (z)yx -> (n, 3) xyz."""
    return pad_xyz(np.asarray(points)[:, ::-1])
