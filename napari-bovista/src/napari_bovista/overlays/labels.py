"""Drawing tools of labels layers.

Their mouse handling is part of napari's vispy overlays, but only needs the
models. It's borrowed from there, without the visuals. The layer calls it whichever
canvas the mouse is in, so only one canvas has it, see ``BovistaCanvas.acts_for_viewer``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from napari._vispy.overlays.labels_brush_stroke import VispyLabelsBrushStrokeOverlay
from napari._vispy.overlays.labels_polygon import VispyLabelsPolygonOverlay
from napari.layers.shapes._shapes_models import Polygon
from napari.settings import get_settings

from napari_bovista.overlays.base import SceneOverlay, circle
from napari_bovista.visuals import zyx_to_xyz


class _PolygonTool(VispyLabelsPolygonOverlay):
    def __init__(self, layer: Any, overlay: Any) -> None:
        # deliberately not calling super().__init__(), which makes visuals
        self.layer = layer
        self.overlay = overlay
        self._first_point_pos = np.zeros(2)
        layer.mouse_move_callbacks.append(self._on_mouse_move)
        layer.mouse_drag_callbacks.append(self._on_mouse_press)
        layer.mouse_double_click_callbacks.append(self._on_mouse_double_click)
        self._radius_setting = get_settings().experimental.events.completion_radius
        self._on_completion_radius_settings_change()
        self._radius_setting.connect(self._on_completion_radius_settings_change)

    def close(self) -> None:
        self.layer.mouse_move_callbacks.remove(self._on_mouse_move)
        self.layer.mouse_drag_callbacks.remove(self._on_mouse_press)
        self.layer.mouse_double_click_callbacks.remove(self._on_mouse_double_click)
        self._radius_setting.disconnect(self._on_completion_radius_settings_change)


class _BrushStrokeTool(VispyLabelsBrushStrokeOverlay):
    def __init__(self, layer: Any, overlay: Any) -> None:
        self.layer = layer
        self.overlay = overlay
        self._reset_stroke_state()
        layer.mouse_move_callbacks.append(self._on_mouse_move)
        layer.mouse_drag_callbacks.append(self._on_mouse_press)
        overlay.events.enabled.connect(self._on_enabled_change)

    def close(self) -> None:
        self.layer.mouse_move_callbacks.remove(self._on_mouse_move)
        self.layer.mouse_drag_callbacks.remove(self._on_mouse_press)
        self.overlay.events.enabled.disconnect(self._on_enabled_change)


class LabelsPolygonOverlay(SceneOverlay):
    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._tool = _PolygonTool(self.layer, self.overlay) if self.canvas.acts_for_viewer else None

    def is_shown(self) -> bool:
        return super().is_shown() and self.layer._slice_input.ndisplay == 2 and len(self.overlay.points) > 0

    def update(self, gpu: Any) -> list[Any]:
        layer = self.layer
        # the tool puts the origin at the first pixel's corner
        points = np.asarray(self.overlay.points)[:, list(layer._slice_input.displayed)] - 0.5
        if layer.selected_label == layer.colormap.background_value:
            color = np.array([1, 0, 0, 0], float)
        else:
            color = np.array([*layer._selected_color[:3], layer.opacity], float)
        visuals = []
        outline = zyx_to_xyz(points)
        if len(points) > 2:
            if color[3] > 0:
                shape = Polygon(points)
                visuals += self.visuals.triangles(
                    gpu, 'inside', zyx_to_xyz(shape._face_vertices), shape._face_triangles, color
                )
            outline = np.concatenate([outline, outline[:1]])
        visuals += self.segments(gpu, 'outline', outline[:-1], outline[1:], [*color[:3], 1], 1)
        visuals += self.handles(gpu, 'nodes', zyx_to_xyz(points), 8, 'white', edge='black', edge_width=1)
        return visuals

    def close(self) -> None:
        if self._tool is not None:
            self._tool.close()
        super().close()


class LabelsBrushStrokeOverlay(SceneOverlay):
    def __init__(self, *args: Any) -> None:
        super().__init__(*args)
        self._tool = _BrushStrokeTool(self.layer, self.overlay) if self.canvas.acts_for_viewer else None

    def is_shown(self) -> bool:
        return super().is_shown() and self.overlay.active

    def update(self, gpu: Any) -> list[Any]:
        center = np.asarray(self.overlay.center, float)[list(self.layer._slice_input.displayed)]
        return self.segments(gpu, 'circle', *circle(center[::-1], self.overlay.radius), 'red', 1)

    def close(self) -> None:
        if self._tool is not None:
            self._tool.close()
        super().close()
