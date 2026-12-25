"""Draws napari's overlays: those of the viewer, and those of its layers."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from napari.components import overlays as models
from napari.components._viewer_constants import CanvasPosition
from napari.utils.events import disconnect_events

from napari_bovista.overlays import canvas, labels, scene
from napari_bovista.overlays.base import BovistaOverlay, CanvasOverlay

if TYPE_CHECKING:
    from collections.abc import Iterator

    from napari_bovista.canvas import BovistaCanvas

_ADAPTERS: dict[type, type[BovistaOverlay]] = {
    getattr(models, name): adapter
    for name, adapter in {
        'TextOverlay': canvas.TextOverlay,
        'LayerNameOverlay': canvas.LayerNameOverlay,
        'CurrentSliceOverlay': canvas.CurrentSliceOverlay,
        'DimsDisplayedOverlay': canvas.DimsDisplayedOverlay,
        'ScaleBarOverlay': canvas.ScaleBarOverlay,
        'ColorBarOverlay': canvas.ColorBarOverlay,
        'CanvasAxesOverlay': canvas.CanvasAxesOverlay,
        'ZoomOverlay': canvas.ZoomOverlay,
        'BrushCircleOverlay': canvas.BrushCircleOverlay,
        'SceneAxesOverlay': scene.SceneAxesOverlay,
        'BoundingBoxOverlay': scene.BoundingBoxOverlay,
        'SelectionBoxOverlay': scene.SelectionBoxOverlay,
        'TransformBoxOverlay': scene.TransformBoxOverlay,
        'CrosshairOverlay': scene.CrosshairOverlay,
        'CoordinateGridOverlay': scene.CoordinateGridOverlay,
        'LabelsPolygonOverlay': labels.LabelsPolygonOverlay,
        'LabelsBrushStrokeOverlay': labels.LabelsBrushStrokeOverlay,
    }.items()
}


class Overlays:
    """All overlays of a canvas."""

    def __init__(self, bovista_canvas: BovistaCanvas) -> None:
        self._canvas = bovista_canvas
        viewer = bovista_canvas.viewer
        self._viewer_dicts = (viewer.scene.overlays, viewer.canvas.overlays)
        # model id -> its adapter, or None if there's nothing for this type
        self._adapters: dict[int, tuple[Any, BovistaOverlay | None]] = {}
        for overlays in self._viewer_dicts:
            self._follow(overlays)

    def _follow(self, overlays: Any) -> None:
        for emitter in (overlays.events.added, overlays.events.removed, overlays.events.changed):
            emitter.connect(self._on_change)
        self._on_change()

    def _models(self) -> Iterator[tuple[Any, Any]]:
        """Every overlay with its layer."""
        for overlays in self._viewer_dicts:
            for overlay in overlays.values():
                yield overlay, None
        for layer in self._canvas.layer_to_visual:
            for overlay in layer._overlays.values():
                yield overlay, layer

    def _on_change(self, event: Any = None) -> None:
        """Make adapters for new overlays, and drop those of removed ones."""
        present = {id(overlay): (overlay, layer) for overlay, layer in self._models()}
        for key in set(self._adapters) - set(present):
            self._close(key)
        for key, (overlay, layer) in present.items():
            if key not in self._adapters:
                adapter = next((_ADAPTERS[c] for c in type(overlay).__mro__ if c in _ADAPTERS), None)
                self._adapters[key] = overlay, adapter and adapter(self._canvas, overlay, layer)
                overlay.events.connect(self._canvas.update)
        self._canvas.update()

    def _close(self, key: int) -> None:
        overlay, adapter = self._adapters.pop(key)
        overlay.events.disconnect(self._canvas.update)
        if adapter is not None:
            adapter.close()

    def add_layer(self, layer: Any) -> None:
        self._follow(layer._overlays)

    def remove_layer(self, layer: Any) -> None:
        disconnect_events(layer._overlays.events, self)
        for overlay in layer._overlays.values():
            if id(overlay) in self._adapters:
                self._close(id(overlay))

    def close(self) -> None:
        for overlays in self._viewer_dicts:
            disconnect_events(overlays.events, self)
        for key in list(self._adapters):
            self._close(key)

    # -- drawing -----------------------------------------------------------------------
    def _shown(self, overlays: Any) -> list[BovistaOverlay]:
        adapters = [self._adapters[id(o)][1] for o in overlays.values() if id(o) in self._adapters]
        return sorted((a for a in adapters if a is not None and a.is_shown()), key=lambda a: (a.overlay.order, a.priority))

    def draw_for_layer(self, gpu: Any, layer: Any) -> list[Any]:
        """What goes right on top of a layer."""
        return [
            visual
            for adapter in self._shown(layer._overlays)
            if not isinstance(adapter, CanvasOverlay)
            for visual in adapter.draw(gpu)
        ]

    def draw(self, gpu: Any) -> list[Any]:
        """What goes on top of all layers."""
        in_scene, on_canvas = (self._shown(overlays) for overlays in self._viewer_dicts)
        visuals = [visual for adapter in in_scene for visual in adapter.draw(gpu)]
        tiled = [adapter for adapter in on_canvas if isinstance(adapter, CanvasOverlay)]
        for layer in self._canvas.viewer.layers:
            tiled += [adapter for adapter in self._shown(layer._overlays) if isinstance(adapter, CanvasOverlay)]
        visuals += self._draw_tiled(gpu, tiled)
        for adapter in on_canvas:
            if not isinstance(adapter, CanvasOverlay):
                visuals += adapter.draw(gpu)
        return visuals

    def _draw_tiled(self, gpu: Any, adapters: list[CanvasOverlay]) -> list[Any]:
        """Line up the overlays that share a corner or an edge."""
        height, width = self._canvas.size
        tiling = self._canvas.viewer.canvas.overlay_tiling
        pad_x, pad_y = tiling.padding
        offsets = {position: [pad_x, pad_y] for position in CanvasPosition}
        visuals = []
        for adapter in adapters:
            position = CanvasPosition(adapter.overlay.position)
            w, h = adapter.size = adapter.measure()
            offset_x, offset_y = offsets[position]
            if str(getattr(tiling, str(position))) == 'horizontal':
                offsets[position][0] += w + pad_x
            else:
                offsets[position][1] += h + pad_y
            vertical, _, horizontal = str(position).partition('_')
            x = {'left': offset_x, 'center': (width - w) / 2, 'right': width - w - offset_x}[horizontal]
            y = {'top': offset_y, 'middle': (height - h) / 2, 'bottom': height - h - offset_y}[vertical]
            visuals += adapter.draw_at(gpu, x, y)
        return visuals


__all__ = ['Overlays']
