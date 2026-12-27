"""BovistaCanvas: drop-in replacement for ``napari._vispy.canvas.VispyCanvas``.

Implements what napari's Qt code uses from a canvas, both napari's
``CanvasBackend`` protocol and what napari 0.10 reaches into instead
(``_scene_canvas``, ``add_layer_visual_mapping``, ``font_info``).

Nothing is kept in sync between events: each frame reads the camera, the layer
order and every layer adapter's state from the napari model.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.settings import get_settings
from napari.utils._proxies import ReadOnlyWrapper
from napari.utils.colormaps.standardize_color import transform_color
from napari.utils.events import disconnect_events
from napari.utils.interactions import (
    mouse_double_click_callbacks,
    mouse_move_callbacks,
    mouse_press_callbacks,
    mouse_release_callbacks,
    mouse_wheel_callbacks,
)
from napari.utils.notifications import show_warning
from qtpy import QtCore, QtGui

from napari_bovista.camera import BovistaCamera
from napari_bovista.events import MouseEvent, QtEventTranslator
from napari_bovista.overlays import Overlays
from napari_bovista.viewbox import Viewbox, viewboxes
from napari_bovista.widget import CanvasWidget

if TYPE_CHECKING:
    from napari.components import ViewerModel
    from napari.layers import Layer

    from napari_bovista.layers.base import BovistaBaseLayer

# Mostly they wait for storage, so there are more than most computers have cores.
LOADER_THREADS = 32

# Supplying the coarse chunks that are missing can make bovista ask for others,
# so ask again until it's satisfied. Bounded in case a layer can't fit its atlas.
MAX_SERVE_ROUNDS = 16
# How long a frame may take to upload chunks that arrived. The rest wait for the next one.
MAX_UPLOAD_SECONDS = 0.012


class _SceneCanvasShim:
    """What napari 0.10 reaches for via ``canvas._scene_canvas``."""

    def __init__(self, translator: QtEventTranslator, native: Any) -> None:
        self._backend = translator  # provides _keyEvent(emitter, qevent)
        self.events = translator.events
        self.native = native

    @property
    def size(self) -> tuple[int, int]:
        return self.native.width(), self.native.height()


class BovistaCanvas:
    """bovista implementation of napari's canvas backend."""

    def __init__(
        self,
        viewer: ViewerModel,
        key_map_handler: Any,
        font_manager: Any = None,
        font_family: str = 'Open Sans',
        *,
        parent: Any = None,
        size: tuple[int, int] = (600, 800),
        widget_class: Any = CanvasWidget,
        **kwargs: Any,
    ) -> None:
        self.viewer = viewer
        self.max_texture_sizes = None  # bovista has no per-layer limit
        self.layer_to_visual: dict[Layer, BovistaBaseLayer] = {}
        self.grid_cameras: list[Any] = []
        self._closing = False
        self._disconnected = False
        self._world_units_changed = True
        self._font_info = SimpleNamespace(face=font_family, font_manager=font_manager)
        self._executor: ThreadPoolExecutor | None = None
        self._drawn: list[BovistaBaseLayer] = []

        self._translator = QtEventTranslator()
        h, w = size
        self._native = widget_class(self._translator, self._draw_scene, parent, (w, h))
        self._scene_canvas = _SceneCanvasShim(self._translator, self._native)
        self.camera = BovistaCamera(viewer.scene.camera, viewer.dims)

        events = self._translator.events
        events.key_press.connect(key_map_handler.on_key_press)
        events.key_release.connect(key_map_handler.on_key_release)
        events.mouse_double_click.connect(self._on_mouse_double_click)
        events.mouse_move.connect(self._on_mouse_move)
        events.mouse_press.connect(self._on_mouse_press)
        events.mouse_release.connect(self._on_mouse_release)
        events.mouse_wheel.connect(self._on_mouse_wheel)
        self._native.resized.connect(self._on_widget_resize)
        self._native.destroyed.connect(self._disconnect)

        camera = viewer.scene.camera
        for name in ('center', 'zoom', 'angles', 'perspective', 'orientation'):
            getattr(camera.events, name).connect(self.update)
        camera.events.zoom.connect(self._on_cursor)
        viewer.cursor.events.style.connect(self._on_cursor)
        viewer.cursor.events.size.connect(self._on_cursor)
        viewer.events.theme.connect(self._on_bgcolor_change)
        viewer.canvas.events.background_color_override.connect(self._on_bgcolor_change)
        viewer.canvas.events.size.connect(self._on_model_size_change)
        viewer.canvas.overlays._zoom_box.events.zoom_area.connect(self._on_boxzoom)
        for name in ('enabled', 'stride', 'shape', 'spacing'):
            getattr(viewer.canvas.grid.events, name).connect(self.update)
        viewer.dims.events.ndisplay.connect(self.update, position='last')
        viewer.dims.events.point.connect(self.update)
        viewer.layers.events.reordered.connect(self.update)
        viewer.layers.events.removed.connect(self._on_layer_removed)
        viewer.layers.events.units.connect(self._on_units_change)

        # what overlays show, other than their own settings
        viewer.events.mouse_over_canvas.connect(self.update)
        viewer.cursor.events.position.connect(self._on_cursor_position)
        viewer.dims.events.order.connect(self.update)
        viewer.dims.events.range.connect(self.update)
        viewer.dims.events.axis_labels.connect(self.update)
        viewer.canvas.overlay_tiling.events.connect(self.update)
        get_settings().appearance.events.font_size.connect(self._on_font_size)

        self.overlays = Overlays(self)
        self._on_bgcolor_change()

    # -- Qt --------------------------------------------------------------------
    @property
    def native(self) -> CanvasWidget:
        return self._native

    @property
    def events(self) -> Any:
        return self._translator.events

    @property
    def destroyed(self) -> Any:
        return self._native.destroyed

    @property
    def screen_changed(self) -> Any:
        return self.update

    @property
    def size(self) -> tuple[int, int]:
        """(height, width) in logical pixels, like VispyCanvas."""
        return self._native.height(), self._native.width()

    @size.setter
    def size(self, size: tuple[int, int]) -> None:
        h, w = (int(s) for s in size)
        self._native.resize(w, h)
        self._on_widget_resize()  # Qt puts off resize events of hidden widgets

    @property
    def cursor(self) -> Any:
        return self._native.cursor()

    @cursor.setter
    def cursor(self, q_cursor: Any) -> None:
        self._native.setCursor(q_cursor)

    @property
    def bgcolor(self) -> np.ndarray:
        return self._bgcolor

    @bgcolor.setter
    def bgcolor(self, value: Any) -> None:
        self._bgcolor = transform_color(value)[0]
        self.update()

    def _on_bgcolor_change(self, event: Any = None) -> None:
        self.bgcolor = self.viewer.canvas.background_color

    def _set_theme_change(self, theme: str) -> None:
        self._on_bgcolor_change()

    def font_info(self) -> Any:
        return self._font_info

    def update(self, *args: Any) -> None:
        """Draw a new frame soon."""
        if not self._closing:
            self._native.update()

    @property
    def pixel_ratio(self) -> float:
        """Physical pixels per logical one."""
        return self._native.devicePixelRatioF()

    @property
    def redraw_soon(self) -> Any:
        """Like :meth:`update`, but can be called from any thread."""
        return self._native.redraw_soon

    def keep_loading(self) -> None:
        """Take in data that isn't in view yet."""
        if not self._closing:
            self._native.keep_loading()

    @property
    def keep_loading_soon(self) -> Any:
        """Like :meth:`keep_loading`, but can be called from any thread."""
        return self._native.keep_loading_soon

    @property
    def executor(self) -> ThreadPoolExecutor:
        """Threads for loading chunks."""
        if self._executor is None:
            self._executor = ThreadPoolExecutor(LOADER_THREADS, 'napari-bovista')
        return self._executor

    def dispatch_key_press(self, event: Any) -> None:
        self._translator._keyEvent(self._translator.events.key_press, event)

    def dispatch_key_release(self, event: Any) -> None:
        self._translator._keyEvent(self._translator.events.key_release, event)

    def close(self) -> None:
        self._closing = True
        self._native.close()

    def delete(self) -> None:
        self._disconnect()
        # Python may take a while to find that the rest of this is garbage
        self._native.release_gpu()
        self._native.deleteLater()

    # -- drawing ------------------------------------------------------------------
    def _draw_scene(self, gpu: Any) -> None:
        """Bring ``gpu``'s scene up to date with the model. Called for each frame."""
        self.viewer.dims._play_ready = True  # unless it turns out that something is missing
        gpu.clear_visuals()
        gpu.set_background_color(*(float(c) for c in self._bgcolor[:3]))
        if self._closing:
            return
        self._update_world_units()
        self._tell_layers_whats_in_view()
        boxes = viewboxes(self.viewer)
        ratio = self.pixel_ratio
        # All viewboxes look the same to the camera. Whole pixels can make them
        # slightly smaller than in the model, but don't change the zoom.
        viewport = boxes[0].viewport(ratio)
        size = self._native.physical_size() if viewport is None else viewport[2:]
        self.camera.apply(gpu, self._scene_bounds_xyz(), (size[0] / ratio, size[1] / ratio))

        drawn = []
        for box in boxes:
            viewport = box.viewport(ratio)
            first_visible = True
            for layer in (self.viewer.layers[i] for i in box.layers):
                adapter = self.layer_to_visual.get(layer)
                if adapter is None:
                    continue
                adapter.first_visible = first_visible and layer.visible
                first_visible = first_visible and not layer.visible
                visuals = adapter.draw(gpu)
                if visuals:
                    drawn.append(adapter)
                for visual in [*visuals, *self.overlays.draw_for_layer(gpu, layer)]:
                    gpu.add(visual, viewport)
        for visual, viewport in self.overlays.draw(gpu, boxes):
            gpu.add(visual, viewport)

        start = time.perf_counter()
        for i in range(1, MAX_SERVE_ROUNDS + 1):
            gpu.prepare()
            has_time = i < MAX_SERVE_ROUNDS and time.perf_counter() - start < MAX_UPLOAD_SECONDS
            # a list, so that every layer gets its turn
            if not any([adapter.serve(has_time) for adapter in drawn]):
                break
        self._drawn = drawn
        # napari waits for this before it plays the next step
        self.viewer.dims._play_ready = not self.is_loading

    @property
    def is_waiting_for_slice(self) -> bool:
        """Whether a layer in view moved to a slice that isn't all there."""
        return any(adapter.is_waiting_for_slice for adapter in self._drawn)

    @property
    def is_loading(self) -> bool:
        """Whether anything in view is missing, or of the slices that are probably next."""
        return any(adapter.is_loading for adapter in self._drawn)

    def _tell_layers_whats_in_view(self) -> None:
        """Let napari pick what to load, for layers that leave that to it."""
        if self.viewer._slicing_deferred:
            return
        zoom = self.viewer.scene.camera.zoom
        viewbox = self.viewer.canvas.viewbox_size(self.viewer.layers)
        corners = np.array([
            self.viewer.canvas_to_world((0, 0), (0, 0)),
            self.viewer.canvas_to_world(viewbox, (0, 0)),
        ])
        for layer in self.viewer.layers:
            adapter = self.layer_to_visual.get(layer)
            if adapter is not None and not adapter.follows_canvas_level:
                layer.scale_factor = 1 / zoom
                continue
            axes = sorted(layer._slice_input.displayed)
            if len(axes) <= self.viewer.dims.ndisplay:
                axes = list(self.viewer.dims.displayed[-len(axes) :])
            layer._update_draw(
                scale_factor=1 / zoom,
                corner_pixels_displayed=corners[:, axes],
                shape_threshold=viewbox,
            )

    def _scene_bounds_xyz(self) -> tuple[np.ndarray, np.ndarray]:
        displayed = list(self.viewer.dims.displayed)
        bounds = np.zeros((2, 3))
        if len(self.viewer.layers):
            extent = np.asarray(self.viewer.layers.extent.world)[:, displayed]
            bounds[:, : len(displayed)] = np.nan_to_num(extent[:, ::-1])
        # layer extents end at pixel centers in places; leave room for the rest
        margin = 1 + 0.01 * np.ptp(bounds, axis=0)
        return bounds[0] - margin, bounds[1] + margin

    def _update_world_units(self) -> None:
        if not self._world_units_changed:
            return
        self._world_units_changed = False
        units = self.viewer.layers.extent.units
        if units is None and len(self.viewer.layers) > 0:
            show_warning('Inconsistent units across layers; units will not be used for rendering.')
        for adapter in self.layer_to_visual.values():
            adapter.set_world_units(units)

    def screenshot(self) -> QtGui.QImage:
        """Render and return the current view, in physical pixels."""
        QtCore.QCoreApplication.processEvents()  # apply pending resizes
        return self._native.render_to_qimage()

    def enable_dims_play(self, *args: Any) -> None:
        self.viewer.dims._play_ready = True

    # -- layers ----------------------------------------------------------------------
    def add_visual_for_layer(self, layer: Layer) -> BovistaBaseLayer:
        from napari_bovista.layers import create_bovista_layer

        adapter = create_bovista_layer(layer)
        self.add_layer_visual_mapping(layer, adapter)
        return adapter

    def add_layer_visual_mapping(self, napari_layer: Layer, adapter: BovistaBaseLayer) -> None:
        self.layer_to_visual[napari_layer] = adapter
        adapter.attach(self)
        napari_layer.events.units.connect(self._on_units_change)
        napari_layer.events.name.connect(self.update)
        self.overlays.add_layer(napari_layer)
        self._on_units_change()

    def _on_layer_removed(self, event: Any) -> None:
        self._disconnect_layer(event.value)
        self._on_units_change()

    def _disconnect_layer(self, layer: Layer) -> None:
        disconnect_events(layer.events, self)
        self.overlays.remove_layer(layer)
        self.layer_to_visual.pop(layer).close()

    def _on_units_change(self, event: Any = None) -> None:
        self._world_units_changed = True
        self.update()

    # -- viewer events ------------------------------------------------------------------
    def _on_widget_resize(self) -> None:
        if self._closing:
            return
        with self.viewer.canvas.events.size.blocker(self._on_model_size_change):
            self.viewer.canvas.size = self.size
        self.update()

    def _on_model_size_change(self) -> None:
        if tuple(self.viewer.canvas.size) != self.size:
            self.size = self.viewer.canvas.size

    def _on_boxzoom(self, zoom_area: Any) -> None:
        box = np.abs(np.diff(self.viewer.canvas.overlays._zoom_box.position, axis=0))
        h, w = self.viewer.canvas.viewbox_size(self.viewer.layers)
        camera = self.viewer.scene.camera
        camera.zoom = camera.zoom * np.min(np.array([w, h]) / box)
        camera.center = tuple(np.mean(zoom_area, axis=0))

    def _on_cursor(self, event: Any = None) -> None:
        from napari._vispy.utils.cursor import QtCursorVisual  # pure Qt helper

        style = self.viewer.cursor.style
        circle = self.viewer.canvas.overlays._brush_circle
        circle.visible = False
        if style in {'square', 'circle', 'circle_frozen'}:
            size = self.viewer.cursor.size
            if self.viewer.cursor.scaled:
                size *= self.viewer.scene.camera.zoom
            size = int(size)
            if (size < 8 or size > min(*self.size) - 4) and style != 'circle_frozen':
                self.cursor = QtCursorVisual['cross'].value
            elif style == 'square':
                self.cursor = QtCursorVisual.square(size)
            else:
                # frozen while a key changes the size of the brush
                circle.position_is_frozen = style == 'circle_frozen'
                circle.size = size
                circle.visible = True
                self.cursor = QtCursorVisual['standard'].value if circle.position_is_frozen else QtCursorVisual.blank()
        elif style == 'crosshair':
            self.cursor = QtCursorVisual.crosshair()
        else:
            self.cursor = QtCursorVisual[style].value

    def _on_cursor_position(self, event: Any = None) -> None:
        if self.viewer.scene.overlays.crosshair.visible:
            self.update()

    def _on_font_size(self, event: Any = None) -> None:
        for adapter in self.layer_to_visual.values():
            adapter._on_data_change()  # its text may use the default size
        self.update()

    # -- mouse --------------------------------------------------------------------------
    def _viewbox_at(self, pos: Any) -> Viewbox | None:
        """The viewbox at a canvas position (x, y), if there are layers in it."""
        boxes = viewboxes(self.viewer)
        if not self.viewer.canvas.grid.enabled:
            return boxes[0]
        return next((box for box in boxes if box.layers and box.contains(pos)), None)

    def _view_direction_at(self, event_pos: Any, viewbox: Viewbox) -> np.ndarray | None:
        """nD direction of the view ray through a canvas position (x, y)."""
        dims = self.viewer.dims
        camera = self.viewer.scene.camera
        if dims.ndisplay == 2:
            return None
        if dims.ndim == 2:
            return camera.calculate_nd_view_direction(dims.ndim, dims.displayed)
        displayed = list(dims.displayed)
        direction = np.asarray(camera.view_direction, float)
        if camera.perspective > 0:
            clicked = np.asarray(self.viewer.canvas_to_world(tuple(event_pos[::-1]), viewbox.position))[displayed]
            distance = (min(viewbox.size) / camera.zoom / 2) / np.tan(np.radians(camera.perspective) / 2)
            eye = np.asarray(camera.center, float) - direction * distance
            direction = clicked - eye
        nd = np.zeros(dims.ndim)
        nd[displayed] = direction / np.linalg.norm(direction)
        return nd

    def _process_mouse_event(self, mouse_callbacks: Any, event: MouseEvent) -> None:
        pressed = event.press_event
        if (
            event.type == 'mouse_press'
            and event.last_event is not None
            and event.last_event.type == 'mouse_press'
            and event.buttons == event.last_event.buttons
        ):
            # the release got lost, so this press starts a new drag
            self._translator.press_event = pressed = None

        viewer = self.viewer
        # a drag belongs to the viewbox it began in
        viewbox = self._viewbox_at(event.pos if pressed is None else pressed.pos)
        viewer.cursor.viewbox = None if viewbox is None else viewbox.position
        if viewbox is None:
            event.handled = True
            return
        self.camera.set_viewbox(viewbox)

        camera = viewer.scene.camera
        displayed = list(viewer.dims.displayed)
        event.view_direction = self._view_direction_at(event.pos, viewbox)
        event.up_direction = camera.calculate_nd_up_direction(viewer.dims.ndim, displayed)
        event.camera_zoom = camera.zoom
        event.position = viewer.canvas_to_world(tuple(event.pos[::-1]), viewbox.position)
        event.dims_displayed = displayed
        event.dims_point = list(viewer.dims.point)
        event.viewbox = viewbox.position
        viewer.cursor._view_direction = event.view_direction
        viewer.cursor.position = tuple(event.position)

        read_only = ReadOnlyWrapper(event, exceptions=('handled',))
        mouse_callbacks(viewer, read_only)
        active = viewer.layers.selection.active
        if active is not None:
            mouse_callbacks(active, read_only)

        # napari's bindings come first; the camera only gets what they leave
        if not event.handled and self.camera.handle_mouse(event):
            event.handled = True

    def pinch(self, pos: Any, delta: Any, scale: float) -> None:
        """Move and zoom the camera with two fingers."""
        viewbox = self._viewbox_at(pos)
        if viewbox is not None:
            self.camera.set_viewbox(viewbox)
            self.camera.pinch(pos, delta, scale)

    def _on_mouse_double_click(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_double_click_callbacks, event)

    def _on_mouse_move(self, event: MouseEvent) -> None:
        circle = self.viewer.canvas.overlays._brush_circle
        if not circle.position_is_frozen:
            circle.position = tuple(int(p) for p in event.pos)
        self._process_mouse_event(mouse_move_callbacks, event)

    def _on_mouse_press(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_press_callbacks, event)

    def _on_mouse_release(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_release_callbacks, event)

    def _on_mouse_wheel(self, event: MouseEvent) -> None:
        self._process_mouse_event(mouse_wheel_callbacks, event)

    # -- teardown -------------------------------------------------------------------------
    def _disconnect(self, *args: Any) -> None:
        """Drop every model connection, when the canvas goes away."""
        if self._disconnected:
            return
        self._disconnected = self._closing = True
        for layer in list(self.layer_to_visual):
            self._disconnect_layer(layer)
        self.overlays.close()
        get_settings().appearance.events.font_size.disconnect(self._on_font_size)
        if self._executor is not None:
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor = None
        viewer = self.viewer
        for group in (
            viewer.events,
            viewer.scene.camera.events,
            viewer.dims.events,
            viewer.layers.events,
            viewer.cursor.events,
            viewer.canvas.events,
            viewer.canvas.grid.events,
            viewer.canvas.overlay_tiling.events,
        ):
            disconnect_events(group, self)
        viewer.canvas.overlays._zoom_box.events.zoom_area.disconnect(self._on_boxzoom)


__all__ = ['BovistaCanvas']
