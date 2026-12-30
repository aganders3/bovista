"""A page that only shows a napari viewer. It moves a camera of its own, and changes nothing else."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from napari.components import Camera, ViewerModel
from napari.utils.events import EmitterGroup, Event
from napari.utils.key_bindings import KeymapHandler

from napari_bovista.canvas import BovistaCanvas
from napari_bovista.web.session import PageSession

if TYPE_CHECKING:
    from collections.abc import Callable

    from napari_bovista.events import MouseEvent

# These come from strangers.
MAX_SIDE = 8192  # pixels of a page's width and height
MAX_VIDEO_PIXELS = 3840 * 2160  # in all, if they're drawn here


class _OwnCanvas:
    """The viewer's canvas model, except for the size."""

    def __init__(self, model: Any, size: tuple[int, int]) -> None:
        self._model = model
        self.size = size

    def __getattr__(self, name: str) -> Any:
        return getattr(self._model, name)

    def viewbox_size(self, layers: Any) -> tuple[float, float]:
        return type(self._model).viewbox_size(self, layers)


class View:
    """Stands in for a viewer, with a camera and a canvas size of its own.

    The rest is the viewer's, and is only to be read. While ``is_following``, the camera shows what
    the viewer's does.
    """

    def __init__(self, viewer: ViewerModel, size: tuple[int, int]) -> None:
        self._viewer = self.__wrapped__ = viewer
        self.scene = SimpleNamespace(camera=Camera(), overlays=viewer.scene.overlays)
        self.canvas = _OwnCanvas(viewer.canvas, size)
        # what fitting the view emits isn't about the viewer
        self.events = EmitterGroup(source=self, theme=Event, mouse_over_canvas=Event, reset_view=Event)
        viewer.events.theme.connect(self.events.theme)
        self._is_copying = False
        self.is_following = True
        self.scene.camera.events.connect(self._on_own_camera)
        viewer.scene.camera.events.connect(self._copy_camera)
        viewer.canvas.events.size.connect(self._copy_camera)
        # the old view makes no sense with these
        self._resets = [viewer.dims.events.ndisplay, viewer.dims.events.order, viewer.canvas.grid.events.enabled]
        for emitter in self._resets:
            emitter.connect(self.follow)
        self._copy_camera()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._viewer, name)

    # these use the camera and the canvas, so ours
    canvas_to_world = ViewerModel.canvas_to_world
    reset_view = ViewerModel.reset_view
    fit_to_view = ViewerModel.fit_to_view
    _get_2d_camera_zoom = ViewerModel._get_2d_camera_zoom
    _get_3d_camera_zoom = ViewerModel._get_3d_camera_zoom

    def close(self) -> None:
        self._viewer.events.theme.disconnect(self.events.theme)
        self._viewer.scene.camera.events.disconnect(self._copy_camera)
        self._viewer.canvas.events.size.disconnect(self._copy_camera)
        for emitter in self._resets:
            emitter.disconnect(self.follow)

    def follow(self, event: Any = None) -> None:
        self.is_following = True
        self._copy_camera()

    def resize(self, size: tuple[int, int]) -> None:
        self.canvas.size = size
        self._copy_camera()

    def _on_own_camera(self, event: Any = None) -> None:
        if not self._is_copying:
            self.is_following = False

    def _copy_camera(self, event: Any = None) -> None:
        if not self.is_following:
            return
        camera = self._viewer.scene.camera
        # so that everything in the viewer's canvas is in this one too
        scale = min(own / max(size, 1) for own, size in zip(self.canvas.size, self._viewer.canvas.size, strict=True))
        self._is_copying = True
        try:
            self.scene.camera.update({
                'center': camera.center, 'zoom': camera.zoom * scale, 'angles': camera.angles,
                'perspective': camera.perspective, 'orientation': camera.orientation,
            })
        finally:
            self._is_copying = False


class SpectatorCanvas(BovistaCanvas):
    """Draws the viewer's layers without telling them, and only lets the mouse move the camera."""

    is_main = False
    acts_for_viewer = False

    def _process_mouse_event(self, mouse_callbacks: Any, event: MouseEvent) -> None:
        pressed = event.press_event
        viewbox = self._viewbox_at(event.pos if pressed is None else pressed.pos)
        if viewbox is not None:
            self.camera.set_viewbox(viewbox)
            self.camera.handle_mouse(event)

    def _on_mouse_move(self, event: MouseEvent) -> None:
        self._process_mouse_event(None, event)

    def _on_cursor(self, event: Any = None) -> None:
        """The cursor is for the viewer's tools."""


def _room(message: dict[str, Any], render: str) -> dict[str, Any]:
    """A page's size, within reason."""
    if not math.isfinite(message['ratio']):
        raise ValueError('Not a number')
    width, height = (min(max(int(message[name]), 1), MAX_SIDE) for name in ('width', 'height'))
    ratio = min(max(float(message['ratio']), 0.1), MAX_SIDE / max(width, height))
    if render == 'server':
        ratio = min(ratio, math.sqrt(MAX_VIDEO_PIXELS / (width * height)))
    return {'width': width, 'height': height, 'ratio': ratio}


class SpectatorSession(PageSession):
    """What a page can do here are the ``_receive_...`` of this class and its base, which has none that edit."""

    def __init__(
        self, viewer: ViewerModel, send: Callable[[Any], None], size: dict[str, Any], render: str = 'browser'
    ) -> None:
        self._render = render
        size = _room(size, render)
        shape = size['height'], size['width']
        self.view = View(viewer, shape)
        super().__init__(self.view, send)
        self._make_canvas(SpectatorCanvas, KeymapHandler(), shape, size['ratio'], render, self._report)
        self._start()

    def close(self) -> None:
        super().close()
        self.view.close()

    def set_share(self, share: float) -> None:
        """How much of the viewer's time may go to drawing for this page."""
        self.canvas.native.max_share = share

    def _report(self, message: str) -> None:
        self._send({'type': 'notice', 'severity': 'error', 'message': message})

    def _state(self) -> dict[str, Any]:
        return super()._state() | {'following': self.view.is_following}

    # -- from the browser ----------------------------------------------------------------
    def receive(self, message: dict[str, Any]) -> None:
        if not all(math.isfinite(value) for value in message.values() if isinstance(value, float)):
            raise ValueError('Not a number')  # the camera would keep it
        super().receive(message)

    def _receive_resize(self, message: dict) -> None:
        size = _room(message, self._render)
        self.canvas.native.set_pixel_ratio(size['ratio'])
        self.view.resize((size['height'], size['width']))
        self.canvas.size = size['height'], size['width']

    def _receive_mouse(self, message: dict) -> None:
        self._dispatch_mouse(message)

    def _receive_home(self, message: dict) -> None:
        self.view.reset_view()
        self.view.is_following = False  # even if that's the same

    def _receive_follow(self, message: dict) -> None:
        self.view.follow()
        self._on_model_change()
