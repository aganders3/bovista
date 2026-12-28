"""One browser's view of a napari viewer."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Any

from napari.settings import get_settings
from napari.utils.action_manager import action_manager
from napari.utils.key_bindings import KeymapHandler
from qtpy import QtCore, QtGui

from napari_bovista.canvas import BovistaCanvas
from napari_bovista.web.remote import RemoteViewer
from napari_bovista.widget import CanvasWidget

if TYPE_CHECKING:
    from collections.abc import Callable

    from napari.components import ViewerModel

logger = logging.getLogger(__name__)

_Qt = QtCore.Qt
_MODIFIERS = {
    'Shift': _Qt.KeyboardModifier.ShiftModifier,
    'Control': _Qt.KeyboardModifier.ControlModifier,
    'Alt': _Qt.KeyboardModifier.AltModifier,
    'Meta': _Qt.KeyboardModifier.MetaModifier,
}
_BUTTONS = [
    _Qt.MouseButton.LeftButton, _Qt.MouseButton.MiddleButton, _Qt.MouseButton.RightButton,
    _Qt.MouseButton.BackButton, _Qt.MouseButton.ForwardButton,
]  # in the order of the DOM's ``button``
_BUTTON_BITS = {
    1: _Qt.MouseButton.LeftButton, 2: _Qt.MouseButton.RightButton, 4: _Qt.MouseButton.MiddleButton,
    8: _Qt.MouseButton.BackButton, 16: _Qt.MouseButton.ForwardButton,
}  # of the DOM's ``buttons``
_KEYS = {
    ' ': 'Space', 'ArrowLeft': 'Left', 'ArrowRight': 'Right', 'ArrowUp': 'Up', 'ArrowDown': 'Down',
    'Enter': 'Return',
}
_CURSORS = {
    _Qt.CursorShape.ArrowCursor: 'default',
    _Qt.CursorShape.BlankCursor: 'none',
    _Qt.CursorShape.CrossCursor: 'crosshair',
    _Qt.CursorShape.PointingHandCursor: 'pointer',
    _Qt.CursorShape.OpenHandCursor: 'grab',
    _Qt.CursorShape.ClosedHandCursor: 'grabbing',
}
_MOUSE_EVENTS = {
    'press': (QtCore.QEvent.Type.MouseButtonPress, 'mousePressEvent'),
    'move': (QtCore.QEvent.Type.MouseMove, 'mouseMoveEvent'),
    'release': (QtCore.QEvent.Type.MouseButtonRelease, 'mouseReleaseEvent'),
    'double_click': (QtCore.QEvent.Type.MouseButtonDblClick, 'mouseDoubleClickEvent'),
}


def _bind_shortcuts() -> None:
    """Connect the shortcuts in napari's settings to its actions, as its window does."""
    for action, shortcuts in get_settings().shortcuts.shortcuts.items():
        action_manager.unbind_shortcut(action)
        for shortcut in shortcuts:
            action_manager.bind_shortcut(action, shortcut)


def _combine(flags: list[Any], none: Any) -> Any:
    return functools.reduce(lambda a, b: a | b, flags, none)


def _modifiers(message: dict) -> Any:
    return _combine([_MODIFIERS[m] for m in message.get('modifiers', ())], _Qt.KeyboardModifier.NoModifier)


class RemoteWidget(CanvasWidget):
    """A canvas widget that's never shown, but sends its frames to a browser.

    The next frame is only drawn once the browser is done with the last. So a slow
    browser or connection gets fewer frames, not a queue of old ones.
    """

    def __init__(self, *args: Any, send: Callable[[bytes], None], ratio: float) -> None:
        self._send = send
        self._ratio = ratio
        self._needs_frame = False
        self._waiting = False
        super().__init__(*args)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._draw_frame)

    def devicePixelRatioF(self) -> float:  # noqa: N802
        return self._ratio

    def _ready_gpu(self) -> RemoteViewer:
        if self._gpu is None:
            self._gpu = RemoteViewer(*self.physical_size())
        self._gpu.resize(*self.physical_size())
        return self._gpu

    def update(self) -> None:
        self._needs_frame = True
        if not self._waiting:
            self._timer.start(0)

    def _draw_frame(self) -> None:
        if self._waiting:
            return
        self._needs_frame = False
        gpu = self._ready_gpu()
        try:
            self._draw_scene(gpu)
        except Exception:  # PyQt would end the process
            logger.exception('Could not draw a frame')
            return
        self._waiting = True
        self._send(gpu.flush())

    def on_drawn(self, wanted: dict[str, list[int]]) -> None:
        """The browser drew the last frame, and is missing these chunks."""
        self._waiting = False
        if self._ready_gpu().on_wanted(wanted) or self._needs_frame:
            self.update()

    def render_to_qimage(self) -> QtGui.QImage:
        raise NotImplementedError('the frames of a web canvas are only in the browser')


class Session:
    """Connects a viewer to a browser. ``send`` takes bytes (frames) or a dict (state)."""

    def __init__(self, viewer: ViewerModel, send: Callable[[Any], None], size: dict[str, Any]) -> None:
        self.viewer = viewer
        self._send = send
        self._sent_state: Any = None
        _bind_shortcuts()
        self._keys = KeymapHandler()
        self.canvas = BovistaCanvas(
            viewer,
            self._keys,
            size=(size['height'], size['width']),
            widget_class=functools.partial(RemoteWidget, send=self._send_frame, ratio=size['ratio']),
        )
        self.canvas._on_widget_resize()
        viewer.layers.events.inserted.connect(self._on_layer_inserted)
        viewer.layers.selection.events.active.connect(self._on_active_layer)
        for layer in viewer.layers:
            self.canvas.add_visual_for_layer(layer)
        self._on_active_layer()
        self.canvas.update()

    def close(self) -> None:
        self.viewer.layers.events.inserted.disconnect(self._on_layer_inserted)
        self.viewer.layers.selection.events.active.disconnect(self._on_active_layer)
        self.canvas.delete()

    def _on_layer_inserted(self, event: Any) -> None:
        self.canvas.add_visual_for_layer(event.value)
        self.canvas.update()

    def _on_active_layer(self, event: Any = None) -> None:
        active = self.viewer.layers.selection.active
        self._keys.keymap_providers = [self.viewer] if active is None else [active, self.viewer]
        self.canvas.update()

    # -- to the browser ----------------------------------------------------------------
    def _send_frame(self, frame: bytes) -> None:
        # whatever changes the page's controls also causes a frame
        state = self._state()
        if state != self._sent_state:
            self._sent_state = state
            self._send(state)
        self._send(frame)

    def _state(self) -> dict[str, Any]:
        """What the page's controls show."""
        viewer = self.viewer
        dims = viewer.dims
        active = viewer.layers.selection.active
        return {
            'type': 'state',
            'ndisplay': dims.ndisplay,
            'grid': viewer.canvas.grid.enabled,
            'cursor': _CURSORS.get(self.canvas.cursor.shape(), 'crosshair'),
            'sliders': [
                {'axis': axis, 'label': str(dims.axis_labels[axis]), 'step': int(dims.current_step[axis]),
                 'steps': int(dims.nsteps[axis])}
                for axis in dims.not_displayed
                if dims.nsteps[axis] > 1
            ],
            'layers': [
                {
                    'name': layer.name,
                    'type': type(layer).__name__,
                    'visible': bool(layer.visible),
                    'opacity': float(layer.opacity),
                    'active': layer is active,
                    'mode': str(layer.mode),
                    'modes': [str(m) for m in layer._modeclass],
                }
                for layer in reversed(viewer.layers)
            ],
        }

    # -- from the browser ----------------------------------------------------------------
    def receive(self, message: dict[str, Any]) -> None:
        getattr(self, f'_receive_{message["type"]}')(message)

    def _receive_drawn(self, message: dict) -> None:
        self.canvas.native.on_drawn(message['wanted'])

    def _receive_error(self, message: dict) -> None:
        logger.error('In the browser: %s', message['message'])

    def _receive_resize(self, message: dict) -> None:
        self.canvas.native._ratio = message['ratio']
        self.canvas.size = message['height'], message['width']

    def _receive_mouse(self, message: dict) -> None:
        position = QtCore.QPointF(message['x'], message['y'])
        buttons = _combine(
            [button for bit, button in _BUTTON_BITS.items() if message['buttons'] & bit], _Qt.MouseButton.NoButton
        )
        widget = self.canvas.native
        if message['event'] == 'wheel':
            widget.wheelEvent(QtGui.QWheelEvent(
                position, position, QtCore.QPoint(), QtCore.QPoint(round(message['dx']), round(message['dy'])),
                buttons, _modifiers(message), _Qt.ScrollPhase.NoScrollPhase, False,
            ))
            return
        event_type, method = _MOUSE_EVENTS[message['event']]
        button = _Qt.MouseButton.NoButton if message['button'] < 0 else _BUTTONS[message['button']]
        getattr(widget, method)(
            QtGui.QMouseEvent(event_type, position, position, button, buttons, _modifiers(message))
        )
        if message['event'] in {'press', 'release'}:
            self.canvas.update()  # these can change what the controls show

    def _receive_key(self, message: dict) -> None:
        name = message['key']
        if len(name) == 1 and name != ' ':
            key, text = ord(name.upper()), name
        else:
            key, text = getattr(_Qt.Key, 'Key_' + _KEYS.get(name, name), None), ' ' if name == ' ' else ''
            if key is None:
                return
        pressed = message['event'] == 'press'
        event_type = QtCore.QEvent.Type.KeyPress if pressed else QtCore.QEvent.Type.KeyRelease
        event = QtGui.QKeyEvent(event_type, int(key), _modifiers(message), text)
        (self.canvas.dispatch_key_press if pressed else self.canvas.dispatch_key_release)(event)
        self.canvas.update()

    def _receive_control(self, message: dict) -> None:
        """A change to one of the page's controls."""
        viewer, name, value = self.viewer, message['name'], message.get('value')
        if name == 'step':
            viewer.dims.set_current_step(int(message['axis']), int(value))
        elif name == 'ndisplay':
            viewer.dims.ndisplay = int(value)
            viewer.reset_view()
        elif name == 'grid':
            viewer.canvas.grid.enabled = bool(value)
            viewer.reset_view()
        elif name == 'home':
            viewer.reset_view()
        elif name in {'visible', 'opacity', 'mode'}:
            setattr(viewer.layers[message['layer']], name, value)
        elif name == 'active':
            viewer.layers.selection.active = viewer.layers[message['layer']]
        self.canvas.update()
