"""One browser's view of a napari viewer."""

from __future__ import annotations

import base64
import functools
import logging
import re
import sys
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.settings import get_settings
from napari.utils.action_manager import action_manager
from napari.utils.key_bindings import KeymapHandler
from napari.utils.notifications import notification_manager
from qtpy import QtCore, QtGui

from napari_bovista.canvas import BovistaCanvas
from napari_bovista.web import commands, controls
from napari_bovista.web.widgets import RemoteWidget, VideoWidget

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


_HIDDEN_SHORTCUTS = {  # they need napari's own window
    'napari:toggle_console_visibility', 'napari:show_shortcuts', 'napari:toggle_theme',
}
_PLAY_MODES = ('loop', 'once', 'back_and_forth')
_STATE_INTERVAL_MS = 30
_DETAILS_DELAY_MS = 200


def _png_url(rgba: np.ndarray) -> str:
    image = QtGui.QImage(rgba.tobytes(), rgba.shape[1], rgba.shape[0], QtGui.QImage.Format.Format_RGBA8888)
    data = QtCore.QByteArray()
    buffer = QtCore.QBuffer(data)
    buffer.open(QtCore.QIODevice.OpenModeFlag.WriteOnly)
    image.save(buffer, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(bytes(data)).decode()


def _shortcuts() -> list[dict[str, Any]]:
    """napari's shortcuts, with Mod for Ctrl, or for Cmd if this is a Mac."""
    primary = 'Meta' if sys.platform == 'darwin' else 'Ctrl'
    found = []
    for name, keys in get_settings().shortcuts.shortcuts.items():
        action = action_manager._actions.get(name)
        if action is None or name in _HIDDEN_SHORTCUTS or not keys:
            continue
        provider = getattr(action.keymapprovider, '__name__', '')
        found.append({
            'name': name.removeprefix('napari:'), 'description': action.description.split('\n')[0],
            'layer': None if provider == 'ViewerModel' else provider,
            'keys': [
                ['Mod' if part == primary else part for part in re.split(r'(?<!^)\+(?=.)', str(key))] for key in keys
            ],
        })
    return found


def _axis_name(dims: Any, axis: int) -> str:
    label = str(dims.axis_labels[axis])
    # without names, napari counts from the end
    return f'Axis {axis}' if re.fullmatch(r'-?\d+', label) else label


class Session:
    """Connects a viewer to a browser. ``send`` takes bytes (frames) or a dict (state).

    ``render`` is where frames are drawn: in the 'browser', or here, on the 'server'.
    """

    def __init__(
        self, viewer: ViewerModel, send: Callable[[Any], None], size: dict[str, Any], render: str = 'browser'
    ) -> None:
        self.viewer = viewer
        self._send = send
        self._sent_state: dict[str, Any] = {}
        _bind_shortcuts()
        self._keys = KeymapHandler()
        self.canvas = BovistaCanvas(
            viewer,
            self._keys,
            size=(size['height'], size['width']),
            widget_class=functools.partial(
                {'browser': RemoteWidget, 'server': VideoWidget}[render], send=self._send_frame, ratio=size['ratio']
            ),
        )
        self.canvas._on_widget_resize()
        self.commands = commands.Commands(viewer)
        self._thumbnails: dict[str, bytes] = {}
        self._playing: dict[str, Any] | None = None
        self._status_seconds = 0.0
        self._timers: list[QtCore.QTimer] = []
        self._state_timer = self._make_timer(self._send_state)
        self._details_timer = self._make_timer(self._send_details)
        self._status_timer = self._make_timer(self._send_status)
        self._play_timer = self._make_timer(self._play_next, repeats=True)

        self._emitters = [
            viewer.dims.events, viewer.scene.camera.events, viewer.canvas.grid.events, viewer.layers.events,
            viewer.layers.selection.events,
        ]
        for name in commands.VIEWER_OVERLAYS:
            if (overlay := commands.overlay(viewer, name)) is not None:
                self._emitters.append(overlay.events)
        self._send_catalog()
        viewer.layers.events.inserted.connect(self._on_layer_inserted)
        viewer.layers.selection.events.active.connect(self._on_active_layer)
        for emitter in self._emitters:
            emitter.connect(self._on_model_change)
        notification_manager.notification_ready.connect(self._on_notification)
        for layer in viewer.layers:
            self.canvas.add_visual_for_layer(layer)
        self._on_active_layer()
        self.canvas.update()

    def _make_timer(self, callback: Callable[[], None], repeats: bool = False) -> QtCore.QTimer:
        @functools.wraps(callback)
        def run() -> None:
            try:
                callback()
            except Exception:  # PyQt would end the process
                logger.exception('Could not update the page')

        timer = QtCore.QTimer()
        timer.setSingleShot(not repeats)
        timer.timeout.connect(run)
        self._timers.append(timer)
        return timer

    def close(self) -> None:
        for timer in self._timers:
            timer.stop()
        notification_manager.notification_ready.disconnect(self._on_notification)
        for emitter in self._emitters:
            emitter.disconnect(self._on_model_change)
        self.viewer.layers.events.inserted.disconnect(self._on_layer_inserted)
        self.viewer.layers.selection.events.active.disconnect(self._on_active_layer)
        self.canvas.delete()

    def _on_layer_inserted(self, event: Any) -> None:
        self.canvas.add_visual_for_layer(event.value)
        self.canvas.update()

    def _on_active_layer(self, event: Any = None) -> None:
        active = self.viewer.layers.selection.active
        self._keys.keymap_providers = [self.viewer] if active is None else [active, self.viewer]
        self._details_timer.start(0)
        self.canvas.update()

    def _on_model_change(self, event: Any = None) -> None:
        if not self._state_timer.isActive():
            self._state_timer.start(_STATE_INTERVAL_MS)
        if str(getattr(event, 'type', '')) in {
            'set_data', 'data', 'contrast_limits_range', 'contrast_limits', 'scale', 'units',
        } and not self._details_timer.isActive():
            self._details_timer.start(_DETAILS_DELAY_MS)

    # -- to the browser ----------------------------------------------------------------
    def _send_frame(self, frame: bytes | None) -> None:
        """Send a frame, or None if it looks like the last."""
        self._send_state()
        if frame is not None:
            self._send(frame)

    def _send_state(self) -> None:
        """Send what's new in what the page's controls show."""
        state = self._state()
        news = {name: value for name, value in state.items() if self._sent_state.get(name, ...) != value}
        if news:
            self._sent_state = state
            self._send({'type': 'state', **news})
        self._send_thumbnails()

    def _send_thumbnails(self) -> None:
        current = {}
        for layer in self.viewer.layers:
            key, pixels = str(id(layer)), np.ascontiguousarray(layer.thumbnail)
            current[key] = pixels.tobytes()
            if self._thumbnails.get(key) != current[key]:
                self._send({'type': 'thumbnail', 'layer': key, 'url': _png_url(pixels)})
        self._thumbnails = current

    def _send_catalog(self) -> None:
        """What doesn't change."""
        from napari.utils.colormaps import AVAILABLE_COLORMAPS

        self._send({
            'type': 'catalog',
            'colormaps': [
                controls.describe_colormap(c) | {'name': name} for name, c in AVAILABLE_COLORMAPS.items()
            ],
            'shortcuts': _shortcuts(),
            'overlays': [
                {'name': name, 'label': label} for name, (*_, label) in commands.VIEWER_OVERLAYS.items()
                if commands.overlay(self.viewer, name) is not None
            ],
        })

    def _send_details(self) -> None:
        """What takes longer to find out about the active layer."""
        active = self.viewer.layers.selection.active
        if active is not None:
            self._send({
                'type': 'details', 'layer': str(id(active)), 'facts': controls.describe_data(active),
                'histogram': controls.histogram(active),
            })

    def _send_status(self) -> None:
        """What's under the mouse."""
        start = time.perf_counter()
        status = self.viewer._calc_status_from_cursor()
        self._status_seconds = time.perf_counter() - start
        text = '' if status is None else status[0]
        if isinstance(text, dict):
            name = text.get('layer_name') or text.get('layer_base') or ''
            text = {'layer': name, 'text': str(text.get('coordinates') or '').strip()}  # and the value
        else:
            text = {'layer': '', 'text': str(text)}
        self._send({'type': 'status', **text})

    def _on_notification(self, notification: Any) -> None:
        self._send({
            'type': 'notice', 'severity': str(notification.severity), 'message': str(notification.message),
        })

    def _state(self) -> dict[str, Any]:
        viewer = self.viewer
        dims, camera, grid = viewer.dims, viewer.scene.camera, viewer.canvas.grid
        layers = viewer.layers
        active = layers.selection.active
        return {
            'ndisplay': dims.ndisplay,
            'grid': {
                'enabled': grid.enabled, 'stride': int(grid.stride), 'shape': [int(n) for n in grid.shape],
                'spacing': float(grid.spacing),
            },
            'camera': {
                'zoom': float(camera.zoom), 'angles': [float(a) for a in camera.angles],
                'perspective': float(camera.perspective),
            },
            'overlays': {
                name: bool(overlay.visible) for name in commands.VIEWER_OVERLAYS
                if (overlay := commands.overlay(viewer, name)) is not None
            },
            'axes': [_axis_name(dims, axis) for axis in dims.displayed],
            'cursor': _CURSORS.get(self.canvas.cursor.shape(), 'crosshair'),
            'playing': self._playing,
            'sliders': [
                {
                    'axis': axis, 'label': _axis_name(dims, axis), 'step': int(dims.current_step[axis]),
                    'steps': int(dims.nsteps[axis]), 'point': float(dims.point[axis]),
                    'thickness': float(dims.thickness[axis]),
                    'unit': f'{dims.units[axis]:~P}' if dims.units else '',
                }
                for axis in dims.not_displayed
                if dims.nsteps[axis] > 1
            ],
            'layers': [
                {
                    'id': str(id(layer)), 'name': layer.name, 'type': type(layer).__name__,
                    'visible': bool(layer.visible), 'selected': layer in layers.selection, 'active': layer is active,
                    'loaded': bool(layer.loaded),
                }
                for layer in reversed(layers)
            ],
            'active': None if active is None else self._active_state(active),
        }

    def _active_state(self, layer: Any) -> dict[str, Any]:
        history = getattr(layer, '_undo_history', None)
        return {
            'id': str(id(layer)),
            'mode': str(layer.mode),
            'modes': [str(m) for m in layer._modeclass] if layer.editable else ['pan_zoom'],
            'canUndo': None if history is None else bool(history),
            'canRedo': bool(getattr(layer, '_redo_history', None)),
            'selectedData': len(getattr(layer, 'selected_data', ())),
            'controls': controls.describe(layer, self.viewer.dims.ndisplay == 3),
        }

    # -- playback ------------------------------------------------------------------------
    def _play(self, axis: int, fps: float, mode: str) -> None:
        if mode not in _PLAY_MODES or axis not in self.viewer.dims.not_displayed:
            raise ValueError("Can't play that")
        fps = min(max(float(fps), 0.1), 100)
        dims = self.viewer.dims
        if mode == 'once' and dims.current_step[axis] >= dims.nsteps[axis] - 1:
            dims.set_current_step(axis, 0)
        self._playing = {'axis': axis, 'fps': fps, 'mode': mode}
        self._play_direction = 1
        self._play_timer.start(max(round(1000 / fps), 1))

    def _stop(self) -> None:
        self._playing = None
        self._play_timer.stop()

    def _play_next(self) -> None:
        dims, axis = self.viewer.dims, self._playing['axis']
        if axis not in dims.not_displayed:
            self._stop()
            self._send_state()
            return
        if self.canvas.native.is_behind:
            return  # rather than skip steps
        last = dims.nsteps[axis] - 1
        step = dims.current_step[axis] + self._play_direction
        if not 0 <= step <= last:
            if self._playing['mode'] == 'once':
                self._stop()
                self._send_state()
                return
            if self._playing['mode'] == 'back_and_forth':
                self._play_direction *= -1
                step = min(max(dims.current_step[axis] + self._play_direction, 0), last)
            else:
                step = 0
        dims.set_current_step(axis, step)

    # -- from the browser ----------------------------------------------------------------
    def receive(self, message: dict[str, Any]) -> None:
        getattr(self, f'_receive_{message["type"]}')(message)

    def _receive_drawn(self, message: dict) -> None:
        self.canvas.native.on_drawn(message)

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
        self.viewer.mouse_over_canvas = True
        if message['event'] == 'move' and not self._status_timer.isActive():
            # finding a value can be slow, so don't spend all time on that
            self._status_timer.start(max(40, round(4000 * self._status_seconds)))
        if message['event'] in {'press', 'release'}:
            self.canvas.update()  # these can change what the controls show

    def _receive_pinch(self, message: dict) -> None:
        scale = min(max(float(message['scale']), 0.1), 10)
        self.canvas.pinch((message['x'], message['y']), (message['dx'], message['dy']), scale)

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

    def _receive_leave(self, message: dict) -> None:
        self.viewer.mouse_over_canvas = False
        self._status_timer.start(0)

    def _receive_set(self, message: dict) -> None:
        """A change to one of a layer's controls."""
        controls.change(
            self.commands.layer(message['layer']), message['name'], message['value'], self.viewer.dims.ndisplay == 3
        )
        self.canvas.update()

    def _receive_command(self, message: dict) -> None:
        name, arguments = message['name'], message.get('arguments', {})
        if name == 'play':
            self._play(**arguments)
        elif name == 'stop':
            self._stop()
        else:
            try:
                self.commands.run(name, arguments)
            except commands.NeedsConfirmation as e:
                self._send({'type': 'confirm', 'message': str(e), 'name': name, 'arguments': arguments})
        self._on_model_change()
        self.canvas.update()

    def _receive_list_folder(self, message: dict) -> None:
        self._send({'type': 'folder', **commands.list_folder(message.get('path'))})
