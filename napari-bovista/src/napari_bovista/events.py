"""Synchronous Qt -> napari event translation, without vispy.

napari's layer and viewer bindings were written against vispy's event
objects. This module reproduces the parts of that contract napari relies on:

* ``MouseEvent`` with ``type``, ``pos`` (logical px, y down), ``button``,
  ``buttons``, ``modifiers``, ``delta`` (wheel notches, +y = away from user),
  ``press_event``, ``last_event``, ``is_dragging``, ``handled`` and ``native``.
* ``KeyEvent`` with ``key`` (object with ``.name``), ``text``, ``modifiers``,
  ``native`` and ``handled``.
* Modifiers and keys compare equal to their string names
  (``'Shift' in event.modifiers``), as vispy's ``keys.Key`` does.

Events are built directly from Qt events and dispatched synchronously: napari's
generator-based mouse callbacks need every press, move and release in order, as
it happens. Kept in step with the same module in napari-pygfx.
"""

from __future__ import annotations

import math
import sys
from collections.abc import Callable
from timeit import default_timer
from typing import Any

import numpy as np
from qtpy import QtCore

__all__ = [
    'Key',
    'KeyEvent',
    'MouseEvent',
    'QtEventTranslator',
    'SimpleEmitter',
]


class Key(str):
    """A key or modifier: a ``str`` (its name) with a ``.name`` attribute.

    Being a real ``str`` matters: napari's keybinding code compares these
    against vispy ``Key`` objects and plain strings, and vispy's
    ``Key.__eq__`` only accepts ``str``/``int``/``Key``.
    """

    @property
    def name(self) -> str:
        return str.__str__(self)

    def __eq__(self, other: object) -> bool:
        if isinstance(other, str):
            return self.upper() == other.upper()
        return NotImplemented

    def __hash__(self) -> int:
        return hash(self.upper())

    def __repr__(self) -> str:
        return f'<Key {self.name}>'


SHIFT, CONTROL, ALT, META = (Key(n) for n in ('Shift', 'Control', 'Alt', 'Meta'))

_Qt = QtCore.Qt
_Keys = getattr(_Qt, 'Key', _Qt)
_Mods = getattr(_Qt, 'KeyboardModifier', _Qt)
_Buttons = getattr(_Qt, 'MouseButton', _Qt)

# Same names vispy uses, so napari's keybinding translation is unchanged.
KEYMAP: dict[int, Key] = {
    int(getattr(_Keys, f'Key_{qt}')): Key(name)
    for qt, name in [
        ('Shift', 'Shift'), ('Control', 'Control'), ('Alt', 'Alt'),
        ('AltGr', 'Alt'), ('Meta', 'Meta'),
        ('Left', 'Left'), ('Up', 'Up'), ('Right', 'Right'), ('Down', 'Down'),
        ('PageUp', 'PageUp'), ('PageDown', 'PageDown'),
        ('Insert', 'Insert'), ('Delete', 'Delete'), ('Home', 'Home'),
        ('End', 'End'), ('Escape', 'Escape'), ('Backspace', 'Backspace'),
        *[(f'F{i}', f'F{i}') for i in range(1, 13)],
        ('Space', 'Space'), ('Enter', 'Enter'), ('Return', 'Enter'),
        ('Tab', 'Tab'),
    ]
}
# vispy maps Key_Space to a key named 'Space' with text ' '.

_MODMAP = [
    (_Mods.ShiftModifier, SHIFT),
    (_Mods.ControlModifier, CONTROL),
    (_Mods.AltModifier, ALT),
    (_Mods.MetaModifier, META),
]

# vispy button numbering: 1 left, 2 right, 3 middle, 4 back, 5 forward.
BUTTONMAP = {
    _Buttons.LeftButton: 1,
    _Buttons.RightButton: 2,
    _Buttons.MiddleButton: 3,
    _Buttons.BackButton: 4,
    _Buttons.ForwardButton: 5,
}


def qt_modifiers(qt_event: Any) -> tuple[Key, ...]:
    mods = qt_event.modifiers()
    return tuple(key for qmod, key in _MODMAP if mods & qmod)


def qt_buttons(qt_buttons_flag: Any) -> list[int]:
    return [b for q, b in BUTTONMAP.items() if qt_buttons_flag & q]


def qt_key(qt_event: Any) -> Key | None:
    code = int(qt_event.key())
    if code in KEYMAP:
        return KEYMAP[code]
    if 32 <= code <= 127:
        return Key(chr(code))
    return None


def _event_pos(qt_event: Any) -> tuple[int, int]:
    pos = qt_event.position() if hasattr(qt_event, 'position') else qt_event.pos()
    return round(pos.x()), round(pos.y())


class _Event:
    def __init__(self, type: str, native: Any = None, **kwargs: Any) -> None:  # noqa: A002
        self.type = type
        self.native = native
        self.handled = False
        self.source = None
        self.blocked = False
        for k, v in kwargs.items():
            setattr(self, k, v)


class KeyEvent(_Event):
    def __init__(
        self,
        type: str,  # noqa: A002
        key: Key | None = None,
        text: str = '',
        modifiers: tuple[Key, ...] = (),
        native: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(type, native=native, **kwargs)
        self.key = key
        self.text = text
        self.modifiers = tuple(modifiers)


class MouseEvent(_Event):
    """vispy-compatible mouse event.

    ``press_event`` is the press that started the current drag (or None),
    ``last_event`` the previous event of the stream; both together give
    ``is_dragging`` and drag trails exactly as vispy does.
    """

    def __init__(
        self,
        type: str,  # noqa: A002
        pos: tuple[float, float] = (0, 0),
        button: int | None = None,
        buttons: list[int] | None = None,
        modifiers: tuple[Key, ...] = (),
        delta: tuple[float, float] = (0.0, 0.0),
        last_event: MouseEvent | None = None,
        press_event: MouseEvent | None = None,
        native: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(type, native=native, **kwargs)
        self.pos = np.asarray(pos)
        self.button = button
        self.buttons = list(buttons or [])
        self.modifiers = tuple(modifiers)
        self.delta = np.asarray(delta, dtype=float)
        self.last_event = last_event
        self.press_event = press_event

    @property
    def is_dragging(self) -> bool:
        return self.press_event is not None

    def _forget_last_event(self) -> None:
        self.last_event = None

    def drag_events(self) -> list[MouseEvent] | None:
        if not self.is_dragging:
            return None
        events: list[MouseEvent] = []
        event: MouseEvent | None = self
        while event is not None and event.type != 'mouse_press':
            events.append(event)
            event = event.last_event
        if event is not None:
            events.append(event)
        return events[::-1]

    def trail(self) -> np.ndarray | None:
        events = self.drag_events()
        if events is None:
            return None
        return np.array([ev.pos for ev in events], dtype=int)


class SimpleEmitter:
    """Minimal vispy-style emitter: ``emitter(**kwargs)`` builds an event,
    calls the callbacks (most recently connected first, like vispy's default
    ``position='first'``), and returns the event."""

    def __init__(self, type: str, event_class: type[_Event]) -> None:  # noqa: A002
        self.type = type
        self.event_class = event_class
        self.callbacks: list[Callable[[Any], Any]] = []

    def connect(self, callback: Callable, position: str = 'first') -> Callable:
        if position == 'first':
            self.callbacks.insert(0, callback)
        else:
            self.callbacks.append(callback)
        return callback

    def disconnect(self, callback: Callable | None = None) -> None:
        if callback is None:
            self.callbacks.clear()
        elif callback in self.callbacks:
            self.callbacks.remove(callback)

    def emit(self, event: _Event) -> _Event:
        for cb in list(self.callbacks):
            cb(event)
        return event

    def __call__(self, **kwargs: Any) -> _Event:
        return self.emit(self.event_class(type=self.type, **kwargs))


class _EmitterGroup:
    def __init__(self, **emitters: SimpleEmitter) -> None:
        for name, emitter in emitters.items():
            setattr(self, name, emitter)


class QtEventTranslator:
    """Turns Qt input events into vispy-compatible events, in order.

    Mirrors vispy's ``BaseCanvasBackend`` state machine:

    * a press starts a drag (``press_event``) unless one is already active;
    * moves are throttled to 100 Hz and carry the drag's button. Unlike with vispy, the last
      one always arrives: soon after, or before whatever comes next;
    * a release of the drag's button ends the drag;
    * when no button is held, moves break the ``last_event`` chain so
      memory doesn't grow while hovering.
    """

    MOVE_THROTTLE_S = 0.01

    def __init__(self) -> None:
        self.events = _EmitterGroup(
            mouse_press=SimpleEmitter('mouse_press', MouseEvent),
            mouse_move=SimpleEmitter('mouse_move', MouseEvent),
            mouse_release=SimpleEmitter('mouse_release', MouseEvent),
            mouse_double_click=SimpleEmitter('mouse_double_click', MouseEvent),
            mouse_wheel=SimpleEmitter('mouse_wheel', MouseEvent),
            key_press=SimpleEmitter('key_press', KeyEvent),
            key_release=SimpleEmitter('key_release', KeyEvent),
        )
        self.press_event: MouseEvent | None = None
        self.last_event: MouseEvent | None = None
        self._last_move_time = 0.0
        self._skipped_move: dict[str, Any] | None = None
        self._move_timer = QtCore.QTimer()
        self._move_timer.setSingleShot(True)
        self._move_timer.timeout.connect(self._on_move_timer)

    def close(self) -> None:
        self._move_timer.stop()
        self._skipped_move = None

    # -- mouse ---------------------------------------------------------
    def _common(self, ev: Any) -> dict[str, Any]:
        self._catch_up()
        return {
            'native': ev,
            'pos': _event_pos(ev),
            'buttons': qt_buttons(ev.buttons()),
            'modifiers': qt_modifiers(ev),
            'last_event': self.last_event,
            'press_event': self.press_event,
        }

    def mouse_press(self, ev: Any) -> MouseEvent:
        kw = self._common(ev)
        kw['button'] = BUTTONMAP.get(ev.button(), 0)
        event = self.events.mouse_press(**kw)
        if self.press_event is None:
            self.press_event = event
        self.last_event = event
        return event

    def mouse_move(self, ev: Any) -> MouseEvent | None:
        wait = self.MOVE_THROTTLE_S - (default_timer() - self._last_move_time)
        if wait > 0:
            self._skipped_move = None  # this one is newer
            # Qt's own event doesn't last
            self._skipped_move = self._common(ev) | {'native': None}
            if not self._move_timer.isActive():
                self._move_timer.start(math.ceil(1000 * wait))
            return None
        self._skipped_move = None
        return self._move(self._common(ev))

    def _catch_up(self) -> None:
        """Deliver the last move, if that was too soon after the one before."""
        if self._skipped_move is not None:
            kw, self._skipped_move = self._skipped_move, None
            self._move(kw)

    def _on_move_timer(self) -> None:
        try:
            self._catch_up()
        except Exception:  # noqa: BLE001 - whatever a tool raises; PyQt could end the process
            sys.excepthook(*sys.exc_info())

    def _move(self, kw: dict[str, Any]) -> MouseEvent:
        self._last_move_time = default_timer()
        if self.press_event is None:
            if self.last_event is not None:
                self.last_event._forget_last_event()
        else:
            kw['button'] = self.press_event.button
        event = self.events.mouse_move(**kw)
        self.last_event = event
        return event

    def mouse_release(self, ev: Any) -> MouseEvent:
        kw = self._common(ev)
        kw['button'] = BUTTONMAP.get(ev.button(), 0)
        event = self.events.mouse_release(**kw)
        if self.press_event is not None and self.press_event.button == event.button:
            self.press_event = None
        self.last_event = event
        return event

    def mouse_double_click(self, ev: Any) -> MouseEvent:
        kw = self._common(ev)
        kw['button'] = BUTTONMAP.get(ev.button(), 0)
        event = self.events.mouse_double_click(**kw)
        self.last_event = event
        return event

    def mouse_wheel(self, ev: Any) -> MouseEvent:
        delta = ev.angleDelta()
        kw = self._common(ev)
        kw['delta'] = (delta.x() / 120.0, delta.y() / 120.0)
        return self.events.mouse_wheel(**kw)

    # -- keys ----------------------------------------------------------
    def _keyEvent(self, emitter: SimpleEmitter, ev: Any) -> KeyEvent:  # noqa: N802
        """Same signature as vispy's Qt backend ``_keyEvent``.

        napari's ``QtViewer`` and ``_QtMainWindow`` call
        ``canvas._scene_canvas._backend._keyEvent(canvas._scene_canvas.events.key_press, qevent)``;
        exposing it here means neither needs patching.
        """
        self._catch_up()
        event = emitter(
            native=ev,
            key=qt_key(ev),
            text=str(ev.text()),
            modifiers=qt_modifiers(ev),
        )
        if not event.handled:
            ev.ignore()
        return event
