"""The Qt widget bovista draws into."""

from __future__ import annotations

import os
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy import QtCore, QtGui, QtWidgets

if TYPE_CHECKING:
    from collections.abc import Callable

    from napari_bovista.events import QtEventTranslator

_Attribute = QtCore.Qt.WidgetAttribute


def to_qimage(rgba: np.ndarray) -> QtGui.QImage:
    """A copy of (h, w, 4) uint8 pixels as an opaque QImage."""
    h, w = rgba.shape[:2]
    rgba = np.ascontiguousarray(rgba)
    return QtGui.QImage(rgba.data, w, h, 4 * w, QtGui.QImage.Format.Format_RGBX8888).copy()


def _draws_to_screen() -> bool:
    """Whether to draw straight to the window, or copy frames through the CPU.

    ``NAPARI_BOVISTA_PRESENT`` ('screen' or 'bitmap') overrides the default.
    """
    choice = os.environ.get('NAPARI_BOVISTA_PRESENT', '')
    if choice not in {'', 'screen', 'bitmap'}:
        raise ValueError(f"NAPARI_BOVISTA_PRESENT must be 'screen' or 'bitmap', not {choice!r}")
    if QtGui.QGuiApplication.platformName() == 'offscreen':
        return False
    if choice:
        return choice == 'screen'
    # bovista can't get the display connection a Linux window needs yet
    return sys.platform in {'darwin', 'win32'}


class CanvasWidget(QtWidgets.QWidget):
    """Owns the ``bovista.Viewer`` and forwards input to napari.

    ``draw_scene(gpu)`` is called whenever the widget needs painting, to set up
    the scene and camera.
    """

    can_draw_to_screen = True
    resized = QtCore.Signal()
    _redraw_requested = QtCore.Signal()
    _loading_requested = QtCore.Signal()

    def __init__(
        self,
        translator: QtEventTranslator,
        draw_scene: Callable[[Any], None],
        parent: Any,
        size: tuple[int, int],
    ) -> None:
        super().__init__(parent)
        self._translator = translator
        self._draw_scene = draw_scene
        self._size_hint = QtCore.QSize(*(int(s) for s in size))
        self._gpu: Any = None
        self._gpu_size: tuple[int, int] | None = None
        self._to_screen = self.can_draw_to_screen and _draws_to_screen()
        self.resize(self._size_hint)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.FocusPolicy.WheelFocus)
        self.setAttribute(_Attribute.WA_OpaquePaintEvent)
        if self._to_screen:
            self.setAttribute(_Attribute.WA_PaintOnScreen)
            self.setAttribute(_Attribute.WA_NativeWindow)
            self.setAttribute(_Attribute.WA_DontCreateNativeAncestors)
        self._redraw_requested.connect(self.update, QtCore.Qt.ConnectionType.QueuedConnection)
        self._loading_requested.connect(self.keep_loading, QtCore.Qt.ConnectionType.QueuedConnection)

    def redraw_soon(self) -> None:
        """Like ``update()``, but can be called from any thread."""
        try:
            self._redraw_requested.emit()
        except RuntimeError:  # the widget is gone
            pass

    def keep_loading_soon(self) -> None:
        """Like ``keep_loading()``, but can be called from any thread."""
        try:
            self._loading_requested.emit()
        except RuntimeError:  # the widget is gone
            pass

    def keep_loading(self) -> None:
        """Take in data that isn't in view yet, so nothing looks different."""
        self.update()

    # -- drawing -----------------------------------------------------------
    def physical_size(self) -> tuple[int, int]:
        ratio = self.devicePixelRatioF()
        return max(1, round(self.width() * ratio)), max(1, round(self.height() * ratio))

    def _ready_gpu(self) -> Any:
        """The bovista viewer, created on first use, at the current size."""
        import bovista

        size = self.physical_size()
        if self._gpu is None:
            gpu = bovista.Viewer(*size)
            if self._to_screen:
                gpu.initialize_with_window(int(self.winId()), *size)
            else:
                gpu.initialize_offscreen(*size)
            self._gpu = gpu
        elif size != self._gpu_size:
            self._gpu.resize(*size)
        self._gpu_size = size
        return self._gpu

    def render_to_qimage(self) -> QtGui.QImage:
        gpu = self._ready_gpu()
        self._draw_scene(gpu)
        return to_qimage(gpu.render_to_array())

    def paintEvent(self, ev: Any) -> None:  # noqa: N802
        if self._to_screen:
            gpu = self._ready_gpu()
            self._draw_scene(gpu)
            gpu.render_frame()
        else:
            painter = QtGui.QPainter(self)
            painter.drawImage(self.rect(), self.render_to_qimage())
            painter.end()

    def paintEngine(self) -> Any:  # noqa: N802
        # Qt must not paint over a surface it doesn't own
        return None if self._to_screen else super().paintEngine()

    def release_gpu(self) -> None:
        self._gpu = None

    def sizeHint(self) -> Any:  # noqa: N802
        return self._size_hint

    def resizeEvent(self, ev: Any) -> None:  # noqa: N802
        super().resizeEvent(ev)
        self.resized.emit()

    # -- input ---------------------------------------------------------------
    @staticmethod
    def _pass_on(ev: Any, event: Any) -> None:
        if event is None or not event.handled:
            ev.ignore()

    def mousePressEvent(self, ev: Any) -> None:  # noqa: N802
        self._pass_on(ev, self._translator.mouse_press(ev))

    def mouseMoveEvent(self, ev: Any) -> None:  # noqa: N802
        self._pass_on(ev, self._translator.mouse_move(ev))

    def mouseReleaseEvent(self, ev: Any) -> None:  # noqa: N802
        self._pass_on(ev, self._translator.mouse_release(ev))

    def mouseDoubleClickEvent(self, ev: Any) -> None:  # noqa: N802
        self._pass_on(ev, self._translator.mouse_double_click(ev))

    def wheelEvent(self, ev: Any) -> None:  # noqa: N802
        self._pass_on(ev, self._translator.mouse_wheel(ev))

    def keyPressEvent(self, ev: Any) -> None:  # noqa: N802
        self._translator._keyEvent(self._translator.events.key_press, ev)

    def keyReleaseEvent(self, ev: Any) -> None:  # noqa: N802
        self._translator._keyEvent(self._translator.events.key_release, ev)
