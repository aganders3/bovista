"""Canvas widgets that are never shown, but send their frames to a page."""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.utils.notifications import show_error
from qtpy import QtCore, QtGui

from napari_bovista.web.remote import RemoteViewer
from napari_bovista.widget import CanvasWidget

if TYPE_CHECKING:
    from collections.abc import Callable

logger = logging.getLogger(__name__)

# How long the view must stay the same before it's sent without loss.
SHARPEN_AFTER_MS = 150


class PageWidget(CanvasWidget):
    """Sends a frame whenever something changed and the page can keep up.

    A slow browser or connection gets fewer frames, not a queue of old ones.
    """

    can_draw_to_screen = False
    max_unanswered = 1
    """How many messages can be on their way before the page has answered."""

    def __init__(
        self, *args: Any, send: Callable[[bytes | None], None], ratio: float,
        max_wait: Callable[[], float] = lambda: 0,
    ) -> None:
        """``max_wait`` says, before a frame is shown, how many seconds the last one may stay instead."""
        self._send = send
        self._max_wait = max_wait
        self._ratio = ratio
        self._needs_frame = False
        self._unanswered = 0
        self._error = ''
        super().__init__(*args)
        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._send_next)

    @property
    def is_behind(self) -> bool:
        """Whether a frame is still waiting to be sent or shown."""
        return self._needs_frame or self._unanswered >= self.max_unanswered

    def devicePixelRatioF(self) -> float:  # noqa: N802
        return self._ratio

    def update(self) -> None:
        self._needs_frame = True
        self._continue()

    def _continue(self) -> None:
        if self._unanswered < self.max_unanswered:
            self._timer.start(0)

    def _send_next(self) -> None:
        if self._unanswered >= self.max_unanswered:
            return
        try:
            message = self._next_message()
        except Exception as e:  # PyQt would end the process
            logger.exception('Could not draw a frame')
            if str(e) != self._error:  # most would come with every frame
                self._error = str(e)
                show_error(f"Couldn't draw the picture: {e}")
            message = None  # the controls still work, and can have the browser draw instead
        if message is not None:
            self._unanswered += 1
        self._send(message)

    def _next_message(self) -> bytes | None:
        raise NotImplementedError

    def release_gpu(self) -> None:
        self._timer.stop()  # or the next frame would bring it back
        super().release_gpu()

    def on_drawn(self, answer: dict[str, Any]) -> None:
        """The page has shown a message."""
        self._unanswered -= 1
        if self._needs_frame:
            self._continue()


class RemoteWidget(PageWidget):
    """Has the page draw the frames."""

    def _ready_gpu(self) -> RemoteViewer:
        if self._gpu is None:
            self._gpu = RemoteViewer(*self.physical_size())
        self._gpu.resize(*self.physical_size())
        return self._gpu

    def _next_message(self) -> bytes:
        self._needs_frame = False
        gpu = self._ready_gpu()
        self._draw_scene(gpu)
        return gpu.flush()

    def on_drawn(self, answer: dict[str, Any]) -> None:
        # it also says which chunks it's missing
        if self._ready_gpu().on_wanted(answer.get('wanted', {})):
            self._needs_frame = True
        super().on_drawn(answer)

    def render_to_qimage(self) -> QtGui.QImage:
        raise NotImplementedError('the frames of a web canvas are only in the browser')


class VideoWidget(PageWidget):
    """Draws the frames here, and sends them as video."""

    max_unanswered = 4  # else there'd be one frame per round trip

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        from napari_bovista.web.video import VideoEncoder

        self._encoder = VideoEncoder()
        self._frame: np.ndarray | None = None
        self._shown_at = 0.0
        self._next_row: int | None = None  # to send without loss
        super().__init__(*args, **kwargs)
        self._wait_timer = QtCore.QTimer(self)
        self._wait_timer.setSingleShot(True)
        self._wait_timer.timeout.connect(self.update)
        self._loading_timer = QtCore.QTimer(self)
        self._loading_timer.setSingleShot(True)
        self._loading_timer.timeout.connect(self._keep_loading)
        self._sharpen_timer = QtCore.QTimer(self)
        self._sharpen_timer.setSingleShot(True)
        self._sharpen_timer.timeout.connect(self._sharpen)

    def keep_loading(self) -> None:
        self._loading_timer.start(0)

    def _keep_loading(self) -> None:
        if self._needs_frame:
            return  # that does it
        try:
            self._draw_scene(self._ready_gpu())
        except Exception:  # PyQt would end the process
            logger.exception('Could not load the next slice')

    def _next_message(self) -> bytes | None:
        if self._needs_frame:
            self._needs_frame = False
            gpu = self._ready_gpu()
            self._draw_scene(gpu)
            now = time.perf_counter()
            left = self._shown_at + self._max_wait() - now
            if self._frame is not None and left > 0:
                self._wait_timer.start(round(1000 * left))  # in case nothing else happens
                return None
            self._shown_at = now
            frame = gpu.render_to_array()
            if self._frame is None or not np.array_equal(frame, self._frame):
                self._frame = frame
                self._next_row = None
                self._sharpen_timer.start(SHARPEN_AFTER_MS)
                return self._encoder.encode(frame)
        return self._next_strip()

    def release_gpu(self) -> None:
        self._sharpen_timer.stop()
        self._wait_timer.stop()
        self._loading_timer.stop()
        super().release_gpu()

    def _sharpen(self) -> None:
        self._next_row = 0
        self._continue()

    def _next_strip(self) -> bytes | None:
        from napari_bovista.web.video import STRIP_ROWS, encode_strip

        if self._next_row is None:
            return None
        top = self._next_row
        self._next_row = top + STRIP_ROWS if top + STRIP_ROWS < len(self._frame) else None
        self._continue()  # with the next one, or a new frame if there is one by then
        return encode_strip(self._frame, top)

    def on_drawn(self, answer: dict[str, Any]) -> None:
        if answer.get('failed'):  # so it can't show those that build on it either
            self._encoder.restart()
            self._frame = None
            self._needs_frame = True
        super().on_drawn(answer)
        if self._next_row is not None:
            self._continue()
