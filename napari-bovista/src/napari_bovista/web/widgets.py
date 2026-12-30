"""Canvas widgets that are never shown, but send their frames to a page."""

from __future__ import annotations

import logging
import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy import QtCore, QtGui

from napari_bovista.web.remote import RemoteViewer
from napari_bovista.web.video import STRIP_ROWS, VideoEncoder, encode_strip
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
    max_share = 1.0
    """How much of the thread's time drawing may take. After each frame, it rests for the others."""

    def __init__(
        self, *args: Any, send: Callable[[bytes | None], None], ratio: float, report: Callable[[str], None]
    ) -> None:
        self._send = send
        self._ratio = ratio
        self._report = report
        self._needs_frame = False
        self._unanswered = 0
        self._rests_until = 0.0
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

    def set_pixel_ratio(self, ratio: float) -> None:
        self._ratio = ratio
        self.update()

    def update(self) -> None:
        self._needs_frame = True
        self._continue()

    def _continue(self) -> None:
        if self._unanswered < self.max_unanswered:
            self._timer.start(max(0, math.ceil(1000 * (self._rests_until - time.perf_counter()))))

    def _send_next(self) -> None:
        if self._unanswered >= self.max_unanswered:
            return
        start = time.perf_counter()
        try:
            message = self._next_message()
        except Exception as e:  # PyQt would end the process
            logger.exception('Could not draw a frame')
            if str(e) != self._error:  # most would come with every frame
                self._error = str(e)
                self._report(f"Couldn't draw the picture: {e}")
            message = None  # the controls still work, and can have the browser draw instead
        end = time.perf_counter()
        self._rests_until = end + (end - start) * (1 / self.max_share - 1)
        if self._timer.isActive():  # there's more already, which has to wait for that too
            self._continue()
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
        if not self._unanswered:
            return  # it has only had one answer for each, so it's making this up
        self._unanswered -= 1
        self._on_answer(answer)
        if self._needs_frame:
            self._continue()

    def _on_answer(self, answer: dict[str, Any]) -> None:
        """What else the page said."""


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

    def _on_answer(self, answer: dict[str, Any]) -> None:
        # it also says which chunks it's missing
        if self._ready_gpu().on_wanted(answer.get('wanted', {})):
            self._needs_frame = True

    def render_to_qimage(self) -> QtGui.QImage:
        raise NotImplementedError('the frames of a web canvas are only in the browser')


class VideoWidget(PageWidget):
    """Draws the frames here, and sends them as video."""

    max_unanswered = 4  # else there'd be one frame per round trip

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self._encoder = VideoEncoder()
        self._frame: np.ndarray | None = None
        self._next_row: int | None = None  # to send without loss
        super().__init__(*args, **kwargs)
        self._sharpen_timer = QtCore.QTimer(self)
        self._sharpen_timer.setSingleShot(True)
        self._sharpen_timer.timeout.connect(self._sharpen)

    def _next_message(self) -> bytes | None:
        if self._needs_frame:
            self._needs_frame = False
            gpu = self._ready_gpu()
            self._draw_scene(gpu)
            frame = gpu.render_to_array()
            if self._frame is None or not np.array_equal(frame, self._frame):
                self._frame = frame
                self._next_row = None
                self._sharpen_timer.start(SHARPEN_AFTER_MS)
                return self._encoder.encode(frame)
        return self._next_strip()

    def release_gpu(self) -> None:
        self._sharpen_timer.stop()
        super().release_gpu()

    def _sharpen(self) -> None:
        self._next_row = 0
        self._continue()

    def _next_strip(self) -> bytes | None:
        if self._next_row is None:
            return None
        top = self._next_row
        self._next_row = top + STRIP_ROWS if top + STRIP_ROWS < len(self._frame) else None
        self._continue()  # with the next one, or a new frame if there is one by then
        return encode_strip(self._frame, top)

    def _on_answer(self, answer: dict[str, Any]) -> None:
        if answer.get('failed'):  # so it can't show those that build on it either
            self._encoder.restart()
            self._frame = None
            self._needs_frame = True
        if self._next_row is not None:
            self._continue()
