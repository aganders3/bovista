"""Frames that are drawn here, as messages for a page that only shows them.

While the view changes, frames are H.264 video. That blurs text and thin lines, so
once it stops, the last one is sent again without loss, as PNGs.
"""

from __future__ import annotations

from fractions import Fraction
from typing import Any

import av
import numpy as np
from av.video.reformatter import ColorPrimaries, ColorRange, Colorspace, ColorTrc

from napari_bovista.web.remote import encode

STRIP_ROWS = 128
"""Height of each PNG. They're sent one by one, so a new frame needn't wait for all."""

_VIDEO_OPTIONS = {'preset': 'veryfast', 'tune': 'zerolatency', 'crf': '20'}
_PNG_OPTIONS = {'compression_level': '1', 'pred': 'up'}


def _codec_string(packet: bytes) -> str:
    """The name browsers have for the profile and level of a stream, from its first packet."""
    header = packet.index(b'\0\0\1\x67') + 4
    return 'avc1.' + packet[header : header + 3].hex()


class VideoEncoder:
    """Turns (h, w, 4) uint8 frames into messages, one for each."""

    def __init__(self) -> None:
        self._codec: Any = None
        self._shape: tuple[int, ...] | None = None
        self._count = 0

    def restart(self) -> None:
        """Make the next frame one that doesn't depend on others."""
        self._codec = None

    def _open(self, width: int, height: int) -> None:
        codec = av.CodecContext.create('libx264', 'w')
        codec.width, codec.height, codec.pix_fmt = width, height, 'yuv420p'
        codec.time_base, codec.framerate = Fraction(1, 60), Fraction(60)
        codec.max_b_frames = 0
        codec.gop_size = 2**30  # nothing gets lost, so only the first is a key frame
        codec.color_range = ColorRange.MPEG
        codec.colorspace = Colorspace.ITU709
        codec.color_primaries = ColorPrimaries.BT709
        codec.color_trc = ColorTrc.IEC61966_2_1
        codec.options = dict(_VIDEO_OPTIONS)
        self._codec = codec

    def encode(self, rgba: np.ndarray) -> bytes:
        height, width = rgba.shape[:2]
        if rgba.shape != self._shape:
            self.restart()
            self._shape = rgba.shape
        if height % 2 or width % 2:  # two by two pixels share a color
            rgba = np.pad(rgba, ((0, height % 2), (0, width % 2), (0, 0)), 'edge')
        is_key = self._codec is None
        if is_key:
            self._open(rgba.shape[1], rgba.shape[0])
        frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(rgba), format='rgba').reformat(
            format='yuv420p', dst_colorspace=Colorspace.ITU709, dst_color_range=ColorRange.MPEG
        )
        frame.pts = self._count
        self._count += 1
        (packet,) = self._codec.encode(frame)
        data = bytes(packet)
        return encode({
            'video': np.frombuffer(data, np.uint8),
            'size': [width, height],
            'codec': _codec_string(data) if is_key else None,
        })


def encode_strip(rgba: np.ndarray, top: int) -> bytes:
    """The message with the rows of a frame from ``top`` on."""
    rows = np.ascontiguousarray(rgba[top : top + STRIP_ROWS, :, :3])
    codec = av.CodecContext.create('png', 'w')
    codec.width, codec.height, codec.pix_fmt = rows.shape[1], rows.shape[0], 'rgb24'
    codec.time_base = Fraction(1, 1)
    codec.options = dict(_PNG_OPTIONS)
    packets = [*codec.encode(av.VideoFrame.from_ndarray(rows, format='rgb24')), *codec.encode(None)]
    return encode({'image': np.frombuffer(b''.join(map(bytes, packets)), np.uint8), 'top': top})
