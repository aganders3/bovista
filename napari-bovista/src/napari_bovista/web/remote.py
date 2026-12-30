"""Stand-ins for ``bovista.Viewer`` and its visuals that are in a browser.

They have the methods the adapters use. Calls are collected until the end of the
frame and sent in one message, except those that wouldn't change anything.
"""

from __future__ import annotations

import functools
import hashlib
import itertools
import json
import threading
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Sequence

# How much chunk data goes in one frame. More makes data appear in fewer frames,
# but nothing else can happen until such a message is received and drawn.
CHUNK_BYTES_PER_FRAME = 16 * 2**20

# Setters that overwrite each other's effect.
_SAME_STATE = {'set_slice_z': 'slice', 'set_slice_plane': 'slice'}


def _plain(value: Any) -> Any:
    """An argument as something :func:`encode` can send."""
    if isinstance(value, np.ndarray):
        return np.ascontiguousarray(value)
    if isinstance(value, (bytes, bytearray)):
        return np.frombuffer(value, np.uint8)
    if isinstance(value, np.generic):
        return value.item()
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    return int(value)  # bovista's enums


def _rendering(rendering: Any) -> dict[str, Any]:
    """A volume's rendering as bovista takes it in JavaScript."""
    import bovista as bv

    match rendering:
        case bv.Translucent(density_scale=scale, early_exit_alpha=alpha, debug=None):
            return {'type': 'translucent', 'densityScale': scale, 'earlyExitAlpha': alpha}
        case bv.Mip(attenuation=attenuation, colormap_alpha=alpha):
            return {'type': 'mip', 'attenuation': attenuation, 'colormapAlpha': alpha}
        case bv.Minip(colormap_alpha=alpha):
            return {'type': 'minip', 'colormapAlpha': alpha}
        case bv.Average(colormap_alpha=alpha):
            return {'type': 'average', 'colormapAlpha': alpha}
        case bv.Iso(threshold=threshold, color=color):
            return {'type': 'iso', 'threshold': threshold, 'color': _surface_color(color)}
    raise TypeError(f"can't send {rendering!r}")


def _surface_color(color: Any) -> list[float] | str:
    """An isosurface's color as bovista takes it in JavaScript."""
    import bovista as bv

    match color:
        case bv.SurfaceColor.Solid(red=red, green=green, blue=blue):
            return [red, green, blue]
        case bv.SurfaceColor.Colormap():
            return 'colormap'
        case bv.SurfaceColor.ColormapAlpha():
            return 'colormapAlpha'
    raise TypeError(f"can't send {color!r}")


def _transparency(transparency: Any) -> dict[str, Any]:
    """A ``bovista.Transparency`` as bovista takes it in JavaScript."""
    import bovista as bv

    match transparency:
        case bv.Transparency.InOrder():
            return {'type': 'inOrder'}
        case bv.Transparency.Weighted():
            return {'type': 'weighted'}
        case bv.Transparency.Peeled(layers=layers, inner_surfaces=inner_surfaces):
            return {'type': 'peeled', 'layers': layers, 'innerSurfaces': inner_surfaces}
    raise TypeError(f"can't send {transparency!r}")


def _fingerprint(args: list[Any]) -> tuple:
    return tuple(
        (a.dtype.str, a.shape, hashlib.blake2b(a, digest_size=16).digest())
        if isinstance(a, np.ndarray)
        else repr(a)
        for a in args
    )


def encode(message: dict[str, Any]) -> bytes:
    """A message as bytes: the length of the JSON part, that part, and the arrays.

    In the JSON, arrays are ``{"$array": [dtype, shape, offset]}``, with offsets
    from the end of the JSON. Everything is aligned to 8 bytes, so the receiver
    can use the arrays without copying them.
    """
    buffers: list[Any] = []
    offset = 0

    def replace(value: Any) -> dict[str, Any]:
        nonlocal offset
        if not isinstance(value, np.ndarray):
            raise TypeError(f"can't send a {type(value).__name__}")
        reference = {'$array': [value.dtype.name, value.shape, offset]}
        padding = -value.nbytes % 8
        buffers.extend([value.tobytes(), b'\0' * padding])
        offset += value.nbytes + padding
        return reference

    text = json.dumps(message, default=replace, allow_nan=False, separators=(',', ':')).encode()
    text += b' ' * (-(4 + len(text)) % 8)
    return b''.join([len(text).to_bytes(4, 'little'), text, *buffers])


class RemoteVisual:
    """A visual in the browser. Any ``set_...`` method is passed on to it."""

    def __init__(
        self, viewer: RemoteViewer, visual_id: int, chunk_bytes: int = 0, grids: Sequence[tuple[int, ...]] = ()
    ) -> None:
        """``grids`` are how many chunks each level has along z, y and x."""
        self._viewer = viewer
        self._id = visual_id
        self._state: dict[str, tuple] = {}
        self._lock = threading.Lock()  # chunks are set from worker threads
        self._chunks_per_frame = max(1, CHUNK_BYTES_PER_FRAME // max(chunk_bytes, 1))
        self._wanted: list[tuple] = []
        self._timepoint = 0
        self._grids = grids
        self._supplied: dict[tuple, bool] = {}
        """Chunks that the browser may still ask for, as it had to answer before it got them.
        Whether each has been sent, as those from threads can be too late for a frame."""

    def __getattr__(self, name: str) -> Any:
        if not name.startswith('set_'):
            raise AttributeError(name)
        if name.startswith('set_chunk_data_'):
            return functools.partial(self._supply, name)
        return functools.partial(self._set, name)

    def _set(self, name: str, *args: Any) -> None:
        args = [_plain(a) for a in args]
        state, fingerprint = _SAME_STATE.get(name, name), (name, _fingerprint(args))
        if self._state.get(state) != fingerprint:
            self._state[state] = fingerprint
            self._viewer._record('call', self._id, name, args)

    def set_transform(self, matrix: Any) -> None:
        self._set('set_transform', np.asarray(matrix, np.float32).ravel())

    def set_rendering(self, rendering: Any) -> None:
        self._set('set_rendering', _rendering(rendering))

    def set_clipping_planes(self, planes: Any) -> None:
        self._set('set_clipping_planes', np.asarray(planes, np.float32).ravel())

    def set_desired_timepoint(self, timepoint: int) -> None:
        self._timepoint = int(timepoint)
        self._set('set_desired_timepoint', timepoint)

    # -- chunks ------------------------------------------------------------------
    def _supply(self, method: str, *args: Any) -> None:
        with self._lock:
            self._supplied[args[:5]] = False
        # copied, as the layer's data may change before this is sent
        self._viewer._record('call', self._id, method, [*map(int, args[:5]), np.array(args[5], order='C')])

    def wanted_keys(self) -> list[tuple]:
        """What the browser said it's missing after the last frame, most urgent
        first, but no more than should go in one.

        The last frame may have shown another timepoint. What's in view is the same, so
        this asks for those chunks of the current one.
        """
        with self._lock:
            room = self._chunks_per_frame - len(self._supplied)
            wanted = [(level, self._timepoint, *rest) for level, _, *rest in self._wanted]
            return [key for key in wanted if key[:5] not in self._supplied][: max(room, 0)]

    def pending_count(self) -> int:
        return 0  # the browser reports what's left

    def _on_sent(self, key: tuple) -> None:
        with self._lock:
            self._supplied[key] = True

    def _exists(self, key: tuple) -> bool:
        level, _, *index = key[:5]
        return (
            all(type(i) is int for i in key) and 0 <= level < len(self._grids)
            and all(0 <= i < n for i, n in zip(index, self._grids[level], strict=True))
        )

    def _on_wanted(self, flat: list[int]) -> bool:
        """Takes the browser's answer to a frame. Returns True if it's news."""
        wanted = [tuple(flat[i : i + 6]) for i in range(0, len(flat), 6)]
        # anyone who looks on can answer anything
        wanted = [key for key in wanted if self._exists(key)]
        with self._lock:
            changed = {key[:5] for key in wanted} != {key[:5] for key in self._wanted}
            self._wanted = wanted
            self._supplied = {key: False for key, is_sent in self._supplied.items() if not is_sent}
        return changed and bool(wanted)

    def __del__(self) -> None:
        self._viewer._record('delete', self._id)


class RemoteViewer:
    """Collects what to draw, and turns it into messages with :meth:`flush`."""

    def __init__(self, width: int, height: int) -> None:
        self._ids = itertools.count()
        self._streaming: dict[int, Any] = {}
        self._operations: list[tuple] = []
        self._scene: dict[str, Any] = {'visuals': []}
        self.resize(width, height)

    def _record(self, *operation: Any) -> None:
        self._operations.append(operation)  # atomic, so it can be called from any thread

    # -- what the canvas and adapters use ------------------------------------------
    def new_visual(self, class_name: str, *args: Any, **kwargs: Any) -> RemoteVisual:
        """Create a visual of a bovista class; ``args`` are the constructor's after the viewer."""
        import weakref

        visual_id = next(self._ids)
        if not args:
            self._record('create', visual_id, class_name, [])
            return RemoteVisual(self, visual_id)
        levels, max_tiles = args
        atlas_format = kwargs['atlas_format']
        self._record('create', visual_id, class_name, [
            [
                [*map(list, (v.volume_size, v.chunk_size, v.voxel_size)), v.scale_factor, list(v.translation)]
                for v in levels
            ],
            int(max_tiles), 1, atlas_format,
        ])
        # as they're sent
        voxel_bytes = {'r8unorm': 1, 'r8uint': 1, 'r16unorm': 2, 'r16uint': 2, 'rgba16float': 16}.get(atlas_format, 4)
        visual = RemoteVisual(
            self, visual_id, voxel_bytes * int(np.prod(levels[0].chunk_size)),
            [tuple(-(-n // t) for n, t in zip(v.volume_size, v.chunk_size, strict=True)) for v in levels],
        )
        # A frame only has so many as it is. If bovista kept some for later ones, nothing would ask for those.
        visual.set_max_tiles_per_frame(2**31)
        self._streaming[visual_id] = weakref.ref(visual)
        return visual

    def resize(self, width: int, height: int) -> None:
        self._scene['size'] = [int(width), int(height)]

    def clear_visuals(self) -> None:
        self._scene['visuals'] = []

    def add(self, visual: RemoteVisual, viewport: Any = None) -> None:
        self._scene['visuals'].append([visual._id, None if viewport is None else [int(v) for v in viewport]])

    def set_background_color(self, *color: float) -> None:
        self._scene['background'] = color

    def set_transparency(self, transparency: Any) -> None:
        self._scene['transparency'] = _transparency(transparency)

    def set_camera(self, *args: Any, **kwargs: Any) -> None:
        self._scene['camera'] = {'args': args, **kwargs}

    def prepare(self) -> None:
        """What's missing is only known once the browser has drawn a frame."""

    # -- messages ----------------------------------------------------------------------
    def flush(self) -> bytes:
        """Everything since the last time, as a message."""
        operations = []
        for _ in range(len(self._operations)):  # leaves what threads add meanwhile
            operation = self._operations.pop(0)
            operations.append(operation)
            if operation[0] == 'call' and operation[2].startswith('set_chunk_data_'):
                reference = self._streaming.get(operation[1])  # gone if a thread was late
                visual = reference and reference()
                if visual is not None:
                    visual._on_sent(tuple(operation[3][:5]))
        return encode({'operations': operations, 'scene': self._scene})

    def on_wanted(self, wanted: dict[str, list[int]]) -> bool:
        """Takes what the browser is missing, by visual. True if any of it is new."""
        news = False
        for visual_id, reference in list(self._streaming.items()):
            visual = reference()
            if visual is None:
                del self._streaming[visual_id]
            else:
                news |= visual._on_wanted(wanted.get(str(visual_id), []))
        return news
