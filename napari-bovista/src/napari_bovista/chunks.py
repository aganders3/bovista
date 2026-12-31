"""Chunk sources: how napari layers serve image data to bovista.

bovista draws from a pyramid of fixed-size chunks and publishes which ones it
wants each frame. A source describes the pyramid for what a layer currently
displays and returns the voxels of one chunk. All loading is napari's:

* :class:`SliceSource` cuts up the slice napari already loaded (sync or async),
  for single-scale layers. The chunks are in memory, so they're served within
  the frame that asks for them.
* :class:`PyramidSource` loads single chunks of a multiscale layer through
  napari's slice request, from worker threads.

Axes here are the displayed ones in napari's (z, y, x) display order. 2D views
are volumes one voxel deep.
"""

from __future__ import annotations

import itertools
import threading
import zlib
from collections import OrderedDict
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

TILE_2D = (1, 256, 256)
TILE_3D = (64, 64, 64)
MAX_LEVELS = 16  # bovista's VT_MAX_LODS

# How much a multiscale layer keeps of the stored chunks it read last, see PyramidSource.
BLOCK_CACHE_BYTES = 2**28

Kind = Literal['values', 'colors', 'labels']
"""What voxels are. Colors have an axis of their own, the last. Labels are the indices napari makes of them."""

_ATLAS_FORMATS = {
    np.dtype(dtype): name for dtype, name in (
        (bool, 'r8unorm'), (np.uint8, 'r8unorm'), (np.uint16, 'r16unorm'),
        (np.int8, 'r16float'), (np.float16, 'r16float'),
    )
}


def _atlas_format(kind: Kind, dtype: Any) -> str:
    """The smallest of bovista's voxel formats that's exact, or floats."""
    dtype = np.dtype(dtype)
    if kind == 'colors':
        return 'rgba8unorm' if dtype in (bool, np.uint8) else 'rgba16float'
    if kind == 'labels':  # those that are floats are integers too
        return {1: 'r8uint', 2: 'r16uint'}.get(dtype.itemsize, 'r32uint')
    return _ATLAS_FORMATS.get(dtype, 'r32float')


@dataclass(frozen=True)
class Level:
    """One resolution level."""

    shape: tuple[int, int, int]
    """Size in voxels of this level."""
    voxel_size: tuple[float, float, float]
    """Size of one of its voxels, in full-resolution voxels."""


@dataclass(frozen=True)
class Geometry:
    """Everything a bovista visual fixes at construction."""

    levels: tuple[Level, ...]
    tile: tuple[int, int, int]
    atlas_format: str
    """How bovista stores voxels."""

    @property
    def tile_count(self) -> int:
        return sum(
            int(np.prod([-(-n // t) for n, t in zip(level.shape, self.tile, strict=True)]))
            for level in self.levels
        )


def _tile_for(shape: tuple[int, ...], ndisplay: int) -> tuple[int, int, int]:
    tile = TILE_3D if ndisplay == 3 else TILE_2D
    return tuple(min(t, max(n, 1)) for t, n in zip(tile, shape, strict=True))


def _pad_to_3d(values: Any, fill: Any) -> tuple:
    values = tuple(values)
    return (fill,) * (3 - len(values)) + values


def _reshape_to_3d(data: np.ndarray, channels: bool) -> np.ndarray:
    if channels:
        return data.reshape((*_pad_to_3d(data.shape[:-1], 1), data.shape[-1]))
    return data.reshape(_pad_to_3d(data.shape, 1))


class SliceSource:
    """Serves an array that's already in memory.

    Coarser levels are strided views of it, which cost nothing to make. They
    bound the number of chunks in view for arrays larger than the canvas, and
    skip the same voxels that nearest-neighbour sampling would.
    """

    in_memory = True

    def __init__(self, data: np.ndarray, ndisplay: int, kind: Kind = 'values') -> None:
        data = np.asarray(data)
        self.data = _reshape_to_3d(data, kind == 'colors')
        full = self.data.shape[:3]
        tile = _tile_for(full, ndisplay)
        strides = [(1, 1, 1)]
        while len(strides) < MAX_LEVELS:
            last = strides[-1]
            shape = [-(-n // s) for n, s in zip(full, last, strict=True)]
            if all(n <= t for n, t in zip(shape, tile, strict=True)):
                break
            strides.append(
                tuple(s * 2 if n > t else s for s, n, t in zip(last, shape, tile, strict=True))
            )
        # start half a stride in, so each voxel is the middle of what it stands for
        self._levels = [self.data[tuple(slice(s // 2, None, s) for s in st)] for st in strides]
        self.geometry = Geometry(
            levels=tuple(
                Level(level.shape[:3], tuple(float(s) for s in st))
                for level, st in zip(self._levels, strides, strict=True)
            ),
            tile=tile,
            atlas_format=_atlas_format(kind, data.dtype),
        )

    def read(self, level: int, z: int, y: int, x: int) -> np.ndarray:
        return self._levels[level][
            tuple(slice(i * t, (i + 1) * t) for i, t in zip((z, y, x), self.geometry.tile, strict=True))
        ]

    def checksum(self, level: int, z: int, y: int, x: int) -> tuple[str, int]:
        """Tells whether a chunk has changed, much faster than sending it again."""
        data = self.read(level, z, y, x)
        return data.dtype.str, zlib.crc32(np.ascontiguousarray(data))

    def chunks_touching(self, offset: Any, shape: Any) -> list[tuple[int, int, int, int]]:
        """(level, z, y, x) of the chunks showing any of the given region."""
        offset, shape = _pad_to_3d(offset, 0), _pad_to_3d(shape, 1)
        keys = []
        for i, level in enumerate(self.geometry.levels):
            ranges = []
            for o, n, v, t, size in zip(
                offset, shape, level.voxel_size, self.geometry.tile, level.shape, strict=True
            ):
                first = int(o // v) // t
                last = min(int((o + n - 1) // v), size - 1) // t
                ranges.append(range(first, last + 1))
            keys += [(i, z, y, x) for z in ranges[0] for y in ranges[1] for x in ranges[2]]
        return keys


def _stored_chunks(array: Any) -> tuple[int, ...] | None:
    """The shape of the pieces an array is read in, if they're all the same."""
    layout = getattr(array, 'chunk_layout', None)  # tensorstore
    chunks = getattr(array, 'chunks', None) if layout is None else layout.read_chunk.shape
    if not chunks:
        return None
    shape = []
    for sizes in chunks:
        if isinstance(sizes, tuple):  # dask lists the size of each
            if any(size != sizes[0] for size in sizes[:-1]) or sizes[-1] > sizes[0]:
                return None
            sizes = sizes[0]
        shape.append(int(sizes))
    return tuple(shape)


class _BlockCache:
    """Blocks that were read last, for several threads: each is only read once."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._blocks: OrderedDict[tuple, Future] = OrderedDict()
        self._bytes = 0

    def get(self, key: tuple, read: Callable[[], np.ndarray]) -> np.ndarray:
        with self._lock:
            block = self._blocks.get(key)
            is_new = block is None
            if is_new:
                block = self._blocks[key] = Future()
            self._blocks.move_to_end(key)
        if not is_new:
            return block.result()  # maybe once another thread has read it
        try:
            data = read()
        except BaseException as e:
            with self._lock:
                del self._blocks[key]
            block.set_exception(e)
            raise
        with self._lock:
            block.set_result(data)
            self._bytes += data.nbytes
            for old in list(self._blocks):
                if self._bytes <= BLOCK_CACHE_BYTES:
                    break
                if self._blocks[old].done():
                    self._bytes -= self._blocks.pop(old).result().nbytes
        return data


class PyramidSource:
    """Loads chunks of a multiscale layer at the current slice.

    What's stored in larger chunks, or in ones that don't line up with bovista's, is
    read in blocks that do line up, so that nothing is decompressed for each chunk again.
    ``group`` tells which chunks to read together.

    ``convert`` turns raw loaded labels into the indices to draw. Instances are
    immutable snapshots, so chunks can be read from any thread while the layer
    moves on to another slice.
    """

    in_memory = False

    def __init__(
        self, layer: Any, kind: Kind = 'values', convert: Callable[[np.ndarray], np.ndarray] | None = None
    ) -> None:
        state = layer._slicing_state
        self._request = state._make_slice_request_internal(
            slice_input=state._slice_input,
            data_slice=state.data_slice,
            dask_indexer=nullcontext,
        )
        self.data = layer.data
        self.point = repr(state.data_slice)  # as text, since NaN isn't equal to itself
        """Where the slider is. It can move within a slice, unlike ``position``."""
        self._convert = convert
        self._channels = kind == 'colors'
        self._displayed = tuple(state._slice_input.displayed)
        locked = layer.locked_data_level
        self._level_indices = (
            list(range(len(layer.data)))[:MAX_LEVELS] if locked is None else [locked]
        )
        dtype = np.dtype(layer.dtype)
        # not an array of one, as numba would compile the function again for that
        converted = dtype if convert is None else convert(dtype.type(0)).dtype
        shapes = [
            _pad_to_3d((int(layer.level_shapes[i][d]) for d in self._displayed), 1)
            for i in self._level_indices
        ]
        full = _pad_to_3d((int(layer.level_shapes[0][d]) for d in self._displayed), 1)
        self.geometry = Geometry(
            levels=tuple(
                Level(shape, tuple(f / n for f, n in zip(full, shape, strict=True)))
                for shape in shapes
            ),
            tile=_tile_for(shapes[0], state._slice_input.ndisplay),
            atlas_format=_atlas_format(kind, converted),
        )
        self._blocks = _BlockCache()
        self._block_shapes = [
            self._block_shape(layer.data[i], shape, dtype.itemsize)
            for i, shape in zip(self._level_indices, shapes, strict=True)
        ]
        self.position = tuple(
            repr(self._indices(self._request._thick_slice_at_level(i))) for i in self._level_indices
        )
        """Identifies the slice: equal positions load equal data."""

    def _indices(self, data_slice: Any) -> Any:
        """What napari indexes the data with. Many positions of a slider can be the same slice."""
        request = self._request
        if request.projection_mode == 'none':
            return request._point_to_slices(data_slice.point)
        return request._data_slice_to_slices(data_slice, request.slice_input.displayed)

    def _block_shape(self, array: Any, level_shape: tuple[int, ...], voxel_bytes: int) -> tuple[int, int, int]:
        """The shape to read a level in. That's bovista's, except along axes where
        several of its chunks would need the same stored one."""
        tile, stored = self.geometry.tile, _stored_chunks(array)
        if stored is None:
            return tile
        stored = _pad_to_3d((stored[d] for d in self._displayed), 1)
        shape = tuple(
            t if t % c == 0 or n <= t else c for t, c, n in zip(tile, stored, level_shape, strict=True)
        )
        channels = array.shape[-1] if self._channels else 1
        # a block that's too large to keep would be read again anyway
        return shape if np.prod(shape, dtype=float) * channels * voxel_bytes <= BLOCK_CACHE_BYTES / 2 else tile

    def group(self, level: int, z: int, y: int, x: int) -> tuple[int, ...]:
        """The same for chunks that start in the same block."""
        block = self._block_shapes[level]
        return level, *(i * t // b for i, t, b in zip((z, y, x), self.geometry.tile, block, strict=True))

    def read(self, level: int, z: int, y: int, x: int) -> np.ndarray:
        shape, tile, block = self.geometry.levels[level].shape, self.geometry.tile, self._block_shapes[level]
        start = tuple(i * t for i, t in zip((z, y, x), tile, strict=True))
        stop = tuple(min(a + t, n) for a, t, n in zip(start, tile, shape, strict=True))
        if block == tile:
            return self._read_region(level, start, stop)

        chunk = None
        blocks = [range(a // b, (e - 1) // b + 1) for a, e, b in zip(start, stop, block, strict=True)]
        for index in itertools.product(*blocks):
            low = tuple(i * b for i, b in zip(index, block, strict=True))
            high = tuple(min(o + b, n) for o, b, n in zip(low, block, shape, strict=True))
            data = self._blocks.get((level, *index), lambda low=low, high=high: self._read_region(level, low, high))
            begin = tuple(map(max, start, low))
            end = tuple(map(min, stop, high))
            part = data[tuple(slice(a - o, e - o) for a, e, o in zip(begin, end, low, strict=True))]
            if part.shape[:3] == tuple(e - a for a, e in zip(start, stop, strict=True)):
                return part
            if chunk is None:
                chunk = np.empty((*(e - a for a, e in zip(start, stop, strict=True)), *part.shape[3:]), part.dtype)
            chunk[tuple(slice(a - o, e - o) for a, e, o in zip(begin, end, start, strict=True))] = part
        return chunk

    def _read_region(self, level: int, start: tuple[int, ...], stop: tuple[int, ...]) -> np.ndarray:
        request, i = self._request, self._level_indices[level]
        crop = [slice(None)] * request.slice_input.ndim
        first = 3 - len(self._displayed)
        for axis, d in enumerate(self._displayed, start=first):
            crop[d] = slice(start[axis], stop[axis])
        data = request._project_thick_slice(self.data[i], request._thick_slice_at_level(i), crop)
        data = np.transpose(data, request._get_order())
        if self._convert is not None:
            data = self._convert(data)
        return _reshape_to_3d(np.asarray(data), self._channels)
