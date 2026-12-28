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

from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

TILE_2D = (1, 256, 256)
TILE_3D = (64, 64, 64)
MAX_LEVELS = 16  # bovista's VT_MAX_LODS

# Values these hold exactly fit in a half float.
_HALF_FLOAT_DTYPES = {np.dtype(t) for t in (bool, np.uint8, np.int8, np.float16)}


def _atlas_format(dtype: Any) -> str:
    """The smallest of bovista's voxel formats that's exact, or 32-bit floats."""
    if dtype in _HALF_FLOAT_DTYPES:
        return 'r16float'
    return 'r16unorm' if dtype == np.uint16 else 'r32float'


def _color_format(dtype: Any) -> str:
    return 'rgba8unorm' if dtype in (bool, np.uint8) else 'rgba16float'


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
    skip the same voxels that nearest-neighbour sampling would. With ``channels``,
    the last axis of the data holds colors.
    """

    in_memory = True

    def __init__(self, data: np.ndarray, ndisplay: int, *, channels: bool = False) -> None:
        data = np.asarray(data)
        self.data = _reshape_to_3d(data, channels)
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
            atlas_format=(_color_format if channels else _atlas_format)(data.dtype),
        )

    def read(self, level: int, z: int, y: int, x: int) -> np.ndarray:
        return self._levels[level][
            tuple(slice(i * t, (i + 1) * t) for i, t in zip((z, y, x), self.geometry.tile, strict=True))
        ]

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


class PyramidSource:
    """Loads chunks of a multiscale layer at the current slice.

    ``convert`` turns raw loaded data into the values to draw. Instances are
    immutable snapshots, so chunks can be read from any thread while the layer
    moves on to another slice.
    """

    in_memory = False

    def __init__(self, layer: Any, convert: Callable[[np.ndarray], np.ndarray] | None = None) -> None:
        state = layer._slicing_state
        self._request = state._make_slice_request_internal(
            slice_input=state._slice_input,
            data_slice=state.data_slice,
            dask_indexer=nullcontext,
        )
        self._convert = convert
        self._channels = getattr(layer, 'rgb', False)
        self._displayed = tuple(state._slice_input.displayed)
        locked = layer.locked_data_level
        self._level_indices = (
            list(range(len(layer.data)))[:MAX_LEVELS] if locked is None else [locked]
        )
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
            atlas_format=(_color_format if self._channels else _atlas_format)(np.dtype(layer.dtype)),
        )
        self.position = tuple(
            repr(self._request._indices(self._request._thick_slice_at_level(i)))
            for i in self._level_indices
        )
        """Identifies the slice: equal positions load equal data."""

    def read(self, level: int, z: int, y: int, x: int) -> np.ndarray:
        request, i = self._request, self._level_indices[level]
        crop = [slice(None)] * request.slice_input.ndim
        shape, tile = self.geometry.levels[level].shape, self.geometry.tile
        first = 3 - len(self._displayed)
        for axis, d in enumerate(self._displayed, start=first):
            start = (z, y, x)[axis] * tile[axis]
            crop[d] = slice(start, min(start + tile[axis], shape[axis]))
        data = request._project_thick_slice(request.data[i], request._thick_slice_at_level(i), crop)
        data = np.transpose(data, request._get_order())
        if self._convert is not None:
            data = self._convert(data)
        return _reshape_to_3d(data, self._channels)
