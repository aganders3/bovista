"""Shared adapter for Image and Labels layers, which bovista streams in chunks."""

from __future__ import annotations

import warnings
from concurrent.futures import Future
from typing import Any

import numpy as np

from napari_bovista.chunks import Geometry, Kind, PyramidSource, SliceSource
from napari_bovista.layers.base import BovistaBaseLayer
from napari_bovista.visuals import new_visual, set_clipping_planes, voxel_bytes

# GPU memory for one layer's chunks. Only what a layer can use is allocated, and
# bovista drops to a coarser level when the chunks in view wouldn't fit.
CHUNK_BUDGET_BYTES = 2**30
MAX_CHUNKS_2D = 512
# Multiscale 2D: leave room for the chunks of this many recently viewed slices.
CACHED_SLICES = 8

# bovista tags chunks with a "timepoint" and shows one at a time. Here each
# distinct slice of the data gets its own, so stale chunks are never shown.
MAX_SLICE_IDS = 8192

ChunkKey = tuple[int, int, int, int, int]  # level, slice id, z, y, x
Position = tuple[int, int, int, int]  # the same without the slice


class BovistaScalarFieldLayer(BovistaBaseLayer):
    """Common machinery; subclasses choose the visual and its colors."""

    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        self._visual: Any = None
        self._visual_key: tuple[str, Geometry] | None = None
        self._source: SliceSource | PyramidSource | None = None
        self._slice_id = 0
        self._next_slice_id = 0
        self._slice_ids: dict[tuple, int] = {}
        self._data_changed = True
        self._data_refreshes = 0
        """How often napari refreshed the layer since the last draw, for other reasons than
        those that ``_on_move`` and ``_on_visible`` know."""
        self._move_refreshes = 0
        """How many of those came since the layer moved, if it hasn't said so yet."""
        self._transform = self._full_transform()
        self._sent: dict[Position, tuple[str, int]] = {}
        """Checksums of the chunks of this slice that were sent, if it's in memory."""
        self._touched: set[Position] = set()
        """Chunks that were painted on since the last draw."""
        self._capacity = 0
        self._colors_changed = True
        self._loading: dict[ChunkKey, Future] = {}
        self._failed: set[ChunkKey] = set()

        events = layer.events
        for emitter in (
            events.colormap, events.rendering, events.depiction, layer.plane.events,
        ):
            emitter.connect(self._on_appearance_change)
        for emitter in (
            events.scale, events.translate, events.rotate, events.shear, events.affine,
        ):
            emitter.connect(self._on_move)
        events.visible.connect(self._on_visible)

    @property
    def follows_canvas_level(self) -> bool:
        # bovista picks levels per chunk, so napari only needs to load the
        # coarsest one, which it uses for thumbnails and picking
        return not self.layer.multiscale

    # -- subclass hooks --------------------------------------------------------
    def _visual_class(self) -> str:
        """Name of the bovista class to draw with."""
        raise NotImplementedError

    def _voxel_kind(self) -> Kind:
        return 'values'

    def _slice_values(self) -> np.ndarray:
        """The loaded slice, as the values to draw."""
        raise NotImplementedError

    def _convert_chunk(self) -> Any:
        """Function turning loaded raw data into the values to draw, or None."""
        return None

    def _apply_colors(self, visual: Any) -> None:
        raise NotImplementedError

    # -- model events -----------------------------------------------------------
    def _on_data_change(self, event: Any = None) -> None:
        self._data_changed = True
        self._data_refreshes += 1
        before, self._transform = self._transform, self._full_transform()
        if not np.array_equal(before, self._transform):
            self._move_refreshes = 1
        elif self._move_refreshes:
            self._move_refreshes += 1  # the viewer makes it do so again, as its extent changed
        self.update()

    def _full_transform(self) -> np.ndarray:
        return self.layer._transforms[1:].simplified.affine_matrix

    # napari refreshes layers that move or are shown again, and only then says why.
    def _on_move(self, event: Any = None) -> None:
        self._data_refreshes -= self._move_refreshes
        self._move_refreshes = 0

    def _on_visible(self, event: Any = None) -> None:
        # Arrays may have been edited in the meantime: refreshing does nothing while hidden.
        # What has to be loaded rarely is, and that can take long.
        layer = self.layer
        in_memory = layer.multiscale and any(isinstance(level, np.ndarray) for level in layer.data)
        if layer.visible and not in_memory:
            self._data_refreshes -= 1

    def _on_appearance_change(self, event: Any = None) -> None:
        self._colors_changed = True
        self.update()

    # -- drawing ------------------------------------------------------------------
    def draw(self, gpu: Any) -> list[Any]:
        layer = self.layer
        if not layer.visible or layer._slice.empty:
            return []
        if self._data_changed:
            self._update_source()
            self._data_changed = False
            self._data_refreshes = self._move_refreshes = 0
            self._colors_changed = True  # label tables depend on the data's dtype

        key = (self._visual_class(), self._source.geometry)
        if key != self._visual_key:
            self._create_visual(gpu, *key)
            self._visual_key = key
            self._colors_changed = True

        visual = self._visual
        for position in self._touched:
            self._send(position)
        self._touched.clear()
        visual.set_desired_timepoint(self._slice_id)
        visual.set_transform(self._model_matrix())
        mode, opacity = self._blend_mode_and_opacity()
        visual.set_blend_mode(mode)
        visual.set_opacity(opacity)
        # like the vispy backend, slices aren't clipped
        set_clipping_planes(visual, self._clipping_planes() if layer._slice_input.ndisplay == 3 else [])
        if self._colors_changed:
            self._apply_colors(visual)
            self._colors_changed = False
        return [visual]

    def _update_source(self) -> None:
        layer = self.layer
        if not layer.multiscale:
            previous = self._source
            self._source = SliceSource(
                self._slice_values(), layer._slice_input.ndisplay, self._voxel_kind()
            )
            self._touched.clear()
            if not self._shows_same(previous):
                self._sent.clear()
                self._slice_id = self._new_slice_id()
            return

        previous = self._source
        source = PyramidSource(layer, self._voxel_kind(), self._convert_chunk())
        is_same_point = isinstance(previous, PyramidSource) and (
            (source.point, source.position, source.geometry) == (previous.point, previous.position, previous.geometry)
        )
        if (
            previous is None
            or source.data is not previous.data
            # Same point again means the layer was refreshed: unless that's because it
            # moved, chunks loaded so far may be out of date, for every slice.
            or (self._data_refreshes and is_same_point)
        ):
            self._slice_ids.clear()
        if is_same_point:
            self._failed.clear()
        self._source = source
        cache_key = (source.position, source.geometry)
        if cache_key not in self._slice_ids:
            self._slice_ids[cache_key] = self._new_slice_id()
        if self._slice_id != self._slice_ids[cache_key]:
            self._slice_id = self._slice_ids[cache_key]
            self._failed.clear()  # they may work by the time they're needed again

    def _shows_same(self, previous: SliceSource | PyramidSource | None) -> bool:
        """Whether everything that was sent is still right, as when the layer only moved."""
        source = self._source
        return bool(
            isinstance(previous, SliceSource)
            and source.geometry == previous.geometry
            and self._sent
            # those that made room for others would have to be compared too
            and len(self._sent) <= self._capacity
            and all(source.checksum(*position) == checksum for position, checksum in self._sent.items())
        )

    def _new_slice_id(self) -> int:
        if self._next_slice_id == MAX_SLICE_IDS:
            # start over with an empty visual, so no old chunk can match a reused id
            self._next_slice_id = 0
            self._slice_ids.clear()
            self._visual_key = None
        self._next_slice_id += 1
        return self._next_slice_id - 1

    def _create_visual(self, gpu: Any, class_name: str, geometry: Geometry) -> None:
        import bovista

        self._cancel_loading()
        self._failed.clear()
        self._sent.clear()
        self._touched.clear()
        levels = [
            bovista.LevelMetadata(
                volume_size=level.shape,
                chunk_size=geometry.tile,
                voxel_size=level.voxel_size,
                # napari puts voxel centers on integers
                translation=(-0.5, -0.5, -0.5),
            )
            for level in geometry.levels
        ]
        chunk_bytes = int(np.prod(geometry.tile)) * voxel_bytes(gpu, geometry.atlas_format)
        limit = CHUNK_BUDGET_BYTES // chunk_bytes
        useful = geometry.tile_count
        if geometry.tile[0] == 1:
            if self.layer._slice_input.ndisplay == 2:  # in 3D, chunks of flat data are smaller
                limit = min(limit, MAX_CHUNKS_2D)
            if self.layer.multiscale:
                useful *= CACHED_SLICES
        self._capacity = max(1, min(limit, useful))
        self._visual = new_visual(
            gpu,
            class_name,
            levels,
            self._capacity,
            atlas_format=geometry.atlas_format,
        )
        self._visual.set_display_colors(True)
        if self._source.in_memory:
            # the whole view should appear in one frame
            self._visual.set_max_bytes_per_frame(None)

    # -- chunks ----------------------------------------------------------------------
    def serve(self) -> bool:
        if self._visual is None or self._source is None:
            return False
        wanted = [key[:5] for key in self._visual.wanted_keys()]
        if self._source.in_memory:
            for level, _, *position in wanted:
                self._send((level, *position))
            return bool(wanted)
        self._load(wanted)
        if self._visual.pending_count():
            # more chunks arrived than bovista uploads per frame
            self.update()
        return False

    def _send(self, position: Position) -> None:
        """Hand over a chunk that's in memory."""
        level, *rest = position
        self._sent[position] = self._source.checksum(*position)
        self._push(self._visual, self._source, (level, self._slice_id, *rest))

    def _push(self, visual: Any, source: SliceSource | PyramidSource, key: ChunkKey) -> None:
        """Hand over a chunk. Also called from worker threads."""
        level, _, z, y, x = key
        data = source.read(level, z, y, x)
        if source.geometry.atlas_format in ('r8unorm', 'r8uint'):
            visual.set_chunk_data_u8(*key, np.ascontiguousarray(data, dtype=np.uint8))
        elif source.geometry.atlas_format in ('r16unorm', 'r16uint'):
            visual.set_chunk_data_u16(*key, np.ascontiguousarray(data, dtype=np.uint16))
        elif source.geometry.atlas_format == 'r32uint':
            visual.set_chunk_data_u32(*key, np.ascontiguousarray(data, dtype=np.uint32))
        else:
            visual.set_chunk_data_f32(*key, np.ascontiguousarray(data, dtype=np.float32))

    def _load(self, wanted: list[ChunkKey]) -> None:
        """Start loading chunks in worker threads, most urgent first."""
        if self._canvas is None:
            return
        needed = {self._loading[key] for key in wanted if key in self._loading}
        for key, future in list(self._loading.items()):
            # only drops chunks no worker has started on
            if future.done() or (future not in needed and future.cancel()):
                del self._loading[key]
        groups: dict[tuple, list[ChunkKey]] = {}
        for key in wanted:
            if key not in self._loading and key not in self._failed:
                level, _, z, y, x = key
                groups.setdefault(self._source.group(level, z, y, x), []).append(key)
        for keys in groups.values():
            future = self._canvas.executor.submit(
                self._load_chunks, self._visual, self._source, keys, self._canvas.redraw_soon
            )
            self._loading.update(dict.fromkeys(keys, future))

    def _load_chunks(self, visual: Any, source: PyramidSource, keys: list[ChunkKey], redraw: Any) -> None:
        """Runs in a worker thread."""
        for key in keys:
            level, _, z, y, x = key
            try:
                self._push(visual, source, key)
            except Exception as e:  # noqa: BLE001 - whatever the data source raises
                # Don't ask again every frame, only once back at this slice; coarser
                # data stays visible instead.
                self._failed.add(key)
                warnings.warn(
                    f"Loading a chunk of layer '{self.layer.name}' failed "
                    f'(level {level}, chunk {(z, y, x)}): {e!r}',
                    stacklevel=2,
                )
            redraw()

    def _cancel_loading(self) -> None:
        for future in self._loading.values():
            future.cancel()
        self._loading.clear()

    def close(self) -> None:
        self.layer.plane.events.disconnect(self)
        self._cancel_loading()
        super().close()
        self._visual = self._source = None
