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
        self._colors_changed = True
        self._loading: dict[ChunkKey, Future] = {}
        self._failed: set[ChunkKey] = set()

        events = layer.events
        for emitter in (
            events.colormap, events.rendering, events.depiction, layer.plane.events,
        ):
            emitter.connect(self._on_appearance_change)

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
        self.update()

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
            self._colors_changed = True  # label tables depend on the data's dtype

        key = (self._visual_class(), self._source.geometry)
        if key != self._visual_key:
            self._create_visual(gpu, *key)
            self._visual_key = key
            self._colors_changed = True

        visual = self._visual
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
            self._source = SliceSource(
                self._slice_values(), layer._slice_input.ndisplay, self._voxel_kind()
            )
            self._slice_id = self._new_slice_id()
            return

        previous = self._source
        source = PyramidSource(layer, self._voxel_kind(), self._convert_chunk())
        if (
            previous is None
            or source.data is not previous.data
            # Same point again means the layer was refreshed: chunks loaded so
            # far may be out of date, for every slice.
            or (source.point, source.position, source.geometry) == (previous.point, previous.position, previous.geometry)
        ):
            self._slice_ids.clear()
        self._source = source
        cache_key = (source.position, source.geometry)
        if cache_key not in self._slice_ids:
            self._slice_ids[cache_key] = self._new_slice_id()
        if self._slice_id != self._slice_ids[cache_key]:
            self._slice_id = self._slice_ids[cache_key]
            self._failed.clear()  # they may work by the time they're needed again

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
        finest = geometry.levels[0].voxel_size[2]
        levels = [
            bovista.LevelMetadata(
                volume_size=level.shape,
                chunk_size=geometry.tile,
                voxel_size=level.voxel_size,
                scale_factor=max(level.voxel_size) / finest,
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
        self._visual = new_visual(
            gpu,
            class_name,
            levels,
            max(1, min(limit, useful)),
            atlas_format=geometry.atlas_format,
        )
        self._visual.set_display_colors(True)
        if self._source.in_memory:
            # the whole view should appear in one frame
            self._visual.set_max_tiles_per_frame(2**31)

    # -- chunks ----------------------------------------------------------------------
    def serve(self) -> bool:
        if self._visual is None or self._source is None:
            return False
        wanted = [key[:5] for key in self._visual.wanted_keys()]
        if self._source.in_memory:
            for key in wanted:
                self._push(self._visual, self._source, key)
            return bool(wanted)
        self._load(wanted)
        if self._visual.pending_count():
            # more chunks arrived than bovista uploads per frame
            self.update()
        return False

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
