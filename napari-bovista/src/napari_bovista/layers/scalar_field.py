"""Shared adapter for Image and Labels layers, which bovista streams in chunks."""

from __future__ import annotations

import warnings
from concurrent.futures import Future
from typing import Any

import numpy as np

from napari_bovista.chunks import Geometry, PyramidSource, SliceSource
from napari_bovista.layers.base import BovistaBaseLayer
from napari_bovista.visuals import new_visual, voxel_bytes

# GPU memory for one layer's chunks. Only what a layer can use is allocated, and
# bovista drops to a coarser level when the chunks in view wouldn't fit.
CHUNK_BUDGET_BYTES = 2**30
MAX_CHUNKS_2D = 512
# Multiscale 2D: leave room for the chunks of this many recently viewed slices.
CACHED_SLICES = 8
# The same for volumes, which need room for the next while showing one.
CACHED_VOLUMES = 3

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
        self._source_data: Any = None
        self._next_source: PyramidSource | None = None
        self._sources: dict[int, PyramidSource] = {}
        """By slice id: this one, and the next if we load that already."""
        self._is_new_slice = False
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
        if not self._source.in_memory:
            visual.set_prefetch_timepoints([i for i in self._sources if i != self._slice_id])
        visual.set_transform(self._model_matrix())
        mode, opacity = self._blend_mode_and_opacity()
        visual.set_blend_mode(mode)
        visual.set_opacity(opacity)
        # like the vispy backend, slices aren't clipped
        visual.set_clip_planes(self._clipping_planes() if layer._slice_input.ndisplay == 3 else [])
        if self._colors_changed:
            self._apply_colors(visual)
            self._colors_changed = False
        return [visual]

    def _update_source(self) -> None:
        layer = self.layer
        if not layer.multiscale:
            self._source = SliceSource(
                self._slice_values(), layer._slice_input.ndisplay, channels=getattr(layer, 'rgb', False)
            )
            self._slice_id = self._new_slice_id()
            return

        previous = self._source
        source = PyramidSource(layer, self._convert_chunk())
        upcoming, self._next_source = self._next_source, None
        reloading = (
            isinstance(previous, PyramidSource)
            and layer.data is self._source_data
            and source.position == previous.position
            and source.geometry == previous.geometry
        )
        if reloading or layer.data is not self._source_data:
            # Same slice again means the layer was refreshed: chunks loaded so
            # far may be out of date, for every slice.
            self._slice_ids.clear()
        elif upcoming is not None and (source.position, source.geometry) == (upcoming.position, upcoming.geometry):
            source = upcoming  # which has read some of it
        self._source, self._source_data = source, layer.data
        slice_id = self._id_of(source)
        if not reloading and isinstance(previous, PyramidSource):
            self._is_new_slice = True
            self._next_source = self._predict_next(previous, source)
        self._slice_id = slice_id
        self._sources = {slice_id: source}
        if self._next_source is not None:
            self._sources[self._id_of(self._next_source)] = self._next_source

    def _id_of(self, source: PyramidSource) -> int:
        key = (source.position, source.geometry)
        if key not in self._slice_ids:
            self._slice_ids[key] = self._new_slice_id()
        return self._slice_ids[key]

    def _predict_next(self, previous: PyramidSource, current: PyramidSource) -> PyramidSource | None:
        """The slice after this one, if the last step was one that playing or dragging a slider makes."""
        layer = self.layer
        axes = layer._slice_input.not_displayed
        moved = [d for d in axes if previous.point[d] != current.point[d]]
        if len(moved) != 1 or current.geometry != previous.geometry:
            return None
        (axis,) = moved
        size = layer.level_shapes[0][axis]
        here, before = current.point[axis], previous.point[axis]
        there = here + (here - before)
        if there > size - 0.5:
            there = 0.0  # playing starts over
        elif there < -0.5:
            return None
        if abs(here - before) > size / 2:  # it just did
            there = here + 1
        source = PyramidSource(
            layer, self._convert_chunk(), (*current.point[:axis], there, *current.point[axis + 1 :])
        )
        return None if source.position == current.position else source

    def _new_slice_id(self) -> int:
        if self._next_slice_id == MAX_SLICE_IDS:
            # start over with an empty visual, so no old chunk can match a reused id
            self._next_slice_id = 0
            self._slice_ids.clear()
            self._next_source = None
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
        chunk_bytes = int(np.prod(geometry.tile)) * voxel_bytes(gpu, class_name, geometry.atlas_format)
        limit = CHUNK_BUDGET_BYTES // chunk_bytes
        useful = geometry.tile_count
        is_flat = geometry.tile[0] == 1
        if is_flat:
            limit = min(limit, MAX_CHUNKS_2D)
        if self.layer.multiscale and any(self.layer.level_shapes[0][d] > 1 for d in self.layer._slice_input.not_displayed):
            useful *= CACHED_SLICES if is_flat else CACHED_VOLUMES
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
    @property
    def is_waiting_for_slice(self) -> bool:
        return self._is_new_slice

    @property
    def is_loading(self) -> bool:
        if self._visual is None or self._source is None or self._source.in_memory or not self.layer.visible:
            return False
        return self._data_changed or bool(self._visual.pending_count() or self._missing())

    def _missing(self) -> list[tuple]:
        """What bovista wants that isn't known to fail."""
        return [key for key in self._visual.wanted_keys() if key[:5] not in self._failed]

    def serve(self, has_time: bool = True) -> bool:
        if self._visual is None or self._source is None:
            return False
        if self._source.in_memory:
            wanted = [key[:5] for key in self._visual.wanted_keys()]
            for key in wanted:
                self._push(self._visual, self._source, key)
            return bool(wanted)
        missing = self._missing()
        self._load([key[:5] for key in missing])
        # more chunks may have arrived than bovista uploads at a time
        has_more = self._visual.pending_count() > 0
        self._is_new_slice = self._is_new_slice and (has_more or any(key[5] == 0 for key in missing))
        if has_more and not has_time and self._canvas is not None:
            resident, visible = self._visual.load_status()
            (self._canvas.update if resident < visible else self._canvas.keep_loading)()
        return has_more and has_time

    def _push(self, visual: Any, source: SliceSource | PyramidSource, key: ChunkKey) -> None:
        """Hand over a chunk. Also called from worker threads."""
        level, _, z, y, x = key
        data = source.read(level, z, y, x)
        if source.geometry.atlas_format == 'r8unorm':
            visual.set_chunk_data_u8(*key, np.ascontiguousarray(data, dtype=np.uint8))
        elif source.geometry.atlas_format == 'r16unorm':
            visual.set_chunk_data_u16(*key, np.ascontiguousarray(data, dtype=np.uint16))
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
            level, slice_id, z, y, x = key
            if key not in self._loading and slice_id in self._sources:
                group = self._sources[slice_id].group(level, z, y, x)
                groups.setdefault((slice_id, *group), []).append(key)
        for (slice_id, *_), keys in groups.items():
            future = self._canvas.executor.submit(
                self._load_chunks, self._visual, self._sources[slice_id], keys, self._canvas
            )
            self._loading.update(dict.fromkeys(keys, future))

    def _load_chunks(self, visual: Any, source: PyramidSource, keys: list[ChunkKey], canvas: Any) -> None:
        """Runs in a worker thread."""
        for key in keys:
            level, _, z, y, x = key
            try:
                self._push(visual, source, key)
            except Exception as e:  # noqa: BLE001 - whatever the data source raises
                # Don't ask again every frame; coarser data stays visible instead.
                self._failed.add(key)
                warnings.warn(
                    f"Loading a chunk of layer '{self.layer.name}' failed "
                    f'(level {level}, chunk {(z, y, x)}): {e!r}',
                    stacklevel=2,
                )
            # the next slice can become the current one meanwhile, but that draws a frame anyway
            (canvas.redraw_soon if key[1] == self._slice_id else canvas.keep_loading_soon)()

    def _cancel_loading(self) -> None:
        for future in self._loading.values():
            future.cancel()
        self._loading.clear()

    def close(self) -> None:
        self._cancel_loading()
        super().close()
        self._visual = self._source = self._source_data = self._next_source = None
        self._sources = {}
