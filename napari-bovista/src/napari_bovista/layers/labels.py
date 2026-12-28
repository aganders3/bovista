"""Labels layer adapter.

napari turns labels into small indices and a color table that is exact for the
layer's colormap, background and selection. bovista looks the colors up per
pixel, so they match the layer controls and never interpolate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from napari.utils.colormaps.colormap import CyclicLabelColormap

from napari_bovista.chunks import Geometry, SliceSource
from napari_bovista.layers.image import to_uint8
from napari_bovista.layers.scalar_field import CHUNK_BUDGET_BYTES, BovistaScalarFieldLayer
from napari_bovista.visuals import new_visual


class BovistaLabelsLayer(BovistaScalarFieldLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        events.labels_update.connect(self._on_partial_update)
        events.selected_label.connect(self._on_appearance_change)
        events.show_selected_label.connect(self._on_appearance_change)

    def _visual_class(self) -> str:
        return 'Labels' if self.layer._slice_input.ndisplay == 2 else 'LabelVolume'

    def _new_visual(self, gpu: Any, class_name: str, levels: list[Any], geometry: Geometry) -> Any:
        # They're compressed, and bovista only allocates what they take.
        return new_visual(gpu, class_name, levels, CHUNK_BUDGET_BYTES)

    def _slice_values(self) -> np.ndarray:
        return self.layer._slice.image.view  # already indices, with contours applied

    def _convert_chunk(self) -> Any:
        # The colormap changes in place, but every change that affects the
        # indices also refreshes the layer, which makes a new source.
        return self.layer.colormap._data_to_texture

    def _on_partial_update(self, event: Any) -> None:
        """Painting: replace just the chunks that were touched."""
        if self._data_changed or self._visual is None:
            return
        source = self._source
        if not isinstance(source, SliceSource):
            return
        # napari updated the slice in place; the source has a view of it
        if not np.shares_memory(source.data, self.layer._slice.image.view):
            self._on_data_change()
            return
        for level, z, y, x in source.chunks_touching(event.offset, event.data.shape):
            self._push(self._visual, source, (level, self._slice_id, z, y, x))
        self.update()

    def _apply_colors(self, visual: Any) -> None:
        if self._visual_class() == 'Labels':
            visual.set_slice_z(0.0)
        table = label_color_table(self.layer.colormap, np.dtype(self.layer.dtype))
        visual.set_label_table(to_uint8(table).tobytes())


def label_color_table(colormap: Any, dtype: np.dtype) -> np.ndarray:
    """(n, 4) colors for the indices ``colormap`` maps labels of ``dtype`` to."""
    if dtype.itemsize <= 2:
        # indices are the labels themselves
        table = np.array(colormap._get_mapping_from_cache(dtype), dtype=np.float32)
    elif isinstance(colormap, CyclicLabelColormap):
        # indices are 0 for background, else a position in the color cycle
        cycle = np.asarray(colormap.colors, dtype=np.float32)
        table = cycle.reshape(-1, 4).copy()
        table[0] = 0
    else:
        # indices number the colors in use, or are 1 for the selection if that's
        # all there is to show
        by_index = colormap._values_mapping_to_minimum_values_set()[1]
        table = np.zeros((max(by_index, default=0) + 1, 4), dtype=np.float32)
        for index, color in by_index.items():
            table[index] = color
        return table
    if colormap.use_selection:
        selected = int(colormap._selection_as_minimum_dtype(dtype))
        only = np.zeros_like(table)
        if selected < len(table):
            only[selected] = table[selected]
        table = only
    return table
