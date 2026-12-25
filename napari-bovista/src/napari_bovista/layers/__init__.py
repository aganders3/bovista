"""Layer adapters: napari layer models -> bovista visuals."""

from __future__ import annotations

from typing import Any

from napari.layers import Image, Labels, Layer

from napari_bovista.layers.base import BovistaBaseLayer, UnsupportedLayer
from napari_bovista.layers.image import BovistaImageLayer
from napari_bovista.layers.labels import BovistaLabelsLayer

__all__ = ['BovistaBaseLayer', 'create_bovista_layer']

_ADAPTERS: dict[type[Layer], type[BovistaBaseLayer]] = {
    Image: BovistaImageLayer,
    Labels: BovistaLabelsLayer,
}


def create_bovista_layer(layer: Layer, font_info: Any = None) -> BovistaBaseLayer:
    """The adapter for ``layer``. Same contract as napari's ``create_vispy_layer``.

    Layers bovista can't draw yet get an adapter that draws nothing, so the
    rest of the viewer keeps working.
    """
    if not getattr(layer, 'rgb', False):
        for cls in type(layer).__mro__:
            if cls in _ADAPTERS:
                return _ADAPTERS[cls](layer)
    return UnsupportedLayer(layer)
