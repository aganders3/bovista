"""How see-through layers that are behind each other in 3D are drawn."""

from __future__ import annotations

import weakref
from typing import TYPE_CHECKING, Any

from napari.utils.events import EventEmitter

if TYPE_CHECKING:
    from napari.components import ViewerModel

PEELED_LAYERS = (2, 4, 8, 16)  # to choose from in menus


class TransparencySetting:
    """A viewer's, for all of its canvases."""

    def __init__(self) -> None:
        import bovista

        self.value: Any = bovista.Transparency.InOrder()
        self.changed = EventEmitter(self, 'transparency')

    def describe(self) -> dict[str, Any]:
        """As the arguments of :func:`set_transparency`."""
        import bovista

        match self.value:
            case bovista.Transparency.Weighted():
                return {'mode': 'weighted'}
            case bovista.Transparency.Peeled(layers=layers):
                return {'mode': 'peeled', 'layers': layers}
        return {'mode': 'in_order'}


# by the viewer's id, as napari's models are compared by value
_settings: dict[int, TransparencySetting] = {}


def unwrapped(viewer: Any) -> Any:
    """The viewer itself: plugins can get a proxy."""
    while (wrapped := getattr(viewer, '__wrapped__', None)) is not None:
        viewer = wrapped
    return viewer


def choices(layers_in_use: int | None = None) -> list[tuple[str, dict[str, Any]]]:
    """Labels for menus, and what they're for, as the arguments of :func:`set_transparency`."""
    return [
        ('In layer order', {'mode': 'in_order'}),
        ('Weighted average (approximate)', {'mode': 'weighted'}),
        *(
            (f'Sorted, nearest {layers} surfaces', {'mode': 'peeled', 'layers': layers})
            for layers in sorted({*PEELED_LAYERS, layers_in_use or PEELED_LAYERS[0]})
        ),
    ]


def transparency_of(viewer: ViewerModel) -> TransparencySetting:
    viewer = unwrapped(viewer)
    key = id(viewer)
    if key not in _settings:
        _settings[key] = TransparencySetting()
        weakref.finalize(viewer, _settings.pop, key, None)
    return _settings[key]


def set_transparency(viewer: ViewerModel, mode: str, layers: int | None = None) -> None:
    """Choose how see-through layers that are behind each other in 3D are drawn.

    That's surfaces, points, labels and so on with ``translucent`` blending. ``mode`` is one of:

    - ``'in_order'``: in the order of the layer list, as in vispy. What's drawn after
      something in front of it is hidden, however see-through that is.
    - ``'weighted'``: as their average color, in which what's near counts for more
      (weighted, blended order-independent transparency). Fast, but approximate.
    - ``'peeled'``: the nearest ``layers`` surfaces at each pixel, by default 4, from back to
      front (depth peeling). Exact, but it draws everything that often. Those behind them are
      left out.

    It applies to napari's window if bovista draws that, and to the web page::

        napari_bovista.set_transparency(viewer, 'peeled', layers=8)
    """
    import bovista

    if layers is not None and mode != 'peeled':
        raise ValueError(f"only 'peeled' has layers, not {mode!r}")
    limit = bovista.Transparency.MAX_LAYERS
    if layers is not None and not 1 <= layers <= limit:
        raise ValueError(f'layers must be from 1 to {limit}, not {layers}')
    match mode:
        case 'in_order':
            value = bovista.Transparency.InOrder()
        case 'weighted':
            value = bovista.Transparency.Weighted()
        case 'peeled':
            value = bovista.Transparency.Peeled() if layers is None else bovista.Transparency.Peeled(layers=int(layers))
        case _:
            raise ValueError(f"mode must be 'in_order', 'weighted' or 'peeled', not {mode!r}")
    setting = transparency_of(viewer)
    if value != setting.value:
        setting.value = value
        setting.changed()
