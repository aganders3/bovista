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

    def peeled(self) -> Any:
        """The ``Transparency.Peeled`` in use, or else the default one."""
        import bovista

        return self.value if isinstance(self.value, bovista.Transparency.Peeled) else bovista.Transparency.Peeled()

    def describe(self) -> dict[str, Any]:
        """As the arguments of :func:`set_transparency`."""
        import bovista

        match self.value:
            case bovista.Transparency.Weighted():
                return {'mode': 'weighted'}
            case bovista.Transparency.Peeled(layers=layers, inner_surfaces=inner_surfaces):
                return {'mode': 'peeled', 'layers': layers, 'inner_surfaces': inner_surfaces}
        return {'mode': 'in_order'}


# by the viewer's id, as napari's models are compared by value
_settings: dict[int, TransparencySetting] = {}


def unwrapped(viewer: Any) -> Any:
    """The viewer itself: plugins can get a proxy."""
    while (wrapped := getattr(viewer, '__wrapped__', None)) is not None:
        viewer = wrapped
    return viewer


def choices(current: TransparencySetting) -> list[tuple[str, dict[str, Any], bool]]:
    """For menus: labels, what to do when they're chosen, as the arguments of
    :func:`set_transparency`, and whether they are."""
    peeled = current.peeled()
    inner_surfaces = peeled.inner_surfaces
    modes = {
        'In layer order': {'mode': 'in_order'},
        'Weighted average (approximate)': {'mode': 'weighted'},
        **{
            f'Sorted, nearest {layers} surfaces': {'mode': 'peeled', 'layers': layers, 'inner_surfaces': inner_surfaces}
            for layers in sorted({*PEELED_LAYERS, peeled.layers})
        },
    }
    return [
        *((label, setting, setting == current.describe()) for label, setting in modes.items()),
        (
            'Also sort surfaces inside labels',
            {'mode': 'peeled', 'layers': peeled.layers, 'inner_surfaces': not inner_surfaces}, inner_surfaces,
        ),
    ]


def transparency_of(viewer: ViewerModel) -> TransparencySetting:
    viewer = unwrapped(viewer)
    key = id(viewer)
    if key not in _settings:
        _settings[key] = TransparencySetting()
        weakref.finalize(viewer, _settings.pop, key, None)
    return _settings[key]


def set_transparency(
    viewer: ViewerModel, mode: str, layers: int | None = None, inner_surfaces: bool = False
) -> None:
    """Choose how see-through layers that are behind each other in 3D are drawn.

    That's surfaces, points, labels and so on with ``translucent`` blending. ``mode`` is one of:

    - ``'in_order'``: in the order of the layer list, as in vispy. What's drawn after
      something in front of it is hidden, however see-through that is.
    - ``'weighted'``: as their average color, in which what's near counts for more
      (weighted, blended order-independent transparency). Fast, but approximate.
    - ``'peeled'``: the nearest ``layers`` surfaces at each pixel, by default 4, from back to
      front (depth peeling). Exact, but it draws everything but volumes that often. Those
      behind them are left out. With ``inner_surfaces``, labels and isosurfaces also show
      their own surfaces behind the first, such as labels behind other labels. Each of those
      counts as one of the ``layers``.

    It applies to napari's window if bovista draws that, and to the web page::

        napari_bovista.set_transparency(viewer, 'peeled', layers=8)
    """
    import bovista

    if (layers is not None or inner_surfaces) and mode != 'peeled':
        raise ValueError(f"only 'peeled' has layers and inner_surfaces, not {mode!r}")
    limit = bovista.Transparency.MAX_LAYERS
    if layers is not None and not 1 <= layers <= limit:
        raise ValueError(f'layers must be from 1 to {limit}, not {layers}')
    match mode:
        case 'in_order':
            value = bovista.Transparency.InOrder()
        case 'weighted':
            value = bovista.Transparency.Weighted()
        case 'peeled':
            if layers is None:
                layers = bovista.Transparency.Peeled().layers
            value = bovista.Transparency.Peeled(layers=int(layers), inner_surfaces=bool(inner_surfaces))
        case _:
            raise ValueError(f"mode must be 'in_order', 'weighted' or 'peeled', not {mode!r}")
    setting = transparency_of(viewer)
    if value != setting.value:
        setting.value = value
        setting.changed()
