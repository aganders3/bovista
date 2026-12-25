"""Where layers go on the canvas: all in one place, or spread over a grid."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from napari.components import ViewerModel


@dataclass(frozen=True)
class Viewbox:
    """A part of the canvas that shows some of the layers. Sizes are logical pixels."""

    position: tuple[int, int]
    """Row and column in napari's grid."""
    layers: tuple[int, ...]
    """Indices of the layers in it, bottom first."""
    origin: tuple[float, float]
    """(x, y) of the top left corner."""
    size: tuple[float, float]
    """(width, height)."""
    in_grid: bool
    """False if this is the whole canvas."""

    def contains(self, pos: np.ndarray) -> bool:
        """Whether a canvas position (x, y) is inside."""
        offset = np.asarray(pos) - self.origin
        return bool(np.all((offset >= 0) & (offset < self.size)))

    def viewport(self, pixel_ratio: float) -> tuple[int, int, int, int] | None:
        """x, y, width and height in physical pixels, or None for the whole canvas.

        The size only depends on that of the viewbox, and the center is as
        close to the viewbox's as whole pixels allow.
        """
        if not self.in_grid:
            return None
        # a fraction of a pixel can be missing just from rounding
        width, height = (max(int(s * pixel_ratio + 1e-3), 1) for s in self.size)
        x, y = (
            max(round((o + s / 2) * pixel_ratio - pixels / 2), 0)
            for o, s, pixels in zip(self.origin, self.size, (width, height), strict=True)
        )
        return x, y, width, height


def viewboxes(viewer: ViewerModel) -> list[Viewbox]:
    """All viewboxes in use, or the first one if there are no layers.

    There is always at least one. Without grid mode it's the whole canvas.
    """
    canvas, layers = viewer.canvas, viewer.layers
    size = np.array(canvas.viewbox_size(layers), dtype=float)
    # the same spacing that canvas_to_world uses
    in_grid = canvas.grid.enabled
    spacing = canvas.grid._compute_canvas_spacing(canvas.size, layers) if in_grid else 0
    boxes = []
    for position, indices in canvas.grid.iter_viewboxes(layers):
        y, x = ((size + spacing) * position).tolist()
        height, width = size.tolist()
        boxes.append(Viewbox(position, indices, (x, y), (width, height), in_grid))
    return [box for box in boxes if box.layers] or boxes[:1]


__all__ = ['Viewbox', 'viewboxes']
