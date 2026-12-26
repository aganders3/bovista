"""Colormaps for volumes that other layers are in."""

from __future__ import annotations

from typing import Any

import numpy as np

SEE_THROUGH_SUFFIX = ' (see-through)'


def see_through(colormap: Any) -> Any:
    """Make a colormap whose brightness says how opaque it is.

    Over a black background it looks the same. But a volume with ``mip`` rendering and
    ``translucent`` blending no longer hides what's inside it completely::

        layer.colormap = see_through('green')
        layer.blending = 'translucent'

    ``colormap`` is anything that a layer's ``colormap`` can be set to.
    """
    from napari.utils.colormaps import Colormap, ensure_colormap

    original = ensure_colormap(colormap)
    levels = np.linspace(0, 1, 256)
    colors = np.array(original.map(levels), dtype=float)
    brightness = colors[:, :3].max(axis=1)
    lit = brightness > 0
    if lit.any():
        # colors get multiplied by their alpha, so undo that here
        for channel in range(3):
            hue = colors[lit, channel] / brightness[lit]
            colors[:, channel] = np.interp(levels, levels[lit], hue)
    colors[:, 3] *= brightness
    return Colormap(colors, name=original.name.removesuffix(SEE_THROUGH_SUFFIX) + SEE_THROUGH_SUFFIX, controls=levels)
