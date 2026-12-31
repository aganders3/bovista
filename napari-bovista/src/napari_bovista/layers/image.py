"""Image layer adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

from napari_bovista.chunks import Kind
from napari_bovista.layers.scalar_field import BovistaScalarFieldLayer

# What bovista calls napari's ways to draw volumes.
RENDERINGS = {
    'mip': 'mip',
    'attenuated_mip': 'mip',
    'minip': 'minip',
    'average': 'average',
    'translucent': 'translucent',
    'additive': 'translucent',
    'iso': 'iso',
}


def to_uint8(colors: np.ndarray) -> np.ndarray:
    """Colors in 0-255, from any dtype's usual range (0-1 for floats)."""
    if colors.dtype == np.uint8:
        return colors
    colors = colors / color_scale(colors.dtype)
    return np.round(np.clip(colors.astype(np.float32), 0, 1) * 255).astype(np.uint8)


def color_scale(dtype: np.dtype) -> float:
    """What stands for full brightness (and opacity) in RGB(A) data."""
    return float(np.iinfo(dtype).max) if dtype.kind in 'iu' else 1.0


def colormap_table(colormap: Any, gamma: float) -> np.ndarray:
    """(256, 4) uint8 colors from the lower to the upper contrast limit."""
    return to_uint8(np.asarray(colormap.map(np.linspace(0, 1, 256) ** float(gamma))))


def tone_table(layer: Any) -> np.ndarray:
    """Like ``colormap_table`` for RGB(A) layers, which only have a gamma."""
    levels = np.round(np.linspace(0, 1, 256) ** float(layer.gamma) * 255).astype(np.uint8)
    return np.column_stack([levels, levels, levels, np.full(256, 255, np.uint8)])


class BovistaImageLayer(BovistaScalarFieldLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (
            events.contrast_limits, events.gamma, events.iso_threshold, events.attenuation,
            events.interpolation2d, events.interpolation3d,
        ):
            emitter.connect(self._on_appearance_change)

    def _visual_class(self) -> str:
        in_3d = self._is_volume() if self.layer.rgb else self.layer._slice_input.ndisplay == 3
        return 'Image' if not in_3d or str(self.layer.depiction) == 'plane' else 'Volume'

    def _is_volume(self) -> bool:
        return len(self.layer._slice_input.displayed) == 3

    def _push(self, visual: Any, source: Any, key: Any) -> None:
        if not self.layer.rgb:
            super()._push(visual, source, key)
            return
        level, _, z, y, x = key
        data = source.read(level, z, y, x)
        if source.geometry.atlas_format == 'rgba8unorm':
            visual.set_chunk_data_rgba8(*key, np.ascontiguousarray(to_uint8(data)))
        else:
            data = np.divide(data, color_scale(data.dtype), dtype=np.float32, casting='unsafe')
            visual.set_chunk_data_rgba_f32(*key, np.ascontiguousarray(data))

    def _voxel_kind(self) -> Kind:
        return 'colors' if self.layer.rgb else 'values'

    def _slice_values(self) -> np.ndarray:
        # not ``.view``, which napari may rescale to suit OpenGL
        return self.layer._slice.image.raw

    def _apply_colors(self, visual: Any) -> None:
        layer = self.layer
        is_volume = self._visual_class() == 'Volume'
        rendering = RENDERINGS[str(layer.rendering)] if is_volume else None
        low, high = (float(c) for c in layer.contrast_limits)
        if high <= low:
            high = low + np.finfo(np.float32).eps * max(1.0, abs(low))
        if layer.rgb:
            scale = color_scale(np.dtype(layer.dtype))
            visual.set_contrast(low / scale, high / scale)
        else:
            visual.set_contrast(low, high)
        # linear stands in for napari's other filters
        in_3d = layer._slice_input.ndisplay == 3
        visual.set_interpolation(str(layer.interpolation3d if in_3d else layer.interpolation2d) != 'nearest')

        colors = tone_table(layer) if layer.rgb else colormap_table(layer.colormap, layer.gamma)
        if rendering == 'translucent':
            levels = np.linspace(0, 1, 256)
            if not layer.rgb:
                colors[:, 3] = np.round(colors[:, 3] * levels)  # brighter is denser
            elif np.shape(layer.data[0] if layer.multiscale else layer.data)[-1] == 3:
                # the same, but bovista takes these as opacities, not densities
                colors[:, 3] = np.round(255 * (1 - np.exp(-levels)))
            # and with an alpha channel, that says how opaque each voxel is
        visual.set_colormap(colors.reshape(256, 1, 4))

        if is_volume:
            has_alpha = not layer.rgb and bool((colors[:, 3] < 255).any())
            visual.set_rendering(self._volume_rendering(rendering, low, high, has_alpha))
        else:
            if self._is_volume():
                position = np.asarray(layer.plane.position, float)[-3:][::-1]
                normal = np.asarray(layer.plane.normal, float)[-3:][::-1]
                visual.set_slice_plane(*position.tolist(), *normal.tolist())
            else:
                visual.set_slice_z(0.0)

    def _volume_rendering(self, name: str, low: float, high: float, has_alpha: bool) -> Any:
        """The bovista rendering ``name``, with the layer's settings.

        ``has_alpha`` is whether its colormap isn't opaque.
        """
        import bovista

        layer = self.layer
        if name == 'translucent':
            # where rays stop shows as rings in smooth data if it's any earlier
            return bovista.Translucent(density_scale=1.0, early_exit_alpha=0.995)
        if name == 'minip':
            return bovista.Minip(colormap_alpha=has_alpha)
        if name == 'average':
            return bovista.Average(colormap_alpha=has_alpha)
        if name == 'iso':
            colors = bovista.SurfaceColor
            return bovista.Iso(
                threshold=(float(layer.iso_threshold) - low) / (high - low),
                color=colors.ColormapAlpha() if has_alpha else colors.Colormap(),
            )
        if str(layer.rendering) != 'attenuated_mip':
            return bovista.Mip(colormap_alpha=has_alpha)
        # napari attenuates per voxel passed, bovista per fraction of
        # the ray; this makes them agree for an average ray
        attenuation = float(layer.attenuation) * float(np.mean(self._source.geometry.levels[0].shape))
        return bovista.Mip(attenuation=attenuation, colormap_alpha=has_alpha)
