"""Image layer adapter."""

from __future__ import annotations

from typing import Any

import numpy as np
from napari.utils.notifications import show_warning

from napari_bovista.layers.scalar_field import BovistaScalarFieldLayer

_VOLUME_CLASSES = {
    'mip': 'MipVolume',
    'attenuated_mip': 'MipVolume',
    'minip': 'MinipVolume',
    'average': 'AverageVolume',
    'iso': 'IsosurfaceVolume',
    'translucent': 'DirectVolume',
    'additive': 'DirectVolume',
}


def to_uint8(colors: np.ndarray) -> np.ndarray:
    """Colors in 0-255, from any dtype's usual range (0-1 for floats)."""
    if colors.dtype == np.uint8:
        return colors
    if colors.dtype.kind in 'iu':
        colors = colors / np.iinfo(colors.dtype).max
    return np.round(np.clip(colors.astype(np.float32), 0, 1) * 255).astype(np.uint8)


def colormap_table(layer: Any) -> np.ndarray:
    """(256, 4) uint8 colors across the layer's contrast limits."""
    colors = layer.colormap.map(np.linspace(0, 1, 256) ** float(layer.gamma))
    return np.round(np.asarray(colors) * 255).clip(0, 255).astype(np.uint8)


class BovistaImageLayer(BovistaScalarFieldLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        self._warned_about_rgb_volume = False
        events = layer.events
        for emitter in (
            events.contrast_limits, events.gamma, events.iso_threshold, events.attenuation,
            events.interpolation2d, events.interpolation3d,
        ):
            emitter.connect(self._on_appearance_change)

    def _visual_class(self) -> str | None:
        if self.layer.rgb:
            if self._is_volume() and str(self.layer.depiction) != 'plane':
                self._warn_about_rgb_volume()
                return None
            return 'Image'
        if self.layer._slice_input.ndisplay == 2 or str(self.layer.depiction) == 'plane':
            return 'Image'
        return _VOLUME_CLASSES[str(self.layer.rendering)]

    def _is_volume(self) -> bool:
        return len(self.layer._slice_input.displayed) == 3

    def _warn_about_rgb_volume(self) -> None:
        if not self._warned_about_rgb_volume:
            self._warned_about_rgb_volume = True
            show_warning(
                f"The bovista backend can't render RGB volumes; '{self.layer.name}' "
                "is only visible in 2D or with 'plane' depiction."
            )

    def _create_visual(self, gpu: Any, class_name: str, geometry: Any) -> None:
        super()._create_visual(gpu, class_name, geometry)
        if self.layer.rgb:
            self._visual.set_rgba(True)

    def _push(self, visual: Any, source: Any, key: Any) -> None:
        if self.layer.rgb:
            level, _, z, y, x = key
            data = source.read(level, z, y, x)
            visual.set_chunk_data_rgba8(*key, np.ascontiguousarray(to_uint8(data)))
        else:
            super()._push(visual, source, key)

    def _slice_values(self) -> np.ndarray:
        # not ``.view``, which napari may rescale to suit OpenGL
        return self.layer._slice.image.raw

    def _apply_colors(self, visual: Any) -> None:
        layer = self.layer
        rendering = str(layer.rendering)
        class_name = self._visual_class()
        low, high = (float(c) for c in layer.contrast_limits)
        if high <= low:
            high = low + np.finfo(np.float32).eps * max(1.0, abs(low))
        visual.set_contrast(low, high)
        # linear stands in for napari's other filters
        in_3d = layer._slice_input.ndisplay == 3
        visual.set_interpolation(str(layer.interpolation3d if in_3d else layer.interpolation2d) != 'nearest')

        colors = colormap_table(layer)
        if class_name == 'DirectVolume':
            colors[:, 3] = np.round(colors[:, 3] * np.linspace(0, 1, 256))  # brighter is denser
            visual.set_density_scale(1.0)
            # where rays stop shows as rings in smooth data if it's any earlier
            visual.set_early_exit_alpha(0.995)
        visual.set_colormap(colors.reshape(256, 1, 4))

        if class_name == 'Image':
            if self._is_volume():
                position = np.asarray(layer.plane.position, float)[-3:][::-1]
                normal = np.asarray(layer.plane.normal, float)[-3:][::-1]
                visual.set_slice_plane(*position.tolist(), *normal.tolist())
            else:
                visual.set_slice_z(0.0)
        elif class_name == 'IsosurfaceVolume':
            visual.set_use_colormap(True)
            visual.set_iso_threshold((float(layer.iso_threshold) - low) / (high - low))
        elif class_name == 'MipVolume':
            attenuation = 0.0
            if rendering == 'attenuated_mip':
                # napari attenuates per voxel passed, bovista per fraction of
                # the ray; this makes them agree for an average ray
                attenuation = float(layer.attenuation) * float(
                    np.mean(self._source.geometry.levels[0].shape)
                )
            visual.set_attenuation(attenuation)
