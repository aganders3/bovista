"""Image layer adapter."""

from __future__ import annotations

from typing import Any

import numpy as np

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


class BovistaImageLayer(BovistaScalarFieldLayer):
    def __init__(self, layer: Any) -> None:
        super().__init__(layer)
        events = layer.events
        for emitter in (
            events.contrast_limits, events.gamma, events.iso_threshold, events.attenuation,
        ):
            emitter.connect(self._on_appearance_change)

    def _visual_class(self) -> str:
        if self.layer._slice_input.ndisplay == 2 or str(self.layer.depiction) == 'plane':
            return 'Image'
        return _VOLUME_CLASSES[str(self.layer.rendering)]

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

        ramp = np.linspace(0, 1, 256)
        colors = np.array(layer.colormap.map(ramp ** float(layer.gamma)), dtype=np.float64)
        if class_name == 'DirectVolume':
            colors[:, 3] *= ramp  # brighter is denser
            visual.set_density_scale(1.0)
        visual.set_colormap(np.round(colors * 255).clip(0, 255).astype(np.uint8).reshape(256, 1, 4))

        if class_name == 'Image':
            if layer._slice_input.ndisplay == 3:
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
