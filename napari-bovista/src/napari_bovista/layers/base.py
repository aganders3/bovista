"""Base adapter: napari layer model -> bovista visual.

Adapters don't touch the GPU when the model changes. They note what is out of
date and ask for a redraw; the canvas then calls :meth:`BovistaBaseLayer.draw`
once per frame. So a burst of model events costs one update, and layers can be
created before the canvas has a device.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pint
from napari.utils.events import disconnect_events
from napari.utils.notifications import show_warning

if TYPE_CHECKING:
    from napari.layers import Layer

    from napari_bovista.canvas import BovistaCanvas


MAX_CLIPPING_PLANES = 8  # bovista's limit


class BovistaBaseLayer:
    """What every adapter does: follow the layer's transform and blending."""

    follows_canvas_level = True
    """Whether napari should pick a multiscale level and crop for the canvas."""

    def __init__(self, layer: Layer) -> None:
        self.layer = layer
        self.events = None  # napari 0.10 looks for this
        self.first_visible = False
        """Whether nothing but the canvas is behind this layer."""
        self._canvas: BovistaCanvas | None = None
        self._world_units: Any = layer.units
        self._units_scale: tuple[float, ...] = (1,) * layer.ndim
        self._warned_about_clipping = False

        events = layer.events
        for emitter in (
            events.refresh, events.visible, events.opacity, events.blending,
            events.scale, events.translate, events.rotate, events.shear, events.affine,
        ):
            emitter.connect(self.update)
        events.units.connect(self._update_units_scale)
        events.set_data.connect(self._on_data_change)
        layer.experimental_clipping_planes.events.connect(self.update)

    # -- called by the canvas ------------------------------------------------
    def attach(self, canvas: BovistaCanvas) -> None:
        """Called once, when the canvas takes ownership of this adapter."""
        self._canvas = canvas

    def draw(self, gpu: Any) -> list[Any]:
        """Bring the visuals up to date and return those to draw, bottom first.

        ``gpu`` is the canvas's ``bovista.Viewer``.
        """
        return []

    def serve(self, has_time: bool = True) -> bool:
        """Supply data the visuals asked for in the last ``gpu.prepare()``.

        Returns True if preparing again would show more. Without ``has_time``, what can
        wait should be left for another frame.
        """
        return False

    @property
    def is_waiting_for_slice(self) -> bool:
        """Whether another slice was chosen, and not all of it that's in view is there."""
        return False

    @property
    def is_loading(self) -> bool:
        """Whether anything is missing, including of the slice that's probably next."""
        return False

    def close(self) -> None:
        disconnect_events(self.layer.events, self)
        disconnect_events(self.layer.experimental_clipping_planes.events, self)
        self._canvas = None

    # -- model ---------------------------------------------------------------
    def update(self, event: Any = None) -> None:
        if self._canvas is not None:
            self._canvas.update()

    def _on_data_change(self, event: Any = None) -> None:
        self.update()

    def set_world_units(self, units: tuple[pint.Unit, ...] | None) -> None:
        """Units shared by all layers, or None if they are inconsistent."""
        self._world_units = None if units is None else units[-self.layer.ndim :]
        self._update_units_scale()

    def _update_units_scale(self, event: Any = None) -> None:
        if self._world_units is None:
            self._units_scale = (1,) * self.layer.ndim
        else:
            registry = pint.get_application_registry()
            self._units_scale = tuple(
                registry.get_base_units(own)[0] / registry.get_base_units(world)[0]
                for world, own in zip(self._world_units, self.layer.units, strict=False)
            )
        self.update()

    def _model_matrix(self) -> list[list[float]]:
        """Full-resolution data coordinates (xyz) -> world (xyz), row-major 4x4."""
        displayed = self.layer._slice_input.displayed
        # The first transform (tile2data) places the crop napari loaded.
        # Chunks are positioned in full-resolution data coordinates instead.
        transform = self.layer._transforms[1:].simplified.set_slice(displayed)
        units = np.array([self._units_scale[d] for d in displayed])[::-1]
        n = len(displayed)
        matrix = np.eye(4)
        matrix[:n, :n] = transform.linear_matrix[::-1, ::-1] * units[:, None]
        matrix[:n, 3] = transform.translate[::-1] * units
        return matrix.tolist()

    def _clipping_planes(self) -> list[Any]:
        """Position and normal of each enabled plane, in data coordinates (xyz)."""
        planes = self.layer.experimental_clipping_planes.as_array()[..., ::-1]
        if len(planes) > MAX_CLIPPING_PLANES and not self._warned_about_clipping:
            self._warned_about_clipping = True
            show_warning(
                f"The bovista backend only uses the first {MAX_CLIPPING_PLANES} clipping planes of '{self.layer.name}'."
            )
        return planes[:MAX_CLIPPING_PLANES].tolist()

    def _blend_mode_and_opacity(self) -> tuple[Any, float]:
        """bovista's equivalent of napari's blending presets (premultiplied)."""
        from bovista import BlendMode

        blending = str(self.layer.blending)
        opacity = float(self.layer.opacity)
        if self.first_visible and blending in {'additive', 'minimum'}:
            # don't combine with the canvas color
            return BlendMode.OpaqueNoDepth, 1.0 if blending == 'minimum' else opacity
        if not self.first_visible:
            # like the vispy backend, these ignore opacity
            unblended = {
                'opaque': BlendMode.Opaque,
                'minimum': BlendMode.Minimum,
                'multiplicative': BlendMode.Multiplicative,
            }
            if blending in unblended:
                return unblended[blending], 1.0
            if blending == 'additive':
                return BlendMode.AdditiveNoDepth, opacity
        # Layers are coplanar in 2D, where only their order matters.
        in_3d = self.layer._slice_input.ndisplay == 3
        if in_3d and blending != 'translucent_no_depth':
            return BlendMode.Normal, opacity
        return BlendMode.NormalNoDepth, opacity


class UnsupportedLayer(BovistaBaseLayer):
    """Stands in for a layer bovista has no visual for yet; draws nothing."""

    def attach(self, canvas: BovistaCanvas) -> None:
        super().attach(canvas)
        show_warning(
            f"The bovista backend can't draw {type(self.layer).__name__} layers yet; '{self.layer.name}' won't be visible."
        )
