"""What the page's buttons and menus do."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from napari_bovista.transparency import set_transparency
from napari_bovista.web import controls

if TYPE_CHECKING:
    from napari.components import ViewerModel

# ``viewer.<...>.overlays`` that can be shown, by the name they have in the page
VIEWER_OVERLAYS = {
    'scale_bar': ('canvas', 'scale_bar', 'Scale bar'),
    'orientation': ('canvas', 'axes', 'Orientation'),
    'axes': ('scene', 'axes', 'Axes at the origin'),
    'coordinate_grid': ('scene', 'coordinate_grid', 'Coordinate grid'),
    'crosshair': ('scene', 'crosshair', 'Crosshair'),
}


def overlay(viewer: ViewerModel, name: str) -> Any:
    owner, attribute, _ = VIEWER_OVERLAYS[name]
    return getattr(getattr(viewer, owner).overlays, attribute, None)


class Commands:
    """Each method that starts with ``do_`` is a command, named by the rest."""

    def __init__(self, viewer: ViewerModel) -> None:
        self.viewer = viewer

    def run(self, name: str, arguments: dict[str, Any]) -> None:
        command = getattr(self, f'do_{name}', None)
        if command is None:
            raise ValueError(f'There is no command {name!r}')
        command(**arguments)

    def layer(self, layer_id: str) -> Any:
        for layer in self.viewer.layers:
            if str(id(layer)) == layer_id:
                return layer
        raise ValueError('That layer is gone')

    # -- view ------------------------------------------------------------------------
    def do_home(self) -> None:
        self.viewer.reset_view()

    def do_ndisplay(self, value: int) -> None:
        if value not in (2, 3):
            raise ValueError('The view is either 2D or 3D')
        self.viewer.dims.ndisplay = value
        self.viewer.reset_view()

    def do_roll_axes(self) -> None:
        self.viewer.dims.roll()
        self.viewer.reset_view()

    def do_grid(self, enabled: bool) -> None:
        self.viewer.canvas.grid.enabled = enabled
        self.viewer.reset_view()

    def do_overlay(self, name: str, visible: bool) -> None:
        overlay(self.viewer, name).visible = visible

    def do_transparency(self, mode: str, layers: int | None = None, inner_surfaces: bool = False) -> None:
        set_transparency(self.viewer, mode, layers, inner_surfaces)

    def do_step(self, axis: int, value: int) -> None:
        self.viewer.dims.set_current_step(axis, value)

    # -- layers ----------------------------------------------------------------------
    def do_select(self, layer: str) -> None:
        self.viewer.layers.selection.active = self.layer(layer)

    def do_visible(self, layer: str, value: bool) -> None:
        self.layer(layer).visible = value

    def do_mode(self, layer: str, value: str) -> None:
        self.layer(layer).mode = value

    def do_move(self, layer: str, index: int) -> None:
        """Put a layer where it has ``index`` layers below it."""
        layers = self.viewer.layers
        source = layers.index(self.layer(layer))
        index = min(max(index, 0), len(layers) - 1)
        if index != source:
            layers.move(source, index + 1 if index > source else index)

    def do_remove(self) -> None:
        self.viewer.layers.remove_selected()

    def do_new_layer(self, kind: str) -> None:
        viewer = self.viewer
        if kind == 'labels':
            viewer._new_labels()
            return
        add = {'points': viewer.add_points, 'shapes': viewer.add_shapes}[kind]
        # like napari's own buttons
        if viewer.layers.selection:
            extent = viewer.layers.get_extent(viewer.layers.selection)
            scale, units = extent.step, extent.units
        else:
            scale, units = (1,) * max(viewer.dims.ndim, 2), viewer.layers.extent.units
        layer = add(ndim=len(scale), scale=scale, units=units)
        layer.mode = {'points': 'add', 'shapes': 'add_rectangle'}[kind]

    # -- one layer ---------------------------------------------------------------------
    def do_contrast(self, layer: str, to: str) -> None:
        target = self.layer(layer)
        if to == 'data':  # napari's own would use the whole range for 8 bits
            limits = controls.data_range(target)
            if limits is not None:
                target.contrast_limits = limits
        elif to == 'full':
            target.reset_contrast_limits_range()
            target.contrast_limits = target.contrast_limits_range
        elif to in {'auto', 'fixed'}:
            target.auto_contrast = to == 'auto'
            if to == 'auto':
                target.reset_contrast_limits(mode='slice')

    def do_new_label(self, layer: str) -> None:
        target = self.layer(layer)
        data = target.data[0] if target.multiscale else target.data
        target.selected_label = int(np.max(data)) + 1

    def do_undo(self, layer: str) -> None:
        self.layer(layer).undo()

    def do_redo(self, layer: str) -> None:
        self.layer(layer).redo()

    def do_delete_selected_data(self, layer: str) -> None:
        self.layer(layer).remove_selected()
