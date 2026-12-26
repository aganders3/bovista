"""What the page's buttons and menus do."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from napari.layers import _layer_actions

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
_FOLDERS_THAT_ARE_FILES = ('.zarr', '.n5')


class NeedsConfirmation(Exception):
    """The page should ask first."""


def overlay(viewer: ViewerModel, name: str) -> Any:
    owner, attribute, _ = VIEWER_OVERLAYS[name]
    return getattr(getattr(viewer, owner).overlays, attribute, None)


def list_folder(path: str | None) -> dict[str, Any]:
    """The files that can be opened from a folder of this computer."""
    folder = Path(path).expanduser() if path else Path.cwd()
    file = None
    if folder.is_file() or folder.name.endswith(_FOLDERS_THAT_ARE_FILES):
        file, folder = str(folder), folder.parent
    folder = folder.resolve(strict=True)
    entries = []
    for entry in folder.iterdir():
        if entry.name.startswith('.'):
            continue
        try:
            is_folder = entry.is_dir()
            size = None if is_folder else entry.stat().st_size
        except OSError:  # such as a broken link
            continue
        entries.append({
            'name': entry.name, 'path': str(entry), 'size': size, 'isFolder': is_folder,
            'canOpen': not is_folder or entry.name.endswith(_FOLDERS_THAT_ARE_FILES),
        })
    entries.sort(key=lambda e: (e['canOpen'] and not e['isFolder'], e['name'].lower()))
    return {
        'path': str(folder), 'parent': None if folder.parent == folder else str(folder.parent), 'entries': entries,
        'file': file,  # if that's what the path is
    }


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

    def do_transpose_axes(self) -> None:
        self.viewer.dims.transpose()
        self.viewer.reset_view()

    def do_camera(self, **values: Any) -> None:
        camera = self.viewer.scene.camera
        if 'angles' in values:
            camera.angles = tuple(float(a) for a in values['angles'])
        if 'perspective' in values:
            camera.perspective = min(max(float(values['perspective']), 0), 90)
        if 'zoom' in values and float(values['zoom']) > 0:
            camera.zoom = float(values['zoom'])

    def do_look_along(self, axis: int) -> None:
        """Turn the camera to one of the displayed axes, in 3D."""
        direction = [0.0, 0.0, 0.0]
        direction[axis] = 1.0
        self.viewer.scene.camera.set_view_direction(direction, (0, -1, 0) if axis == 0 else (-1, 0, 0))

    def do_grid(self, **values: Any) -> None:
        grid = self.viewer.canvas.grid
        for name in ('enabled', 'stride', 'spacing', 'shape'):
            if name in values:
                setattr(grid, name, values[name])
        self.viewer.reset_view()

    def do_overlay(self, name: str, visible: bool) -> None:
        overlay(self.viewer, name).visible = visible

    def do_step(self, axis: int, value: int) -> None:
        self.viewer.dims.set_current_step(axis, value)

    def do_thickness(self, axis: int, value: float) -> None:
        """How much around the current step a slice has, in world units."""
        dims = self.viewer.dims
        thickness = list(dims.thickness)
        thickness[axis] = max(float(value), 0)
        dims.thickness = thickness

    # -- layers ----------------------------------------------------------------------
    def do_select(self, layers: list[str], active: str | None = None) -> None:
        selection = self.viewer.layers.selection
        chosen = {self.layer(i) for i in layers}
        selection.intersection_update(chosen)
        selection.update(chosen)
        if active is not None and len(chosen) == 1:
            selection.active = self.layer(active)

    def do_visible(self, layer: str, value: bool) -> None:
        self.layer(layer).visible = value

    def do_show_only(self, layer: str) -> None:
        for other in self.viewer.layers:
            other.visible = str(id(other)) == layer

    def do_show_all(self) -> None:
        for layer in self.viewer.layers:
            layer.visible = True

    def do_rename(self, layer: str, name: str) -> None:
        if name.strip():
            self.layer(layer).name = name.strip()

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

    def do_duplicate(self) -> None:
        _layer_actions._duplicate_layer(self.viewer.layers)

    def do_split(self) -> None:
        active = self.viewer.layers.selection.active
        (_layer_actions._split_rgb if active.rgb else _layer_actions._split_stack)(self.viewer.layers)

    def do_convert(self, to: str) -> None:
        convert = {'labels': _layer_actions._convert_to_labels, 'image': _layer_actions._convert_to_image}
        convert[to](self.viewer.layers)

    def do_project(self, mode: str) -> None:
        if mode not in {'max', 'min', 'mean', 'sum', 'std'}:
            raise ValueError(f"Can't project by {mode!r}")
        axis = self.viewer.dims.last_used
        _layer_actions._project(self.viewer.layers, axis, mode)

    def do_fit(self, layer: str) -> None:
        self.viewer.fit_to_view(layers=[self.layer(layer)])

    def do_new_layer(self, kind: str) -> None:
        viewer = self.viewer
        if kind == 'labels':
            viewer._new_labels()
            return
        add = {'points': viewer.add_points, 'shapes': viewer.add_shapes}[kind]
        layer = add(ndim=max(viewer.dims.ndim, 2), scale=viewer.layers.extent.step)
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

    def do_shuffle_colors(self, layer: str) -> None:
        self.layer(layer).new_colormap()

    def do_undo(self, layer: str) -> None:
        self.layer(layer).undo()

    def do_redo(self, layer: str) -> None:
        self.layer(layer).redo()

    def do_delete_selected_data(self, layer: str) -> None:
        self.layer(layer).remove_selected()

    # -- files -------------------------------------------------------------------------
    def do_open(self, paths: list[str]) -> None:
        from napari.errors import MultipleReaderError

        paths = [str(Path(p).expanduser()) for p in paths]
        is_first = not self.viewer.layers
        try:
            self.viewer.open(paths, plugin=None)
        except MultipleReaderError:  # it can't ask which
            self.viewer.open(paths, plugin='napari')
        if is_first:
            self.viewer.reset_view()

    def do_save(self, path: str, only_selected: bool = True, overwrite: bool = False) -> None:
        from napari.utils.notifications import show_info

        target = Path(path).expanduser()
        if not target.parent.is_dir():
            raise ValueError(f"There is no folder {target.parent}")
        if target.exists() and not overwrite:
            raise NeedsConfirmation(f'{target} exists already.')
        saved = self.viewer.layers.save(str(target), selected=only_selected)
        if not saved:
            raise ValueError(f"No plugin can save this as '{target.name}'. For images and labels, try .tif.")
        show_info(f'Saved {", ".join(map(str, saved))}')
