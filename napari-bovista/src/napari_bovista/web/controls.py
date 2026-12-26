"""What the page shows for a layer, and how changes get back to it.

:func:`describe` lists a layer's controls as plain data, with their ranges and options.
The page draws any list of these, so a new setting only has to be added here. Those that
aren't simply an attribute of the layer come with a function that sets them. The kinds
are ``range`` (a slider), ``number``, ``select``, ``switch``, ``color``, ``colormap``,
``contrast`` and ``label``.
"""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any

import numpy as np

from napari_bovista.colormaps import SEE_THROUGH_SUFFIX, see_through

_FILTERS = ['nearest', 'linear']  # bovista draws napari's others as linear
_BLENDINGS = ['translucent', 'translucent_no_depth', 'additive', 'minimum', 'opaque', 'multiplicative']
_RENDERINGS = ['mip', 'attenuated_mip', 'minip', 'average', 'translucent', 'additive', 'iso']
_NAMES = {
    'mip': 'Maximum', 'attenuated_mip': 'Attenuated maximum', 'minip': 'Minimum', 'iso': 'Isosurface',
    'translucent_no_depth': 'Translucent, no depth', 'iso_categorical': 'Isosurface',
    'rescale_linear': 'Shrink linearly', 'rescale_spherical': 'Shrink like spheres', 'none': 'None',
}
_OVERLAYS = {'bounding_box': 'Bounding box', 'name_overlay': 'Name', 'colorbar': 'Color bar'}


def title(value: Any) -> str:
    """How to call one of napari's constants."""
    value = str(value)
    return _NAMES.get(value, value.replace('_', ' ').capitalize())


def to_hex(color: Any) -> str:
    from napari.utils.colormaps.standardize_color import transform_color

    rgb = np.round(np.asarray(transform_color(color))[0, :3] * 255).astype(int)
    return '#' + ''.join(f'{c:02x}' for c in rgb)


def gradient(colormap: Any, stops: int = 12) -> list[str]:
    """Colors from low to high, over black."""
    colors = np.asarray(colormap.map(np.linspace(0, 1, stops)))
    rgb = np.round(255 * (colors[:, :3] * colors[:, 3:]).clip(0, 1)).astype(int)
    return ['#' + ''.join(f'{c:02x}' for c in color) for color in rgb]


def describe_colormap(colormap: Any) -> dict[str, Any]:
    name = colormap.name.removesuffix(SEE_THROUGH_SUFFIX)
    label = (getattr(colormap, '_display_name', None) or name).removesuffix(SEE_THROUGH_SUFFIX)
    return {
        'name': name, 'label': label, 'colors': gradient(colormap),
        'categorical': str(getattr(colormap, 'interpolation', '')) == 'zero',
    }


class _Panel:
    """Collects controls."""

    def __init__(self, layer: Any) -> None:
        self.layer = layer
        self.controls: list[dict[str, Any]] = []
        self.setters: dict[str, Callable[[Any], None]] = {}
        self.section = 'Appearance'

    def add(
        self, kind: str, name: str, label: str, value: Any = None, *,
        setter: Callable[[Any], None] | None = None, **options: Any,
    ) -> None:
        value = getattr(self.layer, name) if value is None else value
        self.setters[name] = setter or functools.partial(setattr, self.layer, name)
        self.controls.append(
            {'kind': kind, 'name': name, 'label': label, 'section': self.section, 'value': value, **options}
        )

    def range(self, name: str, label: str, low: float, high: float, step: float = 1, **options: Any) -> None:
        value = float(getattr(self.layer, name))
        # napari doesn't limit these to what its sliders offer either
        self.add('range', name, label, value, min=min(float(low), value), max=max(float(high), value), step=step, **options)

    def number(self, name: str, label: str, low: float, high: float | None = None, step: float = 1) -> None:
        self.add('number', name, label, float(getattr(self.layer, name)), min=low, max=high, step=step)

    def select(self, name: str, label: str, options: Any, value: Any = None, **more: Any) -> None:
        value = str(getattr(self.layer, name) if value is None else value)
        options = [str(o) for o in options]
        if value not in options:
            options.append(value)
        self.add('select', name, label, value, options=[[o, title(o)] for o in options], **more)

    def switch(self, name: str, label: str, value: bool | None = None, **options: Any) -> None:
        self.add('switch', name, label, bool(getattr(self.layer, name) if value is None else value), **options)

    def visibility(self, name: str, label: str, model: Any) -> None:
        """A switch for a part of the layer."""
        self.switch(name, label, model.visible, setter=lambda value: setattr(model, 'visible', bool(value)))

    def color(self, name: str, label: str, value: Any = None) -> None:
        old = getattr(self.layer, name)
        self.add(
            'color', name, label, to_hex(old if value is None else value),
            setter=lambda color: setattr(self.layer, name, _with_alpha_of(old, color)),
        )


def _describe_intensity(panel: _Panel) -> None:
    """What images and surfaces have in common."""
    layer = panel.layer
    if not getattr(layer, 'rgb', False):
        panel.add('colormap', 'colormap', 'Colormap', describe_colormap(layer.colormap), setter=lambda name: _set_colormap(layer, name))
    low, high = (float(v) for v in layer.contrast_limits_range)
    limits = [float(v) for v in layer.contrast_limits]
    is_integer = np.dtype(getattr(layer, 'dtype', None) or float).kind in 'iub'
    panel.add(
        'contrast', 'contrast_limits', 'Contrast', limits, min=min(low, limits[0]), max=max(high, limits[1]),
        step=1 if is_integer else (high - low) / 1000 or 1e-3, auto=bool(layer.auto_contrast) if _base_type(layer) == 'Image' else None,
        setter=lambda limits: _set_contrast_limits(layer, *map(float, limits)),
    )
    panel.range('gamma', 'Gamma', 0.2, 2, 0.01)


def _describe_image(panel: _Panel, in_3d: bool) -> None:
    layer = panel.layer
    _describe_intensity(panel)
    if not in_3d:
        panel.select('interpolation2d', 'Interpolation', _FILTERS)
        return
    panel.section = 'Volume'
    panel.select('depiction', 'Show', ['volume', 'plane'])
    if str(layer.depiction) == 'volume':
        rendering = str(layer.rendering)
        panel.select('rendering', 'Rendering', _RENDERINGS)
        if rendering == 'iso':
            low, high = (float(v) for v in layer.contrast_limits)
            panel.range('iso_threshold', 'Threshold', low, high, (high - low) / 500 or 1e-3)
        elif rendering == 'attenuated_mip':
            panel.range('attenuation', 'Attenuation', 0, 0.5, 0.001)
        if rendering in {'mip', 'attenuated_mip'} and not layer.rgb:
            panel.switch(
                'see_through', 'See-through', layer.colormap.name.endswith(SEE_THROUGH_SUFFIX),
                hint='Dark parts let other layers show, instead of hiding them. Uses translucent blending.',
                setter=lambda value: _set_see_through(layer, value),
            )
    panel.select('interpolation3d', 'Interpolation', _FILTERS)


def _describe_labels(panel: _Panel, in_3d: bool) -> None:
    layer = panel.layer
    dtype = np.dtype(layer.dtype)
    if in_3d:
        panel.select('rendering', 'Rendering', ['iso_categorical', 'translucent'])
    else:
        panel.range('contour', 'Outline', 0, 10, hint='Thickness in pixels; 0 fills labels.')
    panel.switch('show_selected_label', 'Only the selected label')
    panel.section = 'Drawing'
    color = layer.get_color(layer.selected_label)
    panel.add(
        'label', 'selected_label', 'Label', int(layer.selected_label), min=0,
        max=int(np.iinfo(dtype).max) if dtype.kind in 'iu' else 1, color=None if color is None else to_hex(color),
    )
    panel.range('brush_size', 'Brush size', 1, 40)
    if layer.ndim > 2:
        panel.range('n_edit_dimensions', 'Paint in dimensions', 2, layer.ndim)
    panel.switch('contiguous', 'Fill only what touches')
    panel.switch('preserve_labels', 'Keep other labels')


def _describe_points(panel: _Panel, in_3d: bool) -> None:
    if in_3d:
        panel.select('shading', 'Shading', ['none', 'spherical'])
    if any(np.atleast_1d(panel.layer.text.values)):
        panel.visibility('text_visible', 'Text', panel.layer.text)
    panel.section = 'New and selected points'
    from napari.layers.points._points_constants import Symbol

    panel.range('current_size', 'Size', 1, 100)
    panel.select('current_symbol', 'Symbol', [str(s) for s in Symbol])
    panel.color('current_face_color', 'Fill')
    panel.color('current_border_color', 'Border')


def _describe_shapes(panel: _Panel, in_3d: bool) -> None:
    if any(np.atleast_1d(panel.layer.text.values)):
        panel.visibility('text_visible', 'Text', panel.layer.text)
    panel.section = 'New and selected shapes'
    panel.range('current_edge_width', 'Edge width', 0, 40, 0.5)
    panel.color('current_edge_color', 'Edge')
    panel.color('current_face_color', 'Fill')


def _describe_surface(panel: _Panel, in_3d: bool) -> None:
    _describe_intensity(panel)
    if in_3d:
        panel.section = 'Mesh'
        panel.select('shading', 'Shading', ['none', 'flat', 'smooth'])
        panel.visibility('wireframe_visible', 'Wireframe', panel.layer.wireframe)


def _describe_vectors(panel: _Panel, in_3d: bool) -> None:
    layer = panel.layer
    panel.select('vector_style', 'Style', ['line', 'triangle', 'arrow'])
    panel.number('edge_width', 'Width', 0.01, step=0.1)
    panel.number('length', 'Length', 0.1, step=0.1)
    if len(layer.edge_color) and str(layer.edge_color_mode) == 'direct':
        panel.color('edge_color', 'Color', layer.edge_color[0])


def _describe_tracks(panel: _Panel, in_3d: bool) -> None:
    layer = panel.layer
    panel.select('color_by', 'Color by', layer.properties_to_color_by)
    if str(layer.colormap) in _available_colormaps():
        panel.add('colormap', 'colormap', 'Colormap', describe_colormap(_available_colormaps()[str(layer.colormap)]))
    panel.range('tail_width', 'Line width', 1, layer._max_width)
    panel.range('tail_length', 'Tail', 1, layer._max_length)
    panel.range('head_length', 'Head', 0, layer._max_length)
    panel.switch('display_tail', 'Show tails')
    panel.switch('display_id', 'Show IDs')
    panel.switch('display_graph', 'Show graph')
    panel.switch('hide_completed_tracks', 'Hide completed')


_DESCRIBE = {
    'Image': _describe_image, 'Labels': _describe_labels, 'Points': _describe_points, 'Shapes': _describe_shapes,
    'Surface': _describe_surface, 'Vectors': _describe_vectors, 'Tracks': _describe_tracks,
}


def _available_colormaps() -> Any:
    from napari.utils.colormaps import AVAILABLE_COLORMAPS

    return AVAILABLE_COLORMAPS


def _base_type(layer: Any) -> str | None:
    return next((c.__name__ for c in type(layer).__mro__ if c.__name__ in _DESCRIBE), None)


def describe(layer: Any, in_3d: bool) -> list[dict[str, Any]]:
    """The controls for a layer."""
    return _panel(layer, in_3d).controls


def _panel(layer: Any, in_3d: bool) -> _Panel:
    panel = _Panel(layer)
    panel.range('opacity', 'Opacity', 0, 1, 0.01)
    panel.select('blending', 'Blending', _BLENDINGS)
    base = _base_type(layer)
    if base is not None:
        _DESCRIBE[base](panel, in_3d)
    panel.section = 'Appearance'
    if layer.ndim > (3 if in_3d else 2) and len(layer._projectionclass) > 1:
        panel.select(
            'projection_mode', 'Thick slices', layer._projectionclass,
            hint="How to combine what's in a slice. Its thickness is next to the dimension's play button.",
        )
    panel.section = 'Annotations'
    for name, label in _OVERLAYS.items():
        overlay = getattr(layer, name, None)
        if overlay is not None and (name != 'colorbar' or not getattr(layer, 'rgb', False)):
            panel.visibility(name, label, overlay)
    return panel


def change(layer: Any, name: str, value: Any, in_3d: bool) -> None:
    """Set one of the controls that :func:`describe` lists for a layer."""
    panel = _panel(layer, in_3d)
    control = next((c for c in panel.controls if c['name'] == name), None)
    if control is None:
        raise ValueError(f'{type(layer).__name__} has no setting {name!r}')
    if control['kind'] in {'range', 'number', 'label'}:
        value = float(value)
        if not np.isfinite(value):
            raise ValueError(f'{value} is not a valid {control["label"].lower()}')
        value = max(value, control['min'])
        if control['max'] is not None:
            value = min(value, control['max'])
        if control.get('step', 1) == 1 and float(value).is_integer():
            value = int(value)

    panel.setters[name](value)


def _set_colormap(layer: Any, name: str) -> None:
    layer.colormap = see_through(name) if layer.colormap.name.endswith(SEE_THROUGH_SUFFIX) else name


def _set_see_through(layer: Any, value: bool) -> None:
    original = layer.colormap.name.removesuffix(SEE_THROUGH_SUFFIX)
    if value:
        layer.colormap = see_through(layer.colormap)
        layer.blending = 'translucent'
    elif original in _available_colormaps():
        layer.colormap = original
    else:
        raise ValueError(f"The colormap {original!r} isn't available any more")


def _set_contrast_limits(layer: Any, low: float, high: float) -> None:
    if low < high:
        # the slider's range may be narrower than what's typed
        start, stop = layer.contrast_limits_range
        if low < start or high > stop:
            layer.contrast_limits_range = min(low, start), max(high, stop)
        layer.contrast_limits = low, high


def _with_alpha_of(old: Any, color: str) -> np.ndarray:
    """A color picked in the page, which doesn't know about alpha."""
    from napari.utils.colormaps.standardize_color import transform_color

    new = transform_color(color)[0].copy()
    old = np.asarray(transform_color(old))
    if len(old) and old[0, 3] > 0:
        new[3] = old[0, 3]
    return new


def describe_data(layer: Any) -> list[list[str]]:
    """Facts about a layer, as pairs."""
    facts = []
    base = _base_type(layer)
    if base in {'Image', 'Labels'}:
        data = layer.data[0] if layer.multiscale else layer.data
        facts.append(['Shape', ' × '.join(map(str, data.shape))])
        facts.append(['Type', str(np.dtype(layer.dtype)) + (', RGB' if getattr(layer, 'rgb', False) else '')])
        if layer.multiscale:
            facts.append(['Levels', str(len(layer.data))])
    elif base == 'Surface':
        facts += [['Vertices', f'{len(layer.vertices):,}'], ['Triangles', f'{len(layer.faces):,}']]
    elif base is not None:
        facts.append(['Count', f'{len(np.unique(layer.data[:, 0])) if base == "Tracks" else len(layer.data):,}'])
    facts.append(['Scale', ' × '.join(f'{s:g}' for s in layer.scale)])
    units = {f'{u:~P}' or 'none' for u in layer.units}
    facts.append(['Units', units.pop() if len(units) == 1 else ', '.join(f'{u:~P}' for u in layer.units)])
    if layer.source.path:
        facts.append(['File', str(layer.source.path)])
    return facts


def _shown_values(layer: Any) -> np.ndarray:
    """Values in the slice that's shown, or some of them if there are many."""
    if _base_type(layer) == 'Surface':
        values = np.asarray(layer.vertex_values).ravel()
    else:
        values = np.asarray(layer._slice.image.raw).ravel()
        values = values[:: max(1, values.size // 1_000_000)]
    return values[np.isfinite(values)]


def data_range(layer: Any) -> tuple[float, float] | None:
    values = _shown_values(layer)
    if values.size == 0 or values.min() == values.max():
        return None
    return float(values.min()), float(values.max())


def histogram(layer: Any, bins: int = 96) -> dict[str, Any] | None:
    """How often values are in the slice that's shown, across the contrast slider."""
    if _base_type(layer) != 'Image' or layer.rgb:
        return None
    values = _shown_values(layer)
    limits, span = layer.contrast_limits, layer.contrast_limits_range
    low, high = min(float(span[0]), float(limits[0])), max(float(span[1]), float(limits[1]))
    if values.size == 0 or not low < high:
        return None
    counts, _ = np.histogram(values, bins, (low, high))
    # a lot of background shouldn't flatten the rest, so the few highest bars may be cut
    highest = np.sort(counts)[-4] or counts.max()
    heights = np.sqrt((counts / max(highest, 1)).clip(0, 1))
    return {'low': low, 'high': high, 'heights': np.round(heights, 3).tolist()}
