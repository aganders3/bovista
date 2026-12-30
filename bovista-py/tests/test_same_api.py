"""Whether Rust, Python and JavaScript can do the same, and the guide says how.

What's different on purpose is listed here, with the reason. So whoever adds something to one
of them has to add it to the others, or here.
"""

import inspect
import os
import re
from pathlib import Path

import bovista as bv
import pytest

ROOT = Path(__file__).parents[2]
TILED = ('Image', 'Labels', 'Volume', 'LabelVolume')
SLICED = ('Image', 'Labels')
LABELS = ('Labels', 'LabelVolume')
GEOMETRY = ('Markers', 'Segments', 'Mesh', 'Sprites')

# -- what's different on purpose -------------------------------------------------------
ONLY_PYTHON = {
    'Viewer.initialize_offscreen': 'JavaScript always draws in a canvas',
    'Viewer.initialize_with_window': 'the same',
    'Viewer.prepare': 'the same',
    'Viewer.render_to_array': 'the same',
    'Viewer.add': 'visual.addTo(viewer)',
    'Viewer.remove': 'visual.removeFrom(viewer)',
    'Points.from_numpy': 'new Points()',
    'Lines.from_numpy': 'new Lines()',
    **{name: 'a base class, for isinstance()' for name in
       ('Visual', 'StyledVisual', 'TiledVisual', 'SliceVisual', 'GeometryVisual')},
}
ONLY_JAVASCRIPT = {
    'Viewer.new': 'bv.Viewer() and initialize_...()',
    'Viewer.take_error': "the GPU's errors raise an exception",
    'Lines.constructor': 'bv.Lines.from_numpy()',
    'Points.constructor': 'bv.Points.from_numpy()',
    'ClipRegion.intersect': 'a & b',
    **{f'{name}.clear_clip_region': 'set_clip_region(None)' for name in TILED + GEOMETRY},
}
IN_ALL_JAVASCRIPT = {'free', 'add_to', 'remove_from', 'constructor'}  # memory, viewer.add() and remove(), and classes that Python can call
# of arrays, which NumPy's know
SHAPES = {'z_shape', 'y_shape', 'x_shape', 'channels', 'width', 'height'}
OTHER_NAMES = {'lod_level': 'lod'}

ONLY_RUST = {
    'new': 'the class itself',
    'cuboid': 'box(), which Rust has another meaning for',
    'intersect': 'a & b',
    'clear_clip_region': 'set_clip_region(None)',
    'set_contrast_limits': 'set_contrast()',
    'loader': 'set_chunk_data_...() and wanted_keys()',
    'pending_chunks': 'the same, and pending_count()',
    'wanted_handle': 'wanted_keys()',
    **{name: 'gives back what was set' for name in (
        'blend_mode', 'opacity', 'transform', 'contrast_limits', 'desired_t', 'atlas_format', 'slice_plane')},
    **{name: 'for the implementation, or to measure it' for name in (
        'style', 'style_mut', 'tiled', 'tiled_mut', 'slice', 'slice_mut', 'stats', 'current_t_load_status',
        'visible_spatial_keys')},
}
CAMERA_IN_VIEWER = {
    'look_along': 'align_camera_to_slice', 'set_view': 'set_camera', 'orbit': 'orbit_camera', 'pan': 'pan_camera',
    'zoom': 'zoom_camera', 'set_projection_mode': 'set_camera_projection_mode', 'set_ortho_height': 'set_camera_ortho_height',
    'projection_mode': 'get_camera_projection_mode', 'ortho_height': 'get_camera_ortho_height',
    'update_aspect_ratio': 'resize',
}
SCENE_IN_VIEWER = {'add': 'add', 'add_in_viewport': 'add', 'remove': 'remove', 'clear': 'clear_visuals', 'len': 'visual_count',
                   'set_transparency': 'set_transparency'}
CAMERA_ONLY_RUST = {'new', 'view_matrix', 'projection_matrix', 'view_projection_matrix', 'frustum_planes'}  # math
SCENE_ONLY_RUST = {'new', 'is_empty', 'iter', 'prepare'}


# -- reading them ----------------------------------------------------------------------
def snake(name):
    return re.sub(r'(?<=[a-z0-9])(?=[A-Z])', '_', name).lower()


def python_classes():
    return {name: value for name, value in vars(bv).items() if isinstance(value, type) and not name.startswith('_')}


def is_enum(cls):
    """Also if its variants have settings, such as VolumeRendering, and those variants."""
    return any(name[0].isupper() for name in dir(cls))


@pytest.fixture(scope='module')
def types():
    """The JavaScript package's, as built by build_wasm.sh. They're also in napari-bovista."""
    folders = [ROOT / 'bovista-wasm' / 'pkg', ROOT / 'napari-bovista/src/napari_bovista/web/static/pkg']
    try:
        import napari_bovista
    except ImportError:
        pass
    else:
        folders.append(Path(napari_bovista.__file__).parent / 'web/static/pkg')
    found = [path for folder in folders if (path := folder / 'bovista.d.ts').exists()]
    if not found:
        assert 'CI' not in os.environ, 'the JavaScript package has to be there'
        pytest.skip('needs the JavaScript package: ./build_wasm.sh bovista-wasm/pkg')
    return max(found, key=lambda path: path.stat().st_mtime).read_text()


def javascript_classes(types):
    """The parameters of each method, or None for properties, with Python's names."""
    classes = {}
    for name, body in re.findall(r'^export class (\w+) \{\n(.*?)^\}', types, re.S | re.M):
        members = classes[name] = {}
        for member, call in re.findall(r'^    (?!private)(?:static |readonly )*(\w+)(\(.*\))?.*;$', body, re.M):
            call = call and re.sub(r'\[[^\[\]]*\]', '', call)  # types can have names too
            members[snake(member)] = [snake(p) for p in re.findall(r'(\w+)\??:', call)] if call else None
    return classes


def rust_functions(header, prefix=''):
    """Those in the blocks of the core that start with this line."""
    found = set()
    for path in (ROOT / 'bovista-core/src').rglob('*.rs'):
        for body in re.findall(rf'^{header}\b[^\n]*\{{\n(.*?)^\}}', path.read_text(), re.S | re.M):
            found.update(re.findall(rf'^    {prefix}fn (\w+)', body, re.M))
    assert found, header
    return found


# -- comparing them --------------------------------------------------------------------
def test_python_and_javascript_have_the_same(types):
    javascript = javascript_classes(types)
    python = {name: cls for name, cls in python_classes().items() if not is_enum(cls)}
    only_python = {
        f'{name}.{member}' for name, cls in python.items() if name in javascript
        for member in dir(cls) if not member.startswith('_') and member not in javascript[name]
    } | {name for name in python if name not in javascript}
    only_javascript = {
        f'{name}.{member}' for name, members in javascript.items() for member in members
        if name not in python or not hasattr(python[name], member)
        if member not in IN_ALL_JAVASCRIPT or f'{name}.{member}' in ONLY_JAVASCRIPT
    }
    assert only_python == set(ONLY_PYTHON)
    assert only_javascript == set(ONLY_JAVASCRIPT)


def test_parameters_are_the_same(types):
    different = {}
    for name, members in javascript_classes(types).items():
        cls = python_classes()[name]
        for member, parameters in members.items():
            function = cls if member == 'constructor' else getattr(cls, member, None)
            if parameters is None or function is None or getattr(function, '__text_signature__', None) is None:
                continue
            python = [OTHER_NAMES.get(p, p) for p in inspect.signature(function).parameters if p != 'self']
            if python != [p for p in parameters if p in python or p not in SHAPES]:
                different[f'{name}.{member}'] = python, parameters
    assert different == {}


@pytest.mark.parametrize('name', ['BlendMode', 'ProjectionMode'])
def test_enums_are_the_same(types, name):
    body = re.search(rf'^export enum {name} \{{\n(.*?)^\}}', types, re.S | re.M)[1]
    javascript = {key: int(value) for key, value in re.findall(r'^    (\w+) = (\d+),', body, re.M)}
    cls = getattr(bv, name)
    assert javascript == {key: int(getattr(cls, key)) for key in vars(cls) if key[0].isupper()}


def test_renderings_are_the_same(types):
    union = re.search(r'^export type VolumeRendering =(.*?)^\};', types, re.S | re.M)[1]
    javascript = {
        kind.capitalize(): {snake(setting) for setting in re.findall(r'(\w+)\?:', settings)}
        for kind, settings in re.findall(r"type: '(\w+)',(.*?)(?=type: '|\Z)", union, re.S)
    }
    python = {name: getattr(bv, name) for name in vars(bv.VolumeRendering) if name[0].isupper()}
    assert javascript == {name: set(inspect.signature(cls).parameters) for name, cls in python.items()}
    debug = re.search(r"debug\?: (.*)\|", union)[1]
    assert {name.lower() for name in re.findall(r"'(\w+)'", debug)} == {
        name.lower() for name in vars(bv.VolumeDebug) if name[0].isupper()}


def test_transparencies_are_the_same(types):
    union = re.search(r'^export type Transparency =(.*?);\n(?:\n|/|export)', types, re.S | re.M)[1]
    javascript = {
        kind[0].upper() + kind[1:]: {snake(setting) for setting in re.findall(r'(\w+)\?:', settings)}
        for kind, settings in re.findall(r"type: '(\w+)'(.*?)(?=type: '|\Z)", union, re.S)
    }
    names = [name for name in vars(bv.Transparency) if name[0].isupper() and not name.isupper()]
    assert javascript == {name: set(inspect.signature(getattr(bv.Transparency, name)).parameters) for name in names}


@pytest.mark.parametrize('name', [*TILED, *GEOMETRY, 'Points', 'Lines', 'Custom', 'ClipRegion'])
def test_python_has_what_rust_has(name):
    functions = rust_functions(f'impl {name}', 'pub ')
    for trait, classes in {
        'Styled': TILED + GEOMETRY, 'Tiled': TILED, 'Sliced': SLICED, 'LabelColors': LABELS, 'Geometry': GEOMETRY,
    }.items():
        if name in classes:
            functions |= rust_functions(f'pub trait {trait}')
    assert functions - set(dir(getattr(bv, name))) - set(ONLY_RUST) == set()


def test_the_viewer_has_what_rust_has():
    """Python has no objects for these."""
    assert rust_functions('impl Camera', 'pub ') == CAMERA_ONLY_RUST | set(CAMERA_IN_VIEWER)
    assert rust_functions('impl Scene', 'pub ') == SCENE_ONLY_RUST | set(SCENE_IN_VIEWER)
    assert {*CAMERA_IN_VIEWER.values(), *SCENE_IN_VIEWER.values()} <= set(dir(bv.Viewer))


def test_the_guide_has_all_of_python():
    guide = (ROOT / 'docs/guide/src/12-python.md').read_text()
    names = {*python_classes()}
    names |= {member for cls in python_classes().values() if not is_enum(cls) for member in dir(cls)}
    assert {name for name in names if not name.startswith('_') and not re.search(rf'\b{name}\b', guide)} == set()


def test_the_guide_has_all_of_javascript(types):
    guide = (ROOT / 'docs/guide/src/13-wasm.md').read_text()
    names = set(re.findall(r'^export (?:class|enum) (\w+)', types, re.M))
    for body in re.findall(r'^export class \w+ \{\n(.*?)^\}', types, re.S | re.M):
        names |= set(re.findall(r'^    (?:static |readonly )*(\w+)[(:]', body, re.M))
    assert {name for name in names - {'constructor'} if not re.search(rf'\b{name}\b', guide)} == set()
