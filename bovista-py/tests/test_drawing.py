"""Whether what Python passes on gets to the screen, and mistakes are errors.

How it's drawn is tested in Rust, in bovista-core/tests, and through napari-bovista.
"""

import sys
import threading
import time

import bovista as bv
import numpy as np
import pytest
from conftest import SIZE, fill, make_levels

CENTER = SIZE // 2, SIZE // 2
WHITE = [255, 255, 255, 255]


def color_at(viewer, place=CENTER):
    return viewer.render_to_array()[place].tolist()


@pytest.mark.parametrize('cls', [bv.Image, bv.Volume])
def test_images_and_volumes(viewer, cls):
    visual = cls(viewer, make_levels(), max_tiles=50)
    viewer.add(visual)
    fill(viewer, visual, 255)
    picture = viewer.render_to_array()
    assert picture.shape == (SIZE, SIZE, 4)
    assert picture.dtype == np.uint8
    assert picture[CENTER].tolist() == WHITE
    assert picture[2, 2, :3].tolist() == [0, 0, 0]
    loaded, visible = visual.get_stats()
    assert loaded >= visible > 0

    red = np.zeros((256, 4), np.uint8)
    red[:, [0, 3]] = 255
    visual.set_colormap(red)
    assert color_at(viewer) == [255, 0, 0, 255]
    visual.set_colormap(None)
    assert color_at(viewer) == WHITE
    visual.set_opacity(0)
    assert color_at(viewer)[:3] == [0, 0, 0]


TETRAHEDRON = np.array([[0, 0, 0], [40, 0, 0], [0, 40, 0], [0, 0, 40]], 'f4')
FACES = np.array([[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]], 'u4')


# (row, column): x is the column - 16, and y is 48 - the row.
@pytest.mark.parametrize('cls', [bv.Image, bv.Volume])
@pytest.mark.parametrize(('region', 'shown', 'hidden'), [
    (bv.ClipRegion.box((0, 0, 0), (12, 32, 32)), (32, 26), (32, 44)),
    (bv.ClipRegion.slab((8, 16, 16), (1, 0, 0), 8), (32, 24), (32, 44)),
    (bv.ClipRegion.sphere((16, 16, 16), 8), (32, 32), (32, 44)),
    (bv.ClipRegion.mesh(TETRAHEDRON, FACES), (44, 20), (20, 44)),
    (bv.ClipRegion.planes([[(12, 0, 0), (-2, 0, 0)]]), (32, 26), (32, 44)),
    (bv.ClipRegion.sphere((16, 16, 16), 8) & bv.ClipRegion.planes([[(16, 0, 0), (-1, 0, 0)]]), (32, 28), (32, 36)),
])
def test_clip_regions(viewer, cls, region, shown, hidden):
    visual = cls(viewer, make_levels(), max_tiles=50)
    viewer.add(visual)
    fill(viewer, visual, 255)
    assert color_at(viewer, shown) == color_at(viewer, hidden) == WHITE
    visual.set_clip_region(region)
    assert color_at(viewer, shown) == WHITE
    assert color_at(viewer, hidden)[:3] == [0, 0, 0]
    visual.set_clip_region(None)
    assert color_at(viewer, hidden) == WHITE


def test_clip_regions_can_move_with_the_data(viewer):
    visual = bv.Volume(viewer, make_levels(), max_tiles=50)
    viewer.add(visual)
    fill(viewer, visual, 255)
    region = bv.ClipRegion.planes([[(16, 0, 0), (1, 0, 0)]])
    moved = np.eye(4)
    moved[0, 3] = 8
    visual.set_transform(moved.tolist())
    for args, shown, hidden in [
        ((region,), 34, 30), ((region, 'world'), 34, 30), ((region, 'data'), 42, 38),
        ((region.transformed(moved.tolist()),), 42, 38),
    ]:
        visual.set_clip_region(*args)
        assert color_at(viewer, (32, shown)) == WHITE
        assert color_at(viewer, (32, hidden))[:3] == [0, 0, 0]
    with pytest.raises(ValueError, match='world'):
        visual.set_clip_region(region, 'elsewhere')


def test_clip_regions_have_limits():
    plane = [(0, 0, 0), (1, 0, 0)]
    region = bv.ClipRegion.planes([plane] * 32)
    assert region.contains((1e6, 0, 0))
    assert not region.contains((-1, 0, 0))
    with pytest.raises(ValueError, match='32'):
        bv.ClipRegion.planes([plane] * 33)
    with pytest.raises(ValueError, match='32'):
        region & region
    with pytest.raises(ValueError, match='direction'):
        bv.ClipRegion.planes([[(0, 0, 0), (0, 0, 0)]])
    with pytest.raises(ValueError, match='inverse'):
        region.transformed(np.zeros((4, 4)).tolist())


def test_clip_regions_are_convex_and_closed():
    region = bv.ClipRegion.mesh(TETRAHEDRON, FACES)
    assert region.contains((1, 1, 1))
    assert not region.contains((20, 20, 20))
    for faces in (FACES[:3], FACES + 1):
        with pytest.raises(ValueError):
            bv.ClipRegion.mesh(TETRAHEDRON, faces)
    with pytest.raises(ValueError):
        bv.ClipRegion.box((0, 0, 0), (1, 0, 1))
    with pytest.raises(ValueError):
        bv.ClipRegion.sphere((0, 0, 0), -1)


@pytest.mark.parametrize('make', ['markers', 'segments', 'mesh', 'sprites'])
def test_clip_regions_and_geometry(viewer, make):
    visual = globals()[make](viewer)
    viewer.add(visual)
    whole = color_at(viewer)
    visual.set_clip_region(bv.ClipRegion.sphere((100, 16, 16), 8))
    assert color_at(viewer)[:3] == [0, 0, 0]
    visual.set_clip_region(bv.ClipRegion.sphere((16, 16, 16), 8))
    assert color_at(viewer) == whole != [0, 0, 0, 255]
    visual.set_clip_region(None)
    assert color_at(viewer) == whole


@pytest.mark.parametrize('cls', [bv.Labels, bv.LabelVolume])
def test_labels(viewer, cls):
    visual = cls(viewer, make_levels(), max_tiles=50)
    viewer.add(visual)
    visual.set_label_table(bytes([0, 0, 0, 0, 0, 255, 0, 255]))
    fill(viewer, visual, 1)
    red, green, blue, _ = color_at(viewer)
    assert green > 100
    assert red == blue == 0


@pytest.mark.parametrize('cls', [bv.Labels, bv.LabelVolume])
def test_labels_are_exact_or_refused(viewer, cls):
    colors = []
    for label in (2**24, 2**24 + 1, 2**32 - 1):
        visual = cls(viewer, make_levels(), max_tiles=50, atlas_format='r32uint')
        viewer.add(visual)
        fill(viewer, visual, label, np.uint32)
        colors.append(tuple(color_at(viewer)))
        viewer.remove(visual)
    assert len(set(colors)) == 3

    tile = np.full((16, 16, 16), 65535, np.uint32)
    visual = cls(viewer, make_levels(), max_tiles=50)
    visual.set_chunk_data(0, 0, 0, 0, 0, tile)
    with pytest.raises(ValueError, match='65536.*r32uint'):
        visual.set_chunk_data(0, 0, 0, 0, 0, tile + 1)
    with pytest.raises(ValueError, match='labels'):
        cls(viewer, make_levels(), max_tiles=50, atlas_format='r16float')


@pytest.mark.parametrize(('atlas_format', 'dtype', 'value', 'shape'), [
    ('r8unorm', np.uint8, 255, (16, 16, 16)),
    ('r16float', np.uint16, 65535, (16, 16, 16)),
    ('r16unorm', np.uint16, 65535, (16, 16, 16)),
    ('r32float', np.float32, 1, (16, 16, 16)),
    ('rgba8unorm', np.uint8, 255, (16, 16, 16, 4)),
    ('rgba16float', np.float32, 1, (16, 16, 16, 3)),
])
def test_every_kind_of_data(viewer, atlas_format, dtype, value, shape):
    image = bv.Image(viewer, make_levels(), max_tiles=50, atlas_format=atlas_format)
    viewer.add(image)
    image.set_contrast(0, 1 if atlas_format in ('r16float', 'r32float') or 'rgba' in atlas_format else value)
    fill(viewer, image, value, dtype, shape)
    assert color_at(viewer) == WHITE


@pytest.mark.parametrize(('atlas_format', 'dtype', 'high', 'shape'), [
    ('r16float', '>u2', 1, (16, 16, 16)),  # like uint16, whose range is 0 to 1
    ('r32float', '>f4', 65535, (16, 16, 16)),
    ('r16float', 'i1', 100, (16, 16, 16)),
    ('r16float', 'i2', 100, (16, 16, 16)),
    ('r16float', 'f2', 100, (16, 16, 16)),
    ('rgba16float', 'f2', 100, (16, 16, 16, 3)),
    ('rgba16float', '>f4', 100, (16, 16, 16, 3)),
])
def test_exact_conversions(viewer, atlas_format, dtype, high, shape):
    image = bv.Image(viewer, make_levels(), max_tiles=50, atlas_format=atlas_format)
    viewer.add(image)
    image.set_contrast(0, high)
    fill(viewer, image, 65535 if high in (1, 65535) else high, dtype, shape)
    assert color_at(viewer) == WHITE
    image.set_contrast(0, high * 2)  # so it isn't just too bright
    assert 0 < color_at(viewer)[0] < 255


@pytest.mark.parametrize('dtype', ['i1', 'i2', 'i4', 'i8', 'u8', '>i8', '>u4'])
def test_labels_of_any_integer(viewer, dtype):
    colors = []
    for given in (dtype, 'u4'):
        labels = bv.Labels(viewer, make_levels(), max_tiles=50)
        viewer.add(labels)
        fill(viewer, labels, 77, given)
        colors.append(color_at(viewer))
        viewer.remove(labels)
    assert colors[0] == colors[1]
    for bad in [-1] * ('i' in dtype) + [2**32] * ('8' in dtype):
        with pytest.raises(ValueError, match=str(bad)):
            labels.set_chunk_data(0, 0, 0, 0, 0, np.full((16, 16, 16), bad, dtype))


def test_arrays_can_have_any_layout(viewer):
    image = bv.Image(viewer, make_levels()[:1], max_tiles=50)
    viewer.add(image)
    data = np.zeros((16, 16, 16), np.uint8, order='F')
    data[..., 8:] = 255  # the right half of each tile
    viewer.prepare()
    for *key, _ in image.wanted_keys():
        image.set_chunk_data(*key, data)
    assert color_at(viewer, (32, 32 + 12)) == WHITE
    assert color_at(viewer, (32, 32 + 4))[:3] == [0, 0, 0]


RED = np.array([[1, 0, 0, 1]], np.float32)


def markers(viewer):
    visual = bv.Markers(viewer)
    visual.set_data(np.full((1, 3), 16, 'f4'), np.full(1, 20, 'f4'), RED, RED, np.zeros(1, 'f4'), np.zeros(1, 'u4'))
    return visual


def segments(viewer):
    visual = bv.Segments(viewer)
    visual.set_data(np.array([[0, 16, 16]], 'f4'), np.array([[32, 16, 16]], 'f4'), RED, RED)
    visual.set_width(6)
    return visual


def mesh(viewer):
    visual = bv.Mesh(viewer)
    corners = np.array([[0, 0, 16], [32, 0, 16], [16, 32, 16]], 'f4')
    visual.set_data(corners, np.array([[0, 1, 2]], 'u4'), RED.repeat(3, 0))
    return visual


def sprites(viewer):
    visual = bv.Sprites(viewer)
    visual.set_texture(np.full((2, 2, 4), 255, np.uint8))
    visual.set_data(np.full((1, 3), 16, 'f4'), np.array([[-8, -8, 16, 16]], 'f4'), np.array([[0, 0, 1, 1]], 'f4'), RED,
                    np.zeros(1, 'f4'))
    return visual


@pytest.mark.parametrize('make', [markers, segments, mesh, sprites])
def test_geometry(viewer, make):
    visual = make(viewer)
    viewer.add(visual)
    assert color_at(viewer) == [255, 0, 0, 255]
    assert color_at(viewer, (2, 2))[:3] == [0, 0, 0]
    visual.set_transform(np.array([[1, 0, 0, 100], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]], 'f4'))  # out of view
    assert color_at(viewer)[:3] == [0, 0, 0]


@pytest.mark.parametrize('cls', [bv.Points, bv.Lines])
def test_what_is_one_pixel_wide(viewer, cls):
    red = np.array([[[1, 0, 0]]] * 2, 'f4')
    viewer.add(cls.from_numpy(viewer, np.array([[[16.5, 15.5, 16]], [[30.5, 15.5, 16]]], 'f4'), red))
    row = viewer.render_to_array()[31:34, :, 0].max(0)  # rounding decides which row
    assert row[31:34].max() == row[45:48].max() == 255
    assert row[40] == (255 if cls is bv.Lines else 0)
    with pytest.raises(ValueError):
        cls.from_numpy(viewer, np.zeros((2, 1, 3), 'f4'), red[:1])


SHADER = """
struct Uniforms { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
struct Vertex { @builtin(position) place: vec4<f32>, @location(0) color: vec3<f32> }
@vertex fn vs_main(@location(0) place: vec3<f32>, @location(1) @interpolate(flat) id: u32) -> Vertex {
    return Vertex(uniforms.view_proj * vec4<f32>(place, 1.0), select(vec3(0.0), vec3(1.0, 0.0, 0.0), id == 7u));
}
@fragment fn fs_main(vertex: Vertex) -> @location(0) vec4<f32> { return vec4<f32>(vertex.color, 1.0); }
"""


@pytest.mark.parametrize('topology', ['triangle_list', 'triangle-list'])
def test_shaders_of_your_own(viewer, topology):
    vertices = np.zeros(3, [('place', 'f4', 3), ('id', 'u4')])
    vertices['place'] = (0, 0, 16), (32, 0, 16), (16, 32, 16)
    vertices['id'] = 7
    layout = bv.VertexBufferLayout(16, [(0, 'Float32x3', 0), (1, 'uint32', 12)])
    viewer.add(bv.Custom.new(viewer, SHADER, vertices.tobytes(), layout, topology))
    assert color_at(viewer) == [255, 0, 0, 255]


def test_timepoints_can_be_loaded_ahead(viewer):
    image = bv.Image(viewer, make_levels(), max_tiles=100)
    viewer.add(image)
    image.set_desired_timepoint(3)
    image.set_prefetch(2, 5)
    viewer.prepare()
    keys = image.wanted_keys()
    assert {(t, priority) for _, t, *_, priority in keys} == {(3, 0), (4, 1)}  # 5 would be past the end
    assert [key[-1] for key in keys] == sorted(key[-1] for key in keys)


def test_one_visual_can_be_removed(viewer):
    first, second = markers(viewer), markers(viewer)
    viewer.add(first)
    viewer.add(first, viewport=(0, 0, 32, 32))
    viewer.add(second, viewport=(32, 0, 32, 32))
    assert viewer.remove(first)
    assert not viewer.remove(first)
    assert viewer.visual_count() == 1
    assert color_at(viewer)[:3] == [0, 0, 0]
    assert color_at(viewer, (16, 48)) == [255, 0, 0, 255]


def test_viewports_and_clearing(viewer):
    viewer.add(markers(viewer), viewport=(32, 0, 32, 32))  # top right
    assert color_at(viewer, (16, 48)) == [255, 0, 0, 255]
    assert color_at(viewer)[:3] == [0, 0, 0]
    assert viewer.visual_count() == 1
    viewer.clear_visuals()
    assert viewer.visual_count() == 0
    assert color_at(viewer, (16, 48))[:3] == [0, 0, 0]


@pytest.mark.parametrize('size', [(0, 0), (0, 5), (5, 0)])
def test_empty_windows_do_no_harm(viewer, size):
    viewer.add(markers(viewer))
    viewer.resize(*size)
    viewer.render_to_array()
    viewer.resize(32, 48)
    assert viewer.render_to_array().shape == (48, 32, 4)


def level(volume=(32, 32, 32), chunk=(16, 16, 16)):
    return bv.LevelMetadata(volume, chunk, (1, 1, 1))


@pytest.mark.parametrize('cls', [bv.Image, bv.Labels, bv.Volume, bv.LabelVolume])
@pytest.mark.parametrize('options', [
    {'levels': []},
    {'levels': [level(volume=(0, 32, 32))]},
    {'levels': [level(chunk=(16, 0, 16))]},
    {'levels': [level(chunk=(100_000, 16, 16))]},
    {'max_tiles': 0},
    {'atlas_format': 'r64float'},
])
def test_unusable_volumes_are_refused(viewer, cls, options):
    with pytest.raises(ValueError):
        cls(viewer, **{'levels': make_levels(), 'max_tiles': 10} | options)


def test_mistakes_are_errors(viewer):
    image = bv.Image(viewer, make_levels(), 10)
    with pytest.raises(ValueError):
        image.set_colormap(np.zeros((255, 4), np.uint8))
    with pytest.raises(ValueError):
        image.set_transform(np.eye(3, dtype='f4'))
    for shape, dtype in (((16,) * 3, 'f8'), ((16,) * 3, 'i4'), ((16,) * 3, '?'), ((16, 16), 'u1'), ((16, 16, 16, 3), 'u2')):
        with pytest.raises(TypeError, match='uint8'):
            image.set_chunk_data(0, 0, 0, 0, 0, np.zeros(shape, dtype))
    with pytest.raises(TypeError):
        image.set_chunk_data(0, 0, 0, 0, 0, [[[1]]])
    with pytest.raises(ValueError, match='rgba8unorm'):
        image.set_chunk_data(0, 0, 0, 0, 0, np.zeros((16, 16, 16, 3), 'u1'))
    with pytest.raises(TypeError):
        viewer.add('something else')
    with pytest.raises(ValueError):
        viewer.set_camera((0, 0, 5), (0, 0, 0), (0, 1, 0), 1, 10)  # neither ortho_height nor fov_y
    with pytest.raises(ValueError):
        bv.Markers(viewer).set_data(np.zeros((1, 3), 'f4'), np.zeros(2, 'f4'), RED, RED, np.zeros(1, 'f4'), np.zeros(1, 'u4'))
    for stride, format_ in ((0, 'Float32x3'), (12, 'Float64x3')):
        with pytest.raises(ValueError):
            bv.VertexBufferLayout(stride, [(0, format_, 0)])
    with pytest.raises(ValueError):
        bv.Custom.new(viewer, 'not a shader', b'', bv.VertexBufferLayout(12, [(0, 'Float32x3', 0)]), 'triangle_list')


def test_errors_of_the_gpu_can_be_caught(viewer):
    first, visual = mesh(viewer), mesh(viewer)
    viewer.add(first)
    viewer.add(visual)
    visual.set_texture(np.zeros((1, 100_000, 4), np.uint8))
    with pytest.raises(RuntimeError, match='100000'):
        viewer.render_to_array()
    visual.set_texture(None)  # it still works
    assert color_at(viewer) == [255, 0, 0, 255]


def test_other_threads_go_on(viewer):
    viewer.add(bv.Image(viewer, make_levels(), max_tiles=50))
    go, ran = [], []

    def wait():
        while not go:
            time.sleep(0)
        ran.append(True)

    thread = threading.Thread(target=wait)
    interval = sys.getswitchinterval()
    sys.setswitchinterval(1000)  # threads only take turns if one lets the others
    try:
        thread.start()
        go.append(True)
        end = time.perf_counter() + 5
        while not ran and time.perf_counter() < end:
            viewer.render_to_array()
        assert ran
    finally:
        sys.setswitchinterval(interval)
        thread.join()


def test_visuals_can_be_used_while_drawing(viewer):
    image = bv.Volume(viewer, make_levels(), max_tiles=50)
    points = bv.Markers(viewer)  # out of view
    viewer.add(image)
    viewer.add(points)
    done, errors = [], []

    def work():
        try:
            while not done:
                for n in (1, 1000):  # a frame has either
                    color = np.ones((n, 4), 'f4')
                    points.set_data(np.full((n, 3), 1e3, 'f4'), color[:, 0], color, color, color[:, 0], np.zeros(n, 'u4'))
                image.get_stats()
                for *key, _ in image.wanted_keys():
                    image.set_chunk_data(*key, np.full((16, 16, 16), 255, np.uint8))
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=work) for _ in range(4)]
    for thread in threads:
        thread.start()
    try:
        for _ in range(100):
            viewer.render_to_array()
    finally:
        done.append(True)
        for thread in threads:
            thread.join()
    assert not errors
    assert color_at(viewer) == WHITE


def test_canvases_can_be_too_large(viewer):
    viewer.add(markers(viewer))
    with pytest.raises(ValueError, match='100000'):
        viewer.resize(100_000, 64)
    assert color_at(viewer) == [255, 0, 0, 255]
    with pytest.raises(ValueError, match='100000'):
        bv.Viewer(8, 8).initialize_offscreen(100_000, 64)


def test_visuals_belong_to_one_viewer(viewer):
    other = bv.Viewer(SIZE, SIZE)
    other.initialize_offscreen(SIZE, SIZE)
    other.set_camera((16, 16, 80), (16, 16, 16), (0, 1, 0), 1, 200, ortho_height=64)
    other.add(markers(viewer))
    with pytest.raises(RuntimeError, match='[Dd]evice'):
        other.render_to_array()
    other.clear_visuals()
    other.add(markers(other))
    assert color_at(other)[:3] != [0, 0, 0]


def test_a_viewer_has_to_be_initialized():
    viewer = bv.Viewer(8, 8)
    for draw in (viewer.prepare, viewer.render_frame, viewer.render_to_array):
        with pytest.raises(RuntimeError, match='not initialized'):
            draw()


def sheets(viewer, zs, color):
    """Squares across the view, half see-through."""
    mesh = bv.Mesh(viewer)
    corners = np.array([[x, y, z] for z in zs for x, y in ((0, 0), (32, 0), (0, 32), (32, 32))], np.float32)
    faces = np.array([[4 * i + j for j in face] for i in range(len(zs)) for face in ((0, 1, 2), (1, 3, 2))], np.uint32)
    mesh.set_data(corners, faces, np.tile(np.array([*color, 0.5], np.float32), (len(corners), 1)))
    viewer.add(mesh)
    return mesh


def test_transparency(viewer):
    sheets(viewer, [20], (1, 0, 0))  # the camera is at a higher z, so this one is in front
    sheets(viewer, [10], (0, 1, 0))
    np.testing.assert_allclose(color_at(viewer)[:3], [127.5, 0, 0], atol=2)
    viewer.set_transparency(bv.Transparency.Peeled())
    np.testing.assert_allclose(color_at(viewer)[:3], [127.5, 64, 0], atol=2)
    viewer.set_transparency(bv.Transparency.Peeled(layers=1))
    np.testing.assert_allclose(color_at(viewer)[:3], [127.5, 0, 0], atol=2)
    viewer.set_transparency(bv.Transparency.Weighted())
    red, green, blue, _ = color_at(viewer)
    assert red > green > 0 == blue
    assert abs(red + green - 191) < 3
    viewer.set_transparency(bv.Transparency.InOrder())
    np.testing.assert_allclose(color_at(viewer)[:3], [127.5, 0, 0], atol=2)


@pytest.mark.parametrize('faces', ['few', 'many'])  # tested one by one, or drawn to a texture first
@pytest.mark.parametrize('transparency', [bv.Transparency.Weighted(), bv.Transparency.Peeled()])
@pytest.mark.parametrize('make', ['markers', 'segments', 'mesh', 'sprites', 'image', 'labels'])
def test_clip_regions_and_transparency(viewer, make, transparency, faces):
    def region(x):
        if faces == 'few':
            return bv.ClipRegion.box((x - 8, 8, 8), (x + 8, 24, 24))
        return bv.ClipRegion.sphere((x, 16, 16), 8)

    if make in ('image', 'labels'):
        visual = {'image': bv.Image, 'labels': bv.LabelVolume}[make](viewer, make_levels(), max_tiles=50)
        if make == 'labels':
            visual.set_label_table(bytes([0, 0, 0, 0, 0, 255, 0, 255]))
        viewer.add(visual)
        fill(viewer, visual, 255 if make == 'image' else 1)
    else:
        visual = globals()[make](viewer)
        viewer.add(visual)
    visual.set_opacity(0.5)
    viewer.set_transparency(transparency)
    visual.set_clip_region(region(100))
    assert color_at(viewer)[:3] == [0, 0, 0]
    visual.set_clip_region(region(16))
    assert max(color_at(viewer)[:3]) > 30


def test_more_layers_than_there_can_be_count_as_the_most(viewer):
    sheets(viewer, np.linspace(1, 30, 40), (1, 1, 1))
    for layers in (0, 2**32 - 1):
        viewer.set_transparency(bv.Transparency.Peeled(layers=layers))
        assert color_at(viewer)[0] in ((127, 128) if layers == 0 else (255,))


@pytest.mark.parametrize('transparency', [bv.Transparency.Weighted(), bv.Transparency.Peeled()])
def test_simple_visuals_count_as_opaque(viewer, transparency):
    viewer.set_transparency(transparency)
    sheets(viewer, [20], (1, 0, 0))
    lines = bv.Lines.from_numpy(
        viewer, np.array([[[0, 16.2, 10]], [[32, 16.2, 10]]], np.float32), np.array([[[0, 1, 0]]] * 2, np.float32)
    )
    viewer.add(lines)
    column = viewer.render_to_array()[:, CENTER[1], :3]
    np.testing.assert_allclose(column[column[:, 1].argmax()], [127.5, 127.5, 0], atol=2)


def test_transparencies_compare_by_value():
    assert bv.Transparency.Peeled(layers=4) == bv.Transparency.Peeled() != bv.Transparency.Weighted()
    assert repr(bv.Transparency.Peeled(8)) == 'Transparency.Peeled(layers=8, inner_surfaces=False)'
