"""Points, shapes, vectors, tracks and surfaces."""

import napari
import numpy as np
import pytest
from conftest import canvas_of, set_frame, shoot

SQUARE = np.array([[10, 10], [10, 50], [30, 50], [30, 10]], float)


@pytest.fixture
def viewer(make_viewer):
    viewer = make_viewer()
    viewer.canvas.background_color_override = 'black'
    viewer.add_image(np.zeros((40, 60)), name='frame', visible=False)
    set_frame(viewer)
    return viewer


def pixel(viewer, y, x):
    """Color at a world position, in the fixed frame."""
    return shoot(viewer)[round(y * 5), round(x * 5)].tolist()


def lit(viewer):
    return shoot(viewer).max(axis=-1) > 127


# -- points -----------------------------------------------------------------------
def test_light_on_spherical_points(viewer):
    """It comes from the top right, halfway towards the viewer."""
    viewer.add_points([[20, 30]], size=30, face_color=[0.5, 0.5, 0.5, 1], border_width=0, shading='spherical')
    rows, cols = np.mgrid[:200, :300] + 0.5
    right, up = (cols - 150) / 75, (100 - rows) / 75
    distance = np.hypot(right, up)
    towards = np.sqrt(1 - distance.clip(0, 1) ** 2)
    facing = ((right + up + towards) / 3**0.5).clip(0)
    # where the reflection points at the viewer
    highlight = (2 * facing * towards - 1 / 3**0.5).clip(0) ** 80
    expected = (0.5 * (0.3 + facing) + highlight).clip(0, 1) * 255
    error = np.abs(shoot(viewer) - expected[..., None]).max(axis=-1)
    assert error[distance < 0.95].max() <= 3


def test_points(viewer):
    layer = viewer.add_points(
        [[10, 10], [30, 50]], size=[10, 6], face_color=['red', 'blue'], border_color='lime', border_width=0.2
    )
    assert pixel(viewer, 10, 10) == [255, 0, 0]
    assert pixel(viewer, 10, 15) == [0, 255, 0]  # 2 wide, centered on the outline
    assert pixel(viewer, 10, 17) == [0, 0, 0]
    assert pixel(viewer, 30, 50) == [0, 0, 255]

    layer.border_width_is_relative = False
    layer.border_width = 0
    layer.face_color = 'white'
    assert lit(viewer).sum() == pytest.approx(np.pi * (25**2 + 15**2), rel=0.02)
    layer.symbol = 'square'
    assert lit(viewer).sum() == pytest.approx(50**2 + 30**2, rel=0.05)
    layer.size = 4
    assert lit(viewer).sum() == pytest.approx(2 * 20**2, rel=0.12)


def test_point_size_follows_scale_and_canvas_limits(viewer):
    layer = viewer.add_points([[10, 15]], size=5, scale=(2, 2), face_color='white', border_width=0)
    assert lit(viewer).sum() == pytest.approx(np.pi * 25**2, rel=0.02)
    layer.canvas_size_limits = (2, 20)
    assert lit(viewer).sum() == pytest.approx(np.pi * 10**2, rel=0.05)


def test_every_symbol_draws_differently(viewer):
    from napari.layers.points._points_constants import Symbol

    layer = viewer.add_points([[20, 30]], size=30, face_color='white', border_width=0)
    seen = set()
    for symbol in Symbol:
        layer.symbol = symbol
        image = lit(viewer)
        assert image.any(), symbol
        seen.add(image.tobytes())
    assert len(seen) == len(Symbol)


def test_points_follow_slices(viewer):
    viewer.add_points([[0, 20, 10], [1, 20, 50]], size=4, face_color='white')
    set_frame(viewer)  # new dimensions reset it
    viewer.dims.set_point(0, 0)
    assert pixel(viewer, 20, 10) == [255] * 3
    assert pixel(viewer, 20, 50) == [0] * 3
    viewer.dims.set_point(0, 1)
    assert pixel(viewer, 20, 10) == [0] * 3
    assert pixel(viewer, 20, 50) == [255] * 3
    viewer.dims.set_point(0, 0.5)
    shoot(viewer)


def test_editing_points(viewer):
    layer = viewer.add_points(np.empty((0, 2)), size=4, face_color='white')
    assert not lit(viewer).any()
    layer.add([20, 30])
    layer.selected_data = set()
    assert pixel(viewer, 20, 30) == [255] * 3
    before = shoot(viewer)
    layer.selected_data = {0}
    assert np.any(shoot(viewer) != before)  # outlined
    layer.remove_selected()
    assert not lit(viewer).any()


def test_nearer_points_hide_farther_ones(viewer):
    viewer.dims.ndisplay = 3
    camera = viewer.scene.camera
    viewer.add_points([[0, 0, 0], [10, 0, 0]], size=8, face_color=['red', 'lime'], border_width=0)
    for angles in ((0, 0, 0), (0, 180, 0)):
        camera.angles, camera.center = angles, (5, 0, 0)
        direction = camera.view_direction[0]
        assert abs(direction) == pytest.approx(1)
        expected = [255, 0, 0] if direction > 0 else [0, 255, 0]
        assert shoot(viewer)[100, 150].tolist() == expected


def test_opacity(viewer):
    viewer.add_points([[20, 30]], size=20, face_color='white', border_width=0, opacity=0.5)
    assert pixel(viewer, 20, 30) == pytest.approx([128] * 3, abs=1)


@pytest.mark.parametrize('blending', ['translucent', 'additive', 'opaque', 'minimum', 'multiplicative'])
def test_blending_leaves_the_rest_of_the_canvas(viewer, blending):
    viewer.canvas.background_color_override = (0.2, 0.4, 0.6)
    viewer.add_points([[20, 30]], size=10, face_color='red', border_width=0, blending=blending)
    assert pixel(viewer, 20, 30) == [255, 0, 0]
    assert pixel(viewer, 5, 5) == [51, 102, 153]


# -- shapes -----------------------------------------------------------------------
def test_shapes(viewer):
    layer = viewer.add_shapes([SQUARE], face_color='red', edge_color='blue', edge_width=2, opacity=1)
    assert pixel(viewer, 20, 30) == [255, 0, 0]
    assert pixel(viewer, 10, 30) == [0, 0, 255]
    assert pixel(viewer, 5, 30) == [0, 0, 0]
    layer.face_color = 'lime'
    assert pixel(viewer, 20, 30) == [0, 255, 0]
    layer.selected_data = {0}
    layer.edge_width = 6
    layer.selected_data = set()
    assert pixel(viewer, 12, 30) == [0, 0, 255]


def test_selected_shapes_have_handles(viewer):
    layer = viewer.add_shapes([SQUARE], face_color='red', edge_width=0, opacity=1)
    layer.mode = 'select'
    before = shoot(viewer)
    layer.selected_data = {0}
    after = shoot(viewer)
    assert pixel(viewer, 10, 10) == [255] * 3
    assert np.any(after[50, 60:240] != before[50, 60:240])
    # as big on screen when zoomed in
    size = (after.min(axis=-1) == 255).sum()
    viewer.scene.camera.zoom = 6
    assert (shoot(viewer).min(axis=-1) == 255).sum() == pytest.approx(size, rel=0.3)
    layer.selected_data = set()
    viewer.scene.camera.zoom = 5
    np.testing.assert_array_equal(shoot(viewer), before)


def test_shapes_of_other_slices_are_hidden(viewer):
    planes = [np.insert(SQUARE, 0, z, axis=1) for z in (0, 2)]
    viewer.add_shapes(planes, face_color=['red', 'blue'], opacity=1)
    set_frame(viewer)
    colors = []
    for z in (0, 1, 2):
        viewer.dims.set_point(0, z)
        colors.append(pixel(viewer, 20, 30))
    assert colors == [[255, 0, 0], [0, 0, 0], [0, 0, 255]]


# -- vectors ----------------------------------------------------------------------
@pytest.mark.parametrize('style', ['line', 'triangle', 'arrow'])
def test_vectors(viewer, style):
    layer = viewer.add_vectors(
        [[[20, 10], [0, 20]]], edge_width=4, edge_color='red', vector_style=style, opacity=1
    )
    assert pixel(viewer, 20, 15) == [255, 0, 0]
    assert pixel(viewer, 20, 35) == [0, 0, 0]
    layer.length = 2
    layer.edge_color = 'blue'
    assert pixel(viewer, 20, 35) == [0, 0, 255]


# -- tracks -----------------------------------------------------------------------
def test_tracks(viewer):
    # one track moving right by 5 for every time point
    layer = viewer.add_tracks(
        [[0, t, 20, 5 + 5 * t] for t in range(11)], tail_length=4, tail_width=6, colormap='gray'
    )
    set_frame(viewer)
    layer._track_colors = np.ones((11, 4), np.float32)
    viewer.dims.set_point(0, 6)  # now at x = 35
    row = [pixel(viewer, 20, x)[0] for x in (12, 17, 22, 27, 32, 34, 37, 42)]
    assert row[0] == 0
    assert all(np.diff(row[:6]) >= 0)
    assert row[5] > 200
    assert row[6:] == [0, 0]
    layer.head_length = 2
    assert pixel(viewer, 20, 42)[0] > 0
    layer.display_tail = False
    assert not shoot(viewer).any()


def test_translucent_tracks_dont_overlap_themselves(viewer):
    layer = viewer.add_tracks(
        [[0, t, 10 + 15 * (t % 2), 10 + 10 * t] for t in range(5)], tail_width=10, opacity=0.5, tail_length=300
    )
    layer._track_colors = np.ones((5, 4), np.float32)
    layer.events.color_by()
    viewer.dims.set_point(0, 4)
    image = shoot(viewer)
    assert 100 < image.max() <= 129


def test_graph(viewer):
    data = [[0, 0, 10, 10], [0, 1, 10, 20], [1, 2, 30, 40], [1, 3, 30, 50]]
    layer = viewer.add_tracks(data, graph={1: [0]}, tail_width=4)
    set_frame(viewer)
    viewer.dims.set_point(0, 3)
    assert pixel(viewer, 20, 30)[0] > 100
    layer.display_graph = False
    assert pixel(viewer, 20, 30) == [0, 0, 0]


# -- surfaces ---------------------------------------------------------------------
FACES = np.array([[0, 1, 2], [0, 2, 3]])


def test_surface(viewer):
    values = np.array([0, 1, 1, 0], float)
    layer = viewer.add_surface((SQUARE, FACES, values), colormap='gray', contrast_limits=(0, 1))
    row = shoot(viewer)[100, 55:245, 0]
    np.testing.assert_allclose(row, (np.arange(55, 245) + 0.5 - 50) / 200 * 255, atol=2)
    assert pixel(viewer, 5, 30) == [0, 0, 0]
    layer.contrast_limits = (0, 0.5)
    layer.colormap = 'red'
    assert pixel(viewer, 20, 40) == [255, 0, 0]
    layer.gamma = 0.5
    assert pixel(viewer, 20, 20)[0] == pytest.approx(255 * 0.5**0.5, abs=3)


def test_surface_vertex_colors(viewer):
    colors = np.array([[1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 0]], float)
    viewer.add_surface((SQUARE, FACES), vertex_colors=colors)
    assert pixel(viewer, 20, 11)[0] > 240
    assert pixel(viewer, 20, 49)[2] > 240


def test_textured_surface(viewer):
    texture = np.zeros((2, 2, 3), np.float32)
    texture[0, 0], texture[0, 1], texture[1, 0] = (1, 0, 0), (0, 1, 0), (0, 0, 1)
    texcoords = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    viewer.add_surface((SQUARE, FACES), texture=texture, texcoords=texcoords)
    assert pixel(viewer, 11, 12) == [255, 0, 0]
    assert pixel(viewer, 11, 48) == [0, 255, 0]
    assert pixel(viewer, 29, 12) == [0, 0, 255]
    assert pixel(viewer, 29, 48) == [0, 0, 0]


def test_surface_shading_and_edges(viewer):
    y, x = (g.ravel().astype(float) for g in np.mgrid[:21, :21])
    dome = np.stack([-0.05 * ((y - 10) ** 2 + (x - 10) ** 2), y, x], axis=1)
    i = np.arange(441).reshape(21, 21)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    layer = viewer.add_surface((dome, faces), colormap='gray', contrast_limits=(-100, -99), shading='none')
    viewer.dims.ndisplay = 3
    viewer.scene.camera.center, viewer.scene.camera.zoom = (-5, 10, 10), 5
    viewer.scene.camera.angles = (0, 30, 0)
    flat_color = shoot(viewer)
    assert set(np.unique(flat_color)) == {0, 255}
    tones = {}
    for shading in ('flat', 'smooth'):
        layer.shading = shading
        tones[shading] = shoot(viewer)
        assert len(np.unique(tones[shading])) > 20
    assert np.any(tones['flat'] != tones['smooth'])
    before = shoot(viewer)
    viewer.scene.camera.angles = (0, -30, 0)
    assert np.any(shoot(viewer) != before)

    layer.shading = 'none'
    layer.wireframe.color = 'red'
    layer.wireframe.visible = True
    image = shoot(viewer)
    assert ((image[..., 0] > 200) & (image[..., 1] < 100)).sum() > 500
    layer.wireframe.visible = False
    layer.normals.face.color = 'blue'
    layer.normals.face.visible = True
    image = shoot(viewer)
    assert ((image[..., 2] > 200) & (image[..., 1] < 100)).sum() > 50


@pytest.mark.parametrize('angles', [(0, 0, 0), (20, 50, -30)])
def test_light_on_surfaces(viewer, angles):
    """It's behind the viewer, above and to the right, as in napari, wherever they look from."""
    camera = viewer.scene.camera
    viewer.add_image(np.zeros((9, 9, 9)), visible=False)
    viewer.dims.ndisplay = 3
    camera.angles, camera.center, camera.zoom = angles, (0, 0, 0), 5
    away, up = np.array(camera.view_direction), np.array(camera.up_direction)
    right = np.array(viewer.canvas_to_world((100, 151), (0, 0))) - viewer.canvas_to_world((100, 150), (0, 0))
    right /= np.linalg.norm(right)
    for tilt_up in (-1, 0, 1):
        for tilt_right in (-1, 0, 1):
            normal = -away + tilt_up * up + tilt_right * right
            normal /= np.linalg.norm(normal)
            side = np.cross(normal, up)
            other = np.cross(normal, side)
            corners = 10 * np.array([-side - other, side - other, side + other, -side + other])
            for faces in (FACES, FACES[:, ::-1]):  # both sides are lit
                layer = viewer.add_surface((corners, faces), colormap='gray', contrast_limits=(-2, -1), shading='flat')
                facing = normal @ (up + right - away) / 3**0.5
                assert shoot(viewer)[100, 150] == pytest.approx(255 * (0.25 + 0.7 * max(facing, 0)), abs=2)
                viewer.layers.remove(layer)


@pytest.mark.parametrize('shading', ['flat', 'smooth'])
def test_light_on_stretched_surfaces(viewer, shading):
    """It's the same whether the layer is stretched or its vertices are."""
    y, x = (g.ravel().astype(float) for g in np.mgrid[:21, :21])
    dome = np.stack([-0.05 * ((y - 10) ** 2 + (x - 10) ** 2), y, x], axis=1)
    i = np.arange(441).reshape(21, 21)
    a, b, c, d = (q.ravel() for q in (i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]))
    faces = np.concatenate([np.stack([a, b, c], 1), np.stack([a, c, d], 1)])
    viewer.dims.ndisplay = 3
    scale = np.array([4, 1, 2])
    images = []
    for vertices, layer_scale in ((dome, scale), (dome * scale, (1, 1, 1))):
        layer = viewer.add_surface(
            (vertices, faces), scale=layer_scale, colormap='gray', contrast_limits=(-1000, -999), shading=shading
        )
        viewer.scene.camera.center, viewer.scene.camera.zoom = (-10, 10, 20), 4
        viewer.scene.camera.angles = (0, 30, 0)
        images.append(shoot(viewer))
        viewer.layers.remove(layer)
    assert len(np.unique(images[0])) > 20
    # smooth normals are averages over triangles, whose areas change
    assert np.abs(images[0] - images[1]).max() <= (2 if shading == 'flat' else 12)


# -- all of them --------------------------------------------------------------------
LAYERS = {
    'points': lambda: napari.layers.Points(np.random.default_rng(0).random((20, 4)) * 20),
    'shapes': lambda: napari.layers.Shapes([np.insert(SQUARE, [0, 0], 1, axis=1)]),
    'vectors': lambda: napari.layers.Vectors(np.random.default_rng(0).random((20, 2, 4)) * 20),
    'tracks': lambda: napari.layers.Tracks([[i, t, t, 5 * i, 2 * t] for i in range(3) for t in range(9)]),
    'surface': lambda: napari.layers.Surface(
        (np.insert(SQUARE, [0], 1, axis=1), FACES, np.arange(8.0).reshape(2, 4))
    ),
}


@pytest.mark.parametrize('kind', LAYERS)
def test_changing_dims(viewer, kind, recwarn):
    layer = viewer.add_layer(LAYERS[kind]())
    for ndisplay in (2, 3, 2):
        viewer.dims.ndisplay = ndisplay
        for step in range(3):
            viewer.dims.set_current_step(0, step)
            shoot(viewer)
        viewer.dims.transpose()
        shoot(viewer)
    layer.visible = False
    assert not shoot(viewer).any()
    layer.visible = True
    viewer.layers.remove(layer)
    assert not shoot(viewer).any()
    assert layer not in canvas_of(viewer).layer_to_visual
    layer.refresh()


@pytest.mark.parametrize('kind', LAYERS)
def test_no_leftover_listeners(viewer, kind):
    import gc
    import weakref

    layer = viewer.add_layer(LAYERS[kind]())
    shoot(viewer)
    adapter = weakref.ref(canvas_of(viewer).layer_to_visual[layer])
    viewer.layers.remove(layer)
    shoot(viewer)
    gc.collect()
    assert adapter() is None


def test_tracks_show_nothing_when_they_begin(viewer):
    times = np.arange(4)
    viewer.add_tracks(np.stack([times * 0, times, 10 + times, 10 + 5 * times], axis=1), tail_width=8)
    viewer.dims.set_point(0, 0)
    assert shoot(viewer).max() == 0
    viewer.dims.set_point(0, 2)
    assert shoot(viewer).max() > 30


def test_only_what_changed_is_rebuilt(viewer, monkeypatch):
    from napari.settings import get_settings

    picture = viewer.add_image(np.zeros((40, 60)), units='um')
    points = viewer.add_points([[20, 30]], size=5, units='um', text={'string': 'a'})
    shoot(viewer)
    image, markers = (canvas_of(viewer).layer_to_visual[layer] for layer in (picture, points))
    updates = []
    monkeypatch.setattr(image, '_update_source', lambda: updates.append('image'))
    monkeypatch.setattr(markers, '_update_data', lambda gpu: updates.append('points') or [])

    viewer.add_shapes([[[0, 0], [5, 5]]], units='um')  # has the same units
    shoot(viewer)
    assert updates == []
    points.units = 'nm'
    shoot(viewer)
    assert updates == ['points']

    appearance = get_settings().appearance
    original = appearance.font_size
    try:
        appearance.font_size = 20  # only text may use it
        shoot(viewer)
    finally:
        appearance.font_size = original
    assert updates == ['points', 'points']


@pytest.mark.parametrize('count', [3, 25, 8000])
def test_text_fits_in_a_texture(viewer, count):
    from napari_bovista.text import MAX_ATLAS, make_font, render_strings, text_size

    strings, font = [f'label number {i}' for i in range(count)], make_font(300 if count < 8000 else 20)
    image, sizes, boxes = render_strings(strings, font)
    height, width = image.shape[:2]
    assert max(height, width) <= MAX_ATLAS
    np.testing.assert_allclose(sizes, [text_size(string, font) for string in strings], atol=3)  # as large as ever
    assert boxes.min() >= 0
    assert (boxes[:, :2] + boxes[:, 2:]).max() <= 1
    for left, top, w, h in (boxes[[0, -1]] * [width, height, width, height]).astype(int):
        assert image[top : top + h, left : left + w].max() > 200


def test_large_text_keeps_its_size(viewer, monkeypatch):
    def width_of_text():
        columns = np.flatnonzero(lit(viewer).any(axis=0))
        return columns[-1] - columns[0]

    points = viewer.add_points([[20, 30]], size=0.01, text={'string': {'constant': 'abc'}, 'color': 'white', 'size': 40})
    expected = width_of_text()
    monkeypatch.setattr('napari_bovista.text.MAX_ATLAS', 64)
    points.text.size = 40.01
    canvas_of(viewer).layer_to_visual[points]._visuals._atlases.clear()
    assert abs(width_of_text() - expected) <= 4


def test_unique_edges():
    from napari_bovista.layers.surface import _unique_edges

    faces = np.random.default_rng(0).integers(0, 50, (200, 3))
    pairs = {tuple(sorted(pair)) for a, b, c in faces.tolist() for pair in ((a, b), (b, c), (c, a))}
    assert _unique_edges(faces, 50).tolist() == [list(pair) for pair in sorted(pairs)]
