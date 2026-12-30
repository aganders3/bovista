"""See-through layers that are behind each other in 3D."""

import gc
import itertools

import numpy as np
import pytest
from conftest import CANVAS, MIDDLE, canvas_of, look_along_z, shoot
from scipy import ndimage

import napari_bovista
from napari_bovista.transparency import _settings, transparency_of

RED, GREEN, BLUE = np.eye(3)
# nearest first: (z, color, opacity)
SHEETS = [(32, RED, 0.5), (20, GREEN, 0.4), (8, BLUE, 0.7)]


@pytest.fixture
def viewer(viewer_3d):
    return viewer_3d


def look(viewer, perspective=0):
    viewer.scene.camera.perspective = perspective
    return look_along_z(viewer)


def add_sheet(viewer, z, color, opacity, blending='translucent', slope=0):
    """A flat surface across the view."""
    corners = np.array([[z - slope, 0, 0], [z - slope, 40, 0], [z + slope, 0, 40], [z + slope, 40, 40]], float)
    return viewer.add_surface(
        (corners, np.array([[0, 1, 2], [1, 3, 2]])), vertex_colors=np.tile([*color, 1], (4, 1)),
        shading='none', opacity=opacity, blending=blending,
    )


def blended(sheets, background=(0, 0, 0)):
    """What these look like, nearest first."""
    result = np.array(background, float)
    for _, color, opacity in reversed(sheets):
        result = color * opacity + result * (1 - opacity)
    return 255 * result


@pytest.mark.parametrize('perspective', [0, 45])
@pytest.mark.parametrize('order', list(itertools.permutations(range(3))))
def test_peeling_is_exact_in_any_order(viewer, order, perspective):
    for i in order:
        add_sheet(viewer, *SHEETS[i])
    napari_bovista.set_transparency(viewer, 'peeled')
    np.testing.assert_allclose(look(viewer, perspective)[MIDDLE], blended(SHEETS), atol=2)


@pytest.mark.parametrize('layers', [1, 2, 3, 32])
def test_only_the_nearest_layers_are_drawn(viewer, layers):
    for sheet in SHEETS:
        add_sheet(viewer, *sheet)
    napari_bovista.set_transparency(viewer, 'peeled', layers=layers)
    np.testing.assert_allclose(look(viewer)[MIDDLE], blended(SHEETS[:layers]), atol=2)


def test_in_order_hides_what_is_drawn_later(viewer):
    """Which is what the others are for."""
    for sheet in SHEETS:
        add_sheet(viewer, *sheet)
    np.testing.assert_allclose(look(viewer)[MIDDLE], blended(SHEETS[:1]), atol=2)
    napari_bovista.set_transparency(viewer, 'peeled')
    look(viewer)
    napari_bovista.set_transparency(viewer, 'in_order')
    np.testing.assert_allclose(look(viewer)[MIDDLE], blended(SHEETS[:1]), atol=2)


@pytest.mark.parametrize('perspective', [0, 45])
def test_weighted_is_the_same_in_any_order(viewer, perspective):
    napari_bovista.set_transparency(viewer, 'weighted')
    for sheet in SHEETS:
        add_sheet(viewer, *sheet)
    seen = look(viewer, perspective)[MIDDLE]
    for _ in range(2):
        viewer.layers.move(0, 3)
        np.testing.assert_allclose(look(viewer, perspective)[MIDDLE], seen, atol=1)
    # it's as opaque as it should be, and all of them show
    covered = 1 - np.prod([1 - opacity for *_, opacity in SHEETS])
    np.testing.assert_allclose(seen.sum(), 255 * covered, atol=3)
    assert seen.min() > 5


@pytest.mark.parametrize('perspective', [0, 45])
def test_what_is_near_weighs_more(viewer, perspective):
    napari_bovista.set_transparency(viewer, 'weighted')
    add_sheet(viewer, 32, RED, 0.5)
    add_sheet(viewer, 8, GREEN, 0.5)
    red, green, _ = look(viewer, perspective)[MIDDLE]
    assert red > 1.5 * green > 0


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
@pytest.mark.parametrize('shading', ['none', 'spherical'])
def test_what_does_not_overlap_looks_the_same(viewer, mode, shading):
    """With soft edges and light too."""
    viewer.add_points(
        [[20, 14, 14], [20, 26, 26]], size=12, face_color=['red', 'white'], border_color='lime', opacity=0.6, shading=shading,
    )
    vertices, faces = np.array([[10, 5, 25], [30, 18, 25], [20, 5, 38]], float), np.array([[0, 1, 2]])
    viewer.add_surface((vertices, faces, np.ones(3)), opacity=0.5, shading='smooth')
    viewer.add_tracks([[0, 0, 20, 32, 2], [0, 1, 20, 38, 9], [0, 2, 20, 32, 15]], blending='translucent', opacity=0.4)
    expected = look(viewer)
    assert (expected.max(axis=-1) > 20).mean() > 0.05
    napari_bovista.set_transparency(viewer, mode)
    np.testing.assert_allclose(look(viewer), expected, atol=2)


def test_text_shows_on_see_through_points(viewer):
    text = {'string': ['III'], 'color': 'blue', 'size': 30}
    viewer.add_points([[20, 20, 20]], size=30, face_color='red', border_width=0, opacity=0.6, text=text)
    expected = look(viewer)
    assert (expected[..., 2] > 100).sum() > 50
    napari_bovista.set_transparency(viewer, 'peeled')
    np.testing.assert_allclose(look(viewer), expected, atol=2)


def test_the_far_side_of_a_see_through_object_shows(viewer):
    corners = np.array(list(itertools.product((10, 30), repeat=3)), float)
    faces = [[0, 1, 3], [0, 3, 2], [4, 5, 7], [4, 7, 6]]  # the front and back of a box
    viewer.add_surface((corners, np.array(faces)), vertex_colors=np.tile([*RED, 1], (8, 1)), shading='none', opacity=0.4)
    napari_bovista.set_transparency(viewer, 'peeled')
    np.testing.assert_allclose(look(viewer)[MIDDLE], [255 * (1 - 0.6**2), 0, 0], atol=2)


@pytest.mark.parametrize('mode', ['in_order', 'weighted', 'peeled'])
def test_opaque_layers_hide_what_is_behind_them(viewer, mode):
    napari_bovista.set_transparency(viewer, mode)
    add_sheet(viewer, 8, BLUE, 0.7)
    add_sheet(viewer, 20, GREEN, 1)
    np.testing.assert_allclose(look(viewer)[MIDDLE], 255 * GREEN, atol=1)
    add_sheet(viewer, 32, RED, 0.5)
    np.testing.assert_allclose(look(viewer)[MIDDLE], [127.5, 127.5, 0], atol=2)
    viewer.layers[1].blending = 'opaque'
    np.testing.assert_allclose(look(viewer)[MIDDLE], [127.5, 127.5, 0], atol=2)


def test_surfaces_that_intersect(viewer):
    add_sheet(viewer, 20, RED, 0.5, slope=10)
    add_sheet(viewer, 20, GREEN, 0.5, slope=-10)
    napari_bovista.set_transparency(viewer, 'peeled')
    picture = look(viewer)
    row, column = MIDDLE
    left, right = picture[row, column - 40], picture[row, column + 40]
    np.testing.assert_allclose(sorted([tuple(left), tuple(right)]), [[64, 128, 0], [128, 64, 0]], atol=2)


def test_one_layer_can_have_many_surfaces(viewer):
    """The points of a layer are sorted too."""
    colors = [[*color, 1] for _, color, _ in SHEETS]
    viewer.add_points([[z, 20, 20] for z, *_ in SHEETS], size=10, face_color=colors, border_width=0, opacity=0.5)
    napari_bovista.set_transparency(viewer, 'peeled')
    np.testing.assert_allclose(look(viewer)[MIDDLE], blended([(z, color, 0.5) for z, color, _ in SHEETS]), atol=2)


@pytest.mark.parametrize('kind', ['labels', 'iso', 'mip', 'attenuated_mip', 'minip', 'plane'])
def test_volumes_are_sorted_too(viewer, kind):
    block = np.zeros((40, 40, 40), 'f4')
    block[15:25] = 1
    if kind == 'labels':
        volume = viewer.add_labels(block.astype(int), colormap={1: 'lime', None: 'black'}, opacity=0.5)
    else:
        green = {'colors': [[0, 1, 0, 1], [0, 1, 0, 1]], 'name': 'flat'}
        volume = viewer.add_image(
            1 - block if kind == 'minip' else block, colormap=green, contrast_limits=(0, 1), iso_threshold=0.5,
            attenuation=0.01, opacity=0.5, blending='translucent',
            **({'depiction': 'plane', 'plane': {'position': (20, 20, 20), 'normal': (1, 0, 0)}} if kind == 'plane'
               else {'rendering': kind}),
        )
    alone = look(viewer)[MIDDLE]
    add_sheet(viewer, 38, RED, 0.5)
    add_sheet(viewer, 2, BLUE, 0.5)
    napari_bovista.set_transparency(viewer, 'peeled')
    for _ in range(3):
        np.testing.assert_allclose(look(viewer)[MIDDLE], [127.5, *(alone[1:] / 2 + [0, 32])] + alone * [0.5, 0, 0], atol=3)
        viewer.layers.move(0, 3)
    volume.visible = False
    np.testing.assert_allclose(look(viewer)[MIDDLE], [127.5, 0, 63.75], atol=2)


def slabs(*depths):
    """Labels, or 1 for the first, in slabs of the volume, from where each starts, nearest first."""
    volume = np.zeros((40, 40, 40), int)
    for start, stop, label in depths:
        volume[start:stop] = label
    return volume


COLORS = {1: 'red', 2: 'lime', 3: 'blue', None: 'black'}


@pytest.mark.parametrize('perspective', [0, 45])
def test_labels_behind_labels(viewer, perspective):
    """Those that touch, that have a gap in between, and with a sheet in the middle of one."""
    labels = viewer.add_labels(slabs((25, 35, 1), (18, 25, 2), (5, 12, 3)), colormap=COLORS, opacity=0.5)
    napari_bovista.set_transparency(viewer, 'peeled', layers=8)
    first = look(viewer, perspective)[MIDDLE].astype(float)
    assert first[0] > 60 > first[1:].max()
    napari_bovista.set_transparency(viewer, 'peeled', layers=8, inner_surfaces=True)
    seen = look(viewer, perspective)[MIDDLE].astype(float)
    # each has the same light on it, up to the angle of the ray
    np.testing.assert_allclose(seen, first[0] * np.array([1, 0.5, 0.25]) + (first[1] * 1.75, *[first[1] * 1.25] * 2), atol=6)
    add_sheet(viewer, 30, (1, 1, 1), 0.5)
    with_sheet = look(viewer, perspective)[MIDDLE].astype(float)
    behind = seen - first
    np.testing.assert_allclose(with_sheet, first + 0.25 * 255 + behind / 2, atol=6)
    labels.opacity = 1
    np.testing.assert_allclose(look(viewer, perspective)[MIDDLE], 2 * first, atol=6)


def test_default_color_has_inner_surfaces(viewer):
    """Labels without a color of their own have index 0."""
    red, clear = (1, 0, 0, 1), (0, 0, 0, 0)
    both = slabs((25, 35, 1), (5, 15, 2))
    seen = []
    for colors in ({1: red, 2: red}, {None: red}, {None: red, 2: red}):
        viewer.layers.clear()
        viewer.add_labels(both, colormap={0: clear, None: clear, **colors}, opacity=0.5)
        napari_bovista.set_transparency(viewer, 'peeled', inner_surfaces=True)
        seen.append(look(viewer)[MIDDLE].astype(float))
    assert seen[0][0] > 100
    # the default color is one label to bovista, but these two don't touch
    np.testing.assert_allclose(seen[1:], [seen[0]] * 2, atol=2)


def test_inner_surfaces_take_layers(viewer):
    viewer.add_labels(slabs((25, 35, 1), (18, 25, 2), (5, 12, 3)), colormap=COLORS, opacity=0.5)
    for layers in (1, 2, 3):
        napari_bovista.set_transparency(viewer, 'peeled', layers=layers, inner_surfaces=True)
        assert ((look(viewer)[MIDDLE] > 25).tolist()) == [i < layers for i in range(3)]


@pytest.mark.parametrize('perspective', [0, 45])
def test_corners_of_voxels_are_not_inner_surfaces(viewer, perspective):
    """A ray can get out of a ball and into it again there."""
    ball = np.linalg.norm(np.stack(np.mgrid[:40, :40, :40], -1) - 20, axis=-1) < 16
    viewer.add_labels(ball.astype(int), colormap=COLORS, opacity=0.5)
    seen = []
    for inner_surfaces in (False, True):
        napari_bovista.set_transparency(viewer, 'peeled', layers=8, inner_surfaces=inner_surfaces)
        look(viewer, perspective)
        viewer.scene.camera.angles = (12, 34, 56)
        seen.append(shoot(viewer).astype(int))
    is_ball = seen[0].max(-1) > 5
    assert is_ball.mean() > 0.1
    assert (abs(seen[0] - seen[1]).max(-1) > 4)[is_ball].mean() < 0.02


def test_isosurfaces_behind_each_other(viewer):
    """One each time a ray gets in, whatever sheets are in between."""
    viewer.add_image(
        (slabs((28, 35, 1), (5, 15, 1)) > 0).astype('f4'), rendering='iso', iso_threshold=0.5, contrast_limits=(0, 1),
        opacity=0.5, blending='translucent',
    )
    napari_bovista.set_transparency(viewer, 'peeled')
    one = look(viewer)[MIDDLE].astype(float)
    napari_bovista.set_transparency(viewer, 'peeled', inner_surfaces=True)
    np.testing.assert_allclose(look(viewer)[MIDDLE], 1.5 * one, atol=4)
    for z in (31, 20):
        add_sheet(viewer, z, (0, 0, 0), 0.5)
    np.testing.assert_allclose(look(viewer)[MIDDLE], (1 + 0.5 / 4) * one, atol=4)


@pytest.mark.parametrize('angles', [(0, 0, 90), (12, 34, 56), (-70, 20, 10)])
@pytest.mark.parametrize('perspective', [0, 45])
def test_inner_surfaces_are_as_if_labels_were_layers(viewer, angles, perspective):
    """None is left out, found twice, or lit differently."""
    rng = np.random.default_rng(3)
    corners = 1 + 10 * np.array(list(itertools.product(range(4), repeat=3))) + rng.integers(0, 4, (64, 3))
    data = np.zeros((40, 40, 40), int)
    for i, (z, y, x) in enumerate(corners[::2]):
        data[z:z + 5, y:y + 5, x:x + 5] = i + 1
    colors = {i + 1: [*color, 1] for i, color in enumerate(rng.random((32, 3)))} | {None: 'black'}
    together = viewer.add_labels(data, colormap=colors, opacity=0.4)
    apart = [viewer.add_labels(np.where(data == i, data, 0), colormap=colors, opacity=0.4, visible=False) for i in range(1, 33)]
    napari_bovista.set_transparency(viewer, 'peeled', layers=8, inner_surfaces=True)
    look(viewer, perspective)
    viewer.scene.camera.angles = angles
    seen = shoot(viewer).astype(int)
    together.visible = False
    for layer in apart:
        layer.visible = True
    napari_bovista.set_transparency(viewer, 'peeled', layers=8)
    look(viewer, perspective)
    viewer.scene.camera.angles = angles
    expected = shoot(viewer).astype(int)
    assert (expected.max(-1) > 20).mean() > 0.1
    # where a ray only just touches a corner, it depends on where the samples are
    differs = abs(seen - expected).max(-1) > 6
    assert differs.mean() < 0.01
    assert not ndimage.binary_erosion(differs, np.ones((3, 3))).any()


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
def test_volumes_in_a_grid(viewer, mode):
    """They share a picture of themselves, unlike those that are behind each other."""
    front = viewer.add_labels(slabs((25, 35, 1)), colormap=COLORS, opacity=0.5)
    back = viewer.add_labels(slabs((5, 15, 2)), colormap=COLORS, opacity=0.5)
    napari_bovista.set_transparency(viewer, mode)
    together = look(viewer)[MIDDLE]
    assert together[0] > together[1] > 20
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.shape = (1, 2)
    halves = look(viewer)[MIDDLE[0], [CANVAS[1] // 4, 3 * CANVAS[1] // 4]].astype(int)
    assert sorted(np.argmax(halves, axis=1)) == [0, 1]
    assert np.sort(halves, axis=1)[:, 1].max() < 40 < halves.max(axis=1).min()
    back.visible = front.visible = False
    assert look(viewer).max() == 0


def add_fog(viewer, value=0.05, rendering='translucent'):
    return viewer.add_image(
        np.full((40, 40, 40), value, 'f4'), rendering=rendering, colormap='gray', contrast_limits=(0, 1),
        blending='translucent',
    )


@pytest.mark.parametrize('fog_first', [False, True])
@pytest.mark.parametrize('rendering', ['translucent', 'average'])
def test_fog_is_between_peeled_layers(viewer, rendering, fog_first):
    """Each surface is covered by what's in front of it, and not just by what's in front of the nearest."""
    sheets = [(29.5, RED, 0.5), (9.5, GREEN, 0.5)]
    napari_bovista.set_transparency(viewer, 'peeled')

    def seen(sheets):
        viewer.layers.clear()
        if fog_first:
            add_fog(viewer, rendering=rendering)
        for sheet in sheets:
            add_sheet(viewer, *sheet)
        if not fog_first:
            add_fog(viewer, rendering=rendering)
        return look(viewer)[MIDDLE].astype(float)

    # As nothing else is red or green but not blue, that's how much of a surface shows.
    (red, blue), (green, other_blue) = seen(sheets[:1])[[0, 2]], seen(sheets[1:])[[1, 2]]
    both = seen(sheets)
    np.testing.assert_allclose(both[0] - both[2], red - blue, atol=3)
    np.testing.assert_allclose(both[1] - both[2], (green - other_blue) / 2, atol=3)


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
@pytest.mark.parametrize('rendering', ['translucent', 'average'])
def test_one_sheet_in_fog_looks_the_same(viewer, mode, rendering):
    add_fog(viewer, rendering=rendering)
    add_sheet(viewer, 20, RED, 0.5)
    expected = look(viewer)
    napari_bovista.set_transparency(viewer, mode)
    np.testing.assert_allclose(look(viewer), expected, atol=3)


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
def test_labels_hide_the_fog_of_a_later_group(viewer, mode):
    viewer.add_labels(slabs((25, 35, 1)), colormap=COLORS, opacity=0.5)
    add_sheet(viewer, 2, BLUE, 0.1, 'translucent_no_depth')  # nothing is sorted past this
    add_fog(viewer)
    expected = look(viewer)
    napari_bovista.set_transparency(viewer, mode)
    np.testing.assert_allclose(look(viewer), expected, atol=2)


def test_invisible_layers_in_see_through_mips_change_nothing(viewer):
    data = np.random.default_rng(0).random((40, 40, 40), 'f4')
    viewer.add_image(
        data, rendering='mip', colormap=napari_bovista.see_through('green'), contrast_limits=(0, 1), blending='translucent',
        interpolation3d='nearest',  # else the highest value depends on where exactly it's sampled
    )
    alone = look(viewer)
    for z in (10, 20, 30):
        add_sheet(viewer, z, RED, 0.004)
    napari_bovista.set_transparency(viewer, 'peeled')
    np.testing.assert_allclose(look(viewer), alone, atol=3)


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
def test_layers_without_depth_keep_their_place(viewer, mode):
    """What's sorted doesn't pass them, and hides what comes after as it does in order."""
    napari_bovista.set_transparency(viewer, mode)
    add_sheet(viewer, 32, RED, 0.5)
    add_sheet(viewer, 2, BLUE, 1, 'translucent_no_depth')
    np.testing.assert_allclose(look(viewer)[MIDDLE], 255 * BLUE, atol=1)
    add_sheet(viewer, 20, GREEN, 0.5)
    np.testing.assert_allclose(look(viewer)[MIDDLE], 255 * BLUE, atol=1)
    viewer.layers[-1].data = (viewer.layers[-1].data[0] + [18, 0, 0], *viewer.layers[-1].data[1:])
    np.testing.assert_allclose(look(viewer)[MIDDLE], [0, 127.5, 127.5], atol=2)


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
def test_grid_mode(viewer, mode):
    napari_bovista.set_transparency(viewer, mode)
    add_sheet(viewer, 20, RED, 0.5)
    add_sheet(viewer, 20, GREEN, 0.5)
    viewer.canvas.grid.enabled = True
    viewer.canvas.grid.shape = (1, 2)
    picture = look(viewer)
    halves = picture[MIDDLE[0], [CANVAS[1] // 4, 3 * CANVAS[1] // 4]]
    np.testing.assert_allclose(sorted(map(tuple, halves)), [[0, 128, 0], [128, 0, 0]], atol=2)


@pytest.mark.parametrize('mode', ['weighted', 'peeled'])
def test_the_canvas_can_change_size(viewer, mode):
    napari_bovista.set_transparency(viewer, mode)
    add_sheet(viewer, 20, RED, 0.5)
    look(viewer)
    canvas_of(viewer).size = (120, 160)
    np.testing.assert_allclose(shoot(viewer)[60, 80], [127.5, 0, 0], atol=2)


def test_2d_is_in_order(viewer):
    for sheet in SHEETS:
        add_sheet(viewer, *sheet)
    viewer.dims.ndisplay = 2
    expected = shoot(viewer)
    napari_bovista.set_transparency(viewer, 'peeled')
    np.testing.assert_array_equal(shoot(viewer), expected)


def test_mistakes(viewer):
    with pytest.raises(ValueError, match='mode must be'):
        napari_bovista.set_transparency(viewer, 'sorted')
    with pytest.raises(ValueError, match='only'):
        napari_bovista.set_transparency(viewer, 'weighted', layers=3)
    with pytest.raises(ValueError, match='only'):
        napari_bovista.set_transparency(viewer, 'in_order', inner_surfaces=True)
    for layers in (0, 33):
        with pytest.raises(ValueError, match='from 1 to 32'):
            napari_bovista.set_transparency(viewer, 'peeled', layers=layers)


def test_settings_go_with_the_viewer():
    from napari.components import ViewerModel

    viewer, other = ViewerModel(), ViewerModel()
    napari_bovista.set_transparency(viewer, 'weighted')
    napari_bovista.set_transparency(other, 'peeled', layers=2)
    keys = id(viewer), id(other)
    assert [_settings[key].describe() for key in keys] == [{'mode': 'weighted'}, {'mode': 'peeled', 'layers': 2, 'inner_surfaces': False}]
    del viewer, other
    gc.collect()
    assert not set(keys) & set(_settings)


# -- the menu in napari's window -------------------------------------------------
def transparency_actions(viewer):
    """By title, with their checkmarks up to date."""
    menus = {action.text().replace('&', ''): action.menu() for action in viewer.window.view_menu.actions()}
    menu = menus['Blend Translucent Layers (Bovista)']
    viewer.window.view_menu.aboutToShow.emit()
    menu.aboutToShow.emit()
    return {action.text(): action for action in menu.actions()}


def checked(viewer):
    return [title for title, action in transparency_actions(viewer).items() if action.isChecked()]


def test_menu(viewer):
    setting = transparency_of(viewer)
    assert checked(viewer) == ['In Layer Order']
    for title, expected in {
        'Weighted Average (Approximate)': {'mode': 'weighted'},
        'Sorted, Nearest 8 Surfaces': {'mode': 'peeled', 'layers': 8, 'inner_surfaces': False},
        'In Layer Order': {'mode': 'in_order'},
    }.items():
        transparency_actions(viewer)[title].trigger()
        assert setting.describe() == expected
        assert checked(viewer) == [title]


def test_menu_shows_what_python_sets(viewer):
    napari_bovista.set_transparency(viewer, 'peeled', layers=4)
    assert checked(viewer) == ['Sorted, Nearest 4 Surfaces']
    napari_bovista.set_transparency(viewer, 'peeled', layers=5)
    assert checked(viewer) == ['Sorted, Other Number…']


def test_menu_for_inner_surfaces(viewer):
    title = 'Also Sort Surfaces Inside Labels'
    transparency_actions(viewer)[title].trigger()
    assert checked(viewer) == ['Sorted, Nearest 4 Surfaces', title]
    transparency_actions(viewer)['Sorted, Nearest 8 Surfaces'].trigger()
    assert transparency_of(viewer).describe() == {'mode': 'peeled', 'layers': 8, 'inner_surfaces': True}
    transparency_actions(viewer)[title].trigger()
    assert checked(viewer) == ['Sorted, Nearest 8 Surfaces']
    transparency_actions(viewer)[title].trigger()
    transparency_actions(viewer)['In Layer Order'].trigger()
    assert checked(viewer) == ['In Layer Order']


@pytest.mark.parametrize(('answer', 'expected'), [
    ((7, True), {'mode': 'peeled', 'layers': 7, 'inner_surfaces': False}), ((7, False), {'mode': 'in_order'}),
])
def test_menu_asks_for_other_numbers(viewer, monkeypatch, answer, expected):
    monkeypatch.setattr('napari_bovista.menu.QInputDialog.getInt', lambda *args: answer)
    transparency_actions(viewer)['Sorted, Other Number…'].trigger()
    assert transparency_of(viewer).describe() == expected


def test_menu_is_only_there_while_installed(make_viewer):
    def titles(viewer):
        return [action.text().replace('&', '') for action in viewer.window.view_menu.actions()]

    first, second = make_viewer(), make_viewer()
    assert titles(first).count('Blend Translucent Layers (Bovista)') == titles(second).count('Blend Translucent Layers (Bovista)') == 1
    napari_bovista.uninstall()
    assert 'Blend Translucent Layers (Bovista)' not in titles(first)
    napari_bovista.install()
    assert titles(make_viewer()).count('Blend Translucent Layers (Bovista)') == 1
