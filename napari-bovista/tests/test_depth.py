"""Which of two layers hides the other in 3D."""

import numpy as np
import pytest
from conftest import CANVAS, shoot

import napari_bovista

BLOCK = np.zeros((40, 40, 40), 'f4')
BLOCK[15:25, 8:32, 8:32] = 0.8
FRONT, BEHIND = 38, 2  # of the block, as seen in these tests


@pytest.fixture
def viewer(make_viewer):
    return make_viewer(ndisplay=3)


def add_block(viewer, rendering, blending):
    if rendering == 'labels':
        return viewer.add_labels((BLOCK > 0).astype(int), colormap={1: 'lime', None: 'black'}, opacity=1, blending=blending)
    return viewer.add_image(
        BLOCK, rendering=rendering, iso_threshold=0.4, attenuation=0.05,
        colormap='green', contrast_limits=(0, 1), blending=blending,
    )


def add_point(viewer, z, blending='translucent'):
    return viewer.add_points([[z, 20, 20]], size=8, face_color='red', border_width=0, blending=blending)


def seen(viewer):
    """What's seen in the middle: 'point', 'block', 'both' or 'nothing'."""
    camera = viewer.scene.camera
    camera.angles, camera.center, camera.zoom = (0, 0, 0), (20, 20, 20), 4  # along z
    red, green, blue = shoot(viewer)[CANVAS[0] // 2, CANVAS[1] // 2] > 60
    if green:
        return 'both' if red and not blue else 'block'  # surfaces are white
    return 'point' if red else 'nothing'


@pytest.mark.parametrize('perspective', [0, 45])
@pytest.mark.parametrize('point_first', [False, True])
@pytest.mark.parametrize('blending', ['translucent', 'opaque'])
@pytest.mark.parametrize('rendering', ['labels', 'mip', 'attenuated_mip', 'iso'])
def test_the_nearest_hides_the_other(viewer, rendering, blending, point_first, perspective):
    viewer.scene.camera.perspective = perspective
    for z, expected in ((FRONT, 'point'), (BEHIND, 'block')):
        viewer.layers.clear()
        if point_first:
            add_point(viewer, z)
        add_block(viewer, rendering, blending)
        if not point_first:
            add_point(viewer, z)
        assert seen(viewer) == expected


def test_minip_hides_by_its_lowest_voxel(viewer):
    data = 1 - BLOCK  # dark inside
    for z, expected in ((FRONT, 'point'), (BEHIND, 'block')):
        viewer.layers.clear()
        # 0.2 inside, which these limits make visible
        viewer.add_image(data, rendering='minip', colormap='green', contrast_limits=(-0.3, 0.9), blending='translucent')
        add_point(viewer, z)
        assert seen(viewer) == expected


@pytest.mark.parametrize('z', [FRONT, BEHIND])
@pytest.mark.parametrize('rendering', ['mip', 'iso'])
def test_only_order_matters_without_depth(viewer, rendering, z):
    add_block(viewer, rendering, 'translucent_no_depth')
    add_point(viewer, z)
    assert seen(viewer) == 'point'
    viewer.layers.reverse()
    assert seen(viewer) == 'block'


@pytest.mark.parametrize('point_first', [False, True])
def test_additive_volumes_neither_hide_nor_are_hidden(viewer, point_first):
    for z in (FRONT, BEHIND):
        viewer.layers.clear()
        if point_first:
            add_point(viewer, z)
            add_block(viewer, 'mip', 'additive')
            assert seen(viewer) == 'both'
        else:
            add_block(viewer, 'mip', 'additive')
            add_point(viewer, z)
            assert seen(viewer) == 'point'


# -- volumes that fill space: what's in them is behind some of the volume --


def add_fog(viewer, rendering='translucent', blending='translucent'):
    """Green, and the same everywhere."""
    value = 0.5 if rendering == 'average' else 0.05  # of the light per voxel
    layer = viewer.add_image(
        np.full((40, 40, 40), value, 'f4'), rendering=rendering, colormap='green', contrast_limits=(0, 1), blending=blending
    )
    return layer


def middle(viewer):
    camera = viewer.scene.camera
    camera.angles, camera.center, camera.zoom = (0, 0, 0), (20, 20, 20), 4  # along z
    return shoot(viewer)[CANVAS[0] // 2, CANVAS[1] // 2]


@pytest.mark.parametrize('perspective', [0, 45])
@pytest.mark.parametrize('point_first', [False, True])
@pytest.mark.parametrize('rendering', ['translucent', 'average'])
def test_the_deeper_in_a_volume_the_less_visible(viewer, rendering, point_first, perspective):
    viewer.scene.camera.perspective = perspective
    reds = []
    for z in (60, 30, 20, 10, -20):  # in front, three inside, and behind
        viewer.layers.clear()
        if point_first:
            add_point(viewer, z)
        add_fog(viewer, rendering)
        if not point_first:
            add_point(viewer, z)
        reds.append(middle(viewer)[0])
    assert reds[0] > 250
    assert np.all(np.diff(reds) < -8)
    if rendering == 'average':  # which is opaque
        np.testing.assert_allclose(reds[1:], 255 * np.array([30.5, 20.5, 10.5, 0]) / 40, atol=16)


@pytest.mark.parametrize('blending', ['translucent_no_depth', 'additive'])
def test_volumes_without_depth_stay_in_order(viewer, blending):
    add_fog(viewer, 'average', blending)
    add_point(viewer, -20)
    red, green, _ = middle(viewer)
    assert red > 250 and green < 5
    viewer.layers.reverse()
    red, green, _ = middle(viewer)
    assert green > 100
    assert (red > 250) == (blending == 'additive')


@pytest.mark.parametrize('rendering', ['translucent', 'average'])
def test_invisible_things_in_a_volume_change_nothing(viewer, rendering):
    """What's behind something see-through still shows."""
    add_fog(viewer, rendering)
    alone = middle(viewer)
    point = add_point(viewer, 20)
    point.opacity = 0.004
    np.testing.assert_allclose(middle(viewer), alone, atol=3)
    point.opacity = 0.5
    half = middle(viewer)
    point.opacity = 1
    np.testing.assert_allclose(half, (alone + middle(viewer)) / 2, atol=3)


def test_volumes_with_a_surface_can_be_in_other_volumes(viewer):
    add_fog(viewer, 'average')
    for add in (lambda: add_block(viewer, 'iso', 'translucent'), lambda: add_block(viewer, 'mip', 'translucent')):
        layer = add()
        with_layer = middle(viewer)
        layer.visible = False
        assert np.abs(with_layer - middle(viewer)).max() > 15
        viewer.layers.remove(layer)


def test_a_layer_between_keeps_its_place(viewer):
    """A layer without depth is above the volume before it, and below the one after."""
    add_fog(viewer, 'average')
    above = add_point(viewer, 20, 'translucent_no_depth')
    assert tuple(middle(viewer)) == (255, 0, 0)
    viewer.layers.move(viewer.layers.index(above), 0)
    red, green, _ = middle(viewer)
    assert red < 5 and green > 100


def test_fog_has_no_bands_on_a_slanted_surface(viewer):
    """How much of a volume is in front of something isn't rounded to whole voxels."""
    add_fog(viewer)
    corners = np.array([[5, 0, 0], [5, 40, 0], [35, 0, 40], [35, 40, 40]], float)
    viewer.add_surface(
        (corners, np.array([[0, 1, 2], [1, 3, 2]]), np.ones(4)), colormap='red', shading='none', blending='translucent'
    )
    middle(viewer)
    red = shoot(viewer)[CANVAS[0] // 2, CANVAS[1] // 2 - 60 : CANVAS[1] // 2 + 60, 0]
    steps = np.abs(np.diff(red))
    assert np.ptp(red) > 20
    assert steps.max() <= 5


# -- MIPs with a colormap that has alpha --


def add_see_through(viewer, data, rendering='mip', colormap='green'):
    return viewer.add_image(
        data, rendering=rendering, attenuation=0.05, colormap=napari_bovista.see_through(colormap),
        contrast_limits=(0, 1), blending='translucent',
    )


@pytest.mark.parametrize('rendering', ['mip', 'attenuated_mip'])
@pytest.mark.parametrize('colormap', ['green', 'gray', 'viridis', 'bop orange'])
def test_see_through_mips_look_the_same_over_black(viewer, colormap, rendering):
    data = np.random.default_rng(0).random((20, 20, 20), 'f4')
    layer = add_see_through(viewer, data, rendering, colormap)
    viewer.scene.camera.zoom = 6
    see_through = shoot(viewer)
    layer.colormap = colormap
    np.testing.assert_allclose(see_through, shoot(viewer), atol=3)


@pytest.mark.parametrize('point_first', [False, True])
@pytest.mark.parametrize('rendering', ['mip', 'attenuated_mip'])
def test_only_the_front_of_a_see_through_mip_covers(viewer, rendering, point_first):
    data = np.full((40, 40, 40), 0.1, 'f4')
    data[8:12] = 0.7
    colors = []
    for z in (30, 4):  # the bright part is behind the first, and in front of the second
        viewer.layers.clear()
        if point_first:
            add_point(viewer, z)
        add_see_through(viewer, data, rendering)
        if not point_first:
            add_point(viewer, z)
        colors.append(middle(viewer))
    (red, green, _), (covered_red, covered_green, _) = colors
    assert red > 215 and green < 40
    assert covered_red < 140 and covered_green > 100


@pytest.mark.parametrize('rendering', ['mip', 'attenuated_mip'])
def test_invisible_things_in_a_see_through_mip_change_nothing(viewer, rendering):
    data = np.full((40, 40, 40), 0.4, 'f4')
    data[:10] = 0.6
    data[30:] = 0.5
    add_see_through(viewer, data, rendering)
    alone = middle(viewer)
    add_point(viewer, 20).opacity = 0.004
    np.testing.assert_allclose(middle(viewer), alone, atol=3)


@pytest.mark.parametrize('rendering', ['mip', 'minip', 'average', 'iso'])
def test_colormaps_can_be_transparent(viewer, rendering):
    clear = {'colors': [[0, 0.5, 0, 0.25], [0, 0.5, 0, 0.25]], 'name': 'faint'}
    viewer.add_image(
        np.full((40, 40, 40), 0.5, 'f4'), rendering=rendering, iso_threshold=0.4, contrast_limits=(0, 1), colormap=clear
    )
    faint = middle(viewer)
    viewer.layers[0].colormap = {'colors': [[0, 0.5, 0, 1], [0, 0.5, 0, 1]], 'name': 'full'}
    np.testing.assert_allclose(faint, middle(viewer) / 4, atol=2)


@pytest.mark.parametrize('rendering', ['mip', 'attenuated_mip', 'translucent', 'average'])
def test_rays_that_miss_the_volume_end(viewer, rendering):
    """Along an axis, rays next to the volume used to go on until the GPU gave up."""
    add_see_through(viewer, np.full((48, 48, 48), 0.5, 'f4'), rendering)
    viewer.scene.camera.angles = (0, 0, 0)
    viewer.scene.camera.center = (23.5, 23.5, 23.5)
    for zoom in (40.5 / 24, 41 / 24, 60.5 / 24, 3.1):  # some put the edge right on a pixel's center
        viewer.scene.camera.zoom = zoom
        assert shoot(viewer)[CANVAS[0] // 2, CANVAS[1] // 2, 1] > 100
