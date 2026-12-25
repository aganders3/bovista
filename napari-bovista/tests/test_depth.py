"""Which of two layers hides the other in 3D."""

import numpy as np
import pytest
from conftest import CANVAS, shoot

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
