import dask.array as da
import numpy as np
import pytest
from conftest import canvas_of, coordinates_under_pixels, shoot, wait_until_loaded
from scipy.ndimage import map_coordinates


def assert_shows_smoothly(viewer, layer, data, tolerance=1.5):
    """Compare with ``data`` (y, x[, rgb]), in 0..1, interpolated at every pixel."""
    points = coordinates_under_pixels(viewer, layer)[..., -2:]
    size = np.array(data.shape[:2])
    inside = np.all((points > -0.49) & (points < size - 0.51), axis=-1)
    at = np.moveaxis(points, -1, 0)
    channels = np.atleast_3d(data)
    expected = [map_coordinates(channels[..., c], at, order=1, mode='nearest') for c in range(channels.shape[2])]
    error = np.abs(shoot(viewer) - np.stack(expected, axis=-1) * 255).max(axis=-1)[inside]
    assert inside.mean() > 0.2
    assert error.max() <= tolerance, f'{(error > tolerance).mean():.1%} of pixels differ'


def look_at(viewer, center, zoom):
    viewer.scene.camera.center = center
    viewer.scene.camera.zoom = zoom


def test_2d(viewer):
    data = np.random.default_rng(0).random((400, 600), 'f4')
    layer = viewer.add_image(data, contrast_limits=(0, 1), interpolation2d='linear')
    look_at(viewer, (20, 30), 9.3)
    assert_shows_smoothly(viewer, layer, data)
    look_at(viewer, (256, 256), 9.3)  # where four chunks meet
    assert_shows_smoothly(viewer, layer, data)
    look_at(viewer, (399, 599), 9.3)
    assert_shows_smoothly(viewer, layer, data)

    layer.interpolation2d = 'nearest'
    assert len(np.unique(shoot(viewer)[50:55, 100])) < 3
    layer.interpolation2d = 'cubic'  # the closest there is
    assert_shows_smoothly(viewer, layer, data)


def test_rgb(viewer):
    data = np.random.default_rng(0).integers(0, 256, (300, 300, 3), 'u1')
    layer = viewer.add_image(data, interpolation2d='linear')
    look_at(viewer, (256, 256), 7.7)
    assert_shows_smoothly(viewer, layer, data / 255)


def test_transparent_colors_dont_bleed(viewer):
    data = np.zeros((2, 2, 4), 'u1')
    data[:, 0] = 255, 0, 0, 255
    data[:, 1] = 0, 255, 0, 0  # invisible green
    viewer.add_image(data, rgb=True, interpolation2d='linear')
    image = shoot(viewer)
    assert image[..., 1].max() == 0
    assert len(np.unique(image[100, :, 0])) > 50


def test_volumes_are_smooth_by_default(make_viewer):
    viewer = make_viewer(ndisplay=3)
    data = np.random.default_rng(0).random((70, 80, 90), 'f4')  # 2 chunks each way
    layer = viewer.add_image(data, contrast_limits=(0, 1), rendering='minip')
    look_at(viewer, (35, 64, 64), 6.7)
    # rays along z go through the middle of voxels in that direction
    points = np.moveaxis(coordinates_under_pixels(viewer, layer)[..., -2:], -1, 0)
    slices = [map_coordinates(s, points, order=1, mode='nearest') for s in data]
    for rendering, combine in (('minip', np.min), ('mip', np.max), ('average', np.mean)):
        layer.rendering = rendering
        error = np.abs(shoot(viewer)[..., 0] / 255 - combine(slices, axis=0))
        inside = np.all((points > 0) & (points < np.array([79, 89])[:, None, None]), axis=0)
        assert error[inside].max() < (0.03 if rendering == 'average' else 0.01), rendering


def test_labels_stay_sharp(viewer):
    data = np.zeros((9, 9), int)
    data[:, 4:] = 2
    viewer.add_labels(data, opacity=1)
    assert len(np.unique(shoot(viewer)[100], axis=0)) == 2


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_multiscale(qtbot, make_viewer, ndisplay):
    viewer = make_viewer(ndisplay=ndisplay)
    full = np.random.default_rng(0).random((80, 300, 300), 'f4')
    layer = viewer.add_image(
        [da.from_array(full, chunks=64), da.from_array(full[::2, ::2, ::2], chunks=64)],
        multiscale=True, contrast_limits=(0, 1), interpolation2d='linear', interpolation3d='linear', depiction='plane',
    )
    layer.plane.position = (40, 0, 0)
    look_at(viewer, (40, 128, 256), 7.3)
    if ndisplay == 2:
        viewer.dims.set_point(0, 40)
    wait_until_loaded(qtbot, viewer)
    assert canvas_of(viewer).layer_to_visual[layer]._visual.get_stats()[0] > 0
    assert_shows_smoothly(viewer, layer, full[40])
