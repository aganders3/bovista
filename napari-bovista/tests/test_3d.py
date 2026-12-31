import dask.array as da
import numpy as np
import pytest
from conftest import (
    canvas_of,
    data_under_pixels,
    image_colors,
    look_at_middle,
    shoot,
    wait_until_loaded,
)
from napari.utils import Colormap


@pytest.fixture
def viewer(viewer_3d):
    return viewer_3d


# Volumes are smooth by default; most tests here compare them voxel by voxel.
NEAREST = {'interpolation3d': 'nearest'}


@pytest.fixture
def volume():
    return np.random.default_rng(0).random((20, 40, 60), dtype='f4')


def assert_shows_projection(viewer, layer, projection, tolerance=2.0):
    """The unrotated view shows ``projection`` (y, x)."""
    index, clear = data_under_pixels(viewer, layer)
    y, x = index[..., 1], index[..., 2]
    inside = (y >= 0) & (x >= 0) & (y < projection.shape[0]) & (x < projection.shape[1])
    colors = image_colors(layer)(projection[y.clip(0, projection.shape[0] - 1), x.clip(0, projection.shape[1] - 1)])
    # with translucent blending, rays that stay below the contrast limits show nothing
    inside &= projection[y.clip(0, projection.shape[0] - 1), x.clip(0, projection.shape[1] - 1)] > layer.contrast_limits[0]
    expected = np.where(inside[..., None], colors[..., :3], 0) * 255
    error = np.abs(shoot(viewer) - expected).max(axis=-1)[clear]
    assert error.max() <= tolerance, f'{(error > tolerance).mean():.1%} of pixels differ'


@pytest.mark.parametrize('dtype', ['u1', 'u2', 'f4'])
def test_mip(viewer, volume, dtype):
    layer = viewer.add_image((volume**8 * 200).astype(dtype), **NEAREST)
    assert_shows_projection(viewer, layer, layer.data.max(axis=0))
    # not a value of the data: whether that shows depends on how the GPU rounds
    layer.contrast_limits = (50.5, 150)
    assert_shows_projection(viewer, layer, layer.data.max(axis=0))
    layer.colormap = 'viridis'
    assert_shows_projection(viewer, layer, layer.data.max(axis=0), tolerance=4)


def test_minip_and_average(viewer, volume):
    layer = viewer.add_image(volume, rendering='minip', contrast_limits=(0, 1), **NEAREST)
    assert_shows_projection(viewer, layer, volume.min(axis=0))
    layer.rendering = 'average'
    assert_shows_projection(viewer, layer, volume.mean(axis=0), tolerance=12)


def test_transform_and_slicing(viewer, volume):
    layer = viewer.add_image(np.stack([volume**8, volume**4]), scale=(1, 3, 1, 1), translate=(0, 5, 6, 7), **NEAREST)
    viewer.reset_view()
    for t in (0, 1, 0):
        viewer.dims.set_point(0, t)
        index, _ = data_under_pixels(viewer, layer)
        y, x = index[100, 150, 2:]
        assert abs(shoot(viewer)[100, 150, 0] / 255 - layer.data[t].max(axis=0)[y, x]) < 0.02


@pytest.mark.parametrize('perspective', [0, 45])
@pytest.mark.parametrize('angles', [(0, 0, 0), (20, 50, -30), (90, 0, 0), (0, 180, 45)])
def test_projection_matches_picking(viewer, angles, perspective):
    """A single bright voxel shows up where napari's model puts it."""
    data = np.zeros((41, 41, 41), 'u1')
    data[30, 12, 25] = 255
    viewer.add_image(data, **NEAREST)
    viewer.scene.camera.angles = angles
    viewer.scene.camera.perspective = perspective
    image = shoot(viewer)[..., 0]
    assert image.max() == 255
    rows, cols = np.nonzero(image > 128)
    # the view ray through the middle of the bright spot passes through the voxel
    canvas = canvas_of(viewer)
    spot = cols.mean() + 0.5, rows.mean() + 0.5
    near = np.array(viewer.canvas_to_world(spot[::-1], (0, 0)))
    ray = canvas._view_direction_at(np.array(spot), canvas._viewbox_at(spot))
    offset = np.array([30, 12, 25]) - near
    assert np.linalg.norm(np.cross(offset, ray)) < 0.4


def test_iso_and_translucent_draw_something(viewer):
    z, y, x = np.mgrid[-20:21, -20:21, -20:21]
    ball = np.exp(-(z**2 + y**2 + x**2) / 100).astype('f4')
    layer = viewer.add_image(ball, colormap='red')
    for rendering in ('iso', 'translucent', 'additive', 'attenuated_mip'):
        layer.rendering = rendering
        image = shoot(viewer)
        assert image[100, 150, 0] > 40, rendering
        assert image[100, 150, 1:].max() <= 80, rendering  # highlights
        assert image[5, 5].max() == 0, rendering


@pytest.mark.parametrize('angles', [(0, 0, 0), (20, 50, -30)])
def test_light_on_isosurfaces(viewer, angles):
    """It comes from the viewer, so a ball gets darker towards its edge, on all sides alike."""
    z, y, x = np.mgrid[-20:21, -20:21, -20:21]
    ball = np.exp(-(z**2 + y**2 + x**2) / 200).astype('f4')
    radius = 14
    red = Colormap([[1, 0, 0, 1], [1, 0, 0, 1]])
    viewer.add_image(
        ball, rendering='iso', iso_threshold=np.exp(-(radius**2) / 200), contrast_limits=(0, 1), colormap=red
    )
    image = look_at_middle(viewer, angles)
    rows, cols = np.mgrid[:200, :300] + 0.5
    distance = np.hypot(rows - 100, cols - 150) / 4 / radius
    facing = np.sqrt(1 - distance.clip(0, 1) ** 2)  # cosine between the surface's normal and the light
    highlight = 0.3 * (2 * facing**2 - 1).clip(0) ** 32
    expected = np.stack([0.2 + 0.7 * facing + highlight, highlight, highlight], axis=-1).clip(0, 1) * 255
    error = np.abs(image - expected).max(axis=-1)
    assert error[distance < 0.85].max() < 8
    assert not image[distance > 1.05].any()


def test_plane(viewer, volume):
    layer = viewer.add_image(volume, depiction='plane', contrast_limits=(0, 1), **NEAREST)
    layer.plane.position = (7, 20, 30)
    layer.plane.normal = (1, 0, 0)
    assert_shows_projection(viewer, layer, volume[7])
    layer.plane.position = (12, 20, 30)
    assert_shows_projection(viewer, layer, volume[12])


@pytest.mark.parametrize('dtype', ['u1', 'i8'])
def test_labels(viewer, dtype):
    data = np.zeros((20, 40, 60), dtype)
    data[5:15, 5:35, 5:30] = 3
    data[5:15, 5:35, 30:55] = 4
    layer = viewer.add_labels(data, opacity=1)
    image = shoot(viewer)
    for column, label in ((110, 3), (190, 4)):
        color = np.asarray(layer.colormap.map(label))[:3]
        drawn = image[100, column] / 255
        # shaded, but the same hue
        np.testing.assert_allclose(drawn / drawn.max(), color / color.max(), atol=0.1)
    assert image[2, 2].max() == 0


def test_switching_ndisplay(viewer, volume):
    layer = viewer.add_image(volume, **NEAREST)
    for ndisplay in (2, 3, 2, 3):
        viewer.dims.ndisplay = ndisplay
        assert shoot(viewer).max() > 100
    assert_shows_projection(viewer, layer, volume.max(axis=0))


@pytest.mark.parametrize('factor', [2, 3])
def test_multiscale(qtbot, viewer, factor):
    full = (np.random.default_rng(0).random((90, 200, 210)) ** 8 * 255).astype('u1')
    s = slice(factor // 2, None, factor)
    layer = viewer.add_image(
        [da.from_array(full, chunks=64), da.from_array(full[s, s, s], chunks=64)],
        multiscale=True,
        contrast_limits=(0, 255),
        **NEAREST,
    )
    viewer.scene.camera.zoom = 1.3
    wait_until_loaded(qtbot, viewer)
    assert_shows_projection(viewer, layer, full.max(axis=0))
