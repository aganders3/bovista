import dask.array as da
import numpy as np
import pytest
from conftest import assert_draws, shoot, wait_until_loaded


def rgb_colors(layer):
    """Colors of (y, x) positions encoded by ``positions``."""
    data = np.asarray(layer.data[0] if layer.multiscale else layer.data)
    scale = {'u': np.iinfo(data.dtype).max if data.dtype.kind == 'u' else 1}.get(data.dtype.kind, 1)
    rgba = np.ones((*data.shape[:-1], 4))
    rgba[..., : data.shape[-1]] = np.clip(data / scale, 0, 1)
    return rgba


def assert_draws_rgb(viewer, layer, tolerance=2):
    rgba = rgb_colors(layer)

    class Positions:  # stands in for the layer, with an index per voxel as data
        multiscale = False
        data = np.arange(np.prod(rgba.shape[:-1])).reshape(rgba.shape[:-1])
        opacity = layer.opacity
        _transforms = layer._transforms
        _slice_input = layer._slice_input

    assert_draws(viewer, Positions, lambda i: rgba.reshape(-1, 4)[i], tolerance)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize('dtype', ['u1', 'u2', 'f4', 'f8'])
@pytest.mark.parametrize('channels', [3, 4])
def test_dtypes(viewer, rng, dtype, channels):
    data = rng.random((40, 60, channels))
    if dtype[0] == 'u':
        data = data * np.iinfo(dtype).max
    layer = viewer.add_image(data.astype(dtype), rgb=True)
    assert_draws_rgb(viewer, layer)
    layer.opacity = 0.5
    assert_draws_rgb(viewer, layer)


def test_every_channel_value_is_exact(viewer):
    ramp = np.arange(256, dtype='u1')
    data = np.stack([np.stack([ramp, ramp[::-1], np.roll(ramp, 99)], -1)] * 40)
    layer = viewer.add_image(data)
    viewer.scene.camera.zoom = 1
    assert_draws_rgb(viewer, layer, tolerance=0.01)


def test_slicing_and_editing(viewer, rng):
    layer = viewer.add_image(rng.integers(0, 256, (3, 300, 400, 3)).astype('u1'), scale=(1, 2, 1))
    viewer.reset_view()
    for z in (0, 2):
        viewer.dims.set_point(0, z)
        viewer.scene.camera.zoom = 1.3
        assert_draws_rgb(viewer, layer)
    layer.data[2] = 7
    layer.refresh()
    assert_draws_rgb(viewer, layer)
    viewer.dims.order = (1, 0, 2)
    viewer.reset_view()
    viewer.scene.camera.zoom = 1.3
    assert_draws_rgb(viewer, layer)


def test_multiscale(qtbot, viewer, rng):
    full = rng.integers(0, 256, (1000, 1400, 3)).astype('u1')
    data = [da.from_array(full[s // 2 :: s, s // 2 :: s], chunks=(128, 128, 3)) for s in (1, 2, 4)]
    layer = viewer.add_image(data, multiscale=True)
    viewer.scene.camera.zoom = 2.3
    wait_until_loaded(qtbot, viewer)
    assert_draws_rgb(viewer, layer)


def test_contrast_limits_and_gamma_apply_to_each_channel(viewer, rng):
    data = rng.random((40, 60, 4), 'f4') * 3  # brighter than usual
    data[..., 3] = 1
    layer = viewer.add_image(data, rgb=True, contrast_limits=(0.5, 2.5), gamma=0.6)
    expected = data.copy()
    expected[..., :3] = ((data[..., :3] - 0.5) / 2).clip(0, 1) ** 0.6
    shown = viewer.add_image(expected, rgb=True, contrast_limits=(0, 1), visible=False)
    picture = shoot(viewer)
    layer.visible, shown.visible = False, True
    assert np.abs(picture - shoot(viewer)).max() <= 2
    assert_draws_rgb(viewer, shown)


def test_flat_and_plane_in_3d(viewer):
    flat = viewer.add_image(np.full((40, 60, 3), (200, 100, 50), 'u1'))
    viewer.dims.ndisplay = 3
    assert shoot(viewer)[100, 150].tolist() == [200, 100, 50]
    viewer.layers.remove(flat)
    layer = viewer.add_image(np.full((5, 40, 60, 3), (200, 100, 50), 'u1'), depiction='plane')
    layer.plane.position = (2, 20, 30)
    assert shoot(viewer)[100, 150].tolist() == [200, 100, 50]


MODES = ('mip', 'minip', 'average', 'attenuated_mip', 'translucent', 'iso')


@pytest.fixture
def viewer_3d(make_viewer):
    return make_viewer(ndisplay=3)


def look(viewer):
    viewer.scene.camera.angles = (10, 25, 15)
    viewer.scene.camera.zoom = 3


@pytest.mark.parametrize('interpolation', ['nearest', 'linear'])
@pytest.mark.parametrize('dtype', ['u1', 'u2', 'f4'])
def test_gray_volumes_look_like_ones_without_channels(viewer_3d, rng, dtype, interpolation):
    top = {'u1': 255, 'u2': 65535, 'f4': 1}[dtype]
    values = (rng.random((30, 70, 80)) * top).astype(dtype)
    values[:, 20:40] = 0
    options = {
        'contrast_limits': (0.2 * top, 0.9 * top), 'gamma': 0.8, 'iso_threshold': 0.5 * top,
        'attenuation': 0.02, 'interpolation3d': interpolation,
    }
    for mode in set(MODES) - {'iso'}:  # colors of surfaces are those of the voxels next to them
        pictures = []
        for data, rgb in ((values, False), (np.stack([values] * 3, -1), True)):
            viewer_3d.layers.clear()
            viewer_3d.add_image(data, rgb=rgb, rendering=mode, **options)
            look(viewer_3d)
            pictures.append(shoot(viewer_3d))
        assert pictures[0].max() > 40
        difference = np.abs(pictures[0] - pictures[1]).max(axis=-1)
        assert (difference > 4).mean() < 2e-3, mode


@pytest.mark.parametrize('dtype', ['u1', 'f4'])
def test_projections_show_whole_voxels(viewer_3d, dtype):
    """Not a mix of the brightest red, green and blue along the ray."""
    scale = 1 if dtype == 'u1' else 255
    data = np.zeros((3, 40, 60, 3), dtype)
    data[0], data[1], data[2] = [np.array(c) / scale for c in ((250, 0, 0), (0, 200, 0), (0, 0, 255))]
    layer = viewer_3d.add_image(data, rgb=True, contrast_limits=(0, 255 / scale), interpolation3d='nearest')
    viewer_3d.scene.camera.angles = (0, 0, 0)  # along z
    centre = lambda: shoot(viewer_3d)[100, 150]  # noqa: E731
    assert centre() == pytest.approx([0, 200, 0], abs=1)  # the highest luminance
    layer.rendering = 'minip'
    assert centre() == pytest.approx([0, 0, 255], abs=1)
    layer.rendering = 'average'
    assert centre() == pytest.approx([83, 67, 85], abs=2)


def test_alpha_is_opacity(viewer_3d):
    data = np.zeros((40, 40, 60, 4), 'u1')
    data[...] = (255, 255, 255, 0)  # clear, whatever its color
    layer = viewer_3d.add_image(data, rgb=True, rendering='translucent')
    look(viewer_3d)
    assert shoot(viewer_3d).max() == 0
    layer.rendering = 'mip'
    assert shoot(viewer_3d).max() == 0

    data[...] = 0
    data[5:35, 5:35, 5:55] = (0, 0, 0, 255)  # black, but hides what's behind
    data[15:25, 15:25, 15:45] = (255, 0, 0, 255)
    viewer_3d.layers.clear()
    viewer_3d.add_image(np.full_like(data, 128), rgb=True)
    layer = viewer_3d.add_image(data, rgb=True, rendering='translucent', interpolation3d='nearest')
    viewer_3d.scene.camera.angles = (0, 0, 90)
    assert shoot(viewer_3d)[100, 150].max() <= 1
    data[:, :, :, 3] //= 16
    layer.refresh()
    assert shoot(viewer_3d)[100, 150, 0] > 40


def test_iso(viewer_3d):
    data = np.zeros((40, 40, 60, 3), 'u1')
    data[10:30, 10:30, 10:50] = (30, 200, 60)
    viewer_3d.add_image(data, rendering='iso', iso_threshold=80)
    viewer_3d.scene.camera.angles = (0, 0, 90)
    picture = shoot(viewer_3d)
    assert picture[5, 5].max() == 0
    # lit from the front: nine tenths of its color, and a white highlight
    assert picture[100, 150] == pytest.approx([103, 255, 130], abs=2)
