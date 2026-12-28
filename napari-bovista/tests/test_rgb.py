import dask.array as da
import numpy as np
import pytest
from conftest import assert_draws, canvas_of, shoot, wait_until_loaded
from napari.utils.notifications import notification_manager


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


def test_in_3d(viewer, rng):
    flat = viewer.add_image(np.full((40, 60, 3), (200, 100, 50), 'u1'))
    viewer.dims.ndisplay = 3
    assert shoot(viewer)[100, 150].tolist() == [200, 100, 50]
    viewer.layers.remove(flat)

    with notification_manager:
        layer = viewer.add_image(np.full((5, 40, 60, 3), (200, 100, 50), 'u1'))
        assert shoot(viewer).max() == 0
        messages = [n.message for n in notification_manager.records]
    assert any("can't render RGB volumes" in m for m in messages)
    layer.depiction = 'plane'
    layer.plane.position = (2, 20, 30)
    assert shoot(viewer)[100, 150].tolist() == [200, 100, 50]
    assert canvas_of(viewer)
