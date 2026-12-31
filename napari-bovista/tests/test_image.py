import dask.array as da
import numpy as np
import pytest
from conftest import assert_draws, canvas_of, coordinates_under_pixels, image_colors, shoot, wait_until_loaded


@pytest.mark.parametrize('dtype', [bool, 'u1', 'i1', 'u2', 'i2', 'u4', 'f2', 'f4', 'f8'])
def test_dtypes(viewer, rng, dtype):
    data = (rng.random((40, 60)) * 100).astype(dtype)
    layer = viewer.add_image(data)
    assert_draws(viewer, layer, image_colors(layer))


def test_large_values_keep_their_precision(viewer, rng):
    data = 60000 + rng.integers(0, 16, (40, 60)).astype('u2')
    layer = viewer.add_image(data, contrast_limits=(60000, 60015))
    assert_draws(viewer, layer, image_colors(layer))


def test_appearance(viewer, rng):
    layer = viewer.add_image(rng.random((40, 60), dtype='f4'))
    shoot(viewer)
    layer.contrast_limits = (0.2, 0.7)
    assert_draws(viewer, layer, image_colors(layer))
    layer.colormap = 'viridis'
    assert_draws(viewer, layer, image_colors(layer), tolerance=3)
    layer.gamma = 0.6
    assert_draws(viewer, layer, image_colors(layer), tolerance=6)
    layer.opacity = 0.5
    assert_draws(viewer, layer, image_colors(layer), tolerance=6)
    viewer.theme = 'light'
    assert_draws(viewer, layer, image_colors(layer), tolerance=6)


def test_visibility(viewer, rng):
    layer = viewer.add_image(rng.random((40, 60)) + 1, contrast_limits=(0, 1))
    assert shoot(viewer).max() == 255
    layer.visible = False
    assert len(np.unique(shoot(viewer).reshape(-1, 3), axis=0)) == 1
    layer.visible = True
    assert shoot(viewer).max() == 255


@pytest.mark.parametrize(
    'transform',
    [
        {'scale': (2, 0.5)},
        {'translate': (30, -20)},
        {'rotate': 30},
        {'shear': [0.4]},
        {'affine': [[0.9, 0.3, 5], [-0.2, 1.1, 7], [0, 0, 1]], 'scale': (1, 2)},
    ],
    ids=lambda t: next(iter(t)),
)
def test_transforms(viewer, rng, transform):
    layer = viewer.add_image(rng.random((40, 60)), **transform)
    viewer.reset_view()
    assert_draws(viewer, layer, image_colors(layer))


def test_camera(viewer, rng):
    layer = viewer.add_image(rng.random((40, 60)))
    viewer.scene.camera.center = (0, 10, 45)
    viewer.scene.camera.zoom = 11.3
    assert_draws(viewer, layer, image_colors(layer))
    viewer.scene.camera.orientation2d = ('up', 'left')
    assert_draws(viewer, layer, image_colors(layer))


def test_large_image_zoomed_in_and_out(viewer, rng):
    layer = viewer.add_image(rng.random((3000, 5000), dtype='f4'))
    viewer.scene.camera.zoom = 2.3
    viewer.scene.camera.center = (0, 1500, 2600)
    assert_draws(viewer, layer, image_colors(layer))
    # zoomed out, single voxels aren't comparable, but smooth data is
    y, x = np.mgrid[:3000, :5000]
    layer.data = ((y + x) / 8000).astype('f4')
    viewer.reset_view()
    assert_draws(viewer, layer, image_colors(layer), tolerance=3)


def test_slicing(viewer, rng):
    layer = viewer.add_image(rng.random((5, 40, 60)))
    for z in (0, 3, 4, 3):
        viewer.dims.set_point(0, z)
        assert_draws(viewer, layer, image_colors(layer))
    viewer.dims.transpose()
    viewer.reset_view()
    assert_draws(viewer, layer, image_colors(layer))
    viewer.dims.order = (1, 0, 2)
    viewer.reset_view()
    assert_draws(viewer, layer, image_colors(layer))


def test_replacing_and_editing_data(viewer, rng):
    layer = viewer.add_image(rng.random((40, 60)))
    shoot(viewer)
    layer.data[10:20] = 0
    layer.refresh()
    assert_draws(viewer, layer, image_colors(layer))
    layer.data = rng.random((90, 20))
    assert_draws(viewer, layer, image_colors(layer))
    layer.data = rng.integers(0, 200, (90, 20)).astype('u2')
    assert_draws(viewer, layer, image_colors(layer))


def test_additive_channels(viewer, rng):
    a, b = rng.random((2, 40, 60))
    red = viewer.add_image(a, colormap='red', blending='additive', contrast_limits=(0, 1))
    shoot_red = shoot(viewer)
    green = viewer.add_image(b, colormap='green', blending='additive', contrast_limits=(0, 1))
    both = shoot(viewer)
    red.visible = False
    shoot_green = shoot(viewer)
    # the bottom layer replaces the canvas color, so compare where there's data
    inside = shoot_red[..., 1] == 0
    np.testing.assert_allclose(both[inside], (shoot_red + shoot_green)[inside], atol=2)
    assert green.visible


def test_order_and_removal(viewer):
    red = viewer.add_image(np.ones((40, 60)), colormap='red', contrast_limits=(0, 1))
    viewer.add_image(np.ones((40, 60)), colormap='green', contrast_limits=(0, 1))
    center = 100, 150
    assert shoot(viewer)[center].tolist() == [0, 255, 0]
    viewer.layers.move(0, 2)
    assert shoot(viewer)[center].tolist() == [255, 0, 0]
    viewer.layers.remove(red)
    assert shoot(viewer)[center].tolist() == [0, 255, 0]
    viewer.layers.clear()
    assert len(np.unique(shoot(viewer).reshape(-1, 3), axis=0)) == 1
    assert not canvas_of(viewer).layer_to_visual


def pyramid(full, factors):
    return [da.from_array(full[tuple(slice(f // 2, None, f) for f in fs)], chunks=64) for fs in factors]


@pytest.mark.parametrize('factor', [2, 3, 4])
def test_multiscale(qtbot, viewer, rng, factor):
    full = rng.random((3, 1500, 2100), dtype='f4')
    data = pyramid(full, [(1, factor**i, factor**i) for i in range(3)])
    layer = viewer.add_image(data, multiscale=True, contrast_limits=(0, 1))
    viewer.scene.camera.zoom = 1.7
    for z in (1, 2, 1):
        viewer.dims.set_point(0, z)
        wait_until_loaded(qtbot, viewer)
        assert_draws(viewer, layer, image_colors(layer))


def test_multiscale_zoomed_out(qtbot, viewer):
    y, x = np.mgrid[:2000, :3000]
    full = ((y + 2 * x) / 8000).astype('f4')
    data = pyramid(full, [(1, 1), (2, 2), (4, 4), (8, 8)])
    layer = viewer.add_image(data, multiscale=True, contrast_limits=(0, 1))
    wait_until_loaded(qtbot, viewer)
    assert_draws(viewer, layer, image_colors(layer), tolerance=3)


def assert_in_place(qtbot, viewer, layer, size, voxel):
    """The layer's values say how far along x they are. Those drawn may be off by half a ``voxel``, plus rounding."""
    span = 100  # of the values that can be told apart at once
    for start in (0, size // 2, size - span):
        viewer.scene.camera.center = (0, 150, start + span / 2)
        layer.contrast_limits = (start - 10, start + span + 10)
        wait_until_loaded(qtbot, viewer)
        x = coordinates_under_pixels(viewer, layer)[100, :, -1]
        inside = (x > start) & (x < start + span - 1)
        drawn = start - 10 + shoot(viewer)[100, :, 0] / 255 * (span + 20)
        error = (drawn - x)[inside]
        assert inside.sum() > 5
        assert np.abs(error).max() <= voxel / 2 + 1, f'{error.min():.1f} to {error.max():.1f} from {start}'


@pytest.mark.parametrize(('zoom', 'voxel'), [(0.43, 4), (0.23, 8), (0.11, 16)])
def test_coarser_views_of_arrays_are_in_place(qtbot, viewer, zoom, voxel):
    layer = viewer.add_image(np.broadcast_to(np.arange(4100, dtype='f4'), (300, 4100)))
    viewer.scene.camera.zoom = zoom
    assert_in_place(qtbot, viewer, layer, 4100, voxel)


@pytest.mark.parametrize('factor', [2.5, 3, 3.7])
def test_multiscale_with_any_factor(qtbot, viewer, factor):
    sizes = [2000, int(2000 / factor), int(2000 / factor**2)]
    # each voxel has the value in the middle of what it stands for
    levels = [((np.arange(n) + 0.5) * 2000 / n - 0.5).astype('f4') for n in sizes]
    data = [np.broadcast_to(level, (int(300 * n / 2000), n)) for level, n in zip(levels, sizes, strict=True)]
    layer = viewer.add_image(data, multiscale=True)
    for level in (1, 2):
        viewer.scene.camera.zoom = 1.03 / factor**level  # just enough for this level
        assert_in_place(qtbot, viewer, layer, 2000, factor**level)


def test_multiscale_loads_only_what_it_needs(qtbot, viewer, rng):
    loaded = []

    def load(block_info=None):
        loaded.append(block_info[None]['chunk-location'])
        return np.ones(block_info[None]['chunk-shape'], 'f4')

    fine = da.map_blocks(load, chunks=((256,) * 40, (256,) * 40), dtype='f4', meta=np.empty((0, 0), 'f4'))
    viewer.add_image([fine, da.ones((1280, 1280), chunks=256, dtype='f4')], multiscale=True, contrast_limits=(0, 1))
    viewer.scene.camera.zoom = 1
    wait_until_loaded(qtbot, viewer)
    assert 0 < len(set(loaded)) <= 9
    assert len(set(loaded)) == len(loaded)


def test_failing_chunks_dont_break_the_viewer(qtbot, viewer):
    def fail(block):
        raise OSError('disk on fire')

    fine = da.ones((512, 512), chunks=256, dtype='f4').map_blocks(fail, dtype='f4', meta=np.empty((0, 0), 'f4'))
    with pytest.warns(UserWarning, match='disk on fire'):  # which can come at once
        viewer.add_image([fine, da.ones((128, 128), dtype='f4')], multiscale=True, contrast_limits=(0, 1))
        viewer.scene.camera.zoom = 2
        shoot(viewer)
        adapter = next(iter(canvas_of(viewer).layer_to_visual.values()))
        qtbot.waitUntil(lambda: bool(adapter._failed) and all(f.done() for f in adapter._loading.values()))
    assert shoot(viewer)[100, 150].tolist() == [255, 255, 255]  # from the coarse level


def test_failed_chunks_are_tried_again_later(qtbot, viewer):
    fails = [True]

    def load(block):
        if fails[0]:
            raise OSError('timeout')
        return block

    fine = da.ones((2, 100, 100), chunks=100, dtype='f4').map_blocks(load, dtype='f4', meta=np.empty((0,) * 3, 'f4'))
    with pytest.warns(UserWarning, match='timeout'):
        layer = viewer.add_image([fine, da.zeros((2, 50, 50), dtype='f4')], multiscale=True, contrast_limits=(0, 1))
        viewer.dims.set_point(0, 0)
        viewer.scene.camera.zoom = 4
        adapter = canvas_of(viewer).layer_to_visual[layer]
        shoot(viewer)
        qtbot.waitUntil(lambda: bool(adapter._failed) and all(f.done() for f in adapter._loading.values()))
    fails[0] = False
    for z in (1, 0):
        viewer.dims.set_point(0, z)
        wait_until_loaded(qtbot, viewer)
    assert shoot(viewer)[100, 150].tolist() == [255, 255, 255]


def test_moving_within_a_slice_loads_nothing(qtbot, viewer):
    data = np.ones((4, 100, 100), 'f4')
    layer = viewer.add_image([data, data[:, ::2, ::2]], multiscale=True, scale=(5, 1, 1), contrast_limits=(0, 1))
    viewer.add_points(np.zeros((1, 3)))  # has smaller steps
    viewer.dims.set_point(0, 4)
    wait_until_loaded(qtbot, viewer)
    adapter = canvas_of(viewer).layer_to_visual[layer]
    before = adapter._slice_id
    viewer.dims.set_point(0, 6)
    wait_until_loaded(qtbot, viewer)
    assert adapter._slice_id == before
    layer.refresh()  # the data may have changed
    wait_until_loaded(qtbot, viewer)
    assert adapter._slice_id != before


def test_flat_data_is_as_sharp_in_3d(viewer_3d, monkeypatch):
    """Its chunks are smaller there, so more of them are needed."""
    from napari_bovista.layers import scalar_field

    limits = []

    def new_visual(gpu, name, levels, max_chunks, original=scalar_field.new_visual, **kwargs):
        limits.append(max_chunks)
        return original(gpu, name, levels, max_chunks, **kwargs)

    monkeypatch.setattr(scalar_field, 'new_visual', new_visual)
    layer = viewer_3d.add_image(np.zeros((2048, 2048), np.uint8))
    shoot(viewer_3d)
    count = canvas_of(viewer_3d).layer_to_visual[layer]._source.geometry.tile_count
    assert count > 1024
    assert limits == [count]


def test_coarse_data_shows_while_loading(qtbot, viewer):
    from threading import Event

    unblock = Event()

    def slow(block):
        unblock.wait(10)
        return block

    fine = da.ones((512, 512), chunks=256, dtype='f4').map_blocks(slow, dtype='f4', meta=np.empty((0, 0), 'f4'))
    coarse = da.full((128, 128), 0.5, dtype='f4')
    viewer.add_image([fine, coarse], multiscale=True, contrast_limits=(0, 1))
    viewer.scene.camera.zoom = 2
    try:
        qtbot.waitUntil(lambda: shoot(viewer)[100, 150, 0] in (127, 128))
    finally:
        unblock.set()
    wait_until_loaded(qtbot, viewer)
    assert shoot(viewer)[100, 150, 0] == 255


@pytest.mark.parametrize('multiscale', [False, True])
def test_slice_ids_can_run_out(qtbot, viewer, rng, multiscale):
    full = rng.random((4, 300, 300), dtype='f4')
    data = pyramid(full, [(1, 1, 1), (1, 2, 2)]) if multiscale else full
    layer = viewer.add_image(data, multiscale=multiscale, contrast_limits=(0, 1))
    viewer.scene.camera.zoom = 1.7
    shoot(viewer)
    canvas_of(viewer).layer_to_visual[layer]._next_slice_id = 8190
    for z in (1, 2, 3, 1, 0):
        viewer.dims.set_point(0, z)
        shoot(viewer)
        if multiscale:
            wait_until_loaded(qtbot, viewer)
        assert_draws(viewer, layer, image_colors(layer))
