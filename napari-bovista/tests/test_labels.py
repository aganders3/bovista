import dask.array as da
import numpy as np
import pytest
from conftest import assert_draws, canvas_of, shoot, wait_until_loaded
from napari.utils.colormaps import DirectLabelColormap


@pytest.fixture
def labels():
    return np.random.default_rng(0).integers(0, 60, (40, 60))


def label_colors(layer):
    return lambda values: np.asarray(layer.colormap.map(values)).reshape(*values.shape, 4)


@pytest.mark.parametrize('dtype', ['u1', 'i1', 'u2', 'i2', 'u4', 'i4', 'i8'])
def test_dtypes(viewer, labels, dtype):
    layer = viewer.add_labels(labels.astype(dtype))
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)


def test_negative_and_large_values(viewer, labels):
    layer = viewer.add_labels(labels * 100003 - 2000000)
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.data = (labels * 1000 - 20000).astype('i2')
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)


@pytest.mark.parametrize('dtype', ['u1', 'u2', 'i8'])
def test_colors(viewer, labels, dtype):
    layer = viewer.add_labels(labels.astype(dtype), opacity=0.6)
    shoot(viewer)
    layer.new_colormap()
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.selected_label = 7
    layer.show_selected_label = True
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.selected_label = 9
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.show_selected_label = False
    layer.colormap = DirectLabelColormap(
        color_dict={1: 'red', 2: 'blue', 50: 'red', None: (0, 0, 0, 0), 0: 'transparent'}
    )
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.selected_label = 2
    layer.show_selected_label = True
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)


@pytest.mark.parametrize('dtype', ['u1', 'i8'])
def test_painting(viewer, labels, dtype):
    layer = viewer.add_labels(np.stack([labels] * 3).astype(dtype))
    viewer.dims.set_point(0, 1)
    shoot(viewer)
    layer.brush_size = 9
    layer.paint((1, 20, 30), 5)
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.fill((1, 20, 30), 3)
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    layer.undo()
    layer.undo()
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    viewer.dims.set_point(0, 0)
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)


def test_painting_a_large_layer(viewer):
    layer = viewer.add_labels(np.zeros((3000, 4000), 'u1'))
    shoot(viewer)
    layer.brush_size = 400
    layer.paint((1500, 1000), 5)
    red = shoot(viewer)
    layer.refresh()
    np.testing.assert_array_equal(shoot(viewer), red)
    assert len(np.unique(red.reshape(-1, 3), axis=0)) > 1


def test_contour(viewer):
    data = np.zeros((40, 60), int)
    data[10:30, 10:50] = 4
    layer = viewer.add_labels(data, opacity=1)
    layer.contour = 1
    image = shoot(viewer)
    assert image[100, 150].tolist() == [0, 0, 0]
    assert image.max() > 0


def test_more_colors_than_16_bits_hold(viewer):
    pytest.importorskip('numba', reason='napari needs it for this many')
    colors = {i: (i % 256 / 255, i // 256 % 256 / 255, i // 65536, 1) for i in range(1, 70_000)}
    data = np.arange(69_900, 70_000).reshape(10, 10)
    layer = viewer.add_labels(data, colormap=DirectLabelColormap(color_dict=colors | {None: 'black'}))
    assert_draws(viewer, layer, label_colors(layer), tolerance=2)


@pytest.mark.parametrize(('dtype', 'atlas_format'), [('u1', 'r8uint'), ('i2', 'r16uint'), ('i8', 'r8uint')])
def test_labels_take_no_more_memory_than_their_colors_need(viewer, dtype, atlas_format):
    data = np.zeros((40, 60), dtype)
    for options in ({'data': data}, {'data': [data, data[::2, ::2]], 'multiscale': True}):
        layer = viewer.add_labels(**options)
        shoot(viewer)
        assert canvas_of(viewer).layer_to_visual[layer]._source.geometry.atlas_format == atlas_format


@pytest.mark.parametrize('dtype', ['u1', 'i8'])
def test_multiscale(qtbot, viewer, dtype):
    full = np.random.default_rng(0).integers(0, 200, (2, 1000, 1400)).astype(dtype)
    data = [da.from_array(full[:, s // 2 :: s, s // 2 :: s], chunks=128) for s in (1, 2, 4)]
    layer = viewer.add_labels(data, multiscale=True)
    viewer.scene.camera.zoom = 2.3
    for change in (
        lambda: None,
        lambda: viewer.dims.set_point(0, 1),
        layer.new_colormap,
        lambda: setattr(layer, 'show_selected_label', True),
        lambda: setattr(layer, 'selected_label', 30),
    ):
        change()
        wait_until_loaded(qtbot, viewer)
        assert_draws(viewer, layer, label_colors(layer), tolerance=2)
    assert canvas_of(viewer)
