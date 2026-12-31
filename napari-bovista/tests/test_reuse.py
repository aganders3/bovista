"""Chunks are only sent again if they changed."""

import dask.array as da
import numpy as np
import pytest
from conftest import canvas_of, shoot, wait_until_loaded


def moves(layer):
    n = layer.ndim
    yield lambda: setattr(layer, 'translate', [3] * n)
    yield lambda: setattr(layer, 'scale', [1.1] * n)
    yield lambda: setattr(layer, 'shear', [0.1] * (n * (n - 1) // 2))
    yield lambda: setattr(layer, 'affine', np.diag([1.05] * n + [1]))
    yield lambda: setattr(layer, 'visible', False)
    yield lambda: setattr(layer, 'visible', True)


@pytest.fixture
def sent(monkeypatch):
    """The chunks that image and labels layers sent."""
    from napari_bovista.layers.scalar_field import BovistaScalarFieldLayer

    keys = []
    push = BovistaScalarFieldLayer._push
    monkeypatch.setattr(
        BovistaScalarFieldLayer, '_push', lambda self, *args: keys.append(args[-1]) or push(self, *args)
    )
    return keys


def fresh(viewer, layer):
    """The picture when everything is sent again."""
    adapter = canvas_of(viewer).layer_to_visual[layer]
    adapter._visual_key = None
    return shoot(viewer)


@pytest.mark.parametrize('kind', ['image', 'labels'])
@pytest.mark.parametrize('ndisplay', [2, 3])
def test_moving_sends_nothing(make_viewer, rng, sent, kind, ndisplay):
    viewer = make_viewer(ndisplay=ndisplay)
    data = rng.integers(0, 9, (40,) * ndisplay, np.uint8)
    layer = getattr(viewer, f'add_{kind}')(data)
    shoot(viewer)
    for move in moves(layer):
        sent.clear()
        move()
        picture = shoot(viewer)
        assert not sent
        if layer.visible:
            np.testing.assert_array_equal(picture, fresh(viewer, layer))


def test_edits_are_sent_whatever_else_happens(viewer, rng, sent):
    data = rng.random((40, 60), np.float32)
    layer = viewer.add_image(data, contrast_limits=(0, 1))
    shoot(viewer)

    def while_hidden():
        layer.visible = False
        layer.data[:20] = 1
        layer.refresh()  # does nothing
        shoot(viewer)
        layer.visible = True

    def while_moving():
        layer.data[20:] = 1
        layer.translate = (1, 1)

    def one_voxel():
        layer.data[30, 30] = 0
        layer.refresh()

    for edit in (while_hidden, while_moving, one_voxel):
        sent.clear()
        edit()
        picture = shoot(viewer)
        assert sent
        np.testing.assert_array_equal(picture, fresh(viewer, layer))


def test_strokes_are_sent_once_per_frame(viewer, sent):
    layer = viewer.add_labels(np.zeros((600, 600), np.uint8))
    shoot(viewer)
    sent.clear()
    layer.brush_size = 20
    for i in range(10):
        layer.paint((300 + i, 300), 1 + i % 2)
    picture = shoot(viewer)
    assert 0 < len(sent) == len(set(sent))
    np.testing.assert_array_equal(picture, fresh(viewer, layer))
    # and those just before a move aren't lost
    layer.paint((100, 100), 2)
    layer.translate = (5, 5)
    np.testing.assert_array_equal(shoot(viewer), fresh(viewer, layer))


def test_moving_loads_nothing_again(qtbot, viewer_3d, sent):
    levels = [da.full((n,) * 3, 100, 'u1', chunks=32) for n in (64, 32)]
    layer = viewer_3d.add_image(levels, multiscale=True)
    shoot(viewer_3d)
    wait_until_loaded(qtbot, viewer_3d)
    keys = set(sent)
    for move in moves(layer):
        sent.clear()
        move()
        shoot(viewer_3d)
        wait_until_loaded(qtbot, viewer_3d)
        assert not keys & set(sent)  # other levels may be
        keys |= set(sent)
    sent.clear()
    layer.translate = (1, 1, 1)
    layer.refresh()
    shoot(viewer_3d)
    wait_until_loaded(qtbot, viewer_3d)
    assert sent


def test_arrays_edited_while_hidden_are_loaded_again(qtbot, viewer_3d):
    levels = [np.zeros((n,) * 3, 'u1') for n in (64, 32)]
    layer = viewer_3d.add_image(levels, multiscale=True, contrast_limits=(0, 1))
    shoot(viewer_3d)
    wait_until_loaded(qtbot, viewer_3d)
    layer.visible = False
    for level in levels:
        level[:] = 1
    layer.visible = True
    shoot(viewer_3d)
    wait_until_loaded(qtbot, viewer_3d)
    assert shoot(viewer_3d).max() == 255
