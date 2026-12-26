"""Volumes of several chunks look the same as if they were in one piece."""

import dask.array as da
import numpy as np
import pytest
from conftest import canvas_of, shoot, wait_until_loaded

from napari_bovista import chunks

SHAPE = (150, 140, 200)  # 3 x 3 x 4 chunks
MODES = ('mip', 'minip', 'average', 'attenuated_mip', 'translucent', 'iso')


@pytest.fixture
def viewer(make_viewer):
    return make_viewer(ndisplay=3)


def spots():
    """Mostly empty, so chunks can be skipped, but some have a little at an edge."""
    data = np.zeros(SHAPE, 'f4')
    rng = np.random.default_rng(0)
    corners = [*rng.integers(0, np.array(SHAPE) - 3, (15, 3)), (62, 62, 126), (64, 61, 128), (147, 137, 197), (0, 0, 0)]
    for (z, y, x), value in zip(corners, rng.uniform(0.2, 1, len(corners)), strict=True):
        data[z : z + 3, y : y + 3, x : x + 3] = value
    return data


def noise():
    return np.random.default_rng(0).random(SHAPE, 'f4')


def shoot_modes(viewer, layer, interpolation):
    pictures = {}
    for mode in MODES:
        layer.rendering = mode
        layer.interpolation3d = interpolation
        pictures[mode] = shoot(viewer)
    return pictures


def assert_same(pictures, expected):
    for mode, picture in pictures.items():
        difference = np.abs(picture - expected[mode]).max(axis=-1)
        # rounding can put a sample on the other side of a voxel's edge
        assert (difference > 2).mean() < 5e-4, f'{mode}: {(difference > 2).mean():.2%} of pixels differ'


def look(viewer):
    viewer.scene.camera.angles = (10, 25, 15)
    viewer.scene.camera.zoom = 1.3


@pytest.mark.parametrize('interpolation', ['nearest', 'linear'])
@pytest.mark.parametrize(
    ('make', 'dtype'), [(spots, 'u1'), (spots, 'u2'), (spots, 'f4'), (noise, 'u1'), (noise, 'u2'), (noise, 'f4')]
)
def test_same_as_one_chunk(viewer, monkeypatch, make, dtype, interpolation):
    top = {'u1': 255, 'u2': 65535, 'f4': 1}[dtype]
    data = (make() * top).astype(dtype)
    options = {'contrast_limits': (0.1 * top, 0.9 * top), 'iso_threshold': 0.5 * top, 'attenuation': 0.01}

    def draw(data):
        viewer.layers.clear()
        layer = viewer.add_image(data, **options)
        look(viewer)
        return shoot_modes(viewer, layer, interpolation), canvas_of(viewer).layer_to_visual[layer]._visual.get_stats()

    pictures, stats = draw(data)
    assert stats[0] > 20
    inverted, _ = draw(top - data)  # empty for minip
    monkeypatch.setattr(chunks, 'TILE_3D', (256, 256, 256))
    expected, stats = draw(data)
    assert stats[0] == 1
    assert all(expected[mode].max() > 50 for mode in MODES if mode not in ('minip', 'average'))
    assert_same(pictures, expected)
    assert_same(inverted, draw(top - data)[0])


@pytest.mark.parametrize('interpolation', ['nearest', 'linear'])
@pytest.mark.parametrize('channels', [3, 4])
@pytest.mark.parametrize('dtype', ['u1', 'f4'])
def test_colors_are_the_same_as_one_chunk(viewer, monkeypatch, dtype, channels, interpolation):
    top = 255 if dtype == 'u1' else 1
    data = np.stack([spots(), spots()[::-1], spots()[:, ::-1], spots()][:channels], -1)
    if channels == 4:
        data[..., 3] = data[..., :3].max(axis=-1) > 0  # what's empty is clear
    data[70:80, 60:70, 60:140] = [1, 0.5, 0.2, 1][:channels]
    data[70:80, 60:70, 60:140, -1] *= np.linspace(0, 1, 80)
    data = (data * top).astype(dtype)

    def draw():
        viewer.layers.clear()
        layer = viewer.add_image(
            data, rgb=True, contrast_limits=(0.1 * top, 0.9 * top), iso_threshold=0.3 * top, attenuation=0.01,
        )
        look(viewer)
        return shoot_modes(viewer, layer, interpolation)

    pictures = draw()
    monkeypatch.setattr(chunks, 'TILE_3D', (256, 256, 256))
    expected = draw()
    assert expected['mip'].max() > 50
    assert_same(pictures, expected)


@pytest.mark.parametrize('dtype', ['u1', 'u2', 'f4'])
def test_chunks_join_up_in_any_order(qtbot, viewer, monkeypatch, dtype):
    """Chunks that arrive over several frames are blended with those that were there."""
    full = (noise() * 255).astype(dtype)
    layer = viewer.add_image(
        [da.from_array(full, chunks=64), da.from_array(full[1::2, 1::2, 1::2], chunks=64)],
        multiscale=True, contrast_limits=(20, 230), rendering='minip',
    )
    look(viewer)
    shoot(viewer)
    canvas_of(viewer).layer_to_visual[layer]._visual.set_max_tiles_per_frame(1)
    wait_until_loaded(qtbot, viewer)
    picture = shoot(viewer)

    monkeypatch.setattr(chunks, 'TILE_3D', (256, 256, 256))
    viewer.layers.clear()
    viewer.add_image(full, contrast_limits=(20, 230), rendering='minip')
    look(viewer)
    assert_same({'minip': picture}, {'minip': shoot(viewer)})
