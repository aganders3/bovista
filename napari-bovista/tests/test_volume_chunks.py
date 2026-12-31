"""Volumes of several chunks look the same as if they were in one piece."""

from collections import Counter
from itertools import product

import dask.array as da
import numpy as np
import pytest
from conftest import canvas_of, shoot, wait_until_loaded
from napari.components import Dims
from napari.layers import Image

from napari_bovista import chunks

SHAPE = (150, 140, 200)  # 3 x 3 x 4 chunks
MODES = ('mip', 'minip', 'average', 'attenuated_mip', 'translucent', 'iso')


@pytest.fixture
def viewer(viewer_3d):
    return viewer_3d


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
    canvas_of(viewer).layer_to_visual[layer]._visual.set_max_bytes_per_frame(1)
    wait_until_loaded(qtbot, viewer)
    picture = shoot(viewer)

    monkeypatch.setattr(chunks, 'TILE_3D', (256, 256, 256))
    viewer.layers.clear()
    viewer.add_image(full, contrast_limits=(20, 230), rendering='minip')
    look(viewer)
    assert_same({'minip': picture}, {'minip': shoot(viewer)})


class Stored:
    """An array stored in chunks, which counts how often each is read."""

    def __init__(self, data, chunks):
        self.data, self.chunks = data, chunks
        self.shape, self.dtype, self.ndim, self.size = data.shape, data.dtype, data.ndim, data.size
        self.reads = Counter()

    def __getitem__(self, index):
        index = index if isinstance(index, tuple) else (index,)
        index += (slice(None),) * (self.ndim - len(index))
        touched = []
        for i, n, c in zip(index, self.shape, self.chunks, strict=True):
            start, stop, _ = i.indices(n) if isinstance(i, slice) else (i, i + 1, 1)
            touched.append(range(start // c, (stop - 1) // c + 1))
        self.reads.update(product(*touched))
        return self.data[index]


@pytest.mark.parametrize('stored', [(128, 128, 128), (100, 90, 70), (64, 200, 32)])
def test_stored_chunks_are_read_once(qtbot, viewer, stored):
    full = (noise() * 255).astype('u1')
    levels = [Stored(full, stored), Stored(full[1::2, 1::2, 1::2], stored)]
    layer = viewer.add_image(levels, multiscale=True, contrast_limits=(20, 230), rendering='minip')
    look(viewer)
    levels[0].reads.clear()
    wait_until_loaded(qtbot, viewer)
    picture = shoot(viewer)
    assert canvas_of(viewer).layer_to_visual[layer]._visual.get_stats()[0] == 36 + 8  # and the coarser ones
    assert len(levels[0].reads) == np.prod([-(-n // c) for n, c in zip(SHAPE, stored, strict=True)])
    assert max(levels[0].reads.values()) == 1

    viewer.layers.clear()
    viewer.add_image(full, contrast_limits=(20, 230), rendering='minip')
    look(viewer)
    assert_same({'minip': picture}, {'minip': shoot(viewer)})


def test_chunks_from_blocks(monkeypatch):
    """Chunks are right wherever the stored ones end, also if none can be kept."""
    data = np.random.default_rng(0).integers(0, 255, (150, 140, 100, 3), 'u1')
    layer = Image([Stored(data, (100, 90, 70, 3)), Stored(data[::2, ::2, ::2], (128, 128, 128, 3))], rgb=True)
    layer._slice_dims(Dims(ndim=3, ndisplay=3, order=(2, 0, 1)))
    monkeypatch.setattr(chunks, 'BLOCK_CACHE_BYTES', 2 * 100 * 90 * 70 * 3)
    source = chunks.PyramidSource(layer, 'colors')
    for level, expected in enumerate((data, data[::2, ::2, ::2])):
        expected = expected.transpose(2, 0, 1, 3)
        for z, y, x in np.ndindex(*(-(-n // 64) for n in expected.shape[:3])):
            part = expected[z * 64 : (z + 1) * 64, y * 64 : (y + 1) * 64, x * 64 : (x + 1) * 64]
            np.testing.assert_array_equal(source.read(level, z, y, x), part)
    assert source._blocks._bytes <= chunks.BLOCK_CACHE_BYTES
    assert source._blocks._bytes == sum(b.result().nbytes for b in source._blocks._blocks.values())


def test_a_block_that_fails_is_read_again():
    cache = chunks._BlockCache()
    with pytest.raises(OSError):
        cache.get((0,), lambda: open('/nowhere'))
    assert cache.get((0,), lambda: np.ones(3)).sum() == 3


@pytest.mark.parametrize('rgb', [False, True])
def test_changing_the_rendering_keeps_chunks(viewer, rgb):
    data = noise()[:70, :70, :70]
    layer = viewer.add_image(np.stack([data] * 3, -1) if rgb else data, rgb=rgb)
    look(viewer)
    shoot(viewer)
    adapter = canvas_of(viewer).layer_to_visual[layer]
    pushed = []
    push = adapter._push
    adapter._push = lambda *args: pushed.append(args) or push(*args)
    pictures = shoot_modes(viewer, layer, 'linear')
    assert not pushed
    for mode in MODES:  # none is affected by what was shown before
        viewer.layers.clear()
        layer = viewer.add_image(np.stack([data] * 3, -1) if rgb else data, rgb=rgb, rendering=mode)
        look(viewer)
        assert_same({mode: shoot(viewer)}, pictures)
