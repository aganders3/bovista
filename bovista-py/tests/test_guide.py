"""Whether the Python code in the guide runs."""

import re
import time
from pathlib import Path

import bovista as bv
import numpy as np
import pytest
from conftest import SIZE, make_levels

GUIDE = Path(__file__).parents[2] / 'docs/guide/src'
NEEDS_A_WINDOW = 'viewer.render_frame()'


def snippets():
    for page in ('getting-started.md', '12-python.md'):
        text = (GUIDE / page).read_text()
        for match in re.finditer(r'^```python\n(.*?)^```', text, re.S | re.M):
            line = text[:match.start()].count('\n') + 2
            if NEEDS_A_WINDOW not in match[1]:
                yield pytest.param(match[1], page, line, id=f'{page}:{line}')


def names(viewer):
    """What the snippets take as given. Each starts anew."""
    n = 4
    level = np.ones((32, 32, 32), np.uint16)
    vectors, colors = np.ones((n, 3), 'f4'), np.ones((n, 4), 'f4')
    lengths = np.ones(n, 'f4')
    image = bv.Image(viewer, make_levels(), 50)
    volume = bv.Volume(viewer, make_levels(), 50)
    viewer.add(image)
    return {
        'bv': bv, 'np': np, 'viewer': viewer, 'image': image, 'volume': volume, 'visual': volume, 'levels': make_levels(),
        # camera
        'x': 0, 'y': 0, 'z': 0, 'delta_x': 0.1, 'delta_y': 0.1, 'delta': 1, 'near': 1, 'far': 200, 'height': 32, 'width': 32,
        'cx': 0, 'cy': 0, 'cz': 0, 'nx': 0, 'ny': 0, 'nz': 1, 'distance': 50, 'w': SIZE, 'h': SIZE,
        'region': bv.ClipRegion.sphere((16, 16, 16), 8), 'position': (0, 0, 50), 'target': (0, 0, 0), 'up': (0, 1, 0), 'extent': 32, 'center': (16, 16, 16),
        # levels and slices
        'depth': 32, 'cd': 16, 'ch': 16, 'cw': 16, 'vz': 1, 'vy': 1, 'vx': 1, 'tz': 0, 'ty': 0, 'tx': 0,
        'px': 0, 'py': 0, 'pz': 0, 'angle_x': 0.1, 'angle_y': 0.1, 'offset': 1,
        # appearance
        'min_val': 0, 'max_val': 1, 'rgba_array': np.zeros((256, 4), np.uint8), 'bias': 1, 'opacity': 0.5, 'step': 1,
        'matrix': np.eye(4, dtype='f4'), 'normal': (0, 0, 1), 'rgba_bytes': bytes(8),
        # tiles
        'lod': 0, 't': 0, 'array': np.ones((16, 16, 16), np.uint16), 'zarr_levels': [Chunked(level), Chunked(level[::2, ::2, ::2])],
        'read_tile': lambda lod, t, z, y, x: np.ones((16, 16, 16), np.uint16),
        # geometry
        'positions': np.ones((n, 1, 3), 'f4'), 'colors': colors, 'centers': vectors, 'sizes': lengths, 'face_colors': colors,
        'edge_colors': colors, 'edge_widths': lengths, 'symbols': np.zeros(n, 'u4'), 'starts': vectors, 'ends': vectors,
        'start_colors': colors, 'end_colors': colors, 'vertices': vectors, 'faces': np.zeros((1, 3), 'u4'),
        'rgba': np.zeros((2, 2, 4), np.uint8), 'anchors': vectors, 'rects': colors, 'uvs': colors, 'rotations': lengths,
    }


class Chunked:
    """Like a zarr.Array."""

    chunks = 16, 16, 16

    def __init__(self, data):
        self.data = data

    def __getitem__(self, index):
        return self.data[index]


@pytest.mark.parametrize(('code', 'page', 'line'), snippets())
def test_snippet(viewer, code, page, line):
    given = names(viewer)
    if 'from_numpy' in code:
        given['colors'] = given['positions']  # those have no alpha
    exec(compile('\n' * (line - 1) + code, page, 'exec'), given)  # errors have the page's line
    if given['viewer'] is viewer:
        viewer.render_to_array()

    if 'poll_tiles' in given:
        given['poll_tiles']()
        assert given['image'].pending_count()
    if (loader := given.get('loader')) is not None:
        try:
            end = time.monotonic() + 10
            while given['image'].wanted_keys() or not given['image'].get_stats()[0]:
                assert time.monotonic() < end, 'nothing was loaded'
                viewer.prepare()
                time.sleep(0.01)
        finally:
            loader.stop()
