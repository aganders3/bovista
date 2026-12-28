import bovista as bv
import numpy as np
import pytest

SIZE = 64


@pytest.fixture
def viewer():
    """Looks at the middle of a volume of 32 units, which fills half of the picture."""
    viewer = bv.Viewer(SIZE, SIZE)
    viewer.initialize_offscreen(SIZE, SIZE)
    viewer.set_background_color(0, 0, 0)
    viewer.set_camera((16, 16, 80), (16, 16, 16), (0, 1, 0), 1, 200, ortho_height=64)
    return viewer


def make_levels():
    return [
        bv.LevelMetadata((32, 32, 32), (16, 16, 16), (1, 1, 1), 1),
        bv.LevelMetadata((16, 16, 16), (16, 16, 16), (2, 2, 2), 2),
    ]


def fill(viewer, visual, value, push='set_chunk_data_u8', dtype=np.uint8, shape=(16, 16, 16)):
    """Give it the tiles it wants until it has them all."""
    for _ in range(100):
        viewer.prepare()
        wanted = visual.wanted_keys()
        if not wanted and not visual.pending_count():
            return
        for *key, _priority in wanted:
            getattr(visual, push)(*key, np.full(shape, value, dtype))
    raise AssertionError('it always wants more')
