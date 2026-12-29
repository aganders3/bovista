import numpy as np
import pytest
from conftest import canvas_of, coordinates_under_pixels, shoot

# keeps x >= 5 and y >= 3, in data coordinates
PLANES = [{'position': (0, 0, 5), 'normal': (0, 0, 1)}, {'position': (0, 3, 0), 'normal': (0, 2, 0)}]


@pytest.fixture
def viewer(viewer_3d):
    return viewer_3d


def assert_clipped(viewer, layer, margin=0.2):
    """The unrotated view shows something exactly where the planes allow it."""
    layer.experimental_clipping_planes = []
    everything = shoot(viewer).max(axis=-1) > 30
    layer.experimental_clipping_planes = PLANES
    clipped = shoot(viewer).max(axis=-1) > 30
    points = coordinates_under_pixels(viewer, layer)
    y, x = points[..., 1], points[..., 2]
    visible = (x > 5) & (y > 3)
    clear = (np.abs(x - 5) > margin) & (np.abs(y - 3) > margin)
    assert (everything & ~visible & clear).any()
    assert (everything & visible & clear).any()
    np.testing.assert_array_equal(clipped[clear], (everything & visible)[clear])


@pytest.mark.parametrize('rendering', ['mip', 'minip', 'average', 'iso', 'translucent', 'attenuated_mip'])
def test_volumes(viewer, rendering):
    data = np.full((10, 10, 10), 0.6, 'f4')
    layer = viewer.add_image(
        data, scale=(2, 3, 1), translate=(5, 6, 7), rendering=rendering, contrast_limits=(0, 1), iso_threshold=0.5
    )
    viewer.reset_view()
    assert_clipped(viewer, layer)


def test_hides_what_is_in_front(viewer):
    data = np.zeros((10, 10, 10), 'f4')
    data[2] = 1
    data[7] = 0.4
    layer = viewer.add_image(data, contrast_limits=(0, 1), interpolation3d='nearest')
    assert shoot(viewer)[100, 150, 0] == 255
    layer.experimental_clipping_planes = [{'position': (5, 0, 0), 'normal': (1, 0, 0)}]
    assert abs(shoot(viewer)[100, 150, 0] - 0.4 * 255) <= 1
    layer.experimental_clipping_planes[0].normal = (-1, 0, 0)
    assert shoot(viewer)[100, 150, 0] == 255
    layer.experimental_clipping_planes[0].enabled = False
    layer.experimental_clipping_planes.add_plane(position=(5, 0, 0), normal=(1, 0, 0))
    assert abs(shoot(viewer)[100, 150, 0] - 0.4 * 255) <= 1
    viewer.dims.ndisplay = 2  # slices are shown whole
    viewer.dims.set_point(0, 2)
    assert shoot(viewer)[100, 150, 0] == 255


def test_image_plane(viewer):
    layer = viewer.add_image(np.ones((10, 10, 10), 'f4'), contrast_limits=(0, 1), depiction='plane')
    layer.plane.position = (5, 5, 5)
    assert_clipped(viewer, layer)


def test_labels(viewer):
    assert_clipped(viewer, viewer.add_labels(np.full((10, 10, 10), 3), opacity=1))


def test_surface(viewer):
    square = np.array([[0, 0, 0], [0, 0, 9], [0, 9, 9], [0, 9, 0]], float)
    layer = viewer.add_surface((square, np.array([[0, 1, 2], [0, 2, 3]]), np.ones(4)), shading='none', contrast_limits=(0, 1))
    assert_clipped(viewer, layer)


def test_shapes(viewer):
    square = np.array([[0, 0, 0], [0, 0, 9], [0, 9, 9], [0, 9, 0]], float)
    assert_clipped(viewer, viewer.add_shapes([square], shape_type='polygon', face_color='white', edge_width=0.2))


def test_points_are_hidden_whole(viewer):
    data = np.array([[0, 1, 1], [0, 8, 4.9], [0, 8, 5.1], [0, 2.9, 9]])
    layer = viewer.add_points(data, size=1, face_color='white', border_width=0)
    everything = shoot(viewer)[..., 0]
    layer.experimental_clipping_planes = PLANES
    clipped = shoot(viewer)[..., 0]
    x = coordinates_under_pixels(viewer, layer)[..., 2]
    y = coordinates_under_pixels(viewer, layer)[..., 1]
    kept = np.hypot(y - 8, x - 5.1) < 0.5
    assert clipped[kept & (x < 4.95)].max() == 255  # sticks out past the plane
    assert clipped[~(np.hypot(y - 8, x - 5.1) < 0.6)].max() == 0
    assert (everything > 0).sum() > 2 * (clipped > 0).sum()


def test_lines(viewer):
    vectors = viewer.add_vectors(
        np.array([[[0, 5, 0], [0, 0, 9]], [[0, 0, 7], [0, 9, 0]]], float), edge_width=0.2, vector_style='line',
        edge_color='white',
    )
    # lines are cut, with a round end
    assert_clipped(viewer, vectors, margin=0.3)


def test_many_planes(viewer):
    """More than eight, which used to be the limit."""
    layer = viewer.add_image(np.ones((10, 10, 10), 'f4'), contrast_limits=(0, 1), rendering='mip')
    angles = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    outward = np.stack([0 * angles, np.sin(angles), np.cos(angles)], axis=1)
    layer.experimental_clipping_planes = [{'position': (0, 5, 5) + 3 * n, 'normal': -n} for n in outward]
    shown = shoot(viewer).max(axis=-1) > 30
    points = coordinates_under_pixels(viewer, layer)
    distance = np.hypot(points[..., 1] - 5, points[..., 2] - 5)
    assert shown[distance < 2.9].all()
    assert not shown[distance > 3.2].any()


def test_hidden_chunks_are_not_loaded(viewer):
    layer = viewer.add_image(np.ones((256, 256, 256), 'f4'), contrast_limits=(0, 1), rendering='mip')
    shoot(viewer)
    visual = canvas_of(viewer).layer_to_visual[layer]._visual
    everything = visual.get_stats()[1]
    layer.experimental_clipping_planes = [{'position': (0, 0, 250), 'normal': (0, 0, 1)}]
    shoot(viewer)
    assert 0 < visual.get_stats()[1] < everything


def test_planes_without_a_direction_are_ignored(viewer):
    layer = viewer.add_image(np.ones((10, 10, 10), 'f4'), contrast_limits=(0, 1))
    layer.experimental_clipping_planes = [PLANES[0]]
    layer.experimental_clipping_planes[0].normal = (0, 0, 0)
    assert shoot(viewer)[100, 150, 0] == 255


def test_too_many_planes(viewer, monkeypatch):
    import napari_bovista.layers.base as base

    warnings = []
    monkeypatch.setattr(base, 'show_warning', warnings.append)
    layer = viewer.add_points(np.zeros((1, 3)))
    layer.experimental_clipping_planes = [PLANES[0]] * 33
    shoot(viewer)
    shoot(viewer)
    assert len(warnings) == 1
