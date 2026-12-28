import numpy as np
import pytest
from conftest import (
    canvas_of,
    data_under_pixels,
    drag,
    expected_2d,
    image_colors,
    send_mouse,
    shoot,
    wheel,
)
from qtpy.QtCore import QEvent

COLORS = ('red', 'green', 'blue', 'yellow', 'magenta')


def add_images(viewer, n=5):
    rng = np.random.default_rng(0)
    return [viewer.add_image(rng.random((40, 60)), colormap=color) for color in COLORS[:n]]


def in_viewbox(viewer, position):
    """Slices of the canvas pixels in a viewbox."""
    size = np.array(viewer.canvas.viewbox_size(viewer.layers))
    grid = viewer.canvas.grid
    spacing = grid._compute_canvas_spacing(viewer.canvas.size, viewer.layers)
    start = (size + spacing) * position
    return tuple(slice(int(np.ceil(a)), int(b)) for a, b in zip(start, start + size, strict=True))


def assert_grid_draws(viewer, layers, tolerance=1.0):
    """Every one of the images is at its place in the grid, alone."""
    image = shoot(viewer)
    elsewhere = np.ones(image.shape[:2], bool)
    for layer in layers:
        position = viewer.canvas.grid.position(viewer.layers.index(layer), viewer.layers)
        expected, clear = expected_2d(viewer, layer, image_colors(layer), (0, 0, 0), position)
        box = in_viewbox(viewer, position)
        elsewhere[box] = False
        error = np.abs(image - expected).max(axis=-1)[box][clear[box]]
        assert error.max() <= tolerance, f'{layer.name}: {(error > tolerance).mean():.1%} of pixels differ'
    elsewhere[[0, -1]] = elsewhere[:, [0, -1]] = False
    return image, elsewhere


# sizes that divide the canvas into whole pixels
@pytest.mark.parametrize(('shape', 'spacing'), [((-1, -1), 0), ((2, 3), 0), ((1, 5), 0), ((2, 3), 12), ((5, 1), 10)])
def test_layers_are_apart(viewer, shape, spacing):
    layers = add_images(viewer)
    grid = viewer.canvas.grid
    grid.shape, grid.spacing, grid.enabled = shape, spacing, True
    viewer.reset_view()
    image, elsewhere = assert_grid_draws(viewer, layers)
    if spacing:
        assert elsewhere.any()
        assert image[elsewhere].max() == 0

    viewer.scene.camera.zoom *= 3  # layers get cut off
    image, elsewhere = assert_grid_draws(viewer, layers)
    if spacing:
        assert image[elsewhere].max() == 0

    grid.enabled = False
    viewer.reset_view()
    assert_grid_draws(viewer, layers[-1:])


def test_uneven_sizes(viewer):
    """Viewboxes of a fractional size are at most half a pixel off."""
    canvas_of(viewer).size = (211, 317)
    layers = [viewer.add_points([[0, 0]], size=10, face_color='white', border_width=0) for _ in range(7)]
    viewer.canvas.grid.enabled = True
    viewer.scene.camera.center = (0, 0)
    viewer.scene.camera.zoom = 4
    image = shoot(viewer)[..., 0] / 255
    for layer in layers:
        position = viewer.canvas.grid.position(viewer.layers.index(layer), viewer.layers)
        box = in_viewbox(viewer, position)
        rows, cols = np.mgrid[box] + 0.5
        size = np.array(viewer.canvas.viewbox_size(viewer.layers))
        weights = image[box]
        center = (rows * weights).sum() / weights.sum(), (cols * weights).sum() / weights.sum()
        np.testing.assert_allclose(center, size * position + size / 2, atol=0.51)


def test_stride_order_and_hidden_layers(viewer):
    layers = add_images(viewer, 4)
    grid = viewer.canvas.grid
    grid.enabled = True
    grid.stride = 2
    viewer.reset_view()
    # the lower layer of a pair is covered, and the others don't matter
    assert_grid_draws(viewer, layers[1::2])
    grid.stride = -1
    viewer.reset_view()
    assert_grid_draws(viewer, layers)
    layers[2].visible = False
    viewer.reset_view()
    assert_grid_draws(viewer, [layers[0], layers[1], layers[3]])


def test_additive_layers_dont_mix_with_the_background(viewer):
    viewer.canvas.background_color_override = 'gray'
    layers = [viewer.add_image(np.full((9, 9), 0.5), contrast_limits=(0, 1), blending='additive') for _ in range(2)]
    viewer.canvas.grid.enabled = True
    viewer.reset_view()
    image = shoot(viewer)
    for column in (75, 225):
        assert abs(image[100, column, 0] - 127) <= 1
    assert len(layers) == 2


def test_3d(make_viewer):
    viewer = make_viewer(ndisplay=3)
    data = np.zeros((9, 9, 9), 'u1')
    data[4, 4, 4] = 255
    viewer.add_image(data, colormap='red')
    viewer.add_image(data, colormap='green')
    viewer.canvas.grid.enabled = True
    viewer.scene.camera.perspective = 45
    viewer.scene.camera.angles = (10, 20, 30)
    viewer.reset_view()
    image = shoot(viewer)
    for column, channel in ((75, 0), (225, 1)):
        rows, cols = np.nonzero(image[..., channel] > 60)
        np.testing.assert_allclose((rows.mean() + 0.5, cols.mean() + 0.5), (100, column), atol=1)


def test_mouse(viewer):
    layers = add_images(viewer)
    grid = viewer.canvas.grid
    grid.enabled = True
    grid.shape = (2, 3)
    viewer.reset_view()
    send_mouse(viewer, QEvent.Type.MouseMove, 260, 40)
    assert viewer.cursor.viewbox == (0, 2)
    index, _ = data_under_pixels(viewer, layers[2], (0, 2))
    assert np.abs(viewer.cursor.position - index[40, 260]).max() <= 1

    camera = viewer.scene.camera
    before = np.array(camera.center)
    drag(viewer, (90, 50), (140, 60))  # into another viewbox
    np.testing.assert_allclose((before - camera.center)[-2:], np.array([10, 50]) / camera.zoom, atol=1e-6)

    under_cursor = viewer.canvas_to_world((140, 160), (1, 1))
    zoom = camera.zoom
    wheel(viewer, 160, 140, 2)
    assert camera.zoom > zoom
    np.testing.assert_allclose(viewer.canvas_to_world((140, 160), (1, 1)), under_cursor, atol=1e-6)

    # nothing happens over an empty viewbox
    state = camera.model_dump()
    drag(viewer, (250, 150), (260, 160))
    wheel(viewer, 250, 150, 1)
    assert viewer.cursor.viewbox is None
    assert camera.model_dump() == state


def test_painting(viewer):
    viewer.add_image(np.zeros((40, 60)))
    labels = viewer.add_labels(np.zeros((40, 60), int))
    viewer.canvas.grid.enabled = True
    viewer.reset_view()
    labels.mode = 'paint'
    labels.brush_size = 1
    x, y = 200, 90
    painted = tuple(np.round(viewer.canvas_to_world((y, x), (0, 1))).astype(int))
    drag(viewer, (x, y), (x, y))
    assert labels.data[painted] == 1
    assert (labels.data > 0).sum() == 1


def test_overlays(viewer):
    add_images(viewer, 2)
    for layer in viewer.layers:
        layer.opacity = 0
    viewer.canvas.grid.enabled = True
    viewer.reset_view()
    text = viewer.canvas.overlays.text
    text.visible, text.text, text.position, text.color = True, 'HELLO', 'top_left', 'white'

    def halves():
        image = shoot(viewer).max(axis=-1)
        return image[:, :150], image[:, 150:]

    text.gridded = False
    left, right = halves()
    assert left.max() > 200
    assert right.max() == 0
    text.gridded = True
    both = halves()
    assert both[0].max() > 200
    np.testing.assert_array_equal(*both)

    # a layer's overlays are next to it, below those of the viewer
    name = viewer.layers[1].name_overlay
    name.visible, name.position = True, 'top_left'
    left, right = halves()
    np.testing.assert_array_equal(left, both[0])
    assert (right > 100).sum() > (left > 100).sum()
    name.visible = text.visible = False

    viewer.scene.overlays.axes.visible = True  # in every viewbox
    left, right = halves()
    assert left.max() > 200
    np.testing.assert_array_equal(left, right)


def test_without_layers(viewer):
    viewer.canvas.grid.enabled = True
    viewer.canvas.overlays.scale_bar.visible = True
    assert shoot(viewer).max() > 100
    send_mouse(viewer, QEvent.Type.MouseMove, 50, 50)
    viewer.add_image(np.ones((5, 5)))
    assert shoot(viewer).max() > 100
