"""Overlays and text."""

import gc
import weakref

import numpy as np
import pytest
from conftest import LEFT, canvas_of, drag, send_mouse, set_frame, shoot
from napari.components._viewer_constants import CanvasPosition
from qtpy.QtCore import QEvent


@pytest.fixture
def viewer(make_viewer):
    viewer = make_viewer()
    viewer.canvas.background_color_override = 'black'
    return viewer


def box_of(image):
    """top, left, bottom, right of what isn't black"""
    rows, cols = np.nonzero(image.max(axis=-1) > 40)
    return rows.min(), cols.min(), rows.max() + 1, cols.max() + 1


def is_color(image, color):
    return np.all(np.abs(image - color) < 60, axis=-1)


# -- canvas ------------------------------------------------------------------------
@pytest.mark.parametrize('position', list(CanvasPosition))
def test_text_position(viewer, position):
    overlay = viewer.canvas.overlays.text
    overlay.text, overlay.position, overlay.visible = 'word', position, True
    top, left, bottom, right = box_of(shoot(viewer))
    vertical, _, horizontal = str(position).partition('_')
    middle = {'top': 17, 'middle': 100, 'bottom': 183}[vertical], {'left': 25, 'center': 150, 'right': 275}[horizontal]
    assert ((top + bottom) / 2, (left + right) / 2) == pytest.approx(middle, abs=8)


def test_text_overlay_settings(viewer):
    overlay = viewer.canvas.overlays.text
    overlay.text, overlay.visible = 'word', True
    small = box_of(shoot(viewer))
    overlay.font_size = 30
    large = box_of(shoot(viewer))
    assert large[3] - large[1] > 2 * (small[3] - small[1])
    overlay.color = 'red'
    image = shoot(viewer)
    assert is_color(image, (255, 0, 0)).any()
    assert not image[..., 1:].any()
    overlay.box_color = 'blue'
    assert is_color(shoot(viewer), (0, 0, 255)).any()
    overlay.visible = False
    assert not shoot(viewer).any()


def test_overlays_in_one_corner_are_tiled(viewer):
    text, bar = viewer.canvas.overlays.text, viewer.canvas.overlays.scale_bar
    text.text, text.color, text.position = 'word', 'red', 'bottom_right'
    bar.colored, bar.color, bar.position = True, 'lime', 'bottom_right'
    text.visible = bar.visible = True
    image = shoot(viewer)
    assert is_color(image, (255, 0, 0)).any()
    red, green = (box_of(image * np.array(c)) for c in ([1, 0, 0], [0, 1, 0]))
    assert red[2] < green[0] or green[2] < red[0]


def test_scale_bar_length(viewer):
    viewer.add_image(np.zeros((40, 60)), scale=(0.5, 0.5), units='um')
    viewer.scene.camera.zoom = 5
    bar = viewer.canvas.overlays.scale_bar
    bar.visible, bar.length, bar.ticks = True, 20, False
    top, left, bottom, right = box_of(shoot(viewer))
    assert right - left == pytest.approx(20 * 5 + 3, abs=1)
    viewer.scene.camera.zoom = 2.5
    assert np.ptp(box_of(shoot(viewer))[1::2]) == pytest.approx(20 * 2.5 + 3, abs=1)
    bar.length = None
    adapter = canvas_of(viewer).overlays._adapters[id(bar)]
    shoot(viewer)
    assert adapter._label.split() == ['25', '\N{GREEK SMALL LETTER MU}m']


def test_layer_overlays(viewer):
    layer = viewer.add_image(np.zeros((40, 60)), name='name', colormap='red', contrast_limits=(0, 1))
    viewer.scene.camera.zoom = 1
    layer._overlays['colorbar'].visible = True
    bar = shoot(viewer)[:, 200:]
    red = bar[..., 0] * ~bar[..., 1:].any(axis=-1)
    column = red[:, red.max(axis=0).argmax()]
    column = column[column > 0]
    assert len(column) > 130
    assert np.all(np.diff(column) <= 0)  # brightest at the top
    layer._overlays['colorbar'].visible = False
    layer._overlays['layer_name'].visible = True
    assert shoot(viewer)[:30, :60, 0].max() > 200
    layer.visible = False
    assert not shoot(viewer).any()


@pytest.mark.parametrize('position', ['top_left', 'top_right', 'bottom_left'])
def test_layer_overlays_are_in_the_order_of_the_layer_list(viewer, position):
    for color in ('red', 'lime'):
        layer = viewer.add_points(np.zeros((0, 2)), name='name')
        name = layer.name_overlay
        name.visible, name.position, name.color = True, position, color
    setattr(viewer.canvas.overlay_tiling, position, 'vertical')
    image = shoot(viewer)
    bottom_layer, top_layer = (np.nonzero(is_color(image, c))[0].mean() for c in ((255, 0, 0), (0, 255, 0)))
    assert top_layer < bottom_layer


def test_slice_text_follows_dims(viewer):
    viewer.add_image(np.zeros((5, 40, 60)))
    viewer.canvas.overlays.current_slice.visible = True
    viewer.dims.set_point(0, 1)
    first = shoot(viewer)
    viewer.dims.set_point(0, 2)
    assert np.any(first != shoot(viewer))


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_canvas_axes(viewer, ndisplay):
    viewer.add_image(np.zeros((5, 40, 60)))
    viewer.dims.ndisplay = ndisplay
    viewer.scene.camera.angles = (10, 20, 30)
    viewer.canvas.overlays.axes.visible = True
    image = shoot(viewer)
    assert is_color(image, (0, 255, 255)).any()
    assert is_color(image, (255, 0, 255)).any()
    assert is_color(image, (255, 255, 0)).any() == (ndisplay == 3)


# -- scene ---------------------------------------------------------------------------
def test_bounding_box(viewer):
    layer = viewer.add_image(np.zeros((20, 30)), scale=(1, 1), translate=(10, 10))
    set_frame(viewer)
    layer.bounding_box.points = False
    layer.bounding_box.line_thickness = 2
    layer.bounding_box.visible = True
    top, left, bottom, right = box_of(shoot(viewer))
    assert (top, left, bottom, right) == pytest.approx((47.5, 47.5, 147.5, 197.5), abs=2)


def test_multiscale_bounding_box(viewer):
    data = [np.zeros((40, 60)), np.zeros((20, 30))]
    layer = viewer.add_image(data, multiscale=True)
    layer.bounding_box.visible = True
    layer.bounding_box.points = False
    boxes = []
    for zoom in (4, 0.5):  # different levels
        viewer.scene.camera.zoom = zoom
        top, left, bottom, right = box_of(shoot(viewer))
        boxes.append(((bottom - top) / zoom, (right - left) / zoom))
    assert boxes[0] == pytest.approx((40, 60), abs=1)
    assert boxes[1] == pytest.approx((40, 60), abs=5)


def test_transform_box_only_in_2d(viewer):
    layer = viewer.add_image(np.zeros((5, 20, 30)))
    viewer.scene.camera.zoom = 4
    layer.mode = 'transform'
    assert is_color(shoot(viewer), (0, 0, 255)).any()
    assert (shoot(viewer).min(axis=-1) == 255).sum() > 200  # handles
    viewer.dims.ndisplay = 3
    assert not shoot(viewer).any()


def test_transform_box_is_around_all_levels(viewer):
    data = np.zeros((400, 600), 'u1')
    layer = viewer.add_image([data, data[::2, ::2], data[::4, ::4]], multiscale=True)
    layer.mode = 'transform'
    boxes = []
    for zoom in (0.4, 0.1):  # different levels
        viewer.scene.camera.zoom = zoom
        rows, columns = np.nonzero(is_color(shoot(viewer), (0, 0, 255)))
        boxes.append((np.ptp(columns) + 1) / zoom)
    assert boxes == pytest.approx([600, 600], rel=0.15)


def test_scene_axes(viewer):
    set_frame(viewer)
    viewer.scene.overlays.axes.visible = True
    viewer.scene.overlays.axes.labels = False
    top, left, bottom, right = box_of(shoot(viewer))
    assert (bottom, right) == pytest.approx((82, 82), abs=3)  # 80 pixels long
    set_frame(viewer)
    viewer.scene.camera.zoom = 2.5  # world origin at pixel (50, 75)
    assert box_of(shoot(viewer))[2:] == pytest.approx((132, 157), abs=3)


def test_crosshair(viewer):
    viewer.add_image(np.zeros((40, 60)))
    set_frame(viewer)
    viewer.scene.overlays.crosshair.visible = True
    send_mouse(viewer, QEvent.Type.MouseMove, 100, 50)
    image = shoot(viewer).max(axis=-1)
    assert image[:, 100].astype(bool).sum() == pytest.approx(200 - 20, abs=4)
    assert image[50].astype(bool).sum() == pytest.approx(300 - 20, abs=4)
    assert image[50, 100] == 0


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_coordinate_grid(viewer, ndisplay):
    viewer.add_image(np.zeros((30, 40, 60)))
    viewer.dims.ndisplay = ndisplay
    viewer.scene.camera.angles = (10, 20, 30)
    viewer.scene.camera.zoom = 2
    grid = viewer.scene.overlays.coordinate_grid
    grid.visible = True
    everything = np.count_nonzero(shoot(viewer))
    grid.tick_labels = False
    without_ticks = np.count_nonzero(shoot(viewer))
    grid.axis_labels = False
    lines = np.count_nonzero(shoot(viewer))
    assert everything > without_ticks > lines > 1000


# -- tools ----------------------------------------------------------------------------
def test_zoom_box(viewer):
    viewer.add_image(np.zeros((40, 60)))
    box = viewer.canvas.overlays._zoom_box
    box.position = ((50, 60), (100, 200))
    box.visible = True
    assert box_of(shoot(viewer)) == pytest.approx((50, 60, 100, 200), abs=2)


def test_brush_circle_follows_the_mouse(viewer):
    layer = viewer.add_labels(np.zeros((40, 60), int))
    set_frame(viewer)
    layer.mode, layer.brush_size = 'paint', 10
    viewer.mouse_over_canvas = True
    for x in (100, 180):
        send_mouse(viewer, QEvent.Type.MouseMove, x, 90)
        assert box_of(shoot(viewer)) == pytest.approx((65, x - 25, 115, x + 25), abs=2)
    viewer.mouse_over_canvas = False
    assert not shoot(viewer).any()
    layer.mode = 'pan_zoom'
    viewer.mouse_over_canvas = True
    assert not shoot(viewer).any()


def click(viewer, x, y):
    send_mouse(viewer, QEvent.Type.MouseMove, x, y)
    drag(viewer, (x, y))


def test_drawing_a_polygon(viewer):
    layer = viewer.add_labels(np.zeros((40, 60), int))
    set_frame(viewer)
    layer.mode, layer.selected_label = 'polygon', 2
    for x, y in ((52, 52), (202, 52), (202, 152), (52, 152)):
        click(viewer, x, y)
    image = shoot(viewer)
    assert image[100, 120].any()  # filled already
    assert image[50, 50].min() > 200  # a node, at the middle of the pixel
    assert not layer.data.any()
    send_mouse(viewer, QEvent.Type.MouseButtonDblClick, 52, 52, LEFT, LEFT)
    assert layer.data[20, 24] == 2
    assert (layer.data == 2).sum() == pytest.approx(30 * 20, rel=0.15)
    assert not layer._overlays['polygon'].points


def test_polygon_tool_stops_with_the_layer(viewer):
    layer = viewer.add_labels(np.zeros((40, 60), int))
    before = len(layer.mouse_drag_callbacks)
    viewer.layers.remove(layer)
    assert len(layer.mouse_drag_callbacks) == before - 2


def test_unsubscribes(viewer):
    layer = viewer.add_image(np.zeros((40, 60)))
    layer.bounding_box.visible = True
    shoot(viewer)
    adapter = weakref.ref(canvas_of(viewer).overlays._adapters[id(layer.bounding_box)])
    viewer.layers.remove(layer)
    shoot(viewer)
    layer.bounding_box.line_thickness = 4
    gc.collect()
    assert adapter() is None


# -- text of layers ----------------------------------------------------------------------
def test_points_text(viewer):
    layer = viewer.add_points(
        [[10, 10], [30, 50]], size=1, features={'name': ['a', 'long']}, face_color='black', border_color='black',
        text={'string': '{name}', 'color': 'white', 'size': 12},
    )
    set_frame(viewer)
    image = shoot(viewer)
    short, long = image[30:70, 0:100], image[130:170, 200:300]
    assert 0 < np.count_nonzero(short) < np.count_nonzero(long)
    top, left, bottom, right = box_of(long)
    assert (left + right) / 2 == pytest.approx(50, abs=3)

    layer.text.color = 'red'
    assert is_color(shoot(viewer), (255, 0, 0)).any()
    layer.text.rotation = 90
    top, left, bottom, right = box_of(shoot(viewer)[130:170, 200:300])
    assert bottom - top > right - left
    layer.text.visible = False
    assert not shoot(viewer).any()


@pytest.mark.parametrize('anchor', ['upper_left', 'lower_right'])
def test_text_anchor(viewer, anchor):
    viewer.add_shapes(
        [np.array([[10, 20], [10, 40], [30, 40], [30, 20]])], face_color='transparent', edge_color='transparent',
        features={'name': ['word']}, text={'string': 'name', 'color': 'white', 'size': 9, 'anchor': anchor},
    )
    set_frame(viewer)
    top, left, bottom, right = box_of(shoot(viewer))
    if anchor == 'upper_left':
        assert left == pytest.approx(100, abs=4)
        assert 35 < bottom <= 51
    else:
        assert right == pytest.approx(200, abs=4)
        assert 149 <= top < 165


def test_text_scaling_with_zoom(viewer):
    layer = viewer.add_points(
        [[20, 30]], size=0.1, features={'name': ['word']},
        text={'string': 'name', 'color': 'white', 'size': 2, 'scaling': True},
    )
    set_frame(viewer)
    width = np.ptp(box_of(shoot(viewer))[1::2])
    viewer.scene.camera.zoom = 10
    assert np.ptp(box_of(shoot(viewer))[1::2]) == pytest.approx(2 * width, rel=0.2)
    layer.text.scaling = False
    layer.text.size = 10
    fixed = np.ptp(box_of(shoot(viewer))[1::2])
    viewer.scene.camera.zoom = 5
    assert np.ptp(box_of(shoot(viewer))[1::2]) == pytest.approx(fixed, abs=2)


def test_track_ids(viewer):
    layer = viewer.add_tracks([[7, t, 20, 5 + 5 * t] for t in range(11)], colormap='gray')
    layer.display_tail = False
    viewer.dims.set_point(0, 5)
    assert not shoot(viewer).any()
    layer.display_id = True
    assert shoot(viewer).any()


def test_default_font_size_setting(viewer):
    from napari.settings import get_settings

    viewer.canvas.overlays.text.text = 'word'
    viewer.canvas.overlays.text.visible = True
    appearance = get_settings().appearance
    before, original = box_of(shoot(viewer)), appearance.font_size
    try:
        appearance.font_size = 20
        after = box_of(shoot(viewer))
    finally:
        appearance.font_size = original
    assert np.ptp(after[1::2]) == pytest.approx(20 / original * np.ptp(before[1::2]), rel=0.2)


@pytest.mark.parametrize('name', ['orientation', 'axes', 'crosshair', 'coordinate_grid'])
def test_flat_data_in_3d(viewer, name):
    """It only has two axes there too."""
    from napari_bovista.web.commands import overlay

    viewer.add_image(np.zeros((40, 60)))
    viewer.dims.ndisplay = 3
    if (model := overlay(viewer, name)) is None:
        pytest.skip('not in this version of napari')
    without = shoot(viewer)
    viewer.cursor.position = (20, 30)
    model.visible = True
    assert (shoot(viewer) != without).any()
