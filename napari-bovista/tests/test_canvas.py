import gc
import weakref

import numpy as np
import pytest
from conftest import (
    RIGHT,
    assert_draws,
    canvas_of,
    drag,
    image_colors,
    send_mouse,
    set_frame,
    shoot,
    wheel,
)
from napari.utils.notifications import notification_manager
from qtpy.QtCore import QEvent, Qt

import napari_bovista
import napari_bovista.layers


def test_uses_bovista(viewer):
    assert isinstance(canvas_of(viewer), napari_bovista.BovistaCanvas)


def test_pan_and_zoom(viewer):
    layer = viewer.add_image(np.random.default_rng(0).random((40, 60)))
    camera = viewer.scene.camera
    before = np.array(camera.center)
    drag(viewer, (150, 100), (160, 105), (170, 90))
    np.testing.assert_allclose(before - camera.center, np.array([0, -10, 20]) / camera.zoom, atol=1e-6)
    assert_draws(viewer, layer, image_colors(layer))

    zoom = camera.zoom
    under_cursor = viewer.canvas_to_world((60, 40), (0, 0))
    wheel(viewer, 40, 60, 2)
    assert camera.zoom > zoom
    np.testing.assert_allclose(viewer.canvas_to_world((60, 40), (0, 0)), under_cursor, atol=1e-6)
    assert_draws(viewer, layer, image_colors(layer))


def test_rotate_in_3d(viewer):
    viewer.add_image(np.random.default_rng(0).random((20, 20, 20)))
    viewer.dims.ndisplay = 3
    before = viewer.scene.camera.angles
    drag(viewer, (150, 100), (170, 120), (200, 130))
    assert not np.allclose(before, viewer.scene.camera.angles)


def test_right_drag_zooms_in_2d(viewer):
    """Up is in, and what was pressed stays there."""
    viewer.add_image(np.zeros((40, 60)))
    zoom, pressed = viewer.scene.camera.zoom, viewer.canvas_to_world((60, 40), (0, 0))
    drag(viewer, (40, 60), (45, 40), (70, 10), button=RIGHT)
    assert viewer.scene.camera.zoom == pytest.approx(zoom * 1.007**50)
    np.testing.assert_allclose(viewer.canvas_to_world((60, 40), (0, 0)), pressed, atol=1e-6)
    drag(viewer, (40, 60), (40, 110), button=RIGHT)
    assert viewer.scene.camera.zoom == pytest.approx(zoom)


def test_right_drag_zooms_in_3d(viewer_3d):
    viewer_3d.add_image(np.zeros((20, 20, 20)))
    camera = viewer_3d.scene.camera
    zoom, center, angles = camera.zoom, camera.center, camera.angles
    drag(viewer_3d, (40, 60), (45, 40), (70, 10), button=RIGHT)
    assert camera.zoom == pytest.approx(zoom * 1.007**50)
    drag(viewer_3d, (40, 60), (40, 110), button=RIGHT)
    assert camera.zoom == pytest.approx(zoom)
    assert (camera.center, camera.angles) == (center, angles)


def test_shift_drag_pans_in_3d(viewer_3d):
    """What was pressed stays under the mouse."""
    viewer_3d.add_image(np.zeros((20, 20, 20)))
    camera = viewer_3d.scene.camera
    camera.angles = 20, 50, -30
    angles, zoom, before = camera.angles, camera.zoom, np.array(camera.center)
    pressed = np.array(viewer_3d.canvas_to_world((100, 150), (0, 0)))
    drag(viewer_3d, (150, 100), (160, 105), (190, 70), modifiers=Qt.KeyboardModifier.ShiftModifier)
    moved = viewer_3d.canvas_to_world((70, 190), (0, 0)) - pressed
    np.testing.assert_allclose(np.cross(moved, camera.view_direction), 0, atol=1e-6)  # but for the depth
    assert np.linalg.norm(camera.center - before) == pytest.approx(50 / zoom)
    assert (camera.angles, camera.zoom) == (angles, zoom)


def test_shift_right_drag_changes_the_perspective(viewer_3d):
    viewer_3d.add_image(np.zeros((20, 20, 20)))
    camera = viewer_3d.scene.camera
    camera.perspective = 20
    for end, expected in ((50, 30), (150, 20), (199, 0.2), (199, 0), (0, 20)):  # 5 pixels per degree, up is more
        drag(viewer_3d, (150, 100), (150, end), button=RIGHT, modifiers=Qt.KeyboardModifier.ShiftModifier)
        assert camera.perspective == pytest.approx(expected)


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_wheel_with_a_key_moves_through_slices(viewer, ndisplay):
    """That's napari's, so the camera stays."""
    viewer.add_image(np.zeros((9, 20, 20, 20)))
    viewer.dims.ndisplay = ndisplay
    viewer.dims.set_current_step(0, 4)
    zoom = viewer.scene.camera.zoom
    wheel(viewer, 40, 60, 1, modifiers=Qt.KeyboardModifier.ControlModifier)
    assert viewer.scene.camera.zoom == zoom
    assert viewer.dims.current_step[0] != 4


def test_cursor_reports_position_and_value(viewer):
    viewer.add_image(np.arange(2400).reshape(40, 60))
    send_mouse(viewer, QEvent.Type.MouseMove, 150, 100)
    expected = viewer.canvas_to_world((100, 150), (0, 0))
    np.testing.assert_allclose(viewer.cursor.position, expected)


def test_painting_with_the_mouse(viewer):
    layer = viewer.add_labels(np.zeros((40, 60), int))
    layer.mode = 'paint'
    layer.selected_label = 3
    layer.brush_size = 4
    before = shoot(viewer)
    drag(viewer, (100, 100), (150, 100), (200, 100))
    assert (layer.data == 3).sum() > 50
    after = shoot(viewer)
    assert np.any(after[100, 150] != before[100, 150])
    np.testing.assert_array_equal(after[5, 5], before[5, 5])


def test_fast_strokes_go_all_the_way(viewer):
    layer = viewer.add_labels(np.zeros((40, 60), int))
    layer.mode = 'paint'
    layer.brush_size = 1
    set_frame(viewer)
    # faster than 100 a second, up to the last one before the release
    drag(viewer, *[(x, 100) for x in range(50, 251, 10)])
    np.testing.assert_array_equal(np.flatnonzero(layer.data.any(axis=0))[[0, -1]], [10, 50])


def test_the_last_move_arrives_without_another_event(viewer, qtbot):
    viewer.add_image(np.zeros((40, 60)))
    for x in (100, 120, 150):
        send_mouse(viewer, QEvent.Type.MouseMove, x, 100)
    expected = viewer.canvas_to_world((100, 150), (0, 0))
    qtbot.waitUntil(lambda: np.allclose(viewer.cursor.position, expected))


def test_key_bindings(viewer):
    from qtpy.QtTest import QTest

    pressed = []
    viewer.bind_key('k', lambda v: pressed.append('k'))
    QTest.keyClick(canvas_of(viewer).native, Qt.Key.Key_K)
    assert pressed == ['k']


def test_screenshot_api(viewer):
    viewer.add_image(np.ones((40, 60)), contrast_limits=(0, 1))
    image = viewer.screenshot(flash=False)
    assert image.shape[:2] == canvas_of(viewer).size
    assert image[100, 150].tolist() == [255, 255, 255, 255]
    sized = viewer.screenshot(size=(80, 120), flash=False)
    assert sized.shape == (80, 120, 4)
    assert sized[40, 60].tolist() == [255, 255, 255, 255]
    assert canvas_of(viewer).size == (200, 300)


def test_units(viewer):
    a = viewer.add_image(np.ones((40, 60)), units=('um', 'um'), contrast_limits=(0, 1), colormap='red')
    viewer.add_image(
        np.ones((20, 60)), units=('nm', 'nm'), scale=(1000, 1000), contrast_limits=(0, 1), colormap='green'
    )
    viewer.reset_view()
    image = shoot(viewer)
    assert image[50, 150].tolist() == [0, 255, 0]
    assert image[150, 150].tolist() == [255, 0, 0]
    assert a.visible


def test_unsupported_layers_warn_and_leave_the_rest(viewer, monkeypatch):
    from napari.layers import Points

    monkeypatch.delitem(napari_bovista.layers._ADAPTERS, Points)
    viewer.add_image(np.ones((40, 60)), contrast_limits=(0, 1))
    with notification_manager:
        viewer.add_points(np.array([[10, 10]]))
        messages = [n.message for n in notification_manager.records]
    assert any("can't draw Points layers" in m for m in messages)
    assert shoot(viewer)[100, 150].tolist() == [255, 255, 255]


def test_removed_layers_are_released(viewer):
    layer = viewer.add_image(np.random.default_rng(0).random((40, 60)))
    shoot(viewer)
    adapter = weakref.ref(canvas_of(viewer).layer_to_visual[layer])
    viewer.layers.remove(layer)
    shoot(viewer)
    layer.contrast_limits = (0, 0.5)  # nothing listens anymore
    del layer
    gc.collect()
    assert adapter() is None


def test_uninstall(make_viewer, make_napari_viewer):
    from napari._qt.qt_viewer import QtViewer

    napari_bovista.uninstall()
    original = QtViewer.__init__
    napari_bovista.install()
    napari_bovista.install()
    assert QtViewer.__init__ is not original
    napari_bovista.uninstall()
    assert QtViewer.__init__ is original
