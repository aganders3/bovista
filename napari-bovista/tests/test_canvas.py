import gc
import weakref

import numpy as np
from conftest import assert_draws, canvas_of, image_colors, shoot
from napari.utils.notifications import notification_manager
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QMouseEvent, QWheelEvent
from qtpy.QtWidgets import QApplication

import napari_bovista
import napari_bovista.layers

LEFT, NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.NoButton


def send_mouse(viewer, kind, x, y, button=NONE, buttons=NONE):
    widget = canvas_of(viewer).native
    widget._translator._last_move_time = 0  # moves are throttled
    pos = QPointF(x, y)
    QApplication.sendEvent(
        widget, QMouseEvent(kind, pos, pos, button, buttons, Qt.KeyboardModifier.NoModifier)
    )


def drag(viewer, *points):
    send_mouse(viewer, QEvent.Type.MouseButtonPress, *points[0], LEFT, LEFT)
    for point in points[1:]:
        send_mouse(viewer, QEvent.Type.MouseMove, *point, NONE, LEFT)
    send_mouse(viewer, QEvent.Type.MouseButtonRelease, *points[-1], LEFT)


def wheel(viewer, x, y, notches):
    pos = QPointF(x, y)
    QApplication.sendEvent(
        canvas_of(viewer).native,
        QWheelEvent(
            pos, pos, QPoint(), QPoint(0, 120 * notches), NONE,
            Qt.KeyboardModifier.NoModifier, Qt.ScrollPhase.NoScrollPhase, False,
        ),
    )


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
