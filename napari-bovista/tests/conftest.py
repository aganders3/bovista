"""Fixtures: napari viewers drawing with bovista, and what they should draw."""

from __future__ import annotations

import json
import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import numpy as np
import pytest
from qtpy.QtCore import QEvent, QPoint, QPointF, Qt
from qtpy.QtGui import QMouseEvent, QWheelEvent
from qtpy.QtWidgets import QApplication

import napari_bovista

CANVAS = (200, 300)  # height, width
SIZE = {'width': 300, 'height': 200, 'ratio': 1}  # the same, as a web page says it


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def make_viewer(make_napari_viewer):
    """Like ``make_napari_viewer``, with a small bovista canvas."""
    napari_bovista.install()

    def make(**kwargs):
        viewer = make_napari_viewer(**kwargs)
        viewer.window._qt_viewer.canvas.size = CANVAS
        return viewer

    yield make
    napari_bovista.uninstall()


@pytest.fixture
def viewer(make_viewer):
    return make_viewer()


@pytest.fixture
def viewer_3d(make_viewer):
    return make_viewer(ndisplay=3)


def canvas_of(viewer):
    return viewer.window._qt_viewer.canvas


def shoot(viewer):
    """The rendered canvas, as an (h, w, 3) int array."""
    from napari._qt.utils import QImg2array

    return QImg2array(canvas_of(viewer).screenshot())[..., :3].astype(int)


MIDDLE = CANVAS[0] // 2, CANVAS[1] // 2


def look_at_middle(viewer, angles=(0, 0, 0)):
    """``shoot`` (20, 20, 20) at 4 pixels per unit, by default along z."""
    camera = viewer.scene.camera
    camera.angles, camera.center, camera.zoom = angles, (20, 20, 20), 4
    return shoot(viewer)


def coordinates_under_pixels(viewer, layer, viewbox=(0, 0)):
    """(h, w, ndim) data coordinates under each canvas pixel's center, by napari's own picking."""
    h, w = canvas_of(viewer).size
    rows, cols = np.mgrid[:h, :w] + 0.5
    # canvas_to_world is affine, so three points define it
    origin, down, right = (
        np.array(viewer.canvas_to_world(p, viewbox)) for p in ((0, 0), (1, 0), (0, 1))
    )
    world = origin + rows[..., None] * (down - origin) + cols[..., None] * (right - origin)
    data = layer._transforms[1:].simplified.inverse(world.reshape(-1, world.shape[-1]))
    return np.asarray(data).reshape(h, w, -1)


def data_under_pixels(viewer, layer, viewbox=(0, 0)):
    """Data index under each canvas pixel's center.

    Returns (h, w, ndim) indices, and a mask of the pixels far enough from a
    voxel edge for rounding not to matter.
    """
    data = coordinates_under_pixels(viewer, layer, viewbox)
    index = np.floor(data + 0.5).astype(int)
    shown = list(layer._slice_input.displayed)[-2:]  # the depth in 3D is arbitrary
    clear = np.all(np.abs(data + 0.5 - np.round(data + 0.5))[..., shown] > 1e-2, axis=-1)
    return index, clear


def expected_2d(viewer, layer, colors, background, viewbox=(0, 0)):
    """Pixels napari's model says should be there. ``colors`` maps values to RGBA."""
    index, clear = data_under_pixels(viewer, layer, viewbox)
    data = np.asarray(layer.data[0] if layer.multiscale else layer.data)
    inside = np.all((index >= 0) & (index < data.shape), axis=-1)
    values = data[tuple(np.moveaxis(index.clip(0, np.array(data.shape) - 1), -1, 0))]
    rgba = np.asarray(colors(values), dtype=float)
    alpha = rgba[..., 3:] * layer.opacity
    image = rgba[..., :3] * alpha + np.asarray(background) * (1 - alpha)
    image[~inside] = background
    return image * 255, clear


def assert_draws(viewer, layer, colors, tolerance=1.0):
    background = np.asarray(canvas_of(viewer).bgcolor[:3])
    expected, clear = expected_2d(viewer, layer, colors, background)
    error = np.abs(shoot(viewer) - expected).max(axis=-1)
    assert clear.mean() > 0.5
    assert error[clear].max() <= tolerance, f'{(error[clear] > tolerance).mean():.1%} of pixels differ'


def image_colors(layer):
    low, high = layer.contrast_limits

    def colors(values):
        t = ((values.astype(float) - low) / (high - low)).clip(0, 1) ** layer.gamma
        return layer.colormap.map(t.ravel()).reshape(*values.shape, 4)

    return colors


def wait_until_loaded(qtbot, viewer):
    def loaded():
        shoot(viewer)
        adapters = [a for a in canvas_of(viewer).layer_to_visual.values() if hasattr(a, '_loading')]
        assert not any(a._loading or a._visual.wanted_keys() or a._visual.pending_count() for a in adapters)

    qtbot.waitUntil(loaded, timeout=10000)


def set_frame(viewer):
    """5 pixels per unit, from world (0, 0) to (40, 60)."""
    viewer.scene.camera.center = (0, 20, 30)
    viewer.scene.camera.zoom = 5


# -- web -----------------------------------------------------------------------
def decode(message):
    """What the page's ``decode`` does."""
    length = int.from_bytes(message[:4], 'little')

    def array(value):
        if '$array' not in value:
            return value
        dtype, shape, offset = value['$array']
        assert (4 + length + offset) % 8 == 0
        return np.frombuffer(message, dtype, int(np.prod(shape)), 4 + length + offset).reshape(shape)

    return json.loads(message[4 : 4 + length], object_hook=array)


def socket_url(url):
    """Where the page at ``url`` connects to."""
    return url.replace('http', 'ws', 1).replace('/?', '/socket?')


@pytest.fixture
def static_page(monkeypatch, tmp_path):
    """Lets the server start without the page being built."""
    from napari_bovista.web import server

    (tmp_path / 'pkg').mkdir()
    (tmp_path / 'pkg' / 'bovista.js').touch()
    (tmp_path / 'index.html').write_text('the page')
    monkeypatch.setattr(server, 'STATIC', tmp_path)


# -- mouse ---------------------------------------------------------------------
LEFT, RIGHT, NONE = Qt.MouseButton.LeftButton, Qt.MouseButton.RightButton, Qt.MouseButton.NoButton
NO_KEYS = Qt.KeyboardModifier.NoModifier


def send_mouse(viewer, kind, x, y, button=NONE, buttons=NONE, modifiers=NO_KEYS):
    widget = canvas_of(viewer).native
    widget._translator._last_move_time = 0  # moves are throttled
    pos = QPointF(x, y)
    QApplication.sendEvent(widget, QMouseEvent(kind, pos, pos, button, buttons, modifiers))


def drag(viewer, *points, button=LEFT, modifiers=NO_KEYS):
    send_mouse(viewer, QEvent.Type.MouseButtonPress, *points[0], button, button, modifiers)
    for point in points[1:]:
        send_mouse(viewer, QEvent.Type.MouseMove, *point, NONE, button, modifiers)
    send_mouse(viewer, QEvent.Type.MouseButtonRelease, *points[-1], button, NONE, modifiers)


def wheel(viewer, x, y, notches, modifiers=NO_KEYS):
    pos = QPointF(x, y)
    QApplication.sendEvent(
        canvas_of(viewer).native,
        QWheelEvent(pos, pos, QPoint(), QPoint(0, 120 * notches), NONE, modifiers, Qt.ScrollPhase.NoScrollPhase, False),
    )
