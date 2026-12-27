"""The web canvas when frames are drawn here and sent as video."""

from __future__ import annotations

import json

import numpy as np
import pytest
from napari.components import ViewerModel

av = pytest.importorskip('av')

from napari_bovista.web.session import Session  # noqa: E402
from napari_bovista.web.video import STRIP_ROWS, VideoEncoder  # noqa: E402

SIZE = {'width': 300, 'height': 200, 'ratio': 1}


def read(message):
    """The JSON part of a message, with bytes for its one array."""
    length = int.from_bytes(message[:4], 'little')

    def array(value):
        if '$array' not in value:
            return value
        _, (size,), offset = value['$array']
        return message[4 + length + offset :][:size]

    return json.loads(message[4 : 4 + length], object_hook=array)


class Screen:
    """Shows messages like the page's ``video.js``."""

    def __init__(self):
        self.pixels = None

    def show(self, message):
        if 'image' in message:
            codec = av.CodecContext.create('png', 'r')
            (frame,) = [*codec.decode(av.Packet(message['image'])), *codec.decode(None)]
            rows = frame.to_ndarray(format='rgb24')
            self.pixels[message['top'] : message['top'] + len(rows)] = rows
            return
        if message['codec']:
            self.codec = av.CodecContext.create('h264', 'r')
            self.codec.flags |= av.codec.context.Flags.low_delay
            self.codec.thread_count = 1
        (frame,) = self.codec.decode(av.Packet(message['video']))
        width, height = message['size']
        self.pixels = frame.to_ndarray(format='rgb24')[:height, :width].copy()


class Page:
    """Stands in for the browser. Answers only when told to, or if ``answers``."""

    def __init__(self, viewer, answers=True):
        self.messages, self.states, self.screen = [], [], Screen()
        self.answers = answers
        self.session = Session(viewer, self._receive, SIZE, 'server')

    def _receive(self, message):
        if isinstance(message, dict):
            if message['type'] == 'state':
                self.states.append(message)
            return
        self.messages.append(read(message))
        self.screen.show(self.messages[-1])
        if self.answers:
            self.answer()

    def answer(self, **kwargs):
        self.session.receive({'type': 'drawn', **kwargs})

    def count(self, kind):
        return sum(kind in m for m in self.messages)

    def native(self):
        return self.session.canvas.native


@pytest.fixture
def show(qtbot):
    pages = []

    def make(viewer, **kwargs):
        pages.append(Page(viewer, **kwargs))
        return pages[-1]

    yield make
    for page in pages:
        page.session.close()


def make_viewer():
    viewer = ViewerModel()
    y, x = np.mgrid[:200, :300]
    viewer.add_image(np.stack([y, x * 0.8, 255 - y], -1).astype(np.uint8))
    return viewer


@pytest.mark.parametrize('shape', [(200, 300), (201, 299)])
def test_colors_survive_the_video(shape):
    y, x = np.mgrid[: shape[0], : shape[1]]
    frame = np.stack([y, x * 0.8, 255 - y, y * 0 + 255], -1).astype(np.uint8)
    encoder, screen = VideoEncoder(), Screen()
    for i in range(3):
        moved = np.roll(frame, 5 * i, axis=1)
        message = read(encoder.encode(moved))
        assert (message['codec'] is not None) == (i == 0)
        screen.show(message)
        difference = np.abs(screen.pixels.astype(int) - moved[..., :3])
        assert screen.pixels.shape == (*shape, 3)
        assert difference.mean() < 3


def test_a_still_view_becomes_exact(show, qtbot):
    page = show(make_viewer())
    strips = -(-SIZE['height'] // STRIP_ROWS)
    qtbot.waitUntil(lambda: page.count('image') == strips, timeout=3000)
    np.testing.assert_array_equal(page.screen.pixels, page.native()._frame[..., :3])
    count = len(page.messages)
    page.session.canvas.update()  # nothing changed, so nothing is sent
    qtbot.wait(300)
    assert len(page.messages) == count


def test_moving_sends_video_with_one_key_frame(show, qtbot):
    viewer = make_viewer()
    page = show(viewer)
    qtbot.waitUntil(lambda: page.count('video') == 1)
    for i in range(5):
        viewer.camera.zoom *= 1.1
        qtbot.waitUntil(lambda i=i: page.count('video') == i + 2)
    assert [bool(m['codec']) for m in page.messages if 'video' in m] == [True] + [False] * 5


def test_a_slow_page_gets_fewer_frames(show, qtbot):
    viewer = make_viewer()
    page = show(viewer, answers=False)
    limit = page.native().max_unanswered
    for _ in range(3 * limit):
        viewer.camera.zoom *= 1.1
        qtbot.wait(20)
    assert len(page.messages) == limit
    page.answer()
    qtbot.waitUntil(lambda: len(page.messages) == limit + 1)
    assert 'video' in page.messages[-1]  # with the latest view
    np.testing.assert_array_equal(page.native()._frame, page.native()._ready_gpu().render_to_array())


def test_moving_interrupts_sharpening(show, qtbot):
    viewer = make_viewer()
    page = show(viewer, answers=False)
    page.native().max_unanswered = 1
    qtbot.waitUntil(lambda: page.count('video') == 1)
    qtbot.wait(300)
    page.answer()
    qtbot.waitUntil(lambda: page.count('image') == 1)
    viewer.camera.zoom *= 2
    page.answer()
    qtbot.waitUntil(lambda: len(page.messages) == 3)
    assert 'video' in page.messages[-1]


def test_resizing_and_failures_start_a_new_stream(show, qtbot):
    page = show(make_viewer())
    qtbot.waitUntil(lambda: page.count('video') == 1)
    page.session.receive({'type': 'resize', 'width': 201, 'height': 101, 'ratio': 1})
    qtbot.waitUntil(lambda: page.count('video') == 2)
    assert page.messages[-1]['size'] == [201, 101]
    assert page.messages[-1]['codec']
    page.answers = False
    page.native()._unanswered = 1
    page.answer(failed=True)
    qtbot.waitUntil(lambda: page.count('video') == 3)
    assert [m for m in page.messages if 'video' in m][-1]['codec']


def test_controls_update_without_a_new_picture(show, qtbot):
    viewer = make_viewer()
    page = show(viewer)
    qtbot.waitUntil(lambda: page.count('video') == 1)
    viewer.layers[0].name = 'renamed'
    qtbot.waitUntil(lambda: page.states[-1]['layers'][0]['name'] == 'renamed')
    assert page.count('video') == 1


def test_server_says_what_draws(qtbot):
    import threading
    import urllib.request

    from napari_bovista.web import serve

    server = serve(ViewerModel(), port=0, render='server')
    result = []
    thread = threading.Thread(target=lambda: result.append(urllib.request.urlopen(server.url.replace('?', 'settings.json?')).read()))
    thread.start()
    thread.join(5)
    server.close()
    assert json.loads(result[0])['render'] == 'server'
    assert 'server' in json.loads(result[0])['renders']
    with pytest.raises(ValueError, match='render must be'):
        serve(ViewerModel(), port=0, render='elsewhere')


def test_a_page_chooses_what_draws(qtbot, monkeypatch):
    from napari_bovista.web import serve, server as server_module
    from napari_bovista.web.widgets import RemoteWidget, VideoWidget

    monkeypatch.setattr(server_module, '_why_not', lambda render: None)
    server = serve(make_viewer(), port=0)
    try:
        for asked, widget in [
            ({}, RemoteWidget), ({'render': 'server'}, VideoWidget), ({'render': 'browser'}, RemoteWidget),
            ({'render': 'elsewhere'}, RemoteWidget),
        ]:
            server.viewer.camera.zoom = 3
            server._on_message(object(), {'type': 'hello', **SIZE, **asked})
            assert isinstance(server.session.canvas.native, widget)
        assert server.viewer.camera.zoom == 3  # only the first page fits the view
        server.renders = ['browser']
        server._on_message(object(), {'type': 'hello', **SIZE, 'render': 'server'})
        assert isinstance(server.session.canvas.native, RemoteWidget)
    finally:
        server.close()


def test_the_page_hears_when_nothing_can_be_drawn(show, qtbot, monkeypatch):
    from napari_bovista.web.widgets import VideoWidget

    def fail(self):
        raise RuntimeError('no GPU')

    monkeypatch.setattr(VideoWidget, '_ready_gpu', fail)
    notices = []
    monkeypatch.setattr(Session, '_on_notification', lambda self, notification: notices.append(notification.message))
    page = show(make_viewer())
    qtbot.waitUntil(lambda: bool(page.states))  # so it has its controls
    page.session.canvas.update()
    qtbot.wait(50)
    assert notices == ["Couldn't draw the picture: no GPU"]


class Slices:
    """A level of a time series that logs what's read, and can be made to wait."""

    dtype, ndim = np.dtype(np.uint8), 4

    def __init__(self, size, gate):
        self.shape, self.gate, self.read = (6, size, size, size), gate, []

    @property
    def size(self):
        return int(np.prod(self.shape))

    def __getitem__(self, index):
        if self.shape[1] > 16:
            self.read += np.arange(6)[index[0]].ravel().tolist()
            self.gate.wait(5)
        values = np.arange(40, 280, 40, np.uint8).reshape(6, 1, 1, 1)
        return np.broadcast_to(values, self.shape)[index]


@pytest.fixture
def series():
    import threading

    gate = threading.Event()
    gate.set()
    viewer = ViewerModel()
    viewer.dims.ndisplay = 3
    levels = [Slices(64, gate), Slices(16, gate)]
    viewer.add_image(levels, multiscale=True, contrast_limits=(0, 255), rendering='mip', interpolation3d='nearest')
    viewer.dims.set_point(0, 0)
    viewer.camera.zoom = 4
    yield viewer, levels[0], gate
    gate.set()


def brightest(page):
    frame = page.native()._frame
    return None if frame is None else int(frame[..., :3].max())


def test_a_slice_is_shown_once_its_all_there(show, qtbot, series):
    viewer, level, gate = series
    page = show(viewer)
    qtbot.waitUntil(lambda: not page.session.canvas.is_loading and brightest(page) == 40)
    gate.clear()
    page.session._playing = 0  # so it waits longer
    viewer.dims.set_current_step(0, 3)
    qtbot.waitUntil(lambda: 3 in level.read)
    qtbot.wait(700)
    assert brightest(page) == 40
    assert page.session.canvas.is_waiting_for_slice
    gate.set()
    qtbot.waitUntil(lambda: brightest(page) == 160)
    assert not page.session.canvas.is_waiting_for_slice

    # without playing, there's something to see sooner
    page.session._playing = None
    gate.clear()
    viewer.dims.set_current_step(0, 5)
    qtbot.waitUntil(lambda: brightest(page) == 240, timeout=2000)  # the coarse level
    assert page.session.canvas.is_waiting_for_slice


def test_playing_loads_ahead_and_never_shows_parts(show, qtbot, series):
    viewer, level, gate = series
    page = show(viewer)
    qtbot.waitUntil(lambda: not page.session.canvas.is_loading)
    page.session.receive({'type': 'command', 'name': 'play', 'arguments': {'axis': 0}})
    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 2, timeout=5000)
    qtbot.waitUntil(lambda: 3 in level.read)
    assert viewer.dims.current_step[0] == 2  # before it's time for that
    gate.clear()
    qtbot.wait(500)
    stuck = viewer.dims.current_step[0]
    qtbot.wait(300)
    assert viewer.dims.current_step[0] == stuck  # waits for the one after
    assert not page.session.canvas.is_waiting_for_slice
    gate.set()
    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 0, timeout=5000)
    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 2, timeout=5000)
    assert sorted(set(level.read)) == list(range(6))


def test_what_cant_be_loaded_doesnt_stop_playing(show, qtbot, series, monkeypatch):
    viewer, level, gate = series
    page = show(viewer)
    qtbot.waitUntil(lambda: not page.session.canvas.is_loading)

    def fail(self, index):
        raise OSError('broken')

    monkeypatch.setattr(level.gate, 'wait', lambda timeout: fail(None, None))
    with pytest.warns(UserWarning, match='failed'):
        page.session.receive({'type': 'command', 'name': 'play', 'arguments': {'axis': 0}})
        qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 4, timeout=5000)
