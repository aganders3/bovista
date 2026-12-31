"""Pages that may only look."""

from __future__ import annotations

import asyncio
import contextlib
import json
import time
from functools import partial
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import SIZE, decode, socket_url
from napari.components import ViewerModel
from tornado.websocket import WebSocketClosedError

from napari_bovista.transparency import set_transparency
from napari_bovista.web.session import PageSession, Session
from napari_bovista.web.spectator import SpectatorSession


class Page:
    def __init__(self, viewer, kind, size=SIZE):
        self.messages, self.frames = [], []
        self.session = kind(viewer, self._receive, size)

    def _receive(self, message):
        if isinstance(message, dict):
            json.dumps(message)
            self.messages.append(message)
        else:
            self.frames.append(decode(message))

    def last(self, qtbot):
        """The scene once nothing changes any more."""
        count = -1
        while count != len(self.frames):
            count = len(self.frames)
            if count:
                self.session.receive({'type': 'drawn', 'wanted': {}})
            qtbot.wait(30)
        return self.frames[-1]['scene']

    @property
    def state(self):
        return {k: v for m in self.messages if m['type'] == 'state' for k, v in m.items()}

    def drag(self, start, end):
        for event, (x, y), buttons in (('press', start, 1), ('move', end, 1), ('release', end, 0)):
            self.session.receive({'type': 'mouse', 'event': event, 'x': x, 'y': y, 'button': 0, 'buttons': buttons})


@pytest.fixture
def viewer(qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.random.default_rng(0).random((5, 40, 60)), name='picture')
    viewer.canvas.size = 200, 300
    viewer.reset_view()
    return viewer


@pytest.fixture
def show():
    pages = []

    def make(*args, **kwargs):
        pages.append(Page(*args, **kwargs))
        return pages[-1]

    yield make
    for page in pages:
        page.session.close()


def camera_of(thing):
    camera = thing.scene.camera
    return camera.center, camera.zoom, camera.angles


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_own_camera(viewer, show, qtbot, ndisplay):
    viewer.dims.ndisplay = ndisplay
    viewer.reset_view()
    main, one, other = show(viewer, Session), show(viewer, SpectatorSession), show(viewer, SpectatorSession)
    scenes = [page.last(qtbot) for page in (main, one, other)]
    assert scenes[0]['camera'] == scenes[1]['camera'] == scenes[2]['camera']

    before = camera_of(viewer)
    one.drag((100, 100), (130, 90))
    one.session.receive({'type': 'mouse', 'event': 'wheel', 'x': 9, 'y': 9, 'dx': 0, 'dy': 120, 'button': 0, 'buttons': 0})
    one.session.receive({'type': 'pinch', 'x': 50, 'y': 50, 'dx': 3, 'dy': 4, 'scale': 1.5})
    assert one.last(qtbot)['camera'] != scenes[0]['camera']
    assert main.last(qtbot)['camera'] == other.last(qtbot)['camera'] == scenes[0]['camera']
    assert camera_of(viewer) == before
    assert (one.state['following'], other.state['following']) == (False, True)

    viewer.scene.camera.zoom *= 2  # only the one that follows does
    own = one.last(qtbot)['camera']
    assert other.last(qtbot)['camera'] == main.last(qtbot)['camera'] != own
    one.session.receive({'type': 'follow'})
    assert one.last(qtbot)['camera'] == main.last(qtbot)['camera']


def test_everything_in_the_viewers_canvas_is_in_another_shape(viewer, show, qtbot):
    page = show(viewer, SpectatorSession, {'width': 150, 'height': 900, 'ratio': 2})
    zoom, center, _ = page.session.view.scene.camera.zoom, page.session.view.scene.camera.center, None
    assert zoom == pytest.approx(viewer.scene.camera.zoom / 2)
    assert center == viewer.scene.camera.center
    page.session.receive({'type': 'resize', 'width': 600, 'height': 900, 'ratio': 1})
    assert page.session.view.scene.camera.zoom == pytest.approx(viewer.scene.camera.zoom * 2)
    assert page.last(qtbot)['size'] == [600, 900]
    assert tuple(viewer.canvas.size) == (200, 300)


def test_made_up_answers(viewer, show, qtbot):
    """They don't get more frames than others, nor chunks that don't exist."""
    page = show(viewer, SpectatorSession)
    page.last(qtbot)
    widget = page.session.canvas.native
    for _ in range(50):
        page.session.receive({'type': 'drawn', 'wanted': {}})
    count = len(page.frames)
    for zoom in (2, 3, 4):
        viewer.scene.camera.zoom = zoom
        qtbot.wait(20)
    assert len(page.frames) == count + 1
    ((visual_id, _),) = page.frames[-1]['scene']['visuals']
    page.session.receive({'type': 'drawn', 'wanted': {str(visual_id): [
        5, 0, 0, 0, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 0, 0.5, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    ]}})
    (visual,) = [reference() for reference in widget._gpu._streaming.values()]
    assert visual._wanted == [(0, 0, 0, 0, 0, 0)]


def test_warnings_come_once(viewer, show, qtbot):
    from napari.utils.notifications import notification_manager

    viewer.add_image(np.zeros((5, 40, 60)), units='s')
    viewer.layers[0].units = 'um'
    seen = []
    notification_manager.notification_ready.connect(seen.append)
    try:
        for page in (show(viewer, Session), show(viewer, SpectatorSession), show(viewer, SpectatorSession)):
            page.last(qtbot)
    finally:
        notification_manager.notification_ready.disconnect(seen.append)
    assert len([n for n in seen if 'units' in str(n.message)]) == 1


def test_fit_is_for_the_own_view(viewer, show, qtbot):
    page = show(viewer, SpectatorSession, {'width': 600, 'height': 400, 'ratio': 1})
    before, fits = camera_of(viewer), []
    viewer.events.reset_view.connect(lambda event: fits.append(event))
    page.drag((10, 10), (200, 100))
    page.session.receive({'type': 'home'})
    assert page.session.view.scene.camera.zoom == pytest.approx(viewer.scene.camera.zoom * 2)
    assert camera_of(viewer) == before
    assert not fits


def test_changes_of_the_view_bring_it_back(viewer, show, qtbot):
    page = show(viewer, SpectatorSession)
    for change in (
        lambda: setattr(viewer.dims, 'ndisplay', 3), viewer.dims.roll, lambda: setattr(viewer.canvas.grid, 'enabled', True),
    ):
        page.drag((10, 10), (100, 80))
        assert not page.session.view.is_following
        change()
        viewer.reset_view()
        assert page.session.view.is_following
        assert camera_of(page.session.view) == camera_of(viewer)


def test_sees_what_changes(viewer, show, qtbot):
    page = show(viewer, SpectatorSession)
    page.last(qtbot)
    viewer.dims.set_current_step(0, 3)
    viewer.add_points([[3, 5, 5]], name='dots')
    assert len(page.last(qtbot)['visuals']) == 2
    page.session._send_state()
    assert page.state['sliders'][0]['step'] == 3
    assert [layer['name'] for layer in page.state['layers']] == ['dots', 'picture']
    assert page.state['active'] is None  # its settings are not for them
    viewer.layers.remove('dots')
    assert len(page.last(qtbot)['visuals']) == 1


def test_transparency_is_the_viewers(viewer, show, qtbot):
    page = show(viewer, SpectatorSession)
    set_transparency(viewer, 'peeled', layers=3)
    assert page.last(qtbot)['transparency'] == {'type': 'peeled', 'layers': 3, 'innerSurfaces': False}
    with pytest.raises(AttributeError):
        page.session.receive({'type': 'command', 'name': 'transparency', 'arguments': {'mode': 'weighted'}})


def test_mouse_does_not_reach_the_layers(viewer, show, qtbot):
    labels = viewer.add_labels(np.zeros((5, 40, 60), int))
    main, page = show(viewer, Session), show(viewer, SpectatorSession)
    labels.mode = 'paint'
    calls = []
    viewer.mouse_drag_callbacks.append(lambda *args: calls.append(args))
    viewer.mouse_move_callbacks.append(lambda *args: calls.append(args))
    circle = viewer.canvas.overlays._brush_circle
    before = circle.position, circle.visible, viewer.cursor.position
    assert circle.visible
    viewer.mouse_over_canvas = True
    page.drag((100, 100), (150, 90))
    assert not np.any(labels.data)
    assert not calls
    assert (circle.position, circle.visible, viewer.cursor.position) == before
    assert not page.session.view.is_following  # though painting stops the viewer's camera from moving
    # and the brush is only drawn for who has it
    assert len(page.last(qtbot)['visuals']) < len(main.last(qtbot)['visuals'])


def test_only_a_few_messages_are_known():
    def known(kind):
        return {name for name in dir(kind) if name.startswith('_receive_')}

    # whatever is added here must not change the viewer
    assert known(PageSession) == {'_receive_drawn', '_receive_error', '_receive_pinch'}
    assert known(SpectatorSession) - known(PageSession) == {
        '_receive_resize', '_receive_mouse', '_receive_home', '_receive_follow',
    }


@pytest.mark.parametrize('message', [
    {'type': 'command', 'name': 'remove'}, {'type': 'command', 'name': 'step', 'arguments': {'axis': 0, 'value': 1}},
    {'type': 'set'}, {'type': 'key', 'event': 'press', 'key': 'Delete'}, {'type': 'leave'}, {'type': 'console_run', 'code': '1'},
    {'type': 'run_script', 'url': 'https://example.org/x.py'}, {'type': 'pinch', 'x': float('nan'), 'y': 0, 'dx': 0, 'dy': 0, 'scale': 1},
])
def test_refuses_the_rest(viewer, show, message):
    page = show(viewer, SpectatorSession)
    with pytest.raises((AttributeError, ValueError)):
        page.session.receive(message)


def test_size_has_limits(viewer, show):
    page = show(viewer, SpectatorSession, {'width': 10**9, 'height': -5, 'ratio': 10**9})
    assert max(page.session.canvas.native.physical_size()) <= 8192
    page.session.close()
    for size in ({'width': 10**9, 'height': 10**9, 'ratio': 2}, {'width': 2560, 'height': 1440, 'ratio': 2}):
        session = SpectatorSession(viewer, lambda message: None, size, 'server')
        width, height = session.canvas.native.physical_size()
        session._receive_resize({'type': 'resize', **size})
        assert session.canvas.native.physical_size() == (width, height)
        session.close()
        assert 0.99 < width * height / (3840 * 2160) < 1.01


def test_drawing_for_others_leaves_time_for_the_viewer(viewer, show, qtbot, server):
    server._on_message(Socket(is_view=False), {'type': 'hello', **SIZE})
    for _ in range(4):
        server._on_message(Socket(is_view=True), {'type': 'hello', **SIZE})
    widgets = [spectator.canvas.native for spectator in server.spectators.values()]

    def frames(widgets):
        times = []

        def draw(widget):
            start = time.perf_counter()
            time.sleep(0.02)
            times.append((widget, start, time.perf_counter()))
            widget.update()  # as if it always moved
            return b''

        for widget in widgets:
            widget._next_message, widget.max_unanswered = partial(draw, widget), 10**9
            widget.update()
        qtbot.waitUntil(lambda: len(times) >= 8)
        for widget in widgets:
            widget._next_message = lambda: None
        return times

    def rests(times):
        return [start - end for (_, _, end), (_, start, _) in zip(times, times[1:], strict=False)]

    alone = frames(widgets[:1])  # those that don't move don't need any time
    assert 0.018 < min(rests(alone)) and np.median(rests(alone)) < 0.04
    together = frames(widgets)
    assert min(rests(together)) > 0.018
    assert {widget for widget, *_ in together[:4]} == set(widgets)  # they take turns
    assert max(rests(frames([server.session.canvas.native]))) < 0.018


@pytest.mark.parametrize('size', [{'ratio': float('nan')}, {'width': float('nan')}])
def test_size_has_to_be_a_number(viewer, show, size):
    with pytest.raises(ValueError):
        show(viewer, SpectatorSession, SIZE | size)


def test_selections_and_text_follow_the_own_zoom(show, qtbot):
    viewer = ViewerModel()
    text = {'string': ['a', 'b'], 'scaling': True, 'size': 12}
    points = viewer.add_points([[10, 10], [50, 50]], size=5, text=text)
    points.selected_data = {0}
    viewer.canvas.size = 200, 300
    viewer.reset_view()
    page = show(viewer, SpectatorSession)
    page.last(qtbot)
    (adapter,) = page.session.canvas.layer_to_visual.values()
    calls = []
    for name in ('_update_highlight', '_update_text'):
        def update(gpu, name=name, original=getattr(adapter, name)):
            calls.append(name)
            return original(gpu)

        setattr(adapter, name, update)
    page.session.view.scene.camera.zoom *= 8
    page.last(qtbot)
    assert calls == ['_update_text', '_update_highlight']
    viewer.camera.zoom *= 2
    page.last(qtbot)
    assert len(calls) == 2


def test_does_not_load_for_the_viewer(show, qtbot, monkeypatch):
    viewer = ViewerModel()
    layer = viewer.add_image(np.zeros((40, 60)))
    calls = []
    monkeypatch.setattr(type(layer), '_update_draw', lambda *args, **kwargs: calls.append(kwargs))
    show(viewer, SpectatorSession).last(qtbot)
    assert not calls
    show(viewer, Session).last(qtbot)
    assert calls


def test_nothing_is_left_after_closing(viewer, qtbot):
    def count():
        groups = (
            viewer.events, viewer.dims.events, viewer.scene.camera.events, viewer.canvas.events, viewer.layers.events,
            viewer.canvas.grid.events, viewer.layers[0].events, viewer.cursor.events,
        )
        return sum(len(emitter.callbacks) for group in groups for emitter in [group, *group.emitters.values()])

    before = count()
    page = Page(viewer, SpectatorSession)
    page.last(qtbot)
    page.session.close()
    assert count() == before


# -- the server ---------------------------------------------------------------------
@pytest.fixture
def server(viewer, static_page):
    from napari_bovista.web.server import serve

    server = serve(viewer, port=0, console=True)
    yield server
    server.close()


def run(server, coroutine):
    return asyncio.run_coroutine_threadsafe(coroutine, server._loop).result(5)


def test_tokens_only_open_their_own(server):
    from tornado.httpclient import AsyncHTTPClient, HTTPClientError

    base = f'http://127.0.0.1:{server.port}'

    async def get(path, token, cookie=''):
        try:
            response = await AsyncHTTPClient().fetch(
                f'{base}{path}?token={token}' if token else base + path, headers={'Cookie': cookie}, follow_redirects=False
            )
        except HTTPClientError as e:
            return e.response
        return response

    assert json.loads(run(server, get('/settings.json', server.token)).body)['console']
    settings = json.loads(run(server, get('/view/settings.json', server.view_token)).body)
    assert settings['viewOnly']
    assert not settings['console']
    for path, token in (
        ('/settings.json', server.view_token), ('/view/settings.json', server.token), ('/view/settings.json', None),
        ('/socket', server.view_token), ('/view/socket', server.token),
    ):
        assert run(server, get(path, token)).code == 403

    # the cookie too
    response = run(server, get('/view/', server.view_token))
    assert (response.code, response.headers['Location']) == (302, './')
    cookie = response.headers['Set-Cookie']
    assert 'Path=/view/' in cookie
    pair = cookie.split(';')[0]
    assert server.token not in cookie
    assert run(server, get('/view/settings.json', None, pair)).code == 200
    assert run(server, get('/settings.json', None, pair)).code == 403
    assert run(server, get('/settings.json', None, pair.replace('-view', ''))).code == 403


class Socket:
    """One that nobody is at the other end of."""

    is_over = False

    def __init__(self, is_view):
        self.is_view = is_view

    async def write_message(self, message, binary=False):
        pass

    def end(self):
        pass


def connect(server, url, qtbot, count):
    from tornado.httpclient import HTTPRequest
    from tornado.websocket import websocket_connect

    async def go():
        page = await websocket_connect(HTTPRequest(socket_url(url), validate_cert=False))
        await page.write_message(json.dumps({'type': 'hello', **SIZE}))
        return page

    page = run(server, go())
    qtbot.waitUntil(lambda: len(server.spectators) == count)
    return page


def test_many_at_once(server, qtbot):
    server._on_message(Socket(is_view=False), {'type': 'hello', **SIZE})
    pages = [connect(server, server.view_url, qtbot, i) for i in (1, 2, 3)]
    assert server.session is not None  # they don't take over
    qtbot.waitUntil(lambda: server.session._state()['spectators'] == 3)

    async def send(message):
        await pages[0].write_message(json.dumps(message))

    for message in ({'type': 'command', 'name': 'remove'}, {'type': 'console_run', 'code': 'viewer.layers.clear()'},
                    {'type': 'console_interrupt'}, {'type': 'run_script', 'url': 'http://127.0.0.1/x.py'}):
        run(server, send(message))
    run(server, send({'type': 'home'}))
    qtbot.waitUntil(lambda: not next(iter(server.spectators.values())).view.is_following)
    assert len(server.viewer.layers) == 1
    assert not server._is_running_script

    pages[1].close()
    qtbot.waitUntil(lambda: len(server.spectators) == 2)


def test_only_who_has_control_interrupts_the_console(server, qtbot, monkeypatch):
    calls = []
    monkeypatch.setattr(server.console, 'interrupt', lambda: calls.append(1))
    spectator = connect(server, server.view_url, qtbot, 1)
    first = connect(server, server.url, qtbot, 1)
    qtbot.waitUntil(lambda: server.session is not None)
    socket, message = server._socket, json.dumps({'type': 'console_interrupt'})

    async def send(page, *messages):
        for each in messages:
            await page.write_message(each)

    run(server, send(spectator, message, json.dumps({'type': 'home'})))  # they stay in order
    qtbot.waitUntil(lambda: not next(iter(server.spectators.values())).view.is_following)
    assert not calls
    run(server, send(first, message))
    qtbot.waitUntil(lambda: calls == [1])

    connect(server, server.url, qtbot, 1)
    qtbot.waitUntil(lambda: socket.is_over)
    socket.on_message(message)  # the page that was replaced takes a while to close
    assert calls == [1]


def test_only_so_many(server, qtbot, monkeypatch):
    from napari_bovista.web import server as module

    monkeypatch.setattr(module, 'MAX_SPECTATORS', 1)
    connect(server, server.view_url, qtbot, 1)
    page = connect(server, server.view_url, qtbot, 1)

    async def read():
        return json.loads(await page.read_message()), await page.read_message()

    future = asyncio.run_coroutine_threadsafe(read(), server._loop)
    qtbot.waitUntil(future.done)
    assert future.result() == ({'type': 'full'}, None)  # and closed, so it can't try again later


def test_floods_are_cut_off(server, qtbot, monkeypatch):
    from napari_bovista.web import server as module

    monkeypatch.setattr(module, 'MAX_MESSAGES_PER_SECOND', 50)
    fine, fast, large = (connect(server, server.view_url, qtbot, i) for i in (1, 2, 3))

    async def flood():
        await fine.write_message(json.dumps({'type': 'home'}))
        with contextlib.suppress(WebSocketClosedError):  # it can be cut off before all are written
            for _ in range(200):
                await fast.write_message(json.dumps({'type': 'home'}))
        with contextlib.suppress(WebSocketClosedError):
            await large.write_message(json.dumps({'type': 'error', 'message': 'x' * 2**20}))

    run(server, flood())
    qtbot.waitUntil(lambda: len(server.spectators) == 1)
    (session,) = server.spectators.values()
    qtbot.waitUntil(lambda: not session.view.is_following)


def test_data_stays_here_if_drawn_here(viewer, monkeypatch, server):
    from napari_bovista.web import server as module

    monkeypatch.setattr(module, '_has_wasm', lambda: True)
    drawn_here = module.serve(viewer, port=0, render='server')
    try:
        assert drawn_here.view_renders == ['server']
        assert drawn_here.renders == ['browser', 'server']
        made = []
        monkeypatch.setattr(module, 'SpectatorSession', lambda *args: made.append(args[3]) or SimpleNamespace(close=lambda: None))
        drawn_here._on_message(Socket(is_view=True), {'type': 'hello', **SIZE, 'render': 'browser'})
        assert made == ['server']
    finally:
        drawn_here.close()


def test_the_command_can_start():
    """Nothing else imports that file."""
    import subprocess
    import sys

    done = subprocess.run(
        [sys.executable, '-m', 'napari_bovista.web', '--help'], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.returncode == 0, done.stderr
    assert 'a Python console in the page' in ' '.join(done.stdout.split())


@pytest.mark.parametrize('has_window', [False, True])
def test_label_tools_act_once(viewer, make_viewer, show, has_window):
    """Every canvas shows them, but the layer only has one mouse."""
    if has_window:
        viewer = make_viewer()
    layer = viewer.add_labels(np.zeros((40, 60), int))
    viewer.reset_view()
    page = show(viewer, Session)
    show(viewer, SpectatorSession)

    def click(x, y, button=0, bit=1):
        for event, buttons in (('move', 0), ('press', bit), ('release', 0)):
            page.session.receive({
                'type': 'mouse', 'event': event, 'x': x, 'y': y, 'button': -1 if event == 'move' else button,
                'buttons': buttons,
            })

    layer.mode = 'polygon'
    for x, y in ((100, 60), (200, 60), (200, 140), (100, 140)):
        click(x, y)
    points = layer._overlays['polygon'].points
    assert len(points) == 5  # the last one follows the mouse
    click(100, 140, button=2, bit=2)  # takes one back
    assert layer._overlays['polygon'].points[:-1] == points[:3]


def test_next_to_a_window(make_viewer, show, qtbot):
    from conftest import canvas_of

    viewer = make_viewer()
    viewer.add_image(np.random.default_rng(0).random((40, 60)))
    before = camera_of(viewer)
    page = show(viewer, SpectatorSession, {'width': 600, 'height': 400, 'ratio': 1})
    page.drag((10, 10), (100, 80))
    assert page.last(qtbot)['size'] == [600, 400]
    assert camera_of(viewer) == before
    assert canvas_of(viewer).size == (200, 300)
