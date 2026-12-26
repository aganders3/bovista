"""The web canvas, up to the messages it exchanges with a page."""

from __future__ import annotations

import json

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_bovista.web import remote
from napari_bovista.web.session import Session

SIZE = {'width': 300, 'height': 200, 'ratio': 1}


def decode(frame):
    """What the page's ``decode`` does."""
    length = int.from_bytes(frame[:4], 'little')

    def array(value):
        if '$array' not in value:
            return value
        dtype, shape, offset = value['$array']
        assert (4 + length + offset) % 8 == 0
        return np.frombuffer(frame, dtype, int(np.prod(shape)), 4 + length + offset).reshape(shape)

    return json.loads(frame[4 : 4 + length], object_hook=array)


class Page:
    """Stands in for the browser."""

    def __init__(self, viewer):
        self.frames, self.states, self.visuals = [], [], {}
        self.session = Session(viewer, self._receive, SIZE)

    def _receive(self, message):
        if isinstance(message, dict):
            self.states.append(message)
            return
        frame = decode(message)
        self.frames.append(frame)
        for kind, visual_id, *rest in frame['operations']:
            if kind == 'create':
                self.visuals[visual_id] = rest[0]
            elif kind == 'delete':
                del self.visuals[visual_id]

    def next_frame(self, qtbot, wanted=None):
        """Say the last frame was drawn, and return the operations and scene of the next."""
        count = len(self.frames)
        if count:
            self.session.receive({'type': 'drawn', 'wanted': wanted or {}})
        qtbot.waitUntil(lambda: len(self.frames) > count, timeout=2000)
        return self.frames[-1]

    def calls(self, name):
        return [op for op in self.frames[-1]['operations'] if op[0] == 'call' and op[2] == name]

    def mouse(self, event, x, y, **kwargs):
        buttons = 0 if event == 'release' else 1
        self.session.receive({
            'type': 'mouse', 'event': event, 'x': x, 'y': y, 'button': 0, 'buttons': buttons, **kwargs,
        })


@pytest.fixture
def show(qtbot):
    pages = []

    def make(viewer):
        pages.append(Page(viewer))
        return pages[-1]

    yield make
    for page in pages:
        page.session.close()


def test_chunks_are_sent_when_the_page_wants_them(show, qtbot):
    viewer = ViewerModel()
    data = np.arange(12 * 20, dtype=np.uint16).reshape(12, 20)
    viewer.add_image(data)
    page = show(viewer)
    page.next_frame(qtbot)
    assert list(page.visuals.values()) == ['Image']
    assert not page.calls('set_chunk_data_u16')

    ((visual_id, _),) = page.frames[-1]['scene']['visuals']
    page.next_frame(qtbot, {str(visual_id): [0, 0, 0, 0, 0, 0]})
    ((*_, args),) = page.calls('set_chunk_data_u16')
    assert args[:5] == [0, 0, 0, 0, 0]
    np.testing.assert_array_equal(args[5][0], data)


def test_a_moving_camera_sends_nothing_else(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((8, 20, 20), np.uint8))
    viewer.add_points(np.random.default_rng(0).random((50, 3)) * 20)
    viewer.dims.ndisplay = 3
    page = show(viewer)
    before = page.next_frame(qtbot)['scene']['camera']
    viewer.camera.angles = (10, 20, 30)
    frame = page.next_frame(qtbot)
    assert frame['operations'] == []
    assert frame['scene']['camera'] != before


def test_frames_wait_for_the_page(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 20)))
    page = show(viewer)
    page.next_frame(qtbot)
    for zoom in (2, 3, 4):
        viewer.camera.zoom = zoom
        qtbot.wait(20)
    assert len(page.frames) == 1
    page.next_frame(qtbot)
    qtbot.wait(20)
    assert len(page.frames) == 2


def test_one_frame_has_a_limited_amount_of_chunks(show, qtbot, monkeypatch):
    monkeypatch.setattr(remote, 'CHUNK_BYTES_PER_FRAME', 3 * 4 * 256 * 256)
    viewer = ViewerModel()
    viewer.add_image(np.zeros((1024, 1024), np.float32))
    page = show(viewer)
    page.next_frame(qtbot)
    ((visual_id, _),) = page.frames[-1]['scene']['visuals']
    keys = [(0, 0, 0, y, x, 0) for y in range(2) for x in range(4)]
    sent = []
    while len(sent) < len(keys):
        missing = [k for k in keys if list(k[:5]) not in sent]
        page.next_frame(qtbot, {str(visual_id): [i for k in missing for i in k]})
        new = [args[:5] for *_, args in page.calls('set_chunk_data_f32')]
        assert 0 < len(new) <= 3
        sent += new
    assert sorted(sent) == sorted(list(k[:5]) for k in keys)


def test_removed_layers_are_deleted_in_the_page(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 20)))
    viewer.add_points([[5, 5]])
    page = show(viewer)
    page.next_frame(qtbot)
    assert sorted(page.visuals.values()) == ['Image', 'Markers']
    viewer.layers.pop()
    page.next_frame(qtbot)
    viewer.camera.zoom *= 2
    page.next_frame(qtbot)
    assert list(page.visuals.values()) == ['Image']


def test_mouse_paints_labels(show, qtbot):
    viewer = ViewerModel()
    layer = viewer.add_labels(np.zeros((20, 30), int))
    page = show(viewer)
    viewer.reset_view()
    page.session.receive({'type': 'control', 'name': 'mode', 'layer': layer.name, 'value': 'paint'})
    page.mouse('press', 150, 100)
    page.mouse('release', 150, 100)
    assert layer.data[10, 15] == 1
    page.next_frame(qtbot)
    assert page.states[-1]['layers'][0]['mode'] == 'paint'


def test_wheel_and_keys(show):
    viewer = ViewerModel()
    layer = viewer.add_image(np.zeros((20, 30)))
    page = show(viewer)
    zoom = viewer.camera.zoom
    page.mouse('wheel', 150, 100, dx=0, dy=120)
    assert viewer.camera.zoom > zoom
    for event in ('press', 'release'):
        page.session.receive({'type': 'key', 'event': event, 'key': 'v', 'modifiers': []})
    assert not layer.visible


def test_controls(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((5, 20, 30)), name='image')
    page = show(viewer)
    page.next_frame(qtbot)
    assert [(s['axis'], s['steps']) for s in page.states[-1]['sliders']] == [(0, 5)]
    page.session.receive({'type': 'control', 'name': 'step', 'axis': 0, 'value': 4})
    page.session.receive({'type': 'control', 'name': 'opacity', 'layer': 'image', 'value': 0.5})
    assert viewer.dims.current_step[0] == 4
    assert viewer.layers['image'].opacity == 0.5
    page.session.receive({'type': 'control', 'name': 'ndisplay', 'value': 3})
    page.next_frame(qtbot)
    assert page.states[-1]['sliders'] == []


def test_resizing(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    page = show(viewer)
    page.next_frame(qtbot)
    page.session.receive({'type': 'resize', 'width': 400, 'height': 250, 'ratio': 2})
    assert page.next_frame(qtbot)['scene']['size'] == [800, 500]
    assert tuple(viewer.canvas.size) == (250, 400)


def test_server(qtbot, monkeypatch, tmp_path):
    """A real connection, and another page taking over."""
    import asyncio
    import threading

    from tornado.httpclient import HTTPRequest
    from tornado.websocket import websocket_connect

    from napari_bovista.web import server as module

    (tmp_path / 'pkg').mkdir()
    (tmp_path / 'pkg' / 'bovista.js').touch()
    monkeypatch.setattr(module, 'STATIC', tmp_path)
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    server = module.serve(viewer, port=0)
    result = {}

    async def browse():
        url = server.url.replace('http', 'ws') + 'socket'
        first = await websocket_connect(url)
        await first.write_message(json.dumps({'type': 'hello', **SIZE}))
        result['state'] = json.loads(await first.read_message())
        result['frame'] = decode(await first.read_message())
        second = await websocket_connect(url)
        await second.write_message(json.dumps({'type': 'hello', **SIZE}))
        result['replaced'] = json.loads(await first.read_message())
        try:
            await websocket_connect(HTTPRequest(url, headers={'Origin': 'http://example.com'}))
        except Exception as e:  # noqa: BLE001
            result['foreign'] = str(e)

    thread = threading.Thread(target=lambda: asyncio.run(asyncio.wait_for(browse(), 10)))
    thread.start()
    qtbot.waitUntil(lambda: not thread.is_alive(), timeout=11000)
    server.close()
    assert result['state']['type'] == 'state'
    assert result['frame']['scene']['size'] == [300, 200]
    assert result['replaced']['type'] == 'replaced'
    assert '403' in result['foreign']
