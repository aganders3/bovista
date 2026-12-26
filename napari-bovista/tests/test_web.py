"""The web canvas, up to the messages it exchanges with a page."""

from __future__ import annotations

import json
from pathlib import Path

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
        self.frames, self.messages, self.visuals = [], [], {}
        self.session = Session(viewer, self._receive, SIZE)

    def _receive(self, message):
        if isinstance(message, dict):
            json.dumps(message)
            self.messages.append(message)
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

    def last(self, kind):
        return next((m for m in reversed(self.messages) if m['type'] == kind), None)

    @property
    def state(self):
        """What the page has been told, in one or more messages."""
        return {k: v for m in self.messages if m['type'] == 'state' for k, v in m.items()}

    def control(self, name):
        self.session._send_state()
        return next((c for c in self.state['active']['controls'] if c['name'] == name), None)

    def command(self, name, /, **arguments):
        self.session.receive({'type': 'command', 'name': name, 'arguments': arguments})

    def set(self, layer, name, value):
        self.session.receive({'type': 'set', 'layer': str(id(layer)), 'name': name, 'value': value})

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
    page.command('mode', layer=str(id(layer)), value='paint')
    page.mouse('press', 150, 100)
    page.mouse('release', 150, 100)
    assert layer.data[10, 15] == 1
    page.next_frame(qtbot)
    assert page.state['active']['mode'] == 'paint'
    assert page.state['active']['canUndo']
    page.command('undo', layer=str(id(layer)))
    assert not layer.data.any()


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


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_two_fingers(show, ndisplay):
    """What's between the fingers stays there."""
    viewer = ViewerModel(ndisplay=ndisplay)
    viewer.add_image(np.zeros((10, 20, 30)))
    page = show(viewer)
    viewer.camera.angles = (10, 20, 30)
    camera = page.session.canvas.camera
    zoom, center = viewer.camera.zoom, np.array(viewer.camera.center)
    middle = np.array(SIZE['width'] / 2), np.array(SIZE['height'] / 2)

    def under(x, y):
        offset = np.array([x - middle[0], y - middle[1]])
        return np.array(viewer.camera.center)[-ndisplay:] + camera._canvas_delta_to_world(offset)

    before = under(100, 60)
    page.session.receive({'type': 'pinch', 'x': 120, 'y': 90, 'dx': 20, 'dy': 30, 'scale': 1.5})
    assert viewer.camera.zoom == pytest.approx(1.5 * zoom)
    np.testing.assert_allclose(under(120, 90), before)
    assert not np.allclose(viewer.camera.center, center)


def test_dimensions(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((5, 20, 30)), name='image')
    page = show(viewer)
    page.next_frame(qtbot)
    assert [(s['axis'], s['steps']) for s in page.state['sliders']] == [(0, 5)]
    page.command('step', axis=0, value=4)
    assert viewer.dims.current_step[0] == 4
    page.command('thickness', axis=0, value=3)
    assert viewer.dims.thickness == (3, 0, 0)
    page.command('ndisplay', value=3)
    page.next_frame(qtbot)
    assert page.state['sliders'] == []


def test_units(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((5, 20, 30)), units='um')
    page = show(viewer)
    page.next_frame(qtbot)
    assert page.state['sliders'][0]['unit'] == 'μm'
    viewer.add_image(np.zeros((5, 20, 30)), units='s')  # now there's no common unit
    assert viewer.dims.units is None
    page.session._send_state()
    assert page.state['sliders'][0]['unit'] == ''


def make_layers():
    rng = np.random.default_rng(0)
    points = rng.random((12, 3)) * 20
    return {
        'image': lambda v: v.add_image(rng.random((5, 20, 30)), contrast_limits=(0.1, 0.9)),
        'rgb': lambda v: v.add_image(rng.random((5, 20, 30, 3)), rgb=True),
        'multiscale': lambda v: v.add_image([np.ones((5, 20, 30), np.uint8), np.ones((5, 10, 15), np.uint8)]),
        'constant': lambda v: v.add_image(np.zeros((5, 20, 30), bool)),
        'labels': lambda v: v.add_labels(rng.integers(0, 5, (5, 20, 30))),
        'points': lambda v: v.add_points(points, text={'string': 'a'}),
        'no points': lambda v: v.add_points(ndim=3),
        'shapes': lambda v: v.add_shapes([[[0, 1, 1], [0, 1, 9], [0, 9, 9], [0, 9, 1]]], shape_type='rectangle'),
        'no shapes': lambda v: v.add_shapes(ndim=3),
        'surface': lambda v: v.add_surface((points, np.arange(12).reshape(4, 3), np.arange(12.0))),
        'vectors': lambda v: v.add_vectors(rng.random((6, 2, 3)) * 5),
        'tracks': lambda v: v.add_tracks(np.c_[np.repeat([0, 1], 6), np.tile(np.arange(6), 2), points], properties={'a': np.arange(12)}),
    }


def another_value(control):
    kind, value = control['kind'], control['value']
    if kind in {'range', 'number', 'label'}:
        high = control['max'] if control['max'] is not None else value + 2 * control.get('step', 1)
        steps = round((high - control['min']) / control.get('step', 1))
        candidates = [control['min'] + n * control.get('step', 1) for n in (steps // 2, 1, 0)]
        return next(c for c in candidates if c != value)
    if kind == 'select':
        return next(o for o, _ in control['options'] if o != value)
    if kind == 'contrast':
        low, high = value
        return [low + (high - low) / 4, high - (high - low) / 4]
    return {'switch': lambda: not value, 'color': lambda: '#204060', 'colormap': lambda: 'viridis'}[kind]()


@pytest.mark.parametrize('ndisplay', [2, 3])
@pytest.mark.parametrize('kind', make_layers())
def test_every_control_works(show, qtbot, kind, ndisplay, recwarn):
    viewer = ViewerModel()
    layer = make_layers()[kind](viewer)
    viewer.dims.ndisplay = ndisplay
    page = show(viewer)
    page.next_frame(qtbot)
    names = [c['name'] for c in page.state['active']['controls']]
    assert len(names) == len(set(names)) > 3
    for name in names:
        control = page.control(name)
        if control is None:  # another control can hide it
            continue
        if control['kind'] in {'range', 'label'} and control['min'] == control['max']:
            continue
        value = another_value(control)
        page.set(layer, name, value)
        new = page.control(name)['value']
        if control['kind'] == 'colormap':
            new = new['name']
        assert new == (pytest.approx(value) if control['kind'] in {'range', 'number', 'contrast'} else value), name
    page.next_frame(qtbot)
    assert not [w for w in recwarn if issubclass(w.category, FutureWarning)]


def test_a_setting_has_to_be_listed(show):
    viewer = ViewerModel()
    layer = viewer.add_image(np.zeros((20, 30)))
    page = show(viewer)
    for name, value in (('data', 0), ('_slice', 0), ('opacity', float('nan'))):
        with pytest.raises(ValueError):
            page.set(layer, name, value)
    page.set(layer, 'opacity', 7)
    assert layer.opacity == 1


def test_see_through_keeps_the_colormap(show):
    viewer = ViewerModel()
    layer = viewer.add_image(np.random.default_rng(0).random((5, 20, 30)), colormap='magma')
    viewer.dims.ndisplay = 3
    page = show(viewer)
    page.set(layer, 'see_through', True)
    assert layer.colormap.colors[0, 3] < 0.02
    page.set(layer, 'colormap', 'viridis')
    assert page.control('see_through')['value']
    assert page.control('colormap')['value']['name'] == 'viridis'
    assert page.control('colormap')['value']['label'] == 'viridis'
    page.set(layer, 'see_through', False)
    assert layer.colormap.name == 'viridis'
    assert layer.colormap.colors[0, 3] == 1


def test_details(show, qtbot):
    viewer = ViewerModel()
    data = np.zeros((2, 20, 30), np.uint16)
    data[1] = 1000
    viewer.add_image(data, contrast_limits=(0, 1000), scale=(2, 1, 1))
    viewer.dims.set_current_step(0, 0)
    page = show(viewer)
    qtbot.waitUntil(lambda: page.last('details') is not None)
    details = page.last('details')
    assert ['Shape', '2 × 20 × 30'] in details['facts']
    assert ['Type', 'uint16'] in details['facts']
    assert details['histogram']['heights'][0] == 1
    page.command('step', axis=0, value=1)
    qtbot.waitUntil(lambda: page.last('details')['histogram']['heights'][-1] == 1)


def test_status(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.full((20, 30), 7, np.uint8), name='sevens')
    page = show(viewer)
    viewer.reset_view()
    page.mouse('move', 150, 100, buttons=0)
    qtbot.waitUntil(lambda: page.last('status') is not None)
    assert page.last('status')['layer'] == 'sevens'
    assert page.last('status')['text'].endswith(']: 7')
    page.session.receive({'type': 'leave'})
    qtbot.waitUntil(lambda: page.last('status')['layer'] == '')


def test_layer_list(show):
    viewer = ViewerModel()
    for name in 'abcd':
        viewer.add_image(np.zeros((20, 30)), name=name)
    ids = {layer.name: str(id(layer)) for layer in viewer.layers}
    page = show(viewer)

    def order():
        return ''.join(layer.name for layer in viewer.layers)

    page.command('move', layer=ids['a'], index=2)
    assert order() == 'bcad'
    page.command('move', layer=ids['d'], index=0)
    assert order() == 'dbca'
    page.command('move', layer=ids['d'], index=3)
    assert order() == 'bcad'
    page.command('select', layers=[ids['b'], ids['c']])
    assert {layer.name for layer in viewer.layers.selection} == {'b', 'c'}
    page.command('select', layers=[ids['a']], active=ids['a'])
    assert viewer.layers.selection.active.name == 'a'
    page.command('show_only', layer=ids['b'])
    assert [layer.name for layer in viewer.layers if layer.visible] == ['b']
    page.command('show_all')
    page.command('rename', layer=ids['a'], name=' z ')
    page.command('duplicate')
    assert order() == 'bczz copyd'
    page.command('select', layers=[ids['b'], ids['c'], ids['d']])
    page.command('remove')
    assert order() == 'zz copy'
    page.session._send_state()
    assert [layer['name'] for layer in page.state['layers']] == ['z copy', 'z']
    with pytest.raises(ValueError, match='gone'):
        page.command('rename', layer=ids['b'], name='b')


def test_layer_actions(show):
    viewer = ViewerModel()
    stack = viewer.add_image(np.random.default_rng(0).integers(0, 9, (3, 20, 30)), name='stack')
    page = show(viewer)
    page.command('project', mode='max')
    np.testing.assert_array_equal(np.squeeze(viewer.layers.selection.active.data), stack.data.max(axis=0))
    page.command('select', layers=[str(id(stack))], active=str(id(stack)))
    page.command('convert', to='labels')
    assert type(viewer.layers.selection.active).__name__ == 'Labels'
    viewer.layers.clear()
    rgb = viewer.add_image(np.random.default_rng(0).random((20, 30, 3)), rgb=True)
    viewer.layers.selection.active = rgb
    page.command('split')
    assert len(viewer.layers) == 3
    for kind in ('labels', 'points', 'shapes'):
        page.command('new_layer', kind=kind)
        assert type(viewer.layers[-1]).__name__.lower() == kind


def test_labels_commands(show):
    viewer = ViewerModel()
    layer = viewer.add_labels(np.full((20, 30), 6))
    page = show(viewer)
    before = layer.colormap.colors.copy()
    page.command('new_label', layer=str(id(layer)))
    assert layer.selected_label == 7
    layer.selected_label = 1
    page.command('shuffle_colors', layer=str(id(layer)))
    assert not np.array_equal(layer.colormap.colors[: len(before)], before)  # one label may keep its color


def test_contrast_commands(show):
    viewer = ViewerModel()
    layer = viewer.add_image(np.arange(200, dtype=np.uint16).reshape(2, 10, 10), contrast_limits=(5, 6))
    viewer.dims.set_current_step(0, 0)
    page = show(viewer)
    page.command('contrast', layer=str(id(layer)), to='full')
    assert layer.contrast_limits == [0, 65535]
    page.command('contrast', layer=str(id(layer)), to='data')
    assert layer.contrast_limits == [0, 99]
    page.command('contrast', layer=str(id(layer)), to='auto')
    page.command('step', axis=0, value=1)
    assert layer.contrast_limits == [100, 199]
    assert page.control('contrast_limits')['auto']
    page.command('contrast', layer=str(id(layer)), to='fixed')
    page.command('step', axis=0, value=0)
    assert layer.contrast_limits == [100, 199]


def test_view_commands(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((8, 20, 30)))
    page = show(viewer)
    page.next_frame(qtbot)
    for overlay in page.last('catalog')['overlays']:
        page.command('overlay', name=overlay['name'], visible=True)
        page.session._send_state()
        assert page.state['overlays'][overlay['name']]
    page.command('grid', enabled=True, spacing=0.1, shape=[2, -1])
    page.session._send_state()
    assert page.state['grid'] == {'enabled': True, 'stride': 1, 'shape': [2, -1], 'spacing': 0.1}
    page.command('grid', enabled=False)
    page.command('roll_axes')
    page.command('transpose_axes')
    page.command('ndisplay', value=3)
    page.command('camera', perspective=40, angles=[10, 20, 30])
    assert viewer.camera.perspective == 40
    for axis in range(3):
        page.command('look_along', axis=axis)
        np.testing.assert_allclose(viewer.camera.view_direction, np.eye(3)[axis], atol=1e-6)
    page.next_frame(qtbot)
    with pytest.raises(ValueError, match='no command'):
        page.command('nothing')


def test_shortcuts_are_listed(show):
    page = show(ViewerModel())
    shortcuts = {s['name']: s for s in page.last('catalog')['shortcuts']}
    assert shortcuts['reset_view']['keys'] == [['Mod', 'R']] or ['Mod', '0'] in shortcuts['reset_view']['keys']
    assert shortcuts['activate_labels_paint_mode']['layer'] == 'Labels'


@pytest.mark.parametrize('mode', ['loop', 'back_and_forth', 'once'])
def test_playback(show, qtbot, mode):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((3, 20, 30)))
    viewer.dims.set_current_step(0, 0)
    page = show(viewer)
    page.next_frame(qtbot)
    steps = []
    viewer.dims.events.current_step.connect(lambda e: steps.append(viewer.dims.current_step[0]))
    page.command('play', axis=0, fps=100, mode=mode)
    page.session._send_state()
    assert page.state['playing'] == {'axis': 0, 'fps': 100, 'mode': mode}

    def drawn():
        page.session.receive({'type': 'drawn', 'wanted': {}})
        return len(steps) >= 5 or page.session._playing is None

    qtbot.waitUntil(drawn, timeout=5000)
    expected = {'loop': [1, 2, 0, 1, 2], 'back_and_forth': [1, 2, 1, 0, 1], 'once': [1, 2]}[mode]
    assert steps[:5] == expected
    page.command('stop')
    qtbot.wait(30)
    count = len(steps)
    qtbot.wait(50)
    assert len(steps) == count


def test_playback_waits_for_the_page(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((30, 20, 30)))
    viewer.dims.set_current_step(0, 0)
    page = show(viewer)
    page.next_frame(qtbot)
    page.command('play', axis=0, fps=100, mode='loop')
    qtbot.wait(200)
    assert viewer.dims.current_step[0] <= 2


@pytest.fixture
def builtins(npe2pm):
    """napari's own readers and writers."""
    with npe2pm.tmp_plugin(package='napari') as plugin:
        yield plugin


def test_files(show, tmp_path, builtins):
    viewer = ViewerModel()
    layer = viewer.add_image(np.random.default_rng(0).integers(0, 255, (20, 30), np.uint8), name='saved')
    page = show(viewer)
    path = tmp_path / 'picture.tif'
    page.command('save', path=str(path), only_selected=True)
    assert path.exists()

    before = path.stat().st_mtime_ns
    page.command('save', path=str(path), only_selected=True)
    assert path.stat().st_mtime_ns == before
    question = page.last('confirm')
    assert str(path) in question['message']
    page.command(question['name'], **question['arguments'], overwrite=True)
    assert path.stat().st_mtime_ns > before

    page.session.receive({'type': 'list_folder', 'path': str(tmp_path)})
    folder = page.last('folder')
    assert [(e['name'], e['canOpen']) for e in folder['entries']] == [('picture.tif', True)]
    assert folder['file'] is None
    page.session.receive({'type': 'list_folder', 'path': str(path)})
    assert page.last('folder') == {**folder, 'file': str(path)}
    page.command('open', paths=[folder['entries'][0]['path']])
    assert viewer.layers[-1].name == 'picture'
    np.testing.assert_array_equal(viewer.layers[-1].data, layer.data)
    with pytest.raises(ValueError, match='no folder'):
        page.command('save', path=str(tmp_path / 'missing' / 'a.tif'))


def test_resizing(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    page = show(viewer)
    page.next_frame(qtbot)
    page.session.receive({'type': 'resize', 'width': 400, 'height': 250, 'ratio': 2})
    assert page.next_frame(qtbot)['scene']['size'] == [800, 500]
    assert tuple(viewer.canvas.size) == (250, 400)


@pytest.fixture
def server(qtbot, monkeypatch, tmp_path):
    from napari_bovista.web import server as module

    (tmp_path / 'pkg').mkdir()
    (tmp_path / 'pkg' / 'bovista.js').touch()
    (tmp_path / 'index.html').write_text('the page')
    monkeypatch.setattr(module, 'STATIC', tmp_path)
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    server = module.serve(viewer, port=0)
    yield server
    server.close()


def in_a_browser(qtbot, browse):
    """Run a coroutine function while Qt's event loop runs too."""
    import asyncio
    import threading

    result = []
    thread = threading.Thread(target=lambda: result.append(asyncio.run(asyncio.wait_for(browse(), 10))))
    thread.start()
    qtbot.waitUntil(lambda: not thread.is_alive(), timeout=11000)
    return result[0]


def test_server(qtbot, server):
    """A real connection, and another page taking over."""
    from tornado.httpclient import HTTPRequest
    from tornado.websocket import websocket_connect

    async def read(socket, kind):
        while True:
            message = await socket.read_message()
            message = json.loads(message) if isinstance(message, str) else {'type': 'frame', **decode(message)}
            if message['type'] == kind:
                return message

    async def browse():
        result = {}
        url = server.url.replace('http', 'ws').replace('/?', '/socket?')
        first = await websocket_connect(url)
        await first.write_message(json.dumps({'type': 'hello', **SIZE}))
        result['state'] = await read(first, 'state')
        result['frame'] = await read(first, 'frame')
        await first.write_message(json.dumps({'type': 'command', 'name': 'nothing'}))
        result['notice'] = await read(first, 'notice')
        second = await websocket_connect(url)
        await second.write_message(json.dumps({'type': 'hello', **SIZE}))
        result['replaced'] = await read(first, 'replaced')
        for name, request in {
            'foreign': HTTPRequest(url, headers={'Origin': 'http://example.com'}),
            'no token': url.split('?')[0],
        }.items():
            try:
                await websocket_connect(request)
            except Exception as e:  # noqa: BLE001
                result[name] = str(e)
        return result

    result = in_a_browser(qtbot, browse)
    assert len(result['state']['layers']) == 1
    assert result['frame']['scene']['size'] == [300, 200]
    assert 'no command' in result['notice']['message']
    assert '403' in result['foreign']
    assert '403' in result['no token']


@pytest.mark.parametrize('render', ['browser', 'server'])
def test_closing_frees_the_gpu(qtbot, render):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((4, 5)))
    session = Session(viewer, lambda message: None, SIZE, render)
    widget = session.canvas.native
    qtbot.waitUntil(lambda: widget._gpu is not None, timeout=2000)
    session.canvas.update()
    session.close()
    qtbot.wait(50)
    assert widget._gpu is None


def test_only_what_changed_is_sent(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((4, 5)))
    page = show(viewer)
    page.next_frame(qtbot)
    page.messages.clear()
    viewer.scene.camera.zoom *= 2
    page.next_frame(qtbot)
    (message,) = [m for m in page.messages if m['type'] == 'state']
    assert set(message) == {'type', 'camera'}


def test_opening_keeps_the_angles(server):
    server.viewer.dims.ndisplay = 3
    server.viewer.camera.angles = (10, 20, 30)
    server._on_message(object(), {'type': 'hello', **SIZE})
    assert server.viewer.camera.angles == (10, 20, 30)


def test_only_the_address_with_the_token_works(qtbot, server):
    from tornado.httpclient import AsyncHTTPClient

    root, token = server.url.split('?')

    async def browse():
        async def fetch(url, **options):
            return await AsyncHTTPClient().fetch(url, raise_error=False, follow_redirects=False, **options)

        upload = {'method': 'POST', 'body': b'12345', 'headers': {'X-File-Name': '..%2F..%2Fa%20b.txt'}}
        swapped = await fetch(server.url)
        cookie = {'Cookie': swapped.headers['Set-Cookie'].split(';')[0]}
        return {
            'codes': [
                (await fetch(url, **options)).code for url, options in (
                    (root + 'settings.json', {}), (root + 'settings.json?token=wrong', {}),
                    (root + 'upload', upload), (root + 'settings.json', {'headers': cookie}),
                )
            ],
            'swapped': swapped,
            'uploaded': json.loads((await fetch(f'{root}upload?{token}', **upload)).body)['path'],
        }

    result = in_a_browser(qtbot, browse)
    assert result['codes'] == [403, 403, 403, 200]
    assert result['swapped'].code == 302
    assert 'HttpOnly' in result['swapped'].headers['Set-Cookie']
    path = Path(result['uploaded'])
    assert path.name == 'a b.txt'
    assert path.is_relative_to(server._uploads.name)
    assert path.read_bytes() == b'12345'
    server.close()
    assert not path.exists()
