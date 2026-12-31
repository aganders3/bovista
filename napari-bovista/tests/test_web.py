"""The web canvas, up to the messages it exchanges with a page."""

from __future__ import annotations

import json
from types import SimpleNamespace

import napari
import numpy as np
import pytest
from conftest import SIZE, decode, socket_url
from napari.components import ViewerModel

from napari_bovista.transparency import set_transparency
from napari_bovista.web import remote
from napari_bovista.web.session import Session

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


@pytest.mark.parametrize(('dtype', 'sent'), [('u1', 'uint8'), ('?', 'uint8'), ('u2', 'uint16'), ('f4', 'float32')])
@pytest.mark.parametrize('kind', ['image', 'labels'])
def test_chunks_are_sent_as_small_as_they_are(show, qtbot, kind, dtype, sent):
    if kind == 'labels' and dtype in ('?', 'f4'):
        pytest.skip('not labels')
    viewer = ViewerModel()
    getattr(viewer, f'add_{kind}')(np.ones((20, 30), dtype))
    page = show(viewer)
    page.next_frame(qtbot)
    (visual_id,) = page.visuals
    page.next_frame(qtbot, {str(visual_id): [0, 0, 0, 0, 0, 0]})
    (operation,) = [op for op in page.frames[-1]['operations'] if op[2].startswith('set_chunk_data')]
    assert operation[-1][-1].dtype == sent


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


def test_no_chunk_is_sent_twice(show, qtbot, monkeypatch):
    """If it's read once a frame is on its way, the answer to that still asks for it."""
    import threading

    from napari_bovista.chunks import PyramidSource

    is_sent, read = threading.Event(), PyramidSource.read

    def read_late(self, *key):
        is_sent.wait(5)
        return read(self, *key)

    monkeypatch.setattr(PyramidSource, 'read', read_late)
    viewer = ViewerModel()
    viewer.add_image([np.zeros((512, 512), np.uint8), np.zeros((256, 256), np.uint8)], multiscale=True)
    page = show(viewer)
    page.next_frame(qtbot)
    ((visual_id, _),) = page.frames[-1]['scene']['visuals']
    keys = [[0, 0, 0, y, x, 0] for y in range(2) for x in range(2)]
    wanted = {str(visual_id): sum(keys, [])}
    page.next_frame(qtbot, wanted)
    assert not page.calls('set_chunk_data_u8')
    is_sent.set()
    (adapter,) = page.session.canvas.layer_to_visual.values()
    qtbot.waitUntil(lambda: all(future.done() for future in adapter._loading.values()))
    page.next_frame(qtbot, wanted)
    qtbot.wait(100)
    page.session.receive({'type': 'drawn', 'wanted': {}})
    qtbot.wait(100)
    sent = [op[-1][:5] for f in page.frames for op in f['operations'] if op[-2] == 'set_chunk_data_u8']
    assert sorted(sent) == [key[:5] for key in keys]


@pytest.mark.parametrize('multiscale', [False, True])
def test_late_answers_get_the_slice_that_is_shown(show, qtbot, multiscale):
    """The page answers with what the frame before lacked. That may be of another slice by then."""
    viewer = ViewerModel()
    data = np.broadcast_to(np.arange(9, dtype=np.uint8)[:, None, None], (9, 40, 40)).copy()
    viewer.add_image([data, data[:, ::2, ::2]] if multiscale else data, multiscale=multiscale)
    viewer.dims.set_point(0, 1)
    page = show(viewer)
    page.next_frame(qtbot)
    ((visual_id, _),) = page.frames[-1]['scene']['visuals']
    (adapter,) = page.session.canvas.layer_to_visual.values()
    before = adapter._slice_id
    viewer.dims.set_point(0, 7)
    wanted = {str(visual_id): [0, before, 0, 0, 0, 0]}
    page.next_frame(qtbot, wanted)
    qtbot.waitUntil(lambda: all(future.done() for future in adapter._loading.values()))
    page.session.receive({'type': 'drawn', 'wanted': {}})
    qtbot.wait(50)
    ((*key, chunk),) = [
        op[-1] for f in page.frames for op in f['operations'] if op[-2] == 'set_chunk_data_u8'
    ]
    assert adapter._slice_id != before
    assert key == [0, adapter._slice_id, 0, 0, 0]
    assert np.all(chunk == 7)


def test_chunks_that_come_after_their_visual_is_gone():
    viewer = remote.RemoteViewer(10, 10)
    level = SimpleNamespace(
        volume_size=(1, 8, 8), chunk_size=(1, 8, 8), voxel_size=(1, 1, 1), scale_factor=1, translation=(0, 0, 0)
    )
    visual = viewer.new_visual('Image', [level], 4, atlas_format='r8unorm')
    viewer.flush()
    visual.set_chunk_data_u8(0, 0, 0, 0, 0, np.zeros((1, 8, 8), np.uint8))  # from a thread that still has it
    del visual
    viewer.on_wanted({})
    assert decode(viewer.flush())['operations'][-1][0] == 'delete'


def test_the_page_uploads_all_it_gets(show, qtbot):
    """Nothing would ask it to draw again for the rest."""
    viewer = ViewerModel()
    viewer.add_image([np.zeros((512, 512), np.uint8), np.zeros((256, 256), np.uint8)], multiscale=True)
    page = show(viewer)
    page.next_frame(qtbot)
    ((*_, (limit,)),) = page.calls('set_max_tiles_per_frame')
    assert limit * 256 * 256 > remote.CHUNK_BYTES_PER_FRAME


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


@pytest.mark.parametrize('key', ['ß', 'ŉ', 'é', '中', '😀', 'Dead', 'AltGraph', ''])
def test_any_key_can_be_pressed(show, key):
    page = show(ViewerModel())
    for event in ('press', 'release'):
        page.session.receive({'type': 'key', 'event': event, 'key': key, 'modifiers': []})


def test_closing_the_page_releases_keys(qtbot):
    viewer = ViewerModel()
    layer = viewer.add_labels(np.zeros((20, 30), int))
    layer.mode = 'paint'
    page = Page(viewer)
    page.session.receive({'type': 'key', 'event': 'press', 'key': ' ', 'modifiers': []})
    assert layer.mode == 'pan_zoom'  # while it's held
    page.session.close()
    assert layer.mode == 'paint'


@pytest.mark.parametrize('ndisplay', [2, 3])
def test_zooming_to_a_box(show, qtbot, ndisplay):
    """The box fits exactly, however many pages there are."""
    from napari_bovista.web.spectator import SpectatorSession

    viewer = ViewerModel(ndisplay=ndisplay)
    viewer.add_image(np.zeros((5, 200, 300)))
    page = show(viewer)
    spectator = SpectatorSession(viewer, lambda message: None, SIZE)
    try:
        zoom, center = viewer.camera.zoom, viewer.camera.center
        for event, x, y in (('press', 50, 50), ('move', 250, 90), ('release', 250, 90)):
            page.mouse(event, x, y, modifiers=['Alt'])
        assert viewer.camera.zoom == pytest.approx(zoom * 300 / 200)
        assert viewer.camera.center[0] == center[0]
    finally:
        spectator.close()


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
        high = control.get('max', value + 2 * control.get('step', 1))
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
    page.command('select', layer=ids['a'])
    assert viewer.layers.selection.active.name == 'a'
    page.command('visible', layer=ids['b'], value=False)
    assert [layer.name for layer in viewer.layers if not layer.visible] == ['b']
    page.command('remove')
    assert order() == 'bcd'
    page.session._send_state()
    assert [layer['name'] for layer in page.state['layers']] == ['d', 'c', 'b']
    with pytest.raises(ValueError, match='gone'):
        page.command('select', layer=ids['a'])


def test_new_layers(show):
    viewer = ViewerModel()
    page = show(viewer)
    for kind in ('labels', 'points', 'shapes'):
        page.command('new_layer', kind=kind)
        assert type(viewer.layers[-1]).__name__.lower() == kind


def test_new_layers_keep_the_units(show):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((5, 20, 30)), scale=(2, 1, 1), units='um')
    page = show(viewer)
    for kind in ('labels', 'points', 'shapes'):
        page.command('new_layer', kind=kind)
        assert viewer.layers.extent.units == viewer.layers[0].units
        np.testing.assert_array_equal(viewer.layers[-1].scale, (2, 1, 1))


def test_new_layers_can_have_fewer_axes_than_others(show):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((5, 20, 30)), units=('s', 'um', 'um'))
    flat = viewer.add_image(np.zeros((20, 30)), units='um')
    page = show(viewer)
    for kind in ('points', 'shapes'):
        viewer.layers.selection.active = flat
        page.command('new_layer', kind=kind)
        assert (viewer.layers[-1].ndim, viewer.layers[-1].units) == (2, flat.units)


def test_transparency(show, qtbot):
    def chosen(page):
        return [choice['setting'] for choice in page.state['transparencies'] if choice['chosen']]

    viewer, other = ViewerModel(ndisplay=3), ViewerModel()
    page, other_page = show(viewer), show(other)
    assert page.next_frame(qtbot)['scene']['transparency'] == {'type': 'inOrder'}
    assert chosen(page) == [{'mode': 'in_order'}]
    page.command('transparency', mode='peeled', layers=5)
    assert page.next_frame(qtbot)['scene']['transparency'] == {'type': 'peeled', 'layers': 5, 'innerSurfaces': False}
    assert chosen(page) == [{'mode': 'peeled', 'layers': 5, 'inner_surfaces': False}]
    set_transparency(viewer, 'weighted')  # from Python
    assert page.next_frame(qtbot)['scene']['transparency'] == {'type': 'weighted'}
    assert chosen(page) == [{'mode': 'weighted'}]
    with pytest.raises(ValueError, match='from 1 to 32'):
        page.command('transparency', mode='peeled', layers=1000)
    assert other_page.frames[-1]['scene']['transparency'] == {'type': 'inOrder'}


def test_labels_commands(show):
    viewer = ViewerModel()
    layer = viewer.add_labels(np.full((20, 30), 6))
    page = show(viewer)
    page.command('new_label', layer=str(id(layer)))
    assert layer.selected_label == 7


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
    page.command('grid', enabled=True)
    page.session._send_state()
    assert page.state['grid'] is True
    page.command('grid', enabled=False)
    page.command('roll_axes')
    assert viewer.dims.order == (2, 0, 1)
    page.command('ndisplay', value=3)
    page.next_frame(qtbot)
    with pytest.raises(ValueError, match='no command'):
        page.command('nothing')


def test_shortcuts_are_listed(show):
    page = show(ViewerModel())
    shortcuts = page.last('catalog')['shortcuts']
    assert any(s['layer'] is None and (['Mod', '0'] in s['keys'] or ['Mod', 'R'] in s['keys']) for s in shortcuts)
    assert {'Labels', 'Points', 'Shapes'} <= {s['layer'] for s in shortcuts}


def test_playback(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((3, 20, 30)))
    viewer.dims.set_current_step(0, 0)
    page = show(viewer)
    page.next_frame(qtbot)
    steps = []
    viewer.dims.events.current_step.connect(lambda e: steps.append(viewer.dims.current_step[0]))
    page.command('play', axis=0)
    page.session._send_state()
    assert page.state['playing'] == 0

    def drawn():
        page.session.receive({'type': 'drawn', 'wanted': {}})
        return len(steps) >= 5

    qtbot.waitUntil(drawn, timeout=5000)
    assert steps[:5] == [1, 2, 0, 1, 2]
    page.command('stop')
    qtbot.wait(30)
    count = len(steps)
    qtbot.wait(250)
    assert len(steps) == count


def test_playback_waits_for_the_page(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((30, 20, 30)))
    viewer.dims.set_current_step(0, 0)
    page = show(viewer)
    page.next_frame(qtbot)
    page.command('play', axis=0)
    qtbot.wait(500)
    assert viewer.dims.current_step[0] <= 2


def test_resizing(show, qtbot):
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    page = show(viewer)
    page.next_frame(qtbot)
    page.session.receive({'type': 'resize', 'width': 400, 'height': 250, 'ratio': 2})
    assert page.next_frame(qtbot)['scene']['size'] == [800, 500]
    assert tuple(viewer.canvas.size) == (250, 400)


@pytest.fixture
def server(qtbot, static_page):
    from napari_bovista.web.server import serve

    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    server = serve(viewer, port=0)
    yield server
    server.close()


def test_script(qtbot, tmp_path):
    from napari_bovista.web.script import run_script

    original = napari.Viewer
    (tmp_path / 'helper.py').write_text('NAME = "from a script"')
    script = tmp_path / 'script.py'
    script.write_text(
        'import napari, numpy as np\n'
        'from helper import NAME\n'
        'viewer, layer = napari.imshow(np.zeros((4, 5, 6)), name=NAME, ndisplay=3)\n'
        'assert napari.current_viewer() is viewer\n'
        'if __name__ == "__main__":\n'
        '    napari.run()\n'
    )
    viewer = run_script(str(script))
    assert [layer.name for layer in viewer.layers] == ['from a script']
    assert viewer.dims.ndisplay == 3
    assert napari.Viewer is original

    script.write_text('import napari\nnapari.Viewer().window.add_dock_widget(None)')
    with pytest.raises(RuntimeError, match='no napari window'):
        run_script(str(script))
    script.write_text('')
    with pytest.raises(ValueError, match="didn't make"):
        run_script(str(script))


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
        url = socket_url(server.url)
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
    assert set(message) == {'type', 'zoom'}


def test_hovering_only_draws_what_changed(show, qtbot):
    """The brush follows the mouse even while there's none, which isn't worth a frame."""
    viewer = ViewerModel()
    layer = viewer.add_labels(np.zeros((20, 30), int))
    page = show(viewer)
    page.next_frame(qtbot)
    page.mouse('move', 10, 10, buttons=0)
    page.next_frame(qtbot)
    page.session.receive({'type': 'drawn', 'wanted': {}})
    qtbot.wait(50)

    def frames_for_hovering():
        before = len(page.frames)
        for x in (20, 40, 60):
            page.mouse('move', x, 20, buttons=0)
            page.session.receive({'type': 'drawn', 'wanted': {}})
            qtbot.wait(30)
        return len(page.frames) - before

    assert frames_for_hovering() == 0
    viewer.cursor.style = 'crosshair'
    qtbot.waitUntil(lambda: page.state['cursor'] == 'crosshair', timeout=2000)
    layer.brush_size = 10
    layer.mode = 'paint'
    qtbot.wait(50)
    page.session.receive({'type': 'drawn', 'wanted': {}})
    assert frames_for_hovering() > 0


def test_a_page_that_cannot_be_shown(server, monkeypatch):
    """It's told why, nothing of it is left, and the next one works."""
    from napari_bovista.canvas import BovistaCanvas

    def fail(self, layer):
        raise RuntimeError('no such layer')

    sent = []
    server._send = lambda socket, message, is_last=False: sent.append((message, is_last))
    events = server.viewer.layers.events.inserted
    before = len(events.callbacks)
    page = SimpleNamespace(is_view=False, is_over=False)
    server._on_message(page, {'type': 'hello'})  # without its size
    assert sent[-1][0]['type'] == 'failed'
    with monkeypatch.context() as patch:
        patch.setattr(BovistaCanvas, 'add_visual_for_layer', fail)
        server._on_message(page, {'type': 'hello', **SIZE})
    assert sent[-1] == ({'type': 'failed', 'message': 'no such layer'}, True)
    assert server.session is None
    assert len(events.callbacks) == before
    server._on_message(page, {'type': 'hello', **SIZE})
    assert server.session is not None


def test_errors_do_not_end_the_program(show, capsys):
    from napari_bovista.web.__main__ import report

    page = show(ViewerModel())
    error = ValueError('something')
    report(ValueError, error, None)
    assert page.last('notice')['message'] == 'ValueError: something'


def test_opening_keeps_the_angles(server):
    server.viewer.dims.ndisplay = 3
    server.viewer.camera.angles = (10, 20, 30)
    server._on_message(SimpleNamespace(is_view=False, is_over=False), {'type': 'hello', **SIZE})
    assert server.viewer.camera.angles == (10, 20, 30)


def test_only_the_address_with_the_token_works(qtbot, server):
    from tornado.httpclient import AsyncHTTPClient

    root = server.url.split('?')[0]

    async def browse():
        async def fetch(url, **options):
            return await AsyncHTTPClient().fetch(url, raise_error=False, follow_redirects=False, **options)

        swapped = await fetch(server.url)
        cookie = {'Cookie': swapped.headers['Set-Cookie'].split(';')[0]}
        return {
            'codes': [
                (await fetch(url, **options)).code for url, options in (
                    (root + 'settings.json', {}), (root + 'settings.json?token=wrong', {}),
                    (root + 'settings.json', {'headers': cookie}),
                )
            ],
            'swapped': swapped,
        }

    result = in_a_browser(qtbot, browse)
    assert result['codes'] == [403, 403, 200]
    assert result['swapped'].code == 302
    assert 'HttpOnly' in result['swapped'].headers['Set-Cookie']


@pytest.fixture
def console():
    from napari_bovista.web.console import Console

    messages = []
    console = Console(ViewerModel(), messages.append)
    console.messages = messages
    yield console
    console.close()


def run(console, code, **kwargs):
    """The outputs of code, as the page would put them together."""
    before = len(console.messages)
    console.receive({'type': 'console_run', 'code': code, **kwargs})
    sent = [o for m in console.messages[before:] if m['type'] == 'console_output' for o in m['outputs']]
    assert ''.join(o['text'] for o in sent) == ''.join(o['text'] for o in console.cells[-1]['outputs'])
    return console.cells[-1]['outputs']


def test_console(console):
    viewer = console._shell.viewer
    assert run(console, 'import numpy as np\nlayer = viewer.add_image(np.zeros((4, 5)))') == []
    assert len(viewer.layers) == 1
    assert run(console, 'print("a")\nlayer.ndim') == [{'kind': 'text', 'text': 'a\nOut[2]: 2\n'}]
    (error,) = run(console, '1 / 0')
    assert error['kind'] == 'error'
    assert 'ZeroDivisionError' in error['text']
    assert 'reset_view' in run(console, 'viewer.reset_view?')[0]['text']
    run(console, '%reset -f')
    assert 'ViewerModel' in run(console, 'type(viewer)')[0]['text']


@pytest.mark.parametrize('code', ['input()', 'exit()', 'import sys; sys.exit()', 'raise KeyboardInterrupt'])
def test_console_goes_on(console, code):
    assert run(console, code)
    assert run(console, '1') == [{'kind': 'text', 'text': 'Out[2]: 1\n'}]


def test_console_ignores_what_comes_after_it_was_cleared(console):
    run(console, 'import sys, threading; output = sys.stdout')
    console.receive({'type': 'console_clear'})
    count = len(console.messages)
    console._shell.user_ns['output'].write('late')
    console._flush()
    assert len(console.messages) == count
    assert run(console, 'print(1)') == [{'kind': 'text', 'text': '1\n'}]


def test_console_plots(console):
    pytest.importorskip('matplotlib')
    outputs = run(console, 'import matplotlib.pyplot as plt\nplt.plot([1, 2]);')
    assert [o['kind'] for o in outputs] == ['image']
    assert outputs[0]['text'].startswith('data:image/png;base64,iVBOR')


def test_console_waits_for_the_rest(console):
    console.receive({'type': 'console_run', 'code': 'for i in range(2):'})
    assert console.messages[-1] == {'type': 'console_incomplete', 'indent': 4}
    assert not console.cells
    assert run(console, 'for i in range(2):\n    print(i)\n    ') == [{'kind': 'text', 'text': '0\n1\n'}]
    assert run(console, 'for i in range(1):\n    print(i)', force=True) == [{'kind': 'text', 'text': '0\n'}]


@pytest.mark.parametrize('code', ['while True: pass', 'import time; time.sleep(20)'])
def test_console_can_be_interrupted(console, code):
    import signal
    import threading
    import time

    handler = signal.getsignal(signal.SIGINT)
    threading.Timer(0.2, console.interrupt).start()
    start = time.monotonic()
    assert 'KeyboardInterrupt' in run(console, code)[-1]['text']
    assert time.monotonic() - start < 5
    assert signal.getsignal(signal.SIGINT) == handler
    console.interrupt()  # nothing to interrupt
    assert run(console, '1')


def test_console_keeps_a_limited_amount(console, monkeypatch):
    from napari_bovista.web import console as module

    monkeypatch.setattr(module, 'MAX_CELL_CHARACTERS', 100)
    monkeypatch.setattr(module, 'MAX_CHARACTERS', 400)
    text, notice = run(console, 'for i in range(1000): print(i)')
    assert len(text['text']) == 100
    assert 'too much' in notice['text']
    for _ in range(10):
        run(console, 'print("a" * 90)')
    assert 1 < len(console.cells) < 6


def test_console_completes(console):
    console.receive({'type': 'console_complete', 'code': 'é = "😀"; viewer.reset_v', 'request': 3})
    assert console.messages[-1] == {
        'type': 'console_completions', 'request': 3, 'start': 17, 'matches': ['reset_view'],
    }


@pytest.fixture
def website(tmp_path):
    """Serves the files in the folder it returns, at its address."""
    import functools
    import threading
    from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer

    folder = tmp_path / 'website'
    folder.mkdir()
    website = ThreadingHTTPServer(('127.0.0.1', 0), functools.partial(SimpleHTTPRequestHandler, directory=folder))
    threading.Thread(target=website.serve_forever, daemon=True).start()
    yield folder, f'http://127.0.0.1:{website.server_port}'
    website.shutdown()
    website.server_close()


def test_script_from_the_page(qtbot, server, website):
    from napari_bovista.web import server as module

    folder, address = website
    (folder / 'good.py').write_text('import napari; napari.Viewer(title="new"); raise SystemExit')
    (folder / 'bad.py').write_text('1 / 0')
    (folder / 'page.html').write_text('<p>')
    other = module.serve(server.viewer, port=0, console=True)
    sent = []
    other._send = lambda socket, message: sent.append(message)

    def run(name):
        sent.clear()
        other._on_message(other._socket, {'type': 'run_script', 'url': f'{address}/{name}'})
        qtbot.waitUntil(lambda: not other._is_running_script)
        return sent[-1]

    try:
        other._on_message(SimpleNamespace(is_view=False, is_over=False), {'type': 'hello', **SIZE})
        assert 'division by zero' in run('bad.py')['message']
        assert 'web page' in run('page.html')['message']
        assert '404' in run('missing.py')['message']
        assert other.viewer is server.viewer
        assert other.session is not None
        assert run('good.py') == {'type': 'reload'}
        assert other.viewer.title == 'new'
        assert other.console._shell.user_ns['viewer'] is other.viewer
        other._on_message(SimpleNamespace(is_view=False, is_over=False), {'type': 'hello', **SIZE})  # the page is back
        assert other.session.viewer is other.viewer
    finally:
        other.close()


def test_script_from_github(monkeypatch, tmp_path):
    from napari_bovista.web import script

    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        raise OSError

    monkeypatch.setattr(script.urllib.request, 'urlopen', urlopen)
    with pytest.raises(OSError):
        script.download(' https://github.com/napari/napari/blob/main/examples/everything.py ', tmp_path)
    assert asked == ['https://raw.githubusercontent.com/napari/napari/main/examples/everything.py']
    with pytest.raises(ValueError, match='http'):
        script.download('file:///etc/passwd', tmp_path)


def test_console_only_if_asked_for(qtbot, server):
    server._on_message(SimpleNamespace(is_view=False, is_over=False), {'type': 'hello', **SIZE})
    sent = []
    server._send = lambda socket, message: sent.append(message)
    server._on_message(server._socket, {'type': 'console_run', 'code': 'viewer.layers.clear()'})
    assert 'no console' in sent[-1]['message']
    server._on_message(server._socket, {'type': 'run_script', 'url': 'http://127.0.0.1/x.py'})
    assert 'may not run scripts' in sent[-1]['message']
    assert not server._is_running_script
    assert len(server.viewer.layers) == 1


def test_console_of_a_server(qtbot, server):
    """Output arrives while code runs, which can be stopped, and a new page has it all."""
    from tornado.websocket import websocket_connect

    from napari_bovista.web import server as module

    other = module.serve(server.viewer, port=0, console=True)

    async def browse():
        async def read(socket, kind):
            while True:
                message = await socket.read_message()
                if isinstance(message, str) and (message := json.loads(message))['type'] == kind:
                    return message

        url = socket_url(other.url)
        first = await websocket_connect(url)
        await first.write_message(json.dumps({'type': 'hello', **SIZE}))
        code = 'import time; print("on"); time.sleep(20)'
        await first.write_message(json.dumps({'type': 'console_run', 'code': code}))
        output = await read(first, 'console_output')
        await first.write_message(json.dumps({'type': 'console_interrupt'}))
        await read(first, 'console_done')
        second = await websocket_connect(url)
        await second.write_message(json.dumps({'type': 'hello', **SIZE}))
        return output, await read(second, 'console')

    try:
        output, everything = in_a_browser(qtbot, browse)
    finally:
        other.close()
    assert output['outputs'] == [{'kind': 'text', 'text': 'on\n'}]
    assert [o['kind'] for o in everything['cells'][0]['outputs']] == ['text', 'error']


def test_window_decides_the_size(make_viewer, qtbot):
    """A viewer with a window too: the page fits that size, rather than change it."""
    viewer = make_viewer()
    viewer.add_image(np.zeros((50, 100)))
    viewer.canvas.size = (400, 600)
    page = Page(viewer)  # half as wide and high
    try:
        canvas = page.session.canvas
        page.next_frame(qtbot)
        assert tuple(viewer.canvas.size) == canvas.size == (400, 600)
        assert page.state['size'] == [400, 600]
        assert canvas.pixel_ratio == 0.5
        page.session.receive({'type': 'resize', 'width': 1200, 'height': 400, 'ratio': 2})
        assert tuple(viewer.canvas.size) == (400, 600)
        assert canvas.pixel_ratio == 2
        viewer.canvas.size = (200, 600)
        page.next_frame(qtbot)
        assert canvas.size == (200, 600)
        assert canvas.pixel_ratio == 4
        assert page.state['size'] == [200, 600]
    finally:
        page.session.close()


def test_page_decides_the_size_without_a_window(qtbot):
    viewer = ViewerModel()
    page = Page(viewer)
    try:
        page.next_frame(qtbot)
        assert page.state['size'] is None
        page.session.receive({'type': 'resize', 'width': 500, 'height': 400, 'ratio': 2})
        assert tuple(viewer.canvas.size) == (400, 500)
        assert page.session.canvas.pixel_ratio == 2
    finally:
        page.session.close()


def test_plugin_panel(make_viewer, monkeypatch, qtbot):
    from npe2 import PluginManager, PluginManifest

    from napari_bovista.web import panel

    manifest = PluginManifest.from_distribution('napari-bovista')
    assert not PluginManager.instance().is_disabled(manifest.name)
    (widget,) = manifest.contributions.widgets
    (command,) = [c for c in manifest.contributions.commands if c.id == widget.command]
    assert command.python_name == f'{panel.BrowserPanel.__module__}:{panel.BrowserPanel.__qualname__}'

    opened = []
    monkeypatch.setattr(panel.webbrowser, 'open', opened.append)
    viewer = make_viewer()
    browser_panel = panel.BrowserPanel(viewer)
    browser_panel._open_button.click()
    server = browser_panel._server
    assert server.viewer is viewer
    assert server.console is None
    browser_panel._open_button.click()
    assert opened == [server.url] * 2
    browser_panel._stop_button.click()
    assert not server._thread.is_alive()
    assert browser_panel._open_button.isEnabled()
    browser_panel._open_button.click()  # again
    server = browser_panel._server
    browser_panel.deleteLater()
    reopened = panel.BrowserPanel(viewer)
    assert reopened._server is server
    assert reopened._stop_button.isEnabled()
    viewer.close()
    qtbot.waitUntil(lambda: not server._thread.is_alive())
    assert not panel._servers


def test_renderings_are_sent_as_javascript_takes_them():
    import bovista as bv

    from napari_bovista.web.remote import RemoteViewer

    viewer = RemoteViewer(10, 10)
    level = bv.LevelMetadata((8, 8, 8), (8, 8, 8), (1, 1, 1), 1)
    volume = viewer.new_visual('Volume', [level], 1, atlas_format='r16float')

    def sent(*renderings):
        viewer._operations.clear()
        for rendering in renderings:
            volume.set_rendering(rendering)
        return [args for _, _, name, args in viewer._operations if name == 'set_rendering']

    assert sent(bv.Mip(attenuation=0.5), bv.Mip(attenuation=0.5)) == [
        [{'type': 'mip', 'attenuation': 0.5, 'colormapAlpha': False}]
    ]
    assert sent(bv.Mip(colormap_alpha=True)) == [[{'type': 'mip', 'attenuation': 0.0, 'colormapAlpha': True}]]
    assert sent(bv.Minip(), bv.Average(colormap_alpha=True)) == [
        [{'type': 'minip', 'colormapAlpha': False}], [{'type': 'average', 'colormapAlpha': True}]
    ]
    colors = bv.SurfaceColor
    for color, value in (
        (colors.Solid(1, 0.5, 0), [1.0, 0.5, 0.0]),
        (colors.Colormap(), 'colormap'),
        (colors.ColormapAlpha(), 'colormapAlpha'),
    ):
        assert sent(bv.Iso(0.25, color)) == [[{'type': 'iso', 'threshold': 0.25, 'color': value}]]
    assert sent(bv.Iso()) == [[{'type': 'iso', 'threshold': 0.5, 'color': [1.0, 1.0, 1.0]}]]
    assert sent(bv.Translucent(density_scale=2, early_exit_alpha=0.5)) == [
        [{'type': 'translucent', 'densityScale': 2.0, 'earlyExitAlpha': 0.5}]
    ]
    viewer.flush()
    with pytest.raises(TypeError):
        volume.set_rendering(bv.Translucent(debug=bv.VolumeDebug.Steps))  # nothing uses it
    with pytest.raises(TypeError):
        bv.Mip(threshold=0.5)
