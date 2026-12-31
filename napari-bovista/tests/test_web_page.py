"""The real page in a real browser, with a real server.

These need the page to be built, and Chrome, from its usual place or $CHROME. They're skipped
without, except in CI.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from io import BytesIO
from pathlib import Path

import imageio.v3 as iio
import numpy as np
import pytest
from napari.components import ViewerModel
from tornado.websocket import websocket_connect

from napari_bovista.events import QtEventTranslator
from napari_bovista.web.server import STATIC, serve

CHROME = next((path for path in (
    os.environ.get('CHROME'), '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
    shutil.which('google-chrome'), 'C:/Program Files/Google/Chrome/Application/chrome.exe',
) if path and Path(path).exists()), None)
IS_BUILT = (STATIC / 'index.html').exists() and (STATIC / 'pkg' / 'bovista.js').exists()
pytestmark = pytest.mark.skipif(
    not (CHROME and IS_BUILT) and 'CI' not in os.environ, reason='needs Chrome and the page, which development.md tells how to build'
)
# Draws without a GPU, as in bovista-wasm/tests/run.mjs
IS_SOFTWARE = sys.platform == 'linux' and 'CI' in os.environ
SOFTWARE = ['--enable-features=Vulkan', '--use-angle=vulkan', '--disable-vulkan-surface']
MOUSE = '--blink-settings=primaryPointerType=4,availablePointerTypes=4,primaryHoverType=2,availableHoverTypes=2'
# Screenshots leave out what WebGPU draws there, so the page draws in a texture that can be read
READABLE = """
GPUCanvasContext.prototype.configure = function ({ device, format, usage = GPUTextureUsage.RENDER_ATTACHMENT, viewFormats = [] }) {
  const { width, height } = this.canvas;
  window.drawn?.texture.destroy();
  const texture = device.createTexture({ size: [width, height], format, usage: usage | GPUTextureUsage.COPY_SRC, viewFormats });
  window.drawn = { device, texture };
};
GPUCanvasContext.prototype.getCurrentTexture = () => window.drawn.texture;
"""
READ = """(async () => {
  if (!window.drawn) return null;
  const { device, texture } = window.drawn;
  const { width, height, format } = texture;
  const bytesPerRow = Math.ceil(width / 64) * 256;
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const data = await new Promise((resolve) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result.split(',')[1]);
    reader.readAsDataURL(new Blob([buffer.getMappedRange()]));
  });
  buffer.destroy();
  return { data, width, height, isBgr: format.startsWith('bgra') };
})()"""
TIMEOUT = 20_000  # ms
SHIFT = 8  # as Chrome numbers them


class Browser:
    """Chrome, told what to do with its DevTools protocol.

    That has a thread of its own, as the viewer has to go on in this one while a page waits for it.
    """

    def __init__(self, profile):
        self._process = subprocess.Popen(
            [
                CHROME, '--headless=new', '--no-first-run', '--enable-unsafe-webgpu', '--remote-debugging-port=0',
                f'--user-data-dir={profile}', MOUSE, *(SOFTWARE if IS_SOFTWARE else []), 'about:blank',
            ],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, daemon=True)
        self._thread.start()
        self._answers, self._count = {}, 0
        self.tabs = {}  # by session
        try:
            address = profile / 'DevToolsActivePort'
            end = time.monotonic() + 30
            while not (address.exists() and address.read_text().count('\n')):
                assert self._process.poll() is None, 'Chrome closed'
                assert time.monotonic() < end, "Chrome didn't start"
                time.sleep(0.05)
            port, path = address.read_text().split('\n')[:2]
            asyncio.run_coroutine_threadsafe(self._connect(f'ws://127.0.0.1:{port}{path}'), self._loop).result(10)
        except BaseException:
            self.close()
            raise

    async def _connect(self, url):
        self._socket = await websocket_connect(url, on_message_callback=self._on_message, max_message_size=2**26)

    def _on_message(self, text):
        if text is None:  # it closed
            return
        message = json.loads(text)
        if (future := self._answers.pop(message.get('id'), None)) is not None:
            if 'error' in message:
                future.set_exception(RuntimeError(message['error']['message']))
            else:
                future.set_result(message['result'])
        elif (tab := self.tabs.get(message.get('sessionId'))) is not None:
            tab._on_event(message['method'], message['params'])

    def send(self, method, session=None, **params):
        """A future with the answer."""
        async def ask():
            self._count += 1
            future = self._answers[self._count] = self._loop.create_future()
            message = {'id': self._count, 'method': method, 'params': params}
            await self._socket.write_message(json.dumps(message | ({'sessionId': session} if session else {})))
            return await future

        return asyncio.run_coroutine_threadsafe(ask(), self._loop)

    def close(self):
        self._process.terminate()
        self._process.wait(10)
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(5)


class Tab:
    def __init__(self, browser, qtbot, url):
        self._browser, self._qtbot, self._session = browser, qtbot, None
        self.errors = []
        self._context = self._wait(browser.send('Target.createBrowserContext'))['browserContextId']
        target = self._wait(browser.send('Target.createTarget', url='about:blank', browserContextId=self._context))
        attached = self._wait(browser.send('Target.attachToTarget', targetId=target['targetId'], flatten=True))
        self._session = attached['sessionId']
        browser.tabs[self._session] = self
        self.call('Runtime.enable')
        self.call('Page.enable')
        self.call('Emulation.setDeviceMetricsOverride', width=1000, height=700, deviceScaleFactor=1, mobile=False)
        if IS_SOFTWARE:
            self.call('Page.addScriptToEvaluateOnNewDocument', source=READABLE)
        self.call('Page.navigate', url=url)

    def _on_event(self, method, params):
        if method == 'Runtime.exceptionThrown':
            details = params['exceptionDetails']
            self.errors.append(details.get('exception', {}).get('description', details['text']))
        elif method == 'Runtime.consoleAPICalled' and params['type'] == 'error':
            self.errors.append(' '.join(str(a.get('description', a.get('value'))) for a in params['args']))

    def _wait(self, future):
        self._qtbot.waitUntil(future.done, timeout=TIMEOUT)
        return future.result()

    def call(self, method, **params):
        return self._wait(self._browser.send(method, self._session, **params))

    def evaluate(self, code):
        answer = self.call('Runtime.evaluate', expression=code, returnByValue=True, awaitPromise=True)
        assert 'exceptionDetails' not in answer, answer
        return answer['result'].get('value')

    def wait_for(self, code):
        end = time.monotonic() + TIMEOUT / 1000
        while not (value := self.evaluate(code)):
            assert time.monotonic() < end, f'{code} stays {value!r}, with errors {self.errors}, in: {self.text()}'
            self._qtbot.wait(20)
        return value

    def wait_for_text(self, text):
        self.wait_for(f"(document.body?.innerText ?? '').replace(/\\s+/g, ' ').includes({json.dumps(text)})")

    def text(self):
        return self.evaluate('document.body?.innerText')

    def box(self, element):
        """Left, top, width and height of what the code ``element`` finds."""
        self.wait_for(f'Boolean({element})')
        return self.evaluate(f'(({{x, y, width, height}}) => [x, y, width, height])(({element}).getBoundingClientRect())')

    def button(self, name):
        """Code that finds the button that's called that for screen readers."""
        return (
            "[...document.querySelectorAll('button')].find((b) => "
            f"(b.getAttribute('aria-label') ?? b.textContent).trim() === {json.dumps(name)})"
        )

    def click(self, name):
        x, y, width, height = self.box(self.button(name))
        self.wait_for(f'!({self.button(name)}).disabled')
        self._mouse_at('mousePressed', x + width / 2, y + height / 2, button='left', buttons=1, clickCount=1)
        self._mouse_at('mouseReleased', x + width / 2, y + height / 2, button='left', clickCount=1)

    def _mouse_at(self, kind, x, y, **kwargs):
        self.call('Input.dispatchMouseEvent', type=kind, x=x, y=y, **kwargs)

    def mouse(self, kind, x, y, **kwargs):
        """On the canvas, from its corner."""
        left, top, _, _ = self.box("document.getElementById('canvas')")
        self._mouse_at(kind, left + x, top + y, **kwargs)

    def drag(self, start, end, button='left', modifiers=0):
        kwargs = {'button': button, 'buttons': {'left': 1, 'right': 2}[button], 'modifiers': modifiers}
        self.mouse('mousePressed', *start, clickCount=1, **kwargs)
        self.mouse('mouseMoved', *end, **kwargs)
        self.mouse('mouseReleased', *end, clickCount=1, **(kwargs | {'buttons': 0}))

    def press(self, key, code, number, text=None):
        """A key on the keyboard. Only those with a text write something."""
        kwargs = {'key': key, 'code': code, 'windowsVirtualKeyCode': number}
        self.call('Input.dispatchKeyEvent', type='keyDown', **kwargs, **({'text': text} if text else {}))
        self.call('Input.dispatchKeyEvent', type='keyUp', **kwargs)

    def shoot(self):
        """What the canvas shows, as an (h, w, 3) int array."""
        x, y, width, height = self.box("document.getElementById('canvas')")
        if (drawn := self.evaluate(READ)) is not None:
            image = np.frombuffer(base64.b64decode(drawn['data']), np.uint8).reshape(drawn['height'], -1, 4)
            return image[:, :drawn['width'], [2, 1, 0] if drawn['isBgr'] else [0, 1, 2]].astype(int)
        clip = {'x': x, 'y': y, 'width': width, 'height': height, 'scale': 1}
        data = base64.b64decode(self.call('Page.captureScreenshot', format='png', clip=clip)['data'])
        return iio.imread(BytesIO(data), extension='.png')[..., :3].astype(int)

    def close(self):
        self._wait(self._browser.send('Target.disposeBrowserContext', browserContextId=self._context))
        del self._browser.tabs[self._session]


@pytest.fixture(scope='module')
def browser(tmp_path_factory):
    assert CHROME, 'Chrome is missing'
    assert IS_BUILT, "The page isn't built"
    browser = Browser(tmp_path_factory.mktemp('chrome'))
    yield browser
    browser.close()


@pytest.fixture
def open_tab(browser, qtbot):
    tabs = []

    def open_tab(url):
        tabs.append(Tab(browser, qtbot, url))
        return tabs[-1]

    yield open_tab
    errors = [error for tab in tabs for error in tab.errors]
    for tab in tabs:
        tab.close()
    assert not errors


COLORS = np.array([[[200, 30, 40], [30, 180, 60]], [[40, 60, 210], [220, 200, 50]]], np.uint8)


@pytest.fixture
def viewer(qtbot):
    """Four squares, each in a color of its own."""
    viewer = ViewerModel()
    viewer.add_image(COLORS.repeat(20, axis=0).repeat(30, axis=1), rgb=True, name='picture')
    return viewer


@pytest.fixture
def start(viewer, monkeypatch):
    monkeypatch.setattr(QtEventTranslator, 'MOVE_THROTTLE_S', 0)  # or it depends on the time whether a drag counts
    servers = []

    def start(**kwargs):
        servers.append(serve(viewer, port=0, **kwargs))
        return servers[-1]

    yield start
    for server in servers:
        server.close()


def shown(tab, camera, height, width):
    """What's in the middle of each square, for who has that camera."""
    image = tab.shoot()
    assert image.shape[:2] == (height, width)
    _, y, x = camera.center
    rows, cols = (np.array([9.5, 29.5]) - y) * camera.zoom + height / 2, (np.array([14.5, 44.5]) - x) * camera.zoom + width / 2
    return image[np.ix_(rows.astype(int), cols.astype(int))]


def wait_until_shown(qtbot, tab, viewer, colors, tolerance):
    def is_shown():
        found = shown(tab, viewer.scene.camera, *viewer.canvas.size)
        assert np.abs(found - colors).max() <= tolerance, found

    tab.wait_for_text('picture')
    qtbot.waitUntil(is_shown, timeout=TIMEOUT)


@pytest.mark.parametrize(('render', 'tolerance'), [('browser', 1), ('server', 12)])  # video changes colors a little
def test_draws_what_the_viewer_has(open_tab, start, viewer, qtbot, render, tolerance):
    tab = open_tab(start(render=render).url)
    wait_until_shown(qtbot, tab, viewer, COLORS, tolerance)
    viewer.camera.zoom *= 0.7
    viewer.camera.center = 0, 25, 20
    wait_until_shown(qtbot, tab, viewer, COLORS, tolerance)
    viewer.layers[0].data = 255 - viewer.layers[0].data
    wait_until_shown(qtbot, tab, viewer, 255 - COLORS, tolerance)
    # the canvas follows the size of the page
    size = viewer.canvas.size
    tab.call('Emulation.setDeviceMetricsOverride', width=800, height=600, deviceScaleFactor=1, mobile=False)
    qtbot.waitUntil(lambda: viewer.canvas.size != size, timeout=TIMEOUT)
    wait_until_shown(qtbot, tab, viewer, 255 - COLORS, tolerance)


def test_mouse(open_tab, start, viewer, qtbot):
    """From the browser's events to the viewer's camera."""
    tab = open_tab(start().url)
    wait_until_shown(qtbot, tab, viewer, COLORS, 1)
    camera = viewer.scene.camera

    def under(x, y):
        return np.array(viewer.canvas_to_world((y, x), (0, 0)))

    pressed = under(300, 200)
    tab.drag((300, 200), (340, 170))
    qtbot.waitUntil(lambda: np.allclose(under(340, 170), pressed, atol=1e-3), timeout=TIMEOUT)

    zoom, pressed = camera.zoom, under(300, 200)
    tab.drag((300, 200), (300, 150), button='right')
    qtbot.waitUntil(lambda: camera.zoom == pytest.approx(zoom * 1.007**50), timeout=TIMEOUT)
    np.testing.assert_allclose(under(300, 200), pressed, atol=1e-3)

    zoom, pressed = camera.zoom, under(250, 220)
    tab.mouse('mouseWheel', 250, 220, deltaX=0, deltaY=100)  # towards the user, so out
    qtbot.waitUntil(lambda: camera.zoom < zoom, timeout=TIMEOUT)
    np.testing.assert_allclose(under(250, 220), pressed, atol=1e-3)
    wait_until_shown(qtbot, tab, viewer, COLORS, 1)

    tab.click('3D')
    qtbot.waitUntil(lambda: viewer.dims.ndisplay == 3, timeout=TIMEOUT)
    tab.wait_for(f"({tab.button('3D')}).ariaPressed === 'true'")
    angles, center = camera.angles, camera.center
    tab.drag((300, 200), (340, 170), modifiers=SHIFT)
    qtbot.waitUntil(lambda: camera.center != center, timeout=TIMEOUT)
    assert camera.angles == angles
    tab.drag((300, 200), (340, 170))
    qtbot.waitUntil(lambda: camera.angles != angles, timeout=TIMEOUT)


def test_buttons_and_keys(open_tab, start, viewer, qtbot):
    viewer.add_image(np.zeros((5, 40, 60)), name='stack', visible=False)
    tab = open_tab(start().url)
    wait_until_shown(qtbot, tab, viewer, COLORS, 1)
    picture = viewer.layers['picture']

    tab.click('Hide picture')
    qtbot.waitUntil(lambda: not picture.visible, timeout=TIMEOUT)
    wait_until_shown(qtbot, tab, viewer, np.zeros(3), 1)
    tab.click('Show picture')
    wait_until_shown(qtbot, tab, viewer, COLORS, 1)

    viewer.layers.selection.active = picture
    tab.wait_for("document.querySelector('button[title=picture]').ariaPressed === 'true'")
    tab.mouse('mousePressed', 300, 200, button='left', buttons=1, clickCount=1)  # it gets the keys
    tab.mouse('mouseReleased', 300, 200, button='left', clickCount=1)
    tab.press('v', 'KeyV', 86, 'v')
    qtbot.waitUntil(lambda: not picture.visible, timeout=TIMEOUT)

    # both ways, with a slider
    viewer.dims.set_current_step(0, 1)
    step = "document.querySelector('[aria-label=\"Axis 0, step\"]')"
    tab.wait_for(f"({step})?.value === '1'")
    tab.evaluate("document.querySelector('[role=slider][aria-label=\"Axis 0\"]').focus()")
    tab.press('ArrowRight', 'ArrowRight', 39)
    qtbot.waitUntil(lambda: viewer.dims.current_step[0] == 2, timeout=TIMEOUT)
    tab.wait_for(f"({step}).value === '2'")


def test_console_in_the_page(open_tab, start, viewer, qtbot):
    tab = open_tab(start(console=True).url)
    tab.wait_for_text('picture')
    tab.click('Python console')
    tab.box("document.querySelector('textarea')")
    tab.wait_for("document.activeElement.tagName === 'TEXTAREA'")
    tab.call('Input.insertText', text='viewer.layers[0].name = "renamed"; 6 * 7')
    tab.press('Enter', 'Enter', 13, '\r')
    tab.wait_for_text('Out[1]: 42')
    assert viewer.layers[0].name == 'renamed'
    tab.box(tab.button('Hide renamed'))
    assert tab.evaluate("document.querySelector('textarea').value") == ''


def test_spectators_have_a_view_of_their_own(open_tab, start, viewer, qtbot):
    server = start()
    main, other = open_tab(server.url), open_tab(server.view_url)
    wait_until_shown(qtbot, main, viewer, COLORS, 1)
    wait_until_shown(qtbot, other, viewer, COLORS, 1)
    main.wait_for_text('1 watching')
    other.wait_for_text('Following the presenter')
    (session,) = server.spectators.values()
    before = viewer.scene.camera.center

    other.drag((300, 200), (340, 170))
    other.wait_for_text('Follow the presenter')
    assert session.view.scene.camera.center != before
    assert viewer.scene.camera.center == before
    found = shown(other, session.view.scene.camera, *viewer.canvas.size)
    np.testing.assert_allclose(found, COLORS, atol=1)
    assert other.evaluate(f"({other.button('Hide picture')}).disabled")
    other.press('v', 'KeyV', 86, 'v')
    other.click('Follow the presenter')
    other.wait_for_text('Following the presenter')
    assert viewer.layers[0].visible


def test_a_second_page_takes_over(open_tab, start, viewer, qtbot):
    url = start().url
    first = open_tab(url)
    wait_until_shown(qtbot, first, viewer, COLORS, 1)
    second = open_tab(url)
    wait_until_shown(qtbot, second, viewer, COLORS, 1)
    first.wait_for_text('napari is open in another page')
    first.click('Reload')
    second.wait_for_text('napari is open in another page')
    wait_until_shown(qtbot, first, viewer, COLORS, 1)


def test_the_page_says_what_is_wrong(open_tab, start, viewer):
    server = start()
    tab = open_tab(server.url.split('?')[0])
    tab.wait_for_text('This page needs its full address')
    tab = open_tab(server.url)
    tab.wait_for_text('picture')
    server.close()
    tab.wait_for_text('The connection to napari is gone')
