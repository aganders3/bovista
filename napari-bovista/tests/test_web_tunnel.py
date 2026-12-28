"""Opening the web page, also from other computers."""

from __future__ import annotations

import json

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_bovista.web import tunnel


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


def test_a_replaced_page_cannot_take_over_later(server, qtbot):
    import asyncio

    from tornado.httpclient import HTTPRequest
    from tornado.websocket import websocket_connect

    hello = {'type': 'hello', 'width': 300, 'height': 200, 'ratio': 1}

    def wait_for(coroutine):
        future = asyncio.run_coroutine_threadsafe(coroutine, server._loop)
        qtbot.waitUntil(future.done)
        return future.result()

    async def connect(url):
        address = url.replace('http', 'ws', 1).replace('/?', '/socket?')
        return await websocket_connect(HTTPRequest(address))

    async def rest(page):
        """What the page gets until it's disconnected."""
        messages = []
        while (message := await page.read_message()) is not None:
            messages.append(message)
        return messages

    async def say_hello(page):
        await page.write_message(json.dumps(hello))

    def take_over(page):
        before = server._socket
        wait_for(say_hello(page))
        qtbot.waitUntil(lambda: server._socket is not before)
        return server._socket

    first = wait_for(connect(server.url))
    replaced = take_over(first)
    in_control = take_over(wait_for(connect(server.url)))
    assert json.loads(wait_for(rest(first))[-1]) == {'type': 'replaced'}
    server._on_message(replaced, hello)  # was on its way
    assert server._socket is in_control
    assert server.session is not None


def test_links_work_through_a_tunnel(server):
    """Such as Tailscale's, which passes on the host name and says that it's https."""
    import asyncio

    from tornado.httpclient import AsyncHTTPClient, HTTPRequest
    from tornado.websocket import websocket_connect

    host = 'me.tail.ts.net'
    headers = {'Host': host, 'X-Forwarded-For': '100.64.0.1', 'X-Forwarded-Proto': 'https'}

    async def open_page(url):
        request = HTTPRequest(url, headers=headers, follow_redirects=False)
        cookie = (await AsyncHTTPClient().fetch(request, raise_error=False)).headers['Set-Cookie']
        address = url.replace('http', 'ws', 1).split('?')[0] + 'socket'
        page_headers = headers | {'Origin': f'https://{host}', 'Cookie': cookie.split(';')[0]}
        (await websocket_connect(HTTPRequest(address, headers=page_headers))).close()
        return cookie

    for url in (server.url, server.view_url):
        assert 'secure' in asyncio.run_coroutine_threadsafe(open_page(url), server._loop).result(5).lower()


def test_tunnel_command(monkeypatch):
    for name in ('SSH_CONNECTION', *tunnel._LOGIN_NODES, *tunnel._LOGIN_NODES.values()):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(tunnel.getpass, 'getuser', lambda: 'me')
    monkeypatch.setattr(tunnel.socket, 'gethostname', lambda: 'node7')
    assert tunnel.tunnel_command(8765) is None
    monkeypatch.setenv('SSH_CONNECTION', 'something')
    assert tunnel.tunnel_command(8765) == 'ssh -N -L 8765:localhost:8765 me@node7'
    monkeypatch.setenv('SLURM_JOB_ID', '1')
    assert tunnel.tunnel_command(8765) == 'ssh -N -L 8765:localhost:8765 -J <login node> me@node7'
    monkeypatch.setenv('SLURM_SUBMIT_HOST', 'login1')
    assert tunnel.tunnel_command(8765) == 'ssh -N -L 8765:localhost:8765 -J me@login1 me@node7'


def test_panel_copies_links(make_viewer, monkeypatch, server):
    from qtpy.QtWidgets import QApplication

    from napari_bovista.web import panel

    monkeypatch.setattr(panel.webbrowser, 'open', lambda url: None)
    browser_panel = panel.BrowserPanel(make_viewer())
    assert not browser_panel._copy_button.isEnabled()
    browser_panel._open()
    browser_panel._copy()
    assert QApplication.clipboard().text() == browser_panel._server.url
    browser_panel._copy_view()
    assert QApplication.clipboard().text() == browser_panel._server.view_url
    browser_panel._stop()
