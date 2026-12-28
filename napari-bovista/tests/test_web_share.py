"""Opening the web page on other computers."""

from __future__ import annotations

import json
import os
import signal
import ssl
import subprocess
import sys

import numpy as np
import pytest
from napari.components import ViewerModel

from napari_bovista.web import share


@pytest.fixture
def server(qtbot, monkeypatch, tmp_path):
    from napari_bovista.web import server as module

    (tmp_path / 'pkg').mkdir()
    (tmp_path / 'pkg' / 'bovista.js').touch()
    (tmp_path / 'index.html').write_text('the page')
    monkeypatch.setattr(module, 'STATIC', tmp_path)
    monkeypatch.setattr(share, 'network_address', lambda: '127.0.0.1')
    certificate_for = share.certificate_for
    monkeypatch.setattr(share, 'certificate_for', lambda address: certificate_for(address, tmp_path / 'certificates'))
    viewer = ViewerModel()
    viewer.add_image(np.zeros((20, 30)))
    server = module.serve(viewer, port=0)
    yield server
    server.close()


def test_certificate_is_kept(tmp_path):
    share.certificate_for('192.168.1.2', tmp_path)
    (path,) = tmp_path.iterdir()
    if sys.platform != 'win32':
        assert path.stat().st_mode & 0o777 == 0o600
    first = path.read_bytes()
    share.certificate_for('192.168.1.2', tmp_path)
    assert path.read_bytes() == first
    path.write_text('broken')
    share.certificate_for('192.168.1.2', tmp_path)
    assert path.read_bytes().startswith(b'-----BEGIN')


def test_share_in_the_network(server, qtbot, tmp_path):
    import asyncio

    from tornado.httpclient import HTTPRequest
    from tornado.websocket import websocket_connect

    url = server.share('network')
    assert url.startswith('https://127.0.0.1:')
    token = url.split('token=')[1]
    assert server.token not in url  # that one is for this computer
    trusted = ssl.create_default_context(cafile=str(tmp_path / 'certificates' / '127.0.0.1.pem'))

    async def connect(token):
        address = url.replace('https', 'wss').split('?')[0] + f'socket?token={token}'
        return await websocket_connect(HTTPRequest(address, ssl_options=trusted))

    def run(coroutine):
        return asyncio.run_coroutine_threadsafe(coroutine, server._loop)

    with pytest.raises(Exception, match='403'):
        run(connect('wrong')).result(5)
    page = run(connect(token)).result(5)

    async def hello():
        await page.write_message(json.dumps({'type': 'hello', 'width': 300, 'height': 200, 'ratio': 1}))

    run(hello()).result(5)
    qtbot.waitUntil(lambda: server.session is not None)
    server.stop_sharing()
    qtbot.waitUntil(lambda: server.session is None)  # that page is gone
    assert server.shared_url is None
    with pytest.raises(OSError):
        run(connect(token)).result(5)


@pytest.mark.parametrize('is_view', [False, True])
def test_shared_links_only_work_until_sharing_stops(server, is_view):
    import asyncio

    from tornado.httpclient import AsyncHTTPClient, HTTPRequest

    async def fetch(url, **options):
        request = HTTPRequest(url, validate_cert=False, follow_redirects=False, **options)
        return await AsyncHTTPClient().fetch(request, raise_error=False)

    def get(url, **options):
        return asyncio.run_coroutine_threadsafe(fetch(url, **options), server._loop).result(5)

    def link():
        return server.shared_view_url if is_view else server.shared_url

    def settings(page, token):
        return get(f'{page}settings.json?token={token}').code

    server.share('network')
    own_page, own = (server.view_url if is_view else server.url).split('?token=')
    page, old = link().split('?token=')
    cookie = {'Cookie': get(link()).headers['Set-Cookie'].split(';')[0]}
    assert settings(page, old) == get(f'{page}settings.json', headers=cookie).code == 200
    other = (server.shared_url if is_view else server.shared_view_url).split('?token=')[1]
    assert settings(page, other) == 403  # each only for its own

    server.stop_sharing()
    assert settings(own_page, old) == 403
    server.share('network')
    page, new = link().split('?token=')
    assert settings(page, old) == get(f'{page}settings.json', headers=cookie).code == 403
    assert settings(page, new) == 200
    assert settings(own_page, own) == 200  # stays the same


def test_only_the_page_in_control_stays_connected(server, qtbot):
    """Others can't take over later, neither those that were replaced nor those that never were in control."""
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
        return await websocket_connect(HTTPRequest(address, validate_cert=False))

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

    server.share('network')
    first, idle = wait_for(connect(server.shared_url)), wait_for(connect(server.shared_url))
    replaced = take_over(first)
    in_control = take_over(wait_for(connect(server.url)))
    assert json.loads(wait_for(rest(first))[-1]) == {'type': 'replaced'}
    server._on_message(replaced, hello)  # was on its way
    assert server._socket is in_control

    server.stop_sharing()
    assert wait_for(rest(idle)) == []
    assert server._socket is in_control
    assert server.session is not None


FAKE = """#!{python}
import json, os, sys, time
if sys.argv[1] == 'status':
    print(json.dumps({status}))
else:
    if os.fork():  # as on a Mac, where a script starts the real one
        os.wait()
    print({says!r}, os.getpid(), flush=True)
    time.sleep(60 if {stays} else 0)
"""
STATUS = {'BackendState': 'Running', 'CertDomains': ['me.tail.ts.net'], 'Self': {'DNSName': 'me.tail.ts.net.'}}


@pytest.fixture
def tailscale(monkeypatch, tmp_path):
    if sys.platform == 'win32':
        pytest.skip('needs a script that can be run')

    def make(status=STATUS, says='Available within your tailnet:', stays=True):
        path = tmp_path / 'tailscale'
        path.write_text(FAKE.format(python=sys.executable, status=status, says=says, stays=stays))
        os.chmod(path, 0o755)
        monkeypatch.setattr(share, 'tailscale_command', lambda: str(path))

    return make


def is_group_alive(pid):
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):  # the latter for zombies on a Mac
        return False
    return True


def test_share_with_tailscale(server, tailscale, qtbot):
    tailscale()
    assert server.share('tailscale').startswith(f'https://me.tail.ts.net:{server.port}/?token=')
    process = server._tailscale._process
    assert process.args[1:] == ['serve', f'--https={server.port}', f'http://127.0.0.1:{server.port}']
    server.stop_sharing()
    assert process.poll() is not None
    qtbot.waitUntil(lambda: not is_group_alive(process.pid))


@pytest.mark.skipif(sys.platform == 'win32', reason='has no such signal')
def test_nothing_is_shared_once_the_terminal_closes(tailscale, qtbot, tmp_path):
    tailscale()
    ids = tmp_path / 'pids'
    script = tmp_path / 'show.py'
    (tmp_path / 'pkg').mkdir()
    (tmp_path / 'pkg' / 'bovista.js').touch()
    (tmp_path / 'index.html').write_text('the page')
    script.write_text(f"""
import sys
from pathlib import Path
from napari_bovista.web import __main__, server, share
from napari_bovista.web.server import WebServer

server.STATIC = Path({str(tmp_path)!r})
share.tailscale_command = lambda: {str(tmp_path / 'tailscale')!r}
original = WebServer.share
def share_and_tell(self, way):
    url = original(self, way)
    open({str(ids)!r}, 'w').write(str(self._tailscale._process.pid))
    return url
WebServer.share = share_and_tell
sys.argv = ['x', '--share', 'tailscale', '--no-browser', '--port', '0']
__main__.main()
""")
    output = tmp_path / 'output'
    with open(output, 'w') as file:
        program = subprocess.Popen([sys.executable, str(script)], stdout=file, stderr=file, start_new_session=True)
    try:
        qtbot.waitUntil(lambda: 'control it from elsewhere' in output.read_text(), timeout=60_000)
        program.send_signal(signal.SIGHUP)
        program.wait(20)
        group = int(ids.read_text())
        qtbot.waitUntil(lambda: not is_group_alive(group))
    finally:
        if program.poll() is None:
            program.kill()


@pytest.mark.parametrize(('options', 'message'), [
    ({'status': STATUS | {'BackendState': 'Stopped'}}, "isn't connected"),
    ({'status': STATUS | {'CertDomains': None}}, 'no HTTPS certificates'),
    ({'says': 'port in use', 'stays': False}, 'port in use'),
])
def test_tailscale_says_why_not(server, tailscale, options, message):
    tailscale(**options)
    with pytest.raises(RuntimeError, match=message):
        server.share('tailscale')
    assert server.shared is None


def test_tunnel_command(monkeypatch):
    for name in ('SSH_CONNECTION', *share._LOGIN_NODES, *share._LOGIN_NODES.values()):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(share.getpass, 'getuser', lambda: 'me')
    monkeypatch.setattr(share.socket, 'gethostname', lambda: 'node7')
    assert share.tunnel_command(8765) is None
    monkeypatch.setenv('SSH_CONNECTION', 'something')
    assert share.tunnel_command(8765) == 'ssh -N -L 8765:localhost:8765 me@node7'
    monkeypatch.setenv('SLURM_JOB_ID', '1')
    assert share.tunnel_command(8765) == 'ssh -N -L 8765:localhost:8765 -J <login node> me@node7'
    monkeypatch.setenv('SLURM_SUBMIT_HOST', 'login1')
    assert share.tunnel_command(8765) == 'ssh -N -L 8765:localhost:8765 -J me@login1 me@node7'


def test_panel_shares(make_viewer, monkeypatch, tmp_path, server):
    from qtpy.QtWidgets import QApplication

    from napari_bovista.web import panel

    monkeypatch.setattr(panel.webbrowser, 'open', lambda url: None)
    browser_panel = panel.BrowserPanel(make_viewer())
    box = browser_panel._share_box
    assert not box.isEnabled()
    browser_panel._open()
    assert box.currentData() is None
    box.setCurrentIndex(box.findData('network'))
    browser_panel._share()
    browser_panel._copy()
    assert QApplication.clipboard().text() == browser_panel._server.shared_url
    assert box.currentData() == 'network'
    monkeypatch.setattr(browser_panel._server, 'share', lambda way: 1 / 0)
    box.addItem('fails', 'fails')
    box.setCurrentIndex(box.findData('fails'))
    with pytest.raises(ZeroDivisionError):
        browser_panel._share()
    assert box.currentData() == 'network'
    box.setCurrentIndex(0)
    browser_panel._share()
    browser_panel._copy()
    assert QApplication.clipboard().text() == browser_panel._server.url
    browser_panel._stop()
