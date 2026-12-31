"""Serves the page, and carries messages between it and the viewer."""

from __future__ import annotations

import asyncio
import hmac
import json
import logging
import secrets
import tempfile
import threading
import time
import urllib.parse
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tornado.httpserver
import tornado.web
import tornado.websocket
from qtpy import QtCore

from napari_bovista.web.script import download, run_script
from napari_bovista.web.session import Session, has_window
from napari_bovista.web.spectator import SpectatorSession
from napari_bovista.web.widgets import Turns

if TYPE_CHECKING:
    from napari.components import ViewerModel

    from napari_bovista.web.console import Console

STATIC = Path(__file__).parent / 'static'
RENDERS = ('browser', 'server')
MAX_SPECTATORS = 20
SPECTATORS_SHARE = 0.5
"""How much of the viewer's time may go to drawing for all of them together."""
# What one can send, far more than a mouse does. Pages that send more are cut off.
MAX_MESSAGES_PER_SECOND = 500
MAX_MESSAGE_BYTES = 2**20
MAX_PRESENTER_MESSAGE_BYTES = 2**24
_PING_SECONDS = 20

logger = logging.getLogger(__name__)


class _Access:
    """What the handlers have in common.

    Those that control the viewer are at the top, and those that only look below ``view/``. Each has a
    token of its own, which doesn't work for the other.
    """

    request: Any

    def initialize(self, server: WebServer, is_view: bool, **kwargs: Any) -> None:
        super().initialize(**kwargs)
        self._server = server
        self.is_view = is_view
        self._cookie = server._cookie + ('-view' if is_view else '')

    def _is_allowed(self) -> bool:
        """Whether the request has a token, in the address or as the cookie it was swapped for."""
        given = self.get_query_argument('token', None) or self.get_cookie(self._cookie) or ''
        return hmac.compare_digest(given.encode(), self._server._tokens[self.is_view].encode())


def _has_wasm() -> bool:
    """Whether bovista is built for browsers, so that they can draw the frames."""
    return (STATIC / 'pkg' / 'bovista.js').exists()


class _Socket(_Access, tornado.websocket.WebSocketHandler):
    """Lives in the server's thread. Tornado only accepts pages from this server."""

    is_over = False
    """Whether what it still sends doesn't count."""
    _second = 0
    _message_count = 0
    """How many it has sent in that second."""

    async def get(self, *args: Any, **kwargs: Any) -> None:
        if not self._is_allowed():
            raise tornado.web.HTTPError(403)
        await super().get(*args, **kwargs)

    @property
    def ping_interval(self) -> float | None:
        # finds spectators that went away without saying so, as only so many fit
        return _PING_SECONDS if self.is_view else None

    @property
    def max_message_size(self) -> int:
        return MAX_MESSAGE_BYTES if self.is_view else MAX_PRESENTER_MESSAGE_BYTES

    def open(self) -> None:
        self.set_nodelay(True)

    def end(self) -> None:
        """Close it, and ignore it from now on, as the page may take a while to close too."""
        self.is_over = True
        self.close()

    def on_message(self, message: str | bytes) -> None:
        if self.is_over:
            return
        if self.is_view and self._is_too_much():
            logger.warning('Cut off a spectator that sent too many messages')
            self.end()
            self.on_close()  # it may never answer that
            return
        message = json.loads(message)
        if message['type'] == 'console_interrupt' and not self.is_view:  # the viewer's thread is busy with what to interrupt
            if self._server.console is not None:
                self._server.console.interrupt()
            return
        self._server._received.emit(self, message)

    def _is_too_much(self) -> bool:
        second = int(time.monotonic())
        self._message_count = self._message_count + 1 if second == self._second else 1
        self._second = second
        return self._message_count > MAX_MESSAGES_PER_SECOND

    def on_close(self) -> None:
        self._server._received.emit(self, {'type': 'closed'})


class _Settings(_Access, tornado.web.RequestHandler):
    """What the page needs to know before it connects."""

    def get(self) -> None:
        if not self._is_allowed():
            raise tornado.web.HTTPError(403)
        self.set_header('Cache-Control', 'no-store')
        self.write({
            'render': self._server.render,
            'renders': self._server.view_renders if self.is_view else self._server.renders,
            'console': self._server.console is not None and not self.is_view,
            'viewOnly': self.is_view,
        })


class _Files(_Access, tornado.web.StaticFileHandler):
    """The page itself, which has nothing private."""

    def prepare(self) -> None:
        if (token := self.get_query_argument('token', None)) and self._is_allowed():
            # keeps it out of the address bar and history
            path = '/view/' if self.is_view else '/'
            is_secure = self.request.headers.get('X-Forwarded-Proto') == 'https'  # through a tunnel
            self.set_cookie(self._cookie, token, path=path, httponly=True, samesite='Strict', secure=is_secure)
            self.redirect('./')

    def set_extra_headers(self, path: str) -> None:
        self.set_header('Cache-Control', 'no-cache')


class WebServer(QtCore.QObject):
    """Shows a viewer to one browser at a time: a new one takes over.

    Others can look on at the ``view_url``, with a camera of their own.

    The network has a thread of its own. The viewer is only touched in the thread
    this was created in, which must run Qt's event loop.
    """

    _received = QtCore.Signal(object, object)
    _downloaded = QtCore.Signal(object, object, object)

    def __init__(
        self, viewer: ViewerModel, port: int = 8765, address: str = '127.0.0.1', render: str = 'browser',
        token: str | None = None, console: bool = False,
    ) -> None:
        super().__init__()
        if render not in RENDERS:
            raise ValueError(f"render must be 'browser' or 'server', not {render!r}")
        if not (STATIC / 'index.html').exists():
            raise FileNotFoundError("The page isn't built. In napari-bovista/web-ui, run: npm ci && npm run build")
        has_wasm = _has_wasm()
        if render == 'browser' and not has_wasm:
            raise FileNotFoundError(
                f"bovista isn't built for browsers. In its repository, run: ./build_wasm.sh {STATIC / 'pkg'}"
            )
        self.viewer = viewer
        self.render = render
        self.renders = list(RENDERS) if has_wasm else ['server']  # that a page can choose from
        # Data only leaves this process if it was started so that it does
        self.view_renders = self.renders if render == 'browser' else ['server']
        self.token = token or secrets.token_urlsafe(18)
        self.view_token = secrets.token_urlsafe(18)
        self._tokens = self.token, self.view_token
        self.session: Session | None = None
        self._socket: _Socket | None = None
        self.spectators: dict[_Socket, SpectatorSession] = {}
        self._spectators_turns = Turns(SPECTATORS_SHARE)
        self._was_shown = False
        self.console: Console | None = None
        if console:
            from napari_bovista.web.console import Console

            self.console = Console(viewer, self._send_to_page)
        self._is_running_script = False
        self._received.connect(self._on_message, QtCore.Qt.ConnectionType.QueuedConnection)
        self._downloaded.connect(self._on_script, QtCore.Qt.ConnectionType.QueuedConnection)

        started: Any = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, args=(port, address, started), name='napari-bovista-web', daemon=True
        )
        self._thread.start()
        started.wait()
        if self._error is not None:
            self._close_console()
            raise self._error

    def close(self) -> None:
        if not self._thread.is_alive():
            return
        self._end_session()
        self._end_spectators()
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)
        self._close_console()

    def _close_console(self) -> None:
        if self.console is not None:
            self.console.close()
            self.console = None

    # -- server thread ---------------------------------------------------------------
    def _run(self, port: int, address: str, started: threading.Event) -> None:
        async def main() -> None:
            self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
            app = tornado.web.Application(
                [
                    route
                    for prefix, access in (
                        ('/view/', {'server': self, 'is_view': True}), ('/', {'server': self, 'is_view': False}),
                    )
                    for route in (
                        (f'{prefix}socket', _Socket, access),
                        (f'{prefix}settings.json', _Settings, access),
                        (f'{prefix}(.*)', _Files, access | {'path': str(STATIC), 'default_filename': 'index.html'}),
                    )
                ],
            )
            server = tornado.httpserver.HTTPServer(app)
            server.listen(port, address)
            actual = self.port = next(iter(server._sockets.values())).getsockname()[1]
            self._cookie = f'napari-bovista-{actual}'  # cookies are shared between ports
            host = 'localhost' if address in ('', '0.0.0.0') else address  # those are all addresses
            token, view_token = map(urllib.parse.quote, self._tokens)
            self.url = f'http://{host}:{actual}/?token={token}'  # to control the viewer
            self.view_url = f'http://{host}:{actual}/view/?token={view_token}'  # to only look
            started.set()
            await self._stop.wait()
            server.stop()
            await server.close_all_connections()

        try:
            asyncio.run(main())
        except BaseException as e:  # noqa: BLE001 - raised in the other thread
            self._error = e
        finally:
            started.set()

    # -- viewer thread ------------------------------------------------------------------
    def _send(self, socket: _Socket, message: Any, is_last: bool = False) -> None:
        binary = isinstance(message, bytes)

        async def write() -> None:
            try:
                await socket.write_message(message if binary else json.dumps(message), binary=binary)
            except tornado.websocket.WebSocketClosedError:
                pass  # we'll hear about it
            if is_last:
                socket.end()

        self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(write()))

    def _send_to_page(self, message: dict[str, Any]) -> None:
        if (socket := self._socket) is not None:
            self._send(socket, message)

    def _on_message(self, socket: _Socket, message: dict[str, Any]) -> None:
        if socket.is_over and message['type'] != 'closed':
            return  # it was sent before that
        if socket.is_view:
            self._on_spectator_message(socket, message)
        elif message['type'] == 'hello':
            if socket is self._socket:
                return
            if self._socket is not None:
                self._send(self._socket, {'type': 'replaced'}, is_last=True)
            self._end_session()
            try:
                self._start_session(socket, message)
            except Exception as e:  # PyQt would end the process
                logger.exception('Could not show the viewer')
                self._end_session()
                self._send(socket, {'type': 'failed', 'message': str(e) or type(e).__name__}, is_last=True)
        elif socket is not self._socket:
            return
        elif message['type'] == 'closed':
            self._end_session()
        else:
            try:
                if message['type'].startswith('console_'):
                    if self.console is None:
                        raise RuntimeError('There is no console. Start napari_bovista.web with --console to have one.')
                    self.console.receive(message)
                elif message['type'] == 'run_script':
                    self._run_script(socket, message['url'])
                else:
                    self.session.receive(message)
            except Exception as e:
                logger.exception('Could not handle %s', json.dumps(message))
                self._send(socket, {'type': 'notice', 'severity': 'error', 'message': str(e) or type(e).__name__})

    def _start_session(self, socket: _Socket, message: dict[str, Any]) -> None:
        render = message.get('render')
        self._socket = socket
        self.session = Session(
            self.viewer, lambda m: self._send(socket, m), message, render if render in self.renders else self.render
        )
        self.session.set_spectators(len(self.spectators))
        if self.console is not None:
            self.console.send_all()
        if not self._was_shown and not has_window(self.viewer):
            self._was_shown = True
            # the canvas has its real size now, but the angles may have been chosen
            self.viewer.reset_view(reset_camera_angle=False)

    def _on_spectator_message(self, socket: _Socket, message: Any) -> None:
        session = self.spectators.get(socket)
        try:
            if message['type'] == 'closed':
                self._end_spectators([socket])
            elif session is not None:
                session.receive(message)
            elif message['type'] == 'hello':
                if len(self.spectators) >= MAX_SPECTATORS:
                    self._send(socket, {'type': 'full'}, is_last=True)
                    return
                render = message.get('render')
                self.spectators[socket] = SpectatorSession(
                    self.viewer, lambda m: self._send(socket, m), message,
                    render if render in self.view_renders else self.render, self._spectators_turns,
                )
                self._count_spectators()
        except Exception as e:  # noqa: BLE001 - they can send anything
            logger.warning('Could not handle what a spectator sent: %r', e)

    def _end_spectators(self, sockets: list[_Socket] | None = None) -> None:
        for socket in list(self.spectators) if sockets is None else sockets:
            if (session := self.spectators.pop(socket, None)) is not None:
                session.close()
        self._count_spectators()

    def _count_spectators(self) -> None:
        if self.session is not None:
            self.session.set_spectators(len(self.spectators))

    def _run_script(self, socket: _Socket, url: str) -> None:
        """Show the viewer that the script at ``url`` makes, in place of this one."""
        if self.console is None:  # the same permission
            raise RuntimeError('The page may not run scripts. Start napari_bovista.web with --console to allow that.')
        if self._is_running_script:
            raise RuntimeError('A script is still running')
        self._is_running_script = True

        def fetch() -> None:
            folder = tempfile.TemporaryDirectory()
            try:
                result = download(url, folder.name)
            except Exception as e:  # noqa: BLE001 - the page shows it
                result = e
            self._downloaded.emit(socket, folder, result)

        threading.Thread(target=fetch, name='napari-bovista-script', daemon=True).start()

    def _on_script(self, socket: _Socket, folder: tempfile.TemporaryDirectory, result: str | Exception) -> None:
        try:
            if socket is not self._socket:
                return  # that page is gone
            if isinstance(result, Exception):
                raise result
            viewer = run_script(result)
        except Exception as e:
            logger.exception('Could not run the script')
            self._send(socket, {'type': 'script_failed', 'message': f'{type(e).__name__}: {e}'})
        else:
            self._end_session()
            watching = list(self.spectators)
            self._end_spectators()
            self.viewer = viewer
            self._was_shown = False
            if self.console is not None:
                self.console.set_viewer(viewer)
            for page in [socket, *watching]:
                self._send(page, {'type': 'reload'})
        finally:
            self._is_running_script = False
            folder.cleanup()

    def _end_session(self) -> None:
        session, self.session, self._socket = self.session, None, None
        if session is not None:
            try:
                session.close()
            except Exception:  # PyQt would end the process
                logger.exception('Could not close a page')


def serve(
    viewer: ViewerModel, port: int = 8765, address: str = '127.0.0.1', render: str = 'browser',
    token: str | None = None, console: bool = False,
) -> WebServer:
    """Show ``viewer`` at the returned server's ``url``, until its ``close()``.

    ``viewer`` is a ``ViewerModel``, or a ``napari.Viewer``, whose window then shows the same.
    Port 0 picks a free one.
    ``render`` is what draws the frames: the page ('browser', which gets the data that's
    in view), or this process ('server', which sends video). It's only what a page starts
    with: its View menu can change it.

    Whoever has the ``url`` can see and change the viewer. The server's ``view_url`` is for
    others to look on: they move their own camera, and can't change anything. So each
    has a ``token``, a random one by default, and nobody can connect without that. It
    isn't encrypted: for another computer, use a tunnel, such as SSH or Tailscale
    rather than ``address``.

    With ``console``, the page has a Python console. Whoever has the ``url`` can then run
    anything on this computer, as you.
    """
    return WebServer(viewer, port, address, render, token, console)
