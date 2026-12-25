"""Serves the page, and carries messages between it and the viewer."""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path
from typing import TYPE_CHECKING, Any

import tornado.httpserver
import tornado.web
import tornado.websocket
from qtpy import QtCore

from napari_bovista.web.session import Session

if TYPE_CHECKING:
    from napari.components import ViewerModel

STATIC = Path(__file__).parent / 'static'

logger = logging.getLogger(__name__)


class _Socket(tornado.websocket.WebSocketHandler):
    """Lives in the server's thread. Tornado only accepts pages from this server."""

    def initialize(self, server: WebServer) -> None:
        self._server = server

    def open(self) -> None:
        self.set_nodelay(True)

    def on_message(self, message: str | bytes) -> None:
        self._server._received.emit(self, json.loads(message))

    def on_close(self) -> None:
        self._server._received.emit(self, {'type': 'closed'})


class _Settings(tornado.web.RequestHandler):
    """What the page needs to know before it connects."""

    def initialize(self, server: WebServer) -> None:
        self._server = server

    def get(self) -> None:
        self.set_header('Cache-Control', 'no-store')
        self.write({'render': self._server.render})


class _Files(tornado.web.StaticFileHandler):
    def set_extra_headers(self, path: str) -> None:
        self.set_header('Cache-Control', 'no-cache')


class WebServer(QtCore.QObject):
    """Shows a viewer to one browser at a time: a new one takes over.

    The network has a thread of its own. The viewer is only touched in the thread
    this was created in, which must run Qt's event loop.
    """

    _received = QtCore.Signal(object, object)

    def __init__(
        self, viewer: ViewerModel, port: int = 8765, address: str = '127.0.0.1', render: str = 'browser'
    ) -> None:
        super().__init__()
        if render not in {'browser', 'server'}:
            raise ValueError(f"render must be 'browser' or 'server', not {render!r}")
        if render == 'server':
            import napari_bovista.web.video  # noqa: F401 - fail now if PyAV isn't installed
        elif not (STATIC / 'pkg' / 'bovista.js').exists():
            raise FileNotFoundError(
                f"bovista isn't built for browsers. In its repository, run: ./build_wasm.sh {STATIC / 'pkg'}"
            )
        self.viewer = viewer
        self.render = render
        self.session: Session | None = None
        self._socket: _Socket | None = None
        self._was_shown = False
        self._received.connect(self._on_message, QtCore.Qt.ConnectionType.QueuedConnection)

        started: Any = threading.Event()
        self._error: BaseException | None = None
        self._thread = threading.Thread(
            target=self._run, args=(port, address, started), name='napari-bovista-web', daemon=True
        )
        self._thread.start()
        started.wait()
        if self._error is not None:
            raise self._error

    def close(self) -> None:
        self._end_session()
        self._loop.call_soon_threadsafe(self._stop.set)
        self._thread.join(5)

    # -- server thread ---------------------------------------------------------------
    def _run(self, port: int, address: str, started: threading.Event) -> None:
        async def main() -> None:
            self._loop, self._stop = asyncio.get_running_loop(), asyncio.Event()
            app = tornado.web.Application(
                [
                    ('/socket', _Socket, {'server': self}),
                    ('/settings.json', _Settings, {'server': self}),
                    ('/(.*)', _Files, {'path': str(STATIC), 'default_filename': 'index.html'}),
                ],
                websocket_max_message_size=2**24,  # of what the page sends
            )
            server = tornado.httpserver.HTTPServer(app)
            server.listen(port, address)
            actual = next(iter(server._sockets.values())).getsockname()[1]
            self.url = f'http://{address}:{actual}/'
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
    def _send(self, socket: _Socket, message: Any) -> None:
        binary = isinstance(message, bytes)

        async def write() -> None:
            try:
                await socket.write_message(message if binary else json.dumps(message), binary=binary)
            except tornado.websocket.WebSocketClosedError:
                pass  # we'll hear about it

        self._loop.call_soon_threadsafe(lambda: asyncio.ensure_future(write()))

    def _on_message(self, socket: _Socket, message: dict[str, Any]) -> None:
        if message['type'] == 'hello':
            if self._socket is not None:
                self._send(self._socket, {'type': 'replaced'})
            self._end_session()
            self._socket = socket
            self.session = Session(self.viewer, lambda m: self._send(socket, m), message, self.render)
            if not self._was_shown:
                self._was_shown = True
                self.viewer.reset_view()  # the canvas has its real size now
        elif socket is not self._socket:
            return
        elif message['type'] == 'closed':
            self._end_session()
        else:
            try:
                self.session.receive(message)
            except Exception:
                logger.exception('Could not handle %s', message)

    def _end_session(self) -> None:
        if self.session is not None:
            self.session.close()
        self.session = self._socket = None


def serve(
    viewer: ViewerModel, port: int = 8765, address: str = '127.0.0.1', render: str = 'browser'
) -> WebServer:
    """Show ``viewer`` at the returned server's ``url``, until its ``close()``.

    ``viewer`` is a ``ViewerModel``, without a window. Port 0 picks a free one. Anyone
    who can reach ``address`` can see and change the viewer. ``render`` is what draws
    the frames: the page ('browser', which gets the data that's in view), or this
    process ('server', which sends video).
    """
    return WebServer(viewer, port, address, render)
