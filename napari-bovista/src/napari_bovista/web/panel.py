"""The panel in napari's Plugins menu that shows its viewer in a web page too."""

from __future__ import annotations

import webbrowser
from typing import TYPE_CHECKING

from qtpy import QtWidgets

from napari_bovista.web import share
from napari_bovista.web.server import WebServer, serve

if TYPE_CHECKING:
    import napari


_servers: dict[int, WebServer] = {}
"""By the id of the viewer, as napari makes a new panel after one was closed."""


def _stop(viewer_id: int) -> None:
    if (server := _servers.pop(viewer_id, None)) is not None:
        server.close()


class BrowserPanel(QtWidgets.QWidget):
    """Starts and stops a page with what's in napari's window. They stay in step."""

    def __init__(self, napari_viewer: napari.Viewer) -> None:
        super().__init__()
        self._viewer = getattr(napari_viewer, '__wrapped__', napari_viewer)  # plugins can get a proxy

        self._open_button = QtWidgets.QPushButton('Open in browser')
        self._open_button.clicked.connect(self._open)
        self._share_box = QtWidgets.QComboBox()
        self._share_box.addItem('This computer only', None)
        self._share_box.addItem('Local network', 'network')
        if share.tailscale_command() is not None:
            self._share_box.addItem('Tailscale', 'tailscale')
        self._share_box.setToolTip('Who can open the link')
        self._share_box.activated.connect(self._share)
        self._copy_button = QtWidgets.QPushButton('Copy link')
        self._copy_button.setToolTip('Whoever has the link can see and change this viewer')
        self._copy_button.clicked.connect(self._copy)
        self._copy_view_button = QtWidgets.QPushButton('Copy view-only link')
        self._copy_view_button.setToolTip('Whoever has this link can look around, but not change anything')
        self._copy_view_button.clicked.connect(self._copy_view)
        self._stop_button = QtWidgets.QPushButton('Stop')
        self._stop_button.clicked.connect(self._stop)
        self._status = QtWidgets.QLabel()
        self._status.setWordWrap(True)

        buttons = QtWidgets.QHBoxLayout()
        buttons.addWidget(self._copy_button)
        buttons.addWidget(self._copy_view_button)
        layout = QtWidgets.QVBoxLayout(self)
        layout.addWidget(self._open_button)
        layout.addWidget(self._share_box)
        layout.addLayout(buttons)
        layout.addWidget(self._stop_button)
        layout.addWidget(self._status)
        layout.addStretch()
        self._show_state()

    @property
    def _server(self) -> WebServer | None:
        return _servers.get(id(self._viewer))

    def _show_state(self) -> None:
        is_running = self._server is not None
        shared = self._server.shared if is_running else None
        self._share_box.setEnabled(is_running)
        self._share_box.setCurrentIndex(self._share_box.findData(shared))
        self._copy_button.setEnabled(is_running)
        self._copy_view_button.setEnabled(is_running)
        self._stop_button.setEnabled(is_running)
        if not is_running:
            status = 'Shows this viewer in a web page. The window keeps working.'
        elif shared is None:
            status = 'Running, for one page at a time. It goes on if you close this panel.'
        else:
            status = (
                'Whoever has the link controls this viewer. One page at a time: a new one takes over. '
                'Several can use the view-only link at once.'
            )
            if shared == 'network':
                status += ' Browsers warn about its certificate the first time.'
        self._status.setText(status)

    def _open(self) -> None:
        if self._server is None:
            viewer_id = id(self._viewer)
            _servers[viewer_id] = serve(self._viewer, port=0)
            self._viewer.window._qt_window.destroyed.connect(lambda *_: _stop(viewer_id))
            self._show_state()
        webbrowser.open(self._server.url)

    def _share(self) -> None:
        way = self._share_box.currentData()
        try:
            if way is None:
                self._server.stop_sharing()
            elif way != self._server.shared:
                self._server.share(way)
        finally:  # napari shows what went wrong
            self._show_state()

    def _copy(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self._server.shared_url or self._server.url)

    def _copy_view(self) -> None:
        QtWidgets.QApplication.clipboard().setText(self._server.shared_view_url or self._server.view_url)

    def _stop(self) -> None:
        _stop(id(self._viewer))
        self._show_state()
