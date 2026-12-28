"""Run a script written for napari's window, such as those in its gallery, without one."""

from __future__ import annotations

import re
import runpy
import sys
import tempfile
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any
from unittest import mock

from napari.components import ViewerModel

MAX_BYTES = 2**22
TIMEOUT_SECONDS = 30


def is_url(path: str) -> bool:
    return path.startswith(('http://', 'https://'))


def download(url: str, folder: str) -> str:
    """Save the script at ``url`` in ``folder``, and return its path. GitHub's page of a file will do."""
    url = url.strip()
    if not is_url(url):
        raise ValueError('The address has to start with http:// or https://')
    # the page about a file, rather than the file
    url = re.sub(r'^https?://github\.com/([^/]+/[^/]+)/(?:blob|raw)/', r'https://raw.githubusercontent.com/\1/', url)
    with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:
        if response.headers.get_content_type() == 'text/html':
            raise ValueError("That's the address of a web page, not of a Python script")
        data = response.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise ValueError('That file is too large to be a script')
    name = Path(urllib.parse.unquote(urllib.parse.urlsplit(url).path)).name
    path = Path(folder) / (name or 'script.py')
    path.write_bytes(data)
    return str(path)


def run_script(path: str) -> ViewerModel:
    """Run a Python file, or the one at a URL, and return the viewer it makes.

    Meanwhile ``napari.Viewer`` makes a viewer without a window, and ``napari.run`` returns
    at once.
    """
    if is_url(path):
        with tempfile.TemporaryDirectory() as folder:
            return run_script(download(path, folder))

    import napari
    import napari.view_layers
    import napari.viewer
    from napari.plugins import _initialize_plugins

    viewers: list[ViewerModel] = []

    class Viewer(ViewerModel):
        def __init__(self, *, show: bool = True, show_welcome_screen: bool = True, **kwargs: Any) -> None:
            super().__init__(**kwargs)
            viewers.append(self)

        @property
        def window(self) -> Any:
            raise RuntimeError("The web page has no napari window, so scripts can't add widgets or menus to it")

        def show(self, *, block: bool = False) -> None:
            pass

    def current_viewer() -> ViewerModel | None:
        return viewers[-1] if viewers else None

    def run(*args: Any, **kwargs: Any) -> None:
        pass

    _initialize_plugins()  # as a window would
    script = Path(path).resolve()
    with (
        mock.patch.object(napari, 'Viewer', Viewer),
        mock.patch.object(napari, 'current_viewer', current_viewer),
        mock.patch.object(napari, 'run', run),
        mock.patch.object(napari.viewer, 'Viewer', Viewer),
        mock.patch.object(napari.viewer, 'current_viewer', current_viewer),
        mock.patch.object(napari.view_layers, 'Viewer', Viewer),
        mock.patch.object(sys, 'argv', [str(script)]),
        mock.patch.object(sys, 'path', [str(script.parent), *sys.path]),
    ):
        try:
            runpy.run_path(str(script), run_name='__main__')
        except SystemExit as e:  # that would end the web page too
            if e.code not in (None, 0):
                raise RuntimeError(f'{script.name} stopped with: {e.code}') from e
    if not viewers:
        raise ValueError(f"{script.name} didn't make a napari.Viewer")
    return viewers[0]
