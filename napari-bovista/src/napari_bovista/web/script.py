"""Run a script written for napari's window, such as those in its gallery, without one."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path
from typing import Any
from unittest import mock

from napari.components import ViewerModel


def run_script(path: str) -> ViewerModel:
    """Run a Python file and return the viewer it makes.

    Meanwhile ``napari.Viewer`` makes a viewer without a window, and ``napari.run`` returns
    at once.
    """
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
        runpy.run_path(str(script), run_name='__main__')
    if not viewers:
        raise ValueError(f"{path} didn't make a napari.Viewer")
    return viewers[0]
