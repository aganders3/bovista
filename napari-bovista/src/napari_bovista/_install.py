"""Make new napari viewers use this backend, without modifying napari.

``QtViewer`` takes a ``canvas_class``, which nothing in napari passes, so its
default is replaced here. napari 0.10 also builds layer visuals through a
module global (``create_vispy_layer``); on napari versions where the canvas
does that itself (``canvas.add_visual_for_layer``) there is nothing to patch.
"""

from __future__ import annotations

import functools
from typing import Any

_undo: list[Any] = []


def install() -> None:
    """Make every napari viewer created from now on use bovista."""
    if _undo:
        return
    import napari._qt.qt_viewer as qt_viewer

    from napari_bovista.canvas import BovistaCanvas
    from napari_bovista.layers import create_bovista_layer
    from napari_bovista.menu import add_menu

    original_init = qt_viewer.QtViewer.__init__

    @functools.wraps(original_init)
    def __init__(self: Any, *args: Any, canvas_class: Any = None, **kwargs: Any) -> None:
        # not in install(), as napari's application, which has the menus, is made with its window
        if (remove_menu := add_menu()) is not None:
            _undo.append(remove_menu)
        original_init(self, *args, canvas_class=canvas_class or BovistaCanvas, **kwargs)

    qt_viewer.QtViewer.__init__ = __init__
    _undo.append(lambda: setattr(qt_viewer.QtViewer, '__init__', original_init))

    if hasattr(qt_viewer, 'create_vispy_layer'):
        original_create = qt_viewer.create_vispy_layer
        qt_viewer.create_vispy_layer = create_bovista_layer
        _undo.append(lambda: setattr(qt_viewer, 'create_vispy_layer', original_create))


def uninstall() -> None:
    """Restore napari's own backend for viewers created afterwards."""
    while _undo:
        _undo.pop()()
