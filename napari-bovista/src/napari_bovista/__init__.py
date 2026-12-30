"""napari-bovista: a bovista (WebGPU) rendering backend for napari.

Turn it on before creating viewers::

    import napari, napari_bovista
    napari_bovista.install()
    viewer = napari.Viewer()

or start napari with it: ``python -m napari_bovista [files...]``.
"""

from typing import Any

from napari_bovista._install import install, uninstall
from napari_bovista.colormaps import see_through
from napari_bovista.transparency import set_transparency

__version__ = '0.1.0a2'
__all__ = ['BovistaCanvas', 'install', 'see_through', 'set_transparency', 'uninstall']


def __getattr__(name: str) -> Any:
    # imported lazily: it pulls in Qt
    if name == 'BovistaCanvas':
        from napari_bovista.canvas import BovistaCanvas

        return BovistaCanvas
    raise AttributeError(f'module {__name__!r} has no attribute {name!r}')
