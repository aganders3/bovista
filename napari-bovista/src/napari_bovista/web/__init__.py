"""An interactive napari canvas in a web page.

napari's viewer model, slicing, mouse and key bindings and this package's
adapters run in Python as usual. Only the drawing can happen elsewhere: what the
adapters would ask of bovista's Python bindings is sent to bovista in the
browser, which answers with the chunks it's missing. Or bovista draws here after all,
and the browser gets video.
"""

from napari_bovista.web.server import WebServer, serve

__all__ = ['WebServer', 'serve']
