"""An interactive napari canvas in a web page.

napari's viewer model, slicing, mouse and key bindings and this package's
adapters run in Python as usual. Only the drawing happens elsewhere: what the
adapters would ask of bovista's Python bindings is sent to bovista in the
browser, which answers with the chunks it's missing.
"""

from napari_bovista.web.server import WebServer, serve

__all__ = ['WebServer', 'serve']
