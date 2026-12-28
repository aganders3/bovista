# napari-bovista

Shows [napari](https://napari.org) in a browser. napari runs in Python as always, and a web page has its layers, tools and sliders, and draws with [bovista](https://github.com/aganders3/bovista), a WebGPU renderer.

![napari in a browser, showing a volume, labels and points in 3D](https://raw.githubusercontent.com/aganders3/bovista/main/docs/guide/src/images/napari-web.jpg)

**Next to napari** 0.10 or later, it's a plugin: choose *Open in browser* in the Plugins menu, and the window's viewer shows in a web page too.

```sh
pip install napari-bovista
```

**On its own**, it runs napari without a window. With [uv](https://docs.astral.sh/uv/), this opens a sample. Add files, or a script that makes a viewer, to open those:

```sh
uvx --python 3.12 --from 'napari-bovista[web]' python -m napari_bovista.web
```

**From Python**, for any viewer:

```python
from napari_bovista.web import serve

server = serve(viewer)  # open server.url
```

You can also:

- [Share it](https://aganders3.github.io/bovista/napari-sharing.html) with other computers, or give out a link to only watch, each with a camera of their own
- [Run it on a server or a cluster](https://aganders3.github.io/bovista/napari-sharing.html#from-a-server-or-a-cluster) that draws, and sends video
- [Have a Python console](https://aganders3.github.io/bovista/napari.html#python-in-the-page) in the page
- [Draw napari's own window](https://aganders3.github.io/bovista/napari-backend.html) with bovista, instead of vispy

**Whoever has the link can see and change your data**, or with the console, run any code as you. It only opens on your own computer unless you share it. See [Security](https://aganders3.github.io/bovista/napari.html#security).

This is an early, experimental release. The browser needs WebGPU, as in recent versions of Chrome, Edge and Safari. The [guide](https://aganders3.github.io/bovista/napari.html) has the rest, and [how to develop it](https://aganders3.github.io/bovista/development.html#napari-bovista).
