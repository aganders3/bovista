# napari-bovista

Shows [napari](https://napari.org) in a browser. napari runs in Python as always, and a web page has its layers, tools and sliders, and draws with [bovista](https://github.com/aganders3/bovista), a WebGPU renderer.

![napari in a browser, with segmented nuclei in 3D](https://raw.githubusercontent.com/aganders3/bovista/main/docs/guide/src/images/napari-web.jpg)

## Use it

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

## Examples from napari's gallery

These are unchanged scripts, in the page. The captions link to them:

| | |
| :---: | :---: |
| ![All kinds of layers and overlays](https://raw.githubusercontent.com/aganders3/bovista/main/docs/guide/src/images/napari-everything.jpg) | ![Surfaces with textures and colors](https://raw.githubusercontent.com/aganders3/bovista/main/docs/guide/src/images/napari-surfaces.jpg) |
| [Every kind of layer](https://github.com/napari/napari/blob/v0.10.1/examples/everything.py) | [Surfaces with textures](https://github.com/napari/napari/blob/v0.10.1/examples/surface_texture_and_colors.py) |
| ![Tracks in 3D](https://raw.githubusercontent.com/aganders3/bovista/main/docs/guide/src/images/napari-tracks.jpg) | ![Segmented coins with their labels](https://raw.githubusercontent.com/aganders3/bovista/main/docs/guide/src/images/napari-segmentation.jpg) |
| [Tracks in 3D](https://github.com/napari/napari/blob/v0.10.1/examples/tracks_3d.py) | [Labels with annotations](https://github.com/napari/napari/blob/v0.10.1/examples/annotate_segmentation_with_text.py) |

The picture at the top is [labels3d.py](https://github.com/napari/napari/blob/v0.10.1/examples/labels3d.py). To run one, give its address. Some need more packages, which `--with` adds:

```sh
uvx --python 3.12 --from 'napari-bovista[web]' --with scikit-image --with pooch \
  python -m napari_bovista.web https://github.com/napari/napari/blob/v0.10.1/examples/labels3d.py
```

It runs on your computer, as you, so only use scripts you trust.

## More

You can also:

- [Share it](https://aganders3.github.io/bovista/napari-sharing.html) with other computers, or give out a link to only watch, each with a camera of their own
- [Run it on a server or a cluster](https://aganders3.github.io/bovista/napari-sharing.html#from-a-server-or-a-cluster) that draws, and sends video
- [Have a Python console](https://aganders3.github.io/bovista/napari.html#python-in-the-page) in the page
- [Draw napari's own window](https://aganders3.github.io/bovista/napari-backend.html) with bovista, instead of vispy

**Whoever has the link can see and change your data**, or with the console, run any code as you. It only opens on your own computer, unless you make a tunnel to it. See [Security](https://aganders3.github.io/bovista/napari.html#security).

This is an early, experimental release. The browser needs WebGPU, as in recent versions of Chrome, Edge and Safari. The [guide](https://aganders3.github.io/bovista/napari.html) has the rest, and [how to develop it](https://aganders3.github.io/bovista/development.html#napari-bovista).
