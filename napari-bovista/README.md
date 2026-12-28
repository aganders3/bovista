# napari-bovista

An experimental [bovista](..) (WebGPU) rendering backend for
[napari](https://napari.org). It replaces napari's vispy canvas; napari itself
isn't modified, and the rest of the viewer works as usual.

```sh
# in an environment with napari and a Qt binding
pip install maturin
maturin develop --release      # bovista, from the repository root
pip install -e napari-bovista
python -m napari_bovista [files...]
```

or from Python, before creating a viewer:

```python
import napari, napari_bovista

napari_bovista.install()
viewer = napari.Viewer()
```

Works with napari 0.10.0 and later, and with the `CanvasBackend` protocol proposed for
later versions. It's also a napari plugin, which doesn't change what draws the window: see below.

## Open napari's window in a browser too

Installed next to napari, this adds *Open in browser* to the Plugins menu. It opens a panel whose
button shows the same viewer in a web page: layers, sliders, camera, tools and all. The window
keeps working, and what you do in one shows in the other. The page goes on until you press Stop
or close the window, even if you close the panel.

A viewer has one canvas size, and the window decides it. So the page shows the canvas in the
window's proportions, as large as fits. Give the window more room, for example by hiding this
panel, and the page's canvas follows.

## In a web page

An experiment: napari runs in Python, without a window. A browser shows its controls, and
bovista draws the canvas there with WebGPU.

`[web]` below adds PyQt6, for an environment without a Qt binding. With
[uv](https://docs.astral.sh/uv/) and a browser that has WebGPU, this runs the wheels of a
[release](https://github.com/aganders3/bovista/releases); replace `TAG` with its name. Without
files it opens a sample:

```sh
uvx --python 3.12 --find-links https://github.com/aganders3/bovista/releases/expanded_assets/TAG \
  --from 'napari-bovista[web]' python -m napari_bovista.web [files...]
```

It also runs a script that makes a `napari.Viewer`, like
[everything.py](https://github.com/napari/napari/blob/main/examples/everything.py) from napari's
gallery: give the file or its URL as the only one. There's no window, so scripts that add
widgets to it fail. With `--console`, the page has a box to run a script from a URL too.

Pushing a tag that starts with `v` makes a release (`.github/workflows/packages.yml`). To build it
yourself:

```sh
./build_wasm.sh napari-bovista/src/napari_bovista/web/static/pkg   # from the repository root
(cd napari-bovista/web-ui && npm ci && npm run build)              # needs Node 20.19+ or 22.12+
pip install -e "napari-bovista[web]"
python -m napari_bovista.web [--console] [files...]
```

or, in a program that runs Qt's event loop (`QT_QPA_PLATFORM=offscreen` will do):

```python
from napari.components import ViewerModel
from napari_bovista.web import serve

viewer = ViewerModel()
server = serve(viewer)  # open server.url
```

A `napari.Viewer` will do too, and then keeps its window.

Node and Rust are only for building. `uv build --wheel napari-bovista` after the two build
steps makes a wheel with the page in it, to install elsewhere.

The layer and overlay adapters are the same as in a window. In place of bovista's
Python objects they get stand-ins (`web/remote.py`), which send what's called on
them to the page once per frame. The page sends back mouse and key events, and
the chunks it's missing. So a chunk crosses the network once, and turning the
view only sends a new camera.

The page has the layer list, every layer type's tools and settings, sliders with playback,
grid mode, overlays and napari's shortcuts. On a phone the settings go below the picture, and
the button at the top left hides them. Opening and saving files, processing layers and
anything from plugins is left to Python. Browsers keep a few shortcuts, such as Cmd+T, for
themselves.

Whoever can use the page can see and change your data. So its address has a random token
(like Jupyter's), and nothing works without it. The server only listens to this computer
unless told otherwise, and shows one page at a time.

### From another computer

Browsers only draw on pages from `https` or `localhost`, so `http` and this computer's address
won't do. There are three ways. The first two are in the panel of napari's window too, where
*Copy link* then copies the link for others.

- `--share network` (or `server.share('network')`) opens an `https` address for the local network.
  Its certificate is made here, so each browser warns about it the first time.
- `--share tailscale` runs [`tailscale serve`](https://tailscale.com/kb/1312/serve), which opens it
  to your tailnet with a certificate that browsers trust. Tailscale has to be installed and
  connected, and HTTPS certificates turned on for the tailnet. The first page a computer ever
  shares this way can take a minute, or need a reload, as its certificate is made then.
- An SSH tunnel needs neither. Started over SSH or in a cluster's job (Slurm, LSF or PBS), the
  command prints what to run on your own computer.

Sharing is handing over the controls: whoever has the link can change the viewer, or run
anything on this computer if there's a console. A new page takes over from the last.
The links are new each time, and stop working when you stop sharing.

### For others to only watch

There's a second link for that: `server.view_url`, or *Copy view-only link* in the panel. When
sharing, `--share` prints it too. Up to 20 pages can use it at once. Each follows your view until
it's moved there, and then has a camera of its own; *Follow the presenter* brings yours back.
Sliders, 2D or 3D, layers and colors are always yours, as napari loads one slice for everyone.
The server refuses anything else those pages ask for, whatever they send.

Pages that draw get the image data, which someone could keep. With `--render server`, those
that only watch just get video. Each page loads its own chunks of multiscale layers, so with
data that's far away, more of them means more to download here.

### On the internet

napari doesn't do this itself, but a tunnel of your own can, such as one of these (with the port
that was printed):

```sh
tailscale funnel 8765
ngrok http 8765
cloudflared tunnel --url http://localhost:8765
```

Then give out the view-only link, with `http://127.0.0.1:8765` replaced by the tunnel's address:
`https://<address>/view/?token=...`. The tunnel has to pass on the public host name (the `Host`
header), or the page loads but can't connect.

The page with the controls is then on the internet too, with only its token to protect it. So keep
that link to yourself, and don't use `--console`. Check that you're allowed to share the data, and
to open a tunnel from the computer it's on.

### Python in the page

With `--console` (or `serve(viewer, console=True)`), the page also has a Python console, with
`viewer` in it. It's IPython, so completion, `?`, `%` commands and plots work. It's off by
default, because whoever has the address can then run anything on this computer, as you.
Code runs in the viewer's thread, so nothing else happens until it's done, but it can be
stopped, from the page or with Ctrl+C in the terminal. `viewer` is a `ViewerModel`: it has no
`window` or `screenshot`. A program that already runs in IPython or Jupyter can't have the
console in the page too.

The page then also has a box for the URL of a script, whose viewer replaces the one shown. A
link to a file on GitHub will do. It runs like code in the console, so only use scripts you trust.

Each camera move makes a trip to Python and back, which would be felt over a slow
connection. Qt is still needed, to draw text and handle events.

The page is in `web-ui/`: React, Tailwind and Radix, with components in the style of
shadcn/ui. It knows little about napari. `web/controls.py` describes a layer's settings as
plain data, which the page draws, so a new setting only has to be added there. The buttons
run the methods of `web/commands.py`.

### With frames drawn by the server

If the data is on a computer with a GPU, such as a cluster node, bovista can draw there
and send the page video. The browser then needs WebCodecs instead of WebGPU, and
`build_wasm.sh` isn't needed (the page itself is):

```sh
python -m napari_bovista.web --render server --no-browser [files...]     # there
ssh -N -L 8765:localhost:8765 -J <login node> <compute node>             # here
```

and open the address it printed, with `localhost`. Browsers only decode video on pages from `localhost`
or `https`, so use the tunnel rather than the node's address.

| | `--render browser` (default) | `--render server` |
| --- | --- | --- |
| Draws with | the browser's GPU | the server's GPU |
| Sends | the chunks in view, once | video, whenever the picture changes |
| Suits | small data | large data, slow connections, weak laptops |

That's what a page starts with. Its View menu switches between the two without a restart:
the page reloads, and the viewer stays as it is. Each browser tab remembers its choice. The
menu only has this if both are possible, so if PyAV is installed and `build_wasm.sh` has run.

The video is H.264 (x264, through PyAV; it takes a few milliseconds of CPU time per
frame). It blurs text and thin lines a little, so when the view stops changing, the
last frame is sent again without loss. If the page falls behind, frames are skipped
rather than queued.

## How it works

napari layers are the chunk servers. For every frame, bovista lists the chunks
it's missing for the current view, and the layer's adapter supplies them:

- **Single-scale layers**: napari loads the slice as always (also
  asynchronously), and the adapter cuts it into chunks.
- **Multiscale layers**: chunks are read one at a time through napari's own
  slicing code, in worker threads. Each part of the view gets the level it
  needs, in 2D and 3D, with coarser data showing until finer data arrives.
  Recently viewed slices stay on the GPU. If what's stored are larger pieces than
  bovista's chunks, each is read once for all the chunks in it.

| Module | |
| --- | --- |
| `chunks.py` | Chunk sources: describe a layer's pyramid and read one chunk |
| `layers/` | Adapters from layer models to bovista visuals |
| `overlays/` | Adapters from overlay models to bovista visuals |
| `visuals.py`, `text.py` | Lines, markers, triangles and text for both kinds of adapters |
| `canvas.py` | What napari's Qt code expects from a canvas |
| `widget.py` | The Qt widget and the `bovista.Viewer` in it |
| `camera.py`, `events.py` | Camera and input, shared with napari-pygfx |
| `web/` | The same canvas in a web page |

Text and overlays that stay in place on the canvas are painted by Qt and shown
as textures.

To support another layer type, subclass `BovistaBaseLayer`, return the
bovista visuals to draw from `draw()`, and register it in `layers/__init__.py`.

## Status

| | |
| --- | --- |
| Image (2D, 3D, plane depiction) | yes |
| Labels (2D, 3D, painting, contours) | yes |
| Transforms, units, blending, gamma, colormaps | yes |
| RGB(A) images and volumes | yes; other than `uint8`, at half-float precision |
| Points, Shapes, Surface, Vectors, Tracks | yes |
| Text on points and shapes, track IDs | yes |
| Overlays (scale bar, axes, color bar, bounding box, drawing tools, ...) | yes |
| Grid mode | yes |
| Clipping planes | yes, up to 8 per layer |
| Interpolation | nearest and linear; napari's other filters are drawn as linear |

Layers that can't be drawn show a warning and are skipped.

Volumes are interpolated by default, as in vispy. That costs little, except on GPUs
that can't filter 32-bit float textures: with anything but 8 or 16-bit integers,
`layer.interpolation3d = 'nearest'` is then a lot faster. Parts of a volume that are
outside the contrast limits are skipped where possible, so set those tightly.

A `mip` is opaque, however dark: things inside the volume are hidden wherever the
brightest voxel is in front of them, even if that's just noise. To see them through it,
make its opacity follow its brightness:

```python
layer.colormap = napari_bovista.see_through('green')
layer.blending = 'translucent'
```

The volume itself looks the same over a black background. Over anything else, dark parts
are see-through.

Known differences from vispy: `translucent` and `additive` volume rendering are the
same (brighter is denser, or for RGBA, alpha is the opacity of a voxel). Those and
`average` show what's inside them at its depth, if their blending is `translucent`: the
part of the volume in front covers it. Images start out as `translucent_no_depth`, which
draws layers strictly in order. The same goes for `mip` and `attenuated_mip` if the
colormap has alpha, as from `napari_bovista.see_through` (below). Only the depth of the nearest object counts, so what's
seen through a see-through one isn't covered by the volume between the two. Attenuated
MIP is approximate, the handles of selected shapes are square, the coordinate grid
only has lines at the labels, and `viewer.screenshot(canvas_only=False)` leaves the
canvas blank on macOS and Windows unless `NAPARI_BOVISTA_PRESENT=bitmap` is set.

`NAPARI_BOVISTA_PRESENT` chooses how frames reach the window: `screen` (default
on macOS and Windows) or `bitmap`, which copies them through the CPU (default
on Linux, where drawing to the screen isn't implemented).

## Tests

```sh
pip install -e "napari-bovista[testing]"
cd napari-bovista && pytest
```

They run without a display but need a GPU.
