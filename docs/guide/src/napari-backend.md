# As napari's Renderer

`napari-bovista` can also draw napari's own window, in place of vispy. The rest of the viewer works as usual. This is separate from [the web page](./napari.md): installing the plugin doesn't change what draws the window.

```bash
python -m napari_bovista [files...]
```

or from Python, before creating a viewer:

```python
import napari, napari_bovista

napari_bovista.install()
viewer = napari.Viewer()
```

It works with napari 0.10.0 and later. napari has no setting for this yet, so `install()` replaces its canvas while it runs, without changing any files. `uninstall()` puts vispy back, for viewers made after it. Once napari has one, this will use it.

## What it supports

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
| Clipping planes | yes, up to 32 per layer; chunks behind them aren't loaded |
| Interpolation | nearest and linear; napari's other filters are drawn as linear |

Layers that can't be drawn show a warning and are skipped.

### Volumes

They're interpolated by default, as in vispy. That costs little, except on GPUs that can't filter 32-bit float textures. There, `layer.interpolation3d = 'nearest'` is a lot faster for anything but 8 or 16-bit integers. Parts of a volume outside the contrast limits are skipped where possible, so set those tightly.

A `mip` is opaque, however dark. It hides things inside the volume wherever the brightest voxel is in front of them, even if that's just noise. To see them through it, make its opacity follow its brightness:

```python
layer.colormap = napari_bovista.see_through('green')
layer.blending = 'translucent'
```

It looks the same over a black background. Over anything else, dark parts are see-through.

### Translucent layers in 3D

In 3D, a layer with `translucent` blending hides those behind it that are above it in the layer list, however see-through it is. That's also so in vispy. To see all of them, whatever their order:

```python
napari_bovista.set_transparency(viewer, 'peeled', layers=8)
```

| Mode | |
| --- | --- |
| `'in_order'` | As in vispy. The default |
| `'weighted'` | An average of their colors, in which what's near counts for more. Fast, but it's hard to tell what's in front |
| `'peeled'` | Blends the nearest `layers` surfaces at each pixel, 4 by default and at most 32, from back to front. What's behind those is left out. It's exact, but draws all layers but volumes that many times |

A labels layer or isosurface only shows the first surface that's in view, however see-through it is. When peeling, you can have those behind it too, such as labels behind other labels. Each counts as one of the `layers`:

```python
napari_bovista.set_transparency(viewer, 'peeled', layers=8, inner_surfaces=True)
```

These also sort the points, triangles and so on within a layer. They're also in the *View* menu, under *Blend Translucent Layers (Bovista)* in napari's window and *Blend translucent layers* in the web page. Layers with other blending, such as `translucent_no_depth`, which images start out with, stay in their place in the layer list. They also keep the ones below from being sorted with the ones above, so put those images first. [Visual System](./04-visuals.md#see-through-surfaces) has the details.

### Differences from vispy

- `translucent` and `additive` volume rendering are the same: brighter is denser, or for RGBA, alpha is the opacity of a voxel.
- Those two and `average` show what's inside the volume at its depth, if the layer's blending is `translucent`. So does a `mip` or `attenuated_mip` with a see-through colormap. Images start out as `translucent_no_depth`, which draws layers strictly in order.
- Only the depth of the nearest object counts. What's seen through a see-through one isn't covered by the volume between the two, unless they're [peeled](#translucent-layers-in-3d).
- Attenuated MIP is approximate.
- Plane depiction shows a single slice, whatever the plane's thickness.
- Labels have one rendering in 3D.
- Each image or labels layer uses up to 1 GiB of GPU memory. What needs more is drawn at a coarser level.
- The handles of selected shapes are square, and the coordinate grid only has lines at the labels.
- `viewer.screenshot(canvas_only=False)` leaves the canvas blank on macOS and Windows, unless `NAPARI_BOVISTA_PRESENT=bitmap` is set.

`NAPARI_BOVISTA_PRESENT` chooses how frames reach the window. `screen` is the default on macOS and Windows. `bitmap` copies them through the CPU, and is the default on Linux, where drawing to the screen isn't implemented.

## How it works

napari layers are the chunk servers. For every frame, bovista lists the chunks
it's missing for the current view, and the layer's adapter supplies them:

- **Single-scale layers**: napari loads the slice as always (also
  asynchronously), and the adapter cuts it into chunks.
- **Multiscale layers**: chunks are read through napari's own slicing code, in
  up to 8 worker threads. Each part of the view gets the level it
  needs, in 2D and 3D, with coarser data showing until finer data arrives.
  Recently viewed slices stay on the GPU. If what's stored are larger pieces than
  bovista's chunks, each is read once for all the chunks in it. A chunk that
  fails to load gives a warning, and is tried again once you come back to its slice.

| Module | |
| --- | --- |
| `chunks.py` | Chunk sources: describe a layer's pyramid and read one chunk |
| `layers/` | Adapters from layer models to bovista visuals |
| `overlays/` | Adapters from overlay models to bovista visuals |
| `visuals.py`, `text.py` | Lines, markers, triangles and text for both kinds of adapters |
| `colormaps.py` | `see_through()` |
| `transparency.py` | `set_transparency()` |
| `menu.py` | The choice of that in napari's View menu |
| `canvas.py`, `viewbox.py` | What napari's Qt code expects from a canvas, and the parts of it in grid mode |
| `widget.py` | The Qt widget and the `bovista.Viewer` in it |
| `camera.py`, `events.py` | Camera and input, much the same as in napari-pygfx |
| `_install.py` | Puts all this in the place of napari's canvas |
| `web/` | The same canvas in a web page |

Text and overlays that stay in place on the canvas are painted by Qt and shown
as textures.

To support another layer type, subclass `BovistaBaseLayer`, return the bovista visuals to draw from `draw()`, and register it in `layers/__init__.py`.

### In the web page

The layer and overlay adapters are the same. In place of bovista's Python objects they get stand-ins (`web/remote.py`), which send what's called on them to the page once per frame. The page sends back mouse and key events, and the chunks it's missing. So a chunk crosses the network once, and turning the view only sends a new camera. Each camera move does make a trip to Python and back, which is felt over a slow connection.

The page itself is in `web-ui/`: React, Tailwind and Radix, with components in the style of shadcn/ui. It knows little about napari. `web/controls.py` describes a layer's settings as plain data, which the page draws, so a new setting only has to be added there. The buttons run the methods of `web/commands.py`.

Frames drawn by the server are H.264, made by x264 through PyAV, which takes a few milliseconds of CPU time each.
