# Python API

The `bovista` package on PyPI is a thin wrapper around the Rust renderer. [Getting Started](./getting-started.md#python) has a first example.

```python
import bovista as bv
```

Arrays are NumPy arrays, of the types that this page says: they aren't converted. Any memory layout will do. Sizes and tile indices are in `(z, y, x)` order, like the arrays. Positions, planes and matrices are in `(x, y, z)` order.

## `Viewer`

The top-level object owns the GPU device, renderer, camera, and scene.

```python
viewer = bv.Viewer(width=800, height=600)
```

Initialization:

- `viewer.initialize_with_window(handle, width, height)` — attach to a native window handle (NSView or HWND) for embedding in Qt or another toolkit, then drive rendering yourself via `render_frame()` (see the render loop below). The host toolkit owns the window and event loop. This [doesn't work on Linux yet](https://github.com/aganders3/bovista/issues/53): draw offscreen there.
- `viewer.initialize_offscreen(width, height)` — no window; draw with `render_to_array()`.

Camera:

```python
viewer.set_camera_position(x, y, z)
viewer.set_camera_target(x, y, z)
viewer.set_camera_up(x, y, z)
viewer.orbit_camera(delta_x, delta_y)       # radians; delta_x turns about the world's Y axis
viewer.pan_camera(delta_x, delta_y)         # world units
viewer.zoom_camera(delta)                   # 0.1% per unit; positive zooms out
viewer.set_camera_clip_planes(near, far)
viewer.set_camera_projection_mode(bv.ProjectionMode.Perspective)
viewer.set_camera_projection_mode(bv.ProjectionMode.Orthographic)
viewer.set_camera_ortho_height(height)
height = viewer.get_camera_ortho_height()
distance = viewer.get_camera_distance()     # to the target
mode = viewer.get_camera_projection_mode()

# face a slice plane head-on, from this far along its normal
viewer.align_camera_to_slice(cx, cy, cz, nx, ny, nz, distance)

# or everything at once, for applications with their own camera model
viewer.set_camera(
    position, target, up, near, far,
    ortho_height=height,   # or fov_y=degrees
    mirrored=False,        # True flips horizontally (left-handed axes)
    aspect_ratio=w / h,    # optional: that of the viewports, if visuals are added in those
)
```

A new camera is at `(0, 0, 5)` and looks at the origin, with +Y up. It has a field of view of 45°, an ortho height of 2, and clip planes at 0.1 and 100. **What's beyond the far one isn't drawn**, so set them to suit your data. For something `extent` large, the examples use:

```python
viewer.set_camera_clip_planes(extent * 0.001, extent * 100)
viewer.set_camera_target(*center)
viewer.set_camera_position(center[0], center[1], center[2] + extent * 1.5)
viewer.set_camera_ortho_height(extent * 1.1)
```

Scene management:

```python
viewer.add(visual)                # add any visual
viewer.add(visual, viewport=(x, y, w, h))  # draw it in part of the canvas, in pixels from the top left
viewer.remove(visual)             # from all of its viewports; whether it was there
viewer.clear_visuals()            # remove all
count = viewer.visual_count()
```

Render loop (embedded mode):

```python
viewer.render_frame()   # render one frame to the attached window surface
viewer.resize(w, h)     # call when the window is resized
viewer.set_background_color(r, g, b)
viewer.set_transparency(bv.Transparency.Peeled(layers=4, inner_surfaces=False))  # sort see-through surfaces; or .Weighted(), or .InOrder()
```

Offscreen:

```python
rgba = viewer.render_to_array()  # draw offscreen -> numpy (height, width, 4) uint8
viewer.prepare()                 # update wanted_keys() without drawing
```

For what the kinds of `Transparency` do, see [Visual System](./04-visuals.md#see-through-surfaces).

To hide a visual, remove it and add it again later. It keeps its tiles, so nothing is loaded twice. Visuals are drawn in the order they were added: to put one back in its place, clear them all and add them again.

There is one camera, and its image fills every viewport. So a grid of views needs viewports of the same size, and `aspect_ratio` set to match. Viewports have to fit in the canvas, or nothing is drawn in them.

What visuals have in common is in base classes, for `isinstance`: `Visual`, then `StyledVisual` for all but `Points`, `Lines` and `Custom`, and of those `TiledVisual` (`Image`, `Labels`, `Volume` and `LabelVolume`; the first two are a `SliceVisual` too) and `GeometryVisual` (`Markers`, `Segments`, `Mesh` and `Sprites`).

## `LevelMetadata`

Describes one resolution level in a multi-resolution pyramid.

```python
level = bv.LevelMetadata(
    volume_size=(depth, height, width),   # voxels at this LOD
    chunk_size=(cd, ch, cw),              # tile size at this LOD; tiles at the end may be smaller
    voxel_size=(vz, vy, vx),             # physical size per voxel (e.g. µm)
    scale_factor=1.0,                     # relative to level 0 (finest)
    translation=(tz, ty, tx),            # optional origin offset
)
```

Levels can have different chunk sizes. The atlas has slots of the largest, so they had better be similar. Making a visual raises a `ValueError` if a size is 0, or if chunks are too large or too many for the GPU: see [Limits](./virtual-textures.md#limits).

All sizes use `(depth/z, height/y, width/x)` ordering to match OME-Zarr / NumPy convention.

`scale_factor` is a scalar the LOD selector uses to estimate how many screen pixels a voxel covers at this level. For isotropic 2× downsampling use `2.0`, `4.0`, etc. For anisotropic downsampling (e.g. 2× in XY but not Z), use `max(vz_i/vz_0, vy_i/vy_0, vx_i/vx_0)` — the largest factor across any axis. This biases toward finer LODs, which is correct for a freely-rotating viewer. A future improvement would make LOD selection view-direction-aware.

## `Image`

Renders arbitrary-orientation slice planes through a multi-resolution volume.

```python
image = bv.Image(
    viewer,           # must be initialized first
    levels,           # list[LevelMetadata], finest first
    max_tiles=500,    # VRAM budget in tiles
    atlas_count=1,    # optional; textures to spread them over, up to 4
    atlas_format="r16float",  # what the GPU keeps; see Atlas formats below
)
viewer.add(image)
```

It starts with the slice in the middle of Z. Positions are in the units of `voxel_size`, with the `translation` but before the transform.

Slice control:

```python
image.set_slice_z(z)                              # axis-aligned Z slice
image.set_slice_y(y)
image.set_slice_x(x)
image.set_slice_plane(px, py, pz, nx, ny, nz)     # arbitrary plane

# or from two angles in radians (about X, then Y) and an offset about a center; returns the plane's normal
nx, ny, nz = image.set_slice_from_angles(cx, cy, cz, angle_x, angle_y, offset)
```

Appearance:

```python
image.set_contrast(min_val, max_val)              # 0–1, or the data's units; see Atlas formats
image.set_colormap(rgba_array)                    # numpy (256, 4) uint8, no other size; None = grayscale
image.set_lod_bias(bias)                          # positive = finer LOD
image.set_opacity(opacity)
image.set_blend_mode(bv.BlendMode.Additive)       # see Visual System for all of them
image.set_transform(matrix)                       # 4x4 row-major, data (x, y, z) -> world
image.set_display_colors(True)                    # colormap holds display (sRGB) values, not linear light
image.set_interpolation(True)                     # blend neighboring voxels (labels never do)
image.set_clip_region(region)                     # only show what's in a bv.ClipRegion; None for everything
```

A `bv.ClipRegion` is a convex shape, which can be open to infinity. Tiles outside of it aren't loaded, and any number of visuals can share one:

```python
region = bv.ClipRegion.planes([[position, normal]])               # the normal's side of each plane, up to 32
region = bv.ClipRegion.slab(position, normal, thickness=5)        # a thick slice
region = bv.ClipRegion.box((0, 0, 0), (100, 50, 20))              # two opposite corners
region = bv.ClipRegion.sphere(center, radius=20)
region = region & bv.ClipRegion.planes([[center, normal]])        # what's in both: half a sphere
region.contains((16, 16, 16))                                     # whether a point is inside
```

It's in world space, so it stays where it is if the visual has a transform. To have it move along with the visual, say that it's in the space of its data, before the transform. A visual has one region, so to combine both kinds, take the one in the data to world space first:

```python
image.set_clip_region(region, space='data')
image.set_clip_region(region.transformed(matrix) & bv.ClipRegion.sphere(center, radius=20))
```

`bv.ClipRegion.mesh(vertices, faces)` makes one of any other convex mesh, from a float32 array of shape (n, 3) and a uint32 one of (m, 3). It has to be closed, with triangles that share their vertices, or it's a `ValueError`. For the convex hull of some points, SciPy has the faces: `ConvexHull(points).simplices.astype('u4')`.

Diagnostics:

```python
image.set_debug_mode(True)                        # LOD tint visualization
loaded, visible = image.get_stats()               # tile counts
```

Then give it the tiles it wants: see [Tile loading](#tile-loading).

## `Labels`

A slice of a label image. It's an `Image` in every other way, but each ID has its own color, and 0 is transparent.

```python
labels = bv.Labels(viewer, levels, max_tiles=500)
labels.set_chunk_data_u16(lod, t, z, y, x, array)  # or _u8, or _u32
labels.set_label_seed(0.5)                         # shuffle the colors
labels.set_label_table(rgba_bytes)                 # or choose them: `bytes`, 4 per ID, from 0; alpha 0 hides one
```

IDs are always exact. The default atlas format, `"r16uint"`, holds those up to 65,535. For higher ones, use `atlas_format="r32uint"`, at twice the memory, and for those up to 255, `"r8uint"`, at half of it. Pushing an ID that doesn't fit raises a `ValueError`. Labels don't take the formats of images, nor the other way around.

## `Volume`

Volumes are ray marched, with the same constructor and tile streaming as `Image`.

```python
volume = bv.Volume(viewer, levels, max_tiles=2000)
volume.set_contrast(min_val, max_val)
volume.set_colormap(rgba_array)
volume.set_relative_step_size(step)      # 1.0 = Nyquist; larger = faster, coarser; at least 0.05
volume.set_lod_bias(bias)
viewer.add(volume)
```

What it looks like is a `bv.VolumeRendering`. That's one of these, each with only the settings it uses:

| Rendering | What it shows | Settings (all optional) |
|-----------|---------------|-------------------------|
| `bv.Translucent` | Front-to-back alpha compositing | `density_scale` (0.01), `early_exit_alpha` (opacity at which rays stop, 0.9), `debug` |
| `bv.Mip` | Maximum intensity projection (the default) | `attenuation` (`> 0`: napari-style attenuated MIP), `colormap_alpha` |
| `bv.Minip` | Minimum intensity projection | `colormap_alpha` |
| `bv.Average` | Mean intensity along the ray | `colormap_alpha` |
| `bv.Iso` | First-hit isosurface with Phong shading | `threshold` (0–1 within the contrast limits, 0.5), `color`: `bv.SurfaceColor.Solid(red, green, blue)` (default white), `.Colormap()` (by value) or `.ColormapAlpha()` (the same, with the colormap's alpha) |

```python
volume.set_rendering(bv.Translucent(density_scale=0.05))
volume.set_rendering(bv.Mip(attenuation=0.5))
volume.set_rendering(bv.Iso(threshold=0.3, color=bv.SurfaceColor.Solid(1.0, 0.5, 0.0)))
```

Tiles stay loaded when it changes. A rendering is set as a whole: to change one setting, pass all of them again.

`density_scale` is the opacity per world unit, so what suits depends on the size of voxels. The examples use `0.5 / voxel_size`.

Projections are opaque, unless `colormap_alpha` makes the colormap's alpha count. A MIP is then drawn around what's inside the volume. Rays that find nothing above the lower contrast limit (`Mip`), or nothing below the upper one (`Minip`), show what's behind the volume.

A solid color is taken like those of a colormap: as linear light, unless `set_display_colors` is on.

`debug` shows how a translucent volume is drawn: `bv.VolumeDebug.LodTint`, `.Atlas` (the raw atlas) or `.Steps` (a heatmap of steps per ray).

For the surfaces of labels, there's `bv.LabelVolume`. It has no renderings, but the methods for IDs and colors that `Labels` has.

Opacity, blending, transforms, clip regions, interpolation, statistics and tile loading are the same as for `Image`.

## `Points`, `Lines`

A point cloud, and wireframes. Both are one pixel wide and opaque, and can't be changed once they're made. For more than that, there are `Markers` and `Segments`.

```python
points = bv.Points.from_numpy(viewer, positions, colors)
# positions: numpy (N, 1, 3) float32
# colors:    numpy (N, 1, 3) float32  (RGB 0-1)
viewer.add(points)
viewer.add(bv.Points.test_cube(viewer, size=10))       # quick test shape

viewer.add(bv.Lines.from_numpy(viewer, positions, colors))  # a line between each pair of points
viewer.add(bv.Lines.axis_helper(viewer, length=1.0))   # RGB axis gizmo
viewer.add(bv.Lines.test_cube(viewer))
```

## `Markers`, `Segments`, `Mesh`, `Sprites`

Geometry with per-element colors, for annotations and plots. The data can be replaced at any time with `set_data`. Colors are `(n, 4)` `float32` display values (0-1) with straight alpha; positions are `(n, 3)` `float32` in xyz order.

```python
markers = bv.Markers(viewer)
markers.set_data(
    centers,         # (n, 3)
    sizes,           # (n,) diameters in world units
    face_colors, edge_colors,
    edge_widths,     # (n,) in world units
    symbols,         # (n,) uint32, indices into bv.Markers.symbols()
)
markers.set_size_limits(2, 1000)  # smallest and largest diameter in pixels
markers.set_antialias(1)          # pixels
markers.set_spherical(True)       # light them, and let them intersect, as spheres

segments = bv.Segments(viewer)
segments.set_data(starts, ends, start_colors, end_colors)
segments.set_width(3)             # pixels

mesh = bv.Mesh(viewer)
mesh.set_data(vertices, faces, colors, normals=None, uvs=None)  # faces: (m, 3) uint32
mesh.set_light((0, 0, 1))         # direction towards the light; None = unlit
mesh.set_texture(rgba)            # (h, w, 4) uint8, multiplied with the colors

sprites = bv.Sprites(viewer)      # pieces of a texture with a fixed size, e.g. labels
sprites.set_texture(rgba)         # (h, w, 4) uint8, premultiplied alpha
sprites.set_data(
    anchors,         # (n, 3)
    rects,           # (n, 4) left, top, width, height in pixels from the anchor
    uvs,             # (n, 4) the same in texture coordinates
    colors,
    rotations,       # (n,) radians, clockwise
)
```

The symbols are `disc`, `arrow`, `ring`, `clobber`, `square`, `diamond`, `vbar`, `hbar`, `cross`, `tailed_arrow`, `x`, `triangle_up`, `triangle_down` and `star`.

Transforms move markers, but don't change their size. Clip regions cut segments and meshes, but show or hide markers and sprites as a whole, by their position.

Consecutive segments that share a point are joined without overlapping, so translucent paths have an even opacity. All of these have `set_transform`, `set_opacity`, `set_blend_mode`, `set_clip_region`, and `set_screen_space(True)`, which takes positions as pixels from the top left corner of the viewport instead of world coordinates. Clip regions have no effect in screen space.

## `Custom`

`Custom` runs a user-defined WGSL shader. It must expose `vs_main` / `fs_main` entry points and declare the camera uniforms at `@group(0) @binding(0)`.

```python
shader = """
struct Uniforms { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    return uniforms.view_proj * vec4<f32>(pos, 1.0);
}
@fragment
fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.5, 0.0, 1.0); }
"""

layout = bv.VertexBufferLayout(
    12,                          # stride: bytes from one vertex to the next
    [(0, "Float32x3", 0)]       # (location, format, offset in bytes) of each input
)

custom = bv.Custom.new(viewer, shader, vertices.tobytes(), layout, "triangle_list")
viewer.add(custom)
```

Formats are `Float32`, `Float32x2`, `Float32x3` and `Float32x4`, and the same with `Uint32`. The last argument is `point_list`, `line_list`, `line_strip`, `triangle_list` or `triangle_strip`. A shader that doesn't compile, or doesn't match the layout, is a `ValueError`. Custom visuals write depth, and have no transform, opacity or blend mode.

## Tile loading

Bovista uses a **pull** model: each frame it publishes the tiles it wants, sorted by priority, and the application polls that set and pushes data back. There is no loader callback and no hot-path FFI; cancellation is implicit, since keys that leave the wanted set are never re-fetched.

- `image.wanted_keys()` (the same on every tiled visual) returns a list of `(lod, t, z, y, x, priority)` tuples the most urgent first: those of coarse levels, to have something to show soon. `t` is the timepoint. `priority` is how many timepoints ahead it is.
- `image.set_chunk_data_u16(lod, t, z, y, x, array)` pushes a tile back. There's one for each kind of data; see below. Pushing one that's loaded replaces it, such as after an edit. One that's larger than its level's `chunk_size` is dropped.
- `image.set_desired_timepoint(t)` chooses the timepoint to show, from 0. Tiles of others stay cached. Until all of its own are there, coarser ones stand in.
- `image.set_prefetch(lookahead, t_count)` also asks for the next `lookahead` timepoints, of `t_count` in all, for smooth playback. They come after those of the timepoint that's shown, and only as far as the atlas has room.
- Pushing a tile gets it ready for the GPU, so do that in the threads that load them. Other Python threads go on in the meantime.
- At most 32 MB are uploaded per frame (`image.set_max_bytes_per_frame(n)`, or `None` for no limit). Small tiles count as 512 KB. If `image.pending_count()` is nonzero after a frame, draw another.

### Atlas formats

`atlas_format`, for the constructors, is how the GPU keeps tiles. It decides which data you can push, and the units of `set_contrast`:

| `atlas_format` | Push with | Contrast limits |
|--|--|--|
| `"r16float"` (default) | `set_chunk_data_u16`, `set_chunk_data_u8` | 0–1 for the whole range of the type |
| | `set_chunk_data_f32`, rounded to half floats | the data's units |
| `"r8unorm"` | `set_chunk_data_u8`; exact, at half the memory. Others are rounded | the data's units |
| `"r16unorm"` | `set_chunk_data_u16`; exact. `set_chunk_data_f32` is rounded | the data's units |
| `"r32float"` | `set_chunk_data_f32`, `set_chunk_data_u16`; exact, at twice the memory | the data's units |
| `"rgba8unorm"` | `set_chunk_data_rgba8`: `uint8`, `(z, y, x, 3 or 4)` | 0–1, for each channel |
| `"rgba16float"` | `set_chunk_data_rgba_f32`: `float32`, `(z, y, x, 3 or 4)` | the data's units, for each channel |
| `"r8uint"`, `"r16uint"` (default), `"r32uint"`: only for labels | `set_chunk_data_u8`, `set_chunk_data_u16`, `set_chunk_data_u32`, if the IDs fit | none |

Colors have straight alpha, and the colormap applies to each channel. On GPUs without 16-bit normalized textures, `"r16unorm"` becomes `"r32float"`.

### Tiles in memory

When tiles are already in memory, a frame can be completed before it's drawn: call `viewer.prepare()`, push what `wanted_keys()` returns, and repeat until it's empty. [`napari-bovista`](https://github.com/aganders3/bovista/tree/main/napari-bovista) works this way.

```python
import numpy as np

def poll_tiles():
    for lod, t, z, y, x, priority in image.wanted_keys():
        level = zarr_levels[lod]
        cd, ch, cw = level.chunks
        data = level[z*cd:(z+1)*cd, y*ch:(y+1)*ch, x*cw:(x+1)*cw]
        image.set_chunk_data_u16(lod, t, z, y, x, np.asarray(data, dtype=np.uint16))
```

### Loading in the background

Reading takes a while, so do it in other threads. One looks at `wanted_keys()` now and then, and has a pool load what's new in it. It remembers what's on its way, so nothing is loaded twice, and waits before it tries a tile that failed again.

```python
import threading
import time
from concurrent.futures import ThreadPoolExecutor
import numpy as np

class TileLoader:
    """Loads the tiles that `visual` wants with `read_tile(lod, t, z, y, x)`, until `stop()`."""

    def __init__(self, visual, read_tile, workers=8):
        self.visual, self.read_tile, self.workers = visual, read_tile, workers
        self.loading = set()
        self.retry_at = {}
        self.stopped = threading.Event()
        threading.Thread(target=self.poll, daemon=True).start()

    def stop(self):
        self.stopped.set()

    def poll(self):
        with ThreadPoolExecutor(self.workers) as pool:
            while not self.stopped.wait(0.02):
                for *key, _priority in self.visual.wanted_keys():
                    key = tuple(key)
                    if len(self.loading) >= self.workers:
                        break
                    if key not in self.loading and time.monotonic() >= self.retry_at.get(key, 0):
                        self.loading.add(key)
                        pool.submit(self.load, key)

    def load(self, key):
        try:
            data = np.asarray(self.read_tile(*key), dtype=np.uint16)
            self.visual.set_chunk_data_u16(*key, data)
        except Exception as error:
            print(f"Tile {key} failed: {error}")
            self.retry_at[key] = time.monotonic() + 5
        finally:
            self.loading.discard(key)  # only now, so that it isn't asked for again

loader = TileLoader(image, read_tile)
```

The [examples' loader](https://github.com/aganders3/bovista/blob/main/examples/common/python/tile_loader.py) is much the same.
