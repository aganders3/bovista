# Python Bindings

Bovista exposes a Python API via [PyO3](https://pyo3.rs/). The binding layer is thin: it converts Python types to Rust, exposes the pull-based tile-loading API, and delegates to the core library.

## Installation

```bash
uv sync   # builds the Rust extension and installs Python dependencies
```

or with maturin directly:

```bash
maturin develop --features python --release
```

```python
import bovista as bv
```

## `Viewer`

The top-level object owns the GPU device, renderer, camera, and scene.

```python
viewer = bv.Viewer(width=800, height=600)
```

Initialization:

- `viewer.initialize_with_window(handle, width, height)` — attach to a native window handle (NSView / HWND / X11 Window) for embedding in Qt or another toolkit, then drive rendering yourself via `render_frame()` (see the render loop below). The host toolkit owns the window and event loop.
- `viewer.initialize_offscreen(width, height)` — no window; draw with `render_to_array()`.

Camera:

```python
viewer.set_camera_position(x, y, z)
viewer.set_camera_target(x, y, z)
viewer.set_camera_up(x, y, z)
viewer.orbit_camera(delta_x, delta_y)       # drag-to-orbit
viewer.pan_camera(delta_x, delta_y)         # drag-to-pan
viewer.zoom_camera(delta)                    # scroll zoom
viewer.set_camera_clip_planes(near, far)
viewer.set_camera_projection_mode(bv.ProjectionMode.Perspective)
viewer.set_camera_projection_mode(bv.ProjectionMode.Orthographic)
viewer.set_camera_ortho_height(height)
viewer.get_camera_ortho_height() -> float
viewer.get_camera_distance() -> float

# or everything at once, for applications with their own camera model
viewer.set_camera(position, target, up, near, far, ortho_height=h)  # or fov_y=degrees
viewer.set_camera(..., mirrored=True)       # flip horizontally (left-handed axes)
viewer.set_camera(..., aspect_ratio=w / h)  # of the viewports, if visuals are added in those
```

Scene management:

```python
idx = viewer.add(visual)          # add any visual; returns index
viewer.add(visual, viewport=(x, y, w, h))  # draw it in part of the canvas, in pixels from the top left
viewer.clear_visuals()            # remove all
viewer.visual_count() -> int
```

Render loop (embedded mode):

```python
viewer.render_frame()   # render one frame to the attached window surface
viewer.resize(w, h)     # call when the window is resized
viewer.set_background_color(r, g, b)

rgba = viewer.render_to_array()  # draw offscreen -> numpy (height, width, 4) uint8
viewer.prepare()                 # update wanted_keys() without drawing
```

There is one camera, and its image fills every viewport. So a grid of views needs viewports of the same size, and `aspect_ratio` set to match.

## `LevelMetadata`

Describes one resolution level in a multi-resolution pyramid.

```python
level = bv.LevelMetadata(
    volume_size=(depth, height, width),   # voxels at this LOD
    chunk_size=(cd, ch, cw),              # tile size at this LOD
    voxel_size=(vz, vy, vx),             # physical size per voxel (e.g. µm)
    scale_factor=1.0,                     # relative to level 0 (finest)
    translation=(tz, ty, tx),            # optional origin offset
)
```

All sizes use `(depth/z, height/y, width/x)` ordering to match OME-Zarr / NumPy convention.

`scale_factor` is a scalar the LOD selector uses to estimate how many screen pixels a voxel covers at this level. For isotropic 2× downsampling use `2.0`, `4.0`, etc. For anisotropic downsampling (e.g. 2× in XY but not Z), use `max(vz_i/vz_0, vy_i/vy_0, vx_i/vx_0)` — the largest factor across any axis. This biases toward finer LODs, which is correct for a freely-rotating viewer. A future improvement would make LOD selection view-direction-aware.

## `Image`

Renders arbitrary-orientation slice planes through a multi-resolution volume.

```python
image = bv.Image(
    viewer,           # must be initialized first
    levels,           # list[LevelMetadata], finest first
    max_tiles=500,    # VRAM budget in tiles
    atlas_count=1,    # optional; number of atlas pages
    atlas_format="r16float",  # or "r32float", for values half floats can't hold
)
viewer.add(image)
```

Slice control:

```python
image.set_slice_z(z)                              # axis-aligned Z slice
image.set_slice_y(y)
image.set_slice_x(x)
image.set_slice_plane(px, py, pz, nx, ny, nz)     # arbitrary plane
```

Appearance:

```python
image.set_contrast(min_val, max_val)              # 0.0–1.0 normalized
image.set_colormap(rgba_array)                    # numpy (256, 4) uint8; None = grayscale
image.set_lod_bias(bias)                          # positive = finer LOD
image.set_opacity(opacity)
image.set_blend_mode(bv.BlendMode.Additive)       # Normal, Opaque, Minimum, Multiplicative, ...NoDepth
image.set_transform(matrix)                       # 4x4 row-major, data (x, y, z) -> world
image.set_display_colors(True)                    # colormap holds display (sRGB) values, not linear light
image.set_interpolation(True)                     # blend neighboring voxels (labels never do)
image.set_clip_planes([[position, normal]])       # up to 8, (x, y, z) before the transform; shows the normal's side
```

Diagnostics:

```python
image.set_debug_mode(True)                        # LOD tint visualization
loaded, visible = image.get_stats()               # tile counts
```

Tile streaming (pull-based; see [Tile loading](#tile-loading-pull-based)):

```python
for lod, t, z, y, x, priority in image.wanted_keys():
    ...                                           # fetch + push
image.set_chunk_data_u16(lod, t, z, y, x, array)  # numpy uint16 array
```

## `Volume`

Volume rendering via GPU ray marching, sharing the same virtual-texture back-end as `Image`.

```python
volume = bv.Volume(
    viewer,
    levels,
    max_tiles=2000,
    atlas_count=1,    # optional
)
volume.set_contrast(min_val, max_val)
volume.set_colormap(rgba_array)
volume.set_relative_step_size(step)      # 1.0 = Nyquist; larger = faster, coarser
volume.set_lod_bias(bias)
viewer.add(volume)
```

What it looks like is one of these, each with only the settings it uses:

| Rendering | What it shows | Settings (all optional) |
|-----------|---------------|-------------------------|
| `bv.Translucent` | Front-to-back alpha compositing | `density_scale`, `early_exit_alpha` (opacity at which rays stop), `debug` |
| `bv.Mip` | Maximum intensity projection (the default) | `attenuation` (`> 0`: napari-style attenuated MIP), `colormap_alpha` |
| `bv.Minip` | Minimum intensity projection | `colormap_alpha` |
| `bv.Average` | Mean intensity along the ray | `colormap_alpha` |
| `bv.Iso` | First-hit isosurface with Phong shading | `threshold` (0–1 within the contrast limits), `color`: `bv.SurfaceColor.Solid(red, green, blue)` (default white), `.Colormap()` (by value) or `.ColormapAlpha()` (the same, with the colormap's alpha) |

```python
volume.set_rendering(bv.Translucent(density_scale=0.05))
volume.set_rendering(bv.Mip(attenuation=0.5))
volume.set_rendering(bv.Iso(threshold=0.3, color=bv.SurfaceColor.Solid(1.0, 0.5, 0.0)))
```

A solid color is taken like those of a colormap: as linear light, unless `set_display_colors` is on.

Tiles stay loaded when it changes. A rendering is set as a whole: to change one setting, pass all of them again.

Projections are opaque, unless `colormap_alpha` makes the colormap's alpha count. A MIP is then drawn around what's inside the volume.

`debug` shows how a translucent volume is drawn: `bv.VolumeDebug.LodTint`, `.Atlas` (the raw atlas) or `.Steps` (a heatmap of steps per ray).

For segmentations there's `bv.LabelVolume`, which has no renderings.

Stats / tile data:

```python
loaded, visible = volume.get_stats()
for lod, t, z, y, x, priority in volume.wanted_keys():
    ...
volume.set_chunk_data_u16(lod, t, z, y, x, array)
```

## `Points`, `Lines`

`Points` renders a point cloud; `Lines` renders segments (each vertex pair is one segment). Both are static geometry — no streaming.

```python
points = bv.Points.from_numpy(viewer, positions, colors)
# positions: numpy (N, 1, 3) float32
# colors:    numpy (N, 1, 3) float32  (RGB 0-1)
viewer.add(points)
viewer.add(bv.Points.test_cube(viewer, size=10))       # quick test shape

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
mesh.set_data(vertices, faces, vertex_colors, normals=None, uvs=None)  # faces: (m, 3) uint32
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

Consecutive segments that share a point are joined without overlapping, so translucent paths have an even opacity. All of these have `set_transform`, `set_opacity`, `set_blend_mode`, `set_clip_planes`, and `set_screen_space(True)`, which takes positions as pixels from the top left corner of the viewport instead of world coordinates.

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
    12,                          # stride in bytes
    [(0, "Float32x3", 0)]       # (location, format, byte_offset)
)

custom = bv.Custom.new(viewer, shader, vertices.tobytes(), layout, "triangle_list")
viewer.add(custom)
```

## Tile loading (pull-based)

Bovista uses a **pull** model: each frame it publishes the tiles it wants, sorted by priority, and the application polls that set and pushes data back. There is no loader callback and no hot-path FFI; cancellation is implicit, since keys that leave the wanted set are never re-fetched.

- `image.wanted_keys()` (identical on every volume class) returns a list of `(lod, t, z, y, x, priority)` tuples sorted by priority (lower = more urgent; `0` = currently viewed). `t` is the timepoint.
- `image.set_chunk_data_u16(lod, t, z, y, x, array)` pushes a fetched tile back in. `array` is a NumPy `uint16` array shaped `(z, y, x)`.
- `image.set_chunk_data_f32(...)` does the same with `float32` data, stored as is: contrast limits are then in the data's own units instead of 0–1. It's the only way to fill an `r32float` atlas.
- `image.set_chunk_data_rgba8(...)` takes color tiles: `uint8`, shaped `(z, y, x, 3 or 4)`, with straight alpha. It needs `atlas_format="rgba8unorm"`. `set_chunk_data_rgba_f32(...)` is the same for `float32` and `"rgba16float"`. The volume classes take both too. Contrast limits (0–1 for `uint8`) and the colormap apply to each channel.
- `image.set_desired_timepoint(t)` chooses the timepoint to show. Tiles of others stay cached.
- At most 16 tiles are uploaded per frame (`image.set_max_tiles_per_frame(n)`). If `image.pending_count()` is nonzero after a frame, draw another.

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

`ProjectionMode` values are `bv.ProjectionMode.Perspective` and `bv.ProjectionMode.Orthographic`.

### Loader pattern (full example)

A background thread polls `wanted_keys()` and dispatches fetches via a thread pool; results are pushed back through `set_chunk_data_u16`. The loop tracks what is in flight to avoid double-fetching; keys that leave the wanted set are never re-submitted.

```python
from concurrent.futures import ThreadPoolExecutor
import threading
import numpy as np

executor = ThreadPoolExecutor(max_workers=8)

def start_loader(volume):
    in_flight = set()
    lock = threading.Lock()
    stop = threading.Event()

    def load(lod, t, z, y, x):
        level = zarr_levels[lod]
        cd, ch, cw = level.chunks
        return np.asarray(
            level[z*cd:(z+1)*cd, y*ch:(y+1)*ch, x*cw:(x+1)*cw],
            dtype=np.uint16,
        )

    def on_loaded(key, future):
        with lock:
            in_flight.discard(key)
        data = future.result()
        if data is not None:
            volume.set_chunk_data_u16(*key, data)

    def poll():
        while not stop.is_set():
            for lod, t, z, y, x, _priority in volume.wanted_keys():
                key = (lod, t, z, y, x)
                with lock:
                    if key in in_flight or len(in_flight) >= 8:
                        continue
                    in_flight.add(key)
                future = executor.submit(load, *key)
                future.add_done_callback(lambda f, k=key: on_loaded(k, f))
            stop.wait(0.02)

    threading.Thread(target=poll, daemon=True).start()
```

## Binding structure

The Python bindings live in `src/python.rs`. The `#[visual_methods(VisualType)]` proc-macro (in `bovista-codegen/`) generates the downcast + error-mapping boilerplate for empty-body methods, keeping the binding file focused on constructors and type conversion.

The `Arc<Mutex<dyn Visual>>` reference type (`VisualRef`) is shared between the Python wrapper and the `Scene`, so the viewer can call `prepare()` and `render()` without the wrapper holding the lock.
