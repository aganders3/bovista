# Slice Renderer

Renders an arbitrary-orientation cross-section through a remote OME-Zarr volume using `Image` and virtual texture streaming.

## Implementations

| Platform | Entry point | How to run |
|----------|-------------|------------|
| Python | `python/remote_ome_zarr.py` | `uv run python examples/slice_renderer/python/remote_ome_zarr.py` |
| Web | `web/index.html` | `./build_wasm.sh && python -m http.server 8000 --directory examples` → `http://localhost:8000/slice_renderer/web/` |
| Rust | `rust/main.rs` | `cargo run --release --example slice_renderer` |

## Controls

| Input | Action |
|-------|--------|
| Left-drag | Orbit the camera, or pan it if orthographic |
| Right-drag ↔ | Move the slice |
| Right-drag ↕ | Rotate the slice, about Y or with Shift about X |
| Middle-drag | Contrast: ↔ moves the window, ↕ changes its width |
| Scroll | Zoom |
| D | Tint tiles by level. In Python, that's a checkbox |

On a touch screen, in browsers: drag with one finger for the camera, pinch to zoom, and drag with two for the slice, or with three to rotate it about X. Pages use less memory there, so they load fewer tiles at once.

Perspective or orthographic, and the LOD bias, are in the window or page. In Rust, they're P and `[` / `]`, and R resets the slice and contrast.

## API pattern (Python)

```python
import bovista as bv

viewer = bv.Viewer(800, 600)
viewer.initialize_with_window(handle, width, height)

image = bv.Image(viewer, levels, max_tiles=500)
image.set_slice_plane(cx, cy, cz, 0.0, 0.0, 1.0)  # XY slice
image.set_contrast(0.0, 0.5)
viewer.add(image)

# Load what it wants, most urgent first. In an app, do that in other threads.
for lod, t, z, y, x, priority in image.wanted_keys():
    data = fetch_tile(lod, t, z, y, x)        # uint16 numpy array
    image.set_chunk_data_u16(lod, t, z, y, x, data)
```

The guide has [a loader with threads](https://aganders3.github.io/bovista/12-python.html#loading-in-the-background).

## API pattern (JavaScript)

```javascript
const viewer = await Viewer.new('canvas');
const image = new Image(viewer, levels, 500);
image.setSlicePlane(cx, cy, cz, 0, 0, 1);
image.setContrast(0.0, 0.5);
image.addTo(viewer);

// Each frame, load what it wants, and draw.
const w = image.wantedKeys(); // [lod, t, z, y, x, priority, ...], most urgent first
```

The guide has [the loop that loads them](https://aganders3.github.io/bovista/13-wasm.html#tile-loading), without asking for the same tile twice.
