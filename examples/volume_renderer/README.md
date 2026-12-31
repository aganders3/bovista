# Volume Renderer

Direct volume rendering via GPU ray marching. Uses `Volume` with the same virtual texture streaming back-end as the slice viewer.

What it looks like is set with `volume.set_rendering(...)` in Python and `volume.setRendering({ type, ... })` in JavaScript: translucent, MIP (optionally attenuated), minIP, average or isosurface. It can change at any time, and tiles stay loaded.

## Implementations

| Platform | Entry point | How to run |
|----------|-------------|------------|
| Python | `python/volume_ome_zarr.py` | `uv run python examples/volume_renderer/python/volume_ome_zarr.py` |
| Web | `web/index.html` | `./build_wasm.sh && python -m http.server 8000 --directory examples` → `http://localhost:8000/volume_renderer/web/` |
| Rust | `rust/main.rs` | `cargo run --release --example volume_renderer` |

## Controls

| Input | Action | In |
|-------|--------|----|
| Left-drag | Orbit the camera | all |
| Scroll | Zoom | all |
| Middle-drag | Contrast: ↔ moves the window, ↕ changes its width. In Rust, right-drag too | browser and Rust |
| D | Tint tiles by level, for direct rendering | browser and Rust |

On a touch screen, in browsers: drag to orbit, and pinch to zoom.

In Python and the browser, the rest is in the window or page: rendering, contrast, density, step size, LOD bias, and views for debugging. In Rust, everything has a key, which it lists when it starts.

## API pattern (Python)

```python
import bovista as bv

viewer = bv.Viewer(800, 600)
viewer.initialize_with_window(handle, width, height)

volume = bv.Volume(viewer, levels, max_tiles=2000)
volume.set_contrast(0.0, 0.3)
volume.set_rendering(bv.Translucent(density_scale=0.01))
volume.set_relative_step_size(1.0)
viewer.add(volume)

# Load what it wants, most urgent first. In an app, do that in other threads.
for lod, t, z, y, x, priority in volume.wanted_keys():
    data = fetch_tile(lod, t, z, y, x)        # uint16 numpy array
    volume.set_chunk_data_u16(lod, t, z, y, x, data)
```

The guide has [a loader with threads](https://aganders3.github.io/bovista/12-python.html#loading-in-the-background).

## API pattern (JavaScript)

```javascript
const viewer = await Viewer.new('canvas');
const volume = new Volume(viewer, levels, 2000);
volume.setContrast(0.0, 0.3);
volume.setRendering({ type: 'translucent', densityScale: 0.01 });
volume.setRelativeStepSize(1.0);
volume.addTo(viewer);

// Each frame, load what it wants, and draw.
const w = volume.wantedKeys(); // [lod, t, z, y, x, priority, ...], most urgent first
```

The guide has [the loop that loads them](https://aganders3.github.io/bovista/13-wasm.html#tile-loading), without asking for the same tile twice.
