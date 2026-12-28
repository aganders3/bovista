# Volume Renderer

Direct volume rendering via GPU ray marching. Uses `Volume` with the same virtual texture streaming back-end as the slice viewer.

What it looks like is set with `volume.set_rendering(...)` in Python and `volume.setRendering({ type, ... })` in JavaScript: translucent, MIP (optionally attenuated), minIP, average or isosurface. It can change at any time, and tiles stay loaded.

## Implementations

| Platform | Entry point | How to run |
|----------|-------------|------------|
| Python | `python/volume_ome_zarr.py` | `uv run python examples/volume_renderer/python/volume_ome_zarr.py` |
| Web | `web/index.html` | `./build_wasm.sh && python -m http.server 8000 --directory examples` → `http://localhost:8000/volume_renderer/` |
| Rust | `rust/main.rs` | `cargo run --release --example volume_renderer` |

## Controls

| Input | Action | In |
|-------|--------|----|
| Left-drag | Orbit the camera | all |
| Scroll | Zoom | all |
| Middle-drag | Contrast: ↔ moves the window, ↕ changes its width | browser and Rust |
| D | Tint tiles by level | browser and Rust |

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

# Pull loop: poll the wanted set, fetch tiles, push them back.
# Run this on a background thread; keys are sorted by priority.
for lod, t, z, y, x, priority in volume.wanted_keys():
    data = fetch_tile(lod, t, z, y, x)        # uint16 numpy array
    volume.set_chunk_data_u16(lod, t, z, y, x, data)
```

## API pattern (JavaScript)

```javascript
const viewer = await Viewer.new('canvas');
const volume = new Volume(viewer, levels, 2000);
volume.setContrast(0.0, 0.3);
volume.setRendering({ type: 'translucent', densityScale: 0.01 });
volume.setRelativeStepSize(1.0);
viewer.addVolume(volume);

// Pull loop: wantedKeys() is a flat Uint32Array of
// [lod, t, z, y, x, priority, ...] (6 ints per key), sorted by priority.
const w = volume.wantedKeys();
for (let i = 0; i < w.length; i += 6) {
    const [lod, t, z, y, x, prio] = w.slice(i, i + 6);
    fetchTile(lod, t, z, y, x).then(arr =>
        volume.setChunkDataU16(lod, t, z, y, x, arr, zShape, yShape, xShape));
}
```
