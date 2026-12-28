# Getting Started

> **Not released yet.** The first alpha isn't on PyPI, npm or crates.io so far, so the install commands below don't work until then. Meanwhile, [build it yourself](./development.md). The wheels under Releases on GitHub are older previews, which these pages don't describe.

## napari in a browser

With [uv](https://docs.astral.sh/uv/), there's nothing to install first:

```bash
uvx --python 3.12 --from 'napari-bovista[web]' python -m napari_bovista.web
```

This opens a sample. Add files or a script to open those instead. If you already have napari 0.10 or later, install the plugin next to it, and choose *Open in browser* in the Plugins menu:

```bash
pip install napari-bovista
```

[napari in a Browser](./napari.md) has the rest.

## Python

```bash
pip install bovista
```

```python
import bovista as bv
import numpy as np

viewer = bv.Viewer(400, 300)
viewer.initialize_offscreen(400, 300)

positions = np.random.uniform(-1, 1, (1000, 1, 3)).astype(np.float32)
colors = np.random.uniform(0, 1, (1000, 1, 3)).astype(np.float32)
viewer.add(bv.Points.from_numpy(viewer, positions, colors))

image = viewer.render_to_array()  # (300, 400, 4), uint8
```

To draw in a window, on macOS and Windows so far ([Linux is planned](https://github.com/aganders3/bovista/issues/53)), use its handle: see the [Python API](./12-python.md) and the [examples](./examples.md).

## JavaScript

```bash
npm install bovista@alpha
```

```javascript
import init, { Viewer, Points } from 'bovista';

await init();  // loads the WebAssembly
const viewer = await Viewer.new('canvas');  // the id of a <canvas>

const n = 1000;
const positions = new Float32Array(3 * n).map(() => 2 * Math.random() - 1);
const colors = new Float32Array(3 * n).map(() => Math.random());
viewer.addPoints(new Points(viewer, positions, colors));
viewer.renderFrame();
```

Types for TypeScript are included. See the [JavaScript API](./13-wasm.md), which also says which browsers will do.

## Rust

```bash
cargo add bovista@0.1.0-alpha.1
```

Your app makes the `wgpu` device and surface, with the same version of wgpu as bovista (26). The [native examples](https://github.com/aganders3/bovista/tree/main/examples) are complete apps, and there's an [API reference](./api/bovista/index.html).

## Requirements

- **GPU:** Metal, DirectX 12, or Vulkan, which Linux needs. OpenGL won't do, except in Rust apps that ask wgpu for it.
- **Python:** 3.11 or later. There are wheels for macOS, Windows and Linux.
- **Browsers:** WebGPU, on a page from `https` or `localhost`.
