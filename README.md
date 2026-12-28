# Bovista

Bovista draws large 3D images: slices, volumes, segmentations, and points, lines and meshes with them. Data loads in tiles, at the resolution that's needed, so it can be much larger than the GPU's memory.

The idea is simple: **write the core visualization once in Rust, run it anywhere.** The same engine is a native library, a Python extension, and WebAssembly for browsers. It's built on [wgpu](https://wgpu.rs), which draws with Vulkan, Metal or DirectX 12 on the desktop, and WebGPU in the browser.

![napari in a browser, showing a volume, labels and points in 3D](docs/guide/src/images/napari-web.jpg)

**[Guide](https://aganders3.github.io/bovista/)** · **[Live examples](https://aganders3.github.io/bovista/examples/live/)** · **[Rust API](https://aganders3.github.io/bovista/api/bovista/)**

## Packages

| Package | For | Directory |
| --- | --- | --- |
| `napari-bovista` (PyPI) | [napari](https://napari.org) in a browser | [`napari-bovista/`](napari-bovista/) |
| `bovista` (PyPI) | Python apps, in a window or offscreen | [`bovista-py/`](bovista-py/) |
| `bovista` (npm) | Web apps | [`bovista-wasm/`](bovista-wasm/) |
| `bovista` (crates.io) | Rust apps | [`bovista-core/`](bovista-core/) |

None of these are published yet: the first alpha is on its way. Until then, there are [preview wheels](https://github.com/aganders3/bovista/releases), or [build it yourself](https://aganders3.github.io/bovista/development.html).

## What it can do

- **Slices** in any orientation through a volume
- **Volumes** as direct rendering, maximum, minimum or average projection, or isosurface
- **Label images** in 2D and 3D
- **Points, markers, lines, meshes and text**, at the right depth inside volumes
- **Several resolutions at once**, from data with a multiscale pyramid: each part of the view gets the level it needs
- **Data from anywhere**: a visual says which tiles it wants, and your app loads them. The examples stream OME-Zarr over HTTP

| Native (PyQt6) | Browser (WebAssembly) |
| :---: | :---: |
| ![PyQt6 volume renderer](screenshots/pyqt-volume.png) | ![Web volume renderer](screenshots/web-volume.png) |
| [`examples/volume_renderer/python/`](examples/volume_renderer/python/) | [`examples/volume_renderer/web/`](examples/volume_renderer/web/) |

## A note on project goals, and AI usage

Obviously, if you look at the code here, I have made _extensive_ use of Claude Code in this
repository. My goal here, at least initially, is to explore different graphics concepts and
implementations. The project has gone through several _major_ refactorings already, as I use it to
evaluate different API shapes and technical concepts.

A secondary goal is to use and evaluate different AI coding tools, concepts, and workflows. While I
do read the code here, I have been doing most of the development so far through prompting. I have
mixed feelings about this on a number of levels, but an experimental solo project seems like a safe
place to do this kind of thing. I'd love to have been able to write this project myself, from
scratch, but the truth is even getting the initial scaffolding and build system set up would have
taken me weeks.

I don't know where this project goes. I don't consider it production-ready, and I'm not sure it ever
will be. The _ideas_ here, however, are very exciting to me: flexible deployment of a wgpu-based
library, using "virtual textures" (particularly for mixed-LOD volume rendering), and a fully
decoupled loading scheme have all been kicking around in my head for a long time.

## Try the examples

With [Rust](https://rustup.rs) and [uv](https://docs.astral.sh/uv/):

```bash
uv sync                                         # builds bovista for Python
uv run python examples/volume_renderer/python/volume_ome_zarr.py

cargo run --release --example volume_renderer   # the same, in Rust
```

They stream public datasets. [`examples/`](examples/) has the others, and how to run them in a browser. [Development](https://aganders3.github.io/bovista/development.html) in the guide has the layout of the repository, and how to build and test everything.

## Related work

Bovista is inspired/influenced by many other cool projects:

- **[pygfx](https://github.com/pygfx/pygfx)** — Python visualization library built on wgpu-py
- **[vispy](https://github.com/vispy/vispy)** - OpenGL-based scientific visualization
- **[idetik](https://github.com/chanzuckerberg/idetik)** — OME-Zarr image viewing library
- **[three.js](https://github.com/mrdoob/three.js/)** - Web-based 3D graphics library
- **[neuroglancer](https://github.com/google/neuroglancer)** - WebGL-based volumetric image viewer
- **[viv](https://github.com/hms-dbmi/viv)** -A deck.gl-based visualization library for large image datasets (microscopy)
- **[napari](https://github.com/napari/napari)** - a fast, interactive, multi-dimensional image viewer for python
- **[kiln](https://github.com/MPanknin/kiln-render)** — Standalone TypeScript/WebGPU browser volume renderer using virtual textures. This was particularly helpful implementation in the development of Bovista.
