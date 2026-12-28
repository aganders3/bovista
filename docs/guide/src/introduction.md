<figure>
  <img src="./images/golden_puffball_banner.jpg" alt="Golden puffballs (Bovista colorata) on a pine-needle forest floor" style="width:100%;border-radius:6px">
  <figcaption style="font-size:0.85em;color:#888;margin-top:0.4em">
    <em>Golden Puffball</em> (<em>Bovista colorata</em>) by
    <a href="https://www.flickr.com/photos/7147684@N03/1034884099">Jason Hollinger</a> —
    cropped from the <a href="https://commons.wikimedia.org/wiki/File:Golden_Puffball.jpg">original</a>,
    licensed under <a href="https://creativecommons.org/licenses/by/2.0/">CC BY 2.0</a>.
  </figcaption>
</figure>

# Introduction

Bovista draws large 3D images: slices, volumes, segmentations, and points, lines and meshes with them. Data loads in tiles, at the resolution that's needed, so it can be much larger than the GPU's memory.

The rendering engine is written once, in Rust, and runs anywhere: in native apps, in Python, and in browsers. There's no separate port to keep up to date.

![napari in a browser, showing a volume, labels and points in 3D](./images/napari-web.jpg)

| Package | From | What it is |
|---------|------|------------|
| `napari-bovista` | PyPI | Shows [napari](https://napari.org) in a browser, and can draw napari's own window |
| `bovista` | PyPI | The renderer for Python, in a window of your toolkit or offscreen |
| `bovista` | npm | The renderer for browsers |
| `bovista` | crates.io | The renderer for Rust |

[Getting Started](./getting-started.md) shows how to install each. To look at your data without writing code, start with [napari in a Browser](./napari.md).

## What it can do

- **Slices** in any orientation through a volume
- **Volumes** as direct rendering, maximum, minimum or average projection, or isosurface
- **Label images** in 2D and 3D, with a color for each label
- **Points, markers, lines, meshes and text**, which hide and are hidden by volumes at the right depth
- **Your own visuals**, from a WGSL shader
- **Several resolutions at once**: each part of the view gets the level it needs, and coarser data shows until finer data arrives
- **Data from anywhere**, since your app does the loading. The examples stream OME-Zarr over HTTP

## Key concepts

### You load the data

Loading and drawing are separate. A visual publishes the tiles it **wants**, most urgent first. Your app looks at that list, gets the data however it likes, and pushes it back:

```python
for lod, t, z, y, x, priority in volume.wanted_keys():
    data = load_tile(lod, t, z, y, x)          # threads, asyncio, a cache...
    volume.set_chunk_data_u16(lod, t, z, y, x, data)
```

The renderer never calls your code. Nothing has to be cancelled either: tiles that aren't needed anymore are no longer in the list. It works the same in JavaScript, with `wantedKeys()` and `setChunkDataU16()`.

Tiles have a time point (`t`) and three spatial axes. Each visual shows one channel, or RGB(A) colors. For more channels, add a visual for each and blend them with `Additive`.

### Only what's visible is on the GPU

Tiles go in a fixed-size texture, the **atlas**. A small **page table** says where each one is, or which coarser tile to use instead. So a volume is one draw call, and its size is limited by addressing rather than memory: about 26,000³ voxels in a browser, and more on a desktop. That takes data with a proper multiscale pyramid. See [Virtual Textures](./virtual-textures.md).

## Status

Bovista is an early, experimental project. Expect the APIs to change. It was built largely with AI coding tools, which the [README](https://github.com/aganders3/bovista#a-note-on-project-goals-and-ai-usage) says more about.
