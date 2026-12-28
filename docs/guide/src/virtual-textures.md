# Virtual Textures

Volumetric datasets routinely dwarf VRAM — light-sheet and whole-brain imaging reach tens of terabytes, and 4D time-series go further. Bovista renders them by streaming through a **virtual texture**: the volume is divided into tiles at multiple LOD levels, and only the visible ones — typically hundreds out of millions — ever reach the GPU. The atlas has a fixed size, whatever that of the dataset, and evicts what was used the longest ago, so terabyte-scale data renders interactively straight from remote storage (S3 / Zarr / HTTP).

Many virtual texture systems find out which tiles they need with a feedback pass on the GPU. Bovista doesn't: it works that out on the CPU, from the camera and the sizes of the levels, before drawing. Nothing has to be read back, but tiles hidden behind others are loaded too.

This back-end (`bovista-core/src/visuals/virtual_texture.rs`) is shared by `Image`, `Labels` and all the volume visuals. The others, such as `Points`, don't use it.

## Atlas and Page Table

The full volume is logically a grid of uniform tiles at each LOD, but only resident tiles live on the GPU. Two textures implement the indirection:

- **Atlas** (`Atlas` + 3D `wgpu::Texture`) — a fixed-size 3D texture holding all resident tiles in a uniform grid of slots, sized at creation from `max_tiles` and the finest LOD's tile size. When it fills, the least-recently-used slot is evicted.
- **Page table** (`PageTable` + 2D-array `wgpu::Texture`; `bovista-core/src/visuals/page_table.rs`) — an integer texture with one layer per LOD, and a texel for each tile. That says whether the tile is resident, in which atlas slot, for which timepoint, and what its lowest and highest values are. The shader reads it at runtime to locate a tile, or to learn that it's absent and fall back to a coarser LOD. Ray marching also skips tiles whose values are all outside the contrast limits, where that can't change the picture.

```
Virtual address:  (lod, z_tile, y_tile, x_tile)
           ↓
     page table lookup
           ↓
Atlas slot index → 3D atlas sample
```

Because the indirection is resolved in the shader, both `Image` and the volume visuals issue a **single draw call per frame** regardless of resident tile count — no per-tile state changes.

## Labels

Labels are streamed in the same way, but aren't kept in an atlas. Each tile is compressed when it's pushed, as a tree whose nodes have 4×4×4 children: a cube with a single label is one value, however large it is. Trees take as much room as they need, one after another in a pool (`TreePool` in `tree_pool.rs`; `label_tree.rs` has the format), and a tile with a single label takes none. The page table says where a tile's tree starts, or what its only label is.

That's exact for any 32-bit ID, and usually takes a hundredth of what the voxels would, or less. Dense segmentations of small cells take the most.

- **Slices** look up one voxel per pixel, which goes down a few nodes at most.
- **Volumes** also use the trees to skip empty space: each lookup says how large a cube has that label, and the ray crosses it in one step. So there's no step size, and no voxel is missed.

Rays would have to stop at each boundary between hidden labels too. So when labels are hidden with `set_label_table`, the tiles of a volume are compressed again without them, for up to 6 ms per frame. The picture is right from the first frame on, and drawing gets faster as that goes on. The complete trees stay in CPU memory, so nothing has to be loaded again to show labels.

## Per-Frame Streaming Loop

This happens in every frame, in `VirtualTextureData`:

1. **LOD selection** — the size of a voxel on screen selects the ideal LOD (biased by `lod_bias`): one for a whole slice, and one for each part of a volume.
2. **Tile visibility** — finds which tiles of those LODs are in view, and on the slice plane for slices. The coarsest tiles in view are always included, as a fallback. If all of them don't fit in GPU memory, coarser LODs are used.
3. **Upload arrived tiles** — moves tiles from `PendingChunks`, where they're pushed, into atlas slots, and updates the page table. That's 16 per frame, unless you change it.
4. **Publish wanted tiles** — lists the key `(lod, t, z, y, x)` of each tile that's missing, with a priority (lower = more urgent).

Loading is **pull-based**: the engine only publishes what it wants; the app polls that set and pushes tiles back, with no engine callback on the hot path and implicit cancellation (a tile that leaves the view simply drops out of the set). The poll-loop API — `wanted_keys()` / `wantedKeys()` and `set_chunk_data_u16()` / `setChunkDataU16()` — is covered in the [Python API](./12-python.md#tile-loading) and [JavaScript API](./13-wasm.md#tile-loading).

## LOD Selection and Fallback

A volume is described as an array of `LevelMetadata` (one per resolution level, level 0 finest; see the API pages for the constructor). Bovista picks the finest level whose voxels are at least a pixel large on screen, or the coarsest if none are.

When a tile is absent at the ideal LOD, the shader looks for the nearest coarser one that's there:

```wgsl
// simplified from sample_vvt in virtual_tile.wgsl
for (var lod = ideal_lod; lod <= max_lod; lod++) {
    let entry = page_entry(tile_at(position, lod), lod);
    if entry != 0u { return load_voxel(entry, position_in_tile); }
}
// then the same for finer levels
```

Coarse tiles fill in immediately while finer ones stream, giving smooth progressive refinement.

## Memory Budget

`max_tiles` at construction sets the atlas size, and therefore VRAM use. Each tile takes `tile_d × tile_h × tile_w` times the bytes per voxel of the atlas's format. With the default, `r16float`, a 64³ tile is 524 KB, so ~2000 tiles ≈ 1 GB:

```python
image = bv.Image(viewer, levels, max_tiles=2000)
```

| `atlas_format` | Bytes per voxel | Holds |
|--|--|--|
| `r16float` (default) | 2 | Any values, rounded to half floats. Integers up to 2048 are exact |
| `r8unorm` | 1 | `uint8`, exactly |
| `r16unorm` | 2 | `uint16`, exactly. Where the GPU can't, this becomes `r32float` |
| `r32float` | 4 | `uint16` and `float32`, exactly. Slower to interpolate on some GPUs |
| `rgba8unorm` | 4 | `uint8` colors |
| `rgba16float` | 8 | `float32` colors, rounded to half floats |

In a `Volume`, each tile also has a border of one voxel for interpolation, which takes 5% more for 64³ tiles. The page table comes on top of that: see [Limits](#limits).

For `Labels` and `LabelVolume`, the budget is `max_bytes` instead, 256 MiB if you don't set it. GPU memory is only allocated when there's need for it. `max_bytes` can be up to 4 GiB on most GPUs.

The web examples have a budget in GB, and use the most tiles whose atlas fits in it.

## Debug Modes

`Image` and `Labels` have the first of these, with `set_debug_mode(true)`. A translucent `Volume` has all of them, as the `debug` setting of its rendering:

- **LOD tint** (`VolumeDebug::LodTint`) — colors tiles by loaded LOD (green = finest, red = coarsest).
- **Atlas debug** (`VolumeDebug::Atlas`) — bypasses the page table to sample the raw atlas, showing tile packing.
- **Step count heatmap** (`VolumeDebug::Steps`) — colors pixels by ray-march step count.

## Summary

| Component | Role |
|-----------|------|
| `VirtualTextureData` | Orchestrates streaming, atlas, page table, LOD selection |
| `Atlas` | The 3D textures with the tiles of images, in slots |
| `TreePool` | The texture with the compressed tiles of labels |
| `PageTable` | GPU indirection: maps `(lod, t, z, y, x)` → atlas slot, or place in the pool |
| `PendingChunks` | Lock-protected queue for tile data pushed from background threads |
| Wanted set | Engine-published set of desired tiles; the loader polls it via `wanted_keys()` |
| `set_chunk_data_u16()` | Pushes arrived tile data into `PendingChunks` |

## Limits

Tiles stream on demand, so the atlas doesn't limit the size of a dataset. These do:

| Limit | Value | Source |
|-------|-------|--------|
| Voxels per axis | 2³² ≈ 4.3 billion | `volume_size` is `u32` per axis |
| Tiles in the finest LOD | `max_texture_dimension_2d²`: 8192² ≈ 67 million in Python, and up to 16384² in browsers, depending on the GPU | they share a layer of the page table; with more, making the visual fails |
| Resident tiles of images | 4 atlases × 65,536 = 262,144 | a page-table texel has 16 bits for the slot and 2 for the atlas. The size of a 3D texture usually limits it sooner |
| Timepoints (4D) | 8,192 | 13-bit `t` field in the page-table texel |
| LOD levels | 16 | `VT_MAX_LODS` |

In practice, the memory of the page table comes first. It takes 16 bytes for each tile of the finest level, times the number of levels. With 64³ tiles and 8 levels, that is:

| Volume | Page table |
|--|--|
| 4,000³ | 32 MB |
| 8,000³ | 250 MB |
| 12,000³ | 850 MB |
| 20,000³ | 3.9 GB |

Tiles of 128³ take an eighth of it.

Two more things matter in practice:

- **Multiscale pyramid.** bovista renders large volumes by streaming coarse LODs and refining toward the view. Without coarse levels it's forced onto the full-resolution grid, where the resident-tile budget runs out almost immediately.
- **Tile size.** Bigger tiles make for a smaller page table, but fewer of them fit in the atlas. That's a 3D texture, whose size is limited by `max_texture_dimension_3d`, which is why there can be up to four.
