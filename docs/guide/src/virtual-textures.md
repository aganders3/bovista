# Virtual Textures

Volumetric datasets routinely dwarf VRAM — light-sheet and whole-brain imaging reach tens of terabytes, and 4D time-series go further. Bovista renders them by streaming through a **virtual texture**: the volume is divided into tiles at multiple LOD levels, and only the visible ones — typically hundreds out of millions — ever reach the GPU. The atlas has a fixed size, whatever that of the dataset, and evicts what was used the longest ago, so terabyte-scale data renders interactively straight from remote storage (S3 / Zarr / HTTP).

Many virtual texture systems find out which tiles they need with a feedback pass on the GPU. Bovista doesn't: it works that out on the CPU, from the camera and the sizes of the levels, before drawing. Nothing has to be read back, but tiles hidden behind others are loaded too.

This back-end (`bovista-core/src/visuals/virtual_texture.rs`) is shared by `Image`, `Labels` and all the volume visuals. The others, such as `Points`, don't use it.

## Atlas and Page Table

The full volume is logically a grid of uniform tiles at each LOD, but only resident tiles live on the GPU. Two textures implement the indirection:

- **Atlas** (`AtlasAllocator` + 3D `wgpu::Texture`) — a fixed-size 3D texture holding all resident tiles in a uniform grid of slots, sized at creation from `max_tiles` and the largest tile size of any level. When it fills, the least-recently-used slot is evicted.
- **Page table** (`PageTable` + 2D-array `wgpu::Texture`; `bovista-core/src/visuals/page_table.rs`) — an integer texture with one layer per LOD, and a texel of four 32-bit numbers for each tile. That says whether the tile is resident, in which atlas slot, for which timepoint, and what its lowest and highest values are. The shader reads it at runtime to locate a tile, or to learn that it's absent and fall back to a coarser LOD. Ray marching also skips tiles whose values are all outside the contrast limits, where that can't change the picture.

```
Virtual address:  (lod, z_tile, y_tile, x_tile)
           ↓
     page table lookup
           ↓
Atlas slot index → 3D atlas sample
```

Because the indirection is resolved in the shader, both `Image` and the volume visuals need a **single draw call** regardless of resident tile count — no per-tile state changes. A volume takes a second one if there are both visuals inside it and see-through ones that write depth.

## Per-Frame Streaming Loop

This happens in every frame, in `VirtualTextureData`:

1. **LOD selection** — the size of a voxel on screen selects the ideal LOD (biased by `lod_bias`) for each part of a slice or volume.
2. **Tile visibility** — finds which tiles of those LODs are in view, and on the slice plane for slices. The coarsest tiles in view are always included, as a fallback. If all of them don't fit in the atlas, coarser LODs are used where that's seen the least. If not even the coarsest tiles fit, only those nearest to the camera's target show. Until the view or the settings change, this isn't done again.
3. **Upload arrived tiles** — moves tiles that were pushed to the `TileLoader` into atlas slots, and updates the page table. That's 32 MB per frame, unless you change it. What takes longer was done when they were pushed, usually in other threads: padding them to the size of a slot, and finding their lowest and highest value. Tiles in another format, or larger than their level's tile size, are left out with a warning in the log, and not asked for again.
4. **Publish wanted tiles** — lists the key `(lod, t, z, y, x)` of each tile that's missing, with a priority (lower = more urgent). There are at most 512 at a time, counting those that wait for step 3.

Loading is **pull-based**: the engine only publishes what it wants; the app polls that set and pushes tiles back, with no engine callback on the hot path and implicit cancellation (a tile that leaves the view simply drops out of the set). The poll-loop API — `wanted_keys()` / `wantedKeys()` and `set_chunk_data_u16()` / `setChunkDataU16()` — is covered in the [Python API](./12-python.md#tile-loading) and [JavaScript API](./13-wasm.md#tile-loading).

## LOD Selection and Fallback

A volume is described as an array of `LevelMetadata` (one per resolution level, level 0 finest; see the API pages for the constructor). Bovista picks the finest level whose voxels are at least a pixel large on screen, or the coarsest if none are.

Only what makes a difference counts, for levels that aren't scaled the same along each axis:

- **Axes that are finer than in the next level.** Pyramids for microscopes often scale only x and y at first, as voxels are longer along z. How long they are doesn't matter then, since going to a finer level wouldn't change it.
- **What can be seen of a voxel.** For a slice, that's its sides along the slice. For a volume, it's what isn't along the view. So long voxels need finer levels from the side than from the end, and turning the view can load other ones. With voxels that are cubes, it doesn't.

With a perspective camera, tiles near it are finer than those far away. So a slice that's seen at a low angle doesn't need fine tiles up to the horizon.

Volumes keep finer tiles until they're 1.2 times finer than needed, so that they don't come and go with small turns of the camera.

Levels needn't differ by a factor of two, and each can have its own tile size. Slots in the atlas have the size of the largest, so similar ones waste the least memory.

When a tile is absent at the ideal LOD, the shader looks for another one that's there. For volumes, it takes the nearest coarser one:

```wgsl
// simplified from volume_raymarch.wgsl
for (var lod = ideal_lod; lod <= max_lod; lod++) {
    let entry = page_entry(tile_at(position, lod), lod);
    if entry != 0u { return load_voxel(entry, position_in_tile); }
}
// then the same for finer levels
```

For slices, each pixel has its own ideal LOD, and finer tiles come before coarser ones. A tile is as fine as its nearest pixel needs, which can be finer than the others do.

Coarse tiles fill in immediately while finer ones stream, giving smooth progressive refinement. The same happens with a new timepoint: tiles of the last one aren't shown anymore, and until any of the new one are there, nothing is.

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
| `r8uint`, `r16uint` (default for labels), `r32uint` | 1, 2, 4 | Labels up to 255, 65,535 and 4,294,967,295 |

In a `Volume`, each tile also has a border of one voxel for interpolation, which takes 5% more for 64³ tiles. The page table comes on top of that: see [Limits](#limits).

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
| `AtlasAllocator` | Slot assignment and LRU eviction in the 3D atlas texture |
| `PageTable` | GPU indirection: maps `(lod, t, z, y, x)` → atlas slot |
| `TileLoader` | Has the tiles that are wanted, and takes and prepares those that are pushed, from any thread |
| Wanted set | Engine-published set of desired tiles; the loader polls it via `wanted_keys()` |
| `set_chunk_data_u16()` | Pushes arrived tile data to the `TileLoader` |

## Limits

Tiles stream on demand, so the atlas doesn't limit the size of a dataset. These do:

| Limit | Value | Source |
|-------|-------|--------|
| Voxels per axis | 2³² ≈ 4.3 billion | `volume_size` is `u32` per axis |
| Tiles in a LOD | `max_texture_dimension_2d²`: 8192² ≈ 67 million in Python, and up to 16384² in browsers, depending on the GPU | with more, making the visual is an error, as it is if all levels have more than the page table can hold, 2³² at most |
| Resident tiles | 4 atlases × 65,536 = 262,144 | a page-table texel has 8, 8 and 16 bits for the slot's position, and 2 for the atlas. The size of a 3D texture usually limits it sooner |
| Timepoints (4D) | 2²⁹ ≈ 537 million | 29-bit `t` field in the page-table texel |
| LOD levels | 16 | `VT_MAX_LODS` |

In practice, the memory of the page table comes first. It takes 16 bytes for each tile of any level, loaded or not. With 64³ tiles, and levels that halve each side, that is:

| Volume | Page table |
|--|--|
| 4,000³ | 5 MB |
| 8,000³ | 36 MB |
| 12,000³ | 120 MB |
| 20,000³ | 560 MB |

Tiles of 128³ take an eighth of it.

Two more things matter in practice:

- **Multiscale pyramid.** bovista renders large volumes by streaming coarse LODs and refining toward the view. Without coarse levels it's forced onto the full-resolution grid, where the resident-tile budget runs out almost immediately.
- **Tile size.** Bigger tiles make for a smaller page table, but fewer of them fit in the atlas. That's a 3D texture, whose size is limited by `max_texture_dimension_3d`, which is why there can be up to four.
