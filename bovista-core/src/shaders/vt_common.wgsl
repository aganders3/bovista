// What virtual_tile.wgsl (slices) and volume_raymarch.wgsl (volumes) have in common.
// It's put before either of them, after surfaces.wgsl, which has the camera.

// ── Group 1: virtual texture resources ───────────────────────────────────────
//
// 4 atlas textures are always bound (MAX_ATLAS_COUNT). Unused entries are
// 1×1×1 dummies on the CPU side; the shader's switch on atlas_id never
// indexes them at runtime. This lets a single visual hold up to
// MAX_ATLAS_COUNT × per-resource-cap of voxel data — Chrome's ~2 GiB cap
// otherwise limits one atlas regardless of how much VRAM the GPU has.
//
// Atlas has f32 texels, or u32 for labels, whose IDs have to stay exact. The files that go
// with this one define it.

@group(1) @binding(0) var atlas0: Atlas;
@group(1) @binding(1) var atlas1: Atlas;
@group(1) @binding(2) var atlas2: Atlas;
@group(1) @binding(3) var atlas3: Atlas;
@group(1) @binding(5) var page_table: texture_2d_array<u32>;

// The structs match VTLodInfo and VTUniforms in gpu_structs.rs.
struct VTLodInfo {
    // Number of tiles (ceil) in (x, y, z) at this LOD — used for page-table index.
    grid_dims: vec3<u32>,
    // How many tiles the LODs before this one have, which come first in the page table.
    first_tile: u32,
    // Voxels of this LOD per unit of volume UV.
    uv_to_voxel: vec3<f32>,
    // How far from the camera a slice needs this LOD. Volumes don't use it.
    reach: f32,
    // Voxel counts of this LOD, and of one of its tiles.
    volume_dims: vec3<u32>,
    _pad4: u32,
    tile_dims: vec3<u32>,
    _pad5: u32,
}

struct VTUniforms {
    lod_count: u32,
    contrast_min: f32,
    contrast_max: f32,
    // Non-zero enables debug LOD tinting (green=LOD0, red=coarsest).
    debug_mode: u32,
    // log2 of the page table's width in the lower 16 bits, and of its layers in the others.
    page_table_shifts: u32,
    // The finest LOD in use in this frame (accounts for lod_bias + camera distance).
    // Volumes start their page-table walk here rather than at LOD 0; slices have `reach`.
    target_lod: u32,
    // Currently-displayed timepoint. Page-table entries whose embedded t
    // doesn't match this are rejected (treated as non-resident), so the
    // display stays strictly on this t with no cross-t blending.
    desired_t: u32,
    // Per-visual opacity multiplier in [0, 1], applied to the final output.
    opacity: f32,
    // Fragment color path: 0 = Intensity (contrast + colormap),
    // 1 = LabelHash (integer ID → hashed colormap coord, ID 0 transparent),
    // 2 = LabelTable (integer ID → colormap entry), 3 = Rgba (the atlas holds colors).
    color_mode: u32,
    // Reshuffle seed for LabelHash (perturbs the ID→color hash).
    label_seed: f32,
    // 0: colormap is linear light, encode on output. 1: display values.
    display_colors: u32,
    // 1: blend neighboring voxels instead of showing the nearest one. Volumes have
    // the LINEAR constant instead.
    interpolate: u32,
    // Size of an atlas slot in voxels, including the apron.
    slot_dims: vec3<u32>,
    // Voxels of the next tiles that each atlas slot holds after its own, per axis.
    // Only volumes have any.
    apron: u32,
    lods: array<VTLodInfo, 16>,
    // In volume UV. There are no planes if it has a texture.
    clip: ClipUniforms,
}

@group(1) @binding(6)
var<uniform> vt: VTUniforms;

// Where rays enter and leave the region to show. See clip_span.wgsl.
@group(1) @binding(8) var clip_region: texture_2d<f32>;

// ── Group 2: colormap LUT ────────────────────────────────────────────────────

// 2D 256×1 instead of 1D 256 — works around a naga GLSL bug where 1D
// Rgba8Unorm textures sampled on NVIDIA GL 4.6 zero out the RGB channels
// (alpha is preserved).
@group(2) @binding(0) var colormap: texture_2d<f32>;
@group(2) @binding(1) var colormap_sampler: sampler;

// ── Colors ───────────────────────────────────────────────────────────────────

// Manual linear→sRGB encoding for linear-format surfaces (Bgra8Unorm).
fn linear_to_srgb_channel(c: f32) -> f32 {
    if c <= 0.0031308 { return c * 12.92; }
    return 1.055 * pow(c, 1.0 / 2.4) - 0.055;
}
fn encode_srgb(c: vec4f) -> vec4f {
    return vec4f(linear_to_srgb_channel(c.r),
                 linear_to_srgb_channel(c.g),
                 linear_to_srgb_channel(c.b),
                 c.a);
}

// Final output color. Colormaps hold linear light by default and get encoded
// here; with vt.display_colors they are display values already.
fn to_display(c: vec4f) -> vec4f {
    if vt.display_colors != 0u { return c; }
    return encode_srgb(c);
}

// Colormap coordinate that puts 0 and 1 on the centers of the first and last
// of the 256 entries, so the full range of the map is reachable exactly.
fn lut_coord(x: f32) -> f32 {
    return (x * 255.0 + 0.5) / 256.0;
}

// Position in the colormap of a value.
fn contrast_normalise(value: f32) -> f32 {
    return clamp((value - vt.contrast_min) / (vt.contrast_max - vt.contrast_min), 0.0, 1.0);
}

fn sample_colormap(position: f32) -> vec4f {
    return textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(position), 0.5), 0.0);
}

// A color with each channel put through the contrast limits, and through that channel of
// the colormap.
fn mapped(rgb: vec3f) -> vec3f {
    return vec3f(sample_colormap(contrast_normalise(rgb.r)).r,
                 sample_colormap(contrast_normalise(rgb.g)).g,
                 sample_colormap(contrast_normalise(rgb.b)).b);
}

// LabelTable mode: colormap entry `id`. The table is 256 texels wide and as
// many rows as it needs; IDs past the end are background.
fn lookup_label(id: u32) -> vec4f {
    let row = id / 256u;
    if row >= textureDimensions(colormap).y { return vec4f(0.0); }
    return textureLoad(colormap, vec2u(id % 256u, row), 0);
}

// LabelHash mode: one of the colormap's 256 entries for label `id`. PCG-style bit mixing:
// adjacent IDs land far apart so neighbouring segments get distinct colors.
fn hashed_label(id: u32) -> vec4f {
    var h = id * 747796405u + bitcast<u32>(vt.label_seed) * 2891336453u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return textureLoad(colormap, vec2u(h >> 24u, 0u), 0);
}

// Color of label `id`, with straight alpha.
fn label_color(id: u32) -> vec4f {
    if vt.color_mode == 2u { return lookup_label(id); }
    return vec4f(hashed_label(id).rgb, f32(id != 0u));
}

// Page-table entry of tile `tc`, or 0 if it isn't resident at the displayed t.
// page_table.rs has the layout. This runs a lot, so there are no integer divisions: GPUs
// take long for those.
fn page_entry(tc: vec3u, lod: i32) -> vec4u {
    let grid = vt.lods[lod].grid_dims;
    let index = vt.lods[lod].first_tile + (tc.z * grid.y + tc.y) * grid.x + tc.x;
    let to_row = vt.page_table_shifts & 0xFFFFu;
    let to_layer = vt.page_table_shifts >> 16u;
    let row = index >> to_row;
    let texel = vec2u(index & ((1u << to_row) - 1u), row >> to_layer);
    let entry = textureLoad(page_table, texel, row & ((1u << to_layer) - 1u), 0);
    let resident = (entry.r >> 31u) & 1u;
    if resident == 0u || (entry.r & 0x1FFFFFFFu) != vt.desired_t { return vec4u(0u); }
    return entry;
}

// Which atlas has the tile of a page-table entry, and the position there in slots.
fn atlas_of(entry: vec4u) -> u32 {
    return (entry.r >> 29u) & 0x3u;
}
fn slot_of(entry: vec4u) -> vec3u {
    return vec3u(entry.a & 0xFFu, (entry.a >> 8u) & 0xFFu, entry.a >> 16u);
}
