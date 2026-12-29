// What virtual_tile.wgsl (slices) and volume_raymarch.wgsl (volumes) have in common.
// It's put before either of them.

// ── Group 0: camera ──────────────────────────────────────────────────────────

struct CameraUniforms {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniforms;

// ── Group 1: virtual texture resources ───────────────────────────────────────
//
// 4 atlas textures are always bound (MAX_ATLAS_COUNT). Unused entries are
// 1×1×1 dummies on the CPU side; the shader's switch on atlas_id never
// indexes them at runtime. This lets a single visual hold up to
// MAX_ATLAS_COUNT × per-resource-cap of voxel data — Chrome's ~2 GiB cap
// otherwise limits one atlas regardless of how much VRAM the GPU has.

@group(1) @binding(0) var atlas0: texture_3d<f32>;
@group(1) @binding(1) var atlas1: texture_3d<f32>;
@group(1) @binding(2) var atlas2: texture_3d<f32>;
@group(1) @binding(3) var atlas3: texture_3d<f32>;
@group(1) @binding(5) var page_table: texture_2d_array<u32>;

// The structs match VTLodInfo and VTUniforms in gpu_structs.rs.
struct VTLodInfo {
    // Number of tiles (ceil) in (x, y, z) at this LOD — used for page-table index.
    grid_dims: vec3<u32>,
    _pad: u32,
    // Voxels of this LOD per unit of volume UV.
    uv_to_voxel: vec3<f32>,
    _pad3: f32,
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
    // Width of the page table texture (for linear→2D index mapping).
    page_table_width: u32,
    // CPU-computed ideal LOD for this frame (accounts for lod_bias + camera distance).
    // The shader starts its page-table walk here rather than at LOD 0.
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
    clip_count: u32,
    // Voxels of the next tiles that each atlas slot holds after its own, per axis.
    // Only volumes have any.
    apron: u32,
    // 1: only show what's in clip_region.
    has_clip_region: u32,
    // Size of an atlas slot in voxels, including the apron.
    slot_dims: vec3<u32>,
    lods: array<VTLodInfo, 16>,
    // The visible side of plane i is where dot(xyz, uv) + w >= 0.
    clip_planes: array<vec4<f32>, 8>,
}

@group(1) @binding(6)
var<uniform> vt: VTUniforms;

// For each pixel of the viewport, where its ray enters and leaves the region to show: z in
// clip space, before the division by w. See clip_region.wgsl.
@group(1) @binding(8) var clip_region: texture_2d<f32>;
// What it has where a ray doesn't. If it only leaves, the camera is inside.
const NOTHING: f32 = -1e30;

// Those two for a point in clip space. The texture only covers the viewport, so this
// doesn't go by the position on the canvas.
fn clip_span(point: vec4f) -> vec2f {
    let size = vec2f(textureDimensions(clip_region));
    let pixel = (point.xy / point.w * vec2f(0.5, -0.5) + 0.5) * size;
    return textureLoad(clip_region, vec2u(clamp(pixel, vec2f(0.0), size - 1.0)), 0).xy;
}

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

// Colormap coordinate that puts 0 and 1 on the centers of the first and last
// of the 256 entries, so the full range of the map is reachable exactly.
fn lut_coord(x: f32) -> f32 {
    return (x * 255.0 + 0.5) / 256.0;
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

// Page-table entry of tile `tc`, or 0 if it isn't resident at the displayed t.
// page_table.rs has the layout. This runs a lot, so there are no integer divisions: GPUs
// take long for those.
fn page_entry(tc: vec3u, lod: i32) -> vec4u {
    let grid = vt.lods[lod].grid_dims;
    let linear = (tc.z * grid.y + tc.y) * grid.x + tc.x;
    let width = vt.page_table_width; // a power of two
    let texel = vec2u(linear & (width - 1u), linear >> firstTrailingBit(width));
    let entry = textureLoad(page_table, texel, lod, 0);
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
