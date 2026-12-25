// Virtual-texture tile shader
//
// Accepts a slice-plane intersection polygon (same TileVertex layout as tile.wgsl).
// The vertex `texcoord` carries the volume UV in [0,1]^3 (computed by
// compute_plane_aabb_intersection against the full-volume AABB).
//
// The fragment shader walks the LOD chain via the page table starting at the
// CPU-computed target_lod, falling back to coarser (then finer) as needed.
//
// Bind groups:
//   0 — camera (same as tile.wgsl)
//   1 — atlas[0..=3], page_table, vt_uniforms
//   2 — colormap LUT (same as tile.wgsl)

// ── Group 0: camera ──────────────────────────────────────────────────────────

struct CameraUniforms {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniforms;

// ── Group 1: virtual texture resources ───────────────────────────────────────
//
// 4 atlas textures always bound; the shader's switch on atlas_id picks the
// right one per fragment. Unused atlas slots are 1×1×1 dummies on the CPU
// side. See volume_raymarch.wgsl for the multi-atlas rationale.

@group(1) @binding(0) var atlas0: texture_3d<f32>;
@group(1) @binding(1) var atlas1: texture_3d<f32>;
@group(1) @binding(2) var atlas2: texture_3d<f32>;
@group(1) @binding(3) var atlas3: texture_3d<f32>;
@group(1) @binding(5) var page_table: texture_2d_array<u32>;

// Exact texel fetch: `texel` is an integer position in the atlas texture.
fn load_atlas(atlas_id: u32, texel: vec3u) -> vec4f {
    switch atlas_id {
        case 1u: { return textureLoad(atlas1, texel, 0); }
        case 2u: { return textureLoad(atlas2, texel, 0); }
        case 3u: { return textureLoad(atlas3, texel, 0); }
        default: { return textureLoad(atlas0, texel, 0); }
    }
}

struct VTLodInfo {
    // Number of tiles (ceil) in (x, y, z) at this LOD — used for page-table index.
    grid_dims: vec3<u32>,
    _pad: u32,
    // Extent of one tile in volume UV.
    tile_scale: vec3<f32>,
    _pad2: f32,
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
    atlas_cols: u32,
    atlas_rows: u32,
    // UV advance per tile: 1/atlas_cols, 1/atlas_rows, 1/atlas_layers.
    atlas_tile_pitch_x: f32,
    atlas_tile_pitch_y: f32,
    atlas_tile_pitch_z: f32,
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
    // 1: blend neighboring voxels instead of showing the nearest one.
    interpolate: u32,
    clip_count: u32,
    // Only used by volumes.
    apron: u32,
    filterable: u32,
    lods: array<VTLodInfo, 16>,
    // The visible side of plane i is where dot(xyz, uv) + w >= 0.
    clip_planes: array<vec4<f32>, 8>,
}

@group(1) @binding(6)
var<uniform> vt: VTUniforms;

// ── Group 2: colormap LUT ────────────────────────────────────────────────────

// 2D 256×1 — see volume_raymarch.wgsl for the naga GL 1D-Rgba8Unorm bug.
@group(2) @binding(0)
var colormap: texture_2d<f32>;

@group(2) @binding(1)
var colormap_sampler: sampler;

// ── Vertex stage ─────────────────────────────────────────────────────────────

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) texcoord: vec3<f32>,   // volume UV in [0,1]^3
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) vol_uv: vec3<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4f(input.position, 1.0);
    out.vol_uv = input.texcoord;
    return out;
}

// ── Fragment stage ────────────────────────────────────────────────────────────

// Manual linear→sRGB encoding for linear-format surfaces (Bgra8Unorm).
// Used when the GPU does not apply the conversion automatically (srgb_encode == 1).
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
fn encode_output(c: vec4f) -> vec4f {
    if vt.display_colors != 0u { return c; }
    return encode_srgb(c);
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

// Page-table entry of tile `tc`, or 0 if it isn't resident at the displayed t.
fn page_entry(tc: vec3u, lod: i32) -> u32 {
    let grid = vt.lods[lod].grid_dims;
    let linear = tc.z * grid.y * grid.x + tc.y * grid.x + tc.x;
    let pt_x = i32(linear % vt.page_table_width);
    let pt_y = i32(linear / vt.page_table_width);
    let entry = textureLoad(page_table, vec2i(pt_x, pt_y), lod, 0).r;
    // bit 31 = resident; 29-30 = atlas_id (2 bits); 16-28 = t (13 bits); 0-15 = slot.
    let resident = (entry >> 31u) & 1u;
    let slot_t   = (entry >> 16u) & 0x1FFFu;
    if resident == 0u || slot_t != vt.desired_t { return 0u; }
    return entry;
}

// Contents of a voxel, given the page-table entry of its tile and its position in it.
fn load_voxel(entry: u32, in_tile: vec3u) -> vec4f {
    let atlas_id = (entry >> 29u) & 0x3u;
    let slot = entry & 0xFFFFu;
    let slot_pos = vec3u(slot % vt.atlas_cols,
                         (slot / vt.atlas_cols) % vt.atlas_rows,
                         slot / (vt.atlas_cols * vt.atlas_rows));
    // Every slot has LOD 0's tile dimensions.
    return load_atlas(atlas_id, slot_pos * vt.lods[0].tile_dims + in_tile);
}

struct Sample {
    texel: vec4f,
    // -1 if nothing is resident.
    lod: i32,
}

// Look up one LOD.
fn try_lod(vol_uv: vec3f, lod: i32) -> Sample {
    let info = vt.lods[lod];
    let voxel = min(vec3u(max(vol_uv, vec3f(0.0)) * info.uv_to_voxel), info.volume_dims - vec3u(1u));
    let tc = voxel / info.tile_dims;
    let entry = page_entry(tc, lod);
    if entry == 0u { return Sample(vec4f(0.0), -1); }
    return Sample(load_voxel(entry, voxel - tc * info.tile_dims), lod);
}

// Walk the page table to find the best resident LOD for this fragment.
//
// Strategy:
//   1. Start at the CPU-computed target_lod (which respects lod_bias and camera distance).
//   2. Walk coarser (target_lod+1, target_lod+2, …) — normal fallback while loading.
//   3. If still nothing, walk finer (target_lod-1, … 0) — use stale fine data rather
//      than showing black during initial load.
fn sample_vvt(vol_uv: vec3f) -> Sample {
    let ideal_lod = i32(vt.target_lod);
    let max_lod = i32(vt.lod_count) - 1;

    // Pass 1: ideal_lod → coarsest (preferred direction)
    for (var lod = ideal_lod; lod <= max_lod; lod++) {
        let r = try_lod(vol_uv, lod);
        if r.lod >= 0 { return r; }
    }
    // Pass 2: finer than ideal (fallback — tile is too detailed but beats black)
    for (var lod = ideal_lod - 1; lod >= 0; lod--) {
        let r = try_lod(vol_uv, lod);
        if r.lod >= 0 { return r; }
    }
    return Sample(vec4f(0.0), -1);
}

// What to blend for a voxel: a premultiplied color in Rgba mode, and just the value,
// in x, otherwise.
fn decode(texel: vec4f) -> vec4f {
    if vt.color_mode != 3u { return vec4f(texel.r, 0.0, 0.0, 0.0); }
    return vec4f(texel.rgb * texel.a, texel.a);
}

// Position in the colormap of a value.
fn normalised(value: f32) -> f32 {
    return clamp((value - vt.contrast_min) / (vt.contrast_max - vt.contrast_min), 0.0, 1.0);
}
fn sample_colormap(position: f32) -> vec4f {
    return textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(position), 0.5), 0.0);
}

// Trilinear blend of the voxels of `lod` around `vol_uv`. Tiles have no borders
// in the atlas, so each voxel is looked up. The ones that aren't resident are
// left out; `fallback` is for when none is.
fn sample_linear(vol_uv: vec3f, lod: i32, fallback: vec4f) -> vec4f {
    let info = vt.lods[lod];
    let last = info.volume_dims - vec3u(1u);
    let p = clamp(vol_uv * info.uv_to_voxel - 0.5, vec3f(0.0), vec3f(last));
    let low = vec3u(p);
    let high = min(low + vec3u(1u), last);
    let fraction = p - vec3f(low);
    let low_tile = low / info.tile_dims;
    let low_entry = page_entry(low_tile, lod);

    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let up = vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u);
        let w = select(1.0 - fraction, fraction, up);
        let weight = w.x * w.y * w.z;
        if weight <= 0.0 { continue; }
        let voxel = select(low, high, up);
        let tile = voxel / info.tile_dims;
        var entry = low_entry;
        if any(tile != low_tile) { entry = page_entry(tile, lod); }
        if entry == 0u { continue; }
        sum += weight * decode(load_voxel(entry, voxel - tile * info.tile_dims));
        total += weight;
    }
    if total <= 0.0 { return fallback; }
    return sum / total;
}

// Hash an integer label ID to a stable coordinate in [0, 1), used as the
// colormap lookup for LabelHash mode. PCG-style bit mixing: adjacent IDs land
// far apart so neighbouring segments get distinct colors. `seed` reshuffles.
fn hash01(id: u32, seed: u32) -> f32 {
    var h = id * 747796405u + seed * 2891336453u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h) * (1.0 / 4294967296.0);
}

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    for (var i = 0u; i < vt.clip_count; i++) {
        if dot(vt.clip_planes[i].xyz, input.vol_uv) + vt.clip_planes[i].w < 0.0 { discard; }
    }

    let result  = sample_vvt(input.vol_uv);
    let raw     = result.texel.r;
    let lod_idx = result.lod;   // -1 if nothing resident

    // LabelHash: raw is an integer segmentation ID (exact in f16 up to 2048).
    // ID 0 is transparent background (also covers the not-resident case, where
    // raw == 0), so loading holes and background read through to layers below.
    if vt.color_mode == 1u {
        let id = u32(round(max(raw, 0.0)));
        if id == 0u {
            return vec4f(0.0, 0.0, 0.0, 0.0);
        }
        let coord = hash01(id, bitcast<u32>(vt.label_seed));
        let lcolor = textureSampleLevel(colormap, colormap_sampler, vec2f(coord, 0.5), 0.0);
        let a = vt.opacity;
        return vec4f(encode_output(vec4f(lcolor.rgb * a, 1.0)).rgb, a);
    }

    // LabelTable: raw is an index into the colormap; alpha 0 is background.
    if vt.color_mode == 2u {
        if lod_idx < 0 { return vec4f(0.0); }
        let lcolor = lookup_label(u32(round(max(raw, 0.0))));
        let a = lcolor.a * vt.opacity;
        return vec4f(encode_output(vec4f(lcolor.rgb * a, 1.0)).rgb, a);
    }

    // Labels are done; the other modes can blend neighboring voxels.
    var value = vec4f(0.0);
    if lod_idx >= 0 {
        value = decode(result.texel);
        if vt.interpolate != 0u { value = sample_linear(input.vol_uv, lod_idx, value); }
    }

    // Rgba: each channel goes through the contrast limits, and through that channel of
    // the colormap. Colors are display values, so there's nothing to encode.
    if vt.color_mode == 3u {
        if value.a <= 0.0 { return vec4f(0.0); }
        let rgb = value.rgb / value.a;
        let mapped = vec3f(sample_colormap(normalised(rgb.r)).r,
                           sample_colormap(normalised(rgb.g)).g,
                           sample_colormap(normalised(rgb.b)).b);
        return vec4f(mapped * value.a, value.a) * vt.opacity;
    }

    // Nothing resident here yet: leave the pixel alone (debug mode tints it).
    if lod_idx < 0 && vt.debug_mode == 0u { return vec4f(0.0); }

    let adjusted = normalised(value.x);
    let color    = sample_colormap(adjusted);

    var out: vec4f;
    if vt.debug_mode != 0u {
        // Compute LOD tint: green (LOD 0) → yellow → red (coarsest).
        // lod_t = 0 at LOD 0, 1 at the coarsest loaded LOD.
        let max_lod = f32(vt.lod_count) - 1.0;
        let lod_t   = select(0.5, f32(lod_idx) / max(max_lod, 1.0), lod_idx >= 0);
        let tint    = vec3f(clamp(lod_t * 2.0, 0.0, 1.0),
                            clamp(2.0 - lod_t * 2.0, 0.0, 1.0),
                            select(0.0, 1.0, lod_idx < 0));  // blue if not found
        // Show image data through the tint: tint provides hue, image provides brightness.
        out = vec4f(tint * (0.3 + 0.7 * adjusted), 1.0);
    } else {
        out = color;
    }

    // Premultiplied output (one convention for both Normal and Additive blend),
    // scaled by per-visual opacity. Premultiply rgb in linear space and encode;
    // scale alpha separately (alpha is not sRGB-encoded).
    let a = out.a * vt.opacity;
    let premul_rgb = encode_output(vec4f(out.rgb * out.a * vt.opacity, 1.0)).rgb;
    return vec4f(premul_rgb, a);
}
