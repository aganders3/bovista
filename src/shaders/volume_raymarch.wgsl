// Volume ray-marching shader
//
// Renders a volume by marching rays through the AABB. The bounding box back faces
// are rasterised; each fragment reconstructs its ray from camera_pos → world_pos,
// does an AABB slab test to find the entry/exit points, then marches forward.
//
// Tile data is looked up via the same virtual-texture page table as the slice shader.
// try_lod / sample_vvt are duplicated verbatim from virtual_tile.wgsl.
//
// Bind groups:
//   0 — camera (view_proj matrix; shared with all other visuals)
//   1 — atlas[0..=3], page_table, vt_uniforms, vol_uniforms
//   2 — colormap, colormap_sampler
//
// Multiple fragment entry points, one render pipeline per mode:
//   fs_translucent    — front-to-back alpha compositing (Beer-Lambert, default).
//                       Also hosts debug modes 1/2/3 via vol.debug_mode.
//   fs_mip            — Maximum Intensity Projection (attenuation = 0 degenerates
//                       to plain MIP; vol.attenuation > 0 weights near-camera).
//   fs_minip          — Minimum Intensity Projection.
//   fs_average        — Mean intensity along the ray.
//   fs_iso            — First-hit isosurface with Phong shading and a sub-voxel
//                       bisection refinement against the smooth (manual trilinear)
//                       field; gradient stencil sized to the resident LOD.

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
    atlas_tile_pitch_x: f32,
    atlas_tile_pitch_y: f32,
    atlas_tile_pitch_z: f32,
    lod_count: u32,
    contrast_min: f32,
    contrast_max: f32,
    debug_mode: u32,
    page_table_width: u32,
    target_lod: u32,
    desired_t: u32,
    // Mirror of the Rust VTUniforms: opacity + color_mode + label_seed + 1 pad
    // keep `lods` 16-byte aligned. color_mode/label_seed are used by
    // fs_label_iso only.
    opacity: f32,
    color_mode: u32,
    label_seed: f32,
    // 0: colormap is linear light, encode on output. 1: display values.
    display_colors: u32,
    lods: array<VTLodInfo, 16>,
}

struct VolumeUniforms {
    vol_min: vec3<f32>,
    /// Step size in LOD-0 voxels (1.0 = one LOD-0 voxel per step at fine regions).
    /// At coarser LODs the advance scales up proportionally, so a value of 1 always samples
    /// once per equivalent voxel regardless of which LOD is resident at a given position.
    relative_step_size: f32,
    vol_max: vec3<f32>,
    /// Global extinction coefficient (opacity per world-space unit).
    /// Adjust together with colormap alpha to control volume density.
    density_scale: f32,
    camera_pos: vec3<f32>,
    /// Stop accumulating once alpha exceeds this (front-to-back early exit).
    /// 0.95 is a good default; lower saves steps in dense regions, higher is more accurate.
    early_exit_alpha: f32,
    /// Full-volume voxel dimensions at LOD 0 (x, y, z).
    lod0_dims: vec3<u32>,
    /// 0=normal DVR, 1=LOD tint + tile wireframe, 2=atlas direct,
    /// 3=step heatmap. Only honoured by fs_translucent.
    debug_mode: u32,
    /// Isosurface threshold in contrast-normalised raw units (0..1). fs_iso.
    iso_threshold: f32,
    /// Attenuated-MIP falloff per accumulated normalised density. fs_mip.
    attenuation: f32,
    /// Per-visual opacity multiplier in [0, 1], applied to the final output.
    opacity: f32,
    /// 1 = orthographic: rays run along view_dir instead of from camera_pos.
    orthographic: u32,
    /// View direction (unit length). Like vol_min/vol_max and camera_pos, in
    /// the volume's local space, where all of the ray marching happens.
    view_dir: vec3<f32>,
    /// fs_iso: 0 = white surface, 1 = colormap at the surface's value.
    iso_colormap: u32,
    /// Local → world transform.
    model: mat4x4<f32>,
}

// ── Group 0: camera ──────────────────────────────────────────────────────────

struct CameraUniforms {
    view_proj: mat4x4<f32>,
}

@group(0) @binding(0) var<uniform> camera: CameraUniforms;

// ── Group 1: virtual texture resources + volume state ────────────────────────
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
@group(1) @binding(6) var<uniform> vt: VTUniforms;
@group(1) @binding(7) var<uniform> vol: VolumeUniforms;

// Exact texel fetch: `texel` is an integer position in the atlas texture.
fn load_atlas(atlas_id: u32, texel: vec3u) -> f32 {
    switch atlas_id {
        case 1u: { return textureLoad(atlas1, texel, 0).r; }
        case 2u: { return textureLoad(atlas2, texel, 0).r; }
        case 3u: { return textureLoad(atlas3, texel, 0).r; }
        default: { return textureLoad(atlas0, texel, 0).r; }
    }
}

// ── Group 2: colormap LUT ────────────────────────────────────────────────────

// 2D 256×1 instead of 1D 256 — works around a naga GLSL bug where 1D
// Rgba8Unorm textures sampled on NVIDIA GL 4.6 zero out the RGB channels
// (alpha is preserved).
@group(2) @binding(0) var colormap: texture_2d<f32>;
@group(2) @binding(1) var colormap_sampler: sampler;

// ── Vertex stage ──────────────────────────────────────────────────────────────

struct VertexInput {
    @location(0) position: vec3<f32>,
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) local_pos: vec3<f32>,
}

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let local = vol.vol_min + in.position * (vol.vol_max - vol.vol_min);
    out.clip_position = camera.view_proj * (vol.model * vec4f(local, 1.0));
    out.local_pos = local;
    return out;
}

// ── sRGB encoding (for linear-format surfaces) ────────────────────────────────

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

// ── Page-table sampling (mirrored from virtual_tile.wgsl) ─────────────────────

fn try_lod(vol_uv: vec3f, lod: i32) -> vec2f {
    let info = vt.lods[lod];
    let grid = info.grid_dims;
    let voxel = min(vec3u(max(vol_uv, vec3f(0.0)) * info.uv_to_voxel), info.volume_dims - vec3u(1u));
    let tc = voxel / info.tile_dims;
    let linear = tc.z * grid.y * grid.x + tc.y * grid.x + tc.x;
    let pt_x = i32(linear % vt.page_table_width);
    let pt_y = i32(linear / vt.page_table_width);
    let entry = textureLoad(page_table, vec2i(pt_x, pt_y), lod, 0).r;
    // bit 31 = resident; 29-30 = atlas_id (2 bits); 16-28 = t (13 bits); 0-15 = slot.
    // Not-resident OR wrong-t → tell caller to walk to another LOD.
    let resident = (entry >> 31u) & 1u;
    let atlas_id = (entry >> 29u) & 0x3u;
    let slot_t   = (entry >> 16u) & 0x1FFFu;
    if resident == 0u || slot_t != vt.desired_t { return vec2f(0.0, -1.0); }
    let slot = entry & 0xFFFFu;
    let slot_pos = vec3u(slot % vt.atlas_cols,
                         (slot / vt.atlas_cols) % vt.atlas_rows,
                         slot / (vt.atlas_cols * vt.atlas_rows));

    // Every slot has LOD 0's tile dimensions.
    let texel = slot_pos * vt.lods[0].tile_dims + (voxel - tc * info.tile_dims);
    return vec2f(load_atlas(atlas_id, texel), f32(lod));
}

fn sample_vvt(vol_uv: vec3f) -> vec2f {
    let ideal_lod = i32(vt.target_lod);
    let max_lod   = i32(vt.lod_count) - 1;

    for (var lod = ideal_lod; lod <= max_lod; lod++) {
        let r = try_lod(vol_uv, lod);
        if r.y >= 0.0 { return r; }
    }
    for (var lod = ideal_lod - 1; lod >= 0; lod--) {
        let r = try_lod(vol_uv, lod);
        if r.y >= 0.0 { return r; }
    }
    return vec2f(0.0, -1.0);
}

// ── Shared ray-setup helpers ──────────────────────────────────────────────────

struct RaySetup {
    /// Where the ray enters the volume.
    t_enter: f32,
    /// First sample: half a step in, so that samples of an axis-aligned ray
    /// fall in the middle of each voxel, where rounding can't skip one.
    t_start: f32,
    t_exit: f32,
    ray_origin: vec3f,
    ray_dir: vec3f,
    vol_extent: vec3f,
    step_size: f32,
    inv_tile0_scale_x: f32,
    hit: bool,
}

fn setup_ray(exit_pos: vec3f) -> RaySetup {
    var s: RaySetup;
    if vol.orthographic != 0u {
        // Parallel rays: start far enough back to be outside the box.
        s.ray_dir    = vol.view_dir;
        s.ray_origin = exit_pos - vol.view_dir * 2.0 * length(vol.vol_max - vol.vol_min);
    } else {
        s.ray_origin = vol.camera_pos;
        s.ray_dir    = normalize(exit_pos - vol.camera_pos);
    }

    // Shader compilers may assume there are no infinities or NaNs, so keep
    // axis-aligned rays from dividing by zero: a garbage t_exit never ends.
    let inv_dir = 1.0 / select(s.ray_dir, vec3f(1e-9), abs(s.ray_dir) < vec3f(1e-9));
    let t_min_v = (vol.vol_min - s.ray_origin) * inv_dir;
    let t_max_v = (vol.vol_max - s.ray_origin) * inv_dir;
    let t1 = min(t_min_v, t_max_v);
    let t2 = max(t_min_v, t_max_v);
    let t_enter = max(max(t1.x, t1.y), t1.z);
    let t_exit  = min(min(t2.x, t2.y), t2.z);

    s.hit = t_exit > max(t_enter, 0.0);
    s.t_enter = max(t_enter, 0.0);
    s.t_exit  = t_exit;
    s.vol_extent = vol.vol_max - vol.vol_min;

    let voxel_world = s.vol_extent / vec3f(vol.lod0_dims);
    // At least a few float increments, so that t advances however far away
    // the camera is.
    s.step_size = max(vol.relative_step_size / length(s.ray_dir / voxel_world), t_exit * 5e-7);
    s.t_start = s.t_enter + 0.5 * min(s.step_size, s.t_exit - s.t_enter);
    s.inv_tile0_scale_x = 1.0 / vt.lods[0].tile_scale.x;
    return s;
}

// World-space advance for the next step. Resident tiles → step_size scaled to
// the current LOD; unresident regions → jump to the next *ideal-LOD* tile
// boundary so we skip the gap without crawling voxel-by-voxel.
//
// This must be the ideal-LOD tile, NOT the coarsest: tiles stream in at (and
// around) the ideal LOD, so a coarsest-tile jump would leap a span that may
// contain a *loaded* finer tile behind the unresident point — stepping over it
// entirely. The ray then comes up empty and the region renders black, looking
// like the unloaded near tile "occludes" the loaded one behind it. Jumping by
// the ideal tile is the largest stride that can't skip a loaded tile.
fn compute_advance(lod_f: f32, step_size: f32, vol_uv: vec3f, ray_dir: vec3f,
                   vol_extent: vec3f, inv_tile0_scale_x: f32) -> f32 {
    if lod_f >= 0.0 {
        let lod_i = i32(lod_f);
        return step_size * vt.lods[lod_i].tile_scale.x * inv_tile0_scale_x;
    }
    let step_scale = vt.lods[vt.target_lod].tile_scale;
    let duv_dt = ray_dir / vol_extent;
    let tile_idx  = floor(vol_uv / step_scale);
    let next_uv   = select(tile_idx, tile_idx + 1.0, duv_dt > vec3f(0.0)) * step_scale;
    let dt_to_bound = select(
        vec3f(1e9),
        (next_uv - vol_uv) / duv_dt,
        abs(duv_dt) > vec3f(1e-7)
    );
    return max(min(dt_to_bound.x, min(dt_to_bound.y, dt_to_bound.z)), step_size);
}

fn contrast_normalise(raw: f32) -> f32 {
    return clamp((raw - vt.contrast_min) / (vt.contrast_max - vt.contrast_min), 0.0, 1.0);
}

fn sample_colormap(adjusted: f32) -> vec4f {
    return textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(adjusted), 0.5), 0.0);
}

// ── Mode: translucent (also hosts debug modes 1/2/3) ─────────────────────────

@fragment
fn fs_translucent(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; }

    var accum_color = vec3f(0.0);
    var accum_alpha = 0.0;
    var step_count  = 0u;
    var t = s.t_start;

    loop {
        if t >= s.t_exit || accum_alpha >= vol.early_exit_alpha { break; }
        step_count += 1u;

        let world_p = s.ray_origin + s.ray_dir * t;
        let vol_uv  = clamp((world_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));

        // Mode 2: atlas direct — bypass page table, sample atlas 0 directly.
        if vol.debug_mode == 2u {
            let atlas_dims = textureDimensions(atlas0);
            let raw      = load_atlas(0u, min(vec3u(vol_uv * vec3f(atlas_dims)), atlas_dims - vec3u(1u)));
            let adjusted = contrast_normalise(raw);
            if adjusted > 0.01 {
                let cs         = sample_colormap(adjusted);
                let extinction = cs.a * vol.density_scale * s.step_size;
                let alpha      = 1.0 - exp(-extinction);
                accum_color += (1.0 - accum_alpha) * alpha * cs.rgb;
                accum_alpha += (1.0 - accum_alpha) * alpha;
            }
            t += s.step_size;
            continue;
        }

        let result  = sample_vvt(vol_uv);
        let raw     = result.x;
        let lod_f   = result.y;
        let advance = compute_advance(lod_f, s.step_size, vol_uv, s.ray_dir,
                                       s.vol_extent, s.inv_tile0_scale_x);

        if vol.debug_mode == 1u {
            // Mode 1: LOD tinting.
            let adjusted = contrast_normalise(raw);
            if lod_f < 0.0 {
                let extinction = 0.04 * vol.density_scale * advance;
                let alpha = 1.0 - exp(-extinction);
                accum_color += (1.0 - accum_alpha) * alpha * vec3f(0.2, 0.2, 1.0);
                accum_alpha += (1.0 - accum_alpha) * alpha;
            } else {
                let max_lod = f32(vt.lod_count) - 1.0;
                let lod_t   = lod_f / max(max_lod, 1.0);
                let tint    = vec3f(
                    clamp(lod_t * 2.0, 0.0, 1.0),
                    clamp(2.0 - lod_t * 2.0, 0.0, 1.0),
                    0.0,
                );
                if adjusted > 0.01 {
                    let cs         = sample_colormap(adjusted);
                    let extinction = cs.a * vol.density_scale * advance;
                    let alpha      = 1.0 - exp(-extinction);
                    accum_color += (1.0 - accum_alpha) * alpha * tint;
                    accum_alpha += (1.0 - accum_alpha) * alpha;
                }
            }
        } else {
            // Mode 0: normal DVR (Beer-Lambert).
            let adjusted = contrast_normalise(raw);
            if adjusted > 0.01 {
                let cs         = sample_colormap(adjusted);
                let extinction = cs.a * vol.density_scale * advance;
                let alpha      = 1.0 - exp(-extinction);
                accum_color += (1.0 - accum_alpha) * alpha * cs.rgb;
                accum_alpha += (1.0 - accum_alpha) * alpha;
            }
        }

        t += advance;
    }

    if vol.debug_mode == 3u {
        // Step-count heatmap, normalised against the largest LOD-0 dim.
        let max_dim = f32(max(vol.lod0_dims.x, max(vol.lod0_dims.y, vol.lod0_dims.z)));
        let s_norm = clamp(f32(step_count) / max_dim, 0.0, 1.0);
        let heat = vec3f(
            clamp(s_norm * 2.0 - 1.0, 0.0, 1.0),
            clamp(1.0 - abs(s_norm * 2.0 - 1.0), 0.0, 1.0),
            clamp(1.0 - s_norm * 2.0, 0.0, 1.0),
        );
        return vec4f(heat * vol.opacity, vol.opacity);
    }

    // accum_color is already premultiplied; scale both by per-visual opacity.
    return encode_output(vec4f(accum_color * vol.opacity, accum_alpha * vol.opacity));
}

// ── Mode: attenuated MIP ─────────────────────────────────────────────────────
// vispy-style attenuated MIP. Attenuation is driven by accumulated *contrast-
// normalised density*, not by raw ray distance — so empty regions don't burn
// through the attenuation budget. attenuation = 0 degenerates to plain MIP.

@fragment
fn fs_mip(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; }

    let ray_len        = max(s.t_exit - s.t_start, 1e-9);
    let inv_ray_len    = 1.0 / ray_len;
    let inv_clim_range = 1.0 / max(vt.contrast_max - vt.contrast_min, 1e-9);

    var maxval = -1.0e30;  // raw values may be negative
    var sumval = 0.0;
    var t = s.t_start;

    loop {
        if t >= s.t_exit { break; }
        let world_p = s.ray_origin + s.ray_dir * t;
        let vol_uv  = clamp((world_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let result  = sample_vvt(vol_uv);
        let raw     = result.x;
        let lod_f   = result.y;
        let advance = compute_advance(lod_f, s.step_size, vol_uv, s.ray_dir,
                                       s.vol_extent, s.inv_tile0_scale_x);

        if lod_f >= 0.0 {
            let norm = clamp((raw - vt.contrast_min) * inv_clim_range, 0.0, 1.0);
            sumval += (advance * inv_ray_len) * norm;
            let scale = exp(-vol.attenuation * sumval);

            // Future samples can't beat this — attenuation only grows.
            if maxval > vt.contrast_max * scale { break; }

            let attenuated = raw * scale;
            if attenuated > maxval {
                maxval = attenuated;
            }
        }
        t += advance;
    }

    // Rays that never rise above the contrast floor show whatever is behind the
    // volume instead of painting an opaque box.
    if maxval <= vt.contrast_min { discard; }
    let cs = sample_colormap(contrast_normalise(maxval));
    return encode_output(vec4f(cs.rgb * vol.opacity, vol.opacity));
}

// ── Mode: minIP ──────────────────────────────────────────────────────────────

@fragment
fn fs_minip(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; }

    var min_val = 1.0e30;
    var any_hit = false;
    var t = s.t_start;

    loop {
        if t >= s.t_exit { break; }
        let world_p = s.ray_origin + s.ray_dir * t;
        let vol_uv  = clamp((world_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let result  = sample_vvt(vol_uv);
        let raw     = result.x;
        let lod_f   = result.y;
        let advance = compute_advance(lod_f, s.step_size, vol_uv, s.ray_dir,
                                       s.vol_extent, s.inv_tile0_scale_x);

        if lod_f >= 0.0 {
            if raw < min_val { min_val = raw; any_hit = true; }
        }
        t += advance;
    }

    // Like MIP: rays that never drop below the contrast ceiling show nothing.
    if !any_hit || min_val >= vt.contrast_max { discard; }
    let cs = sample_colormap(contrast_normalise(min_val));
    return encode_output(vec4f(cs.rgb * vol.opacity, vol.opacity));
}

// ── Mode: average ────────────────────────────────────────────────────────────

@fragment
fn fs_average(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; }

    var sum = 0.0;
    var n   = 0u;
    var t = s.t_start;

    loop {
        if t >= s.t_exit { break; }
        let world_p = s.ray_origin + s.ray_dir * t;
        let vol_uv  = clamp((world_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let result  = sample_vvt(vol_uv);
        let raw     = result.x;
        let lod_f   = result.y;
        let advance = compute_advance(lod_f, s.step_size, vol_uv, s.ray_dir,
                                       s.vol_extent, s.inv_tile0_scale_x);

        if lod_f >= 0.0 {
            sum += raw;
            n += 1u;
        }
        t += advance;
    }

    if n == 0u { discard; }
    let mean = sum / f32(n);
    let cs = sample_colormap(contrast_normalise(mean));
    return encode_output(vec4f(cs.rgb * vol.opacity, vol.opacity));
}

// ── Mode: isosurface ─────────────────────────────────────────────────────────
// Coarse Nearest ray-march to first sample above threshold, then a short
// bisection to refine where in the last step the surface lies, then estimate
// the normal via a 3³ Sobel-Feldman kernel.

fn sample_adjusted(vol_uv: vec3f) -> f32 {
    let r = sample_vvt(vol_uv);
    if r.y < 0.0 { return 0.0; }
    return contrast_normalise(r.x);
}

/// Voxel size at LOD `lod_i`, in vol_uv units.
fn lod_voxel_size_uv(lod_i: i32) -> vec3f {
    let ratio = vt.lods[lod_i].tile_scale / vt.lods[0].tile_scale;
    return ratio / vec3f(vol.lod0_dims);
}

/// 3D Sobel-Feldman gradient. 26 weighted neighbours (center skipped because
/// all three of its directional weights are zero). Per-axis Sobel weights:
///   on-axis      (j == 0 && k == 0): 4
///   face-adjacent (j == 0 || k == 0): 2
///   corner       (otherwise):         1
/// multiplied by -i / -j / -k for the directional sign. Much smoother normal
/// than a 6-tap central-difference stencil — at the cost of ~4× page-table
/// walks per hit pixel, but still ~3× cheaper than the previous manual-
/// trilinear approach. Ported from napari's `calculateGradient` GLSL.
fn sobel_gradient(loc: vec3f, step: vec3f) -> vec3f {
    var G = vec3f(0.0);
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            for (var k = -1; k <= 1; k++) {
                if (i == 0 && j == 0 && k == 0) { continue; }
                let sample_loc = loc + vec3f(f32(i), f32(j), f32(k)) * step;
                let val = sample_adjusted(sample_loc);
                let on_axis_x = f32(j == 0 && k == 0);
                let face_x    = f32(j == 0 || k == 0);
                let wx = f32(-i) * (1.0 + face_x + 2.0 * on_axis_x);
                let on_axis_y = f32(i == 0 && k == 0);
                let face_y    = f32(i == 0 || k == 0);
                let wy = f32(-j) * (1.0 + face_y + 2.0 * on_axis_y);
                let on_axis_z = f32(i == 0 && j == 0);
                let face_z    = f32(i == 0 || j == 0);
                let wz = f32(-k) * (1.0 + face_z + 2.0 * on_axis_z);
                G += val * vec3f(wx, wy, wz);
            }
        }
    }
    return G;
}

@fragment
fn fs_iso(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; }

    var t = s.t_start;
    var t_prev = s.t_enter;
    var hit_t = -1.0;

    loop {
        if t >= s.t_exit { break; }
        let world_p = s.ray_origin + s.ray_dir * t;
        let vol_uv  = clamp((world_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let result  = sample_vvt(vol_uv);
        let raw     = result.x;
        let lod_f   = result.y;
        let advance = compute_advance(lod_f, s.step_size, vol_uv, s.ray_dir,
                                       s.vol_extent, s.inv_tile0_scale_x);

        if lod_f >= 0.0 {
            let adjusted = contrast_normalise(raw);
            if adjusted >= vol.iso_threshold {
                hit_t = t;
                break;
            }
            t_prev = t;
        }
        t += advance;
    }

    if hit_t < 0.0 { discard; }

    // Bisection refining the surface t-position. Nearest sampling means we
    // converge to the voxel boundary where the value crosses the threshold,
    // not the smooth iso-crossing — at orbit distance the stair-stepping is
    // invisible and we avoid 8 page-table walks per probe. 3 halvings = 1/8
    // of the coarse step, which at step_size = 1 LOD-0 voxel is well below
    // the visible pixel.
    var lo = t_prev;
    var hi = hit_t;
    for (var i = 0; i < 3; i++) {
        let mid = 0.5 * (lo + hi);
        let p   = s.ray_origin + s.ray_dir * mid;
        let uv  = clamp((p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let a   = sample_adjusted(uv);
        if a >= vol.iso_threshold { hi = mid; } else { lo = mid; }
    }
    let surface_t  = hi;
    let surface_p  = s.ray_origin + s.ray_dir * surface_t;
    let surface_uv = clamp((surface_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));

    // Sobel-3³ gradient sampled at one voxel of the resident LOD per step.
    // The 3³ stencil smooths over a 3-voxel neighbourhood — much cleaner
    // normal than a 6-tap central difference at Nearest sampling, with a
    // 4× walk-count increase that we can afford after dropping manual
    // trilinear.
    //
    // sobel_gradient uses napari's `-i` formulation, so the result IS the
    // outward-pointing normal (= −∇f, pointing from high-density interior
    // toward low-density exterior) — used directly without another flip.
    let surface_center = sample_vvt(surface_uv);
    let lod_i = max(i32(surface_center.y), 0);
    let voxel = lod_voxel_size_uv(lod_i);
    let grad = sobel_gradient(surface_uv, voxel);
    let glen = length(grad);
    let normal = select(vec3f(0.0, 0.0, 1.0), grad / glen, glen > 1e-6);

    // Phong: headlight + ambient.
    let view = -s.ray_dir;
    let light = view;
    let ndotl = max(dot(normal, light), 0.0);
    let refl  = reflect(-light, normal);
    let spec  = pow(max(dot(refl, view), 0.0), 32.0);

    // White unless asked to tint the surface by its value, which is at least
    // the threshold.
    var base = vec3f(1.0);
    if vol.iso_colormap != 0u {
        base = sample_colormap(contrast_normalise(surface_center.x)).rgb;
    }
    let ambient  = 0.2 * base;
    let diffuse  = 0.7 * ndotl * base;
    let specular = 0.3 * spec * vec3f(1.0);
    return encode_output(vec4f((ambient + diffuse + specular) * vol.opacity, vol.opacity));
}

// ── Mode: label isosurface ───────────────────────────────────────────────────
// First-hit surface of a segmentation, colored per label. Identical march to
// fs_iso but: the surface is "any nonzero label" (not a contrast threshold),
// the normal comes from the *binary foreground mask* (the raw ID field has no
// meaningful gradient across categories), and the surface color is a hash of
// the hit label's ID into the categorical colormap.

// Integer label ID → stable coordinate in [0, 1) (mirror of virtual_tile.wgsl).
fn hash01(id: u32, seed: u32) -> f32 {
    var h = id * 747796405u + seed * 2891336453u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    h = (h >> 22u) ^ h;
    return f32(h) * (1.0 / 4294967296.0);
}

// Whether a raw value is part of a segment: any nonzero label, or with a label
// table, any label whose color isn't fully transparent.
fn is_label(raw: f32) -> bool {
    if vt.color_mode == 2u { return lookup_label(u32(round(max(raw, 0.0)))).a > 0.0; }
    return raw >= 0.5;
}

// 1.0 where a visible, resident label sits; 0.0 otherwise (background /
// not-resident). This binary mask is the field whose gradient is the segment's
// surface normal.
fn sample_foreground(vol_uv: vec3f) -> f32 {
    let r = sample_vvt(vol_uv);
    return select(0.0, 1.0, r.y >= 0.0 && is_label(r.x));
}

// Sobel-Feldman gradient of the foreground mask (see sobel_gradient; same
// weights, but samples the 0/1 label mask instead of the contrast field).
fn sobel_gradient_mask(loc: vec3f, step: vec3f) -> vec3f {
    var G = vec3f(0.0);
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            for (var k = -1; k <= 1; k++) {
                if (i == 0 && j == 0 && k == 0) { continue; }
                let sample_loc = loc + vec3f(f32(i), f32(j), f32(k)) * step;
                let val = sample_foreground(sample_loc);
                let on_axis_x = f32(j == 0 && k == 0);
                let face_x    = f32(j == 0 || k == 0);
                let wx = f32(-i) * (1.0 + face_x + 2.0 * on_axis_x);
                let on_axis_y = f32(i == 0 && k == 0);
                let face_y    = f32(i == 0 || k == 0);
                let wy = f32(-j) * (1.0 + face_y + 2.0 * on_axis_y);
                let on_axis_z = f32(i == 0 && j == 0);
                let face_z    = f32(i == 0 || j == 0);
                let wz = f32(-k) * (1.0 + face_z + 2.0 * on_axis_z);
                G += val * vec3f(wx, wy, wz);
            }
        }
    }
    return G;
}

@fragment
fn fs_label_iso(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; }

    var t = s.t_start;
    var t_prev = s.t_enter;
    var hit_t = -1.0;

    loop {
        if t >= s.t_exit { break; }
        let world_p = s.ray_origin + s.ray_dir * t;
        let vol_uv  = clamp((world_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let result  = sample_vvt(vol_uv);
        let raw     = result.x;
        let lod_f   = result.y;
        let advance = compute_advance(lod_f, s.step_size, vol_uv, s.ray_dir,
                                       s.vol_extent, s.inv_tile0_scale_x);

        if lod_f >= 0.0 {
            if is_label(raw) {
                hit_t = t;
                break;
            }
            t_prev = t;
        }
        t += advance;
    }

    if hit_t < 0.0 { discard; }

    // Bisection on the foreground mask crossing (background → label).
    var lo = t_prev;
    var hi = hit_t;
    for (var i = 0; i < 3; i++) {
        let mid = 0.5 * (lo + hi);
        let p   = s.ray_origin + s.ray_dir * mid;
        let uv  = clamp((p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        if sample_foreground(uv) >= 0.5 { hi = mid; } else { lo = mid; }
    }
    let surface_t  = hi;
    let surface_p  = s.ray_origin + s.ray_dir * surface_t;
    let surface_uv = clamp((surface_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));

    // Normal from the binary-mask gradient (outward = −∇mask, high inside).
    let surface_center = sample_vvt(surface_uv);
    let lod_i  = max(i32(surface_center.y), 0);
    let voxel  = lod_voxel_size_uv(lod_i);
    let grad   = sobel_gradient_mask(surface_uv, voxel);
    let glen   = length(grad);
    let normal = select(vec3f(0.0, 0.0, 1.0), grad / glen, glen > 1e-6);

    // Color by the hit label's ID: its table entry, or a hash into the palette.
    let id = u32(round(max(surface_center.x, 0.0)));
    var base = lookup_label(id).rgb;
    if vt.color_mode != 2u { base = sample_colormap(hash01(id, bitcast<u32>(vt.label_seed))).rgb; }

    // Phong: headlight + ambient (same as fs_iso, tinted by the label color).
    let view  = -s.ray_dir;
    let light = view;
    let ndotl = max(dot(normal, light), 0.0);
    let refl  = reflect(-light, normal);
    let spec  = pow(max(dot(refl, view), 0.0), 32.0);

    let ambient  = 0.3 * base;
    let diffuse  = 0.7 * ndotl * base;
    // No highlights on table colors: they'd wash out a color key.
    let specular = select(0.2, 0.0, vt.color_mode == 2u) * spec * vec3f(1.0);
    return encode_output(vec4f((ambient + diffuse + specular) * vol.opacity, vol.opacity));
}
