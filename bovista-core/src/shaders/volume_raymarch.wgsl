// Volume ray-marching shader
//
// Renders a volume by marching rays through the AABB. The bounding box back faces
// are rasterised; each fragment reconstructs its ray from camera_pos → world_pos,
// does an AABB slab test to find the entry/exit points, then marches forward.
//
// Tile data is looked up via the same virtual-texture page table as the slice shader.
// That's slow, so a ray takes all of its samples in a tile (a "run") in one go. It
// leaves out runs that can't change the result, given the range of values in the tile.
//
// It reads four samples at a time. The GPU then has four texture reads going at once,
// instead of waiting for each. That makes a big difference: on an M4 Pro, rays are up
// to three times as fast.
//
// Voxels hold a value or a color. What differs is in volume_scalar.wgsl and
// volume_rgba.wgsl, one of which is put before this file, after vt_common.wgsl.
//
// Bind groups:
//   0 — camera (view_proj matrix; shared with all other visuals)
//   1 — atlas[0..=3], atlas_sampler, page_table, vt_uniforms, vol_uniforms, clip_region
//   2 — colormap, colormap_sampler
//   3 — depths to draw between (only for fs_..._between and fs_..._peeled); see surfaces.wgsl
//
// Multiple fragment entry points, one render pipeline per mode:
//   fs_translucent    — front-to-back alpha compositing (Beer-Lambert, default).
//   fs_translucent_debug — the same, with debug modes 1/2/3 via vol.debug_mode.
//   fs_mip            — Maximum Intensity Projection.
//   fs_attenuated_mip — the same, weighting near-camera by vol.attenuation.
//   fs_minip          — Minimum Intensity Projection.
//   fs_average        — Mean intensity along the ray.
//   fs_iso            — First-hit isosurface with Phong shading and a sub-voxel
//                       bisection refinement against the smooth (trilinear)
//                       field; gradient stencil sized to the resident LOD.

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
    /// Lower saves steps in dense regions, higher is more accurate.
    early_exit_alpha: f32,
    /// Full-volume voxel dimensions at LOD 0 (x, y, z).
    lod0_dims: vec3<u32>,
    /// 0=normal DVR, 1=LOD tint + tile wireframe, 2=atlas direct,
    /// 3=step heatmap. Only honoured by fs_translucent_debug.
    debug_mode: u32,
    /// Isosurface threshold in contrast-normalised raw units (0..1). fs_iso.
    iso_threshold: f32,
    /// Attenuated-MIP falloff per accumulated normalised density. fs_attenuated_mip.
    attenuation: f32,
    /// Per-visual opacity multiplier in [0, 1], applied to the final output.
    opacity: f32,
    /// 1 = orthographic: rays run along view_dir instead of from camera_pos.
    orthographic: u32,
    /// View direction (unit length). Like vol_min/vol_max and camera_pos, in
    /// the volume's local space, where all of the ray marching happens.
    view_dir: vec3<f32>,
    /// fs_iso: 0 = iso_color, 1 = colormap at the surface's value.
    iso_colormap: u32,
    /// Local → world transform.
    model: mat4x4<f32>,
    /// Opaque.
    iso_color: vec4<f32>,
}

// ── Group 1: volume state; the rest is in vt_common.wgsl ─────────────────────

@group(1) @binding(4) var atlas_sampler: sampler;
@group(1) @binding(7) var<uniform> vol: VolumeUniforms;

// Known when a pipeline is made, so that shaders don't have what they don't need.
// Whether to blend neighboring voxels,
override LINEAR: bool = false;
// whether atlas_sampler can do that for the atlas's format on this device,
override FILTERABLE: bool = true;
// and how many of the atlases are in use.
override ATLAS_COUNT: u32 = 4u;
// Whether the colormap's alpha counts in modes that are opaque otherwise.
override COLORMAP_ALPHA: bool = false;

// Exact texel fetch: `texel` is an integer position in the atlas texture.
fn load_atlas(atlas_id: u32, texel: vec3u) -> Voxel {
    if ATLAS_COUNT == 1u { return to_voxel(textureLoad(atlas0, texel, 0)); }
    switch atlas_id {
        case 1u: { return to_voxel(textureLoad(atlas1, texel, 0)); }
        case 2u: { return to_voxel(textureLoad(atlas2, texel, 0)); }
        case 3u: { return to_voxel(textureLoad(atlas3, texel, 0)); }
        default: { return to_voxel(textureLoad(atlas0, texel, 0)); }
    }
}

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

// ── Finding tiles ────────────────────────────────────────────────────────────

// When blending voxels, a tile has all it needs from the center of its first voxels to
// the center of the next tile's, which are in its apron. So that's the part of the
// volume that it covers.

// A resident tile: its voxels, from `low` up to but excluding `high`, start at
// texel `origin` of an atlas.
struct Tile {
    low: vec3u,
    lod: i32,
    high: vec3u,
    atlas_id: u32,
    origin: vec3u,
    // Lowest and highest that `value` gets to.
    range: vec2f,
}

// The tile that was found last. Starts out empty.
var<private> tile: Tile;
// Whether that was a success, and the part of the volume, in UV, where the search
// has the same outcome.
var<private> found: bool;
var<private> region_low: vec3f;
var<private> region_high: vec3f;

// Point `tile` at the best resident LOD for `vol_uv`: the ideal one, else
// coarser ones, else finer ones. Returns false if there is none. `linear` has to
// be the same every time.
fn find_tile(vol_uv: vec3f, linear: bool) -> bool {
    if all(vol_uv >= region_low) && all(vol_uv < region_high) { return found; }
    found = search_tile(vol_uv, linear);
    return found;
}

fn search_tile(vol_uv: vec3f, linear: bool) -> bool {
    region_low = vec3f(0.0);
    region_high = vec3f(1.0);
    let shift = select(0.0, 0.5, linear);
    let ideal_lod = i32(vt.target_lod);
    let lod_count = i32(vt.lod_count);
    for (var i = 0; i < lod_count; i++) {
        var lod = ideal_lod + i;
        if lod >= lod_count { lod = lod_count - 1 - i; }
        let info = vt.lods[lod];
        let voxel = min(vec3u(max(vol_uv * info.uv_to_voxel - shift, vec3f(0.0))),
                        info.volume_dims - vec3u(1u));
        let tc = vec3u((vec3f(voxel) + 0.5) / vec3f(info.tile_dims));
        let low = tc * info.tile_dims;
        let high = low + info.tile_dims;
        // Another tile of this LOD may be resident, so this ends where it does.
        region_low = max(region_low, select((vec3f(low) + shift) / info.uv_to_voxel,
                                            vec3f(0.0), low == vec3u(0u)));
        region_high = min(region_high, select((vec3f(high) + shift) / info.uv_to_voxel,
                                              vec3f(1.0), high >= info.volume_dims));
        let entry = page_entry(tc, lod);
        if entry.r != 0u {
            tile = Tile(low, lod, high, atlas_of(entry),
                        slot_of(entry) * vt.slot_dims, bitcast<vec2f>(entry.gb));
            return true;
        }
    }
    return false;
}

// Blend of the eight texels around a position in the atlas, for when
// atlas_sampler can't. No texel past `last` is read.
fn blend_texels(atlas_id: u32, position: vec3f, last: vec3f) -> Voxel {
    let low = vec3u(position - 0.5);
    let high = min(low + vec3u(1u), vec3u(last));
    let f = position - 0.5 - vec3f(low);
    let front = mix(
        mix(load_atlas(atlas_id, low), load_atlas(atlas_id, vec3u(high.x, low.yz)), f.x),
        mix(load_atlas(atlas_id, vec3u(low.x, high.y, low.z)), load_atlas(atlas_id, vec3u(high.xy, low.z)), f.x),
        f.y,
    );
    let back = mix(
        mix(load_atlas(atlas_id, vec3u(low.xy, high.z)), load_atlas(atlas_id, vec3u(high.x, low.y, high.z)), f.x),
        mix(load_atlas(atlas_id, vec3u(low.x, high.yz)), load_atlas(atlas_id, high), f.x),
        f.y,
    );
    return mix(front, back, f.z);
}

// Voxel at a position in an atlas, in texels. `last` is the center of the last
// texel that may be used.
fn sample_atlas(atlas_id: u32, position: vec3f, last: vec3f, linear: bool) -> Voxel {
    if !linear { return load_atlas(atlas_id, vec3u(position)); }
    if !FILTERABLE { return blend_texels(atlas_id, position, last); }
    // All atlases that are in use have the same size.
    let uvw = position / vec3f(textureDimensions(atlas0));
    if ATLAS_COUNT == 1u { return to_voxel(textureSampleLevel(atlas0, atlas_sampler, uvw, 0.0)); }
    switch atlas_id {
        case 1u: { return to_voxel(textureSampleLevel(atlas1, atlas_sampler, uvw, 0.0)); }
        case 2u: { return to_voxel(textureSampleLevel(atlas2, atlas_sampler, uvw, 0.0)); }
        case 3u: { return to_voxel(textureSampleLevel(atlas3, atlas_sampler, uvw, 0.0)); }
        default: { return to_voxel(textureSampleLevel(atlas0, atlas_sampler, uvw, 0.0)); }
    }
}

// Centers of the first and last texel that samples in `tile` may use.
fn first_texel() -> vec3f {
    return vec3f(tile.origin) + 0.5;
}
fn last_texel(linear: bool) -> vec3f {
    let end = vt.lods[tile.lod].volume_dims;
    let size = min(tile.high, end) - tile.low;
    // Only where there's another tile, the apron is of use.
    let in_apron = vec3<bool>(linear) & (tile.high < end);
    return vec3f(tile.origin + size) + select(vec3f(-0.5), vec3f(0.5), in_apron);
}

struct Sample {
    voxel: Voxel,
    // -1 if nothing is resident.
    lod: i32,
}

fn sample_at(vol_uv: vec3f, linear: bool) -> Sample {
    if !find_tile(vol_uv, linear) { return Sample(Voxel(), -1); }
    let voxel = vol_uv * vt.lods[tile.lod].uv_to_voxel;
    let last = last_texel(linear);
    let position = clamp(voxel - vec3f(tile.low) + vec3f(tile.origin), first_texel(), last);
    return Sample(sample_atlas(tile.atlas_id, position, last, linear), tile.lod);
}

// ── Shared ray-setup helpers ──────────────────────────────────────────────────
//
// Always return after `discard`, which only drops the result: without that, the code goes
// on. For a ray that misses the volume, distances can be anything, so a loop over them may
// take so long that the GPU gets reset.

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
    hit: bool,
}

fn setup_ray(exit_pos: vec3f) -> RaySetup {
    var s: RaySetup;
    // Never so. Safari 26 refuses pipelines that set an override their entry point
    // doesn't use, and all of them come through here.
    if ATLAS_COUNT == 0u && LINEAR && FILTERABLE && COLORMAP_ALPHA { return s; }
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
    var t_enter = max(max(t1.x, t1.y), t1.z);
    var t_exit  = min(min(t2.x, t2.y), t2.z);

    // Clip planes cut the ray shorter. They're in volume UV.
    let origin_uv = (s.ray_origin - vol.vol_min) / (vol.vol_max - vol.vol_min);
    let dir_uv = s.ray_dir / (vol.vol_max - vol.vol_min);
    for (var i = 0u; i < vt.clip.count; i++) {
        let plane = vt.clip.planes[i];
        let distance = dot(plane.xyz, origin_uv) + plane.w;
        let speed = dot(plane.xyz, dir_uv);
        if abs(speed) < 1e-6 {
            if distance < 0.0 { return s; }
        } else if speed > 0.0 {
            t_enter = max(t_enter, -distance / speed);
        } else {
            t_exit = min(t_exit, -distance / speed);
        }
    }

    if vt.clip.has_texture != 0u {
        let span = clip_span(camera.view_proj * (vol.model * vec4f(exit_pos, 1.0)));
        if span.y == NOTHING { return s; }
        // z in clip space changes linearly along the ray, and goes up.
        let start = (camera.view_proj * (vol.model * vec4f(s.ray_origin, 1.0))).z;
        let speed = max((camera.view_proj * (vol.model * vec4f(s.ray_dir, 0.0))).z, 1e-20);
        t_exit = min(t_exit, (span.y - start) / speed);
        if span.x != NOTHING { t_enter = max(t_enter, (span.x - start) / speed); }
    }

    s.hit = t_exit > max(t_enter, 0.0);
    s.t_enter = max(t_enter, 0.0);
    s.t_exit  = t_exit;
    s.vol_extent = vol.vol_max - vol.vol_min;

    let voxel_world = s.vol_extent / vec3f(vol.lod0_dims);
    // At least a few float increments, so that t advances however far away
    // the camera is.
    s.step_size = max(vol.relative_step_size / length(s.ray_dir / voxel_world), t_exit * 5e-7);
    s.t_start = s.t_enter + 0.5 * min(s.step_size, s.t_exit - s.t_enter);
    return s;
}

// ── Drawing between two depths ───────────────────────────────────────────────
//
// Translucent and average volumes fill space, so other visuals can be in them. Those
// are drawn first, and the volume in two parts: what's behind them, then what's in
// front. That's what fs_..._between are for. It goes for MIPs too, if they're see-through.

// The ray without the depths.
var<private> whole: RaySetup;

// Whether the ray ends at depth_to instead of at the end of the volume,
var<private> is_cut: bool;
// and how much of what's left of the ray from depth_from on is before that.
var<private> coverage: f32;

fn setup_ray_between(in: VertexOutput) -> RaySetup {
    whole = setup_ray(in.local_pos);
    var s = whole;
    let from_depth = load_depth(depth_from, in.clip_position.xy);
    let to_depth = load_depth(depth_to, in.clip_position.xy);
    // Nothing is at 1, which is what depth buffers are cleared to.
    if !s.hit || from_depth >= 1.0 || from_depth >= to_depth {
        s.hit = false;
        return s;
    }
    if from_depth > 0.0 { s.t_enter = max(s.t_enter, t_of(s, from_depth)); }
    let end = s.t_exit;
    if to_depth < 1.0 { s.t_exit = min(end, t_of(s, to_depth)); }

    s.hit = s.t_exit > s.t_enter;
    s.t_start = s.t_enter + 0.5 * min(s.step_size, s.t_exit - s.t_enter);
    is_cut = s.t_exit < end;
    coverage = clamp((s.t_exit - s.t_enter) / max(end - s.t_enter, 1e-9), 0.0, 1.0);
    return s;
}

// The part of the ray before `s`, which something is behind. Without that, it's empty.
fn before(s: RaySetup) -> RaySetup {
    var part = whole;
    part.t_exit = s.t_enter;
    return part;
}

// What to draw behind an object, given what a projection shows for the part of the ray
// in front of it and for both parts together, so that the more see-through the object is,
// the more the result looks like the latter. Drawing each part's own would add them up.
fn rest(front: vec4f, both: vec4f) -> vec4f {
    return clamp((both - front) / max(1.0 - front.a, 1e-3), vec4f(0.0), vec4f(1.0));
}

// How far along the ray it gets to a depth.
fn t_of(s: RaySetup, depth: f32) -> f32 {
    // Clip coordinates change linearly along the ray.
    let start = camera.view_proj * (vol.model * vec4f(s.ray_origin, 1.0));
    let change = camera.view_proj * (vol.model * vec4f(s.ray_dir, 0.0));
    let speed = change.z - depth * change.w;
    return (depth * start.w - start.z) / select(speed, 1e-20, abs(speed) < 1e-20);
}

// The samples that a ray takes in one tile.
struct Run {
    // Without a resident tile, there's one sample without a value, and `advance`
    // leads to where there may be one.
    resident: bool,
    lod: i32,
    count: i32,
    // Where the first sample is along the ray.
    t: f32,
    // Distance along the ray between samples: `step_size`, scaled to the LOD.
    advance: f32,
    // Position of the first sample in the atlas, and the step to the next one.
    start: vec3f,
    delta: vec3f,
    first: vec3f,
    last: vec3f,
    atlas_id: u32,
    // Lowest and highest value in the tile.
    range: vec2f,
}

// The run that starts at `t`. It ends where the ray does, or where another tile
// takes over: also when that's a better LOD that's only resident further along.
fn start_run(s: RaySetup, t: f32, linear: bool) -> Run {
    var run: Run;
    run.t = t;
    let vol_uv = clamp((s.ray_origin + s.ray_dir * t - vol.vol_min) / s.vol_extent,
                       vec3f(0.0), vec3f(1.0));
    found = search_tile(vol_uv, linear);
    run.resident = found;

    let duv_dt = s.ray_dir / s.vol_extent;
    let speed = select(duv_dt, vec3f(1e-9), abs(duv_dt) < vec3f(1e-9));
    let to_end = (select(region_low, region_high, speed > vec3f(0.0)) - vol_uv) / speed;
    let dt = min(to_end.x, min(to_end.y, to_end.z));
    if !run.resident {
        run.count = 1;
        run.advance = max(dt, s.step_size);
        return run;
    }

    let info = vt.lods[tile.lod];
    run.lod = tile.lod;
    run.advance = s.step_size * vt.lods[0].uv_to_voxel.x / info.uv_to_voxel.x;
    run.count = i32(max(ceil(min(dt, s.t_exit - t) / run.advance), 1.0));
    run.start = vol_uv * info.uv_to_voxel - vec3f(tile.low) + vec3f(tile.origin);
    run.delta = duv_dt * info.uv_to_voxel * run.advance;
    run.first = first_texel();
    run.last = last_texel(linear);
    if !linear {
        // Samples are in the tile, except for rounding. With that out of the way at
        // both ends, sample_run doesn't have to look at it.
        let margin = vec3f(0.49);
        let start = clamp(run.start, run.first - margin, run.last + margin);
        let steps = f32(run.count - 1);
        let end = clamp(run.start + steps * run.delta, run.first - margin, run.last + margin);
        run.start = start;
        run.delta = (end - start) / max(steps, 1.0);
    }
    run.atlas_id = tile.atlas_id;
    run.range = tile.range;
    return run;
}

fn sample_run(run: Run, i: i32, linear: bool) -> Voxel {
    var position = run.start + f32(i) * run.delta;
    // Half a voxel at the edges of the volume has no neighbor to blend with.
    if linear { position = clamp(position, run.first, run.last); }
    return sample_atlas(run.atlas_id, position, run.last, linear);
}

struct Four {
    a: Voxel,
    b: Voxel,
    c: Voxel,
    d: Voxel,
}

// Four samples of a run, from sample `i`.
fn sample_four(run: Run, i: i32, linear: bool) -> Four {
    return Four(sample_run(run, i, linear), sample_run(run, i + 1, linear),
                sample_run(run, i + 2, linear), sample_run(run, i + 3, linear));
}

fn contrast_normalise(raw: f32) -> f32 {
    return clamp((raw - vt.contrast_min) / (vt.contrast_max - vt.contrast_min), 0.0, 1.0);
}

// The highest that values of a run get to with contrast_normalise.
fn highest_normalised(run: Run) -> f32 {
    return max(contrast_normalise(run.range.x), contrast_normalise(run.range.y));
}

fn sample_colormap(adjusted: f32) -> vec4f {
    return textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(adjusted), 0.5), 0.0);
}

// ── Depth ────────────────────────────────────────────────────────────────────
//
// Modes that show one place along the ray (all but translucent and average) also have
// an entry point that gives its depth, fs_..._depth. That's for blend modes that use
// depth. For the others, keeping track of it would only cost time. Those entry points
// return what the functions surface_... do, as do those for each part of a surface, which
// transparency.rs adds.

// The place that a ray shows, in local space. Set by the functions of these modes.
var<private> shown: vec3f;

fn with_depth(color: vec4f) -> WithDepth {
    let clip = camera.view_proj * (vol.model * vec4f(shown, 1.0));
    return WithDepth(color, clamp(clip.z / clip.w, 0.0, 1.0));
}

// Which of four samples has this value.
fn index_of(v: Four, wanted: f32) -> i32 {
    if value(v.a) == wanted { return 0; }
    if value(v.b) == wanted { return 1; }
    if value(v.c) == wanted { return 2; }
    return 3;
}

// ── Mode: translucent (also hosts debug modes 1/2/3) ─────────────────────────

@fragment
fn fs_translucent(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray(in.local_pos), 0u, false);
}

@fragment
fn fs_translucent_between(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray_between(in), 0u, true);
}

@fragment
fn fs_translucent_debug(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray(in.local_pos), vol.debug_mode, false);
}

@fragment
fn fs_translucent_debug_between(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray_between(in), vol.debug_mode, true);
}

// With constants for `debug_mode` and `between`, the compiler can leave out the rest. Code that
// never runs still costs registers, and with that, speed.
fn translucent(s: RaySetup, debug_mode: u32, between: bool) -> vec4<f32> {
    if !s.hit { discard; return vec4f(0.0); }

    var accum_color = vec3f(0.0);
    var accum_alpha = 0.0;
    var step_count  = 0u;
    var t = s.t_start;
    let linear = LINEAR;

    // Mode 2: atlas direct — bypass page table, sample atlas 0 directly.
    while debug_mode == 2u && t < s.t_exit && accum_alpha < vol.early_exit_alpha {
        let vol_uv     = clamp((s.ray_origin + s.ray_dir * t - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let atlas_dims = textureDimensions(atlas0);
        let voxel      = load_atlas(0u, min(vec3u(vol_uv * vec3f(atlas_dims)), atlas_dims - vec3u(1u)));
        if !is_clear(voxel) {
            let color = translucent_color(voxel, s.step_size);
            accum_color += (1.0 - accum_alpha) * color.a * color.rgb;
            accum_alpha += (1.0 - accum_alpha) * color.a;
        }
        t += s.step_size;
    }

    var ray = vec4f(accum_color, accum_alpha);
    while t < s.t_exit && ray.a < vol.early_exit_alpha {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident {
            step_count += 1u;
            if debug_mode == 1u {
                ray = behind(ray, vec4f(0.2, 0.2, 1.0, 1.0 - exp(-0.04 * vol.density_scale * run.advance)));
            }
            continue;
        }
        if is_run_clear(run) { continue; }

        var i = 0;
        for (; i + 3 < run.count && ray.a < vol.early_exit_alpha; i += 4) {
            let v = sample_four(run, i, linear);
            ray = translucent_step(ray, v.a, run, debug_mode);
            ray = translucent_step(ray, v.b, run, debug_mode);
            ray = translucent_step(ray, v.c, run, debug_mode);
            ray = translucent_step(ray, v.d, run, debug_mode);
            step_count += 4u;
        }
        for (; i < run.count && ray.a < vol.early_exit_alpha; i++) {
            ray = translucent_step(ray, sample_run(run, i, linear), run, debug_mode);
            step_count += 1u;
        }

        // Each sample stands for a whole step, so the last one reaches up to half a step
        // too far or not far enough. That would show as bands on what the ray ends at, so
        // add what's missing. If that's less than nothing, this takes it away again.
        if between && is_cut && t >= s.t_exit && ray.a < vol.early_exit_alpha {
            let voxel = sample_run(run, run.count - 1, linear);
            let last_t = max(t - run.advance, s.t_enter + 0.5 * s.step_size);
            if !is_clear(voxel) {
                ray = behind(ray, translucent_color(voxel, s.t_exit - last_t - 0.5 * run.advance));
            }
        }
    }

    if debug_mode == 3u {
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

    // The color is already premultiplied; scale both by per-visual opacity.
    return encode_output(ray * vol.opacity);
}

// Adds a color with straight alpha behind what a ray has gathered so far.
fn behind(ray: vec4f, color: vec4f) -> vec4f {
    return ray + (1.0 - ray.a) * color.a * vec4f(color.rgb, 1.0);
}

fn translucent_step(ray: vec4f, voxel: Voxel, run: Run, debug_mode: u32) -> vec4f {
    // Early exit happens between these, but should be as precise as without groups.
    if is_clear(voxel) || ray.a >= vol.early_exit_alpha { return ray; }
    var color = translucent_color(voxel, run.advance);
    if debug_mode == 1u {
        // Mode 1: LOD tinting.
        let lod_t = f32(run.lod) / max(f32(vt.lod_count) - 1.0, 1.0);
        color = vec4f(clamp(lod_t * 2.0, 0.0, 1.0), clamp(2.0 - lod_t * 2.0, 0.0, 1.0), 0.0, color.a);
    }
    return behind(ray, color);
}

// ── Modes: MIP and attenuated MIP ────────────────────────────────────────────

@fragment
fn fs_mip(in: VertexOutput) -> @location(0) vec4<f32> {
    return mip(in, false);
}

@fragment
fn fs_mip_depth(in: VertexOutput) -> WithDepth {
    return with_depth(mip(in, true));
}

@fragment
fn fs_mip_between(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray_between(in);
    if !s.hit { discard; return vec4f(0.0); }
    let front = highest_along(before(s), LOWEST, false);
    let both = highest_along(s, front, false);
    return rest(maximum_or_clear(front), maximum_or_clear(both));
}

fn mip(in: VertexOutput, needs_place: bool) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    return maximum_color(highest_along(s, LOWEST, needs_place));
}

// The highest voxel along a ray, or `start` if that's higher.
fn highest_along(s: RaySetup, start: Voxel, needs_place: bool) -> Voxel {
    var highest = start;
    var highest_t = s.t_start;
    var t = s.t_start;
    let linear = LINEAR;

    // All that's as high as the contrast limit is the same.
    while t < s.t_exit && value(highest) < vt.contrast_max {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident || run.range.y <= max(value(highest), vt.contrast_min) { continue; }

        var i = 0;
        for (; i + 3 < run.count; i += 4) {
            let v = sample_four(run, i, linear);
            let best = higher(higher(v.a, v.b), higher(v.c, v.d));
            if needs_place && value(best) > value(highest) {
                highest_t = run.t + run.advance * f32(i + index_of(v, value(best)));
            }
            highest = higher(highest, best);
        }
        for (; i < run.count; i++) {
            let voxel = sample_run(run, i, linear);
            if needs_place && value(voxel) > value(highest) { highest_t = run.t + run.advance * f32(i); }
            highest = higher(highest, voxel);
        }
    }
    shown = s.ray_origin + s.ray_dir * highest_t;
    return highest;
}

// vispy-style attenuated MIP. Attenuation is driven by accumulated *contrast-
// normalised density*, not by raw ray distance — so empty regions don't burn
// through the attenuation budget.
@fragment
fn fs_attenuated_mip(in: VertexOutput) -> @location(0) vec4<f32> {
    return attenuated_mip(in);
}

@fragment
fn fs_attenuated_mip_depth(in: VertexOutput) -> WithDepth {
    return with_depth(attenuated_mip(in));
}

@fragment
fn fs_attenuated_mip_between(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray_between(in);
    if !s.hit { discard; return vec4f(0.0); }
    let front = attenuate_along(before(s), AttenuatedRay(LOWEST, 0.0, 0.0), length_of(whole));
    let both = attenuate_along(s, front, length_of(whole));
    return rest(maximum_or_clear(front.highest), maximum_or_clear(both.highest));
}

fn length_of(s: RaySetup) -> f32 { return max(s.t_exit - s.t_start, 1e-9); }

fn attenuated_mip(in: VertexOutput) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    let ray = attenuate_along(s, AttenuatedRay(LOWEST, 0.0, s.t_start), length_of(s));
    shown = s.ray_origin + s.ray_dir * ray.t;
    return maximum_color(ray.highest);
}

// Goes on from `start`. Attenuation depends on the length of the whole ray.
fn attenuate_along(s: RaySetup, start: AttenuatedRay, ray_length: f32) -> AttenuatedRay {
    var ray = start;
    var t = s.t_start;
    let linear = LINEAR;
    let inv_ray_len = 1.0 / ray_length;

    while t < s.t_exit && !is_done(ray) {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        // Values below the contrast limits don't attenuate, and can't be seen
        // unless they're negative, since attenuation brings those up.
        if !run.resident || (run.range.y <= vt.contrast_min && vt.contrast_min >= 0.0) { continue; }

        let weight = run.advance * inv_ray_len;
        var i = 0;
        for (; i + 3 < run.count && !is_done(ray); i += 4) {
            let v = sample_four(run, i, linear);
            ray = attenuated_step(ray, v.a, weight, run.t + run.advance * f32(i));
            ray = attenuated_step(ray, v.b, weight, run.t + run.advance * f32(i + 1));
            ray = attenuated_step(ray, v.c, weight, run.t + run.advance * f32(i + 2));
            ray = attenuated_step(ray, v.d, weight, run.t + run.advance * f32(i + 3));
        }
        for (; i < run.count; i++) {
            ray = attenuated_step(ray, sample_run(run, i, linear), weight, run.t + run.advance * f32(i));
        }
    }
    return ray;
}

struct AttenuatedRay {
    // After attenuation.
    highest: Voxel,
    // Normalised density so far.
    sum: f32,
    // Where the highest is along the ray.
    t: f32,
}

// Whether further samples can't beat the highest: attenuation only grows.
fn is_done(ray: AttenuatedRay) -> bool {
    return value(ray.highest) > vt.contrast_max * exp(-vol.attenuation * ray.sum);
}

fn attenuated_step(ray: AttenuatedRay, voxel: Voxel, weight: f32, t: f32) -> AttenuatedRay {
    let sum = ray.sum + weight * contrast_normalise(value(voxel));
    let scale = exp(-vol.attenuation * sum);
    // The same as is_done, for each sample: voxels above the contrast limits could still
    // beat it, so the result would depend on how samples are grouped.
    if value(ray.highest) > vt.contrast_max * scale { return AttenuatedRay(ray.highest, sum, ray.t); }
    let seen = dimmed(voxel, scale);
    return AttenuatedRay(higher(ray.highest, seen), sum, select(ray.t, t, value(seen) > value(ray.highest)));
}

// Like maximum_color, but for a part of a ray.
fn maximum_or_clear(highest: Voxel) -> vec4f {
    if value(highest) <= vt.contrast_min { return vec4f(0.0); }
    return encode_output(projected_color(highest) * vol.opacity);
}

fn maximum_color(highest: Voxel) -> vec4f {
    // Rays that never rise above the contrast floor show whatever is behind the
    // volume instead of painting an opaque box.
    if value(highest) <= vt.contrast_min { discard; }
    return encode_output(projected_color(highest) * vol.opacity);
}

// ── Mode: minIP ──────────────────────────────────────────────────────────────

@fragment
fn fs_minip(in: VertexOutput) -> @location(0) vec4<f32> {
    return minip(in, false);
}

@fragment
fn fs_minip_depth(in: VertexOutput) -> WithDepth {
    return with_depth(minip(in, true));
}

fn minip(in: VertexOutput, needs_place: bool) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }

    var lowest = HIGHEST;
    var lowest_t = s.t_start;
    var t = s.t_start;
    let linear = LINEAR;

    while t < s.t_exit && value(lowest) > vt.contrast_min {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident || run.range.x >= min(value(lowest), vt.contrast_max) { continue; }

        var i = 0;
        for (; i + 3 < run.count; i += 4) {
            let v = sample_four(run, i, linear);
            let best = lower(lower(v.a, v.b), lower(v.c, v.d));
            if needs_place && value(best) < value(lowest) {
                lowest_t = run.t + run.advance * f32(i + index_of(v, value(best)));
            }
            lowest = lower(lowest, best);
        }
        for (; i < run.count; i++) {
            let voxel = sample_run(run, i, linear);
            if needs_place && value(voxel) < value(lowest) { lowest_t = run.t + run.advance * f32(i); }
            lowest = lower(lowest, voxel);
        }
    }
    shown = s.ray_origin + s.ray_dir * lowest_t;

    // Like MIP: rays that never drop below the contrast ceiling show nothing.
    if value(lowest) >= vt.contrast_max { discard; }
    return encode_output(projected_color(lowest) * vol.opacity);
}

// ── Mode: average ────────────────────────────────────────────────────────────

@fragment
fn fs_average(in: VertexOutput) -> @location(0) vec4<f32> {
    return average(setup_ray(in.local_pos), 1.0);
}

// Every part of the ray counts the same, so what a ray ends at counts for the rest of it.
@fragment
fn fs_average_between(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray_between(in);
    return average(s, coverage);
}

fn average(s: RaySetup, weight: f32) -> vec4f {
    if !s.hit { discard; return vec4f(0.0); }

    var sum = Voxel();
    var n   = 0;
    var t = s.t_start;
    let linear = LINEAR;

    while t < s.t_exit {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident { continue; }

        var i = 0;
        for (; i + 3 < run.count; i += 4) {
            let v = sample_four(run, i, linear);
            sum += (v.a + v.b) + (v.c + v.d);
        }
        for (; i < run.count; i++) { sum += sample_run(run, i, linear); }
        n += run.count;
    }

    if n == 0 { discard; }
    // The weight isn't part of the color, so it comes after encoding.
    return encode_output(projected_color(sum / f32(n)) * vol.opacity) * weight;
}

// ── Modes: isosurface, and that of labels ────────────────────────────────────
// Coarse Nearest ray-march to the first sample in the surface, then a short
// bisection to refine where in the last step it lies, then estimate
// the normal via a 3³ Sobel-Feldman kernel.
//
// Of values, the surface is where they reach a threshold. Of labels, it's that of "any
// nonzero label": its normal comes from the *binary foreground mask*, since IDs have no
// meaningful gradient, and they're never blended. `labels` is always a constant.

// Whether a raw value is part of a segment: any nonzero label, or with a label
// table, any label whose color isn't fully transparent.
fn is_label(raw: f32) -> bool {
    if vt.color_mode == 2u { return lookup_label(u32(round(max(raw, 0.0)))).a > 0.0; }
    return raw >= 0.5;
}

fn is_inside(voxel: Voxel, labels: bool) -> bool {
    if labels { return is_label(value(voxel)); }
    return contrast_normalise(value(voxel)) >= vol.iso_threshold;
}

/// Whether no sample of a run can be in the surface.
fn is_outside(run: Run, labels: bool) -> bool {
    if labels { return run.range.x == run.range.y && !is_label(run.range.x); }
    return highest_normalised(run) < vol.iso_threshold;
}

/// What the surface is a level of: the normalised value, or 1 in labels and 0 outside. If
/// `only` isn't `OUTSIDE`, all other labels count as outside. It's 0 too where nothing is resident.
fn sample_field(vol_uv: vec3f, labels: bool, only: f32) -> f32 {
    let found = sample_at(vol_uv, LINEAR && !labels);
    if found.lod < 0 { return 0.0; }
    if labels && only != OUTSIDE { return select(0.0, 1.0, value(found.voxel) == only); }
    if labels { return select(0.0, 1.0, is_label(value(found.voxel))); }
    return contrast_normalise(value(found.voxel));
}

/// Voxel size at LOD `lod_i`, in vol_uv units.
fn lod_voxel_size_uv(lod_i: i32) -> vec3f {
    return 1.0 / vt.lods[lod_i].uv_to_voxel;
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
fn sobel_gradient(loc: vec3f, step: vec3f, labels: bool, only: f32) -> vec3f {
    var G = vec3f(0.0);
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            for (var k = -1; k <= 1; k++) {
                if (i == 0 && j == 0 && k == 0) { continue; }
                let sample_loc = loc + vec3f(f32(i), f32(j), f32(k)) * step;
                let val = sample_field(sample_loc, labels, only);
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
    return iso(in, false);
}

@fragment
fn fs_iso_depth(in: VertexOutput) -> WithDepth {
    return with_depth(iso(in, false));
}

@fragment
fn fs_iso_peeled(in: VertexOutput) -> WithDepth {
    return next_iso(in, false);
}

@fragment
fn fs_label_iso(in: VertexOutput) -> @location(0) vec4<f32> {
    return iso(in, true);
}

@fragment
fn fs_label_iso_depth(in: VertexOutput) -> WithDepth {
    return with_depth(iso(in, true));
}

@fragment
fn fs_label_iso_peeled(in: VertexOutput) -> WithDepth {
    return next_iso(in, true);
}

struct Hit {
    // Negative if there is none.
    t: f32,
    // Its sample.
    surface: Sample,
    // Where the sample before it is, and the region that's in.
    t_prev: f32,
    outside: f32,
}

fn iso(in: VertexOutput, labels: bool) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    let hit = first_surface(s, labels);
    if hit.t < 0.0 { discard; return vec4f(0.0); }
    return shade(s, hit, labels);
}

fn first_surface(s: RaySetup, labels: bool) -> Hit {
    let linear = LINEAR && !labels;
    var t = s.t_start;
    var t_prev = s.t_enter;
    var hit_t = -1.0;
    // The sample that `hit_t` is of.
    var surface: Sample;

    // Last sample before the run.
    var t_before = s.t_enter;

    while t < s.t_exit && hit_t < 0.0 {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if run.resident && !is_outside(run, labels) {
            // Sample that's in the surface.
            var hit = run.count;
            var i = 0;
            for (; i + 3 < run.count && hit == run.count; i += 4) {
                let v = sample_four(run, i, linear);
                if is_inside(v.d, labels) { hit = i + 3; }
                if is_inside(v.c, labels) { hit = i + 2; }
                if is_inside(v.b, labels) { hit = i + 1; }
                if is_inside(v.a, labels) { hit = i; }
            }
            for (; i < run.count && hit == run.count; i++) {
                if is_inside(sample_run(run, i, linear), labels) { hit = i; }
            }
            if hit < run.count {
                hit_t = run.t + run.advance * f32(hit);
                surface = Sample(sample_run(run, hit, linear), run.lod);
                t_prev = select(hit_t - run.advance, t_before, hit == 0);
            }
        }
        if run.resident { t_before = t - run.advance; }
    }

    return Hit(hit_t, surface, t_prev, OUTSIDE);
}

// The region outside of all surfaces. Not 0, which can be a label with a color.
const OUTSIDE = -1.0;

// What part of a volume a voxel is in: its label, or 1 inside of an isosurface.
fn region_of(voxel: Voxel, labels: bool) -> f32 {
    if !is_inside(voxel, labels) { return OUTSIDE; }
    return select(1.0, value(voxel), labels);
}

// The first surface behind depth_from: where the ray gets into another region, unless that's
// the outside.
fn next_iso(in: VertexOutput, labels: bool) -> WithDepth {
    let s = setup_ray_between(in);
    if !s.hit { discard; return WithDepth(); }
    let last = load_depth(depth_from, in.clip_position.xy);
    let hit = next_surface(s, last, labels);
    if hit.t < 0.0 { discard; return WithDepth(); }
    var surface = with_depth(shade(s, hit, labels));
    // Rounding must not have it found again.
    surface.depth = max(surface.depth, last + 2.0 * SAME_DEPTH);
    return surface;
}

// Rays that only just touch voxels get out of a region and into it again at every corner of
// its stairs. So they're only out of it after this many steps.
const GAP = 3.0;

fn next_surface(s: RaySetup, last: f32, labels: bool) -> Hit {
    let linear = LINEAR && !labels;
    var t = s.t_start;
    // The last sample, and the region that's in.
    var t_prev = s.t_enter;
    var region = OUTSIDE;
    // The last region but the outside, and where the ray was last in it.
    var inside = OUTSIDE;
    var t_inside = s.t_enter;
    if s.t_enter > whole.t_enter {
        // `last` is rounded, so look a little behind it for what it's the surface of. If that's
        // the outside, it may be just a corner.
        let t_near = t_of(s, last + 5.0 * SAME_DEPTH);
        t = max(s.t_enter + 0.25 * s.step_size, t_near);
        t_prev = t;
        region = region_at(s, t, labels);
        inside = region;
        if inside == OUTSIDE { inside = region_at(s, t_near, labels); }
    }

    while t < s.t_exit {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident { continue; }
        // If it's the same everywhere, its ends will do.
        let is_uniform = is_outside(run, labels) || (labels && run.range.x == run.range.y);
        let count = select(run.count, 1, is_uniform);
        for (var i = 0; i < count; i += 4) {
            var four: array<Voxel, 4>;
            if i + 3 < count {
                let v = sample_four(run, i, linear);
                four = array(v.a, v.b, v.c, v.d);
            } else {
                for (var j = 0; i + j < count; j++) { four[j] = sample_run(run, i + j, linear); }
            }
            for (var j = 0; j < 4 && i + j < count; j++) {
                let t_here = run.t + run.advance * f32(i + j);
                let here = region_of(four[j], labels);
                if here != OUTSIDE {
                    if here != inside || t_here - t_inside > GAP * run.advance {
                        return Hit(t_here, Sample(four[j], run.lod), t_prev, region);
                    }
                    t_inside = t_here;
                }
                region = here;
                t_prev = t_here;
            }
        }
        if is_uniform {
            t_prev = t - run.advance;
            if region != OUTSIDE { t_inside = t_prev; }
        }
    }
    return Hit(-1.0, Sample(), 0.0, OUTSIDE);
}

fn region_at(s: RaySetup, t: f32, labels: bool) -> f32 {
    let uv = clamp((s.ray_origin + s.ray_dir * t - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
    let found = sample_at(uv, LINEAR && !labels);
    if found.lod < 0 { return OUTSIDE; }
    return region_of(found.voxel, labels);
}

fn shade(s: RaySetup, hit: Hit, labels: bool) -> vec4f {
    let linear = LINEAR && !labels;
    var surface = hit.surface;

    // Bisection refining the surface t-position. Nearest sampling means we
    // converge to the voxel boundary where the value crosses the threshold,
    // not the smooth iso-crossing — at orbit distance the stair-stepping is
    // invisible and we avoid 8 page-table walks per probe. 3 halvings = 1/8
    // of the coarse step, which at step_size = 1 LOD-0 voxel is well below
    // the visible pixel.
    //
    // This keeps the sample that was found to be inside, for its color. Along an axis, the
    // surface ends up right between two voxels, where rounding may differ the next time:
    // reading it again could give the voxel outside.
    var lo = hit.t_prev;
    var hi = hit.t;
    for (var i = 0; i < 3; i++) {
        let mid = 0.5 * (lo + hi);
        let p   = s.ray_origin + s.ray_dir * mid;
        let uv  = clamp((p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
        let probe = sample_at(uv, linear);
        if probe.lod >= 0 && is_inside(probe.voxel, labels) && region_of(probe.voxel, labels) != hit.outside {
            hi = mid;
            surface = probe;
        } else {
            lo = mid;
        }
    }
    let surface_t  = hi;
    let surface_p  = s.ray_origin + s.ray_dir * surface_t;
    shown = surface_p;
    let surface_uv = clamp((surface_p - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));

    // Sobel-3³ gradient sampled at one voxel of the resident LOD per step.
    // The 3³ stencil smooths over a 3-voxel neighbourhood — much cleaner
    // normal than a 6-tap central difference at Nearest sampling, for a
    // 4× walk-count increase.
    //
    // sobel_gradient uses napari's `-i` formulation, so the result IS the
    // outward-pointing normal (= −∇f, pointing from high-density interior
    // toward low-density exterior) — used directly without another flip.
    let voxel = lod_voxel_size_uv(surface.lod);
    let grad = sobel_gradient(surface_uv, voxel, labels, select(OUTSIDE, value(surface.voxel), hit.outside != OUTSIDE));
    let glen = length(grad);
    let normal = select(vec3f(0.0, 0.0, 1.0), grad / glen, glen > 1e-6);

    // Phong: headlight + ambient.
    let view = -s.ray_dir;
    let light = view;
    let ndotl = max(dot(normal, light), 0.0);
    let refl  = reflect(-light, normal);
    let spec  = pow(max(dot(refl, view), 0.0), 32.0);

    var base: vec4f;
    var ambient = 0.2;
    var specular = 0.3;
    if labels {
        let id = u32(round(max(value(surface.voxel), 0.0)));
        if vt.color_mode == 2u { base = lookup_label(id); } else { base = hashed_label(id); }
        base.a = 1.0;
        ambient = 0.3;
        // No highlights on table colors: they'd wash out a color key.
        specular = select(0.2, 0.0, vt.color_mode == 2u);
    } else {
        base = surface_color(surface_voxel(surface.voxel, surface_uv, voxel));
    }
    let color = (ambient + 0.7 * ndotl) * base.rgb + specular * spec * base.a;
    return encode_output(vec4f(color, base.a) * vol.opacity);
}
