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
// Voxels hold a value, a color or the ID of a label. What differs is in
// volume_scalar.wgsl, volume_rgba.wgsl and volume_labels.wgsl, one of which is put before
// this file, after vt_common.wgsl. The first two come with volume_values.wgsl, which has
// all modes but fs_iso: that's the only one for labels.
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
//   fs_iso            — First-hit surface with Phong shading and a sub-voxel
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
    // Lowest and highest that `value` gets to, or of the IDs.
    range: Range,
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
                        slot_of(entry) * vt.slot_dims, read_range(entry.gb));
            return true;
        }
    }
    return false;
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

// Where in the volume the ray is, from 0 to 1.
fn uv_at(s: RaySetup, t: f32) -> vec3f {
    return clamp((s.ray_origin + s.ray_dir * t - vol.vol_min) / s.vol_extent, vec3f(0.0), vec3f(1.0));
}

// Distance along the ray between samples, given how many voxels the volume has. Levels can be
// coarser along some axes only, so it depends on the direction.
fn step_in(s: RaySetup, voxels: vec3f) -> f32 {
    // At least a few float increments, so that t advances however far away
    // the camera is.
    return max(vol.relative_step_size / length(s.ray_dir / s.vol_extent * voxels), s.t_exit * 5e-7);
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

    s.step_size = step_in(s, vec3f(vol.lod0_dims));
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
    // Distance along the ray between samples, which is `step_size` in LOD 0.
    advance: f32,
    // Position of the first sample in the atlas, and the step to the next one.
    start: vec3f,
    delta: vec3f,
    first: vec3f,
    last: vec3f,
    atlas_id: u32,
    // That of the tile.
    range: Range,
}

// The run that starts at `t`. It ends where the ray does, or where another tile
// takes over: also when that's a better LOD that's only resident further along.
fn start_run(s: RaySetup, t: f32, linear: bool) -> Run {
    var run: Run;
    run.t = t;
    let vol_uv = uv_at(s, t);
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
    run.advance = step_in(s, info.uv_to_voxel);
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

// ── Depth ────────────────────────────────────────────────────────────────────
//
// Modes that show one place along the ray (all but translucent and average) also have
// an entry point that gives its depth, fs_..._depth. That's for blend modes that use
// depth. For the others, keeping track of it would only cost time. Isosurfaces
// and labels also have fs_..._peeled, for the next surface behind depth_from.

// The place that a ray shows, in local space. Set by the functions of these modes.
var<private> shown: vec3f;

fn with_depth(color: vec4f) -> WithDepth {
    let clip = camera.view_proj * (vol.model * vec4f(shown, 1.0));
    return WithDepth(color, clamp(clip.z / clip.w, 0.0, 1.0));
}

// ── Modes: isosurface, and that of labels ────────────────────────────────────
// Coarse Nearest ray-march to the first sample in the surface, then a short
// bisection to refine where in the last step it lies, then estimate
// the normal via a 3³ Sobel-Feldman kernel.
//
// Of values, the surface is where they reach a threshold. Of labels, it's that of any
// label: its normal comes from the *binary foreground mask*, since IDs have no
// meaningful gradient, and they're never blended.
//
// A volume has regions: each label, or all that's inside of an isosurface. region_of has
// the one of a voxel, which is outside() if there's no surface around it.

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
fn sobel_gradient(loc: vec3f, step: vec3f, only: u32) -> vec3f {
    var G = vec3f(0.0);
    for (var i = -1; i <= 1; i++) {
        for (var j = -1; j <= 1; j++) {
            for (var k = -1; k <= 1; k++) {
                if (i == 0 && j == 0 && k == 0) { continue; }
                let sample_loc = loc + vec3f(f32(i), f32(j), f32(k)) * step;
                let val = sample_field(sample_loc, only);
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
    return iso(in);
}

@fragment
fn fs_iso_depth(in: VertexOutput) -> WithDepth {
    return with_depth(iso(in));
}

@fragment
fn fs_iso_peeled(in: VertexOutput) -> WithDepth {
    return next_iso(in);
}

// What a surface looks like. The color is premultiplied.
struct Look {
    color: vec4f,
    ambient: f32,
    specular: f32,
}

struct Hit {
    // Negative if there is none.
    t: f32,
    // Its sample.
    surface: Sample,
    // Where the sample before it is, and the region that's in.
    t_prev: f32,
    outside: u32,
}

fn iso(in: VertexOutput) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    let hit = first_surface(s);
    if hit.t < 0.0 { discard; return vec4f(0.0); }
    return shade(s, hit);
}

fn first_surface(s: RaySetup) -> Hit {
    let linear = LINEAR;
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
        if run.resident && !is_outside(run) {
            // Sample that's in the surface.
            var hit = run.count;
            var i = 0;
            for (; i + 3 < run.count && hit == run.count; i += 4) {
                let v = sample_four(run, i, linear);
                if is_inside(v.d) { hit = i + 3; }
                if is_inside(v.c) { hit = i + 2; }
                if is_inside(v.b) { hit = i + 1; }
                if is_inside(v.a) { hit = i; }
            }
            for (; i < run.count && hit == run.count; i++) {
                if is_inside(sample_run(run, i, linear)) { hit = i; }
            }
            if hit < run.count {
                hit_t = run.t + run.advance * f32(hit);
                surface = Sample(sample_run(run, hit, linear), run.lod);
                t_prev = select(hit_t - run.advance, t_before, hit == 0);
            }
        }
        if run.resident { t_before = t - run.advance; }
    }

    return Hit(hit_t, surface, t_prev, outside());
}

// The first surface behind depth_from: where the ray gets into another region, unless that's
// the outside.
fn next_iso(in: VertexOutput) -> WithDepth {
    let s = setup_ray_between(in);
    if !s.hit { discard; return WithDepth(); }
    let last = load_depth(depth_from, in.clip_position.xy);
    let hit = next_surface(s, last);
    if hit.t < 0.0 { discard; return WithDepth(); }
    var surface = with_depth(shade(s, hit));
    // Rounding must not have it found again.
    surface.depth = max(surface.depth, last + 2.0 * SAME_DEPTH);
    return surface;
}

// Rays that only just touch voxels get out of a region and into it again at every corner of
// its stairs. So they're only out of it after this many steps.
const GAP = 3.0;

fn next_surface(s: RaySetup, last: f32) -> Hit {
    let linear = LINEAR;
    var t = s.t_start;
    // The last sample, and the region that's in.
    var t_prev = s.t_enter;
    var region = outside();
    // The last region but the outside, and where the ray was last in it.
    var inside = outside();
    var t_inside = s.t_enter;
    if s.t_enter > whole.t_enter {
        // `last` is rounded, so look a little behind it for what it's the surface of. If that's
        // the outside, it may be just a corner.
        let t_near = t_of(s, last + 5.0 * SAME_DEPTH);
        t = max(s.t_enter + 0.25 * s.step_size, t_near);
        t_prev = t;
        region = region_at(s, t);
        inside = region;
        if inside == outside() { inside = region_at(s, t_near); }
    }

    while t < s.t_exit {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident { continue; }
        // If it's the same everywhere, its ends will do.
        let is_uniform = is_uniform(run);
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
                let here = region_of(four[j]);
                if here != outside() {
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
            if region != outside() { t_inside = t_prev; }
        }
    }
    return Hit(-1.0, Sample(), 0.0, outside());
}

fn region_at(s: RaySetup, t: f32) -> u32 {
    let found = sample_at(uv_at(s, t), LINEAR);
    if found.lod < 0 { return outside(); }
    return region_of(found.voxel);
}

fn shade(s: RaySetup, hit: Hit) -> vec4f {
    let linear = LINEAR;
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
        let probe = sample_at(uv_at(s, mid), linear);
        let region = region_of(probe.voxel);
        if probe.lod >= 0 && region != outside() && region != hit.outside {
            hi = mid;
            surface = probe;
        } else {
            lo = mid;
        }
    }
    shown = s.ray_origin + s.ray_dir * hi;
    let surface_uv = uv_at(s, hi);

    // Sobel-3³ gradient sampled at one voxel of the resident LOD per step.
    // The 3³ stencil smooths over a 3-voxel neighbourhood — much cleaner
    // normal than a 6-tap central difference at Nearest sampling, for a
    // 4× walk-count increase.
    //
    // sobel_gradient uses napari's `-i` formulation, so the result IS the
    // outward-pointing normal (= −∇f, pointing from high-density interior
    // toward low-density exterior) — used directly without another flip.
    let voxel = lod_voxel_size_uv(surface.lod);
    let grad = sobel_gradient(surface_uv, voxel, select(outside(), region_of(surface.voxel), hit.outside != outside()));
    let glen = length(grad);
    let normal = select(vec3f(0.0, 0.0, 1.0), grad / glen, glen > 1e-6);

    // Phong: headlight + ambient.
    let view = -s.ray_dir;
    let light = view;
    let ndotl = max(dot(normal, light), 0.0);
    let refl  = reflect(-light, normal);
    let spec  = pow(max(dot(refl, view), 0.0), 32.0);

    let look = surface_look(surface_voxel(surface.voxel, surface_uv, voxel));
    let color = (look.ambient + 0.7 * ndotl) * look.color.rgb + look.specular * spec * look.color.a;
    return encode_output(vec4f(color, look.color.a) * vol.opacity);
}
