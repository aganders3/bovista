// What volume_raymarch.wgsl and label_volume.wgsl have in common: where rays go. It's put
// after vt_common.wgsl. The far faces of the volume's box are rasterised, and each of their
// pixels has a ray.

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

@group(1) @binding(7) var<uniform> vol: VolumeUniforms;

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

fn setup_box_ray(exit_pos: vec3f) -> RaySetup {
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
    var t_enter = max(max(t1.x, t1.y), t1.z);
    var t_exit  = min(min(t2.x, t2.y), t2.z);

    // Clip planes cut the ray shorter. They're in volume UV.
    let origin_uv = (s.ray_origin - vol.vol_min) / (vol.vol_max - vol.vol_min);
    let dir_uv = s.ray_dir / (vol.vol_max - vol.vol_min);
    for (var i = 0u; i < vt.clip_count; i++) {
        let plane = vt.clip_planes[i];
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

// ── Depth ────────────────────────────────────────────────────────────────────

struct WithDepth {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

// The place that a ray shows, in local space. Set by the functions of these modes.
var<private> shown: vec3f;

fn with_depth(color: vec4f) -> WithDepth {
    let clip = camera.view_proj * (vol.model * vec4f(shown, 1.0));
    return WithDepth(color, clamp(clip.z / clip.w, 0.0, 1.0));
}
