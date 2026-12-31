// Virtual-texture tile shader
//
// Accepts a slice-plane intersection polygon (TileVertex in gpu_structs.rs).
// The vertex `texcoord` carries the volume UV in [0,1]^3 (computed by
// compute_plane_aabb_intersection against the full-volume AABB).
//
// The fragment shader walks the LOD chain via the page table starting at the LOD
// that its depth needs, falling back to finer (then coarser) ones.
//
// Bind groups:
//   0 — camera
//   1 — atlas[0..=3], page_table, vt_uniforms, clip_region
//   2 — colormap LUT
//   3 — depths to draw between (only for fs_image_peeled)
//
// surfaces.wgsl and vt_common.wgsl, which are put before this file, declare all of them.
// What voxels look like is in slice_values.wgsl and slice_labels.wgsl, one of which is
// put before it too.

// Exact texel fetch: `texel` is an integer position in the atlas texture.
fn load_atlas(atlas_id: u32, texel: vec3u) -> Texel {
    switch atlas_id {
        case 1u: { return textureLoad(atlas1, texel, 0); }
        case 2u: { return textureLoad(atlas2, texel, 0); }
        case 3u: { return textureLoad(atlas3, texel, 0); }
        default: { return textureLoad(atlas0, texel, 0); }
    }
}

// ── Vertex stage ─────────────────────────────────────────────────────────────

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) texcoord: vec3<f32>,   // volume UV in [0,1]^3
}

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) vol_uv: vec3<f32>,
    // The same as clip_position, which is in pixels once it's in the fragment shader.
    @location(1) in_clip_space: vec4<f32>,
}

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    out.clip_position = camera.view_proj * vec4f(input.position, 1.0);
    out.in_clip_space = out.clip_position;
    out.vol_uv = input.texcoord;
    return out;
}

// ── Fragment stage ────────────────────────────────────────────────────────────

// Contents of a voxel, given the page-table entry of its tile and its position in it.
fn load_voxel(entry: vec4u, in_tile: vec3u) -> Texel {
    return load_atlas(atlas_of(entry), slot_of(entry) * vt.slot_dims + in_tile);
}

struct Sample {
    texel: Texel,
    // -1 if nothing is resident.
    lod: i32,
}

// Look up one LOD.
fn try_lod(vol_uv: vec3f, lod: i32) -> Sample {
    let info = vt.lods[lod];
    let voxel = min(vec3u(max(vol_uv, vec3f(0.0)) * info.uv_to_voxel), info.volume_dims - vec3u(1u));
    let tc = voxel / info.tile_dims;
    let entry = page_entry(tc, lod);
    if entry.r == 0u { return Sample(Texel(), -1); }
    return Sample(load_voxel(entry, voxel - tc * info.tile_dims), lod);
}

// The LOD to show at `depth`: the first that reaches it. It's 1 everywhere without perspective.
fn ideal_lod(depth: f32) -> i32 {
    let last = i32(vt.lod_count) - 1;
    for (var lod = 0; lod < last; lod++) {
        if vt.lods[lod].reach >= depth { return lod; }
    }
    return last;
}

// The best resident LOD for this fragment.
//
// Tiles are chosen for the nearest of their pixels, so for others they can be finer than
// needed. That's why finer LODs come before coarser ones, which are for while tiles load.
fn sample_vvt(vol_uv: vec3f, depth: f32) -> Sample {
    let ideal = ideal_lod(depth);
    for (var lod = ideal; lod >= 0; lod--) {
        let r = try_lod(vol_uv, lod);
        if r.lod >= 0 { return r; }
    }
    for (var lod = ideal + 1; lod < i32(vt.lod_count); lod++) {
        let r = try_lod(vol_uv, lod);
        if r.lod >= 0 { return r; }
    }
    return Sample(Texel(), -1);
}

@fragment
fn fs_image(in: VertexOutput) -> @location(0) vec4<f32> {
    return image_color(in);
}

fn surface_image(in: VertexOutput) -> WithDepth {
    return WithDepth(image_color(in), in.clip_position.z);
}

fn image_color(input: VertexOutput) -> vec4f {
    for (var i = 0u; i < vt.clip.count; i++) {
        if dot(vt.clip.planes[i].xyz, input.vol_uv) + vt.clip.planes[i].w < 0.0 { discard; }
    }
    if vt.clip.has_texture != 0u && is_outside_region(input.in_clip_space, camera.view_proj) { discard; }

    return voxel_color(sample_vvt(input.vol_uv, input.in_clip_space.w), input.vol_uv);
}
