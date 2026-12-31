// What volume_raymarch.wgsl does with voxels that hold the ID of a label. They only have
// surfaces: see volume_scalar.wgsl for values.

alias Atlas = texture_3d<u32>;
alias Voxel = u32;
alias Range = vec2u;

fn to_voxel(texel: vec4u) -> Voxel { return texel.r; }
fn read_range(bits: vec2u) -> Range { return bits; }

// IDs are never blended.
fn sample_atlas(atlas_id: u32, position: vec3f, last: vec3f, linear: bool) -> Voxel {
    return load_atlas(atlas_id, vec3u(position));
}

fn encode_output(c: vec4f) -> vec4f { return to_display(c); }

// Everything but the background. With a table, that's what has no color there.
fn is_inside(voxel: Voxel) -> bool {
    if vt.color_mode == 2u { return lookup_label(voxel).a > 0.0; }
    return voxel != 0u;
}
fn is_uniform(run: Run) -> bool { return run.range.x == run.range.y; }
fn is_outside(run: Run) -> bool { return is_uniform(run) && !is_inside(run.range.x); }

// An ID that can't be a label's: without a table, 0 is background. With one, 0 can have a
// color, but the last ID there is can't.
fn outside() -> u32 { return select(0u, 0xffffffffu, vt.color_mode == 2u); }
fn region_of(voxel: Voxel) -> u32 { return select(outside(), voxel, is_inside(voxel)); }

// 1 in labels and 0 outside. If `only` isn't outside(), all other labels count as outside.
// It's 0 too where nothing is resident.
fn sample_field(vol_uv: vec3f, only: u32) -> f32 {
    let found = sample_at(vol_uv, false);
    if found.lod < 0 { return 0.0; }
    if only != outside() { return f32(found.voxel == only); }
    return f32(is_inside(found.voxel));
}

// No highlights on table colors: they'd wash out a color key.
fn surface_look(voxel: Voxel, vol_uv: vec3f, voxel_size: vec3f) -> Look {
    return Look(vec4f(label_color(voxel).rgb, 1.0), 0.3, select(0.2, 0.0, vt.color_mode == 2u));
}
