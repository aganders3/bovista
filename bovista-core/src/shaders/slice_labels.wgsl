// What virtual_tile.wgsl does with voxels that hold the ID of a label. See
// slice_values.wgsl.

alias Atlas = texture_3d<u32>;
alias Texel = vec4u;

// Background is transparent, and so is what isn't loaded.
fn voxel_color(found: Sample, vol_uv: vec3f) -> vec4f {
    if found.lod < 0 { return vec4f(0.0); }
    let color = label_color(found.texel.r);
    let a = color.a * vt.opacity;
    return vec4f(to_display(vec4f(color.rgb * a, 1.0)).rgb, a);
}
