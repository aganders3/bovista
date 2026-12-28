// What volume_raymarch.wgsl does with voxels that hold one value each. That shader
// is compiled with either this file or volume_rgba.wgsl, which defines the same
// names for voxels that hold a color.

alias Voxel = f32;

// Lower and higher than any voxel.
const LOWEST: Voxel = -1.0e30;
const HIGHEST: Voxel = 1.0e30;

fn to_voxel(texel: vec4f) -> Voxel { return texel.r; }

// What voxels are compared by.
fn value(voxel: Voxel) -> f32 { return voxel; }

fn higher(a: Voxel, b: Voxel) -> Voxel { return max(a, b); }
fn lower(a: Voxel, b: Voxel) -> Voxel { return min(a, b); }
fn dimmed(voxel: Voxel, scale: f32) -> Voxel { return voxel * scale; }

// Final output color. Colormaps hold linear light by default and get encoded
// here; with vt.display_colors they are display values already.
fn encode_output(c: vec4f) -> vec4f {
    if vt.display_colors != 0u { return c; }
    return encode_srgb(c);
}

// Color of a projection that comes down to `voxel`, premultiplied.
fn projected_color(voxel: Voxel) -> vec4f {
    let color = sample_colormap(contrast_normalise(voxel));
    if !COLORMAP_ALPHA { return vec4f(color.rgb, 1.0); }
    return vec4f(color.rgb * color.a, color.a);
}

// Color of a surface through `voxel`, premultiplied: a solid one, or that of its
// value in the colormap, which is at least the threshold.
fn surface_color(voxel: Voxel) -> vec4f {
    if vol.iso_colormap == 0u { return vol.iso_color; }
    return projected_color(voxel);
}

// The voxel to color a surface by, that was found at `vol_uv`.
fn surface_voxel(found: Voxel, vol_uv: vec3f, voxel_size: vec3f) -> Voxel { return found; }

// For translucent rendering: whether there's nothing to see.
fn is_run_clear(run: Run) -> bool { return highest_normalised(run) <= 0.01; }
fn is_clear(voxel: Voxel) -> bool { return contrast_normalise(voxel) <= 0.01; }

// Color and opacity of a stretch of a ray with the same voxel (Beer-Lambert).
fn translucent_color(voxel: Voxel, distance: f32) -> vec4f {
    let color = sample_colormap(contrast_normalise(voxel));
    return vec4f(color.rgb, 1.0 - exp(-color.a * vol.density_scale * distance));
}
