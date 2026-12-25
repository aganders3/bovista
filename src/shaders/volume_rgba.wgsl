// What volume_raymarch.wgsl does with voxels that hold a color, with straight alpha.
// See volume_scalar.wgsl.
//
// Voxels are compared by luminance times alpha, like in vispy. The color that's shown
// is that of an actual voxel (or a blend of neighbors), with the contrast limits and
// then the colormap applied to each channel: red goes through the colormap's red, and
// so on. So a gray colormap changes nothing. Colors are display values.

alias Voxel = vec4f;

const LOWEST: Voxel = vec4f(-1.0e10, -1.0e10, -1.0e10, 1.0);
const HIGHEST: Voxel = vec4f(1.0e10, 1.0e10, 1.0e10, 1.0);

fn to_voxel(texel: vec4f) -> Voxel { return texel; }

fn value(voxel: Voxel) -> f32 {
    return dot(voxel.rgb, vec3f(0.2126, 0.7152, 0.0722)) * voxel.a;
}

fn higher(a: Voxel, b: Voxel) -> Voxel { return select(a, b, value(b) > value(a)); }
fn lower(a: Voxel, b: Voxel) -> Voxel { return select(a, b, value(b) < value(a)); }
fn dimmed(voxel: Voxel, scale: f32) -> Voxel { return vec4f(voxel.rgb * scale, voxel.a); }

fn encode_output(c: vec4f) -> vec4f { return c; }

fn mapped(rgb: vec3f) -> vec3f {
    return vec3f(sample_colormap(contrast_normalise(rgb.r)).r,
                 sample_colormap(contrast_normalise(rgb.g)).g,
                 sample_colormap(contrast_normalise(rgb.b)).b);
}

fn projected_color(voxel: Voxel) -> vec4f {
    return vec4f(mapped(voxel.rgb) * voxel.a, voxel.a);
}

fn surface_color(voxel: Voxel) -> vec4f { return projected_color(voxel); }

// With interpolation, the edge of an object is where its color has faded towards the
// one next to it. So take the highest of each channel nearby, like vispy.
fn surface_voxel(found: Voxel, vol_uv: vec3f, voxel_size: vec3f) -> Voxel {
    var highest = found;
    for (var axis = 0; axis < 3; axis++) {
        var step = vec3f(0.0);
        step[axis] = 1.5 * voxel_size[axis];
        highest = max(highest, max(sample_at(vol_uv - step, is_linear()).voxel,
                                   sample_at(vol_uv + step, is_linear()).voxel));
    }
    return highest;
}

// The colormap's alpha at a voxel's value scales its own. With an opaque colormap,
// even black voxels show.
fn is_run_clear(run: Run) -> bool {
    // tile_border.rs has ranges the wrong way around for tiles without any color.
    return run.range.y < run.range.x
        || (highest_normalised(run) <= 0.01 && sample_colormap(0.0).a == 0.0);
}
fn is_clear(voxel: Voxel) -> bool { return voxel.a <= 0.0; }

// Alpha is the opacity of one voxel, so that an opaque one hides what's behind it.
fn translucent_color(voxel: Voxel, distance: f32) -> vec4f {
    let alpha = voxel.a * sample_colormap(contrast_normalise(value(voxel))).a;
    if alpha <= 0.0 { return vec4f(0.0); }
    let transmitted = pow(max(1.0 - alpha, 1e-6), vol.density_scale * distance);
    return vec4f(mapped(voxel.rgb), 1.0 - transmitted);
}
