// For all shaders of visuals that have a clip region.

// Part of their uniforms. Matches ClipUniforms in gpu_structs.rs.
struct ClipUniforms {
    // The visible side is where dot(xyz, p) + w >= 0. Which space that's in depends on the visual.
    planes: array<vec4f, 32>,
    count: u32,
    // 0: the planes are all of the region's faces. 1: there are more, so clip_region has its
    // surface, and any planes are only around it.
    has_texture: u32,
}

// Reading what clip_region.wgsl drew. The shaders declare `clip_region`, the texture: for each
// pixel of the viewport, where its ray enters and leaves the region, in either order, as z in
// clip space before the division by w.

// What it has where a ray doesn't. If it only leaves, the camera is inside.
const NOTHING: f32 = -1e30;

// Where the ray through a point in clip space enters and leaves. The texture only covers the viewport, so this
// doesn't go by the position on the canvas.
fn clip_span(point: vec4f) -> vec2f {
    let size = vec2f(textureDimensions(clip_region));
    let pixel = (point.xy / point.w * vec2f(0.5, -0.5) + 0.5) * size;
    let span = textureLoad(clip_region, vec2u(clamp(pixel, vec2f(0.0), size - 1.0)), 0).xy;
    return vec2f(min(span.x, span.y), max(span.x, span.y)); // z goes up along the ray
}

// Whether a point in clip space, by this matrix, is outside of the region.
fn is_outside_region(point: vec4f, view_proj: mat4x4f) -> bool {
    let span = clip_span(point);
    // For surfaces that are in a face of the region, which rounding would make holes in.
    let margin = 4e-6 * max(abs(point.z), abs(view_proj[3].z));
    return span.y == NOTHING || point.z < span.x - margin || point.z > span.y + margin;
}
