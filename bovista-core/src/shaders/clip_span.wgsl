// Reading what clip_region.wgsl drew, for all shaders of visuals that have a clip region. They
// declare `clip_region`, the texture: for each pixel of the viewport, where its ray enters and
// leaves the region, as z in clip space before the division by w.

// What it has where a ray doesn't. If it only leaves, the camera is inside.
const NOTHING: f32 = -1e30;

// Those two for a point in clip space. The texture only covers the viewport, so this
// doesn't go by the position on the canvas.
fn clip_span(point: vec4f) -> vec2f {
    let size = vec2f(textureDimensions(clip_region));
    let pixel = (point.xy / point.w * vec2f(0.5, -0.5) + 0.5) * size;
    return textureLoad(clip_region, vec2u(clamp(pixel, vec2f(0.0), size - 1.0)), 0).xy;
}

// Whether a point in clip space, by this matrix, is outside of the region.
fn is_outside_region(point: vec4f, view_proj: mat4x4f) -> bool {
    let span = clip_span(point);
    // For surfaces that are in a face of the region, which rounding would make holes in.
    let margin = 4e-6 * max(abs(point.z), abs(view_proj[3].z));
    return span.y == NOTHING || point.z < span.x - margin || point.z > span.y + margin;
}
