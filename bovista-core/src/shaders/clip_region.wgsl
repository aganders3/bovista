// Draws the surface of a clip region (see clip_region.rs): where each pixel's ray enters it
// goes in the red channel, by the pipeline for the faces that look at the camera, and where
// it leaves in the green one, by that for the others.
//
// Both are z in clip space, before the division by w. Unlike depth, that changes linearly
// along a ray with either projection, so it's as precise far away as it's nearby.

@group(0) @binding(0) var<uniform> view_proj: mat4x4<f32>;

struct VertexOutput {
    @builtin(position) position: vec4f,
    @location(0) clip_z: f32,
}

@vertex
fn vs_main(@location(0) position: vec3f) -> VertexOutput {
    let clip = view_proj * vec4f(position, 1.0);
    // Halfway between the near and the far plane, so that neither cuts it: a region may
    // well reach past them.
    return VertexOutput(vec4f(clip.xy, 0.5 * clip.w, clip.w), clip.z);
}

@fragment
fn fs_main(in: VertexOutput) -> @location(0) vec4f {
    return vec4f(in.clip_z, in.clip_z, 0.0, 1.0);
}
