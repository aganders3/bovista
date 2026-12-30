// Puts textures as large as the canvas on it. See transparency.rs.

@group(1) @binding(0) var first: texture_2d<f32>;
@group(1) @binding(1) var second: texture_2d<f32>;

struct Covered {
    @builtin(position) clip_position: vec4f,
}

// One triangle that covers everything.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> Covered {
    return Covered(vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0));
}

// What a visual looks like, in `first`, and the depth of that, in `second`.
fn surface_picture(in: Covered) -> WithDepth {
    let texel = vec2u(in.clip_position.xy);
    return WithDepth(textureLoad(first, texel, 0), textureLoad(second, texel, 0).r);
}

@fragment
fn fs_layer(@builtin(position) position: vec4f) -> @location(0) vec4f {
    return textureLoad(first, vec2u(position.xy), 0);
}

// The average color in `first`, as opaque as all surfaces together. `second` has how much of
// what's behind them shows.
@fragment
fn fs_weighted(@builtin(position) position: vec4f) -> @location(0) vec4f {
    let sum = textureLoad(first, vec2u(position.xy), 0);
    let alpha = 1.0 - textureLoad(second, vec2u(position.xy), 0).r;
    return vec4f(sum.rgb / max(sum.a, 1e-7), 1.0) * alpha;
}

@fragment
fn fs_depth(@builtin(position) position: vec4f) -> WithDepth {
    return WithDepth(vec4f(0.0), textureLoad(first, vec2u(position.xy), 0).r);
}

@fragment
fn fs_second_depth(@builtin(position) position: vec4f) -> WithDepth {
    return WithDepth(vec4f(0.0), textureLoad(second, vec2u(position.xy), 0).r);
}
