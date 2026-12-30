// Puts textures as large as the canvas on it. See transparency.rs.

@group(0) @binding(0) var first: texture_2d<f32>;
@group(0) @binding(1) var second: texture_2d<f32>;

// One triangle that covers everything.
@vertex
fn vs_main(@builtin(vertex_index) index: u32) -> @builtin(position) vec4f {
    return vec4f(f32(index & 1u) * 4.0 - 1.0, f32(index >> 1u) * 4.0 - 1.0, 0.0, 1.0);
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
    if sum.a <= 0.0 || alpha <= 0.0 { discard; }
    return vec4f(sum.rgb / max(sum.a, 1e-7), 1.0) * alpha;
}

struct Depth {
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

@fragment
fn fs_depth(@builtin(position) position: vec4f) -> Depth {
    return Depth(vec4f(0.0), textureLoad(first, vec2u(position.xy), 0).r);
}
