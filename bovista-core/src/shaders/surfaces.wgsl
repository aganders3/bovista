// The camera, and what's needed to draw see-through surfaces whatever their order. It's put
// before the shaders of all visuals but the simplest. See transparency.rs.

struct CameraUniforms {
    view_proj: mat4x4<f32>,
    // Nearest and farthest distance in view if in perspective, else 1 and 1.
    distances: vec2<f32>,
}

@group(0) @binding(0)
var<uniform> camera: CameraUniforms;

// Depths to draw between. Only fs_..._between uses both: fs_..._peeled just the first.
// Either can also be a single texel for the whole canvas.
@group(3) @binding(0) var depth_from: texture_2d<f32>;
@group(3) @binding(1) var depth_to: texture_2d<f32>;

fn load_depth(depths: texture_2d<f32>, pixel: vec2f) -> f32 {
    return textureLoad(depths, min(vec2u(pixel), textureDimensions(depths) - vec2u(1u)), 0).r;
}

struct WithDepth {
    // Premultiplied.
    @location(0) color: vec4f,
    @builtin(frag_depth) depth: f32,
}

// What's at least this opaque hides what's behind it. The rest rounds to that.
const OPAQUE = 0.998;
// And what's less opaque than this isn't there.
const INVISIBLE = 0.002;
// Depths closer than this are the same, as a depth buffer rounds them.
const SAME_DEPTH = 1e-7;

fn opaque_part(surface: WithDepth) -> WithDepth {
    if surface.color.a < OPAQUE { discard; }
    return surface;
}

// The renderer draws the nearest of these, so all that's needed is to leave out those that
// it has drawn before.
fn peeled_part(surface: WithDepth, pixel: vec2f) -> WithDepth {
    let last = load_depth(depth_from, pixel);
    if surface.color.a >= OPAQUE || surface.color.a < INVISIBLE { discard; }
    if last > 0.0 && surface.depth <= last + SAME_DEPTH { discard; }
    return surface;
}

struct Weighted {
    @location(0) sum: vec4f,
    @location(1) alpha: f32,
    @builtin(frag_depth) depth: f32,
}

fn weighted_part(surface: WithDepth) -> Weighted {
    if surface.color.a >= OPAQUE || surface.color.a < INVISIBLE { discard; }
    // 0 for the nearest distance in view, and 1 for the farthest.
    let near = camera.distances.x;
    let far = camera.distances.y;
    let distance = near * surface.depth / (far - surface.depth * (far - near));
    // As in McGuire and Bavoil (2013), but with limits that thousands of surfaces don't
    // exceed those of half floats with.
    let weight = clamp(10.0 * pow(clamp(1.0 - distance, 0.0, 1.0), 3.0), 1e-3, 10.0);
    return Weighted(surface.color * weight, surface.color.a, surface.depth);
}
