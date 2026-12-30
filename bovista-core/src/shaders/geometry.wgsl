// Markers, line segments, meshes and sprites. See visuals/geometry.rs.
// surfaces.wgsl is put before this file.
//
// Colors are display values with straight alpha; `shade` turns them into what
// the blend mode expects.

struct Geometry {
    // The camera's, or from pixels to clip space for visuals in screen space.
    view_proj: mat4x4<f32>,
    model: mat4x4<f32>,
    // Camera position (w = 1), or view direction if orthographic (w = 0).
    eye: vec4<f32>,
    // Direction towards the light; w = 0 turns lighting off.
    light: vec4<f32>,
    // Viewport size in pixels.
    viewport: vec2<f32>,
    // Pixels per world unit, at distance 1 if in perspective.
    pixel_scale: f32,
    opacity: f32,
    // Markers: smallest and largest diameter in pixels. Segments: width.
    size_limits: vec2<f32>,
    // Width of antialiased edges, in pixels.
    antialias: f32,
    // 0: premultiplied output. 1: over white, the identity of the minimum and
    // multiplicative blend modes. 2: opaque.
    matte: u32,
    // In the space of the data.
    clip: ClipUniforms,
}
@group(1) @binding(0) var<uniform> geometry: Geometry;
@group(1) @binding(1) var mesh_texture: texture_2d<f32>;
@group(1) @binding(2) var mesh_sampler: sampler;
// Where rays enter and leave the region to show. See clip_span.wgsl.
@group(1) @binding(3) var clip_region: texture_2d<f32>;

fn shade(color: vec4f) -> vec4f {
    let a = clamp(color.a, 0.0, 1.0) * geometry.opacity;
    if geometry.matte == 1u { return vec4f(mix(vec3f(1.0), color.rgb, a), a); }
    if geometry.matte == 2u { return vec4f(color.rgb, 1.0); }
    return vec4f(color.rgb * a, a);
}

// How far inside one of the planes a point in the space of the data is; negative if it's
// outside. What's in a face counts as inside, whichever way that's rounded.
fn inside_plane(i: u32, position: vec3f) -> f32 {
    let plane = geometry.clip.planes[i];
    let margin = 1e-6 * (dot(abs(plane.xyz), abs(position)) + abs(plane.w));
    return dot(plane.xyz, position) + plane.w + margin;
}

fn is_outside_planes(position: vec3f) -> bool {
    for (var i = 0u; i < geometry.clip.count; i++) {
        if inside_plane(i, position) < 0.0 { return true; }
    }
    return false;
}

// Whether something that's shown or hidden as a whole is outside of the clip region, by its
// position in the space of the data and in clip space. It can be visible with that off screen,
// where the texture has nothing, so this goes by planes if it can. For regions with many faces,
// those planes are only around it, and markers that are off screen may show a bit too soon.
fn is_anchor_clipped(position: vec3f, clip: vec4f) -> bool {
    if is_outside_planes(position) { return true; }
    let is_on_screen = all(abs(clip.xy) <= vec2f(clip.w));
    return geometry.clip.has_texture != 0u && is_on_screen && is_outside_region(clip, geometry.view_proj);
}

// Two triangles covering [-1, 1]².
fn quad_corner(index: u32) -> vec2f {
    let x = f32(index == 1u || index == 2u || index == 4u);
    let y = f32(index == 2u || index == 4u || index == 5u);
    return vec2f(x, y) * 2.0 - 1.0;
}

// The functions surface_... give what the fragment entry points return and a depth, for
// those that transparency.rs adds. A pipeline's depth bias doesn't change depths that come
// from a shader, so they include the one that the visual has in geometry.rs. This is its unit.
const DEPTH_STEP = 1.0 / 16777216.0;

// Outside of the view, so the primitive is dropped.
const NOWHERE = vec4f(2.0, 2.0, 2.0, 1.0);

// ── Markers ──────────────────────────────────────────────────────────────────

struct MarkerInput {
    @builtin(vertex_index) index: u32,
    @location(0) center: vec3f,
    @location(1) size: f32,
    @location(2) face: vec4f,
    @location(3) edge: vec4f,
    @location(4) edge_width: f32,
    @location(5) symbol: u32,
}

struct MarkerOutput {
    @builtin(position) clip_position: vec4f,
    // Pixels from the center, y down.
    @location(0) offset: vec2f,
    @location(1) @interpolate(flat) size: f32,
    @location(2) @interpolate(flat) edge_width: f32,
    @location(3) @interpolate(flat) face: vec4f,
    @location(4) @interpolate(flat) edge: vec4f,
    @location(5) @interpolate(flat) symbol: u32,
    // Depth of a sphere's nearest point, relative to its center.
    @location(6) @interpolate(flat) bulge: f32,
}

@vertex
fn vs_marker(in: MarkerInput) -> MarkerOutput {
    var out: MarkerOutput;
    let world = geometry.model * vec4f(in.center, 1.0);
    let clip = geometry.view_proj * world;
    let true_size = in.size * geometry.pixel_scale / clip.w;
    if clip.w <= 0.0 || in.size <= 0.0 || is_anchor_clipped(in.center, clip) {
        out.clip_position = NOWHERE;
        return out;
    }
    let size = clamp(true_size, geometry.size_limits.x, geometry.size_limits.y);
    var edge_width = in.edge_width / in.size * size;
    if size != true_size {
        // Keep the edge visible, but don't let it swallow the marker.
        edge_width = min(max(edge_width, 0.5 * geometry.size_limits.x), 0.5 * size);
        if in.edge_width == 0.0 { edge_width = 0.0; }
    }

    // Extra room for the edge, which is centered on the outline, on the long
    // tips of stars and triangles.
    let half_extent = 0.5 * size + 2.0 * (edge_width + 1.5 * geometry.antialias);
    out.offset = quad_corner(in.index) * half_extent;
    let ndc = clip.xyz / clip.w;
    let shift = out.offset * vec2f(2.0, -2.0) / geometry.viewport;
    out.clip_position = vec4f(ndc.xy + shift, ndc.z, 1.0);

    let to_eye = select(-geometry.eye.xyz, normalize(geometry.eye.xyz - world.xyz), geometry.eye.w > 0.0);
    let front = geometry.view_proj * vec4f(world.xyz + to_eye * 0.5 * in.size, 1.0);
    out.bulge = select(0.0, front.z / front.w - ndc.z, front.w > 0.0);

    out.size = size;
    out.edge_width = edge_width;
    out.face = in.face;
    out.edge = in.edge;
    out.symbol = in.symbol;
    return out;
}

const SQRT2 = 1.4142135623730951;
const SQRT3 = 1.7320508075688772;
const PI = 3.141592653589793;

fn arrow_distance(p: vec2f, s: f32) -> f32 {
    let tip = abs(p.x) + abs(p.y) - s / 2.0;
    let notch = p.x + 0.25 * s + abs(p.y) - s / 2.0;
    return max(tip, -notch) / SQRT2;
}

fn bar_distance(p: vec2f, s: f32) -> f32 {
    return max(abs(p.x) - s / 6.0, abs(p.y) - s / 2.0);
}

fn triangle_distance(p: vec2f, s: f32) -> f32 {
    let height = s * SQRT3 / 2.0;
    let y = p.y - height / 6.0;
    let slanted = SQRT3 / 2.0 * abs(p.x) - 0.5 * y + height / 6.0 - height / 2.0;
    return max(slanted, p.y - height / 2.0);
}

fn star_distance(p: vec2f, s: f32) -> f32 {
    var distance = 1e9;
    let q = vec2f(p.x, p.y - 0.05 * s);
    for (var i = 0; i < 5; i++) {
        let angle = f32(i) * 2.0 * PI / 5.0;
        let spike = vec2f(cos(angle) * q.x - sin(angle) * q.y, sin(angle) * q.x + cos(angle) * q.y);
        let side = cos(PI / 10.0) * abs(spike.x) - sin(PI / 10.0) * (spike.y + s / 2.0);
        distance = min(distance, max(spike.y - s / 10.0, side));
    }
    return distance;
}

fn clobber_distance(p: vec2f, s: f32) -> f32 {
    let shift = 0.36 / SQRT3 * s;
    let q = p - vec2f(0.0, 0.25 * shift);
    var distance = 1e9;
    for (var i = 0; i < 3; i++) {
        let angle = -PI / 2.0 + f32(i) * 2.0 * PI / 3.0;
        distance = min(distance, length(q - vec2f(cos(angle), sin(angle)) * shift) - 0.32 * s);
    }
    return distance;
}

fn tailed_arrow_distance(p: vec2f, s: f32) -> f32 {
    let head = arrow_distance(p, s);
    let tail = max(max(abs(p.y) - s / 8.0 / SQRT2, -p.x - s / 2.0), (p.x + abs(p.y) - s / 2.0) / SQRT2);
    return min(head, tail);
}

// Signed distance in pixels to the outline of a marker of diameter `s`. The
// shapes, and their order in `Symbol`, are vispy's.
fn marker_distance(symbol: u32, p: vec2f, s: f32) -> f32 {
    switch symbol {
        case 1u: { return arrow_distance(p, s); }
        case 2u: { return max(length(p) - s / 2.0, s / 4.0 - length(p)); }
        case 3u: { return clobber_distance(p, s); }
        case 4u: { return max(abs(p.x), abs(p.y)) - s / 2.0; }
        case 5u: { return (abs(p.x) + abs(p.y) - s / 2.0) / SQRT2; }
        case 6u: { return bar_distance(p, s); }
        case 7u: { return bar_distance(p.yx, s); }
        case 8u: { return min(bar_distance(p, s), bar_distance(p.yx, s)); }
        case 9u: { return tailed_arrow_distance(p, s); }
        case 10u: {
            let q = vec2f(p.x + p.y, p.y - p.x) / SQRT2;
            return min(bar_distance(q, s), bar_distance(q.yx, s));
        }
        case 11u: { return triangle_distance(p, s); }
        case 12u: { return triangle_distance(vec2f(p.x, -p.y), s); }
        case 13u: { return star_distance(p, s); }
        default: { return length(p) - s / 2.0; }
    }
}

// Straight-alpha color of a marker, before opacity.
fn marker_color(in: MarkerOutput, face: vec4f, edge_color: vec4f) -> vec4f {
    let r = marker_distance(in.symbol, in.offset, in.size);
    let aa = max(geometry.antialias, 1e-3);
    let half_edge = 0.5 * in.edge_width;
    if in.edge_width <= 0.0 {
        let fade = max(1.0 + r / aa, 0.0);
        if r > geometry.antialias { return vec4f(0.0); }
        return vec4f(face.rgb, face.a * exp(-fade * fade));
    }
    if r > half_edge + geometry.antialias { return vec4f(0.0); }
    let edge = vec4f(edge_color.rgb, edge_color.a * min(in.edge_width, 1.0));
    let fade = max(abs(r) - max(half_edge - geometry.antialias, 0.0), 0.0) / aa;
    let strength = exp(-fade * fade);
    if r > 0.0 { return vec4f(edge.rgb, edge.a * strength); }
    // Weigh colors by alpha, so a transparent face doesn't tint the edge.
    let a = mix(face.a, edge.a, strength);
    let rgb = mix(face.rgb * face.a, edge.rgb * edge.a, strength) / max(a, 1e-6);
    return vec4f(rgb, a);
}

@fragment
fn fs_marker(in: MarkerOutput) -> @location(0) vec4f {
    return surface_marker(in).color;
}

fn surface_marker(in: MarkerOutput) -> WithDepth {
    let color = marker_color(in, in.face, in.edge);
    if color.a <= 0.0 { discard; }
    return WithDepth(shade(color), in.clip_position.z);
}

// Markers lit like spheres, whatever their shape, that intersect like spheres.
@fragment
fn fs_marker_spherical(in: MarkerOutput) -> WithDepth {
    return surface_marker_spherical(in);
}

fn surface_marker_spherical(in: MarkerOutput) -> WithDepth {
    let p = clamp(in.offset / (0.5 * in.size), vec2f(-1.0), vec2f(1.0));
    let normal = vec3f(p, sqrt(max(1.0 - dot(p, p), 0.0)));
    let light = normalize(vec3f(1.0, -1.0, 1.0));
    let diffuse = 0.3 + max(dot(normal, light), 0.0);
    let specular = pow(max(-reflect(light, normal).z, 0.0), 80.0);
    let color = marker_color(
        in,
        vec4f(in.face.rgb * diffuse + specular, in.face.a),
        vec4f(in.edge.rgb * diffuse + specular, in.edge.a),
    );
    if color.a <= 0.0 { discard; }
    return WithDepth(
        shade(vec4f(min(color.rgb, vec3f(1.0)), color.a)),
        clamp(in.clip_position.z + normal.z * in.bulge, 0.0, 1.0),
    );
}

// ── Segments ─────────────────────────────────────────────────────────────────

struct SegmentInput {
    @builtin(vertex_index) index: u32,
    @location(0) start: vec3f,
    @location(1) end: vec3f,
    @location(2) start_color: vec4f,
    @location(3) end_color: vec4f,
    // The far ends of the segments joined to this one's start and end.
    // Equal to the start or end itself if there is none.
    @location(4) before: vec3f,
    @location(5) after: vec3f,
}

struct SegmentOutput {
    @builtin(position) clip_position: vec4f,
    // Pixels along the segment from its start, and across it.
    @location(0) along: vec2f,
    @location(1) @interpolate(flat) segment_length: f32,
    @location(2) @interpolate(flat) start_color: vec4f,
    @location(3) @interpolate(flat) end_color: vec4f,
    // Pixels from the start to `before`, and from the end to `after`, in the
    // coordinates of `along`. Zero if there's nothing to join.
    @location(4) @interpolate(flat) before: vec2f,
    @location(5) @interpolate(flat) after: vec2f,
    // The same place as clip_position, which is in pixels once it's in the fragment shader.
    @location(6) screen: vec2f,
    // z / w and 1 / w at the start and end, which are linear on screen.
    @location(7) @interpolate(flat) start_depth: vec2f,
    @location(8) @interpolate(flat) end_depth: vec2f,
}

// Whether the pixel at `from_joint` is left to the joined segment. Both ends
// have round caps, so without this translucent lines would be drawn twice at
// every joint. `inward` is the direction from the joint into this segment.
fn belongs_to_neighbor(from_joint: vec2f, inward: vec2f, neighbor: vec2f) -> bool {
    let len = length(neighbor);
    if len < 1e-3 { return false; }
    let along_neighbor = dot(from_joint, neighbor / len);
    return along_neighbor <= len && along_neighbor > dot(from_joint, inward);
}

// Shorten `kept`, the visible part of a segment as fractions of its length, to
// where a value that goes from `a` to `b` along the segment isn't negative.
fn cut(kept: vec2f, a: f32, b: f32) -> vec2f {
    if a < 0.0 && b < 0.0 { return vec2f(1.0, 0.0); }
    if a < 0.0 { return vec2f(max(kept.x, a / (a - b)), kept.y); }
    if b < 0.0 { return vec2f(kept.x, min(kept.y, a / (a - b))); }
    return kept;
}

@vertex
fn vs_segment(in: SegmentInput) -> SegmentOutput {
    var out: SegmentOutput;
    let transform = geometry.view_proj * geometry.model;
    let whole_a = transform * vec4f(in.start, 1.0);
    let whole_b = transform * vec4f(in.end, 1.0);
    // Cut at the near plane, as points behind the camera have no screen
    // position, and at the planes of the clip region.
    var kept = cut(vec2f(0.0, 1.0), whole_a.z, whole_b.z);
    for (var i = 0u; i < geometry.clip.count; i++) {
        kept = cut(kept, inside_plane(i, in.start), inside_plane(i, in.end));
    }
    if kept.x >= kept.y {
        out.clip_position = NOWHERE;
        return out;
    }
    let a = mix(whole_a, whole_b, kept.x);
    let b = mix(whole_a, whole_b, kept.y);
    out.start_color = mix(in.start_color, in.end_color, kept.x);
    out.end_color = mix(in.start_color, in.end_color, kept.y);

    let start = a.xyz / a.w;
    let end = b.xyz / b.w;
    let across_screen = (end.xy - start.xy) * 0.5 * geometry.viewport;
    let len = length(across_screen);
    let direction = select(vec2f(1.0, 0.0), across_screen / max(len, 1e-9), len > 1e-6);
    let normal = vec2f(-direction.y, direction.x);

    // Room for round caps, which also join connected segments.
    let radius = 0.5 * geometry.size_limits.x + geometry.antialias;
    let corner = quad_corner(in.index);
    let along = select(-radius, len + radius, corner.x > 0.0);
    out.along = vec2f(along, corner.y * radius);
    out.segment_length = len;
    out.before = vec2f(0.0);
    out.after = vec2f(0.0);
    let before = transform * vec4f(in.before, 1.0);
    if before.z >= 0.0 && kept.x == 0.0 {
        let offset = (before.xy / before.w - start.xy) * 0.5 * geometry.viewport;
        out.before = vec2f(dot(offset, direction), dot(offset, normal));
    }
    let after = transform * vec4f(in.after, 1.0);
    if after.z >= 0.0 && kept.y == 1.0 {
        let offset = (after.xy / after.w - end.xy) * 0.5 * geometry.viewport;
        out.after = vec2f(dot(offset, direction), dot(offset, normal));
    }
    let shift = (direction * along + normal * out.along.y) * 2.0 / geometry.viewport;
    out.clip_position = vec4f(start.xy + shift, select(start.z, end.z, corner.x > 0.0), 1.0);
    out.screen = out.clip_position.xy;
    out.start_depth = vec2f(start.z, 1.0 / a.w);
    out.end_depth = vec2f(end.z, 1.0 / b.w);
    return out;
}

@fragment
fn fs_segment(in: SegmentOutput) -> @location(0) vec4f {
    return surface_segment(in).color;
}

fn surface_segment(in: SegmentOutput) -> WithDepth {
    let past_end = max(max(-in.along.x, in.along.x - in.segment_length), 0.0);
    let distance = length(vec2f(past_end, in.along.y)) - 0.5 * geometry.size_limits.x;
    let coverage = clamp(0.5 - distance / max(geometry.antialias, 1e-3), 0.0, 1.0);
    let fraction = clamp(in.along.x / max(in.segment_length, 1e-6), 0.0, 1.0);
    let color = mix(in.start_color, in.end_color, fraction);
    let a = clamp(color.a, 0.0, 1.0) * coverage;
    if a <= 0.0
        || belongs_to_neighbor(in.along, vec2f(1.0, 0.0), in.before)
        || belongs_to_neighbor(in.along - vec2f(in.segment_length, 0.0), vec2f(-1.0, 0.0), in.after)
    {
        discard;
    }
    // Planes have cut it already, but there's more to cut if the region has many faces.
    if geometry.clip.has_texture != 0u {
        let depth = mix(in.start_depth, in.end_depth, fraction);
        if is_outside_region(vec4f(in.screen, depth.x, 1.0) / depth.y, geometry.view_proj) { discard; }
    }
    return WithDepth(shade(vec4f(color.rgb, a)), in.clip_position.z);
}

// ── Mesh ─────────────────────────────────────────────────────────────────────

struct MeshInput {
    @location(0) position: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    @location(3) uv: vec2f,
}

struct MeshOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) world: vec3f,
    @location(1) normal: vec3f,
    @location(2) color: vec4f,
    @location(3) uv: vec2f,
    // In the space of the data.
    @location(4) position: vec3f,
    // The same as clip_position, which is in pixels once it's in the fragment shader.
    @location(5) in_clip_space: vec4f,
}

@vertex
fn vs_mesh(in: MeshInput) -> MeshOutput {
    var out: MeshOutput;
    let world = geometry.model * vec4f(in.position, 1.0);
    out.clip_position = geometry.view_proj * world;
    out.in_clip_space = out.clip_position;
    out.world = world.xyz;
    // Transforming normals takes the inverse transpose; the cofactor matrix is
    // that, up to scale.
    let m = mat3x3f(geometry.model[0].xyz, geometry.model[1].xyz, geometry.model[2].xyz);
    out.normal = mat3x3f(cross(m[1], m[2]), cross(m[2], m[0]), cross(m[0], m[1])) * in.normal;
    out.color = in.color;
    out.uv = in.uv;
    out.position = in.position;
    return out;
}

@fragment
fn fs_mesh(in: MeshOutput) -> @location(0) vec4f {
    return surface_mesh(in).color;
}

fn surface_mesh(in: MeshOutput) -> WithDepth {
    var color = in.color * textureSample(mesh_texture, mesh_sampler, in.uv);
    let slope = max(abs(dpdx(in.clip_position.z)), abs(dpdy(in.clip_position.z)));
    let depth = clamp(in.clip_position.z + 4.0 * DEPTH_STEP + 2.0 * slope, 0.0, 1.0);
    if color.a <= 0.0 { discard; }
    if geometry.clip.has_texture != 0u {
        if is_outside_region(in.in_clip_space, geometry.view_proj) { discard; }
    } else if is_outside_planes(in.position) {
        discard;
    }
    if geometry.light.w > 0.0 {
        var normal = in.normal / max(length(in.normal), 1e-9);
        // Both sides are lit.
        let to_eye = select(-geometry.eye.xyz, geometry.eye.xyz - in.world, geometry.eye.w > 0.0);
        if dot(normal, to_eye) < 0.0 { normal = -normal; }
        color = vec4f(color.rgb * (0.25 + 0.7 * max(dot(normal, geometry.light.xyz), 0.0)), color.a);
    }
    return WithDepth(shade(color), depth);
}

// ── Sprites ──────────────────────────────────────────────────────────────────

struct SpriteInput {
    @builtin(vertex_index) index: u32,
    @location(0) anchor: vec3f,
    // Rectangle in pixels relative to the anchor, y down: left, top, width, height.
    @location(1) rect: vec4f,
    // Rectangle in the texture: left, top, width, height.
    @location(2) uv: vec4f,
    @location(3) color: vec4f,
    // Clockwise around the anchor, in radians.
    @location(4) rotation: f32,
}

struct SpriteOutput {
    @builtin(position) clip_position: vec4f,
    @location(0) uv: vec2f,
    @location(1) @interpolate(flat) color: vec4f,
}

@vertex
fn vs_sprite(in: SpriteInput) -> SpriteOutput {
    var out: SpriteOutput;
    let clip = geometry.view_proj * (geometry.model * vec4f(in.anchor, 1.0));
    if clip.z < 0.0 || is_anchor_clipped(in.anchor, clip) {
        out.clip_position = NOWHERE;
        return out;
    }
    var origin = (clip.xy / clip.w * vec2f(0.5, -0.5) + 0.5) * geometry.viewport;
    if in.rotation == 0.0 {
        // Match texels to pixels, which keeps text sharp.
        origin = round(origin + in.rect.xy) - in.rect.xy;
    }
    let corner = quad_corner(in.index) * 0.5 + 0.5;
    let p = in.rect.xy + corner * in.rect.zw;
    let c = cos(in.rotation);
    let s = sin(in.rotation);
    let pixel = origin + vec2f(c * p.x - s * p.y, s * p.x + c * p.y);
    let ndc = (pixel / geometry.viewport - 0.5) * vec2f(2.0, -2.0);
    out.clip_position = vec4f(ndc, clip.z / clip.w, 1.0);
    out.uv = in.uv.xy + corner * in.uv.zw;
    out.color = in.color;
    return out;
}

@fragment
fn fs_sprite(in: SpriteOutput) -> @location(0) vec4f {
    return surface_sprite(in).color;
}

fn surface_sprite(in: SpriteOutput) -> WithDepth {
    // The texture has premultiplied alpha, so that its edges filter correctly.
    let texel = textureSample(mesh_texture, mesh_sampler, in.uv);
    if texel.a <= 0.0 { discard; }
    let depth = clamp(in.clip_position.z - 8.0 * DEPTH_STEP, 0.0, 1.0);
    return WithDepth(shade(vec4f(texel.rgb / texel.a, texel.a) * in.color), depth);
}
