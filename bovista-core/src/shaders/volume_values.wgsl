// What volumes of values and of colors have in common, but not those of labels. It's put
// before volume_raymarch.wgsl, with volume_scalar.wgsl or volume_rgba.wgsl.

alias Atlas = texture_3d<f32>;
alias Range = vec2f;

fn read_range(bits: vec2u) -> Range { return bitcast<vec2f>(bits); }

// Blend of the eight texels around a position in the atlas, for when
// atlas_sampler can't. No texel past `last` is read.
fn blend_texels(atlas_id: u32, position: vec3f, last: vec3f) -> Voxel {
    let low = vec3u(position - 0.5);
    let high = min(low + vec3u(1u), vec3u(last));
    let f = position - 0.5 - vec3f(low);
    let front = mix(
        mix(load_atlas(atlas_id, low), load_atlas(atlas_id, vec3u(high.x, low.yz)), f.x),
        mix(load_atlas(atlas_id, vec3u(low.x, high.y, low.z)), load_atlas(atlas_id, vec3u(high.xy, low.z)), f.x),
        f.y,
    );
    let back = mix(
        mix(load_atlas(atlas_id, vec3u(low.xy, high.z)), load_atlas(atlas_id, vec3u(high.x, low.y, high.z)), f.x),
        mix(load_atlas(atlas_id, vec3u(low.x, high.yz)), load_atlas(atlas_id, high), f.x),
        f.y,
    );
    return mix(front, back, f.z);
}

// Voxel at a position in an atlas, in texels. `last` is the center of the last
// texel that may be used.
fn sample_atlas(atlas_id: u32, position: vec3f, last: vec3f, linear: bool) -> Voxel {
    if !linear { return load_atlas(atlas_id, vec3u(position)); }
    if !FILTERABLE { return blend_texels(atlas_id, position, last); }
    // All atlases that are in use have the same size.
    let uvw = position / vec3f(textureDimensions(atlas0));
    if ATLAS_COUNT == 1u { return to_voxel(textureSampleLevel(atlas0, atlas_sampler, uvw, 0.0)); }
    switch atlas_id {
        case 1u: { return to_voxel(textureSampleLevel(atlas1, atlas_sampler, uvw, 0.0)); }
        case 2u: { return to_voxel(textureSampleLevel(atlas2, atlas_sampler, uvw, 0.0)); }
        case 3u: { return to_voxel(textureSampleLevel(atlas3, atlas_sampler, uvw, 0.0)); }
        default: { return to_voxel(textureSampleLevel(atlas0, atlas_sampler, uvw, 0.0)); }
    }
}

fn contrast_normalise(raw: f32) -> f32 {
    return clamp((raw - vt.contrast_min) / (vt.contrast_max - vt.contrast_min), 0.0, 1.0);
}

// The highest that values of a run get to with contrast_normalise.
fn highest_normalised(run: Run) -> f32 {
    return max(contrast_normalise(run.range.x), contrast_normalise(run.range.y));
}

fn sample_colormap(adjusted: f32) -> vec4f {
    return textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(adjusted), 0.5), 0.0);
}

// ── Isosurface ───────────────────────────────────────────────────────────────

fn is_inside(voxel: Voxel) -> bool {
    return contrast_normalise(value(voxel)) >= vol.iso_threshold;
}

// Whether no sample of a run can be in the surface.
fn is_outside(run: Run) -> bool {
    return highest_normalised(run) < vol.iso_threshold;
}

// Whether all samples of a run are in the same region, as far as that's known.
fn is_uniform(run: Run) -> bool { return is_outside(run); }

fn outside() -> u32 { return 0u; }
fn region_of(voxel: Voxel) -> u32 { return u32(is_inside(voxel)); }

// What the surface is a level of. It's 0 too where nothing is resident.
fn sample_field(vol_uv: vec3f, only: u32) -> f32 {
    let found = sample_at(vol_uv, LINEAR);
    if found.lod < 0 { return 0.0; }
    return contrast_normalise(value(found.voxel));
}

fn surface_look(voxel: Voxel) -> Look { return Look(surface_color(voxel), 0.2, 0.3); }

// Which of four samples has this value.
fn index_of(v: Four, wanted: f32) -> i32 {
    if value(v.a) == wanted { return 0; }
    if value(v.b) == wanted { return 1; }
    if value(v.c) == wanted { return 2; }
    return 3;
}

// ── Mode: translucent (also hosts debug modes 1/2/3) ─────────────────────────

@fragment
fn fs_translucent(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray(in.local_pos), 0u, false);
}

@fragment
fn fs_translucent_between(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray_between(in), 0u, true);
}

@fragment
fn fs_translucent_debug(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray(in.local_pos), vol.debug_mode, false);
}

@fragment
fn fs_translucent_debug_between(in: VertexOutput) -> @location(0) vec4<f32> {
    return translucent(setup_ray_between(in), vol.debug_mode, true);
}

// With constants for `debug_mode` and `between`, the compiler can leave out the rest. Code that
// never runs still costs registers, and with that, speed.
fn translucent(s: RaySetup, debug_mode: u32, between: bool) -> vec4<f32> {
    if !s.hit { discard; return vec4f(0.0); }

    var accum_color = vec3f(0.0);
    var accum_alpha = 0.0;
    var step_count  = 0u;
    var t = s.t_start;
    let linear = LINEAR;

    // Mode 2: atlas direct — bypass page table, sample atlas 0 directly.
    while debug_mode == 2u && t < s.t_exit && accum_alpha < vol.early_exit_alpha {
        let vol_uv     = uv_at(s, t);
        let atlas_dims = textureDimensions(atlas0);
        let voxel      = load_atlas(0u, min(vec3u(vol_uv * vec3f(atlas_dims)), atlas_dims - vec3u(1u)));
        if !is_clear(voxel) {
            let color = translucent_color(voxel, s.step_size);
            accum_color += (1.0 - accum_alpha) * color.a * color.rgb;
            accum_alpha += (1.0 - accum_alpha) * color.a;
        }
        t += s.step_size;
    }

    var ray = vec4f(accum_color, accum_alpha);
    while t < s.t_exit && ray.a < vol.early_exit_alpha {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident {
            step_count += 1u;
            if debug_mode == 1u {
                ray = behind(ray, vec4f(0.2, 0.2, 1.0, 1.0 - exp(-0.04 * vol.density_scale * run.advance)));
            }
            continue;
        }
        if is_run_clear(run) { continue; }

        var i = 0;
        for (; i + 3 < run.count && ray.a < vol.early_exit_alpha; i += 4) {
            let v = sample_four(run, i, linear);
            ray = translucent_step(ray, v.a, run, debug_mode);
            ray = translucent_step(ray, v.b, run, debug_mode);
            ray = translucent_step(ray, v.c, run, debug_mode);
            ray = translucent_step(ray, v.d, run, debug_mode);
            step_count += 4u;
        }
        for (; i < run.count && ray.a < vol.early_exit_alpha; i++) {
            ray = translucent_step(ray, sample_run(run, i, linear), run, debug_mode);
            step_count += 1u;
        }

        // Each sample stands for a whole step, so the last one reaches up to half a step
        // too far or not far enough. That would show as bands on what the ray ends at, so
        // add what's missing. If that's less than nothing, this takes it away again.
        if between && is_cut && t >= s.t_exit && ray.a < vol.early_exit_alpha {
            let voxel = sample_run(run, run.count - 1, linear);
            let last_t = max(t - run.advance, s.t_enter + 0.5 * s.step_size);
            if !is_clear(voxel) {
                ray = behind(ray, translucent_color(voxel, s.t_exit - last_t - 0.5 * run.advance));
            }
        }
    }

    if debug_mode == 3u {
        // Step-count heatmap, normalised against the largest LOD-0 dim.
        let max_dim = f32(max(vol.lod0_dims.x, max(vol.lod0_dims.y, vol.lod0_dims.z)));
        let s_norm = clamp(f32(step_count) / max_dim, 0.0, 1.0);
        let heat = vec3f(
            clamp(s_norm * 2.0 - 1.0, 0.0, 1.0),
            clamp(1.0 - abs(s_norm * 2.0 - 1.0), 0.0, 1.0),
            clamp(1.0 - s_norm * 2.0, 0.0, 1.0),
        );
        return vec4f(heat * vol.opacity, vol.opacity);
    }

    // The color is already premultiplied; scale both by per-visual opacity.
    return encode_output(ray * vol.opacity);
}

// Adds a color with straight alpha behind what a ray has gathered so far.
fn behind(ray: vec4f, color: vec4f) -> vec4f {
    return ray + (1.0 - ray.a) * color.a * vec4f(color.rgb, 1.0);
}

fn translucent_step(ray: vec4f, voxel: Voxel, run: Run, debug_mode: u32) -> vec4f {
    // Early exit happens between these, but should be as precise as without groups.
    if is_clear(voxel) || ray.a >= vol.early_exit_alpha { return ray; }
    var color = translucent_color(voxel, run.advance);
    if debug_mode == 1u {
        // Mode 1: LOD tinting.
        let lod_t = f32(run.lod) / max(f32(vt.lod_count) - 1.0, 1.0);
        color = vec4f(clamp(lod_t * 2.0, 0.0, 1.0), clamp(2.0 - lod_t * 2.0, 0.0, 1.0), 0.0, color.a);
    }
    return behind(ray, color);
}

// ── Modes: MIP and attenuated MIP ────────────────────────────────────────────

@fragment
fn fs_mip(in: VertexOutput) -> @location(0) vec4<f32> {
    return mip(in, false);
}

@fragment
fn fs_mip_depth(in: VertexOutput) -> WithDepth {
    return with_depth(mip(in, true));
}

@fragment
fn fs_mip_between(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray_between(in);
    if !s.hit { discard; return vec4f(0.0); }
    let front = highest_along(before(s), LOWEST, false);
    let both = highest_along(s, front, false);
    return rest(maximum_or_clear(front), maximum_or_clear(both));
}

fn mip(in: VertexOutput, needs_place: bool) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    return maximum_color(highest_along(s, LOWEST, needs_place));
}

// The highest voxel along a ray, or `start` if that's higher.
fn highest_along(s: RaySetup, start: Voxel, needs_place: bool) -> Voxel {
    var highest = start;
    var highest_t = s.t_start;
    var t = s.t_start;
    let linear = LINEAR;

    // All that's as high as the contrast limit is the same.
    while t < s.t_exit && value(highest) < vt.contrast_max {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident || run.range.y <= max(value(highest), vt.contrast_min) { continue; }

        var i = 0;
        for (; i + 3 < run.count; i += 4) {
            let v = sample_four(run, i, linear);
            let best = higher(higher(v.a, v.b), higher(v.c, v.d));
            if needs_place && value(best) > value(highest) {
                highest_t = run.t + run.advance * f32(i + index_of(v, value(best)));
            }
            highest = higher(highest, best);
        }
        for (; i < run.count; i++) {
            let voxel = sample_run(run, i, linear);
            if needs_place && value(voxel) > value(highest) { highest_t = run.t + run.advance * f32(i); }
            highest = higher(highest, voxel);
        }
    }
    shown = s.ray_origin + s.ray_dir * highest_t;
    return highest;
}

// vispy-style attenuated MIP. Attenuation is driven by accumulated *contrast-
// normalised density*, not by raw ray distance — so empty regions don't burn
// through the attenuation budget.
@fragment
fn fs_attenuated_mip(in: VertexOutput) -> @location(0) vec4<f32> {
    return attenuated_mip(in);
}

@fragment
fn fs_attenuated_mip_depth(in: VertexOutput) -> WithDepth {
    return with_depth(attenuated_mip(in));
}

@fragment
fn fs_attenuated_mip_between(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray_between(in);
    if !s.hit { discard; return vec4f(0.0); }
    let front = attenuate_along(before(s), AttenuatedRay(LOWEST, 0.0, 0.0), length_of(whole));
    let both = attenuate_along(s, front, length_of(whole));
    return rest(maximum_or_clear(front.highest), maximum_or_clear(both.highest));
}

fn length_of(s: RaySetup) -> f32 { return max(s.t_exit - s.t_start, 1e-9); }

fn attenuated_mip(in: VertexOutput) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    let ray = attenuate_along(s, AttenuatedRay(LOWEST, 0.0, s.t_start), length_of(s));
    shown = s.ray_origin + s.ray_dir * ray.t;
    return maximum_color(ray.highest);
}

// Goes on from `start`. Attenuation depends on the length of the whole ray.
fn attenuate_along(s: RaySetup, start: AttenuatedRay, ray_length: f32) -> AttenuatedRay {
    var ray = start;
    var t = s.t_start;
    let linear = LINEAR;
    let inv_ray_len = 1.0 / ray_length;

    while t < s.t_exit && !is_done(ray) {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        // Values below the contrast limits don't attenuate, and can't be seen
        // unless they're negative, since attenuation brings those up.
        if !run.resident || (run.range.y <= vt.contrast_min && vt.contrast_min >= 0.0) { continue; }

        let weight = run.advance * inv_ray_len;
        var i = 0;
        for (; i + 3 < run.count && !is_done(ray); i += 4) {
            let v = sample_four(run, i, linear);
            ray = attenuated_step(ray, v.a, weight, run.t + run.advance * f32(i));
            ray = attenuated_step(ray, v.b, weight, run.t + run.advance * f32(i + 1));
            ray = attenuated_step(ray, v.c, weight, run.t + run.advance * f32(i + 2));
            ray = attenuated_step(ray, v.d, weight, run.t + run.advance * f32(i + 3));
        }
        for (; i < run.count; i++) {
            ray = attenuated_step(ray, sample_run(run, i, linear), weight, run.t + run.advance * f32(i));
        }
    }
    return ray;
}

struct AttenuatedRay {
    // After attenuation.
    highest: Voxel,
    // Normalised density so far.
    sum: f32,
    // Where the highest is along the ray.
    t: f32,
}

// Whether further samples can't beat the highest: attenuation only grows.
fn is_done(ray: AttenuatedRay) -> bool {
    return value(ray.highest) > vt.contrast_max * exp(-vol.attenuation * ray.sum);
}

fn attenuated_step(ray: AttenuatedRay, voxel: Voxel, weight: f32, t: f32) -> AttenuatedRay {
    let sum = ray.sum + weight * contrast_normalise(value(voxel));
    let scale = exp(-vol.attenuation * sum);
    // The same as is_done, for each sample: voxels above the contrast limits could still
    // beat it, so the result would depend on how samples are grouped.
    if value(ray.highest) > vt.contrast_max * scale { return AttenuatedRay(ray.highest, sum, ray.t); }
    let seen = dimmed(voxel, scale);
    return AttenuatedRay(higher(ray.highest, seen), sum, select(ray.t, t, value(seen) > value(ray.highest)));
}

// Like maximum_color, but for a part of a ray.
fn maximum_or_clear(highest: Voxel) -> vec4f {
    if value(highest) <= vt.contrast_min { return vec4f(0.0); }
    return encode_output(projected_color(highest) * vol.opacity);
}

fn maximum_color(highest: Voxel) -> vec4f {
    // Rays that never rise above the contrast floor show whatever is behind the
    // volume instead of painting an opaque box.
    if value(highest) <= vt.contrast_min { discard; }
    return encode_output(projected_color(highest) * vol.opacity);
}

// ── Mode: minIP ──────────────────────────────────────────────────────────────

@fragment
fn fs_minip(in: VertexOutput) -> @location(0) vec4<f32> {
    return minip(in, false);
}

@fragment
fn fs_minip_depth(in: VertexOutput) -> WithDepth {
    return with_depth(minip(in, true));
}

fn minip(in: VertexOutput, needs_place: bool) -> vec4f {
    let s = setup_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }

    var lowest = HIGHEST;
    var lowest_t = s.t_start;
    var t = s.t_start;
    let linear = LINEAR;

    while t < s.t_exit && value(lowest) > vt.contrast_min {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident || run.range.x >= min(value(lowest), vt.contrast_max) { continue; }

        var i = 0;
        for (; i + 3 < run.count; i += 4) {
            let v = sample_four(run, i, linear);
            let best = lower(lower(v.a, v.b), lower(v.c, v.d));
            if needs_place && value(best) < value(lowest) {
                lowest_t = run.t + run.advance * f32(i + index_of(v, value(best)));
            }
            lowest = lower(lowest, best);
        }
        for (; i < run.count; i++) {
            let voxel = sample_run(run, i, linear);
            if needs_place && value(voxel) < value(lowest) { lowest_t = run.t + run.advance * f32(i); }
            lowest = lower(lowest, voxel);
        }
    }
    shown = s.ray_origin + s.ray_dir * lowest_t;

    // Like MIP: rays that never drop below the contrast ceiling show nothing.
    if value(lowest) >= vt.contrast_max { discard; }
    return encode_output(projected_color(lowest) * vol.opacity);
}

// ── Mode: average ────────────────────────────────────────────────────────────

@fragment
fn fs_average(in: VertexOutput) -> @location(0) vec4<f32> {
    return average(setup_ray(in.local_pos), 1.0);
}

// Every part of the ray counts the same, so what a ray ends at counts for the rest of it.
@fragment
fn fs_average_between(in: VertexOutput) -> @location(0) vec4<f32> {
    let s = setup_ray_between(in);
    return average(s, coverage);
}

fn average(s: RaySetup, weight: f32) -> vec4f {
    if !s.hit { discard; return vec4f(0.0); }

    var sum = Voxel();
    var n   = 0;
    var t = s.t_start;
    let linear = LINEAR;

    while t < s.t_exit {
        let run = start_run(s, t, linear);
        t += run.advance * f32(run.count);
        if !run.resident { continue; }

        var i = 0;
        for (; i + 3 < run.count; i += 4) {
            let v = sample_four(run, i, linear);
            sum += (v.a + v.b) + (v.c + v.d);
        }
        for (; i < run.count; i++) { sum += sample_run(run, i, linear); }
        n += run.count;
    }

    if n == 0 { discard; }
    // The weight isn't part of the color, so it comes after encoding.
    return encode_output(projected_color(sum / f32(n)) * vol.opacity) * weight;
}
