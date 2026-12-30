// What virtual_tile.wgsl does with voxels that hold a value or a color. That shader is
// compiled with either this file or slice_labels.wgsl.

alias Atlas = texture_3d<f32>;
alias Texel = vec4f;

// What to blend for a voxel: a premultiplied color in Rgba mode, and just the value,
// in x, otherwise.
fn decode(texel: vec4f) -> vec4f {
    if vt.color_mode != 3u { return vec4f(texel.r, 0.0, 0.0, 0.0); }
    return vec4f(texel.rgb * texel.a, texel.a);
}

// Position in the colormap of a value.
fn normalised(value: f32) -> f32 {
    return clamp((value - vt.contrast_min) / (vt.contrast_max - vt.contrast_min), 0.0, 1.0);
}
fn sample_colormap(position: f32) -> vec4f {
    return textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(position), 0.5), 0.0);
}

// Trilinear blend of the voxels of `lod` around `vol_uv`. Tiles have no borders
// in the atlas, so each voxel is looked up. The ones that aren't resident are
// left out; `fallback` is for when none is.
fn sample_linear(vol_uv: vec3f, lod: i32, fallback: vec4f) -> vec4f {
    let info = vt.lods[lod];
    let last = info.volume_dims - vec3u(1u);
    let p = clamp(vol_uv * info.uv_to_voxel - 0.5, vec3f(0.0), vec3f(last));
    let low = vec3u(p);
    let high = min(low + vec3u(1u), last);
    let fraction = p - vec3f(low);
    let low_tile = low / info.tile_dims;
    let low_entry = page_entry(low_tile, lod);

    var sum = vec4f(0.0);
    var total = 0.0;
    for (var i = 0u; i < 8u; i++) {
        let up = vec3<bool>((i & 1u) != 0u, (i & 2u) != 0u, (i & 4u) != 0u);
        let w = select(1.0 - fraction, fraction, up);
        let weight = w.x * w.y * w.z;
        if weight <= 0.0 { continue; }
        let voxel = select(low, high, up);
        let tile = voxel / info.tile_dims;
        var entry = low_entry;
        if any(tile != low_tile) { entry = page_entry(tile, lod); }
        if entry.r == 0u { continue; }
        sum += weight * decode(load_voxel(entry, voxel - tile * info.tile_dims));
        total += weight;
    }
    if total <= 0.0 { return fallback; }
    return sum / total;
}

// Color of a pixel at `vol_uv`, premultiplied.
fn voxel_color(found: Sample, vol_uv: vec3f) -> vec4f {
    let lod_idx = found.lod;
    var value = vec4f(0.0);
    if lod_idx >= 0 {
        value = decode(found.texel);
        if vt.interpolate != 0u { value = sample_linear(vol_uv, lod_idx, value); }
    }

    // Rgba: each channel goes through the contrast limits, and through that channel of
    // the colormap. Colors are display values, so there's nothing to encode.
    if vt.color_mode == 3u {
        if value.a <= 0.0 { return vec4f(0.0); }
        let rgb = value.rgb / value.a;
        let mapped = vec3f(sample_colormap(normalised(rgb.r)).r,
                           sample_colormap(normalised(rgb.g)).g,
                           sample_colormap(normalised(rgb.b)).b);
        return vec4f(mapped * value.a, value.a) * vt.opacity;
    }

    // Nothing resident here yet: leave the pixel alone (debug mode tints it).
    if lod_idx < 0 && vt.debug_mode == 0u { return vec4f(0.0); }

    let adjusted = normalised(value.x);
    let color    = sample_colormap(adjusted);

    var out: vec4f;
    if vt.debug_mode != 0u {
        // Compute LOD tint: green (LOD 0) → yellow → red (coarsest).
        // lod_t = 0 at LOD 0, 1 at the coarsest loaded LOD.
        let max_lod = f32(vt.lod_count) - 1.0;
        let lod_t   = select(0.5, f32(lod_idx) / max(max_lod, 1.0), lod_idx >= 0);
        let tint    = vec3f(clamp(lod_t * 2.0, 0.0, 1.0),
                            clamp(2.0 - lod_t * 2.0, 0.0, 1.0),
                            select(0.0, 1.0, lod_idx < 0));  // blue if not found
        // Show image data through the tint: tint provides hue, image provides brightness.
        out = vec4f(tint * (0.3 + 0.7 * adjusted), 1.0);
    } else {
        out = color;
    }

    // Premultiplied output (one convention for both Normal and Additive blend),
    // scaled by per-visual opacity. Premultiply rgb in linear space and encode;
    // scale alpha separately (alpha is not sRGB-encoded).
    let a = out.a * vt.opacity;
    let premul_rgb = to_display(vec4f(out.rgb * out.a * vt.opacity, 1.0)).rgb;
    return vec4f(premul_rgb, a);
}
