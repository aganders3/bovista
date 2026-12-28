// The surfaces of labels. It's put after vt_common.wgsl, label_tree.wgsl and
// volume_common.wgsl.
//
// Rays go from cube to cube: each lookup gives a label and how large the cube with just that
// label is, which is what the ray crosses next. That may be a whole tile. In a level, that's
// exact: no voxel is missed, however small a corner of it the ray goes through.

// Whether tiles are 16, 32, 64... voxels along each axis, which makes for quicker lookups.
override POWERS: bool = true;
// Whether the blocks of 4³ of all tiles line up, which makes for quicker normals.
override ALIGNED: bool = true;

// Without other levels, rays just pass through tiles that aren't there.
override ONE_LEVEL: bool = false;

// ── Tiles ────────────────────────────────────────────────────────────────────

// Instead of a reference, if the tile isn't there.
const IS_MISSING: u32 = 6u;

// The tile that a voxel is in, quicker than with integers.
fn tile_of(voxel: vec3u, lod: i32) -> vec3u {
    return vec3u((vec3f(voxel) + 0.5) / vec3f(vt.lods[lod].tile_dims));
}

// `voxel` is one of the level.
fn find_in_level(voxel: vec3u, lod: i32) -> Place {
    // Then this doesn't take the tile.
    let position = (voxel >> vec3u(4u)) | vec3u(u32(lod) << 24u, 0u, 0u);
    if POWERS && all(position == low_position) {
        lookups += 1u;
        return in_low_node(voxel);
    }
    let tile = tile_of(voxel, lod);
    let tree = find_tree(tile, lod);
    if tree.levels == NOT_THERE { return Place(0u, IS_MISSING, 0u, 1u << 16u); }
    let local = voxel - tile * vt.lods[lod].tile_dims;
    if POWERS { return find(tree, local, position); }
    // For a tile with one label, the base is that, not where it starts.
    if tree.levels != 0u && tree.base == low_base && all((local >> vec3u(4u)) == low_position) {
        lookups += 1u;
        return in_low_node(local);
    }
    return find(tree, local, local >> vec3u(4u));
}

struct Level {
    // The best one that's there: the ideal one, else coarser ones, else finer ones. It's -1 if
    // there is none.
    lod: i32,
    // The part of the volume, in UV, where that's so.
    low: vec3f,
    high: vec3f,
}

fn search_level(vol_uv: vec3f) -> Level {
    var level = Level(-1, vec3f(0.0), vec3f(1.0));
    let lod_count = i32(vt.lod_count);
    for (var i = 0; i < lod_count; i++) {
        var lod = i32(vt.target_lod) + i;
        if lod >= lod_count { lod = lod_count - 1 - i; }
        let scale = vt.lods[lod].uv_to_voxel;
        let dims = vt.lods[lod].volume_dims;
        let tile = tile_of(min(vec3u(max(vol_uv * scale, vec3f(0.0))), dims - 1u), lod);
        if find_tree(tile, lod).levels != NOT_THERE {
            level.lod = lod;
            // In the ideal level, rays go on until a tile is missing.
            if i == 0 { return level; }
        }
        // Another tile of this level may be there, so this ends where it does.
        let low = tile * vt.lods[lod].tile_dims;
        let high = low + vt.lods[lod].tile_dims;
        level.low = max(level.low, select(vec3f(low) / scale, vec3f(0.0), low == vec3u(0u)));
        level.high = min(level.high, select(vec3f(high) / scale, vec3f(1.0), high >= dims));
        if level.lod >= 0 { return level; }
    }
    return level;
}

fn is_shown_at(vol_uv: vec3f) -> bool {
    if any(vol_uv < vec3f(0.0)) || any(vol_uv >= vec3f(1.0)) { return false; }
    let lod = search_level(vol_uv).lod;
    if lod < 0 { return false; }
    let voxel = min(vec3u(vol_uv * vt.lods[lod].uv_to_voxel), vt.lods[lod].volume_dims - 1u);
    return is_shown(label_of(find_in_level(voxel, lod)));
}

// ── Normals ──────────────────────────────────────────────────────────────────

// Whether a tile that's next to a surface isn't there.
var<private> is_next_to_missing: bool;

// A bit for each voxel of the block of 4³ that `voxel` is in: whether it's shown.
fn shown_in_block(voxel: vec3u, lod: i32) -> vec2u {
    let place = find_in_level(voxel, lod);
    if place.reference == IS_MISSING {
        is_next_to_missing = true;
        return vec2u(0u);
    }
    if place.edge > 1u {
        return select(vec2u(0u), vec2u(0xffffffffu), is_shown(label_of(place)));
    }
    let code = place.reference & 7u;
    let texel = place.base + (place.reference >> 5u);
    if code == 1u {
        let block = load_texel(texel);
        return select(vec2u(0u), ~block.xy, is_shown(block.z)) | select(vec2u(0u), block.xy, is_shown(block.w));
    }
    if code == 2u {
        let indices = load_texel(texel);
        let labels = load_texel(texel + 1u);
        // Bits 0 and 1 of the indices.
        let low = vec2u(even_bits(indices.x) | (even_bits(indices.y) << 16u),
                        even_bits(indices.z) | (even_bits(indices.w) << 16u));
        let high = vec2u(even_bits(indices.x >> 1u) | (even_bits(indices.y >> 1u) << 16u),
                         even_bits(indices.z >> 1u) | (even_bits(indices.w >> 1u) << 16u));
        return select(vec2u(0u), ~high & ~low, is_shown(labels.x)) | select(vec2u(0u), ~high & low, is_shown(labels.y))
            | select(vec2u(0u), high & ~low, is_shown(labels.z)) | select(vec2u(0u), high & low, is_shown(labels.w));
    }
    var shown = vec2u(0u);
    for (var cell = 0u; cell < 32u; cell++) {
        shown.x |= u32(is_shown(block_label(place.base, place.reference, cell))) << cell;
        shown.y |= u32(is_shown(block_label(place.base, place.reference, cell + 32u))) << cell;
    }
    return shown;
}

// Every other bit, moved together.
fn even_bits(word: u32) -> u32 {
    var x = word & 0x55555555u;
    x = (x | (x >> 1u)) & 0x33333333u;
    x = (x | (x >> 2u)) & 0x0f0f0f0fu;
    x = (x | (x >> 4u)) & 0x00ff00ffu;
    return (x | (x >> 8u)) & 0x0000ffffu;
}

// The same as normal_at one voxel at a time, for tiles of any size, and from other levels where
// one isn't there.
fn normal_from_27(voxel: vec3i, lod: i32) -> vec3f {
    var sum = vec3f(0.0);
    for (var i = 0; i < 27; i++) {
        let step = vec3i(i % 3, i / 3 % 3, i / 9) - 1;
        if !is_shown_at((vec3f(voxel + step) + 0.5) / vt.lods[lod].uv_to_voxel) { continue; }
        let near = 2.0 - abs(vec3f(step));
        sum -= vec3f(step) * vec3f(near.y * near.z, near.x * near.z, near.x * near.y);
    }
    return sum;
}

// Outward normal, in voxels of `lod`: the Sobel filter of volume_raymarch.wgsl, on whether a
// label is shown. Past the end of the volume none is, so where it cuts a segment, the surface
// is flat.
fn normal_at(voxel: vec3i, lod: i32) -> vec3f {
    if !ALIGNED { return normal_from_27(voxel, lod); }
    // The 27 voxels are in up to 8 blocks of 4³. Most often it's one or two.
    let inside = voxel & vec3i(3);
    let last = vec3i(vt.lods[lod].volume_dims) - 1;
    let low = vec3u(max(voxel - 1, vec3i(0)));
    let high = vec3u(min(voxel + 1, last));
    // The first offset that's in the later block along each axis, if any is.
    let split = select(select(vec3i(2), vec3i(1), inside == vec3i(3)), vec3i(0), inside == vec3i(0));
    let two = split < vec3i(2);
    let a = shown_in_block(low, lod);
    var b = vec2u(0u); var c = vec2u(0u); var d = vec2u(0u);
    var e = vec2u(0u); var f = vec2u(0u); var g = vec2u(0u); var h = vec2u(0u);
    if two.x { b = shown_in_block(vec3u(high.x, low.yz), lod); }
    if two.y { c = shown_in_block(vec3u(low.x, high.y, low.z), lod); }
    if two.x && two.y { d = shown_in_block(vec3u(high.xy, low.z), lod); }
    if two.z {
        e = shown_in_block(vec3u(low.xy, high.z), lod);
        if two.x { f = shown_in_block(vec3u(high.x, low.y, high.z), lod); }
        if two.y { g = shown_in_block(vec3u(low.x, high.yz), lod); }
        if two.x && two.y { h = shown_in_block(high, lod); }
    }

    if is_next_to_missing && !ONE_LEVEL { return normal_from_27(voxel, lod); }

    let exists = u32(voxel.x > 0) | 2u | (u32(voxel.x < last.x) << 2u);
    var sum = vec3f(0.0);
    for (var z = -1; z <= 1; z++) {
        let at_z = voxel.z + z;
        for (var y = -1; y <= 1; y++) {
            let at_y = voxel.y + y;
            if at_z < 0 || at_z > last.z || at_y < 0 || at_y > last.y { continue; }
            // The row of 4 voxels in each of the two blocks along x, as 8 bits.
            let later_y = y >= split.y;
            let earlier = select(select(a, c, later_y), select(e, g, later_y), z >= split.z);
            let later = select(select(b, d, later_y), select(f, h, later_y), z >= split.z);
            let shift = u32((at_y & 3) * 4 + (at_z & 1) * 16);
            let upper = (at_z & 2) != 0;
            let row = ((select(earlier.x, earlier.y, upper) >> shift) & 15u)
                | (((select(later.x, later.y, upper) >> shift) & 15u) << 4u);
            // Of those, the three around the voxel. If it's first in its block, that's the later.
            let bits = (row >> u32(select(inside.x, 4, inside.x == 0) - 1)) & exists;
            let shown = vec3f(vec3u(bits, bits >> 1u, bits >> 2u) & vec3u(1u));
            let along = shown.x + 2.0 * shown.y + shown.z;
            let near = 2.0 - abs(vec2f(vec2i(y, z)));
            sum += vec3f((shown.x - shown.z) * near.x * near.y, -f32(y) * along * near.y, -f32(z) * along * near.x);
        }
    }
    return sum;
}

// ── Rays ─────────────────────────────────────────────────────────────────────

struct Hit {
    label: u32,
    lod: i32,
    // In voxels of that level.
    voxel: vec3i,
    // From where the ray enters the volume, or -1 if it hits nothing.
    t: f32,
}

// `start` and `direction` are in UV.
fn trace(start: vec3f, direction: vec3f, end: f32) -> Hit {
    let forward = direction > vec3f(0.0);
    let inverse = 1.0 / direction;
    let finest = vt.lods[0];
    // The search for the next tile starts this far in it, a thousandth of a voxel and what
    // rounding adds to that.
    let size = vec3f(finest.volume_dims);
    let speed = abs(direction) * finest.uv_to_voxel;
    let nudge = (1e-3 + 5e-7 * max(size.x, max(size.y, size.z))) / max(speed.x, max(speed.y, speed.z));

    var t = 0.0;
    // Far more than there are tiles on any line.
    let grid = finest.grid_dims;
    let most = 4 * i32((grid.x + grid.y + grid.z) * vt.lod_count) + 16;
    // Try the ideal level first. A search takes the same lookup, and one more.
    var level = Level(i32(vt.target_lod), vec3f(0.0), vec3f(1.0));
    for (var i = 0; i < most && t < end; i++) {
        if i > 0 { level = search_level(clamp(start + direction * (t + nudge), vec3f(0.0), vec3f(1.0))); }
        let level_exits = (select(level.low, level.high, forward) - start) * inverse;
        let level_end = min(min(level_exits.x, level_exits.y), min(level_exits.z, end));
        if level.lod < 0 {
            t = max(level_end, t + nudge);
            continue;
        }

        let before = t;
        // In voxels. Distances along the ray stay the same.
        let lod = level.lod;
        let scale = vt.lods[lod].uv_to_voxel;
        let tile_dims = vec3i(vt.lods[lod].tile_dims);
        let dims = vec3i(vt.lods[lod].volume_dims);
        let origin = start * scale;
        let step = direction * scale;
        let to_voxel = 1.0 / step;
        var voxel = clamp(vec3i(floor(origin + step * (t + nudge))), vec3i(0), dims - 1);
        // More than there are voxels on any line.
        let limit = dims.x + dims.y + dims.z + 3;
        for (var j = 0; j < limit; j++) {
            let place = find_in_level(vec3u(voxel), lod);
            if place.reference == IS_MISSING {
                if !ONE_LEVEL { break; }
            } else {
                let label = label_of(place);
                if is_shown(label) { return Hit(label, lod, voxel, t); }
            }

            // Leave the cube through the nearest of its far faces. Only the position across
            // that is rounded, and it stays in the cube, so no cube is missed or seen twice.
            let edge = min(vec3i(i32(place.edge)), tile_dims);
            var low = voxel & -edge;
            var high = low + edge;
            if !POWERS {
                let tile_low = vec3i(tile_of(vec3u(voxel), lod)) * tile_dims;
                low = tile_low + ((voxel - tile_low) & vec3i(-i32(place.edge)));
                high = min(low + i32(place.edge), tile_low + tile_dims);
            }
            let exits = (vec3f(select(low, high, forward)) - origin) * to_voxel;
            let next = min(exits.x, min(exits.y, exits.z));
            if next >= level_end {
                t = level_end;
                break;
            }
            t = max(t, next);
            let inside = clamp(vec3i(floor(origin + step * t)), low, high - 1);
            voxel = select(inside, select(low - 1, high, forward), exits == vec3f(next));
            if any(voxel < vec3i(0)) || any(voxel >= dims) {
                t = level_end;
                break;
            }
        }
        if ONE_LEVEL { break; }
        // Even if rounding has it that the ray is still in the same tile.
        t = max(t, before + nudge);
    }
    return Hit(0u, 0, vec3i(0), -1.0);
}

@fragment
fn fs_labels(in: VertexOutput) -> @location(0) vec4<f32> {
    return surface(in);
}

@fragment
fn fs_labels_depth(in: VertexOutput) -> WithDepth {
    return with_depth(surface(in));
}

fn surface(in: VertexOutput) -> vec4f {
    let s = setup_box_ray(in.local_pos);
    if !s.hit { discard; return vec4f(0.0); }
    var direction = s.ray_dir / s.vol_extent;
    direction = select(direction, vec3f(1e-9), abs(direction) < vec3f(1e-9));
    let start = (s.ray_origin + s.ray_dir * s.t_enter - vol.vol_min) / s.vol_extent;
    let hit = trace(start, direction, s.t_exit - s.t_enter);

    shown = s.ray_origin + s.ray_dir * (s.t_enter + max(hit.t, 0.0));
    if vol.debug_mode == 2u {
        return vec4f(vec3f(vec3u(lookups & 255u, (lookups >> 8u) & 255u, u32(hit.t >= 0.0))) / 255.0, 1.0);
    }
    if hit.t < 0.0 { discard; return vec4f(0.0); }
    if vol.debug_mode == 1u { return unpack4x8unorm(hit.label | 0xff000000u); }

    // Voxels needn't be cubes.
    var normal = normal_at(hit.voxel, hit.lod) * vt.lods[hit.lod].uv_to_voxel / s.vol_extent;
    // Without a direction, as where a clip plane cuts through a segment, face the camera.
    if dot(normal, normal) < 1e-20 { normal = -s.ray_dir; }
    normal = normalize(normal);

    // Phong: headlight + ambient.
    let view = -s.ray_dir;
    let diffuse = max(dot(normal, view), 0.0);
    let shine = pow(max(dot(reflect(s.ray_dir, normal), view), 0.0), 32.0);
    // No highlights on table colors: they'd wash out a color key.
    let specular = select(0.2, 0.0, vt.color_mode == 2u);
    let color = (0.3 + 0.7 * diffuse) * label_color(hit.label).rgb + specular * shine;
    return encode_output(vec4f(color, 1.0) * vol.opacity);
}
