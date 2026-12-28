// Reads labels, which are compressed as trees: label_tree.rs has the format, and page_table.rs
// that of the entries that say where they are. It's put after vt_common.wgsl, for both
// label_slice.wgsl and label_volume.wgsl.

// The trees of all tiles, four words to a texel. tree_pool.rs has its size.
@group(1) @binding(8) var pool: texture_2d_array<u32>;

fn load_texel(texel: u32) -> vec4u {
    return textureLoad(pool, vec2u(texel & 1023u, (texel >> 10u) & 1023u), texel >> 20u, 0);
}

fn load_word(base: u32, address: u32) -> u32 {
    return load_texel(base + (address >> 2u))[address & 3u];
}

// ── Tiles ────────────────────────────────────────────────────────────────────

struct Tree {
    // The texel it starts at.
    base: u32,
    // How many it has. If it's 0, `base` is the only label of the tile.
    levels: u32,
}

const NOT_THERE: u32 = 0xffffu;

// The tree of a tile. Its levels are NOT_THERE if it isn't resident at the displayed t.
fn find_tree(tc: vec3u, lod: i32) -> Tree {
    let grid = vt.lods[lod].grid_dims;
    let linear = (tc.z * grid.y + tc.y) * grid.x + tc.x;
    let width = vt.page_table_width; // a power of two
    let entry = textureLoad(page_table, vec2u(linear & (width - 1u), linear / width), lod, 0).xy;
    if (entry.x >> 31u) == 0u || ((entry.x >> 16u) & 0x1FFFu) != vt.desired_t { return Tree(0u, NOT_THERE); }
    return Tree(entry.y, entry.x & 0xFFFFu);
}

// ── Voxels ───────────────────────────────────────────────────────────────────

fn block_label(base: u32, reference: u32, cell: u32) -> u32 {
    let code = reference & 7u;
    let at = reference >> 3u;
    switch code {
        case IS_LABEL: { return base; }
        case 7u: { return 0u; }
        case 0u: { return load_word(base, at); }
        case 1u: {
            // Two labels are all in one texel, and by far the most common.
            let block = load_texel(base + (at >> 2u));
            let bit = (select(block.y, block.x, cell < 32u) >> (cell & 31u)) & 1u;
            return select(block.z, block.w, bit != 0u);
        }
        case 4u: { return load_word(base, at + cell); }
        default: {
            let bits = 1u << (code - 1u);
            let position = cell * bits;
            let index = (load_word(base, at + (position >> 5u)) >> (position & 31u)) & ((1u << bits) - 1u);
            return load_word(base, at + 2u * bits + index);
        }
    }
}

fn index_in_64(at: vec3u) -> u32 { return at.x | (at.y << 2u) | (at.z << 4u); }

// Where the label of a voxel is: in a cell of a block, for a cube of `edge` voxels.
struct Place {
    base: u32,
    reference: u32,
    cell: u32,
    edge: u32,
}

// Instead of a reference: `base` is the label. Blocks don't have this code.
const IS_LABEL: u32 = 5u;

// The last node of level 2 that a lookup went through, which the next often does too: which it
// is, as given by the caller, and the texel its tree starts at. Don't add to this lightly: keeping the nodes above it
// or the last block too made for fewer reads, but was up to five times slower on an M4 Pro.
var<private> low_node: vec4u;
var<private> low_position: vec3u = vec3u(0xffffffffu);
var<private> low_base: u32;

var<private> lookups: u32;

// `voxel` is from the start of the tile. `low_position` becomes `position` when that's found.
fn find(tree: Tree, voxel: vec3u, position: vec3u) -> Place {
    lookups += 1u;
    if tree.levels == 0u { return Place(tree.base, IS_LABEL, 0u, 1u << 16u); }

    var level = tree.levels;
    var node_texel = tree.base;
    // Trees have at most 8 levels.
    for (var i = 0; i < 8; i++) {
        let node = load_texel(node_texel);
        if level == 2u {
            low_node = node;
            low_position = position;
            low_base = tree.base;
            break;
        }
        let shift = 2u * (level - 1u);
        let child = index_in_64((voxel >> vec3u(shift)) & vec3u(3u));
        if !is_mixed(node, child) { return Place(tree.base, node.w, child, 1u << shift); }
        node_texel = tree.base + (node.z >> 2u) + mixed_before(node, child);
        level -= 1u;
    }
    return in_low_node(voxel);
}

fn in_low_node(voxel: vec3u) -> Place {
    let child = index_in_64((voxel >> vec3u(2u)) & vec3u(3u));
    if !is_mixed(low_node, child) { return Place(low_base, low_node.w, child, 4u); }
    let reference = load_word(low_base, low_node.z + mixed_before(low_node, child));
    return Place(low_base, reference, index_in_64(voxel & vec3u(3u)), 1u);
}

fn is_mixed(node: vec4u, child: u32) -> bool {
    return ((select(node.y, node.x, child < 32u) >> (child & 31u)) & 1u) != 0u;
}

// The same as countOneBits, which OpenGL 3.3 doesn't have.
fn ones_in(word: u32) -> u32 {
    var x = word - ((word >> 1u) & 0x55555555u);
    x = (x & 0x33333333u) + ((x >> 2u) & 0x33333333u);
    x = (x + (x >> 4u)) & 0x0f0f0f0fu;
    return (x * 0x01010101u) >> 24u;
}

fn mixed_before(node: vec4u, child: u32) -> u32 {
    let below = (1u << (child & 31u)) - 1u;
    if child < 32u { return ones_in(node.x & below); }
    return ones_in(node.x) + ones_in(node.y & below);
}

fn label_of(place: Place) -> u32 { return block_label(place.base, place.reference, place.cell); }

// ── Colors ───────────────────────────────────────────────────────────────────

fn is_shown(label: u32) -> bool {
    if label < vt.first_shown_label { return false; }
    return vt.color_mode != 2u || lookup_label(label).a > 0.0;
}

// That of its table entry, or for LabelHash, a hash into the palette. Straight alpha.
fn label_color(label: u32) -> vec4f {
    if vt.color_mode == 2u { return lookup_label(label); }
    if label == 0u { return vec4f(0.0); }
    let coord = hash01(label, bitcast<u32>(vt.label_seed));
    return vec4f(textureSampleLevel(colormap, colormap_sampler, vec2f(lut_coord(coord), 0.5), 0.0).rgb, 1.0);
}

// Final output color. Colormaps hold linear light by default and get encoded
// here; with vt.display_colors they are display values already.
fn encode_output(c: vec4f) -> vec4f {
    if vt.display_colors != 0u { return c; }
    return encode_srgb(c);
}
