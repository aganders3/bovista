//! Compresses tiles of labels as trees with 4 × 4 × 4 children per node, from which a shader
//! can read any voxel. A port of idetik's label tree (Biohub/idetik#824), whose format it is.
//!
//! A child of a node is either *uniform*, with one label throughout, or *mixed*, and then a
//! node of its own. The lowest nodes cover 16³ voxels; their mixed children are 4³ blocks of
//! voxels. The root covers the smallest cube of 4^levels voxels that holds the tile.
//!
//! A tree is an array of `u32` words. All addresses in it are in words from its start, so it
//! can be anywhere in a larger array:
//!
//! - nodes, of four words each. The root is first, and the mixed children of a node are
//!   consecutive.
//!   - 0, 1: a bit per child, set where it's mixed
//!   - 2: address of its first mixed child: a node, or for the lowest nodes a reference
//!   - 3: reference to the block with the labels of its uniform children
//! - references, for the lowest nodes: one per mixed child
//! - blocks: the labels of 64 cells, each stored once. A reference is `address << 3 | code`:
//!   - 7: all are background, and there's no block
//!   - 0: `[label, 0, 0, 0]`
//!   - 1, 2, 3: 64 indices of 1, 2 or 4 bits, then 2, 4 or 16 labels
//!   - 4: 64 labels
//!
//! Nodes and blocks start at multiples of four words, so that one is a texel of an
//! `Rgba32Uint` texture. Children and cells are numbered `x | y << 2 | z << 4`.
//!
//! Unlike in idetik, voxels of the root's cube past the end of the tile have no defined
//! label. They take whichever compresses best, so a cut-off tile can be uniform too.

use std::collections::HashMap;

const NODE_WORDS: usize = 4;
const CELLS: usize = 64;
const ONE_LABEL: u32 = 0;
const ALL_LABELS: u32 = 4;
const BACKGROUND: u32 = 7;
const BLOCK_WORDS: [usize; 5] = [4, 4, 8, 24, 64];

/// State of a cube that's one label is that label; these don't fit in a `u32`.
const MIXED: u64 = u64::MAX;
/// Past the end of the tile.
const ANY: u64 = u64::MAX - 1;

/// A compressed tile.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LabelTree {
    /// One label throughout, which may be background (0).
    Uniform(u32),
    Mixed(Vec<u32>),
}

impl LabelTree {
    /// Empty if it's one label.
    pub fn words(&self) -> &[u32] {
        match self {
            Self::Uniform(_) => &[],
            Self::Mixed(words) => words,
        }
    }
}

/// A tile as visuals of labels take it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LabelTile {
    /// Voxels along x, y and z.
    pub size: [usize; 3],
    pub tree: LabelTree,
    pub levels: u32,
    /// All that it has, sorted.
    pub labels: Vec<u32>,
}

impl LabelTile {
    /// See [`encode`].
    pub fn new(data: &[u32], size: [usize; 3], levels: u32) -> Self {
        // Neighbors are most often the same, so this is quicker than sorting all.
        let mut labels = data.to_vec();
        labels.dedup();
        labels.sort_unstable();
        labels.dedup();
        Self { size, tree: encode(data, size, levels), levels, labels }
    }
}

/// Levels of the tree of a tile whose longest side has `size` voxels.
pub fn levels_for(size: u32) -> u32 {
    let mut levels = 2;
    while 4u64.pow(levels) < size as u64 { levels += 1; }
    levels
}

/// Compress labels of `size` voxels (x, y, z), with x varying the fastest. The tree gets at
/// least the `levels` of [`levels_for`]; more make that of a cut-off tile like the others.
pub fn encode(data: &[u32], size: [usize; 3], levels: u32) -> LabelTree {
    assert_eq!(data.len(), size.iter().product::<usize>());
    assert!(levels >= levels_for(*size.iter().max().unwrap() as u32));
    let levels = levels as usize;
    let mut blocks = Blocks::default();

    // Bottom up: which cubes are one label? Level 1 is the 4³ blocks of voxels.
    let (leaves, leaf_references) = scan_leaves(data, size, &mut blocks);
    let mut grids = vec![Grid::default(), leaves];
    for level in 2..=levels { grids.push(group(&grids[level - 1])); }
    let root = grids[levels].state[0];
    if root != MIXED { return LabelTree::Uniform(if root == ANY { 0 } else { root as u32 }); }

    // Top down: nodes, level by level, and the references after them.
    let mut words: Vec<u32> = Vec::new();
    let mut references = Vec::new();
    let mut nodes = vec![[0usize; 3]];
    for level in (2..=levels).rev() {
        let below = &grids[level - 1];
        let mut mixed = Vec::new();
        let mut first_child = words.len() + NODE_WORDS * nodes.len();
        for &[x, y, z] in &nodes {
            let children: [[usize; 3]; CELLS] =
                std::array::from_fn(|c| [4 * x + (c & 3), 4 * y + (c >> 2 & 3), 4 * z + (c >> 4)]);
            let mut cells = children.map(|child| below.at(child));
            let mut mask = 0u64;
            let before = references.len() + mixed.len();
            for (c, &child) in children.iter().enumerate() {
                if cells[c] != MIXED { continue; }
                mask |= 1 << c;
                // Nothing reads these cells.
                cells[c] = ANY;
                if level == 2 { references.push(leaf_references[below.index(child)]) } else { mixed.push(child) }
            }
            let count = references.len() + mixed.len() - before;
            words.extend([mask as u32, (mask >> 32) as u32, first_child as u32, blocks.reference(cells)]);
            first_child += if level == 2 { count } else { NODE_WORDS * count };
        }
        nodes = mixed;
    }
    let node_words = words.len();
    words.extend(references);

    // Blocks come last; references to them were relative to their start.
    let start = words.len().next_multiple_of(NODE_WORDS);
    assert!(start + blocks.words.len() < 1 << 29, "label tree is too large for its addresses");
    for (i, word) in words.iter_mut().enumerate() {
        if (i >= node_words || i % NODE_WORDS == 3) && *word & 7 != BACKGROUND { *word += (start as u32) << 3; }
    }
    words.resize(start, 0);
    words.extend(blocks.words);
    LabelTree::Mixed(words)
}

/// The cubes of one level.
#[derive(Default)]
struct Grid {
    size: [usize; 3],
    state: Vec<u64>,
}

impl Grid {
    fn index(&self, [x, y, z]: [usize; 3]) -> usize { x + self.size[0] * (y + self.size[1] * z) }

    fn at(&self, position: [usize; 3]) -> u64 {
        if (0..3).all(|i| position[i] < self.size[i]) { self.state[self.index(position)] } else { ANY }
    }
}

/// The state of cells together.
fn combine(cells: impl Iterator<Item = u64>) -> u64 {
    let mut all = ANY;
    for cell in cells {
        if cell == ANY || cell == all { continue; }
        if all != ANY || cell == MIXED { return MIXED; }
        all = cell;
    }
    all
}

/// Level 1, and for its mixed cubes a reference to the block of their voxels.
fn scan_leaves(data: &[u32], [sx, sy, sz]: [usize; 3], blocks: &mut Blocks) -> (Grid, Vec<u32>) {
    let size = [sx.div_ceil(4), sy.div_ceil(4), sz.div_ceil(4)];
    let mut state = Vec::with_capacity(size.iter().product());
    let mut references = Vec::with_capacity(state.capacity());
    for z0 in (0..sz).step_by(4) {
        for y0 in (0..sy).step_by(4) {
            for x0 in (0..sx).step_by(4) {
                let width = (sx - x0).min(4);
                let rows = (z0..(z0 + 4).min(sz)).flat_map(|z| (y0..(y0 + 4).min(sy)).map(move |y| (y, z)));
                let row = |(y, z): (usize, usize)| &data[x0 + sx * (y + sy * z)..][..width];
                let label = data[x0 + sx * (y0 + sy * z0)];
                // Most are one label.
                if rows.clone().all(|at| row(at).iter().all(|&other| other == label)) {
                    state.push(label as u64);
                    references.push(0);
                    continue;
                }
                let mut cells = [ANY; CELLS];
                for (y, z) in rows {
                    for (x, &label) in row((y, z)).iter().enumerate() {
                        cells[x + 4 * (y - y0) + 16 * (z - z0)] = label as u64;
                    }
                }
                state.push(MIXED);
                references.push(blocks.reference(cells));
            }
        }
    }
    (Grid { size, state }, references)
}

fn group(below: &Grid) -> Grid {
    let size = below.size.map(|n| n.div_ceil(4));
    let mut state = Vec::with_capacity(size.iter().product());
    for z in 0..size[2] {
        for y in 0..size[1] {
            for x in 0..size[0] {
                state.push(combine((0..CELLS).map(|c| below.at([4 * x + (c & 3), 4 * y + (c >> 2 & 3), 4 * z + (c >> 4)]))));
            }
        }
    }
    Grid { size, state }
}

#[derive(Default)]
struct Blocks {
    words: Vec<u32>,
    known: HashMap<(u32, Vec<u32>), u32>,
}

impl Blocks {
    /// Reference to the block of these labels, which is added if it's new.
    fn reference(&mut self, cells: [u64; CELLS]) -> u32 {
        let filler = cells.iter().copied().find(|&c| c != ANY).unwrap_or(0);
        let mut labels: Vec<u32> = Vec::with_capacity(17);
        let mut indices = [0usize; CELLS];
        let label = |c: usize| if cells[c] == ANY { filler as u32 } else { cells[c] as u32 };
        for (c, index) in indices.iter_mut().enumerate() {
            let label = label(c);
            *index = labels.iter().position(|&l| l == label).unwrap_or_else(|| {
                labels.push(label);
                labels.len() - 1
            });
            if labels.len() > 16 { break; }
        }
        let (code, packed) = match labels.len() {
            1 if labels[0] == 0 => return BACKGROUND,
            1 => (ONE_LABEL, vec![labels[0], 0, 0, 0]),
            17 => (ALL_LABELS, (0..CELLS).map(label).collect()),
            count => {
                let code = if count <= 2 { 1 } else if count <= 4 { 2 } else { 3 };
                let bits = 1usize << (code - 1);
                let mut packed = vec![0; BLOCK_WORDS[code as usize]];
                for (c, &index) in indices.iter().enumerate() {
                    packed[c * bits / 32] |= (index as u32) << (c * bits % 32);
                }
                packed[2 * bits..][..count].copy_from_slice(&labels);
                (code, packed)
            }
        };
        let words = &mut self.words;
        *self.known.entry((code, packed)).or_insert_with_key(|(code, packed)| {
            let reference = (words.len() as u32) << 3 | code;
            words.extend(packed);
            reference
        })
    }
}

/// The label of a voxel, the way the shader finds it.
pub fn label_at(words: &[u32], levels: u32, [x, y, z]: [u32; 3]) -> u32 {
    let mut node = 0;
    let mut level = levels;
    loop {
        let shift = 2 * (level - 1);
        let child = (x >> shift & 3) | (y >> shift & 3) << 2 | (z >> shift & 3) << 4;
        let mask = words[node] as u64 | (words[node + 1] as u64) << 32;
        if mask >> child & 1 == 0 { return block_label(words, words[node + 3], child as usize); }
        let before = (mask & ((1 << child) - 1)).count_ones() as usize;
        let first = words[node + 2] as usize;
        if level == 2 {
            let cell = (x & 3) | (y & 3) << 2 | (z & 3) << 4;
            return block_label(words, words[first + before], cell as usize);
        }
        node = first + NODE_WORDS * before;
        level -= 1;
    }
}

/// All labels of a tile of `size` voxels, as [`encode`] takes them.
pub fn decode(words: &[u32], size: [usize; 3], levels: u32) -> Vec<u32> {
    let mut data = vec![0; size.iter().product()];
    let mut fill = |low: [usize; 3], edge: usize, label: u32| {
        if label == 0 { return; }
        let high: [usize; 3] = std::array::from_fn(|i| (low[i] + edge).min(size[i]));
        if low[0] >= high[0] { return; }
        for z in low[2]..high[2] {
            for y in low[1]..high[1] {
                let row = size[0] * (y + size[1] * z);
                data[row + low[0]..row + high[0]].fill(label);
            }
        }
    };
    let offset = |low: [usize; 3], c: usize, edge: usize| {
        [low[0] + (c & 3) * edge, low[1] + (c >> 2 & 3) * edge, low[2] + (c >> 4) * edge]
    };
    let mut nodes = vec![(0, levels, [0; 3])];
    while let Some((node, level, low)) = nodes.pop() {
        let mask = words[node] as u64 | (words[node + 1] as u64) << 32;
        let edge = 1usize << (2 * (level - 1));
        let mut next = words[node + 2] as usize;
        for c in 0..CELLS {
            let at = offset(low, c, edge);
            if mask >> c & 1 == 0 {
                fill(at, edge, block_label(words, words[node + 3], c));
            } else if level == 2 {
                for voxel in 0..CELLS { fill(offset(at, voxel, 1), 1, block_label(words, words[next], voxel)); }
                next += 1;
            } else {
                nodes.push((next, level - 1, at));
                next += NODE_WORDS;
            }
        }
    }
    data
}

fn block_label(words: &[u32], reference: u32, cell: usize) -> u32 {
    let at = (reference >> 3) as usize;
    match reference & 7 {
        BACKGROUND => 0,
        ONE_LABEL => words[at],
        ALL_LABELS => words[at + cell],
        code => {
            let bits = 1usize << (code - 1);
            let index = words[at + cell * bits / 32] >> (cell * bits % 32) & ((1 << bits) - 1);
            words[at + 2 * bits + index as usize]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(data: &[u32], size: [usize; 3]) -> LabelTree {
        let levels = levels_for(*size.iter().max().unwrap() as u32);
        check_levels(data, size, levels + 1);
        check_levels(data, size, levels)
    }

    fn check_levels(data: &[u32], size: [usize; 3], levels: u32) -> LabelTree {
        let tree = encode(data, size, levels);
        for (i, &label) in data.iter().enumerate() {
            let at = [i % size[0], i / size[0] % size[1], i / size[0] / size[1]].map(|v| v as u32);
            let found = match &tree {
                LabelTree::Uniform(label) => *label,
                LabelTree::Mixed(words) => label_at(words, levels, at),
            };
            assert_eq!(found, label, "at {at:?} of {size:?}");
        }
        if let LabelTree::Mixed(words) = &tree { assert_eq!(decode(words, size, levels), data); }
        tree
    }

    #[test]
    fn every_kind_of_block_reads_back() {
        // One, two, some, and 64 labels per block, and labels near the end of u32.
        let size = [37, 22, 19];
        let data: Vec<u32> = (0..37 * 22 * 19u32)
            .map(|i| {
                let (x, y, z) = (i % 37, i / 37 % 22, i / 37 / 22);
                match x {
                    28.. => 0xffff_fff0 + (x * 7 + y * 3 + z) % 5,
                    20.. => 1 + i,
                    12.. => 40 + (x + 2 * y + 3 * z) % 11,
                    _ if z >= 9 => 7,
                    _ if x + y + z < 9 => 3,
                    _ => 0,
                }
            })
            .collect();
        let LabelTree::Mixed(words) = check(&data, size) else { panic!() };
        assert!(words.len() < data.len());
    }

    #[test]
    fn random_boxes_read_back() {
        let mut state = 1u32;
        let mut random = |n: usize| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state as u64 * n as u64) >> 32) as usize
        };
        for size in [[16, 16, 16], [20, 9, 33], [64, 64, 12], [70, 40, 21], [300, 6, 5], [1, 1, 1]] {
            for _ in 0..8 {
                let mut data = vec![0; size.iter().product()];
                for _ in 0..random(40) {
                    let label = random(300) as u32;
                    let low = size.map(&mut random);
                    let high: [usize; 3] = std::array::from_fn(|i| size[i].min(low[i] + 1 + random(24)));
                    for z in low[2]..high[2] {
                        for y in low[1]..high[1] {
                            for x in low[0]..high[0] { data[x + size[0] * (y + size[1] * z)] = label; }
                        }
                    }
                }
                check(&data, size);
            }
        }
    }

    #[test]
    fn uniform_tiles_have_no_words_even_if_cut_off() {
        assert_eq!(check(&[0; 64 * 64 * 64], [64; 3]), LabelTree::Uniform(0));
        assert_eq!(check(&[9; 50 * 64 * 3], [50, 64, 3]), LabelTree::Uniform(9));
    }
}
