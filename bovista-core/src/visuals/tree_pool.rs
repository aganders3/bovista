//! Keeps tiles of labels compressed, as the trees of [`crate::label_tree`]. They're one after
//! another in a texture, each taking as much room as it needs, and tiles with a single label
//! none.
//!
//! Rays have to stop at each boundary between labels, also hidden ones. So for volumes, what's
//! on the GPU doesn't have those: tiles are compressed again when that changes. The complete
//! trees stay in memory, so nothing has to be loaded for that, and the room for them stays
//! reserved, so there's always a way back. The shader leaves out what's hidden in any case.
//! Without this, it only takes longer.

use crate::label_tree::{decode, encode, LabelTile, LabelTree};
use crate::visuals::gpu_structs::TileKey;
use crate::visuals::page_table;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

/// Bytes of a texel, four words. Trees start at one.
const TEXEL: u32 = 16;
/// Texels along a layer of the texture. The shaders have this too.
const SIDE: u32 = 1024;
const LAYER: u32 = SIDE * SIDE;
/// With just one, wgpu-hal's GL backend makes a texture that isn't an array.
const LEAST_LAYERS: u32 = 2;
/// How long a frame may spend on compressing tiles again, give or take one of them.
const REENCODE_BUDGET: Duration = Duration::from_millis(6);
/// Number of tiles to remember the size of.
const KNOWN_SIZES: usize = 1 << 20;

pub struct TreePool {
    /// Voxels (z, y, x).
    tile_size: (u32, u32, u32),
    /// See [`crate::label_tree::levels_for`].
    levels: u32,
    /// Grows when there's need for it, up to `most_layers`.
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    /// Whether bind groups still have an earlier view.
    is_new_view: bool,
    most_layers: u32,
    /// The whole budget, in texels.
    capacity: u32,
    free: FreeList,
    tiles: HashMap<TileKey, TreeTile>,
    sizes: Sizes,
    /// Given a place, but not uploaded there yet.
    unwritten: HashSet<TileKey>,
    /// Which labels are shown, if it's of use to leave out the others.
    shown: Option<Shown>,
    /// Tiles to compress again. Loaders look at how many there are.
    outdated: HashSet<TileKey>,
    outdated_count: Arc<AtomicUsize>,
}

struct TreeTile {
    contents: LabelTile,
    /// Where there's room for its complete tree, in texels.
    start: u32,
    texels: u32,
    /// What's on the GPU: the last two words that aren't 0 of its entry, but for the time.
    on_gpu: Option<(u32, u32)>,
    /// Whether that's without some labels,
    is_reduced: bool,
    /// and whether any of those is shown by now.
    lacks_shown: bool,
}

/// Which labels are shown.
pub enum Shown {
    /// All but 0.
    All,
    /// As this says. Those past the end aren't.
    Table(Vec<bool>),
}

impl Shown {
    fn has(&self, label: u32) -> bool {
        match self {
            Self::All => label != 0,
            Self::Table(table) => table.get(label as usize) == Some(&true),
        }
    }
}

impl TreePool {
    /// `without_hidden` is for when rays go through the tiles.
    pub fn new(
        device: &wgpu::Device, tile_size: (u32, u32, u32), levels: u32, max_bytes: u64, without_hidden: bool,
    ) -> Self {
        let most_layers = device.limits().max_texture_array_layers;
        let largest = most_layers as u64 * LAYER as u64;
        let capacity = max_bytes.div_ceil(TEXEL as u64);
        if capacity > largest {
            log::warn!("labels can't have more than {} MiB", (largest * TEXEL as u64) >> 20);
        }
        let capacity = capacity.min(largest).max(1) as u32;
        let texture = Self::make_texture(device, LEAST_LAYERS);
        Self {
            tile_size,
            levels,
            view: Self::view_of(&texture),
            texture,
            is_new_view: false,
            most_layers: capacity.div_ceil(LAYER).max(LEAST_LAYERS),
            capacity,
            free: FreeList::new(capacity.min(LEAST_LAYERS * LAYER)),
            tiles: HashMap::new(),
            sizes: Sizes::new(tile_size),
            unwritten: HashSet::new(),
            shown: without_hidden.then_some(Shown::All),
            outdated: HashSet::new(),
            outdated_count: Default::default(),
        }
    }

    fn make_texture(device: &wgpu::Device, layers: u32) -> wgpu::Texture {
        device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Label Tree Pool"),
            size: wgpu::Extent3d { width: SIDE, height: SIDE, depth_or_array_layers: layers },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    fn view_of(texture: &wgpu::Texture) -> wgpu::TextureView {
        texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        })
    }

    pub fn view(&self) -> &wgpu::TextureView { &self.view }
    /// Whether there's another view than when this was last called.
    pub fn take_new_view(&mut self) -> bool { std::mem::take(&mut self.is_new_view) }
    pub fn levels(&self) -> u32 { self.levels }
    pub fn tile_size(&self) -> (u32, u32, u32) { self.tile_size }
    pub fn outdated_count(&self) -> Arc<AtomicUsize> { self.outdated_count.clone() }

    pub fn len(&self) -> usize { self.tiles.len() }
    pub fn contains(&self, key: &TileKey) -> bool { self.tiles.contains_key(key) }
    pub fn keys(&self) -> impl Iterator<Item = &TileKey> { self.tiles.keys() }

    /// Bytes taken by the tiles that are there.
    pub fn bytes(&self) -> u64 { self.tiles.values().map(|tile| tile.texels as u64 * TEXEL as u64).sum() }

    /// Texels that tiles may take. It's not all of them, as some can be in gaps that are too
    /// small for any.
    pub fn capacity(&self) -> u64 { self.capacity as u64 * 7 / 8 }

    /// Texels that a tile takes, or likely takes if it was never there.
    pub fn cost(&self, key: &TileKey) -> u64 { self.sizes.of(key) }

    pub fn accepts(&self, tile: &LabelTile) -> bool {
        let (d, h, w) = self.tile_size;
        tile.levels == self.levels && tile.size.iter().zip([w, h, d]).all(|(&size, most)| size <= most as usize)
    }

    /// The page-table entry of a tile. See page_table.rs.
    pub fn entry(&self, key: &TileKey) -> Option<[u32; 4]> {
        let (levels, value) = self.tiles.get(key)?.on_gpu?;
        Some([page_table::RESIDENT | page_table::time_bits(key.t) | levels, value, 0, 0])
    }

    /// Give a tile a place, if there's room, and take what's in it. If it had one before, it
    /// loses that either way.
    pub fn reserve(&mut self, key: TileKey, contents: LabelTile) -> Result<(), LabelTile> {
        let texels = match &contents.tree {
            LabelTree::Uniform(_) => 0,
            LabelTree::Mixed(words) => words.len() as u32 / 4,
        };
        self.remove(&key);
        self.sizes.insert(key, texels, |key| self.tiles.contains_key(key));
        let start = loop {
            if let Some(start) = self.free.take(texels) { break start; }
            if self.free.end >= self.capacity { return Err(contents); }
            // There's more to be had. Twice as much each time, so that it's not copied often.
            self.free.extend_to((self.free.end.max(LAYER) * 2).min(self.capacity));
        };
        self.tiles.insert(key, TreeTile { contents, start, texels, on_gpu: None, is_reduced: false, lacks_shown: false });
        self.unwritten.insert(key);
        Ok(())
    }

    pub fn remove(&mut self, key: &TileKey) {
        if let Some(tile) = self.tiles.remove(key) { self.free.give_back(tile.start, tile.texels); }
        self.unwritten.remove(key);
        self.outdated.remove(key);
    }

    /// If gaps are why there's no room for a tree, close them by putting all trees elsewhere.
    pub fn compact(&mut self, tile: &LabelTile) -> bool {
        let LabelTree::Mixed(words) = &tile.tree else { return false };
        let taken: u32 = self.tiles.values().map(|tile| tile.texels).sum();
        if words.len() as u32 / 4 > self.capacity - taken { return false; }
        self.free = FreeList::new(self.free.end);
        for (key, tile) in &mut self.tiles {
            if tile.texels == 0 { continue; }
            tile.start = self.free.take(tile.texels).expect("they fit before");
            tile.on_gpu = None;
            self.unwritten.insert(*key);
        }
        true
    }

    /// Say which labels are shown from now on.
    pub fn set_shown(&mut self, shown: Shown) {
        let Some(before) = self.shown.replace(shown) else {
            self.shown = None;
            return;
        };
        let after = self.shown.as_ref().unwrap();
        for (key, tile) in &mut self.tiles {
            for &label in &tile.contents.labels {
                if before.has(label) == after.has(label) { continue; }
                self.outdated.insert(*key);
                tile.lacks_shown |= tile.is_reduced && after.has(label);
            }
        }
        self.outdated_count.store(self.outdated.len(), Ordering::Relaxed);
    }

    /// Upload new tiles, and bring up to `most` others up to date with what's shown, those of
    /// the lowest `rank` first. Returns the tiles whose entry changed.
    pub fn write(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, most: usize, rank: impl Fn(&TileKey) -> u64,
    ) -> Vec<TileKey> {
        self.grow(device, queue);
        let mut changed = Vec::new();
        for key in std::mem::take(&mut self.unwritten) {
            self.write_complete(queue, &key);
            changed.push(key);
        }
        if self.outdated.is_empty() {
            self.outdated_count.store(0, Ordering::Relaxed);
            return changed;
        }
        let mut outdated: Vec<TileKey> = self.outdated.iter().copied().collect();
        outdated.sort_by_cached_key(&rank);

        // What should show comes first, and that's quick: the complete tree has it.
        for key in outdated.iter().filter(|key| self.tiles[key].lacks_shown).copied().take(most).collect::<Vec<_>>() {
            self.write_complete(queue, &key);
            changed.push(key);
        }
        let start = Instant::now();
        for key in outdated {
            // It may be done, or have to wait for that.
            if !self.outdated.contains(&key) || self.tiles[&key].lacks_shown { continue; }
            self.write_without_hidden(queue, &key);
            changed.push(key);
            if start.elapsed() > REENCODE_BUDGET { break; }
        }
        self.outdated_count.store(self.outdated.len(), Ordering::Relaxed);
        changed
    }

    /// Upload the tree with all labels, and note if it has to be compressed again.
    fn write_complete(&mut self, queue: &wgpu::Queue, key: &TileKey) {
        let tile = self.tiles.get_mut(key).unwrap();
        let labels = &tile.contents.labels;
        let hidden = self.shown.as_ref().map_or(0, |shown| labels.iter().filter(|&&label| !shown.has(label)).count());
        if hidden > 1 && hidden == labels.len() {
            // There's nothing to compress.
            self.write_without_hidden(queue, key);
            return;
        }
        tile.on_gpu = Some(write_tree(queue, &self.texture, tile.start, &tile.contents.tree, self.levels));
        (tile.is_reduced, tile.lacks_shown) = (false, false);
        if hidden > 1 { self.outdated.insert(*key); } else { self.outdated.remove(key); }
    }

    fn write_without_hidden(&mut self, queue: &wgpu::Queue, key: &TileKey) {
        self.outdated.remove(key);
        let tile = self.tiles.get_mut(key).unwrap();
        let complete = &tile.contents.tree;
        // It's fine as it is if that takes more room, which is rare: cubes that become one
        // label can take more in the blocks above them than they leave.
        let reduced = self.shown.as_ref().and_then(|shown| without_hidden(&tile.contents, shown))
            .filter(|tree| tree.words().len() <= complete.words().len());
        if reduced.is_none() && !tile.is_reduced && tile.on_gpu.is_some() { return; }
        let tree = reduced.as_ref().unwrap_or(complete);
        tile.on_gpu = Some(write_tree(queue, &self.texture, tile.start, tree, self.levels));
        (tile.is_reduced, tile.lacks_shown) = (reduced.is_some(), false);
    }

    /// Make the texture as large as what's given out.
    fn grow(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let layers = self.free.end.div_ceil(LAYER).clamp(LEAST_LAYERS, self.most_layers);
        let before = self.texture.size();
        if layers <= before.depth_or_array_layers { return; }
        let larger = Self::make_texture(device, layers);
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_texture(self.texture.as_image_copy(), larger.as_image_copy(), before);
        // Along with it goes what was written to the smaller one so far.
        queue.submit([encoder.finish()]);
        self.view = Self::view_of(&larger);
        self.texture = larger;
        self.is_new_view = true;
    }
}

/// Upload a tree. Returns what [`TreeTile::on_gpu`] is then.
fn write_tree(queue: &wgpu::Queue, texture: &wgpu::Texture, start: u32, tree: &LabelTree, levels: u32) -> (u32, u32) {
    let words = match tree {
        LabelTree::Uniform(label) => return (0, *label),
        LabelTree::Mixed(words) => words,
    };
    let count = words.len() as u32 / 4;
    let mut done = 0;
    // The rest of a row, then whole rows, then the start of one.
    while done < count {
        let at = start + done;
        let (x, y) = (at % SIDE, at / SIDE % SIDE);
        let left = count - done;
        let (width, height) =
            if x == 0 && left >= SIDE { (SIDE, (left / SIDE).min(SIDE - y)) } else { (left.min(SIDE - x), 1) };
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x, y, z: at / LAYER }, ..texture.as_image_copy() },
            bytemuck::cast_slice(&words[4 * done as usize..][..4 * (width * height) as usize]),
            wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(width * TEXEL), rows_per_image: None },
            wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        );
        done += width * height;
    }
    (levels, start)
}

/// The tree of a tile whose hidden labels are all the same one, or `None` if that's so already.
fn without_hidden(tile: &LabelTile, shown: &Shown) -> Option<LabelTree> {
    let hidden: Vec<u32> = tile.labels.iter().copied().filter(|&label| !shown.has(label)).collect();
    if hidden.len() < 2 { return None; }
    // Not always 0, as a table can show that.
    let stand_in = hidden[0];
    if hidden.len() == tile.labels.len() { return Some(LabelTree::Uniform(stand_in)); }
    let mut voxels = decode(tile.tree.words(), tile.size, tile.levels);
    // Neighbors are most often the same.
    let (mut last, mut becomes) = (stand_in, stand_in);
    for voxel in &mut voxels {
        if *voxel != last { (last, becomes) = (*voxel, if shown.has(*voxel) { *voxel } else { stand_in }); }
        *voxel = becomes;
    }
    Some(encode(&voxels, tile.size, tile.levels))
}

/// How many texels tiles take, also of those that are gone, so that it's known what fits
/// before they're loaded again.
struct Sizes {
    known: HashMap<TileKey, u32>,
    total: u64,
    /// For before there are any.
    guess: u64,
}

impl Sizes {
    fn new((d, h, w): (u32, u32, u32)) -> Self {
        // A bit per voxel, which is about what dense segmentations take.
        let guess = d as u64 * h as u64 * w as u64 / 8 / TEXEL as u64;
        Self { known: HashMap::new(), total: 0, guess: guess.max(1) }
    }

    fn insert(&mut self, key: TileKey, texels: u32, is_there: impl Fn(&TileKey) -> bool) {
        if self.known.len() >= KNOWN_SIZES {
            self.known.retain(|key, _| is_there(key));
            self.total = self.known.values().map(|&texels| texels as u64).sum();
        }
        self.total += texels as u64;
        if let Some(before) = self.known.insert(key, texels) { self.total -= before as u64; }
    }

    fn of(&self, key: &TileKey) -> u64 {
        match self.known.get(key) {
            Some(&texels) => texels as u64,
            None if self.known.is_empty() => self.guess,
            None => self.total.div_ceil(self.known.len() as u64),
        }
    }
}

/// Gives out ranges of numbers, up to `end`.
struct FreeList {
    /// Length by start. No two of them touch.
    gaps: BTreeMap<u32, u32>,
    end: u32,
}

impl FreeList {
    fn new(end: u32) -> Self { Self { gaps: BTreeMap::from([(0, end)]), end } }

    fn extend_to(&mut self, end: u32) {
        let before = std::mem::replace(&mut self.end, end);
        self.give_back(before, end - before);
    }

    /// The start of the first range that's long enough.
    fn take(&mut self, length: u32) -> Option<u32> {
        if length == 0 { return Some(0); }
        let (&start, &gap) = self.gaps.iter().find(|(_, &gap)| gap >= length)?;
        self.gaps.remove(&start);
        if gap > length { self.gaps.insert(start + length, gap - length); }
        Some(start)
    }

    fn give_back(&mut self, mut start: u32, mut length: u32) {
        if length == 0 { return; }
        if let Some((&before, &gap)) = self.gaps.range(..start).next_back() {
            if before + gap == start {
                self.gaps.remove(&before);
                (start, length) = (before, gap + length);
            }
        }
        if let Some(gap) = self.gaps.remove(&(start + length)) { length += gap; }
        self.gaps.insert(start, length);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_are_never_given_out_twice_and_come_back_whole() {
        let mut state = 1u32;
        let mut random = |n: u32| {
            state = state.wrapping_mul(1664525).wrapping_add(1013904223);
            ((state as u64 * n as u64) >> 32) as u32
        };
        let mut list = FreeList::new(500);
        let mut taken: Vec<(u32, u32)> = Vec::new();
        for i in 0..2000 {
            if i == 1000 { list.extend_to(1000); }
            if random(2) == 0 {
                let length = random(40);
                if let Some(start) = list.take(length) {
                    if length == 0 { continue; }
                    assert!(start + length <= list.end);
                    assert!(taken.iter().all(|&(s, l)| s + l <= start || start + length <= s));
                    taken.push((start, length));
                }
            } else if !taken.is_empty() {
                let (start, length) = taken.swap_remove(random(taken.len() as u32) as usize);
                list.give_back(start, length);
            }
        }
        for (start, length) in taken { list.give_back(start, length); }
        assert_eq!(list.gaps, BTreeMap::from([(0, 1000)]));
    }

    #[test]
    fn hidden_labels_become_one_and_the_rest_stays() {
        let voxels: Vec<u32> = (0..64 * 64 * 40u32)
            .map(|i| (i % 64 / 5 + i / 64 % 64 / 7 * 3 + i / 4096 / 6 * 5) % 23)
            .collect();
        let tile = LabelTile::new(&voxels, [64, 64, 40], 3);
        assert_eq!(tile.labels, (0..23).collect::<Vec<_>>());
        assert_eq!(without_hidden(&tile, &Shown::All), None);
        assert_eq!(without_hidden(&tile, &Shown::Table(vec![false; 23])), Some(LabelTree::Uniform(0)));

        // Labels past the end of the table are hidden too. If 0 is shown, it stays apart.
        for zero in [false, true] {
            let table: Vec<bool> = (0..20).map(|label| label % 3 == 1 || (label == 0 && zero)).collect();
            let stand_in = if zero { 2 } else { 0 };
            let expected: Vec<u32> =
                voxels.iter().map(|&l| if table.get(l as usize) == Some(&true) { l } else { stand_in }).collect();
            let tree = without_hidden(&tile, &Shown::Table(table)).unwrap();
            assert!(tree.words().len() < tile.tree.words().len());
            assert_eq!(decode(tree.words(), tile.size, 3), expected);
        }
    }
}
