//! Virtual-texture rendering data: page table, LOD selection, tile streaming. The tiles
//! themselves are in an atlas (atlas.rs), or for labels, in a pool of trees (tree_pool.rs).

use crate::label_tree::LabelTile;
use crate::visuals::atlas::Atlas;
use crate::visuals::gpu_structs::{TileData, TileKey, VTLodInfo, AABB, VTUniforms, VT_MAX_LODS};
use crate::visuals::image::SlicePlane;
use crate::visuals::page_table::{self, PageTable};
use crate::visuals::tree_pool::TreePool;
use glam::Vec3;
use std::cmp::Reverse;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex};
use wgpu::{Device, Queue};

/// Maximum number of physical atlas textures a single visual can hold.
/// Visuals always pre-bind this many atlas textures in their shader bind
/// group; visuals that request fewer get 1×1×1 dummy textures in the unused
/// slots. The page-table encoding reserves 2 bits for `atlas_id`, so bumping
/// this above 4 requires widening that field (see page_table.rs).
pub const MAX_ATLAS_COUNT: usize = 4;

/// Tiles installed per prepare unless [`VirtualTextureData::max_tiles_per_frame`]
/// says otherwise. Each `queue.write_texture` on the GL backend is ~3 ms, so 16
/// tiles is ~48 ms: enough to keep the render thread responsive while streaming.
pub const DEFAULT_TILES_PER_FRAME: usize = 16;

/// The contents of a tile.
#[derive(Clone, Debug)]
pub enum Tile {
    /// For an [`Atlas`].
    Voxels(TileData),
    /// For the visuals of labels.
    Labels(LabelTile),
}

impl From<TileData> for Tile {
    fn from(data: TileData) -> Self { Self::Voxels(data) }
}

impl From<LabelTile> for Tile {
    fn from(tile: LabelTile) -> Self { Self::Labels(tile) }
}

/// Type alias for pending chunks queue (can be shared across threads)
pub type PendingChunks = Arc<Mutex<HashMap<TileKey, Tile>>>;

/// Set of tiles bovista currently wants in the atlas, keyed by full
/// TileKey, value = priority (lower = more urgent). Rebuilt from
/// scratch at the end of every prepare; loaders read it to decide
/// what to fetch.
pub type Wanted = Arc<Mutex<HashMap<TileKey, i32>>>;

/// Snapshot of the wanted set as `(lod_level, t, z, y, x, priority)`
/// tuples, sorted by priority (lower = more urgent; 0 = "user is looking
/// at this t now", positive = prefetch offset), then from coarse to fine. Shared by every language
/// binding so the sort + projection lives in one place.
pub fn wanted_sorted(wanted: &Wanted) -> Vec<(usize, u32, u32, u32, u32, i32)> {
    let w = wanted.lock().unwrap();
    let mut v: Vec<_> = w.iter()
        .map(|(k, p)| (k.lod_level, k.t, k.z, k.y, k.x, *p))
        .collect();
    v.sort_by_key(|e| (e.5, Reverse(e.0)));
    v
}

/// Hand over a tile that was fetched. Use this rather than inserting it into `pending`:
/// it also takes the tile off the `wanted` list, which is only made again by the next
/// prepare, so that loaders don't fetch it another time until then.
pub fn push_tile(pending: &PendingChunks, wanted: &Wanted, key: TileKey, tile: impl Into<Tile>) {
    // Locked in the same order as in `publish_wanted`, which would otherwise put the
    // key back.
    let mut pending = pending.lock().unwrap();
    pending.insert(key, tile.into());
    wanted.lock().unwrap().remove(&key);
}

/// Per-prepare timing + counts. Refreshed by every `prepare` /
/// `prepare_volume` call, exposed via `Volume::stats()` /
/// `Image::stats()` for performance diagnostics. Read it from
/// the render loop after `scene.prepare` returns; it reflects the
/// most recent prepare.
#[derive(Default, Clone, Debug)]
pub struct PrepareStats {
    /// Frame number this snapshot covers.
    pub frame: u64,
    /// Tiles drained from `pending_chunks` and successfully written.
    pub tiles_installed: usize,
    /// Tiles drained from `pending_chunks` but dropped (no longer visible, or there was no room
    /// because no resident tile was lower-priority).
    pub tiles_dropped: usize,
    /// Wallclock time spent in `process_pending_chunks`.
    pub process_pending_ns: u64,
    /// Wallclock time spent in `refresh_page_table`.
    pub refresh_page_table_ns: u64,
    /// Wallclock time spent in `publish_wanted`.
    pub publish_wanted_ns: u64,
    /// `queue.write_texture` calls into the atlas this prepare, or the number of trees written.
    pub atlas_writes: usize,
    /// `queue.write_texture` calls into the page table this prepare.
    pub page_table_writes: usize,
    /// Tiles on the GPU at end of prepare.
    pub resident_len: usize,
    /// `pending_chunks` size at end of prepare (tiles waiting after
    /// any per-frame cap).
    pub pending_len: usize,
}

/// Configuration for a single LOD level in the pyramid
#[derive(Debug, Clone)]
pub struct LodLevelConfig {
    /// Volume size at this LOD level (Z, Y, X) in voxels
    pub volume_size: (u32, u32, u32),
    /// Tile size at this LOD level (Z, Y, X) in voxels
    pub tile_size: (u32, u32, u32),
    /// Physical size of each voxel at this LOD level (Z, Y, X) in world units
    pub voxel_size: (f32, f32, f32),
    /// Effective resolution ratio relative to LOD 0 (1.0, 2.0, 4.0, ...).
    /// For isotropic downsampling this equals the per-axis ratio. For anisotropic
    /// downsampling (e.g. 2× in XY but not Z) use max(sz_i/sz_0, sy_i/sy_0, sx_i/sx_0).
    /// TODO: replace with per-axis (f32, f32, f32) and make `select_lod_at`
    /// weight the axes by the projected viewing direction so LOD selection is
    /// accurate regardless of orientation.
    pub scale_factor: f32,
    /// Translation offset (Z, Y, X) in world units - for mapping data space to world space
    pub translation: (f32, f32, f32),
}

impl LodLevelConfig {
    /// Calculate grid size (number of tiles in each dimension)
    pub fn grid_size(&self) -> (u32, u32, u32) {
        let (vz, vy, vx) = self.volume_size;
        let (tz, ty, tx) = self.tile_size;
        (
            vz.div_ceil(tz),
            vy.div_ceil(ty),
            vx.div_ceil(tx),
        )
    }

    /// Tiles of the finer level `child` that overlap `tile` of this one. Levels
    /// needn't differ by a factor of two, nor do their tiles have to line up.
    fn child_tiles(&self, child: &Self, tile: (u32, u32, u32)) -> Vec<(u32, u32, u32)> {
        // Tolerate rounding in the voxel sizes.
        const TOLERANCE: f32 = 1e-3;
        let range = |tile: u32, grid: u32, child_grid: u32, size: f32, child_size: f32| {
            let ratio = size / child_size;
            let first = (tile as f32 * ratio + TOLERANCE).floor() as u32;
            // Coarser levels are often rounded down, so their last tile stands
            // for everything that's left.
            let end = if tile + 1 == grid {
                child_grid
            } else {
                (((tile + 1) as f32 * ratio - TOLERANCE).ceil() as u32).min(child_grid)
            };
            first.min(child_grid - 1)..end
        };
        let (grid, child_grid) = (self.grid_size(), child.grid_size());
        let size = |l: &Self| (
            l.tile_size.0 as f32 * l.voxel_size.0,
            l.tile_size.1 as f32 * l.voxel_size.1,
            l.tile_size.2 as f32 * l.voxel_size.2,
        );
        let (s, c) = (size(self), size(child));
        let zs = range(tile.0, grid.0, child_grid.0, s.0, c.0);
        let ys = range(tile.1, grid.1, child_grid.1, s.1, c.1);
        let xs = range(tile.2, grid.2, child_grid.2, s.2, c.2);
        let mut tiles = Vec::with_capacity(zs.len() * ys.len() * xs.len());
        for z in zs {
            for y in ys.clone() {
                tiles.extend(xs.clone().map(|x| (z, y, x)));
            }
        }
        tiles
    }
}

/// Where resident tiles are kept.
pub enum Storage {
    Atlas(Atlas),
    Trees(TreePool),
}

impl Storage {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Atlas(atlas) => atlas.len(),
            Self::Trees(trees) => trees.len(),
        }
    }

    fn contains(&self, key: &TileKey) -> bool {
        match self {
            Self::Atlas(atlas) => atlas.contains(key),
            Self::Trees(trees) => trees.contains(key),
        }
    }

    fn keys(&self) -> Box<dyn Iterator<Item = &TileKey> + '_> {
        match self {
            Self::Atlas(atlas) => Box::new(atlas.keys()),
            Self::Trees(trees) => Box::new(trees.keys()),
        }
    }

    /// What tiles may cost together: slots, or texels.
    fn capacity(&self) -> u64 {
        match self {
            Self::Atlas(atlas) => atlas.capacity() as u64,
            Self::Trees(trees) => trees.capacity(),
        }
    }

    /// Tiles that aren't there have one too, though it may be a guess.
    fn cost(&self, key: &TileKey) -> u64 {
        match self {
            Self::Atlas(_) => 1,
            Self::Trees(trees) => trees.cost(key),
        }
    }

    fn entry(&self, key: &TileKey) -> Option<[u32; 4]> {
        match self {
            Self::Atlas(atlas) => atlas.entry(key),
            Self::Trees(trees) => trees.entry(key),
        }
    }

    fn accepts(&self, tile: &Tile) -> bool {
        match (self, tile) {
            (Self::Atlas(atlas), Tile::Voxels(data)) => atlas.accepts(data),
            (Self::Trees(trees), Tile::Labels(tile)) => trees.accepts(tile),
            _ => false,
        }
    }

    fn remove(&mut self, key: &TileKey) {
        match self {
            Self::Atlas(atlas) => atlas.remove(key),
            Self::Trees(trees) => trees.remove(key),
        }
    }
}

/// Virtual-texture rendering strategy.
///
/// Keeps tiles in a [`Storage`], with a page table
/// (2D-array texture) so the entire volume can be rendered with a single
/// draw call.
///
/// Already reused across `Image` (slice plane) and `*Volume` (ray march)
/// visuals — same atlas + page-table machinery, different consumer shader.
/// TODO: make a single `VirtualTextureData` shareable across multiple
/// visuals — 4-up orthogonal slices + a volume + cut planes all reading
/// from one resident atlas, no duplicate decodes, single `wanted` set
/// driven by the union of view frustums. Today each visual owns its VT
/// exclusively; sharing needs the visuals to hold a handle (`Arc<RwLock>`
/// or `Rc<RefCell>`) instead of the value, plus a `wanted` publisher
/// that merges contributions from each visual's `prepare`.
pub struct VirtualTextureData {
    pub levels: Vec<LodLevelConfig>,

    pub storage: Storage,

    // Page table (owns its own texture + view)
    pub page_table: PageTable,

    /// The entry the page table has for each tile, by SPATIAL key (t forced to 0). Two uses,
    /// both about gating GPU writes:
    ///   1. entries that are what they should be aren't written again.
    ///   2. On eviction, lets us detect when what a page-table entry
    ///      references is about to be recycled, so we can clear the
    ///      entry instead of letting the shader read garbage.
    ///
    /// NOT consulted by the eviction filter — that's the deadlock trap.
    written_entries: HashMap<TileKey, [u32; 4]>,
    // TileKey → last frame the tile was accessed
    lru_map: HashMap<TileKey, u64>,
    /// Tiles that turned out to be malformed. They aren't asked for again.
    rejected: HashSet<TileKey>,

    /// Tile bytes that have been fetched (by whoever the consumer
    /// wired up) and are waiting to be uploaded to the atlas. Drained
    /// at the top of every prepare via `process_pending_chunks`.
    pub pending_chunks: PendingChunks,
    /// Set of tiles bovista currently wants resident in the atlas,
    /// keyed by full TileKey. Value is priority (lower = more urgent;
    /// 0 means "user is looking at this t now"). Rebuilt atomically
    /// from scratch at the end of every prepare; loaders read it and
    /// decide what to fetch and in what order. No callbacks.
    pub wanted: Wanted,

    /// Diagnostic snapshot of the most recent prepare. Read by the
    /// example's render loop to print `[perf]` lines.
    pub stats: PrepareStats,

    frame_counter: u64,

    /// Visible tile spatial keys. All entries have `t = 0` — this set is
    /// "which (lod, z, y, x) tiles are visible," independent of timepoint.
    /// Pending-drain and LRU touching compare against the SPATIAL part of
    /// the keys of resident tiles.
    pub visible_tile_keys: HashSet<TileKey>,
    /// Latch so we warn at most once per under→over transition when the
    /// visible working set can't fit in the atlas (guaranteed thrash),
    /// instead of spamming every prepare.
    over_capacity_warned: bool,
    pub lod_bias: f32,
    /// Extra (negative) LOD bias applied when the ideal tiles don't fit in the
    /// atlas. Recomputed every prepare; see `fit_visible_to_storage`.
    fit_bias: f32,
    /// Upload budget: tiles moved from `pending_chunks` into the atlas per
    /// prepare. Excess tiles wait for the next one.
    pub max_tiles_per_frame: usize,
    target_pixels_per_voxel: f32,
    pub cached_ideal_lod: usize,
    /// Timepoint the caller wants to display. Missing tiles at this t
    /// fall back to coarser LODs via the shader's existing LOD-walk;
    /// the shader's `desired_t` uniform compare also rejects any stale
    /// entries left in the page table from a previous t. As fine tiles
    /// arrive via `process_pending_chunks` the page table refines.
    desired_t: u32,
    /// Prefetch ±N timepoints around `desired_t` every prepare. Runs
    /// through the SAME request path as current-t (residency check +
    /// request_tile dedupe), so the atlas is the single source of
    /// truth — already-resident tiles cost a HashMap lookup, never a
    /// re-decode. 0 disables.
    prefetch_lookahead: u32,
    /// Total number of timepoints in the dataset. Used to clamp the
    /// prefetch range; otherwise the strategy has no way to know it.
    t_count: u32,
}

impl VirtualTextureData {
    pub fn new(device: &Device, levels: Vec<LodLevelConfig>, storage: Storage) -> Self {
        assert!(!levels.is_empty(), "VirtualTextureData requires at least one LOD level");
        Self {
            page_table: PageTable::new(device, &levels),
            storage,
            written_entries: HashMap::new(),
            lru_map: HashMap::new(),
            rejected: HashSet::new(),
            pending_chunks: Arc::new(Mutex::new(HashMap::new())),
            wanted: Arc::new(Mutex::new(HashMap::new())),
            stats: PrepareStats::default(),
            frame_counter: 0,
            visible_tile_keys: HashSet::new(),
            over_capacity_warned: false,
            lod_bias: 0.0,
            fit_bias: 0.0,
            max_tiles_per_frame: DEFAULT_TILES_PER_FRAME,
            target_pixels_per_voxel: 1.0,
            cached_ideal_lod: 0,
            levels,
            desired_t: 0,
            prefetch_lookahead: 0,
            t_count: 1,
        }
    }

    /// Configure background prefetching of neighboring timepoints.
    /// `t_count` is the total number of timepoints in the dataset
    /// (used to clamp range). Pass `lookahead = 0` to disable.
    pub fn set_prefetch(&mut self, lookahead: u32, t_count: u32) {
        self.prefetch_lookahead = lookahead;
        self.t_count = t_count.max(1);
    }

    /// Caller-facing knob: request that the displayed timepoint be `t`.
    /// `refresh_page_table` on the next `prepare()` call points the
    /// page table at any resident tiles at `t`. Spatials with no
    /// resident `t` tile fall back through the shader's LOD chain;
    /// they snap in as fine tiles arrive in `process_pending_chunks`.
    pub fn set_desired_timepoint(&mut self, t: u32) {
        self.desired_t = t;
    }

    pub fn desired_t(&self) -> u32 { self.desired_t }

    /// The box that the volume fills, in its local space.
    pub fn volume_aabb(&self) -> AABB {
        let LodLevelConfig { translation, volume_size, voxel_size, .. } = &self.levels[0];
        let min = glam::Vec3::new(translation.2, translation.1, translation.0);
        let size = glam::Vec3::new(
            volume_size.2 as f32 * voxel_size.2,
            volume_size.1 as f32 * voxel_size.1,
            volume_size.0 as f32 * voxel_size.0,
        );
        AABB::new(min, min + size)
    }

    /// The uniforms that say where to find voxels. How to show them is up to the visual.
    pub fn uniforms(&self) -> VTUniforms {
        let (atlas_cols, atlas_rows, apron) = match &self.storage {
            Storage::Atlas(atlas) => (atlas.cols(), atlas.rows(), atlas.apron()),
            Storage::Trees(_) => (0, 0, 0),
        };
        VTUniforms {
            atlas_cols,
            atlas_rows,
            lod_count: self.levels.len().min(VT_MAX_LODS) as u32,
            page_table_width: self.page_table.width,
            target_lod: self.cached_ideal_lod as u32,
            desired_t: self.desired_t(),
            apron,
            lods: self.lod_infos(),
            ..VTUniforms::default()
        }
    }

    /// (resident, visible) — how many of the visible spatial tiles at
    /// `desired_t` are actually in the atlas right now. Useful for
    /// progress reporting; returns (0, 0) before the first prepare.
    pub fn current_t_load_status(&self) -> (usize, usize) {
        let target = self.desired_t;
        let resident = self.visible_tile_keys.iter()
            .filter(|s| {
                let key = TileKey { lod_level: s.lod_level, t: target,
                                    z: s.z, y: s.y, x: s.x };
                self.storage.contains(&key)
            })
            .count();
        (resident, self.visible_tile_keys.len())
    }

    // ── Tile management ──────────────────────────────────────────────────────

    /// Ask for nothing until the next prepare.
    pub fn stop_loading(&mut self) {
        self.wanted.lock().unwrap().clear();
    }

    fn process_pending_chunks(&mut self, device: &Device, queue: &Queue) {
        let started = web_time::Instant::now();
        let mut pending: Vec<(TileKey, Tile)> = {
            let mut guard = self.pending_chunks.lock().unwrap();
            guard.drain().collect()
        };

        let mut installed = 0usize;
        let mut dropped = 0usize;
        let mut deferred: Vec<(TileKey, Tile)> = Vec::new();
        // For an atlas, which takes them together.
        let mut installs: Vec<(TileKey, TileData)> = Vec::new();

        if !pending.is_empty() {
            // Build the eviction candidate list ONCE
            // (single O(N log N) sort vs O(N) scan per tile).
            let frame_counter = self.frame_counter;
            let mut candidates: Vec<(u64, u64, TileKey)> = self.storage.keys()
                .map(|k| {
                    let eff = self.distance(k);
                    let age = frame_counter
                        .saturating_sub(*self.lru_map.get(k).unwrap_or(&0));
                    (eff, age, *k)
                })
                .collect();
            candidates.sort_by_key(|&(eff, age, _)| (eff, age));

            // Sort pending by install priority so current-t visible tiles
            // install before prefetch-t tiles within the per-frame budget.
            // Without this, `pending.drain()` returns tiles in HashMap order
            // (effectively random) — and when pending is dominated by
            // prefetch entries, current-t tiles starve and `loaded N/M`
            // stays well below M even though the missing tiles are sitting
            // in pending. Coarse tiles come first, as they cover more.
            pending.sort_by_key(|(k, _)| (self.distance(k), Reverse(k.lod_level)));

            for (key, tile) in pending {
                // A bad shape can come from a caller that supplies it separately from the
                // data (the WASM binding), e.g. with transposed axes. Writing that would
                // panic, which in WASM breaks the viewer for good.
                if !self.storage.accepts(&tile) {
                    match &tile {
                        Tile::Voxels(data) => log::warn!(
                            "skipping malformed tile {key:?}: {} bytes, shape {}x{}x{}, {:?}, for tiles of {:?}",
                            data.data.len(), data.z_shape, data.y_shape, data.x_shape,
                            data.format, self.levels[0].tile_size,
                        ),
                        Tile::Labels(tile) => log::warn!(
                            "skipping malformed tile {key:?} of {:?} labels, for tiles of {:?}",
                            tile.size, self.levels[0].tile_size,
                        ),
                    }
                    self.rejected.insert(key);
                    dropped += 1;
                    continue;
                }
                if installed >= self.max_tiles_per_frame {
                    // Frame budget spent — defer the rest. Lower-priority
                    // tiles fall to the back of next frame's sort.
                    deferred.push((key, tile));
                    continue;
                }
                self.rejected.remove(&key);
                // New data for a resident tile replaces it, so edits
                // (e.g. painting labels) show without a gap. Loaders are never
                // asked for resident tiles, so this isn't duplicate work.
                if !self.storage.contains(&key) && !self.visible_tile_keys.contains(&key.spatial()) {
                    dropped += 1;
                    continue;
                }
                match tile {
                    Tile::Voxels(data) => {
                        if !self.reserve_slot(queue, key, &mut candidates) {
                            dropped += 1;
                            continue;
                        }
                        installs.push((key, data));
                    }
                    Tile::Labels(tile) => {
                        if !self.reserve_tree(queue, key, tile, &mut candidates) {
                            dropped += 1;
                            continue;
                        }
                    }
                }
                self.lru_map.insert(key, self.frame_counter);
                installed += 1;
            }
        }

        let (visible, desired_t) = (&self.visible_tile_keys, self.desired_t);
        let (changed, atlas_writes) = match &mut self.storage {
            Storage::Atlas(atlas) => atlas.write(queue, &installs),
            Storage::Trees(trees) => {
                let changed = trees.write(device, queue, self.max_tiles_per_frame, |key| {
                    if visible.contains(&key.spatial()) { u64::from(key.t.abs_diff(desired_t)) } else { u64::MAX }
                });
                let writes = changed.len();
                (changed, writes)
            }
        };
        let mut page_table_writes = 0usize;
        for key in changed {
            // An entry for another timepoint is of no use now, but it may be later.
            if key.t == self.desired_t || self.is_in_page_table(&key) {
                page_table_writes += self.write_page_table_entry(queue, key) as usize;
            }
        }
        // Re-queue deferred entries into pending for next frame.
        if !deferred.is_empty() {
            let mut guard = self.pending_chunks.lock().unwrap();
            for (key, tile) in deferred {
                // unless a newer version came in the meantime
                guard.entry(key).or_insert(tile);
            }
        }
        self.stats.process_pending_ns = started.elapsed().as_nanos() as u64;
        self.stats.tiles_installed = installed;
        self.stats.tiles_dropped = dropped;
        self.stats.atlas_writes = atlas_writes;
        self.stats.page_table_writes = page_table_writes;
    }

    /// Whether it wasn't what it should be already.
    fn write_page_table_entry(&mut self, queue: &Queue, key: TileKey) -> bool {
        let Some(entry) = self.storage.entry(&key) else { return false };
        if self.written_entries.insert(key.spatial(), entry) == Some(entry) { return false; }
        self.page_table.write(queue, &key, entry);
        true
    }

    /// How many timepoints a tile is from the one that's shown, or `u64::MAX` if it's
    /// out of view.
    fn distance(&self, key: &TileKey) -> u64 {
        if self.visible_tile_keys.contains(&key.spatial()) {
            u64::from(key.t.abs_diff(self.desired_t))
        } else {
            u64::MAX
        }
    }

    /// Rebuild `wanted` atomically from current state: every visible
    /// spatial at `desired_t` (priority 0), plus the next N prefetch
    /// timepoints (priority = offset), skipping anything already
    /// resident, and anything there'd be no room for. Loaders read this map
    /// and decide what to fetch and in what order.
    fn publish_wanted(&mut self) {
        let t0 = web_time::Instant::now();
        let lookahead = self.prefetch_lookahead as i32;

        // If the visible working set alone exceeds what there's room for, not every
        // visible tile can be resident at once — they evict each other and
        // get re-requested every frame (the "loaded plateaus below visible,
        // pending churns" thrash). Warn once per under→over transition so
        // the caller knows to raise the budget.
        let capacity = self.storage.capacity();
        let over_capacity = self.visible_cost() > capacity;
        if over_capacity && !self.over_capacity_warned {
            log::warn!(
                "VT thrash: {} tiles are visible, which don't all fit in GPU memory. Raise \
                 max_tiles, or max_bytes for labels.",
                self.visible_tile_keys.len(),
            );
        }
        self.over_capacity_warned = over_capacity;
        // Snapshot pending keys so a worker doesn't re-fetch a tile
        // that's already decoded and waiting in line to install.
        let pending_keys: HashSet<TileKey> = {
            let guard = self.pending_chunks.lock().unwrap();
            guard.keys().copied().collect()
        };

        // Bound the wanted set so pending doesn't accumulate to host
        // RAM OOM. The earlier `atlas_capacity - pending` cap kept
        // pending bounded but it plateaued near atlas_capacity (~4 GB+
        // host RAM at 4 MB/tile) because the rate equilibrium settled
        // wherever publish lets enough through to match the install
        // drain rate. We want pending to plateau MUCH lower.
        //
        // PENDING_TARGET is a small constant: workers can only race
        // ahead of the installer by this many tiles. Equilibrium
        // pending sits at ~PENDING_TARGET minus the few keys in flight
        // at any moment. Tradeoff: prefetch lookahead at LOD0 (where
        // visible count dominates) is silently bounded by this target,
        // because the same wanted slots prioritize current-t first.
        //
        // 512 ≈ 2 GB host RAM at 4 MB/tile, well under any sane
        // budget. The renderer drains 16/frame so 512 is ~1 s of
        // install buffer.
        const PENDING_TARGET: usize = 512;
        let effective_cap = PENDING_TARGET.saturating_sub(pending_keys.len());

        // A tile only replaces those further from the current timepoint, see
        // `evict_for`. So tiles that are as close as it, or closer, use up
        // what it could have. If it were asked for regardless, it would be
        // fetched and dropped again every frame.
        let mut taken = vec![0u64; lookahead.max(0) as usize + 1];
        let not_resident = pending_keys.iter().filter(|k| !self.storage.contains(k));
        for key in self.storage.keys().chain(not_resident) {
            if let Some(count) = usize::try_from(self.distance(key)).ok().and_then(|d| taken.get_mut(d)) {
                *count += self.storage.cost(key);
            }
        }

        let mut next: HashMap<TileKey, i32> = HashMap::new();
        let mut taken_until = 0;
        let mut asked = 0;
        for offset in 0..=lookahead {
            taken_until += taken[offset as usize];
            let room = capacity.saturating_sub(taken_until + asked);
            let most = effective_cap.saturating_sub(next.len());
            if room == 0 || most == 0 {
                break; // there's even less for later ones
            }
            let t = i64::from(self.desired_t) + i64::from(offset);
            if self.t_count > 1 && t >= i64::from(self.t_count) {
                break;
            }
            let mut missing: Vec<TileKey> = self.visible_tile_keys.iter()
                .map(|spatial| TileKey { t: t as u32, ..*spatial })
                .filter(|key| {
                    !self.storage.contains(key)
                        && !pending_keys.contains(key)
                        && !self.rejected.contains(key)
                })
                .collect();
            let cost: u64 = missing.iter().map(|key| self.storage.cost(key)).sum();
            if missing.len() > most || cost > room {
                missing.sort_by_key(|key| Reverse(key.lod_level)); // coarse ones cover more
                let mut left = room;
                missing.retain(|key| {
                    let fits = left.checked_sub(self.storage.cost(key));
                    left = fits.unwrap_or(left);
                    fits.is_some()
                });
                missing.truncate(most);
            }
            asked += missing.iter().map(|key| self.storage.cost(key)).sum::<u64>();
            next.extend(missing.into_iter().map(|key| (key, offset)));
        }

        // Both locked, in this order, so that what's pushed meanwhile isn't asked for
        // again; see `push_tile`.
        let pending = self.pending_chunks.lock().unwrap();
        next.retain(|key, _| !pending.contains_key(key));
        *self.wanted.lock().unwrap() = next;
        drop(pending);
        self.stats.publish_wanted_ns = t0.elapsed().as_nanos() as u64;
    }

    /// For every visible spatial, point the page table at
    /// the `desired_t` tile if resident. Tiles at other
    /// timepoints sit in storage silently — the shader's `desired_t`
    /// compare rejects any page-table entries left at other t's, so no
    /// explicit clear is needed when desired_t changes.
    ///
    /// Two cheap gates keep the GL traffic bounded:
    ///   - skip spatials with no resident `desired_t` tile,
    ///   - skip spatials whose entry in `written_entries` is already right.
    ///
    /// In steady state (page table fully wired for desired_t), this runs
    /// zero `queue.write_texture` calls.
    ///
    /// O(visible) per call; cheap enough to run every prepare.
    fn refresh_page_table(&mut self, queue: &Queue) {
        let t0 = web_time::Instant::now();
        let target = self.desired_t;
        let mut writes = 0usize;
        let visible: Vec<TileKey> =
            self.visible_tile_keys.iter().copied().collect();
        for spatial in &visible {
            let key = TileKey { lod_level: spatial.lod_level, t: target,
                                z: spatial.z, y: spatial.y, x: spatial.x };
            writes += self.write_page_table_entry(queue, key) as usize;
        }
        self.stats.refresh_page_table_ns = t0.elapsed().as_nanos() as u64;
        // Add to atlas-vs-page-table breakdown so it's clear how many
        // page-table writes came from this path vs process_pending.
        self.stats.page_table_writes += writes;
    }

    /// Give a tile a slot in the atlas, someone else's if need be.
    fn reserve_slot(&mut self, queue: &Queue, key: TileKey, candidates: &mut Vec<(u64, u64, TileKey)>) -> bool {
        loop {
            let Storage::Atlas(atlas) = &mut self.storage else { return false };
            if atlas.reserve(key) { return true; }
            if !self.evict_for(queue, &key, candidates) { return false; }
        }
    }

    /// Give a tree a place in the pool, after evicting as many as that takes.
    fn reserve_tree(
        &mut self, queue: &Queue, key: TileKey, mut tile: LabelTile, candidates: &mut Vec<(u64, u64, TileKey)>,
    ) -> bool {
        let mut is_compact = false;
        loop {
            let Storage::Trees(trees) = &mut self.storage else { return false };
            tile = match trees.reserve(key, tile) {
                Ok(()) => return true,
                Err(tile) => tile,
            };
            // Gaps are all that's in the way sometimes.
            if !is_compact && trees.compact(&tile) {
                is_compact = true;
                continue;
            }
            // Don't make all others go in vain.
            let fits = trees.cost(&key) <= trees.capacity();
            if !fits || !self.evict_for(queue, &key, candidates) {
                // What it replaced is gone too.
                self.clear_page_table_entry(queue, &key);
                return false;
            }
        }
    }

    /// Evict the worst-priority entry from `candidates`
    /// (a sorted-ascending list built once per `process_pending`
    /// batch) that's less important than `key`. Returns whether there was one.
    ///
    /// Effective distance per tile, see [`Self::distance`]:
    ///   non-visible spatial → u64::MAX (always evictable)
    ///   visible spatial     → |tile.t - desired_t|
    /// Within a tier, oldest LRU loses. The incoming tile claims the room
    /// iff `eff > its own distance`, so a current-t arrival (dist 0)
    /// can claim that of any non-current tile; a prefetch at distance D can only
    /// claim that of tiles at distance > D.
    fn evict_for(&mut self, queue: &Queue, key: &TileKey, candidates: &mut Vec<(u64, u64, TileKey)>) -> bool {
        let incoming_dist = self.distance(key);
        // Pop from the prebuilt sorted list (tail is most-evictable).
        while let Some((eff, age, victim)) = candidates.pop() {
            if eff <= incoming_dist {
                // Push back: a later iteration with smaller
                // incoming_dist may still be able to claim this.
                candidates.push((eff, age, victim));
                return false;
            }
            // Gone already?
            if !self.storage.contains(&victim) { continue; }
            self.storage.remove(&victim);
            self.lru_map.remove(&victim);
            self.clear_page_table_entry(queue, &victim);
            return true;
        }
        false
    }

    /// Whether the entry for its place is that of this tile, not of another timepoint.
    fn is_in_page_table(&self, key: &TileKey) -> bool {
        let time = page_table::time_bits(u32::MAX);
        self.written_entries.get(&key.spatial()).is_some_and(|entry| entry[0] & time == page_table::time_bits(key.t))
    }

    fn clear_page_table_entry(&mut self, queue: &Queue, key: &TileKey) {
        if !self.is_in_page_table(key) { return; }
        self.written_entries.remove(&key.spatial());
        self.page_table.clear(queue, key);
    }

    // ── Visibility / LOD selection ────────────────────────────────────────────

    /// Per-LOD uniforms for the shaders. All levels are addressed through
    /// volume UV, which spans the LOD-0 extent.
    pub fn lod_infos(&self) -> [VTLodInfo; VT_MAX_LODS] {
        fn xyz<T: Copy>((z, y, x): (T, T, T)) -> [T; 3] { [x, y, z] }
        let base_dims = xyz(self.levels[0].volume_size);
        let base_voxel = xyz(self.levels[0].voxel_size);
        let mut lods = [VTLodInfo::default(); VT_MAX_LODS];
        for (info, level) in lods.iter_mut().zip(&self.levels) {
            let voxel = xyz(level.voxel_size);
            info.grid_dims = xyz(level.grid_size());
            info.volume_dims = xyz(level.volume_size);
            info.tile_dims = xyz(level.tile_size);
            for a in 0..3 {
                info.uv_to_voxel[a] = base_dims[a] as f32 * base_voxel[a] / voxel[a];
                info.tile_scale[a] = info.tile_dims[a] as f32 / info.uv_to_voxel[a];
            }
        }
        lods
    }

    fn visible_cost(&self) -> u64 {
        self.visible_tile_keys.iter()
            .map(|key| self.storage.cost(&TileKey { t: self.desired_t, ..*key }))
            .sum()
    }

    /// Run `update` (which fills `visible_tile_keys`), coarsening the LOD until
    /// the visible tiles fit in the storage. Otherwise they'd evict each other
    /// and be re-requested every frame.
    fn fit_visible_to_storage(&mut self, update: impl Fn(&mut Self)) {
        // 16 halvings of resolution; beyond that the pyramid is simply too shallow.
        const MAX_STEPS: i32 = 16;
        self.fit_bias = 0.0;
        update(self);
        if self.levels.len() == 1 {
            return;
        }
        for step in 1..=MAX_STEPS {
            if self.visible_cost() <= self.storage.capacity() {
                break;
            }
            self.fit_bias = -step as f32;
            update(self);
        }
    }

    /// How large trees are is only known once they're here, and can change which levels fit. So
    /// choose again before asking for more, or it could seem that all is loaded.
    fn refit_after_installs(&mut self, update: impl Fn(&mut Self)) {
        let is_news = self.stats.tiles_installed + self.stats.tiles_dropped > 0;
        if is_news && matches!(self.storage, Storage::Trees(_)) { self.fit_visible_to_storage(update); }
    }

    /// The LOD that's fine enough at `position`, going by how large LOD 0's voxels
    /// would be there on screen.
    fn select_lod_at(&self, position: Vec3, camera_info: &crate::visual::CameraInfo) -> usize {
        let lod0 = &self.levels[0];
        let tile_world_size = lod0.tile_size.2 as f32 * lod0.voxel_size.2;
        // Tile geometry and camera are in the visual's local space; sizes on
        // screen depend on world units.
        let tile_world_size =
            camera_info.model.transform_vector3(Vec3::X * tile_world_size).length();
        let screen_pixels = match camera_info.projection_mode {
            crate::ProjectionMode::Perspective => {
                let distance = camera_info
                    .model
                    .transform_vector3(position - camera_info.position)
                    .length();
                let min_distance = tile_world_size * 0.1;
                if distance < min_distance {
                    return 0;
                }
                let focal_length = camera_info.viewport_height as f32
                    / (2.0 * (camera_info.fov_y / 2.0).tan());
                (tile_world_size / distance) * focal_length
            }
            crate::ProjectionMode::Orthographic => {
                (tile_world_size / camera_info.ortho_height) * camera_info.viewport_height as f32
            }
        };

        let voxels_per_tile = lod0.tile_size.2 as f32;
        let pixels_per_voxel = screen_pixels / voxels_per_tile;
        let target = self.target_pixels_per_voxel * 2.0_f32.powf(-(self.lod_bias + self.fit_bias));

        for (lod, level) in self.levels.iter().enumerate() {
            if pixels_per_voxel * level.scale_factor >= target {
                return lod;
            }
        }
        self.levels.len() - 1
    }

    fn compute_tile_aabb(&self, lod_level: usize, tile_pos: (u32, u32, u32)) -> AABB {
        let level = &self.levels[lod_level];
        let (tz, ty, tx) = tile_pos;
        let (tile_size_z, tile_size_y, tile_size_x) = level.tile_size;
        let (voxel_z, voxel_y, voxel_x) = level.voxel_size;
        let (trans_z, trans_y, trans_x) = level.translation;

        let min = Vec3::new(
            tx as f32 * tile_size_x as f32 * voxel_x + trans_x,
            ty as f32 * tile_size_y as f32 * voxel_y + trans_y,
            tz as f32 * tile_size_z as f32 * voxel_z + trans_z,
        );

        let (vol_z, vol_y, vol_x) = level.volume_size;
        let actual_size_x = tile_size_x.min(vol_x - tx * tile_size_x);
        let actual_size_y = tile_size_y.min(vol_y - ty * tile_size_y);
        let actual_size_z = tile_size_z.min(vol_z - tz * tile_size_z);

        let max = min + Vec3::new(
            actual_size_x as f32 * voxel_x,
            actual_size_y as f32 * voxel_y,
            actual_size_z as f32 * voxel_z,
        );
        AABB::new(min, max)
    }

    fn plane_aabb_intersection(plane: &SlicePlane, aabb: &AABB) -> bool {
        let plane_pos = Vec3::from(plane.position);
        let plane_normal = Vec3::from(plane.normal);

        let corners = [
            aabb.min,
            Vec3::new(aabb.max.x, aabb.min.y, aabb.min.z),
            Vec3::new(aabb.min.x, aabb.max.y, aabb.min.z),
            Vec3::new(aabb.max.x, aabb.max.y, aabb.min.z),
            Vec3::new(aabb.min.x, aabb.min.y, aabb.max.z),
            Vec3::new(aabb.max.x, aabb.min.y, aabb.max.z),
            Vec3::new(aabb.min.x, aabb.max.y, aabb.max.z),
            aabb.max,
        ];

        let mut min_dist = f32::MAX;
        let mut max_dist = f32::MIN;
        for corner in &corners {
            let dist = plane_normal.dot(*corner - plane_pos);
            min_dist = min_dist.min(dist);
            max_dist = max_dist.max(dist);
        }

        let aabb_size = (aabb.max - aabb.min).length();
        let epsilon = aabb_size * 0.001;
        min_dist <= epsilon && max_dist >= -epsilon
    }

    fn update_visible_tiles(
        &mut self,
        slice_plane: &SlicePlane,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.visible_tile_keys.clear();

        let plane_normal = Vec3::from_array(slice_plane.normal);
        let plane_point = Vec3::from_array(slice_plane.position);
        // Signed distance: positive = camera on the normal-facing side.
        let signed_dist = (camera_info.position - plane_point).dot(plane_normal);

        // Project the camera position onto the slice plane.
        let center_point = camera_info.position - plane_normal * signed_dist;
        let ideal_lod = self.select_lod_at(center_point, camera_info);
        self.cached_ideal_lod = ideal_lod;

        // Hierarchical traversal from the coarsest LOD down to ideal_lod.
        let start_lod = self.levels.len() - 1;
        let start_level = &self.levels[start_lod];
        let start_grid = start_level.grid_size();
        let mut active_regions: Vec<(usize, u32, u32, u32)> = Vec::new();

        for tz in 0..start_grid.0 {
            for ty in 0..start_grid.1 {
                for tx in 0..start_grid.2 {
                    let aabb = self.compute_tile_aabb(start_lod, (tz, ty, tx));
                    let margin = (aabb.max - aabb.min) * 0.05;
                    if !camera_info.frustum.contains_aabb_xy(aabb.min - margin, aabb.max + margin) {
                        continue;
                    }
                    if Self::plane_aabb_intersection(slice_plane, &aabb) {
                        active_regions.push((start_lod, tz, ty, tx));
                    }
                }
            }
        }

        // Coarsest tiles as fallback coverage, so there's something to show
        // until the ideal ones arrive. Intermediate LODs are left out: they'd
        // inflate the visible count far above what fits.
        for &(lod, tz, ty, tx) in &active_regions {
            self.visible_tile_keys.insert(TileKey::new(lod, 0, tz, ty, tx));
        }

        for current_lod in (ideal_lod..start_lod).rev() {
            // Children on a parent's edge can belong to two parents.
            let mut next_regions = HashSet::new();
            for &(parent_lod, pz, py, px) in &active_regions {
                for child in self.levels[parent_lod].child_tiles(&self.levels[current_lod], (pz, py, px)) {
                    let region = (current_lod, child.0, child.1, child.2);
                    if next_regions.contains(&region) {
                        continue;
                    }
                    let aabb = self.compute_tile_aabb(current_lod, child);
                    let margin = (aabb.max - aabb.min) * 0.05;
                    if camera_info.frustum.contains_aabb_xy(aabb.min - margin, aabb.max + margin)
                        && Self::plane_aabb_intersection(slice_plane, &aabb)
                    {
                        next_regions.insert(region);
                    }
                }
            }
            active_regions = next_regions.into_iter().collect();
        }

        // Add the ideal_lod tiles — these are the ones we actually want to display.
        for &(lod, tz, ty, tx) in &active_regions {
            self.visible_tile_keys.insert(TileKey::new(lod, 0, tz, ty, tx));
        }
    }

    fn update_visible_tiles_volume(
        &mut self,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.visible_tile_keys.clear();
        if self.levels.is_empty() { return; }

        // Seed the stack from the coarsest (single or few tile) LOD.
        let coarsest = self.levels.len() - 1;
        let coarse_grid = self.levels[coarsest].grid_size();
        let mut stack: Vec<(usize, u32, u32, u32)> = Vec::with_capacity(
            (coarse_grid.0 * coarse_grid.1 * coarse_grid.2) as usize,
        );
        for tz in 0..coarse_grid.0 {
            for ty in 0..coarse_grid.1 {
                for tx in 0..coarse_grid.2 {
                    stack.push((coarsest, tz, ty, tx));
                }
            }
        }

        // Per-tile LOD selection: refine a tile only when its ideal LOD is finer than its
        // current LOD. Tiles close to the camera get refined; distant tiles stay coarse.
        // The coarsest tiles are always kept, to show until finer ones arrive.
        let mut seen = HashSet::new();
        while let Some((lod, tz, ty, tx)) = stack.pop() {
            // Children on a parent's edge can belong to two parents.
            if !seen.insert((lod, tz, ty, tx)) {
                continue;
            }
            let aabb = self.compute_tile_aabb(lod, (tz, ty, tx));

            // Frustum cull — skip tiles the camera cannot see.
            let margin = (aabb.max - aabb.min) * 0.05;
            if !camera_info.frustum.contains_aabb_xy(aabb.min - margin, aabb.max + margin) {
                continue;
            }

            if lod == coarsest {
                self.visible_tile_keys.insert(TileKey::new(lod, 0, tz, ty, tx));
            }

            if lod == 0 {
                // Already at finest LOD — just mark it.
                self.visible_tile_keys.insert(TileKey::new(lod, 0, tz, ty, tx));
                continue;
            }

            // How fine does the camera need this tile?
            let ideal_for_tile = self.select_lod_at((aabb.min + aabb.max) * 0.5, camera_info);

            if lod <= ideal_for_tile {
                // Current LOD is fine enough (camera is far away enough) — use this tile.
                self.visible_tile_keys.insert(TileKey::new(lod, 0, tz, ty, tx));
            } else {
                // Need finer data — push children of the next finer LOD.
                stack.extend(
                    self.levels[lod]
                        .child_tiles(&self.levels[lod - 1], (tz, ty, tx))
                        .into_iter()
                        .map(|(z, y, x)| (lod - 1, z, y, x)),
                );
            }
        }

        // The shader looks from here to coarser LODs first. Starting at the
        // finest one in use keeps the coarse fallback from hiding finer tiles.
        self.cached_ideal_lod =
            self.visible_tile_keys.iter().map(|k| k.lod_level).min().unwrap_or(coarsest);
    }

    pub(crate) fn prepare_volume(
        &mut self,
        device: &Device,
        queue: &Queue,
        frame_number: u64,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.stats = PrepareStats { frame: frame_number, ..Default::default() };
        self.frame_counter = frame_number;
        self.fit_visible_to_storage(|vt| vt.update_visible_tiles_volume(camera_info));
        // Touch LRU for displayed slots (at desired_t — anything else
        // is shader-filtered out by the page-table t-compare).
        let target = self.desired_t;
        for spatial in &self.visible_tile_keys {
            let key = TileKey { lod_level: spatial.lod_level, t: target,
                                z: spatial.z, y: spatial.y, x: spatial.x };
            if self.storage.contains(&key) {
                self.lru_map.insert(key, frame_number);
            }
        }
        self.process_pending_chunks(device, queue);
        self.refit_after_installs(|vt| vt.update_visible_tiles_volume(camera_info));
        self.refresh_page_table(queue);
        // Publish what we want; the loader (whoever wired one up) picks
        // it up on its next poll.
        self.publish_wanted();
        self.stats.resident_len = self.storage.len();
        self.stats.pending_len = self.pending_chunks.lock().unwrap().len();
    }

    // ── Main prepare ─────────────────────────────────────────────────────────

    pub(crate) fn prepare(
        &mut self,
        device: &Device,
        queue: &Queue,
        slice_plane: &SlicePlane,
        frame_number: u64,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.stats = PrepareStats { frame: frame_number, ..Default::default() };
        self.frame_counter = frame_number;
        self.fit_visible_to_storage(|vt| vt.update_visible_tiles(slice_plane, camera_info));

        // Touch LRU for displayed slots (at desired_t — anything else
        // is shader-filtered).
        let target = self.desired_t;
        for spatial in &self.visible_tile_keys {
            let key = TileKey { lod_level: spatial.lod_level, t: target,
                                z: spatial.z, y: spatial.y, x: spatial.x };
            if self.storage.contains(&key) {
                self.lru_map.insert(key, frame_number);
            }
        }

        self.process_pending_chunks(device, queue);
        self.refit_after_installs(|vt| vt.update_visible_tiles(slice_plane, camera_info));
        self.refresh_page_table(queue);
        self.publish_wanted();
        self.stats.resident_len = self.storage.len();
        self.stats.pending_len = self.pending_chunks.lock().unwrap().len();
    }
}

#[cfg(test)]
mod tests {
    use super::LodLevelConfig;

    fn level(size: u32, voxel: f32) -> LodLevelConfig {
        LodLevelConfig {
            volume_size: (1, 1, size),
            tile_size: (1, 1, 256),
            voxel_size: (1.0, 1.0, voxel),
            scale_factor: voxel,
            translation: (0.0, 0.0, 0.0),
        }
    }

    fn children(coarse: &LodLevelConfig, fine: &LodLevelConfig, x: u32) -> Vec<u32> {
        coarse.child_tiles(fine, (0, 0, x)).into_iter().map(|t| t.2).collect()
    }

    #[test]
    fn child_tiles_follow_position_not_grid_ratio() {
        // factor 3: four fine tiles, two coarse ones
        let (fine, coarse) = (level(800, 1.0), level(267, 800.0 / 267.0));
        assert_eq!(children(&coarse, &fine, 0), [0, 1, 2]);
        assert_eq!(children(&coarse, &fine, 1), [2, 3]);
        // factor 2
        let (fine, coarse) = (level(1024, 1.0), level(512, 2.0));
        assert_eq!(children(&coarse, &fine, 0), [0, 1]);
        assert_eq!(children(&coarse, &fine, 1), [2, 3]);
    }

    #[test]
    fn child_tiles_reach_the_end_of_a_rounded_down_level() {
        let (fine, coarse) = (level(513, 1.0), level(256, 2.0));
        assert_eq!(children(&coarse, &fine, 0), [0, 1, 2]);
    }
}
