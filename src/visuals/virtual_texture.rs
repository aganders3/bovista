//! Virtual-texture rendering data: atlas, page table, LOD selection, tile streaming.

use crate::visuals::gpu_structs::{TileData, TileKey, VTLodInfo, AABB, VTUniforms, VT_MAX_LODS};
use crate::visuals::image::SlicePlane;
use crate::visuals::atlas::AtlasAllocator;
use crate::visuals::page_table::PageTable;
use crate::visuals::tile_border::{padded_tile, value_range, LowFaces, NEIGHBORS};
use glam::Vec3;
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

/// Type alias for pending chunks queue (can be shared across threads)
pub type PendingChunks = Arc<Mutex<HashMap<TileKey, TileData>>>;

/// Set of tiles bovista currently wants in the atlas, keyed by full
/// TileKey, value = priority (lower = more urgent). Rebuilt from
/// scratch at the end of every prepare; loaders read it to decide
/// what to fetch.
pub type Wanted = Arc<Mutex<HashMap<TileKey, i32>>>;

/// Snapshot of the wanted set as `(lod_level, t, z, y, x, priority)`
/// tuples, sorted by priority (lower = more urgent; 0 = "user is looking
/// at this t now", positive = prefetch offset). Shared by every language
/// binding so the sort + projection lives in one place.
pub fn wanted_sorted(wanted: &Wanted) -> Vec<(usize, u32, u32, u32, u32, i32)> {
    let w = wanted.lock().unwrap();
    let mut v: Vec<_> = w.iter()
        .map(|(k, p)| (k.lod_level, k.t, k.z, k.y, k.x, *p))
        .collect();
    v.sort_by_key(|e| e.5);
    v
}

/// Per-prepare timing + counts. Refreshed by every `prepare` /
/// `prepare_volume` call, exposed via `VolumeVisual::stats()` /
/// `Image::stats()` for performance diagnostics. Read it from
/// the render loop after `scene.prepare` returns; it reflects the
/// most recent prepare.
#[derive(Default, Clone, Debug)]
pub struct PrepareStats {
    /// Frame number this snapshot covers.
    pub frame: u64,
    /// Tiles drained from `pending_chunks` and successfully written.
    pub tiles_installed: usize,
    /// Tiles drained from `pending_chunks` but dropped (no longer visible, or `alloc_or_evict` returned
    /// None because no resident slot was lower-priority).
    pub tiles_dropped: usize,
    /// Wallclock time spent in `process_pending_chunks`.
    pub process_pending_ns: u64,
    /// Wallclock time spent in `refresh_page_table`.
    pub refresh_page_table_ns: u64,
    /// Wallclock time spent in `publish_wanted`.
    pub publish_wanted_ns: u64,
    /// `queue.write_texture` calls into the atlas this prepare.
    pub atlas_writes: usize,
    /// `queue.write_texture` calls into the page table this prepare.
    pub page_table_writes: usize,
    /// `slot_map` size at end of prepare (atlas occupancy).
    pub slot_map_len: usize,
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
    /// TODO: replace with per-axis (f32, f32, f32) and make `select_lod_for_tile`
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

/// Virtual-texture rendering strategy.
///
/// Maintains one or more physical 3D atlas textures plus a page table
/// (2D-array texture) so the entire volume can be rendered with a single
/// draw call. Up to `MAX_ATLAS_COUNT` atlases per visual — each atlas has
/// its own free-list allocator and identical dimensions; the page-table
/// entry encodes which atlas a tile lives in. atlas_count=1 produces the
/// same on-GPU behavior as before, just with a 2-bit atlas_id field in
/// the page table that's always 0.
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

    // Tile size assumed uniform across all LODs (validated in new()).
    pub tile_size: (u32, u32, u32),  // (z, y, x)

    // Physical atlas resources. `atlas_allocators.len() == atlas_count`;
    // `atlas_textures` and `atlas_views` are always MAX_ATLAS_COUNT long —
    // entries past `atlas_count` are 1×1×1 dummies (kept around so the
    // shader bind group's 4-texture layout is always satisfied).
    atlas_allocators: Vec<AtlasAllocator>,
    pub atlas_textures: Vec<wgpu::Texture>,
    pub atlas_views: Vec<wgpu::TextureView>,
    pub atlas_count: usize,
    /// Voxel format of the atlas; incoming tiles must match it.
    /// `R16Float` (2 bytes/voxel) or `R32Float` (exact for u16 and for
    /// integers up to 2^24, at twice the memory), or `R16Unorm` (2 bytes/voxel,
    /// exact for u16; see `supported_format`), or `R8Unorm` (1 byte/voxel, exact for
    /// u8). `Rgba8Unorm` and `Rgba16Float` hold
    /// colors with straight alpha.
    pub atlas_format: wgpu::TextureFormat,
    pub atlas_cols: u32,
    pub atlas_rows: u32,
    /// Total slot count across every real atlas. With a 4096-slot per-atlas
    /// cap on the L40 and atlas_count=4, this can reach 16384. Used to bound
    /// `publish_wanted` so we never publish more keys than the atlases can
    /// physically hold — pending would otherwise grow unbounded at LOD0.
    pub atlas_capacity: usize,

    // Page table (owns its own texture + view)
    pub page_table: PageTable,

    /// Whether slots have room for one more voxel at the end of each axis, holding
    /// the start of the next tiles. Linear filtering then works everywhere in a
    /// tile. Only volumes do this.
    apron: u32,
    track_ranges: bool,
    /// What's known about resident tiles besides their slot, for volumes. Has
    /// the same keys as `slot_map`.
    tile_info: HashMap<TileKey, TileInfo>,

    // TileKey → (atlas_id, slot)
    pub slot_map: HashMap<TileKey, (u32, u32)>,
    // SPATIAL key (t forced to 0) → (atlas_id, slot) the page table currently
    // points at for that spatial. Two uses, both about gating GPU writes:
    //   1. `refresh_page_table` skips `queue.write_texture` calls for
    //      spatials whose entry already points at the right slot.
    //   2. On eviction, lets us detect when the slot a page-table entry
    //      references is about to be recycled, so we can clear the
    //      entry instead of letting the shader read garbage.
    // NOT consulted by the eviction filter — that's the deadlock trap.
    last_written_slot: HashMap<TileKey, (u32, u32)>,
    // TileKey → last frame the tile was accessed
    lru_map: HashMap<TileKey, u64>,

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

    pub max_tiles: usize,
    frame_counter: u64,

    /// Visible tile spatial keys. All entries have `t = 0` — this set is
    /// "which (lod, z, y, x) tiles are visible," independent of timepoint.
    /// Pending-drain and LRU touching compare against the SPATIAL part of
    /// stored slot_map keys.
    pub visible_tile_keys: HashSet<TileKey>,
    /// Latch so we warn at most once per under→over transition when the
    /// visible working set can't fit in the atlas (guaranteed thrash),
    /// instead of spamming every prepare.
    over_capacity_warned: bool,
    pub lod_bias: f32,
    /// Extra (negative) LOD bias applied when the ideal tiles don't fit in the
    /// atlas. Recomputed every prepare; see `fit_visible_to_atlas`.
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
    /// through the SAME request path as current-t (slot_map check +
    /// request_tile dedupe), so the atlas is the single source of
    /// truth — already-resident tiles cost a HashMap lookup, never a
    /// re-decode. 0 disables.
    prefetch_lookahead: u32,
    /// Timepoints to load after the desired one, in this order. For callers whose
    /// next timepoint isn't always `desired_t + 1`.
    prefetch_timepoints: Vec<u32>,
    /// Total number of timepoints in the dataset. Used to clamp the
    /// prefetch range; otherwise the strategy has no way to know it.
    t_count: u32,
}

/// See [`VirtualTextureData::tile_info`].
struct TileInfo {
    /// Lowest and highest value, including the apron.
    range: (f32, f32),
    /// The voxels that go in the aprons of the tiles before this one.
    low_faces: Option<LowFaces>,
}

/// The range of tiles nobody asked for the range of: they're never skipped.
const ANY_VALUE: (f32, f32) = (f32::MIN, f32::MAX);

impl VirtualTextureData {
    /// Like [`Self::new`], for ray marching: keeps track of the range of values in
    /// each tile, and with `apron`, gives tiles a border that makes the atlas
    /// filterable.
    pub fn for_volume(
        device: &Device,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
        atlas_format: wgpu::TextureFormat,
        apron: bool,
    ) -> Self {
        Self::build(device, lod_levels, max_tiles, atlas_count, atlas_format, apron as u32, true)
    }

    /// `max_tiles` is the *total* slot budget across all atlases; it's split
    /// evenly into `atlas_count` per-atlas capacities. `atlas_count` is clamped
    /// to `[1, MAX_ATLAS_COUNT]`. See [`Self::atlas_format`] for the formats.
    pub fn new(
        device: &Device,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
        atlas_format: wgpu::TextureFormat,
    ) -> Self {
        Self::build(device, lod_levels, max_tiles, atlas_count, atlas_format, 0, false)
    }

    /// The voxel format to use when `wanted` is asked for. That's what it returns,
    /// except that not all devices have `R16Unorm`.
    pub fn supported_format(device: &Device, wanted: wgpu::TextureFormat) -> wgpu::TextureFormat {
        if device.features().contains(wanted.required_features()) {
            wanted
        } else {
            wgpu::TextureFormat::R32Float
        }
    }

    /// What values in the data's own units are divided by in the atlas. `R16Unorm` and
    /// `R8Unorm` textures hold integers, but shaders read them as 0 to 1.
    pub fn value_scale(&self) -> f32 {
        match self.atlas_format {
            wgpu::TextureFormat::R16Unorm => u16::MAX as f32,
            wgpu::TextureFormat::R8Unorm => u8::MAX as f32,
            _ => 1.0,
        }
    }

    /// Whether voxels are colors rather than values.
    pub fn holds_colors(&self) -> bool {
        self.atlas_format.components() == 4
    }

    fn atlas_usage(
        device: &Device, format: wgpu::TextureFormat, for_volume: bool,
    ) -> wgpu::TextureUsages {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        // Apple GPUs compress textures that shaders only read. That makes ray
        // marching take about twice as long (measured on an M4 Pro), so say that
        // shaders may write to them.
        let can_store = matches!(
            format,
            wgpu::TextureFormat::R32Float | wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba16Float
        )
            || device.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        if for_volume && cfg!(target_vendor = "apple") && can_store {
            usage | wgpu::TextureUsages::STORAGE_BINDING
        } else {
            usage
        }
    }

    fn build(
        device: &Device,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
        atlas_format: wgpu::TextureFormat,
        apron: u32,
        track_ranges: bool,
    ) -> Self {
        assert!(!lod_levels.is_empty(), "VirtualTextureData requires at least one LOD level");

        let atlas_count = atlas_count.clamp(1, MAX_ATLAS_COUNT);
        let tile_size = lod_levels[0].tile_size; // (z, y, x)

        // From here on, sizes are those of a slot.
        let (tile_d, tile_h, tile_w) = (tile_size.0 + apron, tile_size.1 + apron, tile_size.2 + apron);

        // Per-atlas slot budget. Round up so the sum >= max_tiles.
        let capacity_per_atlas = max_tiles.div_ceil(atlas_count);

        // Clamp the PER-ATLAS grid to the device's 3D texture dimension
        // limits. Multi-atlas multiplies *capacity*, not per-texture size.
        let max_dim = device.limits().max_texture_dimension_3d;
        let max_cols   = (max_dim / tile_w).max(1);
        let max_rows   = (max_dim / tile_h).max(1);
        let max_layers = (max_dim / tile_d).max(1);
        let effective_per_atlas =
            capacity_per_atlas.min((max_cols * max_rows * max_layers) as usize);

        // Distribute slots evenly across the three axes of each atlas.
        let cbrt_cap = (effective_per_atlas as f64).cbrt().ceil() as u32;
        let cols   = cbrt_cap.min(max_cols).max(1);
        let rows   = cbrt_cap.min(max_rows).max(1);
        let layers = (effective_per_atlas as u32).div_ceil(cols * rows)
            .min(max_layers)
            .max(1);

        // cols*rows*layers may exceed effective_per_atlas due to grid rounding.
        let per_atlas_capacity = effective_per_atlas.min((cols * rows * layers) as usize);
        let atlas_capacity = per_atlas_capacity * atlas_count;
        if atlas_capacity < max_tiles {
            log::warn!(
                "VT atlas clamped from {} to {} slots ({} × {}/atlas) by GPU \
                 max_texture_dimension_3d={} (tile={}x{}x{} → max grid {}x{}x{}).",
                max_tiles, atlas_capacity, atlas_count, per_atlas_capacity, max_dim,
                tile_w, tile_h, tile_d,
                max_cols, max_rows, max_layers,
            );
        }

        // Create `atlas_count` real atlas textures + (MAX_ATLAS_COUNT - atlas_count)
        // 1×1×1 dummies. Dummies satisfy the bind-group layout's fixed 4-texture
        // arity; the shader never indexes them (atlas_id < atlas_count always).
        let mut atlas_textures = Vec::with_capacity(MAX_ATLAS_COUNT);
        let mut atlas_views = Vec::with_capacity(MAX_ATLAS_COUNT);
        let mut atlas_allocators = Vec::with_capacity(atlas_count);
        for i in 0..MAX_ATLAS_COUNT {
            let is_real = i < atlas_count;
            let (w, h, d) = if is_real {
                (tile_w * cols, tile_h * rows, tile_d * layers)
            } else {
                (1, 1, 1)
            };
            let tex = device.create_texture(&wgpu::TextureDescriptor {
                label: Some(if is_real { "VT Atlas" } else { "VT Atlas (dummy)" }),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: d },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D3,
                format: atlas_format,
                usage: Self::atlas_usage(device, atlas_format, track_ranges),
                view_formats: &[],
            });
            let view = tex.create_view(&wgpu::TextureViewDescriptor::default());
            atlas_textures.push(tex);
            atlas_views.push(view);
            if is_real {
                atlas_allocators.push(AtlasAllocator::new(per_atlas_capacity));
            }
        }

        let page_table = PageTable::new(device, &lod_levels);

        Self {
            tile_size,
            atlas_allocators,
            atlas_textures,
            atlas_views,
            atlas_count,
            atlas_format,
            atlas_cols: cols,
            atlas_rows: rows,
            atlas_capacity,
            page_table,
            apron,
            track_ranges,
            tile_info: HashMap::new(),
            slot_map: HashMap::new(),
            last_written_slot: HashMap::new(),
            lru_map: HashMap::new(),
            pending_chunks: Arc::new(Mutex::new(HashMap::new())),
            wanted: Arc::new(Mutex::new(HashMap::new())),
            stats: PrepareStats::default(),
            max_tiles,
            frame_counter: 0,
            visible_tile_keys: HashSet::new(),
            over_capacity_warned: false,
            lod_bias: 0.0,
            fit_bias: 0.0,
            max_tiles_per_frame: DEFAULT_TILES_PER_FRAME,
            target_pixels_per_voxel: 1.0,
            cached_ideal_lod: 0,
            levels: lod_levels,
            desired_t: 0,
            prefetch_lookahead: 0,
            prefetch_timepoints: Vec::new(),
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

    /// Load these timepoints too, once the desired one is there: as many of them as fit
    /// in the atlas along with it.
    pub fn set_prefetch_timepoints(&mut self, timepoints: Vec<u32>) {
        self.prefetch_timepoints = timepoints;
    }

    /// How far a timepoint is from being shown: 0 for the desired one, then those to
    /// prefetch, then the others. Tiles are installed in this order and evicted in reverse.
    fn distance(&self, t: u32) -> u64 {
        if t == self.desired_t {
            return 0;
        }
        match self.prefetch_timepoints.iter().position(|&p| p == t) {
            Some(i) => i as u64 + 1,
            None => self.prefetch_timepoints.len() as u64 + (t as i64 - self.desired_t as i64).unsigned_abs(),
        }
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

    /// How many voxels of the next tiles each slot holds, per axis.
    pub fn apron(&self) -> u32 { self.apron }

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
        VTUniforms {
            atlas_cols: self.atlas_cols,
            atlas_rows: self.atlas_rows,
            lod_count: self.levels.len().min(VT_MAX_LODS) as u32,
            page_table_width: self.page_table.width,
            target_lod: self.cached_ideal_lod as u32,
            desired_t: self.desired_t(),
            apron: self.apron,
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
                self.slot_map.contains_key(&key)
            })
            .count();
        (resident, self.visible_tile_keys.len())
    }

    // ── Tile management ──────────────────────────────────────────────────────

    /// Drop all resident tiles. Now that `TileKey` includes `t`, the
    /// preferred way to switch timepoints is `set_desired_timepoint(t)` —
    /// adjacent t's stay resident in the atlas as cache and the page table
    /// flips atomically once the new t is fully loaded (no flicker).
    /// `clear_atlas` is retained for unusual cases where the underlying
    /// data shape itself has changed.
    pub fn clear_atlas(&mut self, queue: &Queue) {
        // Clear every page-table entry that's been written.
        for spatial in self.last_written_slot.keys() {
            self.page_table.clear(queue, spatial.lod_level, spatial.z, spatial.y, spatial.x);
        }
        self.last_written_slot.clear();
        self.slot_map.clear();
        self.tile_info.clear();
        self.lru_map.clear();
        self.wanted.lock().unwrap().clear();
        self.pending_chunks.lock().unwrap().clear();
        for alloc in &mut self.atlas_allocators {
            alloc.reset();
        }
    }

    fn process_pending_chunks(&mut self, queue: &Queue) {
        let started = web_time::Instant::now();
        let pending: Vec<(TileKey, TileData)> = {
            let mut guard = self.pending_chunks.lock().unwrap();
            guard.drain().collect()
        };
        if pending.is_empty() {
            self.stats.process_pending_ns = started.elapsed().as_nanos() as u64;
            return;
        }

        // Cap how many tiles we install per frame. Excess pending tiles
        // get pushed back into `pending` (HashMap, no dedup needed
        // since publish_wanted skips pending entries so workers won't
        // re-fetch them).

        // Build the eviction candidate list ONCE
        // (single O(N log N) sort vs O(N) scan per tile).
        let frame_counter = self.frame_counter;
        let mut candidates: Vec<(u64, u64, TileKey, (u32, u32))> = self.slot_map.iter()
            .map(|(k, &id_slot)| {
                let eff = if self.visible_tile_keys.contains(&k.spatial()) {
                    self.distance(k.t)
                } else {
                    u64::MAX
                };
                let age = frame_counter
                    .saturating_sub(*self.lru_map.get(k).unwrap_or(&0));
                (eff, age, *k, id_slot)
            })
            .collect();
        candidates.sort_by_key(|&(eff, age, _, _)| (eff, age));

        // Sort pending by install priority so current-t visible tiles
        // install before prefetch-t tiles within the per-frame budget.
        // Without this, `pending.drain()` returns tiles in HashMap order
        // (effectively random) — and when pending is dominated by
        // prefetch entries, current-t tiles starve and `loaded N/M`
        // stays well below M even though the missing tiles are sitting
        // in pending.
        let mut pending = pending;
        pending.sort_by_key(|(k, _)| {
            let eff = if self.visible_tile_keys.contains(&k.spatial()) {
                self.distance(k.t)
            } else {
                u64::MAX
            };
            (eff, k.lod_level as u64)
        });

        let mut installed = 0usize;
        let mut dropped = 0usize;
        let mut page_table_writes = 0usize;
        let mut deferred: Vec<(TileKey, TileData)> = Vec::new();
        // Written once it's known which tiles there are, so that new neighbors
        // are in each other's aprons from the start.
        let mut installs: Vec<(TileKey, TileData)> = Vec::new();

        for (key, data) in pending {
            if installed >= self.max_tiles_per_frame {
                // Frame budget spent — defer the rest. Lower-priority
                // tiles fall to the back of next frame's sort.
                deferred.push((key, data));
                continue;
            }
            // New data for a resident tile replaces it in place, so edits
            // (e.g. painting labels) show without a gap. Loaders are never
            // asked for resident tiles, so this isn't duplicate work.
            if self.slot_map.contains_key(&key) {
                self.describe_tile(key, &data);
                installs.push((key, data));
                self.lru_map.insert(key, self.frame_counter);
                installed += 1;
                continue;
            }
            if !self.visible_tile_keys.contains(&key.spatial()) {
                dropped += 1;
                continue;
            }
            let Some((atlas_id, slot)) = self.alloc_or_evict(queue, key.t, &mut candidates) else {
                dropped += 1;
                continue;
            };

            self.slot_map.insert(key, (atlas_id, slot));
            self.describe_tile(key, &data);
            installs.push((key, data));
            self.lru_map.insert(key, self.frame_counter);
            installed += 1;
        }
        let mut atlas_writes = installs.len();
        for (key, data) in &installs {
            self.write_tile_to_atlas(queue, *key, data);
        }
        if self.apron > 0 {
            let new: HashSet<TileKey> = installs.iter().map(|(key, _)| *key).collect();
            for (key, data) in &installs {
                atlas_writes += self.update_aprons_before(queue, *key, data, &new);
            }
        }
        for (key, _) in &installs {
            if key.t == self.desired_t {
                self.write_page_table_entry(queue, *key);
                page_table_writes += 1;
            }
        }
        // Re-queue deferred entries into pending for next frame.
        if !deferred.is_empty() {
            let mut guard = self.pending_chunks.lock().unwrap();
            for (key, data) in deferred {
                guard.insert(key, data);
            }
        }
        self.stats.process_pending_ns = started.elapsed().as_nanos() as u64;
        self.stats.tiles_installed = installed;
        self.stats.tiles_dropped = dropped;
        self.stats.atlas_writes = atlas_writes;
        self.stats.page_table_writes = page_table_writes;
    }

    /// Note what later tiles and the shader need to know about a new tile.
    fn describe_tile(&mut self, key: TileKey, data: &TileData) {
        if !self.track_ranges || !self.is_well_formed(data) {
            return;
        }
        let low_faces = (self.apron > 0).then(|| LowFaces::new(data));
        // With an apron, the range is set once that's filled in.
        let range = if self.apron > 0 { ANY_VALUE } else { value_range(&data.data, data.format) };
        self.tile_info.insert(key, TileInfo { range, low_faces });
    }

    fn write_page_table_entry(&mut self, queue: &Queue, key: TileKey) {
        let Some(&(atlas_id, slot)) = self.slot_map.get(&key) else { return };
        let range = self.tile_info.get(&key).map_or(ANY_VALUE, |info| info.range);
        let TileKey { lod_level, t, z, y, x } = key;
        self.page_table.update(queue, lod_level, z, y, x, atlas_id, t, slot, self.slot_position(slot), range);
        self.last_written_slot.insert(key.spatial(), (atlas_id, slot));
    }

    /// Put the start of a new tile in the aprons of the tiles before it, except
    /// for `new` ones, which have it already. Returns the number of writes.
    fn update_aprons_before(
        &mut self, queue: &Queue, key: TileKey, data: &TileData, new: &HashSet<TileKey>,
    ) -> usize {
        if !self.is_well_formed(data) {
            return 0;
        }
        let mut writes = 0;
        for (dz, dy, dx) in NEIGHBORS {
            let (Some(z), Some(y), Some(x)) =
                (key.z.checked_sub(dz), key.y.checked_sub(dy), key.x.checked_sub(dx)) else { continue };
            let before = TileKey { z, y, x, ..key };
            let Some(&(atlas_id, slot)) = self.slot_map.get(&before) else { continue };
            if new.contains(&before) {
                continue;
            }
            // One voxel thick towards that tile, and all of it in other directions.
            let shape = (
                if dz > 0 { 1 } else { data.z_shape },
                if dy > 0 { 1 } else { data.y_shape },
                if dx > 0 { 1 } else { data.x_shape },
            );
            let Some(info) = self.tile_info.get_mut(&before) else { continue };
            let bytes = LowFaces::block(data, shape);
            let range = value_range(&bytes, data.format);
            info.range = (info.range.0.min(range.0), info.range.1.max(range.1));
            let mut origin = self.slot_origin(slot);
            origin.z += dz * self.tile_size.0;
            origin.y += dy * self.tile_size.1;
            origin.x += dx * self.tile_size.2;
            self.write_block(queue, atlas_id, origin, &bytes, shape);
            writes += 1;
            if self.last_written_slot.get(&before.spatial()) == Some(&(atlas_id, slot)) {
                self.write_page_table_entry(queue, before);
            }
        }
        writes
    }

    /// Where a slot is in its atlas (x, y, z), in slots.
    fn slot_position(&self, slot: u32) -> [u32; 3] {
        [
            slot % self.atlas_cols,
            slot / self.atlas_cols % self.atlas_rows,
            slot / (self.atlas_cols * self.atlas_rows),
        ]
    }

    /// First texel of a slot in its atlas.
    fn slot_origin(&self, slot: u32) -> wgpu::Origin3d {
        let (tile_d, tile_h, tile_w) = self.tile_size;
        let [x, y, z] = self.slot_position(slot);
        wgpu::Origin3d {
            x: x * (tile_w + self.apron),
            y: y * (tile_h + self.apron),
            z: z * (tile_d + self.apron),
        }
    }

    /// Whether a tile has the atlas's format, fits a slot, and has as many bytes
    /// as its shape says.
    fn is_well_formed(&self, data: &TileData) -> bool {
        let (tile_d, tile_h, tile_w) = self.tile_size;
        let voxels = data.z_shape as usize * data.y_shape as usize * data.x_shape as usize;
        data.format == self.atlas_format
            && data.data.len() == voxels * data.bytes_per_voxel() as usize
            && data.x_shape <= tile_w
            && data.y_shape <= tile_h
            && data.z_shape <= tile_d
    }

    /// Copy voxels in the atlas's format, shaped (z, y, x), to an atlas.
    fn write_block(
        &self, queue: &Queue, atlas_id: u32, origin: wgpu::Origin3d, bytes: &[u8], shape: (u32, u32, u32),
    ) {
        let (depth, height, width) = shape;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.atlas_textures[atlas_id as usize],
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: self.atlas_format.block_copy_size(None).map(|voxel| width * voxel),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: depth },
        );
    }

    fn write_tile_to_atlas(&mut self, queue: &Queue, key: TileKey, data: &TileData) {
        let Some(&(atlas_id, slot)) = self.slot_map.get(&key) else { return };
        let (tile_d, tile_h, tile_w) = self.tile_size;
        let origin = self.slot_origin(slot);
        let bpv = data.bytes_per_voxel() as usize;

        // Defensive: reject a tile we can't safely upload, rather than panic.
        // A bad shape can come from a caller that supplies the shape separately
        // from the data (the WASM binding) — e.g. transposed axes. Two ways it
        // bites, both of which would otherwise panic on an out-of-range slice
        // (and in WASM a panic aborts the module and poisons the viewer for
        // every later call):
        //   1. byte count != z*y*x  → the source row read below overruns;
        //   2. any extent > the slot → the padded *destination* row write
        //      overruns, even when the byte count happens to match (e.g. axes
        //      transposed to the same total). Boundary tiles are always <= the
        //      slot, so a larger extent is by definition malformed.
        // Native/Python derive the shape from the array and never hit either.
        if !self.is_well_formed(data) {
            log::warn!(
                "write_tile_to_atlas: skipping malformed tile — {} bytes, shape \
                 z={} y={} x={}, {:?} (slot \
                 {tile_d}x{tile_h}x{tile_w}, {:?})",
                data.data.len(), data.z_shape, data.y_shape, data.x_shape,
                data.format, self.atlas_format,
            );
            return;
        }

        if self.apron > 0 {
            let next = |(dz, dy, dx): (u32, u32, u32)| {
                let key = TileKey { z: key.z + dz, y: key.y + dy, x: key.x + dx, ..key };
                self.tile_info.get(&key).and_then(|info| info.low_faces.as_ref())
            };
            let bytes = padded_tile(data, self.tile_size, next);
            if let Some(info) = self.tile_info.get_mut(&key) {
                info.range = value_range(&bytes, data.format);
            }
            self.write_block(queue, atlas_id, origin, &bytes, (tile_d + 1, tile_h + 1, tile_w + 1));
            return;
        }

        // Boundary tiles (z/y/x edge of the volume at this LOD) have
        // smaller extent than the slot. Without zero-padding, the
        // remainder of the slot would still hold whatever a previous
        // tile left there, and the shader's per-LOD data_scale would
        // sample into that stale data.
        let is_full =
            data.x_shape == tile_w && data.y_shape == tile_h && data.z_shape == tile_d;
        if is_full {
            self.write_block(queue, atlas_id, origin, &data.data, (data.z_shape, data.y_shape, data.x_shape));
        } else {
            let stride_row_dst = tile_w as usize * bpv;
            let stride_slice_dst = stride_row_dst * tile_h as usize;
            let stride_row_src = data.x_shape as usize * bpv;
            let mut padded = vec![0u8; stride_slice_dst * tile_d as usize];
            for z in 0..data.z_shape as usize {
                for y in 0..data.y_shape as usize {
                    let dst = z * stride_slice_dst + y * stride_row_dst;
                    let src = z * (data.y_shape as usize) * stride_row_src
                            + y * stride_row_src;
                    padded[dst..dst + stride_row_src]
                        .copy_from_slice(&data.data[src..src + stride_row_src]);
                }
            }
            self.write_block(queue, atlas_id, origin, &padded, self.tile_size);
        }
    }

    /// For every visible spatial, point the page table at the slot
    /// holding the `desired_t` tile if resident. Tiles at other
    /// timepoints sit in slot_map silently — the shader's `desired_t`
    /// compare rejects any page-table entries left at other t's, so no
    /// explicit clear is needed when desired_t changes.
    ///
    /// Two cheap gates keep the GL traffic bounded:
    ///   - skip spatials with no resident `desired_t` tile (slot_map miss),
    ///   - skip spatials where `last_written_slot` already shows this slot.
    ///
    /// In steady state (page table fully wired for desired_t), this runs
    /// zero `queue.write_texture` calls.
    ///
    /// Rebuild `wanted` atomically from current state: every visible
    /// spatial at `desired_t` (priority 0), plus the next N prefetch
    /// timepoints (priority = offset), skipping anything already in
    /// `slot_map`. Loaders read this map and decide what to fetch and
    /// in what order.
    fn publish_wanted(&mut self) {
        let t0 = web_time::Instant::now();
        let lookahead = self.prefetch_lookahead as i32;

        // If the visible working set alone exceeds the atlas, not every
        // visible tile can be resident at once — they evict each other and
        // get re-requested every frame (the "loaded plateaus below visible,
        // pending churns" thrash). Warn once per under→over transition so
        // the caller knows to raise max_tiles / atlas_count / VRAM budget.
        let visible = self.visible_tile_keys.len();
        if visible > self.atlas_capacity {
            if !self.over_capacity_warned {
                log::warn!(
                    "VT thrash: {visible} tiles visible but atlas holds only {} \
                     (max_tiles={}). Visible tiles can't all stay resident — raise \
                     max_tiles / atlas_count (or the VRAM budget) above {visible}.",
                    self.atlas_capacity, self.max_tiles,
                );
                self.over_capacity_warned = true;
            }
        } else {
            self.over_capacity_warned = false;
        }
        // Snapshot pending keys so a worker doesn't re-fetch a tile
        // that's already decoded and waiting in line to install.
        let pending_keys: HashSet<TileKey> = {
            let guard = self.pending_chunks.lock().unwrap();
            guard.keys().copied().collect()
        };

        // Collect candidates with priority = offset (0 = current t).
        // We may build more than `atlas_capacity`; we sort + truncate
        // below so the published set fits.
        let mut candidates: Vec<(TileKey, i32)> = Vec::with_capacity(
            self.visible_tile_keys.len() * (1 + lookahead.max(0) as usize),
        );
        for spatial in &self.visible_tile_keys {
            for offset in 0..=lookahead {
                let t_i = self.desired_t as i32 + offset;
                if t_i < 0 || (self.t_count > 1 && t_i >= self.t_count as i32) {
                    continue;
                }
                let key = TileKey {
                    lod_level: spatial.lod_level,
                    t: t_i as u32,
                    z: spatial.z, y: spatial.y, x: spatial.x,
                };
                if self.slot_map.contains_key(&key) { continue; }
                if pending_keys.contains(&key) { continue; }
                candidates.push((key, offset));
            }
        }

        // More than fit would only evict each other.
        let fitting = (self.atlas_capacity / visible.max(1)).saturating_sub(1);
        for (i, &t) in self.prefetch_timepoints.iter().take(fitting).enumerate() {
            candidates.extend(
                self.visible_tile_keys.iter()
                    .map(|spatial| TileKey { t, ..*spatial })
                    .filter(|key| t != self.desired_t && !self.slot_map.contains_key(key) && !pending_keys.contains(key))
                    .map(|key| (key, i as i32 + 1)),
            );
        }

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
        if candidates.len() > effective_cap {
            // Sort by (priority, lod_level desc) so we keep current-t
            // tiles first, then nearest-t prefetch; among same-priority
            // ties, prefer coarser LOD (which blocks in faster).
            candidates.sort_by_key(|&(k, p)| (p, -(k.lod_level as i32)));
            candidates.truncate(effective_cap);
        }

        let mut next: HashMap<TileKey, i32> = HashMap::with_capacity(candidates.len());
        for (key, prio) in candidates {
            next.insert(key, prio);
        }
        *self.wanted.lock().unwrap() = next;
        self.stats.publish_wanted_ns = t0.elapsed().as_nanos() as u64;
    }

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
            let Some(&(atlas_id, slot)) = self.slot_map.get(&key) else { continue; };
            if self.last_written_slot.get(spatial) == Some(&(atlas_id, slot)) { continue; }
            self.write_page_table_entry(queue, key);
            writes += 1;
        }
        self.stats.refresh_page_table_ns = t0.elapsed().as_nanos() as u64;
        // Add to atlas-vs-page-table breakdown so it's clear how many
        // page-table writes came from this path vs process_pending.
        self.stats.page_table_writes += writes;
    }

    /// Return an atlas slot suitable for storing a tile at `tile_t`. If the
    /// allocator has a free slot, use it. Otherwise pick the worst-priority
    /// resident slot and evict it — but only if it really is lower-priority
    /// than the incoming tile.
    ///
    /// Effective distance per slot:
    ///   non-visible spatial → u64::MAX (always evictable)
    ///   visible spatial     → `distance(slot.t)`
    /// Within a tier, oldest LRU loses. The incoming tile claims the slot
    /// iff `eff > distance(tile_t)`, so a current-t arrival (dist 0)
    /// can claim any non-current slot; a prefetch at distance D can only
    /// claim slots at distance > D.
    /// Return a slot for a tile at `tile_t`. Free-list first; if
    /// exhausted, evict the worst-priority entry from `candidates`
    /// (a sorted-ascending list built once per `process_pending`
    /// batch — see there for the priority rule).
    fn alloc_or_evict(
        &mut self,
        queue: &Queue,
        tile_t: u32,
        candidates: &mut Vec<(u64, u64, TileKey, (u32, u32))>,
    ) -> Option<(u32, u32)> {
        // Free-list first: walk atlases in order and return the first slot.
        for (id, alloc) in self.atlas_allocators.iter_mut().enumerate() {
            if let Some(slot) = alloc.alloc() {
                return Some((id as u32, slot));
            }
        }
        let incoming_dist = self.distance(tile_t);
        // Pop from the prebuilt sorted list (tail is most-evictable).
        // Skip entries whose slot already changed hands earlier in
        // this same batch (e.g. another iteration already evicted
        // them).
        while let Some((eff, age, vkey, (vatlas, vslot))) = candidates.pop() {
            if eff <= incoming_dist {
                // Push back: a later iteration with smaller
                // incoming_dist may still be able to claim this.
                candidates.push((eff, age, vkey, (vatlas, vslot)));
                return None;
            }
            if self.slot_map.get(&vkey) != Some(&(vatlas, vslot)) {
                continue;
            }
            self.slot_map.remove(&vkey);
            self.tile_info.remove(&vkey);
            self.lru_map.remove(&vkey);
            self.atlas_allocators[vatlas as usize].free(vslot);
            let spatial = vkey.spatial();
            if self.last_written_slot.get(&spatial) == Some(&(vatlas, vslot)) {
                let TileKey { lod_level, z, y, x, .. } = vkey;
                self.page_table.clear(queue, lod_level, z, y, x);
                self.last_written_slot.remove(&spatial);
            }
            // The freed slot is in the same atlas we just freed from —
            // grab it directly rather than re-walking the allocator list.
            return self.atlas_allocators[vatlas as usize]
                .alloc()
                .map(|s| (vatlas, s));
        }
        None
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

    /// Run `update` (which fills `visible_tile_keys`), coarsening the LOD until
    /// the visible tiles fit in the atlas. Otherwise they'd evict each other
    /// and be re-requested every frame.
    fn fit_visible_to_atlas(&mut self, update: impl Fn(&mut Self)) {
        // 16 halvings of resolution; beyond that the pyramid is simply too shallow.
        const MAX_STEPS: i32 = 16;
        self.fit_bias = 0.0;
        update(self);
        if self.levels.len() == 1 {
            return;
        }
        for step in 1..=MAX_STEPS {
            if self.visible_tile_keys.len() <= self.atlas_capacity {
                break;
            }
            self.fit_bias = -step as f32;
            update(self);
        }
    }

    fn select_lod_for_tile(
        &self,
        tile_center: Vec3,
        tile_world_size: f32,
        camera_info: &crate::visual::CameraInfo,
    ) -> usize {
        // Tile geometry and camera are in the visual's local space; sizes on
        // screen depend on world units.
        let tile_world_size =
            camera_info.model.transform_vector3(Vec3::X * tile_world_size).length();
        let screen_pixels = match camera_info.projection_mode {
            crate::ProjectionMode::Perspective => {
                let distance = camera_info
                    .model
                    .transform_vector3(tile_center - camera_info.position)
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

        let lod0 = &self.levels[0];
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

        let lod0 = &self.levels[0];
        let typical_tile_size = lod0.tile_size.2 as f32 * lod0.voxel_size.2;

        let plane_normal = Vec3::from_array(slice_plane.normal);
        let plane_point = Vec3::from_array(slice_plane.position);
        // Signed distance: positive = camera on the normal-facing side.
        let signed_dist = (camera_info.position - plane_point).dot(plane_normal);

        // Project the camera position onto the slice plane.
        let center_point = camera_info.position - plane_normal * signed_dist;
        let ideal_lod = self.select_lod_for_tile(center_point, typical_tile_size, camera_info);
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
        // inflate the visible count far above max_tiles.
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

            // How fine does the camera need this tile? Use the tile's own centre
            // and full X-extent, even if the volume ends partway through it.
            let tile_center = (aabb.min + aabb.max) * 0.5;
            let tile_size   = self.levels[lod].tile_size.2 as f32 * self.levels[lod].voxel_size.2;
            let ideal_for_tile = self.select_lod_for_tile(tile_center, tile_size, camera_info);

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
        queue: &Queue,
        frame_number: u64,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.stats = PrepareStats { frame: frame_number, ..Default::default() };
        self.frame_counter = frame_number;
        self.fit_visible_to_atlas(|vt| vt.update_visible_tiles_volume(camera_info));
        // Touch LRU for displayed slots (at desired_t — anything else
        // is shader-filtered out by the page-table t-compare).
        let target = self.desired_t;
        for spatial in &self.visible_tile_keys {
            let key = TileKey { lod_level: spatial.lod_level, t: target,
                                z: spatial.z, y: spatial.y, x: spatial.x };
            if self.slot_map.contains_key(&key) {
                self.lru_map.insert(key, frame_number);
            }
        }
        self.process_pending_chunks(queue);
        self.refresh_page_table(queue);
        // Publish what we want; the loader (whoever wired one up) picks
        // it up on its next poll.
        self.publish_wanted();
        self.stats.slot_map_len = self.slot_map.len();
        self.stats.pending_len = self.pending_chunks.lock().unwrap().len();
    }

    // ── Main prepare ─────────────────────────────────────────────────────────

    pub(crate) fn prepare(
        &mut self,
        queue: &Queue,
        slice_plane: &SlicePlane,
        frame_number: u64,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.stats = PrepareStats { frame: frame_number, ..Default::default() };
        self.frame_counter = frame_number;
        self.fit_visible_to_atlas(|vt| vt.update_visible_tiles(slice_plane, camera_info));

        // Touch LRU for displayed slots (at desired_t — anything else
        // is shader-filtered).
        let target = self.desired_t;
        for spatial in &self.visible_tile_keys {
            let key = TileKey { lod_level: spatial.lod_level, t: target,
                                z: spatial.z, y: spatial.y, x: spatial.x };
            if self.slot_map.contains_key(&key) {
                self.lru_map.insert(key, frame_number);
            }
        }

        self.process_pending_chunks(queue);
        self.refresh_page_table(queue);
        self.publish_wanted();
        self.stats.slot_map_len = self.slot_map.len();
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
