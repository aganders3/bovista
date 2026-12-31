//! Virtual-texture rendering data: atlas, page table, LOD selection, tile streaming.

use crate::visuals::gpu_structs::{TileData, TileKey, VTLodInfo, AABB, VTUniforms, VT_MAX_LODS};
use crate::visuals::image::SlicePlane;
use crate::visuals::atlas::AtlasAllocator;
use crate::visuals::page_table::{PageTable, MAX_TIMEPOINT};
use crate::packing::VoxelKind;
use crate::visuals::tile_border::{padded_tile, LowFaces, ValueRange, NEIGHBORS};
use glam::{BVec3, DVec3, DVec4, Vec2, Vec3};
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

/// Type alias for pending chunks queue (can be shared across threads)
pub type PendingChunks = Arc<Mutex<HashMap<TileKey, TileData>>>;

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
pub fn push_tile(pending: &PendingChunks, wanted: &Wanted, key: TileKey, data: TileData) {
    // Locked in the same order as in `publish_wanted`, which would otherwise put the
    // key back.
    let mut pending = pending.lock().unwrap();
    pending.insert(key, data);
    wanted.lock().unwrap().remove(&key);
}

/// Have tiles wait for another frame, unless a newer version came in the meantime.
fn put_back(pending: &PendingChunks, tiles: Vec<(TileKey, TileData)>) {
    let mut pending = pending.lock().unwrap();
    for (key, data) in tiles {
        pending.entry(key).or_insert(data);
    }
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
    /// Tile size at this LOD level (Z, Y, X) in voxels. Levels may differ, though each tile
    /// takes up as much of the atlas as one of the largest.
    pub tile_size: (u32, u32, u32),
    /// Physical size of each voxel at this LOD level (Z, Y, X) in world units
    pub voxel_size: (f32, f32, f32),
    /// Translation offset (Z, Y, X) in world units - for mapping data space to world space
    pub translation: (f32, f32, f32),
}

impl LodLevelConfig {
    /// Whether it can be shown with tiles of up to `largest` voxels along a side, of which
    /// there can be `most`.
    fn check(&self, largest: u32, most: u64) -> Result<(), String> {
        let Self { volume_size: v, tile_size: t, voxel_size: s, .. } = self;
        if [v.0, v.1, v.2, t.0, t.1, t.2].contains(&0) {
            return Err(format!("has {v:?} voxels in chunks of {t:?}, but none of those can be 0"));
        }
        if t.0.max(t.1).max(t.2) > largest {
            return Err(format!("has chunks of {t:?} voxels, but this device can't show more than {largest} along a side"));
        }
        if [s.0, s.1, s.2].iter().any(|size| !size.is_finite() || *size <= 0.0) {
            return Err(format!("has voxels of size {s:?}, but those must be more than 0"));
        }
        let (gz, gy, gx) = self.grid_size();
        let count = u128::from(gz) * u128::from(gy) * u128::from(gx);
        if count > most.into() {
            return Err(format!("has {count} chunks, but this device can't show more than {most}. Larger ones would do"));
        }
        Ok(())
    }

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
/// entry encodes which atlas a tile lives in.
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

    /// What fits in a slot, besides the apron: the largest tile of any level (z, y, x).
    slot_size: (u32, u32, u32),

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
    /// u8). `Rgba8Unorm` and `Rgba16Float` hold colors with straight alpha, and `R8Uint`,
    /// `R16Uint` and `R32Uint` the IDs of labels.
    pub atlas_format: wgpu::TextureFormat,
    pub atlas_cols: u32,
    pub atlas_rows: u32,
    /// Total slot count across every real atlas. With a 4096-slot per-atlas
    /// cap on the L40 and atlas_count=4, this can reach 16384. Used to bound
    /// `publish_wanted` so we never publish more keys than the atlases can
    /// physically hold.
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

    pub max_tiles: usize,
    frame_counter: u64,

    /// Visible tile spatial keys. All entries have `t = 0` — this set is
    /// "which (lod, z, y, x) tiles are visible," independent of timepoint.
    /// Pending-drain and LRU touching compare against the SPATIAL part of
    /// stored slot_map keys.
    pub visible_tile_keys: HashSet<TileKey>,
    /// Tiles behind any of these planes, in local space, aren't visible.
    pub(crate) clip_bounds: Vec<DVec4>,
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
    pub cached_ideal_lod: usize,
    /// Timepoint the caller wants to display. Missing tiles at this t
    /// fall back to coarser LODs via the shader's existing LOD-walk;
    /// the shader's `desired_t` uniform compare also rejects any stale
    /// entries left in the page table from a previous t. As fine tiles
    /// arrive via `process_pending_chunks` the page table refines.
    desired_t: u32,
    /// Prefetch the next N timepoints after `desired_t` every prepare. Runs
    /// through the SAME request path as current-t (slot_map check +
    /// request_tile dedupe), so the atlas is the single source of
    /// truth — already-resident tiles cost a HashMap lookup, never a
    /// re-decode. 0 disables.
    prefetch_lookahead: u32,
    /// Total number of timepoints in the dataset. Used to clamp the
    /// prefetch range; otherwise the strategy has no way to know it.
    t_count: u32,
}

/// See [`VirtualTextureData::tile_info`].
struct TileInfo {
    /// Of its voxels, including the apron.
    range: ValueRange,
    /// The voxels that go in the aprons of the tiles before this one.
    low_faces: Option<LowFaces>,
}

/// Browsers only free textures when they collect garbage, which doesn't take the size of the
/// atlas into account: without this, a few of them fill the GPU's memory. Elsewhere, wgpu
/// frees them.
#[cfg(target_arch = "wasm32")]
impl Drop for VirtualTextureData {
    fn drop(&mut self) {
        for texture in &self.atlas_textures {
            texture.destroy();
        }
    }
}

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
    ) -> Result<Self, String> {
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
    ) -> Result<Self, String> {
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

    /// What the voxels are.
    pub(crate) fn kind(&self) -> VoxelKind {
        VoxelKind::of(self.atlas_format)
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
            wgpu::TextureFormat::R32Float
                | wgpu::TextureFormat::R32Uint
                | wgpu::TextureFormat::Rgba8Unorm
                | wgpu::TextureFormat::Rgba16Float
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
    ) -> Result<Self, String> {
        if max_tiles == 0 {
            return Err("there must be room for at least one tile".into());
        }
        if lod_levels.is_empty() {
            return Err("there must be at least one level".into());
        }
        let max_dim = device.limits().max_texture_dimension_3d;
        for (i, level) in lod_levels.iter().enumerate() {
            level.check(max_dim - apron, PageTable::max_tiles(device)).map_err(|error| format!("level {i} {error}"))?;
        }

        let atlas_count = atlas_count.clamp(1, MAX_ATLAS_COUNT);
        let slot_size = lod_levels.iter().map(|level| level.tile_size).fold((0, 0, 0), |a, b| {
            (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2))
        });

        // From here on, sizes are those of a slot.
        let (tile_d, tile_h, tile_w) = (slot_size.0 + apron, slot_size.1 + apron, slot_size.2 + apron);

        // Per-atlas slot budget. Round up so the sum >= max_tiles.
        let capacity_per_atlas = max_tiles.div_ceil(atlas_count);

        // Clamp the PER-ATLAS grid to the device's 3D texture dimension
        // limits. Multi-atlas multiplies *capacity*, not per-texture size.
        let max_cols   = (max_dim / tile_w).max(1);
        let max_rows   = (max_dim / tile_h).max(1);
        let max_layers = (max_dim / tile_d).max(1);
        // In 64 bits, which even tiles of one voxel can't exceed.
        let most = u64::from(max_cols) * u64::from(max_rows) * u64::from(max_layers);
        let effective_per_atlas = (capacity_per_atlas as u64).min(most) as usize;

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

        Ok(Self {
            slot_size,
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
            rejected: HashSet::new(),
            pending_chunks: Arc::new(Mutex::new(HashMap::new())),
            wanted: Arc::new(Mutex::new(HashMap::new())),
            stats: PrepareStats::default(),
            max_tiles,
            frame_counter: 0,
            visible_tile_keys: HashSet::new(),
            clip_bounds: Vec::new(),
            over_capacity_warned: false,
            lod_bias: 0.0,
            fit_bias: 0.0,
            max_tiles_per_frame: DEFAULT_TILES_PER_FRAME,
            cached_ideal_lod: 0,
            levels: lod_levels,
            desired_t: 0,
            prefetch_lookahead: 0,
            t_count: 1,
        })
    }

    /// Configure background prefetching of neighboring timepoints.
    /// `t_count` is the total number of timepoints in the dataset
    /// (used to clamp range). Pass `lookahead = 0` to disable.
    pub fn set_prefetch(&mut self, lookahead: u32, t_count: u32) {
        self.prefetch_lookahead = lookahead;
        self.t_count = t_count.clamp(1, MAX_TIMEPOINT + 1);
    }

    /// Caller-facing knob: request that the displayed timepoint be `t`.
    /// `refresh_page_table` on the next `prepare()` call points the
    /// page table at any resident tiles at `t`. Spatials with no
    /// resident `t` tile fall back through the shader's LOD chain;
    /// they snap in as fine tiles arrive in `process_pending_chunks`.
    pub fn set_desired_timepoint(&mut self, t: u32) {
        self.desired_t = t.min(MAX_TIMEPOINT);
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
            lod_count: self.levels.len().min(VT_MAX_LODS) as u32,
            page_table_width: self.page_table.width,
            target_lod: self.cached_ideal_lod as u32,
            desired_t: self.desired_t(),
            apron: self.apron,
            slot_dims: [self.slot_size.2, self.slot_size.1, self.slot_size.0].map(|size| size + self.apron),
            lods: self.lod_infos(),
            ..VTUniforms::default()
        }
    }

    /// (resident, visible) — how many of the visible spatial tiles at
    /// `desired_t` are actually in the atlas right now. Useful for
    /// progress reporting; returns (0, 0) before the first prepare.
    pub fn current_t_load_status(&self) -> (usize, usize) {
        let resident = self.visible_tile_keys.iter()
            .filter(|spatial| self.slot_map.contains_key(&spatial.at(self.desired_t)))
            .count();
        (resident, self.visible_tile_keys.len())
    }

    // ── Tile management ──────────────────────────────────────────────────────

    /// Ask for nothing until the next prepare.
    pub fn stop_loading(&mut self) {
        self.wanted.lock().unwrap().clear();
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
                let eff = self.distance(k);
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
        // in pending. Coarse tiles come first, as they cover more.
        let mut pending = pending;
        pending.sort_by_key(|(k, _)| (self.distance(k), Reverse(k.lod_level)));

        let mut installed = 0usize;
        let mut dropped = 0usize;
        let mut page_table_writes = 0usize;
        let mut deferred: Vec<(TileKey, TileData)> = Vec::new();
        // Written once it's known which tiles there are, so that new neighbors
        // are in each other's aprons from the start.
        let mut installs: Vec<(TileKey, TileData)> = Vec::new();

        for (key, data) in pending {
            // A bad shape can come from a caller that supplies it separately from the
            // data (the WASM binding), e.g. with transposed axes. Writing that would
            // panic, which in WASM breaks the viewer for good.
            if !self.is_well_formed(&key, &data) {
                log::warn!(
                    "skipping malformed tile {key:?}: {} bytes, shape {}x{}x{}, {:?}, for slots of {:?}, {:?}",
                    data.data.len(), data.z_shape, data.y_shape, data.x_shape,
                    data.format, self.slot_size, self.atlas_format,
                );
                self.rejected.insert(key);
                dropped += 1;
                continue;
            }
            if installed >= self.max_tiles_per_frame {
                // Frame budget spent — defer the rest. Lower-priority
                // tiles fall to the back of next frame's sort.
                deferred.push((key, data));
                continue;
            }
            self.rejected.remove(&key);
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
        put_back(&self.pending_chunks, deferred);
        self.stats.process_pending_ns = started.elapsed().as_nanos() as u64;
        self.stats.tiles_installed = installed;
        self.stats.tiles_dropped = dropped;
        self.stats.atlas_writes = atlas_writes;
        self.stats.page_table_writes = page_table_writes;
    }

    /// Note what later tiles and the shader need to know about a new tile.
    fn describe_tile(&mut self, key: TileKey, data: &TileData) {
        if !self.track_ranges {
            return;
        }
        let low_faces = (self.apron > 0).then(|| LowFaces::new(data));
        // With an apron, the range is set once that's filled in.
        let range = if self.apron > 0 { ValueRange::any(self.kind()) } else { ValueRange::of(&data.data, data.format) };
        self.tile_info.insert(key, TileInfo { range, low_faces });
    }

    fn write_page_table_entry(&mut self, queue: &Queue, key: TileKey) {
        let Some(&(atlas_id, slot)) = self.slot_map.get(&key) else { return };
        let range = self.tile_info.get(&key).map_or(ValueRange::any(self.kind()), |info| info.range);
        let TileKey { lod_level, t, z, y, x } = key;
        self.page_table.update(queue, lod_level, z, y, x, atlas_id, t, self.slot_position(slot), range);
        self.last_written_slot.insert(key.spatial(), (atlas_id, slot));
    }

    /// Put the start of a new tile in the aprons of the tiles before it, except
    /// for `new` ones, which have it already. Returns the number of writes.
    fn update_aprons_before(
        &mut self, queue: &Queue, key: TileKey, data: &TileData, new: &HashSet<TileKey>,
    ) -> usize {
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
            let range = ValueRange::of(&bytes, data.format);
            info.range = info.range.joined(range);
            let mut origin = self.slot_origin(slot);
            let tile_size = self.levels[key.lod_level].tile_size;
            origin.z += dz * tile_size.0;
            origin.y += dy * tile_size.1;
            origin.x += dx * tile_size.2;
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
        let (tile_d, tile_h, tile_w) = self.slot_size;
        let [x, y, z] = self.slot_position(slot);
        wgpu::Origin3d {
            x: x * (tile_w + self.apron),
            y: y * (tile_h + self.apron),
            z: z * (tile_d + self.apron),
        }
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

    /// Whether a tile has the atlas's format, isn't larger than those of its level, and
    /// has as many bytes as its shape says.
    fn is_well_formed(&self, key: &TileKey, data: &TileData) -> bool {
        let Some(&LodLevelConfig { tile_size: (tile_d, tile_h, tile_w), .. }) = self.levels.get(key.lod_level) else {
            return false;
        };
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

    /// `data` has to be well-formed.
    fn write_tile_to_atlas(&mut self, queue: &Queue, key: TileKey, data: &TileData) {
        let Some(&(atlas_id, slot)) = self.slot_map.get(&key) else { return };
        let (tile_d, tile_h, tile_w) = self.slot_size;
        let origin = self.slot_origin(slot);
        let bpv = data.bytes_per_voxel() as usize;

        if self.apron > 0 {
            let next = |(dz, dy, dx): (u32, u32, u32)| {
                let key = TileKey { z: key.z + dz, y: key.y + dy, x: key.x + dx, ..key };
                self.tile_info.get(&key).and_then(|info| info.low_faces.as_ref())
            };
            let bytes = padded_tile(data, self.slot_size, next);
            if let Some(info) = self.tile_info.get_mut(&key) {
                info.range = ValueRange::of(&bytes, data.format);
            }
            self.write_block(queue, atlas_id, origin, &bytes, (tile_d + 1, tile_h + 1, tile_w + 1));
            return;
        }

        // Boundary tiles (z/y/x edge of the volume at this LOD), and those of levels
        // with smaller chunks, have smaller extent than the slot. Without zero-padding, the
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
            self.write_block(queue, atlas_id, origin, &padded, self.slot_size);
        }
    }

    /// Rebuild `wanted` atomically from current state: every visible
    /// spatial at `desired_t` (priority 0), plus the next N prefetch
    /// timepoints (priority = offset), skipping anything already in
    /// `slot_map`, and anything there'd be no slot for. Loaders read this map
    /// and decide what to fetch and in what order.
    fn publish_wanted(&mut self) {
        let t0 = web_time::Instant::now();
        // Up to the last timepoint, and no more than there's room for if each needs a tile.
        // The one that's shown counts regardless.
        let lookahead = self.prefetch_lookahead
            .min((self.t_count - 1).saturating_sub(self.desired_t))
            .min(self.atlas_capacity as u32);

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
        // `alloc_or_evict`. So tiles that are as close as it, or closer, use up
        // what it could have. If it were asked for regardless, it would be
        // fetched and dropped again every frame.
        let mut taken = vec![0usize; lookahead as usize + 1];
        let not_resident = pending_keys.iter().filter(|k| !self.slot_map.contains_key(k));
        for key in self.slot_map.keys().chain(not_resident) {
            if let Some(count) = usize::try_from(self.distance(key)).ok().and_then(|d| taken.get_mut(d)) {
                *count += 1;
            }
        }

        let mut next: HashMap<TileKey, i32> = HashMap::new();
        let mut taken_until = 0;
        for offset in 0..=lookahead {
            taken_until += taken[offset as usize];
            let room = self.atlas_capacity.saturating_sub(taken_until).min(effective_cap)
                .saturating_sub(next.len());
            if room == 0 {
                break; // there's even less for later ones
            }
            let t = self.desired_t + offset;
            let mut missing: Vec<TileKey> = self.visible_tile_keys.iter()
                .map(|spatial| spatial.at(t))
                .filter(|key| {
                    !self.slot_map.contains_key(key)
                        && !pending_keys.contains(key)
                        && !self.rejected.contains(key)
                })
                .collect();
            if missing.len() > room {
                missing.sort_by_key(|key| Reverse(key.lod_level)); // coarse ones cover more
                missing.truncate(room);
            }
            next.extend(missing.into_iter().map(|key| (key, offset as i32)));
        }

        // Both locked, in this order, so that what's pushed meanwhile isn't asked for
        // again; see `push_tile`.
        let pending = self.pending_chunks.lock().unwrap();
        next.retain(|key, _| !pending.contains_key(key));
        *self.wanted.lock().unwrap() = next;
        drop(pending);
        self.stats.publish_wanted_ns = t0.elapsed().as_nanos() as u64;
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
    /// O(visible) per call; cheap enough to run every prepare.
    fn refresh_page_table(&mut self, queue: &Queue) {
        let t0 = web_time::Instant::now();
        let outdated: Vec<TileKey> = self.visible_tile_keys.iter()
            .map(|spatial| spatial.at(self.desired_t))
            .filter(|key| {
                let slot = self.slot_map.get(key);
                slot.is_some() && slot != self.last_written_slot.get(&key.spatial())
            })
            .collect();
        for &key in &outdated {
            self.write_page_table_entry(queue, key);
        }
        self.stats.refresh_page_table_ns = t0.elapsed().as_nanos() as u64;
        // Add to atlas-vs-page-table breakdown so it's clear how many
        // page-table writes came from this path vs process_pending.
        self.stats.page_table_writes += outdated.len();
    }

    /// Return a slot for a tile at `tile_t`. Free-list first; if
    /// exhausted, evict the worst-priority entry from `candidates`
    /// (a sorted-ascending list built once per `process_pending`
    /// batch).
    ///
    /// Effective distance per slot, see [`Self::distance`]:
    ///   non-visible spatial → u64::MAX (always evictable)
    ///   visible spatial     → |slot.t - desired_t|
    /// Within a tier, oldest LRU loses. The incoming tile claims the slot
    /// iff `eff > |tile_t - desired_t|`, so a current-t arrival (dist 0)
    /// can claim any non-current slot; a prefetch at distance D can only
    /// claim slots at distance > D.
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
        let current = self.desired_t;
        let incoming_dist = (tile_t as i64 - current as i64).unsigned_abs();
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
        for step in 1..=MAX_STEPS {
            let is_coarsest = self.cached_ideal_lod + 1 == self.levels.len();
            if is_coarsest || self.visible_tile_keys.len() <= self.atlas_capacity {
                break;
            }
            self.fit_bias = -step as f32;
            update(self);
        }
    }

    /// The LOD that's fine enough at `position`: see [`finest_useful`]. `across` is the direction
    /// in which it doesn't matter how large voxels are, in world space.
    fn select_lod_at(&self, position: Vec3, across: Vec3, camera_info: &crate::visual::CameraInfo) -> usize {
        // Tile geometry and camera are in the visual's local space; sizes on
        // screen depend on world units.
        let axes = [Vec3::X, Vec3::Y, Vec3::Z].map(|axis| camera_info.model.transform_vector3(axis));
        let pixels_per_unit = match camera_info.projection_mode {
            crate::ProjectionMode::Perspective => {
                let distance = camera_info
                    .model
                    .transform_vector3(position - camera_info.position)
                    .length();
                // Not infinitely large, however close it is, so that the biases count.
                let lod0 = &self.levels[0];
                let tile_width = axes[0].length() * lod0.tile_size.2 as f32 * lod0.voxel_size.2;
                let distance = distance.max(tile_width * 0.1);
                camera_info.viewport_height as f32 / (2.0 * (camera_info.fov_y / 2.0).tan()) / distance
            }
            crate::ProjectionMode::Orthographic => camera_info.viewport_height as f32 / camera_info.ortho_height,
        };
        let bias = 2.0_f32.powf(self.lod_bias + self.fit_bias);
        finest_useful(&self.levels, axes, across, pixels_per_unit * bias)
    }

    /// Where a tile is, or for the last one along an axis, what it stands for.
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
        // Coarser levels are often rounded down, so their last tiles stand for everything
        // that's left. See also `child_tiles`.
        let lod0 = &self.levels[0];
        let end = Vec3::new(
            lod0.volume_size.2 as f32 * lod0.voxel_size.2 + lod0.translation.2,
            lod0.volume_size.1 as f32 * lod0.voxel_size.1 + lod0.translation.1,
            lod0.volume_size.0 as f32 * lod0.voxel_size.0 + lod0.translation.0,
        );
        let (grid_z, grid_y, grid_x) = level.grid_size();
        let is_last = BVec3::new(tx + 1 == grid_x, ty + 1 == grid_y, tz + 1 == grid_z);
        AABB::new(min, Vec3::select(is_last, max.max(end), max))
    }

    /// Whether any of a tile, or of the voxels next to it, may be on screen and in the clip region.
    fn is_in_view(&self, tile: &AABB, camera_info: &crate::visual::CameraInfo) -> bool {
        let margin = (tile.max - tile.min) * 0.05;
        let (min, max) = (tile.min - margin, tile.max + margin);
        camera_info.frustum.contains_aabb_xy(min, max)
            && self.clip_bounds.iter().all(|plane| {
                let normal = plane.truncate();
                let nearest = DVec3::select(normal.cmpge(DVec3::ZERO), max.as_dvec3(), min.as_dvec3());
                normal.dot(nearest) + plane.w >= 0.0
            })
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
        // Voxels show their sides along the slice, whatever it's seen from.
        let (a, b) = plane_normal.any_orthonormal_pair();
        let model = &camera_info.model;
        let world_normal = model.transform_vector3(a).cross(model.transform_vector3(b));
        let ideal_lod = self.select_lod_at(center_point, world_normal, camera_info);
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
                    if self.is_in_view(&aabb, camera_info) && Self::plane_aabb_intersection(slice_plane, &aabb) {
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
                    if self.is_in_view(&aabb, camera_info) && Self::plane_aabb_intersection(slice_plane, &aabb) {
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

            if !self.is_in_view(&aabb, camera_info) {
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
            let center = (aabb.min + aabb.max) * 0.5;
            let view = match camera_info.projection_mode {
                crate::ProjectionMode::Perspective => center - camera_info.position,
                crate::ProjectionMode::Orthographic => camera_info.target - camera_info.position,
            };
            let view = camera_info.model.transform_vector3(view);
            let ideal_for_tile = self.select_lod_at(center, view, camera_info);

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
        self.prepare_visible(queue, frame_number, |vt| vt.update_visible_tiles_volume(camera_info));
    }

    pub(crate) fn prepare(
        &mut self,
        queue: &Queue,
        slice_plane: &SlicePlane,
        frame_number: u64,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.prepare_visible(queue, frame_number, |vt| vt.update_visible_tiles(slice_plane, camera_info));
    }

    /// `update` fills `visible_tile_keys` and sets `cached_ideal_lod`.
    fn prepare_visible(&mut self, queue: &Queue, frame_number: u64, update: impl Fn(&mut Self)) {
        self.stats = PrepareStats { frame: frame_number, ..Default::default() };
        self.frame_counter = frame_number;
        self.fit_visible_to_atlas(update);
        // Touch LRU for displayed slots (at desired_t — anything else
        // is shader-filtered out by the page-table t-compare).
        for spatial in &self.visible_tile_keys {
            let key = spatial.at(self.desired_t);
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
}

/// The first level that shows more than the one after it: along some axes its voxels are
/// smaller, and those are still at least a pixel large. It's the last level if there's none.
///
/// Voxels are measured across `direction`, by the longest side of an ellipsoid that fills them. So
/// for cubes, it's the same from everywhere. `axes` are the data's x, y and z in the world.
fn finest_useful(levels: &[LodLevelConfig], axes: [Vec3; 3], direction: Vec3, pixels_per_unit: f32) -> usize {
    // For rounding, also in the voxel sizes of levels that aren't scaled along an axis.
    const TOLERANCE: f32 = 1e-3;
    let (right, up) = direction.normalize_or(Vec3::Z).any_orthonormal_pair();
    let axes = axes.map(|axis| Vec2::new(axis.dot(right), axis.dot(up)) * pixels_per_unit);
    let is_useful = |level: &LodLevelConfig, next: &LodLevelConfig| {
        let sizes = |level: &LodLevelConfig| [level.voxel_size.2, level.voxel_size.1, level.voxel_size.0];
        let (mut xx, mut xy, mut yy) = (0.0, 0.0, 0.0);
        for ((axis, size), next_size) in axes.iter().zip(sizes(level)).zip(sizes(next)) {
            if next_size > size * (1.0 + TOLERANCE) {
                let side = *axis * size;
                xx += side.x * side.x;
                xy += side.x * side.y;
                yy += side.y * side.y;
            }
        }
        let longest_squared = (xx + yy) / 2.0 + (((xx - yy) / 2.0).powi(2) + xy * xy).sqrt();
        longest_squared.sqrt() >= 1.0 - TOLERANCE
    };
    levels.windows(2).position(|pair| is_useful(&pair[0], &pair[1])).unwrap_or(levels.len() - 1)
}

#[cfg(test)]
mod tests {
    use super::{finest_useful, put_back, LodLevelConfig, PendingChunks};
    use crate::visuals::gpu_structs::{TileData, TileKey};
    use glam::{Quat, Vec3};

    const AXES: [Vec3; 3] = [Vec3::X, Vec3::Y, Vec3::Z];

    /// Levels with voxels of these sizes, along z, y and x.
    fn levels(voxel_sizes: &[(f32, f32, f32)]) -> Vec<LodLevelConfig> {
        voxel_sizes.iter().map(|&voxel_size| LodLevelConfig { voxel_size, ..level(256, 1.0) }).collect()
    }

    #[test]
    fn cubes_are_as_large_from_everywhere() {
        let cubes = levels(&[(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (4.0, 4.0, 4.0)]);
        for i in 0..50 {
            let direction = Quat::from_rotation_x(i as f32) * Quat::from_rotation_y(i as f32 * 0.7) * Vec3::Z;
            for (pixels, expected) in [(2.0, 0), (1.0, 0), (0.99, 1), (0.5, 1), (0.49, 2), (0.01, 2)] {
                assert_eq!(finest_useful(&cubes, AXES, direction, pixels), expected, "{direction}, {pixels}");
            }
        }
    }

    #[test]
    fn levels_that_only_help_along_the_view_are_left_out() {
        // Voxels are five times as long along z, in all levels.
        let long = levels(&[(5.0, 1.0, 1.0), (10.0, 2.0, 2.0), (20.0, 4.0, 4.0), (40.0, 8.0, 8.0)]);
        assert_eq!(finest_useful(&long, AXES, Vec3::Z, 0.25), 2);
        assert_eq!(finest_useful(&long, AXES, Vec3::X, 0.25), 0); // 1.25 pixels
        // It's the same if the visual is what makes them longer.
        let cubes = levels(&[(1.0, 1.0, 1.0), (2.0, 2.0, 2.0), (4.0, 4.0, 4.0), (8.0, 8.0, 8.0)]);
        let axes = [Vec3::X, Vec3::Y, Vec3::Z * 5.0];
        assert_eq!(finest_useful(&cubes, axes, Vec3::Z, 0.25), 2);
        assert_eq!(finest_useful(&cubes, axes, Vec3::X, 0.25), 0);
    }

    #[test]
    fn axes_that_a_level_does_not_refine_do_not_count() {
        // Only scaled along y and x until voxels are about cubes, as is common for microscopes.
        let mixed = levels(&[(5.0, 1.0, 1.0), (5.0, 2.0, 2.0), (5.0, 4.0, 4.0), (10.0, 8.0, 8.0)]);
        for direction in [Vec3::X, Vec3::Y, Vec3::Z] {
            assert_eq!(finest_useful(&mixed, AXES, direction, 1.0), 0);
            assert_eq!(finest_useful(&mixed, AXES, direction, 0.5), 1);
            assert_eq!(finest_useful(&mixed, AXES, direction, 0.25), 2);
        }
        // Here z has 1 pixel, but y and x have less.
        assert_eq!(finest_useful(&mixed, AXES, Vec3::X, 0.2), 2);
        assert_eq!(finest_useful(&mixed, AXES, Vec3::Z, 0.2), 3);
    }

    fn level(size: u32, voxel: f32) -> LodLevelConfig {
        LodLevelConfig {
            volume_size: (1, 1, size),
            tile_size: (1, 1, 256),
            voxel_size: (1.0, 1.0, voxel),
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

    #[test]
    fn tiles_that_wait_do_not_replace_newer_ones() {
        let tile = |value: u8| TileData {
            data: vec![value], z_shape: 1, y_shape: 1, x_shape: 1, format: wgpu::TextureFormat::R8Unorm,
        };
        let (edited, other) = (TileKey::new(0, 0, 0, 0, 0), TileKey::new(0, 0, 0, 0, 1));
        let pending = PendingChunks::default();
        // comes from another thread, once the old ones were taken out for a frame
        pending.lock().unwrap().insert(edited, tile(2));
        put_back(&pending, vec![(edited, tile(1)), (other, tile(1))]);
        let pending = pending.lock().unwrap();
        assert_eq!((pending[&edited].data[0], pending[&other].data[0]), (2, 1));
    }
}
