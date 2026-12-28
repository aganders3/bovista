//! What [`Image`](crate::Image), [`Labels`](crate::Labels), [`Volume`](crate::Volume) and
//! [`LabelVolume`](crate::LabelVolume) have in common: they load tiles as they're needed,
//! and turn voxels into colors.

use crate::label_tree::levels_for;
use crate::packing::{Target, TileLoader};
use crate::visual::{ColorMode, Style, Styled};
use crate::visuals::atlas::Atlas;
use crate::visuals::colormap::ColormapLut;
use crate::visuals::gpu_structs::{TileKey, VTUniforms};
use crate::visuals::label_colors::categorical_colormap;
use crate::visuals::tree_pool::{Shown, TreePool};
use crate::visuals::virtual_texture::{
    LodLevelConfig, PendingChunks, PrepareStats, Storage, VirtualTextureData, Wanted, MAX_ATLAS_COUNT,
};

/// The textures in which a visual keeps its tiles. Those of labels take a number of bytes
/// instead: they're compressed.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct AtlasOptions {
    /// How many tiles there's room for, in all textures together.
    pub max_tiles: usize,
    /// Number of textures, from 1 to [`MAX_ATLAS_COUNT`]. One can't be larger than the
    /// device allows, so more of them hold more.
    pub count: usize,
    /// Voxel format: `R16Float`, `R32Float`, `R16Unorm` or `R8Unorm`. The last two hold u16
    /// and u8 data, and contrast limits are in its units; devices without it get
    /// `R32Float`. `Rgba8Unorm` and `Rgba16Float` hold colors: see [`ColorMode::Rgba`].
    pub format: wgpu::TextureFormat,
}

impl AtlasOptions {
    /// One texture of half floats.
    pub fn new(max_tiles: usize) -> Self {
        Self { max_tiles, count: 1, format: wgpu::TextureFormat::R16Float }
    }
}

/// What a [`Tiled`] visual shows, and in which colors.
pub struct TiledState {
    pub(crate) vt: VirtualTextureData,
    pub(crate) colormap: ColormapLut,
    contrast_limits: (f32, f32),
    color_mode: ColorMode,
    /// Reshuffles the colors of [`ColorMode::LabelHash`].
    label_seed: f32,
    /// The first that isn't hidden.
    first_shown_label: u32,
    display_colors: bool,
    pub(crate) interpolate: bool,
    pub(crate) frame_number: u64,
}

impl TiledState {
    /// `ramp` is the colormap to start with.
    pub(crate) fn for_images(
        device: &wgpu::Device, lod_levels: Vec<LodLevelConfig>, options: AtlasOptions, is_volume: bool, ramp: Vec<u8>,
    ) -> Self {
        let format = Atlas::supported_format(device, options.format);
        let tile_size = tile_size(&lod_levels);
        let atlas = Atlas::new(device, tile_size, options.max_tiles, options.count, format, is_volume);
        let color_mode = if atlas.holds_colors() { ColorMode::Rgba } else { ColorMode::Intensity };
        Self::new(device, lod_levels, Storage::Atlas(atlas), color_mode, ramp)
    }

    pub(crate) fn for_labels(
        device: &wgpu::Device, lod_levels: Vec<LodLevelConfig>, max_bytes: u64, is_volume: bool,
    ) -> Self {
        let tile_size = tile_size(&lod_levels);
        let levels = levels_for(tile_size.0.max(tile_size.1).max(tile_size.2));
        let trees = TreePool::new(device, tile_size, levels, max_bytes, is_volume);
        Self::new(device, lod_levels, Storage::Trees(trees), ColorMode::LabelHash, categorical_colormap())
    }

    fn new(
        device: &wgpu::Device, lod_levels: Vec<LodLevelConfig>, storage: Storage, color_mode: ColorMode, ramp: Vec<u8>,
    ) -> Self {
        Self {
            colormap: ColormapLut::new(device, "Colormap", ramp),
            contrast_limits: (0.0, 1.0),
            color_mode,
            label_seed: 0.0,
            first_shown_label: 1,
            display_colors: false,
            interpolate: false,
            frame_number: 0,
            vt: VirtualTextureData::new(device, lod_levels, storage),
        }
    }

    pub(crate) fn uniforms(&self, style: &Style) -> VTUniforms {
        let value_scale = match &self.vt.storage {
            Storage::Atlas(atlas) => atlas.value_scale(),
            Storage::Trees(_) => 1.0,
        };
        VTUniforms {
            contrast_min: self.contrast_limits.0 / value_scale,
            contrast_max: self.contrast_limits.1 / value_scale,
            opacity: style.opacity,
            color_mode: self.color_mode.as_u32(),
            label_seed: self.label_seed,
            first_shown_label: self.first_shown_label,
            display_colors: self.display_colors as u32,
            interpolate: self.interpolate as u32,
            clip_count: style.clip_planes.len() as u32,
            clip_planes: style.clip_planes.in_volume_uv(&self.vt.volume_aabb()),
            ..self.vt.uniforms()
        }
    }

    /// Whether voxels are colors rather than values.
    pub(crate) fn holds_colors(&self) -> bool { self.color_mode == ColorMode::Rgba }

    /// The part of bind group 1 that's the same for all: page_table (5), vt_uniforms (6), and
    /// what tiles are in. That's atlas[0..=3], or the pool of trees (8). All 4 atlas textures
    /// are always bound; entries past the atlas count
    /// are 1×1×1 dummies created inside `Atlas`.
    pub(crate) fn layout_entries(&self, filterable: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
        use wgpu::{TextureSampleType::{Float, Uint}, TextureViewDimension::{D2Array, D3}};
        let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty,
            count: None,
        };
        let texture = |sample_type, view_dimension| wgpu::BindingType::Texture {
            sample_type,
            view_dimension,
            multisampled: false,
        };
        let mut entries = vec![entry(5, texture(Uint, D2Array)), entry(6, UNIFORM_BINDING)];
        match self.vt.storage {
            Storage::Atlas(_) => {
                entries.extend((0..MAX_ATLAS_COUNT as u32).map(|i| entry(i, texture(Float { filterable }, D3))));
            }
            Storage::Trees(_) => entries.push(entry(8, texture(Uint, D2Array))),
        }
        entries
    }

    /// See [`Self::layout_entries`].
    pub(crate) fn bind_group_entries<'a>(&'a self, uniforms: &'a wgpu::Buffer) -> Vec<wgpu::BindGroupEntry<'a>> {
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        let mut entries = vec![
            texture(5, &self.vt.page_table.texture_view),
            wgpu::BindGroupEntry { binding: 6, resource: uniforms.as_entire_binding() },
        ];
        match &self.vt.storage {
            Storage::Atlas(atlas) => entries.extend((0..).zip(atlas.views()).map(|(i, view)| texture(i, view))),
            Storage::Trees(trees) => entries.push(texture(8, trees.view())),
        }
        entries
    }

    /// Whether what [`Self::bind_group_entries`] returned is out of date, since the last time.
    pub(crate) fn needs_new_bind_group(&mut self) -> bool {
        match &mut self.vt.storage {
            Storage::Atlas(_) => false,
            Storage::Trees(trees) => trees.take_new_view(),
        }
    }
}

/// Voxels (z, y, x) of the largest tiles.
fn tile_size(levels: &[LodLevelConfig]) -> (u32, u32, u32) {
    levels.iter().map(|level| level.tile_size).reduce(|a, b| (a.0.max(b.0), a.1.max(b.1), a.2.max(b.2)))
        .expect("a visual needs at least one level")
}

pub(crate) const UNIFORM_BINDING: wgpu::BindingType = wgpu::BindingType::Buffer {
    ty: wgpu::BufferBindingType::Uniform,
    has_dynamic_offset: false,
    min_binding_size: None,
};

pub(crate) fn uniform_buffer<T>(device: &wgpu::Device, label: &str) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some(label),
        size: std::mem::size_of::<T>() as u64,
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// Visuals that load tiles on demand.
pub trait Tiled: Styled {
    fn tiled(&self) -> &TiledState;
    fn tiled_mut(&mut self) -> &mut TiledState;

    /// The values that the ends of the colormap stand for. Labels have none.
    fn set_contrast_limits(&mut self, min: f32, max: f32) {
        self.tiled_mut().contrast_limits = (min, max);
    }

    fn contrast_limits(&self) -> (f32, f32) {
        self.tiled().contrast_limits
    }

    /// Set a colormap LUT from 256 RGBA entries (1024 bytes, values in 0..=255).
    /// Pass an empty slice to reset to the default: grayscale, or many colors for labels.
    /// The upload is deferred to the next `prepare()` call.
    fn set_colormap(&mut self, rgba: &[u8]) {
        self.tiled_mut().colormap.set_ramp(rgba);
    }

    /// Whether colormap entries are display (sRGB) values to output unchanged,
    /// rather than linear light to encode. Blending then happens on display
    /// values too, as in vispy and matplotlib. Default false.
    fn set_display_colors(&mut self, enabled: bool) {
        self.tiled_mut().display_colors = enabled;
    }

    /// Blend neighboring voxels linearly instead of showing the nearest one.
    /// Labels ignore this. Default false.
    fn set_interpolation(&mut self, linear: bool) {
        self.tiled_mut().interpolate = linear;
    }

    /// Set LOD bias. Positive = prefer higher resolution (finer), negative = prefer lower (coarser).
    fn set_lod_bias(&mut self, bias: f32) {
        self.tiled_mut().vt.lod_bias = bias;
    }

    /// Tiles uploaded per prepare. Raise it when all data is already in memory.
    fn set_max_tiles_per_frame(&mut self, tiles: usize) {
        self.tiled_mut().vt.max_tiles_per_frame = tiles.max(1);
    }

    /// Show timepoint `t`: the page table flips once the visible tiles for it have arrived.
    fn set_desired_timepoint(&mut self, t: u32) {
        self.tiled_mut().vt.set_desired_timepoint(t);
    }

    fn desired_t(&self) -> u32 {
        self.tiled().vt.desired_t()
    }

    /// Enable look-ahead prefetching of the next `lookahead` timepoints.
    /// Look-ahead only by design — the LRU pool keeps recently-displayed
    /// past frames resident, so explicit look-behind is redundant.
    fn set_prefetch(&mut self, lookahead: u32, t_count: u32) {
        self.tiled_mut().vt.set_prefetch(lookahead, t_count);
    }

    /// Takes arrays, and knows which are wanted.
    fn loader(&self) -> TileLoader {
        let target = match &self.tiled().vt.storage {
            Storage::Atlas(atlas) => Target::Atlas(atlas.format()),
            Storage::Trees(trees) => Target::Trees {
                tile_size: trees.tile_size(),
                levels: trees.levels(),
                outdated: trees.outdated_count(),
            },
        };
        TileLoader::new(self.pending_chunks(), self.wanted_handle(), target)
    }

    /// Get the pending chunks queue so callers can push tile data from other threads.
    fn pending_chunks(&self) -> PendingChunks {
        self.tiled().vt.pending_chunks.clone()
    }

    /// Shared handle to the "tiles bovista wants" map. Loaders read
    /// this to decide what to fetch and in what order.
    fn wanted_handle(&self) -> Wanted {
        self.tiled().vt.wanted.clone()
    }

    /// Returns (loaded_tiles, visible_tiles).
    fn get_stats(&self) -> (usize, usize) {
        let vt = &self.tiled().vt;
        (vt.storage.len(), vt.visible_tile_keys.len())
    }

    /// Snapshot of the most recent prepare's timing/counts.
    fn stats(&self) -> PrepareStats {
        self.tiled().vt.stats.clone()
    }

    /// See [`VirtualTextureData::current_t_load_status`].
    fn current_t_load_status(&self) -> (usize, usize) {
        self.tiled().vt.current_t_load_status()
    }

    /// The tiles in view, all with a `t` of 0.
    fn visible_spatial_keys(&self) -> Vec<TileKey> {
        self.tiled().vt.visible_tile_keys.iter().copied().collect()
    }
}

/// Visuals of a segmentation: their voxels are integers, and each has its own color. ID 0 is
/// background. They're compressed, which takes far less memory and loses nothing.
pub trait LabelColors: Tiled {
    /// Reshuffle which color of the colormap an ID gets. Changing it recolors the
    /// segmentation without touching the data.
    fn set_label_seed(&mut self, seed: f32) {
        self.tiled_mut().label_seed = seed;
    }

    /// Color by exact lookup from now on: ID `i` gets RGBA8 entry `i`, and entries with
    /// alpha 0 are background. See [`ColorMode::LabelTable`].
    fn set_label_table(&mut self, rgba: &[u8]) {
        let tiled = self.tiled_mut();
        tiled.colormap.set_table(rgba);
        tiled.color_mode = ColorMode::LabelTable;
        tiled.first_shown_label = rgba.chunks_exact(4).position(|color| color[3] != 0).map_or(u32::MAX, |label| label as u32);
        if let Storage::Trees(trees) = &mut tiled.vt.storage {
            trees.set_shown(Shown::Table(rgba.chunks_exact(4).map(|color| color[3] != 0).collect()));
        }
    }

    /// GPU memory that the loaded tiles take. They're compressed, so it depends on what's in
    /// them.
    fn tile_bytes(&self) -> u64 {
        match &self.tiled().vt.storage {
            Storage::Trees(trees) => trees.bytes(),
            Storage::Atlas(_) => 0,
        }
    }
}

/// Makes a struct the same as the [`Tiled`] visual in its field `$inner`.
macro_rules! wrap_tiled {
    ($ty:ty, $inner:ident) => {
        impl $crate::visual::Visual for $ty {
            fn base(&self) -> &$crate::visual::Base { self.$inner.base() }
            fn base_mut(&mut self) -> &mut $crate::visual::Base { self.$inner.base_mut() }
            fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &$crate::visual::CameraInfo) {
                self.$inner.prepare(device, queue, camera);
            }
            fn stop_loading(&mut self) { self.$inner.stop_loading(); }
            fn render(&self, render_pass: &mut wgpu::RenderPass) { self.$inner.render(render_pass); }
            fn depth_use(&self) -> $crate::visual::DepthUse { self.$inner.depth_use() }
        }
        impl $crate::visual::Styled for $ty {
            fn style(&self) -> &$crate::visual::Style { self.$inner.style() }
            fn style_mut(&mut self) -> &mut $crate::visual::Style { self.$inner.style_mut() }
        }
        impl $crate::visuals::tiled::Tiled for $ty {
            fn tiled(&self) -> &$crate::visuals::tiled::TiledState { self.$inner.tiled() }
            fn tiled_mut(&mut self) -> &mut $crate::visuals::tiled::TiledState { self.$inner.tiled_mut() }
        }
    };
}
pub(crate) use wrap_tiled;
