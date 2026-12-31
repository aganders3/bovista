//! What [`Image`](crate::Image), [`Labels`](crate::Labels), [`Volume`](crate::Volume) and
//! [`LabelVolume`](crate::LabelVolume) have in common: they load tiles as they're needed,
//! and turn voxels into colors.

use crate::packing::{TileLoader, VoxelKind};
use crate::visual::{CameraInfo, ColorMode, Style, Styled};
use crate::visuals::clip_region::{planes_in_uv, ClipSpans};
use crate::visuals::colormap::ColormapLut;
use crate::visuals::gpu_structs::{ClipUniforms, TileKey, VTUniforms};
use crate::visuals::label_colors::categorical_colormap;
use crate::visuals::virtual_texture::{
    LodLevelConfig, PendingChunks, PrepareStats, VirtualTextureData, Wanted, MAX_ATLAS_COUNT,
};

/// The textures in which a visual keeps its tiles.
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
    ///
    /// Labels have `R8Uint`, `R16Uint` or `R32Uint` instead, for IDs up to the most that
    /// fits in it. Tiles pushed later must have the format that [`Tiled::atlas_format`] returns.
    pub format: wgpu::TextureFormat,
}

impl AtlasOptions {
    /// One texture of half floats.
    pub fn new(max_tiles: usize) -> Self {
        Self { max_tiles, count: 1, format: wgpu::TextureFormat::R16Float }
    }

    /// One texture for labels with IDs up to 65535.
    pub fn for_labels(max_tiles: usize) -> Self {
        Self { format: wgpu::TextureFormat::R16Uint, ..Self::new(max_tiles) }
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
    display_colors: bool,
    pub(crate) interpolate: bool,
    clip_spans: ClipSpans,
    pub(crate) frame_number: u64,
}

impl TiledState {
    /// `ramp` is the colormap to start with, except for labels.
    pub(crate) fn new(
        device: &wgpu::Device,
        lod_levels: Vec<LodLevelConfig>,
        atlas: AtlasOptions,
        is_labels: bool,
        is_volume: bool,
        ramp: Vec<u8>,
    ) -> Result<Self, String> {
        if is_labels != (VoxelKind::of(atlas.format) == VoxelKind::Ids) {
            return Err(match is_labels {
                true => "labels need an r8uint, r16uint or r32uint atlas".into(),
                false => "r8uint, r16uint and r32uint atlases are for labels".into(),
            });
        }
        let format = VirtualTextureData::supported_format(device, atlas.format);
        let vt = if is_volume {
            // Labels are never blended.
            VirtualTextureData::for_volume(device, lod_levels, atlas.max_tiles, atlas.count, format, !is_labels)
        } else {
            VirtualTextureData::new(device, lod_levels, atlas.max_tiles, atlas.count, format)
        }?;
        Ok(Self {
            colormap: ColormapLut::new(device, "Colormap", if is_labels { categorical_colormap() } else { ramp }),
            contrast_limits: (0.0, 1.0),
            color_mode: match vt.kind() {
                VoxelKind::Values => ColorMode::Intensity,
                VoxelKind::Colors => ColorMode::Rgba,
                VoxelKind::Ids => ColorMode::LabelHash,
            },
            label_seed: 0.0,
            display_colors: false,
            interpolate: false,
            clip_spans: ClipSpans::new(device),
            frame_number: 0,
            vt,
        })
    }

    /// Before the tiles are chosen: those outside of the clip region aren't needed. `camera` is
    /// that of the world. Returns whether the bind group has to be made again.
    pub(crate) fn prepare_clip_region(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &CameraInfo, style: &Style,
    ) -> bool {
        let clip = style.clip_region.as_ref();
        self.vt.clip_bounds = clip.map(|(region, space)| region.bounds(*space, &style.transform)).unwrap_or_default();
        let size = [camera.viewport_width, camera.viewport_height];
        self.clip_spans.prepare(device, queue, clip, &style.transform, camera.view_proj, size)
    }

    /// After [`Self::prepare_clip_region`].
    pub(crate) fn uniforms(&self, style: &Style) -> VTUniforms {
        let has_texture = self.clip_spans.is_needed();
        let planes = if has_texture { vec![] } else { planes_in_uv(&self.vt.clip_bounds, &self.vt.volume_aabb()) };
        VTUniforms {
            contrast_min: self.contrast_limits.0 / self.vt.value_scale(),
            contrast_max: self.contrast_limits.1 / self.vt.value_scale(),
            opacity: style.opacity,
            color_mode: self.color_mode.as_u32(),
            label_seed: self.label_seed,
            display_colors: self.display_colors as u32,
            interpolate: self.interpolate as u32,
            clip: ClipUniforms::new(&planes, has_texture),
            ..self.vt.uniforms()
        }
    }

    /// The part of bind group 1 that's the same for all: atlas[0..=3], page_table (5),
    /// vt_uniforms (6) and clip_region (8). All 4 atlas textures are always bound; entries past
    /// the atlas count are 1×1×1 dummies created inside `VirtualTextureData`. `filterable` is
    /// whether the atlases are sampled with a filter.
    pub(crate) fn layout_entries(&self, filterable: bool) -> Vec<wgpu::BindGroupLayoutEntry> {
        let atlas_type = match self.vt.kind() {
            VoxelKind::Ids => wgpu::TextureSampleType::Uint,
            VoxelKind::Values | VoxelKind::Colors => wgpu::TextureSampleType::Float { filterable },
        };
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
        (0..MAX_ATLAS_COUNT as u32)
            .map(|i| {
                entry(i, texture(atlas_type, wgpu::TextureViewDimension::D3))
            })
            .chain([
                entry(5, texture(wgpu::TextureSampleType::Uint, wgpu::TextureViewDimension::D2Array)),
                entry(6, UNIFORM_BINDING),
                entry(8, texture(wgpu::TextureSampleType::Float { filterable: false }, wgpu::TextureViewDimension::D2)),
            ])
            .collect()
    }

    /// See [`Self::layout_entries`].
    pub(crate) fn bind_group_entries<'a>(&'a self, uniforms: &'a wgpu::Buffer) -> Vec<wgpu::BindGroupEntry<'a>> {
        assert_eq!(self.vt.atlas_views.len(), MAX_ATLAS_COUNT);
        let texture = |binding, view| wgpu::BindGroupEntry {
            binding,
            resource: wgpu::BindingResource::TextureView(view),
        };
        self.vt
            .atlas_views
            .iter()
            .zip(0..)
            .map(|(view, i)| texture(i, view))
            .chain([
                texture(5, &self.vt.page_table.texture_view),
                wgpu::BindGroupEntry { binding: 6, resource: uniforms.as_entire_binding() },
                texture(8, self.clip_spans.view()),
            ])
            .collect()
    }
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
    /// Any other length is an error.
    /// The upload is deferred to the next `prepare()` call.
    fn set_colormap(&mut self, rgba: &[u8]) -> Result<(), String> {
        self.tiled_mut().colormap.set_ramp(rgba)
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

    /// Show timepoint `t`: coarser tiles stand in for those that
    /// haven't arrived yet, and what was there before is gone at once.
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

    /// Voxel format of the atlas, which tiles must have.
    fn atlas_format(&self) -> wgpu::TextureFormat {
        self.tiled().vt.atlas_format
    }

    /// Takes arrays, and knows which are wanted.
    fn loader(&self) -> TileLoader {
        TileLoader::new(self.pending_chunks(), self.wanted_handle(), self.atlas_format())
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
        (vt.slot_map.len(), vt.visible_tile_keys.len())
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
/// background.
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
            fn prepare_part(&mut self, device: &wgpu::Device, part: $crate::transparency::Part) {
                self.$inner.prepare_part(device, part);
            }
            fn render_part(&self, render_pass: &mut wgpu::RenderPass, part: $crate::transparency::Part) {
                self.$inner.render_part(render_pass, part);
            }
            fn depth_use(&self) -> $crate::visual::DepthUse { self.$inner.depth_use() }
            fn is_drawn_once(&self, transparency: $crate::Transparency) -> bool {
                self.$inner.is_drawn_once(transparency)
            }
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
