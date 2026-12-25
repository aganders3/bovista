// Force recompilation when any shader file changes.
const _SHADER_HASH: &str = env!("SHADER_HASH");

use crate::visual::{BlendMode, ColorMode, Transform, Visual};
use crate::visuals::virtual_texture::{LodLevelConfig, PendingChunks, VirtualTextureData};
use crate::visuals::colormap::ColormapLut;
use crate::visuals::gpu_structs::{blend_state, depth_state, ClipPlanes, TileVertex, VTUniforms, VT_MAX_LODS};
use std::collections::HashMap;
use wgpu::RenderPass;

/// Slice plane defined by position and normal vector
#[derive(Debug, Clone, Copy)]
pub struct SlicePlane {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

impl SlicePlane {
    /// Create a plane perpendicular to Z axis (XY slice)
    pub fn xy(z: f32) -> Self {
        Self {
            position: [0.0, 0.0, z],
            normal: [0.0, 0.0, 1.0],
        }
    }

    /// Create a plane perpendicular to Y axis (XZ slice)
    pub fn xz(y: f32) -> Self {
        Self {
            position: [0.0, y, 0.0],
            normal: [0.0, 1.0, 0.0],
        }
    }

    /// Create a plane perpendicular to X axis (YZ slice)
    pub fn yz(x: f32) -> Self {
        Self {
            position: [x, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
        }
    }

    /// Create an arbitrary slice plane with given position and normal
    /// The normal will be automatically normalized
    pub fn new(position: [f32; 3], normal: [f32; 3]) -> Self {
        let len = (normal[0] * normal[0] + normal[1] * normal[1] + normal[2] * normal[2]).sqrt();
        Self {
            position,
            normal: [normal[0] / len, normal[1] / len, normal[2] / len],
        }
    }

    /// Build an oblique slice plane from two angles and an offset, centered
    /// on `center`. `angle_x` pitches the normal about the X axis, `angle_y`
    /// yaws it about the Y axis, and `offset` slides the plane along the
    /// resulting normal away from `center`. Handy for drag-to-slice UIs.
    pub fn from_angles(center: [f32; 3], angle_x: f32, angle_y: f32, offset: f32) -> Self {
        let (sx, cx) = angle_x.sin_cos();
        let (sy, cy) = angle_y.sin_cos();
        let n = Self::new(center, [sy * cx, -sx, cy * cx]).normal;
        Self {
            position: [
                center[0] + n[0] * offset,
                center[1] + n[1] * offset,
                center[2] + n[2] * offset,
            ],
            normal: n,
        }
    }
}

impl Default for SlicePlane {
    fn default() -> Self {
        Self::xy(0.0)
    }
}

/// Standard slice orientations
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SliceOrientation {
    XY,
    XZ,
    YZ,
}

/// Visual for rendering volume slices via the virtual-texture pipeline.
pub struct Image {
    vt: VirtualTextureData,

    // Colormap LUT (group 2)
    colormap: ColormapLut,

    // Virtual-texture pipeline resources. Pipelines differ only in blend and
    // depth state; the one for `blend_mode` is built on first use, in prepare.
    vt_shader: wgpu::ShaderModule,
    vt_pipeline_layout: wgpu::PipelineLayout,
    surface_format: wgpu::TextureFormat,
    vt_pipelines: HashMap<BlendMode, wgpu::RenderPipeline>,
    vt_bind_group: wgpu::BindGroup,
    vt_uniform_buffer: wgpu::Buffer,
    vt_vertex_buffer: Option<wgpu::Buffer>,
    vt_index_buffer: Option<wgpu::Buffer>,
    vt_index_count: u32,

    slice_plane: SlicePlane,
    contrast_limits: (f32, f32),
    debug_mode: bool,
    blend_mode: BlendMode,
    color_mode: ColorMode,
    label_seed: f32,
    display_colors: bool,
    interpolate: bool,
    clip_planes: ClipPlanes,
    opacity: f32,
    frame_number: u64,

    transform: Transform,
    visible: bool,
    name: String,
}

impl Image {
    /// Create an Image with virtual-texture multiscale rendering.
    ///
    /// # Arguments
    /// * `lod_levels` - Configuration for each LOD level (high-res to low-res)
    /// * `max_tiles`  - Total atlas capacity across all atlases
    /// * `atlas_count` - Number of physical atlas textures (1..=MAX_ATLAS_COUNT)
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
    ) -> Self {
        Self::with_format(
            device, queue, surface_format, camera_bind_group_layout, lod_levels,
            max_tiles, atlas_count, wgpu::TextureFormat::R16Float,
        )
    }

    /// Like [`Image::new`], choosing the atlas voxel format: `R16Float`,
    /// `R32Float` or `R16Unorm`. The latter holds u16 data, and contrast limits are
    /// in its units; devices without it get `R32Float`. `Rgba8Unorm` and `Rgba16Float`
    /// hold colors: see [`ColorMode::Rgba`]. Tiles pushed later must have
    /// the format that [`Image::atlas_format`] returns.
    #[allow(clippy::too_many_arguments)]
    pub fn with_format(
        device: &wgpu::Device,
        _queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
        atlas_format: wgpu::TextureFormat,
    ) -> Self {
        let (depth, _height, _width) = if !lod_levels.is_empty() {
            lod_levels[0].volume_size
        } else {
            (1, 1, 1)
        };

        let atlas_format = VirtualTextureData::supported_format(device, atlas_format);
        let vt = VirtualTextureData::new(device, lod_levels, max_tiles, atlas_count, atlas_format);
        let color_mode = if vt.holds_colors() { ColorMode::Rgba } else { ColorMode::Intensity };

        let colormap = ColormapLut::new(
            device,
            "Image Colormap",
            (0..=255u8).flat_map(|v| [v, v, v, 255]).collect(),
        );

        // VT bind group layout (group 1): atlas[0..=3], page_table (5), vt_uniforms (6).
        // All 4 atlas textures are always bound; entries past atlas_count are
        // 1×1×1 dummies created inside VirtualTextureData.
        use crate::visuals::virtual_texture::MAX_ATLAS_COUNT;
        let atlas_3d_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                // Read with textureLoad only, and R32Float isn't filterable.
                sample_type: wgpu::TextureSampleType::Float { filterable: false },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let vt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VT Bind Group Layout"),
            entries: &[
                atlas_3d_entry(0),
                atlas_3d_entry(1),
                atlas_3d_entry(2),
                atlas_3d_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Uint,
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });

        let vt_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("VT Uniform Buffer"),
            size: std::mem::size_of::<VTUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        assert_eq!(vt.atlas_views.len(), MAX_ATLAS_COUNT);
        let vt_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VT Bind Group"),
            layout: &vt_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[1]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[2]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[3]) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&vt.page_table.texture_view) },
                wgpu::BindGroupEntry { binding: 6, resource: vt_uniform_buffer.as_entire_binding() },
            ],
        });

        let vt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("VT Shader"),
            source: wgpu::ShaderSource::Wgsl(
                include_str!("../shaders/virtual_tile.wgsl").into(),
            ),
        });

        let vt_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VT Pipeline Layout"),
            bind_group_layouts: &[camera_bind_group_layout, &vt_bgl, colormap.layout()],
            push_constant_ranges: &[],
        });

        let slice_plane = SlicePlane::xy((depth as f32) / 2.0);

        Self {
            vt,
            colormap,
            vt_shader,
            vt_pipeline_layout,
            surface_format,
            vt_pipelines: HashMap::new(),
            vt_bind_group,
            vt_uniform_buffer,
            vt_vertex_buffer: None,
            vt_index_buffer: None,
            vt_index_count: 0,
            slice_plane,
            contrast_limits: (0.0, 1.0),
            debug_mode: false,
            blend_mode: BlendMode::Normal,
            color_mode,
            label_seed: 0.0,
            display_colors: false,
            interpolate: false,
            clip_planes: ClipPlanes::default(),
            opacity: 1.0,
            frame_number: 0,
            transform: Transform::identity(),
            visible: true,
            name: "Image".to_string(),
        }
    }

    /// Build the pipeline for the current blend mode if it doesn't exist yet.
    fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        if self.vt_pipelines.contains_key(&self.blend_mode) {
            return;
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("VT Render Pipeline"),
            layout: Some(&self.vt_pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.vt_shader,
                entry_point: Some("vs_main"),
                buffers: &[TileVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.vt_shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.surface_format,
                    blend: Some(blend_state(self.blend_mode)),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: None,
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            depth_stencil: Some(depth_state(self.blend_mode)),
            multisample: wgpu::MultisampleState {
                count: 1,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview: None,
            cache: None,
        });
        self.vt_pipelines.insert(self.blend_mode, pipeline);
    }

    /// Convenience alias kept for compatibility with existing bindings.
    pub fn from_virtual_tiled(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
    ) -> Self {
        Self::new(device, queue, surface_format, camera_bind_group_layout, lod_levels, max_tiles, atlas_count)
    }

    /// Set the slice plane to a specific Z coordinate (XY plane)
    pub fn set_slice_z(&mut self, z: f32) {
        self.slice_plane = SlicePlane::xy(z);
    }

    /// Set the slice plane to a specific Y coordinate (XZ plane)
    pub fn set_slice_y(&mut self, y: f32) {
        self.slice_plane = SlicePlane::xz(y);
    }

    /// Set the slice plane to a specific X coordinate (YZ plane)
    pub fn set_slice_x(&mut self, x: f32) {
        self.slice_plane = SlicePlane::yz(x);
    }

    /// Set an arbitrary slice plane
    pub fn set_slice_plane(&mut self, plane: SlicePlane) {
        self.slice_plane = plane;
    }

    /// Set the slice orientation (convenience method)
    pub fn set_slice_orientation(&mut self, orientation: SliceOrientation, value: f32) {
        self.slice_plane = match orientation {
            SliceOrientation::XY => SlicePlane::xy(value),
            SliceOrientation::XZ => SlicePlane::xz(value),
            SliceOrientation::YZ => SlicePlane::yz(value),
        };
    }

    /// Get the current slice plane
    pub fn slice_plane(&self) -> SlicePlane {
        self.slice_plane
    }

    /// Set contrast limits for display
    pub fn set_contrast_limits(&mut self, min: f32, max: f32) {
        self.contrast_limits = (min, max);
    }

    /// Voxel format of the atlas, which tiles must have.
    pub fn atlas_format(&self) -> wgpu::TextureFormat {
        self.vt.atlas_format
    }

    /// Get the current contrast limits
    pub fn contrast_limits(&self) -> (f32, f32) {
        self.contrast_limits
    }

    /// Set a colormap LUT from 256 RGBA entries (1024 bytes, values in 0..=255).
    /// Pass an empty slice to reset to the default grayscale map.
    /// The upload is deferred to the next `prepare()` call.
    pub fn set_colormap(&mut self, rgba: &[u8]) {
        self.colormap.set_ramp(rgba);
    }

    /// Color integer tiles by exact lookup: value `i` gets RGBA8 entry `i`, and
    /// entries with alpha 0 are background. Switches to [`ColorMode::LabelTable`].
    pub fn set_label_table(&mut self, rgba: &[u8]) {
        self.colormap.set_table(rgba);
        self.color_mode = ColorMode::LabelTable;
    }

    /// Whether colormap entries are display (sRGB) values to output unchanged,
    /// rather than linear light to encode. Blending then happens on display
    /// values too, as in vispy and matplotlib. Default false.
    pub fn set_display_colors(&mut self, enabled: bool) {
        self.display_colors = enabled;
    }

    /// Blend neighboring voxels linearly instead of showing the nearest one.
    /// Labels ignore this. Default false.
    pub fn set_interpolation(&mut self, linear: bool) {
        self.interpolate = linear;
    }

    /// Hide what's behind any of these planes, which are in the space of the
    /// LOD configuration, before the transform.
    pub fn set_clip_planes(&mut self, planes: ClipPlanes) {
        self.clip_planes = planes;
    }

    /// Tiles uploaded per prepare. Raise it when all data is already in memory.
    pub fn set_max_tiles_per_frame(&mut self, tiles: usize) {
        self.vt.max_tiles_per_frame = tiles.max(1);
    }

    pub fn set_name(&mut self, name: String) {
        self.name = name;
    }

    /// Enable or disable debug LOD tinting (green=LOD0, red=coarsest)
    pub fn set_debug_mode(&mut self, debug: bool) {
        self.debug_mode = debug;
    }

    /// Select how atlas samples become colors (Intensity vs LabelHash).
    /// The `Labels` visual sets this to `LabelHash`; Image leaves it Intensity.
    pub fn set_color_mode(&mut self, mode: ColorMode) {
        self.color_mode = mode;
    }

    /// Reshuffle seed for label hashing (LabelHash mode only). Changing it
    /// recolors the segmentation without touching the data.
    pub fn set_label_seed(&mut self, seed: f32) {
        self.label_seed = seed;
    }

    /// Set LOD bias. Positive = prefer higher resolution (finer), negative = prefer lower (coarser).
    pub fn set_lod_bias(&mut self, bias: f32) {
        self.vt.lod_bias = bias;
    }

    /// Returns (loaded_tiles, visible_tiles).
    pub fn get_stats(&self) -> (usize, usize) {
        (self.vt.slot_map.len(), self.vt.visible_tile_keys.len())
    }

    /// Get the pending chunks queue so callers can push tile data from other threads.
    pub fn pending_chunks(&self) -> Option<PendingChunks> {
        Some(self.vt.pending_chunks.clone())
    }

    /// Shared handle to the "tiles bovista wants" map. Loaders read
    /// this to decide what to fetch and in what order.
    pub fn wanted_handle(&self) -> crate::visuals::virtual_texture::Wanted {
        self.vt.wanted.clone()
    }

    /// Snapshot of the most recent prepare's timing/counts.
    pub fn stats(&self) -> crate::visuals::virtual_texture::PrepareStats {
        self.vt.stats.clone()
    }

    /// Request that the image display timepoint `t`. Identical semantics
    /// to `VolumeVisual::set_desired_timepoint` — page table flips once
    /// the visible tiles for `t` have arrived.
    pub fn set_desired_timepoint(&mut self, t: u32) {
        self.vt.set_desired_timepoint(t);
    }

    pub fn desired_t(&self) -> u32 { self.vt.desired_t() }

    /// Enable look-ahead prefetching of the next `lookahead` timepoints.
    /// Look-ahead only by design — the LRU pool keeps recently-displayed
    /// past frames resident, so explicit look-behind is redundant.
    pub fn set_prefetch(&mut self, lookahead: u32, t_count: u32) {
        self.vt.set_prefetch(lookahead, t_count);
    }
}

impl Visual for Image {
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &crate::visual::CameraInfo) {
        self.colormap.upload(device, queue);
        self.ensure_pipeline(device);

        self.frame_number += 1;

        // The slice plane, tiles and culling are all in local space.
        let local_camera = camera_info.in_local_space(&self.transform);
        self.vt.prepare(queue, &self.slice_plane, self.frame_number, &local_camera);

        let lod0 = &self.vt.levels[0];
        let vol_min = glam::Vec3::new(
            lod0.translation.2,
            lod0.translation.1,
            lod0.translation.0,
        );
        let vol_max = vol_min + glam::Vec3::new(
            lod0.volume_size.2 as f32 * lod0.voxel_size.2,
            lod0.volume_size.1 as f32 * lod0.voxel_size.1,
            lod0.volume_size.0 as f32 * lod0.voxel_size.0,
        );
        let vol_aabb = crate::visuals::gpu_structs::AABB::new(vol_min, vol_max);

        // Update VT uniform buffer.
        let vt = &self.vt;
        let uniforms = VTUniforms {
            atlas_cols: vt.atlas_cols,
            atlas_rows: vt.atlas_rows,
            atlas_tile_pitch_x: 1.0 / vt.atlas_cols as f32,
            atlas_tile_pitch_y: 1.0 / vt.atlas_rows as f32,
            atlas_tile_pitch_z: 1.0 / vt.atlas_layers as f32,
            lod_count: vt.levels.len().min(VT_MAX_LODS) as u32,
            contrast_min: self.contrast_limits.0 / vt.value_scale(),
            contrast_max: self.contrast_limits.1 / vt.value_scale(),
            debug_mode: self.debug_mode as u32,
            page_table_width: vt.page_table.width,
            target_lod: vt.cached_ideal_lod as u32,
            desired_t: vt.desired_t(),
            opacity: self.opacity,
            color_mode: self.color_mode.as_u32(),
            label_seed: self.label_seed,
            display_colors: self.display_colors as u32,
            interpolate: self.interpolate as u32,
            clip_count: self.clip_planes.len() as u32,
            apron: 0,
            filterable: 0,
            lods: vt.lod_infos(),
            clip_planes: self.clip_planes.in_volume_uv(&vol_aabb),
        };
        queue.write_buffer(&self.vt_uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        // Rebuild slice-plane intersection geometry for the full volume.
        let tile_plane = crate::visuals::gpu_structs::SlicePlane {
            position: self.slice_plane.position,
            normal: self.slice_plane.normal,
        };

        if let Some((mut vertices, indices)) =
            crate::visuals::gpu_structs::compute_plane_aabb_intersection(&tile_plane, &vol_aabb)
        {
            use wgpu::util::DeviceExt;
            for v in &mut vertices {
                v.position = self.transform.matrix.transform_point3(v.position.into()).into();
            }
            self.vt_vertex_buffer =
                Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("VT Vertex Buffer"),
                    contents: bytemuck::cast_slice(&vertices),
                    usage: wgpu::BufferUsages::VERTEX,
                }));
            self.vt_index_buffer =
                Some(device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                    label: Some("VT Index Buffer"),
                    contents: bytemuck::cast_slice(&indices),
                    usage: wgpu::BufferUsages::INDEX,
                }));
            self.vt_index_count = indices.len() as u32;
        } else {
            self.vt_vertex_buffer = None;
            self.vt_index_buffer = None;
            self.vt_index_count = 0;
        }
    }

    fn render(&self, render_pass: &mut RenderPass) {
        if self.vt_index_count == 0 {
            return;
        }
        if let (Some(vb), Some(ib), Some(pipeline)) = (
            &self.vt_vertex_buffer,
            &self.vt_index_buffer,
            self.vt_pipelines.get(&self.blend_mode),
        ) {
            render_pass.set_pipeline(pipeline);
            render_pass.set_bind_group(1, &self.vt_bind_group, &[]);
            render_pass.set_bind_group(2, self.colormap.bind_group(), &[]);
            render_pass.set_vertex_buffer(0, vb.slice(..));
            render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint16);
            render_pass.draw_indexed(0..self.vt_index_count, 0, 0..1);
        }
    }

    fn set_transform(&mut self, transform: Transform) {
        self.transform = transform;
    }

    fn transform(&self) -> &Transform {
        &self.transform
    }

    fn is_visible(&self) -> bool {
        self.visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.visible = visible;
    }

    fn set_blend_mode(&mut self, mode: BlendMode) {
        self.blend_mode = mode;
    }

    fn blend_mode(&self) -> BlendMode {
        self.blend_mode
    }

    fn set_opacity(&mut self, opacity: f32) {
        self.opacity = opacity.clamp(0.0, 1.0);
    }

    fn opacity(&self) -> f32 {
        self.opacity
    }

    fn name(&self) -> &str {
        &self.name
    }
}
