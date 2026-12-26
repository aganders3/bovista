// Force recompilation when any shader file changes.
const _SHADER_HASH: &str = env!("SHADER_HASH");

use crate::visual::{BlendMode, ColorMode, DepthUse, Transform, Visual};
use crate::visuals::colormap::ColormapLut;
use crate::visuals::virtual_texture::{LodLevelConfig, PendingChunks, VirtualTextureData};
use crate::visuals::gpu_structs::{blend_state, depth_range_layout, depth_state, ClipPlanes, AABB, VolumeVertex, VolumeUniforms, VTUniforms, VT_MAX_LODS};
use std::collections::HashMap;
use wgpu::RenderPass;

// ── Internal: rendering modes (one pipeline per mode) ───────────────────────

/// Which fragment-shader entry point to use. Each concrete public visual fixes
/// a single variant at construction; users never see this enum.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum VolumeRenderMode {
    Translucent,
    /// Plain or attenuated.
    Mip,
    Minip,
    Average,
    Iso,
    /// First-hit isosurface of a segmentation, colored per label.
    LabelIso,
}

impl VolumeRenderMode {
    /// Whether rays show one place in the volume, which then has a depth.
    fn has_depth(self) -> bool {
        !matches!(self, Self::Translucent | Self::Average)
    }

    /// What to do with depth. The other modes could stop at what's in front of them
    /// too, but they paint opaque pixels: all that's in the volume would get lost
    /// behind the slightest noise.
    /// Unless the colormap has alpha, for `colormap_alpha`.
    fn depth_use(self, blend_mode: BlendMode, see_through: bool, colormap_alpha: bool) -> DepthUse {
        match blend_mode {
            BlendMode::Normal if self == Self::Mip && colormap_alpha => DepthUse::Reads,
            BlendMode::Normal | BlendMode::Additive if !self.has_depth() => DepthUse::Reads,
            BlendMode::Normal | BlendMode::Opaque if self.has_depth() => {
                DepthUse::Writes { see_through: see_through && blend_mode == BlendMode::Normal }
            }
            _ => DepthUse::InOrder,
        }
    }

    /// Extras and depth only get a pipeline of their own because they slow down
    /// the others.
    fn fragment_entry(self, extras: &VolumeUniformExtras, with_depth: bool, depth_use: DepthUse) -> &'static str {
        match self {
            Self::Translucent if depth_use == DepthUse::Reads && extras.debug_mode != 0 => "fs_translucent_debug_between",
            Self::Translucent if depth_use == DepthUse::Reads => "fs_translucent_between",
            Self::Average if depth_use == DepthUse::Reads => "fs_average_between",
            Self::Mip if depth_use == DepthUse::Reads && extras.attenuation != 0.0 => "fs_attenuated_mip_between",
            Self::Mip if depth_use == DepthUse::Reads => "fs_mip_between",
            Self::Mip if with_depth && extras.attenuation != 0.0 => "fs_attenuated_mip_depth",
            Self::Mip if with_depth      => "fs_mip_depth",
            Self::Minip if with_depth    => "fs_minip_depth",
            Self::Iso if with_depth      => "fs_iso_depth",
            Self::LabelIso if with_depth => "fs_label_iso_depth",
            Self::Translucent if extras.debug_mode != 0 => "fs_translucent_debug",
            Self::Translucent   => "fs_translucent",
            Self::Mip if extras.attenuation != 0.0 => "fs_attenuated_mip",
            Self::Mip           => "fs_mip",
            Self::Minip         => "fs_minip",
            Self::Average       => "fs_average",
            Self::Iso           => "fs_iso",
            Self::LabelIso      => "fs_label_iso",
        }
    }
}

/// Fragment entry point, blend mode, whether to interpolate, and whether the colormap's
/// alpha counts.
type PipelineKey = (&'static str, BlendMode, bool, bool);

/// Mode-specific values that go into the volume uniform buffer each frame.
/// Each concrete visual fills only the fields its shader actually reads.
struct VolumeUniformExtras {
    density_scale: f32,
    early_exit_alpha: f32,
    iso_threshold: f32,
    iso_colormap: bool,
    attenuation: f32,
    debug_mode: u32,
}

impl Default for VolumeUniformExtras {
    fn default() -> Self {
        Self {
            density_scale: 0.01,
            early_exit_alpha: 0.95,
            iso_threshold: 0.5,
            iso_colormap: false,
            attenuation: 0.0,
            debug_mode: 0,
        }
    }
}

// ── Box geometry shared by all volume types ─────────────────────────────────

/// Unit-cube vertices (positions only).
#[rustfmt::skip]
const BOX_VERTICES: &[[f32; 3]] = &[
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
];

/// 12 triangles (36 indices), CW winding viewed from outside (inward-wound).
/// Combined with `cull_mode: Front`, this renders only the far/exit faces —
/// the box's back faces from the camera's POV.
#[rustfmt::skip]
const BOX_INDICES: &[u16] = &[
    0, 1, 2,  0, 2, 3,    // -Z
    4, 6, 5,  4, 7, 6,    // +Z
    0, 5, 1,  0, 4, 5,    // -Y
    3, 2, 6,  3, 6, 7,    // +Y
    0, 7, 4,  0, 3, 7,    // -X
    1, 6, 2,  1, 5, 6,    // +X
];

// ── VolumeCore: shared GPU state for all volume visual types ────────────────

/// Shared GPU state for every volume rendering visual. Each concrete public
/// type (`DirectVolume`, `MipVolume`, `IsosurfaceVolume`, …) owns one of these
/// plus its mode-specific parameters. The pipeline inside the core is fixed
/// at construction to the right mode's fragment entry point.
///
/// TODO: support swapping mode in place — only `pipeline` and `default_name`
/// are mode-specific; everything else is mode-agnostic, so rebuilding the
/// pipeline alone would let a single core change rendering mode without
/// re-decoding tiles. Real cross-visual sharing (4-up orthogonal slices +
/// volume + cut planes against the same atlas) belongs at the
/// `VirtualTextureData` layer — see the TODO there.
pub struct VolumeCore {
    vt: VirtualTextureData,

    colormap: ColormapLut,

    // @group(1): atlas + page_table + vt_uniforms + vol_uniforms.
    // @group(2): colormap + colormap sampler. @group(0) is the camera bind
    // group set once per pass by the renderer.
    vt_bind_group: wgpu::BindGroup,
    vt_uniform_buffer: wgpu::Buffer,
    vol_uniform_buffer: wgpu::Buffer,

    vertex_buffer: wgpu::Buffer,
    index_buffer: wgpu::Buffer,
    /// Same box with opposite winding, for when the camera or transform
    /// mirrors the scene and would otherwise swap front and back faces.
    mirrored_index_buffer: wgpu::Buffer,
    mirrored: bool,

    /// Pipelines for this visual's mode. The one for `pipeline_key` is built on first use, in prepare.
    mode: VolumeRenderMode,
    shader: wgpu::ShaderModule,
    pipeline_layout: wgpu::PipelineLayout,
    /// The same, plus the bind group with depths to draw between.
    reading_pipeline_layout: wgpu::PipelineLayout,
    surface_format: wgpu::TextureFormat,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    pipeline_key: PipelineKey,
    depth_use: DepthUse,

    contrast_limits: (f32, f32),
    relative_step_size: f32,
    blend_mode: BlendMode,
    opacity: f32,
    /// Reshuffle seed for the LabelIso mode's ID→color hash. Unused by the
    /// intensity modes; written into `VTUniforms.label_seed` each frame.
    label_seed: f32,
    color_mode: ColorMode,
    display_colors: bool,
    interpolate: bool,
    colormap_alpha: bool,
    /// Whether the device can blend voxels of the atlas's format when sampling.
    filterable: bool,
    clip_planes: ClipPlanes,
    frame_number: u64,

    transform: Transform,
    visible: bool,
    name: String,
}

impl VolumeCore {
    #[allow(clippy::too_many_arguments)]
    fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        lod_levels: Vec<LodLevelConfig>,
        max_tiles: usize,
        atlas_count: usize,
        atlas_format: wgpu::TextureFormat,
        mode: VolumeRenderMode,
    ) -> Self {
        let atlas_format = if mode == VolumeRenderMode::LabelIso && atlas_format != wgpu::TextureFormat::R16Float {
            wgpu::TextureFormat::R32Float // IDs are read as they are
        } else {
            VirtualTextureData::supported_format(device, atlas_format)
        };
        let vt = VirtualTextureData::for_volume(
            device, lod_levels, max_tiles, atlas_count, atlas_format,
            // Labels are never blended.
            mode != VolumeRenderMode::LabelIso,
        );
        let filterable = atlas_format != wgpu::TextureFormat::R32Float
            || device.features().contains(wgpu::Features::FLOAT32_FILTERABLE);

        let vt_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Volume VT Uniform Buffer"),
            size: std::mem::size_of::<VTUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let vol_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Volume Vol Uniform Buffer"),
            size: std::mem::size_of::<VolumeUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        // Default colormap: grayscale ramp with proportional alpha.
        let colormap = ColormapLut::new(
            device,
            "Volume Colormap",
            (0..=255u8).flat_map(|v| [v, v, v, v]).collect(),
        );

        // ── Group 1: atlas[0..=3], atlas_sampler (4), page_table (5), vt_uniforms (6), vol_uniforms (7) ──
        // All 4 atlas textures are always bound; unused ones are 1×1×1 dummies
        // (created inside VirtualTextureData). The shader's switch on atlas_id
        // never indexes them at runtime.
        use crate::visuals::virtual_texture::MAX_ATLAS_COUNT;
        let atlas_3d_entry = |binding: u32| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable },
                view_dimension: wgpu::TextureViewDimension::D3,
                multisampled: false,
            },
            count: None,
        };
        let vt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volume VT Bind Group Layout"),
            entries: &[
                atlas_3d_entry(0),
                atlas_3d_entry(1),
                atlas_3d_entry(2),
                atlas_3d_entry(3),
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(if filterable {
                        wgpu::SamplerBindingType::Filtering
                    } else {
                        wgpu::SamplerBindingType::NonFiltering
                    }),
                    count: None,
                },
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
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    // vs reads vol_min/vol_max for the box-vertex world transform.
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        assert_eq!(vt.atlas_views.len(), MAX_ATLAS_COUNT);
        let filter = if filterable { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Volume Atlas Sampler"),
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        });
        let vt_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Volume VT Bind Group"),
            layout: &vt_bgl,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[1]) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[2]) },
                wgpu::BindGroupEntry { binding: 3, resource: wgpu::BindingResource::TextureView(&vt.atlas_views[3]) },
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&atlas_sampler) },
                wgpu::BindGroupEntry { binding: 5, resource: wgpu::BindingResource::TextureView(&vt.page_table.texture_view) },
                wgpu::BindGroupEntry { binding: 6, resource: vt_uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 7, resource: vol_uniform_buffer.as_entire_binding() },
            ],
        });

        // ── Box geometry ────────────────────────────────────────────────────
        use wgpu::util::DeviceExt;
        let box_verts: Vec<VolumeVertex> = BOX_VERTICES.iter()
            .map(|p| VolumeVertex { position: *p })
            .collect();
        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Volume Box Vertex Buffer"),
            contents: bytemuck::cast_slice(&box_verts),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Volume Box Index Buffer"),
            contents: bytemuck::cast_slice(BOX_INDICES),
            usage: wgpu::BufferUsages::INDEX,
        });
        let mirrored_indices: Vec<u16> =
            BOX_INDICES.chunks_exact(3).flat_map(|t| [t[0], t[2], t[1]]).collect();
        let mirrored_index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Volume Box Index Buffer (mirrored)"),
            contents: bytemuck::cast_slice(&mirrored_indices),
            usage: wgpu::BufferUsages::INDEX,
        });

        // ── Shader and layout; pipelines are built on first use ──────────────────────────────────────────
        let shader_source = if vt.holds_colors() {
            concat!(include_str!("../shaders/volume_rgba.wgsl"), include_str!("../shaders/volume_raymarch.wgsl"))
        } else {
            concat!(include_str!("../shaders/volume_scalar.wgsl"), include_str!("../shaders/volume_raymarch.wgsl"))
        };
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Volume Ray March Shader"),
            source: wgpu::ShaderSource::Wgsl(shader_source.into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Volume Pipeline Layout"),
            bind_group_layouts: &[camera_bind_group_layout, &vt_bgl, colormap.layout()],
            push_constant_ranges: &[],
        });
        let reading_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Depth Reading Volume Pipeline Layout"),
            bind_group_layouts: &[
                camera_bind_group_layout, &vt_bgl, colormap.layout(), &depth_range_layout(device),
            ],
            push_constant_ranges: &[],
        });
        let default_name = match mode {
            VolumeRenderMode::Translucent   => "DirectVolume",
            VolumeRenderMode::Mip           => "MipVolume",
            VolumeRenderMode::Minip         => "MinipVolume",
            VolumeRenderMode::Average       => "AverageVolume",
            VolumeRenderMode::Iso           => "IsosurfaceVolume",
            VolumeRenderMode::LabelIso      => "LabelVolume",
        };

        Self {
            vt,
            colormap,
            vt_bind_group,
            vt_uniform_buffer,
            vol_uniform_buffer,
            vertex_buffer,
            index_buffer,
            mirrored_index_buffer,
            mirrored: false,
            mode,
            shader,
            pipeline_layout,
            reading_pipeline_layout,
            surface_format,
            pipelines: HashMap::new(),
            pipeline_key: ("", BlendMode::Normal, false, false),
            depth_use: DepthUse::InOrder,
            contrast_limits: (0.0, 1.0),
            relative_step_size: 1.0,
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            label_seed: 0.0,
            color_mode: ColorMode::Intensity,
            display_colors: false,
            interpolate: false,
            colormap_alpha: false,
            filterable,
            clip_planes: ClipPlanes::default(),
            frame_number: 0,
            transform: Transform::identity(),
            visible: true,
            name: default_name.to_string(),
        }
    }

    /// Choose the pipeline, and build it if it doesn't exist yet.
    fn ensure_pipeline(&mut self, device: &wgpu::Device, extras: &VolumeUniformExtras) {
        let mut depth_stencil = depth_state(self.blend_mode);
        let uses_depth = depth_stencil.depth_compare != wgpu::CompareFunction::Always;
        let with_depth = uses_depth && self.mode.has_depth();
        // Opaque volumes without a depth of their own count as being where their box ends:
        // hidden by all that's in it, and they hide nothing.
        depth_stencil.depth_write_enabled &= with_depth;
        let see_through = self.opacity < 1.0 || self.vt.holds_colors() || self.colormap_alpha;
        self.depth_use = self.mode.depth_use(self.blend_mode, see_through, self.colormap_alpha);
        let reads_depth = self.depth_use == DepthUse::Reads;
        let entry = self.mode.fragment_entry(extras, with_depth, self.depth_use);
        self.pipeline_key = (entry, self.blend_mode, self.interpolate, self.colormap_alpha);
        if self.pipelines.contains_key(&self.pipeline_key) {
            return;
        }
        let constants = [
            ("LINEAR", self.interpolate as u32 as f64),
            ("FILTERABLE", self.filterable as u32 as f64),
            ("ATLAS_COUNT", self.vt.atlas_count as f64),
            ("COLORMAP_ALPHA", self.colormap_alpha as u32 as f64),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Volume Render Pipeline"),
            layout: Some(if reads_depth { &self.reading_pipeline_layout } else { &self.pipeline_layout }),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                buffers: &[VolumeVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some(self.pipeline_key.0),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.surface_format,
                    blend: Some(blend_state(self.blend_mode)),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                strip_index_format: None,
                front_face: wgpu::FrontFace::Ccw,
                cull_mode: Some(wgpu::Face::Front),
                unclipped_depth: false,
                polygon_mode: wgpu::PolygonMode::Fill,
                conservative: false,
            },
            // What reads depth is drawn in a pass without a depth buffer.
            depth_stencil: (!reads_depth).then_some(depth_stencil),
            multisample: wgpu::MultisampleState { count: 1, mask: !0, alpha_to_coverage_enabled: false },
            multiview: None,
            cache: None,
        });
        self.pipelines.insert(self.pipeline_key, pipeline);
    }

    /// Upload all uniforms for this frame. `extras` carries the mode-specific
    /// fields; the caller passes defaults for fields its shader doesn't read.
    fn upload_uniforms(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_info: &crate::visual::CameraInfo,
        extras: VolumeUniformExtras,
    ) {
        self.colormap.upload(device, queue);
        self.ensure_pipeline(device, &extras);

        // Everything below, shader included, works in the volume's local space.
        let camera_info = &camera_info.in_local_space(&self.transform);
        // A normal camera has a left-handed (det < 0) view-projection, because
        // clip-space z points away from the viewer.
        self.mirrored = camera_info.view_proj.as_dmat4().determinant() > 0.0;

        self.frame_number += 1;
        self.vt.prepare_volume(queue, self.frame_number, camera_info);

        let vt = &self.vt;
        let lod0 = &vt.levels[0];
        let vol_min = [lod0.translation.2, lod0.translation.1, lod0.translation.0];
        let vol_max = [
            vol_min[0] + lod0.volume_size.2 as f32 * lod0.voxel_size.2,
            vol_min[1] + lod0.volume_size.1 as f32 * lod0.voxel_size.1,
            vol_min[2] + lod0.volume_size.0 as f32 * lod0.voxel_size.0,
        ];

        // VT uniforms (identical pattern to Image).
        let vt_uniforms = VTUniforms {
            atlas_cols: vt.atlas_cols,
            atlas_rows: vt.atlas_rows,
            atlas_tile_pitch_x: 1.0 / vt.atlas_cols as f32,
            atlas_tile_pitch_y: 1.0 / vt.atlas_rows as f32,
            atlas_tile_pitch_z: 1.0 / vt.atlas_layers as f32,
            lod_count: vt.levels.len().min(VT_MAX_LODS) as u32,
            contrast_min: self.contrast_limits.0 / vt.value_scale(),
            contrast_max: self.contrast_limits.1 / vt.value_scale(),
            debug_mode: extras.debug_mode,
            page_table_width: vt.page_table.width,
            target_lod: vt.cached_ideal_lod as u32,
            desired_t: vt.desired_t(),
            // Volumes apply opacity via VolumeUniforms.opacity (the raymarch
            // shader reads `vol.opacity`); this field is unused by the volume
            // shader but kept consistent.
            opacity: self.opacity,
            // Only fs_label_iso reads color_mode and label_seed; the intensity
            // modes are selected by fragment entry.
            color_mode: self.color_mode.as_u32(),
            label_seed: self.label_seed,
            display_colors: self.display_colors as u32,
            interpolate: self.interpolate as u32,
            clip_count: self.clip_planes.len() as u32,
            apron: vt.apron(),
            _pad: 0,
            lods: vt.lod_infos(),
            clip_planes: self.clip_planes.in_volume_uv(&AABB::new(vol_min.into(), vol_max.into())),
        };

        let lod0_dims = [lod0.volume_size.2, lod0.volume_size.1, lod0.volume_size.0];
        let vol_uniforms = VolumeUniforms {
            vol_min,
            relative_step_size: self.relative_step_size,
            vol_max,
            density_scale: extras.density_scale,
            camera_pos: camera_info.position.into(),
            early_exit_alpha: extras.early_exit_alpha,
            lod0_dims,
            debug_mode: extras.debug_mode,
            iso_threshold: extras.iso_threshold,
            attenuation: extras.attenuation,
            opacity: self.opacity,
            orthographic: (camera_info.projection_mode == crate::ProjectionMode::Orthographic) as u32,
            view_dir: (camera_info.target - camera_info.position).normalize_or_zero().into(),
            iso_colormap: extras.iso_colormap as u32,
            model: self.transform.matrix.to_cols_array_2d(),
        };

        queue.write_buffer(&self.vt_uniform_buffer,  0, bytemuck::cast_slice(&[vt_uniforms]));
        queue.write_buffer(&self.vol_uniform_buffer, 0, bytemuck::cast_slice(&[vol_uniforms]));
    }

    fn render(&self, render_pass: &mut RenderPass) {
        let Some(pipeline) = self.pipelines.get(&self.pipeline_key) else { return };
        let index_buffer =
            if self.mirrored { &self.mirrored_index_buffer } else { &self.index_buffer };
        render_pass.set_pipeline(pipeline);
        // @group(0) is the renderer's camera bind group, bound by Scene::render.
        render_pass.set_bind_group(1, &self.vt_bind_group, &[]);
        render_pass.set_bind_group(2, self.colormap.bind_group(), &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        render_pass.draw_indexed(0..BOX_INDICES.len() as u32, 0, 0..1);
    }

    // ── Shared API exposed via impl_common_volume_methods! on each visual ──

    pub fn set_name(&mut self, name: String) { self.name = name; }
    pub fn set_relative_step_size(&mut self, step: f32) { self.relative_step_size = step; }
    pub fn set_contrast_limits(&mut self, min: f32, max: f32) { self.contrast_limits = (min, max); }
    pub fn set_blend_mode(&mut self, mode: BlendMode) { self.blend_mode = mode; }
    pub fn blend_mode(&self) -> BlendMode { self.blend_mode }
    pub fn set_opacity(&mut self, opacity: f32) { self.opacity = opacity.clamp(0.0, 1.0); }
    pub fn opacity(&self) -> f32 { self.opacity }
    pub fn set_label_seed(&mut self, seed: f32) { self.label_seed = seed; }

    /// Upload a 256-entry RGBA colormap (1024 bytes, values 0–255).
    /// An empty or wrong-length slice resets to the default grayscale.
    pub fn set_colormap(&mut self, rgba: &[u8]) {
        self.colormap.set_ramp(rgba);
    }

    /// See [`crate::Image::set_label_table`]. Only affects `LabelVolume`.
    pub fn set_label_table(&mut self, rgba: &[u8]) {
        self.colormap.set_table(rgba);
        self.color_mode = ColorMode::LabelTable;
    }
    /// See [`crate::Image::set_display_colors`].
    pub fn set_display_colors(&mut self, enabled: bool) { self.display_colors = enabled; }
    /// Whether the colormap's alpha counts in projections and isosurfaces, which are
    /// opaque by default. A MIP is then drawn around what's inside it, like a translucent
    /// volume. Doesn't affect volumes that hold colors, nor translucent ones.
    pub fn set_colormap_alpha(&mut self, enabled: bool) { self.colormap_alpha = enabled; }
    /// See [`crate::Image::set_interpolation`].
    pub fn set_interpolation(&mut self, linear: bool) { self.interpolate = linear; }
    /// See [`crate::Image::set_clip_planes`].
    pub fn set_clip_planes(&mut self, planes: ClipPlanes) { self.clip_planes = planes; }
    /// See [`crate::Image::set_max_tiles_per_frame`].
    pub fn set_max_tiles_per_frame(&mut self, tiles: usize) {
        self.vt.max_tiles_per_frame = tiles.max(1);
    }

    pub fn atlas_format(&self) -> wgpu::TextureFormat { self.vt.atlas_format }
    pub fn set_lod_bias(&mut self, bias: f32) { self.vt.lod_bias = bias; }
    pub fn get_stats(&self) -> (usize, usize) {
        (self.vt.slot_map.len(), self.vt.visible_tile_keys.len())
    }
    pub fn pending_chunks(&self) -> Option<PendingChunks> {
        Some(self.vt.pending_chunks.clone())
    }
    pub fn wanted_handle(&self) -> crate::visuals::virtual_texture::Wanted {
        self.vt.wanted.clone()
    }
    pub fn stats(&self) -> crate::visuals::virtual_texture::PrepareStats {
        self.vt.stats.clone()
    }
    pub fn clear_atlas(&mut self, queue: &wgpu::Queue) { self.vt.clear_atlas(queue); }
    pub fn set_desired_timepoint(&mut self, t: u32) { self.vt.set_desired_timepoint(t); }
    pub fn set_prefetch(&mut self, lookahead: u32, t_count: u32) {
        self.vt.set_prefetch(lookahead, t_count);
    }
    pub fn desired_t(&self) -> u32 { self.vt.desired_t() }
    pub fn current_t_load_status(&self) -> (usize, usize) { self.vt.current_t_load_status() }
    pub fn visible_spatial_keys(&self) -> Vec<crate::visuals::gpu_structs::TileKey> {
        self.vt.visible_tile_keys.iter().copied().collect()
    }
}

// ── Macros: identical Visual trait impl + common API for each volume type ───

/// Implements the `Visual` trait by delegating to `self.core`. The `$extras`
/// closure pulls the mode-specific fields off the wrapping type.
macro_rules! impl_volume_visual {
    ($ty:ty, |$me:ident| $extras:expr) => {
        impl Visual for $ty {
            fn prepare(
                &mut self,
                device: &wgpu::Device,
                queue: &wgpu::Queue,
                camera_info: &crate::visual::CameraInfo,
            ) {
                let $me: &$ty = self;
                let extras = $extras;
                self.core.upload_uniforms(device, queue, camera_info, extras);
            }
            fn render(&self, render_pass: &mut RenderPass) { self.core.render(render_pass); }
            fn set_transform(&mut self, transform: Transform) { self.core.transform = transform; }
            fn transform(&self) -> &Transform { &self.core.transform }
            fn is_visible(&self) -> bool { self.core.visible }
            fn set_visible(&mut self, visible: bool) { self.core.visible = visible; }
            fn set_blend_mode(&mut self, mode: BlendMode) { self.core.set_blend_mode(mode); }
            fn blend_mode(&self) -> BlendMode { self.core.blend_mode() }
            fn depth_use(&self) -> DepthUse { self.core.depth_use }
            fn set_opacity(&mut self, opacity: f32) { self.core.set_opacity(opacity); }
            fn opacity(&self) -> f32 { self.core.opacity() }
            fn name(&self) -> &str { &self.core.name }
        }
    };
}

/// Forwards the shared setter/getter API from the wrapping type to its `core` field.
macro_rules! impl_common_volume_methods {
    ($ty:ty) => {
        impl $ty {
            pub fn set_name(&mut self, name: String) { self.core.set_name(name); }
            pub fn set_relative_step_size(&mut self, step: f32) { self.core.set_relative_step_size(step); }
            pub fn set_contrast_limits(&mut self, min: f32, max: f32) { self.core.set_contrast_limits(min, max); }
            pub fn set_colormap(&mut self, rgba: &[u8]) { self.core.set_colormap(rgba); }
            pub fn set_display_colors(&mut self, enabled: bool) { self.core.set_display_colors(enabled); }
            pub fn set_colormap_alpha(&mut self, enabled: bool) { self.core.set_colormap_alpha(enabled); }
            pub fn set_interpolation(&mut self, linear: bool) { self.core.set_interpolation(linear); }
            pub fn set_clip_planes(&mut self, planes: ClipPlanes) { self.core.set_clip_planes(planes); }
            pub fn set_max_tiles_per_frame(&mut self, tiles: usize) { self.core.set_max_tiles_per_frame(tiles); }
            /// See [`crate::Image::atlas_format`].
            pub fn atlas_format(&self) -> wgpu::TextureFormat { self.core.atlas_format() }
            pub fn set_lod_bias(&mut self, bias: f32) { self.core.set_lod_bias(bias); }
            pub fn get_stats(&self) -> (usize, usize) { self.core.get_stats() }
            pub fn pending_chunks(&self) -> Option<PendingChunks> { self.core.pending_chunks() }
            pub fn wanted_handle(&self) -> crate::visuals::virtual_texture::Wanted { self.core.wanted_handle() }
            pub fn stats(&self) -> crate::visuals::virtual_texture::PrepareStats { self.core.stats() }
            pub fn clear_atlas(&mut self, queue: &wgpu::Queue) { self.core.clear_atlas(queue); }
            pub fn set_desired_timepoint(&mut self, t: u32) { self.core.set_desired_timepoint(t); }
            pub fn set_prefetch(&mut self, lookahead: u32, t_count: u32) { self.core.set_prefetch(lookahead, t_count); }
            pub fn desired_t(&self) -> u32 { self.core.desired_t() }
            pub fn current_t_load_status(&self) -> (usize, usize) { self.core.current_t_load_status() }
            pub fn visible_spatial_keys(&self) -> Vec<crate::visuals::gpu_structs::TileKey> {
                self.core.visible_spatial_keys()
            }
        }
    };
}

// ── Concrete volume visual types ────────────────────────────────────────────

/// Direct volume rendering with front-to-back alpha compositing (Beer-Lambert).
/// napari's `Image.rendering = "translucent"` equivalent.
pub struct DirectVolume {
    core: VolumeCore,
    density_scale: f32,
    early_exit_alpha: f32,
    debug_mode: u32,
}

impl DirectVolume {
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

    /// Like `new`, choosing the atlas voxel format; see [`crate::Image::with_format`].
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
        let core = VolumeCore::new(
            device, surface_format, camera_bind_group_layout,
            lod_levels, max_tiles, atlas_count, atlas_format, VolumeRenderMode::Translucent,
        );
        // 0.90 (vs the classic 0.95): terminate once the ray is 90% opaque.
        // The last 10% of transmittance contributes negligibly to the final
        // pixel, so this trims tail steps in dense regions for ~no visible
        // change. Tunable per-visual via set_early_exit_alpha.
        Self { core, density_scale: 0.01, early_exit_alpha: 0.90, debug_mode: 0 }
    }

    /// Per-step extinction multiplier. Higher = denser/more opaque volume.
    pub fn set_density_scale(&mut self, scale: f32) { self.density_scale = scale; }

    /// Front-to-back accumulation cutoff. Default 0.95.
    pub fn set_early_exit_alpha(&mut self, alpha: f32) {
        self.early_exit_alpha = alpha.clamp(0.0, 1.0);
    }

    /// Enable LOD tinting + tile wireframes (mode 1). False restores normal DVR.
    pub fn set_debug_mode(&mut self, enabled: bool) {
        self.debug_mode = if enabled { 1 } else { 0 };
    }
    /// Bypass page table and sample raw atlas (mode 2). False restores normal DVR.
    pub fn set_atlas_debug_mode(&mut self, enabled: bool) {
        self.debug_mode = if enabled { 2 } else { 0 };
    }
    /// Step-count heatmap (mode 3). False restores normal DVR.
    pub fn set_step_debug_mode(&mut self, enabled: bool) {
        self.debug_mode = if enabled { 3 } else { 0 };
    }
}

impl_common_volume_methods!(DirectVolume);
impl_volume_visual!(DirectVolume, |me| VolumeUniformExtras {
    density_scale: me.density_scale,
    early_exit_alpha: me.early_exit_alpha,
    debug_mode: me.debug_mode,
    ..VolumeUniformExtras::default()
});

// ────────────────────────────────────────────────────────────────────────────

/// Maximum Intensity Projection. With `attenuation == 0` this is plain MIP;
/// with `attenuation > 0` each sample is scaled by `exp(-attenuation * sumval)`
/// where `sumval` is the running normalised density along the ray — weighting
/// near-camera regions more heavily ("attenuated MIP" in napari).
pub struct MipVolume {
    core: VolumeCore,
    attenuation: f32,
}

impl MipVolume {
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

    /// Like `new`, choosing the atlas voxel format; see [`crate::Image::with_format`].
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
        let core = VolumeCore::new(
            device, surface_format, camera_bind_group_layout,
            lod_levels, max_tiles, atlas_count, atlas_format, VolumeRenderMode::Mip,
        );
        Self { core, attenuation: 0.0 }
    }

    /// Falloff coefficient per accumulated normalised density.
    /// 0.0 = plain MIP. Larger = stronger near-camera emphasis.
    pub fn set_attenuation(&mut self, attenuation: f32) {
        self.attenuation = attenuation.max(0.0);
    }
}

impl_common_volume_methods!(MipVolume);
impl_volume_visual!(MipVolume, |me| VolumeUniformExtras {
    attenuation: me.attenuation,
    ..VolumeUniformExtras::default()
});

// ────────────────────────────────────────────────────────────────────────────

/// Minimum Intensity Projection.
pub struct MinipVolume { core: VolumeCore }

impl MinipVolume {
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

    /// Like `new`, choosing the atlas voxel format; see [`crate::Image::with_format`].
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
        let core = VolumeCore::new(
            device, surface_format, camera_bind_group_layout,
            lod_levels, max_tiles, atlas_count, atlas_format, VolumeRenderMode::Minip,
        );
        Self { core }
    }
}

impl_common_volume_methods!(MinipVolume);
impl_volume_visual!(MinipVolume, |_me| VolumeUniformExtras::default());

// ────────────────────────────────────────────────────────────────────────────

/// Mean intensity along the ray.
pub struct AverageVolume { core: VolumeCore }

impl AverageVolume {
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

    /// Like `new`, choosing the atlas voxel format; see [`crate::Image::with_format`].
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
        let core = VolumeCore::new(
            device, surface_format, camera_bind_group_layout,
            lod_levels, max_tiles, atlas_count, atlas_format, VolumeRenderMode::Average,
        );
        Self { core }
    }
}

impl_common_volume_methods!(AverageVolume);
impl_volume_visual!(AverageVolume, |_me| VolumeUniformExtras::default());

// ────────────────────────────────────────────────────────────────────────────

/// First-hit isosurface raymarching with Phong shading.
/// `iso_threshold` is in contrast-normalised raw-data units, 0..1.
pub struct IsosurfaceVolume {
    core: VolumeCore,
    iso_threshold: f32,
    use_colormap: bool,
}

impl IsosurfaceVolume {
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

    /// Like `new`, choosing the atlas voxel format; see [`crate::Image::with_format`].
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
        let core = VolumeCore::new(
            device, surface_format, camera_bind_group_layout,
            lod_levels, max_tiles, atlas_count, atlas_format, VolumeRenderMode::Iso,
        );
        Self { core, iso_threshold: 0.5, use_colormap: false }
    }

    pub fn set_iso_threshold(&mut self, threshold: f32) {
        self.iso_threshold = threshold.clamp(0.0, 1.0);
    }

    /// Color the surface by its value through the colormap, instead of white.
    pub fn set_use_colormap(&mut self, enabled: bool) {
        self.use_colormap = enabled;
    }
}

impl_common_volume_methods!(IsosurfaceVolume);
impl_volume_visual!(IsosurfaceVolume, |me| VolumeUniformExtras {
    iso_threshold: me.iso_threshold,
    iso_colormap: me.use_colormap,
    ..VolumeUniformExtras::default()
});

// ────────────────────────────────────────────────────────────────────────────

/// 3D segmentation-mask visual: first-hit isosurface of "any nonzero label",
/// shaded via the label's binary-mask surface and colored by hashing its
/// integer ID into a categorical palette (napari's 3D-labels behavior). Label
/// tiles are packed raw-magnitude (see the label bindings), never normalized.
pub struct LabelVolume {
    core: VolumeCore,
}

impl LabelVolume {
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

    /// Like `new`, choosing the atlas voxel format; see [`crate::Image::with_format`].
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
        let mut core = VolumeCore::new(
            device, surface_format, camera_bind_group_layout,
            lod_levels, max_tiles, atlas_count, atlas_format, VolumeRenderMode::LabelIso,
        );
        core.set_colormap(&crate::visuals::label_colors::categorical_colormap());
        Self { core }
    }

    /// Reshuffle the label→color mapping (napari "shuffle colors").
    pub fn set_label_seed(&mut self, seed: f32) { self.core.set_label_seed(seed); }

    /// Color labels by exact lookup; see [`crate::Image::set_label_table`].
    pub fn set_label_table(&mut self, rgba: &[u8]) { self.core.set_label_table(rgba); }
}

impl_common_volume_methods!(LabelVolume);
impl_volume_visual!(LabelVolume, |_me| VolumeUniformExtras::default());

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    /// Safari 26 refuses a pipeline that sets an override its entry point doesn't use.
    #[test]
    fn every_entry_point_uses_every_override() {
        let source: String = include_str!("../shaders/volume_raymarch.wgsl")
            .lines()
            .map(|line| line.split("//").next().unwrap().to_owned() + "\n")
            .collect();
        let words = |text: &str| -> HashSet<String> {
            text.split(|c: char| !c.is_alphanumeric() && c != '_').map(str::to_owned).collect()
        };
        let overrides: Vec<&str> =
            source.split("\noverride ").skip(1).map(|rest| rest.split(':').next().unwrap()).collect();
        assert_eq!(overrides.len(), 4);
        let functions: HashMap<&str, HashSet<String>> = source
            .split("\nfn ")
            .skip(1)
            .map(|rest| (rest.split('(').next().unwrap(), words(rest.split("\n}").next().unwrap())))
            .collect();

        let entries: Vec<&str> = functions.keys().copied().filter(|name| name.starts_with("fs_")).collect();
        assert!(entries.len() > 10);
        for entry in entries {
            let (mut used, mut reached, mut next) = (HashSet::new(), HashSet::new(), vec![entry]);
            while let Some(name) = next.pop() {
                if !reached.insert(name) { continue; }
                used.extend(&functions[name]);
                next.extend(functions.keys().filter(|other| functions[name].contains(**other)));
            }
            for name in &overrides {
                assert!(used.contains(&name.to_string()), "{entry} doesn't use {name}");
            }
        }
    }
}
