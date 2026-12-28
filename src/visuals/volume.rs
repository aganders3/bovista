// Force recompilation when any shader file changes.
const _SHADER_HASH: &str = env!("SHADER_HASH");

use crate::visual::{BlendMode, ColorMode, DepthUse, Transform, Visual};
use crate::visuals::colormap::ColormapLut;
use crate::visuals::virtual_texture::{LodLevelConfig, PendingChunks, VirtualTextureData};
use crate::visuals::gpu_structs::{blend_state, depth_range_layout, depth_state, ClipPlanes, VolumeVertex, VolumeUniforms, VTUniforms};
use std::collections::HashMap;
use wgpu::RenderPass;

// ── What a volume looks like ─────────────────────────────────────────────────

/// How a [`Volume`] is drawn, with the settings that has. Values out of range count as
/// the nearest that isn't.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum VolumeRendering {
    /// Front-to-back alpha compositing (Beer-Lambert).
    Translucent {
        /// Opacity per world unit, for the colormap's alpha. Higher is denser.
        density_scale: f32,
        /// Opacity (0..1) at which rays stop. Lower is faster, but can show as rings in
        /// smooth data.
        early_exit_alpha: f32,
        debug: Option<VolumeDebug>,
    },
    /// Maximum intensity projection.
    Mip {
        /// 0 for a plain MIP. If it's more, each sample is scaled by `exp(-attenuation * sum)`,
        /// where `sum` is that of the normalised values before it, so that what's near the
        /// camera stands out ("attenuated MIP" in napari).
        attenuation: f32,
        /// Whether the colormap's alpha counts. If not, the projection is opaque. If it
        /// does, it's drawn around what's inside the volume, like a translucent one.
        /// Volumes that hold colors have alpha of their own instead.
        colormap_alpha: bool,
    },
    /// Minimum intensity projection.
    Minip {
        /// Whether the colormap's alpha counts. If not, the projection is opaque.
        colormap_alpha: bool,
    },
    /// Mean intensity along the ray.
    Average {
        /// Whether the colormap's alpha counts. If not, the projection is opaque.
        colormap_alpha: bool,
    },
    /// The first surface that rays hit, with Phong shading.
    Iso {
        /// Where the surface is, from 0 to 1 within the contrast limits.
        threshold: f32,
        color: SurfaceColor,
    },
}

/// The color of an isosurface. Volumes that hold colors use those instead.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum SurfaceColor {
    /// The same everywhere: red, green and blue from 0 to 1, taken like those of a
    /// colormap (see [`crate::Image::set_display_colors`]).
    Solid([f32; 3]),
    /// That of its value in the colormap, but opaque.
    Colormap,
    /// The same, as opaque as the colormap says.
    ColormapAlpha,
}

impl SurfaceColor {
    pub const WHITE: Self = Self::Solid([1.0; 3]);
}

impl Default for SurfaceColor {
    fn default() -> Self { Self::WHITE }
}

/// What a translucent volume shows instead, to see how it's drawn.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum VolumeDebug {
    /// Tiles have a wireframe, and a tint for their level of detail.
    LodTint = 1,
    /// The atlas as it is, without the page table.
    Atlas = 2,
    /// How many steps each ray takes.
    Steps = 3,
}

impl VolumeRendering {
    pub const DEFAULT_DENSITY_SCALE: f32 = 0.01;
    /// The last 10% of opacity makes no difference to speak of, but takes many steps in
    /// dense regions.
    pub const DEFAULT_EARLY_EXIT_ALPHA: f32 = 0.9;
    pub const DEFAULT_ISO_THRESHOLD: f32 = 0.5;
}

impl Default for VolumeRendering {
    fn default() -> Self { Self::Mip { attenuation: 0.0, colormap_alpha: false } }
}

/// What the rays do.
#[derive(Copy, Clone, Debug, PartialEq)]
enum RayMode {
    Image(VolumeRendering),
    /// First-hit isosurface of a segmentation, colored per label.
    Labels,
}

impl RayMode {
    /// Whether rays show one place in the volume, which then has a depth.
    fn has_depth(self) -> bool {
        !matches!(self, Self::Image(VolumeRendering::Translucent { .. } | VolumeRendering::Average { .. }))
    }

    /// Whether the colormap's alpha counts, for modes where it doesn't always.
    fn colormap_alpha(self) -> bool {
        use VolumeRendering::*;
        match self {
            Self::Image(Mip { colormap_alpha, .. } | Minip { colormap_alpha } | Average { colormap_alpha }) => {
                colormap_alpha
            }
            Self::Image(Iso { color, .. }) => color == SurfaceColor::ColormapAlpha,
            Self::Image(Translucent { .. }) | Self::Labels => false,
        }
    }

    /// What to do with depth. The other modes could stop at what's in front of them
    /// too, but they paint opaque pixels: all that's in the volume would get lost
    /// behind the slightest noise.
    /// Unless the colormap's alpha counts.
    fn depth_use(self, blend_mode: BlendMode, see_through: bool) -> DepthUse {
        match blend_mode {
            BlendMode::Normal
                if matches!(self, Self::Image(VolumeRendering::Mip { colormap_alpha: true, .. })) =>
            {
                DepthUse::Reads
            }
            BlendMode::Normal | BlendMode::Additive if !self.has_depth() => DepthUse::Reads,
            BlendMode::Normal | BlendMode::Opaque if self.has_depth() => {
                DepthUse::Writes { see_through: see_through && blend_mode == BlendMode::Normal }
            }
            _ => DepthUse::InOrder,
        }
    }

    /// The name of the fragment entry point, in two parts. Extras and depth only get a
    /// pipeline of their own because they slow down the others.
    fn fragment_entry(self, with_depth: bool, depth_use: DepthUse) -> (&'static str, &'static str) {
        use VolumeRendering::*;
        let mode = match self {
            Self::Image(Translucent { debug: Some(_), .. }) => "fs_translucent_debug",
            Self::Image(Translucent { .. }) => "fs_translucent",
            Self::Image(Mip { attenuation, .. }) if attenuation > 0.0 => "fs_attenuated_mip",
            Self::Image(Mip { .. }) => "fs_mip",
            Self::Image(Minip { .. }) => "fs_minip",
            Self::Image(Average { .. }) => "fs_average",
            Self::Image(Iso { .. }) => "fs_iso",
            Self::Labels => "fs_label_iso",
        };
        let depth = match depth_use {
            DepthUse::Reads => "_between",
            _ if with_depth => "_depth",
            _ => "",
        };
        (mode, depth)
    }
}

/// Fragment entry point, blend mode, whether to interpolate, and whether the colormap's
/// alpha counts.
type PipelineKey = ((&'static str, &'static str), BlendMode, bool, bool);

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

/// What [`Volume`] and [`LabelVolume`] have in common, which is nearly all of it. They
/// aren't one type since labels are stored in the atlas in another way.
///
/// TODO: real cross-visual sharing (4-up orthogonal slices +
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
    mode: RayMode,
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
        mode: RayMode,
    ) -> Self {
        let is_labels = mode == RayMode::Labels;
        let atlas_format = if is_labels {
            crate::visuals::labels::label_format(atlas_format)
        } else {
            VirtualTextureData::supported_format(device, atlas_format)
        };
        let vt = VirtualTextureData::for_volume(
            device, lod_levels, max_tiles, atlas_count, atlas_format,
            // Labels are never blended.
            !is_labels,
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
            concat!(
                include_str!("../shaders/vt_common.wgsl"),
                include_str!("../shaders/volume_rgba.wgsl"),
                include_str!("../shaders/volume_raymarch.wgsl"),
            )
        } else {
            concat!(
                include_str!("../shaders/vt_common.wgsl"),
                include_str!("../shaders/volume_scalar.wgsl"),
                include_str!("../shaders/volume_raymarch.wgsl"),
            )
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
            pipeline_key: (("", ""), BlendMode::Normal, false, false),
            depth_use: DepthUse::InOrder,
            contrast_limits: (0.0, 1.0),
            relative_step_size: 1.0,
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            label_seed: 0.0,
            color_mode: ColorMode::Intensity,
            display_colors: false,
            interpolate: false,
            filterable,
            clip_planes: ClipPlanes::default(),
            frame_number: 0,
            transform: Transform::identity(),
            visible: true,
            name: if is_labels { "LabelVolume" } else { "Volume" }.to_string(),
        }
    }

    /// Choose the pipeline, and build it if it doesn't exist yet.
    fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        let mut depth_stencil = depth_state(self.blend_mode);
        let uses_depth = depth_stencil.depth_compare != wgpu::CompareFunction::Always;
        let with_depth = uses_depth && self.mode.has_depth();
        // Opaque volumes without a depth of their own count as being where their box ends:
        // hidden by all that's in it, and they hide nothing.
        depth_stencil.depth_write_enabled &= with_depth;
        let colormap_alpha = self.mode.colormap_alpha();
        let see_through = self.opacity < 1.0 || self.vt.holds_colors() || colormap_alpha;
        self.depth_use = self.mode.depth_use(self.blend_mode, see_through);
        let reads_depth = self.depth_use == DepthUse::Reads;
        let entry = self.mode.fragment_entry(with_depth, self.depth_use);
        self.pipeline_key = (entry, self.blend_mode, self.interpolate, colormap_alpha);
        if self.pipelines.contains_key(&self.pipeline_key) {
            return;
        }
        let entry = format!("{}{}", entry.0, entry.1);
        let constants = [
            ("LINEAR", self.interpolate as u32 as f64),
            ("FILTERABLE", self.filterable as u32 as f64),
            ("ATLAS_COUNT", self.vt.atlas_count as f64),
            ("COLORMAP_ALPHA", colormap_alpha as u32 as f64),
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
                entry_point: Some(&entry),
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

    fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        camera_info: &crate::visual::CameraInfo,
    ) {
        self.colormap.upload(device, queue);
        self.ensure_pipeline(device);

        // Everything below, shader included, works in the volume's local space.
        let camera_info = &camera_info.in_local_space(&self.transform);
        // A normal camera has a left-handed (det < 0) view-projection, because
        // clip-space z points away from the viewer.
        self.mirrored = camera_info.view_proj.as_dmat4().determinant() > 0.0;

        self.frame_number += 1;
        self.vt.prepare_volume(queue, self.frame_number, camera_info);

        let vt = &self.vt;
        let vol_aabb = vt.volume_aabb();
        let vt_uniforms = VTUniforms {
            contrast_min: self.contrast_limits.0 / vt.value_scale(),
            contrast_max: self.contrast_limits.1 / vt.value_scale(),
            // Only fs_label_iso reads color_mode and label_seed; the intensity
            // modes are selected by fragment entry.
            color_mode: self.color_mode.as_u32(),
            label_seed: self.label_seed,
            display_colors: self.display_colors as u32,
            clip_count: self.clip_planes.len() as u32,
            clip_planes: self.clip_planes.in_volume_uv(&vol_aabb),
            ..vt.uniforms()
        };

        let (depth, height, width) = vt.levels[0].volume_size;
        let mut vol_uniforms = VolumeUniforms {
            vol_min: vol_aabb.min.into(),
            relative_step_size: self.relative_step_size,
            vol_max: vol_aabb.max.into(),
            density_scale: 0.0,
            camera_pos: camera_info.position.into(),
            early_exit_alpha: 0.0,
            lod0_dims: [width, height, depth],
            debug_mode: 0,
            iso_threshold: 0.0,
            attenuation: 0.0,
            opacity: self.opacity,
            orthographic: (camera_info.projection_mode == crate::ProjectionMode::Orthographic) as u32,
            view_dir: (camera_info.target - camera_info.position).normalize_or_zero().into(),
            iso_colormap: 0,
            iso_color: [0.0; 4],
            model: self.transform.matrix.to_cols_array_2d(),
        };
        // The shader for a mode only reads the settings of that one.
        match self.mode {
            RayMode::Image(VolumeRendering::Translucent { density_scale, early_exit_alpha, debug }) => {
                vol_uniforms.density_scale = density_scale.max(0.0);
                vol_uniforms.early_exit_alpha = early_exit_alpha.clamp(0.0, 1.0);
                vol_uniforms.debug_mode = debug.map_or(0, |debug| debug as u32);
            }
            RayMode::Image(VolumeRendering::Mip { attenuation, .. }) => {
                vol_uniforms.attenuation = attenuation.max(0.0);
            }
            RayMode::Image(VolumeRendering::Iso { threshold, color }) => {
                vol_uniforms.iso_threshold = threshold.clamp(0.0, 1.0);
                match color {
                    SurfaceColor::Solid(rgb) => {
                        let [red, green, blue] = rgb.map(|channel| channel.clamp(0.0, 1.0));
                        vol_uniforms.iso_color = [red, green, blue, 1.0];
                    }
                    SurfaceColor::Colormap | SurfaceColor::ColormapAlpha => vol_uniforms.iso_colormap = 1,
                }
            }
            RayMode::Image(VolumeRendering::Minip { .. } | VolumeRendering::Average { .. }) | RayMode::Labels => {}
        }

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

/// Implements the `Visual` trait by delegating to `self.core`.
macro_rules! impl_volume_visual {
    ($ty:ty) => {
        impl Visual for $ty {
            fn prepare(
                &mut self,
                device: &wgpu::Device,
                queue: &wgpu::Queue,
                camera_info: &crate::visual::CameraInfo,
            ) {
                self.core.prepare(device, queue, camera_info);
            }
            fn stop_loading(&mut self) { self.core.vt.stop_loading(); }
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

/// The constructors of a volume type, given its initial mode.
macro_rules! volume_constructors {
    ($ty:ident, $mode:expr) => {
        impl $ty {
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
                    lod_levels, max_tiles, atlas_count, atlas_format, $mode,
                );
                Self { core }
            }
        }
    };
}

// ── Concrete volume visual types ────────────────────────────────────────────

/// Ray marching through a volume. Its [`VolumeRendering`] says what that looks like, a
/// maximum intensity projection at first.
pub struct Volume {
    core: VolumeCore,
}

volume_constructors!(Volume, RayMode::Image(VolumeRendering::default()));

impl Volume {
    /// Tiles stay loaded. The settings of the rendering it had before are gone.
    pub fn set_rendering(&mut self, rendering: VolumeRendering) {
        self.core.mode = RayMode::Image(rendering);
    }
}

impl_common_volume_methods!(Volume);
impl_volume_visual!(Volume);

// ────────────────────────────────────────────────────────────────────────────

/// 3D segmentation-mask visual: first-hit isosurface of "any nonzero label",
/// shaded via the label's binary-mask surface and colored by hashing its
/// integer ID into a categorical palette (napari's 3D-labels behavior). Label
/// tiles are packed raw-magnitude (see the label bindings), never normalized.
pub struct LabelVolume {
    core: VolumeCore,
}

volume_constructors!(LabelVolume, RayMode::Labels);

impl LabelVolume {
    /// Reshuffle the label→color mapping (napari "shuffle colors").
    pub fn set_label_seed(&mut self, seed: f32) { self.core.set_label_seed(seed); }

    /// Color labels by exact lookup; see [`crate::Image::set_label_table`].
    pub fn set_label_table(&mut self, rgba: &[u8]) { self.core.set_label_table(rgba); }
}

impl_common_volume_methods!(LabelVolume);
impl_volume_visual!(LabelVolume);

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
