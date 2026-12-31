use crate::packing::VoxelKind;
use crate::renderer::Renderer;
use crate::visual::{Base, BlendMode, CameraInfo, DepthUse, Style, Styled, Visual};
use crate::transparency::{with_parts, Drawing, Part, Transparency};
use crate::visuals::gpu_structs::{VolumeUniforms, VolumeVertex, VTUniforms};
use crate::visuals::tiled::{
    uniform_buffer, wrap_tiled, AtlasOptions, LabelColors, Tiled, TiledState, UNIFORM_BINDING,
};
use crate::visuals::virtual_texture::LodLevelConfig;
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

    /// Whether there can be more surfaces behind the first.
    fn has_inner_surfaces(self) -> bool {
        matches!(self, Self::Image(VolumeRendering::Iso { .. }) | Self::Labels)
    }

    /// What to do with depth. The other modes could stop at what's in front of them
    /// too, but they paint opaque pixels: all that's in the volume would get lost
    /// behind the slightest noise. Unless the colormap's alpha counts.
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
            _ => DepthUse::InOrder { tests_depth: blend_mode.tests_depth() },
        }
    }

    /// The name of the fragment entry point, without what comes after it. Extras only get
    /// one of their own because they slow down the others, and so does depth.
    fn fragment_entry(self) -> &'static str {
        use VolumeRendering::*;
        match self {
            Self::Image(Translucent { debug: Some(_), .. }) => "fs_translucent_debug",
            Self::Image(Translucent { .. }) => "fs_translucent",
            Self::Image(Mip { attenuation, .. }) if attenuation > 0.0 => "fs_attenuated_mip",
            Self::Image(Mip { .. }) => "fs_mip",
            Self::Image(Minip { .. }) => "fs_minip",
            Self::Image(Average { .. }) => "fs_average",
            Self::Image(Iso { .. }) | Self::Labels => "fs_iso",
        }
    }
}

/// What a pipeline of a volume is for.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
enum RayDrawing {
    /// All of it between two depths, in a pass without a depth buffer.
    Between(BlendMode),
    /// All of it. Opaque volumes without a depth of their own count as being where their box
    /// ends: hidden by all that's in it, and they hide nothing.
    Whole { mode: BlendMode, with_depth: bool },
    /// The next surface behind the depth in bind group 3, as a [`Part::Peeled`] with those
    /// that are opaque too.
    NextSurface,
}

impl RayDrawing {
    fn drawing(self) -> Drawing {
        match self {
            Self::Between(mode) | Self::Whole { mode, .. } => Drawing::Whole(mode),
            Self::NextSurface => Drawing::Part(Part::Peeled),
        }
    }

    /// The end of the name of the fragment entry point.
    fn suffix(self) -> &'static str {
        match self {
            Self::Between(_) => "_between",
            Self::Whole { with_depth: true, .. } => "_depth",
            Self::Whole { .. } | Self::NextSurface => self.drawing().suffix(),
        }
    }

    fn depth_stencil(self) -> Option<wgpu::DepthStencilState> {
        let mut state = self.drawing().depth_state();
        match self {
            Self::Between(_) => return None,
            Self::Whole { with_depth, .. } => state.depth_write_enabled &= with_depth,
            Self::NextSurface => {}
        }
        Some(state)
    }
}

/// Everything that pipelines of a volume differ in.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
struct PipelineKey {
    /// The name of the fragment entry point, up to what `drawing` adds.
    entry: &'static str,
    drawing: RayDrawing,
    interpolate: bool,
    colormap_alpha: bool,
}

// ── Box geometry shared by all volume types ─────────────────────────────────

/// Unit-cube vertices (positions only).
#[rustfmt::skip]
pub(crate) const BOX_VERTICES: &[[f32; 3]] = &[
    [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0], [0.0, 1.0, 1.0],
];

/// 12 triangles (36 indices), CW winding viewed from outside (inward-wound).
/// Combined with `cull_mode: Back`, this renders only the far/exit faces, which are
/// also in view when the camera is in the box.
#[rustfmt::skip]
pub(crate) const BOX_INDICES: &[u16] = &[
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
struct VolumeCore {
    base: Base,
    style: Style,
    tiled: TiledState,

    // @group(1): atlas + page_table + vt_uniforms + vol_uniforms + clip_region.
    // @group(2): colormap + colormap sampler. @group(0) is the camera bind
    // group set once per pass by the renderer.
    vt_bind_group_layout: wgpu::BindGroupLayout,
    atlas_sampler: wgpu::Sampler,
    vt_bind_group: Option<wgpu::BindGroup>,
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
    surface_format: wgpu::TextureFormat,
    pipelines: HashMap<PipelineKey, wgpu::RenderPipeline>,
    pipeline_key: PipelineKey,
    depth_use: DepthUse,

    relative_step_size: f32,
    /// Whether the device can blend voxels of the atlas's format when sampling.
    filterable: bool,
}

impl VolumeCore {
    fn new(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, atlas: AtlasOptions, mode: RayMode) -> Result<Self, String> {
        let device = renderer.device();
        let is_labels = mode == RayMode::Labels;
        // Grayscale with proportional alpha
        let gray = (0..=255u8).flat_map(|v| [v, v, v, v]).collect();
        let tiled = TiledState::new(device, lod_levels, atlas, is_labels, true, gray)?;
        let filterable = tiled.vt.atlas_format() != wgpu::TextureFormat::R32Float
            || device.features().contains(wgpu::Features::FLOAT32_FILTERABLE);

        let vt_uniform_buffer = uniform_buffer::<VTUniforms>(device, "Volume VT Uniform Buffer");
        let vol_uniform_buffer = uniform_buffer::<VolumeUniforms>(device, "Volume Vol Uniform Buffer");

        // ── Group 1: what all tiled visuals have, atlas_sampler (4) and vol_uniforms (7) ──
        let mut layout_entries = tiled.layout_entries(filterable);
        layout_entries.extend([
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
                binding: 7,
                // vs reads vol_min/vol_max for the box-vertex world transform.
                visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                ty: UNIFORM_BINDING,
                count: None,
            },
        ]);
        let vt_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Volume VT Bind Group Layout"),
            entries: &layout_entries,
        });
        let filter = if filterable { wgpu::FilterMode::Linear } else { wgpu::FilterMode::Nearest };
        let atlas_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Volume Atlas Sampler"),
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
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
        let voxels = match tiled.vt.kind() {
            VoxelKind::Values => {
                concat!(include_str!("../shaders/volume_values.wgsl"), include_str!("../shaders/volume_scalar.wgsl"))
            }
            VoxelKind::Colors => {
                concat!(include_str!("../shaders/volume_values.wgsl"), include_str!("../shaders/volume_rgba.wgsl"))
            }
            VoxelKind::Ids => include_str!("../shaders/volume_labels.wgsl"),
        };
        let shader_source = [
            include_str!("../shaders/clip_span.wgsl"),
            include_str!("../shaders/vt_common.wgsl"),
            voxels,
            include_str!("../shaders/volume_raymarch.wgsl"),
        ]
        .concat();
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Volume Ray March Shader"),
            source: wgpu::ShaderSource::Wgsl(with_parts(&shader_source, &[]).into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Volume Pipeline Layout"),
            bind_group_layouts: &[
                renderer.camera_bind_group_layout(), &vt_bgl, tiled.colormap.layout(), renderer.depth_range_layout(),
            ],
            push_constant_ranges: &[],
        });
        Ok(Self {
            base: Base::new(if is_labels { "LabelVolume" } else { "Volume" }),
            style: Style::default(),
            tiled,
            vt_bind_group_layout: vt_bgl,
            atlas_sampler,
            vt_bind_group: None,
            vt_uniform_buffer,
            vol_uniform_buffer,
            vertex_buffer,
            index_buffer,
            mirrored_index_buffer,
            mirrored: false,
            mode,
            shader,
            pipeline_layout,
            surface_format: renderer.surface_format(),
            pipelines: HashMap::new(),
            pipeline_key: PipelineKey {
                entry: "",
                drawing: RayDrawing::Between(BlendMode::Normal),
                interpolate: false,
                colormap_alpha: false,
            },
            depth_use: DepthUse::InOrder { tests_depth: false },
            relative_step_size: 1.0,
            filterable,
        })
    }

    /// Choose the pipeline for the whole volume, and build it if it doesn't exist yet.
    fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        let mode = self.style.blend_mode;
        let colormap_alpha = self.mode.colormap_alpha();
        let see_through = self.style.opacity < 1.0 || self.tiled.vt.kind() == VoxelKind::Colors || colormap_alpha;
        self.depth_use = self.mode.depth_use(mode, see_through);
        self.pipeline_key = PipelineKey {
            entry: self.mode.fragment_entry(),
            drawing: if self.depth_use == DepthUse::Reads {
                RayDrawing::Between(mode)
            } else {
                RayDrawing::Whole { mode, with_depth: mode.tests_depth() && self.mode.has_depth() }
            },
            interpolate: self.tiled.interpolate && self.mode != RayMode::Labels,
            colormap_alpha,
        };
        self.build_pipeline(device, self.pipeline_key);
    }

    /// The key of the pipeline for surfaces behind the first.
    fn next_surface_key(&self) -> PipelineKey {
        PipelineKey { drawing: RayDrawing::NextSurface, ..self.pipeline_key }
    }

    fn build_pipeline(&mut self, device: &wgpu::Device, key: PipelineKey) {
        if self.pipelines.contains_key(&key) {
            return;
        }
        let PipelineKey { entry, drawing, interpolate, colormap_alpha } = key;
        let entry = format!("{entry}{}", drawing.suffix());
        let constants = [
            ("LINEAR", interpolate as u32 as f64),
            ("FILTERABLE", self.filterable as u32 as f64),
            ("ATLAS_COUNT", self.tiled.vt.atlas_count as f64),
            ("COLORMAP_ALPHA", colormap_alpha as u32 as f64),
        ];
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Volume Render Pipeline"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some("vs_main"),
                buffers: &[VolumeVertex::desc()],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some(&entry),
                targets: &drawing.drawing().targets(self.surface_format),
                compilation_options: wgpu::PipelineCompilationOptions {
                    constants: &constants,
                    ..Default::default()
                },
            }),
            primitive: wgpu::PrimitiveState { cull_mode: Some(wgpu::Face::Back), ..Default::default() },
            depth_stencil: drawing.depth_stencil(),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.pipelines.insert(key, pipeline);
    }

    fn draw(&self, render_pass: &mut RenderPass, key: PipelineKey) {
        let Some(pipeline) = self.pipelines.get(&key) else { return };
        let index_buffer =
            if self.mirrored { &self.mirrored_index_buffer } else { &self.index_buffer };
        render_pass.set_pipeline(pipeline);
        // @group(0) is the renderer's camera bind group, bound by the renderer.
        render_pass.set_bind_group(1, self.vt_bind_group.as_ref(), &[]);
        render_pass.set_bind_group(2, self.tiled.colormap.bind_group(), &[]);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint16);
        render_pass.draw_indexed(0..BOX_INDICES.len() as u32, 0, 0..1);
    }
}

impl Visual for VolumeCore {
    fn base(&self) -> &Base { &self.base }
    fn base_mut(&mut self) -> &mut Base { &mut self.base }
    fn stop_loading(&mut self) { self.tiled.vt.stop_loading(); }
    fn depth_use(&self) -> DepthUse { self.depth_use }

    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
        self.tiled.colormap.upload(device, queue);
        self.ensure_pipeline(device);
        if self.tiled.prepare_clip_region(device, queue, camera_info, &self.style) || self.vt_bind_group.is_none() {
            let mut entries = self.tiled.bind_group_entries(&self.vt_uniform_buffer);
            entries.extend([
                wgpu::BindGroupEntry { binding: 4, resource: wgpu::BindingResource::Sampler(&self.atlas_sampler) },
                wgpu::BindGroupEntry { binding: 7, resource: self.vol_uniform_buffer.as_entire_binding() },
            ]);
            self.vt_bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("Volume VT Bind Group"),
                layout: &self.vt_bind_group_layout,
                entries: &entries,
            }));
        }

        // Everything below, shader included, works in the volume's local space.
        let camera_info = &camera_info.in_local_space(&self.style.transform);
        // A normal camera has a left-handed (det < 0) view-projection, because
        // clip-space z points away from the viewer.
        self.mirrored = camera_info.view_proj.as_dmat4().determinant() > 0.0;

        self.tiled.frame_number += 1;
        self.tiled.vt.prepare(queue, self.tiled.frame_number, camera_info.clone(), None);

        let vt = &self.tiled.vt;
        let vol_aabb = vt.volume_aabb();
        let vt_uniforms = self.tiled.uniforms(&self.style);

        let (depth, height, width) = vt.levels[0].volume_size;
        let mut vol_uniforms = VolumeUniforms {
            vol_min: vol_aabb.min.into(),
            relative_step_size: self.relative_step_size.max(0.05),
            vol_max: vol_aabb.max.into(),
            density_scale: 0.0,
            camera_pos: camera_info.position.into(),
            early_exit_alpha: 0.0,
            lod0_dims: [width, height, depth],
            debug_mode: 0,
            iso_threshold: 0.0,
            attenuation: 0.0,
            opacity: self.style.opacity,
            orthographic: (camera_info.projection_mode == crate::ProjectionMode::Orthographic) as u32,
            view_dir: (camera_info.target - camera_info.position).normalize_or_zero().into(),
            iso_colormap: 0,
            iso_color: [0.0; 4],
            model: self.style.transform.matrix.to_cols_array_2d(),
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
        self.draw(render_pass, self.pipeline_key);
    }

    /// Marching rays takes longest of all. To get to the surfaces behind the first, each ray
    /// goes on from where it was instead.
    fn is_drawn_once(&self, transparency: Transparency) -> bool {
        !(self.mode.has_inner_surfaces() && matches!(transparency, Transparency::Peeled { inner_surfaces: true, .. }))
    }

    fn prepare_part(&mut self, device: &wgpu::Device, part: Part) {
        if part == Part::Peeled { self.build_pipeline(device, self.next_surface_key()); }
    }

    fn render_part(&self, render_pass: &mut RenderPass, part: Part) {
        if part == Part::Peeled { self.draw(render_pass, self.next_surface_key()); }
    }
}

impl Styled for VolumeCore {
    fn style(&self) -> &Style { &self.style }
    fn style_mut(&mut self) -> &mut Style { &mut self.style }
}

impl Tiled for VolumeCore {
    fn tiled(&self) -> &TiledState { &self.tiled }
    fn tiled_mut(&mut self) -> &mut TiledState { &mut self.tiled }
}

// ── Concrete volume visual types ────────────────────────────────────────────

/// Ray marching through a volume. Its [`VolumeRendering`] says what that looks like, a
/// maximum intensity projection at first.
pub struct Volume {
    core: VolumeCore,
}

impl Volume {
    /// `lod_levels` go from high to low resolution. It's an error if any has a size of 0, or
    /// chunks that are too large for the device.
    pub fn new(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, atlas: AtlasOptions) -> Result<Self, String> {
        Ok(Self { core: VolumeCore::new(renderer, lod_levels, atlas, RayMode::Image(VolumeRendering::default()))? })
    }

    /// Tiles stay loaded. The settings of the rendering it had before are gone.
    pub fn set_rendering(&mut self, rendering: VolumeRendering) {
        self.core.mode = RayMode::Image(rendering);
    }

    /// Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD), at least 0.05. Smaller ones
    /// would take the GPU so long that it gets reset.
    pub fn set_relative_step_size(&mut self, step: f32) {
        self.core.relative_step_size = step;
    }
}

wrap_tiled!(Volume, core);

/// 3D segmentation-mask visual: first-hit isosurface of "any nonzero label",
/// shaded via the label's binary-mask surface and colored by hashing its
/// integer ID into a categorical palette (napari's 3D-labels behavior).
pub struct LabelVolume {
    core: VolumeCore,
}

impl LabelVolume {
    /// `lod_levels` go from high to low resolution. It's an error if any has a size of 0, or
    /// chunks that are too large for the device.
    pub fn new(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, atlas: AtlasOptions) -> Result<Self, String> {
        Ok(Self { core: VolumeCore::new(renderer, lod_levels, atlas, RayMode::Labels)? })
    }

    /// See [`Volume::set_relative_step_size`].
    pub fn set_relative_step_size(&mut self, step: f32) {
        self.core.relative_step_size = step;
    }
}

wrap_tiled!(LabelVolume, core);
impl LabelColors for LabelVolume {}

#[cfg(test)]
mod tests {
    use std::collections::{HashMap, HashSet};

    /// Safari 26 refuses a pipeline that sets an override its entry point doesn't use.
    #[test]
    fn every_entry_point_uses_every_override() {
        let source: String = concat!(
            include_str!("../shaders/volume_values.wgsl"), include_str!("../shaders/volume_raymarch.wgsl"),
        )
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
