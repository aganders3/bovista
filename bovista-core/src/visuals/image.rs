use crate::renderer::Renderer;
use crate::visual::{Base, BlendMode, CameraInfo, DepthUse, Style, Styled, Visual};
use crate::visuals::gpu_structs::{blend_state, compute_plane_aabb_intersection, depth_state, TileVertex, VTUniforms};
use crate::visuals::tiled::{uniform_buffer, AtlasOptions, Tiled, TiledState};
use crate::visuals::virtual_texture::LodLevelConfig;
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

/// Where a [`Sliced`] visual cuts.
pub struct Slice {
    plane: SlicePlane,
    debug_mode: bool,
}

/// Visuals that show a slice of a volume.
pub trait Sliced: Tiled {
    fn slice(&self) -> &Slice;
    fn slice_mut(&mut self) -> &mut Slice;

    /// Set an arbitrary slice plane
    fn set_slice_plane(&mut self, plane: SlicePlane) {
        self.slice_mut().plane = plane;
    }

    /// Get the current slice plane
    fn slice_plane(&self) -> SlicePlane {
        self.slice().plane
    }

    /// Set the slice plane to a specific Z coordinate (XY plane)
    fn set_slice_z(&mut self, z: f32) {
        self.set_slice_plane(SlicePlane::xy(z));
    }

    /// Set the slice plane to a specific Y coordinate (XZ plane)
    fn set_slice_y(&mut self, y: f32) {
        self.set_slice_plane(SlicePlane::xz(y));
    }

    /// Set the slice plane to a specific X coordinate (YZ plane)
    fn set_slice_x(&mut self, x: f32) {
        self.set_slice_plane(SlicePlane::yz(x));
    }

    /// Enable or disable debug LOD tinting (green=LOD0, red=coarsest)
    fn set_debug_mode(&mut self, debug: bool) {
        self.slice_mut().debug_mode = debug;
    }
}

/// Visual for rendering volume slices via the virtual-texture pipeline.
pub struct Image {
    base: Base,
    style: Style,
    tiled: TiledState,
    slice: Slice,

    // Virtual-texture pipeline resources. Pipelines differ only in blend and
    // depth state; the one for the blend mode is built on first use, in prepare.
    vt_shader: wgpu::ShaderModule,
    vt_pipeline_layout: wgpu::PipelineLayout,
    surface_format: wgpu::TextureFormat,
    vt_pipelines: HashMap<BlendMode, wgpu::RenderPipeline>,
    vt_bind_group_layout: wgpu::BindGroupLayout,
    vt_bind_group: wgpu::BindGroup,
    vt_uniform_buffer: wgpu::Buffer,
    vt_vertex_buffer: Option<wgpu::Buffer>,
    vt_index_buffer: Option<wgpu::Buffer>,
    vt_index_count: u32,
}

impl Image {
    /// `lod_levels` go from high to low resolution.
    pub fn new(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, atlas: AtlasOptions) -> Self {
        let gray = (0..=255u8).flat_map(|v| [v, v, v, 255]).collect();
        let tiled = TiledState::for_images(renderer.device(), lod_levels, atlas, false, gray);
        let shader = concat!(
            include_str!("../shaders/vt_common.wgsl"),
            include_str!("../shaders/slice_common.wgsl"),
            include_str!("../shaders/virtual_tile.wgsl"),
        );
        Self::build(renderer, "Image", tiled, shader)
    }

    /// A slice of labels instead.
    pub(crate) fn of_labels(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, max_bytes: u64) -> Self {
        let tiled = TiledState::for_labels(renderer.device(), lod_levels, max_bytes, false);
        let shader = concat!(
            include_str!("../shaders/vt_common.wgsl"),
            include_str!("../shaders/slice_common.wgsl"),
            include_str!("../shaders/label_tree.wgsl"),
            include_str!("../shaders/label_slice.wgsl"),
        );
        Self::build(renderer, "Labels", tiled, shader)
    }

    fn build(renderer: &Renderer, name: &'static str, tiled: TiledState, shader: &'static str) -> Self {
        let device = renderer.device();
        let depth = tiled.vt.levels[0].volume_size.0;

        let vt_bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("VT Bind Group Layout"),
            // Read with textureLoad only, and R32Float isn't filterable.
            entries: &tiled.layout_entries(false),
        });
        let vt_uniform_buffer = uniform_buffer::<VTUniforms>(device, "VT Uniform Buffer");
        let vt_bind_group = Self::bind_group(device, &vt_bind_group_layout, &tiled, &vt_uniform_buffer);

        let vt_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("VT Shader"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });
        let vt_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("VT Pipeline Layout"),
            bind_group_layouts: &[renderer.camera_bind_group_layout(), &vt_bind_group_layout, tiled.colormap.layout()],
            push_constant_ranges: &[],
        });

        Self {
            base: Base::new(name),
            style: Style::default(),
            tiled,
            slice: Slice { plane: SlicePlane::xy(depth as f32 / 2.0), debug_mode: false },
            vt_shader,
            vt_pipeline_layout,
            surface_format: renderer.surface_format(),
            vt_pipelines: HashMap::new(),
            vt_bind_group_layout,
            vt_bind_group,
            vt_uniform_buffer,
            vt_vertex_buffer: None,
            vt_index_buffer: None,
            vt_index_count: 0,
        }
    }

    fn bind_group(
        device: &wgpu::Device, layout: &wgpu::BindGroupLayout, tiled: &TiledState, uniforms: &wgpu::Buffer,
    ) -> wgpu::BindGroup {
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("VT Bind Group"),
            layout,
            entries: &tiled.bind_group_entries(uniforms),
        })
    }

    /// Build the pipeline for the current blend mode if it doesn't exist yet.
    fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        let blend_mode = self.style.blend_mode;
        self.vt_pipelines.entry(blend_mode).or_insert_with(|| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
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
                        blend: Some(blend_state(blend_mode)),
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil: Some(depth_state(blend_mode)),
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        });
    }
}

impl Visual for Image {
    fn base(&self) -> &Base { &self.base }
    fn base_mut(&mut self) -> &mut Base { &mut self.base }

    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
        self.tiled.colormap.upload(device, queue);
        self.ensure_pipeline(device);

        self.tiled.frame_number += 1;

        // The slice plane, tiles and culling are all in local space.
        let local_camera = camera_info.in_local_space(&self.style.transform);
        self.tiled.vt.prepare(device, queue, &self.slice.plane, self.tiled.frame_number, &local_camera);
        if self.tiled.needs_new_bind_group() {
            self.vt_bind_group =
                Self::bind_group(device, &self.vt_bind_group_layout, &self.tiled, &self.vt_uniform_buffer);
        }

        let vol_aabb = self.tiled.vt.volume_aabb();
        let uniforms =
            VTUniforms { debug_mode: self.slice.debug_mode as u32, ..self.tiled.uniforms(&self.style) };
        queue.write_buffer(&self.vt_uniform_buffer, 0, bytemuck::cast_slice(&[uniforms]));

        // Rebuild slice-plane intersection geometry for the full volume.
        if let Some((mut vertices, indices)) =
            compute_plane_aabb_intersection(&self.slice.plane, &vol_aabb)
        {
            use wgpu::util::DeviceExt;
            for v in &mut vertices {
                v.position = self.style.transform.matrix.transform_point3(v.position.into()).into();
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

    fn stop_loading(&mut self) {
        self.tiled.vt.stop_loading();
    }

    fn render(&self, render_pass: &mut RenderPass) {
        if self.vt_index_count == 0 {
            return;
        }
        if let (Some(vb), Some(ib), Some(pipeline)) = (
            &self.vt_vertex_buffer,
            &self.vt_index_buffer,
            self.vt_pipelines.get(&self.style.blend_mode),
        ) {
            render_pass.set_pipeline(pipeline);
            render_pass.set_bind_group(1, &self.vt_bind_group, &[]);
            render_pass.set_bind_group(2, self.tiled.colormap.bind_group(), &[]);
            render_pass.set_vertex_buffer(0, vb.slice(..));
            render_pass.set_index_buffer(ib.slice(..), wgpu::IndexFormat::Uint16);
            render_pass.draw_indexed(0..self.vt_index_count, 0, 0..1);
        }
    }

    fn depth_use(&self) -> DepthUse {
        DepthUse::of(self.style.blend_mode)
    }
}

impl Styled for Image {
    fn style(&self) -> &Style { &self.style }
    fn style_mut(&mut self) -> &mut Style { &mut self.style }
}

impl Tiled for Image {
    fn tiled(&self) -> &TiledState { &self.tiled }
    fn tiled_mut(&mut self) -> &mut TiledState { &mut self.tiled }
}

impl Sliced for Image {
    fn slice(&self) -> &Slice { &self.slice }
    fn slice_mut(&mut self) -> &mut Slice { &mut self.slice }
}
