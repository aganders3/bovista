//! Geometry with per-element colors: [`Markers`], [`Segments`],
//! [`Mesh`] and [`Sprites`].
//!
//! Unlike [`Points`](crate::Points) and [`Lines`](crate::Lines), these can be
//! updated after creation and support transforms, opacity and blend modes.
//! Colors are RGBA with straight alpha, in display (sRGB) values.

use crate::visual::{BlendMode, CameraInfo, Transform, Visual};
use crate::visuals::gpu_structs::{blend_state, depth_state, ClipPlanes, MAX_CLIP_PLANES};
use bytemuck::{Pod, Zeroable};
use std::collections::HashMap;
use wgpu::RenderPass;

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct GeometryUniforms {
    view_proj: [[f32; 4]; 4],
    model: [[f32; 4]; 4],
    eye: [f32; 4],
    light: [f32; 4],
    viewport: [f32; 2],
    pixel_scale: f32,
    opacity: f32,
    size_limits: [f32; 2],
    antialias: f32,
    matte: u32,
    clip_count: u32,
    _pad: [u32; 3],
    clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
}

/// One marker: a flat symbol that always faces the camera.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Marker {
    pub center: [f32; 3],
    /// Diameter in world units, whatever the visual's transform.
    pub size: f32,
    pub face_color: [f32; 4],
    pub edge_color: [f32; 4],
    /// Width of the edge, centered on the outline, in world units.
    pub edge_width: f32,
    /// Shape, as `Symbol as u32`.
    pub symbol: u32,
}

/// Marker shapes. The discriminants are what the shader switches on.
#[repr(u32)]
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Symbol {
    Disc,
    Arrow,
    Ring,
    Clobber,
    Square,
    Diamond,
    VBar,
    HBar,
    Cross,
    TailedArrow,
    X,
    TriangleUp,
    TriangleDown,
    Star,
}

impl Symbol {
    pub const ALL: [(&'static str, Symbol); 14] = [
        ("disc", Symbol::Disc),
        ("arrow", Symbol::Arrow),
        ("ring", Symbol::Ring),
        ("clobber", Symbol::Clobber),
        ("square", Symbol::Square),
        ("diamond", Symbol::Diamond),
        ("vbar", Symbol::VBar),
        ("hbar", Symbol::HBar),
        ("cross", Symbol::Cross),
        ("tailed_arrow", Symbol::TailedArrow),
        ("x", Symbol::X),
        ("triangle_up", Symbol::TriangleUp),
        ("triangle_down", Symbol::TriangleDown),
        ("star", Symbol::Star),
    ];
}

/// One straight line with round caps. Its color is interpolated between the ends.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Segment {
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub start_color: [f32; 4],
    pub end_color: [f32; 4],
}

/// A [`Segment`] as uploaded, with the far ends of the ones it's joined to.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
struct JoinedSegment {
    segment: Segment,
    before: [f32; 3],
    after: [f32; 3],
}

/// Find which consecutive segments share a point.
fn join_segments(segments: &[Segment]) -> Vec<JoinedSegment> {
    (0..segments.len())
        .map(|i| {
            let segment = segments[i];
            let previous = i.checked_sub(1).map(|j| &segments[j]).filter(|p| p.end == segment.start);
            let next = segments.get(i + 1).filter(|n| n.start == segment.end);
            JoinedSegment {
                segment,
                before: previous.map_or(segment.start, |p| p.start),
                after: next.map_or(segment.end, |n| n.end),
            }
        })
        .collect()
}

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct MeshVertex {
    pub position: [f32; 3],
    /// Needn't be unit length. Only used with a light.
    pub normal: [f32; 3],
    /// Multiplies the texture.
    pub color: [f32; 4],
    pub uv: [f32; 2],
}

/// A rectangle of the texture, shown at its size in pixels wherever its anchor is.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Sprite {
    pub anchor: [f32; 3],
    /// Left, top, width and height in pixels relative to the anchor, y down.
    pub rect: [f32; 4],
    /// The same in texture coordinates.
    pub uv: [f32; 4],
    /// Multiplies the texture.
    pub color: [f32; 4],
    /// Clockwise around the anchor, in radians.
    pub rotation: f32,
}

/// A buffer whose contents are replaced from the CPU now and then.
struct UploadBuffer {
    usage: wgpu::BufferUsages,
    buffer: Option<wgpu::Buffer>,
    pending: Option<Vec<u8>>,
    count: u32,
}

impl UploadBuffer {
    fn new(usage: wgpu::BufferUsages) -> Self {
        Self { usage, buffer: None, pending: None, count: 0 }
    }

    fn set<T: Pod>(&mut self, data: &[T]) {
        self.pending = Some(bytemuck::cast_slice(data).to_vec());
        self.count = data.len() as u32;
    }

    fn upload(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some(data) = self.pending.take() else { return };
        if data.is_empty() {
            return;
        }
        let size = data.len() as u64;
        // Keep a buffer that fits, unless it's far too large by now.
        let reusable = self.buffer.as_ref().is_some_and(|b| b.size() >= size && b.size() / 4 <= size);
        if !reusable {
            self.buffer = Some(device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("Geometry Buffer"),
                size,
                usage: self.usage | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }));
        }
        if let Some(buffer) = &self.buffer {
            queue.write_buffer(buffer, 0, &data);
        }
    }
}

/// Entry points and vertex layout of one kind of geometry.
struct Kind {
    vertex_entry: &'static str,
    layout: wgpu::VertexBufferLayout<'static>,
    depth_bias: wgpu::DepthBiasState,
}

/// What these visuals have in common: everything but their data.
struct GeometryCore {
    kind: Kind,
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    surface_format: wgpu::TextureFormat,
    pipelines: HashMap<(BlendMode, &'static str), wgpu::RenderPipeline>,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// RGBA8 texture data (width, height, bytes) to upload.
    pending_texture: Option<(u32, u32, Vec<u8>)>,
    bind_group: Option<wgpu::BindGroup>,

    fragment_entry: &'static str,
    light: Option<[f32; 3]>,
    size_limits: [f32; 2],
    antialias: f32,
    blend_mode: BlendMode,
    opacity: f32,
    transform: Transform,
    screen_space: bool,
    clip_planes: ClipPlanes,
    visible: bool,
}

const WHITE_TEXEL: (u32, u32, [u8; 4]) = (1, 1, [255; 4]);

impl GeometryCore {
    fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        kind: Kind,
        fragment_entry: &'static str,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Geometry Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/geometry.wgsl").into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Geometry Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Geometry Pipeline Layout"),
            bind_group_layouts: &[camera_bind_group_layout, &layout],
            push_constant_ranges: &[],
        });
        let uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Geometry Uniform Buffer"),
            size: std::mem::size_of::<GeometryUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Geometry Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (w, h, texel) = WHITE_TEXEL;
        Self {
            kind,
            shader,
            layout,
            pipeline_layout,
            surface_format,
            pipelines: HashMap::new(),
            uniform_buffer,
            sampler,
            pending_texture: Some((w, h, texel.to_vec())),
            bind_group: None,
            fragment_entry,
            light: None,
            size_limits: [0.0, f32::MAX],
            antialias: 1.0,
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            transform: Transform::identity(),
            screen_space: false,
            clip_planes: ClipPlanes::default(),
            visible: true,
        }
    }

    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &CameraInfo) {
        self.upload_texture(device, queue);
        self.ensure_pipeline(device);

        let orthographic = camera.projection_mode == crate::ProjectionMode::Orthographic;
        let width = camera.viewport_width as f32;
        let height = camera.viewport_height as f32;
        let uniforms = GeometryUniforms {
            view_proj: if self.screen_space {
                glam::Mat4::orthographic_rh(0.0, width, height, 0.0, 0.0, 1.0)
            } else {
                camera.view_proj
            }
            .to_cols_array_2d(),
            model: self.transform.matrix.to_cols_array_2d(),
            eye: if self.screen_space {
                [0.0, 0.0, -1.0, 0.0]
            } else if orthographic {
                (camera.target - camera.position).normalize_or_zero().extend(0.0).into()
            } else {
                camera.position.extend(1.0).into()
            },
            light: match self.light {
                Some(light) => glam::Vec3::from(light).normalize_or_zero().extend(1.0).into(),
                None => [0.0; 4],
            },
            viewport: [width, height],
            pixel_scale: if self.screen_space {
                1.0
            } else if orthographic {
                height / camera.ortho_height
            } else {
                height / (2.0 * (camera.fov_y / 2.0).tan())
            },
            opacity: self.opacity,
            size_limits: self.size_limits,
            antialias: self.antialias,
            matte: match self.blend_mode {
                BlendMode::Minimum | BlendMode::Multiplicative => 1,
                BlendMode::Opaque | BlendMode::OpaqueNoDepth => 2,
                BlendMode::Normal
                | BlendMode::NormalNoDepth
                | BlendMode::Additive
                | BlendMode::AdditiveNoDepth => 0,
            },
            clip_count: self.clip_planes.len() as u32,
            _pad: [0; 3],
            clip_planes: self.clip_planes.to_array(),
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    fn set_texture(&mut self, texture: Option<(u32, u32, &[u8])>) {
        let (white_width, white_height, white) = WHITE_TEXEL;
        let (width, height, rgba) = texture.unwrap_or((white_width, white_height, &white));
        assert_eq!(rgba.len(), width as usize * height as usize * 4);
        self.pending_texture = Some((width, height, rgba.to_vec()));
    }

    fn upload_texture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) {
        let Some((width, height, rgba)) = self.pending_texture.take() else { return };
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Geometry Texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            &rgba,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * width),
                rows_per_image: None,
            },
            size,
        );
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Geometry Bind Group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
            ],
        }));
    }

    fn ensure_pipeline(&mut self, device: &wgpu::Device) {
        let key = (self.blend_mode, self.fragment_entry);
        if self.pipelines.contains_key(&key) {
            return;
        }
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Geometry Pipeline"),
            layout: Some(&self.pipeline_layout),
            vertex: wgpu::VertexState {
                module: &self.shader,
                entry_point: Some(self.kind.vertex_entry),
                buffers: std::slice::from_ref(&self.kind.layout),
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &self.shader,
                entry_point: Some(self.fragment_entry),
                targets: &[Some(wgpu::ColorTargetState {
                    format: self.surface_format,
                    blend: Some(blend_state(self.blend_mode)),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                bias: self.kind.depth_bias,
                ..depth_state(self.blend_mode)
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.pipelines.insert(key, pipeline);
    }

    /// Bind everything but the data. Returns false if there's nothing to draw with.
    fn bind(&self, render_pass: &mut RenderPass) -> bool {
        let (Some(pipeline), Some(bind_group)) =
            (self.pipelines.get(&(self.blend_mode, self.fragment_entry)), &self.bind_group)
        else {
            return false;
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(1, bind_group, &[]);
        true
    }
}

/// Implements [`Visual`] for a struct with a `core: GeometryCore`.
macro_rules! impl_geometry_visual {
    ($ty:ident, $name:literal, buffers: [$($buffer:ident),+], $draw:item) => {
        impl $ty {
            $draw

            /// Take positions (after the transform) as pixels from the top left
            /// corner of the viewport, y down, instead of world coordinates.
            pub fn set_screen_space(&mut self, enabled: bool) {
                self.core.screen_space = enabled;
            }

            /// Hide what's behind any of these planes, which are in the same
            /// space as the data. Lines and surfaces are cut; markers and
            /// sprites are shown if their position is.
            pub fn set_clip_planes(&mut self, planes: ClipPlanes) {
                self.core.clip_planes = planes;
            }
        }

        impl Visual for $ty {
            fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
                $(self.$buffer.upload(device, queue);)+
                self.core.prepare(device, queue, camera_info);
            }

            fn render(&self, render_pass: &mut RenderPass) {
                self.draw(render_pass);
            }

            fn set_transform(&mut self, transform: Transform) {
                self.core.transform = transform;
            }

            fn transform(&self) -> &Transform {
                &self.core.transform
            }

            fn is_visible(&self) -> bool {
                self.core.visible
            }

            fn set_visible(&mut self, visible: bool) {
                self.core.visible = visible;
            }

            fn name(&self) -> &str {
                $name
            }

            fn set_blend_mode(&mut self, mode: BlendMode) {
                self.core.blend_mode = mode;
            }

            fn blend_mode(&self) -> BlendMode {
                self.core.blend_mode
            }

            fn set_opacity(&mut self, opacity: f32) {
                self.core.opacity = opacity.clamp(0.0, 1.0);
            }

            fn opacity(&self) -> f32 {
                self.core.opacity
            }
        }
    };
}

/// Symbols of any size and shape at 3D positions, always facing the camera.
pub struct Markers {
    core: GeometryCore,
    markers: UploadBuffer,
}

impl Markers {
    const ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32, 2 => Float32x4, 3 => Float32x4, 4 => Float32, 5 => Uint32
    ];

    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let kind = Kind {
            vertex_entry: "vs_marker",
            layout: wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Marker>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &Self::ATTRIBUTES,
            },
            depth_bias: wgpu::DepthBiasState::default(),
        };
        Self {
            core: GeometryCore::new(device, surface_format, camera_bind_group_layout, kind, "fs_marker"),
            markers: UploadBuffer::new(wgpu::BufferUsages::VERTEX),
        }
    }

    /// Replace all markers. Later ones are drawn over earlier ones.
    pub fn set_data(&mut self, markers: &[Marker]) {
        self.markers.set(markers);
    }

    /// Keep diameters on screen between `min` and `max` pixels.
    pub fn set_size_limits(&mut self, min: f32, max: f32) {
        self.core.size_limits = [min.max(0.0), max.max(min).max(0.0)];
    }

    /// Width of antialiased edges in pixels; 0 for sharp ones.
    pub fn set_antialias(&mut self, pixels: f32) {
        self.core.antialias = pixels.max(0.0);
    }

    /// Light markers as if they were spheres, and let them intersect as such.
    pub fn set_spherical(&mut self, enabled: bool) {
        self.core.fragment_entry = if enabled { "fs_marker_spherical" } else { "fs_marker" };
    }
}

impl_geometry_visual!(Markers, "Markers", buffers: [markers],
    fn draw(&self, render_pass: &mut RenderPass) {
        if let Some(buffer) = self.markers.buffer.as_ref().filter(|_| self.markers.count > 0) {
            if self.core.bind(render_pass) {
                render_pass.set_vertex_buffer(0, buffer.slice(..));
                render_pass.draw(0..6, 0..self.markers.count);
            }
        }
    }
);

/// Line segments with a width in pixels.
pub struct Segments {
    core: GeometryCore,
    segments: UploadBuffer,
}

impl Segments {
    const ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4, 4 => Float32x3, 5 => Float32x3
    ];

    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let kind = Kind {
            vertex_entry: "vs_segment",
            layout: wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<JoinedSegment>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &Self::ATTRIBUTES,
            },
            depth_bias: wgpu::DepthBiasState::default(),
        };
        let mut core =
            GeometryCore::new(device, surface_format, camera_bind_group_layout, kind, "fs_segment");
        core.size_limits = [1.0, 1.0];
        Self { core, segments: UploadBuffer::new(wgpu::BufferUsages::VERTEX) }
    }

    /// Replace all segments. Where one starts exactly at the end of the one
    /// before it, they're joined without overlapping.
    pub fn set_data(&mut self, segments: &[Segment]) {
        self.segments.set(&join_segments(segments));
    }

    /// Width of the lines in pixels.
    pub fn set_width(&mut self, pixels: f32) {
        self.core.size_limits = [pixels.max(0.0); 2];
    }
}

impl_geometry_visual!(Segments, "Segments", buffers: [segments],
    fn draw(&self, render_pass: &mut RenderPass) {
        if let Some(buffer) = self.segments.buffer.as_ref().filter(|_| self.segments.count > 0) {
            if self.core.bind(render_pass) {
                render_pass.set_vertex_buffer(0, buffer.slice(..));
                render_pass.draw(0..6, 0..self.segments.count);
            }
        }
    }
);

/// A triangle mesh, seen from both sides, with optional lighting and texture.
pub struct Mesh {
    core: GeometryCore,
    vertices: UploadBuffer,
    indices: UploadBuffer,
}

impl Mesh {
    const ATTRIBUTES: [wgpu::VertexAttribute; 4] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x2
    ];

    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let kind = Kind {
            vertex_entry: "vs_mesh",
            layout: wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<MeshVertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &Self::ATTRIBUTES,
            },
            // Slightly farther away, so that lines along its edges are visible.
            depth_bias: wgpu::DepthBiasState { constant: 4, slope_scale: 2.0, clamp: 0.0 },
        };
        Self {
            core: GeometryCore::new(device, surface_format, camera_bind_group_layout, kind, "fs_mesh"),
            vertices: UploadBuffer::new(wgpu::BufferUsages::VERTEX),
            indices: UploadBuffer::new(wgpu::BufferUsages::INDEX),
        }
    }

    /// Replace the mesh. `indices` has three vertex indices per triangle, all
    /// below `vertices.len()`.
    pub fn set_data(&mut self, vertices: &[MeshVertex], indices: &[u32]) {
        self.vertices.set(vertices);
        self.indices.set(indices);
    }

    /// Direction towards a light, in world space, or `None` for flat colors.
    pub fn set_light(&mut self, direction: Option<[f32; 3]>) {
        self.core.light = direction;
    }

    /// RGBA8 texture that vertex UVs refer to, with (0, 0) at the first texel.
    /// `None` for white, which leaves just the vertex colors.
    ///
    /// # Panics
    /// If `rgba` isn't `width * height * 4` bytes.
    pub fn set_texture(&mut self, texture: Option<(u32, u32, &[u8])>) {
        self.core.set_texture(texture);
    }
}

impl_geometry_visual!(Mesh, "Mesh", buffers: [vertices, indices],
    fn draw(&self, render_pass: &mut RenderPass) {
        if self.indices.count == 0 || self.vertices.count == 0 {
            return;
        }
        if let (Some(vertices), Some(indices)) = (&self.vertices.buffer, &self.indices.buffer) {
            if self.core.bind(render_pass) {
                render_pass.set_vertex_buffer(0, vertices.slice(..));
                render_pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..self.indices.count, 0, 0..1);
            }
        }
    }
);

/// Pieces of a texture that keep their size on screen, like labels.
pub struct Sprites {
    core: GeometryCore,
    sprites: UploadBuffer,
}

impl Sprites {
    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32
    ];

    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let kind = Kind {
            vertex_entry: "vs_sprite",
            layout: wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<Sprite>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &Self::ATTRIBUTES,
            },
            // Slightly nearer, to label markers at the same position.
            depth_bias: wgpu::DepthBiasState { constant: -8, slope_scale: 0.0, clamp: 0.0 },
        };
        Self {
            core: GeometryCore::new(device, surface_format, camera_bind_group_layout, kind, "fs_sprite"),
            sprites: UploadBuffer::new(wgpu::BufferUsages::VERTEX),
        }
    }

    pub fn set_data(&mut self, sprites: &[Sprite]) {
        self.sprites.set(sprites);
    }

    /// RGBA8 texture with premultiplied alpha, or `None` for white.
    ///
    /// # Panics
    /// If `rgba` isn't `width * height * 4` bytes.
    pub fn set_texture(&mut self, texture: Option<(u32, u32, &[u8])>) {
        self.core.set_texture(texture);
    }
}

impl_geometry_visual!(Sprites, "Sprites", buffers: [sprites],
    fn draw(&self, render_pass: &mut RenderPass) {
        if let Some(buffer) = self.sprites.buffer.as_ref().filter(|_| self.sprites.count > 0) {
            if self.core.bind(render_pass) {
                render_pass.set_vertex_buffer(0, buffer.slice(..));
                render_pass.draw(0..6, 0..self.sprites.count);
            }
        }
    }
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_consecutive_segments_that_touch_are_joined() {
        let segment = |a: f32, b: f32| Segment {
            start: [a, 0.0, 0.0],
            end: [b, 0.0, 0.0],
            start_color: [1.0; 4],
            end_color: [1.0; 4],
        };
        let joined = join_segments(&[segment(0.0, 1.0), segment(1.0, 2.0), segment(5.0, 6.0)]);
        let ends: Vec<_> = joined.iter().map(|j| (j.before[0], j.after[0])).collect();
        assert_eq!(ends, [(0.0, 2.0), (0.0, 2.0), (5.0, 6.0)]);
    }
}
