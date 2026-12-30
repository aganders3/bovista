//! Geometry with per-element colors: [`Markers`], [`Segments`],
//! [`Mesh`] and [`Sprites`].
//!
//! Unlike [`Points`](crate::Points) and [`Lines`](crate::Lines), these can be
//! updated after creation and support transforms, opacity and blend modes.
//! Colors are RGBA with straight alpha, in display (sRGB) values.

use crate::renderer::Renderer;
use crate::visual::{Base, BlendMode, CameraInfo, DepthUse, Style, Styled, Visual};
use crate::transparency::{with_parts, Drawing, Part};
use crate::visuals::clip_region::{ClipSpace, ClipSpans};
use crate::visuals::gpu_structs::ClipUniforms;
use crate::visuals::tiled::{uniform_buffer, UNIFORM_BINDING};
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
    clip: ClipUniforms,
}

/// Makes a `Vec` of a struct from slices with the values of each field, if all of them are
/// as long as the first.
macro_rules! zip_columns {
    ($ty:ident { $first_field:ident: $first:ident $(, $field:ident: $column:ident)* $(,)? }) => {{
        let rows = $first.len();
        $(if $column.len() != rows {
            return Err(format!("{} has {} rows, expected {rows}", stringify!($column), $column.len()));
        })*
        Ok((0..rows).map(|i| $ty { $first_field: $first[i] $(, $field: $column[i])* }).collect())
    }};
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

impl Marker {
    /// Markers with these values, which have to be as many of each.
    pub fn from_columns(
        centers: &[[f32; 3]], sizes: &[f32], face_colors: &[[f32; 4]], edge_colors: &[[f32; 4]],
        edge_widths: &[f32], symbols: &[u32],
    ) -> Result<Vec<Self>, String> {
        zip_columns!(Marker {
            center: centers, size: sizes, face_color: face_colors, edge_color: edge_colors,
            edge_width: edge_widths, symbol: symbols,
        })
    }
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

impl Segment {
    /// Segments with these values, which have to be as many of each.
    pub fn from_columns(
        starts: &[[f32; 3]], ends: &[[f32; 3]], start_colors: &[[f32; 4]], end_colors: &[[f32; 4]],
    ) -> Result<Vec<Self>, String> {
        zip_columns!(Segment { start: starts, end: ends, start_color: start_colors, end_color: end_colors })
    }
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

impl MeshVertex {
    /// Vertices with these values, which have to be as many of each. Normals and texture
    /// coordinates are 0 if they aren't given.
    pub fn from_columns(
        vertices: &[[f32; 3]], colors: &[[f32; 4]], normals: Option<&[[f32; 3]]>, uvs: Option<&[[f32; 2]]>,
    ) -> Result<Vec<Self>, String> {
        let (no_normals, no_uvs);
        let normals = match normals {
            Some(normals) => normals,
            None => { no_normals = vec![[0.0; 3]; vertices.len()]; &no_normals }
        };
        let uvs = match uvs {
            Some(uvs) => uvs,
            None => { no_uvs = vec![[0.0; 2]; vertices.len()]; &no_uvs }
        };
        zip_columns!(MeshVertex { position: vertices, normal: normals, color: colors, uv: uvs })
    }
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

impl Sprite {
    /// Sprites with these values, which have to be as many of each.
    pub fn from_columns(
        anchors: &[[f32; 3]], rects: &[[f32; 4]], uvs: &[[f32; 4]], colors: &[[f32; 4]], rotations: &[f32],
    ) -> Result<Vec<Self>, String> {
        zip_columns!(Sprite { anchor: anchors, rect: rects, uv: uvs, color: colors, rotation: rotations })
    }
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
    /// Shaders get this too, for `biased_depth`: it doesn't change depths that come from them.
    depth_bias: wgpu::DepthBiasState,
}

/// What these visuals have in common: everything but their data.
struct GeometryCore {
    base: Base,
    style: Style,
    kind: Kind,
    shader: wgpu::ShaderModule,
    layout: wgpu::BindGroupLayout,
    pipeline_layout: wgpu::PipelineLayout,
    surface_format: wgpu::TextureFormat,
    pipelines: HashMap<(Drawing, &'static str), wgpu::RenderPipeline>,
    uniform_buffer: wgpu::Buffer,
    sampler: wgpu::Sampler,
    /// RGBA8 texture data (width, height, bytes) to upload.
    pending_texture: Option<(u32, u32, Vec<u8>)>,
    texture: Option<wgpu::TextureView>,
    clip_spans: ClipSpans,
    bind_group: Option<wgpu::BindGroup>,
    /// At slot 2, which these don't use, but which the one after it needs.
    empty_bind_group: wgpu::BindGroup,

    fragment_entry: &'static str,
    light: Option<[f32; 3]>,
    size_limits: [f32; 2],
    antialias: f32,
    screen_space: bool,
}

const WHITE_TEXEL: (u32, u32, [u8; 4]) = (1, 1, [255; 4]);

impl GeometryCore {
    fn new(renderer: &Renderer, name: &str, kind: Kind, fragment_entry: &'static str) -> Self {
        let device = renderer.device();
        let wgpu::DepthBiasState { constant, slope_scale, .. } = kind.depth_bias;
        let source = format!(
            "const DEPTH_BIAS = {:?};\nconst DEPTH_BIAS_SLOPE = {slope_scale:?};\n{}{}",
            constant as f32, include_str!("../shaders/clip_span.wgsl"), include_str!("../shaders/geometry.wgsl"),
        );
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Geometry Shader"),
            source: wgpu::ShaderSource::Wgsl(
                with_parts(
                    &source,
                    &[
                        ("marker", "MarkerOutput"),
                        ("marker_spherical", "MarkerOutput"),
                        ("segment", "SegmentOutput"),
                        ("mesh", "MeshOutput"),
                        ("sprite", "SpriteOutput"),
                    ],
                )
                .into(),
            ),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Geometry Bind Group Layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: UNIFORM_BINDING,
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
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let empty_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Empty Bind Group Layout"),
            entries: &[],
        });
        let empty_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Empty Bind Group"),
            layout: &empty_layout,
            entries: &[],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Geometry Pipeline Layout"),
            bind_group_layouts: &[
                renderer.camera_bind_group_layout(), &layout, &empty_layout, renderer.depth_range_layout(),
            ],
            push_constant_ranges: &[],
        });
        let uniform_buffer = uniform_buffer::<GeometryUniforms>(device, "Geometry Uniform Buffer");
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("Geometry Sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let (w, h, texel) = WHITE_TEXEL;
        Self {
            base: Base::new(name),
            style: Style::default(),
            kind,
            shader,
            layout,
            pipeline_layout,
            surface_format: renderer.surface_format(),
            pipelines: HashMap::new(),
            uniform_buffer,
            sampler,
            pending_texture: Some((w, h, texel.to_vec())),
            texture: None,
            clip_spans: ClipSpans::new(device),
            bind_group: None,
            empty_bind_group,
            fragment_entry,
            light: None,
            size_limits: [0.0, f32::MAX],
            antialias: 1.0,
            screen_space: false,
        }
    }

    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &CameraInfo) {
        let width = camera.viewport_width as f32;
        let height = camera.viewport_height as f32;
        let view_proj = if self.screen_space {
            glam::Mat4::orthographic_rh(0.0, width, height, 0.0, 0.0, 1.0)
        } else {
            camera.view_proj
        };

        // What's in screen space isn't anywhere in the world.
        let is_somewhere = |space| !self.screen_space || space == ClipSpace::Data;
        let clip = self.style.clip_region.as_ref().filter(|(_, space)| is_somewhere(*space));
        let transform = &self.style.transform;
        let clip_planes = clip.map(|(region, space)| region.bounds(*space, transform)).unwrap_or_default();
        let size = [camera.viewport_width, camera.viewport_height];
        let has_new_spans = self.clip_spans.prepare(device, queue, clip, transform, view_proj, size);
        if self.upload_texture(device, queue) || has_new_spans {
            self.create_bind_group(device);
        }
        self.ensure_pipeline(device, self.whole());

        let orthographic = camera.projection_mode == crate::ProjectionMode::Orthographic;
        let uniforms = GeometryUniforms {
            view_proj: view_proj.to_cols_array_2d(),
            model: self.style.transform.matrix.to_cols_array_2d(),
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
            opacity: self.style.opacity,
            size_limits: self.size_limits,
            antialias: self.antialias,
            matte: match self.style.blend_mode {
                BlendMode::Minimum | BlendMode::Multiplicative => 1,
                BlendMode::Opaque | BlendMode::OpaqueNoDepth => 2,
                BlendMode::Normal
                | BlendMode::NormalNoDepth
                | BlendMode::Additive
                | BlendMode::AdditiveNoDepth => 0,
            },
            clip: ClipUniforms::new(&clip_planes, self.clip_spans.is_needed()),
        };
        queue.write_buffer(&self.uniform_buffer, 0, bytemuck::bytes_of(&uniforms));
    }

    fn set_texture(&mut self, texture: Option<(u32, u32, &[u8])>) -> Result<(), String> {
        let (white_width, white_height, white) = WHITE_TEXEL;
        let (width, height, rgba) = texture.unwrap_or((white_width, white_height, &white));
        if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
            return Err(format!("a texture of {width} x {height} can't have {} bytes", rgba.len()));
        }
        self.pending_texture = Some((width, height, rgba.to_vec()));
        Ok(())
    }

    /// Returns whether `texture` is another one than before.
    fn upload_texture(&mut self, device: &wgpu::Device, queue: &wgpu::Queue) -> bool {
        let Some((width, height, rgba)) = self.pending_texture.take() else { return false };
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
        self.texture = Some(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        true
    }

    fn create_bind_group(&mut self, device: &wgpu::Device) {
        let Some(texture) = &self.texture else { return };
        self.bind_group = Some(device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Geometry Bind Group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: self.uniform_buffer.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(texture) },
                wgpu::BindGroupEntry { binding: 2, resource: wgpu::BindingResource::Sampler(&self.sampler) },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(self.clip_spans.view()),
                },
            ],
        }));
    }

    fn whole(&self) -> Drawing {
        Drawing::Whole(self.style.blend_mode)
    }

    fn ensure_pipeline(&mut self, device: &wgpu::Device, drawing: Drawing) {
        let key = (drawing, self.fragment_entry);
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
                entry_point: Some(&format!("{}{}", self.fragment_entry, drawing.suffix())),
                targets: &drawing.targets(self.surface_format),
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: Some(wgpu::DepthStencilState {
                bias: match drawing {
                    Drawing::Whole(_) => self.kind.depth_bias,
                    Drawing::Part(_) => wgpu::DepthBiasState::default(),
                },
                ..drawing.depth_state()
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        self.pipelines.insert(key, pipeline);
    }

    /// Bind everything but the data. Returns false if there's nothing to draw with.
    fn bind(&self, render_pass: &mut RenderPass, drawing: Drawing) -> bool {
        let (Some(pipeline), Some(bind_group)) =
            (self.pipelines.get(&(drawing, self.fragment_entry)), &self.bind_group)
        else {
            return false;
        };
        render_pass.set_pipeline(pipeline);
        render_pass.set_bind_group(1, bind_group, &[]);
        render_pass.set_bind_group(2, &self.empty_bind_group, &[]);
        true
    }

    /// Draw a rectangle for each instance.
    fn draw_instances(&self, render_pass: &mut RenderPass, drawing: Drawing, instances: &UploadBuffer) {
        if let Some(buffer) = instances.buffer.as_ref().filter(|_| instances.count > 0) {
            if self.bind(render_pass, drawing) {
                render_pass.set_vertex_buffer(0, buffer.slice(..));
                render_pass.draw(0..6, 0..instances.count);
            }
        }
    }
}

/// Visuals of points, lines and triangles that aren't on a grid.
pub trait Geometry: Styled {
    /// Take positions (after the transform) as pixels from the top left
    /// corner of the viewport, y down, instead of world coordinates.
    fn set_screen_space(&mut self, enabled: bool);
}

/// Implements [`Geometry`] for a struct with a `core: GeometryCore` and a method `draw`.
macro_rules! impl_geometry {
    ($ty:ident, buffers: [$($buffer:ident),+]) => {
        impl Visual for $ty {
            fn base(&self) -> &Base { &self.core.base }
            fn base_mut(&mut self) -> &mut Base { &mut self.core.base }
            fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo) {
                $(self.$buffer.upload(device, queue);)+
                self.core.prepare(device, queue, camera_info);
            }
            fn render(&self, render_pass: &mut RenderPass) { self.draw(render_pass, self.core.whole()); }
            fn prepare_part(&mut self, device: &wgpu::Device, part: Part) {
                if part.may_show(self.core.style.opacity) { self.core.ensure_pipeline(device, Drawing::Part(part)); }
            }
            fn render_part(&self, render_pass: &mut RenderPass, part: Part) {
                if part.may_show(self.core.style.opacity) { self.draw(render_pass, Drawing::Part(part)); }
            }
            fn depth_use(&self) -> DepthUse { DepthUse::of(self.core.style.blend_mode) }
        }
        impl Styled for $ty {
            fn style(&self) -> &Style { &self.core.style }
            fn style_mut(&mut self) -> &mut Style { &mut self.core.style }
        }
        impl Geometry for $ty {
            fn set_screen_space(&mut self, enabled: bool) { self.core.screen_space = enabled; }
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

    pub fn new(renderer: &Renderer) -> Self {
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
            core: GeometryCore::new(renderer, "Markers", kind, "fs_marker"),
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

    fn draw(&self, render_pass: &mut RenderPass, drawing: Drawing) {
        self.core.draw_instances(render_pass, drawing, &self.markers);
    }
}

impl_geometry!(Markers, buffers: [markers]);

/// Line segments with a width in pixels.
pub struct Segments {
    core: GeometryCore,
    segments: UploadBuffer,
}

impl Segments {
    const ATTRIBUTES: [wgpu::VertexAttribute; 6] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x3, 2 => Float32x4, 3 => Float32x4, 4 => Float32x3, 5 => Float32x3
    ];

    pub fn new(renderer: &Renderer) -> Self {
        let kind = Kind {
            vertex_entry: "vs_segment",
            layout: wgpu::VertexBufferLayout {
                array_stride: std::mem::size_of::<JoinedSegment>() as u64,
                step_mode: wgpu::VertexStepMode::Instance,
                attributes: &Self::ATTRIBUTES,
            },
            depth_bias: wgpu::DepthBiasState::default(),
        };
        let mut core = GeometryCore::new(renderer, "Segments", kind, "fs_segment");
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

    fn draw(&self, render_pass: &mut RenderPass, drawing: Drawing) {
        self.core.draw_instances(render_pass, drawing, &self.segments);
    }
}

impl_geometry!(Segments, buffers: [segments]);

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

    pub fn new(renderer: &Renderer) -> Self {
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
            core: GeometryCore::new(renderer, "Mesh", kind, "fs_mesh"),
            vertices: UploadBuffer::new(wgpu::BufferUsages::VERTEX),
            indices: UploadBuffer::new(wgpu::BufferUsages::INDEX),
        }
    }

    /// Replace the mesh. `faces` has three vertex indices per triangle. It's an error if
    /// they aren't all below `vertices.len()`.
    pub fn set_data(&mut self, vertices: &[MeshVertex], faces: &[[u32; 3]]) -> Result<(), String> {
        if faces.iter().flatten().any(|&i| i as usize >= vertices.len()) {
            return Err(format!("faces refer to vertices past the last of {}", vertices.len()));
        }
        self.vertices.set(vertices);
        self.indices.set(faces.as_flattened());
        Ok(())
    }

    /// Direction towards a light, in world space, or `None` for flat colors.
    pub fn set_light(&mut self, direction: Option<[f32; 3]>) {
        self.core.light = direction;
    }

    /// RGBA8 texture (width, height, bytes) that vertex UVs refer to, with (0, 0) at the first texel.
    /// `None` for white, which leaves just the vertex colors.
    /// It's an error if that isn't `width * height * 4` bytes.
    pub fn set_texture(&mut self, texture: Option<(u32, u32, &[u8])>) -> Result<(), String> {
        self.core.set_texture(texture)
    }

    fn draw(&self, render_pass: &mut RenderPass, drawing: Drawing) {
        if self.indices.count == 0 || self.vertices.count == 0 {
            return;
        }
        if let (Some(vertices), Some(indices)) = (&self.vertices.buffer, &self.indices.buffer) {
            if self.core.bind(render_pass, drawing) {
                render_pass.set_vertex_buffer(0, vertices.slice(..));
                render_pass.set_index_buffer(indices.slice(..), wgpu::IndexFormat::Uint32);
                render_pass.draw_indexed(0..self.indices.count, 0, 0..1);
            }
        }
    }
}

impl_geometry!(Mesh, buffers: [vertices, indices]);

/// Pieces of a texture that keep their size on screen, like labels.
pub struct Sprites {
    core: GeometryCore,
    sprites: UploadBuffer,
}

impl Sprites {
    const ATTRIBUTES: [wgpu::VertexAttribute; 5] = wgpu::vertex_attr_array![
        0 => Float32x3, 1 => Float32x4, 2 => Float32x4, 3 => Float32x4, 4 => Float32
    ];

    pub fn new(renderer: &Renderer) -> Self {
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
            core: GeometryCore::new(renderer, "Sprites", kind, "fs_sprite"),
            sprites: UploadBuffer::new(wgpu::BufferUsages::VERTEX),
        }
    }

    pub fn set_data(&mut self, sprites: &[Sprite]) {
        self.sprites.set(sprites);
    }

    /// RGBA8 texture (width, height, bytes) with premultiplied alpha, or `None` for white.
    /// It's an error if that isn't `width * height * 4` bytes.
    pub fn set_texture(&mut self, texture: Option<(u32, u32, &[u8])>) -> Result<(), String> {
        self.core.set_texture(texture)
    }

    fn draw(&self, render_pass: &mut RenderPass, drawing: Drawing) {
        self.core.draw_instances(render_pass, drawing, &self.sprites);
    }
}

impl_geometry!(Sprites, buffers: [sprites]);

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
