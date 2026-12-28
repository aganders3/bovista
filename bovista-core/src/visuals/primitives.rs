//! What [`crate::Points`], [`crate::Lines`] and [`crate::Custom`] have in common: vertices
//! that are drawn as they are.

use crate::renderer::Renderer;
use crate::visual::{Base, CameraInfo, Visual};
use bytemuck::{Pod, Zeroable};
use wgpu::util::DeviceExt;
use wgpu::RenderPass;

/// A point, or an end of a line.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ColorVertex {
    /// World-space position (X, Y, Z)
    pub position: [f32; 3],
    /// RGB color (each component 0.0 to 1.0)
    pub color: [f32; 3],
}

impl ColorVertex {
    /// Vertices with these values, which have to be as many of each.
    pub fn from_columns(positions: &[[f32; 3]], colors: &[[f32; 3]]) -> Result<Vec<Self>, String> {
        if positions.len() != colors.len() {
            return Err(format!("{} positions can't have {} colors", positions.len(), colors.len()));
        }
        Ok(positions.iter().zip(colors).map(|(&position, &color)| Self { position, color }).collect())
    }

    const ATTRIBS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<ColorVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

pub(crate) struct Primitives {
    base: Base,
    vertex_buffer: wgpu::Buffer,
    vertex_count: u32,
    render_pipeline: wgpu::RenderPipeline,
}

impl Primitives {
    /// Points or lines with colors.
    pub fn colored(
        renderer: &Renderer, name: &str, topology: wgpu::PrimitiveTopology, vertices: &[ColorVertex],
    ) -> Self {
        let shader = include_str!("../shaders/primitives.wgsl");
        let blend = wgpu::BlendState::REPLACE;
        Self::new(renderer, name, shader, bytemuck::cast_slice(vertices), ColorVertex::desc(), topology, blend)
    }

    pub fn new(
        renderer: &Renderer,
        name: &str,
        shader: &str,
        vertices: &[u8],
        layout: wgpu::VertexBufferLayout,
        topology: wgpu::PrimitiveTopology,
        blend: wgpu::BlendState,
    ) -> Self {
        let device = renderer.device();
        let vertex_count = (vertices.len() as u64).checked_div(layout.array_stride).unwrap_or(0) as u32;

        let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Primitives Vertex Buffer"),
            contents: vertices,
            usage: wgpu::BufferUsages::VERTEX,
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Primitives Shader"),
            source: wgpu::ShaderSource::Wgsl(shader.into()),
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Primitives Pipeline Layout"),
            bind_group_layouts: &[renderer.camera_bind_group_layout()],
            push_constant_ranges: &[],
        });

        let render_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("Primitives Render Pipeline"),
            layout: Some(&pipeline_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[layout],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: renderer.surface_format(),
                    blend: Some(blend),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState { topology, ..Default::default() },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth24PlusStencil8,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::Less,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState::default(),
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });

        Self { base: Base::new(name), vertex_buffer, vertex_count, render_pipeline }
    }
}

impl Visual for Primitives {
    fn base(&self) -> &Base { &self.base }
    fn base_mut(&mut self) -> &mut Base { &mut self.base }
    fn prepare(&mut self, _: &wgpu::Device, _: &wgpu::Queue, _: &CameraInfo) {}

    fn render(&self, render_pass: &mut RenderPass) {
        if self.vertex_count == 0 {
            return;
        }
        render_pass.set_pipeline(&self.render_pipeline);
        render_pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        render_pass.draw(0..self.vertex_count, 0..1);
    }
}

/// Implements `Visual` for a struct that wraps `Primitives`.
macro_rules! wrap_primitives {
    ($ty:ty) => {
        impl crate::visual::Visual for $ty {
            fn base(&self) -> &crate::visual::Base { self.inner.base() }
            fn base_mut(&mut self) -> &mut crate::visual::Base { self.inner.base_mut() }
            fn prepare(&mut self, _: &wgpu::Device, _: &wgpu::Queue, _: &crate::visual::CameraInfo) {}
            fn render(&self, render_pass: &mut wgpu::RenderPass) { self.inner.render(render_pass); }
        }
    };
}
pub(crate) use wrap_primitives;
