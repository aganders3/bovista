//! GPU renderer that manages graphics resources and coordinates scene rendering.
//!
//! The [`Renderer`] is the central component responsible for:
//! - Managing GPU device and command queue
//! - Creating and updating camera uniforms
//! - Providing shared GPU resources (bind group layouts)
//! - Coordinating render passes and frame presentation

use crate::visuals::gpu_structs::depth_range_layout;
use crate::{Camera, Scene};
use bytemuck::{Pod, Zeroable};
use std::sync::Mutex;

/// GPU-compatible camera uniform buffer structure.
///
/// This structure is uploaded to the GPU and made available to all shaders
/// via bind group 0. It contains the combined view-projection matrix for
/// transforming vertices from world space to clip space.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct CameraUniforms {
    /// Combined view-projection matrix (projection * view)
    pub view_proj: [[f32; 4]; 4],
}

/// The main renderer manages GPU resources and coordinates scene rendering.
///
/// The renderer owns the GPU device and queue, and provides shared resources
/// like camera bind groups that all visuals can access. It implements a
/// standard forward rendering pipeline with depth testing.
///
/// # Architecture
///
/// ```text
/// ┌──────────────────────────────────────────────────┐
/// │                   Renderer                       │
/// ├──────────────────────────────────────────────────┤
/// │  - WGPU Device & Queue                           │
/// │  - Camera Uniform Buffer (Bind Group 0)          │
/// │  - Surface Format Configuration                  │
/// │  - Depth Texture Management                      │
/// └──────────────────────────────────────────────────┘
///         │                       │
///         ▼                       ▼
///    ┌─────────┐           ┌──────────┐
///    │  Scene  │           │  Camera  │
///    └─────────┘           └──────────┘
///         │
///         ▼
///    ┌─────────────────┐
///    │  Visual Objects │
///    │  (Points, Lines,│
///    │   Images, etc.) │
///    └─────────────────┘
/// ```
pub struct Renderer {
    device: wgpu::Device,
    queue: wgpu::Queue,
    camera_uniform_buffer: wgpu::Buffer,
    camera_bind_group: wgpu::BindGroup,
    camera_bind_group_layout: wgpu::BindGroupLayout,
    surface_format: wgpu::TextureFormat,
    depth_range_layout: wgpu::BindGroupLayout,
    /// Single texels with the depth of the near and of the far plane.
    near_and_far: [wgpu::TextureView; 2],
    scratch: Mutex<Option<Scratch>>,
}

/// Color and depth textures to draw visuals to that write depth, to get their depth before
/// they are drawn to the canvas. Only exists once needed.
struct Scratch {
    size: wgpu::Extent3d,
    color: wgpu::TextureView,
    depth: wgpu::TextureView,
}

impl Renderer {
    pub async fn new(
        device: wgpu::Device,
        queue: wgpu::Queue,
        surface_format: wgpu::TextureFormat,
    ) -> Self {
        let camera_uniform_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Camera Uniform Buffer"),
            size: std::mem::size_of::<CameraUniforms>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        let camera_bind_group_layout =
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
                label: Some("Camera Bind Group Layout"),
                entries: &[wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                }],
            });

        let camera_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Camera Bind Group"),
            layout: &camera_bind_group_layout,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_uniform_buffer.as_entire_binding(),
            }],
        });

        let near_and_far = [0.0f32, 1.0].map(|depth| {
            use wgpu::util::DeviceExt;
            device.create_texture_with_data(
                &queue,
                &wgpu::TextureDescriptor {
                    label: Some("Constant Depth Texture"),
                    size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format: wgpu::TextureFormat::R32Float,
                    usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
                    view_formats: &[],
                },
                wgpu::util::TextureDataOrder::LayerMajor,
                &depth.to_le_bytes(),
            ).create_view(&wgpu::TextureViewDescriptor::default())
        });

        Self {
            depth_range_layout: depth_range_layout(&device),
            near_and_far,
            scratch: Mutex::new(None),
            device,
            queue,
            camera_uniform_buffer,
            camera_bind_group,
            camera_bind_group_layout,
            surface_format,
        }
    }

    pub fn update_camera(&self, camera: &Camera) {
        let uniforms = CameraUniforms {
            view_proj: camera.view_projection_matrix().to_cols_array_2d(),
        };
        self.queue.write_buffer(
            &self.camera_uniform_buffer,
            0,
            bytemuck::cast_slice(&[uniforms]),
        );
    }

    pub fn create_depth_texture(&self, width: u32, height: u32) -> wgpu::TextureView {
        let depth_texture = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Depth Texture"),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth24PlusStencil8,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });

        depth_texture.create_view(&wgpu::TextureViewDescriptor::default())
    }

    /// Draw a scene.
    ///
    /// Visuals that read depth ([`DepthUse::Reads`]) take passes of their own, because a
    /// depth buffer can't be written and read in the same one. Such a visual fills space,
    /// so other visuals can be in it. If those are see-through, it takes two passes: one
    /// for what's behind them, before they are drawn, and one for what's in front.
    ///
    /// `depth_view` has to be of a texture made by
    /// [`create_depth_texture`](Self::create_depth_texture).
    ///
    /// [`DepthUse::Reads`]: crate::visual::DepthUse::Reads
    pub fn render(
        &self,
        scene: &Scene,
        view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        clear_color: wgpu::Color,
    ) {
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("Render Encoder"),
            });

        let mut clear = Some(clear_color);
        // To draw to the canvas in the next pass, with depth.
        let mut pending: Vec<usize> = Vec::new();
        // All that wrote depth so far.
        let mut solids: Vec<usize> = Vec::new();

        for wave in scene.plan() {
            pending.extend(wave.in_order);
            solids.extend(&wave.solids);
            if wave.readers.is_empty() {
                pending.extend(wave.solids);
                continue;
            }

            let [near, far] = &self.near_and_far;
            let canvas_depth = depth_only(depth_view);
            let mut nearest = if solids.is_empty() { far } else { &canvas_depth };
            let mut scratch = self.scratch.lock().unwrap();
            let scratch_depth;
            if wave.see_through {
                self.draw(&mut encoder, scene, &pending, view, depth_view, clear.take());
                pending.clear();

                let size = depth_view.texture().size();
                if scratch.as_ref().is_none_or(|s| s.size != size) {
                    *scratch = Some(self.create_scratch(size));
                }
                let scratch = scratch.as_ref().unwrap();
                self.draw(
                    &mut encoder, scene, &solids, &scratch.color, &scratch.depth,
                    Some(wgpu::Color::TRANSPARENT),
                );
                scratch_depth = depth_only(&scratch.depth);
                nearest = &scratch_depth;
                // Up to what was there already: what's behind that is covered by it.
                self.draw_between(&mut encoder, scene, &wave.readers, view, [nearest, &canvas_depth]);
            }

            pending.extend(wave.solids);
            if clear.is_some() || !pending.is_empty() {
                self.draw(&mut encoder, scene, &pending, view, depth_view, clear.take());
                pending.clear();
            }
            self.draw_between(&mut encoder, scene, &wave.readers, view, [near, nearest]);
        }

        if clear.is_some() || !pending.is_empty() {
            self.draw(&mut encoder, scene, &pending, view, depth_view, clear);
        }
        self.queue.submit(std::iter::once(encoder.finish()));
    }

    /// A pass that tests and writes depth. With `clear`, it starts from that color and
    /// without anything in the depth buffer.
    fn draw(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        visuals: &[usize],
        view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        clear: Option<wgpu::Color>,
    ) {
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, |_| wgpu::LoadOp::Clear(1.0)),
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: clear.map_or(wgpu::LoadOp::Load, |_| wgpu::LoadOp::Clear(0)), // lowest priority
                    store: wgpu::StoreOp::Store,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });

        // Set the camera bind group once. No visual overrides slot 0.
        render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
        scene.draw(visuals, &mut render_pass);
    }

    /// A pass for visuals that read depth, which draws their parts between two depths.
    fn draw_between(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        visuals: &[usize],
        view: &wgpu::TextureView,
        depths: [&wgpu::TextureView; 2],
    ) {
        let depth_range = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Depth Range Bind Group"),
            layout: &self.depth_range_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(depths[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(depths[1]) },
            ],
        });
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Depth Reading Render Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        render_pass.set_bind_group(0, &self.camera_bind_group, &[]);
        render_pass.set_bind_group(3, &depth_range, &[]);
        scene.draw(visuals, &mut render_pass);
    }

    fn create_scratch(&self, size: wgpu::Extent3d) -> Scratch {
        let color = self.device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Scratch Color Texture"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.surface_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        Scratch {
            size,
            color: color.create_view(&wgpu::TextureViewDescriptor::default()),
            depth: self.create_depth_texture(size.width, size.height),
        }
    }

    pub fn device(&self) -> &wgpu::Device {
        &self.device
    }

    pub fn queue(&self) -> &wgpu::Queue {
        &self.queue
    }

    pub fn surface_format(&self) -> wgpu::TextureFormat {
        self.surface_format
    }

    pub fn camera_bind_group_layout(&self) -> &wgpu::BindGroupLayout {
        &self.camera_bind_group_layout
    }
}

/// What shaders can read of a texture with depth and stencil.
fn depth_only(view: &wgpu::TextureView) -> wgpu::TextureView {
    view.texture().create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    })
}
