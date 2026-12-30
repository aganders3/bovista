//! GPU renderer that manages graphics resources and coordinates scene rendering.
//!
//! The [`Renderer`] is the central component responsible for:
//! - Managing GPU device and command queue
//! - Creating and updating camera uniforms
//! - Providing shared GPU resources (bind group layouts)
//! - Coordinating render passes and frame presentation

use crate::scene::Wave;
use crate::transparency::{depth_only, Compositor, Part, Textures, Transparency};
use crate::visuals::gpu_structs::depth_range_layout;
use crate::{Camera, ProjectionMode, Scene};
use bytemuck::{Pod, Zeroable};
use std::sync::{Mutex, OnceLock};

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
    /// Nearest and farthest distance in view if in perspective, else 1 and 1, which is what
    /// turns depths into distances
    pub distances: [f32; 2],
    pub _pad: [f32; 2],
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
    textures: Mutex<Textures>,
    compositor: OnceLock<Compositor>,
}

/// Where to draw, and what to clear it to first.
type Color<'a> = (&'a wgpu::TextureView, Option<wgpu::Color>);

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
            textures: Mutex::default(),
            compositor: OnceLock::new(),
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
            distances: match camera.projection_mode {
                ProjectionMode::Perspective => [camera.near, camera.far],
                ProjectionMode::Orthographic => [1.0, 1.0],
            },
            _pad: [0.0; 2],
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
    /// for what's behind them, before they are drawn, and one for what's in front. If they're
    /// peeled ([`Transparency::Peeled`]), it takes one behind each layer.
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
        let transparency = scene.transparency();
        let mut textures = self.textures.lock().unwrap();
        textures.keep(depth_view.texture().size(), transparency);

        let mut waves = scene.plan().into_iter().peekable();
        while let Some(wave) = waves.next() {
            pending.extend(&wave.in_order);
            solids.extend(&wave.solids);
            if transparency != Transparency::InOrder && !wave.see_through.is_empty() {
                if clear.is_some() || !pending.is_empty() {
                    self.draw(&mut encoder, scene, &pending, view, depth_view, clear.take());
                    pending.clear();
                }
                let is_last = waves.peek().is_none();
                self.draw_sorted(&mut encoder, scene, &wave, view, depth_view, &mut textures, is_last);
                continue;
            }
            if wave.readers.is_empty() {
                pending.extend(wave.solids);
                continue;
            }

            let [near, far] = &self.near_and_far;
            let canvas_depth = depth_only(depth_view);
            let mut nearest = if solids.is_empty() { far } else { &canvas_depth };
            if !wave.see_through.is_empty() {
                self.draw(&mut encoder, scene, &pending, view, depth_view, clear.take());
                pending.clear();

                let scratch = textures.scratch(&self.device, self.surface_format);
                self.draw(
                    &mut encoder, scene, &solids, &scratch.color.view, &scratch.depth.view,
                    Some(wgpu::Color::TRANSPARENT),
                );
                nearest = &scratch.depth.readable;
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

    /// Draw a wave except for what's `in_order`, with its see-through visuals sorted as the
    /// scene's [`Transparency`] says. Those that read depth are drawn around them.
    #[allow(clippy::too_many_arguments)]
    fn draw_sorted(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        wave: &Wave,
        view: &wgpu::TextureView,
        depth_view: &wgpu::TextureView,
        textures: &mut Textures,
        is_last: bool,
    ) {
        let [near, far] = &self.near_and_far;
        let everywhere = [near, far];
        let transparent = Some(wgpu::Color::TRANSPARENT);
        let compositor = self.compositor.get_or_init(|| Compositor::new(&self.device, self.surface_format));
        {
            let mut pass = self.begin_pass(encoder, &[(view, None)], Some((depth_view, false)), everywhere);
            scene.draw(&wave.solids, Some(Part::Opaque), &mut pass);
        }
        // What's behind this is covered.
        let canvas_depth = depth_only(depth_view);

        let nearest = match scene.transparency() {
            Transparency::InOrder => return,
            Transparency::Weighted => {
                let nearest = (!is_last || !wave.readers.is_empty()).then(|| {
                    let scratch = textures.scratch(&self.device, self.surface_format);
                    let target = [(&scratch.color.view, transparent)];
                    let mut pass = self.begin_pass(encoder, &target, Some((&scratch.depth.view, true)), everywhere);
                    self.composite(&mut pass, &compositor.depth, [&canvas_depth; 2]);
                    pass.set_bind_group(0, &self.camera_bind_group, &[]);
                    scene.draw(&wave.see_through, None, &mut pass);
                    scratch.depth.readable.clone()
                });
                if let Some(nearest) = &nearest {
                    self.draw_between(encoder, scene, &wave.readers, view, [nearest, &canvas_depth]);
                }

                let sums = textures.sums(&self.device);
                let targets = [(&sums.colors.view, transparent), (&sums.revealed.view, Some(wgpu::Color::WHITE))];
                {
                    let mut pass = self.begin_pass(encoder, &targets, Some((depth_view, false)), everywhere);
                    scene.draw(&wave.see_through, Some(Part::Weighted), &mut pass);
                }
                let mut pass = self.begin_pass(encoder, &[(view, None)], None, everywhere);
                self.composite(&mut pass, &compositor.weighted, [&sums.colors.readable, &sums.revealed.readable]);
                nearest
            }
            Transparency::Peeled { layers } => {
                let layers = textures.layers(&self.device, self.surface_format, layers as usize);
                let mut last = near;
                for layer in layers {
                    let target = [(&layer.color.view, transparent)];
                    let mut pass = self.begin_pass(encoder, &target, Some((&layer.depth.view, true)), [last, far]);
                    // Where there's nothing left, a layer is as far away as what covers it.
                    self.composite(&mut pass, &compositor.depth, [&canvas_depth; 2]);
                    pass.set_bind_group(0, &self.camera_bind_group, &[]);
                    scene.draw(&wave.see_through, Some(Part::Peeled), &mut pass);
                    last = &layer.depth.readable;
                }
                let mut behind = &canvas_depth;
                for layer in layers.iter().rev() {
                    self.draw_between(encoder, scene, &wave.readers, view, [&layer.depth.readable, behind]);
                    let mut pass = self.begin_pass(encoder, &[(view, None)], None, everywhere);
                    self.composite(&mut pass, &compositor.layer, [&layer.color.readable; 2]);
                    behind = &layer.depth.readable;
                }
                Some(behind.clone())
            }
        };

        if let Some(nearest) = nearest {
            self.draw_between(encoder, scene, &wave.readers, view, [near, &nearest]);
            if !is_last {
                // Later waves can't be sorted with this one, so they're hidden by it, as if
                // it had been drawn in order.
                let mut pass = self.begin_pass(encoder, &[(view, None)], Some((depth_view, false)), everywhere);
                self.composite(&mut pass, &compositor.depth, [&nearest; 2]);
            }
        }
    }

    /// A bind group of two textures: the depth range for visuals, or what to composite.
    fn bind_textures(&self, textures: [&wgpu::TextureView; 2]) -> wgpu::BindGroup {
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Depth Range Bind Group"),
            layout: &self.depth_range_layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(textures[0]) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(textures[1]) },
            ],
        })
    }

    /// Cover the canvas with textures. This replaces the camera's bind group.
    fn composite(&self, pass: &mut wgpu::RenderPass, pipeline: &wgpu::RenderPipeline, textures: [&wgpu::TextureView; 2]) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &self.bind_textures(textures), &[]);
        pass.draw(0..3, 0..1);
    }

    /// A pass with all that visuals need. `depth` is where to test and write depth, and
    /// whether to clear it first.
    fn begin_pass<'a>(
        &self,
        encoder: &'a mut wgpu::CommandEncoder,
        colors: &[Color],
        depth: Option<(&wgpu::TextureView, bool)>,
        depth_range: [&wgpu::TextureView; 2],
    ) -> wgpu::RenderPass<'a> {
        let attachments: Vec<_> = colors
            .iter()
            .map(|&(view, clear)| {
                Some(wgpu::RenderPassColorAttachment {
                    view,
                    resolve_target: None,
                    depth_slice: None,
                    ops: wgpu::Operations {
                        load: clear.map_or(wgpu::LoadOp::Load, wgpu::LoadOp::Clear),
                        store: wgpu::StoreOp::Store,
                    },
                })
            })
            .collect();
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Render Pass"),
            color_attachments: &attachments,
            depth_stencil_attachment: depth.map(|(view, clear)| wgpu::RenderPassDepthStencilAttachment {
                view,
                depth_ops: Some(wgpu::Operations {
                    load: if clear { wgpu::LoadOp::Clear(1.0) } else { wgpu::LoadOp::Load },
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: Some(wgpu::Operations {
                    load: if clear { wgpu::LoadOp::Clear(0) } else { wgpu::LoadOp::Load }, // lowest priority
                    store: wgpu::StoreOp::Store,
                }),
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        // Set these once. No visual overrides them.
        pass.set_bind_group(0, &self.camera_bind_group, &[]);
        pass.set_bind_group(3, &self.bind_textures(depth_range), &[]);
        pass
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
        let [near, far] = &self.near_and_far;
        let depth = Some((depth_view, clear.is_some()));
        let mut pass = self.begin_pass(encoder, &[(view, clear)], depth, [near, far]);
        scene.draw(visuals, None, &mut pass);
    }

    /// A pass for visuals that read depth, if there are any, which draws their parts between
    /// two depths.
    fn draw_between(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        scene: &Scene,
        visuals: &[usize],
        view: &wgpu::TextureView,
        depths: [&wgpu::TextureView; 2],
    ) {
        if visuals.is_empty() {
            return;
        }
        let mut pass = self.begin_pass(encoder, &[(view, None)], None, depths);
        scene.draw(visuals, None, &mut pass);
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

    /// Layout of the bind group at slot 3, for visuals that read depth and for
    /// [`Part::Peeled`].
    pub fn depth_range_layout(&self) -> &wgpu::BindGroupLayout {
        &self.depth_range_layout
    }
}
