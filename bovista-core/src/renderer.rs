//! GPU renderer that manages graphics resources and coordinates scene rendering.
//!
//! The [`Renderer`] is the central component responsible for:
//! - Managing GPU device and command queue
//! - Creating and updating camera uniforms
//! - Providing shared GPU resources (bind group layouts)
//! - Coordinating render passes and frame presentation

use crate::scene::Wave;
use crate::transparency::{depth_only, Compositor, Layer, Part, Target, Textures, Transparency};
use crate::visuals::gpu_structs::{depth_range_layout, DEPTH_FORMAT};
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

/// Get a device to make a [`Renderer`] with: one with the
/// [`OPTIONAL_FEATURES`](crate::visuals::OPTIONAL_FEATURES) that the adapter has, and its
/// limits for the size of textures and buffers, so that atlases can be large.
pub async fn request_device(adapter: &wgpu::Adapter) -> Result<(wgpu::Device, wgpu::Queue), wgpu::RequestDeviceError> {
    let available = adapter.limits();
    // browsers can have less than the defaults
    let least = if cfg!(target_arch = "wasm32") {
        wgpu::Limits::downlevel_webgl2_defaults()
    } else {
        wgpu::Limits::default()
    };
    adapter
        .request_device(&wgpu::DeviceDescriptor {
            label: Some("Bovista Device"),
            required_features: adapter.features() & crate::visuals::OPTIONAL_FEATURES,
            required_limits: wgpu::Limits {
                max_buffer_size: available.max_buffer_size,
                ..least.using_resolution(available)
            },
            ..Default::default()
        })
        .await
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
    /// A single texel with the depth of the near plane.
    near: wgpu::TextureView,
    /// The depth range from there to the far plane.
    everywhere: wgpu::BindGroup,
    textures: Mutex<Textures>,
    compositor: OnceLock<Compositor>,
}

/// Where to draw, and what to clear it to first.
type Color<'a> = (&'a wgpu::TextureView, Option<wgpu::Color>);

/// What to draw, and the canvas to draw it to.
struct Frame<'a> {
    encoder: wgpu::CommandEncoder,
    scene: &'a Scene,
    view: &'a wgpu::TextureView,
    depth_view: &'a wgpu::TextureView,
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

        let [near, far] = [0.0f32, 1.0].map(|depth| {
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

        let depth_range_layout = depth_range_layout(&device);
        Self {
            everywhere: bind_textures(&device, &depth_range_layout, [&near, &far]),
            depth_range_layout,
            near,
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
        let size = wgpu::Extent3d { width, height, depth_or_array_layers: 1 };
        Target::new(&self.device, "Depth Texture", size, DEPTH_FORMAT).view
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
        let encoder = self.device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Render Encoder"),
        });
        let mut frame = Frame { encoder, scene, view, depth_view };

        let waves = scene.plan();
        let last_with_depth = waves.iter().rposition(|wave| wave.uses_depth);
        // What to do about see-through visuals, if there are any.
        let transparency = if waves.iter().any(Wave::is_see_through) {
            scene.transparency()
        } else {
            Transparency::InOrder
        };
        let mut textures = self.textures.lock().unwrap();
        textures.keep(depth_view.texture().size(), transparency, &waves);

        let mut clear = Some(clear_color);
        // To draw to the canvas in the next pass, with depth.
        let mut pending: Vec<usize> = Vec::new();
        for (i, wave) in waves.iter().enumerate() {
            pending.extend(&wave.in_order);
            if transparency != Transparency::InOrder && wave.is_see_through() {
                let pictures = textures.pictures(&self.device, self.surface_format, wave.drawn_once.len());
                let pictures: Vec<_> = wave
                    .drawn_once
                    .iter()
                    .zip(pictures)
                    .map(|(visuals, picture)| {
                        self.draw_apart(&mut frame, visuals, picture);
                        self.bind_textures([&picture.color.readable, &picture.depth.readable])
                    })
                    .collect();
                pending.extend(&wave.solids);
                {
                    let mut pass = self.begin_canvas_pass(&mut frame, clear.take());
                    scene.draw(&pending, Some(Part::Opaque), &mut pass);
                    self.draw_pictures(&mut pass, &pictures, self.compositor().part(Part::Opaque));
                }
                pending.clear();
                // Later waves can't be sorted with this one, so they're hidden by it, as if
                // it had been drawn in order.
                let hides_later = last_with_depth > Some(i);
                if let Transparency::Peeled { layers, .. } = transparency {
                    self.draw_peeled(&mut frame, wave, &pictures, &mut textures, wave.count_layers(layers), hides_later);
                } else {
                    self.draw_weighted(&mut frame, wave, &pictures, &mut textures, hides_later);
                }
                continue;
            }
            if wave.readers.is_empty() {
                pending.extend(&wave.solids);
                continue;
            }

            let canvas_depth = depth_only(depth_view);
            let mut nearest = &canvas_depth;
            if wave.is_see_through() {
                self.draw(&mut frame, &pending, clear.take());
                pending.clear();

                let scratch = textures.scratch(&self.device, self.surface_format);
                self.draw_depth(&mut frame, &canvas_depth, &wave.solids, &[], scratch);
                nearest = &scratch.depth.readable;
                // Up to what was there already: what's behind that is covered by it.
                self.draw_between(&mut frame, &wave.readers, [nearest, &canvas_depth]);
            }

            pending.extend(&wave.solids);
            if clear.is_some() || !pending.is_empty() {
                self.draw(&mut frame, &pending, clear.take());
                pending.clear();
            }
            self.draw_between(&mut frame, &wave.readers, [&self.near, nearest]);
        }

        if clear.is_some() || !pending.is_empty() {
            self.draw(&mut frame, &pending, clear);
        }
        self.queue.submit(std::iter::once(frame.encoder.finish()));
    }

    /// Draw visuals with depth, to a layer of their own.
    fn draw_apart(&self, frame: &mut Frame, visuals: &[usize], layer: &Layer) {
        let mut pass = self.begin_layer_pass(&mut frame.encoder, layer, &self.everywhere);
        frame.scene.draw(visuals, None, &mut pass);
    }

    /// Draw what's nearest to the depth of a layer: what's on the canvas, visuals, or pictures.
    fn draw_depth(
        &self, frame: &mut Frame, canvas_depth: &wgpu::TextureView, visuals: &[usize], pictures: &[wgpu::BindGroup], layer: &Layer,
    ) {
        let compositor = self.compositor();
        let mut pass = self.begin_layer_pass(&mut frame.encoder, layer, &self.everywhere);
        self.composite(&mut pass, &compositor.depth, [canvas_depth; 2]);
        frame.scene.draw(visuals, None, &mut pass);
        self.draw_pictures(&mut pass, pictures, &compositor.nearer);
    }

    /// Draw the see-through visuals of a wave for [`Transparency::Weighted`], and those that
    /// read depth around them. Its opaque parts have to be there already.
    fn draw_weighted(&self, frame: &mut Frame, wave: &Wave, pictures: &[wgpu::BindGroup], textures: &mut Textures, hides_later: bool) {
        let compositor = self.compositor();
        // What's behind this is covered.
        let canvas_depth = depth_only(frame.depth_view);
        let nearest = (hides_later || !wave.readers.is_empty()).then(|| {
            let scratch = textures.scratch(&self.device, self.surface_format);
            self.draw_depth(frame, &canvas_depth, &wave.see_through, pictures, scratch);
            scratch.depth.readable.clone()
        });
        if let Some(nearest) = &nearest {
            self.draw_between(frame, &wave.readers, [nearest, &canvas_depth]);
        }

        let sums = textures.sums(&self.device);
        {
            let targets = [(&sums.colors.view, Some(wgpu::Color::TRANSPARENT)), (&sums.revealed.view, Some(wgpu::Color::WHITE))];
            let depth = Some((frame.depth_view, false));
            let mut pass = self.begin_pass(&mut frame.encoder, &targets, depth, &self.everywhere);
            frame.scene.draw(&wave.see_through, Some(Part::Weighted), &mut pass);
            self.draw_pictures(&mut pass, pictures, compositor.part(Part::Weighted));
        }
        {
            let mut pass = self.begin_pass(&mut frame.encoder, &[(frame.view, None)], None, &self.everywhere);
            self.composite(&mut pass, &compositor.weighted, [&sums.colors.readable, &sums.revealed.readable]);
        }
        if let Some(nearest) = &nearest {
            self.draw_in_front(frame, wave, nearest, hides_later);
        }
    }

    /// Like [`draw_weighted`](Self::draw_weighted), for [`Transparency::Peeled`].
    fn draw_peeled(&self, frame: &mut Frame, wave: &Wave, pictures: &[wgpu::BindGroup], textures: &mut Textures, count: usize, hides_later: bool) {
        let compositor = self.compositor();
        // What's behind this is covered.
        let canvas_depth = depth_only(frame.depth_view);
        let layers = textures.layers(&self.device, self.surface_format, count);
        let mut last = &self.near;
        for layer in layers {
            let mut pass = self.begin_layer_pass(&mut frame.encoder, layer, &self.bind_textures([last, &canvas_depth]));
            // Where there's nothing left, a layer is as far away as what covers it.
            self.composite(&mut pass, &compositor.depth, [&canvas_depth; 2]);
            frame.scene.draw(&wave.see_through, Some(Part::Peeled), &mut pass);
            self.draw_pictures(&mut pass, pictures, compositor.part(Part::Peeled));
            last = &layer.depth.readable;
        }

        // From back to front. It only takes more than one pass if there's something in between.
        let step = if wave.readers.is_empty() { layers.len() } else { 1 };
        let mut behind = &canvas_depth;
        for group in layers.rchunks(step) {
            self.draw_between(frame, &wave.readers, [&group[0].depth.readable, behind]);
            let mut pass = self.begin_pass(&mut frame.encoder, &[(frame.view, None)], None, &self.everywhere);
            for layer in group.iter().rev() {
                self.composite(&mut pass, &compositor.layer, [&layer.color.readable; 2]);
            }
            behind = &group[0].depth.readable;
        }
        self.draw_in_front(frame, wave, behind, hides_later);
    }

    /// Finish a wave whose see-through visuals are drawn, given the depth of the nearest: draw
    /// what's in front of them, and with `hides_later`, have them hide the waves after it.
    fn draw_in_front(&self, frame: &mut Frame, wave: &Wave, nearest: &wgpu::TextureView, hides_later: bool) {
        self.draw_between(frame, &wave.readers, [&self.near, nearest]);
        if hides_later {
            let depth = Some((frame.depth_view, false));
            let mut pass = self.begin_pass(&mut frame.encoder, &[(frame.view, None)], depth, &self.everywhere);
            self.composite(&mut pass, &self.compositor().depth, [nearest; 2]);
        }
    }

    fn compositor(&self) -> &Compositor {
        self.compositor.get_or_init(|| {
            Compositor::new(
                &self.device, self.surface_format, &self.camera_bind_group_layout, &self.depth_range_layout,
            )
        })
    }

    fn bind_textures(&self, textures: [&wgpu::TextureView; 2]) -> wgpu::BindGroup {
        bind_textures(&self.device, &self.depth_range_layout, textures)
    }

    /// Cover the canvas with textures.
    fn composite(&self, pass: &mut wgpu::RenderPass, pipeline: &wgpu::RenderPipeline, textures: [&wgpu::TextureView; 2]) {
        self.cover(pass, pipeline, &self.bind_textures(textures));
    }

    fn cover(&self, pass: &mut wgpu::RenderPass, pipeline: &wgpu::RenderPipeline, textures: &wgpu::BindGroup) {
        pass.set_pipeline(pipeline);
        pass.set_bind_group(1, textures, &[]);
        pass.set_bind_group(2, &self.compositor().empty, &[]);
        pass.draw(0..3, 0..1);
    }

    fn draw_pictures(&self, pass: &mut wgpu::RenderPass, pictures: &[wgpu::BindGroup], pipeline: &wgpu::RenderPipeline) {
        for picture in pictures { self.cover(pass, pipeline, picture); }
    }

    /// A pass with all that visuals need. `depth` is where to test and write depth, and
    /// whether to clear it first.
    fn begin_pass<'a>(
        &self,
        encoder: &'a mut wgpu::CommandEncoder,
        colors: &[Color],
        depth: Option<(&wgpu::TextureView, bool)>,
        depth_range: &wgpu::BindGroup,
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
        pass.set_bind_group(3, depth_range, &[]);
        pass
    }

    /// A pass to the canvas, with depth. With `clear`, it starts from that color and without
    /// anything in the depth buffer.
    fn begin_canvas_pass<'a>(&self, frame: &'a mut Frame, clear: Option<wgpu::Color>) -> wgpu::RenderPass<'a> {
        let depth = Some((frame.depth_view, clear.is_some()));
        self.begin_pass(&mut frame.encoder, &[(frame.view, clear)], depth, &self.everywhere)
    }

    /// A pass to a layer, which starts empty.
    fn begin_layer_pass<'a>(
        &self, encoder: &'a mut wgpu::CommandEncoder, layer: &Layer, depth_range: &wgpu::BindGroup,
    ) -> wgpu::RenderPass<'a> {
        let color = (&layer.color.view, Some(wgpu::Color::TRANSPARENT));
        self.begin_pass(encoder, &[color], Some((&layer.depth.view, true)), depth_range)
    }

    /// Draw visuals to the canvas, with depth.
    fn draw(&self, frame: &mut Frame, visuals: &[usize], clear: Option<wgpu::Color>) {
        let scene = frame.scene;
        scene.draw(visuals, None, &mut self.begin_canvas_pass(frame, clear));
    }

    /// Draw visuals that read depth, if there are any, as far as they're between two depths.
    fn draw_between(&self, frame: &mut Frame, visuals: &[usize], depths: [&wgpu::TextureView; 2]) {
        if visuals.is_empty() {
            return;
        }
        let depth_range = self.bind_textures(depths);
        let mut pass = self.begin_pass(&mut frame.encoder, &[(frame.view, None)], None, &depth_range);
        frame.scene.draw(visuals, None, &mut pass);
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

/// A bind group of two textures: the depth range for visuals, or what to composite.
fn bind_textures(
    device: &wgpu::Device, layout: &wgpu::BindGroupLayout, textures: [&wgpu::TextureView; 2],
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Depth Range Bind Group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(textures[0]) },
            wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::TextureView(textures[1]) },
        ],
    })
}
