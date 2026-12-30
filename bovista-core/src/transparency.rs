//! See-through surfaces behind each other, whatever order they're drawn in.
//!
//! With a depth buffer alone, a see-through surface either hides one behind it or not,
//! depending on which is drawn first. [`Transparency`] has two ways around that. In both,
//! fragments that are opaque are drawn first, with depth, as ever. Only the others, in front
//! of those, are special.
//!
//! The renderer draws them in its `draw_weighted` and `draw_peeled`. A visual has a pipeline for
//! each [`Part`] of itself that it's asked for.

use crate::visual::BlendMode;
use crate::visuals::gpu_structs::{blend_state, depth_state, DEPTH_FORMAT};

/// What becomes of see-through surfaces that are behind each other. That's visuals with
/// [`BlendMode::Normal`], except those that fill space.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum Transparency {
    /// They're blended in the order they are drawn in. What's drawn after something in front
    /// of it is hidden. The fastest.
    #[default]
    InOrder,
    /// Weighted, blended order-independent transparency: their average color, in which what's
    /// near the camera counts for more. Fast, however many there are, but only approximate:
    /// it's hard to see what's in front.
    Weighted,
    /// Depth peeling: the nearest `layers` surfaces at each pixel are blended from back to
    /// front, which is exact. Those behind them are left out. Draws everything once per layer,
    /// each of which also takes the memory of a canvas and its depth.
    Peeled {
        /// From 1 to [`Transparency::MAX_LAYERS`]. Counts as the nearest if it isn't.
        layers: u32,
    },
}

impl Transparency {
    pub const DEFAULT_LAYERS: u32 = 4;
    pub const MAX_LAYERS: u32 = 32;

    /// What visuals have to be able to draw.
    pub(crate) fn parts(self) -> &'static [Part] {
        match self {
            Self::InOrder => &[],
            Self::Weighted => &[Part::Opaque, Part::Weighted],
            Self::Peeled { .. } => &[Part::Opaque, Part::Peeled],
        }
    }
}

/// Some of a visual's fragments, and how to draw them. The shader functions for each are in
/// `surfaces.wgsl`.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Part {
    /// Those that hide what's behind them, to the canvas.
    Opaque,
    /// The others, added up in the textures for [`Transparency::Weighted`].
    Weighted,
    /// Of the others, the nearest that's behind the depth in bind group 3, to a layer.
    Peeled,
}

impl Part {
    /// Whether a visual with this opacity can have any such fragments.
    pub(crate) fn may_show(self, opacity: f32) -> bool {
        self != Self::Opaque || opacity >= OPAQUE
    }
}

/// What's at least this opaque hides what's behind it. The rest rounds to that.
const OPAQUE: f32 = 0.998;

const SUM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const REVEALED_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R16Float;

/// What a pipeline of a visual is for.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Drawing {
    Whole(BlendMode),
    Part(Part),
}

impl Drawing {
    /// The end of the name of the fragment entry point.
    pub fn suffix(self) -> &'static str {
        match self {
            Self::Whole(_) => "",
            Self::Part(Part::Opaque) => "_opaque",
            Self::Part(Part::Weighted) => "_weighted",
            Self::Part(Part::Peeled) => "_peeled",
        }
    }

    pub fn targets(self, surface_format: wgpu::TextureFormat) -> Vec<Option<wgpu::ColorTargetState>> {
        use wgpu::{BlendComponent, BlendFactor, BlendOperation};
        let target = |format, blend| Some(wgpu::ColorTargetState { format, blend, write_mask: wgpu::ColorWrites::ALL });
        match self {
            Self::Whole(mode) => vec![target(surface_format, Some(blend_state(mode)))],
            Self::Part(Part::Opaque) => vec![target(surface_format, Some(blend_state(BlendMode::Normal)))],
            Self::Part(Part::Weighted) => {
                let multiply = BlendComponent {
                    src_factor: BlendFactor::Zero,
                    dst_factor: BlendFactor::OneMinusSrc,
                    operation: BlendOperation::Add,
                };
                vec![
                    target(SUM_FORMAT, Some(blend_state(BlendMode::Additive))),
                    target(REVEALED_FORMAT, Some(wgpu::BlendState { color: multiply, alpha: multiply })),
                ]
            }
            Self::Part(Part::Peeled) => vec![target(surface_format, None)],
        }
    }

    pub fn depth_state(self) -> wgpu::DepthStencilState {
        match self {
            Self::Whole(mode) => depth_state(mode),
            Self::Part(part) => wgpu::DepthStencilState {
                depth_write_enabled: part != Part::Weighted,
                ..depth_state(BlendMode::Normal)
            },
        }
    }
}

/// `surfaces.wgsl` and `source`, with an entry point for each part of the surfaces in it. Each is the name of a
/// function without `surface_`, and the type of what that takes, which has a `clip_position`.
pub(crate) fn with_parts(source: &str, surfaces: &[(&str, &str)]) -> String {
    let mut source = format!("const OPAQUE = {OPAQUE};\n{}{source}", include_str!("shaders/surfaces.wgsl"));
    for (name, input) in surfaces {
        source += &format!(
            "
@fragment
fn fs_{name}_opaque(in: {input}) -> WithDepth {{
    return opaque_part(surface_{name}(in));
}}
@fragment
fn fs_{name}_weighted(in: {input}) -> Weighted {{
    return weighted_part(surface_{name}(in));
}}
@fragment
fn fs_{name}_peeled(in: {input}) -> WithDepth {{
    return peeled_part(surface_{name}(in), in.clip_position.xy);
}}
"
        );
    }
    source
}

/// A texture to draw to and then read, with the views for that.
pub(crate) struct Target {
    pub view: wgpu::TextureView,
    /// Without the stencil, if it has one.
    pub readable: wgpu::TextureView,
}

impl Target {
    pub fn new(device: &wgpu::Device, label: &str, size: wgpu::Extent3d, format: wgpu::TextureFormat) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let readable = if format.has_depth_aspect() { depth_only(&view) } else { view.clone() };
        Self { view, readable }
    }
}

/// What shaders can read of a texture with depth and stencil.
pub(crate) fn depth_only(view: &wgpu::TextureView) -> wgpu::TextureView {
    view.texture().create_view(&wgpu::TextureViewDescriptor {
        aspect: wgpu::TextureAspect::DepthOnly,
        ..Default::default()
    })
}

/// A color and its depth.
pub(crate) struct Layer {
    pub color: Target,
    pub depth: Target,
}

/// What [`Transparency::Weighted`] adds up.
pub(crate) struct Sums {
    /// Of the premultiplied colors times their weights.
    pub colors: Target,
    /// How much of what's behind shows.
    pub revealed: Target,
}

/// Textures as large as the canvas to draw to on the way. Each only exists once needed, and
/// as long as it's of use.
#[derive(Default)]
pub(crate) struct Textures {
    size: wgpu::Extent3d,
    /// Mostly for the depth, before what has it is drawn to the canvas.
    scratch: Option<Layer>,
    layers: Vec<Layer>,
    sums: Option<Sums>,
}

impl Textures {
    /// Forget those that don't fit `size`, or that drawing with `transparency` doesn't need.
    pub fn keep(&mut self, size: wgpu::Extent3d, transparency: Transparency) {
        if self.size != size {
            *self = Self { size, ..Self::default() };
        }
        match transparency {
            Transparency::Peeled { layers } => self.layers.truncate(layers as usize),
            _ => self.layers.clear(),
        }
        if transparency != Transparency::Weighted {
            self.sums = None;
        }
    }

    fn layer(device: &wgpu::Device, size: wgpu::Extent3d, surface_format: wgpu::TextureFormat) -> Layer {
        Layer {
            color: Target::new(device, "Layer Color Texture", size, surface_format),
            depth: Target::new(device, "Layer Depth Texture", size, DEPTH_FORMAT),
        }
    }

    pub fn scratch(&mut self, device: &wgpu::Device, surface_format: wgpu::TextureFormat) -> &Layer {
        let size = self.size;
        self.scratch.get_or_insert_with(|| Self::layer(device, size, surface_format))
    }

    pub fn layers(&mut self, device: &wgpu::Device, surface_format: wgpu::TextureFormat, count: usize) -> &[Layer] {
        while self.layers.len() < count {
            self.layers.push(Self::layer(device, self.size, surface_format));
        }
        &self.layers[..count]
    }

    pub fn sums(&mut self, device: &wgpu::Device) -> &Sums {
        let size = self.size;
        self.sums.get_or_insert_with(|| Sums {
            colors: Target::new(device, "Weighted Sum Texture", size, SUM_FORMAT),
            revealed: Target::new(device, "Revealed Texture", size, REVEALED_FORMAT),
        })
    }
}

/// Pipelines that put textures on the canvas. They need a bind group with two textures at
/// slot 1, and leave the camera at slot 0 for visuals that are drawn after them.
pub(crate) struct Compositor {
    /// Blends the first texture, a layer.
    pub layer: wgpu::RenderPipeline,
    /// Blends what the [`Sums`] say.
    pub weighted: wgpu::RenderPipeline,
    /// Copies the depth in the first texture, in a pass that also has a color.
    pub depth: wgpu::RenderPipeline,
}

impl Compositor {
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_layout: &wgpu::BindGroupLayout,
        textures_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Composite Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shaders/composite.wgsl").into()),
        });
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Composite Pipeline Layout"),
            bind_group_layouts: &[camera_layout, textures_layout],
            push_constant_ranges: &[],
        });
        let pipeline = |entry, write_mask, depth_stencil| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Composite Pipeline"),
                layout: Some(&layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: surface_format,
                        blend: Some(blend_state(BlendMode::Normal)),
                        write_mask,
                    })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState::default(),
                depth_stencil,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        };
        let copy = wgpu::DepthStencilState {
            depth_compare: wgpu::CompareFunction::Always,
            ..depth_state(BlendMode::Normal)
        };
        Self {
            layer: pipeline("fs_layer", wgpu::ColorWrites::ALL, None),
            weighted: pipeline("fs_weighted", wgpu::ColorWrites::ALL, None),
            depth: pipeline("fs_depth", wgpu::ColorWrites::empty(), Some(copy)),
        }
    }
}
