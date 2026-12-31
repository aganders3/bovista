//! Core visual abstraction and vertex buffer utilities.
//!
//! This module defines the [`Visual`] trait that all renderable objects must implement,
//! along with utilities for defining custom vertex layouts.

use crate::transparency::{Part, Transparency};
use crate::visuals::clip_region::{ClipRegion, ClipSpace};
use glam::Mat4;
use wgpu::RenderPass;

/// Describes the format of a single vertex attribute.
///
/// This enum provides a platform-independent way to describe vertex data
/// that gets mapped to WGPU vertex formats.
#[derive(Clone, Debug)]
pub enum VertexFormat {
    Float32,
    Float32x2,
    Float32x3,
    Float32x4,
    Uint32,
    Uint32x2,
    Uint32x3,
    Uint32x4,
}

impl VertexFormat {
    /// The one with this name in the Python and JavaScript packages, which is WebGPU's. Case
    /// doesn't matter.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name.to_lowercase().as_str() {
            "float32" => Ok(Self::Float32),
            "float32x2" => Ok(Self::Float32x2),
            "float32x3" => Ok(Self::Float32x3),
            "float32x4" => Ok(Self::Float32x4),
            "uint32" => Ok(Self::Uint32),
            "uint32x2" => Ok(Self::Uint32x2),
            "uint32x3" => Ok(Self::Uint32x3),
            "uint32x4" => Ok(Self::Uint32x4),
            _ => Err(format!("a vertex format must be 'Float32' or 'Uint32', or either with 'x2', 'x3' or 'x4', not '{name}'")),
        }
    }

    pub fn to_wgpu(&self) -> wgpu::VertexFormat {
        match self {
            VertexFormat::Float32 => wgpu::VertexFormat::Float32,
            VertexFormat::Float32x2 => wgpu::VertexFormat::Float32x2,
            VertexFormat::Float32x3 => wgpu::VertexFormat::Float32x3,
            VertexFormat::Float32x4 => wgpu::VertexFormat::Float32x4,
            VertexFormat::Uint32 => wgpu::VertexFormat::Uint32,
            VertexFormat::Uint32x2 => wgpu::VertexFormat::Uint32x2,
            VertexFormat::Uint32x3 => wgpu::VertexFormat::Uint32x3,
            VertexFormat::Uint32x4 => wgpu::VertexFormat::Uint32x4,
        }
    }

    pub fn size(&self) -> u64 {
        match self {
            VertexFormat::Float32 | VertexFormat::Uint32 => 4,
            VertexFormat::Float32x2 | VertexFormat::Uint32x2 => 8,
            VertexFormat::Float32x3 | VertexFormat::Uint32x3 => 12,
            VertexFormat::Float32x4 | VertexFormat::Uint32x4 => 16,
        }
    }
}

/// Describes a vertex attribute for dynamic vertex buffer layouts
#[derive(Clone, Debug)]
pub struct VertexAttribute {
    pub location: u32,
    pub format: VertexFormat,
    /// Where it starts in a vertex, in bytes.
    pub offset: u64,
}

/// Describes a complete vertex buffer layout
#[derive(Clone, Debug)]
pub struct VertexBufferLayout {
    pub attributes: Vec<VertexAttribute>,
    /// Bytes from one vertex to the next.
    pub stride: u64,
}

impl VertexBufferLayout {
    /// Attributes that follow each other without gaps, as (location, format).
    pub fn packed(attributes: &[(u32, VertexFormat)]) -> Self {
        let mut stride = 0;
        let attributes = attributes
            .iter()
            .map(|(location, format)| {
                let offset = stride;
                stride += format.size();
                VertexAttribute { location: *location, format: format.clone(), offset }
            })
            .collect();
        Self { attributes, stride }
    }

    /// From a (location, name of the format, offset) for each attribute.
    pub fn from_names(stride: u64, attributes: &[(u32, String, u64)]) -> Result<Self, String> {
        if stride == 0 {
            return Err("stride must be more than 0".into());
        }
        let attributes = attributes
            .iter()
            .map(|(location, format, offset)| {
                Ok(VertexAttribute { location: *location, format: VertexFormat::from_name(format)?, offset: *offset })
            })
            .collect::<Result<_, String>>()?;
        Ok(Self { attributes, stride })
    }

    pub fn to_wgpu(&self) -> wgpu::VertexBufferLayout<'static> {
        let wgpu_attributes: Vec<wgpu::VertexAttribute> = self
            .attributes
            .iter()
            .map(|attribute| wgpu::VertexAttribute {
                format: attribute.format.to_wgpu(),
                offset: attribute.offset,
                shader_location: attribute.location,
            })
            .collect();

        // SAFETY: We leak the attributes vec to get a 'static lifetime
        // This is acceptable because vertex layouts are typically created once
        // and used throughout the application lifetime
        let static_attributes = Box::leak(wgpu_attributes.into_boxed_slice());

        wgpu::VertexBufferLayout {
            array_stride: self.stride,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: static_attributes,
        }
    }
}

/// Transform state for a visual
#[derive(Clone, Debug)]
pub struct Transform {
    pub matrix: Mat4,
}

impl Transform {
    pub fn identity() -> Self {
        Self {
            matrix: Mat4::IDENTITY,
        }
    }

    /// From the rows of a matrix that takes (x, y, z, 1) to world space.
    pub fn from_rows(rows: &[[f32; 4]; 4]) -> Self {
        Self { matrix: Mat4::from_cols_array_2d(rows).transpose() }
    }
}

impl Default for Transform {
    fn default() -> Self {
        Self::identity()
    }
}

/// Information about the current camera and viewport for LOD selection and culling
#[derive(Debug, Clone, PartialEq)]
pub struct CameraInfo {
    /// Camera position in world space
    pub position: glam::Vec3,
    /// Camera target/look-at point in world space
    pub target: glam::Vec3,
    /// Field of view in radians (vertical)
    pub fov_y: f32,
    /// Viewport width in pixels
    pub viewport_width: u32,
    /// Viewport height in pixels
    pub viewport_height: u32,
    /// View frustum planes for culling
    pub frustum: crate::camera::FrustumPlanes,
    /// Projection mode
    pub projection_mode: crate::ProjectionMode,
    /// Orthographic view height (only used when projection_mode is Orthographic)
    pub ortho_height: f32,
    /// Combined view * projection matrix. The renderer writes this to its
    /// shared camera UBO once per frame; visuals that need it (e.g. for
    /// CPU-side LOD selection from camera distance) read it here without
    /// having to inspect the bound bind group.
    pub view_proj: glam::Mat4,
    /// Transform from the space `position`, `target`, `frustum` and
    /// `view_proj` are expressed in to world space. Identity unless this came
    /// from [`CameraInfo::in_local_space`]; lets LOD selection measure sizes
    /// and distances in world units whatever the visual's transform.
    pub model: glam::Mat4,
}

impl CameraInfo {
    /// Describe `camera` rendering to a `width` × `height` viewport.
    pub fn new(camera: &crate::Camera, width: u32, height: u32) -> Self {
        Self {
            position: camera.position,
            target: camera.target,
            fov_y: camera.fov_y,
            viewport_width: width,
            viewport_height: height,
            frustum: camera.frustum_planes(),
            projection_mode: camera.projection_mode,
            ortho_height: camera.ortho_height,
            view_proj: camera.view_projection_matrix(),
            model: Mat4::IDENTITY,
        }
    }

    /// The same camera seen from a visual's local space, so a visual can do
    /// all its culling and ray setup in untransformed data coordinates.
    pub fn in_local_space(&self, transform: &Transform) -> Self {
        let inverse = transform.matrix.inverse();
        let view_proj = self.view_proj * transform.matrix;
        Self {
            position: inverse.transform_point3(self.position),
            target: inverse.transform_point3(self.target),
            frustum: crate::camera::FrustumPlanes::from_view_projection_matrix(&view_proj),
            view_proj,
            model: self.model * transform.matrix,
            ..self.clone()
        }
    }
}

/// How a visual's fragments combine with what's already in the framebuffer.
///
/// `Normal` is standard (premultiplied) alpha compositing — the default.
/// `NormalNoDepth` is the same but ignores and doesn't write depth, so visuals
/// composite strictly in scene order.
/// `Additive` sums contributions (`src + dst`), which is commutative and thus
/// order-independent; it is the basis for multi-channel compositing (render one
/// visual per channel, additively blended). `Opaque` replaces what's there;
/// `Minimum` and `Multiplicative` take the per-channel minimum and product.
/// `AdditiveNoDepth` and `OpaqueNoDepth` are to those what `NormalNoDepth` is to
/// `Normal`. `Normal` and `Opaque` hide what's behind them if it's drawn later,
/// `Additive` doesn't; all three are hidden by what's in front.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, Default)]
pub enum BlendMode {
    #[default]
    Normal,
    Additive,
    NormalNoDepth,
    Opaque,
    Minimum,
    Multiplicative,
    AdditiveNoDepth,
    OpaqueNoDepth,
}

impl BlendMode {
    /// Whether what's in front hides what's drawn with this.
    pub(crate) fn tests_depth(self) -> bool {
        matches!(self, Self::Normal | Self::Opaque | Self::Additive)
    }
}

/// What a visual has to do with depth, which decides when it's drawn.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum DepthUse {
    /// Drawn after all visuals that come before it, and before all that come after it. If it
    /// `tests_depth`, what's in front of it still hides it.
    InOrder { tests_depth: bool },
    /// Hides what's behind it. If `see_through`, what's behind it may still show.
    Writes { see_through: bool },
    /// Fills space, and reads the depth of visuals that write it, to tell how much of it
    /// is in front of them. So those are drawn first.
    Reads,
}

impl DepthUse {
    pub fn is_see_through(self) -> bool {
        self == Self::Writes { see_through: true }
    }

    /// For visuals whose blend mode decides whether they write depth.
    pub fn of(mode: BlendMode) -> Self {
        match mode {
            BlendMode::Normal => Self::Writes { see_through: true },
            BlendMode::Opaque => Self::Writes { see_through: false },
            _ => Self::InOrder { tests_depth: mode.tests_depth() },
        }
    }
}

/// How the virtual-texture fragment shader turns an atlas sample into a color.
///
/// `Intensity` is the classic path: normalize the raw value by the contrast
/// limits, then look it up in the colormap LUT. `LabelHash` treats the raw
/// value as an integer segmentation ID (napari "Auto" mode): ID 0 is
/// transparent background, and any other ID is hashed to a stable colormap
/// coordinate. `LabelTable` uses the raw value as an index into the colormap,
/// so the host owns the exact ID → color mapping; entries with alpha 0 are
/// treated as background. `Rgba` is for atlases that hold
/// colors, and what those start with: the contrast limits apply to each channel, which
/// then goes through that channel of the colormap.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Default)]
pub enum ColorMode {
    #[default]
    Intensity,
    LabelHash,
    LabelTable,
    Rgba,
}

impl ColorMode {
    /// Encoding shared with the shader's `color_mode` uniform.
    pub fn as_u32(self) -> u32 {
        match self {
            ColorMode::Intensity => 0,
            ColorMode::LabelHash => 1,
            ColorMode::LabelTable => 2,
            ColorMode::Rgba => 3,
        }
    }
}

/// `Send` and `Sync`, except on WASM, where wgpu's types aren't.
#[cfg(not(target_arch = "wasm32"))]
pub trait MaybeSendSync: Send + Sync {}
#[cfg(not(target_arch = "wasm32"))]
impl<T: Send + Sync> MaybeSendSync for T {}
#[cfg(target_arch = "wasm32")]
pub trait MaybeSendSync {}
#[cfg(target_arch = "wasm32")]
impl<T> MaybeSendSync for T {}

/// What every visual has.
#[derive(Clone, Debug)]
pub struct Base {
    pub visible: bool,
    /// For debugging.
    pub name: String,
}

impl Base {
    pub fn new(name: &str) -> Self {
        Self { visible: true, name: name.to_string() }
    }
}

/// Base trait for all visual objects that can be rendered in a scene
pub trait Visual: MaybeSendSync {
    fn base(&self) -> &Base;
    fn base_mut(&mut self) -> &mut Base;

    /// Prepare the visual for rendering (called once per frame before render)
    /// This is where uniform buffers should be updated, etc.
    /// Camera info is provided for visuals that need LOD selection or culling
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo);

    /// Called when the scene no longer prepares the visual, as it was hidden or removed.
    /// Visuals that load data should stop asking for it. `prepare` starts that again.
    fn stop_loading(&mut self) {}

    /// Render the visual to the given render pass
    /// Note: This method cannot take 'self by reference with a lifetime
    /// because it needs to work with Mutex guards in the scene graph
    fn render(&self, render_pass: &mut RenderPass);

    /// Get ready to draw this part too. Called for each part that's needed after `prepare`, for visuals that are
    /// see-through according to [`depth_use`](Self::depth_use), unless the scene's
    /// [`Transparency`](crate::Transparency) is `InOrder`.
    fn prepare_part(&mut self, _device: &wgpu::Device, _part: Part) {}

    /// Draw a part of the visual, in a pass with the targets for that. If it isn't
    /// implemented, all of the visual counts as opaque.
    fn render_part(&self, render_pass: &mut RenderPass, part: Part) {
        if part == Part::Opaque { self.render(render_pass); }
    }

    /// Whether to draw it only once to sort it with other visuals, because drawing it again for
    /// each [`Part`] would take too long. The renderer then keeps a picture of it, with depth,
    /// and has no use for `prepare_part` and `render_part`.
    fn is_drawn_once(&self, _transparency: Transparency) -> bool { false }

    /// What the visual, as last prepared, does with depth.
    fn depth_use(&self) -> DepthUse {
        DepthUse::of(BlendMode::Normal)
    }

    fn is_visible(&self) -> bool {
        self.base().visible
    }

    fn set_visible(&mut self, visible: bool) {
        self.base_mut().visible = visible;
    }

    fn name(&self) -> &str {
        &self.base().name
    }

    fn set_name(&mut self, name: String) {
        self.base_mut().name = name;
    }
}

/// Where a [`Styled`] visual is, and how it's combined with what's behind it.
#[derive(Clone, Debug)]
pub struct Style {
    pub(crate) transform: Transform,
    pub(crate) blend_mode: BlendMode,
    pub(crate) opacity: f32,
    pub(crate) clip_region: Option<(ClipRegion, ClipSpace)>,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            transform: Transform::identity(),
            blend_mode: BlendMode::Normal,
            opacity: 1.0,
            clip_region: None,
        }
    }
}

/// Visuals that can be moved, blended and cut.
pub trait Styled: Visual {
    fn style(&self) -> &Style;
    fn style_mut(&mut self) -> &mut Style;

    /// Place the visual in the world.
    fn set_transform(&mut self, transform: Transform) {
        self.style_mut().transform = transform;
    }

    fn transform(&self) -> &Transform {
        &self.style().transform
    }

    fn set_blend_mode(&mut self, mode: BlendMode) {
        self.style_mut().blend_mode = mode;
    }

    fn blend_mode(&self) -> BlendMode {
        self.style().blend_mode
    }

    /// Set the opacity multiplier, from 0 to 1.
    fn set_opacity(&mut self, opacity: f32) {
        self.style_mut().opacity = opacity.clamp(0.0, 1.0);
    }

    fn opacity(&self) -> f32 {
        self.style().opacity
    }

    /// Only show what's inside a region, instead of the one before. Tiles outside of it aren't
    /// loaded. Images, volumes, lines and surfaces are cut; markers and sprites are shown if
    /// their position is inside. Regions in world space have no effect on geometry in screen
    /// space.
    fn set_clip_region(&mut self, region: ClipRegion, space: ClipSpace) {
        self.style_mut().clip_region = Some((region, space));
    }

    /// Show everything again.
    fn clear_clip_region(&mut self) {
        self.style_mut().clip_region = None;
    }
}
