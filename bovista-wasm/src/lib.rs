//! JavaScript bindings for bovista
//!
//! The `bovista` package on npm: thin wrappers around the `bovista` crate, made with
//! wasm-bindgen. Empty on other targets, where visuals are shared in another way.
#![cfg(target_arch = "wasm32")]

use bovista_core::packing::{self, TileLoader};
use bovista_core::prelude::*;
use bovista_core::scene::{borrow_mut, share, Shared};
use bovista_core::visuals::custom;
use bovista_core::visuals::geometry::{Marker, MeshVertex, Segment, Sprite, Symbol};
use bovista_core::visuals::gpu_structs::TileKey;
use bovista_core::visuals::primitives::ColorVertex;
use bovista_core::{
    AtlasOptions, BlendMode, Camera, ClipRegion, ClipSpace, Custom, Image, LabelVolume, Labels, Lines, LodLevelConfig, Markers, Mesh,
    Points, ProjectionMode, Renderer, Scene, Segments, SlicePlane, Sprites, SurfaceColor, Transform,
    Transparency, VertexBufferLayout, Viewport, Volume, VolumeDebug, VolumeRendering,
};
use std::sync::{Arc, Mutex};
use wasm_bindgen::prelude::*;
use web_sys::console;

/// Converts between enums with the same variants.
macro_rules! same_variants {
    ($from:ty => $to:ty: $($variant:ident),+) => {
        impl From<$from> for $to {
            fn from(value: $from) -> Self {
                match value { $(<$from>::$variant => Self::$variant),+ }
            }
        }
    };
}

/// Camera projection mode
#[wasm_bindgen(js_name = "ProjectionMode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsProjectionMode {
    /// Perspective projection with field of view
    Perspective = 0,
    /// Orthographic projection with fixed size
    Orthographic = 1,
}

same_variants!(JsProjectionMode => ProjectionMode: Perspective, Orthographic);
same_variants!(ProjectionMode => JsProjectionMode: Perspective, Orthographic);

/// How a visual composites with the framebuffer. `Additive` (order-independent)
/// is the basis for multi-channel compositing.
#[wasm_bindgen(js_name = "BlendMode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsBlendMode {
    Normal = 0,
    Additive = 1,
    /// Like Normal but ignores depth: visuals composite in scene order.
    NormalNoDepth = 2,
    /// Replace what's already drawn.
    Opaque = 3,
    /// Per-channel minimum with what's already drawn.
    Minimum = 4,
    /// Per-channel product with what's already drawn.
    Multiplicative = 5,
    /// Like Additive but ignores depth.
    AdditiveNoDepth = 6,
    /// Like Opaque but ignores depth.
    OpaqueNoDepth = 7,
}

same_variants!(JsBlendMode => BlendMode: Normal, Additive, NormalNoDepth, Opaque, Minimum, Multiplicative,
    AdditiveNoDepth, OpaqueNoDepth);

fn js_error(message: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&message.to_string()).into()
}

/// Call `f` with a visual.
fn with<T: ?Sized, R>(visual: &Shared<T>, f: impl FnOnce(&mut T) -> R) -> Result<R, JsValue> {
    Ok(f(&mut *borrow_mut(visual).map_err(js_error)?))
}

/// A flat array as rows of `N`.
fn rows<'a, const N: usize, T>(name: &str, flat: &'a [T]) -> Result<&'a [[T; N]], JsValue> {
    match flat.as_chunks() {
        (rows, []) => Ok(rows),
        _ => Err(js_error(format!("{name} must hold {N} values per row, got {} in total", flat.len()))),
    }
}

/// `N` values, as in a vector or a color.
fn fixed<const N: usize, T: Copy>(name: &str, values: &[T]) -> Result<[T; N], JsValue> {
    values.try_into().map_err(|_| js_error(format!("{name} must have {N} values, got {}", values.len())))
}

/// A row-major 4x4 matrix as a transform.
fn transform(matrix: &[f32]) -> Result<Transform, JsValue> {
    let matrix: [f32; 16] = fixed("matrix", matrix)?;
    Ok(Transform::from_rows(&std::array::from_fn(|row| std::array::from_fn(|column| matrix[4 * row + column]))))
}

/// Draw `visual` in the whole canvas, or in the part of it given by
/// `[x, y, width, height]` in pixels from the top left.
fn add_to(viewer: &mut JsViewer, visual: Shared<dyn Visual>, viewport: Option<Vec<u32>>) -> Result<(), JsValue> {
    let Some(viewport) = viewport else {
        viewer.scene.add(visual);
        return Ok(());
    };
    let [x, y, width, height] = fixed("viewport", &viewport)?;
    viewer.scene.add_in_viewport(visual, Viewport { x, y, width, height });
    Ok(())
}

/// JavaScript viewer for Bovista
#[wasm_bindgen(js_name = "Viewer")]
pub struct JsViewer {
    renderer: Renderer,
    camera: Camera,
    scene: Scene,
    surface: wgpu::Surface<'static>,
    config: wgpu::SurfaceConfiguration,
    depth_texture: wgpu::TextureView,
    background: wgpu::Color,
    /// The first error of the GPU since `takeError`.
    gpu_error: Arc<Mutex<Option<String>>>,
}

#[wasm_bindgen]
impl JsViewer {
    /// Create a new viewer from a canvas element ID
    ///
    /// This will initialize WebGPU and set up the render context
    pub async fn new(canvas_id: &str) -> Result<JsViewer, JsValue> {
        // Set up panic hook for better error messages
        console_error_panic_hook::set_once();

        // Get the canvas element
        let window = web_sys::window().ok_or("No window")?;
        let document = window.document().ok_or("No document")?;
        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or("Canvas not found")?
            .dyn_into::<web_sys::HtmlCanvasElement>()?;

        let width = canvas.width().max(1);
        let height = canvas.height().max(1);

        console::log_1(&format!("Initializing Bovista viewer: {}x{}", width, height).into());

        // Request WebGPU adapter and device
        let instance = wgpu::Instance::default();

        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| js_error(format!("Failed to create surface: {e:?}")))?;

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::default(),
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .map_err(|_| JsValue::from_str("Failed to find adapter"))?;

        let adapter_limits = adapter.limits();
        let (device, queue) = adapter
            .request_device(
                &wgpu::DeviceDescriptor {
                    label: None,
                    required_features: adapter.features() & bovista_core::visuals::OPTIONAL_FEATURES,
                    required_limits: wgpu::Limits {
                        // Inherit the adapter's buffer size limit so large atlas textures
                        // and staging buffers don't hit the conservative 256 MB default.
                        max_buffer_size: adapter_limits.max_buffer_size,
                        ..wgpu::Limits::downlevel_webgl2_defaults()
                            .using_resolution(adapter_limits)
                    },
                    memory_hints: wgpu::MemoryHints::default(),
                    trace: wgpu::Trace::Off,
                },
            )
            .await
            .map_err(|e| JsValue::from_str(&format!("Failed to request device: {:?}", e)))?;

        // These come after the call that caused them, so that can't fail. Most repeat every
        // frame, and are due to the first.
        let gpu_error = Arc::new(Mutex::new(None));
        let first_error = gpu_error.clone();
        device.on_uncaptured_error(Box::new(move |error| {
            let mut first = first_error.lock().unwrap();
            if first.is_none() {
                let message = error.to_string();
                console::error_1(&format!("WebGPU: {message}").into());
                *first = Some(message);
            }
        }));

        let surface_caps = surface.get_capabilities(&adapter);
        // The one that the browser prefers. None are sRGB.
        let surface_format = surface_caps.formats[0];

        let config = wgpu::SurfaceConfiguration {
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            format: surface_format,
            width,
            height,
            present_mode: surface_caps.present_modes[0],
            alpha_mode: surface_caps.alpha_modes[0],
            view_formats: vec![],
            desired_maximum_frame_latency: 2,
        };

        surface.configure(&device, &config);

        console::log_1(&format!("WebGPU initialized with format: {:?}", surface_format).into());

        // Create renderer
        let renderer = Renderer::new(device, queue, surface_format).await;
        let camera = Camera::new(width as f32 / height as f32);
        let scene = Scene::new();

        // Create depth texture
        let depth_texture = renderer.create_depth_texture(width, height);

        Ok(Self {
            renderer,
            camera,
            scene,
            surface,
            config,
            depth_texture,
            background: wgpu::Color {
                r: 0.05098,  // #0d1117 page background
                g: 0.06667,
                b: 0.09020,
                a: 1.0,
            },
            gpu_error,
        })
    }

    /// The first error of the GPU since the last call, if any, such as "Out of Memory" for
    /// a visual with too many tiles. What it's about isn't drawn.
    #[wasm_bindgen(js_name = takeError)]
    pub fn take_error(&self) -> Option<String> {
        self.gpu_error.lock().unwrap().take()
    }

    /// Render a single frame
    #[wasm_bindgen(js_name = renderFrame)]
    pub fn render_frame(&mut self) -> Result<(), JsValue> {
        // Update camera uniforms
        self.renderer.update_camera(&self.camera);

        // Upload tiles, and work out which are wanted
        let camera_info = bovista_core::visual::CameraInfo::new(&self.camera, self.config.width, self.config.height);
        self.scene.prepare(self.renderer.device(), self.renderer.queue(), &camera_info);

        // Get current frame
        let output = self.surface
            .get_current_texture()
            .map_err(|e| JsValue::from_str(&format!("Failed to get surface texture: {:?}", e)))?;

        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());

        self.renderer.render(&self.scene, &view, &self.depth_texture, self.background);

        output.present();

        Ok(())
    }

    /// Set the color the canvas is cleared to, as display (sRGB) values in 0..1.
    #[wasm_bindgen(js_name = setBackgroundColor)]
    pub fn set_background_color(&mut self, r: f64, g: f64, b: f64) {
        self.background = wgpu::Color { r, g, b, a: 1.0 };
    }

    /// Set what becomes of see-through surfaces that are behind each other, such as
    /// `{ type: 'peeled', layers: 8 }`: at first `{ type: 'inOrder' }`.
    #[wasm_bindgen(js_name = setTransparency)]
    pub fn set_transparency(&mut self, transparency: &JsTransparency) -> Result<(), JsValue> {
        self.scene.set_transparency(Settings::new("transparency", transparency)?.transparency()?);
        Ok(())
    }

    /// Set the whole camera state at once. `position`, `target` and `up` are
    /// `[x, y, z]`.
    ///
    /// Pass `ortho_height` (world units across the viewport's height) for an
    /// orthographic view, or `fov_y` (degrees) for perspective. `mirrored` flips
    /// the view left-right. `aspect_ratio` is the width of the view over its
    /// height, by default that of the canvas.
    #[wasm_bindgen(js_name = setCamera)]
    #[allow(clippy::too_many_arguments)]
    pub fn set_camera(
        &mut self,
        position: &[f32], target: &[f32], up: &[f32],
        near: f32, far: f32,
        ortho_height: Option<f32>, fov_y: Option<f32>,
        mirrored: bool, aspect_ratio: Option<f32>,
    ) -> Result<(), JsValue> {
        let (position, target, up) =
            (fixed("position", position)?, fixed("target", target)?, fixed("up", up)?);
        let aspect_ratio = aspect_ratio.unwrap_or(self.config.width as f32 / self.config.height as f32);
        self.camera
            .set_view(position, target, up, near, far, ortho_height, fov_y, mirrored, aspect_ratio)
            .map_err(js_error)
    }

    /// Where the camera is. It starts at (0, 0, 5).
    #[wasm_bindgen(js_name = setCameraPosition)]
    pub fn set_camera_position(&mut self, x: f32, y: f32, z: f32) {
        self.camera.position = [x, y, z].into();
    }

    /// The point that the camera looks at, and turns around. It starts at the origin.
    #[wasm_bindgen(js_name = setCameraTarget)]
    pub fn set_camera_target(&mut self, x: f32, y: f32, z: f32) {
        self.camera.target = [x, y, z].into();
    }

    /// The direction that's up in the picture. It starts as +Y.
    #[wasm_bindgen(js_name = setCameraUp)]
    pub fn set_camera_up(&mut self, x: f32, y: f32, z: f32) {
        self.camera.up = [x, y, z].into();
    }

    /// Only what's between these distances from the camera is drawn. They start as 0.1 and 100.
    #[wasm_bindgen(js_name = setCameraClipPlanes)]
    pub fn set_camera_clip_planes(&mut self, near: f32, far: f32) {
        (self.camera.near, self.camera.far) = (near, far);
    }

    /// Perspective, which it starts with, or orthographic, which has a size of its own: the ortho height.
    #[wasm_bindgen(js_name = setCameraProjectionMode)]
    pub fn set_camera_projection_mode(&mut self, mode: JsProjectionMode) {
        self.camera.set_projection_mode(mode.into());
    }

    /// Perspective or orthographic.
    #[wasm_bindgen(js_name = getCameraProjectionMode)]
    pub fn get_camera_projection_mode(&self) -> JsProjectionMode {
        self.camera.projection_mode().into()
    }

    /// How much of the world an orthographic view shows from top to bottom.
    #[wasm_bindgen(js_name = setCameraOrthoHeight)]
    pub fn set_camera_ortho_height(&mut self, height: f32) {
        self.camera.set_ortho_height(height);
    }

    /// How much of the world an orthographic view shows from top to bottom.
    #[wasm_bindgen(js_name = getCameraOrthoHeight)]
    pub fn get_camera_ortho_height(&self) -> f32 {
        self.camera.ortho_height()
    }

    /// Turn around the target: `delta_x` about the world's Y axis, and `delta_y` up or down, in radians.
    #[wasm_bindgen(js_name = orbitCamera)]
    pub fn orbit_camera(&mut self, delta_x: f32, delta_y: f32) {
        self.camera.orbit(delta_x, delta_y);
    }

    /// Move the camera and its target sideways, in world units.
    #[wasm_bindgen(js_name = panCamera)]
    pub fn pan_camera(&mut self, delta_x: f32, delta_y: f32) {
        self.camera.pan(delta_x, delta_y);
    }

    /// Zoom in if `delta` is negative, or out: the distance to the target, or the ortho height,
    /// becomes 1.001 to the power of `delta` times what it was.
    #[wasm_bindgen(js_name = zoomCamera)]
    pub fn zoom_camera(&mut self, delta: f32) {
        self.camera.zoom(delta);
    }

    /// From the camera to its target.
    #[wasm_bindgen(js_name = getCameraDistance)]
    pub fn get_camera_distance(&self) -> f32 {
        self.camera.position.distance(self.camera.target)
    }

    /// Face an oblique slice plane head-on: position the camera `distance`
    /// away from `(cx, cy, cz)` along the slice normal `(nx, ny, nz)`.
    #[wasm_bindgen(js_name = alignCameraToSlice)]
    #[allow(clippy::too_many_arguments)]
    pub fn align_camera_to_slice(&mut self, cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32, distance: f32) {
        self.camera.look_along([cx, cy, cz].into(), [nx, ny, nz].into(), distance);
    }

    /// How many visuals there are, counting each viewport of one.
    #[wasm_bindgen(js_name = visualCount)]
    pub fn visual_count(&self) -> usize {
        self.scene.len()
    }

    /// Remove all visuals. They keep the tiles they have, and can be added again.
    #[wasm_bindgen(js_name = clearVisuals)]
    pub fn clear_visuals(&mut self) {
        self.scene.clear();
    }

    /// Resize the viewer when canvas dimensions change. Does nothing if either is 0.
    #[wasm_bindgen(js_name = resize)]
    pub fn resize(&mut self, width: u32, height: u32) {
        if width == 0 || height == 0 {
            return;
        }

        // Update surface configuration
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(self.renderer.device(), &self.config);

        // Recreate depth texture with new dimensions
        self.depth_texture = self.renderer.create_depth_texture(width, height);

        // Update camera aspect ratio
        self.camera.aspect_ratio = width as f32 / height as f32;
    }
}

/// Level metadata for multi-resolution LOD images
///
/// Describes a single LOD level in a chunked image.
#[wasm_bindgen(js_name = "LevelMetadata")]
#[derive(Clone)]
pub struct JsLevelMetadata {
    volume_size: [u32; 3],
    chunk_size: [u32; 3],
    voxel_size: [f32; 3],
    scale_factor: f32,
    translation: [f32; 3],
}

#[wasm_bindgen]
impl JsLevelMetadata {
    /// Construct a level descriptor. Each array is `[z, y, x]` numpy order.
    ///
    /// ```js
    /// new LevelMetadata(
    ///   [1024, 1024, 1024],   // volume_size:  voxel counts along z, y, x
    ///   [64, 64, 64],         // chunk_size:   tile voxel counts
    ///   [1.0, 1.0, 1.0],      // voxel_size:   world-space units per voxel
    ///   1.0,                  // scale_factor: relative to LOD 0
    ///   [0.0, 0.0, 0.0],      // translation:  world-space origin offset
    /// );
    /// ```
    #[wasm_bindgen(constructor)]
    pub fn new(
        volume_size: Vec<u32>,
        chunk_size: Vec<u32>,
        voxel_size: Vec<f32>,
        scale_factor: f32,
        translation: Vec<f32>,
    ) -> Result<JsLevelMetadata, JsValue> {
        Ok(Self {
            volume_size: fixed("volume_size", &volume_size)?,
            chunk_size: fixed("chunk_size", &chunk_size)?,
            voxel_size: fixed("voxel_size", &voxel_size)?,
            scale_factor,
            translation: fixed("translation", &translation)?,
        })
    }

    /// Volume shape as `[z, y, x]` voxel counts.
    #[wasm_bindgen(getter)]
    pub fn volume_size(&self) -> Vec<u32> {
        self.volume_size.to_vec()
    }

    /// Chunk shape as `[z, y, x]` voxel counts.
    #[wasm_bindgen(getter)]
    pub fn chunk_size(&self) -> Vec<u32> {
        self.chunk_size.to_vec()
    }

    /// Voxel size as `[z, y, x]` world-space units per voxel.
    #[wasm_bindgen(getter)]
    pub fn voxel_size(&self) -> Vec<f32> {
        self.voxel_size.to_vec()
    }

    /// How much larger its voxels are than those of the finest level.
    #[wasm_bindgen(getter)]
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }

    /// Where the first voxel starts, as `[z, y, x]` in world-space units.
    #[wasm_bindgen(getter)]
    pub fn translation(&self) -> Vec<f32> {
        self.translation.to_vec()
    }
}

impl JsLevelMetadata {
    fn to_lod_level_config(&self) -> LodLevelConfig {
        LodLevelConfig {
            volume_size: self.volume_size.into(),
            tile_size: self.chunk_size.into(),
            voxel_size: self.voxel_size.into(),
            scale_factor: self.scale_factor,
            translation: self.translation.into(),
        }
    }
}

/// A convex shape for `setClipRegion`, which can be open to infinity. Any number of visuals
/// can have the same one. All coordinates are [x, y, z].
#[wasm_bindgen(js_name = "ClipRegion")]
pub struct JsClipRegion(ClipRegion);

#[wasm_bindgen(js_class = "ClipRegion")]
impl JsClipRegion {
    /// What's in front of all planes, up to 32. There are six values for each: a position and
    /// a normal. The side that the normal points to is inside.
    pub fn planes(planes: &[f32]) -> Result<Self, JsValue> {
        let planes: Vec<_> =
            rows("planes", planes)?.iter().map(|&[x, y, z, nx, ny, nz]| [[x, y, z], [nx, ny, nz]]).collect();
        ClipRegion::planes(&planes).map(Self).map_err(js_error)
    }

    /// A box along the axes, between two opposite corners.
    #[wasm_bindgen(js_name = "box")]
    pub fn cuboid(min: &[f32], max: &[f32]) -> Result<Self, JsValue> {
        ClipRegion::cuboid(fixed("min", min)?, fixed("max", max)?).map(Self).map_err(js_error)
    }

    /// What's within half of `thickness` from a plane.
    pub fn slab(position: &[f32], normal: &[f32], thickness: f32) -> Result<Self, JsValue> {
        ClipRegion::slab(fixed("position", position)?, fixed("normal", normal)?, thickness).map(Self).map_err(js_error)
    }

    pub fn sphere(center: &[f32], radius: f32) -> Result<Self, JsValue> {
        ClipRegion::sphere(fixed("center", center)?, radius).map(Self).map_err(js_error)
    }

    /// The inside of a closed convex mesh: three values per vertex, and three indices of
    /// vertices per triangle, in any order. It's an error if the mesh has holes or dents.
    pub fn mesh(vertices: &[f32], faces: &[u32]) -> Result<Self, JsValue> {
        ClipRegion::mesh(rows("vertices", vertices)?.to_vec(), rows("faces", faces)?.to_vec())
            .map(Self)
            .map_err(js_error)
    }

    /// What's in both. It's an error if that has more than 32 planes and neither is closed.
    pub fn intersect(&self, other: &JsClipRegion) -> Result<Self, JsValue> {
        self.0.intersect(&other.0).map(Self).map_err(js_error)
    }

    /// Where a transform takes the region, as for `setTransform`: from the space of a visual's
    /// data to world space, given that of the visual.
    pub fn transformed(&self, matrix: &[f32]) -> Result<Self, JsValue> {
        self.0.transformed(&transform(matrix)?).map(Self).map_err(js_error)
    }

    /// Whether a point is inside, in the coordinates of the region.
    pub fn contains(&self, point: &[f32]) -> Result<bool, JsValue> {
        Ok(self.0.contains(fixed("point", point)?))
    }
}

// ── What several visuals have in common ──────────────────────────────────────
//
// wasm-bindgen has no inheritance, so each of these macros gives a class the methods of a
// trait of the core.

/// For all.
macro_rules! visual_methods {
    ($($class:ty),+) => {$(
        #[wasm_bindgen]
        impl $class {
            /// Add this to the scene, in all of the canvas or in the viewport
            /// `[x, y, width, height]` (pixels from the top left).
            #[wasm_bindgen(js_name = addTo)]
            pub fn add_to(&self, viewer: &mut JsViewer, viewport: Option<Vec<u32>>) -> Result<(), JsValue> {
                add_to(viewer, self.visual.clone(), viewport)
            }

            /// Remove this from the scene, and from all of its viewports, and return whether
            /// it was there. It keeps the tiles it has, and can be added again.
            #[wasm_bindgen(js_name = removeFrom)]
            pub fn remove_from(&self, viewer: &mut JsViewer) -> bool {
                viewer.scene.remove(&self.visual)
            }
        }
    )+};
}

/// For those that can be moved, blended and cut.
macro_rules! styled_methods {
    ($($class:ty),+) => {$(
        visual_methods!($class);

        #[wasm_bindgen]
        impl $class {
            /// How it's combined with what's behind it. `Additive` doesn't depend on the
            /// order, so it's for several channels.
            #[wasm_bindgen(js_name = setBlendMode)]
            pub fn set_blend_mode(&self, mode: JsBlendMode) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_blend_mode(mode.into()))
            }

            /// Set per-visual opacity in [0, 1].
            #[wasm_bindgen(js_name = setOpacity)]
            pub fn set_opacity(&self, opacity: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_opacity(opacity))
            }

            /// Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
            /// the space of its data, or of `LevelMetadata`, to world space.
            #[wasm_bindgen(js_name = setTransform)]
            pub fn set_transform(&self, matrix: &[f32]) -> Result<(), JsValue> {
                let transform = transform(matrix)?;
                with(&self.visual, |v| v.set_transform(transform))
            }

            /// Only show what's inside of `region`. `space` is 'world', where the region
            /// stays if the visual has another transform and which it is if not given, or
            /// 'data', where it's before the transform and moves along. Tiles outside of it
            /// aren't loaded. Markers and sprites are shown if their position is inside.
            /// Regions in 'world' do nothing to what's in screen space.
            #[wasm_bindgen(js_name = setClipRegion)]
            pub fn set_clip_region(
                &self, region: &JsClipRegion,
                #[wasm_bindgen(unchecked_param_type = "'world' | 'data'")] space: Option<String>,
            ) -> Result<(), JsValue> {
                let space: ClipSpace = space.as_deref().unwrap_or("world").parse().map_err(js_error)?;
                with(&self.visual, |v| v.set_clip_region(region.0.clone(), space))
            }

            /// Show everything again.
            #[wasm_bindgen(js_name = clearClipRegion)]
            pub fn clear_clip_region(&self) -> Result<(), JsValue> {
                with(&self.visual, |v| v.clear_clip_region())
            }
        }
    )+};
}

/// For those that load tiles, with the class to make them.
macro_rules! tiled_visual {
    ($doc:literal, $class:ident, $js_name:literal, $rust:ty, $atlas_format:literal) => {
        #[doc = $doc]
        #[wasm_bindgen(js_name = $js_name)]
        pub struct $class {
            visual: Shared<$rust>,
            loader: TileLoader,
        }

        styled_methods!($class);

        #[wasm_bindgen]
        impl $class {
            /// `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm" for
            /// values, "rgba8unorm" or "rgba16float" for colors, and "r8uint", "r16uint"
            /// (default) or "r32uint" for labels, which can't have any other.
            /// r32float holds uint16 and float32 data exactly at twice the
            /// memory. r16unorm holds uint16 data exactly at no extra memory;
            /// where the device doesn't support it, it means r32float.
            /// Both take tiles through `setChunkDataF32` and `setChunkDataU16`.
            /// r8unorm holds uint8 data exactly at half the memory, and takes it through
            /// `setChunkDataU8` too.
            /// rgba8unorm takes them through `setChunkDataRgba8`, and rgba16float
            /// through `setChunkDataRgbaF32`. Contrast limits and the colormap then
            /// apply to each channel.
            /// Those for labels hold IDs up to 255, 65535 and 4294967295, through
            /// `setChunkDataU8`, `setChunkDataU16` and `setChunkDataU32`.
            ///
            /// This takes the `LevelMetadata` objects: make new ones for another visual.
            #[wasm_bindgen(constructor)]
            pub fn new(
                viewer: &JsViewer,
                levels: Vec<JsLevelMetadata>,
                max_tiles: usize,
                atlas_count: Option<usize>,
                atlas_format: Option<String>,
            ) -> Result<Self, JsValue> {
                let atlas = AtlasOptions {
                    max_tiles,
                    count: atlas_count.unwrap_or(1),
                    format: packing::atlas_format(atlas_format.as_deref().unwrap_or($atlas_format)).map_err(js_error)?,
                };
                let levels = levels.iter().map(JsLevelMetadata::to_lod_level_config).collect();
                let visual = <$rust>::new(&viewer.renderer, levels, atlas).map_err(js_error)?;
                Ok(Self { loader: visual.loader(), visual: share(visual) })
            }

            /// Snapshot of the tile keys bovista currently wants. Returned as a
            /// flat Uint32Array `[lod, t, z, y, x, priority, lod, t, ...]`
            /// sorted by priority.
            #[wasm_bindgen(js_name = wantedKeys)]
            pub fn wanted_keys(&self) -> Vec<u32> {
                let wanted = self.loader.wanted().into_iter();
                wanted.flat_map(|(TileKey { lod_level, t, z, y, x }, priority)| {
                    [lod_level as u32, t, z, y, x, priority as u32]
                }).collect()
            }

            /// Number of tiles that were pushed but not uploaded yet. If this is
            /// nonzero after a frame, draw another one to show more of them.
            #[wasm_bindgen(js_name = pendingCount)]
            pub fn pending_count(&self) -> usize {
                self.loader.pending_count()
            }

            /// Returns [loaded, visible] tile counts.
            #[wasm_bindgen(js_name = getStats)]
            pub fn get_stats(&self) -> Result<Vec<usize>, JsValue> {
                with(&self.visual, |v| v.get_stats()).map(|(loaded, visible)| vec![loaded, visible])
            }

            /// The values that the ends of the colormap stand for. Labels ignore this.
            #[wasm_bindgen(js_name = setContrast)]
            pub fn set_contrast(&self, min: f32, max: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_contrast_limits(min, max))
            }

            /// Set a colormap LUT (Uint8Array of 1024 bytes: 256 RGBA entries, values 0-255).
            /// Pass a zero-length array to reset to grayscale, or to many colors for labels.
            /// Any other length is an error.
            #[wasm_bindgen(js_name = setColormap)]
            pub fn set_colormap(&self, rgba: &[u8]) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_colormap(rgba))?.map_err(js_error)
            }

            /// Treat colormap colors as display (sRGB) values and output them
            /// unchanged. By default they are linear light and get encoded.
            #[wasm_bindgen(js_name = setDisplayColors)]
            pub fn set_display_colors(&self, enabled: bool) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_display_colors(enabled))
            }

            /// Blend neighboring voxels linearly instead of showing the nearest
            /// one (the default). Labels ignore this.
            #[wasm_bindgen(js_name = setInterpolation)]
            pub fn set_interpolation(&self, linear: bool) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_interpolation(linear))
            }

            /// LOD bias: positive = prefer finer LOD, negative = prefer coarser.
            #[wasm_bindgen(js_name = setLodBias)]
            pub fn set_lod_bias(&self, bias: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_lod_bias(bias))
            }

            /// How much to upload per frame (32 MB by default), or undefined for all that's
            /// there. At least one tile always goes, and small ones count as 512 KB.
            #[wasm_bindgen(js_name = setMaxBytesPerFrame)]
            pub fn set_max_bytes_per_frame(&self, bytes: Option<usize>) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_max_bytes_per_frame(bytes))
            }

            /// Show timepoint `t`, the `t` of `wantedKeys()` and
            /// `setChunkData*`. Tiles of other timepoints stay cached.
            #[wasm_bindgen(js_name = setDesiredTimepoint)]
            pub fn set_desired_timepoint(&self, t: u32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_desired_timepoint(t))
            }

            /// Also ask for the tiles of the next `lookahead` timepoints, of `t_count` in
            /// all, once those of the one that's shown are there. None by default.
            /// `wantedKeys()` has them last, with how many timepoints ahead they are as the
            /// priority.
            #[wasm_bindgen(js_name = setPrefetch)]
            pub fn set_prefetch(&self, lookahead: u32, t_count: u32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_prefetch(lookahead, t_count))
            }

            /// Provide uint8 tile data. In an r16float atlas, the full u8 range maps to
            /// [0, 1]. An r8unorm one and those of labels store it as is.
            #[wasm_bindgen(js_name = setChunkDataU8)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_u8(
                &self, lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: Vec<u8>, z_shape: u32, y_shape: u32, x_shape: u32,
            ) -> Result<(), JsValue> {
                let key = TileKey::new(lod, t, z, y, x);
                self.loader.push_u8(key, [z_shape, y_shape, x_shape], data.into()).map_err(js_error)
            }

            /// Provide uint16 tile data. In an r16float atlas, the full u16 range
            /// maps to [0, 1]. Others store it as is, so that contrast limits are in the
            /// data's units. It's an error if a label doesn't fit in the atlas.
            #[wasm_bindgen(js_name = setChunkDataU16)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_u16(
                &self, lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[u16], z_shape: u32, y_shape: u32, x_shape: u32,
            ) -> Result<(), JsValue> {
                let key = TileKey::new(lod, t, z, y, x);
                self.loader.push_u16(key, [z_shape, y_shape, x_shape], data).map_err(js_error)
            }

            /// Provide uint32 tile data for labels. It's an error if one doesn't fit in the
            /// atlas; r32uint ones hold all.
            #[wasm_bindgen(js_name = setChunkDataU32)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_u32(
                &self, lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[u32], z_shape: u32, y_shape: u32, x_shape: u32,
            ) -> Result<(), JsValue> {
                let key = TileKey::new(lod, t, z, y, x);
                self.loader.push_u32(key, [z_shape, y_shape, x_shape], data).map_err(js_error)
            }

            /// Provide float32 tile data, stored as is (rounded to half floats
            /// in an r16float atlas): contrast limits are in the data's units. Labels
            /// don't take it.
            #[wasm_bindgen(js_name = setChunkDataF32)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_f32(
                &self, lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[f32], z_shape: u32, y_shape: u32, x_shape: u32,
            ) -> Result<(), JsValue> {
                let key = TileKey::new(lod, t, z, y, x);
                self.loader.push_f32(key, [z_shape, y_shape, x_shape], data).map_err(js_error)
            }

            /// Provide color tile data for an rgba8unorm atlas: `channels` (3 or 4) bytes
            /// per voxel, with straight alpha. For the contrast limits, 0 to 255 maps to
            /// [0, 1].
            #[wasm_bindgen(js_name = setChunkDataRgba8)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_rgba8(
                &self, lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: Vec<u8>, z_shape: u32, y_shape: u32, x_shape: u32, channels: usize,
            ) -> Result<(), JsValue> {
                let key = TileKey::new(lod, t, z, y, x);
                self.loader.push_rgba8(key, [z_shape, y_shape, x_shape], channels, data.into()).map_err(js_error)
            }

            /// Provide color tile data for an rgba16float atlas: `channels` (3 or 4) values
            /// per voxel, with straight alpha in 0 to 1. They're rounded to half floats,
            /// and contrast limits are in the data's units.
            #[wasm_bindgen(js_name = setChunkDataRgbaF32)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_rgba_f32(
                &self, lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[f32], z_shape: u32, y_shape: u32, x_shape: u32, channels: usize,
            ) -> Result<(), JsValue> {
                let key = TileKey::new(lod, t, z, y, x);
                self.loader.push_rgba_f32(key, [z_shape, y_shape, x_shape], channels, data).map_err(js_error)
            }
        }
    };
}

/// For those that show a slice of a volume.
macro_rules! slice_methods {
    ($($class:ty),+) => {$(
        #[wasm_bindgen]
        impl $class {
            /// Show the slice at this Z, in the space of the data (see `voxel_size`).
            #[wasm_bindgen(js_name = setSliceZ)]
            pub fn set_slice_z(&self, z: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_slice_z(z))
            }

            /// Show the slice at this Y.
            #[wasm_bindgen(js_name = setSliceY)]
            pub fn set_slice_y(&self, y: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_slice_y(y))
            }

            /// Show the slice at this X.
            #[wasm_bindgen(js_name = setSliceX)]
            pub fn set_slice_x(&self, x: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_slice_x(x))
            }

            /// Set an arbitrary slice plane from a point and normal.
            #[wasm_bindgen(js_name = setSlicePlane)]
            pub fn set_slice_plane(&self, px: f32, py: f32, pz: f32, nx: f32, ny: f32, nz: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_slice_plane(SlicePlane::new([px, py, pz], [nx, ny, nz])))
            }

            /// Set an oblique slice plane from two angles + an offset about `center`,
            /// returning the resulting unit normal `[nx, ny, nz]` — pass it to
            /// `Viewer.alignCameraToSlice` to face the slice head-on.
            #[wasm_bindgen(js_name = setSliceFromAngles)]
            pub fn set_slice_from_angles(
                &self, cx: f32, cy: f32, cz: f32, angle_x: f32, angle_y: f32, offset: f32,
            ) -> Result<Vec<f32>, JsValue> {
                let plane = SlicePlane::from_angles([cx, cy, cz], angle_x, angle_y, offset);
                with(&self.visual, |v| v.set_slice_plane(plane))?;
                Ok(plane.normal.to_vec())
            }

            /// Enable or disable debug LOD tinting (green=LOD0, red=coarsest).
            #[wasm_bindgen(js_name = setDebugMode)]
            pub fn set_debug_mode(&self, enabled: bool) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_debug_mode(enabled))
            }
        }
    )+};
}

/// For those that march rays.
macro_rules! volume_methods {
    ($($class:ty),+) => {$(
        #[wasm_bindgen]
        impl $class {
            /// Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
            #[wasm_bindgen(js_name = setRelativeStepSize)]
            pub fn set_relative_step_size(&self, step: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_relative_step_size(step))
            }
        }
    )+};
}

/// For those of a segmentation.
macro_rules! label_methods {
    ($($class:ty),+) => {$(
        #[wasm_bindgen]
        impl $class {
            /// Reshuffle the label→color mapping (napari "shuffle colors").
            #[wasm_bindgen(js_name = setLabelSeed)]
            pub fn set_label_seed(&self, seed: f32) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_label_seed(seed))
            }

            /// Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
            /// ID `i` gets entry `i`. Alpha 0 makes a label background.
            #[wasm_bindgen(js_name = setLabelTable)]
            pub fn set_label_table(&self, rgba: &[u8]) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_label_table(rgba))
            }
        }
    )+};
}

/// For points, lines and triangles that aren't on a grid, with the class to make them.
macro_rules! geometry_visual {
    ($doc:literal, $class:ident, $js_name:literal, $rust:ty) => {
        #[doc = $doc]
        #[wasm_bindgen(js_name = $js_name)]
        pub struct $class {
            visual: Shared<$rust>,
        }

        styled_methods!($class);

        #[wasm_bindgen]
        impl $class {
            #[wasm_bindgen(constructor)]
            pub fn new(viewer: &JsViewer) -> Self {
                Self { visual: share(<$rust>::new(&viewer.renderer)) }
            }

            /// Take positions as pixels from the top left corner of the viewport,
            /// y down, instead of world coordinates. The camera then has no effect.
            #[wasm_bindgen(js_name = setScreenSpace)]
            pub fn set_screen_space(&self, enabled: bool) -> Result<(), JsValue> {
                with(&self.visual, |v| v.set_screen_space(enabled))
            }
        }
    };
}

// ── Slices and volumes ───────────────────────────────────────────────────────

tiled_visual!(
    " A slice of a volume.",
    JsImage, "Image", Image, "r16float"
);
tiled_visual!(
    " A slice of a segmentation: voxels are integer IDs, each with a color of its own, and 0\n is transparent.",
    JsLabels, "Labels", Labels, "r16uint"
);
tiled_visual!(
    " Ray marching through a volume.",
    JsVolume, "Volume", Volume, "r16float"
);
tiled_visual!(
    " The surface of a 3D segmentation, with a color for each label.",
    JsLabelVolume, "LabelVolume", LabelVolume, "r16uint"
);
slice_methods!(JsImage, JsLabels);
volume_methods!(JsVolume, JsLabelVolume);
label_methods!(JsLabels, JsLabelVolume);

#[wasm_bindgen(typescript_custom_section)]
const VOLUME_RENDERING_TYPE: &str = r#"
/** How a `Volume` is drawn, with the settings that has. */
export type VolumeRendering =
    | {
        type: 'translucent',
        /** Opacity per world unit, for the colormap's alpha. By default 0.01. */
        densityScale?: number,
        /** Opacity at which rays stop. By default 0.9. */
        earlyExitAlpha?: number,
        /** Shows how it's drawn. */
        debug?: 'lodTint' | 'atlas' | 'steps' | null,
    }
    | {
        type: 'mip',
        /** More than 0, the default, makes what's near the camera stand out. */
        attenuation?: number,
        /**
         * Whether the colormap's alpha counts, instead of being opaque. By default false.
         * If it does, it's drawn around what's inside the volume.
         */
        colormapAlpha?: boolean,
    }
    | {
        type: 'minip',
        /** Whether the colormap's alpha counts, instead of being opaque. By default false. */
        colormapAlpha?: boolean,
    }
    | {
        type: 'average',
        /** Whether the colormap's alpha counts, instead of being opaque. By default false. */
        colormapAlpha?: boolean,
    }
    | {
        type: 'iso',
        /** From 0 to 1 within the contrast limits. By default 0.5. */
        threshold?: number,
        /**
         * Red, green and blue from 0 to 1, by default white, which are taken like those of
         * a colormap. Or that of its value in the colormap: opaque with 'colormap', as
         * opaque as the colormap says with 'colormapAlpha'.
         */
        color?: readonly [number, number, number] | 'colormap' | 'colormapAlpha',
    };
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "VolumeRendering")]
    pub type JsVolumeRendering;
}

#[wasm_bindgen(typescript_custom_section)]
const TRANSPARENCY_TYPE: &str = r#"
/**
 * What becomes of see-through surfaces that are behind each other. That's visuals with
 * `BlendMode.Normal`, except volumes that fill space.
 *
 * - `inOrder`: They're blended in the order they are drawn in, and what's drawn after
 *   something in front of it is hidden. The fastest.
 * - `weighted`: Their average color, in which what's near the camera counts for more. Fast,
 *   however many there are, but only approximate.
 * - `peeled`: The nearest `layers` at each pixel are blended from back to front, which is
 *   exact. Those behind them are left out. Draws everything but volumes once per
 *   layer.
 */
export type Transparency =
    | { type: 'inOrder' }
    | { type: 'weighted' }
    | {
        type: 'peeled',
        /** By default 4, at most 32. */
        layers?: number,
        /**
         * Whether labels and isosurfaces also show their own surfaces behind the first, each of
         * which takes a layer. By default false.
         */
        innerSurfaces?: boolean,
    };
"#;

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "Transparency")]
    pub type JsTransparency;
}

/// The settings that are given in a `VolumeRendering` or `Transparency` object.
struct Settings {
    kind: String,
    given: Vec<(String, JsValue)>,
}

impl Settings {
    /// `what` is what the object is, for errors.
    fn new(what: &str, object: &JsValue) -> Result<Self, JsValue> {
        let object = object.dyn_ref::<js_sys::Object>()
            .ok_or_else(|| js_error(format!("{what} must be an object with a type")))?;
        let mut settings = Self { kind: String::new(), given: Vec::new() };
        for entry in js_sys::Object::entries(object).iter() {
            let entry: js_sys::Array = entry.unchecked_into();
            let (name, value) = (entry.get(0).as_string().unwrap_or_default(), entry.get(1));
            if name == "type" {
                settings.kind = value.as_string().unwrap_or_default();
            } else if !value.is_undefined() {
                settings.given.push((name, value));
            }
        }
        Ok(settings)
    }

    /// The setting `name`, converted by `convert`, if it's given.
    fn take<T>(&mut self, name: &str, what: &str, convert: impl Fn(&JsValue) -> Option<T>) -> Result<Option<T>, JsValue> {
        let Some(index) = self.given.iter().position(|(given, _)| given == name) else { return Ok(None) };
        let (_, value) = self.given.swap_remove(index);
        convert(&value).map(Some).ok_or_else(|| js_error(format!("{name} must be {what}")))
    }

    fn number(&mut self, name: &str, default: f32) -> Result<f32, JsValue> {
        Ok(self.take(name, "a number", JsValue::as_f64)?.map_or(default, |value| value as f32))
    }

    fn flag(&mut self, name: &str) -> Result<bool, JsValue> {
        Ok(self.take(name, "true or false", JsValue::as_bool)?.unwrap_or(false))
    }

    fn surface_color(&mut self) -> Result<SurfaceColor, JsValue> {
        let color = self.take("color", "[red, green, blue], 'colormap' or 'colormapAlpha'", |value| {
            if let Some(rgb) = value.dyn_ref::<js_sys::Array>() {
                let rgb: Vec<f32> = rgb.iter().map(|v| v.as_f64().map(|v| v as f32)).collect::<Option<_>>()?;
                return Some(SurfaceColor::Solid(rgb.try_into().ok()?));
            }
            match value.as_string()?.as_str() {
                "colormap" => Some(SurfaceColor::Colormap),
                "colormapAlpha" => Some(SurfaceColor::ColormapAlpha),
                _ => None,
            }
        })?;
        Ok(color.unwrap_or_default())
    }

    fn debug(&mut self) -> Result<Option<VolumeDebug>, JsValue> {
        let debug = self.take("debug", "'lodTint', 'atlas', 'steps' or null", |value| {
            if value.is_null() { return Some(None); }
            match value.as_string()?.as_str() {
                "lodTint" => Some(Some(VolumeDebug::LodTint)),
                "atlas" => Some(Some(VolumeDebug::Atlas)),
                "steps" => Some(Some(VolumeDebug::Steps)),
                _ => None,
            }
        })?;
        Ok(debug.flatten())
    }

    fn rendering(mut self) -> Result<VolumeRendering, JsValue> {
        let rendering = match self.kind.as_str() {
            "translucent" => VolumeRendering::Translucent {
                density_scale: self.number("densityScale", VolumeRendering::DEFAULT_DENSITY_SCALE)?,
                early_exit_alpha: self.number("earlyExitAlpha", VolumeRendering::DEFAULT_EARLY_EXIT_ALPHA)?,
                debug: self.debug()?,
            },
            "mip" => VolumeRendering::Mip {
                attenuation: self.number("attenuation", 0.0)?,
                colormap_alpha: self.flag("colormapAlpha")?,
            },
            "minip" => VolumeRendering::Minip { colormap_alpha: self.flag("colormapAlpha")? },
            "average" => VolumeRendering::Average { colormap_alpha: self.flag("colormapAlpha")? },
            "iso" => VolumeRendering::Iso {
                threshold: self.number("threshold", VolumeRendering::DEFAULT_ISO_THRESHOLD)?,
                color: self.surface_color()?,
            },
            other => return Err(js_error(format!(
                "a rendering's type must be 'translucent', 'mip', 'minip', 'average' or 'iso', not '{other}'"
            ))),
        };
        self.finish(rendering)
    }

    fn transparency(mut self) -> Result<Transparency, JsValue> {
        let transparency = match self.kind.as_str() {
            "inOrder" => Transparency::InOrder,
            "weighted" => Transparency::Weighted,
            "peeled" => Transparency::Peeled {
                layers: self.number("layers", Transparency::DEFAULT_LAYERS as f32)? as u32,
                inner_surfaces: self.flag("innerSurfaces")?,
            },
            other => return Err(js_error(format!(
                "a transparency's type must be 'inOrder', 'weighted' or 'peeled', not '{other}'"
            ))),
        };
        self.finish(transparency)
    }

    /// `result`, unless a setting was given that it doesn't have.
    fn finish<T>(self, result: T) -> Result<T, JsValue> {
        match self.given.first() {
            Some((name, _)) => Err(js_error(format!("'{}' has no {name}", self.kind))),
            None => Ok(result),
        }
    }
}

#[wasm_bindgen]
impl JsVolume {
    /// What it looks like, such as `{ type: 'mip', attenuation: 0.5 }`: a MIP at first.
    /// Tiles stay loaded.
    #[wasm_bindgen(js_name = setRendering)]
    pub fn set_rendering(&self, rendering: &JsVolumeRendering) -> Result<(), JsValue> {
        let rendering = Settings::new("rendering", rendering)?.rendering()?;
        with(&self.visual, |v| v.set_rendering(rendering))
    }
}

// ── Simple visuals that can't be changed ─────────────────────────────────────

/// Points of one pixel. See also `Markers`.
#[wasm_bindgen(js_name = "Points")]
pub struct JsPoints {
    visual: Shared<Points>,
}

/// Vertices from flat arrays.
fn vertices(positions: &[f32], colors: &[f32]) -> Result<Vec<ColorVertex>, JsValue> {
    ColorVertex::from_columns(rows("positions", positions)?, rows("colors", colors)?).map_err(js_error)
}

#[wasm_bindgen]
impl JsPoints {
    /// Create a point cloud from flat Float32Arrays.
    ///
    /// `positions` is a flat array of XYZ triples; `colors` is a flat array of RGB triples
    /// (values 0–1). Both must have length 3 × n_points.
    #[wasm_bindgen(constructor)]
    pub fn new(viewer: &JsViewer, positions: &[f32], colors: &[f32]) -> Result<JsPoints, JsValue> {
        Ok(Self { visual: share(Points::new(&viewer.renderer, vertices(positions, colors)?)) })
    }

    /// Create a test cube of points.
    #[wasm_bindgen(js_name = testCube)]
    pub fn test_cube(viewer: &JsViewer, size: u32) -> JsPoints {
        Self { visual: share(Points::test_cube(&viewer.renderer, size)) }
    }
}

/// Lines of one pixel. See also `Segments`.
#[wasm_bindgen(js_name = "Lines")]
pub struct JsLines {
    visual: Shared<Lines>,
}

#[wasm_bindgen]
impl JsLines {
    /// Create a lines visual from flat Float32Arrays.
    ///
    /// Each consecutive pair of vertices defines one line segment.
    /// `positions` and `colors` are flat arrays of length 3 × n_vertices.
    #[wasm_bindgen(constructor)]
    pub fn new(viewer: &JsViewer, positions: &[f32], colors: &[f32]) -> Result<JsLines, JsValue> {
        Ok(Self { visual: share(Lines::new(&viewer.renderer, vertices(positions, colors)?)) })
    }

    /// Create a 3-axis helper (X=red, Y=green, Z=blue).
    #[wasm_bindgen(js_name = axisHelper)]
    pub fn axis_helper(viewer: &JsViewer, length: f32) -> JsLines {
        Self { visual: share(Lines::axis_helper(&viewer.renderer, length)) }
    }

    /// Create a wireframe unit cube.
    #[wasm_bindgen(js_name = testCube)]
    pub fn test_cube(viewer: &JsViewer) -> JsLines {
        Self { visual: share(Lines::test_cube(&viewer.renderer)) }
    }
}

/// Vertices drawn by a shader of your own.
#[wasm_bindgen(js_name = "Custom")]
pub struct JsCustom {
    visual: Shared<Custom>,
}

#[wasm_bindgen]
impl JsCustom {
    /// Create a visual with a WGSL shader, which has the entry points `vs_main` and `fs_main`,
    /// and the camera at `@group(0) @binding(0)`. Fails if anything is wrong with it.
    ///
    /// `vertex_data` is the bytes of all vertices, such as `new Uint8Array(floats.buffer)`.
    /// `topology` is "point_list", "line_list", "line_strip", "triangle_list" or
    /// "triangle_strip".
    // Not an async function: that would keep the viewer borrowed, so it couldn't draw meanwhile.
    #[wasm_bindgen(unchecked_return_type = "Promise<Custom>")]
    #[allow(clippy::new_ret_no_self)] // it does, later
    pub fn new(
        viewer: &JsViewer, shader_source: &str, vertex_data: &[u8], vertex_layout: &JsVertexBufferLayout, topology: &str,
    ) -> Result<js_sys::Promise, JsValue> {
        let topology = custom::topology(topology).map_err(js_error)?;
        let device = viewer.renderer.device();
        device.push_error_scope(wgpu::ErrorFilter::Validation);
        let visual = Custom::new(&viewer.renderer, shader_source, vertex_data, vertex_layout.0.clone(), topology);
        let error = device.pop_error_scope();
        Ok(wasm_bindgen_futures::future_to_promise(async move {
            match error.await {
                Some(error) => Err(js_error(error)),
                None => Ok(Self { visual: share(visual) }.into()),
            }
        }))
    }
}

/// Where a vertex has what, for `Custom`.
#[wasm_bindgen(js_name = "VertexBufferLayout")]
pub struct JsVertexBufferLayout(VertexBufferLayout);

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(typescript_type = "readonly (readonly [location: number, format: string, offset: number])[]")]
    pub type JsVertexAttributes;
}

#[wasm_bindgen]
impl JsVertexBufferLayout {
    /// `stride` is the number of bytes from one vertex to the next. `attributes` has a
    /// `[location, format, offset]` for each input of the shader, with the offset in bytes from
    /// the start of a vertex. Formats are "Float32", "Float32x2", "Float32x3" and "Float32x4",
    /// and the same with "Uint32".
    #[wasm_bindgen(constructor)]
    pub fn new(stride: u32, attributes: &JsVertexAttributes) -> Result<JsVertexBufferLayout, JsValue> {
        let attribute = |value: JsValue| {
            let [location, format, offset] = <[JsValue; 3]>::try_from(value.dyn_into::<js_sys::Array>().ok()?.to_vec()).ok()?;
            Some((location.as_f64()? as u32, format.as_string()?, offset.as_f64()? as u64))
        };
        let attributes: Option<Vec<_>> =
            attributes.dyn_ref::<js_sys::Array>().and_then(|array| array.iter().map(attribute).collect());
        let attributes = attributes.ok_or_else(|| js_error("attributes must be an array of [location, format, offset]"))?;
        VertexBufferLayout::from_names(stride.into(), &attributes).map(Self).map_err(js_error)
    }
}

visual_methods!(JsPoints, JsLines, JsCustom);

// ── Geometry ─────────────────────────────────────────────────────────────────

geometry_visual!(
    " Symbols at 3D positions, always facing the camera. Colors are RGBA in 0-1\n with straight alpha, in display (sRGB) values. All arrays are flat.",
    JsMarkers, "Markers", Markers
);

#[wasm_bindgen]
impl JsMarkers {
    /// Marker shapes, in the order `setData` numbers them.
    pub fn symbols() -> Vec<String> {
        Symbol::ALL.iter().map(|(name, _)| name.to_string()).collect()
    }

    /// Replace all markers. Per marker: `centers` has 3 values, `sizes`
    /// (diameters) and `edge_widths` one each, in world units, the colors 4,
    /// and `symbols` an index into `Markers.symbols()`.
    #[wasm_bindgen(js_name = setData)]
    pub fn set_data(
        &self, centers: &[f32], sizes: &[f32], face_colors: &[f32], edge_colors: &[f32],
        edge_widths: &[f32], symbols: &[u32],
    ) -> Result<(), JsValue> {
        let markers = Marker::from_columns(
            rows("centers", centers)?, sizes, rows("face_colors", face_colors)?, rows("edge_colors", edge_colors)?,
            edge_widths, symbols,
        );
        let markers = markers.map_err(js_error)?;
        with(&self.visual, |v| v.set_data(&markers))
    }

    /// Keep diameters on screen between `min` and `max` pixels.
    #[wasm_bindgen(js_name = setSizeLimits)]
    pub fn set_size_limits(&self, min: f32, max: f32) -> Result<(), JsValue> {
        with(&self.visual, |v| v.set_size_limits(min, max))
    }

    /// Width of antialiased edges in pixels (default 1); 0 for sharp ones.
    #[wasm_bindgen(js_name = setAntialias)]
    pub fn set_antialias(&self, pixels: f32) -> Result<(), JsValue> {
        with(&self.visual, |v| v.set_antialias(pixels))
    }

    /// Light markers as if they were spheres, and let them intersect as such.
    #[wasm_bindgen(js_name = setSpherical)]
    pub fn set_spherical(&self, enabled: bool) -> Result<(), JsValue> {
        with(&self.visual, |v| v.set_spherical(enabled))
    }
}

geometry_visual!(
    " Line segments with a width in pixels and round caps.",
    JsSegments, "Segments", Segments
);

#[wasm_bindgen]
impl JsSegments {
    /// Replace all segments. Per segment, the ends have 3 values and their
    /// colors 4. Colors are interpolated between the ends.
    #[wasm_bindgen(js_name = setData)]
    pub fn set_data(
        &self, starts: &[f32], ends: &[f32], start_colors: &[f32], end_colors: &[f32],
    ) -> Result<(), JsValue> {
        let segments = Segment::from_columns(
            rows("starts", starts)?, rows("ends", ends)?,
            rows("start_colors", start_colors)?, rows("end_colors", end_colors)?,
        );
        let segments = segments.map_err(js_error)?;
        with(&self.visual, |v| v.set_data(&segments))
    }

    /// Width of the lines in pixels (default 1).
    #[wasm_bindgen(js_name = setWidth)]
    pub fn set_width(&self, pixels: f32) -> Result<(), JsValue> {
        with(&self.visual, |v| v.set_width(pixels))
    }
}

geometry_visual!(
    " A triangle mesh, seen from both sides.",
    JsMesh, "Mesh", Mesh
);

#[wasm_bindgen]
impl JsMesh {
    /// Replace the mesh. Per vertex: 3 values in `vertices`, 4 in `colors`
    /// (multiplied with the texture), 3 in `normals` (only used with a light)
    /// and 2 in `uvs`. `faces` has 3 vertex indices per triangle.
    #[wasm_bindgen(js_name = setData)]
    pub fn set_data(
        &self, vertices: &[f32], faces: &[u32], colors: &[f32],
        normals: Option<Vec<f32>>, uvs: Option<Vec<f32>>,
    ) -> Result<(), JsValue> {
        let normals = normals.as_deref().map(|normals| rows("normals", normals)).transpose()?;
        let uvs = uvs.as_deref().map(|uvs| rows("uvs", uvs)).transpose()?;
        let vertices = MeshVertex::from_columns(rows("vertices", vertices)?, rows("colors", colors)?, normals, uvs);
        let (vertices, faces) = (vertices.map_err(js_error)?, rows("faces", faces)?);
        with(&self.visual, |v| v.set_data(&vertices, faces))?.map_err(js_error)
    }

    /// Direction `[x, y, z]` towards a light in world space, or nothing for
    /// flat colors.
    #[wasm_bindgen(js_name = setLight)]
    pub fn set_light(&self, direction: Option<Vec<f32>>) -> Result<(), JsValue> {
        let direction = direction.map(|d| fixed("direction", &d)).transpose()?;
        with(&self.visual, |v| v.set_light(direction))
    }

    /// Set an RGBA8 texture, or nothing for plain vertex colors.
    #[wasm_bindgen(js_name = setTexture)]
    pub fn set_texture(&self, rgba: Option<Vec<u8>>, width: u32, height: u32) -> Result<(), JsValue> {
        let texture = rgba.as_deref().map(|rgba| (width, height, rgba));
        with(&self.visual, |v| v.set_texture(texture))?.map_err(js_error)
    }
}

geometry_visual!(
    " Pieces of a texture that keep their size on screen, like labels.",
    JsSprites, "Sprites", Sprites
);

#[wasm_bindgen]
impl JsSprites {
    /// Replace all sprites. Per sprite: `anchors` has 3 values, `rects` (left,
    /// top, width, height in pixels relative to the anchor, y down), `uvs`
    /// (the same in texture coordinates) and `colors` 4, and `rotations` one
    /// angle, clockwise in radians.
    #[wasm_bindgen(js_name = setData)]
    pub fn set_data(
        &self, anchors: &[f32], rects: &[f32], uvs: &[f32], colors: &[f32], rotations: &[f32],
    ) -> Result<(), JsValue> {
        let sprites = Sprite::from_columns(
            rows("anchors", anchors)?, rows("rects", rects)?, rows("uvs", uvs)?, rows("colors", colors)?, rotations,
        );
        let sprites = sprites.map_err(js_error)?;
        with(&self.visual, |v| v.set_data(&sprites))
    }

    /// Set an RGBA8 texture with premultiplied alpha, or nothing for white.
    #[wasm_bindgen(js_name = setTexture)]
    pub fn set_texture(&self, rgba: Option<Vec<u8>>, width: u32, height: u32) -> Result<(), JsValue> {
        let texture = rgba.as_deref().map(|rgba| (width, height, rgba));
        with(&self.visual, |v| v.set_texture(texture))?.map_err(js_error)
    }
}
