//! WebAssembly bindings for Bovista
//!
//! This module provides JavaScript bindings using wasm-bindgen.

use wasm_bindgen::prelude::*;

/// Camera projection mode
#[wasm_bindgen(js_name = "ProjectionMode")]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JsProjectionMode {
    /// Perspective projection with field of view
    Perspective = 0,
    /// Orthographic projection with fixed size
    Orthographic = 1,
}

impl From<JsProjectionMode> for crate::ProjectionMode {
    fn from(mode: JsProjectionMode) -> Self {
        match mode {
            JsProjectionMode::Perspective => crate::ProjectionMode::Perspective,
            JsProjectionMode::Orthographic => crate::ProjectionMode::Orthographic,
        }
    }
}

impl From<crate::ProjectionMode> for JsProjectionMode {
    fn from(mode: crate::ProjectionMode) -> Self {
        match mode {
            crate::ProjectionMode::Perspective => JsProjectionMode::Perspective,
            crate::ProjectionMode::Orthographic => JsProjectionMode::Orthographic,
        }
    }
}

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

impl From<JsBlendMode> for BlendMode {
    fn from(mode: JsBlendMode) -> Self {
        match mode {
            JsBlendMode::Normal => BlendMode::Normal,
            JsBlendMode::Additive => BlendMode::Additive,
            JsBlendMode::NormalNoDepth => BlendMode::NormalNoDepth,
            JsBlendMode::Opaque => BlendMode::Opaque,
            JsBlendMode::Minimum => BlendMode::Minimum,
            JsBlendMode::Multiplicative => BlendMode::Multiplicative,
            JsBlendMode::AdditiveNoDepth => BlendMode::AdditiveNoDepth,
            JsBlendMode::OpaqueNoDepth => BlendMode::OpaqueNoDepth,
        }
    }
}

impl From<BlendMode> for JsBlendMode {
    fn from(mode: BlendMode) -> Self {
        match mode {
            BlendMode::Normal => JsBlendMode::Normal,
            BlendMode::Additive => JsBlendMode::Additive,
            BlendMode::NormalNoDepth => JsBlendMode::NormalNoDepth,
            BlendMode::Opaque => JsBlendMode::Opaque,
            BlendMode::Minimum => JsBlendMode::Minimum,
            BlendMode::Multiplicative => JsBlendMode::Multiplicative,
            BlendMode::AdditiveNoDepth => JsBlendMode::AdditiveNoDepth,
            BlendMode::OpaqueNoDepth => JsBlendMode::OpaqueNoDepth,
        }
    }
}

use std::rc::Rc;
use std::cell::RefCell;
use js_sys::Uint8Array;
use web_sys::console;

use crate::{
    bindings_common::{self, VisualRef},
    BlendMode, Camera, Image, Labels, Lines, Markers, Mesh, Points, Renderer, Scene, Segments,
    SlicePlane, Sprites, Visual,
    LabelVolume, SurfaceColor, Volume, VolumeDebug, VolumeRendering,
    visuals::virtual_texture::{push_tile, LodLevelConfig, PendingChunks},
    visuals::geometry::{Marker, MeshVertex, Segment, Sprite, Symbol},
    visuals::gpu_structs::{TileData, TileKey},
    visuals::points::PointVertex,
    visuals::lines::LineVertex,
};
use bovista_codegen::{camera_methods, visual_methods};

/// Validate that a pushed tile's element count matches its declared
/// `z * y * x` shape before it reaches the (panicking) upload path. The JS
/// caller supplies the shape separately from the data, so a mismatch is
/// possible; the native/Python binding derives the shape from the array and
/// can't hit this. On mismatch we warn and skip the tile rather than letting
/// an out-of-range slice panic poison the whole wasm instance.
#[allow(clippy::too_many_arguments)]
fn check_chunk_len(
    len: u32,
    lod: usize, t: u32, z: u32, y: u32, x: u32,
    z_shape: u32, y_shape: u32, x_shape: u32,
) -> bool {
    let expected = z_shape.saturating_mul(y_shape).saturating_mul(x_shape);
    if len == expected {
        return true;
    }
    console::warn_1(&format!(
        "setChunkDataU16: dropping tile (lod={lod}, t={t}, z={z}, y={y}, x={x}) — \
         data length {len} != z*y*x = {z_shape}*{y_shape}*{x_shape} = {expected}"
    ).into());
    false
}

fn js_error(message: impl std::fmt::Display) -> JsValue {
    js_sys::Error::new(&message.to_string()).into()
}

/// A flat array as rows of `N`.
fn rows<'a, const N: usize, T>(name: &str, flat: &'a [T]) -> Result<&'a [[T; N]], JsValue> {
    let (rows, rest) = flat.as_chunks::<N>();
    if rest.is_empty() {
        Ok(rows)
    } else {
        Err(js_error(format!("{name} must hold {N} values per row, got {} in total", flat.len())))
    }
}

fn check_length(name: &str, length: usize, expected: usize) -> Result<(), JsValue> {
    bindings_common::check_length(name, length, expected).map_err(js_error)
}

/// `N` values, as in a vector or a color.
fn fixed<const N: usize>(name: &str, values: &[f32]) -> Result<[f32; N], JsValue> {
    values.try_into().map_err(|_| js_error(format!("{name} must have {N} values, got {}", values.len())))
}

/// A row-major 4x4 matrix as a transform.
fn transform(matrix: &[f32]) -> Result<crate::Transform, JsValue> {
    let matrix = glam::Mat4::from_cols_array(&fixed::<16>("matrix", matrix)?).transpose();
    Ok(crate::Transform::from_matrix(matrix))
}

/// Six values per plane: a position and a normal, each (x, y, z).
fn clip_planes(flat: &[f32]) -> Result<crate::ClipPlanes, JsValue> {
    let planes: Vec<[[f32; 3]; 2]> = rows::<6, _>("planes", flat)?
        .iter()
        .map(|&[x, y, z, nx, ny, nz]| [[x, y, z], [nx, ny, nz]])
        .collect();
    bindings_common::clip_planes(&planes).map_err(js_error)
}

/// Draw `visual` in the whole canvas, or in the part of it given by
/// `[x, y, width, height]` in pixels from the top left.
fn add_to(viewer: &mut JsViewer, visual: VisualRef, viewport: Option<Vec<u32>>) -> Result<usize, JsValue> {
    Ok(match viewport.as_deref() {
        None => viewer.scene.add(visual),
        Some(&[x, y, width, height]) => {
            viewer.scene.add_in_viewport(visual, crate::Viewport { x, y, width, height })
        }
        Some(_) => return Err(js_error("viewport must be [x, y, width, height]")),
    })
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
}

#[camera_methods]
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

        let width = canvas.width();
        let height = canvas.height();

        console::log_1(&format!("Initializing Bovista viewer: {}x{}", width, height).into());

        // Request WebGPU adapter and device
        let instance = wgpu::Instance::default();

        let surface = instance.create_surface(wgpu::SurfaceTarget::Canvas(canvas))
            .map_err(|e| JsValue::from_str(&format!("Failed to create surface: {:?}", e)))?;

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
                    required_features: adapter.features() & crate::visuals::OPTIONAL_FEATURES,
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

        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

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
        })
    }

    /// Render a single frame
    #[wasm_bindgen(js_name = renderFrame)]
    pub fn render_frame(&mut self) -> Result<(), JsValue> {
        // Update camera uniforms
        self.renderer.update_camera(&self.camera);

        // Prepare scene (this triggers chunk loading callbacks)
        let camera_info = crate::visual::CameraInfo::new(&self.camera, self.config.width, self.config.height);
        self.scene.prepare(self.renderer.device(), self.renderer.queue(), &camera_info);

        // DEBUG: Log once at frame 60
        static mut FRAME_COUNTER: u32 = 0;
        unsafe {
            FRAME_COUNTER += 1;
            if FRAME_COUNTER == 60 {
                let msg = format!("[Rust] Frame 60: Canvas={}x{}, Visuals={}, Cam=({:.0},{:.0},{:.0})",
                    self.config.width, self.config.height, self.scene.len(),
                    self.camera.position.x, self.camera.position.y, self.camera.position.z);
                console::log_1(&JsValue::from_str(&msg));
            }
        }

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
            (fixed::<3>("position", position)?, fixed::<3>("target", target)?, fixed::<3>("up", up)?);
        let aspect_ratio = aspect_ratio.unwrap_or(self.config.width as f32 / self.config.height as f32);
        self.camera
            .set_view(position, target, up, near, far, ortho_height, fov_y, mirrored, aspect_ratio)
            .map_err(js_error)
    }

    /// Get renderer for creating visuals
    fn renderer(&self) -> &Renderer {
        &self.renderer
    }

    /// Add an image visual to the scene
    #[wasm_bindgen(js_name = addImage)]
    pub fn add_image(&mut self, visual: &JsImage) -> usize {
        self.scene.add(visual.get_inner())
    }

    /// Add a labels (segmentation) visual to the scene
    #[wasm_bindgen(js_name = addLabels)]
    pub fn add_labels(&mut self, visual: &JsLabels) -> usize {
        self.scene.add(visual.get_inner())
    }

    #[wasm_bindgen(js_name = addVolume)]
    pub fn add_volume(&mut self, visual: &JsVolume) -> usize {
        self.scene.add(visual.get_inner())
    }

    #[wasm_bindgen(js_name = addLabelVolume)]
    pub fn add_label_volume(&mut self, visual: &JsLabelVolume) -> usize {
        self.scene.add(visual.get_inner())
    }

    #[wasm_bindgen(js_name = setCameraPosition)]
    pub fn set_camera_position(&mut self, x: f32, y: f32, z: f32) {}

    #[wasm_bindgen(js_name = setCameraTarget)]
    pub fn set_camera_target(&mut self, x: f32, y: f32, z: f32) {}

    #[wasm_bindgen(js_name = setCameraUp)]
    pub fn set_camera_up(&mut self, x: f32, y: f32, z: f32) {}

    #[wasm_bindgen(js_name = setCameraClipPlanes)]
    pub fn set_camera_clip_planes(&mut self, near: f32, far: f32) {}

    #[wasm_bindgen(js_name = setCameraProjectionMode)]
    pub fn set_camera_projection_mode(&mut self, mode: JsProjectionMode) {}

    #[wasm_bindgen(js_name = getCameraProjectionMode)]
    pub fn get_camera_projection_mode(&self) -> JsProjectionMode {}

    #[wasm_bindgen(js_name = setCameraOrthoHeight)]
    pub fn set_camera_ortho_height(&mut self, height: f32) {}

    #[wasm_bindgen(js_name = getCameraOrthoHeight)]
    pub fn get_camera_ortho_height(&self) -> f32 {}

    #[wasm_bindgen(js_name = orbitCamera)]
    pub fn orbit_camera(&mut self, delta_x: f32, delta_y: f32) {}

    #[wasm_bindgen(js_name = panCamera)]
    pub fn pan_camera(&mut self, delta_x: f32, delta_y: f32) {}

    #[wasm_bindgen(js_name = zoomCamera)]
    pub fn zoom_camera(&mut self, delta: f32) {}

    #[wasm_bindgen(js_name = getCameraDistance)]
    pub fn get_camera_distance(&self) -> f32 {}

    /// Face an oblique slice plane head-on: position the camera `distance`
    /// away from `(cx, cy, cz)` along the slice normal `(nx, ny, nz)`.
    #[wasm_bindgen(js_name = alignCameraToSlice)]
    #[allow(clippy::too_many_arguments)]
    pub fn align_camera_to_slice(&mut self, cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32, distance: f32) {}

    #[wasm_bindgen(js_name = visualCount)]
    pub fn visual_count(&self) -> usize {}

    #[wasm_bindgen(js_name = clearScene)]
    pub fn clear_scene(&mut self) {}

    /// Add a points visual to the scene
    #[wasm_bindgen(js_name = addPoints)]
    pub fn add_points_visual(&mut self, visual: &JsPoints) -> usize {
        self.scene.add(visual.inner.clone())
    }

    /// Add a lines visual to the scene
    #[wasm_bindgen(js_name = addLines)]
    pub fn add_lines_visual(&mut self, visual: &JsLines) -> usize {
        self.scene.add(visual.inner.clone())
    }

    /// Resize the viewer when canvas dimensions change
    #[wasm_bindgen(js_name = resize)]
    pub fn resize(&mut self, width: u32, height: u32) {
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
    volume_size: (u32, u32, u32),
    chunk_size: (u32, u32, u32),
    voxel_size: (f32, f32, f32),
    scale_factor: f32,
    translation: (f32, f32, f32),
}

#[wasm_bindgen]
impl JsLevelMetadata {
    /// Construct a level descriptor. Each array is `[z, y, x]` numpy order.
    ///
    /// ```js
    /// new LevelMetadata(
    ///   [1024, 1024, 1024],   // volume_shape: voxel counts along z, y, x
    ///   [64, 64, 64],         // chunk_shape:  tile voxel counts
    ///   [1.0, 1.0, 1.0],      // voxel_size:   world-space units per voxel
    ///   1.0,                  // scale_factor: relative to LOD 0
    ///   [0.0, 0.0, 0.0],      // translation:  world-space origin offset
    /// );
    /// ```
    #[wasm_bindgen(constructor)]
    pub fn new(
        volume_shape: Vec<u32>,
        chunk_shape: Vec<u32>,
        voxel_size: Vec<f32>,
        scale_factor: f32,
        translation: Vec<f32>,
    ) -> Result<JsLevelMetadata, JsValue> {
        let triple_u32 = |v: &Vec<u32>, name: &str| -> Result<(u32, u32, u32), JsValue> {
            if v.len() != 3 {
                return Err(JsValue::from_str(&format!(
                    "{} must be a 3-element [z, y, x] array, got length {}", name, v.len()
                )));
            }
            Ok((v[0], v[1], v[2]))
        };
        let triple_f32 = |v: &Vec<f32>, name: &str| -> Result<(f32, f32, f32), JsValue> {
            if v.len() != 3 {
                return Err(JsValue::from_str(&format!(
                    "{} must be a 3-element [z, y, x] array, got length {}", name, v.len()
                )));
            }
            Ok((v[0], v[1], v[2]))
        };
        Ok(Self {
            volume_size: triple_u32(&volume_shape, "volume_shape")?,
            chunk_size:  triple_u32(&chunk_shape,  "chunk_shape")?,
            voxel_size:  triple_f32(&voxel_size,   "voxel_size")?,
            scale_factor,
            translation: triple_f32(&translation,  "translation")?,
        })
    }

    /// Volume shape as `[z, y, x]` voxel counts.
    #[wasm_bindgen(getter)]
    pub fn volume_size(&self) -> Vec<u32> {
        vec![self.volume_size.0, self.volume_size.1, self.volume_size.2]
    }

    /// Chunk shape as `[z, y, x]` voxel counts.
    #[wasm_bindgen(getter)]
    pub fn chunk_size(&self) -> Vec<u32> {
        vec![self.chunk_size.0, self.chunk_size.1, self.chunk_size.2]
    }

    /// Voxel size as `[z, y, x]` world-space units per voxel.
    #[wasm_bindgen(getter)]
    pub fn voxel_size(&self) -> Vec<f32> {
        vec![self.voxel_size.0, self.voxel_size.1, self.voxel_size.2]
    }

    /// Get scale factor
    #[wasm_bindgen(getter)]
    pub fn scale_factor(&self) -> f32 {
        self.scale_factor
    }
}

impl JsLevelMetadata {
    fn to_lod_level_config(&self) -> LodLevelConfig {
        LodLevelConfig {
            volume_size: self.volume_size,
            tile_size: self.chunk_size,
            voxel_size: self.voxel_size,
            scale_factor: self.scale_factor,
            translation: self.translation,
        }
    }
}


// ── Virtual-texture visuals: slice Image + one class per volume mode ────────
//
// All of these stream tiles through bovista's virtual texture: bovista
// publishes `wanted` each prepare; JS polls it via `wantedKeys()` and pushes
// tile data via `setChunkDataU8/U16`. The shared machinery lives in the macro;
// per-type knobs go in each invocation's `extra` block.

/// Generate the JS wrapper struct + `#[wasm_bindgen]` impl for a
/// virtual-texture-backed visual (`Image`, `Labels`, `Volume` and `LabelVolume`).
macro_rules! js_vt_visual {
    // Public arm: default (normalized) u16/u8 packers — full-range → [0, 1].
    (
        $wrapper:ident,
        $js_name:literal,
        $rust_ty:ident
        $(, extra: { $($extra:tt)* })?
    ) => {
        js_vt_visual!(
            @full $wrapper, $js_name, $rust_ty,
            bindings_common::pack_u16_tile, bindings_common::pack_u8_tile
            $(, extra: { $($extra)* })?
        );
    };
    // Full arm: caller supplies the tile packers. Labels pass the
    // raw-magnitude variants so integer IDs survive the R16Float atlas.
    (
        @full
        $wrapper:ident,
        $js_name:literal,
        $rust_ty:ident,
        $pack16:path,
        $pack8:path
        $(, extra: { $($extra:tt)* })?
    ) => {
        #[wasm_bindgen(js_name = $js_name)]
        pub struct $wrapper {
            inner: VisualRef,
            pending_chunks: PendingChunks,
            wanted: crate::visuals::virtual_texture::Wanted,
            atlas_format: wgpu::TextureFormat,
        }

        impl $wrapper {
            fn push_tile(&self, lod_level: usize, t: u32, z: u32, y: u32, x: u32, tile: TileData) {
                push_tile(&self.pending_chunks, &self.wanted, TileKey { lod_level, t, z, y, x }, tile);
            }
        }

        #[visual_methods($rust_ty)]
        #[wasm_bindgen]
        impl $wrapper {
            /// `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm" for
            /// values, "rgba8unorm" or "rgba16float" for colors.
            /// r32float holds uint16 and float32 data exactly at twice the
            /// memory. r16unorm holds uint16 data exactly at no extra memory;
            /// where the device or visual doesn't support it, it means r32float.
            /// Both take tiles through `setChunkDataF32` and `setChunkDataU16`.
            /// r8unorm holds uint8 data exactly at half the memory, and takes it through
            /// `setChunkDataU8` too; for labels, it means r16float.
            /// rgba8unorm takes them through `setChunkDataRgba8`, and rgba16float
            /// through `setChunkDataRgbaF32`. Contrast limits and the colormap then
            /// apply to each channel. Labels can't be colors.
            #[wasm_bindgen(constructor)]
            pub fn new(
                viewer: &JsViewer,
                levels: Vec<JsLevelMetadata>,
                max_chunks: usize,
                atlas_count: Option<usize>,
                atlas_format: Option<String>,
            ) -> Result<Self, JsValue> {
                let atlas_format =
                    bindings_common::atlas_format(atlas_format.as_deref().unwrap_or("r16float"))
                        .map_err(js_error)?;
                let rust_levels: Vec<LodLevelConfig> =
                    levels.iter().map(|l| l.to_lod_level_config()).collect();
                let renderer = viewer.renderer();
                let visual = $rust_ty::with_format(
                    renderer.device(),
                    renderer.queue(),
                    renderer.surface_format(),
                    renderer.camera_bind_group_layout(),
                    rust_levels,
                    max_chunks,
                    atlas_count.unwrap_or(1),
                    atlas_format,
                );
                let atlas_format = visual.atlas_format();
                let pending_chunks = visual.pending_chunks().unwrap();
                let wanted = visual.wanted_handle();
                let inner = Rc::new(RefCell::new(visual));
                Ok(Self { inner, pending_chunks, wanted, atlas_format })
            }

            /// Snapshot of the tile keys bovista currently wants. Returned as a
            /// flat Uint32Array `[lod, t, z, y, x, priority, lod, t, ...]`
            /// sorted by priority.
            #[wasm_bindgen(js_name = wantedKeys)]
            pub fn wanted_keys(&self) -> js_sys::Uint32Array {
                let flat: Vec<u32> = crate::visuals::virtual_texture::wanted_sorted(&self.wanted)
                    .into_iter()
                    .flat_map(|(lod, t, z, y, x, p)| [lod as u32, t, z, y, x, p as u32])
                    .collect();
                js_sys::Uint32Array::from(flat.as_slice())
            }

            #[wasm_bindgen(js_name = setContrast)]
            pub fn set_contrast(&self, min: f32, max: f32) -> Result<(), JsValue> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_contrast_limits(min, max)
                ).map_err(|e| JsValue::from_str(&e))
            }

            /// Set the blend mode (Normal or Additive). Additive enables
            /// order-independent multi-channel compositing.
            #[wasm_bindgen(js_name = setBlendMode)]
            pub fn set_blend_mode(&self, mode: JsBlendMode) -> Result<(), JsValue> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_blend_mode(mode.into())
                ).map_err(|e| JsValue::from_str(&e))
            }

            /// Set per-visual opacity in [0, 1].
            #[wasm_bindgen(js_name = setOpacity)]
            pub fn set_opacity(&self, opacity: f32) -> Result<(), JsValue> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_opacity(opacity)
                ).map_err(|e| JsValue::from_str(&e))
            }

            /// Set a colormap LUT (Uint8Array of 1024 bytes: 256 RGBA entries, values 0-255).
            /// Pass a zero-length array to reset to grayscale.
            #[wasm_bindgen(js_name = setColormap)]
            pub fn set_colormap(&self, rgba: &Uint8Array) -> Result<(), JsValue> {
                let bytes = rgba.to_vec();
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_colormap(&bytes)
                ).map_err(|e| JsValue::from_str(&e))
            }

            pub fn set_lod_bias(&self, bias: f32) -> Result<(), JsValue> {}

            /// Place the visual in the world: a row-major 4x4 matrix taking
            /// (x, y, z, 1) in the space of `LevelMetadata` to world space.
            #[wasm_bindgen(js_name = setTransform)]
            pub fn set_transform(&self, matrix: &[f32]) -> Result<(), JsValue> {
                let transform = transform(matrix)?;
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_transform(transform)
                ).map_err(js_error)
            }

            /// Hide what's behind any of these planes (at most 8). `planes` holds
            /// six values for each: a position and a normal, as (x, y, z) before the
            /// transform. The side that the normal points to stays visible.
            #[wasm_bindgen(js_name = setClipPlanes)]
            pub fn set_clip_planes(&self, planes: &[f32]) -> Result<(), JsValue> {
                let planes = clip_planes(planes)?;
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_clip_planes(planes)
                ).map_err(js_error)
            }

            /// Add this to the scene, in all of the canvas or in the viewport
            /// `[x, y, width, height]` (pixels from the top left).
            #[wasm_bindgen(js_name = addTo)]
            pub fn add_to(&self, viewer: &mut JsViewer, viewport: Option<Vec<u32>>) -> Result<usize, JsValue> {
                add_to(viewer, self.inner.clone(), viewport)
            }

            /// Treat colormap colors as display (sRGB) values and output them
            /// unchanged. By default they are linear light and get encoded.
            #[wasm_bindgen(js_name = setDisplayColors)]
            pub fn set_display_colors(&self, enabled: bool) -> Result<(), JsValue> {}

            /// Blend neighboring voxels linearly instead of showing the nearest
            /// one (the default). Labels ignore this.
            #[wasm_bindgen(js_name = setInterpolation)]
            pub fn set_interpolation(&self, linear: bool) -> Result<(), JsValue> {}

            /// Tiles uploaded per frame (default 16).
            #[wasm_bindgen(js_name = setMaxTilesPerFrame)]
            pub fn set_max_tiles_per_frame(&self, tiles: usize) -> Result<(), JsValue> {}

            /// Show timepoint `t` (0..=8191), the `t` of `wantedKeys()` and
            /// `setChunkData*`. Tiles of other timepoints stay cached.
            #[wasm_bindgen(js_name = setDesiredTimepoint)]
            pub fn set_desired_timepoint(&self, t: u32) -> Result<(), JsValue> {}

            /// Number of tiles that were pushed but not uploaded yet. If this is
            /// nonzero after a frame, draw another one to show more of them.
            #[wasm_bindgen(js_name = pendingCount)]
            pub fn pending_count(&self) -> usize {
                self.pending_chunks.lock().unwrap().len()
            }

            /// Provide float32 tile data, stored as is (rounded to half floats
            /// in an r16float atlas): contrast limits are in the data's units.
            #[wasm_bindgen(js_name = setChunkDataF32)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_f32(
                &self,
                lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[f32],
                z_shape: u32, y_shape: u32, x_shape: u32,
            ) {
                if !check_chunk_len(data.len() as u32, lod, t, z, y, x, z_shape, y_shape, x_shape) {
                    return;
                }
                let tile = bindings_common::pack_f32_tile(data, z_shape, y_shape, x_shape, self.atlas_format);
                self.push_tile(lod, t, z, y, x, tile);
            }

            /// Provide uint16 tile data. In an r16float atlas, the full u16 range
            /// maps to [0, 1]. Others store it as is, so that contrast limits are
            /// in the data's units.
            ///
            /// TODO: switch to `({ lod, t, z, y, x, shape, channel }, data)` object-args
            /// when multi-channel support lands.
            #[wasm_bindgen(js_name = setChunkDataU16)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_u16(
                &self,
                lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &js_sys::Uint16Array,
                z_shape: u32, y_shape: u32, x_shape: u32,
            ) -> Result<(), JsValue> {
                if !check_chunk_len(data.length(), lod, t, z, y, x, z_shape, y_shape, x_shape) {
                    return Ok(());
                }
                let values = data.to_vec();
                let tile = if self.atlas_format == wgpu::TextureFormat::R16Float {
                    $pack16(values, z_shape, y_shape, x_shape)
                } else {
                    bindings_common::pack_exact_u16_tile(&values, z_shape, y_shape, x_shape, self.atlas_format)
                };
                self.push_tile(lod, t, z, y, x, tile);
                Ok(())
            }

            /// Provide color tile data for an rgba8unorm atlas: `channels` (3 or 4) bytes
            /// per voxel, with straight alpha. For the contrast limits, 0 to 255 maps to
            /// [0, 1].
            #[wasm_bindgen(js_name = setChunkDataRgba8)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_rgba8(
                &self,
                lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[u8],
                z_shape: u32, y_shape: u32, x_shape: u32, channels: usize,
            ) -> Result<(), JsValue> {
                bindings_common::check_color_tile(self.atlas_format, wgpu::TextureFormat::Rgba8Unorm, channels)
                    .map_err(js_error)?;
                if !data.len().is_multiple_of(channels) {
                    return Err(js_error("data has part of a voxel"));
                }
                if !check_chunk_len((data.len() / channels) as u32, lod, t, z, y, x, z_shape, y_shape, x_shape) {
                    return Ok(());
                }
                let tile = bindings_common::pack_rgba8_tile(data, channels, z_shape, y_shape, x_shape);
                self.push_tile(lod, t, z, y, x, tile);
                Ok(())
            }

            /// Provide color tile data for an rgba16float atlas: `channels` (3 or 4) values
            /// per voxel, with straight alpha in 0 to 1. They're rounded to half floats,
            /// and contrast limits are in the data's units.
            #[wasm_bindgen(js_name = setChunkDataRgbaF32)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_rgba_f32(
                &self,
                lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &[f32],
                z_shape: u32, y_shape: u32, x_shape: u32, channels: usize,
            ) -> Result<(), JsValue> {
                bindings_common::check_color_tile(self.atlas_format, wgpu::TextureFormat::Rgba16Float, channels)
                    .map_err(js_error)?;
                if !data.len().is_multiple_of(channels) {
                    return Err(js_error("data has part of a voxel"));
                }
                if !check_chunk_len((data.len() / channels) as u32, lod, t, z, y, x, z_shape, y_shape, x_shape) {
                    return Ok(());
                }
                let tile = bindings_common::pack_rgba_f32_tile(data, channels, z_shape, y_shape, x_shape);
                self.push_tile(lod, t, z, y, x, tile);
                Ok(())
            }

            /// Provide uint8 tile data. In an r16float atlas, the full u8 range maps to
            /// [0, 1]. An r8unorm one stores it as is.
            #[wasm_bindgen(js_name = setChunkDataU8)]
            #[allow(clippy::too_many_arguments)]
            pub fn set_chunk_data_u8(
                &self,
                lod: usize, t: u32, z: u32, y: u32, x: u32,
                data: &js_sys::Uint8Array,
                z_shape: u32, y_shape: u32, x_shape: u32,
            ) -> Result<(), JsValue> {
                if !matches!(self.atlas_format, wgpu::TextureFormat::R16Float | wgpu::TextureFormat::R8Unorm) {
                    return Err(js_error("only r16float and r8unorm atlases take uint8 tiles; use setChunkDataF32"));
                }
                if !check_chunk_len(data.length(), lod, t, z, y, x, z_shape, y_shape, x_shape) {
                    return Ok(());
                }
                let tile = if self.atlas_format == wgpu::TextureFormat::R8Unorm {
                    bindings_common::pack_exact_u8_tile(data.to_vec(), z_shape, y_shape, x_shape)
                } else {
                    $pack8(data.to_vec(), z_shape, y_shape, x_shape)
                };
                self.push_tile(lod, t, z, y, x, tile);
                Ok(())
            }

            /// Returns [loaded, visible] tile counts.
            #[wasm_bindgen(js_name = getStats)]
            pub fn get_stats(&self) -> Vec<usize> {
                bindings_common::with_visual_ref::<$rust_ty, _, _>(&self.inner, |v| {
                    let (loaded, visible) = v.get_stats();
                    vec![loaded, visible]
                })
                .unwrap_or_else(|_| vec![0, 0])
            }

            $($($extra)*)?
        }

        impl $wrapper {
            pub(crate) fn get_inner(&self) -> VisualRef {
                self.inner.clone()
            }
        }
    };
}

js_vt_visual!(JsImage, "Image", Image, extra: {
    #[wasm_bindgen(js_name = setSliceZ)]
    pub fn set_slice_z(&self, z: f32) -> Result<(), JsValue> {}
    #[wasm_bindgen(js_name = setSliceY)]
    pub fn set_slice_y(&self, y: f32) -> Result<(), JsValue> {}
    #[wasm_bindgen(js_name = setSliceX)]
    pub fn set_slice_x(&self, x: f32) -> Result<(), JsValue> {}

    /// Set an arbitrary slice plane from a point and normal.
    #[wasm_bindgen(js_name = setSlicePlane)]
    pub fn set_slice_plane(&self, px: f32, py: f32, pz: f32, nx: f32, ny: f32, nz: f32) -> Result<(), JsValue> {
        bindings_common::with_visual_mut::<Image, _, _>(
            &self.inner,
            |v| v.set_slice_plane(SlicePlane::new([px, py, pz], [nx, ny, nz]))
        ).map_err(|e| JsValue::from_str(&e))
    }

    /// Set an oblique slice plane from two angles + an offset about `center`,
    /// returning the resulting unit normal `[nx, ny, nz]` — pass it to
    /// `Viewer.alignCameraToSlice` to face the slice head-on.
    #[wasm_bindgen(js_name = setSliceFromAngles)]
    pub fn set_slice_from_angles(
        &self, cx: f32, cy: f32, cz: f32, angle_x: f32, angle_y: f32, offset: f32,
    ) -> Result<Vec<f32>, JsValue> {
        let plane = SlicePlane::from_angles([cx, cy, cz], angle_x, angle_y, offset);
        bindings_common::with_visual_mut::<Image, _, _>(
            &self.inner,
            |v| { v.set_slice_plane(plane); vec![plane.normal[0], plane.normal[1], plane.normal[2]] }
        ).map_err(|e| JsValue::from_str(&e))
    }

    /// Enable or disable debug LOD tinting (green=LOD0, red=coarsest).
    #[wasm_bindgen(js_name = setDebugMode)]
    pub fn set_debug_mode(&self, enabled: bool) -> Result<(), JsValue> {}
});

// Labels: 2D segmentation-mask visual. Same slice surface as Image, but tile
// data is packed by magnitude (raw integer IDs) and the shader renders each ID
// as a flat hashed color (ID 0 transparent). setContrast is inherited but inert.
js_vt_visual!(@full JsLabels, "Labels", Labels,
    bindings_common::pack_u16_label_tile, bindings_common::pack_u8_label_tile,
    extra: {
        #[wasm_bindgen(js_name = setSliceZ)]
        pub fn set_slice_z(&self, z: f32) -> Result<(), JsValue> {}
        #[wasm_bindgen(js_name = setSliceY)]
        pub fn set_slice_y(&self, y: f32) -> Result<(), JsValue> {}
        #[wasm_bindgen(js_name = setSliceX)]
        pub fn set_slice_x(&self, x: f32) -> Result<(), JsValue> {}

        /// Set an arbitrary slice plane from a point and normal.
        #[wasm_bindgen(js_name = setSlicePlane)]
        pub fn set_slice_plane(&self, px: f32, py: f32, pz: f32, nx: f32, ny: f32, nz: f32) -> Result<(), JsValue> {
            bindings_common::with_visual_mut::<Labels, _, _>(
                &self.inner,
                |v| v.set_slice_plane(SlicePlane::new([px, py, pz], [nx, ny, nz]))
            ).map_err(|e| JsValue::from_str(&e))
        }

        /// Set an oblique slice plane from two angles + an offset about `center`,
        /// returning the resulting unit normal `[nx, ny, nz]`.
        #[wasm_bindgen(js_name = setSliceFromAngles)]
        pub fn set_slice_from_angles(
            &self, cx: f32, cy: f32, cz: f32, angle_x: f32, angle_y: f32, offset: f32,
        ) -> Result<Vec<f32>, JsValue> {
            let plane = SlicePlane::from_angles([cx, cy, cz], angle_x, angle_y, offset);
            bindings_common::with_visual_mut::<Labels, _, _>(
                &self.inner,
                |v| { v.set_slice_plane(plane); vec![plane.normal[0], plane.normal[1], plane.normal[2]] }
            ).map_err(|e| JsValue::from_str(&e))
        }

        /// Reshuffle the label→color mapping (napari "shuffle colors").
        #[wasm_bindgen(js_name = setLabelSeed)]
        pub fn set_label_seed(&self, seed: f32) -> Result<(), JsValue> {}

        /// Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
        /// ID `i` gets entry `i`. Alpha 0 makes a label background.
        #[wasm_bindgen(js_name = setLabelTable)]
        pub fn set_label_table(&self, rgba: &[u8]) -> Result<(), JsValue> {
            bindings_common::with_visual_mut::<Labels, _, _>(&self.inner, |v| v.set_label_table(rgba))
                .map_err(js_error)
        }

        /// Provide uint16 label tile data (raw integer IDs; exact up to 2048).
        #[wasm_bindgen(js_name = setLabelDataU16)]
        #[allow(clippy::too_many_arguments)]
        pub fn set_label_data_u16(
            &self,
            lod: usize, t: u32, z: u32, y: u32, x: u32,
            data: &js_sys::Uint16Array,
            z_shape: u32, y_shape: u32, x_shape: u32,
        ) -> Result<(), JsValue> {
            self.set_chunk_data_u16(lod, t, z, y, x, data, z_shape, y_shape, x_shape)
        }

        /// Provide uint8 label tile data (raw integer IDs).
        #[wasm_bindgen(js_name = setLabelDataU8)]
        #[allow(clippy::too_many_arguments)]
        pub fn set_label_data_u8(
            &self,
            lod: usize, t: u32, z: u32, y: u32, x: u32,
            data: &js_sys::Uint8Array,
            z_shape: u32, y_shape: u32, x_shape: u32,
        ) -> Result<(), JsValue> {
            self.set_chunk_data_u8(lod, t, z, y, x, data, z_shape, y_shape, x_shape)
        }

        /// Enable or disable debug LOD tinting.
        #[wasm_bindgen(js_name = setDebugMode)]
        pub fn set_debug_mode(&self, enabled: bool) -> Result<(), JsValue> {}
    }
);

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

/// The settings that are given in a `VolumeRendering` object.
struct Settings {
    kind: String,
    given: Vec<(String, JsValue)>,
}

impl Settings {
    fn new(object: &JsValue) -> Result<Self, JsValue> {
        let object = object.dyn_ref::<js_sys::Object>()
            .ok_or_else(|| js_error("rendering must be an object, like { type: 'mip' }"))?;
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

    fn colormap_alpha(&mut self) -> Result<bool, JsValue> {
        Ok(self.take("colormapAlpha", "true or false", JsValue::as_bool)?.unwrap_or(false))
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
                colormap_alpha: self.colormap_alpha()?,
            },
            "minip" => VolumeRendering::Minip { colormap_alpha: self.colormap_alpha()? },
            "average" => VolumeRendering::Average { colormap_alpha: self.colormap_alpha()? },
            "iso" => VolumeRendering::Iso {
                threshold: self.number("threshold", VolumeRendering::DEFAULT_ISO_THRESHOLD)?,
                color: self.surface_color()?,
            },
            other => return Err(js_error(format!(
                "a rendering's type must be 'translucent', 'mip', 'minip', 'average' or 'iso', not '{other}'"
            ))),
        };
        match self.given.first() {
            Some((name, _)) => Err(js_error(format!("'{}' has no {name}", self.kind))),
            None => Ok(rendering),
        }
    }
}

js_vt_visual!(JsVolume, "Volume", Volume, extra: {
    /// What it looks like, such as `{ type: 'mip', attenuation: 0.5 }`: a MIP at first.
    /// Tiles stay loaded.
    #[wasm_bindgen(js_name = setRendering)]
    pub fn set_rendering(&self, rendering: &JsVolumeRendering) -> Result<(), JsValue> {
        let rendering = Settings::new(rendering)?.rendering()?;
        bindings_common::with_visual_mut::<Volume, _, _>(&self.inner, |v| v.set_rendering(rendering))
            .map_err(js_error)
    }
    pub fn set_relative_step_size(&self, step: f32) -> Result<(), JsValue> {}
});

// LabelVolume: 3D segmentation as a first-hit isosurface colored per label.
// Tiles packed raw-magnitude (integer IDs).
js_vt_visual!(@full JsLabelVolume, "LabelVolume", LabelVolume,
    bindings_common::pack_u16_label_tile, bindings_common::pack_u8_label_tile,
    extra: {
        pub fn set_relative_step_size(&self, step: f32) -> Result<(), JsValue> {}

        /// Reshuffle the label→color mapping (napari "shuffle colors").
        #[wasm_bindgen(js_name = setLabelSeed)]
        pub fn set_label_seed(&self, seed: f32) -> Result<(), JsValue> {}

        /// Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
        /// ID `i` gets entry `i`. Alpha 0 makes a label background.
        #[wasm_bindgen(js_name = setLabelTable)]
        pub fn set_label_table(&self, rgba: &[u8]) -> Result<(), JsValue> {
            bindings_common::with_visual_mut::<LabelVolume, _, _>(&self.inner, |v| v.set_label_table(rgba))
                .map_err(js_error)
        }

        /// Provide uint16 label tile data (raw integer IDs; exact up to 2048).
        #[wasm_bindgen(js_name = setLabelDataU16)]
        #[allow(clippy::too_many_arguments)]
        pub fn set_label_data_u16(
            &self,
            lod: usize, t: u32, z: u32, y: u32, x: u32,
            data: &js_sys::Uint16Array,
            z_shape: u32, y_shape: u32, x_shape: u32,
        ) -> Result<(), JsValue> {
            self.set_chunk_data_u16(lod, t, z, y, x, data, z_shape, y_shape, x_shape)
        }

        /// Provide uint8 label tile data (raw integer IDs).
        #[wasm_bindgen(js_name = setLabelDataU8)]
        #[allow(clippy::too_many_arguments)]
        pub fn set_label_data_u8(
            &self,
            lod: usize, t: u32, z: u32, y: u32, x: u32,
            data: &js_sys::Uint8Array,
            z_shape: u32, y_shape: u32, x_shape: u32,
        ) -> Result<(), JsValue> {
            self.set_chunk_data_u8(lod, t, z, y, x, data, z_shape, y_shape, x_shape)
        }
    }
);

/// JavaScript wrapper for Points — colored point cloud.
#[wasm_bindgen(js_name = "Points")]
pub struct JsPoints {
    inner: VisualRef,
}

#[wasm_bindgen]
impl JsPoints {
    /// Create a point cloud from flat Float32Arrays.
    ///
    /// `positions` is a flat array of XYZ triples; `colors` is a flat array of RGB triples
    /// (values 0–1). Both must have length 3 × n_points.
    #[wasm_bindgen(constructor)]
    pub fn new(viewer: &JsViewer, positions: &js_sys::Float32Array, colors: &js_sys::Float32Array) -> Result<JsPoints, JsValue> {
        let pos = positions.to_vec();
        let col = colors.to_vec();
        if pos.len() != col.len() || !pos.len().is_multiple_of(3) {
            return Err(JsValue::from_str("positions and colors must be flat XYZ/RGB arrays of equal length"));
        }
        let n = pos.len() / 3;
        let vertices: Vec<PointVertex> = (0..n)
            .map(|i| PointVertex {
                position: [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]],
                color:    [col[i * 3], col[i * 3 + 1], col[i * 3 + 2]],
            })
            .collect();
        let renderer = viewer.renderer();
        let visual = Points::new(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            vertices,
        );
        Ok(Self { inner: Rc::new(RefCell::new(visual)) })
    }

    /// Create a test cube of points.
    #[wasm_bindgen(js_name = testCube)]
    pub fn test_cube(viewer: &JsViewer, size: u32) -> JsPoints {
        let renderer = viewer.renderer();
        let visual = Points::test_cube(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            size,
        );
        Self { inner: Rc::new(RefCell::new(visual)) }
    }
}

/// JavaScript wrapper for Lines — line segments and wireframes.
#[wasm_bindgen(js_name = "Lines")]
pub struct JsLines {
    inner: VisualRef,
}

#[wasm_bindgen]
impl JsLines {
    /// Create a lines visual from flat Float32Arrays.
    ///
    /// Each consecutive pair of vertices defines one line segment.
    /// `positions` and `colors` are flat arrays of length 3 × n_vertices.
    #[wasm_bindgen(constructor)]
    pub fn new(viewer: &JsViewer, positions: &js_sys::Float32Array, colors: &js_sys::Float32Array) -> Result<JsLines, JsValue> {
        let pos = positions.to_vec();
        let col = colors.to_vec();
        if pos.len() != col.len() || !pos.len().is_multiple_of(3) {
            return Err(JsValue::from_str("positions and colors must be flat XYZ/RGB arrays of equal length"));
        }
        let n = pos.len() / 3;
        let vertices: Vec<LineVertex> = (0..n)
            .map(|i| LineVertex {
                position: [pos[i * 3], pos[i * 3 + 1], pos[i * 3 + 2]],
                color:    [col[i * 3], col[i * 3 + 1], col[i * 3 + 2]],
            })
            .collect();
        let renderer = viewer.renderer();
        let visual = Lines::new(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            vertices,
        );
        Ok(Self { inner: Rc::new(RefCell::new(visual)) })
    }

    /// Create a 3-axis helper (X=red, Y=green, Z=blue).
    #[wasm_bindgen(js_name = axisHelper)]
    pub fn axis_helper(viewer: &JsViewer, length: f32) -> JsLines {
        let renderer = viewer.renderer();
        let visual = Lines::axis_helper(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            length,
        );
        Self { inner: Rc::new(RefCell::new(visual)) }
    }

    /// Create a wireframe unit cube.
    #[wasm_bindgen(js_name = testCube)]
    pub fn test_cube(viewer: &JsViewer) -> JsLines {
        let renderer = viewer.renderer();
        let visual = Lines::test_cube(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
        );
        Self { inner: Rc::new(RefCell::new(visual)) }
    }
}

// ── Geometry ─────────────────────────────────────────────────────────────────

/// Generate the JS wrapper struct + `#[wasm_bindgen]` impl for a geometry
/// visual. `extra` holds what's specific to it.
macro_rules! js_geometry_visual {
    ($(#[$doc:meta])* $wrapper:ident, $js_name:literal, $rust_ty:ident, extra: { $($extra:tt)* }) => {
        $(#[$doc])*
        #[wasm_bindgen(js_name = $js_name)]
        pub struct $wrapper {
            inner: VisualRef,
        }

        impl $wrapper {
            fn with_visual<R>(&self, f: impl FnOnce(&mut $rust_ty) -> R) -> Result<R, JsValue> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(&self.inner, f).map_err(js_error)
            }
        }

        #[wasm_bindgen]
        impl $wrapper {
            #[wasm_bindgen(constructor)]
            pub fn new(viewer: &JsViewer) -> Self {
                let renderer = viewer.renderer();
                let visual = $rust_ty::new(
                    renderer.device(), renderer.surface_format(), renderer.camera_bind_group_layout(),
                );
                Self { inner: Rc::new(RefCell::new(visual)) }
            }

            /// Take positions as pixels from the top left corner of the viewport,
            /// y down, instead of world coordinates. The camera then has no effect.
            #[wasm_bindgen(js_name = setScreenSpace)]
            pub fn set_screen_space(&self, enabled: bool) -> Result<(), JsValue> {
                self.with_visual(|v| v.set_screen_space(enabled))
            }

            #[wasm_bindgen(js_name = setBlendMode)]
            pub fn set_blend_mode(&self, mode: JsBlendMode) -> Result<(), JsValue> {
                self.with_visual(|v| v.set_blend_mode(mode.into()))
            }

            /// Set the opacity multiplier in [0, 1].
            #[wasm_bindgen(js_name = setOpacity)]
            pub fn set_opacity(&self, opacity: f32) -> Result<(), JsValue> {
                self.with_visual(|v| v.set_opacity(opacity))
            }

            /// Place the visual in the world: a row-major 4x4 matrix taking
            /// data (x, y, z, 1) to world space.
            #[wasm_bindgen(js_name = setTransform)]
            pub fn set_transform(&self, matrix: &[f32]) -> Result<(), JsValue> {
                let transform = transform(matrix)?;
                self.with_visual(|v| v.set_transform(transform))
            }

            /// Hide what's behind any of these planes (at most 8). `planes` holds
            /// six values for each: a position and a normal, as (x, y, z) before the
            /// transform. The side that the normal points to stays visible.
            #[wasm_bindgen(js_name = setClipPlanes)]
            pub fn set_clip_planes(&self, planes: &[f32]) -> Result<(), JsValue> {
                let planes = clip_planes(planes)?;
                self.with_visual(|v| v.set_clip_planes(planes))
            }

            /// Add this to the scene, in all of the canvas or in the viewport
            /// `[x, y, width, height]` (pixels from the top left).
            #[wasm_bindgen(js_name = addTo)]
            pub fn add_to(&self, viewer: &mut JsViewer, viewport: Option<Vec<u32>>) -> Result<usize, JsValue> {
                add_to(viewer, self.inner.clone(), viewport)
            }

            $($extra)*
        }
    };
}

js_geometry_visual!(
    /// Symbols at 3D positions, always facing the camera. Colors are RGBA in 0-1
    /// with straight alpha, in display (sRGB) values. All arrays are flat.
    JsMarkers, "Markers", Markers, extra: {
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
            let centers = rows::<3, _>("centers", centers)?;
            let face_colors = rows::<4, _>("face_colors", face_colors)?;
            let edge_colors = rows::<4, _>("edge_colors", edge_colors)?;
            let n = centers.len();
            check_length("sizes", sizes.len(), n)?;
            check_length("face_colors", face_colors.len(), n)?;
            check_length("edge_colors", edge_colors.len(), n)?;
            check_length("edge_widths", edge_widths.len(), n)?;
            check_length("symbols", symbols.len(), n)?;
            let markers: Vec<_> = (0..n)
                .map(|i| Marker {
                    center: centers[i], size: sizes[i], face_color: face_colors[i],
                    edge_color: edge_colors[i], edge_width: edge_widths[i], symbol: symbols[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&markers))
        }

        /// Keep diameters on screen between `min` and `max` pixels.
        #[wasm_bindgen(js_name = setSizeLimits)]
        pub fn set_size_limits(&self, min: f32, max: f32) -> Result<(), JsValue> {
            self.with_visual(|v| v.set_size_limits(min, max))
        }

        /// Width of antialiased edges in pixels (default 1); 0 for sharp ones.
        #[wasm_bindgen(js_name = setAntialias)]
        pub fn set_antialias(&self, pixels: f32) -> Result<(), JsValue> {
            self.with_visual(|v| v.set_antialias(pixels))
        }

        /// Light markers as if they were spheres, and let them intersect as such.
        #[wasm_bindgen(js_name = setSpherical)]
        pub fn set_spherical(&self, enabled: bool) -> Result<(), JsValue> {
            self.with_visual(|v| v.set_spherical(enabled))
        }
    }
);

js_geometry_visual!(
    /// Line segments with a width in pixels and round caps.
    JsSegments, "Segments", Segments, extra: {
        /// Replace all segments. Per segment, the ends have 3 values and their
        /// colors 4. Colors are interpolated between the ends.
        #[wasm_bindgen(js_name = setData)]
        pub fn set_data(
            &self, starts: &[f32], ends: &[f32], start_colors: &[f32], end_colors: &[f32],
        ) -> Result<(), JsValue> {
            let starts = rows::<3, _>("starts", starts)?;
            let ends = rows::<3, _>("ends", ends)?;
            let start_colors = rows::<4, _>("start_colors", start_colors)?;
            let end_colors = rows::<4, _>("end_colors", end_colors)?;
            let n = starts.len();
            check_length("ends", ends.len(), n)?;
            check_length("start_colors", start_colors.len(), n)?;
            check_length("end_colors", end_colors.len(), n)?;
            let segments: Vec<_> = (0..n)
                .map(|i| Segment {
                    start: starts[i], end: ends[i], start_color: start_colors[i], end_color: end_colors[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&segments))
        }

        /// Width of the lines in pixels (default 1).
        #[wasm_bindgen(js_name = setWidth)]
        pub fn set_width(&self, pixels: f32) -> Result<(), JsValue> {
            self.with_visual(|v| v.set_width(pixels))
        }
    }
);

/// Check a `(height, width)` RGBA8 texture.
fn check_texture(rgba: &[u8], width: u32, height: u32) -> Result<(), JsValue> {
    if width == 0 || height == 0 || rgba.len() != width as usize * height as usize * 4 {
        return Err(js_error("texture must hold 4 * width * height bytes"));
    }
    Ok(())
}

js_geometry_visual!(
    /// A triangle mesh, seen from both sides.
    JsMesh, "Mesh", Mesh, extra: {
        /// Replace the mesh. Per vertex: 3 values in `vertices`, 4 in `colors`
        /// (multiplied with the texture), 3 in `normals` (only used with a light)
        /// and 2 in `uvs`. `faces` has 3 vertex indices per triangle.
        #[wasm_bindgen(js_name = setData)]
        pub fn set_data(
            &self, vertices: &[f32], faces: &[u32], colors: &[f32],
            normals: Option<Vec<f32>>, uvs: Option<Vec<f32>>,
        ) -> Result<(), JsValue> {
            let positions = rows::<3, _>("vertices", vertices)?;
            let colors = rows::<4, _>("colors", colors)?;
            let n = positions.len();
            let normals = normals.unwrap_or_else(|| vec![0.0; 3 * n]);
            let normals = rows::<3, _>("normals", &normals)?;
            let uvs = uvs.unwrap_or_else(|| vec![0.0; 2 * n]);
            let uvs = rows::<2, _>("uvs", &uvs)?;
            rows::<3, _>("faces", faces)?;
            check_length("colors", colors.len(), n)?;
            check_length("normals", normals.len(), n)?;
            check_length("uvs", uvs.len(), n)?;
            if faces.iter().any(|&i| i as usize >= n) {
                return Err(js_error(format!("faces refer to vertices past the last of {n}")));
            }
            let vertices: Vec<_> = (0..n)
                .map(|i| MeshVertex {
                    position: positions[i], normal: normals[i], color: colors[i], uv: uvs[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&vertices, faces))
        }

        /// Direction `[x, y, z]` towards a light in world space, or nothing for
        /// flat colors.
        #[wasm_bindgen(js_name = setLight)]
        pub fn set_light(&self, direction: Option<Vec<f32>>) -> Result<(), JsValue> {
            let direction = direction.map(|d| fixed::<3>("direction", &d)).transpose()?;
            self.with_visual(|v| v.set_light(direction))
        }

        /// Set an RGBA8 texture, or nothing for plain vertex colors.
        #[wasm_bindgen(js_name = setTexture)]
        pub fn set_texture(&self, rgba: Option<Vec<u8>>, width: u32, height: u32) -> Result<(), JsValue> {
            if let Some(rgba) = &rgba {
                check_texture(rgba, width, height)?;
            }
            self.with_visual(|v| v.set_texture(rgba.as_deref().map(|rgba| (width, height, rgba))))
        }
    }
);

js_geometry_visual!(
    /// Pieces of a texture that keep their size on screen, like labels.
    JsSprites, "Sprites", Sprites, extra: {
        /// Replace all sprites. Per sprite: `anchors` has 3 values, `rects` (left,
        /// top, width, height in pixels relative to the anchor, y down), `uvs`
        /// (the same in texture coordinates) and `colors` 4, and `rotations` one
        /// angle, clockwise in radians.
        #[wasm_bindgen(js_name = setData)]
        pub fn set_data(
            &self, anchors: &[f32], rects: &[f32], uvs: &[f32], colors: &[f32], rotations: &[f32],
        ) -> Result<(), JsValue> {
            let anchors = rows::<3, _>("anchors", anchors)?;
            let rects = rows::<4, _>("rects", rects)?;
            let uvs = rows::<4, _>("uvs", uvs)?;
            let colors = rows::<4, _>("colors", colors)?;
            let n = anchors.len();
            check_length("rects", rects.len(), n)?;
            check_length("uvs", uvs.len(), n)?;
            check_length("colors", colors.len(), n)?;
            check_length("rotations", rotations.len(), n)?;
            let sprites: Vec<_> = (0..n)
                .map(|i| Sprite {
                    anchor: anchors[i], rect: rects[i], uv: uvs[i], color: colors[i], rotation: rotations[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&sprites))
        }

        /// Set an RGBA8 texture with premultiplied alpha, or nothing for white.
        #[wasm_bindgen(js_name = setTexture)]
        pub fn set_texture(&self, rgba: Option<Vec<u8>>, width: u32, height: u32) -> Result<(), JsValue> {
            if let Some(rgba) = &rgba {
                check_texture(rgba, width, height)?;
            }
            self.with_visual(|v| v.set_texture(rgba.as_deref().map(|rgba| (width, height, rgba))))
        }
    }
);
