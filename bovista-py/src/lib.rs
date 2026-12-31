//! Python bindings for bovista
//!
//! The `bovista` package on PyPI: thin wrappers around the `bovista` crate, made with PyO3.

// PyO3's #[pymethods] expansion runs each return value through `.into()`. For
// methods returning `PyResult<()>` (or any `Result<_, PyErr>`), that produces
// `PyErr -> PyErr` and clippy flags it as useless. The conversion is generated
// by the macro, not us, so silence it module-wide.
#![allow(clippy::useless_conversion)]

use bovista_core::packing::{self, TileLoader, Voxels};
use bovista_core::prelude::*;
use bovista_core::scene::{borrow, borrow_mut, share, Shared};
use bovista_core::visuals::custom;
use bovista_core::visuals::geometry::{Marker, MeshVertex, Segment, Sprite, Symbol};
use bovista_core::visuals::gpu_structs::TileKey;
use bovista_core::visuals::primitives::ColorVertex;
use bovista_core::{
    AtlasOptions, BlendMode, Camera, ClipRegion, ClipSpace, Custom, Image, LabelVolume, Labels, Lines, LodLevelConfig, Markers,
    Mesh, Points, ProjectionMode, Renderer, Scene, Segments, SlicePlane, Sprites, SurfaceColor, Transform,
    Transparency, VertexBufferLayout, Viewport, Volume, VolumeDebug, VolumeRendering,
};
use numpy::ndarray::Dimension;
use numpy::{
    PyArray1, PyArray3, PyArrayDescrMethods, PyArrayMethods, PyReadonlyArray, PyReadonlyArray1, PyReadonlyArray2,
    PyReadonlyArray3, PyReadonlyArrayDyn, PyUntypedArray, PyUntypedArrayMethods,
};
use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use std::borrow::Cow;
use std::sync::{Arc, LazyLock, Mutex};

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

fn python_bool(value: bool) -> &'static str {
    if value { "True" } else { "False" }
}

/// Python wrapper for ProjectionMode enum
#[pyclass(name = "ProjectionMode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyProjectionMode {
    /// Perspective projection with field of view
    Perspective = 0,
    /// Orthographic projection with fixed size
    Orthographic = 1,
}

same_variants!(PyProjectionMode => ProjectionMode: Perspective, Orthographic);
same_variants!(ProjectionMode => PyProjectionMode: Perspective, Orthographic);

/// How a visual composites with the framebuffer. `Additive` (order-independent)
/// is the basis for multi-channel compositing.
#[pyclass(name = "BlendMode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyBlendMode {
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

same_variants!(PyBlendMode => BlendMode: Normal, Additive, NormalNoDepth, Opaque, Minimum, Multiplicative,
    AdditiveNoDepth, OpaqueNoDepth);

/// What becomes of see-through surfaces that are behind each other: `Transparency.InOrder()`,
/// `Transparency.Weighted()` or `Transparency.Peeled(layers=4, inner_surfaces=False)`. That's
/// visuals with `BlendMode.Normal`, except volumes that fill space.
#[pyclass(name = "Transparency", eq)]
#[derive(Clone, Debug, PartialEq)]
pub enum PyTransparency {
    /// They're blended in the order they are drawn in, and what's drawn after something in
    /// front of it is hidden. The fastest.
    InOrder {},
    /// Their average color, in which what's near the camera counts for more. Fast, however
    /// many there are, but only approximate.
    Weighted {},
    /// The nearest `layers` (default 4, at most 32) at each pixel are blended from back to
    /// front, which is exact. Those behind them are left out. Draws everything but volumes once
    /// per layer. With `inner_surfaces`, labels and isosurfaces also show their own surfaces
    /// behind the first, each of which takes a layer.
    #[pyo3(constructor = (layers=Transparency::DEFAULT_LAYERS, inner_surfaces=false))]
    Peeled { layers: u32, inner_surfaces: bool },
}

#[pymethods]
impl PyTransparency {
    /// The most `layers` that `Peeled` has. More count as this many.
    #[classattr]
    const MAX_LAYERS: u32 = Transparency::MAX_LAYERS;

    fn __repr__(&self) -> String {
        match self {
            Self::InOrder {} => "Transparency.InOrder()".to_owned(),
            Self::Weighted {} => "Transparency.Weighted()".to_owned(),
            Self::Peeled { layers, inner_surfaces } => {
                format!("Transparency.Peeled(layers={layers}, inner_surfaces={})", python_bool(*inner_surfaces))
            }
        }
    }
}

impl From<PyTransparency> for Transparency {
    fn from(transparency: PyTransparency) -> Self {
        match transparency {
            PyTransparency::InOrder {} => Self::InOrder,
            PyTransparency::Weighted {} => Self::Weighted,
            PyTransparency::Peeled { layers, inner_surfaces } => Self::Peeled { layers, inner_surfaces },
        }
    }
}

/// Python wrapper for the Viewer (combines window, renderer, camera, scene)
///
/// Other Python threads go on while it waits for the GPU. Use a viewer from one thread: while
/// it's waiting, using it from another is a RuntimeError. Visuals can be used from any.
#[pyclass(name = "Viewer")]
pub struct PyViewer {
    renderer: Option<Renderer>,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    depth_texture: Option<wgpu::TextureView>,
    camera: Camera,
    scene: Scene,
    background: wgpu::Color,
    width: u32,
    height: u32,
    /// The first error of the GPU since `check_gpu`. The others tend to be due to it.
    gpu_error: Arc<Mutex<Option<String>>>,
}

/// One for all viewers. With one each, wgpu panics if a visual of another viewer is drawn,
/// instead of saying what's wrong.
static INSTANCE: LazyLock<wgpu::Instance> = LazyLock::new(|| {
    wgpu::Instance::new(&wgpu::InstanceDescriptor { backends: wgpu::Backends::PRIMARY, ..Default::default() })
});

/// Texture format of the offscreen render target.
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn runtime_error(message: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(message.to_string())
}

fn value_error(message: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyValueError::new_err(message.to_string())
}

fn check_canvas_size(device: &wgpu::Device, width: u32, height: u32) -> PyResult<()> {
    let largest = device.limits().max_texture_dimension_2d;
    if width.max(height) > largest {
        return Err(value_error(format!("can't draw {width} x {height} pixels, only up to {largest} along a side")));
    }
    Ok(())
}

/// Wait for a buffer of `stride` bytes per row, and return the first `row_bytes` of each.
fn read_rows(
    device: &wgpu::Device, buffer: &wgpu::Buffer, row_bytes: usize, stride: usize, swap_red_blue: bool,
) -> PyResult<Vec<u8>> {
    let (tx, rx) = std::sync::mpsc::channel();
    buffer.slice(..).map_async(wgpu::MapMode::Read, move |result| {
        let _ = tx.send(result);
    });
    // Not PollType::Wait, which on Metal only checks every millisecond.
    let mapped = loop {
        device.poll(wgpu::PollType::Poll).map_err(runtime_error)?;
        match rx.recv_timeout(std::time::Duration::from_micros(50)) {
            Err(std::sync::mpsc::RecvTimeoutError::Timeout) => {}
            result => break result,
        }
    };
    mapped.map_err(runtime_error)?.map_err(runtime_error)?;

    let mapped = buffer.slice(..).get_mapped_range();
    let mut pixels = Vec::with_capacity(mapped.len() / stride * row_bytes);
    for row in mapped.chunks_exact(stride) {
        pixels.extend_from_slice(&row[..row_bytes]);
    }
    if swap_red_blue {
        pixels.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
    }
    Ok(pixels)
}

/// Call `f` with a visual.
fn with<T: ?Sized, R>(visual: &Shared<T>, f: impl FnOnce(&mut T) -> R) -> PyResult<R> {
    Ok(f(&mut *borrow_mut(visual).map_err(runtime_error)?))
}

impl PyViewer {
    fn initialized_renderer(&self) -> PyResult<&Renderer> {
        self.renderer.as_ref().ok_or_else(|| {
            runtime_error("Viewer not initialized. Call initialize_with_window() or initialize_offscreen() first.")
        })
    }

    /// Raise what went wrong on the GPU since the last call.
    fn check_gpu(&self) -> PyResult<()> {
        self.gpu_error.lock().unwrap().take().map_or(Ok(()), |error| Err(runtime_error(error)))
    }

    /// Request a device from `adapter` and set up everything that doesn't
    /// depend on having a window.
    fn initialize_device(
        &mut self,
        adapter: &wgpu::Adapter,
        format: wgpu::TextureFormat,
        width: u32,
        height: u32,
    ) -> PyResult<()> {
        let limits = adapter.limits();
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Bovista Device"),
            required_features: adapter.features() & bovista_core::visuals::OPTIONAL_FEATURES,
            required_limits: wgpu::Limits {
                max_buffer_size: limits.max_buffer_size,
                ..wgpu::Limits::default().using_resolution(limits)
            },
            memory_hints: Default::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| runtime_error(format!("Failed to create device: {e}")))?;
        check_canvas_size(&device, width, height)?;
        // Without this, wgpu panics.
        let first_error = self.gpu_error.clone();
        device.on_uncaptured_error(Box::new(move |error| {
            first_error.lock().unwrap().get_or_insert_with(|| error.to_string());
        }));
        let renderer = pollster::block_on(Renderer::new(device, queue, format));
        let depth_texture = renderer.create_depth_texture(width, height);
        self.check_gpu()?;
        self.depth_texture = Some(depth_texture);
        self.renderer = Some(renderer);
        self.camera.update_aspect_ratio(width as f32 / height as f32);
        self.width = width;
        self.height = height;
        Ok(())
    }

    /// Render the prepared scene to `view`.
    fn draw_to(&self, view: &wgpu::TextureView) -> PyResult<()> {
        let depth = self.depth_texture.as_ref().ok_or_else(|| runtime_error("Depth texture not created"))?;
        self.initialized_renderer()?.render(&self.scene, view, depth, self.background);
        self.check_gpu()
    }
}

#[pymethods]
impl PyViewer {
    #[new]
    #[pyo3(signature = (width=800, height=600))]
    fn new(width: u32, height: u32) -> PyResult<Self> {
        Ok(Self {
            renderer: None,
            surface: None,
            config: None,
            depth_texture: None,
            camera: Camera::new(width as f32 / height as f32),
            scene: Scene::new(),
            background: wgpu::Color::BLACK,
            width,
            height,
            gpu_error: Arc::default(),
        })
    }

    /// Initialize with a native window handle (for embedding in Qt/Tk/etc)
    ///
    /// Args:
    ///     handle: Native window handle (NSView* on macOS, HWND on Windows). It doesn't work on Linux yet
    ///     width: Window width in pixels
    ///     height: Window height in pixels
    fn initialize_with_window(&mut self, handle: usize, width: u32, height: u32) -> PyResult<()> {
        use raw_window_handle::{
            RawDisplayHandle, RawWindowHandle, HasDisplayHandle, HasWindowHandle,
        };

        // Create platform-specific raw window handle
        #[cfg(target_os = "macos")]
        let (raw_window_handle, raw_display_handle) = {
            use raw_window_handle::{AppKitWindowHandle, AppKitDisplayHandle};

            let window_handle = AppKitWindowHandle::new(std::ptr::NonNull::new(handle as *mut _)
                .ok_or_else(|| value_error("Invalid window handle"))?);
            let display_handle = AppKitDisplayHandle::new();

            (RawWindowHandle::AppKit(window_handle), RawDisplayHandle::AppKit(display_handle))
        };

        #[cfg(target_os = "windows")]
        let (raw_window_handle, raw_display_handle) = {
            use raw_window_handle::{Win32WindowHandle, WindowsDisplayHandle};

            let window_handle = Win32WindowHandle::new(std::num::NonZeroIsize::new(handle as isize)
                .ok_or_else(|| value_error("Invalid window handle"))?);
            let display_handle = WindowsDisplayHandle::new();

            (RawWindowHandle::Win32(window_handle), RawDisplayHandle::Windows(display_handle))
        };

        #[cfg(all(not(target_os = "macos"), not(target_os = "windows")))]
        let (raw_window_handle, raw_display_handle) = {
            use raw_window_handle::{XlibWindowHandle, XlibDisplayHandle};

            // On X11, we need both the window ID and the display pointer
            // For now, assume the handle is the window ID and we'll use the default display
            let window_handle = XlibWindowHandle::new(handle as std::os::raw::c_ulong);

            // We need a display pointer - this is a simplification
            // In a real implementation, we'd need to get this from Tk
            let display_handle = XlibDisplayHandle::new(
                std::ptr::NonNull::new(std::ptr::null_mut()),
                0
            );

            (RawWindowHandle::Xlib(window_handle), RawDisplayHandle::Xlib(display_handle))
        };

        // Create a wrapper that implements the required traits
        struct RawHandles {
            window: RawWindowHandle,
            display: RawDisplayHandle,
        }

        // SAFETY: We're only using this on the main thread where Python is running
        unsafe impl Send for RawHandles {}
        unsafe impl Sync for RawHandles {}

        impl HasWindowHandle for RawHandles {
            fn window_handle(&self) -> Result<raw_window_handle::WindowHandle<'_>, raw_window_handle::HandleError> {
                unsafe { Ok(raw_window_handle::WindowHandle::borrow_raw(self.window)) }
            }
        }

        impl HasDisplayHandle for RawHandles {
            fn display_handle(&self) -> Result<raw_window_handle::DisplayHandle<'_>, raw_window_handle::HandleError> {
                unsafe { Ok(raw_window_handle::DisplayHandle::borrow_raw(self.display)) }
            }
        }

        let handles = RawHandles {
            window: raw_window_handle,
            display: raw_display_handle,
        };

        // Create surface from the raw handle
        let surface = INSTANCE.create_surface(handles)
            .map_err(|e| runtime_error(format!("Failed to create surface: {e}")))?;

        // Request adapter with the surface
        let adapter = pollster::block_on(INSTANCE.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|_| runtime_error("Failed to find GPU adapter"))?;

        // Get surface capabilities and pick format
        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps.formats.iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

        let (width, height) = (width.max(1), height.max(1));
        self.initialize_device(&adapter, surface_format, width, height)?;

        // Configure surface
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

        surface.configure(self.initialized_renderer()?.device(), &config);
        self.check_gpu()?;

        self.surface = Some(surface);
        self.config = Some(config);

        Ok(())
    }

    /// Initialize without a window. Draw with `render_to_array()`.
    fn initialize_offscreen(&mut self, width: u32, height: u32) -> PyResult<()> {
        let adapter = pollster::block_on(INSTANCE.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .map_err(|e| runtime_error(format!("Failed to find GPU adapter: {e}")))?;
        self.initialize_device(&adapter, OFFSCREEN_FORMAT, width.max(1), height.max(1))
    }

    /// Set the color the canvas is cleared to, as display (sRGB) values in 0..1.
    fn set_background_color(&mut self, r: f64, g: f64, b: f64) {
        self.background = wgpu::Color { r, g, b, a: 1.0 };
    }

    /// Set what becomes of see-through surfaces that are behind each other: a `Transparency`,
    /// at first `Transparency.InOrder()`.
    fn set_transparency(&mut self, transparency: PyTransparency) {
        self.scene.set_transparency(transparency.into());
    }

    /// Set the whole camera state at once.
    ///
    /// Pass `ortho_height` (world units across the viewport's height) for an
    /// orthographic view, or `fov_y` (degrees) for perspective. `mirrored`
    /// flips the view left-right, for data axes that are left-handed on screen.
    /// `aspect_ratio` is the width of the view over its height, by default that
    /// of the window; pass it if visuals are added in viewports.
    #[pyo3(signature = (position, target, up, near, far, *, ortho_height=None, fov_y=None, mirrored=false, aspect_ratio=None))]
    #[allow(clippy::too_many_arguments)]
    fn set_camera(
        &mut self,
        position: [f32; 3],
        target: [f32; 3],
        up: [f32; 3],
        near: f32,
        far: f32,
        ortho_height: Option<f32>,
        fov_y: Option<f32>,
        mirrored: bool,
        aspect_ratio: Option<f32>,
    ) -> PyResult<()> {
        let aspect_ratio = aspect_ratio.unwrap_or(self.width as f32 / self.height as f32);
        self.camera
            .set_view(position, target, up, near, far, ortho_height, fov_y, mirrored, aspect_ratio)
            .map_err(value_error)
    }

    /// Add a visual to the scene, after those that are there.
    ///
    /// `viewport` is (x, y, width, height) in pixels from the top left, to draw the visual
    /// in that part of the canvas. Viewports that share a visual must have the same size.
    /// See also `aspect_ratio` in `set_camera`.
    #[pyo3(signature = (visual, viewport=None))]
    fn add(&mut self, visual: PyRef<'_, PyVisual>, viewport: Option<(u32, u32, u32, u32)>) {
        let visual = visual.0.clone();
        match viewport {
            None => self.scene.add(visual),
            Some((x, y, width, height)) => self.scene.add_in_viewport(visual, Viewport { x, y, width, height }),
        }
    }

    /// Remove a visual, from all of its viewports, and return whether it was there. It keeps
    /// the tiles it has, and can be added again.
    fn remove(&mut self, visual: PyRef<'_, PyVisual>) -> bool {
        self.scene.remove(&visual.0)
    }

    /// Remove all visuals. They keep the tiles they have, and can be added again.
    fn clear_visuals(&mut self) {
        self.scene.clear();
    }

    /// How many visuals there are, counting each viewport of one.
    fn visual_count(&self) -> usize {
        self.scene.len()
    }

    /// Where the camera is. It starts at (0, 0, 5).
    fn set_camera_position(&mut self, x: f32, y: f32, z: f32) {
        self.camera.position = [x, y, z].into();
    }

    /// The point that the camera looks at, and turns around. It starts at the origin.
    fn set_camera_target(&mut self, x: f32, y: f32, z: f32) {
        self.camera.target = [x, y, z].into();
    }

    /// The direction that's up in the picture. It starts as +Y.
    fn set_camera_up(&mut self, x: f32, y: f32, z: f32) {
        self.camera.up = [x, y, z].into();
    }

    /// Turn around the target: `delta_x` about the world's Y axis, and `delta_y` up or down, in radians.
    fn orbit_camera(&mut self, delta_x: f32, delta_y: f32) {
        self.camera.orbit(delta_x, delta_y);
    }

    /// Move the camera and its target sideways, in world units.
    fn pan_camera(&mut self, delta_x: f32, delta_y: f32) {
        self.camera.pan(delta_x, delta_y);
    }

    /// Zoom in if `delta` is negative, or out: the distance to the target, or the ortho height,
    /// becomes 1.001 to the power of `delta` times what it was.
    fn zoom_camera(&mut self, delta: f32) {
        self.camera.zoom(delta);
    }

    /// Only what's between these distances from the camera is drawn. They start as 0.1 and 100.
    fn set_camera_clip_planes(&mut self, near: f32, far: f32) {
        (self.camera.near, self.camera.far) = (near, far);
    }

    /// Perspective, which it starts with, or orthographic, which has a size of its own: the ortho height.
    fn set_camera_projection_mode(&mut self, mode: PyProjectionMode) {
        self.camera.set_projection_mode(mode.into());
    }

    /// Perspective or orthographic.
    fn get_camera_projection_mode(&self) -> PyProjectionMode {
        self.camera.projection_mode().into()
    }

    /// How much of the world an orthographic view shows from top to bottom.
    fn set_camera_ortho_height(&mut self, height: f32) {
        self.camera.set_ortho_height(height);
    }

    /// How much of the world an orthographic view shows from top to bottom.
    fn get_camera_ortho_height(&self) -> f32 {
        self.camera.ortho_height()
    }

    /// From the camera to its target.
    fn get_camera_distance(&self) -> f32 {
        self.camera.position.distance(self.camera.target)
    }
    /// Face an oblique slice plane head-on: position the camera `distance`
    /// away from `(cx, cy, cz)` along the slice normal `(nx, ny, nz)`.
    #[allow(clippy::too_many_arguments)]
    fn align_camera_to_slice(&mut self, cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32, distance: f32) {
        self.camera.look_along([cx, cy, cz].into(), [nx, ny, nz].into(), distance);
    }

    /// Do the per-frame CPU work without drawing: upload tiles that were
    /// pushed, and work out which ones are needed next. `render_frame()` and
    /// `render_to_array()` do this themselves. Call it first when tiles are at
    /// hand, to push what `wanted_keys()` returns and have it in this frame.
    fn prepare(&mut self) -> PyResult<()> {
        let renderer = self.renderer.as_ref().ok_or_else(|| runtime_error("Viewer not initialized"))?;
        renderer.update_camera(&self.camera);
        let camera_info = bovista_core::visual::CameraInfo::new(&self.camera, self.width, self.height);
        self.scene.prepare(renderer.device(), renderer.queue(), &camera_info);
        self.check_gpu()
    }

    /// Render a single frame (for use with external event loops like Qt/Tk)
    /// Must call initialize_with_window() first
    fn render_frame(&mut self, py: Python<'_>) -> PyResult<()> {
        let device = self.initialized_renderer()?.device();
        let (Some(surface), Some(config)) = (&self.surface, &self.config) else {
            return Err(runtime_error("No surface available. Call initialize_with_window() first."));
        };
        // This may wait for the screen. Not between preparing and drawing, or other threads
        // could change visuals there.
        let output = py.allow_threads(|| match surface.get_current_texture() {
            // The window changed under us; reconfigure and try once more.
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                surface.configure(device, config);
                surface.get_current_texture()
            }
            other => other,
        })
        .map_err(|e| runtime_error(format!("Failed to get surface texture: {e}")))?;
        self.prepare()?;
        let view = output.texture.create_view(&wgpu::TextureViewDescriptor::default());
        self.draw_to(&view)?;
        output.present();
        Ok(())
    }

    /// Render a frame offscreen and return it as a (height, width, 4) uint8
    /// RGBA array. Works with or without a window.
    fn render_to_array<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyArray3<u8>>> {
        self.prepare()?;
        let renderer = self.initialized_renderer()?;
        let (device, queue) = (renderer.device(), renderer.queue());
        // Pipelines are built for the surface's format, so draw in that format.
        let format = renderer.surface_format();
        let swap_red_blue = match format.remove_srgb_suffix() {
            wgpu::TextureFormat::Bgra8Unorm => true,
            wgpu::TextureFormat::Rgba8Unorm => false,
            other => return Err(runtime_error(format!("Can't read back {other:?} surfaces"))),
        };
        let size = wgpu::Extent3d { width: self.width, height: self.height, depth_or_array_layers: 1 };
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("Offscreen Target"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        self.draw_to(&texture.create_view(&wgpu::TextureViewDescriptor::default()))?;

        let row_bytes = self.width as usize * 4;
        let stride = row_bytes.next_multiple_of(wgpu::COPY_BYTES_PER_ROW_ALIGNMENT as usize);
        let staging = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("Readback Buffer"),
            size: (stride * self.height as usize) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &staging,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(stride as u32),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit([encoder.finish()]);
        let pixels = py.allow_threads(|| read_rows(device, &staging, row_bytes, stride, swap_red_blue))?;
        PyArray1::from_vec_bound(py, pixels)
            .reshape([self.height as usize, self.width as usize, 4])
    }

    /// Resize the rendering surface (or the offscreen target).
    fn resize(&mut self, width: u32, height: u32) -> PyResult<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let renderer = self.renderer.as_ref().ok_or_else(|| runtime_error("Viewer not initialized"))?;
        check_canvas_size(renderer.device(), width, height)?;
        if let (Some(surface), Some(config)) = (&self.surface, &mut self.config) {
            config.width = width;
            config.height = height;
            surface.configure(renderer.device(), config);
        }
        let depth_texture = renderer.create_depth_texture(width, height);
        self.check_gpu()?;
        self.depth_texture = Some(depth_texture);
        self.camera.update_aspect_ratio(width as f32 / height as f32);
        self.width = width;
        self.height = height;
        Ok(())
    }
}

/// One resolution of the data. All sizes are in (z, y, x) order.
///
/// - `volume_size`: how many voxels it has
/// - `chunk_size`: how many voxels its tiles have. Those at the end may be smaller
/// - `voxel_size`: how large a voxel is in the world
/// - `translation`: where the first voxel starts in the world. All levels start where the
///   first one does, so it's only used there
#[pyclass(name = "LevelMetadata")]
#[derive(Clone)]
pub struct PyLevelMetadata {
    #[pyo3(get, set)]
    pub volume_size: (u32, u32, u32),
    #[pyo3(get, set)]
    pub chunk_size: (u32, u32, u32),
    #[pyo3(get, set)]
    pub voxel_size: (f32, f32, f32),
    #[pyo3(get, set)]
    pub translation: (f32, f32, f32),
}

#[pymethods]
impl PyLevelMetadata {
    #[new]
    #[pyo3(signature = (volume_size, chunk_size, voxel_size, translation=None))]
    fn new(
        volume_size: (u32, u32, u32),
        chunk_size: (u32, u32, u32),
        voxel_size: (f32, f32, f32),
        translation: Option<(f32, f32, f32)>,
    ) -> Self {
        Self {
            volume_size,
            chunk_size,
            voxel_size,
            translation: translation.unwrap_or((0.0, 0.0, 0.0)),
        }
    }
}

impl PyLevelMetadata {
    fn to_lod_level_config(&self) -> LodLevelConfig {
        LodLevelConfig {
            volume_size: self.volume_size,
            tile_size: self.chunk_size,
            voxel_size: self.voxel_size,
            translation: self.translation,
        }
    }
}

// ── Arrays ───────────────────────────────────────────────────────────────────

/// All values, the last axis varying the fastest.
fn values<'a, T: numpy::Element + Copy, D: Dimension>(array: &'a PyReadonlyArray<'_, T, D>) -> Cow<'a, [T]> {
    match array.as_slice() {
        Ok(slice) if array.is_c_contiguous() => Cow::Borrowed(slice),
        _ => Cow::Owned(array.as_array().iter().copied().collect()),
    }
}

/// The rows of an (n, N) array.
fn rows<const N: usize, T: numpy::Element + Copy>(name: &str, array: &PyReadonlyArray2<T>) -> PyResult<Vec<[T; N]>> {
    if array.shape()[1] != N {
        return Err(value_error(format!("{name} must have shape (n, {N}), not {:?}", array.shape())));
    }
    Ok(values(array).as_chunks().0.to_vec())
}

/// The first three axes of an array, which are those of a tile.
fn tile_shape(shape: &[usize]) -> [u32; 3] {
    [shape[0] as u32, shape[1] as u32, shape[2] as u32]
}

/// Width, height and bytes of a (h, w, 4) array.
fn texture<'a>(rgba: &'a PyReadonlyArray3<u8>) -> PyResult<(u32, u32, Cow<'a, [u8]>)> {
    match *rgba.shape() {
        [height, width, 4] => Ok((width as u32, height as u32, values(rgba))),
        _ => Err(value_error("texture must have shape (h, w, 4)")),
    }
}

// ── What several visuals have in common ──────────────────────────────────────
//
// Each class has the methods of a trait of the core. A visual is an object of all of them,
// from `Visual` to its own, and each refers to it as what it needs.

/// Anything that `Viewer.add` takes.
#[pyclass(name = "Visual", subclass)]
pub struct PyVisual(Shared<dyn Visual>);

/// A visual that can be moved, blended and cut.
#[pyclass(name = "StyledVisual", extends = PyVisual, subclass)]
pub struct PyStyledVisual(Shared<dyn Styled>);

#[pymethods]
impl PyStyledVisual {
    /// How it's combined with what's behind it. `Additive` doesn't depend on the order, so
    /// it's for several channels.
    fn set_blend_mode(&self, mode: PyBlendMode) -> PyResult<()> {
        with(&self.0, |v| v.set_blend_mode(mode.into()))
    }

    /// Set per-visual opacity in [0, 1].
    fn set_opacity(&self, opacity: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_opacity(opacity))
    }

    /// Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in the
    /// space of its data, or of `LevelMetadata`, to world space.
    fn set_transform(&self, matrix: [[f32; 4]; 4]) -> PyResult<()> {
        with(&self.0, |v| v.set_transform(Transform::from_rows(&matrix)))
    }

    /// Only show what's inside a `ClipRegion`, or everything again with None. `space` is
    /// 'world', where the region stays if the visual has another transform, or 'data', where
    /// it's before the transform and moves along. Tiles outside of it aren't loaded. Markers
    /// and sprites are shown if their position is inside. Regions in 'world' do nothing to
    /// what's in screen space.
    #[pyo3(signature = (region, space="world"))]
    fn set_clip_region(&self, region: Option<PyClipRegion>, space: &str) -> PyResult<()> {
        let space: ClipSpace = space.parse().map_err(value_error)?;
        with(&self.0, |v| match region {
            Some(region) => v.set_clip_region(region.0, space),
            None => v.clear_clip_region(),
        })
    }
}

/// A convex shape for `set_clip_region`, which can be open to infinity. `a & b` is what's in
/// both. Any number of visuals can have the same one. All coordinates are (x, y, z).
#[pyclass(name = "ClipRegion", frozen)]
#[derive(Clone)]
pub struct PyClipRegion(ClipRegion);

#[pymethods]
impl PyClipRegion {
    /// What's in front of all planes, up to 32: a position and a normal for each, shaped
    /// (n, 2, 3). The side that the normal points to is inside.
    #[staticmethod]
    fn planes(planes: Vec<[[f32; 3]; 2]>) -> PyResult<Self> {
        ClipRegion::planes(&planes).map(Self).map_err(value_error)
    }

    /// A box along the axes, between two opposite corners.
    #[staticmethod]
    #[pyo3(name = "box")]
    fn cuboid(min: [f32; 3], max: [f32; 3]) -> PyResult<Self> {
        ClipRegion::cuboid(min, max).map(Self).map_err(value_error)
    }

    /// What's within half of `thickness` from a plane.
    #[staticmethod]
    fn slab(position: [f32; 3], normal: [f32; 3], thickness: f32) -> PyResult<Self> {
        ClipRegion::slab(position, normal, thickness).map(Self).map_err(value_error)
    }

    #[staticmethod]
    fn sphere(center: [f32; 3], radius: f32) -> PyResult<Self> {
        ClipRegion::sphere(center, radius).map(Self).map_err(value_error)
    }

    /// The inside of a closed convex mesh: `vertices` is a float32 array of shape (n, 3), and
    /// `faces` a uint32 one with three indices of vertices for each triangle, in any order.
    /// It's a ValueError if the mesh has holes or dents.
    #[staticmethod]
    fn mesh(vertices: PyReadonlyArray2<f32>, faces: PyReadonlyArray2<u32>) -> PyResult<Self> {
        ClipRegion::mesh(rows("vertices", &vertices)?, rows("faces", &faces)?).map(Self).map_err(value_error)
    }

    /// What's in both. It's a ValueError if that has more than 32 planes and neither is closed.
    fn __and__(&self, other: &Self) -> PyResult<Self> {
        self.0.intersect(&other.0).map(Self).map_err(value_error)
    }

    /// Where a transform takes the region, as for `set_transform`: from the space of a
    /// visual's data to world space, given that of the visual.
    fn transformed(&self, matrix: [[f32; 4]; 4]) -> PyResult<Self> {
        self.0.transformed(&Transform::from_rows(&matrix)).map(Self).map_err(value_error)
    }

    /// Whether a point is inside, in the coordinates of the region.
    fn contains(&self, point: [f32; 3]) -> bool {
        self.0.contains(point)
    }
}

fn styled<T: Styled + 'static>(visual: &Shared<T>) -> PyClassInitializer<PyStyledVisual> {
    PyClassInitializer::from(PyVisual(visual.clone())).add_subclass(PyStyledVisual(visual.clone()))
}

/// A visual that loads tiles as they're needed: it says which with `wanted_keys()`, and takes
/// them with `set_chunk_data()`. It keeps up to `max_tiles` in `atlas_count` textures of this
/// `atlas_format`:
///
/// - "r16float", the default, takes all but colors.
/// - "r32float" holds uint16 and float32 data exactly, at twice the memory.
/// - "r16unorm" holds uint16 data exactly at no extra memory. Where the device doesn't
///   support it, it means r32float.
/// - "r8unorm" holds uint8 data exactly at half the memory.
/// - "rgba8unorm" and "rgba16float" hold colors: the contrast limits and the colormap then
///   apply to each channel.
/// - "r8uint", "r16uint" and "r32uint" are for labels, which can't have any other. They
///   start with r16uint, which holds IDs up to 65535.
#[pyclass(name = "TiledVisual", extends = PyStyledVisual, subclass)]
pub struct PyTiledVisual {
    visual: Shared<dyn Tiled>,
    loader: TileLoader,
}

#[pymethods]
impl PyTiledVisual {
    /// Snapshot of the tile keys bovista currently wants in the atlas.
    /// Returned as `[(lod, t, z, y, x, priority), ...]` sorted by
    /// priority (lower = more urgent), and then from coarse to fine.
    fn wanted_keys(&self) -> Vec<(usize, u32, u32, u32, u32, i32)> {
        let wanted = self.loader.wanted().into_iter();
        wanted.map(|(TileKey { lod_level, t, z, y, x }, priority)| (lod_level, t, z, y, x, priority)).collect()
    }

    /// Number of tiles that were pushed but not uploaded yet. If this is
    /// nonzero after a frame, draw another one to show more of them.
    fn pending_count(&self) -> usize {
        self.loader.pending_count()
    }

    /// Returns (loaded_tiles, visible_tiles).
    fn get_stats(&self) -> PyResult<(usize, usize)> {
        Ok(borrow(&self.visual).map_err(runtime_error)?.get_stats())
    }

    /// The values that the ends of the colormap stand for. Labels ignore this.
    fn set_contrast(&self, min: f32, max: f32) -> PyResult<()> {
        with(&self.visual, |v| v.set_contrast_limits(min, max))
    }

    /// Set a colormap LUT. `rgba` is a (256, 4) uint8 array; pass None
    /// or an empty array to reset to grayscale, or to many colors for labels. It's a
    /// ValueError if there's any other number of colors.
    #[pyo3(signature = (rgba=None))]
    fn set_colormap(&self, rgba: Option<PyReadonlyArrayDyn<u8>>) -> PyResult<()> {
        with(&self.visual, |v| v.set_colormap(&rgba.as_ref().map(values).unwrap_or_default()))?.map_err(value_error)
    }

    /// Treat colormap colors as display (sRGB) values and output them
    /// unchanged. By default they are linear light and get encoded.
    fn set_display_colors(&self, enabled: bool) -> PyResult<()> {
        with(&self.visual, |v| v.set_display_colors(enabled))
    }

    /// Blend neighboring voxels linearly instead of showing the nearest
    /// one (the default). Labels ignore this.
    fn set_interpolation(&self, linear: bool) -> PyResult<()> {
        with(&self.visual, |v| v.set_interpolation(linear))
    }

    /// LOD bias: positive = prefer finer LOD, negative = prefer coarser.
    fn set_lod_bias(&self, bias: f32) -> PyResult<()> {
        with(&self.visual, |v| v.set_lod_bias(bias))
    }

    /// How much to upload per frame (32 MB by default), or None for all that's there, such
    /// as when the data is in memory and should appear at once. At least one tile always
    /// goes, and small ones count as 512 KB.
    #[pyo3(signature = (bytes))]
    fn set_max_bytes_per_frame(&self, bytes: Option<usize>) -> PyResult<()> {
        with(&self.visual, |v| v.set_max_bytes_per_frame(bytes))
    }

    /// Show timepoint `t`, the `t` of `wanted_keys()` and
    /// `set_chunk_data()`. Tiles of other timepoints stay cached.
    fn set_desired_timepoint(&self, t: u32) -> PyResult<()> {
        with(&self.visual, |v| v.set_desired_timepoint(t))
    }

    /// Also ask for the tiles of the next `lookahead` timepoints, of `t_count` in all, once
    /// those of the one that's shown are there. None by default. `wanted_keys()` has them
    /// last, with how many timepoints ahead they are as the priority.
    fn set_prefetch(&self, lookahead: u32, t_count: u32) -> PyResult<()> {
        with(&self.visual, |v| v.set_prefetch(lookahead, t_count))
    }

    /// Provide the data of a tile: an array shaped (z, y, x), or for colors, (z, y, x, 3 or
    /// 4), with straight alpha. What it means depends on its dtype:
    ///
    /// - uint8: in an r16float atlas, the full range maps to [0, 1]. An r8unorm one and those
    ///   of labels store it as is.
    /// - uint16: the same in an r16float atlas. Others store it as is, so that contrast
    ///   limits are in the data's units.
    /// - uint32: for labels.
    /// - float32: stored as is (rounded to half floats in an r16float atlas), so contrast
    ///   limits are in the data's units. Labels don't take it.
    /// - uint8 colors: for an rgba8unorm atlas. The full range maps to [0, 1].
    /// - float32 colors: for an rgba16float atlas, with alpha in 0 to 1. They're rounded to
    ///   half floats, and contrast limits are in the data's units.
    ///
    /// Types that these hold exactly are converted: other integers for labels, and int8, int16
    /// and float16 to float32 for the rest. Any byte order will do.
    ///
    /// Other arrays are a TypeError. It's a ValueError if the atlas doesn't take the data, or
    /// if a label doesn't fit in it; r32uint ones hold all.
    fn set_chunk_data(
        &self, lod_level: usize, t: u32, z: u32, y: u32, x: u32, data: &Bound<'_, PyUntypedArray>,
    ) -> PyResult<()> {
        let key = TileKey { lod_level, t, z, y, x };
        let shape = data.shape();
        let channels = match shape.len() {
            3 => None,
            4 => Some(shape[3]),
            _ => return Err(not_a_tile(data)),
        };
        let converted = self.convert(data, channels.is_some())?;
        let data = converted.as_ref().unwrap_or(data);
        let push = |voxels: Voxels| {
            data.py().allow_threads(|| self.loader.push(key, tile_shape(shape), voxels)).map_err(value_error)
        };
        if let Ok(data) = data.extract::<PyReadonlyArrayDyn<u8>>() {
            let data = values(&data);
            push(match channels {
                None => Voxels::U8(data),
                Some(channels) => Voxels::ColorsU8(data, channels),
            })
        } else if let Ok(data) = data.extract::<PyReadonlyArrayDyn<f32>>() {
            let data = values(&data);
            push(match channels {
                None => Voxels::F32(&data),
                Some(channels) => Voxels::ColorsF32(&data, channels),
            })
        } else if channels.is_some() {
            Err(not_a_tile(data))
        } else if let Ok(data) = data.extract::<PyReadonlyArrayDyn<u16>>() {
            push(Voxels::U16(&values(&data)))
        } else if let Ok(data) = data.extract::<PyReadonlyArrayDyn<u32>>() {
            push(Voxels::U32(&values(&data)))
        } else if let Ok(data) = data.extract::<PyReadonlyArrayDyn<i64>>() {
            push(Voxels::U32(&label_ids(&data)?))
        } else if let Ok(data) = data.extract::<PyReadonlyArrayDyn<u64>>() {
            push(Voxels::U32(&label_ids(&data)?))
        } else {
            Err(not_a_tile(data))
        }
    }
}

impl PyTiledVisual {
    /// The tile as a type that `set_chunk_data` knows, if it's of one that needs converting and
    /// that one holds exactly.
    fn convert<'py>(
        &self, data: &Bound<'py, PyUntypedArray>, is_color: bool,
    ) -> PyResult<Option<Bound<'py, PyUntypedArray>>> {
        let dtype = data.dtype();
        let for_ids = self.loader.takes_labels() && !is_color;
        let for_values = !self.loader.takes_labels() && !is_color;
        let (kind, size) = (dtype.kind(), dtype.itemsize());
        let target = match (kind, size) {
            (b'u', 1) => return Ok(None),
            (b'u', 2) => "uint16",
            (b'u', 4) => "uint32",
            (b'u', 8) if for_ids => "uint64",
            (b'i', _) if for_ids => "int64",
            (b'i', 1 | 2) if for_values => "float32",
            (b'f', 2 | 4) => "float32",
            _ => return Err(not_a_tile(data)),
        };
        let is_done = matches!((kind, size), (b'u', _) | (b'i', 8) | (b'f', 4));
        if is_done && dtype.is_native_byteorder() != Some(false) {
            return Ok(None);
        }
        Ok(Some(data.call_method1("astype", (target,))?.downcast_into()?))
    }
}

fn label_ids<T>(data: &PyReadonlyArrayDyn<T>) -> PyResult<Vec<u32>>
where
    T: numpy::Element + Copy + TryInto<u32> + std::fmt::Display + Sync,
{
    let ids = values(data);
    data.py().allow_threads(|| packing::label_ids(&ids)).map_err(value_error)
}

fn not_a_tile(data: &Bound<'_, PyUntypedArray>) -> PyErr {
    PyTypeError::new_err(format!(
        "a tile has to be uint8, uint16, uint32 or float32, shaped (z, y, x), or for colors, uint8 or float32, \
         shaped (z, y, x, 3 or 4), not {}, shaped {:?}. Convert it first, such as with .astype(np.float32)",
        data.dtype(), data.shape(),
    ))
}

/// Make a visual with the arguments that all with tiles have.
fn tiled<T: Tiled + 'static>(
    create: fn(&Renderer, Vec<LodLevelConfig>, AtlasOptions) -> Result<T, String>,
    viewer: &PyViewer,
    levels: Vec<PyLevelMetadata>,
    max_tiles: usize,
    count: usize,
    format: &str,
) -> PyResult<(Shared<T>, PyClassInitializer<PyTiledVisual>)> {
    let format = packing::atlas_format(format).map_err(value_error)?;
    let levels = levels.iter().map(PyLevelMetadata::to_lod_level_config).collect();
    let visual = create(viewer.initialized_renderer()?, levels, AtlasOptions { max_tiles, count, format });
    let visual = visual.map_err(value_error)?;
    viewer.check_gpu()?; // such as an atlas that there's no memory for
    let loader = visual.loader();
    let visual = share(visual);
    let class = styled(&visual).add_subclass(PyTiledVisual { visual: visual.clone(), loader });
    Ok((visual, class))
}

// ── Slices and volumes ───────────────────────────────────────────────────────

/// A visual that shows a slice of a volume.
#[pyclass(name = "SliceVisual", extends = PyTiledVisual, subclass)]
pub struct PySliceVisual(Shared<dyn Sliced>);

#[pymethods]
impl PySliceVisual {
    /// Set the slice plane position along the Z axis.
    fn set_slice_z(&self, z: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_slice_z(z))
    }

    /// Set the slice plane position along the Y axis.
    fn set_slice_y(&self, y: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_slice_y(y))
    }

    /// Set the slice plane position along the X axis.
    fn set_slice_x(&self, x: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_slice_x(x))
    }

    /// Set an arbitrary slice plane from a point and normal.
    fn set_slice_plane(&self, px: f32, py: f32, pz: f32, nx: f32, ny: f32, nz: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_slice_plane(SlicePlane::new([px, py, pz], [nx, ny, nz])))
    }

    /// Set an oblique slice plane from two angles + an offset about `center`,
    /// returning the resulting unit normal `(nx, ny, nz)` — pass it to
    /// `Viewer.align_camera_to_slice` to face the slice head-on.
    fn set_slice_from_angles(
        &self, cx: f32, cy: f32, cz: f32, angle_x: f32, angle_y: f32, offset: f32,
    ) -> PyResult<(f32, f32, f32)> {
        let plane = SlicePlane::from_angles([cx, cy, cz], angle_x, angle_y, offset);
        with(&self.0, |v| v.set_slice_plane(plane))?;
        Ok(plane.normal.into())
    }

    /// Enable or disable debug LOD tinting.
    fn set_debug_mode(&self, enabled: bool) -> PyResult<()> {
        with(&self.0, |v| v.set_debug_mode(enabled))
    }
}

/// A slice of a volume.
#[pyclass(name = "Image", extends = PySliceVisual)]
pub struct PyImage;

#[pymethods]
impl PyImage {
    #[new]
    #[pyo3(signature = (viewer, levels, max_tiles, atlas_count = 1, atlas_format = "r16float"))]
    fn new(
        viewer: &PyViewer, levels: Vec<PyLevelMetadata>, max_tiles: usize, atlas_count: usize, atlas_format: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = tiled(Image::new, viewer, levels, max_tiles, atlas_count, atlas_format)?;
        Ok(class.add_subclass(PySliceVisual(visual)).add_subclass(Self))
    }
}

/// A slice of a segmentation: voxels are integer IDs, each with a color of its own, and 0 is
/// transparent.
#[pyclass(name = "Labels", extends = PySliceVisual)]
pub struct PyLabels(Shared<Labels>);

#[pymethods]
impl PyLabels {
    #[new]
    #[pyo3(signature = (viewer, levels, max_tiles, atlas_count = 1, atlas_format = "r16uint"))]
    fn new(
        viewer: &PyViewer, levels: Vec<PyLevelMetadata>, max_tiles: usize, atlas_count: usize, atlas_format: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = tiled(Labels::new, viewer, levels, max_tiles, atlas_count, atlas_format)?;
        Ok(class.add_subclass(PySliceVisual(visual.clone())).add_subclass(Self(visual)))
    }

    /// Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
    /// ID `i` gets entry `i`. Alpha 0 makes a label background.
    fn set_label_table(&self, rgba: &[u8]) -> PyResult<()> {
        with(&self.0, |v| v.set_label_table(rgba))
    }

    /// Reshuffle the label→color mapping (napari "shuffle colors"). Any
    /// distinct value recolors the segmentation without touching the data.
    fn set_label_seed(&self, seed: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_label_seed(seed))
    }
}

/// How a `Volume` is drawn, with the settings that has: a `Translucent`, `Mip`, `Minip`,
/// `Average` or `Iso`, each of which is a class of the module too. They can't be changed,
/// and compare by value.
#[pyclass(name = "VolumeRendering", eq)]
#[derive(Clone, Debug, PartialEq)]
pub enum PyVolumeRendering {
    /// Front-to-back alpha compositing. `density_scale` (default 0.01) is the opacity per
    /// world unit, for the colormap's alpha. Rays stop at the opacity `early_exit_alpha`
    /// (default 0.9). `debug` is a `VolumeDebug`, to see how it's drawn.
    #[pyo3(constructor = (
        density_scale=VolumeRendering::DEFAULT_DENSITY_SCALE,
        early_exit_alpha=VolumeRendering::DEFAULT_EARLY_EXIT_ALPHA,
        debug=None,
    ))]
    Translucent { density_scale: f32, early_exit_alpha: f32, debug: Option<PyVolumeDebug> },
    /// Maximum intensity projection. An `attenuation` of more than 0 (the default) makes
    /// what's near the camera stand out. It's opaque, unless the colormap's alpha counts
    /// with `colormap_alpha`; it's then drawn around what's inside the volume.
    #[pyo3(constructor = (attenuation=0.0, colormap_alpha=false))]
    Mip { attenuation: f32, colormap_alpha: bool },
    /// Minimum intensity projection. It's opaque, unless the colormap's alpha counts with
    /// `colormap_alpha`.
    #[pyo3(constructor = (colormap_alpha=false))]
    Minip { colormap_alpha: bool },
    /// Mean intensity along the ray. It's opaque, unless the colormap's alpha counts with
    /// `colormap_alpha`.
    #[pyo3(constructor = (colormap_alpha=false))]
    Average { colormap_alpha: bool },
    /// The first surface that rays hit, at `threshold`: from 0 to 1 within the contrast
    /// limits, by default 0.5. `color` is a `SurfaceColor`, by default solid white.
    #[pyo3(constructor = (threshold=VolumeRendering::DEFAULT_ISO_THRESHOLD, color=PySurfaceColor::Solid { red: 1.0, green: 1.0, blue: 1.0 }))]
    Iso { threshold: f32, color: PySurfaceColor },
}

#[pymethods]
impl PyVolumeRendering {
    fn __repr__(&self) -> String {
        match self {
            Self::Translucent { density_scale, early_exit_alpha, debug } => {
                let debug = debug.map_or("None".to_owned(), |debug| format!("VolumeDebug.{debug:?}"));
                format!("Translucent(density_scale={density_scale}, early_exit_alpha={early_exit_alpha}, debug={debug})")
            }
            Self::Mip { attenuation, colormap_alpha } => {
                format!("Mip(attenuation={attenuation}, colormap_alpha={})", python_bool(*colormap_alpha))
            }
            Self::Minip { colormap_alpha } => format!("Minip(colormap_alpha={})", python_bool(*colormap_alpha)),
            Self::Average { colormap_alpha } => format!("Average(colormap_alpha={})", python_bool(*colormap_alpha)),
            Self::Iso { threshold, color } => format!("Iso(threshold={threshold}, color={})", color.__repr__()),
        }
    }
}

impl From<PyVolumeRendering> for VolumeRendering {
    fn from(rendering: PyVolumeRendering) -> Self {
        match rendering {
            PyVolumeRendering::Translucent { density_scale, early_exit_alpha, debug } => {
                Self::Translucent { density_scale, early_exit_alpha, debug: debug.map(Into::into) }
            }
            PyVolumeRendering::Mip { attenuation, colormap_alpha } => Self::Mip { attenuation, colormap_alpha },
            PyVolumeRendering::Minip { colormap_alpha } => Self::Minip { colormap_alpha },
            PyVolumeRendering::Average { colormap_alpha } => Self::Average { colormap_alpha },
            PyVolumeRendering::Iso { threshold, color } => Self::Iso { threshold, color: color.into() },
        }
    }
}

/// The color of an `Iso` surface: `SurfaceColor.Solid(red, green, blue)`,
/// `SurfaceColor.Colormap()` or `SurfaceColor.ColormapAlpha()`.
#[pyclass(name = "SurfaceColor", eq)]
#[derive(Clone, Debug, PartialEq)]
pub enum PySurfaceColor {
    /// The same everywhere. Red, green and blue are from 0 to 1, and taken like those of a
    /// colormap: as linear light, unless `set_display_colors` is on.
    Solid { red: f32, green: f32, blue: f32 },
    /// That of its value in the colormap, but opaque.
    Colormap {},
    /// The same, as opaque as the colormap says.
    ColormapAlpha {},
}

#[pymethods]
impl PySurfaceColor {
    fn __repr__(&self) -> String {
        match self {
            Self::Solid { red, green, blue } => format!("SurfaceColor.Solid(red={red}, green={green}, blue={blue})"),
            Self::Colormap {} => "SurfaceColor.Colormap()".to_owned(),
            Self::ColormapAlpha {} => "SurfaceColor.ColormapAlpha()".to_owned(),
        }
    }
}

impl From<PySurfaceColor> for SurfaceColor {
    fn from(color: PySurfaceColor) -> Self {
        match color {
            PySurfaceColor::Solid { red, green, blue } => Self::Solid([red, green, blue]),
            PySurfaceColor::Colormap {} => Self::Colormap,
            PySurfaceColor::ColormapAlpha {} => Self::ColormapAlpha,
        }
    }
}

/// What a `Translucent` volume shows instead, to see how it's drawn.
#[pyclass(name = "VolumeDebug", eq, eq_int, frozen, hash)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PyVolumeDebug {
    /// Tiles have a wireframe, and a tint for their level of detail.
    LodTint = 1,
    /// The atlas as it is, without the page table.
    Atlas = 2,
    /// How many steps each ray takes.
    Steps = 3,
}

same_variants!(PyVolumeDebug => VolumeDebug: LodTint, Atlas, Steps);

/// Ray marching through a volume.
#[pyclass(name = "Volume", extends = PyTiledVisual)]
pub struct PyVolume(Shared<Volume>);

#[pymethods]
impl PyVolume {
    #[new]
    #[pyo3(signature = (viewer, levels, max_tiles, atlas_count = 1, atlas_format = "r16float"))]
    fn new(
        viewer: &PyViewer, levels: Vec<PyLevelMetadata>, max_tiles: usize, atlas_count: usize, atlas_format: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = tiled(Volume::new, viewer, levels, max_tiles, atlas_count, atlas_format)?;
        Ok(class.add_subclass(Self(visual)))
    }

    /// What it looks like: `Translucent(...)`, `Mip(...)` (the default), `Minip()`,
    /// `Average()` or `Iso(...)`. Tiles stay loaded.
    fn set_rendering(&self, rendering: PyVolumeRendering) -> PyResult<()> {
        with(&self.0, |v| v.set_rendering(rendering.into()))
    }

    /// Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
    fn set_relative_step_size(&self, step: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_relative_step_size(step))
    }
}

/// The surface of a 3D segmentation, with a color for each label.
#[pyclass(name = "LabelVolume", extends = PyTiledVisual)]
pub struct PyLabelVolume(Shared<LabelVolume>);

#[pymethods]
impl PyLabelVolume {
    #[new]
    #[pyo3(signature = (viewer, levels, max_tiles, atlas_count = 1, atlas_format = "r16uint"))]
    fn new(
        viewer: &PyViewer, levels: Vec<PyLevelMetadata>, max_tiles: usize, atlas_count: usize, atlas_format: &str,
    ) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = tiled(LabelVolume::new, viewer, levels, max_tiles, atlas_count, atlas_format)?;
        Ok(class.add_subclass(Self(visual)))
    }

    /// Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
    fn set_relative_step_size(&self, step: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_relative_step_size(step))
    }

    /// See `Labels.set_label_table`.
    fn set_label_table(&self, rgba: &[u8]) -> PyResult<()> {
        with(&self.0, |v| v.set_label_table(rgba))
    }

    /// See `Labels.set_label_seed`.
    fn set_label_seed(&self, seed: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_label_seed(seed))
    }
}

// ── Geometry ─────────────────────────────────────────────────────────────────

/// A visual of points, lines or triangles. Colors are RGBA in 0-1 with straight alpha, in
/// display (sRGB) values.
#[pyclass(name = "GeometryVisual", extends = PyStyledVisual, subclass)]
pub struct PyGeometryVisual(Shared<dyn Geometry>);

#[pymethods]
impl PyGeometryVisual {
    /// Take positions as pixels from the top left corner of the viewport, y down,
    /// instead of world coordinates. The camera then has no effect.
    fn set_screen_space(&self, enabled: bool) -> PyResult<()> {
        with(&self.0, |v| v.set_screen_space(enabled))
    }
}

/// Make a visual that starts without data.
fn geometry<T: Geometry + 'static>(
    create: fn(&Renderer) -> T, viewer: &PyViewer,
) -> PyResult<(Shared<T>, PyClassInitializer<PyGeometryVisual>)> {
    let visual = share(create(viewer.initialized_renderer()?));
    let class = styled(&visual).add_subclass(PyGeometryVisual(visual.clone()));
    Ok((visual, class))
}

/// Symbols at 3D positions, always facing the camera.
#[pyclass(name = "Markers", extends = PyGeometryVisual)]
pub struct PyMarkers(Shared<Markers>);

#[pymethods]
impl PyMarkers {
    #[new]
    fn new(viewer: &PyViewer) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = geometry(Markers::new, viewer)?;
        Ok(class.add_subclass(Self(visual)))
    }

    /// Marker shapes, in the order `set_data` numbers them.
    #[staticmethod]
    fn symbols() -> Vec<&'static str> {
        Symbol::ALL.iter().map(|(name, _)| *name).collect()
    }

    /// Replace all markers. Later ones are drawn over earlier ones.
    ///
    /// Args:
    ///     centers: (n, 3) float32 positions (x, y, z)
    ///     sizes: (n,) float32 diameters in world units
    ///     face_colors: (n, 4) float32
    ///     edge_colors: (n, 4) float32
    ///     edge_widths: (n,) float32, in world units
    ///     symbols: (n,) uint32 indices into `Markers.symbols()`
    fn set_data(
        &self,
        centers: PyReadonlyArray2<f32>,
        sizes: PyReadonlyArray1<f32>,
        face_colors: PyReadonlyArray2<f32>,
        edge_colors: PyReadonlyArray2<f32>,
        edge_widths: PyReadonlyArray1<f32>,
        symbols: PyReadonlyArray1<u32>,
    ) -> PyResult<()> {
        let markers = Marker::from_columns(
            &rows("centers", &centers)?, &values(&sizes), &rows("face_colors", &face_colors)?,
            &rows("edge_colors", &edge_colors)?, &values(&edge_widths), &values(&symbols),
        );
        let markers = markers.map_err(value_error)?;
        with(&self.0, |v| v.set_data(&markers))
    }

    /// Keep diameters on screen between `min` and `max` pixels.
    fn set_size_limits(&self, min: f32, max: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_size_limits(min, max))
    }

    /// Width of antialiased edges in pixels (default 1); 0 for sharp ones.
    fn set_antialias(&self, pixels: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_antialias(pixels))
    }

    /// Light markers as if they were spheres, and let them intersect as such.
    fn set_spherical(&self, enabled: bool) -> PyResult<()> {
        with(&self.0, |v| v.set_spherical(enabled))
    }
}

/// Line segments with a width in pixels and round caps.
#[pyclass(name = "Segments", extends = PyGeometryVisual)]
pub struct PySegments(Shared<Segments>);

#[pymethods]
impl PySegments {
    #[new]
    fn new(viewer: &PyViewer) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = geometry(Segments::new, viewer)?;
        Ok(class.add_subclass(Self(visual)))
    }

    /// Replace all segments. Colors are interpolated between the ends.
    ///
    /// Args:
    ///     starts, ends: (n, 3) float32 positions (x, y, z)
    ///     start_colors, end_colors: (n, 4) float32
    fn set_data(
        &self,
        starts: PyReadonlyArray2<f32>,
        ends: PyReadonlyArray2<f32>,
        start_colors: PyReadonlyArray2<f32>,
        end_colors: PyReadonlyArray2<f32>,
    ) -> PyResult<()> {
        let segments = Segment::from_columns(
            &rows("starts", &starts)?, &rows("ends", &ends)?,
            &rows("start_colors", &start_colors)?, &rows("end_colors", &end_colors)?,
        );
        let segments = segments.map_err(value_error)?;
        with(&self.0, |v| v.set_data(&segments))
    }

    /// Width of the lines in pixels (default 1).
    fn set_width(&self, pixels: f32) -> PyResult<()> {
        with(&self.0, |v| v.set_width(pixels))
    }
}

/// A triangle mesh, seen from both sides.
#[pyclass(name = "Mesh", extends = PyGeometryVisual)]
pub struct PyMesh(Shared<Mesh>);

#[pymethods]
impl PyMesh {
    #[new]
    fn new(viewer: &PyViewer) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = geometry(Mesh::new, viewer)?;
        Ok(class.add_subclass(Self(visual)))
    }

    /// Replace the mesh.
    ///
    /// Args:
    ///     vertices: (n, 3) float32 positions (x, y, z)
    ///     faces: (m, 3) uint32 vertex indices
    ///     colors: (n, 4) float32, multiplied with the texture
    ///     normals: (n, 3) float32, only used with a light
    ///     uvs: (n, 2) float32 texture coordinates
    #[pyo3(signature = (vertices, faces, colors, normals=None, uvs=None))]
    fn set_data(
        &self,
        vertices: PyReadonlyArray2<f32>,
        faces: PyReadonlyArray2<u32>,
        colors: PyReadonlyArray2<f32>,
        normals: Option<PyReadonlyArray2<f32>>,
        uvs: Option<PyReadonlyArray2<f32>>,
    ) -> PyResult<()> {
        let normals = normals.map(|normals| rows("normals", &normals)).transpose()?;
        let uvs = uvs.map(|uvs| rows("uvs", &uvs)).transpose()?;
        let vertices = MeshVertex::from_columns(
            &rows("vertices", &vertices)?, &rows("colors", &colors)?, normals.as_deref(), uvs.as_deref(),
        );
        let (vertices, faces) = (vertices.map_err(value_error)?, rows("faces", &faces)?);
        with(&self.0, |v| v.set_data(&vertices, &faces))?.map_err(value_error)
    }

    /// Direction (x, y, z) towards a light in world space, or None for flat colors.
    #[pyo3(signature = (direction))]
    fn set_light(&self, direction: Option<[f32; 3]>) -> PyResult<()> {
        with(&self.0, |v| v.set_light(direction))
    }

    /// Set a (height, width, 4) uint8 texture, or None for plain vertex colors.
    #[pyo3(signature = (rgba))]
    fn set_texture(&self, rgba: Option<PyReadonlyArray3<u8>>) -> PyResult<()> {
        let texture = rgba.as_ref().map(texture).transpose()?;
        let texture = texture.as_ref().map(|(width, height, rgba)| (*width, *height, &**rgba));
        with(&self.0, |v| v.set_texture(texture))?.map_err(value_error)
    }
}

/// Pieces of a texture that keep their size on screen, like labels.
#[pyclass(name = "Sprites", extends = PyGeometryVisual)]
pub struct PySprites(Shared<Sprites>);

#[pymethods]
impl PySprites {
    #[new]
    fn new(viewer: &PyViewer) -> PyResult<PyClassInitializer<Self>> {
        let (visual, class) = geometry(Sprites::new, viewer)?;
        Ok(class.add_subclass(Self(visual)))
    }

    /// Replace all sprites.
    ///
    /// Args:
    ///     anchors: (n, 3) float32 positions (x, y, z)
    ///     rects: (n, 4) float32 left, top, width, height in pixels relative to
    ///         the anchor, y down
    ///     uvs: (n, 4) float32 left, top, width, height in texture coordinates
    ///     colors: (n, 4) float32, multiplied with the texture
    ///     rotations: (n,) float32, clockwise around the anchor in radians
    fn set_data(
        &self,
        anchors: PyReadonlyArray2<f32>,
        rects: PyReadonlyArray2<f32>,
        uvs: PyReadonlyArray2<f32>,
        colors: PyReadonlyArray2<f32>,
        rotations: PyReadonlyArray1<f32>,
    ) -> PyResult<()> {
        let sprites = Sprite::from_columns(
            &rows("anchors", &anchors)?, &rows("rects", &rects)?, &rows("uvs", &uvs)?,
            &rows("colors", &colors)?, &values(&rotations),
        );
        let sprites = sprites.map_err(value_error)?;
        with(&self.0, |v| v.set_data(&sprites))
    }

    /// Set a (height, width, 4) uint8 texture with premultiplied alpha, or None for white.
    #[pyo3(signature = (rgba))]
    fn set_texture(&self, rgba: Option<PyReadonlyArray3<u8>>) -> PyResult<()> {
        let texture = rgba.as_ref().map(texture).transpose()?;
        let texture = texture.as_ref().map(|(width, height, rgba)| (*width, *height, &**rgba));
        with(&self.0, |v| v.set_texture(texture))?.map_err(value_error)
    }
}

// ── Simple visuals that can't be changed ─────────────────────────────────────

fn vertices(positions: &PyReadonlyArray3<f32>, colors: &PyReadonlyArray3<f32>) -> PyResult<Vec<ColorVertex>> {
    if positions.shape()[1..] != [1, 3] || colors.shape()[1..] != [1, 3] {
        return Err(value_error("Positions and colors must have shape (n, 1, 3)"));
    }
    ColorVertex::from_columns(values(positions).as_chunks().0, values(colors).as_chunks().0).map_err(value_error)
}

/// Points of one pixel. See also `Markers`.
#[pyclass(name = "Points", extends = PyVisual)]
pub struct PyPoints;

impl PyPoints {
    fn wrap(points: Points) -> (Self, PyVisual) {
        (Self, PyVisual(share(points)))
    }
}

#[pymethods]
impl PyPoints {
    /// Create a point cloud from numpy arrays
    ///
    /// Args:
    ///     viewer: The viewer instance
    ///     positions: float32 array of point positions, shaped (n, 1, 3)
    ///     colors: float32 array of RGB colors (0-1 range), shaped (n, 1, 3)
    #[staticmethod]
    fn from_numpy(
        py: Python<'_>, viewer: &PyViewer, positions: PyReadonlyArray3<f32>, colors: PyReadonlyArray3<f32>,
    ) -> PyResult<Py<Self>> {
        let vertices = vertices(&positions, &colors)?;
        Py::new(py, Self::wrap(Points::new(viewer.initialized_renderer()?, vertices)))
    }

    /// Create a test cube of points
    #[staticmethod]
    fn test_cube(py: Python<'_>, viewer: &PyViewer, size: u32) -> PyResult<Py<Self>> {
        Py::new(py, Self::wrap(Points::test_cube(viewer.initialized_renderer()?, size)))
    }
}

/// Lines of one pixel. See also `Segments`.
#[pyclass(name = "Lines", extends = PyVisual)]
pub struct PyLines;

impl PyLines {
    fn wrap(lines: Lines) -> (Self, PyVisual) {
        (Self, PyVisual(share(lines)))
    }
}

#[pymethods]
impl PyLines {
    /// Create lines from numpy arrays, with a line between each pair of points
    ///
    /// Args:
    ///     viewer: The viewer instance
    ///     positions: float32 array of the points, shaped (2 * n, 1, 3)
    ///     colors: float32 array of RGB colors (0-1 range), shaped (2 * n, 1, 3)
    #[staticmethod]
    fn from_numpy(
        py: Python<'_>, viewer: &PyViewer, positions: PyReadonlyArray3<f32>, colors: PyReadonlyArray3<f32>,
    ) -> PyResult<Py<Self>> {
        let vertices = vertices(&positions, &colors)?;
        Py::new(py, Self::wrap(Lines::new(viewer.initialized_renderer()?, vertices)))
    }

    /// Create an axis helper
    #[staticmethod]
    fn axis_helper(py: Python<'_>, viewer: &PyViewer, length: f32) -> PyResult<Py<Self>> {
        Py::new(py, Self::wrap(Lines::axis_helper(viewer.initialized_renderer()?, length)))
    }

    /// Create a wireframe cube
    #[staticmethod]
    fn test_cube(py: Python<'_>, viewer: &PyViewer) -> PyResult<Py<Self>> {
        Py::new(py, Self::wrap(Lines::test_cube(viewer.initialized_renderer()?)))
    }
}

/// Vertices drawn by a shader of your own.
#[pyclass(name = "Custom", extends = PyVisual)]
pub struct PyCustom;

#[pymethods]
impl PyCustom {
    /// Create a custom visual with a user-provided WGSL shader
    ///
    /// # Arguments
    ///
    /// * `viewer` - The viewer instance
    /// * `shader_source` - WGSL shader source code as a string
    /// * `vertex_data` - Vertex data as bytes (use numpy.tobytes())
    /// * `vertex_layout` - Vertex buffer layout description
    /// * `topology` - Primitive topology ("point_list", "line_list", "triangle_list", etc.)
    ///
    /// # Example
    ///
    /// ```python
    /// import bovista as bv
    /// import numpy as np
    ///
    /// shader = '''
    /// struct Uniforms {
    ///     view_proj: mat4x4<f32>,
    /// }
    /// @group(0) @binding(0) var<uniform> uniforms: Uniforms;
    ///
    /// @vertex
    /// fn vs_main(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
    ///     return uniforms.view_proj * vec4<f32>(pos, 1.0);
    /// }
    ///
    /// @fragment
    /// fn fs_main() -> @location(0) vec4<f32> {
    ///     return vec4<f32>(1.0, 0.0, 0.0, 1.0);  // Red
    /// }
    /// '''
    ///
    /// # Triangle vertices
    /// vertices = np.array([
    ///     [0.0, 1.0, 0.0],
    ///     [-1.0, -1.0, 0.0],
    ///     [1.0, -1.0, 0.0],
    /// ], dtype=np.float32)
    ///
    /// # Create layout: one vec3 at location 0
    /// layout = bv.VertexBufferLayout(12, [  # stride = 3 floats * 4 bytes
    ///     (0, "Float32x3", 0)  # (location, format, offset)
    /// ])
    ///
    /// visual = bv.Custom.new(
    ///     viewer, shader, vertices.tobytes(), layout, "triangle_list"
    /// )
    /// viewer.add(visual)
    /// ```
    #[staticmethod]
    fn new(
        py: Python<'_>,
        viewer: &PyViewer,
        shader_source: &str,
        vertex_data: &[u8],
        vertex_layout: PyVertexBufferLayout,
        topology: &str,
    ) -> PyResult<Py<Self>> {
        let topology = custom::topology(topology).map_err(value_error)?;
        let renderer = viewer.initialized_renderer()?;
        // Without this, wgpu panics if there's anything wrong.
        renderer.device().push_error_scope(wgpu::ErrorFilter::Validation);
        let visual = Custom::new(renderer, shader_source, vertex_data, vertex_layout.0, topology);
        if let Some(error) = pollster::block_on(renderer.device().pop_error_scope()) {
            return Err(value_error(error));
        }
        Py::new(py, (Self, PyVisual(share(visual))))
    }
}

/// Where a vertex has what. `stride` is the number of bytes from one vertex to the next, and
/// `attributes` has a (location, format, offset) for each input of the shader, with the offset
/// in bytes from the start of a vertex. Formats are "Float32", "Float32x2", "Float32x3" and
/// "Float32x4", and the same with "Uint32".
#[pyclass(name = "VertexBufferLayout")]
#[derive(Clone)]
pub struct PyVertexBufferLayout(VertexBufferLayout);

#[pymethods]
impl PyVertexBufferLayout {
    #[new]
    fn new(stride: u64, attributes: Vec<(u32, String, u64)>) -> PyResult<Self> {
        VertexBufferLayout::from_names(stride, &attributes).map(Self).map_err(value_error)
    }
}

/// Python module definition
#[pymodule]
fn bovista(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyViewer>()?;
    m.add_class::<PyVisual>()?;
    m.add_class::<PyStyledVisual>()?;
    m.add_class::<PyTiledVisual>()?;
    m.add_class::<PyClipRegion>()?;
    m.add_class::<PySliceVisual>()?;
    m.add_class::<PyGeometryVisual>()?;
    m.add_class::<PyPoints>()?;
    m.add_class::<PyLines>()?;
    m.add_class::<PyImage>()?;
    m.add_class::<PyLabels>()?;
    m.add_class::<PyVolume>()?;
    m.add_class::<PyVolumeDebug>()?;
    m.add_class::<PyVolumeRendering>()?;
    m.add_class::<PySurfaceColor>()?;
    for name in ["Translucent", "Mip", "Minip", "Average", "Iso"] {
        m.add(name, m.py().get_type_bound::<PyVolumeRendering>().getattr(name)?)?;
    }
    m.add_class::<PyLabelVolume>()?;
    m.add_class::<PyMarkers>()?;
    m.add_class::<PySegments>()?;
    m.add_class::<PyMesh>()?;
    m.add_class::<PySprites>()?;
    m.add_class::<PyLevelMetadata>()?;
    m.add_class::<PyCustom>()?;
    m.add_class::<PyVertexBufferLayout>()?;
    m.add_class::<PyProjectionMode>()?;
    m.add_class::<PyBlendMode>()?;
    m.add_class::<PyTransparency>()?;
    Ok(())
}
