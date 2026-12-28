//! Python bindings for Bovista
//!
//! This module provides Python bindings using PyO3 for the Bovista visualization library.

// PyO3's #[pymethods] expansion runs each return value through `.into()`. For
// methods returning `PyResult<()>` (or any `Result<_, PyErr>`), that produces
// `PyErr -> PyErr` and clippy flags it as useless. The conversion is generated
// by the macro, not us, so silence it module-wide.
#![allow(clippy::useless_conversion)]

use pyo3::prelude::*;
use numpy::{PyArray1, PyArray3, PyArrayMethods, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3, PyReadonlyArray4, PyUntypedArrayMethods};
use std::sync::{Arc, Mutex};

use crate::{
    bindings_common::{self, VisualRef},
    BlendMode, Camera, Custom, Image, Labels, Lines, Markers, Mesh, Points, Segments, Sprites, Renderer, Scene, SlicePlane,
    LabelVolume, SurfaceColor, Volume, VolumeDebug, VolumeRendering,
    VertexBufferLayout, Visual,
    visuals::gpu_structs::{TileData, TileKey},
    visuals::virtual_texture::push_tile,
};
use bovista_codegen::{camera_methods, visual_methods};

/// Python wrapper for ProjectionMode enum
#[pyclass(name = "ProjectionMode", eq, eq_int)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PyProjectionMode {
    /// Perspective projection with field of view
    Perspective = 0,
    /// Orthographic projection with fixed size
    Orthographic = 1,
}

impl From<PyProjectionMode> for crate::ProjectionMode {
    fn from(mode: PyProjectionMode) -> Self {
        match mode {
            PyProjectionMode::Perspective => crate::ProjectionMode::Perspective,
            PyProjectionMode::Orthographic => crate::ProjectionMode::Orthographic,
        }
    }
}

impl From<crate::ProjectionMode> for PyProjectionMode {
    fn from(mode: crate::ProjectionMode) -> Self {
        match mode {
            crate::ProjectionMode::Perspective => PyProjectionMode::Perspective,
            crate::ProjectionMode::Orthographic => PyProjectionMode::Orthographic,
        }
    }
}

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

impl From<PyBlendMode> for BlendMode {
    fn from(mode: PyBlendMode) -> Self {
        match mode {
            PyBlendMode::Normal => BlendMode::Normal,
            PyBlendMode::Additive => BlendMode::Additive,
            PyBlendMode::NormalNoDepth => BlendMode::NormalNoDepth,
            PyBlendMode::Opaque => BlendMode::Opaque,
            PyBlendMode::Minimum => BlendMode::Minimum,
            PyBlendMode::Multiplicative => BlendMode::Multiplicative,
            PyBlendMode::AdditiveNoDepth => BlendMode::AdditiveNoDepth,
            PyBlendMode::OpaqueNoDepth => BlendMode::OpaqueNoDepth,
        }
    }
}

impl From<BlendMode> for PyBlendMode {
    fn from(mode: BlendMode) -> Self {
        match mode {
            BlendMode::Normal => PyBlendMode::Normal,
            BlendMode::Additive => PyBlendMode::Additive,
            BlendMode::NormalNoDepth => PyBlendMode::NormalNoDepth,
            BlendMode::Opaque => PyBlendMode::Opaque,
            BlendMode::Minimum => PyBlendMode::Minimum,
            BlendMode::Multiplicative => PyBlendMode::Multiplicative,
            BlendMode::AdditiveNoDepth => PyBlendMode::AdditiveNoDepth,
            BlendMode::OpaqueNoDepth => PyBlendMode::OpaqueNoDepth,
        }
    }
}

/// Python wrapper for the Viewer (combines window, renderer, camera, scene)
#[pyclass(name = "Viewer")]
pub struct PyViewer {
    renderer: Option<Renderer>,
    instance: Option<wgpu::Instance>,
    surface: Option<wgpu::Surface<'static>>,
    config: Option<wgpu::SurfaceConfiguration>,
    depth_texture: Option<wgpu::TextureView>,
    camera: Camera,
    scene: Scene,
    background: wgpu::Color,
    width: u32,
    height: u32,
}

/// Texture format of the offscreen render target.
const OFFSCREEN_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn runtime_error(message: impl std::fmt::Display) -> PyErr {
    pyo3::exceptions::PyRuntimeError::new_err(message.to_string())
}

impl PyViewer {
    fn initialized_renderer(&self) -> PyResult<&Renderer> {
        self.renderer.as_ref().ok_or_else(|| {
            runtime_error("Viewer not initialized. Call initialize_with_window() or initialize_offscreen() first.")
        })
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
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            label: Some("Bovista Device"),
            required_features: adapter.features() & crate::visuals::OPTIONAL_FEATURES,
            required_limits: wgpu::Limits::default(),
            memory_hints: Default::default(),
            trace: wgpu::Trace::Off,
        }))
        .map_err(|e| runtime_error(format!("Failed to create device: {e}")))?;
        let renderer = pollster::block_on(Renderer::new(device, queue, format));
        self.depth_texture = Some(renderer.create_depth_texture(width, height));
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
        Ok(())
    }
}

#[camera_methods]
#[pymethods]
impl PyViewer {
    #[new]
    #[pyo3(signature = (width=800, height=600))]
    fn new(width: u32, height: u32) -> PyResult<Self> {
        Ok(Self {
            renderer: None,
            instance: None,
            surface: None,
            config: None,
            depth_texture: None,
            camera: Camera::new(width as f32 / height as f32),
            scene: Scene::new(),
            background: wgpu::Color::BLACK,
            width,
            height,
        })
    }

    /// Initialize with a native window handle (for embedding in Qt/Tk/etc)
    ///
    /// Args:
    ///     handle: Native window handle (NSView* on macOS, HWND on Windows, Window on X11)
    ///     width: Window width in pixels
    ///     height: Window height in pixels
    fn initialize_with_window(&mut self, handle: usize, width: u32, height: u32) -> PyResult<()> {
        use raw_window_handle::{
            RawDisplayHandle, RawWindowHandle, HasDisplayHandle, HasWindowHandle,
        };

        // Create instance first
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });

        // Create platform-specific raw window handle
        #[cfg(target_os = "macos")]
        let (raw_window_handle, raw_display_handle) = {
            use raw_window_handle::{AppKitWindowHandle, AppKitDisplayHandle};

            let window_handle = AppKitWindowHandle::new(std::ptr::NonNull::new(handle as *mut _)
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Invalid window handle"))?);
            let display_handle = AppKitDisplayHandle::new();

            (RawWindowHandle::AppKit(window_handle), RawDisplayHandle::AppKit(display_handle))
        };

        #[cfg(target_os = "windows")]
        let (raw_window_handle, raw_display_handle) = {
            use raw_window_handle::{Win32WindowHandle, WindowsDisplayHandle};

            let window_handle = Win32WindowHandle::new(std::num::NonZeroIsize::new(handle as isize)
                .ok_or_else(|| pyo3::exceptions::PyValueError::new_err("Invalid window handle"))?);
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
        let surface = instance.create_surface(handles)
            .map_err(|e| pyo3::exceptions::PyRuntimeError::new_err(format!("Failed to create surface: {}", e)))?;

        // Request adapter with the surface
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: Some(&surface),
            force_fallback_adapter: false,
        }))
        .map_err(|_| pyo3::exceptions::PyRuntimeError::new_err("Failed to find GPU adapter"))?;

        // Get surface capabilities and pick format
        let surface_caps = surface.get_capabilities(&adapter);
        let surface_format = surface_caps.formats.iter()
            .copied()
            .find(|f| !f.is_srgb())
            .unwrap_or(surface_caps.formats[0]);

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

        self.instance = Some(instance);
        self.surface = Some(surface);
        self.config = Some(config);

        Ok(())
    }

    /// Initialize without a window. Draw with `render_to_array()`.
    fn initialize_offscreen(&mut self, width: u32, height: u32) -> PyResult<()> {
        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
            backends: wgpu::Backends::PRIMARY,
            ..Default::default()
        });
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            compatible_surface: None,
            force_fallback_adapter: false,
        }))
        .map_err(|e| runtime_error(format!("Failed to find GPU adapter: {e}")))?;
        self.initialize_device(&adapter, OFFSCREEN_FORMAT, width.max(1), height.max(1))?;
        self.instance = Some(instance);
        Ok(())
    }

    /// Set the color the canvas is cleared to, as display (sRGB) values in 0..1.
    fn set_background_color(&mut self, r: f64, g: f64, b: f64) {
        self.background = wgpu::Color { r, g, b, a: 1.0 };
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
            .map_err(pyo3::exceptions::PyValueError::new_err)
    }

    /// Add any visual to the scene
    ///
    /// # Arguments
    ///
    /// * `visual` - Any visual object (Points, Lines, Image, TiledImage)
    /// * `viewport` - (x, y, width, height) in pixels from the top left, to draw
    ///   the visual in that part of the canvas. Viewports that share a visual
    ///   must have the same size. See also `aspect_ratio` in `set_camera`.
    ///
    /// # Returns
    ///
    /// Index that can be used to remove the visual later
    ///
    /// # Example
    ///
    /// ```python
    /// # All of these work:
    /// viewer.add(points_visual)
    /// viewer.add(lines_visual)
    /// viewer.add(image_visual)
    /// viewer.add(tiled_image_visual)
    /// ```
    #[pyo3(signature = (visual, viewport=None))]
    fn add(
        &mut self,
        visual: &Bound<'_, PyAny>,
        viewport: Option<(u32, u32, u32, u32)>,
    ) -> PyResult<usize> {
        // Try each visual type
        macro_rules! inner_of {
            ($($wrapper:ty),+ $(,)?) => {
                $(if let Ok(v) = visual.extract::<PyRef<$wrapper>>() { Some(v.inner.clone()) } else)+
                { None }
            };
        }
        let inner: Option<VisualRef> = inner_of!(
            PyPoints, PyLines, PyImage, PyLabels, PyVolume, PyLabelVolume, PyMarkers, PySegments,
            PyMesh, PySprites, PyCustom,
        );
        let inner = inner.ok_or_else(|| pyo3::exceptions::PyTypeError::new_err(
            "Expected a visual object (Points, Lines, Image, Labels, Volume, LabelVolume, Markers, Segments, Mesh, Sprites, or Custom)"
        ))?;
        Ok(match viewport {
            None => self.scene.add(inner),
            Some((x, y, width, height)) => {
                self.scene.add_in_viewport(inner, crate::Viewport { x, y, width, height })
            }
        })
    }

    fn clear_visuals(&mut self) {}
    fn set_camera_position(&mut self, x: f32, y: f32, z: f32) {}
    fn set_camera_target(&mut self, x: f32, y: f32, z: f32) {}
    fn set_camera_up(&mut self, x: f32, y: f32, z: f32) {}
    fn orbit_camera(&mut self, delta_x: f32, delta_y: f32) {}
    fn pan_camera(&mut self, delta_x: f32, delta_y: f32) {}
    fn zoom_camera(&mut self, delta: f32) {}
    fn set_camera_clip_planes(&mut self, near: f32, far: f32) {}
    fn set_camera_projection_mode(&mut self, mode: PyProjectionMode) {}
    fn get_camera_projection_mode(&self) -> PyProjectionMode {}
    fn set_camera_ortho_height(&mut self, height: f32) {}
    fn get_camera_ortho_height(&self) -> f32 {}
    fn get_camera_distance(&self) -> f32 {}
    /// Face an oblique slice plane head-on: position the camera `distance`
    /// away from `(cx, cy, cz)` along the slice normal `(nx, ny, nz)`.
    #[allow(clippy::too_many_arguments)]
    fn align_camera_to_slice(&mut self, cx: f32, cy: f32, cz: f32, nx: f32, ny: f32, nz: f32, distance: f32) {}
    fn visual_count(&self) -> usize {}

    /// Do the per-frame CPU work without drawing: upload tiles that were
    /// pushed, and work out which ones are needed next. `render_frame()` and
    /// `render_to_array()` do this themselves. Call it first when tiles are at
    /// hand, to push what `wanted_keys()` returns and have it in this frame.
    fn prepare(&mut self) -> PyResult<()> {
        let renderer = self.renderer.as_ref().ok_or_else(|| runtime_error("Viewer not initialized"))?;
        renderer.update_camera(&self.camera);
        let camera_info = crate::visual::CameraInfo::new(&self.camera, self.width, self.height);
        self.scene.prepare(renderer.device(), renderer.queue(), &camera_info);
        Ok(())
    }

    /// Render a single frame (for use with external event loops like Qt/Tk)
    /// Must call initialize_with_window() first
    fn render_frame(&mut self) -> PyResult<()> {
        self.prepare()?;

        let (Some(surface), Some(config)) = (&self.surface, &self.config) else {
            return Err(runtime_error("No surface available. Call initialize_with_window() first."));
        };
        let output = match surface.get_current_texture() {
            // The window changed under us; reconfigure and try once more.
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                surface.configure(self.initialized_renderer()?.device(), config);
                surface.get_current_texture()
            }
            other => other,
        }
        .map_err(|e| runtime_error(format!("Failed to get surface texture: {e}")))?;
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
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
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

        let mapped = staging.slice(..).get_mapped_range();
        let mut pixels = Vec::with_capacity(row_bytes * self.height as usize);
        for row in mapped.chunks_exact(stride) {
            pixels.extend_from_slice(&row[..row_bytes]);
        }
        if swap_red_blue {
            pixels.chunks_exact_mut(4).for_each(|p| p.swap(0, 2));
        }
        PyArray1::from_vec_bound(py, pixels)
            .reshape([self.height as usize, self.width as usize, 4])
    }

    /// Resize the rendering surface (or the offscreen target).
    fn resize(&mut self, width: u32, height: u32) -> PyResult<()> {
        if width == 0 || height == 0 {
            return Ok(());
        }
        let renderer = self.renderer.as_ref().ok_or_else(|| runtime_error("Viewer not initialized"))?;
        if let (Some(surface), Some(config)) = (&self.surface, &mut self.config) {
            config.width = width;
            config.height = height;
            surface.configure(renderer.device(), config);
        }
        self.depth_texture = Some(renderer.create_depth_texture(width, height));
        self.camera.update_aspect_ratio(width as f32 / height as f32);
        self.width = width;
        self.height = height;
        Ok(())
    }
}

/// Base trait for Python visual wrappers (currently unused but kept for potential future use)
#[allow(dead_code)]
trait PyVisualWrapper {
    fn get_inner(&self) -> VisualRef;
}

/// Python wrapper for Points
#[pyclass(name = "Points")]
pub struct PyPoints {
    inner: VisualRef,
}

impl PyVisualWrapper for PyPoints {
    fn get_inner(&self) -> VisualRef {
        self.inner.clone()
    }
}

#[pymethods]
impl PyPoints {
    /// Create a point cloud from numpy arrays
    ///
    /// Args:
    ///     viewer: The viewer instance
    ///     positions: Nx3 numpy array of point positions
    ///     colors: Nx3 numpy array of RGB colors (0-1 range)
    #[staticmethod]
    fn from_numpy(
        viewer: &PyViewer,
        positions: PyReadonlyArray3<f32>,
        colors: PyReadonlyArray3<f32>,
    ) -> PyResult<Self> {
        let renderer = viewer.renderer.as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Viewer not initialized. Call initialize() first."))?;

        // Convert numpy arrays to vertices
        let pos_array = positions.as_array();
        let col_array = colors.as_array();

        if pos_array.shape() != col_array.shape() {
            return Err(pyo3::exceptions::PyValueError::new_err(
                "Positions and colors must have the same shape",
            ));
        }

        let n_points = pos_array.shape()[0];
        let mut vertices = Vec::with_capacity(n_points);

        for i in 0..n_points {
            vertices.push(crate::visuals::points::PointVertex {
                position: [pos_array[[i, 0, 0]], pos_array[[i, 0, 1]], pos_array[[i, 0, 2]]],
                color: [col_array[[i, 0, 0]], col_array[[i, 0, 1]], col_array[[i, 0, 2]]],
            });
        }

        let visual = Points::new(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            vertices,
        );

        Ok(Self {
            inner: Arc::new(Mutex::new(visual)),
        })
    }

    /// Create a test cube of points
    #[staticmethod]
    fn test_cube(viewer: &PyViewer, size: u32) -> PyResult<Self> {
        let renderer = viewer.renderer.as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Viewer not initialized"))?;

        let visual = Points::test_cube(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            size,
        );

        Ok(Self {
            inner: Arc::new(Mutex::new(visual)),
        })
    }
}

/// Python wrapper for Lines
#[pyclass(name = "Lines")]
pub struct PyLines {
    inner: VisualRef,
}

impl PyVisualWrapper for PyLines {
    fn get_inner(&self) -> VisualRef {
        self.inner.clone()
    }
}

#[pymethods]
impl PyLines {
    /// Create an axis helper
    #[staticmethod]
    fn axis_helper(viewer: &PyViewer, length: f32) -> PyResult<Self> {
        let renderer = viewer.renderer.as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Viewer not initialized"))?;

        let visual = Lines::axis_helper(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            length,
        );

        Ok(Self {
            inner: Arc::new(Mutex::new(visual)),
        })
    }

    /// Create a wireframe cube
    #[staticmethod]
    fn test_cube(viewer: &PyViewer) -> PyResult<Self> {
        let renderer = viewer.renderer.as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Viewer not initialized"))?;

        let visual = Lines::test_cube(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
        );

        Ok(Self {
            inner: Arc::new(Mutex::new(visual)),
        })
    }
}


/// Python wrapper for LevelMetadata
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
    pub scale_factor: f32,
    #[pyo3(get, set)]
    pub translation: (f32, f32, f32),
}

#[pymethods]
impl PyLevelMetadata {
    #[new]
    #[pyo3(signature = (volume_size, chunk_size, voxel_size, scale_factor, translation=None))]
    fn new(
        volume_size: (u32, u32, u32),
        chunk_size: (u32, u32, u32),
        voxel_size: (f32, f32, f32),
        scale_factor: f32,
        translation: Option<(f32, f32, f32)>,
    ) -> Self {
        Self {
            volume_size,
            chunk_size,
            voxel_size,
            scale_factor,
            translation: translation.unwrap_or((0.0, 0.0, 0.0)),
        }
    }
}

impl PyLevelMetadata {
    fn to_lod_level_config(&self) -> crate::visuals::virtual_texture::LodLevelConfig {
        crate::visuals::virtual_texture::LodLevelConfig {
            volume_size: self.volume_size,
            tile_size: self.chunk_size,
            voxel_size: self.voxel_size,
            scale_factor: self.scale_factor,
            translation: self.translation,
        }
    }
}

/// Python wrapper for Custom
#[pyclass(name = "Custom")]
pub struct PyCustom {
    inner: VisualRef,
}

impl PyVisualWrapper for PyCustom {
    fn get_inner(&self) -> VisualRef {
        self.inner.clone()
    }
}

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
    /// layout = bv.PyVertexBufferLayout(12, [  # stride = 3 floats * 4 bytes
    ///     (0, "Float32x3", 0)  # (location, format, offset)
    /// ])
    ///
    /// visual = bv.PyCustom.new(
    ///     viewer, shader, vertices.tobytes(), layout, "triangle_list"
    /// )
    /// viewer.add(visual)
    /// ```
    #[staticmethod]
    fn new(
        viewer: &PyViewer,
        shader_source: &str,
        vertex_data: &[u8],
        vertex_layout: PyVertexBufferLayout,
        topology: &str,
    ) -> PyResult<Self> {
        let renderer = viewer.renderer.as_ref()
            .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Viewer not initialized"))?;

        // Parse topology string
        let topology = match topology.to_lowercase().as_str() {
            "point_list" | "pointlist" => wgpu::PrimitiveTopology::PointList,
            "line_list" | "linelist" => wgpu::PrimitiveTopology::LineList,
            "line_strip" | "linestrip" => wgpu::PrimitiveTopology::LineStrip,
            "triangle_list" | "trianglelist" => wgpu::PrimitiveTopology::TriangleList,
            "triangle_strip" | "trianglestrip" => wgpu::PrimitiveTopology::TriangleStrip,
            _ => return Err(pyo3::exceptions::PyValueError::new_err(
                format!("Invalid topology: '{}'. Use 'point_list', 'line_list', 'line_strip', 'triangle_list', or 'triangle_strip'", topology)
            )),
        };

        let visual = Custom::new(
            renderer.device(),
            renderer.surface_format(),
            renderer.camera_bind_group_layout(),
            shader_source,
            vertex_data,
            vertex_layout.into_rust(),
            topology,
        ).map_err(pyo3::exceptions::PyRuntimeError::new_err)?;

        Ok(Self {
            inner: Arc::new(Mutex::new(visual)),
        })
    }
}

/// Python wrapper for vertex buffer layout
#[pyclass(name = "VertexBufferLayout")]
#[derive(Clone)]
pub struct PyVertexBufferLayout {
    stride: u64,
    attributes: Vec<(u32, String, u64)>,  // (location, format, offset)
}

#[pymethods]
impl PyVertexBufferLayout {
    #[new]
    fn new(stride: u64, attributes: Vec<(u32, String, u64)>) -> Self {
        Self { stride, attributes }
    }
}

impl PyVertexBufferLayout {
    fn into_rust(self) -> VertexBufferLayout {
        use crate::visual::VertexFormat;

        let attributes = self.attributes.into_iter().map(|(location, format_str, _offset)| {
            let format = match format_str.to_lowercase().as_str() {
                "float32" => VertexFormat::Float32,
                "float32x2" => VertexFormat::Float32x2,
                "float32x3" => VertexFormat::Float32x3,
                "float32x4" => VertexFormat::Float32x4,
                _ => panic!("Unknown vertex format: {}", format_str),
            };
            crate::visual::VertexAttribute {
                name: format!("attr_{}", location),
                format,
                location,
            }
        }).collect();

        VertexBufferLayout {
            stride: self.stride,
            attributes,
        }
    }
}


// ── Virtual-texture visuals: slice Image + one class per volume mode ────────
//
// All of these stream tiles through bovista's virtual texture: bovista
// publishes `wanted` each prepare; Python polls it via `wanted_keys()` and
// pushes tile data via `set_chunk_data_u8/u16(...)`. The shared machinery
// lives in the macro; per-type knobs go in each invocation's `extra` block.

fn clip_planes(planes: &[[[f32; 3]; 2]]) -> PyResult<crate::ClipPlanes> {
    bindings_common::clip_planes(planes).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Check and pack a (z, y, x, 3 or 4) tile for an atlas of colors.
fn color_tile<T: numpy::Element>(
    atlas_format: wgpu::TextureFormat,
    data: &PyReadonlyArray4<T>,
    tile_format: wgpu::TextureFormat,
    pack: impl Fn(&[T], usize, u32, u32, u32) -> TileData,
) -> PyResult<TileData> {
    let value_error = pyo3::exceptions::PyValueError::new_err::<&str>;
    let shape = data.shape();
    bindings_common::check_color_tile(atlas_format, tile_format, shape[3]).map_err(value_error)?;
    let values = data.as_slice().map_err(|_| value_error("data must be C-contiguous"))?;
    Ok(pack(values, shape[3], shape[0] as u32, shape[1] as u32, shape[2] as u32))
}

fn check_not_colors(atlas_format: wgpu::TextureFormat) -> PyResult<()> {
    if atlas_format.components() == 4 {
        return Err(pyo3::exceptions::PyValueError::new_err("the atlas holds colors, so tiles need to as well"));
    }
    Ok(())
}

/// Generate the Python wrapper struct + `#[pymethods]` impl for a
/// virtual-texture-backed visual (`Image`, `Labels`, `Volume` and `LabelVolume`).
macro_rules! py_vt_visual {
    // Public arm: default (normalized) u16/u8 packers — full-range → [0, 1].
    (
        $wrapper:ident,
        $py_name:literal,
        $rust_ty:ident
        $(, extra: { $($extra:tt)* })?
    ) => {
        py_vt_visual!(
            @full $wrapper, $py_name, $rust_ty,
            bindings_common::pack_u16_tile, bindings_common::pack_u8_tile
            $(, extra: { $($extra)* })?
        );
    };
    // Full arm: caller supplies the tile packers. Labels pass the
    // raw-magnitude variants so integer IDs survive the R16Float atlas
    // (see bindings_common::pack_u16_label_tile).
    (
        @full
        $wrapper:ident,
        $py_name:literal,
        $rust_ty:ident,
        $pack16:path,
        $pack8:path
        $(, extra: { $($extra:tt)* })?
    ) => {
        #[pyclass(name = $py_name)]
        pub struct $wrapper {
            pub(crate) inner: VisualRef,
            pending_chunks: crate::visuals::virtual_texture::PendingChunks,
            wanted: crate::visuals::virtual_texture::Wanted,
            atlas_format: wgpu::TextureFormat,
        }

        impl PyVisualWrapper for $wrapper {
            fn get_inner(&self) -> VisualRef { self.inner.clone() }
        }

        impl $wrapper {
            fn push_tile(&self, lod_level: usize, t: u32, z: u32, y: u32, x: u32, tile: TileData) {
                push_tile(&self.pending_chunks, &self.wanted, TileKey { lod_level, t, z, y, x }, tile);
            }
        }

        #[visual_methods($rust_ty)]
        #[pymethods]
        impl $wrapper {
            /// `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm"
            /// for values, "rgba8unorm" or "rgba16float" for colors.
            /// r32float holds uint16 and float32 data exactly at twice the
            /// memory. r16unorm holds uint16 data exactly at no extra memory;
            /// where the device or visual doesn't support it, it means r32float.
            /// Both take tiles through `set_chunk_data_f32` and `set_chunk_data_u16`.
            /// r8unorm holds uint8 data exactly at half the memory, and takes it through
            /// `set_chunk_data_u8` too; for labels, it means r16float.
            /// rgba8unorm takes them through `set_chunk_data_rgba8`, and rgba16float
            /// through `set_chunk_data_rgba_f32`. Contrast limits and the colormap then
            /// apply to each channel. Labels can't be colors.
            #[new]
            #[pyo3(signature = (viewer, levels, max_tiles, atlas_count = 1, atlas_format = "r16float"))]
            fn new(
                viewer: &PyViewer,
                levels: Vec<PyLevelMetadata>,
                max_tiles: usize,
                atlas_count: usize,
                atlas_format: &str,
            ) -> PyResult<Self> {
                let atlas_format = bindings_common::atlas_format(atlas_format)
                    .map_err(pyo3::exceptions::PyValueError::new_err)?;
                let renderer = viewer.renderer.as_ref()
                    .ok_or_else(|| pyo3::exceptions::PyRuntimeError::new_err("Viewer not initialized"))?;

                if levels.is_empty() {
                    return Err(pyo3::exceptions::PyValueError::new_err(
                        "Must provide at least one LOD level",
                    ));
                }

                let rust_levels = levels.iter().map(PyLevelMetadata::to_lod_level_config).collect();

                let visual = $rust_ty::with_format(
                    renderer.device(),
                    renderer.queue(),
                    renderer.surface_format(),
                    renderer.camera_bind_group_layout(),
                    rust_levels,
                    max_tiles,
                    atlas_count,
                    atlas_format,
                );

                let atlas_format = visual.atlas_format();
                let pending_chunks = visual.pending_chunks().unwrap();
                let wanted = visual.wanted_handle();
                let inner = Arc::new(Mutex::new(visual));
                Ok(Self { inner, pending_chunks, wanted, atlas_format })
            }

            /// Snapshot of the tile keys bovista currently wants in the atlas.
            /// Returned as `[(lod, t, z, y, x, priority), ...]` sorted by
            /// priority (lower = more urgent; 0 = current t, positive = prefetch).
            fn wanted_keys(&self) -> Vec<(usize, u32, u32, u32, u32, i32)> {
                crate::visuals::virtual_texture::wanted_sorted(&self.wanted)
            }

            /// Number of tiles that were pushed but not uploaded yet. If this is
            /// nonzero after a frame, draw another one to show more of them.
            fn pending_count(&self) -> usize {
                self.pending_chunks.lock().unwrap().len()
            }

            fn set_contrast(&self, min: f32, max: f32) -> PyResult<()> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_contrast_limits(min, max)
                ).map_err(pyo3::exceptions::PyTypeError::new_err)
            }

            /// Set a colormap LUT. `rgba` is a (256, 4) uint8 array; pass None
            /// or an empty array to reset to grayscale.
            #[pyo3(signature = (rgba=None))]
            fn set_colormap(&self, rgba: Option<PyReadonlyArray3<u8>>) -> PyResult<()> {
                let bytes: Vec<u8> = match rgba {
                    Some(arr) => arr.as_array().iter().copied().collect(),
                    None => Vec::new(),
                };
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_colormap(&bytes)
                ).map_err(pyo3::exceptions::PyTypeError::new_err)
            }

            /// LOD bias: positive = prefer finer LOD, negative = prefer coarser.
            fn set_lod_bias(&self, bias: f32) -> PyResult<()> {}

            /// Set the blend mode (Normal or Additive). Additive enables
            /// order-independent multi-channel compositing.
            fn set_blend_mode(&self, mode: PyBlendMode) -> PyResult<()> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(&self.inner, |v| v.set_blend_mode(mode.into()))
                    .map_err(pyo3::exceptions::PyTypeError::new_err)
            }

            /// Set per-visual opacity in [0, 1].
            fn set_opacity(&self, opacity: f32) -> PyResult<()> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(&self.inner, |v| v.set_opacity(opacity))
                    .map_err(pyo3::exceptions::PyTypeError::new_err)
            }

            /// Place the visual in the world: a row-major 4x4 matrix taking
            /// (x, y, z, 1) in the space of `LevelMetadata` to world space.
            fn set_transform(&self, matrix: [[f32; 4]; 4]) -> PyResult<()> {
                let matrix = glam::Mat4::from_cols_array_2d(&matrix).transpose();
                bindings_common::with_visual_mut::<$rust_ty, _, _>(
                    &self.inner, |v| v.set_transform(crate::Transform::from_matrix(matrix))
                ).map_err(pyo3::exceptions::PyTypeError::new_err)
            }

            /// Treat colormap colors as display (sRGB) values and output them
            /// unchanged. By default they are linear light and get encoded.
            fn set_display_colors(&self, enabled: bool) -> PyResult<()> {}

            /// Blend neighboring voxels linearly instead of showing the nearest
            /// one (the default). Labels ignore this.
            fn set_interpolation(&self, linear: bool) -> PyResult<()> {}

            /// Hide what's behind any of these planes (at most 8). `planes` holds a
            /// position and a normal for each, shaped (n, 2, 3), as (x, y, z) before the
            /// transform. The side that the normal points to stays visible.
            fn set_clip_planes(&self, planes: Vec<[[f32; 3]; 2]>) -> PyResult<()> {
                let planes = clip_planes(&planes)?;
                bindings_common::with_visual_mut::<$rust_ty, _, _>(&self.inner, |v| v.set_clip_planes(planes))
                    .map_err(pyo3::exceptions::PyTypeError::new_err)
            }

            /// Tiles uploaded per frame (default 16). Raise it when all the
            /// data is in memory and should appear at once.
            fn set_max_tiles_per_frame(&self, tiles: usize) -> PyResult<()> {}

            /// Show timepoint `t` (0..=8191), the `t` of `wanted_keys()` and
            /// `set_chunk_data_*`. Tiles of other timepoints stay cached.
            fn set_desired_timepoint(&self, t: u32) -> PyResult<()> {}

            /// Provide float32 tile data, stored as is (rounded to half floats
            /// in an r16float atlas): contrast limits are in the data's units.
            fn set_chunk_data_f32(
                &self,
                lod_level: usize, t: u32, z: u32, y: u32, x: u32,
                data: PyReadonlyArray3<f32>,
            ) -> PyResult<()> {
                check_not_colors(self.atlas_format)?;
                let slice = data.as_slice().map_err(|_| {
                    pyo3::exceptions::PyValueError::new_err("data must be C-contiguous")
                })?;
                let (dz, dy, dx) = (data.shape()[0], data.shape()[1], data.shape()[2]);
                let tile = bindings_common::pack_f32_tile(
                    slice, dz as u32, dy as u32, dx as u32, self.atlas_format,
                );
                self.push_tile(lod_level, t, z, y, x, tile);
                Ok(())
            }

            /// Provide uint16 tile data. In an r16float atlas, the full u16 range
            /// maps to [0, 1]. Others store it as is, so that contrast limits are
            /// in the data's units.
            fn set_chunk_data_u16(
                &self,
                lod_level: usize, t: u32, z: u32, y: u32, x: u32,
                data: PyReadonlyArray3<u16>,
            ) -> PyResult<()> {
                check_not_colors(self.atlas_format)?;
                let a = data.as_array();
                let [z_shape, y_shape, x_shape] = [0, 1, 2].map(|i| a.shape()[i] as u32);
                let tile = if self.atlas_format == wgpu::TextureFormat::R16Float {
                    $pack16(a.iter().copied(), z_shape, y_shape, x_shape)
                } else {
                    let values = data.as_slice().map_err(|_| {
                        pyo3::exceptions::PyValueError::new_err("data must be C-contiguous")
                    })?;
                    bindings_common::pack_exact_u16_tile(values, z_shape, y_shape, x_shape, self.atlas_format)
                };
                self.push_tile(lod_level, t, z, y, x, tile);
                Ok(())
            }

            /// Provide color tile data for an rgba8unorm atlas: uint8, shaped (z, y, x,
            /// 3 or 4), with straight alpha. For the contrast limits, the full u8 range
            /// maps to [0, 1].
            fn set_chunk_data_rgba8(
                &self,
                lod_level: usize, t: u32, z: u32, y: u32, x: u32,
                data: PyReadonlyArray4<u8>,
            ) -> PyResult<()> {
                let tile = color_tile(self.atlas_format, &data, wgpu::TextureFormat::Rgba8Unorm,
                                      bindings_common::pack_rgba8_tile)?;
                self.push_tile(lod_level, t, z, y, x, tile);
                Ok(())
            }

            /// Provide color tile data for an rgba16float atlas: float32, shaped (z, y,
            /// x, 3 or 4), with straight alpha in 0 to 1. It's rounded to half floats,
            /// and contrast limits are in the data's units.
            fn set_chunk_data_rgba_f32(
                &self,
                lod_level: usize, t: u32, z: u32, y: u32, x: u32,
                data: PyReadonlyArray4<f32>,
            ) -> PyResult<()> {
                let tile = color_tile(self.atlas_format, &data, wgpu::TextureFormat::Rgba16Float,
                                      bindings_common::pack_rgba_f32_tile)?;
                self.push_tile(lod_level, t, z, y, x, tile);
                Ok(())
            }

            /// Provide uint8 tile data (full u8 range maps to [0, 1]).
            fn set_chunk_data_u8(
                &self,
                lod_level: usize, t: u32, z: u32, y: u32, x: u32,
                data: PyReadonlyArray3<u8>,
            ) -> PyResult<()> {
                let a = data.as_array();
                let (dz, dy, dx) = (a.shape()[0] as u32, a.shape()[1] as u32, a.shape()[2] as u32);
                let tile = match self.atlas_format {
                    wgpu::TextureFormat::R16Float => $pack8(a.iter().copied(), dz, dy, dx),
                    wgpu::TextureFormat::R8Unorm => {
                        let bytes = data.as_slice().map_or_else(|_| a.iter().copied().collect(), <[u8]>::to_vec);
                        bindings_common::pack_exact_u8_tile(bytes, dz, dy, dx)
                    }
                    _ => return Err(pyo3::exceptions::PyValueError::new_err(
                        "only r16float and r8unorm atlases take uint8 tiles; use set_chunk_data_f32",
                    )),
                };
                self.push_tile(lod_level, t, z, y, x, tile);
                Ok(())
            }

            /// Returns (loaded_tiles, visible_tiles).
            fn get_stats(&self) -> PyResult<(usize, usize)> {}

            $($($extra)*)?
        }
    };
}

py_vt_visual!(PyImage, "Image", Image, extra: {
    /// Set the slice plane position along the Z axis.
    fn set_slice_z(&self, z: f32) -> PyResult<()> {}
    /// Set the slice plane position along the Y axis.
    fn set_slice_y(&self, y: f32) -> PyResult<()> {}
    /// Set the slice plane position along the X axis.
    fn set_slice_x(&self, x: f32) -> PyResult<()> {}

    /// Set an arbitrary slice plane from a point and normal.
    fn set_slice_plane(&self, px: f32, py: f32, pz: f32, nx: f32, ny: f32, nz: f32) -> PyResult<()> {
        bindings_common::with_visual_mut::<Image, _, _>(
            &self.inner,
            |v| v.set_slice_plane(SlicePlane::new([px, py, pz], [nx, ny, nz]))
        ).map_err(pyo3::exceptions::PyTypeError::new_err)
    }

    /// Set an oblique slice plane from two angles + an offset about `center`,
    /// returning the resulting unit normal `(nx, ny, nz)` — pass it to
    /// `Viewer.align_camera_to_slice` to face the slice head-on.
    fn set_slice_from_angles(
        &self, cx: f32, cy: f32, cz: f32, angle_x: f32, angle_y: f32, offset: f32,
    ) -> PyResult<(f32, f32, f32)> {
        let plane = SlicePlane::from_angles([cx, cy, cz], angle_x, angle_y, offset);
        bindings_common::with_visual_mut::<Image, _, _>(
            &self.inner,
            |v| { v.set_slice_plane(plane); (plane.normal[0], plane.normal[1], plane.normal[2]) }
        ).map_err(pyo3::exceptions::PyTypeError::new_err)
    }

    /// Enable or disable debug LOD tinting.
    fn set_debug_mode(&self, enabled: bool) -> PyResult<()> {}
});

// Labels: a 2D segmentation-mask visual. Same slice-plane surface as Image,
// but tile data is packed by magnitude (integer IDs, not normalized) and the
// shader renders each ID as a flat hashed color (ID 0 transparent). `set_contrast`
// is inherited from the shared macro but has no effect in label color mode.
py_vt_visual!(@full PyLabels, "Labels", Labels,
    bindings_common::pack_u16_label_tile, bindings_common::pack_u8_label_tile,
    extra: {
        /// Set the slice plane position along the Z axis.
        fn set_slice_z(&self, z: f32) -> PyResult<()> {}
        /// Set the slice plane position along the Y axis.
        fn set_slice_y(&self, y: f32) -> PyResult<()> {}
        /// Set the slice plane position along the X axis.
        fn set_slice_x(&self, x: f32) -> PyResult<()> {}

        /// Set an arbitrary slice plane from a point and normal.
        fn set_slice_plane(&self, px: f32, py: f32, pz: f32, nx: f32, ny: f32, nz: f32) -> PyResult<()> {
            bindings_common::with_visual_mut::<Labels, _, _>(
                &self.inner,
                |v| v.set_slice_plane(SlicePlane::new([px, py, pz], [nx, ny, nz]))
            ).map_err(pyo3::exceptions::PyTypeError::new_err)
        }

        /// Set an oblique slice plane from two angles + an offset about `center`,
        /// returning the resulting unit normal `(nx, ny, nz)`.
        fn set_slice_from_angles(
            &self, cx: f32, cy: f32, cz: f32, angle_x: f32, angle_y: f32, offset: f32,
        ) -> PyResult<(f32, f32, f32)> {
            let plane = SlicePlane::from_angles([cx, cy, cz], angle_x, angle_y, offset);
            bindings_common::with_visual_mut::<Labels, _, _>(
                &self.inner,
                |v| { v.set_slice_plane(plane); (plane.normal[0], plane.normal[1], plane.normal[2]) }
            ).map_err(pyo3::exceptions::PyTypeError::new_err)
        }

        /// Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
        /// ID `i` gets entry `i`. Alpha 0 makes a label background.
        fn set_label_table(&self, rgba: &[u8]) -> PyResult<()> {
            bindings_common::with_visual_mut::<Labels, _, _>(&self.inner, |v| v.set_label_table(rgba))
                .map_err(pyo3::exceptions::PyTypeError::new_err)
        }

        /// Reshuffle the label→color mapping (napari "shuffle colors"). Any
        /// distinct value recolors the segmentation without touching the data.
        fn set_label_seed(&self, seed: f32) -> PyResult<()> {}

        /// Provide uint16 label tile data (raw integer IDs; exact up to 2048).
        fn set_label_data_u16(
            &self,
            lod_level: usize, t: u32, z: u32, y: u32, x: u32,
            data: PyReadonlyArray3<u16>,
        ) -> PyResult<()> {
            self.set_chunk_data_u16(lod_level, t, z, y, x, data)
        }

        /// Provide uint8 label tile data (raw integer IDs).
        fn set_label_data_u8(
            &self,
            lod_level: usize, t: u32, z: u32, y: u32, x: u32,
            data: PyReadonlyArray3<u8>,
        ) -> PyResult<()> {
            self.set_chunk_data_u8(lod_level, t, z, y, x, data)
        }

        /// Enable or disable debug LOD tinting.
        fn set_debug_mode(&self, enabled: bool) -> PyResult<()> {}
    }
);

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
        let python_bool = |value: &bool| if *value { "True" } else { "False" };
        match self {
            Self::Translucent { density_scale, early_exit_alpha, debug } => {
                let debug = debug.map_or("None".to_owned(), |debug| format!("VolumeDebug.{debug:?}"));
                format!("Translucent(density_scale={density_scale}, early_exit_alpha={early_exit_alpha}, debug={debug})")
            }
            Self::Mip { attenuation, colormap_alpha } => {
                format!("Mip(attenuation={attenuation}, colormap_alpha={})", python_bool(colormap_alpha))
            }
            Self::Minip { colormap_alpha } => format!("Minip(colormap_alpha={})", python_bool(colormap_alpha)),
            Self::Average { colormap_alpha } => format!("Average(colormap_alpha={})", python_bool(colormap_alpha)),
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

impl From<PyVolumeDebug> for VolumeDebug {
    fn from(debug: PyVolumeDebug) -> Self {
        match debug {
            PyVolumeDebug::LodTint => Self::LodTint,
            PyVolumeDebug::Atlas => Self::Atlas,
            PyVolumeDebug::Steps => Self::Steps,
        }
    }
}

py_vt_visual!(PyVolume, "Volume", Volume, extra: {
    /// What it looks like: `Translucent(...)`, `Mip(...)` (the default), `Minip()`,
    /// `Average()` or `Iso(...)`. Tiles stay loaded.
    fn set_rendering(&self, rendering: PyVolumeRendering) -> PyResult<()> {
        bindings_common::with_visual_mut::<Volume, _, _>(&self.inner, |v| v.set_rendering(rendering.into()))
            .map_err(pyo3::exceptions::PyTypeError::new_err)
    }
    /// Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
    fn set_relative_step_size(&self, step: f32) -> PyResult<()> {}
});

// LabelVolume: 3D segmentation as a first-hit isosurface colored per label.
// Tiles packed raw-magnitude (integer IDs); shares the volume common API.
py_vt_visual!(@full PyLabelVolume, "LabelVolume", LabelVolume,
    bindings_common::pack_u16_label_tile, bindings_common::pack_u8_label_tile,
    extra: {
        /// Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
        fn set_relative_step_size(&self, step: f32) -> PyResult<()> {}
        /// Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
        /// ID `i` gets entry `i`. Alpha 0 makes a label background.
        fn set_label_table(&self, rgba: &[u8]) -> PyResult<()> {
            bindings_common::with_visual_mut::<LabelVolume, _, _>(&self.inner, |v| v.set_label_table(rgba))
                .map_err(pyo3::exceptions::PyTypeError::new_err)
        }

        /// Reshuffle the label→color mapping (napari "shuffle colors").
        fn set_label_seed(&self, seed: f32) -> PyResult<()> {}
        /// Provide uint16 label tile data (raw integer IDs; exact up to 2048).
        fn set_label_data_u16(
            &self,
            lod_level: usize, t: u32, z: u32, y: u32, x: u32,
            data: PyReadonlyArray3<u16>,
        ) -> PyResult<()> {
            self.set_chunk_data_u16(lod_level, t, z, y, x, data)
        }
        /// Provide uint8 label tile data (raw integer IDs).
        fn set_label_data_u8(
            &self,
            lod_level: usize, t: u32, z: u32, y: u32, x: u32,
            data: PyReadonlyArray3<u8>,
        ) -> PyResult<()> {
            self.set_chunk_data_u8(lod_level, t, z, y, x, data)
        }
    }
);

// ── Geometry ─────────────────────────────────────────────────────────────────

/// The rows of an (n, N) array.
fn rows<const N: usize, T: numpy::Element + Copy>(
    name: &str,
    array: &PyReadonlyArray2<T>,
) -> PyResult<Vec<[T; N]>> {
    if array.shape()[1] != N {
        return Err(pyo3::exceptions::PyValueError::new_err(format!(
            "{name} must have shape (n, {N}), not {:?}", array.shape()
        )));
    }
    let view = array.as_array();
    Ok(view.rows().into_iter().map(|row| std::array::from_fn(|i| row[i])).collect())
}

fn check_length(name: &str, length: usize, expected: usize) -> PyResult<()> {
    bindings_common::check_length(name, length, expected).map_err(pyo3::exceptions::PyValueError::new_err)
}

/// Generate the Python wrapper struct + `#[pymethods]` impl for a geometry
/// visual. `extra` holds what's specific to it.
macro_rules! py_geometry_visual {
    ($(#[$doc:meta])* $wrapper:ident, $py_name:literal, $rust_ty:ident, extra: { $($extra:tt)* }) => {
        $(#[$doc])*
        #[pyclass(name = $py_name)]
        pub struct $wrapper {
            inner: VisualRef,
        }

        impl $wrapper {
            fn with_visual<R>(&self, f: impl FnOnce(&mut $rust_ty) -> R) -> PyResult<R> {
                bindings_common::with_visual_mut::<$rust_ty, _, _>(&self.inner, f)
                    .map_err(pyo3::exceptions::PyTypeError::new_err)
            }
        }

        #[pymethods]
        impl $wrapper {
            #[new]
            fn new(viewer: &PyViewer) -> PyResult<Self> {
                let renderer = viewer.initialized_renderer()?;
                let visual = $rust_ty::new(
                    renderer.device(), renderer.surface_format(), renderer.camera_bind_group_layout(),
                );
                Ok(Self { inner: Arc::new(Mutex::new(visual)) })
            }

            $($extra)*

            /// Take positions as pixels from the top left corner of the viewport, y down,
            /// instead of world coordinates. The camera then has no effect.
            fn set_screen_space(&self, enabled: bool) -> PyResult<()> {
                self.with_visual(|v| v.set_screen_space(enabled))
            }

            /// Hide what's behind any of these planes (at most 8). `planes` holds a
            /// position and a normal for each, shaped (n, 2, 3), as (x, y, z) before the
            /// transform. The side that the normal points to stays visible.
            fn set_clip_planes(&self, planes: Vec<[[f32; 3]; 2]>) -> PyResult<()> {
                let planes = clip_planes(&planes)?;
                self.with_visual(|v| v.set_clip_planes(planes))
            }

            /// Set blend mode.
            fn set_blend_mode(&self, mode: PyBlendMode) -> PyResult<()> {
                self.with_visual(|v| v.set_blend_mode(mode.into()))
            }

            /// Set the opacity multiplier in [0, 1].
            fn set_opacity(&self, opacity: f32) -> PyResult<()> {
                self.with_visual(|v| v.set_opacity(opacity))
            }

            /// Set the 4x4 row-major transform from data (x, y, z) to world space.
            fn set_transform(&self, matrix: [[f32; 4]; 4]) -> PyResult<()> {
                self.with_visual(|v| v.set_transform(crate::Transform::from_matrix(
                    glam::Mat4::from_cols_array_2d(&matrix).transpose(),
                )))
            }
        }
    };
}

py_geometry_visual!(
    /// Symbols at 3D positions, always facing the camera. Colors are RGBA in 0-1
    /// with straight alpha, in display (sRGB) values.
    PyMarkers, "Markers", Markers, extra: {
        /// Marker shapes, in the order `set_data` numbers them.
        #[staticmethod]
        fn symbols() -> Vec<&'static str> {
            crate::visuals::geometry::Symbol::ALL.iter().map(|(name, _)| *name).collect()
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
            let centers = rows::<3, _>("centers", &centers)?;
            let face_colors = rows::<4, _>("face_colors", &face_colors)?;
            let edge_colors = rows::<4, _>("edge_colors", &edge_colors)?;
            let (sizes, edge_widths, symbols) = (sizes.as_array(), edge_widths.as_array(), symbols.as_array());
            let n = centers.len();
            check_length("sizes", sizes.len(), n)?;
            check_length("face_colors", face_colors.len(), n)?;
            check_length("edge_colors", edge_colors.len(), n)?;
            check_length("edge_widths", edge_widths.len(), n)?;
            check_length("symbols", symbols.len(), n)?;
            let markers: Vec<_> = (0..n)
                .map(|i| crate::visuals::geometry::Marker {
                    center: centers[i],
                    size: sizes[i],
                    face_color: face_colors[i],
                    edge_color: edge_colors[i],
                    edge_width: edge_widths[i],
                    symbol: symbols[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&markers))
        }

        /// Keep diameters on screen between `min` and `max` pixels.
        fn set_size_limits(&self, min: f32, max: f32) -> PyResult<()> {
            self.with_visual(|v| v.set_size_limits(min, max))
        }

        /// Width of antialiased edges in pixels (default 1); 0 for sharp ones.
        fn set_antialias(&self, pixels: f32) -> PyResult<()> {
            self.with_visual(|v| v.set_antialias(pixels))
        }

        /// Light markers as if they were spheres, and let them intersect as such.
        fn set_spherical(&self, enabled: bool) -> PyResult<()> {
            self.with_visual(|v| v.set_spherical(enabled))
        }
    }
);

py_geometry_visual!(
    /// Line segments with a width in pixels and round caps. Colors are RGBA in 0-1
    /// with straight alpha, in display (sRGB) values.
    PySegments, "Segments", Segments, extra: {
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
            let starts = rows::<3, _>("starts", &starts)?;
            let ends = rows::<3, _>("ends", &ends)?;
            let start_colors = rows::<4, _>("start_colors", &start_colors)?;
            let end_colors = rows::<4, _>("end_colors", &end_colors)?;
            let n = starts.len();
            check_length("ends", ends.len(), n)?;
            check_length("start_colors", start_colors.len(), n)?;
            check_length("end_colors", end_colors.len(), n)?;
            let segments: Vec<_> = (0..n)
                .map(|i| crate::visuals::geometry::Segment {
                    start: starts[i],
                    end: ends[i],
                    start_color: start_colors[i],
                    end_color: end_colors[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&segments))
        }

        /// Width of the lines in pixels (default 1).
        fn set_width(&self, pixels: f32) -> PyResult<()> {
            self.with_visual(|v| v.set_width(pixels))
        }
    }
);

/// Width, height and bytes of a (h, w, 4) array.
fn texture_bytes(rgba: &PyReadonlyArray3<u8>) -> PyResult<(u32, u32, Vec<u8>)> {
    let (height, width) = (rgba.shape()[0], rgba.shape()[1]);
    if rgba.shape()[2] != 4 || width == 0 || height == 0 {
        return Err(pyo3::exceptions::PyValueError::new_err("texture must have shape (h, w, 4)"));
    }
    Ok((width as u32, height as u32, rgba.as_array().iter().copied().collect()))
}

py_geometry_visual!(
    /// A triangle mesh, seen from both sides. Colors are RGBA in 0-1 with straight
    /// alpha, in display (sRGB) values.
    PyMesh, "Mesh", Mesh, extra: {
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
            let positions = rows::<3, _>("vertices", &vertices)?;
            let faces = rows::<3, _>("faces", &faces)?;
            let colors = rows::<4, _>("colors", &colors)?;
            let n = positions.len();
            let normals = match normals {
                Some(normals) => rows::<3, _>("normals", &normals)?,
                None => vec![[0.0; 3]; n],
            };
            let uvs = match uvs {
                Some(uvs) => rows::<2, _>("uvs", &uvs)?,
                None => vec![[0.0; 2]; n],
            };
            check_length("colors", colors.len(), n)?;
            check_length("normals", normals.len(), n)?;
            check_length("uvs", uvs.len(), n)?;
            if faces.iter().flatten().any(|&i| i as usize >= n) {
                return Err(pyo3::exceptions::PyValueError::new_err(format!(
                    "faces refer to vertices past the last of {n}"
                )));
            }
            let vertices: Vec<_> = (0..n)
                .map(|i| crate::visuals::geometry::MeshVertex {
                    position: positions[i], normal: normals[i], color: colors[i], uv: uvs[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&vertices, faces.as_flattened()))
        }

        /// Direction (x, y, z) towards a light in world space, or None for flat colors.
        #[pyo3(signature = (direction))]
        fn set_light(&self, direction: Option<[f32; 3]>) -> PyResult<()> {
            self.with_visual(|v| v.set_light(direction))
        }

        /// Set a (height, width, 4) uint8 texture, or None for plain vertex colors.
        #[pyo3(signature = (rgba))]
        fn set_texture(&self, rgba: Option<PyReadonlyArray3<u8>>) -> PyResult<()> {
            match rgba {
                Some(rgba) => {
                    let (width, height, bytes) = texture_bytes(&rgba)?;
                    self.with_visual(|v| v.set_texture(Some((width, height, &bytes))))
                }
                None => self.with_visual(|v| v.set_texture(None)),
            }
        }
    }
);

py_geometry_visual!(
    /// Pieces of a texture that keep their size on screen, like labels.
    PySprites, "Sprites", Sprites, extra: {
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
            let anchors = rows::<3, _>("anchors", &anchors)?;
            let rects = rows::<4, _>("rects", &rects)?;
            let uvs = rows::<4, _>("uvs", &uvs)?;
            let colors = rows::<4, _>("colors", &colors)?;
            let rotations = rotations.as_array();
            let n = anchors.len();
            check_length("rects", rects.len(), n)?;
            check_length("uvs", uvs.len(), n)?;
            check_length("colors", colors.len(), n)?;
            check_length("rotations", rotations.len(), n)?;
            let sprites: Vec<_> = (0..n)
                .map(|i| crate::visuals::geometry::Sprite {
                    anchor: anchors[i], rect: rects[i], uv: uvs[i], color: colors[i], rotation: rotations[i],
                })
                .collect();
            self.with_visual(|v| v.set_data(&sprites))
        }

        /// Set a (height, width, 4) uint8 texture with premultiplied alpha, or None for white.
        #[pyo3(signature = (rgba))]
        fn set_texture(&self, rgba: Option<PyReadonlyArray3<u8>>) -> PyResult<()> {
            match rgba {
                Some(rgba) => {
                    let (width, height, bytes) = texture_bytes(&rgba)?;
                    self.with_visual(|v| v.set_texture(Some((width, height, &bytes))))
                }
                None => self.with_visual(|v| v.set_texture(None)),
            }
        }
    }
);

/// Python module definition
#[pymodule]
fn bovista(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyViewer>()?;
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
    Ok(())
}
