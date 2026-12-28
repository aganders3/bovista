//! # Bovista
//!
//! A high-performance 3D visualization library built on WebGPU for rendering large-scale
//! volumetric imaging data with on-demand chunked loading.
//!
//! ## Architecture Overview
//!
//! Bovista is designed around a scene graph architecture with the following key components:
//!
//! ### Core Components
//!
//! - **[`Renderer`]**: Manages GPU resources, render pipelines, and coordinates frame rendering
//! - **[`Scene`]**: Container for visual objects that implements visibility culling and rendering order
//! - **[`Camera`]**: Perspective camera with orbit, zoom, and projection controls
//! - **[`Visual`]**: Base trait for all renderable objects in the scene
//!
//! ### Visual Types
//!
//! Bovista provides several built-in visual types for different use cases:
//!
//! - **[`Points`]**: Render point clouds with per-point colors
//! - **[`Lines`]**: Render line segments and wireframes
//! - **[`Image`]**: Slice-plane rendering through a 3D volume (arbitrary orientation)
//! - **[`Volume`]**: volume ray marching; [`VolumeRendering`] says what it looks like
//! - **[`LabelVolume`]**: the surface of a 3D segmentation
//! - **[`Custom`]**: Base for creating custom visualization types
//!
//! [`Image`] and the volume visuals share the virtual-texture streaming back-end
//! (atlas + page table + multi-resolution LOD), so terabyte-scale datasets render
//! from a fixed VRAM budget regardless of size.
//!
//! ### Streaming and Loading
//!
//! The virtual-texture visuals stream tiles on demand with a **pull-based** loader:
//!
//! 1. **Spatial partitioning**: the volume is a grid of tiles at multiple LOD levels
//! 2. **Visibility + LOD selection**: each frame, only the tiles in view at the
//!    screen-space-appropriate LOD are wanted
//! 3. **LRU cache**: the atlas is fixed-size; least-recently-used tiles are evicted
//! 4. **Pull-based loading**: the engine publishes a `wanted` set; the application
//!    polls it (`wanted_keys()`), fetches the bytes, and pushes them back
//!    (`set_chunk_data_u16()`). There is no engine callback on the hot path.
//!
//! ## Usage (native Rust)
//!
//! ```ignore
//! use bovista::{Renderer, Scene, Camera};
//!
//! let renderer = Renderer::new(device, queue, surface_format).await;
//! let mut scene = Scene::new();
//! let camera = Camera::new(aspect_ratio);
//!
//! // Visuals are wrapped for the scene's interior mutability.
//! scene.add(Arc::new(Mutex::new(points)));
//!
//! // Per frame:
//! renderer.update_camera(&camera);
//! scene.prepare(&device, &queue, &camera_info);
//! renderer.render(&scene, &view, &depth_view, clear_color);
//! ```
//!
//! ## Other languages
//!
//! The same renderer is the `bovista` package for Python, on PyPI, and for browsers, on npm.
//! Both are thin wrappers around this crate, in the same repository.

pub mod camera;
pub mod packing;
pub mod renderer;
pub mod scene;
pub mod visual;
pub mod visuals;

pub use camera::{Camera, FrustumPlanes, ProjectionMode};
pub use renderer::{CameraUniforms, Renderer};
pub use scene::{Scene, Viewport};
pub use visual::{BlendMode, DepthUse, Transform, VertexAttribute, VertexBufferLayout, VertexFormat, Visual};
pub use visuals::gpu_structs::ClipPlanes;
pub use visuals::{
    Custom, Image, LabelVolume, Labels,
    Lines, LodLevelConfig, Markers, Mesh, Points, Segments, Sprites, Volume, VolumeDebug,
    VolumeRendering, SlicePlane, SurfaceColor,
};
