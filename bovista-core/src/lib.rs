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
//! - **[`Scene`]**: Container for visual objects that decides the order they're drawn in
//! - **[`Camera`]**: Perspective or orthographic camera with orbit, pan and zoom
//! - **[`Visual`]**: Base trait for all renderable objects in the scene
//!
//! ### Visual Types
//!
//! Bovista provides several built-in visual types for different use cases:
//!
//! - **[`Image`]**: a slice through a volume, at any angle, or a 2D image
//! - **[`Labels`]**: the same for a segmentation, with a color for each ID
//! - **[`Volume`]**: volume ray marching; [`VolumeRendering`] says what it looks like
//! - **[`LabelVolume`]**: the surface of a 3D segmentation
//! - **[`Markers`]**, **[`Segments`]**, **[`Mesh`]** and **[`Sprites`]**: symbols, thick
//!   lines, surfaces, and pieces of a texture like text, all of which can be changed later
//! - **[`Points`]** and **[`Lines`]**: one pixel wide, and fixed once they're made
//! - **[`Custom`]**: your own shader and vertices
//!
//! The first four share the virtual-texture streaming back-end
//! (atlas + page table + multi-resolution LOD), so terabyte-scale datasets render
//! from a fixed VRAM budget regardless of size.
//!
//! What several of them have in common is in traits: [`Styled`] for those with a transform,
//! opacity and blend mode, [`Tiled`] for those that load tiles, [`Sliced`], [`LabelColors`]
//! and [`Geometry`]. [`prelude`] has all of them.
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
//!    polls it, fetches the bytes, and pushes them back, both with a [`TileLoader`]. There is
//!    no engine callback on the hot path.
//!
//! ## Usage (native Rust)
//!
//! ```no_run
//! use bovista::visual::CameraInfo;
//! use bovista::{Camera, Points, Renderer, Scene};
//!
//! # async fn example(device: wgpu::Device, queue: wgpu::Queue, surface_format: wgpu::TextureFormat,
//! #     color_view: wgpu::TextureView) {
//! // Request `visuals::OPTIONAL_FEATURES` too, as far as the adapter has them.
//! let renderer = Renderer::new(device, queue, surface_format).await;
//! let mut scene = Scene::new();
//! let (width, height) = (800, 600);
//! let camera = Camera::new(width as f32 / height as f32);
//! let depth_view = renderer.create_depth_texture(width, height);
//!
//! // Keep a clone of what `share` returns to change the visual later.
//! let points = bovista::scene::share(Points::test_cube(&renderer, 10));
//! scene.add(points.clone());
//!
//! // Per frame:
//! renderer.update_camera(&camera);
//! scene.prepare(renderer.device(), renderer.queue(), &CameraInfo::new(&camera, width, height));
//! renderer.render(&scene, &color_view, &depth_view, wgpu::Color::BLACK);
//! # }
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
pub mod transparency;
pub mod visual;
pub mod visuals;

pub use camera::{Camera, FrustumPlanes, ProjectionMode};
pub use renderer::{CameraUniforms, Renderer};
pub use packing::{TileLoader, Voxels};
pub use scene::{Scene, Viewport};
pub use transparency::Transparency;
pub use visual::{BlendMode, DepthUse, Styled, Transform, VertexAttribute, VertexBufferLayout, VertexFormat, Visual};
pub use visuals::{
    AtlasOptions, ClipRegion, ClipSpace, Custom, Geometry, Image, LabelColors, LabelVolume, Labels, Lines, LodLevelConfig, Markers,
    Mesh, Points, Segments, SlicePlane, Sliced, Sprites, SurfaceColor, Tiled, Volume, VolumeDebug, VolumeRendering,
};

/// The traits with the methods of visuals.
pub mod prelude {
    pub use crate::{Geometry, LabelColors, Sliced, Styled, Tiled, Visual};
}
