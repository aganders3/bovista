//! Point cloud rendering for 3D scatter plots and particle systems.
//!
//! This module provides [`Points`] for rendering collections of colored points in 3D space.
//! Each point has a position and RGB color, making it ideal for:
//! - Scientific data visualization (scatter plots)
//! - Particle systems
//! - Point cloud data from sensors (LiDAR, photogrammetry)
//!
//! # Examples
//!
//! ## Creating a Point Cloud from Vertices
//!
//! ```rust,no_run
//! use bovista::{Points, Renderer};
//! use bovista::visuals::primitives::ColorVertex;
//! # async fn example(renderer: Renderer) {
//!
//! // Create colored vertices
//! let vertices = vec![
//!     ColorVertex { position: [0.0, 0.0, 0.0], color: [1.0, 0.0, 0.0] }, // Red
//!     ColorVertex { position: [1.0, 0.0, 0.0], color: [0.0, 1.0, 0.0] }, // Green
//!     ColorVertex { position: [0.0, 1.0, 0.0], color: [0.0, 0.0, 1.0] }, // Blue
//! ];
//!
//! let points = Points::new(
//!     renderer.device(),
//!     renderer.surface_format(),
//!     renderer.camera_bind_group_layout(),
//!     vertices
//! );
//! # }
//! ```
//!
//! ## Python Usage
//!
//! ```python
//! import bovista as bv
//! import numpy as np
//!
//! viewer = bv.Viewer(800, 600)
//! viewer.initialize_with_window(handle, width, height)  # native window handle
//!
//! # Generate random point cloud
//! n_points = 10000
//! positions = np.random.randn(n_points, 1, 3).astype(np.float32) * 2.0
//! colors = np.random.rand(n_points, 1, 3).astype(np.float32)
//!
//! points = bv.Points.from_numpy(viewer, positions, colors)
//! viewer.add(points)
//! viewer.render_frame()  # drive from your toolkit's render loop
//! ```

use crate::visuals::primitives::{impl_primitives_visual, ColorVertex, Primitives};

/// Visual for rendering point clouds in 3D space.
///
/// `Points` renders a collection of colored points using GPU acceleration.
/// Each point is one pixel. For symbols with a size, see [`crate::Markers`].
///
/// # GPU Resources
///
/// - **Vertex Buffer**: Stores all point positions and colors (immutable after creation)
/// - **Render Pipeline**: Point rendering shader with depth testing
/// - **Memory**: ~24 bytes per point (position + color)
///
/// # Performance
///
/// Can efficiently render millions of points per frame on modern GPUs.
/// Rendering cost is O(n) where n is the number of visible points.
///
/// # Examples
///
/// ## Basic Usage
///
/// ```rust,no_run
/// # use bovista::{Points, Renderer, Scene};
/// # use bovista::visuals::primitives::ColorVertex;
/// # use std::sync::{Arc, Mutex};
/// # async fn example(renderer: Renderer) {
/// let vertices = vec![
///     ColorVertex { position: [0.0, 0.0, 0.0], color: [1.0, 0.0, 0.0] },
///     ColorVertex { position: [1.0, 1.0, 1.0], color: [0.0, 1.0, 0.0] },
/// ];
///
/// let points = Points::new(
///     renderer.device(),
///     renderer.surface_format(),
///     renderer.camera_bind_group_layout(),
///     vertices
/// );
///
/// let mut scene = Scene::new();
/// scene.add(Arc::new(Mutex::new(points)));
/// # }
/// ```
pub struct Points {
    inner: Primitives,
}

impl Points {
    /// Creates a new point cloud visual from vertex data.
    ///
    /// # Arguments
    ///
    /// * `device` - GPU device for creating buffers and pipelines
    /// * `surface_format` - Target surface format for rendering
    /// * `camera_bind_group_layout` - Shared camera uniform layout
    /// * `vertices` - Vector of point vertices (position + color)
    ///
    /// # Note
    ///
    /// Vertex data is uploaded to GPU immediately and cannot be modified after creation.
    /// To update points, create a new `Points` instance.
    ///
    /// # Example
    ///
    /// ```rust,no_run
    /// # use bovista::{Points, Renderer};
    /// # use bovista::visuals::primitives::ColorVertex;
    /// # async fn example(renderer: Renderer) {
    /// let vertices = vec![
    ///     ColorVertex { position: [0.0, 0.0, 0.0], color: [1.0, 1.0, 1.0] },
    ///     // ... more vertices
    /// ];
    ///
    /// let points = Points::new(
    ///     renderer.device(),
    ///     renderer.surface_format(),
    ///     renderer.camera_bind_group_layout(),
    ///     vertices
    /// );
    /// # }
    /// ```
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        vertices: Vec<ColorVertex>,
    ) -> Self {
        let topology = wgpu::PrimitiveTopology::PointList;
        let inner = Primitives::new(device, surface_format, camera_bind_group_layout, topology, &vertices, "Points");
        Self { inner }
    }

    /// Creates a test cube of colored points for demos and testing.
    ///
    /// Generates a `size × size × size` cube of points centered at the origin,
    /// spanning from -1 to +1 in each dimension. Points are colored based on
    /// their position (red = X, green = Y, blue = Z), creating a rainbow gradient.
    ///
    /// # Arguments
    ///
    /// * `size` - Number of points along each axis (total points = size³)
    ///
    /// # Examples
    ///
    /// ```rust,no_run
    /// # use bovista::{Points, Renderer};
    /// # async fn example(renderer: Renderer) {
    /// // Create 20×20×20 = 8,000 colored points
    /// let cube = Points::test_cube(
    ///     renderer.device(),
    ///     renderer.surface_format(),
    ///     renderer.camera_bind_group_layout(),
    ///     20
    /// );
    /// # }
    /// ```
    ///
    /// # Performance
    ///
    /// - `size = 10`: 1,000 points (~24 KB)
    /// - `size = 50`: 125,000 points (~3 MB)
    /// - `size = 100`: 1,000,000 points (~24 MB)
    pub fn test_cube(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        size: u32,
    ) -> Self {
        let mut vertices = Vec::new();
        let step = 2.0 / size as f32;

        for i in 0..size {
            for j in 0..size {
                for k in 0..size {
                    let x = -1.0 + i as f32 * step;
                    let y = -1.0 + j as f32 * step;
                    let z = -1.0 + k as f32 * step;

                    // Color based on position (normalized to 0-1)
                    let color = [(x + 1.0) / 2.0, (y + 1.0) / 2.0, (z + 1.0) / 2.0];

                    vertices.push(ColorVertex {
                        position: [x, y, z],
                        color,
                    });
                }
            }
        }

        Self::new(device, surface_format, camera_bind_group_layout, vertices)
    }

    pub fn set_name(&mut self, name: String) {
        self.inner.name = name;
    }
}

impl_primitives_visual!(Points);
