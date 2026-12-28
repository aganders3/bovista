use crate::visuals::primitives::{impl_primitives_visual, ColorVertex, Primitives};

/// Visual for rendering lines
pub struct Lines {
    inner: Primitives,
}

impl Lines {
    /// Create a new Lines from vertex pairs
    /// Each pair of vertices defines a line segment
    pub fn new(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        vertices: Vec<ColorVertex>,
    ) -> Self {
        let topology = wgpu::PrimitiveTopology::LineList;
        let inner = Primitives::new(device, surface_format, camera_bind_group_layout, topology, &vertices, "Lines");
        Self { inner }
    }

    /// Create a test wireframe cube
    pub fn test_cube(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let color = [1.0, 1.0, 1.0]; // White lines

        // Define the 8 corners of a cube
        let corners = [
            [-1.0, -1.0, -1.0], // 0
            [1.0, -1.0, -1.0],  // 1
            [1.0, 1.0, -1.0],   // 2
            [-1.0, 1.0, -1.0],  // 3
            [-1.0, -1.0, 1.0],  // 4
            [1.0, -1.0, 1.0],   // 5
            [1.0, 1.0, 1.0],    // 6
            [-1.0, 1.0, 1.0],   // 7
        ];

        // Define the 12 edges of a cube (as pairs of corner indices)
        let edges = [
            (0, 1), (1, 2), (2, 3), (3, 0), // Bottom face
            (4, 5), (5, 6), (6, 7), (7, 4), // Top face
            (0, 4), (1, 5), (2, 6), (3, 7), // Vertical edges
        ];

        let mut vertices = Vec::new();
        for (start, end) in edges.iter() {
            vertices.push(ColorVertex {
                position: corners[*start],
                color,
            });
            vertices.push(ColorVertex {
                position: corners[*end],
                color,
            });
        }

        Self::new(device, surface_format, camera_bind_group_layout, vertices)
    }

    /// Create a 3D axis helper (XYZ axes)
    pub fn axis_helper(
        device: &wgpu::Device,
        surface_format: wgpu::TextureFormat,
        camera_bind_group_layout: &wgpu::BindGroupLayout,
        length: f32,
    ) -> Self {
        let vertices = vec![
            // X axis (red)
            ColorVertex {
                position: [0.0, 0.0, 0.0],
                color: [1.0, 0.0, 0.0],
            },
            ColorVertex {
                position: [length, 0.0, 0.0],
                color: [1.0, 0.0, 0.0],
            },
            // Y axis (green)
            ColorVertex {
                position: [0.0, 0.0, 0.0],
                color: [0.0, 1.0, 0.0],
            },
            ColorVertex {
                position: [0.0, length, 0.0],
                color: [0.0, 1.0, 0.0],
            },
            // Z axis (blue)
            ColorVertex {
                position: [0.0, 0.0, 0.0],
                color: [0.0, 0.0, 1.0],
            },
            ColorVertex {
                position: [0.0, 0.0, length],
                color: [0.0, 0.0, 1.0],
            },
        ];

        Self::new(device, surface_format, camera_bind_group_layout, vertices)
    }

    pub fn set_name(&mut self, name: String) {
        self.inner.name = name;
    }
}

impl_primitives_visual!(Lines);
