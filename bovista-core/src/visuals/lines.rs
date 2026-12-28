use crate::renderer::Renderer;
use crate::visuals::primitives::{wrap_primitives, ColorVertex, Primitives};

/// Visual for rendering lines
pub struct Lines {
    inner: Primitives,
}

impl Lines {
    /// Create a new Lines from vertex pairs
    /// Each pair of vertices defines a line segment
    pub fn new(renderer: &Renderer, vertices: Vec<ColorVertex>) -> Self {
        Self { inner: Primitives::colored(renderer, "Lines", wgpu::PrimitiveTopology::LineList, &vertices) }
    }

    /// Create a test wireframe cube
    pub fn test_cube(renderer: &Renderer) -> Self {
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

        let vertices = edges
            .iter()
            .flat_map(|&(start, end)| [corners[start], corners[end]])
            .map(|position| ColorVertex { position, color })
            .collect();

        Self::new(renderer, vertices)
    }

    /// Create a 3D axis helper (XYZ axes)
    pub fn axis_helper(renderer: &Renderer, length: f32) -> Self {
        // X is red, Y green and Z blue
        let vertices = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
            .into_iter()
            .flat_map(|color| {
                [0.0, length].map(|distance| ColorVertex { position: color.map(|v| v * distance), color })
            })
            .collect();
        Self::new(renderer, vertices)
    }
}

wrap_primitives!(Lines);
