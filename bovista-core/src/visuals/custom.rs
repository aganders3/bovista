use crate::renderer::Renderer;
use crate::visual::VertexBufferLayout;
use crate::visuals::primitives::{wrap_primitives, Primitives};

/// A custom visual that allows users to provide their own WGSL shader
///
/// # Example
///
/// ```ignore
/// let shader = r#"
///     struct Uniforms {
///         view_proj: mat4x4<f32>,
///     }
///
///     @group(0) @binding(0)
///     var<uniform> uniforms: Uniforms;
///
///     struct VertexInput {
///         @location(0) position: vec3<f32>,
///         @location(1) color: vec4<f32>,
///     }
///
///     struct VertexOutput {
///         @builtin(position) clip_position: vec4<f32>,
///         @location(0) color: vec4<f32>,
///     }
///
///     @vertex
///     fn vs_main(input: VertexInput) -> VertexOutput {
///         var output: VertexOutput;
///         output.clip_position = uniforms.view_proj * vec4<f32>(input.position, 1.0);
///         output.color = input.color;
///         return output;
///     }
///
///     @fragment
///     fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
///         return input.color;
///     }
/// "#;
///
/// let visual = Custom::new(
///     &renderer,
///     shader,
///     vertex_data,
///     vertex_layout,
///     wgpu::PrimitiveTopology::TriangleList,
/// );
/// ```
///
/// # Shader Requirements
///
/// Your shader MUST:
/// - Have a camera uniform at `@group(0) @binding(0)` with structure:
///   ```wgsl
///   struct Uniforms {
///       view_proj: mat4x4<f32>,
///   }
///   ```
/// - Have a vertex entry point named `vs_main`
/// - Have a fragment entry point named `fs_main`
/// - Match the vertex layout you provide
///
/// # Cross-Platform Support
///
/// Custom shaders work on **both native and WebAssembly/browser** targets!
/// WGSL compilation happens at runtime via the WebGPU API, so your custom
/// shaders will work in the browser just as well as native applications.
pub struct Custom {
    inner: Primitives,
}

impl Custom {
    /// Create a new custom visual with a user-provided WGSL shader
    ///
    /// # Arguments
    ///
    /// * `shader_source` - WGSL shader source code as a string
    /// * `vertex_data` - Raw vertex data as bytes
    /// * `vertex_layout` - Description of the vertex buffer layout
    /// * `topology` - Primitive topology (PointList, LineList, TriangleList, etc.)
    pub fn new(
        renderer: &Renderer,
        shader_source: &str,
        vertex_data: &[u8],
        vertex_layout: VertexBufferLayout,
        topology: wgpu::PrimitiveTopology,
    ) -> Self {
        Self {
            inner: Primitives::new(
                renderer, "Custom Visual", shader_source, vertex_data, vertex_layout.to_wgpu(), topology,
                wgpu::BlendState::ALPHA_BLENDING,
            ),
        }
    }
}

wrap_primitives!(Custom);

/// The topology with this name in the Python and JavaScript packages. WebGPU's names, with
/// hyphens, will do too.
pub fn topology(name: &str) -> Result<wgpu::PrimitiveTopology, String> {
    match name.to_lowercase().replace('-', "_").as_str() {
        "point_list" => Ok(wgpu::PrimitiveTopology::PointList),
        "line_list" => Ok(wgpu::PrimitiveTopology::LineList),
        "line_strip" => Ok(wgpu::PrimitiveTopology::LineStrip),
        "triangle_list" => Ok(wgpu::PrimitiveTopology::TriangleList),
        "triangle_strip" => Ok(wgpu::PrimitiveTopology::TriangleStrip),
        _ => Err(format!(
            "topology must be 'point_list', 'line_list', 'line_strip', 'triangle_list' or 'triangle_strip', not '{name}'"
        )),
    }
}
