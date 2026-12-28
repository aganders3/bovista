# Visual System

Bovista renders all 3D content through one interface: the `Visual` trait, which defines the rendering lifecycle plus common handling of transforms, visibility, and naming.

## The Visual Trait

```rust
pub trait Visual: Send {
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue);
    fn render(&self, render_pass: &mut RenderPass);

    fn set_transform(&mut self, transform: Transform);
    fn transform(&self) -> &Transform;

    fn is_visible(&self) -> bool;
    fn set_visible(&mut self, visible: bool);

    fn name(&self) -> &str;
}
```

The **prepare** phase updates GPU resources (buffers, uniforms) before the frame. The **render** phase emits draw commands into the active render pass.

Visuals are drawn in the order they were added, with one exception. Translucent and average volumes fill space, so other visuals can be inside them. With `Normal` or `Additive` blending, they are moved to after the visuals that write depth, and only the part of the volume in front of those covers them. The same goes for a MIP with `Normal` blending and `colormap_alpha`, which makes it as opaque as its colormap says. Visuals that don't write depth, such as those with a `...NoDepth` blend mode, keep their place, and nothing is moved past them. A visual says which kind it is with `Visual::depth_use`.

## Built-in Visual Types

| Visual | Description |
|--------|-------------|
| `Points` | Colored point cloud; vertices uploaded once at construction |
| `Markers` | Symbols with a size, border and color each |
| `Segments` | Antialiased lines with a width in pixels |
| `Mesh` | Triangles with optional lighting and texture |
| `Sprites` | Pieces of a texture with a fixed size on screen, like labels |
| `Lines` | Line segments and wireframes; same pattern as points |
| `Image` | Arbitrary-orientation slice plane through a 3D volume; virtual texture streaming |
| `Volume` | Ray marching through a volume; same streaming back-end as `Image` |
| `LabelVolume` | The surface of a 3D segmentation, colored per label |
| `Custom` | User-supplied WGSL shader; Bovista provides the camera bind group and depth buffer |

What a `Volume` looks like is a `VolumeRendering`: `Translucent`, `Mip`, `Minip`, `Average` or `Iso`. Each has only the settings that apply to it, and `Volume::set_rendering` switches between them without loading tiles again. `Image` and the volume visuals share the virtual texture system; see [Virtual Textures](./virtual-textures.md).

## Adding a New Visual Type

Implement the `Visual` trait for your struct, constructing it with a `wgpu::Device` reference from `viewer.renderer()`. `bovista-core/src/visuals/points.rs` and `bovista-core/src/visuals/lines.rs` are the simplest examples; `bovista-core/src/visuals/image.rs` shows per-frame GPU updates. All visuals share the camera bind group (`@group(0)`), which `Renderer` sets once per frame before iterating the scene.
