# Visual System

Bovista renders all 3D content through one interface: the `Visual` trait, which defines the rendering lifecycle plus common handling of transforms, visibility, and naming.

## The Visual Trait

```rust,ignore
pub trait Visual: Any {  // and Send + Sync, except in browsers
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo);
    fn render(&self, render_pass: &mut RenderPass);

    fn set_transform(&mut self, transform: Transform);
    fn transform(&self) -> &Transform;
    fn is_visible(&self) -> bool;
    fn set_visible(&mut self, visible: bool);

    // these have defaults
    fn name(&self) -> &str;
    fn stop_loading(&mut self);  // when hidden or removed
    fn set_blend_mode(&mut self, mode: BlendMode);
    fn blend_mode(&self) -> BlendMode;
    fn depth_use(&self) -> DepthUse;
    fn set_opacity(&mut self, opacity: f32);
    fn opacity(&self) -> f32;
}
```

`prepare` runs before each frame. It updates buffers and textures, and for tiled visuals, chooses resolutions and publishes the tiles they want. `render` then adds draw calls to the render pass.

## Order, blending and depth

| Blend mode | Mixes by | Depth |
|------------|----------|-------|
| `Normal` | Opacity | Hides what's behind it, and is hidden by what's in front |
| `Opaque` | Replacing | The same |
| `Additive` | Adding, so the order doesn't matter | Is hidden by what's in front, but hides nothing |
| `NormalNoDepth`, `OpaqueNoDepth`, `AdditiveNoDepth` | As above | None: strictly in order |
| `Minimum`, `Multiplicative` | The lowest value, or the product, of each channel | None: strictly in order |

Visuals are drawn in the order they were added, with one exception. Translucent and average volumes fill space, so other visuals can be inside them. With `Normal` or `Additive` blending, they are moved to after the visuals that write depth, and only the part of the volume in front of those covers them. The same goes for a MIP with `Normal` blending and `colormap_alpha`, which makes it as opaque as its colormap says. Visuals that don't write depth, such as those with a `...NoDepth` blend mode, keep their place, and nothing is moved past them. A visual says which kind it is with `Visual::depth_use`.

## Built-in Visual Types

| Visual | Description |
|--------|-------------|
| `Points` | Colored point cloud; vertices uploaded once at construction |
| `Lines` | Line segments and wireframes, one pixel wide; same pattern as points |
| `Markers` | Symbols with a size, border and color each |
| `Segments` | Antialiased lines with a width in pixels |
| `Mesh` | Triangles with optional lighting and texture |
| `Sprites` | Pieces of a texture with a fixed size on screen, like labels |
| `Image` | Arbitrary-orientation slice plane through a 3D volume; virtual texture streaming |
| `Labels` | Slice of a label image, with a color for each ID; the same as `Image` otherwise |
| `Volume` | Ray marching through a volume; same streaming back-end as `Image` |
| `LabelVolume` | The surfaces of a label image in 3D, with a color for each ID |
| `Custom` | User-supplied WGSL shader; Bovista provides the camera bind group and depth buffer |

What a `Volume` looks like is a `VolumeRendering`: `Translucent`, `Mip`, `Minip`, `Average` or `Iso`. Each has only the settings that apply to it, and `Volume::set_rendering` switches between them without loading tiles again. `Image`, `Labels` and the volume visuals share the virtual texture system; see [Virtual Textures](./virtual-textures.md).

## Adding a New Visual Type

For a single shader, `Custom` may be enough, from Rust or Python. Otherwise, implement the `Visual` trait in Rust. Construct your struct with what `Renderer::device()`, `surface_format()` and `camera_bind_group_layout()` return. `bovista-core/src/visuals/primitives.rs`, which `Points` and `Lines` share, is the simplest example; `bovista-core/src/visuals/image.rs` shows per-frame GPU updates. All visuals share the camera bind group (`@group(0)`), which `Renderer` sets once per frame before iterating the scene.
