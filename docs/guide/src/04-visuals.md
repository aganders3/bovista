# Visual System

Everything that Bovista draws is a visual. What visuals have in common is in a few traits, and the `Visual` trait is what a scene needs to draw them.

## The Visual Trait

```rust,ignore
pub trait Visual: MaybeSendSync {  // Send + Sync, except in browsers
    fn base(&self) -> &Base;  // whether it's visible, and its name
    fn base_mut(&mut self) -> &mut Base;
    fn prepare(&mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera_info: &CameraInfo);
    fn render(&self, render_pass: &mut RenderPass);

    // these have defaults
    fn stop_loading(&mut self);  // when hidden or removed
    fn depth_use(&self) -> DepthUse;
    fn is_visible(&self) -> bool;
    fn set_visible(&mut self, visible: bool);
    fn name(&self) -> &str;
    fn set_name(&mut self, name: String);
}
```

`prepare` runs before each frame. It updates buffers and textures, and for tiled visuals, chooses resolutions and publishes the tiles they want. `render` then adds draw calls to the render pass.

The others are for what only some visuals have:

| Trait | Methods for | Visuals |
|-------|-------------|---------|
| `Styled` | Transform, opacity, blend mode, clip region | All but `Points`, `Lines` and `Custom` |
| `Tiled` | Loading tiles, contrast, colormap, level of detail, timepoints | `Image`, `Labels`, `Volume`, `LabelVolume` |
| `Sliced` | The slice plane | `Image`, `Labels` |
| `LabelColors` | The colors of IDs | `Labels`, `LabelVolume` |
| `Geometry` | Positions in pixels | `Markers`, `Segments`, `Mesh`, `Sprites` |

`bovista::prelude` has all of them.

## Order, blending and depth

| Blend mode | Mixes by | Depth |
|------------|----------|-------|
| `Normal` | Opacity | Hides what's behind it, and is hidden by what's in front |
| `Opaque` | Replacing | The same |
| `Additive` | Adding, so the order doesn't matter | Is hidden by what's in front, but hides nothing |
| `NormalNoDepth`, `OpaqueNoDepth`, `AdditiveNoDepth` | As above | None: strictly in order |
| `Minimum`, `Multiplicative` | The lowest value, or the product, of each channel | None: strictly in order |

Visuals are drawn in the order they were added, with one exception. Translucent and average volumes fill space, so other visuals can be inside them. With `Normal` or `Additive` blending, they are moved to after the visuals that write depth, and only the part of the volume in front of those covers them. The same goes for a MIP with `Normal` blending and `colormap_alpha`, which makes it as opaque as its colormap says. Visuals that don't write depth, such as those with a `...NoDepth` blend mode, keep their place, and nothing is moved past them. A visual says which kind it is with `Visual::depth_use`.

## Cutting

`Styled::set_clip_region` shows only the part of a visual that's inside a `ClipRegion`. That's any convex shape, which can be open to infinity:

| | Inside |
|--|--|
| `planes` | What's in front of up to 32 planes |
| `slab` | What's between two parallel planes |
| `cuboid` | A box along the axes |
| `sphere` | A sphere, made of triangles |
| `mesh` | Any other closed convex mesh |
| `a.intersect(&b)` | What's in both |

The region is in one of two spaces:

| | `ClipSpace::World` | `ClipSpace::Data` |
|--|--|--|
| If the visual's transform changes | The region stays, and the visual moves through it | It moves along with the visual |
| Geometry in screen space | Not cut, as it isn't in the world | Cut too |

A visual has one region. To combine one in its data with one in the world, take the first to world space with `transformed`, and again whenever the visual moves.

Tiles outside of the region aren't loaded. Markers and sprites aren't cut, but shown or hidden as a whole, by their position.

Shaders test up to 32 planes one by one. The surface of a region with more faces is drawn to a texture first, with where each pixel's ray enters and leaves it, so how many there are makes next to no difference to the speed. That takes 8 bytes per pixel for each visual that has such a region. The texture is only drawn again if the camera, region or viewport changes, or the transform of a visual with a region in its data. Regions with more than 32 faces have to be closed.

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

What a `Volume` looks like is a `VolumeRendering`: `Translucent`, `Mip`, `Minip`, `Average` or `Iso`. Each has only the settings that apply to it, and `Volume::set_rendering` switches between them without loading tiles again. The camera can be inside a volume. `Image`, `Labels` and the volume visuals share the virtual texture system; see [Virtual Textures](./virtual-textures.md).

## Adding a New Visual Type

For a single shader, `Custom` may be enough. Otherwise, implement the `Visual` trait in Rust, with a `Base` in your struct. Implement `Styled` too, with a `Style`, if it has a transform, opacity or blend mode. A scene takes shared visuals: `scene.add(share(visual))`, with `share` from `bovista::scene`. A `Renderer` has the device, surface format and camera bind group layout to make its pipeline with. `bovista-core/src/visuals/primitives.rs`, which `Points`, `Lines` and `Custom` share, is the simplest example; `bovista-core/src/visuals/image.rs` shows per-frame GPU updates. All visuals share the camera bind group (`@group(0)`), which `Renderer` sets once per frame before iterating the scene.
