# bovista

A WebGPU renderer for large volumes, images and annotations, in native apps and browsers. Data
loads in tiles, at the resolution that's needed, so it can be much larger than the GPU's memory.

- Slices in any orientation, and volumes as direct rendering, maximum, minimum, average or isosurface
- Label images, points, markers, lines, meshes and text sprites
- You load the data: the renderer says which tiles it wants, and you hand them over

```rust,ignore
use bovista::{scene::share, visual::CameraInfo, Camera, Renderer, Scene};

let renderer = Renderer::new(device, queue, surface_format).await;
let mut scene = Scene::new();
let visual = share(visual); // keep a clone to change it later
scene.add(visual.clone());

// each frame
renderer.update_camera(&camera);
scene.prepare(renderer.device(), renderer.queue(), &CameraInfo::new(&camera, width, height));
renderer.render(&scene, &color_view, &depth_view, wgpu::Color::BLACK);
```

It uses [wgpu](https://wgpu.rs) 26, and your app has to use the same version. The
[guide](https://aganders3.github.io/bovista/) explains how it works, and the
[examples](https://github.com/aganders3/bovista/tree/main/examples) are complete apps. The same
renderer is on PyPI and npm, also as `bovista`.

This is an early release: expect the API to change.

If you let wgpu use OpenGL, some visuals draw wrongly on NVIDIA GPUs in Linux, where it gets an
OpenGL 3.3 context. This repository's `Cargo.toml` has a patch of `wgpu-hal` that avoids it,
which Cargo doesn't apply for those who depend on the crate. Copy it to yours if you need it.
