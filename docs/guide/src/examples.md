# Examples

Two browser demos run bovista live against remote OME-Zarr datasets. Each demo's README — alongside its JavaScript, Python, and native Rust source — covers setup and the loader pattern.

## Slice Renderer

An arbitrary-orientation cross-section through a volume.

<div class="live-demo-container">
<iframe src="examples/live/slice_renderer/web/" title="Slice Renderer — live demo"></iframe>
<div class="live-demo-links">
<a href="https://github.com/aganders3/bovista/tree/main/examples/slice_renderer">Source &amp; README →</a>
</div>
</div>

## Volume Renderer

Direct volume rendering with selectable projection modes — DVR, MIP, MinIP, average, and isosurface.

<div class="live-demo-container">
<iframe src="examples/live/volume_renderer/web/" title="Volume Renderer — live demo"></iframe>
<div class="live-demo-links">
<a href="https://github.com/aganders3/bovista/tree/main/examples/volume_renderer">Source &amp; README →</a>
</div>
</div>

## More

- [`labels_viewer`](https://github.com/aganders3/bovista/tree/main/examples/labels_viewer), in Python: label images as slices and as surfaces
- [`remote_volume_renderer`](https://github.com/aganders3/bovista/tree/main/examples/remote_volume_renderer), in Rust: draws without a window, and streams the frames to a browser as video

The [examples' README](https://github.com/aganders3/bovista/tree/main/examples) has how to run all of them, their options, and the datasets.
