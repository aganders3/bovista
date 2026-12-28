# bovista

A WebGPU renderer for large volumes, images and annotations. Data loads in tiles, at the
resolution that's needed, so it can be much larger than the GPU's memory.

```sh
pip install bovista
```

It draws in a window of your toolkit, such as Qt, on macOS and Windows so far
([Linux is planned](https://github.com/aganders3/bovista/issues/53)). Or it draws offscreen, to a
NumPy array:

```python
import bovista as bv
import numpy as np

viewer = bv.Viewer(400, 300)
viewer.initialize_offscreen(400, 300)

positions = np.random.uniform(-1, 1, (1000, 1, 3)).astype(np.float32)
colors = np.random.uniform(0, 1, (1000, 1, 3)).astype(np.float32)
viewer.add(bv.Points.from_numpy(viewer, positions, colors))

image = viewer.render_to_array()  # (300, 400, 4), uint8
```

The [guide](https://aganders3.github.io/bovista/12-python.html) has the whole API. To see your
data without writing code, try
[napari-bovista](https://github.com/aganders3/bovista/tree/main/napari-bovista), which shows
[napari](https://napari.org) in a browser with this renderer.

This is an early release: expect the API to change.
