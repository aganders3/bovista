# JavaScript API

The `bovista` package on npm is the Rust renderer, compiled to WebAssembly, with JavaScript and TypeScript types to use it. It needs no server. [Getting Started](./getting-started.md#javascript) has a first example.

```javascript
import init, { Viewer, Image, LevelMetadata } from 'bovista';

await init();                               // once, before anything else
const viewer = await Viewer.new('canvas');  // the id of a <canvas>
```

`init` loads `bovista_bg.wasm` from next to the JavaScript. Bundlers that understand `new URL('...', import.meta.url)`, like Vite, take care of that. Otherwise, pass it the file's address. The package exports the file as `bovista/bovista_bg.wasm`.

Without a package manager, `./build_wasm.sh <directory>` in the repository makes the same files to import from there.

## Compared to Python

It's the same API with camelCase names, so the [Python API](./12-python.md) explains more than this page does. The differences:

- **Arrays are flat typed arrays.** Methods that need a shape take it as numbers after the data.
- **`Viewer.new()` is async** and takes the id of a canvas. Python makes a viewer first, and then initializes it.
- **Adding and removing visuals:** it's the visual that has the methods, `visual.addTo(viewer, viewport)` and `visual.removeFrom(viewer)`. The viewport is optional.
- **`wantedKeys()`** returns a flat `Uint32Array`, with 6 numbers per tile.
- **Only for the canvas:** there's no `prepare()`, `render_to_array()` or drawing offscreen.
- **`Custom.new()`** is async too, as browsers only say later whether a shader is right.
- **One thread:** use visuals from the thread that made them.
- **Memory:** call `free()` on what you don't need anymore, as WebAssembly memory isn't always garbage collected. A tiled visual that isn't in a viewer anymore then also gives back its GPU memory, which can be gigabytes.

## `Viewer`

```javascript
// Camera
viewer.setCameraPosition(x, y, z);
viewer.setCameraTarget(x, y, z);
viewer.setCameraUp(x, y, z);
viewer.orbitCamera(dx, dy);                // radians
viewer.panCamera(dx, dy);                  // world units
viewer.zoomCamera(delta);                  // 0.1% per unit; positive zooms out
viewer.setCameraClipPlanes(near, far);     // 0.1 and 100 if not set: nothing further away is drawn
viewer.setCameraProjectionMode(ProjectionMode.Orthographic);  // or Perspective
viewer.setCameraOrthoHeight(height);
viewer.alignCameraToSlice(cx, cy, cz, nx, ny, nz, distance);
viewer.getCameraDistance();
viewer.getCameraOrthoHeight();
viewer.getCameraProjectionMode();

// or everything at once: pass orthoHeight or fovY (degrees), and null for the other
viewer.setCamera(position, target, up, near, far, orthoHeight, fovY, mirrored, aspectRatio);

// Scene
image.addTo(viewer);
image.addTo(viewer, viewport); // in all of the canvas, or in a Uint32Array [x, y, width, height] in pixels
viewer.visualCount();
image.removeFrom(viewer);      // from all of its viewports; whether it was there
viewer.clearVisuals();

// Drawing
viewer.setBackgroundColor(r, g, b);  // 0–1
viewer.setTransparency({ type: 'peeled', layers: 4 });  // or 'weighted' or 'inOrder'; see Visual System
viewer.renderFrame();                // from requestAnimationFrame
viewer.resize(width, height);        // when the canvas changes size
viewer.takeError();                  // the GPU's first error since the last call, like 'Out of Memory', or undefined
```

## `LevelMetadata`

```javascript
const level = new LevelMetadata(
    [depth, height, width],               // voxels at this level
    [chunkD, chunkH, chunkW],             // size of a tile
    [voxelD, voxelH, voxelW],             // size of a voxel
    [translateD, translateH, translateW]  // offset
);
level.volume_size;  // and chunk_size, voxel_size, translation
```

A visual uses up the levels it's made with, so make new ones for the next.

## Images, labels and volumes

These load in tiles, and have the same constructor:

```javascript
const image = new Image(viewer, levels, maxTiles, atlasCount, atlasFormat);  // the last two are optional
```

| Class | What it draws | Its own settings |
|-------|---------------|------------------|
| `Image` | A slice | `setSliceZ`, `setSliceY`, `setSliceX`, `setSlicePlane`, `setSliceFromAngles` |
| `Labels` | A slice of a label image | the same, and `setLabelSeed`, `setLabelTable` |
| `Volume` | A ray-marched volume | `setRendering`: see [below](#what-a-volume-looks-like) |
| `LabelVolume` | Surfaces of labels | `setLabelSeed`, `setLabelTable` |

All of them have:

```javascript
image.setContrast(min, max);          // 0–1 or the data's units, depending on the atlas format
image.setColormap(rgba);              // Uint8Array of 1024 (256 colors); an empty one for grayscale; no other size
image.setDisplayColors(true);         // the colormap has display (sRGB) values, not linear light
image.setInterpolation(true);         // blend neighboring voxels; labels never do
image.setOpacity(opacity);
image.setBlendMode(BlendMode.Additive);
image.setTransform(matrix);           // Float32Array of 16, row-major
image.setClipRegion(region);          // only show what's in a ClipRegion; clearClipRegion() for everything
image.setLodBias(bias);               // higher for finer levels
image.setDesiredTimepoint(t);
image.setPrefetch(lookahead, tCount); // also load the next timepoints, of so many in all
image.setMaxBytesPerFrame(n);         // uploads; 32 MB if not set
image.getStats();                     // [loaded, visible] tiles
image.pendingCount();                 // tiles to upload; if not 0, draw another frame
```

A `ClipRegion` is a convex shape, which can be open to infinity. Visuals can share one. It's in world space, unless it's set with `setClipRegion(region, 'data')`, which has it move along with the visual. See [Visual System](./04-visuals.md#cutting).

```javascript
ClipRegion.planes(planes);                             // Float32Array, 6 per plane: a position and a normal, whose side is inside; up to 32
ClipRegion.slab(position, normal, thickness);          // a thick slice
ClipRegion.box([0, 0, 0], [100, 50, 20]);              // two opposite corners
ClipRegion.sphere(center, radius);
ClipRegion.mesh(vertices, faces);                      // Float32Array and Uint32Array, 3 per vertex and triangle; closed and convex
region.intersect(other);                               // what's in both
region.transformed(matrix);                            // from the data to the world, for the transform of a visual
region.contains([x, y, z]);
```

Volumes also have `setRelativeStepSize(step)`, where larger is faster and coarser, from 0.05. `Image` and `Labels` have `setDebugMode(true)`, which tints tiles by level.

### What a volume looks like

It's one of these. All but `type` is optional, and the [Python page](./12-python.md#volume) says what each setting does.

```javascript
volume.setRendering({ type: 'translucent', densityScale, earlyExitAlpha, debug });  // debug: 'lodTint', 'atlas' or 'steps'
volume.setRendering({ type: 'mip', attenuation, colormapAlpha });                   // the default
volume.setRendering({ type: 'minip', colormapAlpha });
volume.setRendering({ type: 'average', colormapAlpha });
volume.setRendering({ type: 'iso', threshold, color });  // color: [red, green, blue], 'colormap' or 'colormapAlpha'
```

Tiles stay loaded when it changes. It's set as a whole, and a setting that its `type` doesn't have is an error. In TypeScript, it's the `VolumeRendering` type.

### Tile loading

Each frame, a visual publishes the tiles it wants. Look at that list, get them, and push them back. Tiles that aren't needed anymore just leave the list.

```javascript
const loading = new Set();

function loadTiles() {
    const wanted = image.wantedKeys();  // [lod, t, z, y, x, priority, ...], most urgent first
    for (let i = 0; i < wanted.length; i += 6) {
        const [lod, t, z, y, x] = wanted.slice(i, i + 5);
        const key = `${lod}_${t}_${z}_${y}_${x}`;
        if (loading.has(key)) continue;
        loading.add(key);
        fetchTile(lod, t, z, y, x)  // yours
            .then(({ data, shape: [d, h, w] }) => image.setChunkData(lod, t, z, y, x, data, d, h, w))
            .catch((error) => {
                console.error(`Tile ${key} failed:`, error);
                return new Promise((resolve) => setTimeout(resolve, 5000));  // before it's tried again
            })
            .finally(() => loading.delete(key));
    }
}

function frame() {
    loadTiles();
    viewer.renderFrame();
    requestAnimationFrame(frame);
}
requestAnimationFrame(frame);
```

After the tile's key come the data and its shape. Colors also need their number of channels, 3 or 4, after that. Which data a visual takes depends on its atlas format:

| Data | Atlas formats |
|------|---------------|
| `Uint8Array` | `r16float`, `r8unorm`, and those of labels |
| `Uint16Array` | `r16float`, `r16unorm`, `r32float`, those of labels, and `r8unorm`, rounded |
| `Uint32Array` | those of labels: `r8uint`, `r16uint` and `r32uint` |
| `Float32Array` | `r16float`, `r32float`, and `r16unorm` and `r8unorm`, rounded |
| `Uint8Array` of colors | `rgba8unorm` |
| `Float32Array` of colors | `rgba16float` |

Other types are converted if that keeps every value: any integers for labels, and `Int8Array`, `Int16Array` and `Float16Array` to `Float32Array` for the rest. A `Uint8ClampedArray` is the same as a `Uint8Array`. Others, such as `Float64Array`, are an error.

[Atlas formats](./12-python.md#atlas-formats) has more about them. It's an error if a tile's length doesn't match its shape, or if a label doesn't fit in the format.

## Geometry

Colors are 0–1. All but `Points` and `Lines` have an alpha, and `setTransform`, `setOpacity`, `setBlendMode`, `setClipRegion` and `setScreenSpace(true)`, which takes positions as pixels from the top left, where clip regions in world space have no effect. Their data can be replaced at any time with `setData`. The arrays are `Float32Array`, except as noted.

```javascript
const points = new Points(viewer, positions, colors);     // 3 numbers per point in both
Points.testCube(viewer, size);

const lines = new Lines(viewer, positions, colors);       // the same, with 2 points per line
Lines.axisHelper(viewer, length);
Lines.testCube(viewer);

const markers = new Markers(viewer);
markers.setData(centers, sizes, faceColors, edgeColors, edgeWidths, symbols);  // Uint32Array of symbols
Markers.symbols();                                        // their names, in that order
markers.setSizeLimits(min, max);                          // pixels
markers.setAntialias(pixels);
markers.setSpherical(true);                               // light them, and let them intersect, as spheres

const segments = new Segments(viewer);
segments.setData(starts, ends, startColors, endColors);
segments.setWidth(pixels);

const mesh = new Mesh(viewer);
mesh.setData(vertices, faces, colors, normals, uvs);      // Uint32Array of faces; the last two are optional
mesh.setLight(direction);                                 // towards the light; nothing for flat colors
mesh.setTexture(rgba, width, height);                     // Uint8Array

const sprites = new Sprites(viewer);                      // such as text, from a texture
sprites.setTexture(rgba, width, height);                  // premultiplied alpha
sprites.setData(anchors, rects, uvs, colors, rotations);
```

## Your own shaders

`Custom` draws vertices with a WGSL shader, which [has to have the same](./12-python.md#custom) as in Python. The promise fails if it doesn't compile, or doesn't match the layout.

```javascript
const layout = new VertexBufferLayout(12, [[0, 'Float32x3', 0]]);  // bytes per vertex; location, format and offset of each input
const vertices = new Float32Array([0, 0, 0, 1, 0, 0, 0, 1, 0]);
const custom = await Custom.new(viewer, shader, new Uint8Array(vertices.buffer), layout, 'triangle_list');
custom.addTo(viewer);
```

## Browsers

The page has to come from `https` or `localhost`, and the browser needs WebGPU:

- **Chrome and Edge:** 113 or later
- **Safari:** 26 or later
- **Firefox:** on some systems, and not tested yet

[webgpureport.org](https://webgpureport.org/) shows whether yours has it. There's no fallback to WebGL.
