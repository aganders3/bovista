# bovista

A WebGPU renderer for large volumes, images and annotations, compiled to WebAssembly. Data loads
in tiles, at the resolution that's needed, so it can be much larger than the GPU's memory.

```sh
npm install bovista@alpha
```

```js
import init, { Viewer, Points } from 'bovista';

await init(); // loads the WebAssembly
const viewer = await Viewer.new('canvas'); // the id of a <canvas>
// add visuals, then draw each frame
viewer.renderFrame();
```

It needs a browser with WebGPU, and a page from `https` or `localhost`. Bundlers that understand
`new URL('...', import.meta.url)`, like Vite, find the WebAssembly by themselves. Otherwise, pass
its address to `init`. It's exported as `bovista/bovista_bg.wasm`.

The [guide](https://aganders3.github.io/bovista/13-wasm.html) has the API, with
[live examples](https://aganders3.github.io/bovista/examples/live/).

This is an early release: expect the API to change.
