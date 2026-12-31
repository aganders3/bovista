// Whether what JavaScript passes on gets to the screen, and mistakes are errors. See run.mjs.
// How it's drawn is tested in Rust.
import init, {
  ClipRegion, Custom, Image, LabelVolume, Labels, LevelMetadata, Lines, Markers, Mesh, Points, ProjectionMode, Segments, Sprites,
  VertexBufferLayout, Viewer, Volume,
} from '/pkg/bovista.js';

const SIZE = 64;
const CENTER = [SIZE / 2, SIZE / 2];
const BLACK = [0, 0, 0];
const WHITE = [255, 255, 255];
const RED = [255, 0, 0];

let viewer;
const errorsOfGPU = [];

// ── Helpers ─────────────────────────────────────────────────────────────────

function equal(actual, expected, what = '') {
  const [a, b] = [JSON.stringify(actual), JSON.stringify(expected)];
  if (a !== b) throw new Error(`${what} is ${a}, not ${b}`);
}

function fails(action, what) {
  try {
    action();
  } catch (error) {
    if (error instanceof WebAssembly.RuntimeError) throw new Error(`${what} is a crash: ${error}`);
    if (!(error instanceof Error)) throw new Error(`${what} isn't an Error, but ${error}`);
    return;
  }
  throw new Error(`${what} is no error`);
}

// It draws in this instead of the canvas, whose own texture belongs to how the browser puts
// pages together. Without a GPU, that may not work.
let device, texture;
GPUCanvasContext.prototype.configure = function ({ device: given, format }) {
  device = given;
  texture?.destroy();
  const { width, height } = this.canvas;
  texture = device.createTexture({ size: [width, height], format, usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC });
};
GPUCanvasContext.prototype.getCurrentTexture = () => texture;

/** Draws, and gives what's at a place as [red, green, blue]. */
async function draw() {
  viewer.renderFrame();
  const bytesPerRow = 256; // at least, and what 64 pixels take
  const { width, height, format } = texture;
  const buffer = device.createBuffer({ size: bytesPerRow * height, usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ });
  const encoder = device.createCommandEncoder();
  encoder.copyTextureToBuffer({ texture }, { buffer, bytesPerRow }, [width, height]);
  device.queue.submit([encoder.finish()]);
  await buffer.mapAsync(GPUMapMode.READ);
  const pixels = new Uint8Array(buffer.getMappedRange());
  return ([x, y]) => {
    const color = [...pixels.slice(y * bytesPerRow + 4 * x, y * bytesPerRow + 4 * x + 3)];
    return format.startsWith('bgra') ? color.reverse() : color;
  };
}
const colorAt = async (place) => (await draw())(place);

/** The brightest red around the center, for what's one pixel wide. */
async function nearCenter() {
  const places = [31, 32, 33].flatMap((x) => [31, 32, 33].map((y) => [x, y]));
  const picture = await draw();
  return Math.max(...places.map((place) => picture(place)[0]));
}

const makeLevels = () => [
  new LevelMetadata([32, 32, 32], [16, 16, 16], [1, 1, 1], [0, 0, 0]),
  new LevelMetadata([16, 16, 16], [16, 16, 16], [2, 2, 2], [0, 0, 0]),
];

/** Gives it the tiles it wants until it has them all. */
function fill(visual, push) {
  for (let i = 0; i < 100; i++) {
    viewer.renderFrame();
    const wanted = visual.wantedKeys();
    if (!wanted.length && !visual.pendingCount()) return;
    for (let k = 0; k < wanted.length; k += 6) push(...wanted.slice(k, k + 5));
  }
  throw new Error('It always wants more');
}

const fillWith = (visual, value) => {
  const data = new Uint8Array(16 ** 3).fill(value);
  fill(visual, (...key) => visual.setChunkData(...key, data, 16, 16, 16));
};

// ── Tests ───────────────────────────────────────────────────────────────────

const tests = {};

for (const Class of [Image, Volume]) {
  tests[`${Class.name} draws its tiles`] = async () => {
    const visual = new Class(viewer, makeLevels(), 50);
    visual.addTo(viewer);
    fillWith(visual, 255);
    equal(await colorAt(CENTER), WHITE, 'the center');
    equal(await colorAt([2, 2]), BLACK, 'the corner');
    const red = new Uint8Array(1024).map((_, i) => (i % 4 === 0 || i % 4 === 3 ? 255 : 0));
    visual.setColormap(red);
    equal(await colorAt(CENTER), RED, 'with a colormap, the center');
    visual.setOpacity(0);
    equal(await colorAt(CENTER), BLACK, 'without opacity, the center');
  };
}

const TETRAHEDRON = new Float32Array([0, 0, 0, 40, 0, 0, 0, 40, 0, 0, 0, 40]);
const FACES = new Uint32Array([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 3]);

for (const Class of [Image, Volume]) {
  tests[`${Class.name} is cut by regions`] = async () => {
    const visual = new Class(viewer, makeLevels(), 50);
    visual.addTo(viewer);
    fillWith(visual, 255);
    for (const [region, shown, hidden] of [
      [ClipRegion.box([0, 0, 0], [12, 32, 32]), [26, 32], [44, 32]],
      [ClipRegion.slab([8, 16, 16], [1, 0, 0], 8), [24, 32], [44, 32]],
      [ClipRegion.sphere([16, 16, 16], 8), [32, 32], [44, 32]],
      [ClipRegion.mesh(TETRAHEDRON, FACES), [20, 44], [44, 20]],
      [ClipRegion.planes([12, 0, 0, -2, 0, 0]), [26, 32], [44, 32]],
      [ClipRegion.sphere([16, 16, 16], 8).intersect(ClipRegion.planes([16, 0, 0, -1, 0, 0])), [28, 32], [36, 32]],
    ]) {
      visual.setClipRegion(region);
      equal(await colorAt(shown), WHITE, 'the inside');
      equal(await colorAt(hidden), BLACK, 'the outside');
      visual.clearClipRegion();
      equal(await colorAt(hidden), WHITE, 'without a region, the outside');
    }
  };
}

tests['clip regions can move with the data'] = async () => {
  const visual = new Volume(viewer, makeLevels(), 50);
  visual.addTo(viewer);
  fillWith(visual, 255);
  const region = ClipRegion.planes([16, 0, 0, 1, 0, 0]);
  const moved = [1, 0, 0, 8, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1];
  visual.setTransform(moved);
  for (const [args, shown, hidden] of [
    [[region], 34, 30], [[region, 'world'], 34, 30], [[region, 'data'], 42, 38], [[region.transformed(moved)], 42, 38],
  ]) {
    visual.setClipRegion(...args);
    equal(await colorAt([shown, 32]), WHITE, 'the inside');
    equal(await colorAt([hidden, 32]), BLACK, 'the outside');
  }
  fails(() => visual.setClipRegion(region, 'elsewhere'), 'an unknown space');
};

tests['clip regions are convex and closed'] = () => {
  const region = ClipRegion.mesh(TETRAHEDRON, FACES);
  equal([region.contains([1, 1, 1]), region.contains([20, 20, 20])], [true, false], 'what is inside');
  fails(() => ClipRegion.mesh(TETRAHEDRON, FACES.slice(3)), 'an open mesh');
  fails(() => ClipRegion.box([0, 0, 0], [1, 0, 1]), 'an empty box');
  fails(() => ClipRegion.box([0, 0], [1, 1, 1]), 'a corner of two values');
  fails(() => region.contains([1]), 'a point of one value');
  fails(() => ClipRegion.planes([0, 0, 0, 1]), 'a plane of four values');
  fails(() => ClipRegion.planes([0, 0, 0, 0, 0, 0]), 'a plane without a direction');
};

for (const Class of [Labels, LabelVolume]) {
  tests[`${Class.name} has the colors of its table`] = async () => {
    const visual = new Class(viewer, makeLevels(), 50);
    visual.addTo(viewer);
    visual.setLabelTable(new Uint8Array([0, 0, 0, 0, 0, 255, 0, 255]));
    fillWith(visual, 1);
    const [red, green, blue] = await colorAt(CENTER);
    equal([red, green > 100, blue], [0, true, 0], 'the center');
  };
}

const ones = (n) => new Float32Array(n).fill(1);
const red = (n) => new Float32Array(4 * n).map((_, i) => (i % 4 === 0 || i % 4 === 3 ? 1 : 0));

const geometry = {
  Markers() {
    const visual = new Markers(viewer);
    visual.setData(ones(3).fill(16), ones(1).fill(20), red(1), red(1), new Float32Array(1), new Uint32Array(1));
    return visual;
  },
  Segments() {
    const visual = new Segments(viewer);
    visual.setData(new Float32Array([0, 16, 16]), new Float32Array([32, 16, 16]), red(1), red(1));
    visual.setWidth(6);
    return visual;
  },
  Mesh() {
    const visual = new Mesh(viewer);
    visual.setData(new Float32Array([0, 0, 16, 32, 0, 16, 16, 32, 16]), new Uint32Array([0, 1, 2]), red(3));
    return visual;
  },
  Sprites() {
    const visual = new Sprites(viewer);
    visual.setTexture(new Uint8Array(16).fill(255), 2, 2);
    visual.setData(ones(3).fill(16), new Float32Array([-8, -8, 16, 16]), new Float32Array([0, 0, 1, 1]), red(1), new Float32Array(1));
    return visual;
  },
};
for (const [name, make] of Object.entries(geometry)) {
  tests[`${name} draw`] = async () => {
    make().addTo(viewer);
    equal(await colorAt(CENTER), RED, 'the center');
    equal(await colorAt([2, 2]), BLACK, 'the corner');
  };
}

for (const [name, make] of Object.entries(geometry)) {
  tests[`${name} can have a clip region`] = async () => {
    const visual = make();
    visual.addTo(viewer);
    visual.setClipRegion(ClipRegion.sphere([100, 16, 16], 8));
    equal(await colorAt(CENTER), BLACK, 'the center, outside');
    visual.setClipRegion(ClipRegion.sphere([16, 16, 16], 8));
    equal(await colorAt(CENTER), RED, 'the center, inside');
    visual.clearClipRegion();
    equal(await colorAt(CENTER), RED, 'the center, without a region');
  };
}

tests['Points and Lines draw'] = async () => {
  const place = [16.5, 15.5, 16]; // the middle of a pixel
  const points = new Points(viewer, new Float32Array(place), new Float32Array([1, 0, 0]));
  const line = new Lines(viewer, new Float32Array([0, 15.5, 16, 32, 15.5, 16]), new Float32Array([1, 0, 0, 1, 0, 0]));
  for (const visual of [points, line]) {
    viewer.clearVisuals();
    visual.addTo(viewer);
    equal(await nearCenter(), 255, 'the brightest red near the center');
  }
};

const SHADER = `
struct Uniforms { view_proj: mat4x4<f32> }
@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@vertex fn vs_main(@location(0) place: vec3<f32>) -> @builtin(position) vec4<f32> {
  return uniforms.view_proj * vec4<f32>(place, 1.0);
}
@fragment fn fs_main() -> @location(0) vec4<f32> { return vec4<f32>(1.0, 0.0, 0.0, 1.0); }`;

tests['shaders of your own draw'] = async () => {
  const corners = new Uint8Array(new Float32Array([0, 0, 16, 32, 0, 16, 16, 32, 16]).buffer);
  const layout = new VertexBufferLayout(12, [[0, 'Float32x3', 0]]);
  const pending = Custom.new(viewer, SHADER, corners, layout, 'triangle-list');
  viewer.renderFrame(); // it can go on meanwhile
  (await pending).addTo(viewer);
  equal(await colorAt(CENTER), RED, 'the center');

  const error = await Custom.new(viewer, 'not a shader', corners, layout, 'triangle_list').then(() => null, (e) => e);
  if (!(error instanceof Error)) throw new Error(`a bad shader gives ${error}`);
  fails(() => Custom.new(viewer, SHADER, corners, layout, 'circle_list'), 'an unknown topology');
  fails(() => new VertexBufferLayout(0, []), 'a stride of 0');
  fails(() => new VertexBufferLayout(12, [[0, 'Float64', 0]]), 'an unknown format');
  fails(() => new VertexBufferLayout(12, [[0, 'Float32']]), 'an attribute without an offset');
};

tests['timepoints can be loaded ahead'] = async () => {
  const image = new Image(viewer, makeLevels(), 100);
  image.addTo(viewer);
  image.setDesiredTimepoint(3);
  image.setPrefetch(2, 5); // so not past 4
  viewer.renderFrame();
  const wanted = image.wantedKeys();
  const times = new Set();
  for (let k = 0; k < wanted.length; k += 6) times.add(`${wanted[k + 1]}: ${wanted[k + 5]}`);
  equal([...times], ['3: 0', '4: 1'], 'the timepoints and their priorities');
};

tests['freeing a visual frees its tiles'] = async () => {
  const { createTexture } = device;
  let atlas, destroyed = false;
  device.createTexture = (descriptor) => {
    const created = createTexture.call(device, descriptor);
    if (descriptor.label === 'VT Atlas') atlas = created;
    return created;
  };
  const volume = new Volume(viewer, makeLevels(), 50);
  delete device.createTexture;
  const { destroy } = atlas;
  atlas.destroy = () => { destroyed = true; destroy.call(atlas); };
  volume.addTo(viewer);
  fillWith(volume, 255);
  viewer.clearVisuals();
  equal(destroyed, false, 'whether they are gone while it can be added again');
  volume.free();
  equal(destroyed, true, 'whether they are gone');
  viewer.renderFrame();
};

tests["the GPU's errors can be read"] = async () => {
  equal(viewer.takeError(), undefined, 'the error');
  const log = console.error;
  console.error = () => {};
  device.createBuffer({ size: 4, usage: 0 });
  await device.queue.onSubmittedWorkDone();
  await new Promise((resolve) => setTimeout(resolve, 100));
  console.error = log;
  equal([typeof viewer.takeError(), viewer.takeError()], ['string', undefined], 'the errors');
};

tests['one visual can be removed'] = async () => {
  const [first, second] = [geometry.Markers(), geometry.Markers()];
  first.addTo(viewer);
  second.addTo(viewer, new Uint32Array([32, 0, 32, 32]));
  equal([first.removeFrom(viewer), first.removeFrom(viewer), viewer.visualCount()], [true, false, 1], 'what is removed');
  const picture = await draw();
  equal([picture(CENTER), picture([48, 16])], [BLACK, RED], 'the center and the viewport');
};

tests['viewports and clearing'] = async () => {
  geometry.Markers().addTo(viewer, new Uint32Array([32, 0, 32, 32])); // top right
  equal(await colorAt([48, 16]), RED, 'the viewport');
  equal(await colorAt([16, 48]), BLACK, 'the rest');
  equal(viewer.visualCount(), 1, 'the number of visuals');
  viewer.clearVisuals();
  equal(viewer.visualCount(), 0, 'the number of visuals');
  equal(await colorAt([48, 16]), BLACK, 'the viewport');
};

tests['a volume takes every rendering'] = async () => {
  const volume = new Volume(viewer, makeLevels(), 50);
  volume.addTo(viewer);
  fillWith(volume, 200); // a minimum of white shows nothing
  for (const rendering of [
    { type: 'translucent', densityScale: 1, earlyExitAlpha: 0.9, debug: null }, { type: 'mip', attenuation: 0, colormapAlpha: false },
    { type: 'minip', colormapAlpha: false }, { type: 'average', colormapAlpha: false }, { type: 'iso', threshold: 0.5, color: [1, 0, 0] },
  ]) {
    volume.setRendering(rendering);
    const color = await colorAt(CENTER);
    if (color[0] < 50) throw new Error(`${rendering.type} is dark: ${color}`);
  }
  fails(() => volume.setRendering({ type: 'mip', threshold: 1 }), "a setting that the rendering doesn't have");
  fails(() => volume.setRendering({ type: 'other' }), 'an unknown rendering');
};

tests['see-through surfaces are sorted'] = async () => {
  for (const [z, color] of [[20, [1, 0, 0, 0.5]], [10, [0, 1, 0, 0.5]]]) { // the nearest first
    const mesh = new Mesh(viewer);
    const corners = new Float32Array([0, 0, z, 32, 0, z, 0, 32, z, 32, 32, z]);
    mesh.setData(corners, new Uint32Array([0, 1, 2, 1, 3, 2]), new Float32Array([...color, ...color, ...color, ...color]));
    mesh.addTo(viewer);
  }
  const greenWith = async (transparency) => {
    viewer.setTransparency(transparency);
    return (await colorAt(CENTER))[1];
  };
  equal(await greenWith({ type: 'inOrder' }), 0, 'in order, green');
  for (const transparency of [{ type: 'peeled' }, { type: 'peeled', layers: 2 }]) {
    equal(Math.abs((await greenWith(transparency)) - 64) <= 2, true, 'peeled, green as 64');
  }
  equal(await greenWith({ type: 'peeled', layers: 1 }), 0, 'with one layer, green');
  equal((await greenWith({ type: 'weighted' })) > 5, true, 'weighted, some green');
  fails(() => viewer.setTransparency({ type: 'weighted', layers: 2 }), 'layers without peeling');
  viewer.setTransparency({ type: 'peeled', innerSurfaces: true });
  fails(() => viewer.setTransparency({ type: 'weighted', innerSurfaces: true }), 'inner surfaces if not peeled');
  fails(() => viewer.setTransparency({ type: 'other' }), 'an unknown transparency');
  viewer.setTransparency({ type: 'inOrder' });
};

tests['tiles can be of every type'] = async () => {
  const kinds = [
    [Image, 'r8unorm', Uint8Array, 255, 255],
    [Image, 'r16float', Uint16Array, 65535, 1],
    [Image, 'r32float', Uint16Array, 65535, 65535],
    [Image, 'r32float', Float32Array, 1, 1],
    [Image, 'rgba8unorm', Uint8Array, 255, 1, 4],
    [Image, 'rgba16float', Float32Array, 1, 1, 3],
    // converted
    [Image, 'rgba8unorm', Uint8ClampedArray, 255, 1, 4],
    [Image, 'r16float', Int8Array, 100, 100],
    [Image, 'r16float', Int16Array, 1000, 1000],
    ...(globalThis.Float16Array ? [[Image, 'r16float', Float16Array, 100, 100]] : []),
  ];
  for (const [Class, format, Data, value, high, channels] of kinds) {
    const visual = new Class(viewer, makeLevels(), 50, 1, format);
    visual.addTo(viewer);
    visual.setContrast(0, high);
    const data = new Data(16 ** 3 * (channels ?? 1)).fill(value);
    fill(visual, (...key) => visual.setChunkData(...key, data, 16, 16, 16, channels));
    equal(await colorAt(CENTER), WHITE, `${Data.name} in ${format}, the center`);
    visual.removeFrom(viewer);
  }
  const labels = new Labels(viewer, makeLevels(), 50, 1, 'r32uint');
  labels.setChunkData(0, 0, 0, 0, 0, new Uint32Array(16 ** 3).fill(2 ** 32 - 1), 16, 16, 16);
  equal(labels.pendingCount(), 1, 'labels that wait');
  for (const [Data, value, bad] of [
    [Int8Array, 7, -1], [Int16Array, 7, -1], [Int32Array, 7, -1], [BigInt64Array, 7n, -1n], [BigUint64Array, 7n, 2n ** 32n],
  ]) {
    const push = (id) => labels.setChunkData(0, 0, 0, 0, 0, new Data(16 ** 3).fill(id), 16, 16, 16);
    push(value);
    fails(() => push(bad), `${bad} as a label`);
  }
};

tests['mistakes are errors'] = async () => {
  const level = (volume, chunk) => [new LevelMetadata(volume, chunk, [1, 1, 1], [0, 0, 0])];
  for (const Class of [Image, Labels, Volume, LabelVolume]) {
    fails(() => new Class(viewer, [], 10), 'having no levels');
    fails(() => new Class(viewer, level([0, 32, 32], [16, 16, 16]), 10), 'an empty volume');
    fails(() => new Class(viewer, level([32, 32, 32], [16, 0, 16]), 10), 'an empty chunk');
    fails(() => new Class(viewer, level([32, 32, 32], [100_000, 16, 16]), 10), 'a huge chunk');
    fails(() => new Class(viewer, makeLevels(), 0), 'room for no tiles');
    fails(() => new Class(viewer, makeLevels(), 10, 1, 'r64float'), 'an unknown atlas format');
  }
  const image = new Image(viewer, makeLevels(), 10);
  fails(() => image.setColormap(new Uint8Array(1020)), 'a colormap of 255 colors');
  fails(() => image.setTransform(new Float32Array(9)), 'a matrix of 3 by 3');
  fails(() => image.setChunkData(0, 0, 0, 0, 0, new Uint8Array(10), 16, 16, 16), 'a tile that is too short');
  const voxels = 16 ** 3;
  fails(() => image.setChunkData(0, 0, 0, 0, 0, new Float64Array(voxels), 16, 16, 16), 'a tile of doubles');
  fails(() => image.setChunkData(0, 0, 0, 0, 0, new Int32Array(voxels), 16, 16, 16), 'large integers for an image');
  fails(() => image.setChunkData(0, 0, 0, 0, 0, new Uint32Array(voxels), 16, 16, 16), 'IDs for an image');
  fails(() => image.setChunkData(0, 0, 0, 0, 0, new Uint8Array(voxels * 3), 16, 16, 16, 3), 'colors for an image of values');
  fails(() => new LevelMetadata([1, 1], [1, 1, 1], [1, 1, 1], [0, 0, 0]), 'a size with 2 numbers');
};

tests['the camera says how it is'] = async () => {
  equal(viewer.getCameraProjectionMode(), ProjectionMode.Orthographic, 'the projection');
  equal(viewer.getCameraOrthoHeight(), 64, 'the height');
  equal(viewer.getCameraDistance(), 64, 'the distance');
  viewer.resize(0, 0); // does no harm
  viewer.renderFrame();
};

// ── Running them ────────────────────────────────────────────────────────────

const report = (result) => fetch('/results', { method: 'POST', body: JSON.stringify(result) });

async function run(name, test) {
  let error;
  try {
    await test();
  } catch (e) {
    error = String(e?.stack ?? e);
  }
  await report({ name, error });
}

// wgpu only logs them
const log = console.error;
console.error = (...message) => {
  errorsOfGPU.push(message.join(' '));
  log(...message);
};
addEventListener('unhandledrejection', ({ reason }) => errorsOfGPU.push(String(reason)));

await run('it starts', async () => {
  if (!navigator.gpu) throw new Error('This browser has no WebGPU');
  await init();
  viewer = await Viewer.new('canvas');
  viewer.setBackgroundColor(0, 0, 0);
});
if (viewer) {
  for (const [name, test] of Object.entries(tests)) {
    viewer.clearVisuals();
    viewer.resize(SIZE, SIZE);
    viewer.setCamera([16, 16, 80], [16, 16, 16], [0, 1, 0], 1, 200, 64, null, false, 1);
    await run(name, test);
  }
  await new Promise((resolve) => setTimeout(resolve, 200)); // the GPU's errors come later
  await run('no errors are logged', () => equal(errorsOfGPU, [], 'what was logged'));
}
await report({ isDone: true });
