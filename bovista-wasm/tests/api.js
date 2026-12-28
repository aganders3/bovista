// Whether what JavaScript passes on gets to the screen, and mistakes are errors. See run.mjs.
// How it's drawn is tested in Rust.
import init, {
  Image, LabelVolume, Labels, LevelMetadata, Lines, Markers, Mesh, Points, ProjectionMode, Segments, Sprites, Viewer, Volume,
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

/** What's drawn there. The canvas only has its picture until the browser shows it. */
function colorAt([x, y]) {
  viewer.renderFrame();
  const copy = new OffscreenCanvas(SIZE, SIZE).getContext('2d');
  copy.drawImage(document.getElementById('canvas'), 0, 0);
  return [...copy.getImageData(x, y, 1, 1).data.slice(0, 3)];
}

/** The brightest red around the center, for what's one pixel wide. */
function nearCenter() {
  const places = [31, 32, 33].flatMap((x) => [31, 32, 33].map((y) => [x, y]));
  return Math.max(...places.map((place) => colorAt(place)[0]));
}

const makeLevels = () => [
  new LevelMetadata([32, 32, 32], [16, 16, 16], [1, 1, 1], 1, [0, 0, 0]),
  new LevelMetadata([16, 16, 16], [16, 16, 16], [2, 2, 2], 2, [0, 0, 0]),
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
  fill(visual, (...key) => visual.setChunkDataU8(...key, data, 16, 16, 16));
};

// ── Tests ───────────────────────────────────────────────────────────────────

const tests = {};

for (const Class of [Image, Volume]) {
  tests[`${Class.name} draws its tiles`] = () => {
    const visual = new Class(viewer, makeLevels(), 50);
    visual.addTo(viewer);
    fillWith(visual, 255);
    equal(colorAt(CENTER), WHITE, 'the center');
    equal(colorAt([2, 2]), BLACK, 'the corner');
    const red = new Uint8Array(1024).map((_, i) => (i % 4 === 0 || i % 4 === 3 ? 255 : 0));
    visual.setColormap(red);
    equal(colorAt(CENTER), RED, 'with a colormap, the center');
    visual.setOpacity(0);
    equal(colorAt(CENTER), BLACK, 'without opacity, the center');
  };
}

for (const Class of [Labels, LabelVolume]) {
  tests[`${Class.name} has the colors of its table`] = () => {
    const visual = new Class(viewer, makeLevels(), 50);
    visual.addTo(viewer);
    visual.setLabelTable(new Uint8Array([0, 0, 0, 0, 0, 255, 0, 255]));
    fillWith(visual, 1);
    const [red, green, blue] = colorAt(CENTER);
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
  tests[`${name} draw`] = () => {
    make().addTo(viewer);
    equal(colorAt(CENTER), RED, 'the center');
    equal(colorAt([2, 2]), BLACK, 'the corner');
  };
}

tests['Points and Lines draw'] = () => {
  const place = [16.5, 15.5, 16]; // the middle of a pixel
  const points = new Points(viewer, new Float32Array(place), new Float32Array([1, 0, 0]));
  const line = new Lines(viewer, new Float32Array([0, 15.5, 16, 32, 15.5, 16]), new Float32Array([1, 0, 0, 1, 0, 0]));
  for (const visual of [points, line]) {
    viewer.clearScene();
    visual.addTo(viewer);
    equal(nearCenter(), 255, 'the brightest red near the center');
  }
};

tests['viewports and clearing'] = () => {
  geometry.Markers().addTo(viewer, new Uint32Array([32, 0, 32, 32])); // top right
  equal(colorAt([48, 16]), RED, 'the viewport');
  equal(colorAt([16, 48]), BLACK, 'the rest');
  equal(viewer.visualCount(), 1, 'the number of visuals');
  viewer.clearScene();
  equal(viewer.visualCount(), 0, 'the number of visuals');
  equal(colorAt([48, 16]), BLACK, 'the viewport');
};

tests['a volume takes every rendering'] = () => {
  const volume = new Volume(viewer, makeLevels(), 50);
  volume.addTo(viewer);
  fillWith(volume, 200); // a minimum of white shows nothing
  for (const rendering of [
    { type: 'translucent', densityScale: 1, earlyExitAlpha: 0.9, debug: null }, { type: 'mip', attenuation: 0, colormapAlpha: false },
    { type: 'minip', colormapAlpha: false }, { type: 'average', colormapAlpha: false }, { type: 'iso', threshold: 0.5, color: [1, 0, 0] },
  ]) {
    volume.setRendering(rendering);
    if (colorAt(CENTER)[0] < 50) throw new Error(`${rendering.type} is dark: ${colorAt(CENTER)}`);
  }
  fails(() => volume.setRendering({ type: 'mip', threshold: 1 }), "a setting that the rendering doesn't have");
  fails(() => volume.setRendering({ type: 'other' }), 'an unknown rendering');
};

tests['mistakes are errors'] = () => {
  const level = (volume, chunk) => [new LevelMetadata(volume, chunk, [1, 1, 1], 1, [0, 0, 0])];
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
  fails(() => image.setChunkDataU8(0, 0, 0, 0, 0, new Uint8Array(10), 16, 16, 16), 'a tile that is too short');
  fails(() => new LevelMetadata([1, 1], [1, 1, 1], [1, 1, 1], 1, [0, 0, 0]), 'a size with 2 numbers');
};

tests['the camera says how it is'] = () => {
  equal(viewer.getCameraProjectionMode(), ProjectionMode.Orthographic, 'the projection');
  equal(viewer.getCameraOrthoHeight(), 64, 'the height');
  equal(viewer.getCameraDistance(), 64, 'the distance');
  viewer.resize(0, 0); // does no harm
  viewer.renderFrame();
};

// ── Running them ────────────────────────────────────────────────────────────

const results = [];

async function run(name, test) {
  try {
    await test();
    results.push({ name });
  } catch (error) {
    results.push({ name, error: String(error?.stack ?? error) });
  }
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
    viewer.clearScene();
    viewer.resize(SIZE, SIZE);
    viewer.setCamera([16, 16, 80], [16, 16, 16], [0, 1, 0], 1, 200, 64, null, false, 1);
    await run(name, test);
  }
  await new Promise((resolve) => setTimeout(resolve, 200)); // the GPU's errors come later
  await run('no errors are logged', () => equal(errorsOfGPU, [], 'what was logged'));
}
await fetch('/results', { method: 'POST', body: JSON.stringify(results) });
