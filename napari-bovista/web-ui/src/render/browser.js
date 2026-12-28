// Draws the frames that Python describes with bovista. web/remote.py explains them.

let bovista; // its module, which is built and served apart from the rest of the page
let viewer;
let finishing; // a timer
const visuals = new Map(); // by the id Python gave them

/** bovista has the same methods in both languages, in the usual style of each. */
function findMethod(visual, name) {
  const camel = name.replace(/_([a-z0-9])/g, (_, c) => c.toUpperCase());
  const method = visual[camel] ?? visual[name];
  if (!method) throw new Error(`${visual.constructor.name} has no ${camel}`);
  return method.bind(visual);
}

const operations = {
  create(id, className, args) {
    const [levels, ...rest] = args;
    if (levels) args = [levels.map((level) => new bovista.LevelMetadata(...level)), ...rest];
    visuals.set(id, new bovista[className](viewer, ...args));
  },
  call(id, name, args) {
    const last = args.at(-1);
    // Python's arrays know their shape, those here need it as arguments
    if (name.startsWith('set_chunk_data')) args = [...args, ...last.shape];
    if (name === 'set_texture') args = last ? [last, last.shape[1], last.shape[0]] : [undefined, 0, 0];
    findMethod(visuals.get(id), name)(...args);
  },
  delete(id) {
    visuals.get(id)?.free();
    visuals.delete(id);
  },
};

/** Labels are compressed again when some get hidden, a few in each frame. Nothing looks different. */
function finish(ids) {
  clearTimeout(finishing);
  if (!ids.some((id) => visuals.get(id)?.pendingCount?.())) return;
  finishing = setTimeout(() => {
    viewer.renderFrame();
    finish(ids);
  });
}

function draw(canvas, fail, { operations: list, scene }) {
  viewer.clearScene();
  for (const [kind, ...args] of list) {
    try {
      operations[kind](...args);
    } catch (error) {
      fail(new Error(`${kind} ${args[1] ?? ''}: ${error}`));
    }
  }
  const [width, height] = scene.size;
  if (canvas.width !== width || canvas.height !== height) {
    canvas.width = width;
    canvas.height = height;
    viewer.resize(width, height);
  }
  viewer.setBackgroundColor(...scene.background);
  if (scene.camera) {
    const { args, ortho_height, fov_y, mirrored, aspect_ratio } = scene.camera;
    viewer.setCamera(...args, ortho_height, fov_y, mirrored, aspect_ratio);
  }
  for (const [id, viewport] of scene.visuals) visuals.get(id)?.addTo(viewer, viewport ?? undefined);
  viewer.renderFrame();
  finish(scene.visuals.map(([id]) => id));

  const wanted = {};
  for (const [id] of scene.visuals) {
    const keys = visuals.get(id)?.wantedKeys?.();
    if (keys?.length) wanted[id] = Array.from(keys);
  }
  return { wanted };
}

/** The GPU doesn't throw, it says later what went wrong. bovista keeps the device to itself. */
function reportErrors(fail) {
  const { requestDevice } = GPUAdapter.prototype;
  const seen = new Set();
  GPUAdapter.prototype.requestDevice = async function (...args) {
    const device = await requestDevice.apply(this, args);
    device.addEventListener('uncapturederror', ({ error }) => {
      if (seen.has(error.message) || seen.size >= 20) return; // most would come with every frame
      seen.add(error.message);
      fail(Object.assign(new Error(error.message), { isFromGPU: true }));
    });
    device.lost.then(({ reason, message }) => fail(
      Object.assign(new Error(`The GPU was lost (${reason}): ${message}`), { isFromGPU: true }),
    ));
    return device;
  };
}

export async function start(canvas, fail) {
  if (!navigator.gpu) throw new Error("This browser doesn't support WebGPU.");
  reportErrors(fail);
  bovista = await import(/* @vite-ignore */ new URL('pkg/bovista.js', document.baseURI).href);
  await bovista.default();
  viewer = await bovista.Viewer.new(canvas.id);
  const show = (message) => new Promise((resolve) => {
    requestAnimationFrame(() => {
      try {
        resolve(draw(canvas, fail, message));
      } catch (error) {
        fail(error);
        resolve({ wanted: {} });
      }
    });
  });
  return { show };
}
