// The connection to Python, and the frames that come over it.
import { toast } from 'sonner';
import { decode } from './render/messages.js';
import { startRenderer, type Renderer } from './render';
import { getStore, setStore, type ConsoleCell, type ConsoleOutput, type ConsoleState, type Render } from './store';

let socket: WebSocket | undefined;
let renderer: Renderer | undefined;

export function send(message: Record<string, unknown>) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

/** Runs a method of web/commands.py. */
export const command = (name: string, args: Record<string, unknown> = {}) =>
  send({ type: 'command', name, arguments: args });

/** Python runs it and shows its viewer instead, for which the page starts again. */
export function runScript(url: string) {
  setStore({ script: { isRunning: true } });
  send({ type: 'run_script', url });
}

function fail(error: unknown) {
  console.error(error);
  // the stack begins with the message, but not in Safari
  const message = String(error);
  const stack = (error as Error)?.stack ?? '';
  if ((error as { isFromGPU?: boolean })?.isFromGPU) {
    toast.error("This browser couldn't draw part of the picture", { id: 'gpu', description: message, duration: 15_000 });
  }
  send({ type: 'error', message: stack.startsWith(message) ? stack : `${message}\n${stack}` });
}

function stop(title: string, text: string, { canReload = true, isDrawing = false } = {}) {
  setStore({ problem: { title, text, canReload, isDrawing } });
}

const RENDER_KEY = 'napari-render'; // for this tab

/** Starts again, as a canvas can't change what draws on it. The viewer itself is in Python. */
export function changeRender(render: Render) {
  sessionStorage.setItem(RENDER_KEY, render);
  location.reload();
}

// ── Frames ──────────────────────────────────────────────────────────────────

const counted = { frames: 0, bytes: 0 };
let queue = Promise.resolve(); // so that messages are shown in order
let hasStopped = false;

function onFrame(buffer: ArrayBuffer) {
  queue = queue.then(async () => {
    if (hasStopped) return; // without an answer, so Python stops too
    let answer: Record<string, unknown> = { failed: true };
    try {
      answer = await renderer!.show(decode(buffer));
    } catch (error) {
      fail(error);
      if ((error as { isFinal?: boolean }).isFinal) {
        hasStopped = true;
        stop("The picture can't be shown", (error as Error).message, { isDrawing: true });
        return;
      }
    }
    send({ type: 'drawn', ...answer });
    counted.frames += 1;
    counted.bytes += buffer.byteLength;
  });
}

setInterval(() => {
  const { stats } = getStore();
  if (stats.frames !== counted.frames || stats.bytes !== counted.bytes) setStore({ stats: { ...counted } });
  Object.assign(counted, { frames: 0, bytes: 0 });
}, 1000);

// ── Messages ────────────────────────────────────────────────────────────────

function setConsole(change: Partial<ConsoleState>) {
  setStore({ console: { ...getStore().console!, ...change } });
}

function changeCell(id: number, change: (cell: ConsoleCell) => Partial<ConsoleCell>) {
  setConsole({ cells: getStore().console!.cells.map((cell) => (cell.id === id ? { ...cell, ...change(cell) } : cell)) });
}

/** Text that follows text is one output, as in Python. */
function join(outputs: ConsoleOutput[], more: ConsoleOutput[]) {
  const last = outputs.at(-1);
  if (last?.kind !== 'text' || more[0]?.kind !== 'text') return [...outputs, ...more];
  return [...outputs.slice(0, -1), { ...last, text: last.text + more[0].text }, ...more.slice(1)];
}

function onMessage(message: Record<string, any>) {
  const { type, ...rest } = message;
  switch (type) {
    case 'state': {
      // only has what changed, so that the rest stays the same objects and isn't drawn again
      const { viewer, thumbnails } = getStore();
      setStore({ viewer: { ...viewer, ...rest } as any });
      if (rest.layers) {
        const ids = new Set(rest.layers.map((l: { id: string }) => l.id));
        const kept = Object.entries(thumbnails).filter(([id]) => ids.has(id));
        if (kept.length < Object.keys(thumbnails).length) setStore({ thumbnails: Object.fromEntries(kept) });
      }
      break;
    }
    case 'thumbnail':
      setStore({ thumbnails: { ...getStore().thumbnails, [rest.layer]: rest.url } });
      break;
    case 'catalog':
    case 'status':
      setStore({ [type]: rest });
      break;
    case 'console':
      setConsole({ cells: rest.cells });
      break;
    case 'console_cell':
      setConsole({ cells: [...getStore().console!.cells, rest.cell] });
      break;
    case 'console_output':
      changeCell(rest.id, ({ outputs }) => ({ outputs: join(outputs, rest.outputs) }));
      break;
    case 'console_done':
      changeCell(rest.id, () => ({ isRunning: false }));
      break;
    case 'console_incomplete':
      setConsole({ incomplete: rest as { indent: number } });
      break;
    case 'console_completions':
      setConsole({ completions: rest as ConsoleState['completions'] });
      break;
    case 'notice': {
      const show = { error: toast.error, warning: toast.warning }[rest.severity as string] ?? toast.message;
      show(rest.message);
      break;
    }
    case 'script_failed':
      setStore({ script: { isRunning: false, error: rest.message } });
      break;
    case 'reload':
      location.reload();
      break;
    case 'failed':
      hasStopped = true;
      stop("napari can't be shown", rest.message);
      break;
    case 'full':
      hasStopped = true;
      stop('Too many people are watching', 'Try again when someone has left.');
      break;
    case 'replaced':
      hasStopped = true;
      stop('napari is open in another page', 'It can only be in one at a time.');
  }
}

// ── Start ───────────────────────────────────────────────────────────────────

function sizeOf(canvas: HTMLCanvasElement) {
  const box = canvas.parentElement!.getBoundingClientRect();
  return {
    width: Math.max(1, Math.round(box.width)), height: Math.max(1, Math.round(box.height)),
    ratio: devicePixelRatio,
  };
}

/** The ratio also changes on another screen, where the element may keep its size. */
function onRatioChange(callback: () => void) {
  matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener('change', () => {
    callback();
    onRatioChange(callback);
  }, { once: true });
}

async function start(canvas: HTMLCanvasElement) {
  if (!isSecureContext) { // has neither WebGPU nor WebCodecs
    stop(
      "Browsers can't draw at this address",
      'They only do on https pages, or at localhost. To open napari from another computer, use a tunnel, such as SSH or Tailscale.',
      { canReload: false },
    );
    return;
  }
  const response = await fetch('settings.json');
  if (response.status === 403) {
    stop('This page needs its full address', 'Open the link that napari printed when it started. It has a token at the end.', { canReload: false });
    return;
  }
  if (!response.ok) throw new Error(`The server answered with ${response.status}.`);
  const { render: initial, renders, console: hasConsole, viewOnly: isViewOnly } = await response.json();
  const chosen = sessionStorage.getItem(RENDER_KEY) as Render;
  const render: Render = renders.includes(chosen) ? chosen : initial;
  setStore({ render, renders, isViewOnly });
  if (hasConsole) setStore({ console: { cells: [] } });
  const { width, height, ratio } = sizeOf(canvas);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  try {
    renderer = await startRenderer(render, canvas, fail);
  } catch (error) {
    stop("The picture can't be shown", String((error as Error).message ?? error), { isDrawing: true });
    console.error(error);
    return;
  }

  socket = new WebSocket(new URL('socket', document.baseURI).href.replace(/^http/, 'ws'));
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => {
    send({ type: 'hello', render, ...sizeOf(canvas) });
    const sendSize = () => send({ type: 'resize', ...sizeOf(canvas) });
    new ResizeObserver(sendSize).observe(canvas.parentElement!);
    onRatioChange(sendSize);
  };
  socket.onmessage = ({ data }) => (typeof data === 'string' ? onMessage(JSON.parse(data)) : onFrame(data));
  socket.onclose = () => {
    if (!getStore().problem) stop('The connection to napari is gone', 'Reload once napari runs again.');
  };
}

export function connect(canvas: HTMLCanvasElement) {
  start(canvas).catch((error) => {
    stop("napari can't be shown", String(error.message ?? error));
    fail(error);
  });
}
