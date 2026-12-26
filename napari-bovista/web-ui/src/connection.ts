// The connection to Python, and the frames that come over it.
import { toast } from 'sonner';
// @ts-ignore: plain JavaScript
import { decode } from './render/messages.js';
import { startRenderer, type Renderer } from './render';
import { getStore, setStore } from './store';

declare global {
  interface Window { framesDrawn?: number }
}

let socket: WebSocket | undefined;
let renderer: Renderer | undefined;

export function send(message: Record<string, unknown>) {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
}

/** Runs a method of web/commands.py. */
export const command = (name: string, args: Record<string, unknown> = {}) =>
  send({ type: 'command', name, arguments: args });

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

function stop(title: string, text: string, canReload = true) {
  setStore({ problem: { title, text, canReload } });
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
        stop("The picture can't be shown", (error as Error).message);
        return;
      }
    }
    send({ type: 'drawn', ...answer });
    counted.frames += 1;
    counted.bytes += buffer.byteLength;
    window.framesDrawn = (window.framesDrawn ?? 0) + 1;
  });
}

setInterval(() => {
  const { stats } = getStore();
  if (stats.frames !== counted.frames || stats.bytes !== counted.bytes) setStore({ stats: { ...counted } });
  Object.assign(counted, { frames: 0, bytes: 0 });
}, 1000);

// ── Messages ────────────────────────────────────────────────────────────────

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
    case 'details':
    case 'status':
    case 'folder':
      setStore({ [type]: rest });
      break;
    case 'confirm':
      setStore({ confirmation: rest as any });
      break;
    case 'notice': {
      const show = { error: toast.error, warning: toast.warning }[rest.severity as string] ?? toast.message;
      show(rest.message);
      break;
    }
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

async function start(canvas: HTMLCanvasElement) {
  const response = await fetch('settings.json');
  if (response.status === 403) {
    stop('This page needs its full address', 'Open the link that napari printed when it started. It has a token at the end.', false);
    return;
  }
  if (!response.ok) throw new Error(`The server answered with ${response.status}.`);
  const { render } = await response.json();
  const { width, height, ratio } = sizeOf(canvas);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  renderer = await startRenderer(render, canvas, fail);

  socket = new WebSocket(new URL('socket', document.baseURI).href.replace(/^http/, 'ws'));
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => {
    send({ type: 'hello', ...sizeOf(canvas) });
    new ResizeObserver(() => send({ type: 'resize', ...sizeOf(canvas) })).observe(canvas.parentElement!);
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

// ── Files ───────────────────────────────────────────────────────────────────

/** Sends files from this computer to where napari runs, and opens them there. */
export async function openFiles(files: File[]) {
  if (!files.length) return;
  const label = files.length === 1 ? files[0].name : `${files.length} files`;
  const upload = Promise.all(files.map(async (file) => {
    const response = await fetch('upload', {
      method: 'POST', body: file, headers: { 'X-File-Name': encodeURIComponent(file.name) },
    });
    if (!response.ok) throw new Error(`The server answered with ${response.status}.`);
    return (await response.json()).path as string;
  }));
  toast.promise(upload, {
    loading: `Sending ${label}…`, success: `Sent ${label}`, error: (e) => `Couldn't send ${label}: ${e.message}`,
  });
  try {
    command('open', { paths: await upload });
  } catch { /* the toast says so */ }
}

export async function savePicture() {
  const blob = await renderer?.capture();
  if (!blob) {
    toast.error("Couldn't save the picture");
    return;
  }
  const url = URL.createObjectURL(blob);
  Object.assign(document.createElement('a'), { href: url, download: 'napari.png' }).click();
  setTimeout(() => URL.revokeObjectURL(url), 10_000);
}
