// The page's controls and input, and the connection to Python. Frames are left to
// browser.js or video.js.
import { decode } from './messages.js';

const $ = (id) => document.getElementById(id);
const canvas = $('canvas');
const isMac = navigator.platform.startsWith('Mac');

let socket;

const send = (message) => {
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify(message));
};

function showMessage(text) {
  $('message').textContent = text;
}

function fail(error) {
  console.error(error);
  send({ type: 'error', message: String(error?.stack ?? error) });
}

// ── Frames ──────────────────────────────────────────────────────────────────

const stats = { frames: 0, bytes: 0, since: performance.now() };

let show; // draws a message, and resolves to the answer
let queue = Promise.resolve(); // so that messages are shown in order
let hasStopped = false;

function onFrame(buffer) {
  queue = queue.then(async () => {
    if (hasStopped) return; // without an answer, so Python stops too
    let answer = { failed: true };
    try {
      answer = await show(decode(buffer));
    } catch (error) {
      fail(error);
      if (error.isFinal) {
        hasStopped = true;
        showMessage(error.message);
        return;
      }
    }
    send({ type: 'drawn', ...answer });
    stats.frames += 1;
    stats.bytes += buffer.byteLength;
    window.framesDrawn = (window.framesDrawn ?? 0) + 1;
  });
}

setInterval(() => {
  const seconds = (performance.now() - stats.since) / 1000;
  const megabytes = stats.bytes / seconds / 1e6;
  $('stats').textContent = `${(stats.frames / seconds).toFixed(0)} frames/s, ${megabytes.toFixed(1)} MB/s`;
  Object.assign(stats, { frames: 0, bytes: 0, since: performance.now() });
}, 1000);

// ── Input ───────────────────────────────────────────────────────────────────

function modifiers(event) {
  // like Qt, call the Mac's command key Control
  const [control, meta] = isMac ? [event.metaKey, event.ctrlKey] : [event.ctrlKey, event.metaKey];
  const held = { Shift: event.shiftKey, Control: control, Alt: event.altKey, Meta: meta };
  return Object.keys(held).filter((name) => held[name]);
}

function sendMouse(event, name, extra = {}) {
  const box = canvas.getBoundingClientRect();
  send({
    type: 'mouse', event: name, x: event.clientX - box.left, y: event.clientY - box.top,
    button: event.button, buttons: event.buttons, modifiers: modifiers(event), ...extra,
  });
}

canvas.addEventListener('pointerdown', (event) => {
  canvas.focus();
  canvas.setPointerCapture(event.pointerId);
  sendMouse(event, 'press');
});
canvas.addEventListener('pointermove', (event) => sendMouse(event, 'move'));
canvas.addEventListener('pointerup', (event) => sendMouse(event, 'release'));
canvas.addEventListener('dblclick', (event) => sendMouse(event, 'double_click'));
canvas.addEventListener('contextmenu', (event) => event.preventDefault());
canvas.addEventListener('wheel', (event) => {
  event.preventDefault();
  const unit = [1, 33, 400][event.deltaMode]; // pixels, lines or pages
  // Qt has 120 per notch, browsers about 100 pixels, the other way around
  sendMouse(event, 'wheel', { dx: -1.2 * unit * event.deltaX, dy: -1.2 * unit * event.deltaY });
}, { passive: false });
for (const [type, name] of [['keydown', 'press'], ['keyup', 'release']]) {
  canvas.addEventListener(type, (event) => {
    if (event.key === 'Tab' || (event.repeat && event.key === ' ')) return;
    event.preventDefault();
    send({ type: 'key', event: name, key: event.key, modifiers: modifiers(event) });
  });
}

// ── Controls ────────────────────────────────────────────────────────────────

const control = (name, value, more) => send({ type: 'control', name, value, ...more });

function element(tag, properties = {}, ...children) {
  const node = Object.assign(document.createElement(tag), properties);
  node.append(...children);
  return node;
}

let state = {};
$('ndisplay').onclick = () => control('ndisplay', state.ndisplay === 3 ? 2 : 3);
$('grid').onclick = () => control('grid', !state.grid);
$('home').onclick = () => control('home');

function layerRow(layer) {
  const change = (name, value) => control(name, value, { layer: layer.name });
  const row = element(
    'div', { className: 'layer', onclick: () => change('active') },
    element('input', {
      type: 'checkbox', name: 'visible', title: 'Visible',
      onclick: (event) => event.stopPropagation(), onchange: (event) => change('visible', event.target.checked),
    }),
    element('span', { textContent: layer.name }),
    element('small', { textContent: layer.type }),
    element('input', {
      type: 'range', name: 'opacity', title: 'Opacity', min: 0, max: 1, step: 0.01,
      oninput: (event) => change('opacity', event.target.valueAsNumber),
    }),
    element(
      'select', { name: 'mode', title: 'Mode', onchange: (event) => change('mode', event.target.value) },
      ...layer.modes.map((mode) => element('option', { textContent: mode })),
    ),
  );
  return row;
}

function sliderRow(slider) {
  return element(
    'label', {}, element('span', { textContent: slider.label }),
    element('input', {
      type: 'range', min: 0, max: slider.steps - 1,
      oninput: (event) => control('step', event.target.valueAsNumber, { axis: slider.axis }),
    }),
    element('output'),
  );
}

/** Make rows only when there are others, as that would end a drag. */
function rebuild(parent, items, key, makeRow) {
  const wanted = JSON.stringify(items.map(key));
  if (parent.dataset.rows === wanted) return;
  parent.dataset.rows = wanted;
  parent.replaceChildren(...items.map(makeRow));
}

function setValue(input, value) {
  if (!input.matches(':active')) input.value = value;
}

function onState(newState) {
  state = newState;
  $('ndisplay').setAttribute('aria-pressed', state.ndisplay === 3);
  $('grid').setAttribute('aria-pressed', state.grid);
  canvas.style.cursor = state.cursor;
  rebuild($('layers'), state.layers, (l) => [l.name, l.type], layerRow);
  state.layers.forEach((layer, i) => {
    const row = $('layers').children[i];
    row.classList.toggle('active', layer.active);
    row.querySelector('[name=visible]').checked = layer.visible;
    setValue(row.querySelector('[name=opacity]'), layer.opacity);
    setValue(row.querySelector('[name=mode]'), layer.mode);
    row.querySelector('[name=mode]').hidden = !layer.active;
  });
  rebuild($('sliders'), state.sliders, (s) => [s.axis, s.label, s.steps], sliderRow);
  state.sliders.forEach((slider, i) => {
    const row = $('sliders').children[i];
    setValue(row.querySelector('input'), slider.step);
    row.querySelector('output').textContent = `${slider.step} / ${slider.steps - 1}`;
  });
}

// ── Start ───────────────────────────────────────────────────────────────────

const canvasSize = () => {
  const box = canvas.parentElement.getBoundingClientRect();
  return {
    width: Math.max(1, Math.round(box.width)), height: Math.max(1, Math.round(box.height)),
    ratio: devicePixelRatio,
  };
};

async function start() {
  const { render } = await (await fetch('settings.json')).json();
  const { start: startShowing } = await import(render === 'server' ? './video.js' : './browser.js');
  const { width, height, ratio } = canvasSize();
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  show = await startShowing(canvas, fail);

  socket = new WebSocket(`${location.protocol === 'https:' ? 'wss' : 'ws'}://${location.host}/socket`);
  socket.binaryType = 'arraybuffer';
  socket.onopen = () => {
    showMessage('');
    send({ type: 'hello', ...canvasSize() });
    new ResizeObserver(() => send({ type: 'resize', ...canvasSize() })).observe(canvas.parentElement);
  };
  let replaced = false;
  socket.onmessage = ({ data }) => {
    if (typeof data !== 'string') return onFrame(data);
    const message = JSON.parse(data);
    if (message.type === 'state') onState(message);
    if (message.type === 'replaced') replaced = true;
    if (replaced) showMessage('napari was opened in another page. Reload to bring it back here.');
  };
  socket.onclose = () => showMessage('napari has stopped. Reload once it runs again.');
}

start().catch((error) => {
  showMessage(String(error.message ?? error));
  fail(error);
});
