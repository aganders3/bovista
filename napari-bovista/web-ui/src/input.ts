// Mouse and keys, which napari handles itself.
import { useEffect, type RefObject } from 'react';
import { send } from './connection';
import { isMac } from './lib/utils';
import { getStore } from './store';

type Modified = MouseEvent | KeyboardEvent;

function modifiers(event: Modified) {
  // like Qt, call the Mac's command key Control
  const [control, meta] = isMac ? [event.metaKey, event.ctrlKey] : [event.ctrlKey, event.metaKey];
  const held = { Shift: event.shiftKey, Control: control, Alt: event.altKey, Meta: meta };
  return Object.entries(held).filter(([, isHeld]) => isHeld).map(([name]) => name);
}

const KEY_NAMES: Record<string, string> = {
  ArrowLeft: 'Left', ArrowRight: 'Right', ArrowUp: 'Up', ArrowDown: 'Down', ' ': 'Space',
};

/** Whether napari has a shortcut for this with the active layer. The browser keeps the others. */
function isShortcut(event: KeyboardEvent) {
  const { catalog, viewer } = getStore();
  const type = viewer?.layers.find((layer) => layer.active)?.type;
  const key = KEY_NAMES[event.key] ?? (event.key.length === 1 ? event.key.toUpperCase() : event.key);
  const parts = new Set([key]);
  if (event.shiftKey) parts.add('Shift');
  if (event.altKey) parts.add('Alt');
  if (isMac ? event.metaKey : event.ctrlKey) parts.add('Mod');
  return catalog.shortcuts.some(
    (shortcut) => (!shortcut.layer || shortcut.layer === type)
      && shortcut.keys.some((keys) => keys.length === parts.size && keys.every((k) => parts.has(k))),
  );
}

const TYPED_IN = 'input, textarea, select, [contenteditable]';
const HAS_OWN_KEYS = '[role=dialog], [role=alertdialog], [role=menu], [role=listbox], [role=slider]';

function belongsToPage(event: KeyboardEvent) {
  const target = event.target as Element;
  if (!target.closest || event.isComposing) return true;
  if (target.closest(TYPED_IN) || target.closest(HAS_OWN_KEYS) || event.key === 'Tab') return true;
  if ((event.key === ' ' || event.key === 'Enter') && target.closest('button, [role=button]')) return true;
  const isCombination = isMac ? event.metaKey : event.ctrlKey;
  return isCombination && !isShortcut(event);
}

export function useInput(ref: RefObject<HTMLCanvasElement | null>) {
  useEffect(() => {
    const canvas = ref.current!;
    const stop = new AbortController();
    const options = { signal: stop.signal };

    const sendMouse = (event: MouseEvent, name: string, extra = {}) => {
      const box = canvas.getBoundingClientRect();
      send({
        type: 'mouse', event: name, x: event.clientX - box.left, y: event.clientY - box.top,
        button: event.button, buttons: event.buttons, modifiers: modifiers(event), ...extra,
      });
    };
    canvas.addEventListener('pointerdown', (event) => {
      canvas.focus();
      canvas.setPointerCapture(event.pointerId);
      sendMouse(event, 'press');
    }, options);
    canvas.addEventListener('pointermove', (event) => sendMouse(event, 'move'), options);
    canvas.addEventListener('pointerup', (event) => sendMouse(event, 'release'), options);
    canvas.addEventListener('pointerleave', () => send({ type: 'leave' }), options);
    canvas.addEventListener('dblclick', (event) => sendMouse(event, 'double_click'), options);
    canvas.addEventListener('contextmenu', (event) => event.preventDefault(), options);
    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      const unit = [1, 33, 400][event.deltaMode]; // pixels, lines or pages
      // Qt has 120 per notch, browsers about 100 pixels, the other way around
      sendMouse(event, 'wheel', { dx: -1.2 * unit * event.deltaX, dy: -1.2 * unit * event.deltaY });
    }, { passive: false, ...options });

    const pressed = new Map<string, string>(); // by the key on the keyboard, as Shift changes `key`
    window.addEventListener('keydown', (event) => {
      if (belongsToPage(event)) return;
      event.preventDefault();
      if (event.repeat && event.key === ' ') return;
      pressed.set(event.code, event.key);
      send({ type: 'key', event: 'press', key: event.key, modifiers: modifiers(event) });
    }, options);
    const release = (code: string, held: string[] = []) => {
      send({ type: 'key', event: 'release', key: pressed.get(code), modifiers: held });
      pressed.delete(code);
    };
    window.addEventListener('keyup', (event) => {
      if (pressed.has(event.code)) release(event.code, modifiers(event));
      // while Command is held, Macs don't say that other keys went up
      if (event.key === 'Meta') [...pressed.keys()].forEach((code) => release(code));
    }, options);
    window.addEventListener('blur', () => [...pressed.keys()].forEach((code) => release(code)), options);
    return () => stop.abort();
  }, [ref]);
}
