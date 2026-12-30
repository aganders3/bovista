// Mouse and keys, which napari handles itself.
import { useEffect, type RefObject } from 'react';
import { send } from './connection';
import { isMac } from './lib/utils';
import { getStore } from './store';

type Modified = MouseEvent | KeyboardEvent;

/** Whether the key for shortcuts is held: Command on a Mac, else Control. */
const hasMod = (event: Modified) => (isMac ? event.metaKey : event.ctrlKey);

function modifiers(event: Modified) {
  // like Qt, call the Mac's command key Control
  const meta = isMac ? event.ctrlKey : event.metaKey;
  const held = { Shift: event.shiftKey, Control: hasMod(event), Alt: event.altKey, Meta: meta };
  return Object.entries(held).filter(([, isHeld]) => isHeld).map(([name]) => name);
}

const KEY_NAMES: Record<string, string> = {
  ArrowLeft: 'Left', ArrowRight: 'Right', ArrowUp: 'Up', ArrowDown: 'Down', ' ': 'Space',
};

/** Whether napari has a shortcut for this with the active layer. The browser keeps the others. */
function isShortcut(event: KeyboardEvent) {
  const { catalog, viewer } = getStore();
  const type = viewer?.layers.find((layer) => layer.id === viewer.active?.id)?.type;
  const key = KEY_NAMES[event.key] ?? (event.key.length === 1 ? event.key.toUpperCase() : event.key);
  const parts = new Set([key]);
  if (event.shiftKey) parts.add('Shift');
  if (event.altKey) parts.add('Alt');
  if (hasMod(event)) parts.add('Mod');
  return catalog.shortcuts.some(
    (shortcut) => (!shortcut.layer || shortcut.layer === type)
      && shortcut.keys.some((keys) => keys.length === parts.size && keys.every((k) => parts.has(k))),
  );
}

const TYPED_IN = 'input, textarea, select, [contenteditable]';
const HAS_OWN_KEYS = '[role=dialog], [role=menu], [role=listbox], [role=slider]';

function belongsToPage(event: KeyboardEvent) {
  const target = event.target as Element;
  if (!target.closest || event.isComposing) return true;
  if (target.closest(TYPED_IN) || target.closest(HAS_OWN_KEYS) || event.key === 'Tab') return true;
  if ((event.key === ' ' || event.key === 'Enter') && target.closest('button, [role=button]')) return true;
  return hasMod(event) && !isShortcut(event);
}

export function useInput(ref: RefObject<HTMLCanvasElement | null>) {
  useEffect(() => {
    const canvas = ref.current!;
    const stop = new AbortController();
    const options = { signal: stop.signal };

    /** From the page to napari's canvas, which is scaled if napari has a window too. */
    const locate = (x: number, y: number) => {
      const box = canvas.getBoundingClientRect();
      const width = getStore().viewer?.size?.[1];
      const scale = width ? width / box.width : 1;
      return { x: (x - box.left) * scale, y: (y - box.top) * scale, scale };
    };

    const sendMouse = (event: MouseEvent, name: string, extra = {}) => {
      const { x, y } = locate(event.clientX, event.clientY);
      send({
        type: 'mouse', event: name, x, y,
        button: event.button, buttons: event.buttons, modifiers: modifiers(event), ...extra,
      });
    };

    // A mouse button has the bit of the same index in `buttons`.
    const BITS = [1, 4, 2, 8, 16];
    let held = 0; // the buttons that napari has as pressed, as in `buttons`
    /** Release what isn't held any more, as browsers don't always say so when it happens. */
    const releaseOthers = (event: MouseEvent, buttons = event.buttons) => {
      BITS.forEach((bit, button) => {
        if (!(held & bit) || buttons & bit) return;
        held &= ~bit;
        sendMouse(event, 'release', { button, buttons: held });
      });
    };

    // One finger is the mouse, two move and zoom the camera. As the second comes a
    // little later, the first only presses once it moves or lifts.
    const fingers = new Map<number, PointerEvent>();
    let press: PointerEvent | undefined; // what napari hasn't heard of yet
    let tap: PointerEvent | undefined; // the last one, which another makes a double click
    let isPinching = false; // until all fingers are gone
    let isTouch = false; // browsers make mouse events of those too
    const sendPress = () => {
      if (!press) return;
      const isSecond = tap && press.timeStamp - tap.timeStamp < 400
        && Math.hypot(press.clientX - tap.clientX, press.clientY - tap.clientY) < 30;
      sendMouse(press, isSecond ? 'double_click' : 'press');
      tap = isSecond ? undefined : press;
      press = undefined;
    };
    const measure = () => {
      const [a, b] = [...fingers.values()];
      return {
        x: (a.clientX + b.clientX) / 2, y: (a.clientY + b.clientY) / 2,
        size: Math.max(Math.hypot(a.clientX - b.clientX, a.clientY - b.clientY), 10),
      };
    };

    canvas.addEventListener('pointerdown', (event) => {
      canvas.focus();
      canvas.setPointerCapture(event.pointerId);
      isTouch = event.pointerType === 'touch';
      if (!isTouch) return; // mousedown comes next
      fingers.set(event.pointerId, event);
      if (fingers.size === 1) {
        press = event;
      } else if (!isPinching) {
        if (!press) sendMouse(event, 'release', { button: 0, buttons: 0 });
        press = undefined;
        isPinching = true;
      }
    }, options);
    canvas.addEventListener('pointermove', (event) => {
      if (event.pointerType !== 'touch') releaseOthers(event);
      if (!isPinching) {
        if (getStore().isViewOnly && !event.buttons) return; // there it only drags
        if (press && Math.hypot(event.clientX - press.clientX, event.clientY - press.clientY) < 5) return;
        sendPress();
        sendMouse(event, 'move');
      } else if (fingers.size === 2 && fingers.has(event.pointerId)) {
        const before = measure();
        fingers.set(event.pointerId, event);
        const after = measure();
        const { x, y, scale } = locate(after.x, after.y);
        send({
          type: 'pinch', x, y, dx: (after.x - before.x) * scale, dy: (after.y - before.y) * scale,
          scale: after.size / before.size,
        });
      } else if (fingers.has(event.pointerId)) {
        fingers.set(event.pointerId, event);
      }
    }, options);
    // Unlike the pointer's, these come for each button, and know what a double click is.
    canvas.addEventListener('mousedown', (event) => {
      if (isTouch) return;
      const bit = BITS[event.button];
      releaseOthers(event, event.buttons & ~bit); // this one too, if its release got lost
      held |= bit;
      // like Qt, the second press is the double click
      sendMouse(event, event.detail && event.detail % 2 === 0 ? 'double_click' : 'press', { buttons: held });
    }, options);
    canvas.addEventListener('mouseup', (event) => {
      if (!isTouch) releaseOthers(event, event.buttons & ~BITS[event.button]);
    }, options);
    const lift = (event: PointerEvent) => {
      if (event.pointerType !== 'touch') {
        if (event.type === 'pointercancel') releaseOthers(event, 0);
        return;
      }
      fingers.delete(event.pointerId);
      if (!isPinching) {
        sendPress();
        sendMouse(event, 'release', { button: Math.max(event.button, 0), buttons: event.buttons });
      } else if (!fingers.size) {
        isPinching = false;
      }
    };
    canvas.addEventListener('pointerup', lift, options);
    canvas.addEventListener('pointercancel', lift, options);
    canvas.addEventListener('pointerleave', () => !getStore().isViewOnly && send({ type: 'leave' }), options);
    canvas.addEventListener('contextmenu', (event) => event.preventDefault(), options);
    canvas.addEventListener('wheel', (event) => {
      event.preventDefault();
      const unit = [1, 33, 400][event.deltaMode]; // pixels, lines or pages
      // Qt has 120 per notch, browsers about 100 pixels, the other way around
      sendMouse(event, 'wheel', { dx: -1.2 * unit * event.deltaX, dy: -1.2 * unit * event.deltaY });
    }, { passive: false, ...options });

    const pressed = new Map<string, string>(); // by the key on the keyboard, as Shift changes `key`
    window.addEventListener('keydown', (event) => {
      if (getStore().isViewOnly || belongsToPage(event)) return;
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
