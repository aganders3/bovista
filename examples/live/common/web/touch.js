// How far fingers move, in pixels, before it's clear what they're doing
const THRESHOLD = 10;

/**
 * What fingers on `target` do. Two or more either pinch or drag, whichever they do first.
 *
 * - `onDrag(dx, dy, fingers)` is for one or more fingers that move together.
 * - `onPinch(ratio)` is above 1 if they move apart.
 */
export function listenToTouch(target, { onDrag, onPinch }) {
    const touches = new Map(); // position by pointer
    let fingers = 0; // the most there were since the first one came
    let kind = null; // 'drag' or 'pinch', once that's clear
    let last = null;

    const measure = () => {
        const points = [...touches.values()];
        const mean = values => values.reduce((sum, value) => sum + value, 0) / points.length;
        const x = mean(points.map(point => point.x)), y = mean(points.map(point => point.y));
        return { x, y, spread: mean(points.map(point => Math.hypot(point.x - x, point.y - y))) };
    };

    target.addEventListener('pointerdown', event => {
        if (event.pointerType !== 'touch') return;
        touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
        fingers = Math.max(fingers, touches.size);
        kind = fingers === 1 ? 'drag' : null;
        last = measure();
    });
    target.addEventListener('pointermove', event => {
        if (!touches.has(event.pointerId)) return;
        touches.set(event.pointerId, { x: event.clientX, y: event.clientY });
        // Fingers don't all leave at once, and the last ones shouldn't do something else.
        if (touches.size < fingers) return;
        const now = measure();
        if (!kind) {
            if (Math.abs(now.spread - last.spread) > THRESHOLD / 2) kind = 'pinch';
            else if (Math.hypot(now.x - last.x, now.y - last.y) > THRESHOLD) kind = 'drag';
            else return;
        }
        if (kind === 'drag') onDrag(now.x - last.x, now.y - last.y, fingers);
        else if (now.spread > 0 && last.spread > 0) onPinch(now.spread / last.spread);
        last = now;
    });
    for (const type of ['pointerup', 'pointercancel']) {
        target.addEventListener(type, event => {
            touches.delete(event.pointerId);
            if (touches.size === 0) fingers = 0;
        });
    }
}
