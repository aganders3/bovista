const SLIDER_STEPS = 1000;
const MIN_WIDTH = 0.001;

const element = id => document.getElementById(id);

/**
 * Contrast limits, from 0 to 1, and their controls. The sliders go up to the ceiling, so
 * that they can be precise if the data uses a small part of its type's range.
 */
export class Contrast {
    min = 0;
    max = 1;
    #ceiling = 1;
    #onChange;

    /** `sample` returns a promise of limits for the Auto button. */
    constructor(onChange, sample) {
        this.#onChange = onChange;
        const limit = id => element(id).valueAsNumber / SLIDER_STEPS * this.#ceiling;
        element('contrast-min').addEventListener('input', () => this.#set(Math.min(limit('contrast-min'), this.max), this.max));
        element('contrast-max').addEventListener('input', () => this.#set(this.min, Math.max(limit('contrast-max'), this.min)));
        element('contrast-ceiling').addEventListener('change', event => {
            const ceiling = Math.min(Math.max(event.target.valueAsNumber || this.#ceiling, MIN_WIDTH), 1);
            this.#set(Math.min(this.min, ceiling), Math.min(this.max, ceiling), ceiling);
        });
        element('auto-contrast-btn').addEventListener('click', async () => {
            const limits = await sample();
            if (limits) this.#set(...limits, Math.min(Math.max(limits[1] * 1.1, MIN_WIDTH), 1));
        });
    }

    reset() {
        this.#set(0, 1, 1);
    }

    /** To the right is darker, and down is less contrast. */
    drag(dx, dy) {
        const step = 0.002 * this.#ceiling;
        const center = (this.min + this.max) / 2 + dx * step;
        const width = Math.max(this.max - this.min + dy * step, MIN_WIDTH);
        const max = center + width / 2;
        this.#set(center - width / 2, max, max > this.#ceiling ? Math.min(max * 1.1, 1) : this.#ceiling);
    }

    #set(min, max, ceiling = this.#ceiling) {
        this.min = min;
        this.max = max;
        this.#ceiling = ceiling;
        element('contrast-min').value = min / ceiling * SLIDER_STEPS;
        element('contrast-max').value = max / ceiling * SLIDER_STEPS;
        element('contrast-min-value').textContent = min.toFixed(4);
        element('contrast-max-value').textContent = max.toFixed(4);
        element('contrast-ceiling').value = ceiling.toFixed(4);
        this.#onChange();
    }
}
