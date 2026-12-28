const SLIDER_STEPS = 1000;
const MIN_WIDTH = 0.001;

const element = id => document.getElementById(id);

/**
 * Contrast limits of each channel, from 0 to 1, and controls for those of one channel. The
 * sliders go up to the ceiling, so that they can be precise if the data uses a small part
 * of its type's range.
 */
export class Contrast {
    /** `{ min, max, ceiling }` of each channel */
    limits = [];
    #auto = [];
    #onChange;

    constructor(onChange) {
        this.#onChange = onChange;
        const slider = id => element(id).valueAsNumber / SLIDER_STEPS * this.#shown.ceiling;
        element('contrast-min').addEventListener('input', () => {
            this.#set({ min: Math.min(slider('contrast-min'), this.#shown.max) });
        });
        element('contrast-max').addEventListener('input', () => {
            this.#set({ max: Math.max(slider('contrast-max'), this.#shown.min) });
        });
        element('contrast-ceiling').addEventListener('change', event => {
            const { min, max, ceiling: before } = this.#shown;
            const ceiling = Math.min(Math.max(event.target.valueAsNumber || before, MIN_WIDTH), 1);
            this.#set({ min: Math.min(min, ceiling), max: Math.min(max, ceiling), ceiling });
        });
        element('auto-contrast-btn').addEventListener('click', () => this.#set(this.#auto[this.#channel]));
        element('contrast-channel').addEventListener('change', () => this.#show());
    }

    /** Start again, with limits `[min, max]` for each channel, which are also those of the Auto button. */
    reset(auto) {
        this.#auto = auto.map(([min, max]) => ({ min, max, ceiling: Math.min(Math.max(max * 1.1, MIN_WIDTH), 1) }));
        this.limits = [...this.#auto];
        element('contrast-channel').replaceChildren(...auto.map((_, channel) => new Option(`Channel ${channel}`, channel)));
        element('contrast-channel').hidden = auto.length === 1;
        this.#show();
    }

    /** To the right is darker, and down is less contrast. */
    drag(dx, dy) {
        if (!this.#shown) return;
        const { min, max, ceiling } = this.#shown;
        const step = 0.002 * ceiling;
        const center = (min + max) / 2 + dx * step;
        const width = Math.max(max - min + dy * step, MIN_WIDTH);
        const newMax = center + width / 2;
        this.#set({
            min: center - width / 2,
            max: newMax,
            ceiling: newMax > ceiling ? Math.min(newMax * 1.1, 1) : ceiling,
        });
    }

    get #channel() {
        return Number(element('contrast-channel').value);
    }

    get #shown() {
        return this.limits[this.#channel];
    }

    #set(change) {
        this.limits[this.#channel] = { ...this.#shown, ...change };
        this.#show();
        this.#onChange();
    }

    #show() {
        const { min, max, ceiling } = this.#shown;
        element('contrast-min').value = min / ceiling * SLIDER_STEPS;
        element('contrast-max').value = max / ceiling * SLIDER_STEPS;
        element('contrast-min-value').textContent = min.toFixed(4);
        element('contrast-max-value').textContent = max.toFixed(4);
        element('contrast-ceiling').value = ceiling.toFixed(4);
    }
}
