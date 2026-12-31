// What the browser examples have in common: the page, the camera, and loading a dataset.

import { Contrast } from './contrast.js';
import { DATASETS } from './datasets.js';
import { openOmeZarr } from './ome_zarr.js';
import { TileLoader } from './tile_loader.js';
import { listenToTouch } from './touch.js';

const GIB = 1024 ** 3;

// Tablets and phones close pages that use much memory.
const HAS_LITTLE_MEMORY = matchMedia('(pointer: coarse)').matches;

const CHANNEL_COLORS = [
    [255, 0, 0], [0, 255, 0], [0, 128, 255],
    [255, 0, 255], [0, 255, 255], [255, 255, 0], [255, 255, 255],
];

const element = id => document.getElementById(id);

/** 256 RGBA colors from black to a channel's. `alpha` returns the opacity of each. */
export function channelColormap(channel, alpha) {
    const rgb = CHANNEL_COLORS[channel % CHANNEL_COLORS.length];
    const lut = new Uint8Array(256 * 4);
    for (let i = 0; i < 256; i++) {
        lut.set([...rgb.map(value => Math.round(value * i / 255)), alpha(i)], i * 4);
    }
    return lut;
}

function setStatus(message, state) {
    element('status-text').textContent = message;
    element('status-text').className = `status-${state}`;
}

/** The ratio of pixels also changes on another screen, where the canvas may keep its size. */
function onRatioChange(callback) {
    matchMedia(`(resolution: ${devicePixelRatio}dppx)`).addEventListener('change', () => {
        callback();
        onRatioChange(callback);
    }, { once: true });
}

/** How many tiles fit in `bytes`. They're in a 3D texture, so there's room for a whole grid of them. */
function tilesThatFit(bytes, [depth, height, width]) {
    const tileBytes = depth * height * width * 2; // 16-bit
    let tiles = Math.floor(bytes / tileBytes);
    const slots = side => side * side * Math.ceil(tiles / (side * side));
    while (tiles > 1 && slots(Math.ceil(Math.cbrt(tiles))) * tileBytes > bytes) tiles--;
    return Math.max(tiles, 1);
}

/**
 * A page with a viewer. What to show is up to the example:
 *
 * - `createVisual(app, levels, maxTiles, channel)` makes the visual of one channel.
 * - `applySettings(app)` sets what the page's controls say. Called with new visuals.
 * - `onDataset(app)`, if any, resets what depends on the dataset.
 * - `onDrag(app, dx, dy, { buttons, shiftKey })` handles drags with the left and right buttons.
 *   Two fingers are the right button, and three are that with Shift.
 */
export class App {
    bovista = null;
    viewer = null;
    /** From `openOmeZarr`. */
    dataset = null;
    /** One per channel of the dataset. */
    visuals = [];
    contrast = new Contrast(() => this.#applyContrast());

    #example;
    #canvas = element('canvas');
    #loader = null;
    /** Of the dataset. */
    #name = '';
    /** Whether the GPU had an error with these visuals. More follow from the first. */
    #hasFailed = false;
    #newestLoad = 0;

    constructor(example) {
        this.#example = example;
    }

    async start() {
        try {
            if (!navigator.gpu) throw new Error('This browser has no WebGPU');
            setStatus('Loading bovista…', 'loading');
            this.bovista = await import('../../pkg/bovista.js');
            await this.bovista.default();
            this.#resizeCanvas(); // the viewer starts with the canvas's size
            this.viewer = await this.bovista.Viewer.new('canvas');
        } catch (error) {
            console.error(error);
            setStatus(`Error: ${error.message ?? error}`, 'error');
            return;
        }
        const resize = () => {
            this.#resizeCanvas();
            this.viewer.resize(this.#canvas.width, this.#canvas.height);
        };
        new ResizeObserver(resize).observe(this.#canvas);
        onRatioChange(resize);
        this.#listen();
        this.#render();
        setInterval(() => this.#showStats(), 500);
        setStatus('Ready. Select a dataset', 'ready');
    }

    /** Whether the camera is orthographic. */
    get orthographic() {
        return this.viewer.getCameraProjectionMode() === this.bovista.ProjectionMode.Orthographic;
    }

    async #load({ name, ...source }) {
        const load = ++this.#newestLoad;
        setStatus(`Loading ${name}…`, 'loading');
        try {
            const dataset = await openOmeZarr(source);
            const contrast = await dataset.sampleContrast().catch(error => {
                console.warn('No sample for the contrast, so showing the full range:', error);
                return Array(dataset.channels).fill([0, 1]);
            });
            if (load !== this.#newestLoad) return;
            this.dataset = dataset;
            this.#frameCamera();
            document.querySelectorAll('[data-needs-dataset]').forEach(control => { control.disabled = false; });
            this.contrast.reset(contrast);
            this.#example.onDataset?.(this);
            this.#name = name;
            this.#createVisuals();
            setStatus(name, 'ready');
        } catch (error) {
            if (load !== this.#newestLoad) return;
            console.error(error);
            setStatus(`Couldn't load ${name}: ${error.message ?? error}`, 'error');
        }
    }

    #createVisuals() {
        // Free what's there first: there may not be memory for both.
        this.#loader?.stop();
        this.viewer.clearVisuals();
        this.visuals.forEach(visual => visual.free());
        this.visuals = [];
        this.viewer.takeError(); // it was about those
        this.#hasFailed = false;

        const { levels, tileSize, channels } = this.dataset;
        const { Additive } = this.bovista.BlendMode;
        // Each channel has a texture of its own, and WebGPU can't have larger ones than 4 GiB.
        const budget = Math.min(Number(element('vram-budget').value) / channels, 4) * GIB;
        // Small datasets don't need all of it.
        const tiles = levels.reduce((sum, { volumeSize }) =>
            sum + volumeSize.reduce((product, size, axis) => product * Math.ceil(size / tileSize[axis]), 1), 0);
        const maxTiles = Math.min(tilesThatFit(budget, tileSize), tiles);
        element('max-chunks-display').textContent = maxTiles;

        for (let channel = 0; channel < channels; channel++) {
            // The visual takes these, so they can't be shared.
            const metadata = levels.map(level => new this.bovista.LevelMetadata(
                level.volumeSize, tileSize, level.voxelSize, level.translation,
            ));
            const visual = this.#example.createVisual(this, metadata, maxTiles, channel);
            if (channels > 1) visual.setBlendMode(Additive);
            visual.addTo(this.viewer);
            this.visuals.push(visual);
        }
        this.#applyContrast();
        this.#example.applySettings(this);
        // Each tile takes a whole chunk, which can be larger, until it's loaded.
        const maxPending = HAS_LITTLE_MEMORY ? Math.max(Math.floor(GIB / 8 / this.dataset.chunkBytes), 2) : Infinity;
        this.#loader = new TileLoader(this.visuals, this.dataset.readTile, maxPending);
    }

    #frameCamera() {
        const { center: [x, y, z], extent } = this.dataset;
        this.viewer.setCameraClipPlanes(extent * 0.001, extent * 100);
        this.viewer.setCameraPosition(x, y, z + extent * 1.5);
        this.viewer.setCameraTarget(x, y, z);
        this.viewer.setCameraOrthoHeight(extent * 1.1);
    }

    #applyContrast() {
        this.visuals.forEach((visual, channel) => {
            const { min, max } = this.contrast.limits[channel];
            visual.setContrast(min, max);
        });
    }

    #resizeCanvas() {
        const { width, height } = this.#canvas.getBoundingClientRect();
        this.#canvas.width = Math.max(Math.floor(width * devicePixelRatio), 1);
        this.#canvas.height = Math.max(Math.floor(height * devicePixelRatio), 1);
    }

    #listen() {
        const picker = element('dataset-select');
        for (const [key, { name }] of Object.entries(DATASETS)) picker.add(new Option(name, key));
        element('load-btn').disabled = false;
        if (HAS_LITTLE_MEMORY) element('vram-budget').value = '0.5';
        element('load-btn').addEventListener('click', () => {
            if (picker.value) this.#load(DATASETS[picker.value]);
        });
        element('vram-budget').addEventListener('change', () => {
            if (!this.dataset) return;
            this.#createVisuals();
            setStatus(this.#name, 'ready');
        });

        const canvas = this.#canvas;
        let last = null;
        canvas.addEventListener('pointerdown', event => {
            if (event.pointerType === 'touch') return; // see below
            // So that drags go on outside of the canvas, and end there
            canvas.setPointerCapture(event.pointerId);
            last = { x: event.clientX, y: event.clientY };
        });
        canvas.addEventListener('pointermove', event => {
            if (event.pointerType === 'touch' || !event.isPrimary || !canvas.hasPointerCapture(event.pointerId)) return;
            const dx = event.clientX - last.x, dy = event.clientY - last.y;
            last = { x: event.clientX, y: event.clientY };
            if (event.buttons & 4) this.contrast.drag(dx, dy);
            else this.#example.onDrag(this, dx, dy, event);
        });
        listenToTouch(canvas, {
            onDrag: (dx, dy, fingers) => {
                this.#example.onDrag(this, dx, dy, { buttons: fingers > 1 ? 2 : 1, shiftKey: fingers > 2 });
            },
            onPinch: ratio => this.viewer.zoomCamera(-Math.log(ratio) / Math.log(1.001)),
        });
        canvas.addEventListener('wheel', event => {
            event.preventDefault();
            this.viewer.zoomCamera(event.deltaY);
        });
        canvas.addEventListener('contextmenu', event => event.preventDefault());
        canvas.addEventListener('mousedown', event => {
            if (event.button === 1) event.preventDefault(); // scrolling with the middle button
        });

        document.addEventListener('keydown', event => {
            const typing = event.target.matches?.('select, input[type="number"]');
            if (event.key.toLowerCase() !== 'd' || typing || event.metaKey || event.ctrlKey || event.altKey) return;
            element('debug-mode').click();
        });
    }

    #render() {
        try {
            this.viewer.renderFrame();
        } catch (error) {
            // After a panic in Rust, every other call fails too.
            console.error(error);
            setStatus(`Stopped drawing: ${error.message ?? error}`, 'error');
            this.#loader?.stop();
            return;
        }
        requestAnimationFrame(() => this.#render());
    }

    #showStats() {
        const error = this.viewer.takeError();
        if (error && !this.#hasFailed) {
            this.#hasFailed = true;
            setStatus(error === 'Out of Memory'
                ? 'Not enough GPU memory. Try a smaller VRAM budget'
                : `GPU error: ${error}`, 'error');
        }

        const stats = this.visuals.map(visual => visual.getStats());
        const sum = index => stats.reduce((total, values) => total + values[index], 0);
        element('loaded-chunks').textContent = sum(0);
        element('visible-chunks').textContent = sum(1);
        element('pending-loads').textContent = this.#loader?.pendingCount ?? 0;
    }
}
