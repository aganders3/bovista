import { App, channelColormap } from '../../common/web/app.js';

const element = id => document.getElementById(id);

// Checkboxes for debugging, of which one can be on, and bovista's names for them
const DEBUG_VIEWS = { 'debug-mode': 'lodTint', 'atlas-debug-mode': 'atlas', 'step-debug-mode': 'steps' };
// Controls that only some modes have
const MODE_CONTROLS = { 'density-scale-group': 'translucent', 'attenuation-group': 'mip', 'iso-threshold-group': 'iso' };

function createVisual({ bovista, viewer, dataset }, levels, maxTiles, channel) {
    const volume = new bovista.Volume(viewer, levels, maxTiles);
    // Opacity follows the value, so that dim voxels don't hide bright ones behind them.
    if (dataset.channels > 1) volume.setColormap(channelColormap(channel, value => value));
    return volume;
}

/** What the volumes look like, as the page's controls say. */
function rendering({ dataset }) {
    const multiplier = 10 ** (element('density-scale').valueAsNumber / 10);
    const attenuation = element('attenuation').valueAsNumber / 10;
    const threshold = element('iso-threshold').valueAsNumber / 1000;
    element('density-scale-value').textContent = `${multiplier.toFixed(multiplier < 10 ? 2 : 1)}×`;
    element('attenuation-value').textContent = attenuation.toFixed(1);
    element('iso-threshold-value').textContent = threshold.toFixed(3);

    const type = element('render-mode').value;
    switch (type) {
        case 'translucent': {
            // Density is per unit of length. This makes it 0.5 per voxel.
            const voxels = Math.max(...dataset.levels[0].volumeSize);
            const debug = Object.keys(DEBUG_VIEWS).find(id => element(id).checked);
            return { type, densityScale: 0.5 * voxels / dataset.extent * multiplier, debug: DEBUG_VIEWS[debug] ?? null };
        }
        case 'mip': return { type, attenuation };
        case 'iso': return { type, threshold };
        default: return { type };
    }
}

function applySettings(app) {
    const type = element('render-mode').value;
    for (const [id, mode] of Object.entries(MODE_CONTROLS)) element(id).hidden = type !== mode;
    for (const id of Object.keys(DEBUG_VIEWS)) element(id).disabled = type !== 'translucent';

    const lodBias = element('lod-bias').valueAsNumber / 10;
    const stepSize = element('step-size').valueAsNumber / 100;
    element('lod-bias-value').textContent = lodBias.toFixed(1);
    element('step-size-value').textContent = stepSize.toFixed(2);
    const look = rendering(app);
    for (const volume of app.visuals) {
        volume.setLodBias(lodBias);
        volume.setRelativeStepSize(stepSize);
        volume.setRendering(look);
    }
}

function onDrag({ viewer }, dx, dy, { buttons }) {
    if (buttons & 1) viewer.orbitCamera(dx * 0.005, dy * 0.005);
}

const app = new App({ createVisual, applySettings, onDrag });

for (const id of ['render-mode', 'lod-bias', 'step-size', 'density-scale', 'attenuation', 'iso-threshold']) {
    element(id).addEventListener('input', () => applySettings(app));
}
for (const id of Object.keys(DEBUG_VIEWS)) {
    element(id).addEventListener('input', event => {
        for (const other of Object.keys(DEBUG_VIEWS)) {
            if (other !== id) element(other).checked = false;
        }
        applySettings(app);
    });
}

app.start();
