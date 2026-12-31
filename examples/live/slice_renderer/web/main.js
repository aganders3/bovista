import { App, channelColormap } from '../../common/web/app.js';

const element = id => document.getElementById(id);

// Where the slice is, relative to the center of the volume
let slice = { angleX: 0, angleY: 0, offset: 0 };

function createVisual({ bovista, viewer, dataset }, levels, maxTiles, channel) {
    const image = new bovista.Image(viewer, levels, maxTiles);
    if (dataset.channels > 1) image.setColormap(channelColormap(channel, () => 255));
    return image;
}

function applySettings(app) {
    const lodBias = element('lod-bias').valueAsNumber / 10;
    element('lod-bias-value').textContent = lodBias.toFixed(1);
    for (const image of app.visuals) {
        image.setLodBias(lodBias);
        image.setDebugMode(element('debug-mode').checked);
    }
    applySlice(app);
}

function applySlice(app) {
    const { center, extent } = app.dataset;
    let normal;
    for (const image of app.visuals) {
        normal = image.setSliceFromAngles(...center, slice.angleX, slice.angleY, slice.offset);
    }
    // Without perspective, look at the slice from the front.
    if (app.orthographic) app.viewer.alignCameraToSlice(...center, ...normal, extent * 2);
    element('slice-offset').textContent = slice.offset.toFixed(extent < 1 ? 6 : extent < 10 ? 3 : 1);
}

function onDataset() {
    slice = { angleX: 0, angleY: 0, offset: 0 };
}

function onDrag(app, dx, dy, { buttons, shiftKey }) {
    if (buttons & 2) {
        if (!app.dataset) return;
        if (shiftKey) slice.angleX += dy * 0.01;
        else if (Math.abs(dx) > Math.abs(dy)) slice.offset += dx * app.dataset.extent / element('canvas').clientHeight;
        else slice.angleY += dy * 0.01;
        applySlice(app);
    } else if (app.orthographic) {
        const unitsPerPixel = app.viewer.getCameraOrthoHeight() / element('canvas').clientHeight;
        app.viewer.panCamera(-dx * unitsPerPixel, dy * unitsPerPixel);
    } else {
        app.viewer.orbitCamera(dx * 0.005, dy * 0.005);
    }
}

const app = new App({ createVisual, applySettings, onDataset, onDrag });

for (const id of ['lod-bias', 'debug-mode']) {
    element(id).addEventListener('input', () => applySettings(app));
}

element('projection-toggle').addEventListener('click', event => {
    const { Orthographic, Perspective } = app.bovista.ProjectionMode;
    app.viewer.setCameraProjectionMode(app.orthographic ? Perspective : Orthographic);
    event.target.textContent = `Switch to ${app.orthographic ? 'perspective' : 'orthographic'}`;
    applySlice(app);
});

app.start();
