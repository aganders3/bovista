const BINS = 256;
// Of the range above the peak. Samples are of a coarse level, where averaging has removed
// noise that finer ones have.
const MIN_NOISE = 0.1;

/**
 * Contrast limits, from 0 to 1, that suit a sample of the data. `samples` are arrays of
 * integers from 0 to `typeMax`.
 *
 * The upper limit is the 99.9th percentile. The lower one is the end of the background, so
 * that it's black in slices and clear in volumes. The background is the most common value
 * and the noise around it. Its darker half shows how wide it is, as there's nothing else there.
 */
export function autoContrast(samples, typeMax) {
    const counts = new Uint32Array(typeMax + 1);
    let total = 0;
    for (const sample of samples) {
        for (const value of sample) counts[value]++;
        total += sample.length;
    }
    const quantile = q => {
        let value = 0;
        for (let below = counts[0]; below < q * total && value < typeMax; below += counts[value]) value++;
        return value;
    };
    const dark = quantile(0.01);
    const bright = quantile(0.999);

    // In bins, as single values are too noisy to find a peak
    const width = Math.max((bright - dark) / BINS, 1);
    const bins = new Uint32Array(BINS + 1);
    for (let value = dark; value <= bright; value++) bins[Math.floor((value - dark) / width)] += counts[value];
    const peak = dark + bins.indexOf(Math.max(...bins)) * width;

    // If the most common values are bright, they aren't the background.
    const low = peak < (dark + bright) / 2 ? peak + Math.max(peak - dark, MIN_NOISE * (bright - peak)) : dark;
    return [low / typeMax, Math.max(bright, low + 1) / typeMax];
}
