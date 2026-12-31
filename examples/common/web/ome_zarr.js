import * as zarr from 'https://cdn.jsdelivr.net/npm/zarrita@0.7.8/+esm';
import { autoContrast } from './auto_contrast.js';

// Tiles have the size of the chunks of the finest level, so that most tiles take one
// request. All levels must have the same tile size, and larger tiles upload slowly.
const MAX_TILE = 128;
const MAX_SAMPLES = 8;

// The largest value of the types that these examples read. bovista maps it to 1.
const TYPE_MAX = { uint8: 255, uint16: 65535 };

/** Open the multiscale image at a dataset's `url`. Sizes and positions are in the order z, y, x. */
export async function openOmeZarr({ url, zarrVersion }) {
    const open = zarrVersion === 3 ? zarr.open.v3 : zarr.open.v2;
    const root = zarr.root(new zarr.FetchStore(url));
    const { attrs } = await open(root, { kind: 'group' });
    const { axes, datasets } = (attrs.ome ?? attrs).multiscales[0];
    const arrays = await Promise.all(datasets.map(({ path }) => open(root.resolve(path), { kind: 'array' })));

    const names = axes.map(axis => axis.name);
    const spatial = values => ['z', 'y', 'x'].map(name => values[names.indexOf(name)]);
    for (const { dtype } of arrays) {
        if (!(dtype in TYPE_MAX)) throw new Error(`This example reads uint8 and uint16, not ${dtype}`);
    }

    const tileSize = spatial(arrays[0].chunks).map(size => Math.min(size, MAX_TILE));
    const levels = datasets.map(({ coordinateTransformations }, i) => {
        const transform = type => coordinateTransformations.find(t => t.type === type)?.[type];
        const translation = transform('translation');
        return {
            volumeSize: spatial(arrays[i].shape),
            voxelSize: spatial(transform('scale')),
            translation: translation ? spatial(translation) : [0, 0, 0],
        };
    });

    const readVoxels = (array, channel, t, ranges, signal) => {
        const index = { t, c: channel, z: ranges[0], y: ranges[1], x: ranges[2] };
        return zarr.get(array, names.map(name => index[name]), { signal });
    };

    const channels = names.includes('c') ? arrays[0].shape[names.indexOf('c')] : 1;
    const world = levels[0].volumeSize.map((size, axis) => size * levels[0].voxelSize[axis]);
    return {
        levels,
        tileSize,
        channels,
        /** Of the largest chunk. */
        chunkBytes: Math.max(...arrays.map(({ chunks, dtype }) =>
            chunks.reduce((product, size) => product * size, dtype === 'uint8' ? 1 : 2))),
        /** Center, in x, y, z, and largest side, in the units of the voxel size. */
        center: world.map((size, axis) => levels[0].translation[axis] + size / 2).reverse(),
        extent: Math.max(...world),

        /** The voxels of a tile. Tiles at the end of an axis are cut off where the data ends. */
        readTile(channel, { lod, t, z, y, x }, signal) {
            const ranges = [z, y, x].map((index, axis) => {
                const start = index * tileSize[axis];
                return zarr.slice(start, Math.min(start + tileSize[axis], levels[lod].volumeSize[axis]));
            });
            return readVoxels(arrays[lod], channel, t, ranges, signal);
        },

        /**
         * Contrast limits for each channel, from 0 to 1, from up to 8 chunks of the coarsest
         * level. That's often all of it, and bovista loads it anyway.
         */
        sampleContrast() {
            const array = arrays.at(-1);
            const shape = spatial(array.shape), chunk = spatial(array.chunks);
            const [, rows, columns] = shape.map((size, axis) => Math.ceil(size / chunk[axis]));
            const count = Math.ceil(shape[0] / chunk[0]) * rows * columns;
            const samples = Math.min(count, MAX_SAMPLES);
            const chunks = Array.from({ length: samples }, (_, i) => {
                const index = Math.floor((i + 0.5) * count / samples); // evenly spread
                return [Math.floor(index / (rows * columns)), Math.floor(index / columns) % rows, index % columns]
                    .map((position, axis) => zarr.slice(position * chunk[axis], Math.min((position + 1) * chunk[axis], shape[axis])));
            });
            return Promise.all(Array.from({ length: channels }, async (_, channel) => {
                const read = await Promise.all(chunks.map(ranges => readVoxels(array, channel, 0, ranges)));
                return autoContrast(read.map(({ data }) => data), TYPE_MAX[array.dtype]);
            }));
        },
    };
}
