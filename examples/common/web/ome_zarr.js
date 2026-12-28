import * as zarr from 'https://cdn.jsdelivr.net/npm/zarrita@0.7.8/+esm';

// Tiles have the size of the chunks of the finest level, so that most tiles take one
// request. All levels must have the same tile size, and larger tiles upload slowly.
const MAX_TILE = 128;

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
    for (const level of levels) {
        level.scaleFactor = Math.max(...level.voxelSize.map((size, axis) => size / levels[0].voxelSize[axis]));
    }

    const read = (array, channel, t, ranges, signal) => {
        const index = { t, c: channel, z: ranges[0], y: ranges[1], x: ranges[2] };
        return zarr.get(array, names.map(name => index[name]), { signal });
    };

    const world = levels[0].volumeSize.map((size, axis) => size * levels[0].voxelSize[axis]);
    return {
        levels,
        tileSize,
        channels: names.includes('c') ? arrays[0].shape[names.indexOf('c')] : 1,
        /** Center, in x, y, z, and largest side, in the units of the voxel size. */
        center: world.map((size, axis) => levels[0].translation[axis] + size / 2).reverse(),
        extent: Math.max(...world),

        /** The voxels of a tile. Tiles at the end of an axis are cut off where the data ends. */
        readTile(channel, { lod, t, z, y, x }, signal) {
            const ranges = [z, y, x].map((index, axis) => {
                const start = index * tileSize[axis];
                return zarr.slice(start, Math.min(start + tileSize[axis], levels[lod].volumeSize[axis]));
            });
            return read(arrays[lod], channel, t, ranges, signal);
        },

        /** Contrast limits that suit the middle of the coarsest level, from 0 to 1. */
        async sampleContrast() {
            const array = arrays.at(-1);
            const chunk = spatial(array.chunks);
            const ranges = spatial(array.shape).map((size, axis) => {
                const start = Math.floor(size / 2 / chunk[axis]) * chunk[axis];
                return zarr.slice(start, Math.min(start + chunk[axis], size));
            });
            const values = (await read(array, 0, 0, ranges)).data.sort();
            const quantile = q => values[Math.floor(q * (values.length - 1))] / TYPE_MAX[array.dtype];
            return [quantile(0.01), quantile(0.999)];
        },
    };
}
