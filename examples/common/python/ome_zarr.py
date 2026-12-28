"""Reads multiscale images in the OME-Zarr format."""

import bovista as bv
import numpy as np
import zarr

# Tiles have the size of the chunks of the finest level, so that most tiles take one
# request. All levels must have the same tile size, and larger tiles upload slowly.
MAX_TILE = 128
MAX_SAMPLES = 8

# How wide the background is at least, of the range above its peak. Samples are of a coarse
# level, where averaging has removed noise that finer ones have.
MIN_NOISE = 0.1


class OmeZarr:
    """The image at `url`. Sizes and positions are in the order z, y, x, unless noted."""

    def __init__(self, url):
        group = zarr.open_group(url, mode="r")
        attrs = group.attrs.get("ome", group.attrs)
        multiscale = attrs["multiscales"][0]
        axes = [axis["name"] for axis in multiscale["axes"]]
        self._spatial = [axes.index(name) for name in "zyx"]
        self._arrays = [group[dataset["path"]] for dataset in multiscale["datasets"]]
        for array in self._arrays:
            if array.dtype not in (np.uint8, np.uint16):
                raise ValueError(f"This example reads uint8 and uint16, not {array.dtype}")

        self.tile_size = tuple(min(size, MAX_TILE) for size in self._zyx(self._arrays[0].chunks))
        self.levels = []
        for array, dataset in zip(self._arrays, multiscale["datasets"]):
            transforms = {t["type"]: t[t["type"]] for t in dataset["coordinateTransformations"]}
            voxel_size = self._zyx(transforms["scale"])
            finest = self.levels[0].voxel_size if self.levels else voxel_size
            self.levels.append(bv.LevelMetadata(
                volume_size=self._zyx(array.shape),
                chunk_size=self.tile_size,
                voxel_size=voxel_size,
                scale_factor=max(size / size0 for size, size0 in zip(voxel_size, finest)),
                translation=self._zyx(transforms.get("translation", [0.0] * array.ndim)),
            ))

        self.finest_size = self._zyx(self._arrays[0].shape)
        voxel_size = self.levels[0].voxel_size
        world = [n * size for n, size in zip(self.finest_size, voxel_size)]
        #: Largest side, in the units of the voxel size
        self.extent = max(world)
        #: In the order x, y, z
        self.center = [start + size / 2 for start, size in zip(self.levels[0].translation, world)][::-1]

    def _zyx(self, values):
        return tuple(values[axis] for axis in self._spatial)

    def _read(self, array, ranges):
        # The first timepoint and channel
        index = [0] * array.ndim
        for axis, voxels in zip(self._spatial, ranges):
            index[axis] = voxels
        return array[tuple(index)]

    def read_tile(self, lod, t, z, y, x):
        """The voxels of a tile. Tiles at the end of an axis are cut off where the data ends."""
        array = self._arrays[lod]
        return self._read(array, [slice(i * n, (i + 1) * n) for i, n in zip((z, y, x), self.tile_size)])

    def sample_contrast(self):
        """Contrast limits, from 0 to 1, from up to 8 chunks of the coarsest level.

        That's often all of it, and bovista loads it anyway.
        """
        array = self._arrays[-1]
        chunk = self._zyx(array.chunks)
        grid = [-(-size // n) for size, n in zip(self._zyx(array.shape), chunk)]
        count = int(np.prod(grid))
        samples = min(count, MAX_SAMPLES)
        spread = ((np.arange(samples) + 0.5) * count / samples).astype(int)
        voxels = [
            self._read(array, [slice(i * n, (i + 1) * n) for i, n in zip(position, chunk)]).ravel()
            for position in zip(*(axis.tolist() for axis in np.unravel_index(spread, grid)))
        ]
        return auto_contrast(np.concatenate(voxels))

    def tiles_that_fit(self, size_bytes):
        """How many tiles fit in this much memory of the GPU, where voxels have 16 bits."""
        return max(size_bytes // (int(np.prod(self.tile_size)) * 2), 1)


def auto_contrast(sample):
    """Contrast limits, from 0 to 1, that suit a sample of the data, which is integers.

    The upper limit is the 99.9th percentile. The lower one is the end of the background, so
    that it's black in slices and clear in volumes. The background is the most common value
    and the noise around it. Its darker half shows how wide it is, as there's nothing else there.
    """
    dark, bright = np.quantile(sample, [0.01, 0.999])
    # In bins, as single values are too noisy to find a peak
    counts, edges = np.histogram(sample, int(np.clip(bright - dark, 1, 256)), (dark, max(bright, dark + 1)))
    peak = edges[counts.argmax()]
    # If the most common values are bright, they aren't the background.
    low = peak + max(peak - dark, MIN_NOISE * (bright - peak)) if peak < (dark + bright) / 2 else dark
    type_max = np.iinfo(sample.dtype).max
    return float(low / type_max), float(max(bright, low + 1) / type_max)
