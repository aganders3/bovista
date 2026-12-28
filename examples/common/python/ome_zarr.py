"""Reads multiscale images in the OME-Zarr format."""

import bovista as bv
import numpy as np
import zarr

# Tiles have the size of the chunks of the finest level, so that most tiles take one
# request. All levels must have the same tile size, and larger tiles upload slowly.
MAX_TILE = 128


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
        """Contrast limits that suit the middle of the coarsest level, from 0 to 1."""
        array = self._arrays[-1]
        ranges = []
        for size, chunk in zip(self._zyx(array.shape), self._zyx(array.chunks)):
            start = size // 2 // chunk * chunk
            ranges.append(slice(start, start + chunk))
        low, high = np.quantile(self._read(array, ranges), [0.01, 0.999]) / np.iinfo(array.dtype).max
        return float(low), float(high)

    def tiles_that_fit(self, size_bytes):
        """How many tiles fit in this much memory of the GPU, where voxels have 16 bits."""
        return max(size_bytes // (int(np.prod(self.tile_size)) * 2), 1)
