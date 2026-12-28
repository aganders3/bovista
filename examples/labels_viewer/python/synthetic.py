"""Synthetic label-volume generators shared by the labels demos."""

import bovista as bv
import numpy as np


def make_label_volume(size=256, n_labels=18, seed=0):
    """A `size`^3 uint16 volume: `n_labels` spheres with distinct IDs 1..N on a
    0 background. Overlaps resolve to the higher ID (arbitrary but stable)."""
    rng = np.random.default_rng(seed)
    vol = np.zeros((size, size, size), dtype=np.uint16)
    zz, yy, xx = np.mgrid[0:size, 0:size, 0:size]
    for label_id in range(1, n_labels + 1):
        cz, cy, cx = rng.integers(size * 0.2, size * 0.8, size=3)
        radius = rng.integers(size * 0.06, size * 0.16)
        inside = (zz - cz) ** 2 + (yy - cy) ** 2 + (xx - cx) ** 2 <= radius ** 2
        vol[inside] = label_id
    return vol


def build_lod_pyramid(vol, n_lods=4):
    """Strided (nearest) downsampling by 2x per level — never averages, so IDs
    stay exact. Returns a list of uint16 arrays, finest first."""
    levels = [vol]
    for _ in range(1, n_lods):
        levels.append(np.ascontiguousarray(levels[-1][::2, ::2, ::2]))
    return levels


class SyntheticLabels:
    """Labels at several resolutions, and what bovista needs to know to stream them."""

    TILE = 64

    def __init__(self):
        volume = make_label_volume()
        self.pyramid = build_lod_pyramid(volume)
        self.count = int(volume.max())
        self.extent = float(volume.shape[0])
        self.center = [self.extent / 2] * 3
        # Coarser levels have fewer, larger voxels.
        self.levels = [
            bv.LevelMetadata(
                volume_size=level.shape,
                chunk_size=(self.TILE,) * 3,
                voxel_size=(2.0**i,) * 3,
                scale_factor=2.0**i,
                translation=(0.0, 0.0, 0.0),
            )
            for i, level in enumerate(self.pyramid)
        ]

    def read_tile(self, lod, t, z, y, x):
        return self.pyramid[lod][tuple(slice(i * self.TILE, (i + 1) * self.TILE) for i in (z, y, x))]
