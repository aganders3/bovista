# Bovista Examples

The first two examples are written for Python, browsers and Rust, so you can compare the APIs side by side. Those for browsers are also [online](https://aganders3.github.io/bovista/examples/live/).

## Examples

| Example | What it shows | Python | Web | Rust |
|---------|--------------|--------|-----|------|
| [Slice Renderer](slice_renderer/) | Arbitrary-orientation cross-section through a 3D volume | [slice_renderer/python/](slice_renderer/python/) | [slice_renderer/web/](slice_renderer/web/) | [slice_renderer/rust/](slice_renderer/rust/) |
| [Volume Renderer](volume_renderer/) | Direct volume rendering via GPU ray marching | [volume_renderer/python/](volume_renderer/python/) | [volume_renderer/web/](volume_renderer/web/) | [volume_renderer/rust/](volume_renderer/rust/) |

There are two more:

- [remote_volume_renderer/](remote_volume_renderer/), in Rust: renders a volume without a window, with an orbiting camera, and streams the frames as video. It needs `ffmpeg`
- [labels_viewer/](labels_viewer/), in Python: label images as slices and as surfaces, from data that it makes itself

## Running the Python examples

```bash
uv sync                                                    # builds Rust extension + installs deps
uv run python examples/slice_renderer/python/remote_ome_zarr.py
uv run python examples/volume_renderer/python/volume_ome_zarr.py
uv run python examples/labels_viewer/python/labels_demo.py          # or labels_volume_demo.py
```

These need macOS or Windows, as bovista [can't draw in Python windows on Linux yet](https://github.com/aganders3/bovista/issues/53).

## Running the Web examples

```bash
./build_wasm.sh                                            # compile to WASM → examples/pkg/
python -m http.server 8000 --directory examples
# open http://localhost:8000
```

## Running the native (Rust) examples

```bash
cargo run --release --example slice_renderer               # defaults to marmoset_neurons
cargo run --release --example volume_renderer              # defaults to beechnut
# each prints its controls on startup

cargo run --release --example remote_volume_renderer -- --zarr <path-or-url>   # then open http://localhost:8080
```

All take these options:

| Option | |
|--------|--|
| `--zarr` | Path or URL of an OME-Zarr |
| `--cache-tiles`, `--atlas-count` | How many tiles to keep on the GPU, and in how many textures (1 to 4) |
| `--max-inflight` | How many tiles to load at once |
| `--lod-bias` | More than 0 for finer levels, less for coarser |
| `--contrast-min`, `--contrast-max` | From 0 to 1 |
| `--mode` | For volumes: `direct`, `mip`, `minip`, `average` or `iso` |
| `--density-mult`, `--attenuation`, `--iso-threshold` | For `direct`, `mip` and `iso` |
| `--step` | For `volume_renderer`: larger is faster and coarser |

`remote_volume_renderer` has more, for its video and for time series: see the top of [its source](remote_volume_renderer/rust/main.rs).

`zarrs_http`, which loads remote data, links OpenSSL. If the build can't find it, install its development files or set `OPENSSL_DIR`.

## Datasets

The slice and volume renderers stream these from public servers, so there's nothing to download. The Python versions don't have the last two, and the browser ones don't have Platybrowser. Python shows the first channel only.

| Dataset | Format | Size | Provider |
|---------|--------|------------|----------|
| Marmoset neurons | OME-Zarr 0.5 (v3) | 4 LOD levels | AWS public |
| Pawpawsaurus fossil | OME-Zarr 0.5 (v3) | 4 LOD levels | AWS public |
| Beechnut CT scan | OME-Zarr 0.5 (v3) | 5 LOD levels | AWS public |
| Platybrowser embryo | OME-Zarr 0.4 (v2) | 10 LOD levels | EMBL Embassy |
| HeLa cell (idr0062) | OME-Zarr 0.4 (v2) | 3 LOD levels, several channels | EBI |
| Mouse brain (exaSPIM 844958) | OME-Zarr 0.4 (v2) | 7 LOD levels | AIND, on AWS |
| Zebrafish embryo (Zebrahub) | OME-Zarr 0.4 (v2) | 5 LOD levels, 2 channels | CZ Biohub |

## How they load data

What the examples share is in [common/](common/), for each language: opening OME-Zarr, loading tiles, and the window or page.

Each frame, bovista publishes the tiles it wants. The app looks at that list, loads them, and pushes them back. The guide explains [how that works](https://aganders3.github.io/bovista/virtual-textures.html), and has the calls for [Python](https://aganders3.github.io/bovista/12-python.html#tile-loading) and [JavaScript](https://aganders3.github.io/bovista/13-wasm.html#tile-loading).
