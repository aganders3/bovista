# Bovista Examples

Each example below is written for Python, browsers and Rust, so you can compare the APIs side by side. The two for browsers are also [online](https://aganders3.github.io/bovista/examples/live/).

## Examples

| Example | What it shows | Python | Web | Rust |
|---------|--------------|--------|-----|------|
| [Slice Renderer](slice_renderer/) | Arbitrary-orientation cross-section through a 3D volume | [slice_renderer/python/](slice_renderer/python/) | [slice_renderer/web/](slice_renderer/web/) | [slice_renderer/rust/](slice_renderer/rust/) |
| [Volume Renderer](volume_renderer/) | Direct volume rendering via GPU ray marching | [volume_renderer/python/](volume_renderer/python/) | [volume_renderer/web/](volume_renderer/web/) | [volume_renderer/rust/](volume_renderer/rust/) |

A third native-only example, [remote_volume_renderer/](remote_volume_renderer/), renders a volume headlessly with an orbiting camera and streams the frames as video — the server-side rendering use case.

## Running the Python examples

```bash
uv sync                                                    # builds Rust extension + installs deps
uv run python examples/slice_renderer/python/remote_ome_zarr.py
uv run python examples/volume_renderer/python/volume_ome_zarr.py
```

## Running the Web examples

```bash
./build_wasm.sh                                            # compile to WASM → examples/pkg/
python -m http.server 8000 --directory examples
# open http://localhost:8000/slice_renderer/
# open http://localhost:8000/volume_renderer/
```

## Running the native (Rust) examples

```bash
cargo run --release --example slice_renderer               # defaults to marmoset_neurons
cargo run --release --example volume_renderer              # defaults to beechnut
# pass --zarr <path-or-url> for any other OME-Zarr; each prints its controls on startup
```

`zarrs_http`, which loads remote data, links OpenSSL. If the build can't find it, install its development files or set `OPENSSL_DIR`.

## Datasets

All examples stream from publicly accessible S3 buckets — no download required.

| Dataset | Format | Resolution | Provider |
|---------|--------|------------|----------|
| Marmoset neurons | OME-Zarr 0.5 (v3) | 8 LOD levels | AWS public |
| Pawpawsaurus fossil | OME-Zarr 0.5 (v3) | 4 LOD levels | AWS public |
| Beechnut CT scan | OME-Zarr 0.5 (v3) | 6 LOD levels | AWS public |
| Platybrowser embryo | OME-Zarr 0.4 (v2) | 10 LOD levels | EMBL Embassy |
| HeLa cell (idr0062) | OME-Zarr 0.4 (v2) | 3 channels | EBI |

## How they load data

Each frame, bovista publishes the tiles it wants. The app looks at that list, loads them, and pushes them back. The guide explains [how that works](https://aganders3.github.io/bovista/virtual-textures.html), and has the calls for [Python](https://aganders3.github.io/bovista/12-python.html#tile-loading) and [JavaScript](https://aganders3.github.io/bovista/13-wasm.html#tile-loading).
