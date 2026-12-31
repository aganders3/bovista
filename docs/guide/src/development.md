# Development

## What's where

| Directory | |
|--|--|
| `bovista-core/` | The renderer: the crate `bovista` |
| `bovista-py/` | The Python package `bovista`, with [PyO3](https://pyo3.rs) and maturin. Its `pyproject.toml` is in the root |
| `bovista-wasm/` | The npm package `bovista`, with [wasm-bindgen](https://wasm-bindgen.github.io/wasm-bindgen/) |
| `napari-bovista/` | The napari plugin and renderer, in Python. The page is in its `web-ui/` |
| `examples/` | Apps for Python, browsers and Rust |
| `docs/guide/` | This guide |

The core knows nothing of Python or browsers. Code that prepares data for it, like `packing.rs`, is there too, so that the bindings behave the same.

What visuals have in common is in traits: `Visual`, `Styled`, `Tiled`, `Sliced`, `LabelColors` and `Geometry`. In Python, each of them but `LabelColors` is a base class; in `bovista-wasm`, which can't have those, each is a macro that gives a class its methods. So a method that several visuals have is written once in each of the three places.

A visual is shared with the scene as `Arc<Mutex<dyn Visual>>`, or as `Rc<RefCell<dyn Visual>>` in browsers, which have one thread. That's what `bovista::scene::VisualRef` is; `share` makes one.

## What you need

- [Rust](https://rustup.rs), stable
- [uv](https://docs.astral.sh/uv/), for Python
- `wasm-bindgen`, for browsers, in the version that's in `Cargo.lock`. `build_wasm.sh` installs it in `target/tools` if you don't have it
- [Node](https://nodejs.org) 20.19+ or 22.12+, for napari's page and the npm package

## Build and test

```bash
cargo test                                        # the core and the native examples

uv sync                                           # the Python package, and what the examples need
uv run python examples/slice_renderer/python/remote_ome_zarr.py

./build_wasm.sh                                   # for the browser examples, in examples/pkg/
python -m http.server 8000 --directory examples   # then open http://localhost:8000
```

The tests of the Python and JavaScript packages need those built first, the latter also Chrome with WebGPU:

```bash
pytest bovista-py/tests                           # also runs the Python code in this guide
./build_wasm.sh bovista-wasm/pkg
node bovista-wasm/tests/run.mjs                   # --software to do without a GPU, as CI does
```

Rust, Python and JavaScript should be able to do the same. `bovista-py/tests/test_same_api.py` compares them, and checks that the guide mentions everything. If you add something to only one of them, that test fails until you add it to the others, or to its lists of what's different on purpose.

`uv sync` builds the extension again when Rust code or shaders have changed. To put it in another environment, activate that and run `maturin develop --release` in the root.

### napari-bovista

In an environment with `bovista`, from the root:

```bash
./build_wasm.sh napari-bovista/src/napari_bovista/web/static/pkg
(cd napari-bovista/web-ui && npm ci && npm run build)
pip install -e "napari-bovista[web,testing]"
python -m napari_bovista.web
(cd napari-bovista && pytest)
```

The first two steps are for the page, and git ignores what they make. The tests run without a display, but need a GPU. Those in `test_web_page.py` open the page in Chrome, and are skipped if there's none or the page isn't built.

### The docs

`./serve_docs.sh` builds this guide, the API reference and the live examples, and serves them. For the guide alone, run `mdbook serve` in `docs/guide`. Pushing to `main` publishes them.

## Packages

| | Make it with | Version in |
|--|--|--|
| Crate | `cargo package -p bovista` | `Cargo.toml` |
| `bovista` wheel | `maturin build --release` | the same |
| npm package | `npm run build && npm pack` in `bovista-wasm/` | `bovista-wasm/package.json` |
| `napari-bovista` wheel | `uv build --wheel napari-bovista`, after building the page | `napari_bovista/__init__.py` |

The versions have to match, which CI checks. Python writes `0.1.0-alpha.1` as `0.1.0a1`. Only the core goes to crates.io.

`.github/workflows/packages.yml` runs the tests and builds all of them for each pull request, and tries the wheels on macOS, Windows and Linux. On `main`, it only runs the Rust tests and lints. For a tag that starts with `v`, it also publishes them.

### Releases

1. Set the new version in the three files above, and run `cargo update --workspace` for `Cargo.lock`. Set it in `napari-bovista/pyproject.toml` too, which requires exactly that version of `bovista`. Update the version of `cargo add` in Getting Started.
2. Merge that, and push a tag of the merged commit with the same version: `git tag v0.1.0-alpha.2 && git push origin v0.1.0-alpha.2`.
3. When all the tests have passed, CI publishes to crates.io, npm and PyPI, then makes the GitHub release.

A version can't be replaced once it's published, only yanked or deprecated. If publishing to one registry fails, choose *Re-run failed jobs*, which leaves the others alone. On npm, a version like `0.1.0-alpha.2` gets the tag `alpha`, and one without a suffix gets `latest`.

CI has no passwords for the registries. They trust the workflow `packages.yml` of this repository, in an environment of its own for each package:

| Package | Environment |
|--|--|
| `bovista` on crates.io | `crates-io` |
| `bovista` on npm, which has to allow `npm publish` | `npm` |
| `bovista` on PyPI | `pypi-bovista` |
| `napari-bovista` on PyPI | `pypi-napari-bovista` |

PyPI can trust a workflow with a project that doesn't exist yet. The others can't, so they need something first:

- **npm:** publish an empty package as version `0.0.0` by hand, then trust the workflow with `npm trust github bovista --repo aganders3/bovista --file packages.yml --env npm --allow-publish`, which needs npm 11.15 or later. That expires if CI doesn't publish within two days.
- **crates.io:** the first version uses a token with the scope `publish-new`, as the secret `CARGO_REGISTRY_TOKEN` of the environment `crates-io`. Afterwards, add the workflow as a trusted publisher in the crate's settings, and delete the secret and the token.

### The patched `wgpu-hal`

The root `Cargo.toml` replaces `wgpu-hal` with a fork, for drawing with OpenGL on NVIDIA GPUs in Linux. There, wgpu gets an OpenGL 3.3 context in which some visuals draw wrongly. Of what's here, only the `remote_volume_renderer` example uses OpenGL. The Python package doesn't: without Vulkan, it finds no GPU on Linux. Those who depend on the crate don't get the patch, as Cargo ignores patches of dependencies, and can copy it to their own `Cargo.toml`.
