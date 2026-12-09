---
title: Organization
description: "How the lucem repository is organized: every crate and folder, what it is, and what is published."
---

lucem follows the tree every app on [kitchen](https://github.com/neuro-kitchen/kitchen) follows:
libraries in `packages/`, the ways people use them in `apps/`, separate programs in `tools/`.
`lucem.toml` is the layout as data, and `cargo xtask check-layers` checks every crate is in its
place.

## Crates and folders

| Path | Crate | Published | What it is |
|---|---|---|---|
| `packages/lucem/lib/lucem` | `lucem` | crates.io, docs.rs | Umbrella crate: core, io, objects and ops; reading and writing images (OME-Zarr, TIFF, PNG, JPEG, …) |
| `packages/lucem/lib/lucem-core` | `lucem-core` | crates.io | lucem's compute on kitchen-compute (wgpu, CUDA, HIP, CPU): device arrays, memory reuse, tiles |
| `packages/lucem/lib/lucem-ops` | `lucem-ops` | crates.io | GPU image operations: filters, morphology, thresholds, statistics, segmentation |
| `packages/lucem/domain/lucem-session` | `lucem-session` | | The project document: images, the processing graph, annotations, the commands that change them |
| `packages/lucem/domain/lucem-data` | `lucem-data` | | What flows on a pipeline's edges (images, masks, labels, tables) and the labels' stitching |
| `packages/lucem/domain/lucem-formats` | `lucem-formats` | | A slide walked by kitchen's engine in tiles; values handed to scripts |
| `packages/lucem/domain/lucem-operations` | `lucem-operations` | | lucem's operations, described to kitchen's contract |
| `packages/hub/lib/lucem-hub` | `lucem-hub` | crates.io | Verified downloads and the local cache of model weights (on kitchen-downloads) |
| `packages/models/lib/lucem-ml` | `lucem-ml` | crates.io | The contract of the model programs: manifests, protocol, discovery, client |
| `packages/models/families/*` | `lucem-model-*` | | One crate per model family (SAM, StarDist, InstanSeg), each under its upstream's licence |
| `packages/models/domain/lucem-model-cli` | `lucem-model-cli` | | The one main of the model programs |
| `packages/histology/lib/lucem-hist` | `lucem-hist` | crates.io | Histology algorithms: stains, tissue, cells, classifiers, density, phenotypes |
| `packages/histology/domain/lucem-histology` | `lucem-histology` | | Histology's steps: recorded, run, served and stored; described to the contract |
| `packages/runtime/domain/lucem-runtime` | `lucem-runtime` | | lucem on kitchen's runtime: the runner, the folder's scripts, the store in `.lucem/`, the server |
| `packages/python/` | `lucem-py*` | PyPI `lucem` | The Python package (maturin, native module `lucem._native`); `wheels/` builds `lucem-hist`, `lucem-app`, `lucem-web` |
| `apps/desktop/runtime` | `lucem-app-runtime` | | The app's runtime side: desktop or browser platform, device, paired servers, the page's server calls |
| `apps/desktop/viewmodels` | `lucem-app-viewmodels` | | The app's view-models (MVVM): each screen's state and commands, no drawing |
| `apps/desktop/api` | `lucem-app-api` | | What a plugin of the app may use |
| `apps/desktop/views` | `lucem-app-views` | | The app's views: the frame, the screens, the canvas, drawing only |
| `apps/desktop/app` | `lucem-app` | PyPI `lucem-app` | The desktop app |
| `apps/desktop/web` | `lucem-app-web` | Pages, PyPI `lucem-web` | The app in a browser tab (kitchen-web's start page) |
| `apps/desktop/engine-web` | `lucem-engine-web` | | The engine in a browser worker, for a page with no server |
| `apps/desktop/plugins/histology` | `lucem-app-hist` | | Histology in the app: its panel, commands and menus |
| `apps/cli` | `lucem-cli` | GitHub, ghcr.io image | The `lucem` command |
| `apps/cli/mcp` | `lucem-mcp` | | lucem's tools for agents (Model Context Protocol) |
| `tools/model-*` | `lucem-ml-*` | GitHub Releases | The model programs: separate programs, their own licences |
| `templates/lucem-plugin-template` | | | A user plugin (operations and recipes) |
| `xtask` | | | `cargo xtask build`, `test`, `clippy`, `check-layers`, `check-lines` |
| `docs/` | | | This site (Starlight, Bun) |
| `playground/`, `examples/` | | | Notebooks and scripts against the Python package |

## Toolchain

Rust stable (minimum 1.95, edition 2024). The wgpu runtime needs no toolkit; CUDA and ROCm use
their drivers when present. The web build uses the nightly pinned in `apps/desktop/web/build.sh`.

## Python development (maturin + uv)

`packages/python/pyproject.toml` is the `lucem` package (maturin, native module `lucem._native`,
abi3 for CPython ≥ 3.12); `packages/python/wheels/` builds `lucem-hist`, `lucem-app` and
`lucem-web`. The root `pyproject.toml` is the development environment (`lucem-dev`, not a package)
and installs `lucem` from `packages/python` in editable mode (Python 3.13, `.python-version`).

```bash
uv sync                                                    # builds the extension with maturin, installs it editable
uv run python -c "import lucem; print(lucem.__version__)"
uv run maturin develop --uv -m packages/python/bindings/lucem-py/Cargo.toml   # rebuild after Rust changes
uv run pytest -q packages/python/tests
cargo xtask test                                           # the Rust tests
```
