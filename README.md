# lucem

[![Discord](https://img.shields.io/badge/Discord-join%20the%20chat-5865F2?logo=discord&logoColor=white)](https://discord.gg/BSNxQrhVJ8)

GPU image analysis for histology and microscopy, written in Rust. Look at whole-slide and 3D
images, find tissue and cells, classify and measure them, build pipelines, and run the same
analysis headless over a folder of slides. Image operations are written once in
[CubeCL](https://github.com/tracel-ai/cubecl) and run on any GPU (Vulkan, Metal, CUDA, ROCm) or the
CPU; models run on [Burn](https://burn.dev); the desktop app is built on GPUI.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/img/app/00_main_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/img/app/00_main_light.png">
  <img alt="lucem-app: a multispectral lung-cancer scan (DAPI, FITC, CY3, Texas Red, CY5) in Explore, with a region drawn around the tissue, the channels and shapes in the Layers panel, and the GPU in the status bar" src="assets/img/app/00_main_dark.png">
</picture>

*`lucem-app` in Explore: a whole-slide multispectral scan (5 channels, 24960 × 34560 px) drawn
from its pyramid, a tissue region drawn on it. Sample image © PerkinElmer / Akoya Biosciences,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

> **Status:** early (0.0.1). It works and is tested, but not ready for production. Testers and
> contributors are welcome.

## What it does

- **Images:** OME-Zarr pyramids and common image files; whole slides and volumes read tile by
  tile, nothing at full resolution unless you zoom there.
- **Histology:** stain separation, tissue detection, cell detection and measurement (a threshold,
  or StarDist and Segment Anything as plugins), object and pixel classifiers, density maps,
  multiplexed phenotypes, superpixels, measurement tables.
- **Pipelines:** chains of GPU operations over tiles of large images, on a canvas in the app or as
  a JSON spec for the `lucem` command.
- **Sessions:** every step you take is recorded, and `lucem session run` replays it over many
  slides, headless.
- **Agents:** the app's commands are tools an agent can use (MCP): it sees the image, draws and
  names regions and runs steps, asking you before it changes anything.
- **Serving:** `lucem runtime` serves a folder's images and compute to paired computers and pages (kitchen's runtime API: WebTransport, Connect).

## Install

The library crates are on crates.io:

```bash
cargo add lucem          # the umbrella crate: core, io, ops, ml
cargo add lucem-hist     # histology workflows
```

The Python package, with the app and the model plugins as extras, goes to PyPI with a coming
release; until then it builds from this repository (`pip install ./bindings/python`). Once there:

```bash
pip install lucem                # io, ops, your own functions over large images, the model client
pip install "lucem[hist]"        # + histology (lucem.hist)
pip install "lucem[app]"         # + the desktop app: `lucem app`
pip install "lucem[ml]"          # + the model plugins (StarDist, InstanSeg, SAM); or lucem[stardist], lucem[instanseg], lucem[sam]
pip install "lucem[all]"         # everything
```

The app and the command line build from this repository (they follow on crates.io once
kitchen-agent is published):

```bash
cargo run -p lucem-app --release     # the desktop app
cargo install --path apps/cli       # the `lucem` command
```

## Crates and folders

| Path | Crate (crates.io) | What it is |
|---|---|---|
| `packages/lucem/lib/lucem` | `lucem` | Umbrella crate: core, io, objects and ops; reading and writing images (OME-Zarr, TIFF, PNG, JPEG, …) |
| `packages/lucem/lib/lucem-core` | `lucem-core` | lucem's compute on kitchen-compute (wgpu, CUDA, HIP, CPU): device arrays, memory reuse, tiles |
| `packages/lucem/lib/lucem-ops` | `lucem-ops` | GPU image operations: filters, morphology, thresholds, statistics, segmentation |
| `packages/lucem/domain/lucem-session` | `lucem-session` | The project document: images, the processing graph, annotations, the commands that change them |
| `packages/lucem/domain/lucem-data` |  | What flows on a pipeline's edges (images, masks, labels, tables) and the labels' stitching |
| `packages/lucem/domain/lucem-formats` |  | A slide walked by kitchen's engine in tiles; values handed to scripts |
| `packages/lucem/domain/lucem-operations` |  | lucem's operations, described to kitchen's contract |
| `packages/hub/lib/lucem-hub` | `lucem-hub` | Verified downloads and the local cache of model weights (on kitchen-downloads) |
| `packages/models/lib/lucem-ml` | `lucem-ml` | The contract of the model programs: manifests, protocol, discovery, client |
| `packages/models/families/*` |  | One crate per model family (SAM, StarDist, InstanSeg), each under its upstream's licence |
| `packages/models/domain/lucem-model-cli` |  | The one main of the model programs |
| `packages/histology/lib/lucem-hist` | `lucem-hist` | Histology algorithms: stains, tissue, cells, classifiers, density, phenotypes |
| `packages/histology/domain/lucem-histology` |  | Histology's steps: recorded, run, served and stored; described to the contract |
| `packages/runtime/domain/lucem-runtime` |  | lucem on kitchen's runtime: the runner, the folder's scripts, the store in `.lucem/`, the server |
| `packages/python/bindings/` |  | Python package `lucem` (maturin, native module `lucem._native`) |
| `apps/desktop/runtime` |  | The app's runtime side: desktop or browser platform, device, paired servers, the page's server calls |
| `apps/desktop/viewmodels` |  | The app's view-models (MVVM): each screen's state and commands, no drawing |
| `apps/desktop/api` |  | What a plugin of the app may use |
| `apps/desktop/views` |  | The app's views: the frame, the screens, the canvas, drawing only |
| `apps/desktop/app, apps/desktop/web` |  | The desktop app and the app in a browser tab (kitchen-web's start page) |
| `apps/desktop/engine-web` |  | The engine in a browser worker, for a page with no server (GitHub Pages) |
| `apps/desktop/plugins/histology` |  | Histology in the app: its panel, commands and menus |
| `apps/cli` |  | The `lucem` command |
| `apps/cli/mcp` |  | lucem's tools for agents (Model Context Protocol) |
| `tools/model-*` |  | The model programs: separate programs, their own licences |
| `xtask` |  | `cargo run -p xtask -- check-layers`: every crate in its place (`lucem.toml`) |
| `docs/` |  | The documentation site |

## Toolchain

Rust stable (minimum 1.95, edition 2024). GPU runtimes need no toolkit for wgpu; CUDA and ROCm
use their drivers when present.

## Python (maturin + uv)
As in dsp-kitchen: `bindings/python/pyproject.toml` is the `lucem` package (maturin, native module
`lucem._native`, abi3 for CPython ≥ 3.12); `bindings/python/wheels/` builds `lucem-hist` (the same
extension with histology), `lucem-app` and the `lucem-ml-*` plugins (programs in wheels). See
[bindings/python/README.md](bindings/python/README.md). The root `pyproject.toml` is the development environment
(`lucem-dev`, not a package) and installs `lucem` from `bindings/python` in editable mode
(Python 3.13, `.python-version`).

```bash
uv sync                       # builds the Rust extension via maturin and installs it (editable)
uv run python -c "import lucem; print(lucem.__version__)"
uv run maturin develop --uv -m bindings/python/lucem-py/Cargo.toml   # rebuild after Rust changes (add --release for speed)
uv run pytest -q bindings/python/tests
cargo test --workspace        # Rust side (extension-module feature off)
```

## Licence

MIT or Apache-2.0, at your option. The model plugins carry their own licences (Segment Anything 2:
Apache-2.0; StarDist: BSD-3-Clause).
