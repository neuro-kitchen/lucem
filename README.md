<p align="center">
  <picture>
    <source media="(prefers-color-scheme: light)" srcset="docs/src/assets/logo-light.svg">
    <img alt="lucem" src="docs/src/assets/logo.svg" height="64">
  </picture>
</p>

# lucem

[![crates.io](https://img.shields.io/crates/v/lucem.svg)](https://crates.io/crates/lucem)
[![PyPI](https://img.shields.io/pypi/v/lucem.svg)](https://pypi.org/project/lucem/)
[![docs.rs](https://img.shields.io/docsrs/lucem)](https://docs.rs/lucem)
[![CI](https://github.com/neuro-kitchen/lucem/actions/workflows/ci.yml/badge.svg)](https://github.com/neuro-kitchen/lucem/actions/workflows/ci.yml)
[![Licence: MIT OR Apache-2.0](https://img.shields.io/badge/licence-MIT%20OR%20Apache--2.0-blue.svg)](#licence)
[![Discord](https://img.shields.io/badge/Discord-join-5865F2?logo=discord&logoColor=white)](https://discord.gg/BSNxQrhVJ8)

lucem is GPU image analysis for histology and microscopy: look at whole-slide and 3D images,
find tissue and cells, classify and measure them, and run the same analysis headless over a folder
of slides. Its operations are written once in [CubeCL](https://github.com/tracel-ai/cubecl) and
run on any GPU (Vulkan, Metal, CUDA, ROCm) or the CPU, from the desktop app, a browser, the
command line, Python or Rust.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/img/app/00_main_dark.png">
  <source media="(prefers-color-scheme: light)" srcset="assets/img/app/00_main_light.png">
  <img alt="lucem-app: a multispectral lung-cancer scan (DAPI, FITC, CY3, Texas Red, CY5) in Explore, with a region drawn around the tissue, the channels and shapes in the Layers panel, and the GPU in the status bar" src="assets/img/app/00_main_dark.png">
</picture>

*The desktop app in Explore: a whole-slide multispectral scan (5 channels, 24960 × 34560 px) drawn
from its pyramid, a tissue region drawn on it. Sample image © PerkinElmer / Akoya Biosciences,
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).*

## What you can do with it

- **Open any size of image**: OME-Zarr pyramids and common formats, read tile by tile
  ([images](https://neuro-kitchen.github.io/lucem/learn/concepts/images/)).
- **Run image operations on the GPU**: filters, thresholds, morphology, segmentation,
  measurements, registration ([operations](https://neuro-kitchen.github.io/lucem/reference/operations/)).
- **Do histology**: stain separation, tissue and cell detection, object and pixel classifiers,
  density maps, multiplexed phenotypes ([histology](https://neuro-kitchen.github.io/lucem/histology/)).
- **Segment with models**: StarDist, InstanSeg and Segment Anything as plugins
  ([models](https://neuro-kitchen.github.io/lucem/models/)).
- **Build pipelines** on a canvas or as JSON, and replay a recorded session over many slides
  ([pipelines](https://neuro-kitchen.github.io/lucem/learn/concepts/pipeline/),
  [sessions](https://neuro-kitchen.github.io/lucem/learn/concepts/sessions/)).
- **Write your own operations** in Python or Rust ([extend](https://neuro-kitchen.github.io/lucem/extend/)).
- **Serve a folder** to paired computers and browser pages, or run it in a container
  ([deploy](https://neuro-kitchen.github.io/lucem/deploy/)).
- **Let agents drive the app**: its commands are MCP tools, and it asks before changing anything.

## Get the app

| | How |
|---|---|
| Desktop app | `pip install "lucem[app]"`, then `lucem app` ([install](https://neuro-kitchen.github.io/lucem/learn/get-started/install/)) |
| Web app, standalone | Open <https://neuro-kitchen.github.io/lucem/viewer/>: view the files you pick and the samples, nothing installed (processing needs a server or the desktop app) |
| Web app, with a server | `pip install "lucem[web]"`, then `lucem web --open` (`--data <folder>` serves a folder's images with the full command line installed); or the container `ghcr.io/neuro-kitchen/lucem:0.0.7` ([deploy](https://neuro-kitchen.github.io/lucem/deploy/)) |
| Command line | `cargo install --git https://github.com/neuro-kitchen/lucem --tag v0.0.7 lucem-cli` ([reference](https://neuro-kitchen.github.io/lucem/reference/cli/)) |
| Python package | `pip install lucem`; `lucem[hist]` adds histology ([Python](https://neuro-kitchen.github.io/lucem/learn/python/install/)) |
| Model plugins | `lucem plugins install all` (StarDist, InstanSeg, SAM; each under its own licence) |

## Quick start

### Python

```sh
pip install lucem
```

```python
# From packages/python/tests/test_custom.py (test_a_pipeline_stays_on_the_device_and_reports_its_halo)
from lucem import io
from lucem.ops import Pipeline, stage

image = io.sample_volume(64, 8)                     # a generated 3D sample; io.open("slide.ome.zarr") for yours
x = image.read_block(0, 0, [4, 0, 0], [1, 64, 64])[0]   # level, channel, start [z, y, x], size
pipe = Pipeline([stage.gaussian_blur(sigma=1.0), stage.threshold(value=0.3), stage.open(radius=1)])
mask = pipe(x)                                      # runs on the GPU, one upload and one read-back
print(pipe.halo, mask.dtype)                        # 6 uint32
```

### Rust

```sh
cargo add lucem@0.0.7
```

```rust
// From lucem-ops' Gaussian blur test (packages/lucem/lib/lucem-ops/src/filter/gaussian.rs)
use lucem::ops::filter::{GaussianBlur, gaussian_blur};
use lucem::{ComputeTarget, DeviceArray, Shape};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    lucem::core::init(); // LUCEM_ environment variables
    let client = ComputeTarget::from_env()?.client()?; // LUCEM_BACKEND=wgpu|cuda|cpu, else the first usable
    let image = DeviceArray::<f32>::filled(&client, Shape::new([17, 21]), 7.25)?;
    let blurred = gaussian_blur(&client, &image, &[2.0], &GaussianBlur::default())?;
    let values = blurred.to_host(&client);
    assert!(values.iter().all(|v| (v - 7.25).abs() < 1e-5)); // a constant image stays constant
    Ok(())
}
```

## Links

| | |
|---|---|
| Guide | <https://neuro-kitchen.github.io/lucem/> |
| API | docs.rs: [lucem](https://docs.rs/lucem), [lucem-core](https://docs.rs/lucem-core), [lucem-ops](https://docs.rs/lucem-ops), [lucem-hist](https://docs.rs/lucem-hist), [lucem-ml](https://docs.rs/lucem-ml) |
| How the repository is organized | [Organization](https://neuro-kitchen.github.io/lucem/reference/organization/) |
| Examples | [`examples/`](examples/), [`playground/`](playground/), the [course](https://neuro-kitchen.github.io/lucem/learn/course/) |
| Built on | [kitchen](https://github.com/neuro-kitchen/kitchen) 0.0.16 (the shared frame, runtime and contract), [Burn](https://burn.dev) for models, GPUI for the app |
| Discord | <https://discord.gg/BSNxQrhVJ8> |
| Contributing | [CONTRIBUTING.md](CONTRIBUTING.md) |
| Security | [SECURITY.md](SECURITY.md) |

## Licence

MIT OR Apache-2.0, at your option. The model plugins carry their own licences (Segment Anything 2:
Apache-2.0; StarDist: BSD-3-Clause; InstanSeg: Apache-2.0).
