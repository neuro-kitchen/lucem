---
title: Course
description: "Worked microscopy and histology examples, from a first GPU call to tiled @lucem.op plugins and ML models."
sidebar:
  label: Overview
  order: 0
---

Each page corresponds to a runnable script in the repository's `playground/` folder, building step
by step from a first GPU call to tiled custom Python operators and model plugins.

Every script makes its own fluorescence or histology test data with a known answer, so it needs no
download and checks its result on any machine.

| Chapter | What you learn |
|---|---|
| Basics | Runtimes (`cuda`, `wgpu`, `cpu`) and numerical agreement; writing and reading multi-channel OME-Zarr |
| Filtering | Removing uneven illumination with rolling ball, Gaussian denoising, and CLAHE local contrast |
| Segmentation | Otsu auto-thresholding and nuclei counted by labelling (`label`) |
| Pipelines | On-device `Pipeline` chains and shareable `.lucem-recipe.json` recipes |
| Custom ops | Writing `@lucem.op(family="Filter", halo=12)` tiled Python ops with zero seam artifacts |
| Histology & ML | `lucem[hist]` and the model plugins (`stardist`, `sam`, `instanseg`) |

## Run them yourself

From the repository root:

```sh
uv sync
uv run maturin develop --uv -m packages/python/bindings/lucem-py/Cargo.toml
uv run python playground/01_basics/01_runtimes.py
```

`LUCEM_RUNTIME=cpu` works on any machine without a GPU. Every script uses `# %%` cell markers so it
also opens directly as a notebook in VS Code, Positron, or Jupyter.
