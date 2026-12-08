---
title: Python API
description: "Reference for the lucem Python package (lucem, lucem[web], lucem[app], lucem[hist], lucem[ml])."
sidebar:
  label: Overview
  order: 0
---

Install `lucem` with `uv` or `pip`, with the extras you need. Model plugins are programs, not
wheels: `lucem plugins install all` (the [command line](/lucem/reference/cli/)).

```sh
uv add lucem                         # runtime, io, ops, custom (@lucem.op), the model plugin client
uv add "lucem[hist]"                 # + histology: stains, tissue, cells, sessions
uv add "lucem[app]"                  # + the desktop app (`lucem app`)
uv add "lucem[web]"                  # + the web app (`lucem web`)
uv add "lucem[all]"                  # everything
```

## Module map

| Module | What it provides |
|---|---|
| [`lucem.runtime`](/lucem/reference/python/runtime/) | Query/select `cuda`, `wgpu`, or `cpu` and run `autotune()` |
| [`lucem.io`](/lucem/reference/python/io/) | Lazy OME-Zarr / OME-TIFF reading (`open`, an `Image`) and block-wise `ZarrWriter` |
| [`lucem.ops`](/lucem/reference/python/ops/) | Every operator of the catalog, and on-device `Pipeline` chains |
| [`lucem.custom`](/lucem/reference/python/custom/) | `@lucem.op`, `@lucem.transform`, `blocks()`, `measure()`, `segment()` |
| [`lucem.web` / `app` / `ml` / `hist`](/lucem/reference/python/app-web-ml/) | Launch browser/desktop UIs, discover ML plugins, run histology |
