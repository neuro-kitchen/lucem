---
title: Command line
description: The lucem command.
sidebar:
  order: 0
---

```text
lucem info <image>                     Describe an image
lucem doctor                           Which compute runtimes are usable
lucem autotune [--runtime NAME] [--sides 256,1024,2048] [--operators-only | --models-only]
                                       Tune this device once: the operators and every model
lucem run <spec.json> <image> <output> [--block N] [--runtime NAME]
                                       Run a pipeline over a whole image
lucem sample <output.ome.zarr> [--size N] [--depth N]
                                       Write a synthetic image (a volume with --depth)
lucem ops [--json]                     Every pipeline operation: family, types, parameters
lucem hist stains | tissue | cells <image> …
                                       Histology: stain vectors, tissue, cells
lucem session run <session.json> <image>... [--out DIR] [--runtime NAME]
                                       Run an analysis saved by the app on many images
lucem runtime [--data DIR] [--bind ADDR] …
                                       Serve DIR's images and compute to paired computers and pages
lucem clients [list | enroll | pair | revoke] …
                                       Who a runtime lets in: certificates, one-time codes
lucem pair <url> <code> --certificate HEX
                                       Pair this computer with a runtime
lucem plugins [list | install <stardist|instanseg|sam|all> [--version V]]
                                       The model plugins: list them, install prebuilt ones
lucem mcp [--runtime NAME]             lucem's tools for an agent (MCP over stdio):
                                       claude mcp add lucem -- lucem mcp
lucem samples <dir>                    Every sample as OME-Zarr files
lucem bench-codecs <image> [--level N] [--tiles N]
                                       Ratio and speed of zstd, LZ4 and Pcodec on its tiles
```

This is the full command line (`cargo install --git https://github.com/neuro-kitchen/lucem --tag
v0.0.7 lucem-cli`). The `lucem` that `pip install lucem` gives has five commands (`app`, `web`,
`autotune`, `plugins`, `version`); for any other it says how to install this one.

`--runtime` (or `LUCEM_RUNTIME`) chooses `cuda`, `wgpu` or `cpu`; by default the first usable.

## Tuning a device

The first time an operator or a model meets a device and an image size, CubeCL compiles its
kernels and benchmarks the candidates it has (a model's convolutions: every layer, at every tile
shape). The choices are kept in the user cache folder, so it happens once, but that once can take
minutes on a first image. `lucem autotune` does it ahead of time for everything: lucem's operators
over a grid of image sizes, then every model plugin found (each runs `<plugin> tune`: its installed
models on every tile shape), on every usable runtime. The app has the same as **File › Tune this
device**, and Python as `lucem.runtime.autotune()`.
