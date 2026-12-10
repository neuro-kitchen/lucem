---
title: Installing with uv & Python
description: "Install lucem and optional extras (web, app, hist, ml) in any uv or pyproject.toml project."
sidebar:
  order: 1
---

`lucem` is one wheel with NumPy, the GPU operators, OME-Zarr I/O and `@lucem.op`; histology, the desktop app and the web app are extras. Wheels are for CPython 3.12+ on Linux x86_64, Windows x64 and macOS arm64.

## Pick only what you need

```toml
# pyproject.toml
[project]
name = "my-histology-study"
requires-python = ">=3.12"
dependencies = [
    "lucem[hist,web]==0.0.7",
]
```

Or add from the terminal with `uv`:

```sh
uv add lucem                         # GPU ops, OME-Zarr I/O, @lucem.op
uv add "lucem[hist]"                 # + histology: stain deconvolution, tissue, cells
uv add "lucem[app]"                  # + the desktop app (`lucem app`)
uv add "lucem[web]"                  # + the web app (`lucem web`)
uv add "lucem[all]"                  # everything
```

The model plugins (StarDist, InstanSeg, SAM) are programs, installed by the full command line:

```sh
lucem plugins install all
```

## Ephemeral runs with `uv run`

Launch the browser viewer or inspect installed model plugins without creating a project:

```sh
uv run --with "lucem[web]" lucem web --open
uv run --with lucem lucem plugins
```

## Launching the UI from Python

```python
import lucem

# The web app (pip/uv install "lucem[web]")
lucem.web.serve(data="./slides", port=8080, open_browser=True)

# The desktop app (pip/uv install "lucem[app]")
lucem.app.open("./slides/sample.ome.zarr")
```
