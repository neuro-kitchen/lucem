---
title: Rust API
description: "The lucem crates on crates.io, where their API is documented, and where to start in each."
---

lucem's library crates are on crates.io, and docs.rs documents every public function and type
with its signature. To get the library through one dependency, use `lucem`: it re-exports
`lucem-core` and `lucem-ops` as modules, with `io` and `objects` behind features.

```toml
[dependencies]
lucem = "0.0.7"            # features: ops, io, objects (default), parquet; wgpu, cuda, cpu (default), hip
lucem-hist = "0.0.7"       # histology
```

| Crate | What it is | API |
|---|---|---|
| `lucem` | The umbrella crate: core, ops, reading and writing images (TIFF, OME-Zarr, pyramids, projects), objects | [docs.rs](https://docs.rs/lucem) |
| `lucem-core` | Device arrays and memory, shapes, compute targets, tiling | [docs.rs](https://docs.rs/lucem-core) |
| `lucem-ops` | Image operations on the device: filters, thresholds, morphology, segmentation, measurements | [docs.rs](https://docs.rs/lucem-ops) |
| `lucem-hist` | Histology: tissue, cells, classifiers, densities, the analysis engine and sessions | [docs.rs](https://docs.rs/lucem-hist) |
| `lucem-ml` | The model-plugin protocol: discovery, client, messages | [docs.rs](https://docs.rs/lucem-ml) |

The crates that run lucem's pipelines on kitchen (`lucem-operations`, `lucem-runtime`, …) are
not published; [Organization](/lucem/reference/organization/) lists every crate.

## In `lucem-ops`

| Need | Module | Start with |
|---|---|---|
| Smooth, sharpen, find edges | [`filter`](https://docs.rs/lucem-ops/latest/lucem_ops/filter/) | `gaussian_blur`, `median_filter`, `sobel`, `frangi` |
| Turn an image into a mask | [`threshold`](https://docs.rs/lucem-ops/latest/lucem_ops/threshold/) | `otsu`, `sauvola`, `hysteresis_threshold` |
| Clean up masks | [`morphology`](https://docs.rs/lucem-ops/latest/lucem_ops/morphology/) | `binary_open`, `remove_small_objects`, `remove_small_holes` |
| Split touching objects | [`segment`](https://docs.rs/lucem-ops/latest/lucem_ops/segment/) | `watershed`, `slic`, `expand_labels` |
| Measure objects | [`measure`](https://docs.rs/lucem-ops/latest/lucem_ops/measure/) | `label_components`, `region_features`, `pearson_r` |
| Contrast and exposure | [`intensity`](https://docs.rs/lucem-ops/latest/lucem_ops/intensity/) | `rescale_range`, `clahe`, `equalize_hist` |
| Separate stains | [`color`](https://docs.rs/lucem-ops/latest/lucem_ops/color/) | `unmix_stains` |
| Remove background, denoise | [`restore`](https://docs.rs/lucem-ops/latest/lucem_ops/restore/) | `rolling_ball`, `tv_chambolle`, `bilateral` |
| Find spots and features | [`feature`](https://docs.rs/lucem-ops/latest/lucem_ops/feature/) | `local_peaks`, `blobs_log`, `canny` |
| Warp, resize, pyramids | [`transform`](https://docs.rs/lucem-ops/latest/lucem_ops/transform/) | `affine_warp`, `resize`, `gaussian_pyramid` |
| Align images | [`register`](https://docs.rs/lucem-ops/latest/lucem_ops/register/) | `phase_correlation` |
| Compare results | [`metric`](https://docs.rs/lucem-ops/latest/lucem_ops/metric/) | `ssim`, `psnr`, `adapted_rand` |
| Tables of measurements | [`analytics`](https://docs.rs/lucem-ops/latest/lucem_ops/analytics/) | `regions_to_table`, `regions_to_record_batch` |

## Conventions

- **A client first.** Functions on the device take a CubeCL `Client`:
  call `lucem::core::init()` once, then `ComputeTarget::from_env()?.client()?` picks the runtime
  named by `LUCEM_BACKEND` (`wgpu`, `cpu`, `cuda`, `hip`), or else the first usable one.
- **Data on the device.** Images are `DeviceArray<F>` with a `Shape` (`[y, x]` or `[z, y, x]`,
  row-major). `DeviceArray::from_host` uploads, `to_host` reads back; nothing moves between host
  and device unless a function says so.
- **Three forms of an operation.** `op` returns a new array; `op_into` writes into an output you
  pass (no allocation, for loops and pipelines); `op_device` keeps a scalar result on the device
  (`otsu_device`) where `op` reads it back (`otsu`).
- **Errors** are `OpsResult<T>` (`lucem-ops`), `CoreResult<T>` (`lucem-core`) and `HistResult<T>`
  (`lucem-hist`); shapes are checked before any kernel runs.
- **The same operations by name.** A pipeline (`lucem-operations`), the app and `lucem run` call
  these functions through the [operation catalog](/lucem/reference/operations/).
