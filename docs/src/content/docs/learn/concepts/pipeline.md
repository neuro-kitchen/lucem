---
title: The pipeline
description: Processing as a graph of typed steps, computed on the GPU and shown as layers.
sidebar:
  order: 3
---

The Pipeline is a graph. Data flows along its edges, and every edge carries one type:

| Type | What it is |
|---|---|
| `image` | Values per pixel (one channel, one plane, scaled 0–1) |
| `channels` | Every channel of one plane (`C × Y × X`): an RGB or multiplexed image |
| `volume` | One channel's planes along z (`Z × Y × X`) |
| `mask` | On or off per pixel |
| `labels` | An object id per pixel |
| `table` | One row per object |

### Scaled 0–1 by each channel's own range

Before any step sees a channel, its values are divided by the channel's own range, not by its
type's: 12-bit data stored in 16 bits goes from 0–4095 to 0–1, not to 0–0.06. The range is the
file's display window when it says less than the type's range (OME-Zarr `omero` window), else
the 99.9th percentile of the image, measured once. It is one factor per channel, so a value
means the same in every tile and at every zoom, and a setting like Threshold 0.1 means 10 % of
the channel's brightness on 8-, 12- and 16-bit images alike. Values above the range are kept
(over 1), never clipped; the file is never changed.

### Stacks and axes

A source can give a stack: **all channels** of an image (`channels`) or a channel's
**z-stack** (`volume`). The **Axes** operations turn stacks into single images and back, as
ImageJ's Stacks menu does:

| Operation | In → out |
|---|---|
| **Split channel** | `channels` → `image` (one channel) |
| **Merge to RGB** | three `image`s → `channels` |
| **Luminance** | `channels` → `image` (Rec. 709 for RGB, else the mean) |
| **Z project** (max, mean, sum, min) | `volume` → `image` |
| **Slice** | `volume` → `image` (one plane) |
| **As volume** / **As channels** | `channels` ↔ `volume` |

An `image → image` operation connected to a stack runs on every plane and gives a stack of the
same kind (ImageJ's "process all slices"). Operations that give a mask, labels or a table take
single images: connecting a stack to one is refused with what to add (Z project, Slice, Split
channel or Luminance).

Nodes are:

- **Sources**: a channel of an image, a stack (all channels, or a channel's z-stack), or the
  annotations of a class as a mask.
- **Operations**: filters, thresholds, morphology, segmentation, measurement. Each has typed
  inputs and one typed output, so a wrong connection is refused before anything runs. See
  [Operations](/lucem/reference/operations/).
- **Views**: a result drawn over the image in Explore and listed in Analyze.
- **Scripts**: a Python or Rust file as a step; edit it, save it, it runs again.
- **Models**: a model plugin as a step (for example StarDist nuclei → labels), run from the
  Inspector's **Run** button.

## Processing a channel

Adding a step to a channel (Layers → the channel → **Processing** → **Add step**, or the
**Process** menu) builds a chain for it in the graph. The processed result is drawn in the
channel's colour instead of the raw channel; **Raw** shows the original again. Nothing in the
image file changes.

## Headless

The same graph runs without the app over a whole image, block by block:

```sh
lucem run pipeline.json image.ome.zarr result.ome.zarr
```
