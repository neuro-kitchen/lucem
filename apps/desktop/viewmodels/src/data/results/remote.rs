//! Computing results on the page's server: the analysis, previews, script specs.

#[allow(unused_imports)]
use super::*;

/// Why a step on an image the page opened alone has no preview (its card says it instead of
/// "no result yet"; pipeline-and-results F5).
#[cfg(target_family = "wasm")]
const NO_SERVER: &str = "No preview on the page for an image opened here: open it from a server, or in the desktop app";

/// Downsamples a host raster (`w × h`) to at most [`PREVIEW_SIDE`] on its longer edge and renders
/// it as a Pipeline node thumbnail. Shared by desktop [`analyze`] and browser [`analyze_remote`].
pub(super) fn preview_from_host(host: &[f32], w: usize, h: usize, port: PortType) -> Arc<RenderImage> {
    let step = (w.max(h) as f64 / PREVIEW_SIDE as f64).ceil().max(1.0) as usize;
    let (pw, ph) = (w.div_ceil(step), h.div_ceil(step));
    let mut small = Vec::with_capacity(pw * ph);
    for y in 0..ph {
        for x in 0..pw {
            // Labels and masks: a sample (never mix ids); images: the max of the block (thin
            // structures stay visible)
            let (yy, xx) = (y * step, x * step);
            let v = match port {
                PortType::Image => {
                    let mut m = f32::MIN;
                    for dy in 0..step.min(h - yy) {
                        for dx in 0..step.min(w - xx) {
                            m = m.max(host[(yy + dy) * w + xx + dx]);
                        }
                    }
                    m
                }
                _ => host[yy * w + xx],
            };
            small.push(v);
        }
    }
    let style = match port {
        PortType::Image => {
            let (lo, hi) = percentiles(&small, 0.01, 0.995);
            LayerStyle::Intensity { min: lo, max: hi, lut: ColormapLut::Grayscale, alpha: 1.0 }
        }
        PortType::Mask => LayerStyle::Mask { color: [0, 220, 255], alpha: 1.0 },
        _ => LayerStyle::Labels { alpha: 1.0 },
    };
    render_layer(&small, pw, ph, style)
}

/// Coarse node thumbnails for the Pipeline canvas in a served browser page: reads the coarsest
/// level ≤ `PREVIEW_SIDE * 2` for each source and op node from the server.
#[cfg(target_family = "wasm")]
pub fn analyze_remote(doc: &ProjectDoc, py: &Pyramid, image: &str, z: usize) -> Analysis {
    let t0 = Instant::now();
    let level = level_under(py, PREVIEW_SIDE * 2);
    let l = py.levels[level].clone();
    let ds = l.downsample;
    let key = analysis_key(doc, image) ^ (z as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut out = Analysis { key, image: image.to_string(), level, downsample: ds, ..Analysis::default() };
    let ids = nodes_of(doc, image);
    if ids.is_empty() {
        return out;
    }
    let plane = ((z as f64 / l.z_downsample) as usize).min(l.depth.saturating_sub(1));
    let link = crate::data::remote::page_link();
    let served = py
        .path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .and_then(|p| crate::data::remote::split_remote(&p).map(|(_, s)| s.to_string()));
    for id in &ids {
        let Some(node) = doc.graph.node(id) else { continue };
        match &node.kind {
            NodeKind::Source { image: img, channel } if img == image => {
                match py.read_region_at(level, *channel, plane, 0, 0, l.width, l.height) {
                    Ok(mut vals) => {
                        let top = py.channels.get(*channel).map_or(1.0, |c| c.range.1);
                        if top > 1.0 {
                            let k = 1.0 / top;
                            vals.iter_mut().for_each(|v| *v *= k);
                        }
                        out.previews.insert(id.clone(), preview_from_host(&vals, l.width, l.height, PortType::Image));
                    }
                    Err(e) => {
                        out.errors.insert(id.clone(), e.to_string());
                    }
                }
            }
            NodeKind::Op { op, .. } => {
                let port = op.output();
                if port == PortType::Table {
                    continue;
                }
                let (Some(link), Some(served)) = (&link, &served) else {
                    // An image the page opened alone: no server computes its steps yet
                    out.errors.insert(id.clone(), NO_SERVER.into());
                    continue;
                };
                let spec =
                    match spec_for(doc, image, id).and_then(|s| serde_json::to_string(&s).map_err(|e| e.to_string())) {
                        Ok(s) => s,
                        Err(e) => {
                            out.errors.insert(id.clone(), e);
                            continue;
                        }
                    };
                match link
                    .open(served, Some(spec))
                    .map_err(|e| e.to_string())
                    .and_then(|p| p.read_region_at(level, 0, plane, 0, 0, l.width, l.height).map_err(|e| e.to_string()))
                {
                    Ok(vals) => {
                        out.previews.insert(id.clone(), preview_from_host(&vals, l.width, l.height, port));
                    }
                    Err(e) => {
                        out.errors.insert(id.clone(), e);
                    }
                }
            }
            NodeKind::Script { output, .. } => {
                let port = *output;
                if port == PortType::Table {
                    continue;
                }
                let (Some(link), Some(served)) = (&link, &served) else {
                    // An image the page opened alone: no server computes its steps yet
                    out.errors.insert(id.clone(), NO_SERVER.into());
                    continue;
                };
                let Some(spec_res) = remote_script_spec(doc, image, id) else { continue };
                let spec = match spec_res {
                    Ok(s) => s,
                    Err(e) => {
                        out.errors.insert(id.clone(), e);
                        continue;
                    }
                };
                match link
                    .open(served, Some(spec))
                    .map_err(|e| e.to_string())
                    .and_then(|p| p.read_region_at(level, 0, plane, 0, 0, l.width, l.height).map_err(|e| e.to_string()))
                {
                    Ok(vals) => {
                        out.previews.insert(id.clone(), preview_from_host(&vals, l.width, l.height, port));
                    }
                    Err(e) => {
                        out.errors.insert(id.clone(), e);
                    }
                }
            }
            _ => {}
        }
    }
    for v in doc.graph.views() {
        if let Some(from) = doc.graph.input(&v.id, 0) {
            if let Some(p) = out.previews.get(from).cloned() {
                out.previews.insert(v.id.clone(), p);
            }
        }
    }
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}

/// If `target` is a `NodeKind::Script` fed by a channel source of `image`, encodes a
/// `{"script_node": ...}` tile spec for `lucem runtime --web` to execute on the server.
#[cfg(target_family = "wasm")]
pub(super) fn remote_script_spec(doc: &ProjectDoc, image: &str, target: &str) -> Option<Result<String, String>> {
    let node = doc.graph.node(target)?;
    let NodeKind::Script { path, inputs, params, enabled, .. } = &node.kind else {
        return None;
    };
    let src_id = doc.graph.input(target, 0)?;
    let channel = match doc.graph.node(src_id).map(|n| &n.kind) {
        Some(NodeKind::Source { image: i, channel }) if i == image => *channel,
        _ => return Some(Err("Connect a channel Source node directly into this script node on the server".into())),
    };
    let input_name = inputs.first().map(|i| i.name.clone()).unwrap_or_else(|| "image".into());
    let param_pairs: Vec<(&str, f64)> = params.iter().map(|p| (p.name.as_str(), p.value)).collect();
    let payload = serde_json::json!({
        "script_node": {
            "path": path,
            "source_channel": channel,
            "input_name": input_name,
            "params": param_pairs,
            "enabled": enabled,
            "halo": 12usize,
            "normalize": true,
        }
    });
    Some(serde_json::to_string(&payload).map_err(|e| e.to_string()))
}

/// Each raster view of `req.image`, computed by the page's server: the view's chain as a
/// pipeline the server runs on the tiles of the region (their halo read there), drawn here as
/// the desktop draws its own results. A browser page has no compute of its own.
#[cfg(target_family = "wasm")]
pub fn compute_remote(
    doc: &ProjectDoc,
    pyramid: &Pyramid,
    req: &ResultRequest,
    latest: &std::sync::atomic::AtomicU64,
    generation: u64,
) -> Vec<LayerResult> {
    let mut out = Vec::new();
    let Some(link) = crate::data::remote::page_link() else { return out };
    let Some(path) = pyramid.path.as_ref().map(|p| p.to_string_lossy().into_owned()) else { return out };
    let Some((_, served)) = crate::data::remote::split_remote(&path).map(|(a, p)| (a.to_string(), p.to_string()))
    else {
        return out;
    };
    let n_channels = doc.image(&req.image).map_or(0, |i| i.channels.len());
    let processed = doc.graph.processed_channels(&req.image, n_channels);
    // Skip channel views whose steps are all off (or hidden channel), so disabling an op shows
    // the clean original channel view instead of drawing a cyan overlay on top.
    let channel_visible = |c: usize| doc.image(&req.image).and_then(|i| i.channels.get(c)).is_none_or(|d| d.visible);
    let raw_views: std::collections::HashSet<String> = (0..n_channels)
        .filter_map(|c| doc.graph.channel_layer(&req.image, c).map(|v| (c, v)))
        .filter(|(c, v)| !processed.values().any(|p| p == v) || !channel_visible(*c))
        .map(|(_, v)| v)
        .collect();
    // Every layer that draws: the views, and chains whose output was removed (their last step)
    for d in doc.graph.drawn().into_iter().filter(|d| doc.graph.images_of(&d.id).contains(&req.image)) {
        if latest.load(std::sync::atomic::Ordering::Acquire) != generation {
            break;
        }
        if raw_views.contains(&d.id) {
            continue;
        }
        let style = &d.style;
        let t0 = Instant::now();
        let base = LayerResult {
            view: d.id.clone(),
            image: req.image.clone(),
            rect: [0.0; 4],
            layer: None,
            port: None,
            error: None,
            ms: 0.0,
            level: 0,
            timings: EvalTimings::default(),
        };
        let Some(target) = d.target.clone() else { continue };
        let Some(port) = doc.graph.node(&target).and_then(|n| n.kind.output()) else { continue };
        if port == PortType::Table || !style.visible {
            continue;
        }
        let spec = match remote_script_spec(doc, &req.image, &target) {
            Some(Ok(s)) => s,
            Some(Err(e)) => {
                out.push(LayerResult { error: Some(e), ..base });
                continue;
            }
            None => match spec_for(doc, &req.image, &target)
                .and_then(|s| serde_json::to_string(&s).map_err(|e| e.to_string()))
            {
                Ok(s) => s,
                Err(e) => {
                    out.push(LayerResult { error: Some(e), ..base });
                    continue;
                }
            },
        };
        let mut level = pyramid.level_for_zoom(req.zoom);
        while level < pyramid.coarsest()
            && ((req.rect[2] / pyramid.levels[level].downsample) as usize)
                .max((req.rect[3] / pyramid.levels[level].downsample) as usize)
                > MAX_SIDE
        {
            level += 1;
        }
        let l = pyramid.levels[level].clone();
        let ds = l.downsample;
        let vx0 = (req.rect[0] / ds).floor().max(0.0) as usize;
        let vy0 = (req.rect[1] / ds).floor().max(0.0) as usize;
        let vx1 = (((req.rect[0] + req.rect[2]) / ds).ceil().max(0.0) as usize).min(l.width);
        let vy1 = (((req.rect[1] + req.rect[3]) / ds).ceil().max(0.0) as usize).min(l.height);
        if vx1 <= vx0 || vy1 <= vy0 {
            continue;
        }
        let plane = ((req.z as f64 / l.z_downsample) as usize).min(l.depth - 1);
        let (cw, ch) = (vx1 - vx0, vy1 - vy0);
        let values = link.open(&served, Some(spec)).map_err(|e| e.to_string()).and_then(|p| {
            let (tx0, tx1) = (vx0 / l.tile_w, (vx1 - 1) / l.tile_w);
            let (ty0, ty1) = (vy0 / l.tile_h, (vy1 - 1) / l.tile_h);
            let mut buf = vec![0.0f32; cw * ch];
            for ty in ty0..=ty1 {
                for tx in tx0..=tx1 {
                    if latest.load(std::sync::atomic::Ordering::Acquire) != generation {
                        return Err(String::new());
                    }
                    let tile = p.read_tile_at(level, 0, plane, tx, ty).map_err(|e| e.to_string())?;
                    let (gx0, gy0) = (tx * l.tile_w, ty * l.tile_h);
                    let (ix0, iy0) = (gx0.max(vx0), gy0.max(vy0));
                    let (ix1, iy1) = ((gx0 + tile.width).min(vx1), (gy0 + tile.height).min(vy1));
                    for y in iy0..iy1 {
                        let src_row = (y - gy0) * tile.width + (ix0 - gx0);
                        let dst_row = (y - vy0) * cw + (ix0 - vx0);
                        let n = ix1 - ix0;
                        buf[dst_row..dst_row + n].copy_from_slice(&tile.data[src_row..src_row + n]);
                    }
                }
            }
            Ok(buf)
        });
        match values {
            Ok(crop) => {
                let rect = [vx0 as f64 * ds, vy0 as f64 * ds, cw as f64 * ds, ch as f64 * ds];
                out.push(drawn(doc, pyramid, req, &processed, style, base, port, &crop, (cw, ch), rect, level, t0));
            }
            Err(e) if e.is_empty() => break,
            Err(e) => out.push(LayerResult { error: Some(e), level, ..base }),
        }
    }
    out
}
