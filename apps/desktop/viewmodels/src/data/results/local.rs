//! Computing a project's results here: each node's value and the analysis of an image.

#[allow(unused_imports)]
use super::*;

/// A node the evaluator asks the app for: a script node (run on its inputs, Python or Rust) or a
/// source node.
#[allow(clippy::too_many_arguments)]
/// `whole`: the whole-image pass (coarse level) rather than the view's region.
pub(super) fn node_value(
    client: &Client,
    doc: &ProjectDoc,
    plan: &Plan,
    py: &Pyramid,
    image: &str,
    id: &str,
    level: usize,
    z: usize,
    region: (usize, usize, usize, usize),
    whole: bool,
) -> Result<Value, String> {
    let Some(NodeKind::Script { path, inputs, output, params, enabled }) = doc.graph.node(id).map(|n| &n.kind) else {
        return source_value(client, doc, py, image, id, level, z, region, whole);
    };
    let name =
        std::path::Path::new(path).file_name().map_or_else(|| id.to_string(), |n| n.to_string_lossy().into_owned());
    let feeds = doc.graph.inputs(id);
    let mut host = Vec::with_capacity(inputs.len());
    for (i, port) in inputs.iter().enumerate() {
        let from = feeds
            .get(i)
            .cloned()
            .flatten()
            .ok_or_else(|| format!("{name} ({id}): its {} input is not connected", port.name))?;
        let v = evaluate(client, plan, &from, &mut |sid: &str| {
            node_value(client, doc, plan, py, image, sid, level, z, region, whole)
        })?;
        if v.port() != port.port {
            return Err(format!(
                "{name} ({id}): its {} input takes {}, {from} gives {}",
                port.name,
                port.port.name(),
                v.port().name()
            ));
        }
        // Off: the first input passes through when it is what the script gives
        if !enabled && i == 0 && v.port() == *output {
            return Ok(v);
        }
        let (h, w) = v.dims().ok_or_else(|| format!("{name}: a table cannot go into a script"))?;
        let data = v.to_host(client).unwrap_or_default();
        host.push((port.name.clone(), port.port, crate::data::script::HostArray { width: w, height: h, data }));
    }
    if !enabled {
        return Err(format!("{name} ({id}) is off, and its first input is not a {}", output.name()));
    }
    let out = crate::data::script::run_node(std::path::Path::new(path), &host, params, *output)?;
    let (rw, rh) = host.first().map_or((region.2, region.3), |a| (a.2.width, a.2.height));
    if (out.width, out.height) != (rw, rh) {
        return Err(format!(
            "{name} returned {} × {} px; it must keep the size of its input ({rw} × {rh})",
            out.width, out.height
        ));
    }
    let shape = Shape::new([out.height, out.width]);
    match output {
        PortType::Image => DeviceArray::from_host(client, shape, out.data).map(Value::Image),
        PortType::Mask => {
            DeviceArray::from_host(client, shape, out.data.iter().map(|&v| u32::from(v != 0.0)).collect())
                .map(Value::Mask)
        }
        _ => DeviceArray::from_host(client, shape, out.data.iter().map(|&v| v.max(0.0) as u32).collect())
            .map(Value::Labels),
    }
    .map_err(|e| e.to_string())
}

/// Values a stack source holds at most (planes × region): 256 MiB of f32.
const MAX_STACK: usize = 64 << 20;

/// A source node's raster over a region of `level`.
#[allow(clippy::too_many_arguments)]
pub(super) fn source_value(
    client: &Client,
    doc: &ProjectDoc,
    py: &Pyramid,
    image: &str,
    id: &str,
    level: usize,
    z: usize,
    (x0, y0, w, h): (usize, usize, usize, usize),
    whole: bool,
) -> Result<Value, String> {
    let node = doc.graph.node(id).ok_or_else(|| format!("no node {id}"))?;
    let ds = py.levels[level].downsample;
    match &node.kind {
        NodeKind::Source { image: img, channel } => {
            if img != image {
                return Err(format!("{id} reads another image ({img})"));
            }
            let l = &py.levels[level];
            let plane = ((z as f64 / l.z_downsample) as usize).min(l.depth - 1);
            let mut values = py.read_region_at(level, *channel, plane, x0, y0, w, h).map_err(|e| e.to_string())?;
            // Raw values to 0–1 by the channel's own range (one factor per channel: a setting
            // means the same on 8-, 12- and 16-bit images, in every tile)
            let (lo, hi) = py.ops_range(*channel);
            let k = 1.0 / (hi - lo).abs().max(1e-12);
            if lo != 0.0 || k != 1.0 {
                values.iter_mut().for_each(|v| *v = (*v - lo) * k);
            }
            DeviceArray::from_host(client, Shape::new([h, w]), values).map(Value::Image).map_err(|e| e.to_string())
        }
        NodeKind::Stack { image: img, axis, channel } => {
            if img != image {
                return Err(format!("{id} reads another image ({img})"));
            }
            let l = &py.levels[level];
            let plane = ((z as f64 / l.z_downsample) as usize).min(l.depth - 1);
            // (channel, plane) of each layer of the stack
            let layers: Vec<(usize, usize)> = match axis {
                StackAxis::Channels => (0..py.channels.len()).map(|c| (c, plane)).collect(),
                StackAxis::Z => (0..l.depth).map(|p| (*channel, p)).collect(),
            };
            if layers.len().saturating_mul(w * h) > MAX_STACK {
                return Err(format!(
                    "{id}: {} planes of {w} × {h} is too much to hold at once; zoom in, or Z project on a coarser view",
                    layers.len()
                ));
            }
            let mut data = Vec::with_capacity(layers.len() * w * h);
            for (c, p) in &layers {
                let (lo, hi) = py.ops_range(*c);
                let k = 1.0 / (hi - lo).abs().max(1e-12);
                let v = py.read_region_at(level, *c, *p, x0, y0, w, h).map_err(|e| e.to_string())?;
                data.extend(v.into_iter().map(|x| (x - lo) * k));
            }
            let a =
                DeviceArray::from_host(client, Shape::new([layers.len(), h, w]), data).map_err(|e| e.to_string())?;
            Ok(match axis {
                StackAxis::Channels => Value::Channels(a),
                StackAxis::Z => Value::Volume(a),
            })
        }
        NodeKind::Annotations { image: img, class } => {
            if img != image {
                return Err(format!("{id} reads another image ({img})"));
            }
            // The annotations of the plane shown (and those of every plane)
            let anns: Vec<_> = doc.annotations_of(image).filter(|a| a.on_plane(z)).collect();
            let mask = rasterize(&anns, class.as_deref(), x0, y0, w, h, ds);
            DeviceArray::from_host(client, Shape::new([h, w]), mask).map(Value::Mask).map_err(|e| e.to_string())
        }
        NodeKind::Model { image: img, channels, model, roi, prompts, enabled } => {
            if img != image {
                return Err(format!("{id} reads another image ({img})"));
            }
            if !enabled {
                return Err(format!("{model} ({id}) is off"));
            }
            // Models run only when asked (Run in the Inspector); otherwise their last run is drawn
            // where it lies, and nothing runs on a pan, a zoom or another node's change
            let signature =
                format!("{id}|{}", serde_json::to_string(&doc.graph.node(id).map(|n| &n.kind)).unwrap_or_default());
            let asked = !whole && crate::data::model_node::take_armed(id);
            if !asked {
                let ds = py.levels[level].downsample;
                return match crate::data::model_node::last_run(&signature) {
                    Some(run) => DeviceArray::from_host(
                        client,
                        Shape::new([h, w]),
                        crate::data::model_node::sample(&run, (x0, y0, w, h), ds),
                    )
                    .map(Value::Labels)
                    .map_err(|e| e.to_string()),
                    None => Err(format!("{model} has not run: press Run in its Inspector")),
                };
            }
            let l = &py.levels[level];
            let plane = ((z as f64 / l.z_downsample) as usize).min(l.depth - 1);
            // The region of interest: only the part of the asked region its annotations cover
            let rois: Vec<&crate::domain::annotation::Annotation> = match roi {
                Some(r) => {
                    let found: Vec<_> = doc.annotations_of(image).filter(|a| r.matches(a) && a.on_plane(z)).collect();
                    if found.is_empty() {
                        return Err(format!(
                            "{model} ({id}): no region annotation for its region of interest on this plane"
                        ));
                    }
                    found
                }
                None => Vec::new(),
            };
            let (sx, sy, sw, sh) = if rois.is_empty() {
                (x0, y0, w, h)
            } else {
                let b = rois
                    .iter()
                    .flat_map(|a| a.shape.outline())
                    .fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
                        (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
                    });
                // In level pixels, with a margin, clipped to the asked region
                let pad = 16.0;
                let bx0 = ((b.0 / ds - pad).floor().max(x0 as f64)) as usize;
                let by0 = ((b.1 / ds - pad).floor().max(y0 as f64)) as usize;
                let bx1 = ((b.2 / ds + pad).ceil().min((x0 + w) as f64)).max(0.0) as usize;
                let by1 = ((b.3 / ds + pad).ceil().min((y0 + h) as f64)).max(0.0) as usize;
                if bx1 <= bx0 || by1 <= by0 {
                    // Outside the region of interest: nothing to run
                    return DeviceArray::from_host(client, Shape::new([h, w]), vec![0u32; w * h])
                        .map(Value::Labels)
                        .map_err(|e| e.to_string());
                }
                (bx0, by0, bx1 - bx0, by1 - by0)
            };
            let labels: Vec<String> = py.channels.iter().map(|c| c.label.clone()).collect();
            let picked = crate::data::model_node::channels_of(channels, &labels);
            let planes: Vec<Vec<f32>> = picked
                .iter()
                .map(|&c| {
                    let (lo, hi) = py.ops_range(c);
                    let k = 1.0 / (hi - lo).abs().max(1e-12);
                    py.read_region_at(level, c, plane, sx, sy, sw, sh)
                        .map(|v| v.into_iter().map(|x| (x - lo) * k).collect())
                        .map_err(|e| e.to_string())
                })
                .collect::<Result<_, _>>()?;
            let mut sub = crate::data::model_node::run(
                doc,
                image,
                model,
                prompts.as_deref(),
                &planes,
                sw,
                sh,
                z,
                (sx, sy, sw, sh),
                ds,
                py.pixel_size_um.map(|u| u * ds),
            )?;
            if !rois.is_empty() {
                let inside = rasterize(&rois, None, sx, sy, sw, sh, ds);
                for (l, m) in sub.iter_mut().zip(inside) {
                    if m == 0 {
                        *l = 0;
                    }
                }
            }
            crate::data::model_node::store_run(
                signature,
                crate::data::model_node::Stored { x0: sx, y0: sy, w: sw, h: sh, ds, labels: sub.clone() },
            );
            let labels = if (sx, sy, sw, sh) == (x0, y0, w, h) {
                sub
            } else {
                let mut full = vec![0u32; w * h];
                for row in 0..sh {
                    let (dy, dx) = (sy - y0 + row, sx - x0);
                    full[dy * w + dx..dy * w + dx + sw].copy_from_slice(&sub[row * sw..(row + 1) * sw]);
                }
                full
            };
            DeviceArray::from_host(client, Shape::new([h, w]), labels).map(Value::Labels).map_err(|e| e.to_string())
        }
        _ => Err(format!("{id} is not a source")),
    }
}

/// The whole-image pass for `image`, on level-0 plane `z` of a volume.
pub fn analyze(client: &Client, doc: &ProjectDoc, py: &Pyramid, image: &str, z: usize) -> Analysis {
    let t0 = Instant::now();
    let level = level_under(py, ANALYSIS_SIDE);
    let l = py.levels[level].clone();
    let ds = l.downsample;
    let key = analysis_key(doc, image) ^ (z as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    let mut out = Analysis { key, image: image.to_string(), level, downsample: ds, ..Analysis::default() };
    let ids = nodes_of(doc, image);
    if ids.is_empty() {
        return out;
    }
    let plan = at_downsample(&doc.graph.plan(), ds);
    // Views are evaluated through what feeds them
    let targets: Vec<String> = ids
        .iter()
        .filter(|id| !matches!(doc.graph.node(id).map(|n| &n.kind), Some(NodeKind::View { .. })))
        .cloned()
        .collect();
    let zz = z.min(py.depth() - 1);
    let mut source =
        |id: &str| node_value(client, doc, &plan, py, image, id, level, zz, (0, 0, l.width, l.height), true);
    let values = evaluate_all(client, &plan, &targets, &mut source);
    for (id, v) in &values {
        match v {
            Ok(v) => {
                if let Some(p) = preview(client, v) {
                    out.previews.insert(id.clone(), p);
                }
            }
            Err(e) => {
                out.errors.insert(id.clone(), e.clone());
            }
        }
    }
    // Whole-image values: the threshold of each global threshold node, from its input
    for id in &targets {
        if let Some(PlanNodeOp { op, input: Some(input) }) = op_of(&plan, id)
            && let Some(Ok(Value::Image(a))) = values.get(&input)
        {
            let thresh = match op {
                Op::OtsuThreshold { bins } => lucem_ops::threshold::global::otsu(client, a, bins).ok(),
                Op::LiThreshold { bins } => lucem_ops::threshold::global::li(client, a, bins).ok(),
                Op::TriangleThreshold { bins } => lucem_ops::threshold::global::triangle(client, a, bins).ok(),
                _ => None,
            };
            if let Some(t) = thresh {
                out.thresholds.insert(id.clone(), t);
            }
        }
    }
    // Tables of the views fed by a Measure
    for v in doc.graph.views() {
        if let Some(from) = doc.graph.input(&v.id, 0) {
            match values.get(from) {
                Some(Ok(Value::Table(rows))) => {
                    out.tables.insert(v.id.clone(), TableResult { rows: Arc::new(rows.clone()), downsample: ds });
                }
                Some(Err(e)) => {
                    out.errors.insert(v.id.clone(), e.clone());
                }
                _ => {}
            }
            if let Some(p) = out.previews.get(from).cloned() {
                out.previews.insert(v.id.clone(), p);
            }
        } else {
            out.errors.insert(v.id.clone(), "Not connected: drag a result onto it".into());
        }
    }
    out.ms = t0.elapsed().as_secs_f64() * 1000.0;
    out
}
