//! Results of the graph, in two passes (as a classifier is previewed on a constrained pyramid
//! level and runs it on the whole image):
//!
//! 1. **Analysis** ([`analyze`]): the whole image at a capped level (the finest whose longer side
//!    is ≤ [`ANALYSIS_SIDE`]). Every node is computed once there; it gives each node's preview (the
//!    thumbnails on the Pipeline canvas), the values ops need from the *whole* image (Otsu
//!    thresholds), and the tables of Measure results (every object of the image, stable while
//!    panning). It runs again only when the graph, the annotations or the image change.
//! 2. **View** ([`compute`]): each raster view over the visible region (plus the margin its ops
//!    need) at the level the zoom asks for, with the whole-image values fixed, so what is drawn
//!    agrees with the analysis at every zoom.
//!
//! Op sizes are level-0 pixels and are scaled to the level they run on.

use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use web_time::Instant;

use crate::screens::explore::view::{ColormapLut, LayerStyle, render_layer};
use gpui_kit::RenderImage;
use lucem::io::Pyramid;
use lucem_core::Shape;
use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::DeviceArray;
use lucem_operations::{
    EvalCache, EvalTimings, Op, Plan, PortType, Value, align_region, at_downsample, crop_and_download, evaluate,
    evaluate_all, evaluate_cached, halo,
};
use lucem_ops::measure::RegionFeatures;

use crate::domain::annotation::rasterize;
use crate::domain::graph::{NodeKind, StackAxis, ViewStyle};
use crate::domain::project::ProjectDoc;

/// Largest side of a region computed for the view (px at its level).
pub const MAX_SIDE: usize = 2048;
/// Longer side of the level the whole-image analysis runs on.
pub const ANALYSIS_SIDE: usize = 2048;
/// Longer side of a node preview.
pub const PREVIEW_SIDE: usize = 192;

/// What is on screen: an image and the visible level-0 rectangle at a zoom.
#[derive(Debug, Clone, PartialEq)]
pub struct ResultRequest {
    pub image: String,
    /// `x, y, w, h` in level-0 px.
    pub rect: [f64; 4],
    /// Screen px per level-0 px (times the display's scale).
    pub zoom: f64,
    /// The plane shown, level-0 planes.
    pub z: usize,
}

/// One view's layer over the visible region.
#[derive(Clone)]
pub struct LayerResult {
    pub view: String,
    pub image: String,
    /// Where the layer sits, level-0 px (`x, y, w, h`).
    pub rect: [f64; 4],
    pub layer: Option<Arc<RenderImage>>,
    pub port: Option<PortType>,
    pub error: Option<String>,
    pub ms: f64,
    pub level: usize,
    pub timings: EvalTimings,
}

/// A Measure result over the whole image.
#[derive(Clone)]
pub struct TableResult {
    pub rows: Arc<Vec<RegionFeatures>>,
    /// Level-0 px per pixel of the analysis level (object coordinates are in its pixels).
    pub downsample: f64,
}

/// The whole-image pass.
#[derive(Clone, Default)]
pub struct Analysis {
    pub key: u64,
    pub image: String,
    pub level: usize,
    pub downsample: f64,
    /// Each node's result, small.
    pub previews: HashMap<String, Arc<RenderImage>>,
    /// Why a node has no result.
    pub errors: HashMap<String, String>,
    /// Threshold of each Otsu node, on the whole image.
    pub thresholds: HashMap<String, f64>,
    /// Tables of views fed by a Measure.
    pub tables: HashMap<String, TableResult>,
    pub ms: f64,
}

/// What the analysis of `image` depends on: the graph, the image's annotations, the image.
pub fn analysis_key(doc: &ProjectDoc, image: &str) -> u64 {
    let mut h = std::collections::hash_map::DefaultHasher::new();
    image.hash(&mut h);
    // What the results depend on: the steps and how they connect. Not where a node sits on the
    // canvas, nor how a result is drawn (a view's style): moving a node or changing an opacity
    // computed the whole image again, and every layer was drawn again (the jitter, 12-09)
    for n in &doc.graph.nodes {
        n.id.hash(&mut h);
        let kind = match &n.kind {
            NodeKind::View { name, .. } => NodeKind::View { name: name.clone(), style: Default::default() },
            k => k.clone(),
        };
        serde_json::to_string(&kind).unwrap_or_default().hash(&mut h);
    }
    serde_json::to_string(&doc.graph.edges).unwrap_or_default().hash(&mut h);
    for a in doc.annotations_of(image) {
        serde_json::to_string(a).unwrap_or_default().hash(&mut h);
    }
    // A script saved again runs again
    for n in &doc.graph.nodes {
        if let NodeKind::Script { path, .. } = &n.kind {
            std::fs::metadata(path).and_then(|m| m.modified()).ok().hash(&mut h);
        }
    }
    h.finish()
}

/// Nodes that read `image` (directly or upstream).
fn nodes_of(doc: &ProjectDoc, image: &str) -> Vec<String> {
    doc.graph.nodes.iter().filter(|n| doc.graph.images_of(&n.id).contains(image)).map(|n| n.id.clone()).collect()
}

/// The finest level whose longer side is ≤ `side` (else the coarsest).
fn level_under(py: &Pyramid, side: usize) -> usize {
    (0..py.levels.len()).find(|&l| py.levels[l].width.max(py.levels[l].height) <= side).unwrap_or(py.coarsest())
}

struct PlanNodeOp {
    op: Op,
    input: Option<String>,
}

fn op_of(plan: &Plan, id: &str) -> Option<PlanNodeOp> {
    let n = plan.get(id)?;
    Some(PlanNodeOp { op: n.op.clone()?, input: n.inputs.first().cloned().flatten() })
}

/// A small image of a value (rasters only).
fn preview(client: &Client, v: &Value) -> Option<Arc<RenderImage>> {
    let (h, w) = v.dims()?;
    let host = v.to_host(client)?;
    Some(preview_from_host(&host, w, h, v.port()))
}

/// The plan for a region: sizes for `ds`, and each Otsu node fixed at its whole-image threshold.
fn region_plan(doc: &ProjectDoc, ds: f64, thresholds: &HashMap<String, f64>) -> Plan {
    let mut plan = at_downsample(&doc.graph.plan(), ds);
    for (id, t) in thresholds {
        if let Some(n) = plan.get_mut(id) {
            n.op = Some(Op::Threshold { value: *t });
        }
    }
    plan
}

/// Each raster view of `req.image` over the visible region (with a fresh cache; interactive views
/// pass a persistent [`EvalCache`] through [`compute_cached`]).
pub fn compute(
    client: &Client,
    doc: &ProjectDoc,
    pyramid: &Pyramid,
    req: &ResultRequest,
    analysis: &Analysis,
) -> Vec<LayerResult> {
    let cache = EvalCache::default();
    compute_cached(client, doc, pyramid, req, analysis, &cache)
}

/// Each raster view of `req.image` over the visible region, reusing uploaded inputs and unchanged
/// upstream node outputs from `cache` on the device and cropping halos on the GPU before read-back.
pub fn compute_cached(
    client: &Client,
    doc: &ProjectDoc,
    pyramid: &Pyramid,
    req: &ResultRequest,
    analysis: &Analysis,
    cache: &EvalCache,
) -> Vec<LayerResult> {
    // Every layer that draws: the views, and chains whose output was removed (their last step)
    let views: Vec<crate::domain::graph::Drawn> =
        doc.graph.drawn().into_iter().filter(|d| doc.graph.images_of(&d.id).contains(&req.image)).collect();
    let n_channels = doc.image(&req.image).map_or(0, |i| i.channels.len());
    let processed = doc.graph.processed_channels(&req.image, n_channels);
    // The view of a channel's chain with every step off (or Raw): the channel draws as it is;
    // a hidden channel hides its processing too (its eye in Layers acts on both)
    let channel_visible = |c: usize| doc.image(&req.image).and_then(|i| i.channels.get(c)).is_none_or(|d| d.visible);
    let raw_views: std::collections::HashSet<String> = (0..n_channels)
        .filter_map(|c| doc.graph.channel_layer(&req.image, c).map(|v| (c, v)))
        .filter(|(c, v)| !processed.values().any(|p| p == v) || !channel_visible(*c))
        .map(|(_, v)| v)
        .collect();
    let mut out = Vec::new();
    for crate::domain::graph::Drawn { id: view, target, style } in views {
        if raw_views.contains(&view) {
            continue;
        }
        let t0 = Instant::now();
        let base = LayerResult {
            view: view.clone(),
            image: req.image.clone(),
            rect: [0.0; 4],
            layer: None,
            port: None,
            error: None,
            ms: 0.0,
            level: 0,
            timings: EvalTimings::default(),
        };
        let Some(target) = target else {
            out.push(LayerResult { error: Some("Not connected: drag a result onto it in Pipeline".into()), ..base });
            continue;
        };
        let port = doc.graph.node(&target).and_then(|n| n.kind.output());
        // Tables come from the analysis; hidden layers are not computed
        if port == Some(PortType::Table) || !style.visible {
            continue;
        }
        // The level: sharp at this zoom, but never a region over MAX_SIDE a side
        let mut level = pyramid.level_for_zoom(req.zoom);
        let margin_at = |l: usize| halo(&region_plan(doc, pyramid.levels[l].downsample, &analysis.thresholds), &target);
        while level < pyramid.coarsest() && {
            let ds = pyramid.levels[level].downsample;
            let m = margin_at(level);
            ((req.rect[2] / ds).ceil() as usize + 2 * m).max((req.rect[3] / ds).ceil() as usize + 2 * m) > MAX_SIDE
        } {
            level += 1;
        }
        let l = pyramid.levels[level].clone();
        let ds = l.downsample;
        let plan = region_plan(doc, ds, &analysis.thresholds);
        let margin = halo(&plan, &target);
        let vx0 = (req.rect[0] / ds).floor().max(0.0) as usize;
        let vy0 = (req.rect[1] / ds).floor().max(0.0) as usize;
        let vx1 = (((req.rect[0] + req.rect[2]) / ds).ceil().max(0.0) as usize).min(l.width);
        let vy1 = (((req.rect[1] + req.rect[3]) / ds).ceil().max(0.0) as usize).min(l.height);
        if vx1 <= vx0 || vy1 <= vy0 {
            continue;
        }
        let (x0, y0, w, h) = align_region(
            vx0.saturating_sub(margin),
            vy0.saturating_sub(margin),
            (vx1 + margin).min(l.width),
            (vy1 + margin).min(l.height),
            l.width,
            l.height,
        );
        let region_tag = format!("{}|L{level}|Z{}|{x0},{y0},{w},{h}", req.image, req.z);
        let mut source =
            |id: &str| node_value(client, doc, &plan, pyramid, &req.image, id, level, req.z, (x0, y0, w, h), false);
        let (value, mut timings) = match evaluate_cached(client, &plan, &target, &region_tag, cache, &mut source) {
            Ok(v) => v,
            Err(e) => {
                out.push(LayerResult { error: Some(e), level, ..base });
                continue;
            }
        };
        let port = value.port();
        let (cw, ch) = (vx1 - vx0, vy1 - vy0);
        let (crop, readback_ms) = match crop_and_download(client, &value, x0, y0, w, h, vx0, vy0, cw, ch) {
            Ok(v) => v,
            Err(_) => continue,
        };
        timings.readback_ms = readback_ms;
        let base = LayerResult { timings, ..base };
        let rect = [vx0 as f64 * ds, vy0 as f64 * ds, cw as f64 * ds, ch as f64 * ds];
        out.push(drawn(doc, pyramid, req, &processed, &style, base, port, &crop, (cw, ch), rect, level, t0));
    }
    out
}

/// A view's values over its region (`crop`, `cw × ch`) drawn as its layer: a channel's
/// processing in that channel's colour and window, else by the view's style.
#[allow(clippy::too_many_arguments)]
fn drawn(
    doc: &ProjectDoc,
    pyramid: &Pyramid,
    req: &ResultRequest,
    processed: &HashMap<usize, String>,
    style: &ViewStyle,
    base: LayerResult,
    port: PortType,
    crop: &[f32],
    (cw, ch): (usize, usize),
    rect: [f64; 4],
    level: usize,
    t0: Instant,
) -> LayerResult {
    if let Some(c) = processed.iter().find(|(_, v)| **v == base.view).map(|(c, _)| *c)
        && port == PortType::Image
        && let Some(chan) = doc.image(&req.image).and_then(|i| i.channels.get(c))
    {
        // The channel's window (raw values) on the ops' scale (Pyramid::ops_range)
        let (lo, hi) = pyramid.ops_range(c);
        let k = 1.0 / (hi - lo).abs().max(1e-12);
        let image = channel_layer(crop, cw, (chan.min - lo) * k, (chan.max - lo) * k, chan.gamma, chan.color);
        return LayerResult {
            rect,
            layer: Some(image),
            port: Some(port),
            level,
            ms: t0.elapsed().as_secs_f64() * 1000.0,
            ..base
        };
    }
    let layer_style = match port {
        PortType::Image => {
            let (lo, hi) = percentiles(crop, 0.01, 0.99);
            LayerStyle::Intensity { min: lo, max: hi, lut: lut(&style.colormap), alpha: style.opacity }
        }
        PortType::Mask => LayerStyle::Mask { color: style.color, alpha: style.opacity },
        _ => LayerStyle::Labels { alpha: style.opacity },
    };
    LayerResult {
        rect,
        layer: Some(render_layer(crop, cw, ch, layer_style)),
        port: Some(port),
        level,
        ms: t0.elapsed().as_secs_f64() * 1000.0,
        ..base
    }
}

/// The pipeline that computes `target` from the channels of `image`, as data the server runs on
/// tiles (`lucem_operations::PipelineSpec`): its sources are channels, its nodes the operators.
/// Script, model and annotation nodes run in the desktop app (a server cannot run them on tiles
/// yet): a chain that needs one says so.
pub fn spec_for(doc: &ProjectDoc, image: &str, target: &str) -> Result<lucem_operations::PipelineSpec, String> {
    let mut sources = std::collections::BTreeMap::new();
    let mut nodes = std::collections::BTreeMap::new();
    for n in &doc.graph.nodes {
        match &n.kind {
            NodeKind::Source { image: i, channel } if i == image => {
                sources.insert(n.id.clone(), *channel);
            }
            NodeKind::Stack { image: i, .. } if i == image => {
                return Err(format!(
                    "{}: stacks (all channels, z-stacks) run in the desktop app for now, not on a server's tiles",
                    n.id
                ));
            }
            NodeKind::Op { op, enabled } => {
                let inputs = doc.graph.inputs(&n.id).into_iter().map(Option::unwrap_or_default).collect();
                nodes.insert(n.id.clone(), lucem_operations::SpecNode { op: op.clone(), inputs, enabled: *enabled });
            }
            _ => {}
        }
    }
    let spec = lucem_operations::PipelineSpec { sources, nodes, target: target.to_string(), level: 0, normalize: true };
    spec.validate()
        .map_err(|e| format!("{e} (scripts, models and annotations as inputs run in the desktop app for now)"))?;
    Ok(spec)
}

/// A channel's processed values drawn as the channel is: through its window and gamma, in its
/// colour, opaque where bright (over the other channels).
fn channel_layer(
    v: &[f32],
    w: usize,
    min: f32,
    max: f32,
    gamma: f32,
    color: [u8; 3],
) -> std::sync::Arc<gpui_kit::RenderImage> {
    let span = (max - min).abs().max(1e-12);
    let g = 1.0 / gamma.max(1e-3);
    let mut out = vec![0u8; v.len() * 4];
    for (px, &x) in out.as_chunks_mut::<4>().0.iter_mut().zip(v) {
        let t = ((x - min) / span).clamp(0.0, 1.0).powf(g);
        px.copy_from_slice(&[
            (color[2] as f32 * t) as u8,
            (color[1] as f32 * t) as u8,
            (color[0] as f32 * t) as u8,
            (t * 255.0) as u8,
        ]);
    }
    crate::screens::explore::view::bgra_image(w, v.len() / w.max(1), out)
}

/// The colour map named in a view's style.
pub fn lut(name: &str) -> ColormapLut {
    match name {
        "grayscale" | "gray" => ColormapLut::Grayscale,
        "viridis" => ColormapLut::Viridis,
        "inferno" => ColormapLut::Inferno,
        "cyan" => ColormapLut::CyanGfp,
        _ => ColormapLut::Magma,
    }
}

/// Colour maps a view can use, as stored.
pub const COLORMAPS: [&str; 5] = ["magma", "viridis", "inferno", "grayscale", "cyan"];

/// Low and high quantiles of `v` (on a sample of at most 64k values).
pub fn percentiles(v: &[f32], lo: f64, hi: f64) -> (f32, f32) {
    let step = (v.len() / 65_536).max(1);
    let mut s: Vec<f64> = v.iter().step_by(step).copied().filter(|x| x.is_finite()).map(f64::from).collect();
    if s.is_empty() {
        return (0.0, 1.0);
    }
    s.sort_by(|a, b| a.total_cmp(b));
    let at = |q: f64| kitchen_math::stats::host::quantile_sorted(&s, q) as f32;
    let (a, b) = (at(lo), at(hi));
    if b > a { (a, b) } else { (a, a + 1e-6) }
}

/// Level-0 centroid of a table row.
pub fn centroid_l0(r: &RegionFeatures, downsample: f64) -> Option<(f64, f64)> {
    let (y, x) = (*r.centroid.first()?, *r.centroid.get(1)?);
    Some((x * downsample, y * downsample))
}

/// Results by view id.
pub type Results = HashMap<String, LayerResult>;

mod local;
#[allow(unused_imports)]
pub use local::*;
mod remote;
#[allow(unused_imports)]
pub use remote::*;

#[cfg(test)]
mod key_tests {
    use super::*;
    use crate::domain::graph::GraphNode;

    fn doc() -> ProjectDoc {
        let mut d = ProjectDoc::default();
        d.graph.nodes.push(GraphNode {
            id: "s".into(),
            x: 0.,
            y: 0.,
            kind: NodeKind::Source { image: "img1".into(), channel: 0 },
        });
        d.graph.nodes.push(GraphNode {
            id: "v".into(),
            x: 260.,
            y: 0.,
            kind: NodeKind::View { name: "Blur".into(), style: ViewStyle::default() },
        });
        d
    }

    #[test]
    fn the_results_key_ignores_positions_and_how_a_result_is_drawn() {
        let a = doc();
        let mut b = doc();
        b.graph.nodes[0].x = 500.;
        if let NodeKind::View { style, .. } = &mut b.graph.nodes[1].kind {
            style.opacity = 0.3;
            style.visible = false;
        }
        assert_eq!(analysis_key(&a, "img1"), analysis_key(&b, "img1"));
        // A step that changes what is computed changes it
        b.graph.nodes.push(GraphNode {
            id: "o".into(),
            x: 0.,
            y: 0.,
            kind: NodeKind::Op { enabled: true, op: lucem_operations::Op::GaussianBlur { sigma: 2.0 } },
        });
        assert_ne!(analysis_key(&a, "img1"), analysis_key(&b, "img1"));
    }
}
