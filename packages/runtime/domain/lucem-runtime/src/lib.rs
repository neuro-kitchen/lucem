//! lucem on kitchen's runtime (roadmap phase 6, M3): what runs, where it is kept, and the calls
//! a view-model, a test, an agent and a server make, the same for every app.
//!
//! - [`LucemRunner`]: kitchen-client's [`Runner`] for lucem: a pipeline (or one op) over an
//!   image's pyramid level, tile by tile, on the device ([`lucem_formats::Slide`]); its outputs
//!   written as OME-Zarr and CSV into the run's folder.
//! - [`scripts`]: the folder's script ops (`.lucem/ops/*.py`, `*.rs`), read and checked by
//!   kitchen-scripts, run out of process on the slide's tiles (`.npy` exchange).
//! - [`catalog`]: lucem's ops, the folder's scripts and its recipes ([`recipes`]: pipelines saved
//!   as ops), as the contract describes them.
//! - [`local`]: the in-process runtime of a folder: runs on compute workers, results kept by
//!   reference with a run record each in `.lucem/` (kitchen-store), identical runs reused.
//!
//! - [`serve`]: the same runtime served by kitchen-server (WebTransport; Connect, gRPC and
//!   gRPC-Web on TCP), clients paired with a short code.

/// lucem's names on the wire (kitchen-network uses them everywhere): the protocols, the pairing
/// identities, the WebTransport path (`/lucem`), `/lucem-serve.json`, the authority's name, the
/// page's token (`lucem-token`) and where paired servers are kept (`~/.config/lucem/servers/`).
pub const SERVICE: kitchen_network::Service = kitchen_network::Service {
    name: lucem_core::wire::NAME,
    alpn: lucem_core::wire::ALPN,
    pair_alpn: lucem_core::wire::PAIR_ALPN,
};

/// Puts lucem's names in place; every program calls it first (the server and pairing here too).
pub fn init() {
    let ours = kitchen_network::set_service(SERVICE);
    debug_assert!(ours, "another project's service was set before lucem's");
}

pub mod recipes;
pub mod serve;
pub mod server_api;
pub mod tiles;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use kitchen_client::{Cancel, Job, Local, Produced, Runner, RuntimeError, Target};
use kitchen_contract::{Catalog, Format, Type};
use kitchen_engine::{Endpoint, Engine, Graph, Node};
use kitchen_scripts::{Options, PythonWorker, RustBuild, Script, ScriptOp, Tools};
use lucem::io::Pyramid;
use lucem_core::ComputeTarget;
use lucem_core::compute::ComputeTask;
use lucem_core::cubecl::prelude::Client;
use lucem_data::{APP, PortType};
use lucem_formats::{DEFAULT_TILE, Slide, SlideOptions};
use lucem_operations::contract;

/// Where a folder's script ops are: `.lucem/ops/`.
pub const OPS_DIR: &str = "ops";

/// How kitchen-scripts reads lucem's scripts: `@lucem.op` (or `@kitchen.op`, `@lumen.op`), lucem's
/// four types, an array argument an image.
pub fn script_options() -> Options {
    let types: Vec<&str> = PortType::ALL.iter().map(|p| p.name()).collect();
    Options::new(APP, &types, PortType::Image.name()).alias("lumen")
}

/// The script ops of `folder` (`.lucem/ops/`, sorted by path), each read; one with problems says
/// them and is left out of the catalog.
pub fn scripts(folder: &Path) -> Vec<Script> {
    let dir = folder.join(format!(".{APP}")).join(OPS_DIR);
    let Ok(entries) = std::fs::read_dir(&dir) else { return Vec::new() };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| matches!(p.extension().and_then(|e| e.to_str()), Some("py" | "rs")))
        .collect();
    paths.sort();
    let opts = script_options();
    paths.iter().filter_map(|p| Script::read(p, &opts).ok()).collect()
}

/// lucem's ops and `scripts` (the usable ones), as one catalog; what was left out, and why.
pub fn catalog(scripts: &[Script]) -> (Catalog, Vec<String>) {
    let mut c = Catalog::new(PortType::ALL.iter().map(|p| p.contract()).collect::<Vec<Type>>());
    let mut problems = Vec::new();
    for s in contract::specs() {
        if let Err(e) = c.add(s) {
            problems.push(e);
        }
    }
    for s in scripts {
        match s.spec() {
            Some(spec) => {
                if let Err(e) = c.add(spec) {
                    problems.push(format!("{}: {e}", s.path.display()));
                }
            }
            None => problems.push(format!("{}: {}", s.path.display(), s.problems.join("; "))),
        }
    }
    (c, problems)
}

/// [`catalog`] with `recipes` too (described against the ops and scripts they use).
pub fn catalog_with_recipes(scripts: &[Script], recipes: &[recipes::Recipe]) -> (Catalog, Vec<String>) {
    let (mut c, mut problems) = catalog(scripts);
    for r in recipes {
        match r.spec(&c).and_then(|spec| c.add(spec)) {
            Ok(()) => {}
            Err(e) => problems.push(format!("{}: {e}", r.op_id())),
        }
    }
    (c, problems)
}

/// Runs a closure with a compute client.
struct OnDevice<F>(F);

impl<T, F: FnOnce(&Client) -> T> ComputeTask for OnDevice<F> {
    type Output = T;
    fn run(self, client: Client) -> T {
        (self.0)(&client)
    }
}

/// lucem's [`Runner`]: a pipeline or one op over one image, tile by tile.
///
/// Run options (`job.options`): `level` (the pyramid level, default 0), `tile` (its side in
/// pixels), `normalize` (each channel to 0–1 by its range, default on), `channels` (source name →
/// channel; by default the sources take the image's channels in order).
pub struct LucemRunner {
    /// The backend runs, previews and the histology service compute on; switched by a client
    /// (`app.call server.compute.set`) while serving.
    target: Mutex<ComputeTarget>,
    folder: PathBuf,
    /// Images kept open for viewers (`source.*`, `preview`), the most recent last.
    open: Mutex<Vec<(PathBuf, Arc<Pyramid>)>>,
    /// lucem's tuned previews, on the device (made on the first one, again after a switch).
    #[allow(clippy::type_complexity)]
    tiles: Mutex<Option<(ComputeTarget, Result<Arc<tiles::PipelineTiles>, String>)>>,
    /// The histology service (`app.call` `hist.*`).
    hist: lucem_histology::service::Service,
    scripts: Vec<Script>,
    python: Option<Arc<Mutex<PythonWorker>>>,
    rust: RustBuild,
}

impl LucemRunner {
    /// A runner on `target`'s device with `scripts` (a Python worker started when one is
    /// Python), its Python and rustc found for `folder`.
    pub fn new(target: ComputeTarget, folder: &Path, scripts: Vec<Script>) -> Self {
        let tools = Tools::for_project(folder);
        let python = scripts
            .iter()
            .any(|s| s.language == kitchen_engine::Language::Python)
            .then(|| Arc::new(Mutex::new(PythonWorker::new(&tools, &script_options()))));
        plugins_on(target);
        Self {
            target: Mutex::new(target),
            folder: folder.to_path_buf(),
            open: Mutex::new(Vec::new()),
            tiles: Mutex::new(None),
            hist: lucem_histology::service::Service::on(target),
            scripts,
            python,
            rust: RustBuild::new(&tools),
        }
    }

    /// The backend it computes on now.
    pub fn target(&self) -> ComputeTarget {
        *self.target.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Computes on `target` from the next run, preview or histology step on (one running keeps
    /// its device); model plugins follow at their next request. Refused when `target` is not
    /// compiled in or its driver is missing.
    pub fn set_target(&self, target: ComputeTarget) -> Result<(), String> {
        let target = target.checked().map_err(|e| e.to_string())?;
        let before = std::mem::replace(&mut *self.target.lock().unwrap_or_else(|e| e.into_inner()), target);
        if before != target {
            plugins_on(target);
            self.hist.set_target(target);
            // The old device's pooled memory goes back to the driver (its kernels stay compiled)
            lucem_core::compute::release_device_memory();
        }
        Ok(())
    }

    /// The backends of this build, which can run here, and the one in use, for a client's
    /// Settings → Compute (`app.call server.compute`).
    pub fn compute(&self) -> serde_json::Value {
        let current = self.target();
        let backends: Vec<serde_json::Value> = ComputeTarget::available()
            .into_iter()
            .map(|t| {
                serde_json::json!({
                    "name": t.name(),
                    "label": backend_label(t),
                    "usable": t.is_usable(),
                    "reason": t.unusable_reason(),
                })
            })
            .collect();
        serde_json::json!({ "current": current.name(), "label": backend_label(current), "backends": backends })
    }

    /// `engine` with the usable scripts added (a Rust script compiled once per version).
    fn add_scripts(&self, engine: &mut Engine<Slide>) -> Result<(), String> {
        for s in self.scripts.iter().filter(|s| s.problems.is_empty() && s.interface.is_some()) {
            let op = ScriptOp::new(s, self.python.clone(), Some(&self.rust))?;
            engine.add(op)?;
        }
        Ok(())
    }
}

/// Model plugins start on `target` (they have no ROCm build: their default then), never a second
/// GPU runtime beside the server's.
fn plugins_on(target: ComputeTarget) {
    lucem_ml::set_plugin_runtime((target != ComputeTarget::Hip).then(|| target.name()));
}

/// A backend in plain words: which processor, through what.
pub fn backend_label(target: ComputeTarget) -> &'static str {
    match target {
        ComputeTarget::Wgpu => "GPU · Vulkan / Metal",
        ComputeTarget::Cuda => "GPU · CUDA",
        ComputeTarget::Hip => "GPU · ROCm",
        ComputeTarget::Cpu => "CPU",
    }
}

/// Images kept open for viewers, at most.
const OPEN_IMAGES: usize = 64;
/// How deep `sources` looks under the folder.
const LIST_DEPTH: usize = 4;

/// Whether `path` names an image a viewer may open (OME-Zarr, TIFF).
fn is_image_name(path: &Path) -> bool {
    let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("").to_ascii_lowercase();
    name.ends_with(".zarr") || name.ends_with(".tif") || name.ends_with(".tiff")
}

/// The images under `dir` (relative to `root`): nothing hidden, no links, `LIST_DEPTH` deep.
fn walk(root: &Path, dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    let Ok(entries) = std::fs::read_dir(dir) else { return };
    for e in entries.flatten() {
        let path = e.path();
        if e.file_name().to_string_lossy().starts_with('.') || e.file_type().map_or(true, |t| t.is_symlink()) {
            continue;
        }
        if is_image_name(&path) {
            if let Ok(r) = path.strip_prefix(root) {
                out.push(r.to_path_buf());
            }
        } else if path.is_dir() && depth < LIST_DEPTH {
            walk(root, &path, depth + 1, out);
        }
    }
}

impl LucemRunner {
    /// The image at `path` (already inside the folder), kept open.
    fn image(&self, path: &Path) -> Result<Arc<Pyramid>, RuntimeError> {
        if !is_image_name(path) {
            return Err(RuntimeError::Invalid(format!("{} is not an image lucem reads", path.display())));
        }
        let mut open = self.open.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(i) = open.iter().position(|(p, _)| p == path) {
            let kept = open.remove(i);
            let p = kept.1.clone();
            open.push(kept);
            return Ok(p);
        }
        let p = Arc::new(Pyramid::open(path).map_err(|e| RuntimeError::NotFound(format!("{}: {e}", path.display())))?);
        open.push((path.to_path_buf(), p.clone()));
        if open.len() > OPEN_IMAGES {
            open.remove(0);
        }
        Ok(p)
    }

    fn tiles(&self) -> Result<Arc<tiles::PipelineTiles>, RuntimeError> {
        let target = self.target();
        let mut tiles = self.tiles.lock().unwrap_or_else(|e| e.into_inner());
        if tiles.as_ref().is_none_or(|(t, _)| *t != target) {
            *tiles = Some((target, tiles::PipelineTiles::open(target)));
        }
        tiles
            .as_ref()
            .map(|(_, r)| r.clone())
            .unwrap_or_else(|| Err("no tiles".into()))
            .map_err(RuntimeError::Unsupported)
    }
}

/// `array` as lucem names a source's arrays: `<level>/<channel>`.
fn level_channel(array: &str) -> Result<(usize, usize), RuntimeError> {
    let bad = || RuntimeError::Invalid(format!("array {array:?}: lucem's are <level>/<channel>"));
    let (l, c) = array.split_once('/').ok_or_else(bad)?;
    Ok((l.parse().map_err(|_| bad())?, c.parse().map_err(|_| bad())?))
}

/// `[z, y, x]` from a region's `[z, y, x]` values.
fn zyx(v: &[u64]) -> Result<[usize; 3], RuntimeError> {
    match v {
        [z, y, x] => Ok([*z as usize, *y as usize, *x as usize]),
        _ => Err(RuntimeError::Invalid(format!("a region of {} dimensions: lucem's are [z, y, x]", v.len()))),
    }
}

fn f32_bytes(v: &[f32]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

/// `op` with `params` as a pipeline of one node: its inputs the sources, its outputs the
/// pipeline's.
pub fn one_op(
    catalog: &Catalog,
    op: &str,
    params: &BTreeMap<String, kitchen_engine::ParamValue>,
) -> Result<Graph, String> {
    let spec = catalog.get(op).ok_or_else(|| format!("no op {op}"))?;
    let mut g = Graph::new(APP);
    let mut node = Node::new(op);
    for (k, v) in params {
        node = node.with(k.clone(), v.clone());
    }
    g.nodes.insert("op".into(), node);
    for p in &spec.inputs {
        g.sources.insert(p.name.clone(), p.ty.clone());
        g.connect(Endpoint::source(p.name.clone()), Endpoint::port("op", p.name.clone()));
    }
    for p in &spec.outputs {
        g.outputs.insert(p.name.clone(), Endpoint::port("op", p.name.clone()));
    }
    Ok(g)
}

/// The type of what `e` gives in `graph`.
fn type_at(catalog: &Catalog, graph: &Graph, e: &Endpoint) -> Type {
    match &e.port {
        None => graph.sources.get(&e.node).cloned().unwrap_or_else(|| PortType::Image.contract()),
        Some(p) => graph
            .nodes
            .get(&e.node)
            .and_then(|n| catalog.get(&n.op))
            .and_then(|s| s.output_port(p))
            .map(|p| p.ty.clone())
            .unwrap_or_else(|| PortType::Image.contract()),
    }
}

fn format(name: &str) -> Format {
    Format::parse(name).expect("a valid format name")
}

impl Runner for LucemRunner {
    fn sources(&self, folder: &Path) -> Result<Vec<kitchen_client::SourceEntry>, RuntimeError> {
        let mut found = Vec::new();
        walk(folder, folder, 0, &mut found);
        found.sort();
        Ok(found
            .into_iter()
            .map(|p| {
                let zarr = p.extension().is_some_and(|e| e.eq_ignore_ascii_case("zarr"));
                kitchen_client::SourceEntry {
                    path: p.to_string_lossy().into_owned(),
                    ty: PortType::Image.contract(),
                    format: format(if zarr { "ome-zarr" } else { "tiff" }),
                }
            })
            .collect())
    }

    fn describe(&self, path: &Path) -> Result<serde_json::Value, RuntimeError> {
        let p = self.image(path)?;
        serde_json::to_value(lucem::io::description::describe(&p)).map_err(|e| RuntimeError::Io(e.to_string()))
    }

    fn source_range(
        &self,
        path: &Path,
        array: &str,
        start: &[u64],
        size: &[u64],
    ) -> Result<(String, Vec<u8>), RuntimeError> {
        let (level, channel) = level_channel(array)?;
        let ([z0, y0, x0], [d, h, w]) = (zyx(start)?, zyx(size)?);
        let p = self.image(path)?;
        if channel >= p.channels.len() || level >= p.levels.len() {
            return Err(RuntimeError::NotFound(format!("no array {array} in {}", path.display())));
        }
        let mut data = Vec::with_capacity(d * h * w * 4);
        for z in z0..z0 + d.max(1) {
            let plane =
                p.read_region_at(level, channel, z, x0, y0, w, h).map_err(|e| RuntimeError::Invalid(e.to_string()))?;
            data.extend(f32_bytes(&plane));
        }
        Ok(("f32".into(), data))
    }

    fn preview(
        &self,
        target: &Target,
        inputs: &BTreeMap<String, PathBuf>,
        start: &[u64],
        size: &[u64],
        options: &BTreeMap<String, serde_json::Value>,
    ) -> Result<Vec<kitchen_client::PreviewOutput>, RuntimeError> {
        let path = inputs.values().next().ok_or_else(|| RuntimeError::Invalid("a preview reads an image".into()))?;
        let p = self.image(path)?;
        let level = options.get("level").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
        let l = p.levels.get(level).ok_or_else(|| RuntimeError::Invalid(format!("no level {level}")))?.clone();
        let ([z, y0, x0], [_, h, w]) = (zyx(start)?, zyx(size)?);
        // lucem's tuned path: the processing the viewer built (a pipeline spec or a script node),
        // tile by tile, its uploads and intermediate results kept on the device between calls
        if let Some(spec) = options.get("spec") {
            let spec = spec.as_str().map(str::to_string).unwrap_or_else(|| spec.to_string());
            if x0 % l.tile_w != 0 || y0 % l.tile_h != 0 {
                return Err(RuntimeError::Invalid(format!(
                    "a preview with a spec is a whole tile of {} × {}",
                    l.tile_w, l.tile_h
                )));
            }
            let (tw, th, values) =
                self.tiles()?.tile(&p, &spec, level, z, x0 / l.tile_w, y0 / l.tile_h).map_err(RuntimeError::Invalid)?;
            return Ok(vec![kitchen_client::PreviewOutput {
                name: "tile".into(),
                ty: PortType::Image.contract(),
                dtype: "f32".into(),
                shape: vec![th as u64, tw as u64],
                data: f32_bytes(&values),
            }]);
        }
        // Any client's: the engine on the piece (a pipeline, an op, a recipe)
        let (saved, _) = recipes::recipes(&self.folder);
        let (catalog, _) = catalog(&self.scripts);
        let graph = match target {
            Target::Pipeline { pipeline } => pipeline.clone(),
            Target::Op { op, params } if op.starts_with(&format!("{}:", recipes::NAMESPACE)) => saved
                .iter()
                .find(|r| &r.op_id() == op)
                .ok_or_else(|| RuntimeError::NotFound(format!("no recipe {op}")))?
                .pipeline_with(params)
                .map_err(RuntimeError::Invalid)?,
            Target::Op { op, params } => one_op(&catalog, op, params).map_err(RuntimeError::Invalid)?,
        };
        let sources: BTreeMap<String, usize> = graph
            .sources
            .keys()
            .enumerate()
            .map(|(i, s)| (s.clone(), i.min(p.channels.len().saturating_sub(1))))
            .collect();
        let slide_options =
            SlideOptions { level, sources, normalize: true, tile: DEFAULT_TILE, output: None, paths: BTreeMap::new() };
        let graph_ = graph.clone();
        let out = self
            .target()
            .run(OnDevice(move |client: &Client| -> Result<Vec<kitchen_client::PreviewOutput>, String> {
                let mut slide = Slide::new(client.clone(), p, slide_options).map_err(|e| e.to_string())?;
                let mut engine = contract::engine(&slide);
                self.add_scripts(&mut engine)?;
                let halo = contract::halo(&engine, &graph_, lucem_data::ImageDomain::downsample(&slide))
                    .map_err(|e| e.to_string())?;
                lucem_data::ImageDomain::set_halo(&mut slide, halo);
                let piece = slide.piece_for([z, y0, x0], [1, h, w], kitchen_engine::Context::NONE);
                let values = contract::preview(&engine, &graph_, &slide, &piece).map_err(|e| e.to_string())?;
                let mut out = Vec::new();
                for (name, v) in values {
                    let Some((vh, vw)) = v.dims() else { continue };
                    let host = v.to_host(client).unwrap_or_default();
                    out.push(kitchen_client::PreviewOutput {
                        name,
                        ty: v.port().contract(),
                        dtype: "f32".into(),
                        shape: vec![vh as u64, vw as u64],
                        data: f32_bytes(&host),
                    });
                }
                Ok(out)
            }))
            .map_err(|e| RuntimeError::Unsupported(e.to_string()))?
            .map_err(RuntimeError::Invalid)?;
        Ok(out)
    }

    fn app_call(
        &self,
        folder: &Path,
        method: &str,
        body: serde_json::Value,
    ) -> Result<serde_json::Value, RuntimeError> {
        match method {
            "server.compute" => return Ok(self.compute()),
            "server.compute.set" => {
                let name = body
                    .get("backend")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| RuntimeError::Invalid("server.compute.set: give the backend's name".into()))?;
                let target = ComputeTarget::parse(name).map_err(|e| RuntimeError::Invalid(e.to_string()))?;
                self.set_target(target).map_err(RuntimeError::Invalid)?;
                return Ok(self.compute());
            }
            _ => {}
        }
        if let Some(m) = method.strip_prefix("server.") {
            return server_api::call(folder, m, body).map_err(RuntimeError::Invalid);
        }
        let Some(hist) = method.strip_prefix("hist.") else {
            return Err(RuntimeError::Unsupported(format!("lucem has no call {method} (hist.*, server.*)")));
        };
        let resolve = |p: &str| -> Result<PathBuf, String> {
            let full = kitchen_client::inside(folder, Path::new(p)).map_err(|e| e.to_string())?;
            if full.exists() { Ok(full) } else { Err(format!("no {p}")) }
        };
        // The server let in only callers that may control (app.call)
        let caller = lucem_histology::service::Caller { name: "", may_write: true };
        self.hist.call(hist, body, &resolve, caller).map_err(RuntimeError::Invalid)
    }

    fn run(&self, job: &Job, cancel: &Cancel, progress: &mut dyn FnMut(usize, usize)) -> Result<Vec<Produced>, String> {
        // Recipes are read at each run: one saved a moment ago runs at once
        let (saved, _) = recipes::recipes(&self.folder);
        let mut recipe_channels = BTreeMap::new();
        let (catalog, _) = catalog(&self.scripts);
        let graph = match &job.target {
            Target::Pipeline { pipeline } => pipeline.clone(),
            Target::Op { op, params } if op.starts_with(&format!("{}:", recipes::NAMESPACE)) => {
                let r = saved
                    .iter()
                    .find(|r| &r.op_id() == op)
                    .ok_or_else(|| format!("no recipe {op} in {}", self.folder.display()))?;
                recipe_channels = r.channels.clone();
                r.pipeline_with(params)?
            }
            Target::Op { op, params } => one_op(&catalog, op, params)?,
        };
        // One image: the sources are its channels
        let mut images: Vec<&PathBuf> = job.inputs.values().collect();
        images.dedup();
        let image = match images.as_slice() {
            [] => return Err("a lucem run reads an image: give its path for the sources".into()),
            [one] => (*one).clone(),
            _ => return Err("a lucem run reads one image; its sources are that image's channels".into()),
        };
        let pyramid = Arc::new(Pyramid::open(&image).map_err(|e| e.to_string())?);
        let opt = |k: &str| job.options.get(k);
        let given: BTreeMap<String, usize> = opt("channels")
            .and_then(|v| v.as_object())
            .map(|m| m.iter().filter_map(|(k, v)| Some((k.clone(), v.as_u64()? as usize))).collect())
            .unwrap_or_default();
        let sources: BTreeMap<String, usize> = graph
            .sources
            .keys()
            .enumerate()
            .map(|(i, s)| {
                let c = given.get(s).or_else(|| recipe_channels.get(s)).copied();
                (s.clone(), c.unwrap_or(i).min(pyramid.channels.len().saturating_sub(1)))
            })
            .collect();
        let mut paths = BTreeMap::new();
        for (name, e) in &graph.outputs {
            let ext = if PortType::of_contract(&type_at(&catalog, &graph, e)) == Some(PortType::Table) {
                "csv"
            } else {
                "ome.zarr"
            };
            paths.insert(name.clone(), job.out_dir.join(format!("{name}.{ext}")));
        }
        let options = SlideOptions {
            level: opt("level").and_then(|v| v.as_u64()).unwrap_or(0) as usize,
            sources,
            normalize: opt("normalize").and_then(|v| v.as_bool()).unwrap_or(true),
            tile: opt("tile").and_then(|v| v.as_u64()).map_or(DEFAULT_TILE, |t| t as usize),
            output: Some(job.out_dir.clone()),
            paths,
        };
        let engine_cancel = kitchen_engine::Cancel::new();
        let out = self
            .target()
            .run(OnDevice(|client: &Client| -> Result<Vec<Produced>, String> {
                let mut slide = Slide::new(client.clone(), pyramid, options).map_err(|e| e.to_string())?;
                let mut engine = contract::engine(&slide);
                self.add_scripts(&mut engine)?;
                contract::run(&engine, &graph, &mut slide, &engine_cancel, &mut |p| {
                    progress(p.done, p.pieces);
                    if cancel.is_cancelled() {
                        engine_cancel.cancel();
                    }
                })
                .map_err(|e| e.to_string())?;
                let mut produced = Vec::new();
                for (name, path) in slide.written() {
                    let ty = graph
                        .outputs
                        .get(name)
                        .map_or_else(|| PortType::Table.contract(), |e| type_at(&catalog, &graph, e));
                    let fmt = if path.extension().is_some_and(|e| e == "csv") { "csv" } else { "ome-zarr" };
                    produced.push(Produced { name: name.clone(), path: path.clone(), ty, format: format(fmt) });
                }
                // A labels output's objects, one row each
                for (name, table) in slide.tables() {
                    if let Some(labels) = name.strip_suffix(".objects")
                        && slide.written().contains_key(labels)
                    {
                        let path = job.out_dir.join(format!("{name}.csv"));
                        table.write_csv(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                        produced.push(Produced {
                            name: name.clone(),
                            path,
                            ty: PortType::Table.contract(),
                            format: format("csv"),
                        });
                    }
                }
                Ok(produced)
            }))
            .map_err(|e| e.to_string())??;
        Ok(out)
    }
}

/// The in-process runtime of `folder`: lucem's ops and its scripts, runs on `workers` compute
/// threads on `target`'s device, the store in `<folder>/.lucem/`. Also what was left out of the
/// catalog, and why.
pub fn local(folder: &Path, target: ComputeTarget, workers: usize) -> Result<(Local, Vec<String>), RuntimeError> {
    let found = scripts(folder);
    let (saved, mut problems) = recipes::recipes(folder);
    let (catalog, more) = catalog_with_recipes(&found, &saved);
    problems.extend(more);
    let runner = Arc::new(LucemRunner::new(target, folder, found));
    Ok((Local::new(APP, catalog, folder, runner, workers)?, problems))
}

/// Saves `recipe` in `folder` and adds it to `runtime`'s catalog: from then on it is an op of the
/// folder's runtime (`recipe:<name>`). Its description, as added.
pub fn save_recipe(
    runtime: &Local,
    folder: &Path,
    recipe: &recipes::Recipe,
) -> Result<kitchen_contract::OpSpec, String> {
    let (catalog, _) = catalog(&scripts(folder));
    let spec = recipe.spec(&catalog)?;
    recipe.save(folder)?;
    runtime.add_op(spec.clone()).map_err(|e| e.to_string())?;
    Ok(spec)
}
