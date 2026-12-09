//! lucem's engine in a browser worker: what `lucem runtime` is to a page served by a server, this is
//! to a page that runs alone (GitHub Pages). It runs in a dedicated web worker as a module of its
//! own, one thread (CubeCL's wgpu backend does not build with atomics; its parallel work is the
//! GPU's): that thread holds the browser objects (the picked `File`s, the WebGPU device).
//!
//! - **Files.** The page hands over the `File`s the user picked, by their path inside the folder
//!   picked; nothing is read until asked: an OME-Zarr chunk is read when a tile needs it, with
//!   the worker's synchronous reader (`FileReaderSync`: workers only), through
//!   [`lucem::io::ZarrStore`]; a plain image (PNG, TIFF, JPEG) is read whole once.
//! - **Helpers** (kitchen-web's, as dsp-kitchen's overview helpers): workers on the device's
//!   other cores, each with `lucem-chunk-helper`, decode the chunks around what was just read
//!   ([`helpers`]); a read finds them decoded, or decodes a chunk itself.
//! - **Requests.** The page makes the same calls of kitchen's runtime API it makes a server
//!   (`sources`, `source.describe`, `source.range`, `preview`) and gets the same answers; the
//!   page's side is `kitchen_web::page::start_worker`, the worker script kitchen-web's
//!   `engine-worker.js`.
//! - **Processing:** a preview runs the pipeline's operators on WebGPU (read back
//!   asynchronously); histology, models and scripts need the desktop app or a server.
#![cfg(target_family = "wasm")]

mod helpers;

use std::cell::RefCell;
use std::collections::{BTreeMap, HashMap};
use std::rc::Rc;
use std::sync::Arc;

use kitchen_client::{Answer, PreviewOutput, Request, RuntimeError, Source, SourceEntry};
use lucem::io::{Pyramid, ZarrStore};
use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::DeviceArray;
use lucem_core::{ComputeTarget, Shape};
use lucem_operations::{
    EvalCache, PipelineSpec, Value, align_region, at_downsample, crop_and_download_async, evaluate_cached, halo,
};
use prost::Message as _;
use wasm_bindgen::prelude::*;

/// Why ML model plugins / server-only plugins do not run in the standalone browser worker.
const NO_PLUGINS: &str =
    "histology, ML model plugins and server scripts need the desktop app (`lucem app`) or `lucem runtime --web`";

/// A picked file, read whole with the worker's synchronous reader.
struct FileBytes(web_sys::File);

// SAFETY: only the engine's thread reads or drops it: the store holding it says it is
// `thread_bound`, so the pyramid fetches its chunks' bytes on the calling thread (the engine's) and
// hands only bytes to the pool; the opened images live in `Inner`, on the engine's thread.
unsafe impl Send for FileBytes {}
unsafe impl Sync for FileBytes {}

impl FileBytes {
    fn read(&self) -> std::io::Result<Vec<u8>> {
        let fail = |e: JsValue| std::io::Error::other(format!("{}: {e:?}", self.0.name()));
        let buffer = web_sys::FileReaderSync::new().map_err(fail)?.read_as_array_buffer(&self.0).map_err(fail)?;
        Ok(js_sys::Uint8Array::new(&buffer).to_vec())
    }
}

/// The picked files under one OME-Zarr folder, as a Zarr store (keys relative to it).
struct PickedStore(HashMap<String, FileBytes>);

impl ZarrStore for PickedStore {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        self.0.get(key).map(FileBytes::read).transpose()
    }

    /// The picked files are the engine thread's browser objects
    fn thread_bound(&self) -> bool {
        true
    }
}

/// The site's samples (`dist/samples/`, next to `engine/`), read a key at a time with a
/// synchronous request (a worker may make one): only the chunks a tile needs are fetched.
struct SiteStore(String);

impl ZarrStore for SiteStore {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        let fail = |e: JsValue| std::io::Error::other(format!("{}/{key}: {e:?}", self.0));
        let xhr = web_sys::XmlHttpRequest::new().map_err(fail)?;
        xhr.open_with_async("GET", &format!("{}/{key}", self.0), false).map_err(fail)?;
        xhr.set_response_type(web_sys::XmlHttpRequestResponseType::Arraybuffer);
        xhr.send().map_err(fail)?;
        match xhr.status().map_err(fail)? {
            200 => Ok(Some(js_sys::Uint8Array::new(&xhr.response().map_err(fail)?).to_vec())),
            404 => Ok(None),
            s => Err(std::io::Error::other(format!("{}/{key}: HTTP {s}", self.0))),
        }
    }
}

/// The site's samples (`samples/index.json`), read once.
fn site_samples() -> Vec<String> {
    SiteStore("../samples".into())
        .get("index.json")
        .ok()
        .flatten()
        .and_then(|b| serde_json::from_slice::<Vec<String>>(&b).ok())
        .unwrap_or_default()
}

/// Whether a picked path's first component names an image the engine opens: an OME-Zarr folder
/// (`.zarr`), or a plain image file.
fn image_kind(name: &str) -> Option<bool> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".zarr") {
        return Some(true);
    }
    [".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"].iter().any(|e| lower.ends_with(e)).then_some(false)
}

/// Runs the module's static constructors (CubeCL's IR registries, through pliron and inventory):
/// once, called by the worker right after loading. A module that exports `_initialize` is a
/// "reactor" to the linker; without it the linker wraps every export to run them again on each
/// call, which cost seconds per request (found in dsp-kitchen's engine, 29 s of 31 while opening a
/// 19,754-file recording, 2026-11-18; lucem's links the same CubeCL).
#[unsafe(no_mangle)]
pub extern "C" fn _initialize() {
    unsafe extern "C" {
        fn __wasm_call_ctors();
    }
    // SAFETY: called once, before anything else in the module runs
    unsafe { __wasm_call_ctors() }
}

/// The engine of one page: the files it was given, opened images, and the browser's WebGPU compute client.
struct Inner {
    /// The files picked, by their path ("<folder picked>/<path inside>", or a file's name): a map,
    /// so adding an OME-Zarr's thousands of chunk files is not quadratic, and a folder's files are
    /// one range of it.
    files: BTreeMap<String, web_sys::File>,
    /// Opened images, by path.
    open: HashMap<String, Arc<Pyramid>>,
    /// Browser WebGPU CubeCL client once opened by [`Engine::start`].
    client: Option<Client>,
    /// LRU cache of device-resident pipeline inputs and intermediates.
    cache: Arc<EvalCache>,
    /// Why GPU compute is unavailable, if WebGPU did not open.
    no_compute: Option<String>,
    /// Chunks near the view, for kitchen-web's helpers to decode.
    helpers: helpers::Helpers,
}

impl Default for Inner {
    fn default() -> Self {
        Self {
            files: BTreeMap::new(),
            open: HashMap::new(),
            client: None,
            cache: Arc::new(EvalCache::default()),
            no_compute: Some("WebGPU not opened yet".into()),
            helpers: Default::default(),
        }
    }
}

impl Inner {
    /// The images among the files picked: each OME-Zarr folder (at any depth, once) and each
    /// plain image file.
    fn list(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for path in self.files.keys() {
            let parts: Vec<&str> = path.split('/').collect();
            // The first component naming an image is the image
            for i in 0..parts.len() {
                match image_kind(parts[i]) {
                    Some(true) if i + 1 < parts.len() => {
                        let folder = parts[..=i].join("/");
                        if !out.contains(&folder) {
                            out.push(folder);
                        }
                        break;
                    }
                    Some(false) if i + 1 == parts.len() => {
                        out.push(path.clone());
                        break;
                    }
                    _ => {}
                }
            }
        }
        out.sort();
        out.extend(site_samples().into_iter().map(|s| format!("samples/{s}")));
        out
    }

    fn open(&mut self, path: &str) -> Result<Arc<Pyramid>, String> {
        if let Some(p) = self.open.get(path) {
            return Ok(p.clone());
        }
        // The site's samples: read from it, chunk by chunk
        if let Some(sample) = path.strip_prefix("samples/") {
            if sample.contains("..") || sample.starts_with('.') {
                return Err("that path is not allowed".into());
            }
            let name = sample.trim_end_matches(".ome.zarr").to_string();
            let p = Arc::new(
                Pyramid::open_store(&name, Arc::new(SiteStore(format!("../samples/{sample}"))))
                    .map_err(|e| format!("{path}: {e}"))?,
            );
            self.open.insert(path.to_string(), p.clone());
            return Ok(p);
        }
        let name = path.rsplit('/').next().unwrap_or(path).to_string();
        let pyramid = match image_kind(&name) {
            Some(true) => {
                let prefix = format!("{}/", path.trim_end_matches('/'));
                let files: HashMap<String, FileBytes> = self
                    .files
                    .range(prefix.clone()..)
                    .map_while(|(p, f)| p.strip_prefix(&prefix).map(|key| (key.to_string(), FileBytes(f.clone()))))
                    .collect();
                if files.is_empty() {
                    return Err(format!("{path} was not among the folders picked"));
                }
                Pyramid::open_store(&name, Arc::new(PickedStore(files))).map_err(|e| format!("{path}: {e}"))?
            }
            Some(false) => {
                let file = self
                    .files
                    .get(path)
                    .map(|f| FileBytes(f.clone()))
                    .ok_or_else(|| format!("{path} was not among the files picked"))?;
                let bytes = file.read().map_err(|e| e.to_string())?;
                Pyramid::from_image_bytes(&name, &bytes).map_err(|e| format!("{path}: {e}"))?
            }
            None => {
                return Err(format!("{path} is not an image lucem opens here (an OME-Zarr folder, PNG, TIFF, JPEG)"));
            }
        };
        let pyramid = Arc::new(pyramid);
        self.open.insert(path.to_string(), pyramid.clone());
        Ok(pyramid)
    }

    /// Answers one call of kitchen's runtime API on the files picked: `sources`, a source's
    /// description and regions, and lucem's previews (its spec in the options, on WebGPU).
    async fn answer_call(inner: &RefCell<Inner>, request: Request) -> Result<Answer, RuntimeError> {
        let bad = RuntimeError::Invalid;
        Ok(match request {
            Request::Hello { .. } => Answer::Welcome {
                contract: kitchen_contract::CONTRACT_VERSION.into(),
                capabilities: vec!["preview".into()],
                apps: vec!["lucem".into()],
            },
            Request::Types => Answer::Types { types: kitchen_contract::types::shared() },
            Request::Ops { .. } => Answer::Ops { ops: Vec::new() },
            Request::Sources => Answer::Sources {
                sources: inner
                    .borrow()
                    .list()
                    .into_iter()
                    .map(|path| {
                        let zarr = image_kind(path.rsplit('/').next().unwrap_or(&path)) == Some(true);
                        SourceEntry {
                            path,
                            ty: kitchen_contract::Type::new("image"),
                            format: kitchen_contract::Format::parse(if zarr { "ome-zarr" } else { "image" })
                                .expect("a format"),
                        }
                    })
                    .collect(),
            },
            Request::SourceDescribe { path } => {
                let p = inner.borrow_mut().open(&path).map_err(RuntimeError::NotFound)?;
                Answer::Described {
                    description: serde_json::to_value(lucem::io::description::describe(&p))
                        .map_err(|e| RuntimeError::Io(e.to_string()))?,
                }
            }
            Request::SourceRange { path, array, start, size, compression } => {
                let (level, channel) = array
                    .split_once('/')
                    .and_then(|(l, c)| Some((l.parse::<usize>().ok()?, c.parse::<usize>().ok()?)))
                    .ok_or_else(|| bad(format!("array {array:?}: <level>/<channel>")))?;
                let ([z0, y0, x0], [d, h, w]) = (zyx(&start)?, zyx(&size)?);
                let p = inner.borrow_mut().open(&path).map_err(RuntimeError::NotFound)?;
                let mut data = Vec::with_capacity(d * h * w * 4);
                for z in z0..z0 + d.max(1) {
                    let plane = p.read_region_at(level, channel, z, x0, y0, w, h).map_err(|e| bad(e.to_string()))?;
                    data.extend(plane.iter().flat_map(|v| v.to_le_bytes()));
                    inner.borrow_mut().helpers.near(&path, p.chunk_jobs_near(level, channel, z, x0, y0, w, h));
                }
                Answer::Region { dtype: "f32".into(), start, size, data, compression }
            }
            Request::Preview { filling, start, options, .. } => {
                let path = match filling.into_values().next() {
                    Some(Source::Path { path, .. }) => path.to_string_lossy().into_owned(),
                    _ => return Err(bad("a preview here reads a picked image".into())),
                };
                let spec = options
                    .get("spec")
                    .map(|v| v.as_str().map(str::to_string).unwrap_or_else(|| v.to_string()))
                    .ok_or_else(|| {
                        RuntimeError::Unsupported("a page alone previews lucem's processing specs only".into())
                    })?;
                let level = options.get("level").and_then(|v| v.as_u64()).unwrap_or(0) as usize;
                let [z, y0, x0] = zyx(&start)?;
                let (p, client, cache, no_compute) = {
                    let mut me = inner.borrow_mut();
                    let p = me.open(&path).map_err(RuntimeError::NotFound)?;
                    (p, me.client.clone(), me.cache.clone(), me.no_compute.clone())
                };
                if let Some(why) = lucem_core::compute::browser_gpu_lost() {
                    return Err(RuntimeError::Unsupported(format!(
                        "the browser took its GPU back ({why}): reload the page to process again"
                    )));
                }
                let Some(client) = client else {
                    return Err(RuntimeError::Unsupported(format!(
                        "processing needs WebGPU: {}",
                        no_compute.unwrap_or_else(|| "no WebGPU adapter".into())
                    )));
                };
                let l = p.levels.get(level).ok_or_else(|| bad(format!("no level {level}")))?.clone();
                let (w, h, data, channels) =
                    run_pipeline_tile_async(&client, &cache, &p, &spec, level, z, x0 / l.tile_w, y0 / l.tile_h)
                        .await
                        .map_err(bad)?;
                {
                    let mut me = inner.borrow_mut();
                    for c in channels {
                        me.helpers.near(&path, p.chunk_jobs_near(level, c, z, x0, y0, w, h));
                    }
                }
                Answer::Previewed {
                    outputs: vec![PreviewOutput {
                        name: "tile".into(),
                        ty: kitchen_contract::Type::new("image"),
                        dtype: "f32".into(),
                        shape: vec![h as u64, w as u64],
                        data: data.iter().flat_map(|v| v.to_le_bytes()).collect(),
                    }],
                }
            }
            Request::AppCall { .. } => return Err(RuntimeError::Unsupported(NO_PLUGINS.into())),
            other => {
                return Err(RuntimeError::Unsupported(format!(
                    "a page alone does not answer {other:?}: it keeps no results"
                )));
            }
        })
    }
}

/// `[z, y, x]` from a region's values.
fn zyx(v: &[u64]) -> Result<[usize; 3], RuntimeError> {
    match v {
        [z, y, x] => Ok([*z as usize, *y as usize, *x as usize]),
        _ => Err(RuntimeError::Invalid(format!("a region of {} dimensions: lucem's are [z, y, x]", v.len()))),
    }
}

#[allow(clippy::too_many_arguments)]
async fn run_pipeline_tile_async(
    client: &Client,
    cache: &EvalCache,
    image: &Pyramid,
    spec_json: &str,
    level: usize,
    z: usize,
    tx: usize,
    ty: usize,
) -> Result<(usize, usize, Vec<f32>, Vec<usize>), String> {
    if spec_json.contains("\"script_node\"") {
        return Err("Python/Rust script nodes need the desktop app (`lucem app`) or `lucem runtime --web`".into());
    }
    let spec: PipelineSpec = serde_json::from_str(spec_json).map_err(|e| format!("the pipeline: {e}"))?;
    spec.validate()?;
    let l = image.levels.get(level).ok_or_else(|| format!("no level {level}"))?.clone();
    let (x0, y0) = (tx * l.tile_w, ty * l.tile_h);
    if x0 >= l.width || y0 >= l.height || z >= l.depth {
        return Err(format!("tile {tx},{ty} (plane {z}) is outside level {level}"));
    }
    let (w, h) = ((l.width - x0).min(l.tile_w), (l.height - y0).min(l.tile_h));
    let plan = at_downsample(&spec.plan(), l.downsample);
    let reach = halo(&plan, &spec.target);
    let (rx0, ry0, rw, rh) = align_region(
        x0.saturating_sub(reach),
        y0.saturating_sub(reach),
        (x0 + w + reach).min(l.width),
        (y0 + h + reach).min(l.height),
        l.width,
        l.height,
    );
    let image_id = image
        .path
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| format!("{:p}", image as *const Pyramid));
    let region_tag = format!("{image_id}|L{level}|Z{z}|{rx0},{ry0},{rw},{rh}|norm:{}", spec.normalize);
    let (value, _) = evaluate_cached(client, &plan, &spec.target, &region_tag, cache, &mut |id: &str| {
        let channel = *spec.sources.get(id).ok_or_else(|| format!("{id} is neither a source nor a node"))?;
        let mut values = image.read_region_at(level, channel, z, rx0, ry0, rw, rh).map_err(|e| e.to_string())?;
        // The channel's own range, as the desktop and the server (Pyramid::ops_range)
        if spec.normalize {
            let (lo, hi) = image.ops_range(channel);
            let k = 1.0 / (hi - lo).abs().max(1e-12);
            values.iter_mut().for_each(|v| *v = (*v - lo) * k);
        }
        DeviceArray::from_host(client, Shape::new([rh, rw]), values).map(Value::Image).map_err(|e| e.to_string())
    })?;
    let (out, _) = crop_and_download_async(client, &value, rx0, ry0, rw, rh, x0, y0, w, h).await?;
    // The channels it read: the chunks around them are the helpers' next work
    let mut channels: Vec<usize> = spec.sources.values().copied().collect();
    channels.sort_unstable();
    channels.dedup();
    Ok((w, h, out, channels))
}

/// The engine, as the worker script holds it (`engine-worker.js`); it answers one request at a
/// time (the script queues them).
#[wasm_bindgen]
pub struct Engine {
    inner: Rc<RefCell<Inner>>,
}

impl Default for Engine {
    fn default() -> Self {
        Self::new()
    }
}

#[wasm_bindgen]
impl Engine {
    #[wasm_bindgen(constructor)]
    pub fn new() -> Engine {
        lucem_core::init();
        std::panic::set_hook(Box::new(|info| console_error(&info.to_string())));
        // The pool host work is split over: started once, used once its workers run
        kitchen_threads::start_browser_pool();
        Engine { inner: Rc::new(RefCell::new(Inner::default())) }
    }

    /// Opens the browser's WebGPU device for computing (kitchen-web's worker asks it once, at
    /// start). Resolves to `""` when ops can run, else why not.
    pub fn ready(&self) -> js_sys::Promise {
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let why = match lucem_core::compute::open_browser_gpu().await {
                Ok(()) => match ComputeTarget::Wgpu.client() {
                    Ok(client) => {
                        let mut me = inner.borrow_mut();
                        me.client = Some(client);
                        me.no_compute = None;
                        String::new()
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        inner.borrow_mut().no_compute = Some(msg.clone());
                        msg
                    }
                },
                Err(e) => {
                    inner.borrow_mut().no_compute = Some(e.clone());
                    e
                }
            };
            Ok(JsValue::from_str(&why))
        })
    }

    /// Files the user picked, as `{path, file}`, added to earlier ones (a file of the same path
    /// replaces the earlier one; images opened before are read again from the new files).
    pub fn set_files(&self, files: js_sys::Array) {
        let mut inner = self.inner.borrow_mut();
        for entry in files.iter() {
            let path = js_sys::Reflect::get(&entry, &"path".into()).ok().and_then(|p| p.as_string());
            let file =
                js_sys::Reflect::get(&entry, &"file".into()).ok().and_then(|f| f.dyn_into::<web_sys::File>().ok());
            if let (Some(path), Some(file)) = (path, file) {
                inner.files.insert(path, file);
            }
        }
        inner.open.clear();
        inner.cache.clear();
        inner.helpers.clear();
    }

    /// The helper module kitchen-web's helpers load (relative to `helper-worker.js`, next to this
    /// engine): `lucem-chunk-helper`, which decodes chunks.
    pub fn helper_module(&self) -> String {
        "../helper/lucem_chunk_helper.js".into()
    }

    /// The next chunk near the view for a helper: `{id, file | url, compressor, dtype, bytes}`,
    /// or `undefined` when none waits.
    pub fn helper_next(&self) -> JsValue {
        let mut me = self.inner.borrow_mut();
        let me = &mut *me;
        while let Some((id, path, job)) = me.helpers.next(&me.open) {
            let unit = js_sys::Object::new();
            let set = |k: &str, v: JsValue| {
                let _ = js_sys::Reflect::set(&unit, &k.into(), &v);
            };
            // The site's samples by address (relative to the helper's script, as to this one);
            // a picked folder's chunk by its file
            if let Some(sample) = path.strip_prefix("samples/") {
                set("url", format!("../samples/{sample}/{}", job.key).into());
            } else if let Some(file) = me.files.get(&format!("{}/{}", path.trim_end_matches('/'), job.key)) {
                set("file", file.clone().into());
            } else {
                // Not a picked file (a missing chunk): the read gives its fill value
                me.helpers.take(id);
                continue;
            }
            set("id", id.into());
            set("compressor", job.codec.compressor.into());
            set("dtype", job.codec.dtype.into());
            set("bytes", (job.codec.bytes as f64).into());
            return unit.into();
        }
        JsValue::UNDEFINED
    }

    /// A helper's values for chunk `id` (empty: no such chunk).
    pub fn helper_put(&self, id: u32, values: js_sys::Float32Array) {
        let mut me = self.inner.borrow_mut();
        let Some((path, slot)) = me.helpers.take(id) else { return };
        if values.length() == 0 {
            return;
        }
        if let Some(p) = me.open.get(&path) {
            p.put_chunk(&slot, values.to_vec());
        }
    }

    /// A helper could not decode chunk `id`: a read decodes it when asked.
    pub fn helper_failed(&self, id: u32) {
        self.inner.borrow_mut().helpers.take(id);
    }

    /// Answers a `kitchen.runtime.v1.Request` with an `Answer` (an error is an `Answer` too).
    pub fn answer(&self, request: Vec<u8>) -> js_sys::Promise {
        let inner = self.inner.clone();
        wasm_bindgen_futures::future_to_promise(async move {
            let answer = match kitchen_wire::parse_request(&request) {
                Ok((_, request)) => Inner::answer_call(&inner, request).await,
                Err(e) => Err(RuntimeError::Invalid(format!("a request that could not be read: {e}"))),
            };
            let bytes: JsValue =
                js_sys::Uint8Array::from(kitchen_wire::encode_answer(&answer).encode_to_vec().as_slice()).into();
            Ok(bytes)
        })
    }
}

#[wasm_bindgen]
extern "C" {
    #[wasm_bindgen(js_namespace = console, js_name = error)]
    fn console_error(s: &str);
}
