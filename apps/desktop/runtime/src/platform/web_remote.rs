//! Served images in a browser page, through kitchen's runtime API (kitchen-web): the page's own
//! server (`lucem runtime --web`), or, for a page alone (GitHub Pages), its engine worker on the
//! files the user picked. Both answer the same calls: `sources`, `source.describe`,
//! `source.range` for tiles, `preview` for processed tiles (lucem's spec in its options), and
//! `app.call` for histology.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock};

use kitchen_client::{Answer, Caller, Request, Runtime as _, Source, Target};
use kitchen_network::pair::WebWelcome;
use lucem::io::{Pyramid, TileSource};

use crate::data::remote::{remote_name, split_remote};
use crate::platform::lock;

pub use kitchen_web::page::Transport;

static LINK: OnceLock<Arc<PageLink>> = OnceLock::new();
static LISTED: Mutex<Option<Result<Vec<String>, String>>> = Mutex::new(None);

/// The page's link to its runtime, with what lucem asks of it.
pub struct PageLink {
    inner: Arc<kitchen_web::page::PageLink>,
    /// The page's `host:port` (its server's), or `local` for the engine worker.
    host: String,
}

fn caller() -> Caller {
    Caller::new("page", "lucem page")
}

fn image_type() -> kitchen_contract::Type {
    kitchen_contract::Type::new("image")
}

impl PageLink {
    /// `inner`, the page's link, for images named `lucem://<host>/…`.
    pub fn new(inner: Arc<kitchen_web::page::PageLink>, host: impl Into<String>) -> Arc<Self> {
        Arc::new(Self { inner, host: host.into() })
    }

    /// kitchen-web's link (the runtime API).
    pub fn runtime(&self) -> &Arc<kitchen_web::page::PageLink> {
        &self.inner
    }

    pub fn welcome(&self) -> &WebWelcome {
        self.inner.welcome()
    }

    pub fn transport(&self) -> Transport {
        self.inner.transport()
    }

    pub fn host(&self) -> &str {
        &self.host
    }

    /// Hands the engine worker the files the user picked.
    pub fn set_files(&self, files: js_sys::Array) -> Result<(), String> {
        self.inner.set_files(files.into()).map_err(|e| e.to_string())
    }

    /// The images the runtime's folder holds (without waiting).
    pub async fn list(&self) -> Result<Vec<String>, String> {
        match self.inner.call_async(&caller(), Request::Sources).await.map_err(|e| e.to_string())? {
            Answer::Sources { sources } => Ok(sources.into_iter().map(|s| s.path).collect()),
            other => Err(format!("unexpected answer to sources: {other:?}")),
        }
    }

    /// One of the app's calls (`hist.apply`), without waiting.
    pub async fn plugin_call(
        &self,
        plugin: &str,
        method: &str,
        body: &serde_json::Value,
    ) -> Result<serde_json::Value, String> {
        let request = Request::AppCall { method: format!("{plugin}.{method}"), body: body.clone() };
        match self.inner.call_async(&caller(), request).await.map_err(|e| e.to_string())? {
            Answer::AppAnswer { body } => Ok(body),
            other => Err(format!("unexpected answer to {plugin}.{method}: {other:?}")),
        }
    }

    /// Opens the served image `path` as a pyramid (from a worker: it waits for the description),
    /// its tiles read over this link; `processing`: the pipeline (lucem's spec JSON) the runtime
    /// runs on every tile (`preview`).
    pub fn open(self: &Arc<Self>, path: &str, processing: Option<String>) -> Result<Pyramid, String> {
        let description = match self
            .inner
            .call(&caller(), Request::SourceDescribe { path: path.into() })
            .map_err(|e| e.to_string())?
        {
            Answer::Described { description } => description,
            other => return Err(format!("unexpected answer to source.describe: {other:?}")),
        };
        let info: lucem::io::description::ImageInfo =
            serde_json::from_value(description).map_err(|e| format!("{path}: {e}"))?;
        if info.levels.is_empty() {
            return Err(format!("{path}: no levels"));
        }
        let (levels, channels) = lucem::io::description::pyramid_parts(&info);
        let source = Arc::new(PageTiles { link: self.clone(), path: path.into(), processing, levels: levels.clone() });
        let ranges = lucem::io::description::ops_ranges(&info);
        let pyramid = Pyramid::from_source(
            info.name.clone(),
            Some(std::path::PathBuf::from(remote_name(&self.host, path))),
            levels,
            channels,
            info.pixel_size_um,
            info.z_spacing_um,
            info.dtype.clone(),
            source,
        )
        .map_err(|e| e.to_string())?;
        // The engine measured each channel's ops range: the page never reads a whole level for it
        // (its own thread may not wait)
        if let Some(r) = ranges {
            pyramid.set_ops_ranges(r);
        }
        Ok(pyramid)
    }
}

/// A served image's tiles, read through the runtime.
struct PageTiles {
    link: Arc<PageLink>,
    path: String,
    processing: Option<String>,
    levels: Vec<lucem::io::LevelInfo>,
}

fn f32s(data: &[u8]) -> Vec<f32> {
    data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

impl TileSource for PageTiles {
    fn tile(
        &self,
        level: usize,
        channel: usize,
        z: usize,
        tx: usize,
        ty: usize,
    ) -> Result<(usize, usize, Vec<f32>), String> {
        let l = self.levels.get(level).ok_or_else(|| format!("no level {level}"))?;
        let (x0, y0) = (tx * l.tile_w, ty * l.tile_h);
        if x0 >= l.width || y0 >= l.height {
            return Err(format!("tile {tx},{ty} is outside level {level}"));
        }
        let (w, h) = ((l.width - x0).min(l.tile_w), (l.height - y0).min(l.tile_h));
        let (start, size) = (vec![z as u64, y0 as u64, x0 as u64], vec![1, h as u64, w as u64]);
        let request = match &self.processing {
            None => Request::SourceRange {
                path: self.path.clone(),
                array: format!("{level}/{channel}"),
                start,
                size,
                compression: String::new(),
            },
            Some(spec) => {
                let format = kitchen_contract::Format::parse("ome-zarr").map_err(|e| e.to_string())?;
                let filling = BTreeMap::from([(
                    "image".to_string(),
                    Source::Path { path: self.path.clone().into(), ty: image_type(), format },
                )]);
                let options = BTreeMap::from([
                    ("level".to_string(), serde_json::json!(level)),
                    ("spec".to_string(), serde_json::json!(spec)),
                ]);
                Request::Preview {
                    target: Target::Pipeline { pipeline: kitchen_contract::Pipeline::new("lucem") },
                    filling,
                    start,
                    size,
                    options,
                }
            }
        };
        match self.link.inner.call(&caller(), request).map_err(|e| e.to_string())? {
            Answer::Region { data, .. } => Ok((w, h, f32s(&data))),
            Answer::Previewed { outputs } => {
                let o = outputs.into_iter().next().ok_or("the preview gave nothing")?;
                let (oh, ow) =
                    (o.shape.first().copied().unwrap_or(0) as usize, o.shape.get(1).copied().unwrap_or(0) as usize);
                Ok((ow, oh, f32s(&o.data)))
            }
            other => Err(format!("unexpected answer to a tile: {other:?}")),
        }
    }
}

/// The page's connection to its runtime, once it signed in.
pub fn set_page_link(link: Arc<PageLink>) {
    let _ = LINK.set(link);
}

/// The page's connection, if it signed in.
pub fn page_link() -> Option<Arc<PageLink>> {
    LINK.get().cloned()
}

/// Whether there is a runtime to ask (the page's server, once signed in, or its own engine).
pub fn has_servers() -> bool {
    LINK.get().is_some()
}

/// Whether the page runs alone (GitHub Pages): its images are the files the user picks.
pub fn runs_alone() -> bool {
    LINK.get().is_some_and(|l| l.transport() == Transport::Worker)
}

/// Asks the user for a project (`project`: its place, or an OME-Zarr, with the browser's folder
/// chooser, where it asks once to let the page read it) or a file (the file chooser, as for a
/// PDF: no question), and hands what was picked to the page's engine: kitchen-web's pickers
/// (`kitchenFiles.pickFolder` / `pickFiles`, from `files.js`) list names first and give lazy `File`s (nothing
/// is read until a tile needs it). The images among them, by their served names; none when the
/// dialog was closed.
/// kitchen-web's page files (`window.kitchenFiles`).
fn kitchen_files() -> Option<wasm_bindgen::JsValue> {
    let window = web_sys::window()?;
    js_sys::Reflect::get(&window, &"kitchenFiles".into()).ok().filter(|f| f.is_object())
}

pub async fn pick_files(project: bool) -> Result<Vec<String>, String> {
    let files = kitchen_files().ok_or("this page has no kitchenFiles (kitchen-web's files.js)")?;
    let name = if project { "pickFolder" } else { "pickFiles" };
    let pick: js_sys::Function = js_sys::Reflect::get(&files, &name.into())
        .ok()
        .and_then(|f| wasm_bindgen::JsCast::dyn_into(f).ok())
        .ok_or_else(|| format!("kitchenFiles has no {name}"))?;
    // Files: the image types lucem opens (a folder takes everything under it)
    let accept = wasm_bindgen::JsValue::from_str(".tif,.tiff,.png,.jpg,.jpeg,.bmp,.webp");
    let promise: js_sys::Promise =
        wasm_bindgen::JsCast::dyn_into(pick.call1(&files, &accept).map_err(|e| format!("{e:?}"))?)
            .map_err(|_| "the picker gave no promise".to_string())?;
    let picked = wasm_bindgen_futures::JsFuture::from(promise).await.map_err(|e| format!("{e:?}"))?;
    if picked.is_null() || picked.is_undefined() {
        return Ok(Vec::new());
    }
    take_files(js_sys::Array::from(&picked)).await
}

/// Hands `files` (`[{path, file}]`) to the page's engine; the images among them, by their served
/// names (`lucem://local/<path>`). None found is an error that says what was given.
pub async fn take_files(files: js_sys::Array) -> Result<Vec<String>, String> {
    let link = LINK.get().ok_or("the page has no engine")?.clone();
    let n = files.length();
    link.set_files(files)?;
    let images: Vec<String> = link
        .list()
        .await?
        .into_iter()
        .filter(|p| !p.starts_with("samples/"))
        .map(|p| remote_name(link.host(), &p))
        .collect();
    if images.is_empty() {
        return Err(format!(
            "No image among the {n} file(s): lucem reads OME-Zarr (.ome.zarr, .zarr), TIFF, PNG, JPEG, BMP and WebP"
        ));
    }
    Ok(images)
}

/// What is dropped on the page, as the loader hands it over (`[{path, file}]`): the loader's
/// drop handler (`window.lucemDrop`) is set by the first call.
pub fn drops() -> async_channel::Receiver<js_sys::Array> {
    let (tx, rx) = async_channel::unbounded();
    let handler = wasm_bindgen::closure::Closure::<dyn FnMut(wasm_bindgen::JsValue)>::new(
        move |entries: wasm_bindgen::JsValue| {
            let _ = tx.try_send(js_sys::Array::from(&entries));
        },
    );
    // kitchen-web's `files.js` calls `kitchenFiles.onDrop`
    if let Some(files) = kitchen_files() {
        let _ = js_sys::Reflect::set(&files, &"onDrop".into(), handler.as_ref());
    }
    // The page's for its whole life
    handler.forget();
    rx
}

/// Opens `lucem://<host>/<path>` through the page's runtime (from a worker: it waits).
pub fn open(name: &str) -> Result<Pyramid, String> {
    let (_, path) = split_remote(name).ok_or_else(|| format!("{name}: not a served image (lucem://host:port/path)"))?;
    let link = LINK.get().ok_or("the page is not connected to its server")?;
    link.open(path, None).map_err(|e| format!("{name}: {e}"))
}

/// Asks the page's runtime for its images (from a worker: it waits); what was found.
pub fn refresh() -> String {
    let Some(link) = LINK.get() else { return "The page is not connected to its server".into() };
    let found = match link.inner.call(&caller(), Request::Sources) {
        Ok(Answer::Sources { sources }) => Ok(sources.into_iter().map(|s| s.path).collect::<Vec<_>>()),
        Ok(_) => Err("unexpected answer to a listing".to_string()),
        Err(e) => Err(e.to_string()),
    };
    let said = match &found {
        Ok(images) => {
            format!("{} image(s) on {}: the server menu lists them", images.len(), link.welcome().server_name)
        }
        Err(e) => format!("The server did not list its images: {e}"),
    };
    *lock(&LISTED) = Some(found);
    said
}

/// What the page's server offered when last asked, by its address.
pub fn last_listed() -> BTreeMap<String, Result<Vec<String>, String>> {
    match (LINK.get(), lock(&LISTED).clone()) {
        (Some(link), Some(found)) => BTreeMap::from([(link.host().to_string(), found)]),
        _ => BTreeMap::new(),
    }
}
