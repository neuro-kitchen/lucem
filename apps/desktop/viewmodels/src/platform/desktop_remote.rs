//! Served images on the desktop: the runtimes this computer is paired with (`lucem runtime` on
//! another computer), through kitchen's runtime API over WebTransport (kitchen-server's
//! [`Remote`]). `lucem pair <url> <code> --certificate HEX` pairs once; the token it gets is kept
//! in `~/.config/lucem/servers/` (readable by this user only) and the app connects with it.
//! Tiles are `source.range` calls, as in the page.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};

use kitchen_client::{Answer, Caller, Request, Runtime as _};
use kitchen_server::Remote;
use lucem::io::{Pyramid, TileSource};

use crate::data::remote::{remote_name, split_remote};
use crate::platform::lock;

pub use lucem_runtime::paired::{PairedServer, servers_dir};

/// Pairs this computer as `name` with the runtime at `url` (its certificate's SHA-256 in hex)
/// using the code it showed; kept for the app, and its connection with it (blocking).
pub fn pair(url: &str, certificate: &str, code: &str, name: &str) -> Result<PairedServer, String> {
    let (server, remote) = lucem_runtime::paired::pair(url, certificate, code, name)?;
    lock(connections()).insert(server.addr.clone(), Arc::new(remote));
    Ok(server)
}

fn caller() -> Caller {
    Caller::new("desktop", "lucem")
}

/// The connections made, by address.
fn connections() -> &'static Mutex<BTreeMap<String, Arc<Remote>>> {
    static C: OnceLock<Mutex<BTreeMap<String, Arc<Remote>>>> = OnceLock::new();
    C.get_or_init(Default::default)
}

/// What each paired runtime offered when last asked: its images, or why it could not be reached.
fn listed() -> &'static Mutex<BTreeMap<String, Result<Vec<String>, String>>> {
    static L: OnceLock<Mutex<BTreeMap<String, Result<Vec<String>, String>>>> = OnceLock::new();
    L.get_or_init(Default::default)
}

/// The paired runtimes.
pub fn paired() -> Vec<PairedServer> {
    PairedServer::all()
}

/// Whether there is a runtime to ask (a paired one).
pub fn has_servers() -> bool {
    !paired().is_empty()
}

/// The connection to the paired runtime at `addr`, made if needed (blocking: call it off the UI
/// thread).
pub fn connection(addr: &str) -> Result<Arc<Remote>, String> {
    if let Some(r) = lock(connections()).get(addr) {
        return Ok(r.clone());
    }
    let server = paired().into_iter().find(|s| s.addr == addr).ok_or_else(|| {
        format!("this computer is not paired with {addr}: `lucem pair <url> <code> --certificate HEX` pairs it")
    })?;
    let remote = Arc::new(server.connect()?);
    lock(connections()).insert(addr.to_string(), remote.clone());
    Ok(remote)
}

/// The images a runtime's folder holds (blocking).
fn list(remote: &Remote) -> Result<Vec<String>, String> {
    match remote.call(&caller(), Request::Sources).map_err(|e| e.to_string())? {
        Answer::Sources { sources } => Ok(sources.into_iter().map(|s| s.path).collect()),
        other => Err(format!("unexpected answer to sources: {other:?}")),
    }
}

/// A served image's tiles, read through the runtime.
struct RemoteTiles {
    remote: Arc<Remote>,
    path: String,
    levels: Vec<lucem::io::LevelInfo>,
}

impl TileSource for RemoteTiles {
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
        let request = Request::SourceRange {
            path: self.path.clone(),
            array: format!("{level}/{channel}"),
            start: vec![z as u64, y0 as u64, x0 as u64],
            size: vec![1, h as u64, w as u64],
            compression: String::new(),
        };
        match self.remote.call(&caller(), request).map_err(|e| e.to_string())? {
            Answer::Region { data, .. } => {
                Ok((w, h, data.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()))
            }
            other => Err(format!("unexpected answer to a tile: {other:?}")),
        }
    }
}

/// Opens `lucem://<addr>/<path>` (blocking).
pub fn open(name: &str) -> Result<Pyramid, String> {
    let (addr, path) =
        split_remote(name).ok_or_else(|| format!("{name}: not a served image (lucem://host:port/path)"))?;
    let remote = connection(addr)?;
    let described = remote.call(&caller(), Request::SourceDescribe { path: path.into() }).map_err(|e| {
        // A dropped connection is made again next time
        lock(connections()).remove(addr);
        format!("{name}: {e}")
    })?;
    let description = match described {
        Answer::Described { description } => description,
        other => return Err(format!("{name}: unexpected answer to source.describe: {other:?}")),
    };
    let info: lucem::io::description::ImageInfo =
        serde_json::from_value(description).map_err(|e| format!("{name}: {e}"))?;
    if info.levels.is_empty() {
        return Err(format!("{name}: no levels"));
    }
    let (levels, channels) = lucem::io::description::pyramid_parts(&info);
    let source = Arc::new(RemoteTiles { remote, path: path.into(), levels: levels.clone() });
    Pyramid::from_source(
        info.name.clone(),
        Some(PathBuf::from(remote_name(addr, path))),
        levels,
        channels,
        info.pixel_size_um,
        info.z_spacing_um,
        info.dtype.clone(),
        source,
    )
    .map_err(|e| e.to_string())
}

/// Asks every paired runtime for its images (blocking); a summary of what was found.
pub fn refresh() -> String {
    let servers = paired();
    if servers.is_empty() {
        return "No paired servers: `lucem pair <url> <code> --certificate HEX` pairs this computer with a `lucem runtime`".into();
    }
    let mut images = 0;
    let mut reached = 0;
    for s in &servers {
        let found = connection(&s.addr).and_then(|r| {
            list(&r).map_err(|e| {
                lock(connections()).remove(&s.addr);
                format!("{}: {e}", s.addr)
            })
        });
        if let Ok(list) = &found {
            images += list.len();
            reached += 1;
        }
        lock(listed()).insert(s.addr.clone(), found);
    }
    format!("{images} image(s) on {reached} of {} paired server(s): the server menu lists them", servers.len())
}

/// What the runtimes offered when last asked, by address.
pub fn last_listed() -> BTreeMap<String, Result<Vec<String>, String>> {
    lock(listed()).clone()
}
