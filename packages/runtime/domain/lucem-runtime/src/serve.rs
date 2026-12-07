//! lucem's runtime served (M4): kitchen-server answers the runtime API for a folder with
//! WebTransport over HTTP/3, and with Connect, gRPC and gRPC-Web on TCP, the fallback for networks
//! that block UDP. Who may connect is the server's authority (its CA and the clients it let in, in
//! `<folder>/.lucem/authority/`):
//!
//! - a computer holds a client certificate the authority signed, presented in the handshake
//!   (mutual TLS): enrolled (`lucem clients enroll`, a file handed over), or paired with a one-time
//!   code on the runtime's own session (kitchen-server's `Remote::pair_certificate`), where the
//!   computer makes its own key and only the public half crosses the network;
//! - a page cannot hold a certificate: it pairs with a code too (kitchen-network's SPAKE2) and
//!   keeps the token it is given.
//!
//! Every client is listed, and revoked, by name (`lucem clients`); a revoked one is refused from
//! its next connection on.
//!
//! lucem-stream's WebSocket goes: a page reaches this server through kitchen-web (WebTransport,
//! Connect when it is blocked).

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kitchen_client::Runtime;
use kitchen_network::auth::Authority;
use kitchen_network::pair::Permission;
use kitchen_server::{Http, Server, ServerOptions};
use lucem_core::ComputeTarget;

/// How lucem's runtime is served.
#[derive(Debug, Clone)]
pub struct ServeOptions {
    /// The folder: its images, scripts (`.lucem/ops/`) and store (`.lucem/`).
    pub folder: PathBuf,
    /// The UDP address, and the TCP one of the fallback (port 0: any free port).
    pub bind: SocketAddr,
    /// The names it is reached by (put in its certificate).
    pub names: Vec<String>,
    /// Its name, told to callers.
    pub server_name: String,
    /// A folder of pages served on TCP (lucem's page and its WebAssembly).
    pub web_root: Option<PathBuf>,
    /// Compute threads.
    pub workers: usize,
}

impl ServeOptions {
    /// `folder` on this computer only, on any free port.
    pub fn loopback(folder: impl Into<PathBuf>) -> Self {
        Self {
            folder: folder.into(),
            bind: SocketAddr::from(([127, 0, 0, 1], 0)),
            names: Vec::new(),
            server_name: "lucem".into(),
            web_root: None,
            workers: 1,
        }
    }
}

/// The server's authority for `folder` (made on first use).
pub fn authority(folder: &Path) -> Result<Arc<Authority>, String> {
    crate::init();
    let dir = folder.join(".lucem").join("authority");
    Authority::open_or_create(&dir).map(Arc::new).map_err(|e| format!("{}: {e}", dir.display()))
}

/// lucem's runtime for `options.folder` on `target`, bound (call from within a Tokio runtime);
/// its authority, and what was left out of its catalog.
pub fn bind(options: &ServeOptions, target: ComputeTarget) -> Result<(Server, Arc<Authority>, Vec<String>), String> {
    crate::init();
    let (local, problems) = crate::local(&options.folder, target, options.workers).map_err(|e| e.to_string())?;
    let runtime: Arc<dyn Runtime> = Arc::new(local);
    let authority = authority(&options.folder)?;
    // Plain HTTP stays on this computer; on a network the fallback has the authority's TLS
    let http = if options.bind.ip().is_loopback() { Http::Plain } else { Http::Authority };
    let server_options = ServerOptions {
        bind: options.bind,
        names: options.names.clone(),
        server_name: options.server_name.clone(),
        http,
        web_root: options.web_root.clone(),
    };
    let server = Server::bind(server_options, authority.clone(), runtime).map_err(|e| e.to_string())?;
    Ok((server, authority, problems))
}

/// A one-time pairing code for a new client of `authority`, with `permission` (`Control`: it may
/// run, not only read). A secret: shown on a terminal or written to a private file, never logged.
pub fn pairing_code(authority: &Authority, permission: Permission) -> Result<String, String> {
    authority.new_pairing_code(permission).map(|c| c.display()).map_err(|e| e.to_string())
}

/// The folder a running runtime's [`Running`](kitchen_server::admin::Running) is kept in while it
/// runs (`<folder>/.lucem/serve.json`), for `lucem clients pair` to print a whole link.
pub fn state_dir(folder: &Path) -> PathBuf {
    folder.join(".lucem")
}
