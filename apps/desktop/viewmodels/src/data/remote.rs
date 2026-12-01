//! Images on the servers this computer is paired with (`lucem pair`), opened as
//! `lucem://<host:port>/<path>`: the connection is made the first time a server is used and kept
//! for the session; its images are listed when asked (Connect to a lucem server…) and offered in
//! the server menu. A served image is a pyramid like a file's, its tiles read over the connection.

//! In a browser page there is one server, the page's own (`lucem runtime --web`: kitchen's
//! runtime API), or the page's own engine worker (a page alone, on GitHub Pages): its connection
//! is set once the page signs in ([`set_page_link`]), and its images are `lucem://<its host>/…`.

/// This target's: `crate::platform::remote` (desktop or page).
pub use crate::platform::remote::*;

/// How a served image's name starts: `lucem://<host:port>/<path inside the served folder>` (in a
/// page, the host is the page's server).
pub const REMOTE_SCHEME: &str = "lucem://";

/// Whether a path names a served image.
pub fn is_remote(path: &std::path::Path) -> bool {
    path.to_string_lossy().starts_with(REMOTE_SCHEME)
}

/// Splits `lucem://<addr>/<path>` into the address and the path.
pub fn split_remote(name: &str) -> Option<(&str, &str)> {
    let rest = name.strip_prefix(REMOTE_SCHEME)?;
    let (addr, path) = rest.split_once('/')?;
    (!addr.is_empty() && !path.is_empty()).then_some((addr, path))
}

/// A served image's name.
pub fn remote_name(addr: &str, path: &str) -> String {
    format!("{REMOTE_SCHEME}{addr}/{path}")
}
