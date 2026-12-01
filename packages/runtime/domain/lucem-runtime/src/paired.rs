//! The runtimes this computer is paired with (`lucem runtime` on another computer): where each
//! is, its certificate's hash, and the token it gave when it paired, kept in
//! `~/.config/lucem/servers/` (readable by this user only). `lucem pair` and the desktop app share
//! them.

use std::path::PathBuf;

use kitchen_server::{Remote, RemoteOptions};
use serde::{Deserialize, Serialize};

/// Where paired runtimes are kept: `~/.config/lucem/servers`.
pub fn servers_dir() -> PathBuf {
    std::env::var_os("XDG_CONFIG_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config")))
        .or_else(|| std::env::var_os("APPDATA").map(PathBuf::from))
        .unwrap_or_else(std::env::temp_dir)
        .join("lucem")
        .join("servers")
}

/// A runtime this computer is paired with.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedServer {
    /// `host:port` (the name in `lucem://host:port/path`).
    pub addr: String,
    /// Its WebTransport session (`https://host:port/kitchen`).
    pub url: String,
    /// The SHA-256 of its certificate, in hex (`lucem runtime` prints it).
    pub certificate: String,
    /// The token it gave this computer when it paired.
    pub token: String,
    /// Its name, as it told it.
    #[serde(default)]
    pub name: String,
}

impl PairedServer {
    /// Every paired runtime.
    pub fn all() -> Vec<Self> {
        let Ok(dir) = std::fs::read_dir(servers_dir()) else { return Vec::new() };
        let mut out: Vec<Self> = dir
            .flatten()
            .filter(|e| e.path().extension().is_some_and(|x| x == "json"))
            .filter_map(|e| std::fs::read(e.path()).ok())
            .filter_map(|b| serde_json::from_slice(&b).ok())
            .collect();
        out.sort_by(|a, b| a.addr.cmp(&b.addr));
        out
    }

    fn options(&self) -> Result<RemoteOptions, String> {
        Ok(RemoteOptions { url: self.url.clone(), certificate_sha256: hex(&self.certificate)? })
    }

    /// A session with it, with its token (blocking).
    pub fn connect(&self) -> Result<Remote, String> {
        Remote::connect(&self.options()?, &self.token).map_err(|e| format!("{}: {e}", self.addr))
    }

    /// Kept, readable by this user only.
    pub fn save(&self) -> Result<PathBuf, String> {
        let dir = servers_dir();
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(format!("{}.json", self.addr.replace([':', '[', ']', '/'], "_")));
        let body = serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?;
        write_private(&path, &body).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(path)
    }
}

#[cfg(unix)]
fn write_private(path: &std::path::Path, body: &[u8]) -> std::io::Result<()> {
    use std::io::Write as _;
    use std::os::unix::fs::OpenOptionsExt as _;
    std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(path)?.write_all(body)
}

#[cfg(not(unix))]
fn write_private(path: &std::path::Path, body: &[u8]) -> std::io::Result<()> {
    std::fs::write(path, body)
}

fn hex(s: &str) -> Result<Vec<u8>, String> {
    let s: String = s.chars().filter(|c| c.is_ascii_hexdigit()).collect();
    if s.len() != 64 {
        return Err(format!("a certificate's SHA-256 is 64 hex digits (got {})", s.len()));
    }
    (0..32).map(|i| u8::from_str_radix(&s[i * 2..i * 2 + 2], 16).map_err(|e| e.to_string())).collect()
}

/// `host:port` of a session URL (`https://host:port/kitchen`).
pub fn addr_of(url: &str) -> Result<String, String> {
    let rest = url.split_once("://").map_or(url, |(_, r)| r);
    let addr = rest.split('/').next().unwrap_or_default();
    if addr.is_empty() || !addr.contains(':') {
        return Err(format!(
            "{url}: not a runtime's address (https://host:port/kitchen, as `lucem runtime` prints it)"
        ));
    }
    Ok(addr.to_string())
}

/// Pairs this computer as `name` with the runtime at `url` (its certificate's SHA-256 in hex)
/// using the code it showed, and keeps it: the record, and the session it opened (blocking).
pub fn pair(url: &str, certificate: &str, code: &str, name: &str) -> Result<(PairedServer, Remote), String> {
    let mut server = PairedServer {
        addr: addr_of(url)?,
        url: url.to_string(),
        certificate: certificate.to_string(),
        token: String::new(),
        name: String::new(),
    };
    let (remote, paired) = Remote::pair(&server.options()?, code, name).map_err(|e| format!("{url}: {e}"))?;
    server.token = paired.token;
    server.name = remote.welcome().server_name.clone();
    server.save()?;
    Ok((server, remote))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_session_url_names_its_address_and_a_hash_reads_back() {
        assert_eq!(addr_of("https://10.0.0.5:4443/kitchen").unwrap(), "10.0.0.5:4443");
        assert!(addr_of("https://nowhere/kitchen").is_err());
        assert_eq!(hex(&"ab".repeat(32)).unwrap(), vec![0xab; 32]);
        assert!(hex("abcd").is_err());
    }
}
