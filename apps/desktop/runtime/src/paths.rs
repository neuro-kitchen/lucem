//! Where lucem keeps what it remembers on this computer.

use std::path::{Path, PathBuf};

/// lucem's config folder: `$XDG_CONFIG_HOME/lucem`, `%APPDATA%\lucem`, else `~/.config/lucem`.
pub fn config_dir() -> Option<PathBuf> {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(x).join("lucem"));
    }
    if let Some(a) = std::env::var_os("APPDATA").filter(|v| !v.is_empty()) {
        return Some(PathBuf::from(a).join("lucem"));
    }
    std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config").join("lucem"))
}

/// The scripts folder: the project's `scripts/`, else the config folder's.
pub fn scripts_dir(project: Option<&Path>) -> PathBuf {
    match project {
        Some(p) => p.join("scripts"),
        None => config_dir().unwrap_or_else(std::env::temp_dir).join("scripts"),
    }
}
