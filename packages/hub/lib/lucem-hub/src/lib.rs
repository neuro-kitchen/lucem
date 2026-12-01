//! `lucem-hub`: lucem's verified downloads (model weights) and their local cache, on
//! kitchen-downloads (the downloading, hashing and verifying shared by the neuro-kitchen apps).
//! All network access of lucem's models is here.
//!
//! A file is fetched to a temporary name, hashed while it streams, and committed to the cache only
//! when its SHA-256 and size match; a file without a hash is refused. lucem's cache is
//! `$LUCEM_MODELS`, else `$XDG_CACHE_HOME/lucem/models`, else `~/.cache/lucem/models`, one folder
//! per model family.

use std::path::{Path, PathBuf};

pub use kitchen_downloads::{is_valid, read_verified, sha256_file};

pub mod plugins;

/// The cache folder of a model family.
pub fn cache_dir(family: &str) -> PathBuf {
    let base = std::env::var_os("LUCEM_MODELS").map(PathBuf::from).unwrap_or_else(|| {
        std::env::var_os("XDG_CACHE_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
            .unwrap_or_else(std::env::temp_dir)
            .join("lucem")
            .join("models")
    });
    base.join(family)
}

/// Downloads `url` to `dest` (kitchen-downloads' [`kitchen_downloads::fetch`]: hashed while it
/// streams, committed only when its SHA-256 and size match), reporting `(done, total)` bytes.
pub fn fetch(
    url: &str,
    dest: &Path,
    sha256: &str,
    bytes: u64,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf, String> {
    kitchen_downloads::fetch(url, dest, sha256, bytes, progress, None)
}

/// Downloads a verified `.tgz` and unpacks it into `dest_dir` (kitchen-downloads'
/// [`kitchen_downloads::fetch_archive`]); nothing is fetched when `dest_dir` is complete already.
pub fn fetch_archive(
    url: &str,
    archive: &Path,
    sha256: &str,
    bytes: u64,
    dest_dir: &Path,
    progress: &mut dyn FnMut(u64, u64),
) -> Result<PathBuf, String> {
    kitchen_downloads::fetch_archive(url, archive, sha256, bytes, dest_dir, progress, None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_file_is_read_only_with_its_hash() {
        let p = std::env::temp_dir().join(format!("lucem-hub-{}", std::process::id()));
        std::fs::write(&p, b"abc").unwrap();
        let h = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        assert_eq!(sha256_file(&p).unwrap(), h);
        assert!(read_verified(&p, h).is_ok() && read_verified(&p, &"0".repeat(64)).is_err());
        assert!(is_valid(&p, h, 3) && !is_valid(&p, h, 4));
        assert!(fetch("https://example.invalid/x", &p, "", 0, &mut |_, _| {}).is_err());
        let _ = std::fs::remove_file(&p);
    }
}
