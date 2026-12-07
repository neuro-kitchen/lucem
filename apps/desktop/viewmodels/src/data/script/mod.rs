//! User code in Python or Rust, run as a separate program (so a script never takes the app down):
//!
//! - **Script nodes** of the Pipeline (Blender's Script node): a file whose header declares its
//!   inputs, its output and its numbers —
//!   ```text
//!   # lucem: input image: image        (Rust: // lucem: …)
//!   # lucem: input mask: mask
//!   # lucem: param sigma = 2.0
//!   # lucem: output mask
//!   ```
//!   Python: `def run(image, mask, sigma)` takes NumPy arrays (`float32` images, `uint32`
//!   masks and labels) and returns one. Rust: `pub fn run(inputs: &Inputs, params: &Params) ->
//!   Result<Array, String>` (types in the generated harness, [`RUST_PRELUDE`]). Arrays travel as
//!   `.npy` files in a scratch folder; a result is cached by the file and its inputs.
//! - **Table code** of Analyze (VS Code's Data Wrangler): a cell run on the shown table, `df`;
//!   Python gets a Polars frame (else pandas, else a list of rows), Rust a small [`Table`
//!   API](RUST_TABLE_PRELUDE). Tables travel as CSV.
//!
//! The programs come from [`crate::data::tools`]: Settings › Tools, else `$LUCEM_PYTHON`… , else
//! the `PATH`. Python is `python3` and needs NumPy for script nodes (or uv, which provides it).
//! Rust is `rustc`; a Rust file is compiled once per version of it, in the cache folder. A Rust
//! script may use crates from crates.io, one header line each —
//!   `// lucem: crate rayon = "1"` or `// lucem: crate image = { version = "0.25", features = ["png"] }`
//! — and is then built with `cargo`; the crates compile once, shared by every
//! script.

use std::collections::HashMap;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use lucem_operations::PortType;

use crate::domain::graph::{ScriptParam, ScriptPort};

/// The languages user code is written in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    Python,
    Rust,
}

impl Language {
    pub const ALL: [Language; 2] = [Language::Python, Language::Rust];

    pub fn of(path: &Path) -> Option<Language> {
        match path.extension()?.to_str()? {
            "py" => Some(Language::Python),
            "rs" => Some(Language::Rust),
            _ => None,
        }
    }

    pub fn title(self) -> &'static str {
        match self {
            Language::Python => "Python",
            Language::Rust => "Rust",
        }
    }

    pub fn extension(self) -> &'static str {
        match self {
            Language::Python => "py",
            Language::Rust => "rs",
        }
    }

    fn comment(self) -> &'static str {
        match self {
            Language::Python => "#",
            Language::Rust => "//",
        }
    }
}

/// A new script's text: the header and one example step.
pub fn template(lang: Language) -> String {
    match lang {
        Language::Python => r#"# A lucem script node. The header declares its inputs, numbers and output; lucem
# reads it again when the file is saved, and the node runs again.
# lucem: input image: image
# lucem: param threshold = 0.5
# lucem: output mask
#
# `image` is a 2-D float32 NumPy array (values 0-1); return a 2-D array of the output type.
import numpy as np

def run(image, threshold):
    return (image > threshold).astype(np.uint32)
"#
        .to_string(),
        Language::Rust => r#"// A lucem script node in Rust. The header declares its inputs, numbers and output;
// lucem compiles the file again when it is saved (the standard library and the `Array` type of
// the harness; crates from crates.io with header lines such as `// lucem: crate rayon = "1"`).
// lucem: input image: image
// lucem: param threshold = 0.5
// lucem: output mask
//
// `inputs["image"]` is an `Array` (width, height, data: Vec<f32>, row by row); masks are 0 / 1.

pub fn run(inputs: &Inputs, params: &Params) -> Result<Array, String> {
    let image = inputs.get("image").ok_or("no image")?;
    let t = params.get("threshold").copied().unwrap_or(0.5) as f32;
    Ok(image.map(|v| if v > t { 1.0 } else { 0.0 }))
}
"#
        .to_string(),
    }
}

/// Where new scripts are written: the project's `scripts/` folder, else the user's.
pub use lucem_app_runtime::paths::scripts_dir;

/// Writes a new script from the template, named `name_<n>.<ext>` (never over an existing file).
pub fn new_script(dir: &Path, lang: Language) -> Result<PathBuf, String> {
    std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    let path = (1..10_000)
        .map(|n| dir.join(format!("script_{n}.{}", lang.extension())))
        .find(|p| !p.exists())
        .ok_or("no free name")?;
    std::fs::write(&path, template(lang)).map_err(|e| e.to_string())?;
    Ok(path)
}

/// Opens a file in the system's editor.
pub fn open_in_editor(path: &Path) -> Result<(), String> {
    let program = if cfg!(target_os = "macos") {
        "open"
    } else if cfg!(target_os = "windows") {
        "explorer"
    } else {
        "xdg-open"
    };
    Command::new(program).arg(path).spawn().map(|_| ()).map_err(|e| format!("{program}: {e}"))
}

/// The lines of the script `file` (its file name) that an error names, with the message: Python
/// tracebacks (`File ".../name.py", line 12` then the error on the last line) and Rust compiler
/// messages (`--> .../name.rs:12:5` under `error[...]: message`). Other lines are left out.
pub fn error_lines(file: &str, text: &str) -> Vec<(usize, String)> {
    let lines: Vec<&str> = text.lines().collect();
    let last = lines.iter().rev().find(|l| !l.trim().is_empty()).map(|l| l.trim().to_string()).unwrap_or_default();
    let mut out: Vec<(usize, String)> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let t = l.trim();
        // Python: File "/x/name.py", line 12, in run
        if let Some(rest) = t.strip_prefix("File \"")
            && let Some((path, tail)) = rest.split_once('"')
            && path.ends_with(file)
            && let Some(n) = tail
                .split("line ")
                .nth(1)
                .and_then(|s| s.split(|c: char| !c.is_ascii_digit()).next())
                .and_then(|s| s.parse::<usize>().ok())
        {
            out.push((n, last.clone()));
        }
        // Rust: --> /x/name.rs:12:5, under "error[E0308]: mismatched types"
        if let Some(rest) = t.strip_prefix("--> ")
            && let Some((path, pos)) = rest.split_once(':')
            && (path.ends_with(file) || path.ends_with("main.rs"))
            && let Some(n) = pos.split(':').next().and_then(|s| s.parse::<usize>().ok())
        {
            let msg = lines[..i]
                .iter()
                .rev()
                .find(|p| p.trim_start().starts_with("error"))
                .map(|p| p.trim().to_string())
                .unwrap_or_else(|| last.clone());
            out.push((n, msg));
        }
    }
    out.dedup();
    out
}

#[cfg(test)]
mod error_line_tests {
    #[test]
    fn python_and_rust_errors_name_their_lines() {
        let py = "Traceback (most recent call last):\n  File \"/tmp/run.py\", line 40, in <module>\n  File \"/p/scripts/blur.py\", line 7, in run\n    return x / 0\nZeroDivisionError: division by zero\n";
        assert_eq!(super::error_lines("blur.py", py), vec![(7, "ZeroDivisionError: division by zero".to_string())]);
        let rs = "error[E0308]: mismatched types\n --> /c/lucem/abc/main.rs:12:5\n   |\n";
        assert_eq!(super::error_lines("blur.rs", rs), vec![(12, "error[E0308]: mismatched types".to_string())]);
    }
}

mod header;
#[allow(unused_imports)]
pub use header::*;
mod run;
#[allow(unused_imports)]
pub use run::*;
mod table;
#[allow(unused_imports)]
pub use table::*;
#[cfg(test)]
mod tests;
