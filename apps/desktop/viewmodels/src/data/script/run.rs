//! Running a script node: arrays as .npy, Rust compiled and cached, Python through the warm workers.

#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// Arrays as .npy
// ----------------------------------------------------------------------------

/// A 2-D raster on the host, row by row.
#[derive(Debug, Clone, PartialEq)]
pub struct HostArray {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

pub(super) fn npy_bytes(a: &HostArray, integer: bool) -> Vec<u8> {
    let descr = if integer { "<u4" } else { "<f4" };
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({}, {}), }}", a.height, a.width);
    // Magic (6) + version (2) + length (2) + header + newline: a multiple of 64
    while (10 + header.len() + 1) % 64 != 0 {
        header.push(' ');
    }
    header.push('\n');
    let mut out = Vec::with_capacity(10 + header.len() + a.data.len() * 4);
    out.extend_from_slice(b"\x93NUMPY\x01\x00");
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    for &v in &a.data {
        if integer {
            out.extend_from_slice(&(v.max(0.0).round() as u32).to_le_bytes());
        } else {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Reads a 2-D `.npy` of float32, float64, uint8, uint16, uint32, int32, int64 or bool.
pub fn read_npy(bytes: &[u8]) -> Result<HostArray, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not a .npy file".into());
    }
    let (hlen, start) = if bytes[6] == 1 {
        (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10)
    } else {
        (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12)
    };
    let header =
        std::str::from_utf8(bytes.get(start..start + hlen).ok_or("short .npy header")?).map_err(|e| e.to_string())?;
    let field = |key: &str| header.split(&format!("'{key}':")).nth(1).map(str::trim);
    let descr = field("descr").and_then(|d| d.split('\'').nth(1)).ok_or("no dtype")?.to_string();
    if field("fortran_order").is_some_and(|f| f.starts_with("True")) {
        return Err("Fortran-ordered arrays are not supported (use np.ascontiguousarray)".into());
    }
    let shape = field("shape").and_then(|s| s.split(')').next()).ok_or("no shape")?;
    let dims: Vec<usize> = shape.trim_start_matches('(').split(',').filter_map(|d| d.trim().parse().ok()).collect();
    let (h, w) = match dims.as_slice() {
        [h, w] => (*h, *w),
        [n] => (1, *n),
        _ => return Err(format!("the result must be 2-D, it is {dims:?}")),
    };
    let body = &bytes[start + hlen..];
    let n = w * h;
    let size = |s: usize| if body.len() >= n * s { Ok(()) } else { Err("the .npy file is short".to_string()) };
    let data: Vec<f32> = match descr.trim_start_matches(['<', '|', '=']) {
        "f4" => {
            size(4)?;
            body.as_chunks::<4>().0.iter().take(n).map(|c| f32::from_le_bytes(*c)).collect()
        }
        "f8" => {
            size(8)?;
            body.as_chunks::<8>().0.iter().take(n).map(|c| f64::from_le_bytes(*c) as f32).collect()
        }
        "u1" | "b1" => {
            size(1)?;
            body.iter().take(n).map(|&v| v as f32).collect()
        }
        "u2" => {
            size(2)?;
            body.as_chunks::<2>().0.iter().take(n).map(|c| u16::from_le_bytes(*c) as f32).collect()
        }
        "u4" => {
            size(4)?;
            body.as_chunks::<4>().0.iter().take(n).map(|c| u32::from_le_bytes(*c) as f32).collect()
        }
        "i4" => {
            size(4)?;
            body.as_chunks::<4>().0.iter().take(n).map(|c| i32::from_le_bytes(*c) as f32).collect()
        }
        "i8" => {
            size(8)?;
            body.as_chunks::<8>().0.iter().take(n).map(|c| i64::from_le_bytes(*c) as f32).collect()
        }
        other => return Err(format!("dtype {other} is not supported (use float32 or uint32)")),
    };
    Ok(HostArray { width: w, height: h, data })
}

// ----------------------------------------------------------------------------
// Running
// ----------------------------------------------------------------------------

pub(super) fn rustc() -> PathBuf {
    crate::data::tools::program(crate::data::tools::Tool::Rustc)
}

/// The cache folder of compiled Rust scripts and results.
pub(super) fn cache_dir() -> PathBuf {
    let base = std::env::var_os("XDG_CACHE_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cache")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("lucem").join("scripts")
}

/// A fresh scratch folder.
pub(super) fn scratch() -> Result<PathBuf, String> {
    static N: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = N.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let dir = crate::data::python_worker::shm_scratch_root().join(format!("lucem-run-{}-{n}", std::process::id()));
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    Ok(dir)
}

pub(super) fn run_program(cmd: &mut Command, what: &str) -> Result<(), String> {
    let out = cmd.output().map_err(|e| format!("{what} could not start: {e}"))?;
    if out.status.success() {
        Ok(())
    } else {
        let err = String::from_utf8_lossy(&out.stderr);
        // The end of a traceback says what went wrong
        let tail: Vec<&str> = err.lines().rev().take(12).collect::<Vec<_>>().into_iter().rev().collect();
        Err(format!("{what} failed:\n{}", tail.join("\n")))
    }
}

pub(super) fn cargo() -> PathBuf {
    crate::data::tools::program(crate::data::tools::Tool::Cargo)
}

/// The crates a Rust script asks for: `NAME = SPEC` of each `lucem: crate` line, as a Cargo.toml
/// dependency line.
pub fn read_crates(text: &str) -> Result<Vec<String>, String> {
    let mut out = Vec::new();
    for (i, line) in text.lines().enumerate() {
        let l = line.trim_start();
        let l = l.strip_prefix("//").or_else(|| l.strip_prefix('#')).unwrap_or("").trim();
        let Some(r) = l.strip_prefix("lucem:").map(str::trim).and_then(|r| r.strip_prefix("crate ")) else { continue };
        let (name, spec) = r
            .split_once('=')
            .ok_or_else(|| format!("line {}: a crate is `crate NAME = \"VERSION\"`: {line:?}", i + 1))?;
        let name = name.trim();
        if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-') {
            return Err(format!("line {}: {name:?} is not a crate name", i + 1));
        }
        out.push(format!("{name} = {}", spec.trim()));
    }
    Ok(out)
}

/// Compiles `source` once (by its content and crates), returns the program: with rustc, or as a
/// Cargo project when it uses crates (one build folder for all scripts, so a crate compiles once).
pub(super) fn compile_rust(source: &str, crates: &[String]) -> Result<PathBuf, String> {
    let mut h = DefaultHasher::new();
    source.hash(&mut h);
    crates.hash(&mut h);
    let id = format!("{:016x}", h.finish());
    let dir = cache_dir().join(&id);
    let bin = dir.join(if cfg!(windows) { "script.exe" } else { "script" });
    if bin.exists() {
        return Ok(bin);
    }
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    if crates.is_empty() {
        let src = dir.join("main.rs");
        std::fs::write(&src, source).map_err(|e| e.to_string())?;
        let mut c = Command::new(rustc());
        if let Some(d) = crate::data::tools::rust_dir() {
            c.current_dir(d);
        }
        run_program(
            c.args(["--edition", "2021", "-O", "--crate-name", "lucem_script", "-o"]).arg(&bin).arg(&src),
            "rustc",
        )?;
        return Ok(bin);
    }
    let package = format!("lucem_script_{id}");
    std::fs::create_dir_all(dir.join("src")).map_err(|e| e.to_string())?;
    std::fs::write(dir.join("src").join("main.rs"), source).map_err(|e| e.to_string())?;
    let manifest = format!(
        "[package]\nname = \"{package}\"\nversion = \"0.0.0\"\nedition = \"2021\"\npublish = false\n\n[dependencies]\n{}\n\n[workspace]\n",
        crates.join("\n")
    );
    std::fs::write(dir.join("Cargo.toml"), manifest).map_err(|e| e.to_string())?;
    let target = cache_dir().join("target");
    let mut c = Command::new(cargo());
    // In the project's scripts folder, so rustup uses its toolchain pin
    if let Some(d) = crate::data::tools::rust_dir() {
        c.current_dir(d);
    }
    run_program(
        c.args(["build", "--release", "--quiet", "--manifest-path"])
            .arg(dir.join("Cargo.toml"))
            .env("CARGO_TARGET_DIR", &target),
        "cargo",
    )?;
    let built = target.join("release").join(if cfg!(windows) { format!("{package}.exe") } else { package });
    std::fs::rename(&built, &bin)
        .or_else(|_| std::fs::copy(&built, &bin).map(|_| ()))
        .map_err(|e| format!("{}: {e}", crate::domain::paths::short_path(&built)))?;
    Ok(bin)
}

/// What the Rust harness of script nodes gives the user's file.
pub const RUST_PRELUDE: &str = r#"#![allow(dead_code, unused)]
use std::collections::HashMap;

/// A 2-D raster, row by row.
#[derive(Clone, Debug)]
pub struct Array { pub width: usize, pub height: usize, pub data: Vec<f32> }

impl Array {
    pub fn new(width: usize, height: usize) -> Self { Self { width, height, data: vec![0.0; width * height] } }
    pub fn get(&self, x: usize, y: usize) -> f32 { self.data[y * self.width + x] }
    pub fn set(&mut self, x: usize, y: usize, v: f32) { self.data[y * self.width + x] = v; }
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self { Self { width: self.width, height: self.height, data: self.data.iter().map(|&v| f(v)).collect() } }
}

pub type Inputs = HashMap<String, Array>;
pub type Params = HashMap<String, f64>;

mod npy {
    use super::Array;
    pub fn read(b: &[u8]) -> Array {
        let hl = u16::from_le_bytes([b[8], b[9]]) as usize;
        let head = std::str::from_utf8(&b[10..10 + hl]).unwrap();
        let shape = head.split("'shape':").nth(1).unwrap().split(')').next().unwrap();
        let d: Vec<usize> = shape.trim().trim_start_matches('(').split(',').filter_map(|s| s.trim().parse().ok()).collect();
        let int = head.contains("<u4");
        let data = b[10 + hl..].chunks_exact(4).map(|c| { let a = [c[0], c[1], c[2], c[3]]; if int { u32::from_le_bytes(a) as f32 } else { f32::from_le_bytes(a) } }).collect();
        Array { width: d[1], height: d[0], data }
    }
    pub fn write(a: &Array) -> Vec<u8> {
        let mut h = format!("{{'descr': '<f4', 'fortran_order': False, 'shape': ({}, {}), }}", a.height, a.width);
        while (10 + h.len() + 1) % 64 != 0 { h.push(' '); }
        h.push('\n');
        let mut o = b"\x93NUMPY\x01\x00".to_vec();
        o.extend_from_slice(&(h.len() as u16).to_le_bytes());
        o.extend_from_slice(h.as_bytes());
        for v in &a.data { o.extend_from_slice(&v.to_le_bytes()); }
        o
    }
}

mod user {
    use super::*;
    include!("__USER_FILE__");
}

fn main() {
    let dir = std::path::PathBuf::from(std::env::args().nth(1).expect("folder"));
    let meta = std::fs::read_to_string(dir.join("meta.txt")).unwrap();
    let (mut inputs, mut params) = (Inputs::new(), Params::new());
    for l in meta.lines() {
        let p: Vec<&str> = l.split_whitespace().collect();
        match p.as_slice() {
            ["input", n] => { inputs.insert(n.to_string(), npy::read(&std::fs::read(dir.join(format!("{n}.npy"))).unwrap())); }
            ["param", n, v] => { params.insert(n.to_string(), v.parse().unwrap_or(0.0)); }
            _ => {}
        }
    }
    match user::run(&inputs, &params) {
        Ok(a) => std::fs::write(dir.join("output.npy"), npy::write(&a)).unwrap(),
        Err(e) => { eprintln!("{e}"); std::process::exit(1); }
    }
}
"#;

pub(super) const PYTHON_NODE_RUNNER: &str = r#"import importlib.util, sys
import numpy as np
script, folder = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("lucem_script", script)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
args, dtype = {}, "float32"
for line in open(folder + "/meta.txt"):
    p = line.split()
    if p[:1] == ["input"]:
        args[p[1]] = np.load(folder + "/" + p[1] + ".npy")
    elif p[:1] == ["param"]:
        args[p[1]] = float(p[2])
    elif p[:1] == ["dtype"]:
        dtype = p[1]
out = mod.run(**args)
if isinstance(out, dict):
    out = next(iter(out.values()))
np.save(folder + "/output.npy", np.ascontiguousarray(np.asarray(out).astype(dtype)))
"#;

pub use crate::data::python_worker::{
    ensure_managed_venv, managed_venvs_dir, restart_python_workers, run_in_warm_worker, set_warm_workers_enabled,
    warm_worker_count, warm_workers_enabled,
};

/// Results of script nodes by (file, its version, inputs, numbers): a camera move does not run
/// the script again.
pub(super) fn results_cache() -> &'static Mutex<HashMap<u64, HostArray>> {
    static CACHE: OnceLock<Mutex<HashMap<u64, HostArray>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Runs the script node at `path` on `inputs` (by name) with `params`, giving its output.
pub fn run_node(
    path: &Path,
    inputs: &[(String, PortType, HostArray)],
    params: &[ScriptParam],
    output: PortType,
) -> Result<HostArray, String> {
    let lang = Language::of(path)
        .ok_or_else(|| format!("{}: a script is a .py or .rs file", crate::domain::paths::short_path(path)))?;
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", crate::domain::paths::short_path(path)))?;
    let mut h = DefaultHasher::new();
    (path, &text).hash(&mut h);
    for (n, _, a) in inputs {
        n.hash(&mut h);
        (a.width, a.height).hash(&mut h);
        for v in &a.data {
            v.to_bits().hash(&mut h);
        }
    }
    for p in params {
        (&p.name, p.value.to_bits()).hash(&mut h);
    }
    let key = h.finish();
    if let Some(hit) = crate::platform::lock(results_cache()).get(&key).cloned() {
        return Ok(hit);
    }
    let dir = scratch()?;
    let mut meta = String::new();
    for (name, port, a) in inputs {
        std::fs::write(dir.join(format!("{name}.npy")), npy_bytes(a, *port != PortType::Image))
            .map_err(|e| e.to_string())?;
        meta.push_str(&format!("input {name}\n"));
    }
    for p in params {
        meta.push_str(&format!("param {} {}\n", p.name, p.value));
    }
    meta.push_str(&format!("dtype {}\n", if output == PortType::Image { "float32" } else { "uint32" }));
    std::fs::write(dir.join("meta.txt"), meta).map_err(|e| e.to_string())?;
    let name = path.file_name().map_or_else(|| "script".into(), |n| n.to_string_lossy().into_owned());
    let result = (|| {
        match lang {
            Language::Python => {
                let extra_deps = read_python_deps(&text);
                let has_uv = Command::new(crate::data::tools::program(crate::data::tools::Tool::Uv))
                    .arg("--version")
                    .output()
                    .is_ok_and(|o| o.status.success());
                let (env_key, make_cmd): (String, Box<dyn Fn() -> Command>) = if !extra_deps.is_empty() && has_uv {
                    let py = ensure_managed_venv(&extra_deps)?;
                    let key = format!("venv:{}", py.display());
                    (
                        key,
                        Box::new(move || {
                            let mut c = Command::new(&py);
                            c.arg("-I");
                            c
                        }),
                    )
                } else {
                    ("default".to_string(), Box::new(crate::data::tools::python_command))
                };
                if warm_workers_enabled() {
                    run_in_warm_worker(&env_key, make_cmd.as_ref(), path, &dir)?;
                } else {
                    let runner = dir.join("runner.py");
                    std::fs::write(&runner, PYTHON_NODE_RUNNER).map_err(|e| e.to_string())?;
                    run_program(make_cmd().arg(&runner).arg(path).arg(&dir), &name)?;
                }
            }
            Language::Rust => {
                let abs = std::fs::canonicalize(path).map_err(|e| e.to_string())?;
                let source = RUST_PRELUDE.replace("__USER_FILE__", &abs.to_string_lossy().replace('\\', "\\\\"))
                    + &format!("\n// {:x}\n", key_of(&text));
                let bin = compile_rust(&source, &read_crates(&text)?)?;
                run_program(Command::new(bin).arg(&dir), &name)?;
            }
        }
        read_npy(&std::fs::read(dir.join("output.npy")).map_err(|e| format!("{name} wrote no result: {e}"))?)
    })();
    let _ = std::fs::remove_dir_all(&dir);
    let out = result?;
    {
        let mut c = crate::platform::lock(results_cache());
        if c.len() > 64 {
            c.clear();
        }
        c.insert(key, out.clone());
    }
    Ok(out)
}

pub(super) fn key_of(text: &str) -> u64 {
    let mut h = DefaultHasher::new();
    text.hash(&mut h);
    h.finish()
}
