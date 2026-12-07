//! lucem's own calls for a page, as `app.call server.<method>` (what `lucem runtime --web` answered
//! at `/api/*`): the server's Python and Rust, Code's script files, the measurement tables of the
//! served folder for Analyze, the model plugins. Paths to tables stay inside the served folder;
//! scripts are only those in lucem's script and plugin-op folders.

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Mutex, OnceLock};

use serde_json::{Value, json};

static PYTHON_OVERRIDE: OnceLock<Mutex<Option<String>>> = OnceLock::new();

fn python_override() -> &'static Mutex<Option<String>> {
    PYTHON_OVERRIDE.get_or_init(|| Mutex::new(std::env::var("LUCEM_PYTHON").ok().filter(|s| !s.trim().is_empty())))
}

fn config_dir() -> PathBuf {
    if let Some(x) = std::env::var_os("XDG_CONFIG_HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(x).join("lucem");
    }
    if let Some(h) = std::env::var_os("HOME").filter(|v| !v.is_empty()) {
        return PathBuf::from(h).join(".config").join("lucem");
    }
    std::env::temp_dir().join("lucem")
}

fn plugin_ops_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dirs) = std::env::var("LUCEM_PLUGINS") {
        for p in std::env::split_paths(&env_dirs) {
            dirs.push(p.join("ops"));
        }
    }
    dirs.push(config_dir().join("plugins").join("ops"));
    dirs
}

fn scripts_dir() -> PathBuf {
    config_dir().join("scripts")
}

fn allowed_script_path(path: &Path) -> bool {
    let ext = path.extension().and_then(|e| e.to_str()).unwrap_or("");
    if ext != "py" && ext != "rs" {
        return false;
    }
    let canon = path.canonicalize().ok().or_else(|| {
        let parent = path.parent()?.canonicalize().ok()?;
        Some(parent.join(path.file_name()?))
    });
    let Some(canon) = canon else { return false };
    let mut roots = plugin_ops_dirs();
    roots.push(scripts_dir());
    roots.into_iter().filter_map(|r| r.canonicalize().ok()).any(|r| canon.starts_with(r))
}

fn cmd_version(prog: &str, args: &[&str]) -> Option<String> {
    let out = Command::new(prog).args(args).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let s = String::from_utf8_lossy(&out.stdout);
    let line = s.lines().next().map(str::trim).filter(|l| !l.is_empty());
    line.map(str::to_string).or_else(|| {
        let e = String::from_utf8_lossy(&out.stderr);
        e.lines().next().map(|l| l.trim().to_string()).filter(|l| !l.is_empty())
    })
}

fn parse_script_header(path: &Path) -> Value {
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let comment = if path.extension().and_then(|e| e.to_str()) == Some("rs") { "//" } else { "#" };
    let mut name = path.file_stem().and_then(|s| s.to_str()).unwrap_or("script").to_string();
    let mut explicit_name = false;
    let mut family = "Custom".to_string();
    let mut description = String::new();
    let mut halo: usize = 0;
    let lines: Vec<&str> = text.lines().take(80).collect();
    for (idx, line) in lines.iter().enumerate() {
        let t = line.trim();
        if let Some(rest) = t.strip_prefix(comment).map(str::trim)
            && let Some(spec) = rest.strip_prefix("lucem:").map(str::trim)
            && let Some((k, v)) = spec.split_once('=')
        {
            let v = v.trim().trim_matches('"').trim_matches('\'');
            match k.trim() {
                "name" if !v.is_empty() => {
                    name = v.to_string();
                    explicit_name = true;
                }
                "family" if !v.is_empty() => family = v.to_string(),
                "description" => description = v.to_string(),
                "halo" => halo = v.parse().unwrap_or(0),
                _ => {}
            }
            continue;
        }
        // Also parse `@lucem.op(...)` / `@lucem.transform(...)` / `@lucem.custom.transform(...)`
        let is_dec =
            t.starts_with("@lucem.op") || t.starts_with("@lucem.transform") || t.starts_with("@lucem.custom.transform");
        if is_dec {
            if let Some(open) = t.find('(')
                && let Some(close) = t.rfind(')')
            {
                for part in t[open + 1..close].split(',') {
                    if let Some((k, v)) = part.split_once('=') {
                        let v = v.trim().trim_matches('"').trim_matches('\'');
                        match k.trim() {
                            "name" if !v.is_empty() => {
                                name = v.to_string();
                                explicit_name = true;
                            }
                            "family" if !v.is_empty() => family = v.to_string(),
                            "description" => description = v.to_string(),
                            "halo" => halo = v.parse().unwrap_or(0),
                            _ => {}
                        }
                    }
                }
            }
            // Look ahead for `def <fn_name>(...):` and optional docstring
            for next_idx in (idx + 1)..lines.len() {
                let nt = lines[next_idx].trim();
                if nt.is_empty() || nt.starts_with('@') || nt.starts_with('#') {
                    continue;
                }
                if let Some(after_def) = nt.strip_prefix("def ") {
                    if !explicit_name
                        && let Some(fn_name) = after_def.split('(').next().map(str::trim)
                        && !fn_name.is_empty()
                    {
                        name = fn_name
                            .split('_')
                            .filter(|w| !w.is_empty())
                            .map(|w| {
                                let mut ch = w.chars();
                                match ch.next() {
                                    Some(c) => c.to_uppercase().collect::<String>() + ch.as_str(),
                                    None => String::new(),
                                }
                            })
                            .collect::<Vec<_>>()
                            .join(" ");
                    }
                    if description.is_empty()
                        && let Some(doc_line) = lines.get(next_idx + 1).map(|l| l.trim())
                        && (doc_line.starts_with("\"\"\"") || doc_line.starts_with("'''"))
                    {
                        description = doc_line.trim_matches('"').trim_matches('\'').trim().to_string();
                    }
                }
                break;
            }
        }
    }
    json!({
        "name": name,
        "family": family,
        "description": description,
        "halo": halo,
        "path": path.to_string_lossy(),
        "lang": path.extension().and_then(|e| e.to_str()).unwrap_or("py"),
    })
}

fn discover_plugin_ops() -> Vec<Value> {
    let mut out = Vec::new();
    for dir in plugin_ops_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("");
            if p.is_file() && (ext == "py" || ext == "rs") {
                out.push(parse_script_header(&p));
            }
        }
    }
    out
}

fn env_snapshot() -> Value {
    let override_path = python_override().lock().unwrap_or_else(|e| e.into_inner()).clone();
    let py_prog = override_path.as_deref().unwrap_or("python3");
    let py_ver = cmd_version(py_prog, &["--version"]).or_else(|| cmd_version("python", &["--version"]));
    let uv_ver = cmd_version("uv", &["--version"]);
    let rust_ver = cmd_version("rustc", &["--version"]);
    let plugins = discover_plugin_ops();
    let plugins_dir = plugin_ops_dirs().last().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default();
    json!({
        "python": {
            "configured": override_path,
            "executable": py_prog,
            "version": py_ver,
        },
        "uv": { "version": uv_ver },
        "rust": { "version": rust_ver },
        "plugins_dir": plugins_dir,
        "scripts_dir": scripts_dir().to_string_lossy(),
        "plugin_ops": plugins,
    })
}

fn collect_tables(root: &Path) -> Vec<Value> {
    let mut found = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if !name.starts_with('.') && !name.ends_with(".zarr") {
                    stack.push(p);
                }
            } else if p.is_file() {
                let ext = p.extension().and_then(|e| e.to_str()).unwrap_or("").to_ascii_lowercase();
                if matches!(ext.as_str(), "csv" | "tsv") {
                    let rel = p.strip_prefix(root).unwrap_or(&p).to_string_lossy().into_owned();
                    let size = entry.metadata().map(|m| m.len()).unwrap_or(0);
                    found.push(json!({ "name": rel, "format": ext, "bytes": size }));
                }
            }
        }
        if found.len() >= 64 {
            break;
        }
    }
    found
}

fn read_delimited_table(root: &Path, rel: &str) -> Result<Value, String> {
    let full = root.join(rel);
    let canon_root = root.canonicalize().map_err(|e| e.to_string())?;
    let canon = full.canonicalize().map_err(|e| e.to_string())?;
    if !canon.starts_with(&canon_root) || !canon.is_file() {
        return Err("table path is outside the server data folder".into());
    }
    let sep = if canon.extension().and_then(|e| e.to_str()) == Some("tsv") { '\t' } else { ',' };
    let text = std::fs::read_to_string(&canon).map_err(|e| e.to_string())?;
    let mut lines = text.lines();
    let header_line = lines.next().unwrap_or("");
    let columns: Vec<String> = header_line.split(sep).map(|s| s.trim().trim_matches('"').to_string()).collect();
    let mut rows = Vec::new();
    let mut total_rows = 0usize;
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        total_rows += 1;
        if rows.len() < 500 {
            rows.push(line.split(sep).map(|s| s.trim().trim_matches('"').to_string()).collect::<Vec<_>>());
        }
    }
    Ok(json!({
        "name": rel,
        "columns": columns,
        "rows": rows,
        "total_rows": total_rows,
    }))
}

fn check_script_diagnostics(lang: &str, content: &str) -> Vec<Value> {
    if lang != "py" {
        return Vec::new();
    }
    // Prefer Astral's `ruff` for fast lint + syntax diagnostics when installed
    if let Ok(mut child) = Command::new("ruff")
        .args(["check", "--stdin-filename", "script.py", "--output-format", "json", "-"])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
    {
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write as _;
            let _ = stdin.write_all(content.as_bytes());
        }
        if let Ok(out) = child.wait_with_output()
            && let Ok(items) = serde_json::from_slice::<Vec<Value>>(&out.stdout)
        {
            return items
                .into_iter()
                .map(|it| {
                    let line = it.pointer("/location/row").and_then(|v| v.as_u64()).unwrap_or(1);
                    let code = it.get("code").and_then(|v| v.as_str()).unwrap_or("");
                    let msg = it.get("message").and_then(|v| v.as_str()).unwrap_or("lint issue");
                    let full = if code.is_empty() { msg.to_string() } else { format!("[{code}] {msg}") };
                    json!({"line": line, "message": full})
                })
                .collect();
        }
    }
    let override_path = python_override().lock().unwrap_or_else(|e| e.into_inner()).clone();
    let py = override_path.as_deref().unwrap_or("python3");
    let checker = "import ast, json, sys\nsrc = sys.stdin.read()\ntry:\n    ast.parse(src)\n    print('[]')\nexcept SyntaxError as e:\n    print(json.dumps([{'line': e.lineno or 1, 'message': e.msg}]))\n";
    let Ok(mut child) = Command::new(py)
        .args(["-c", checker])
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .spawn()
    else {
        return Vec::new();
    };
    if let Some(mut stdin) = child.stdin.take() {
        use std::io::Write as _;
        let _ = stdin.write_all(content.as_bytes());
    }
    let Ok(out) = child.wait_with_output() else { return Vec::new() };
    serde_json::from_slice::<Vec<Value>>(&out.stdout).unwrap_or_default()
}

fn text(body: &Value, key: &str) -> Option<String> {
    body.get(key).and_then(|v| v.as_str()).map(str::to_string)
}

/// Answers `method` (`env`, `env.python`, `scripts.read`, `scripts.write`, `scripts.new`,
/// `scripts.check`, `scripts.run`, `recipes.save`, `ml.plugins`, `ml.install`, `analyze.tables`,
/// `analyze.table`) with `body`, for the runtime serving `folder`.
pub fn call(folder: &Path, method: &str, body: Value) -> Result<Value, String> {
    match method {
        "env" => Ok(env_snapshot()),
        "env.python" => {
            let new_path = text(&body, "path").map(|s| s.trim().to_string()).filter(|s| !s.is_empty());
            *python_override().lock().unwrap_or_else(|e| e.into_inner()) = new_path;
            Ok(env_snapshot())
        }
        "scripts.read" => {
            let p = text(&body, "path").ok_or("missing path")?;
            if !allowed_script_path(Path::new(&p)) {
                return Err("script path not in plugins/ops or scripts folder".into());
            }
            let content = std::fs::read_to_string(&p).map_err(|e| e.to_string())?;
            Ok(json!({"path": p, "content": content}))
        }
        "scripts.write" => {
            let p = text(&body, "path").ok_or("missing path")?;
            let content = text(&body, "content").ok_or("missing content")?;
            if !allowed_script_path(Path::new(&p)) {
                return Err("script path not in plugins/ops or scripts folder".into());
            }
            std::fs::write(&p, content).map_err(|e| e.to_string())?;
            Ok(json!({"ok": true, "path": p}))
        }
        "scripts.new" => {
            let ext = if text(&body, "lang").as_deref() == Some("rs") { "rs" } else { "py" };
            let dir = scripts_dir();
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let mut idx = 1usize;
            let file_path = loop {
                let candidate = dir.join(format!("step_{idx}.{ext}"));
                if !candidate.exists() {
                    break candidate;
                }
                idx += 1;
            };
            let starter = if ext == "rs" {
                "// lucem: name = \"Custom Rust Step\"\n// lucem: input image: image\n// lucem: param gain = 1.5\n// lucem: output image\n\npub fn run(inputs: &Inputs, params: &Params) -> Result<Array, String> {\n    let src = inputs.image(\"image\")?;\n    let gain = params.get(\"gain\") as f32;\n    let data = src.data.iter().map(|&v| (v * gain).clamp(0.0, 1.0)).collect();\n    Ok(Array::image(src.shape.clone(), data))\n}\n"
            } else {
                "# /// script\n# dependencies = [\"numpy\"]\n# ///\nimport numpy as np\nimport lucem\n\n@lucem.op(family=\"Filter\", halo=4)\ndef custom_step(image: np.ndarray, gain: float = 1.5) -> np.ndarray:\n    \"\"\"Scale tile intensity by gain. Lucem handles tiling and halo cropping.\"\"\"\n    return np.clip(image.astype(np.float32, copy=False) * float(gain), 0.0, 1.0)\n"
            };
            std::fs::write(&file_path, starter).map_err(|e| e.to_string())?;
            let header = parse_script_header(&file_path);
            Ok(json!({"path": file_path.to_string_lossy(), "content": starter, "header": header}))
        }
        "scripts.check" => {
            let lang = text(&body, "lang").unwrap_or_else(|| "py".into());
            let content = text(&body, "content").unwrap_or_default();
            Ok(json!({"diagnostics": check_script_diagnostics(&lang, &content)}))
        }
        "scripts.run" => run_script(&body),
        "recipes.save" => {
            let name = text(&body, "name").unwrap_or_else(|| "custom_recipe".into());
            let slug: String =
                name.to_ascii_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            let slug = slug.trim_matches('_');
            let slug = if slug.is_empty() { "custom_recipe" } else { slug };
            let dir = config_dir().join("recipes");
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let file_path = dir.join(format!("{slug}.lucem-recipe.json"));
            std::fs::write(&file_path, serde_json::to_string_pretty(&body).unwrap_or_else(|_| body.to_string()))
                .map_err(|e| e.to_string())?;
            Ok(json!({"ok": true, "path": file_path.to_string_lossy()}))
        }
        "ml.plugins" => {
            let (mut plugins, mut problems) = (Vec::new(), Vec::new());
            for r in lucem_ml::discover() {
                match r {
                    Ok(p) => plugins.push(serde_json::to_value(p).unwrap_or_default()),
                    Err(e) => problems.push(e),
                }
            }
            Ok(json!({"plugins": plugins, "problems": problems}))
        }
        "ml.install" => {
            let program = text(&body, "program").unwrap_or_default();
            let model = text(&body, "model").unwrap_or_default();
            // Only a plugin the server itself discovered may be started
            if !lucem_ml::discover().into_iter().filter_map(Result::ok).any(|p| p.program == program) {
                return Err("not a model plugin of this server".into());
            }
            let mut proc = lucem_ml::PluginProcess::start(&program)?;
            proc.request(&lucem_ml::Request::Install { model }, &mut |_, _| {})?;
            Ok(json!({"ok": true}))
        }
        "analyze.tables" => Ok(json!({"tables": collect_tables(folder)})),
        "analyze.table" => {
            let rel = text(&body, "name").ok_or("missing name")?;
            read_delimited_table(folder, &rel)
        }
        other => Err(format!("lucem's server has no call {other}")),
    }
}

/// Code's Run for a page this runtime serves (as dsp-kitchen's `scripts` plugin): `{name, text,
/// input}`; the script is written to the runtime's scratch folder for served pages and run once,
/// as the desktop's Code does (JSON in on stdin, its result as JSON on its last line). Only a
/// caller that may control reaches `app.call`.
fn run_script(body: &Value) -> Result<Value, String> {
    let name = text(body, "name").unwrap_or_default();
    let text_ = text(body, "text").ok_or("missing text")?;
    let input = body.get("input").cloned().unwrap_or(Value::Null);
    // A file name only (no folders), .py or .rs
    let name = Path::new(&name)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| n.ends_with(".py") || n.ends_with(".rs"))
        .ok_or_else(|| format!("{name:?}: a .py or .rs file name"))?;
    let language = kitchen_contract::Language::of(Path::new(&name))
        .ok_or_else(|| format!("{name}: not a Python or Rust script"))?;
    let dir = kitchen_scripts::worker::scratch_root().join("served").join("page");
    std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let path = dir.join(&name);
    std::fs::write(&path, text_).map_err(|e| format!("{}: {e}", path.display()))?;
    let out = kitchen_scripts::run::run_file(&path, language, &input)?;
    let errors: Vec<Value> = out.errors.iter().map(|(line, m)| json!({"line": line, "message": m})).collect();
    Ok(json!({"ok": out.ok, "stdout": out.stdout, "stderr": out.stderr, "result": out.result, "errors": errors}))
}
