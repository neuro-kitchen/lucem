//! A script's header: its ports and parameters, decorated Python signatures, dependencies, scripts plugins add.

#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// The header
// ----------------------------------------------------------------------------

/// What a script declares via `lucem:` header comments.
#[derive(Debug, Clone, PartialEq)]
pub struct Header {
    pub name: Option<String>,
    pub family: Option<String>,
    pub description: Option<String>,
    pub halo: usize,
    pub inputs: Vec<ScriptPort>,
    pub output: PortType,
    pub params: Vec<ScriptParam>,
}

pub(super) fn port_of(name: &str) -> Option<PortType> {
    match name.trim().to_lowercase().as_str() {
        "image" => Some(PortType::Image),
        "mask" => Some(PortType::Mask),
        "labels" => Some(PortType::Labels),
        _ => None,
    }
}

pub(super) fn unquote(s: &str) -> String {
    let s = s.trim();
    s.strip_prefix('"')
        .and_then(|r| r.strip_suffix('"'))
        .or_else(|| s.strip_prefix('\'').and_then(|r| r.strip_suffix('\'')))
        .unwrap_or(s)
        .to_string()
}

/// Reads the `lucem:` lines of a script (comments starting with `#` or `//`).
pub fn read_header(text: &str) -> Result<Header, String> {
    let mut h = Header {
        name: None,
        family: None,
        description: None,
        halo: 0,
        inputs: Vec::new(),
        output: PortType::Image,
        params: Vec::new(),
    };
    for (i, line) in text.lines().enumerate() {
        let l = line.trim_start();
        // Also support Pythonic `@lucem.param("sigma", 3.0)`, `@lucem.input("image", "image")`,
        // and `@lucem.op(name="...", family="...", halo=12, output="image")` decorators!
        if let Some(dec) = l.strip_prefix("@lucem.") {
            if let Some(args) = dec.strip_prefix("param(").and_then(|s| s.trim_end().strip_suffix(')')) {
                let parts: Vec<&str> = args.split(',').map(str::trim).collect();
                if let Some(raw_name) = parts.first() {
                    let name = unquote(raw_name);
                    let mut val = None;
                    for p in parts.iter().skip(1) {
                        if let Some((_, v)) = p.split_once('=') {
                            if p.trim_start().starts_with("default") {
                                val = v.trim().parse::<f64>().ok();
                            }
                        } else if val.is_none() {
                            val = p.parse::<f64>().ok();
                        }
                    }
                    if !name.is_empty()
                        && let Some(value) = val
                        && !h.params.iter().any(|p| p.name == name)
                    {
                        h.params.push(ScriptParam { name, value });
                    }
                }
            } else if let Some(args) = dec.strip_prefix("input(").and_then(|s| s.trim_end().strip_suffix(')')) {
                let parts: Vec<&str> = args.split(',').map(str::trim).collect();
                if let (Some(n), Some(t)) = (parts.first(), parts.get(1)) {
                    let name = unquote(n);
                    if !name.is_empty()
                        && let Some(port) = port_of(&unquote(t))
                        && !h.inputs.iter().any(|p| p.name == name)
                    {
                        h.inputs.push(ScriptPort { name, port });
                    }
                }
            } else if let Some(args) = dec
                .strip_prefix("op(")
                .or_else(|| dec.strip_prefix("transform("))
                .or_else(|| dec.strip_prefix("custom.transform("))
                .and_then(|s| s.trim_end().strip_suffix(')'))
            {
                for kv in args.split(',') {
                    if let Some((k, v)) = kv.split_once('=') {
                        let k = k.trim();
                        let v_str = unquote(v);
                        match k {
                            "name" if !v_str.is_empty() => h.name = Some(v_str),
                            "family" if !v_str.is_empty() => h.family = Some(v_str),
                            "description" if !v_str.is_empty() => h.description = Some(v_str),
                            "halo" => {
                                if let Ok(n) = v.trim().parse::<usize>() {
                                    h.halo = n;
                                }
                            }
                            "output" => {
                                if let Some(p) = port_of(&v_str) {
                                    h.output = p;
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }
            continue;
        }
        let l = l.strip_prefix("//").or_else(|| l.strip_prefix('#')).unwrap_or("").trim();
        // `lumen:` is the old name's header
        let Some(rest) = l.strip_prefix("lucem:").or_else(|| l.strip_prefix("lumen:")) else { continue };
        let rest = rest.trim();
        let bad = |what: &str| format!("line {}: {what}: {line:?}", i + 1);
        if let Some(r) = rest.strip_prefix("name")
            && let Some((_, v)) = r.split_once('=')
        {
            let v = unquote(v);
            if !v.is_empty() {
                h.name = Some(v);
            }
        } else if let Some(r) = rest.strip_prefix("family")
            && let Some((_, v)) = r.split_once('=')
        {
            let v = unquote(v);
            if !v.is_empty() {
                h.family = Some(v);
            }
        } else if let Some(r) = rest.strip_prefix("description")
            && let Some((_, v)) = r.split_once('=')
        {
            let v = unquote(v);
            if !v.is_empty() {
                h.description = Some(v);
            }
        } else if let Some(r) = rest.strip_prefix("halo")
            && let Some((_, v)) = r.split_once('=')
        {
            h.halo = v.trim().parse::<usize>().map_err(|_| bad("halo must be a non-negative integer"))?;
        } else if let Some(r) = rest.strip_prefix("input ") {
            let (name, port) = r.split_once(':').ok_or_else(|| bad("an input is `input NAME: image|mask|labels`"))?;
            let port = port_of(port).ok_or_else(|| bad("the type is image, mask or labels"))?;
            h.inputs.push(ScriptPort { name: name.trim().to_string(), port });
        } else if let Some(r) = rest.strip_prefix("output") {
            let t = r.rsplit(':').next().unwrap_or(r);
            h.output = port_of(t).ok_or_else(|| bad("the output is image, mask or labels"))?;
        } else if let Some(r) = rest.strip_prefix("param ") {
            let (name, value) = r.split_once('=').ok_or_else(|| bad("a number is `param NAME = VALUE`"))?;
            // Allow optional trailing range/unit hint like `param sigma = 2.0 (0.2..20.0)`
            let num_token = value.split_whitespace().next().unwrap_or("");
            let value = num_token.parse::<f64>().map_err(|_| bad("the value is a number"))?;
            h.params.push(ScriptParam { name: name.trim().to_string(), value });
        }
    }
    // Auto-derive inputs, numeric params, output, name, and description from any `@lucem.*`
    // decorated Python function signature:
    //   @lucem.op(family="Filter", halo=12)
    //   def local_contrast_boost(image: np.ndarray, sigma: float = 3.0, strength: float = 1.8) -> np.ndarray:
    parse_decorated_python_signature(text, &mut h);
    Ok(h)
}

pub(super) fn parse_decorated_python_signature(text: &str, h: &mut Header) {
    let lines: Vec<&str> = text.lines().collect();
    let mut i = 0;
    while i < lines.len() {
        let trimmed = lines[i].trim_start();
        if trimmed.starts_with("@lucem.") || trimmed == "@lucem" {
            // Walk past any stacked decorators to the `def ...` line
            let mut j = i + 1;
            while j < lines.len() && (lines[j].trim_start().starts_with('@') || lines[j].trim().is_empty()) {
                j += 1;
            }
            if j >= lines.len() || !lines[j].trim_start().starts_with("def ") {
                i += 1;
                continue;
            }
            // Collect multi-line function signature up to `):` or `-> ...:`
            let mut sig = String::new();
            let mut k = j;
            while k < lines.len() {
                sig.push_str(lines[k].trim());
                sig.push(' ');
                if lines[k].trim_end().ends_with(':') {
                    break;
                }
                k += 1;
            }
            if let Some(after_def) = sig.strip_prefix("def ")
                && let Some((fn_name, rest)) = after_def.split_once('(')
                && let Some((params_str, after_paren)) = rest.split_once(')')
            {
                let fn_name = fn_name.trim();
                if h.name.is_none() && !fn_name.is_empty() && fn_name != "run" {
                    let pretty: String = fn_name
                        .split('_')
                        .filter(|s| !s.is_empty())
                        .map(|w| {
                            let mut cs = w.chars();
                            match cs.next() {
                                Some(c) => format!("{}{}", c.to_uppercase(), cs.as_str()),
                                None => String::new(),
                            }
                        })
                        .collect::<Vec<_>>()
                        .join(" ");
                    h.name = Some(pretty);
                }
                // Return type annotation (`-> Mask` / `-> Labels` / `-> np.ndarray`)
                if let Some((_, ret)) = after_paren.split_once("->") {
                    let ret_l = ret.trim_end_matches(':').trim().to_ascii_lowercase();
                    if ret_l.contains("mask") {
                        h.output = PortType::Mask;
                    } else if ret_l.contains("label") {
                        h.output = PortType::Labels;
                    }
                }
                // Parse each parameter in `def fn(image: np.ndarray, sigma: float = 3.0, ...)`
                for raw_arg in params_str.split(',') {
                    let arg = raw_arg.trim();
                    if arg.is_empty() || arg == "*" || arg == "/" || arg.starts_with('*') {
                        continue;
                    }
                    let (lhs, default_str) = match arg.split_once('=') {
                        Some((l, r)) => (l.trim(), Some(r.trim())),
                        None => (arg, None),
                    };
                    let (arg_name, ty_str) = match lhs.split_once(':') {
                        Some((n, t)) => (n.trim(), Some(t.trim().to_ascii_lowercase())),
                        None => (lhs, None),
                    };
                    if arg_name.is_empty() {
                        continue;
                    }
                    if let Some(def_s) = default_str
                        && let Ok(val) = def_s.parse::<f64>()
                    {
                        if !h.params.iter().any(|p| p.name == arg_name) {
                            h.params.push(ScriptParam { name: arg_name.to_string(), value: val });
                        }
                        continue;
                    }
                    let ty = ty_str.as_deref().unwrap_or("");
                    let is_scalar = ty == "float" || ty == "int" || ty == "bool" || ty == "str";
                    if !is_scalar && !h.inputs.iter().any(|p| p.name == arg_name) {
                        let port = if ty.contains("mask") || arg_name.contains("mask") {
                            PortType::Mask
                        } else if ty.contains("label") || arg_name.contains("label") {
                            PortType::Labels
                        } else {
                            PortType::Image
                        };
                        h.inputs.push(ScriptPort { name: arg_name.to_string(), port });
                    }
                }
                // Optional first docstring line as description
                if h.description.is_none() && k + 1 < lines.len() {
                    let doc_line = lines[k + 1].trim();
                    if let Some(inner) = doc_line.strip_prefix("\"\"\"").or_else(|| doc_line.strip_prefix("'''")) {
                        let clean = inner.trim_end_matches("\"\"\"").trim_end_matches("'''").trim();
                        if !clean.is_empty() {
                            h.description = Some(clean.to_string());
                        }
                    }
                }
            }
            break;
        }
        i += 1;
    }
}

/// Extracts Python package dependencies declared via PEP 723 inline script metadata
/// (`# /// script` ... `dependencies = ["scipy", "scikit-image"]`) or `# lucem: pip <pkg>`.
pub fn read_python_deps(text: &str) -> Vec<String> {
    let mut deps = Vec::new();
    let mut in_pep723 = false;
    let mut in_deps = false;
    for line in text.lines() {
        let trimmed = line.trim_start();
        if let Some(after) = trimmed.strip_prefix('#').map(str::trim) {
            if after == "/// script" {
                in_pep723 = true;
                continue;
            }
            if after == "///" && in_pep723 {
                in_pep723 = false;
                in_deps = false;
                continue;
            }
            if let Some(pkg) = after.strip_prefix("lucem:").map(str::trim).and_then(|r| r.strip_prefix("pip ")) {
                let pkg = unquote(pkg);
                if !pkg.is_empty() {
                    deps.push(pkg);
                }
                continue;
            }
            if in_pep723 {
                if after.starts_with("dependencies") && after.contains('[') {
                    in_deps = true;
                }
                if in_deps {
                    // Collect quoted strings inside `[...]`
                    let mut rest = after;
                    while let Some(start) = rest.find('"') {
                        let tail = &rest[start + 1..];
                        let Some(end) = tail.find('"') else { break };
                        let pkg = tail[..end].trim();
                        if !pkg.is_empty() && pkg != "dependencies" {
                            deps.push(pkg.to_string());
                        }
                        rest = &tail[end + 1..];
                    }
                    if after.contains(']') {
                        in_deps = false;
                    }
                }
            }
        }
    }
    deps.sort();
    deps.dedup();
    deps
}

/// A drop-in community or user script op discovered in a plugin `ops/` folder.
#[derive(Debug, Clone)]
pub struct DiscoveredScript {
    pub path: PathBuf,
    pub name: String,
    pub family: String,
    pub description: String,
    pub header: Header,
}

/// Folders scanned for drop-in script ops (`$LUCEM_PLUGINS/ops` and `<config>/lucem/plugins/ops`).
pub fn plugin_ops_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dirs) = std::env::var("LUCEM_PLUGINS") {
        for p in std::env::split_paths(&env_dirs) {
            dirs.push(p.join("ops"));
        }
    }
    if let Some(cfg) = crate::data::prefs::Prefs::dir() {
        dirs.push(cfg.join("plugins").join("ops"));
    }
    dirs
}

/// Scans [`plugin_ops_dirs`] for `.py` and `.rs` files with valid `lucem:` headers.
pub fn discover_plugin_ops() -> Vec<DiscoveredScript> {
    let mut found = Vec::new();
    for dir in plugin_ops_dirs() {
        let Ok(entries) = std::fs::read_dir(&dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if Language::of(&path).is_none() {
                continue;
            }
            let Ok(text) = std::fs::read_to_string(&path) else { continue };
            let Ok(header) = read_header(&text) else { continue };
            let fallback = path.file_stem().map_or_else(|| "Script".to_string(), |s| s.to_string_lossy().into_owned());
            let name = header.name.clone().unwrap_or(fallback);
            let family = header.family.clone().unwrap_or_else(|| "Plugin".to_string());
            let description = header.description.clone().unwrap_or_default();
            found.push(DiscoveredScript { path, name, family, description, header });
        }
    }
    found.sort_by(|a, b| a.family.cmp(&b.family).then_with(|| a.name.cmp(&b.name)));
    found
}
