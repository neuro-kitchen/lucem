//! Browser-side client for lucem's own server calls (what `lucem runtime --web` answered at
//! `/api/*`), now `app.call server.*` through the page's link to `lucem runtime --web`.
//!
//! Only used on `wasm32` when connected to a `lucem runtime` host (`!crate::data::remote::runs_alone()`).

#[cfg(target_family = "wasm")]
use serde::{Deserialize, Serialize};

#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerPluginOp {
    pub name: String,
    pub family: String,
    pub description: String,
    pub halo: usize,
    pub path: String,
    pub lang: String,
}

#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerPythonInfo {
    pub configured: Option<String>,
    pub executable: String,
    pub version: Option<String>,
}

#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerToolVer {
    pub version: Option<String>,
}

#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerEnvInfo {
    pub python: ServerPythonInfo,
    pub uv: ServerToolVer,
    pub rust: ServerToolVer,
    pub plugins_dir: String,
    pub scripts_dir: String,
    pub plugin_ops: Vec<ServerPluginOp>,
}

#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerTableSummary {
    pub name: String,
    pub format: String,
    pub bytes: u64,
}

#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerTableData {
    pub name: String,
    pub columns: Vec<String>,
    pub rows: Vec<Vec<String>>,
    pub total_rows: usize,
}

/// Calls lucem's runtime for `url` (`/api/<a>/<b>?k=v`, the names `lucem runtime --web` used): the
/// page's link, `app.call server.<a>.<b>`, the query and `body` as the call's JSON.
#[cfg(target_family = "wasm")]
async fn fetch_json(url: &str, _method: &str, body: Option<String>) -> Result<serde_json::Value, String> {
    if crate::data::remote::runs_alone() {
        return Err("standalone browser mode (no lucem runtime behind the page)".into());
    }
    let link = crate::data::remote::page_link().ok_or("the page is not connected to its runtime")?;
    let (path, query) = url.split_once('?').unwrap_or((url, ""));
    let method = path.trim_start_matches("/api/").replace('/', ".");
    let mut args: serde_json::Map<String, serde_json::Value> = match body {
        Some(b) => serde_json::from_str(&b).map_err(|e| e.to_string())?,
        None => serde_json::Map::new(),
    };
    for pair in query.split('&').filter(|p| !p.is_empty()) {
        if let Some((k, v)) = pair.split_once('=') {
            let v = js_sys::decode_uri_component(v).ok().and_then(|v| v.as_string()).unwrap_or_else(|| v.to_string());
            args.insert(k.to_string(), serde_json::Value::String(v));
        }
    }
    link.plugin_call("server", &method, &serde_json::Value::Object(args)).await
}

#[cfg(target_family = "wasm")]
pub async fn fetch_env() -> Result<ServerEnvInfo, String> {
    let v = fetch_json("/api/env", "GET", None).await?;
    serde_json::from_value(v).map_err(|e| e.to_string())
}

#[cfg(target_family = "wasm")]
pub async fn set_server_python(path: Option<String>) -> Result<ServerEnvInfo, String> {
    let body = serde_json::json!({ "path": path }).to_string();
    let v = fetch_json("/api/env/python", "POST", Some(body)).await?;
    serde_json::from_value(v).map_err(|e| e.to_string())
}

#[cfg(target_family = "wasm")]
pub async fn new_server_script(lang: &str) -> Result<(String, String), String> {
    let body = serde_json::json!({ "lang": lang }).to_string();
    let v = fetch_json("/api/scripts/new", "POST", Some(body)).await?;
    let path = v.get("path").and_then(|s| s.as_str()).ok_or("missing path")?.to_string();
    let content = v.get("content").and_then(|s| s.as_str()).unwrap_or("").to_string();
    Ok((path, content))
}

#[cfg(target_family = "wasm")]
pub async fn read_server_script(path: &str) -> Result<String, String> {
    let encoded = js_sys::encode_uri_component(path).as_string().unwrap_or_else(|| path.to_string());
    let v = fetch_json(&format!("/api/scripts/read?path={encoded}"), "GET", None).await?;
    Ok(v.get("content").and_then(|s| s.as_str()).unwrap_or("").to_string())
}

#[cfg(target_family = "wasm")]
pub async fn write_server_script(path: &str, content: &str) -> Result<(), String> {
    let body = serde_json::json!({ "path": path, "content": content }).to_string();
    let _ = fetch_json("/api/scripts/write", "POST", Some(body)).await?;
    Ok(())
}

#[cfg(target_family = "wasm")]
pub async fn check_server_script(lang: &str, content: &str) -> Result<Vec<(usize, String)>, String> {
    let body = serde_json::json!({ "lang": lang, "content": content }).to_string();
    let v = fetch_json("/api/scripts/check", "POST", Some(body)).await?;
    let mut out = Vec::new();
    if let Some(arr) = v.get("diagnostics").and_then(|d| d.as_array()) {
        for item in arr {
            let line = item.get("line").and_then(|l| l.as_u64()).unwrap_or(1) as usize;
            let msg = item.get("message").and_then(|m| m.as_str()).unwrap_or("syntax error").to_string();
            out.push((line, msg));
        }
    }
    Ok(out)
}

#[cfg(target_family = "wasm")]
pub async fn list_server_tables() -> Result<Vec<ServerTableSummary>, String> {
    let v = fetch_json("/api/analyze/tables", "GET", None).await?;
    let list = v.get("tables").cloned().unwrap_or(serde_json::Value::Array(vec![]));
    serde_json::from_value(list).map_err(|e| e.to_string())
}

#[cfg(target_family = "wasm")]
pub async fn fetch_server_table(name: &str) -> Result<ServerTableData, String> {
    let encoded = js_sys::encode_uri_component(name).as_string().unwrap_or_else(|| name.to_string());
    let v = fetch_json(&format!("/api/analyze/table?name={encoded}"), "GET", None).await?;
    serde_json::from_value(v).map_err(|e| e.to_string())
}

#[cfg(target_family = "wasm")]
pub async fn fetch_ml_plugins() -> Result<(Vec<lucem_ml::PluginInfo>, Vec<String>), String> {
    let v = fetch_json("/api/ml/plugins", "GET", None).await?;
    let plugins = serde_json::from_value(v.get("plugins").cloned().unwrap_or_default()).map_err(|e| e.to_string())?;
    let problems = serde_json::from_value(v.get("problems").cloned().unwrap_or_default()).unwrap_or_default();
    Ok((plugins, problems))
}

#[cfg(target_family = "wasm")]
pub async fn install_server_model(program: &str, model: &str) -> Result<(), String> {
    let body = serde_json::json!({ "program": program, "model": model }).to_string();
    fetch_json("/api/ml/install", "POST", Some(body)).await.map(|_| ())
}

#[cfg(target_family = "wasm")]
pub async fn save_server_recipe(recipe: &crate::data::recipes::Recipe) -> Result<String, String> {
    let body = serde_json::to_string(recipe).map_err(|e| e.to_string())?;
    let v = fetch_json("/api/recipes/save", "POST", Some(body)).await?;
    Ok(v.get("path").and_then(|s| s.as_str()).unwrap_or("saved").to_string())
}

/// A compute backend of the server's build (`app.call server.compute`).
#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerBackend {
    pub name: String,
    pub label: String,
    pub usable: bool,
    pub reason: Option<String>,
}

/// The server's compute: the backend in use and those of its build.
#[cfg(target_family = "wasm")]
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServerCompute {
    pub current: String,
    pub label: String,
    pub backends: Vec<ServerBackend>,
}

#[cfg(target_family = "wasm")]
pub async fn fetch_server_compute() -> Result<ServerCompute, String> {
    let v = fetch_json("/api/compute", "GET", None).await?;
    serde_json::from_value(v).map_err(|e| e.to_string())
}

/// Switches the server to backend `name` (its runs, previews and model plugins from the next
/// one on); what it computes on after.
#[cfg(target_family = "wasm")]
pub async fn set_server_compute(name: &str) -> Result<ServerCompute, String> {
    let body = serde_json::json!({ "backend": name }).to_string();
    let v = fetch_json("/api/compute/set", "POST", Some(body)).await?;
    serde_json::from_value(v).map_err(|e| e.to_string())
}
