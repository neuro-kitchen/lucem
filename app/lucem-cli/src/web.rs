//! What `lucem serve --web` adds for browser pages, until the page reaches the runtime instead
//! (`lucem runtime`): lucem's previews ([`lucem_runtime::tiles`]) as lucem-stream's tile processor,
//! and whole-image runs as jobs.

use std::sync::Arc;

use lucem_operations::PipelineSpec;
use lucem_runtime::tiles::PipelineTiles;
use lucem_stream::engine::TileProcessor;

/// lucem's previews as lucem-stream's tile processor.
pub struct Tiles(pub Arc<PipelineTiles>);

impl TileProcessor for Tiles {
    fn tile(&self, image: &lucem_io::Pyramid, spec_json: &str, level: usize, z: usize, tx: usize, ty: usize) -> Result<(usize, usize, Vec<f32>), String> {
        self.0.tile(image, spec_json, level, z, tx, ty)
    }
}

/// Whole-image pipeline runs, as jobs a page (or a computer) starts and follows: the server's
/// `pipeline` plugin. `run {path, output, spec}` starts one (writing under the data folder, for a
/// client that may write) and answers `{job}`; `job {job}` answers its progress or its end.
#[derive(Default)]
pub struct PipelinePlugin {
    jobs: std::sync::Mutex<Vec<Job>>,
}

struct Job {
    who: String,
    done: Arc<std::sync::atomic::AtomicUsize>,
    total: Arc<std::sync::atomic::AtomicUsize>,
    result: Arc<std::sync::Mutex<Option<Result<serde_json::Value, String>>>>,
}

impl lucem_stream::plugin::ServerPlugin for PipelinePlugin {
    fn id(&self) -> &'static str {
        "pipeline"
    }

    fn call(&self, method: &str, body: serde_json::Value, context: &lucem_stream::plugin::PluginContext) -> Result<serde_json::Value, String> {
        use std::sync::atomic::Ordering;
        let text = |key: &str| body.get(key).and_then(|v| v.as_str()).map(str::to_string).ok_or_else(|| format!("{method}: {key} is missing"));
        match method {
            "run" => {
                if !context.may_write {
                    return Err("this client may read only: a run writes its result".into());
                }
                let image = context.resolve(&text("path")?)?;
                let output = context.resolve(&text("output")?)?;
                let spec: PipelineSpec = serde_json::from_value(body.get("spec").cloned().ok_or("run: spec is missing")?).map_err(|e| format!("run: the spec: {e}"))?;
                let target = lucem_mcp::work::target(None)?;
                let (done, total) = (Arc::new(std::sync::atomic::AtomicUsize::new(0)), Arc::new(std::sync::atomic::AtomicUsize::new(0)));
                let result = Arc::new(std::sync::Mutex::new(None));
                let (d, t, r) = (done.clone(), total.clone(), result.clone());
                let progress: Arc<dyn Fn(usize, usize) + Send + Sync> = Arc::new(move |a, b| {
                    d.store(a, Ordering::Relaxed);
                    t.store(b, Ordering::Relaxed);
                });
                std::thread::Builder::new()
                    .name("lucem-operations-job".into())
                    .spawn(move || {
                        let out = lucem_mcp::work::run_pipeline(&target, &spec, &image, &output, None, Some(progress)).map(|done| serde_json::to_value(done).unwrap_or_default());
                        *r.lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
                    })
                    .map_err(|e| e.to_string())?;
                let mut jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                jobs.push(Job { who: context.peer.clone(), done, total, result });
                Ok(serde_json::json!({ "job": jobs.len() - 1 }))
            }
            "job" => {
                let id = body.get("job").and_then(|v| v.as_u64()).ok_or("job: which job?")? as usize;
                let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
                // A client follows only its own jobs
                let job = jobs.get(id).filter(|j| j.who == context.peer).ok_or_else(|| format!("no job {id}"))?;
                let result = job.result.lock().unwrap_or_else(|e| e.into_inner()).clone();
                Ok(match result {
                    None => serde_json::json!({ "running": true, "done": job.done.load(Ordering::Relaxed), "total": job.total.load(Ordering::Relaxed) }),
                    Some(Ok(v)) => serde_json::json!({ "running": false, "result": v }),
                    Some(Err(e)) => serde_json::json!({ "running": false, "error": e }),
                })
            }
            other => Err(format!("the pipeline plugin has no method {other:?}")),
        }
    }
}
