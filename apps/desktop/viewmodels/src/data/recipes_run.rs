//! Example 03 of kitchen's standard in the app: a pipeline becomes a button.
//!
//! 1. **Save** the open pipeline as a recipe ([`Store::save_as_recipe`]): the selected node's
//!    result is what it gives; the parameters named are exposed, the rest fixed. It is the op
//!    `recipe:<name>` of the project's runtime (`.lucem/recipes/`).
//! 2. **Pin** it ([`Store::pin_recipe`]): it is listed in Explore's Analyze menu (each person's
//!    choice, kept in the preferences), and found by the search and the agent (`recipe.run`).
//! 3. **Press** it ([`Store::run_recipe`]): the project's runtime runs it on the shown image, in
//!    tiles, on a compute worker; the run is recorded in `.lucem/`.
//! 4. **Shown by type**: labels come back as objects on the image (the canvas draws them, Analyze
//!    lists them with their measurements); nothing here knows the recipe.
//!
//! The runtime, the run and reading its results back all happen off the UI thread. Desktop only:
//! a page reaches a server's runtime instead.

use std::collections::BTreeMap;
use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::{AppContext as _, Context};
use kitchen_client::{Answer, Caller, Request, Runtime as _, Source, Target};
use kitchen_contract::{Format, ParamValue, RunStatus};
use lucem::objects::{HistObject, ObjectKind};
use lucem_runtime::recipes::{Exposed, Recipe};

use crate::data::store::Store;
use crate::domain::project::ProjectDoc;

/// The longest side of the level a recipe's objects are read back at (their outlines are
/// traced there, in level-0 coordinates).
const OBJECTS_SIDE: usize = 8192;

/// The project's runtime, made on first use (its folder: the project's).
pub type ProjectRuntime = Arc<kitchen_client::Local>;

fn caller() -> Caller {
    Caller::new(whoami(), "lucem app")
}

fn whoami() -> String {
    std::env::var("USER").or_else(|_| std::env::var("USERNAME")).unwrap_or_else(|_| "me".into())
}

impl Store {
    /// The project's runtime (made once per project folder), or why there is none.
    pub fn project_runtime(&mut self) -> Result<ProjectRuntime, String> {
        let folder = self.folder().ok_or("Save the project first: its recipes and runs are kept in its folder")?;
        if let Some((f, rt)) = &self.runtime
            && *f == folder
        {
            return Ok(rt.clone());
        }
        // The app's device (Settings → Compute), not the environment's: a recipe and a model
        // run on the backend the rest of the app uses (the one chosen, while it starts)
        let chosen = self
            .prefs
            .runtime
            .as_deref()
            .and_then(|r| lucem_core::ComputeTarget::parse(r).ok())
            .filter(|t| t.is_usable());
        let target = match (&self.device, chosen) {
            (Some(d), _) => d.target,
            (None, Some(t)) => t,
            (None, None) => lucem_core::ComputeTarget::from_env().map_err(|e| e.to_string())?,
        };
        let (rt, problems) = lucem_runtime::local(&folder, target, 1).map_err(|e| e.to_string())?;
        for p in problems {
            tracing::warn!("left out of the project's ops: {p}");
        }
        let rt = Arc::new(rt);
        self.runtime = Some((folder, rt.clone()));
        Ok(rt)
    }

    /// The recipes saved in the project.
    pub fn recipes(&self) -> Vec<Recipe> {
        self.folder().map(|f| lucem_runtime::recipes::recipes(&f).0).unwrap_or_default()
    }

    /// Saves the open pipeline as recipe `name`: what the selected node gives, on the shown
    /// image's channels; `expose` (`node.param`) are its parameters, named after the param.
    pub fn save_as_recipe(
        &mut self,
        name: &str,
        title: Option<String>,
        expose: &[String],
        cx: &mut Context<Self>,
    ) -> Result<String, String> {
        let image = self.doc.active_image.clone().ok_or("Open an image first")?;
        let target = self.sel.node.clone().ok_or("Select the node whose result the recipe gives (Pipeline)")?;
        let spec = crate::data::results::spec_for(&self.doc, &image, &target)?;
        let (pipeline, settings) = lucem_operations::contract::from_spec(&spec).map_err(|e| e.to_string())?;
        let exposed = expose
            .iter()
            .map(|e| {
                let (node, param) =
                    e.split_once('.').ok_or_else(|| format!("{e:?}: name a node's parameter as node.param"))?;
                Ok(Exposed { name: param.to_string(), node: node.to_string(), param: param.to_string() })
            })
            .collect::<Result<Vec<_>, String>>()?;
        let recipe = Recipe {
            name: name.to_string(),
            title: title.unwrap_or_else(|| name.replace('_', " ")),
            summary: format!("Saved from {} in {}", target, self.doc.name),
            pipeline,
            exposed,
            channels: settings.channels,
        };
        let rt = self.project_runtime()?;
        let folder = self.folder().ok_or("no project folder")?;
        let spec = lucem_runtime::save_recipe(&rt, &folder, &recipe)?;
        self.set_status(format!("Saved recipe {} ({})", recipe.title, spec.id), cx);
        Ok(spec.id)
    }

    /// Pins recipe `name` to Explore (or unpins it); each person's choice.
    pub fn pin_recipe(&mut self, name: &str, cx: &mut Context<Self>) -> bool {
        let pinned = if let Some(i) = self.prefs.pinned_recipes.iter().position(|p| p == name) {
            self.prefs.pinned_recipes.remove(i);
            false
        } else {
            self.prefs.pinned_recipes.push(name.to_string());
            true
        };
        self.save_prefs();
        cx.notify();
        pinned
    }

    /// Runs recipe `name` with `params` on the shown image through the project's runtime;
    /// its labels come back as the image's objects. Returns at once: the run goes on a worker.
    pub fn run_recipe(
        &mut self,
        name: &str,
        params: BTreeMap<String, ParamValue>,
        cx: &mut Context<Self>,
    ) -> Result<(), String> {
        let image = self.doc.active_image.clone().ok_or("Open an image first")?;
        let img = self.doc.image(&image).ok_or("no image")?;
        let (path, image_name) = (ProjectDoc::resolve(&img.path, self.folder().as_deref()), img.name.clone());
        let rt = self.project_runtime()?;
        let pyramid = self.active_pyramid().cloned().ok_or("the image is not open yet")?;
        // The finest level whose longer side fits: objects are traced there
        let level = (0..pyramid.levels.len())
            .find(|&l| pyramid.levels[l].width.max(pyramid.levels[l].height) <= OBJECTS_SIDE)
            .unwrap_or(pyramid.coarsest());
        let op = format!("{}:{name}", lucem_runtime::recipes::NAMESPACE);
        self.set_status(format!("Running {name} on {image_name}…"), cx);
        let name = name.to_string();
        let task = cx.background_spawn(async move { run_and_read(&rt, &op, params, path, level) });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |s, cx| {
                match result {
                    Ok((objects, run)) => {
                        let n = objects.len();
                        s.objects.cells.insert(image.clone(), std::sync::Arc::new(objects));
                        s.objects.rev = s.objects.rev.wrapping_add(1);
                        s.objects_persist(vec![image], cx);
                        s.set_status(format!("{n} object(s) from {name} (run {run})"), cx);
                    }
                    Err(e) => s.set_status(format!("{name}: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
        Ok(())
    }
}

/// Runs `op` on the image at `path` (level `level`) and waits; its first labels output as
/// objects (outlines in level-0 pixels, measurements from its table), and the run's id.
fn run_and_read(
    rt: &ProjectRuntime,
    op: &str,
    params: BTreeMap<String, ParamValue>,
    path: PathBuf,
    level: usize,
) -> Result<(Vec<HistObject>, String), String> {
    let me = caller();
    let format = Format::parse(if path.is_dir() { "ome-zarr" } else { "image" }).map_err(|e| e.to_string())?;
    let spec = rt
        .ops(&me, Default::default())
        .map_err(|e| e.to_string())?
        .into_iter()
        .find(|o| o.id == op)
        .ok_or_else(|| format!("no op {op}"))?;
    let filling: BTreeMap<String, Source> = spec
        .inputs
        .iter()
        .map(|p| (p.name.clone(), Source::Path { path: path.clone(), ty: p.ty.clone(), format: format.clone() }))
        .collect();
    let mut options = BTreeMap::new();
    options.insert("level".to_string(), serde_json::json!(level));
    let request = Request::Run { target: Target::Op { op: op.to_string(), params }, fillings: vec![filling], options };
    let run = match rt.call(&me, request).map_err(|e| e.to_string())? {
        Answer::Started { runs, .. } => runs.into_iter().next().ok_or("no run started")?,
        other => return Err(format!("the runtime answered {other:?}")),
    };
    let record = rt.wait(&me, &run).map_err(|e| e.to_string())?;
    if let RunStatus::Failed { why } = &record.status {
        return Err(why.clone());
    }
    let labels_port = spec.outputs.iter().find(|p| p.ty.as_str() == "labels").ok_or("it gives no labels")?;
    let labels_id = record.outputs.get(&labels_port.name).ok_or("no labels were kept")?;
    let labels_path = rt.store().result(labels_id).map_err(|e| e.to_string())?.path;
    let table = record
        .outputs
        .get(&format!("{}.objects", labels_port.name))
        .and_then(|id| rt.read(&me, id).ok())
        .and_then(|b| String::from_utf8(b).ok());
    let labels = lucem::io::Pyramid::open(&labels_path).map_err(|e| e.to_string())?;
    let l = labels.levels[0].clone();
    let ids: Vec<u32> = labels
        .read_region_at(0, 0, 0, 0, 0, l.width, l.height)
        .map_err(|e| e.to_string())?
        .into_iter()
        .map(|v| v.max(0.0) as u32)
        .collect();
    let ds = l.downsample.max(1.0) * pyramid_downsample(&path, level);
    let measured = table.map(|t| rows_by_label(&t)).unwrap_or_default();
    let objects = lucem::objects::polygon::trace_labels(&ids, l.width, l.height, [0.0, 0.0], ds)
        .into_iter()
        .map(|(id, outline)| {
            let mut o = HistObject::new(id, ObjectKind::Detection, outline);
            if let Some(m) = measured.get(&id) {
                o.measurements = m.clone();
            }
            o
        })
        .collect();
    Ok((objects, run))
}

/// Level-0 pixels per pixel of `level` of the image at `path`.
fn pyramid_downsample(path: &std::path::Path, level: usize) -> f64 {
    lucem::io::Pyramid::open(path).ok().and_then(|p| p.levels.get(level).map(|l| l.downsample)).unwrap_or(1.0)
}

/// A CSV with a `label` column as each label's measurements (the other numeric columns).
fn rows_by_label(csv: &str) -> std::collections::HashMap<u32, lucem::objects::Measurements> {
    let mut lines = csv.lines();
    let Some(header) = lines.next() else { return Default::default() };
    let names: Vec<&str> = header.split(',').collect();
    let Some(at) = names.iter().position(|n| *n == "label") else { return Default::default() };
    lines
        .filter_map(|line| {
            let cells: Vec<&str> = line.split(',').collect();
            let id = cells.get(at)?.parse::<f64>().ok()? as u32;
            let m = names
                .iter()
                .zip(&cells)
                .filter(|(n, _)| **n != "label")
                .filter_map(|(n, v)| Some((n.to_string(), v.parse::<f64>().ok()?)))
                .collect();
            Some((id, m))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    #[test]
    fn measurements_are_read_by_label() {
        let m = super::rows_by_label("label,area,mean_intensity\n3,12,0.5\n7,40,\n");
        assert_eq!(m[&3]["area"], 12.0);
        assert_eq!(m[&7].get("mean_intensity"), None, "an empty cell is no value");
        assert!(super::rows_by_label("area\n1\n").is_empty(), "no label column: nothing to join");
    }
}
