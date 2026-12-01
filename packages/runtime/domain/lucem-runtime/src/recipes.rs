//! Recipes (example 03 of kitchen's standard): a pipeline saved as one op. Some of its nodes'
//! parameters are exposed (a threshold, a minimum area), the rest fixed; from outside it is an op
//! like any other (`recipe:cell_detect`), versioned by the hash of its pipeline, so a result made
//! by an earlier version is never taken for its own.
//!
//! Saved as `.lucem/recipes/<name>.json`; the runner expands a recipe into its pipeline with the
//! parameters given ([`Recipe::pipeline_with`]).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kitchen_contract::{Catalog, ContentId, OpSource, OpSpec, ParamValue, PortSpec};
use kitchen_engine::Graph;
use serde::{Deserialize, Serialize};

/// The namespace of recipes' op ids (`recipe:cell_detect`).
pub const NAMESPACE: &str = "recipe";

/// A parameter of a node the recipe lets its caller set.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Exposed {
    /// Its name on the recipe (`threshold`).
    pub name: String,
    /// The node it sets.
    pub node: String,
    /// The node's parameter.
    pub param: String,
}

/// A pipeline saved as an op.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Recipe {
    /// Its name: letters, digits and `_` (`cell_detect`); its op is `recipe:<name>`.
    pub name: String,
    /// For people.
    pub title: String,
    #[serde(default)]
    pub summary: String,
    /// The pipeline it runs.
    pub pipeline: Graph,
    /// What its caller may set.
    #[serde(default)]
    pub exposed: Vec<Exposed>,
    /// Source name → the image channel it read where it was made (a run's `channels` option
    /// overrides it).
    #[serde(default)]
    pub channels: BTreeMap<String, usize>,
}

/// The folder of `folder`'s recipes: `.lucem/recipes/`.
pub fn dir(folder: &Path) -> PathBuf {
    folder.join(".lucem").join("recipes")
}

impl Recipe {
    /// Its op id (`recipe:cell_detect`).
    pub fn op_id(&self) -> String {
        format!("{NAMESPACE}:{}", self.name)
    }

    /// `sha256:<hex>` of its pipeline and what it exposes: its version.
    pub fn hash(&self) -> String {
        let v = serde_json::json!({ "pipeline": self.pipeline, "exposed": self.exposed });
        ContentId::of_json(&v).as_str().to_string()
    }

    /// Its description as an op, from `catalog` (its nodes' ops): the pipeline's sources are its
    /// inputs, its outputs its outputs, its exposed parameters its parameters (their defaults the
    /// pipeline's values).
    pub fn spec(&self, catalog: &Catalog) -> Result<OpSpec, String> {
        let plan =
            self.pipeline.check(catalog).map_err(|p| p.iter().map(|p| p.to_string()).collect::<Vec<_>>().join("; "))?;
        let mut s = OpSpec::new(self.op_id(), self.title.clone()).family("Recipes").summary(self.summary.clone());
        for (name, ty) in &self.pipeline.sources {
            s = s.input(PortSpec::new(name.clone(), ty.as_str()));
        }
        for (name, e) in &self.pipeline.outputs {
            let ty = match &e.port {
                None => self.pipeline.sources.get(&e.node).cloned(),
                Some(p) => self
                    .pipeline
                    .nodes
                    .get(&e.node)
                    .and_then(|n| catalog.get(&n.op))
                    .and_then(|o| o.output_port(p))
                    .map(|p| p.ty.clone()),
            }
            .ok_or_else(|| format!("output {name}: no type"))?;
            s = s.output(PortSpec::new(name.clone(), ty.as_str()));
        }
        for x in &self.exposed {
            let node = self.pipeline.nodes.get(&x.node).ok_or_else(|| format!("{}: no node {}", x.name, x.node))?;
            let op = catalog.get(&node.op).ok_or_else(|| format!("{}: no op {}", x.name, node.op))?;
            let mut p = op
                .params
                .iter()
                .find(|p| p.name == x.param)
                .cloned()
                .ok_or_else(|| format!("{}: {} has no parameter {}", x.name, node.op, x.param))?;
            p.name = x.name.clone();
            if let Some(v) = plan.params.get(&x.node).and_then(|m| m.get(&x.param)) {
                p.default = v.clone();
            }
            s = s.param(p);
        }
        s.source = OpSource::Recipe { hash: self.hash() };
        s.margin = plan.margin;
        Ok(s)
    }

    /// Its pipeline with `params` (by exposed name) set on their nodes.
    pub fn pipeline_with(&self, params: &BTreeMap<String, ParamValue>) -> Result<Graph, String> {
        let mut g = self.pipeline.clone();
        for (name, v) in params {
            let x = self
                .exposed
                .iter()
                .find(|x| &x.name == name)
                .ok_or_else(|| format!("{}: no parameter {name}", self.op_id()))?;
            let node = g.nodes.get_mut(&x.node).ok_or_else(|| format!("{name}: no node {}", x.node))?;
            node.params.insert(x.param.clone(), v.clone());
        }
        Ok(g)
    }

    /// Writes it to `folder`'s recipes (replacing one of its name).
    pub fn save(&self, folder: &Path) -> Result<PathBuf, String> {
        if self.name.is_empty() || !self.name.chars().all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
        {
            return Err(format!("{:?}: a recipe's name is lowercase letters, digits and _", self.name));
        }
        let dir = dir(folder);
        std::fs::create_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let path = dir.join(format!("{}.json", self.name));
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(path)
    }
}

/// The recipes saved in `folder` (sorted by name), and what did not read.
pub fn recipes(folder: &Path) -> (Vec<Recipe>, Vec<String>) {
    let Ok(entries) = std::fs::read_dir(dir(folder)) else { return (Vec::new(), Vec::new()) };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "json"))
        .collect();
    paths.sort();
    let (mut out, mut problems) = (Vec::new(), Vec::new());
    for p in paths {
        match std::fs::read_to_string(&p)
            .map_err(|e| e.to_string())
            .and_then(|t| serde_json::from_str::<Recipe>(&t).map_err(|e| e.to_string()))
        {
            Ok(r) => out.push(r),
            Err(e) => problems.push(format!("{}: {e}", p.display())),
        }
    }
    (out, problems)
}
