//! The histology steps as the neuro-kitchen contract describes ops: `hist:tissue`, `hist:cells`,
//! `hist:classify_objects`, `hist:intensity`, `hist:pixel_classes`, `hist:superpixels`,
//! `hist:density`, `hist:export`. Their descriptions are what an agent, a menu and a pipeline
//! check read; a step still runs through [`crate::engine::apply`] on an image's analysis (it walks
//! the slide its own way, in [`lucem_hist::slide`]).
//!
//! A step's parameters are its recorded JSON flattened one level: a setting's scalar fields
//! become parameters (`detection__threshold`: contract names are letters, digits and `_`), anything else (a trained classifier, the stains, the
//! regions) one text parameter holding its JSON. [`action_of`] reads them back, so a step and its
//! parameters never disagree.

use std::collections::BTreeMap;

use kitchen_engine::{Catalog, OpSpec, ParamSpec, ParamValue, PortSpec, PortType};
use serde_json::{Map, Value as Json, json};

use crate::session::Action;

/// The namespace of the steps' ids (`hist:cells`).
pub const NAMESPACE: &str = "hist";

/// The types the steps read and give, besides lucem's `image`: regions (outlines), objects (cells,
/// tiles with their measurements), a class per pixel, a density map, and what was written.
pub const TYPES: [&str; 6] = ["image", "regions", "objects", "class_map", "density", "files"];

/// One step: its tag, title, family, line, ports and a recorded example (its defaults).
struct Step {
    tag: &'static str,
    title: &'static str,
    family: &'static str,
    summary: &'static str,
    inputs: &'static [(&'static str, &'static str, bool)],
    output: (&'static str, &'static str),
    effects: bool,
}

const STEPS: [Step; 8] = [
    Step {
        tag: "tissue",
        title: "Find tissue",
        family: "Histology",
        summary: "Tissue regions on a low-resolution image: smoothed threshold, small pieces and holes removed",
        inputs: &[("image", "image", false)],
        output: ("regions", "regions"),
        effects: false,
    },
    Step {
        tag: "cells",
        title: "Find cells",
        family: "Histology",
        summary: "Nuclei found and split, cells expanded and measured per compartment and channel, tile by tile",
        inputs: &[("image", "image", false), ("within", "regions", true)],
        output: ("cells", "objects"),
        effects: false,
    },
    Step {
        tag: "classify_objects",
        title: "Classify",
        family: "Histology",
        summary: "Cells or tiles classed by a trained classifier",
        inputs: &[("objects", "objects", false)],
        output: ("objects", "objects"),
        effects: false,
    },
    Step {
        tag: "intensity",
        title: "Intensity classes",
        family: "Histology",
        summary: "Negative, 1+, 2+, 3+ from one measurement; Positive % and H-score",
        inputs: &[("objects", "objects", false)],
        output: ("objects", "objects"),
        effects: false,
    },
    Step {
        tag: "pixel_classes",
        title: "Class pixels",
        family: "Histology",
        summary: "Every pixel classed by a trained pixel classifier; areas per class",
        inputs: &[("image", "image", false), ("within", "regions", true)],
        output: ("classes", "class_map"),
        effects: false,
    },
    Step {
        tag: "superpixels",
        title: "Superpixels",
        family: "Histology",
        summary: "SLIC superpixels as tile objects with their measurements",
        inputs: &[("image", "image", false), ("within", "regions", true)],
        output: ("tiles", "objects"),
        effects: false,
    },
    Step {
        tag: "density",
        title: "Density map",
        family: "Histology",
        summary: "Objects (of a class, or positive) within a radius, as a map",
        inputs: &[("objects", "objects", false)],
        output: ("density", "density"),
        effects: false,
    },
    Step {
        tag: "export",
        title: "Export",
        family: "Histology",
        summary: "Labels, measurement tables, shapes and provenance written next to the image",
        inputs: &[("objects", "objects", false)],
        output: ("written", "files"),
        effects: true,
    },
];

/// Each step's recorded example: its JSON with the defaults a new step starts from.
fn example(tag: &str) -> Json {
    use lucem_hist::cells::CellDetection;
    use lucem_hist::density::DensitySettings;
    use lucem_hist::superpixel::SuperpixelSettings;
    use lucem_hist::tissue::TissueSettings;
    let action = match tag {
        "tissue" => json!({ "action": "tissue", "settings": TissueSettings::default() }),
        "cells" => json!({
            "action": "cells",
            "within": { "in": "image" },
            "staining": { "staining": "fluorescence", "nuclear": 0 },
            "detection": CellDetection::default(),
            "auto_threshold": false,
            "model": "",
        }),
        "classify_objects" => json!({ "action": "classify_objects", "classifier": "", "tiles": false }),
        "intensity" => json!({
            "action": "intensity",
            "thresholds": { "measurement": "", "thresholds": [0.2, 0.4, 0.6], "filter": "" },
        }),
        "pixel_classes" => {
            json!({ "action": "pixel_classes", "classifier": "", "pixel_um": 2.0, "within": { "in": "image" } })
        }
        "superpixels" => {
            json!({ "action": "superpixels", "within": { "in": "image" }, "settings": SuperpixelSettings::default(), "pixel_um": 2.0 })
        }
        "density" => json!({ "action": "density", "settings": DensitySettings::default() }),
        _ => json!({ "action": tag }),
    };
    action
}

/// The contract id of step `tag` (`hist:cells`).
pub fn op_id(tag: &str) -> String {
    format!("{NAMESPACE}:{tag}")
}

/// A JSON value as a parameter `name` with it as the default; `None` for a nested object (its
/// fields are parameters of their own).
fn param(name: &str, v: &Json) -> ParamSpec {
    match v {
        Json::Bool(b) => ParamSpec::switch(name, *b),
        Json::Number(n) if n.is_u64() || n.is_i64() => ParamSpec::integer(name, n.as_i64().unwrap_or(0)),
        Json::Number(n) => ParamSpec::number(name, n.as_f64().unwrap_or(0.0)),
        Json::String(t) => ParamSpec::text(name, t.clone()),
        Json::Null => ParamSpec::text(name, ""),
        other => ParamSpec::text(name, other.to_string()).hint("JSON"),
    }
}

/// `example`'s fields flattened one level (`detection__threshold`).
fn flatten(example: &Json) -> Vec<(String, Json)> {
    let mut out = Vec::new();
    if let Json::Object(m) = example {
        for (k, v) in m {
            if k == "action" {
                continue;
            }
            match v {
                // A setting with scalar fields: each a parameter. A tagged one (`within`,
                // `staining`) stays whole: its fields depend on its tag.
                Json::Object(inner) if !inner.contains_key("in") && !inner.contains_key("staining") => {
                    for (k2, v2) in inner {
                        out.push((format!("{k}__{k2}"), v2.clone()));
                    }
                }
                _ => out.push((k.clone(), v.clone())),
            }
        }
    }
    out
}

/// Step `tag`'s contract description; `None` for an unknown step.
pub fn spec(tag: &str) -> Option<OpSpec> {
    let step = STEPS.iter().find(|s| s.tag == tag)?;
    let mut s = OpSpec::new(op_id(tag), step.title).family(step.family).summary(step.summary);
    for (name, ty, optional) in step.inputs {
        let p = PortSpec::new(*name, *ty);
        s = s.input(if *optional { p.optional() } else { p });
    }
    s = s.output(PortSpec::new(step.output.0, step.output.1));
    for (name, v) in flatten(&example(tag)) {
        s = s.param(param(&name, &v));
    }
    if step.effects {
        s.effects = true;
    }
    Some(s)
}

/// Every step's description, in the order of an analysis.
pub fn specs() -> Vec<OpSpec> {
    STEPS.iter().filter_map(|s| spec(s.tag)).collect()
}

/// A catalog of the steps, checked against [`TYPES`].
pub fn catalog() -> Result<Catalog, String> {
    let mut c = Catalog::new(TYPES.iter().map(|t| PortType::new(*t)).collect::<Vec<_>>());
    for s in specs() {
        c.add(s)?;
    }
    Ok(c)
}

/// The parameters `action` was recorded with, as its description names them.
pub fn params_of(action: &Action) -> BTreeMap<String, ParamValue> {
    let v = serde_json::to_value(action).unwrap_or(Json::Null);
    let tag = v.get("action").and_then(Json::as_str).unwrap_or_default().to_string();
    let template = flatten(&example(&tag));
    let given: BTreeMap<String, Json> = flatten(&v).into_iter().collect();
    template
        .into_iter()
        .map(|(name, default)| {
            let value = given.get(&name).cloned().unwrap_or(default.clone());
            let p = match (&default, value) {
                (Json::String(_) | Json::Null, Json::String(t)) => ParamValue::Text(t),
                (Json::String(_) | Json::Null, Json::Null) => ParamValue::Text(String::new()),
                (Json::Object(_) | Json::Array(_) | Json::String(_) | Json::Null, other) if !other.is_string() => {
                    ParamValue::Text(other.to_string())
                }
                (_, Json::Bool(b)) => ParamValue::Switch(b),
                (_, Json::Number(n)) if n.is_u64() || n.is_i64() => ParamValue::Integer(n.as_i64().unwrap_or(0)),
                (_, Json::Number(n)) => ParamValue::Number(n.as_f64().unwrap_or(0.0)),
                (_, other) => ParamValue::Text(other.to_string()),
            };
            (name, p)
        })
        .collect()
}

/// The step a node of op `id` with `params` runs.
pub fn action_of(id: &str, params: &BTreeMap<String, ParamValue>) -> Result<Action, String> {
    let tag = id
        .strip_prefix(NAMESPACE)
        .and_then(|t| t.strip_prefix(':'))
        .ok_or_else(|| format!("{id} is not a histology step"))?;
    if !STEPS.iter().any(|s| s.tag == tag) {
        return Err(format!("{id} is not a histology step"));
    }
    let example = example(tag);
    let mut m = Map::new();
    m.insert("action".into(), Json::String(tag.into()));
    for (name, default) in flatten(&example) {
        let given = params.get(&name).map(ParamValue::to_json);
        let value = match (&default, given) {
            (_, None) => default.clone(),
            // A whole setting given as JSON text (a classifier, the stains, the regions)
            (Json::Object(_) | Json::Array(_), Some(Json::String(t))) => {
                serde_json::from_str(&t).map_err(|e| format!("{name}: {e}"))?
            }
            (Json::String(d), Some(Json::String(t))) if d.is_empty() && t.trim_start().starts_with(['{', '[']) => {
                serde_json::from_str(&t).map_err(|e| format!("{name}: {e}"))?
            }
            // An optional setting with no default: empty text is none, else its JSON (a number)
            (Json::Null, Some(Json::String(t))) if t.is_empty() => Json::Null,
            (Json::Null, Some(Json::String(t))) => serde_json::from_str(&t).unwrap_or(Json::String(t)),
            // Whole numbers given as numbers (a slider)
            (Json::Number(d), Some(Json::Number(g))) if (d.is_u64() || d.is_i64()) && !(g.is_u64() || g.is_i64()) => {
                Json::from(g.as_f64().unwrap_or(0.0).round() as i64)
            }
            (_, Some(v)) => v,
        };
        // An empty text for an optional setting is "none"
        let value = match value {
            Json::String(t) if t.is_empty() && matches!(name.as_str(), "model" | "thresholds__filter") => Json::Null,
            v => v,
        };
        match name.split_once("__") {
            Some((outer, inner)) => {
                let o = m.entry(outer.to_string()).or_insert_with(|| Json::Object(Map::new()));
                if let Json::Object(o) = o {
                    o.insert(inner.to_string(), value);
                }
            }
            None => {
                m.insert(name, value);
            }
        }
    }
    serde_json::from_value(Json::Object(m)).map_err(|e| format!("{id}: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_step_is_described_and_checks() {
        let c = catalog().unwrap();
        assert_eq!(specs().len(), STEPS.len());
        for s in specs() {
            assert!(c.get(&s.id).is_some(), "{}", s.id);
        }
        let cells = spec("cells").unwrap();
        assert!(cells.params.iter().any(|p| p.name == "detection__threshold"), "{:?}", cells.params);
        assert!(spec("export").unwrap().effects);
    }

    #[test]
    fn a_step_and_its_parameters_round_trip() {
        for step in STEPS.iter().filter(|s| !matches!(s.tag, "classify_objects" | "pixel_classes")) {
            let id = op_id(step.tag);
            let defaults: BTreeMap<String, ParamValue> =
                spec(step.tag).unwrap().params.iter().map(|p| (p.name.clone(), p.default.clone())).collect();
            let action = action_of(&id, &defaults).unwrap_or_else(|e| panic!("{e}"));
            let back = action_of(&id, &params_of(&action)).unwrap();
            assert_eq!(back, action, "{id}");
        }
        // A changed setting is kept
        let mut p = params_of(&action_of("hist:tissue", &BTreeMap::new()).unwrap());
        let key = p.keys().next().unwrap().clone();
        if let Some(ParamValue::Number(v)) = p.get_mut(&key) {
            *v += 1.0;
        }
        let a = action_of("hist:tissue", &p).unwrap();
        assert_eq!(params_of(&a)[&key], p[&key]);
        assert!(action_of("lucem:gaussian_blur", &BTreeMap::new()).is_err());
    }
}
