//! The histology commands (`hist.*`), their menus and the Pipeline workspace's Histology tab:
//! declared once for menus, keys, search and agents, as the app's own commands are.

use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::{App, Entity, Window};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry};
use schemars::JsonSchema;
use serde::Deserialize;
use serde_json::{Value, json};

use lucem_app_core::data::store::Store;

use crate::state::{HistSlot as _, HistStore as _};

/// A nucleus detector.
#[derive(Deserialize, JsonSchema)]
struct DetectorArgs {
    /// A nucleus model plugin's id; none for the built-in threshold.
    #[serde(default)]
    model: Option<String>,
}

fn needs_image(store: &Entity<Store>) -> impl Fn(&App) -> Result<(), String> + 'static {
    let store = store.clone();
    move |cx| if store.read(cx).doc.active().is_some() { Ok(()) } else { Err("Open an image first".into()) }
}

/// Runs a histology step and returns its job (`{"job": id}`), or why it did not start.
fn job_result(
    store: &Entity<Store>,
    f: fn(&mut Store, &mut gpui_kit::Context<Store>),
    cx: &mut App,
) -> Result<Value, String> {
    store.update(cx, |s, cx| {
        s.plugins.hist_mut().started = None;
        s.plugins.hist_mut().outcome = None;
        f(s, cx);
        let started = s.plugins.hist_mut().started.take();
        match (started, &s.plugins.hist().outcome) {
            (Some(id), _) => Ok(kitchen_shell::jobs::job_reply(id)),
            (None, Some((false, why))) => Err(why.clone()),
            (None, Some((true, said))) => Ok(json!({ "summary": said })),
            (None, None) => Ok(json!({ "status": s.status })),
        }
    })
}

/// The histology commands.
pub fn commands(s: &Entity<Store>) -> Vec<CommandSpec> {
    // A histology step runs as a job: the command returns it (`{"job": id}`), and whoever waits
    // on it (an agent through the MCP host) gets what it found when it ends
    let job = |f: fn(&mut Store, &mut gpui_kit::Context<Store>)| -> kitchen_shell::command::RunFn {
        let store = s.clone();
        Rc::new(move |_: Value, _: &mut Window, cx: &mut App| job_result(&store, f, cx))
    };
    let step = |group: &str,
                id: &str,
                title: &str,
                icon: IconName,
                hint: &str,
                f: fn(&mut Store, &mut gpui_kit::Context<Store>)| {
        CommandSpec::raw(id.to_string(), title.to_string(), icon, None, job(f))
            .group(group.to_string())
            .hint(hint.to_string())
            .enabled(needs_image(s))
    };
    let export = s.clone();
    let mut list = vec![
        CommandSpec::new(
            "file.export_cells",
            "Export cell measurements",
            IconName::Sheet,
            move |_: &mut Window, cx: &mut App| export.update(cx, |s, cx| s.hist_export(cx)),
        )
        .group("File")
        .hint("Cells, tiles, labels and provenance to the output store")
        .enabled(needs_image(s)),
        step("Analyze", "hist.find_tissue", "Find tissue", IconName::ScanSearch, "Regions of class Tissue", |s, cx| {
            s.hist_detect_tissue(cx)
        }),
        step(
            "Analyze",
            "hist.find_cells",
            "Find cells",
            IconName::Sparkles,
            "In the selected regions (or the tissue)",
            |s, cx| s.hist_detect_cells(cx),
        ),
        step(
            "Analyze",
            "hist.superpixels",
            "Superpixels",
            IconName::Grid3x3,
            "Tiles inside the selected regions, measured",
            |s, cx| s.hist_superpixels(cx),
        ),
        step(
            "Analyze",
            "hist.density",
            "Density map",
            IconName::Flame,
            "Cells per mm² (or positive %) within a radius",
            |s, cx| s.hist_density(cx),
        ),
        step(
            "Analyze",
            "hist.hotspots",
            "Mark 3 hotspots",
            IconName::MapPin,
            "The three densest places as points",
            |s, cx| s.hist_hotspots(3, cx),
        ),
        CommandSpec::with_args::<DetectorArgs>("hist.detector", "Find cells with", IconName::Microscope, {
            let s = s.clone();
            move |a, _, cx| {
                s.update(cx, |s, cx| s.hist_set_detector(a.model, cx));
                Ok(Value::Null)
            }
        })
        .group("Analyze")
        .hint("The threshold (built in) or a nucleus model"),
    ];
    list.extend([
        step(
            "Classify",
            "hist.train",
            "Train from the classed shapes",
            IconName::BrainCircuit,
            "Random Trees on cells and tiles",
            |s, cx| s.hist_train_classifier(cx),
        ),
        step(
            "Classify",
            "hist.intensity",
            "Intensity classes (1+ / 2+ / 3+)",
            IconName::Gauge,
            "Cells by one measurement",
            |s, cx| s.hist_apply_intensity(cx),
        ),
        step(
            "Classify",
            "hist.train_pixels",
            "Train and classify pixels",
            IconName::Palette,
            "Painted and drawn classes → a class map",
            |s, cx| s.hist_train_pixels(cx),
        ),
        step(
            "Classify",
            "hist.class_regions",
            "Class map → shapes",
            IconName::Shapes,
            "The class map's regions as shapes",
            |s, cx| s.hist_class_regions(cx),
        ),
    ]);
    list
}

/// The menus' lists that change with the project (detectors, classifier models).
pub fn providers(registry: &Registry, s: &Entity<Store>) {
    let store = s.clone();
    registry.provide("hist.detectors", move |cx| {
        let s = store.read(cx);
        let current = s.plugins.hist().detector.clone();
        let mut out =
            vec![MenuItem::run("Threshold (built in)", "hist.detector", json!({})).checked(current.is_none())];
        let brightfield = s.doc.active_image.as_deref().map(|i| s.hist_is_brightfield(i));
        if let Some(b) = brightfield {
            for (_, m) in s.ml.nucleus_models_for(b) {
                if m.installed {
                    out.push(
                        MenuItem::run(m.name.clone(), "hist.detector", json!({"model": m.id}))
                            .icon(IconName::BrainCircuit)
                            .checked(current.as_deref() == Some(m.id.as_str())),
                    );
                } else {
                    out.push(MenuItem::label(format!("{} (install in Settings › Models)", m.name)));
                }
            }
        }
        out
    });
    let store = s.clone();
    registry.provide("hist.classifiers", move |cx| {
        let s = store.read(cx);
        let models: Vec<MenuItem> =
            s.ml.plugins
                .iter()
                .flat_map(|p| p.models.iter())
                .filter(|m| m.task == lucem_ml::Task::Classification)
                .map(|m| {
                    MenuItem::label(if m.installed {
                        m.name.clone()
                    } else {
                        format!("{} (install in Settings › Models)", m.name)
                    })
                })
                .collect();
        if models.is_empty() {
            return vec![];
        }
        let mut out = vec![MenuItem::label("Models")];
        out.extend(models);
        out
    });
    registry.provide("pipeline.histology", |_| {
        let c = MenuItem::command;
        vec![
            MenuItem::label("Slide & tissue"),
            c("hist.find_tissue"),
            c("hist.superpixels"),
            c("hist.density"),
            c("hist.hotspots"),
            MenuItem::Separator,
            MenuItem::label("Cells & phenotyping"),
            c("hist.find_cells"),
            MenuItem::submenu_with_icon(
                "Find cells with",
                IconName::Microscope,
                vec![MenuItem::provided("hist.detectors")],
            ),
            c("hist.intensity"),
            c("hist.train"),
            MenuItem::Separator,
            MenuItem::label("Pixel classification"),
            c("hist.train_pixels"),
            c("hist.class_regions"),
        ]
    });
}

/// What histology adds at the top of the app's menu `title`.
pub fn menu_items(title: &str) -> Vec<MenuItem> {
    let c = MenuItem::command;
    match title {
        "Analyze" => vec![
            MenuItem::label("Find (in the selected regions)"),
            c("hist.find_tissue"),
            c("hist.find_cells"),
            MenuItem::submenu_with_icon(
                "Find cells with",
                IconName::Microscope,
                vec![MenuItem::provided("hist.detectors")],
            ),
            c("hist.superpixels"),
            MenuItem::Separator,
            MenuItem::label("Density"),
            c("hist.density"),
            c("hist.hotspots"),
            MenuItem::Separator,
        ],
        "Measure" | "File" => vec![c("file.export_cells")],
        _ => Vec::new(),
    }
}

/// The menus histology adds (after Analyze).
pub fn menus() -> Vec<MenuSpec> {
    let c = MenuItem::command;
    vec![MenuSpec::new(
        "Classify",
        vec![
            MenuItem::label("Cells and tiles"),
            c("hist.train"),
            c("hist.intensity"),
            MenuItem::provided("hist.classifiers"),
            MenuItem::Separator,
            MenuItem::label("Pixels"),
            c("hist.train_pixels"),
            c("hist.class_regions"),
        ],
    )]
}
