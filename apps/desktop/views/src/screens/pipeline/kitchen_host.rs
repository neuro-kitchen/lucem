//! lucem's part of kitchen's Pipeline workspace ([`kitchen_pipeline::PipelineHost`]): lucem's
//! contract ops (and the project's scripts and the model plugins found), the shown image's
//! channels and annotations as sources, runs on the shown view (results on the canvas, each
//! node's preview on its card), lucem's type colours, recipes.
//!
//! The project's graph (`lucem-session`'s `GraphDoc`) stays what Explore computes from; the
//! workspace edits it as a contract pipeline (`lucem_session::pipeline`), each edit one command
//! (`SetGraph`), so undo, saving and an agent see the same graph.

use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::{App, Entity, Hsla, SharedString, WeakEntity, Window};
use kitchen_contract::{Catalog, OpSpec, ParamSpec, Pipeline, PortSpec, Type};
use kitchen_pipeline::{ItemId, NodePreview, NodeState, PipelineDoc, PipelineHost, SourceOption};
use lucem_operations::PortType;
use lucem_session::pipeline::{self as convert, MODEL, SCRIPT};

use crate::data::store::{AppEvent, Store};
use crate::domain::command::Command;
use crate::domain::graph::NodeKind;
use crate::navigation::route::Workspace;
use crate::screens::pipeline::catalog::{family_icon, port_color};

/// lucem's pipeline host, over the window's store.
pub struct LucemPipeline {
    store: Entity<Store>,
}

impl LucemPipeline {
    pub fn new(store: Entity<Store>) -> Self {
        Self { store }
    }

    /// The project's graph as a pipeline (what the workspace opens with, and follows).
    pub fn pipeline_of(store: &Entity<Store>, cx: &App) -> Pipeline {
        convert::to_pipeline(&store.read(cx).doc.graph)
    }

    /// Keeps the workspace on the project's graph: an edit made elsewhere (Explore, an agent, undo
    /// in the project) replaces what the canvas shows, unless it shows that graph already.
    pub fn follow(store: &Entity<Store>, doc: &Entity<PipelineDoc>, cx: &mut App) {
        let want = convert::to_pipeline(&store.read(cx).doc.graph);
        let same = same_pipeline(&want, doc.read(cx).pipeline());
        doc.update(cx, |d, cx| {
            d.refresh_catalog(cx);
            if !same {
                // What the project holds already: not written back ([`PipelineHost::changed`])
                FOLLOWING.with(|f| f.set(true));
                d.replace(want, cx);
                FOLLOWING.with(|f| f.set(false));
            }
        });
    }

    /// Puts the last whole-image pass on the cards: each node's preview, done or why it failed.
    pub fn show_results(store: &Entity<Store>, doc: &WeakEntity<PipelineDoc>, cx: &mut App) {
        let Some(analysis) = store.read(cx).analysis.clone() else { return };
        let ms = analysis.ms;
        let _ = doc.update(cx, |d, cx| {
            let ids: Vec<String> = d.pipeline().nodes.keys().cloned().collect();
            for id in ids {
                if let Some(why) = analysis.errors.get(&id) {
                    d.set_state(&id, NodeState::Failed(why.clone()), cx);
                    continue;
                }
                if let Some(img) = analysis.previews.get(&id) {
                    d.set_preview(&id, NodePreview::Image(img.clone()), cx);
                }
                if let Some(t) = analysis.thresholds.get(&id) {
                    d.set_preview(&id, NodePreview::Text(format!("threshold {t:.4}").into()), cx);
                }
                d.set_state(&id, NodeState::Done { ms }, cx);
            }
            d.set_status(format!("Computed on the shown image in {ms:.0} ms"), cx);
        });
    }
}

thread_local! {
    /// The canvas is taking the project's graph (an edit made elsewhere): nothing to write back.
    static FOLLOWING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// The same pipeline but for the order of its edges.
fn same_pipeline(a: &Pipeline, b: &Pipeline) -> bool {
    let norm = |p: &Pipeline| {
        let mut p = p.clone();
        p.edges.sort_by(|x, y| format!("{x:?}").cmp(&format!("{y:?}")));
        p
    };
    norm(a) == norm(b)
}

/// A model plugin's node: no inputs, labels out, its settings as parameters.
fn model_spec(id: &str, title: &str, image: &str) -> OpSpec {
    OpSpec::new(format!("{MODEL}{id}"), title.to_string())
        .family("Segment")
        .summary("A model plugin run on the image (the channels it reads as red, green, blue)")
        .output(PortSpec::new(PortType::Labels.name(), PortType::Labels.name()))
        .param(ParamSpec::text("image", image.to_string()))
        .param(ParamSpec::text("channels", String::new()))
        .param(ParamSpec::text("roi", String::new()))
        .param(ParamSpec::text("prompts", String::new()))
}

/// A script node as its header describes it.
fn script_spec(path: &str, kind: &NodeKind) -> Option<OpSpec> {
    let NodeKind::Script { inputs, output, params, .. } = kind else { return None };
    let name =
        std::path::Path::new(path).file_stem().map_or_else(|| path.to_string(), |n| n.to_string_lossy().into_owned());
    let mut s = OpSpec::new(format!("{SCRIPT}{path}"), name).family("Script").summary(format!("The script {path}"));
    for p in inputs {
        s = s.input(PortSpec::new(p.name.clone(), p.port.name()));
    }
    s = s.output(PortSpec::new(output.name(), output.name()));
    for p in params {
        s = s.param(ParamSpec::number(p.name.clone(), p.value));
    }
    Some(s)
}

impl PipelineHost for LucemPipeline {
    fn catalog(&self, cx: &App) -> Arc<Catalog> {
        let s = self.store.read(cx);
        let mut c = Catalog::new(PortType::ALL.iter().map(|p| p.contract()).collect::<Vec<Type>>());
        for spec in lucem_operations::contract::specs() {
            let _ = c.add(spec);
        }
        // The project's scripts, and its model nodes, as they are
        for n in &s.doc.graph.nodes {
            match &n.kind {
                NodeKind::Script { path, .. } => {
                    if let Some(spec) = script_spec(path, &n.kind) {
                        let _ = c.add(spec);
                    }
                }
                NodeKind::Model { model, image, .. } => {
                    let _ = c.add(model_spec(model, model, image));
                }
                _ => {}
            }
        }
        // Every nucleus model found, on the shown image
        let image = s.doc.active_image.clone().unwrap_or_default();
        for (_, m) in s.ml.nucleus_models() {
            let _ = c.add(model_spec(&m.id, &m.name, &image));
        }
        Arc::new(c)
    }

    fn sources(&self, cx: &App) -> Vec<SourceOption> {
        let s = self.store.read(cx);
        let Some(img) = s.doc.active_image.as_ref().and_then(|id| s.doc.image(id)) else { return Vec::new() };
        let mut out: Vec<SourceOption> = img
            .channels
            .iter()
            .enumerate()
            .map(|(c, ch)| SourceOption {
                name: convert::channel_source(&img.id, c),
                title: format!("Channel {}", ch.label).into(),
                ty: PortType::Image.contract(),
            })
            .collect();
        // Stacks: every channel at once, each channel's planes along z
        use crate::domain::graph::StackAxis;
        if img.channels.len() > 1 {
            out.push(SourceOption {
                name: convert::stack_source(&img.id, StackAxis::Channels, 0),
                title: "All channels (a stack)".into(),
                ty: PortType::Channels.contract(),
            });
        }
        for (c, ch) in img.channels.iter().enumerate() {
            out.push(SourceOption {
                name: convert::stack_source(&img.id, StackAxis::Z, c),
                title: format!("Z-stack of {}", ch.label).into(),
                ty: PortType::Volume.contract(),
            });
        }
        out.push(SourceOption {
            name: convert::annotations_source(&img.id, None),
            title: "Annotations (every region and stroke)".into(),
            ty: PortType::Mask.contract(),
        });
        for class in &s.doc.classes {
            out.push(SourceOption {
                name: convert::annotations_source(&img.id, Some(&class.name)),
                title: format!("Annotations: {}", class.name).into(),
                ty: PortType::Mask.contract(),
            });
        }
        // Each output of this image, as the input of another chain (blur → Otsu → output, then
        // InstanSeg on it): typed by what it carries
        for v in s.doc.graph.views().filter(|v| s.doc.graph.images_of(&v.id).contains(&img.id)) {
            let NodeKind::View { name, .. } = &v.kind else { continue };
            let carries = s.doc.graph.input(&v.id, 0).and_then(|f| s.doc.graph.node(f)).and_then(|n| n.kind.output());
            if let Some(ty) = carries {
                out.push(SourceOption {
                    name: convert::output_source(name),
                    title: format!("Output: {name}").into(),
                    ty: ty.contract(),
                });
            }
        }
        out
    }

    fn describe_source(&self, name: &str, _ty: &Type, cx: &App) -> Option<SharedString> {
        let s = self.store.read(cx);
        if let Some(output) = convert::output_of_source(name) {
            return Some(format!("the output {output} of another chain").into());
        }
        Some(match convert::source_kind(name)? {
            NodeKind::Source { image, channel } => {
                let img = s.doc.image(&image)?;
                format!(
                    "{} · {}",
                    img.name,
                    img.channels.get(channel).map_or_else(|| format!("channel {channel}"), |c| c.label.clone())
                )
                .into()
            }
            NodeKind::Stack { image, axis, channel } => {
                let img = s.doc.image(&image)?;
                match axis {
                    crate::domain::graph::StackAxis::Channels => format!("{} · all channels", img.name).into(),
                    crate::domain::graph::StackAxis::Z => format!(
                        "{} · z-stack of {}",
                        img.name,
                        img.channels.get(channel).map_or_else(|| format!("channel {channel}"), |c| c.label.clone())
                    )
                    .into(),
                }
            }
            NodeKind::Annotations { image, class } => {
                let img = s.doc.image(&image)?;
                format!(
                    "{} · {}",
                    img.name,
                    class.map_or_else(|| "annotations".to_string(), |c| format!("{c} annotations"))
                )
                .into()
            }
            _ => return None,
        })
    }

    fn name(&self) -> SharedString {
        "lucem".into()
    }

    fn previews(&self) -> bool {
        true
    }

    fn type_color(&self, ty: &Type) -> Hsla {
        port_color(PortType::of_contract(ty))
    }

    fn family_icon(&self, family: &str) -> IconName {
        if family == "Script" {
            return IconName::SquareTerminal;
        }
        family_icon(family)
    }

    fn quick_ops(&self, _cx: &App) -> Vec<String> {
        // The first op of the families people start with
        let mut out = Vec::new();
        for family in ["Filter", "Threshold", "Segment", "Measure"] {
            if let Some(op) = lucem_operations::catalog().into_iter().find(|o| o.family() == family) {
                out.push(lucem_operations::contract::op_id(&op));
            }
        }
        out
    }

    fn run_label(&self) -> SharedString {
        "Run on view".into()
    }

    /// The graph is the project's already (every edit went into it): the shown image is computed
    /// again, off the UI thread, and the cards take the results when they come (`show_results`).
    fn run(&self, _pipeline: Pipeline, doc: WeakEntity<PipelineDoc>, _window: &mut Window, cx: &mut App) {
        let _ = doc.update(cx, |d, cx| {
            let ids: Vec<String> = d.pipeline().nodes.keys().cloned().collect();
            for id in ids {
                d.set_state(&id, NodeState::Running(None), cx);
            }
            d.set_status("Computing on the shown image…", cx);
        });
        self.store.update(cx, |s, cx| {
            if s.doc.active_image.is_none() {
                s.set_status("Open an image first: the pipeline runs on the shown one", cx);
                return;
            }
            s.recompute(cx);
        });
    }

    fn makes_recipes(&self) -> bool {
        cfg!(not(target_family = "wasm"))
    }

    /// The first output becomes a recipe (`recipe:<name>`): what it gives on the shown image's
    /// channels, its parameters fixed.
    fn make_recipe(&self, pipeline: &Pipeline, _window: &mut Window, cx: &mut App) {
        let Some(output) = pipeline.outputs.keys().next().cloned() else {
            self.store.update(cx, |s, cx| {
                s.set_status("Add an output first: a recipe gives one of the pipeline's outputs", cx)
            });
            return;
        };
        #[cfg(not(target_family = "wasm"))]
        self.store.update(cx, |s, cx| {
            let view = s
                .doc
                .graph
                .views()
                .find(|v| matches!(&v.kind, NodeKind::View { name, .. } if *name == output))
                .map(|v| v.id.clone());
            s.sel.node = view;
            let name: String =
                output.to_ascii_lowercase().chars().map(|c| if c.is_ascii_alphanumeric() { c } else { '_' }).collect();
            if let Err(e) = s.save_as_recipe(&name, Some(output.clone()), &[], cx) {
                s.set_status(e, cx);
            }
        });
        #[cfg(target_family = "wasm")]
        let _ = (output, cx);
    }

    fn open(&self, item: &ItemId, _window: &mut Window, cx: &mut App) {
        let image = match item {
            ItemId::Source(name) => convert::source_kind(name).and_then(|k| k.image().map(str::to_string)),
            _ => None,
        };
        self.store.update(cx, |s, cx| {
            if let Some(id) = image {
                let _ = s.execute(Command::SelectImage { id }, cx);
            }
            s.set_workspace(Workspace::Explore, cx);
        });
    }

    /// Each edit of the workspace is one command on the project's graph.
    fn changed(&self, pipeline: &Pipeline, cx: &mut App) {
        if FOLLOWING.with(|f| f.get()) {
            return;
        }
        let catalog = self.catalog(cx);
        let graph = self.store.read(cx).doc.graph.clone();
        match convert::from_pipeline(pipeline, &graph, &catalog) {
            Ok(g) if convert::equivalent(&g, &graph) => {}
            Ok(g) => self.store.update(cx, |s, cx| {
                if let Err(e) = s.execute(Command::SetGraph { graph: g }, cx) {
                    s.set_status(format!("The pipeline was not applied: {e}"), cx);
                }
            }),
            Err(e) => self.store.update(cx, |s, cx| s.set_status(format!("The pipeline was not applied: {e}"), cx)),
        }
    }
}

/// Starts following the store: the graph changed elsewhere, or a result came.
pub fn follow_store(store: &Entity<Store>, doc: &Entity<PipelineDoc>, cx: &mut App) -> gpui_kit::Subscription {
    let weak = doc.downgrade();
    cx.subscribe(store, move |store, e: &AppEvent, cx| {
        let Some(doc) = weak.upgrade() else { return };
        match e {
            AppEvent::Document(_) | AppEvent::ImageReady(_) => LucemPipeline::follow(&store, &doc, cx),
            AppEvent::Results => LucemPipeline::show_results(&store, &doc.downgrade(), cx),
            _ => {}
        }
    })
}
