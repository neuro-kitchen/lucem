//! The project's graph as kitchen's contract [`Pipeline`] (what kitchen-pipeline's workspace
//! edits), and back.
//!
//! - **Sources** are named by what they read, so a name says it all: `<image>_ch<channel>` (a
//!   channel, typed `image`), `<image>_ann` and `<image>_ann_<class>` (a mask). A name is an
//!   identifier (letters, digits, `_`): an image id or class that is not one plain word is written
//!   as `x` and its bytes in hex.
//! - **Ops** are `lucem:<tag>` nodes, their parameters the op's fields.
//! - **Scripts** are `script:<path>` nodes (their ports as their header gave them, their numbers
//!   as parameters); **models** are `model:<id>` nodes with no inputs (the image, its channels,
//!   the region and the prompt class as parameters).
//! - **Views** are the pipeline's outputs, by name; how a view is drawn stays in the graph.
//!
//! [`from_pipeline`] takes the graph it replaces, so a view keeps its style and a script node
//! keeps its ports when the pipeline does not change them.

use std::collections::BTreeMap;

use kitchen_contract::{Catalog, Edge, Endpoint, Node, ParamValue, Pipeline, Type};
use lucem_operations::PortType;
use lucem_operations::contract::{op_id, op_of, output_name};

use crate::graph::{EdgeDoc, GraphDoc, GraphNode, NodeKind, Roi, ScriptParam, ScriptPort, StackAxis, ViewStyle};

/// The app's name in a pipeline.
pub const APP: &str = "lucem";
/// The op-id prefix of a script node.
pub const SCRIPT: &str = "script:";
/// The op-id prefix of a model node.
pub const MODEL: &str = "model:";

/// A word of a source name: `s` itself when it is letters and digits starting with a letter
/// other than `x`, else `x` and its bytes in hex.
fn word(s: &str) -> String {
    let plain = s.chars().next().is_some_and(|c| c.is_ascii_alphabetic() && c != 'x')
        && s.chars().all(|c| c.is_ascii_alphanumeric());
    if plain { s.to_string() } else { format!("x{}", s.bytes().map(|b| format!("{b:02x}")).collect::<String>()) }
}

fn unword(w: &str) -> Option<String> {
    match w.strip_prefix('x') {
        Some(hex) => {
            let bytes: Option<Vec<u8>> = (0..hex.len())
                .step_by(2)
                .map(|i| hex.get(i..i + 2).and_then(|b| u8::from_str_radix(b, 16).ok()))
                .collect();
            String::from_utf8(bytes?).ok()
        }
        None => Some(w.to_string()),
    }
}

/// The source name of a channel of `image`.
pub fn channel_source(image: &str, channel: usize) -> String {
    format!("{}_ch{channel}", word(image))
}

/// The source name of `image`'s annotations (of `class`, else every region and stroke).
pub fn annotations_source(image: &str, class: Option<&str>) -> String {
    match class {
        Some(c) => format!("{}_ann_{}", word(image), word(c)),
        None => format!("{}_ann", word(image)),
    }
}

/// The source name of a stack of `image`: `<image>_channels`, or `<image>_ch<n>_z`.
pub fn stack_source(image: &str, axis: StackAxis, channel: usize) -> String {
    match axis {
        StackAxis::Channels => format!("{}_channels", word(image)),
        StackAxis::Z => format!("{}_ch{channel}_z", word(image)),
    }
}

/// The prefix of a source that is an output of another chain (`output__<name>`): no channel or
/// annotations name has `__` there.
const OUTPUT_SOURCE: &str = "output__";

/// The source name of output `name`, used as the input of another chain (blur → Otsu → output,
/// then that output into InstanSeg). In the graph it is the step that closes that chain: nothing
/// is copied.
pub fn output_source(name: &str) -> String {
    format!("{OUTPUT_SOURCE}{}", word(name))
}

/// The output a source name stands for (see [`output_source`]).
pub fn output_of_source(name: &str) -> Option<String> {
    unword(name.strip_prefix(OUTPUT_SOURCE)?)
}

/// What a source name reads: a channel or annotations node.
pub fn source_kind(name: &str) -> Option<NodeKind> {
    let (image, rest) = name.split_once('_')?;
    let image = unword(image)?;
    if rest == "ann" {
        return Some(NodeKind::Annotations { image, class: None });
    }
    if let Some(class) = rest.strip_prefix("ann_") {
        return Some(NodeKind::Annotations { image, class: Some(unword(class)?) });
    }
    // Stacks: `<image>_channels`, `<image>_ch<n>_z`
    if rest == "channels" {
        return Some(NodeKind::Stack { image, axis: StackAxis::Channels, channel: 0 });
    }
    if let Some(ch) = rest.strip_suffix("_z").and_then(|r| r.strip_prefix("ch")) {
        return Some(NodeKind::Stack { image, axis: StackAxis::Z, channel: ch.parse().ok()? });
    }
    Some(NodeKind::Source { image, channel: rest.strip_prefix("ch")?.parse().ok()? })
}

fn source_name(kind: &NodeKind) -> Option<String> {
    match kind {
        NodeKind::Source { image, channel } => Some(channel_source(image, *channel)),
        NodeKind::Stack { image, axis, channel } => Some(stack_source(image, *axis, *channel)),
        NodeKind::Annotations { image, class } => Some(annotations_source(image, class.as_deref())),
        _ => None,
    }
}

/// The name of a node's output port.
fn output_port(kind: &NodeKind) -> Option<String> {
    match kind {
        NodeKind::Op { op, .. } => Some(output_name(op).to_string()),
        NodeKind::Script { output, .. } => Some(output.name().to_string()),
        NodeKind::Model { .. } => Some(PortType::Labels.name().to_string()),
        _ => None,
    }
}

fn op_params(op: &lucem_operations::Op) -> BTreeMap<String, ParamValue> {
    match serde_json::to_value(op) {
        Ok(serde_json::Value::Object(m)) => m
            .into_iter()
            .filter(|(k, _)| k != "op")
            .filter_map(|(k, v)| ParamValue::from_json(&v).map(|p| (k, p)))
            .collect(),
        _ => BTreeMap::new(),
    }
}

fn text(s: impl Into<String>) -> ParamValue {
    ParamValue::from_json(&serde_json::Value::String(s.into())).expect("text is a parameter")
}

fn param_text(params: &BTreeMap<String, ParamValue>, name: &str) -> Option<String> {
    params.get(name).and_then(|v| v.to_json().as_str().map(str::to_string)).filter(|s| !s.is_empty())
}

/// The graph as a pipeline: its sources, ops, scripts and models, and its views as outputs.
pub fn to_pipeline(g: &GraphDoc) -> Pipeline {
    let mut p = Pipeline::new(APP);
    // What each node's output is, as an endpoint
    let mut endpoint: BTreeMap<&str, Endpoint> = BTreeMap::new();
    for n in &g.nodes {
        if let Some(name) = source_name(&n.kind) {
            let ty = n.kind.output().unwrap_or(PortType::Image).contract();
            p.sources.insert(name.clone(), ty);
            p.layout.sources.insert(name.clone(), [n.x, n.y]);
            endpoint.insert(&n.id, Endpoint::source(name));
            continue;
        }
        let node = match &n.kind {
            NodeKind::Op { enabled, op } => {
                let mut node = Node::new(op_id(op));
                node.params = op_params(op);
                node.enabled = *enabled;
                node
            }
            NodeKind::Script { path, params, enabled, .. } => {
                let mut node = Node::new(format!("{SCRIPT}{path}"));
                for sp in params {
                    if let Some(v) = ParamValue::from_json(&serde_json::json!(sp.value)) {
                        node.params.insert(sp.name.clone(), v);
                    }
                }
                node.enabled = *enabled;
                node
            }
            NodeKind::Model { image, channels, model, roi, prompts, enabled } => {
                let mut node = Node::new(format!("{MODEL}{model}"));
                node.params.insert("image".into(), text(image.clone()));
                node.params.insert(
                    "channels".into(),
                    text(channels.iter().map(|c| c.to_string()).collect::<Vec<_>>().join(",")),
                );
                if let Some(r) = roi {
                    node.params.insert("roi".into(), text(serde_json::to_string(r).unwrap_or_default()));
                }
                if let Some(c) = prompts {
                    node.params.insert("prompts".into(), text(c.clone()));
                }
                node.enabled = *enabled;
                node
            }
            NodeKind::View { .. } | NodeKind::Source { .. } | NodeKind::Stack { .. } | NodeKind::Annotations { .. } => {
                continue;
            }
        };
        let mut node = node;
        node.at = Some([n.x, n.y]);
        if let Some(port) = output_port(&n.kind) {
            endpoint.insert(&n.id, Endpoint::port(n.id.clone(), port));
        }
        p.nodes.insert(n.id.clone(), node);
    }
    for e in &g.edges {
        let (Some(from), Some(to)) = (endpoint.get(e.from.as_str()), g.node(&e.to)) else { continue };
        match &to.kind {
            NodeKind::View { name, .. } => {
                p.outputs.insert(name.clone(), from.clone());
                p.layout.outputs.insert(name.clone(), [to.x, to.y]);
            }
            kind => {
                if let Some((_, port)) = kind.inputs().get(e.port) {
                    p.edges.push(Edge(from.clone(), Endpoint::port(to.id.clone(), port.clone())));
                }
            }
        }
    }
    p
}

/// The id of the view showing output `name`.
fn view_id(name: &str) -> String {
    let safe: String =
        name.chars().map(|c| if c.is_ascii_alphanumeric() { c.to_ascii_lowercase() } else { '_' }).collect();
    format!("view_{safe}")
}

/// `p` as the project's graph; `before` is the graph it replaces (views keep their style, scripts
/// their ports), `catalog` describes the scripts and models new to it.
pub fn from_pipeline(p: &Pipeline, before: &GraphDoc, catalog: &Catalog) -> Result<GraphDoc, String> {
    let mut g = GraphDoc::default();
    // An output used as a source: its edges come from the step that feeds that output
    let mut from_output: BTreeMap<&str, String> = BTreeMap::new();
    for name in p.sources.keys() {
        if let Some(output) = output_of_source(name) {
            let feeds = p
                .outputs
                .get(&output)
                .ok_or_else(|| format!("the source {name:?} is the output {output:?}, which is gone"))?;
            from_output.insert(name.as_str(), feeds.node.clone());
            continue;
        }
        let kind = source_kind(name)
            .ok_or_else(|| format!("the source {name:?} is not a channel or annotations of an image"))?;
        let [x, y] = p.layout.sources.get(name).copied().unwrap_or([0., 0.]);
        g.nodes.push(GraphNode { id: name.clone(), x, y, kind });
    }
    for (id, n) in &p.nodes {
        let kind = if let Some(path) = n.op.strip_prefix(SCRIPT) {
            let (inputs, output) = match before.node(id).map(|b| &b.kind) {
                Some(NodeKind::Script { path: was, inputs, output, .. }) if was == path => (inputs.clone(), *output),
                _ => match catalog.get(&n.op) {
                    Some(spec) => (
                        spec.inputs
                            .iter()
                            .map(|i| ScriptPort {
                                name: i.name.clone(),
                                port: PortType::of_contract(&i.ty).unwrap_or(PortType::Image),
                            })
                            .collect(),
                        spec.outputs.first().and_then(|o| PortType::of_contract(&o.ty)).unwrap_or(PortType::Image),
                    ),
                    None => (vec![ScriptPort { name: "image".into(), port: PortType::Image }], PortType::Image),
                },
            };
            let params = n
                .params
                .iter()
                .filter_map(|(k, v)| v.to_json().as_f64().map(|value| ScriptParam { name: k.clone(), value }))
                .collect();
            NodeKind::Script { path: path.to_string(), inputs, output, params, enabled: n.enabled }
        } else if let Some(model) = n.op.strip_prefix(MODEL) {
            let image = param_text(&n.params, "image")
                .ok_or_else(|| format!("{id}: a model node reads an image (its `image` parameter)"))?;
            let channels = param_text(&n.params, "channels")
                .map(|c| c.split(',').filter_map(|x| x.trim().parse().ok()).collect())
                .unwrap_or_default();
            let roi = param_text(&n.params, "roi")
                .map(|r| serde_json::from_str::<Roi>(&r).map_err(|e| format!("{id}: roi: {e}")))
                .transpose()?;
            NodeKind::Model {
                image,
                channels,
                model: model.to_string(),
                roi,
                prompts: param_text(&n.params, "prompts"),
                enabled: n.enabled,
            }
        } else {
            NodeKind::Op { enabled: n.enabled, op: op_of(&n.op, &n.params).map_err(|e| format!("{id}: {e}"))? }
        };
        let [x, y] = n.at.unwrap_or([0., 0.]);
        g.nodes.push(GraphNode { id: id.clone(), x, y, kind });
    }
    let port_of = |g: &GraphDoc, e: &Endpoint| -> Option<usize> {
        let n = g.node(&e.node)?;
        let name = e.port.as_deref()?;
        n.kind.inputs().iter().position(|(_, p)| p == name)
    };
    for Edge(from, to) in &p.edges {
        let port = port_of(&g, to)
            .ok_or_else(|| format!("{} has no input {:?}", to.node, to.port.as_deref().unwrap_or("")))?;
        let from = from_output.get(from.node.as_str()).cloned().unwrap_or_else(|| from.node.clone());
        g.edges.push(EdgeDoc { from, to: to.node.clone(), port });
    }
    for (name, from) in &p.outputs {
        let style = before.nodes.iter().find_map(|n| match &n.kind {
            NodeKind::View { name: was, style } if was == name => Some(style.clone()),
            _ => None,
        });
        let id = view_id(name);
        let [x, y] = p.layout.outputs.get(name).copied().unwrap_or([0., 0.]);
        g.nodes.push(GraphNode {
            id: id.clone(),
            x,
            y,
            kind: NodeKind::View { name: name.clone(), style: style.unwrap_or_else(ViewStyle::default) },
        });
        g.edges.push(EdgeDoc { from: from.node.clone(), to: id, port: 0 });
    }
    Ok(g)
}

/// Whether two graphs are the same but for the order of their nodes and edges.
pub fn equivalent(a: &GraphDoc, b: &GraphDoc) -> bool {
    let norm = |g: &GraphDoc| {
        let mut g = g.clone();
        g.nodes.sort_by(|x, y| x.id.cmp(&y.id));
        g.edges.sort_by(|x, y| (&x.to, x.port, &x.from).cmp(&(&y.to, y.port, &y.from)));
        g
    };
    norm(a) == norm(b)
}

/// The type a source of this name carries.
pub fn source_type(name: &str) -> Option<Type> {
    source_kind(name).and_then(|k| k.output()).map(PortType::contract)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph() -> GraphDoc {
        let blur = lucem_operations::catalog()
            .into_iter()
            .find(|o| o.inputs().len() == 1 && o.output() == PortType::Image)
            .unwrap();
        GraphDoc {
            nodes: vec![
                GraphNode {
                    id: channel_source("img1", 2),
                    x: 0.,
                    y: 0.,
                    kind: NodeKind::Source { image: "img1".into(), channel: 2 },
                },
                GraphNode { id: "op1".into(), x: 260., y: 0., kind: NodeKind::Op { enabled: false, op: blur } },
                GraphNode {
                    id: "model1".into(),
                    x: 0.,
                    y: 230.,
                    kind: NodeKind::Model {
                        image: "img1".into(),
                        channels: vec![0, 1, 2],
                        model: "stardist-he".into(),
                        roi: Some(Roi::Class { class: "Tumor".into() }),
                        prompts: None,
                        enabled: true,
                    },
                },
                GraphNode {
                    id: view_id("Result"),
                    x: 520.,
                    y: 0.,
                    kind: NodeKind::View {
                        name: "Result".into(),
                        style: ViewStyle { opacity: 0.3, ..ViewStyle::default() },
                    },
                },
                GraphNode {
                    id: view_id("Nuclei"),
                    x: 260.,
                    y: 230.,
                    kind: NodeKind::View { name: "Nuclei".into(), style: ViewStyle::default() },
                },
            ],
            edges: vec![
                EdgeDoc { from: channel_source("img1", 2), to: "op1".into(), port: 0 },
                EdgeDoc { from: "op1".into(), to: view_id("Result"), port: 0 },
                EdgeDoc { from: "model1".into(), to: view_id("Nuclei"), port: 0 },
            ],
        }
    }

    /// A graph goes to a pipeline and comes back the same: sources by what they read, ops with
    /// their parameters and bypass, a model with its settings, views with their style.
    #[test]
    fn a_graph_round_trips_through_a_pipeline() {
        let g = graph();
        let p = to_pipeline(&g);
        assert_eq!(p.sources.keys().collect::<Vec<_>>(), vec!["img1_ch2"]);
        assert_eq!(p.outputs.len(), 2);
        let mut back = from_pipeline(&p, &g, &Catalog::new(Vec::new())).unwrap();
        let mut want = g.clone();
        let key = |n: &GraphNode| n.id.clone();
        back.nodes.sort_by_key(key);
        want.nodes.sort_by_key(key);
        back.edges.sort_by(|a, b| (&a.from, &a.to).cmp(&(&b.from, &b.to)));
        want.edges.sort_by(|a, b| (&a.from, &a.to).cmp(&(&b.from, &b.to)));
        assert_eq!(back, want);
        assert_eq!(to_pipeline(&back), p, "converting again changes nothing");
    }

    /// Every op comes back from the canvas as it went, its parameters included (pipeline-and-results
    /// I3: none is lost on the way).
    #[test]
    fn every_op_round_trips_through_a_pipeline() {
        for op in lucem_operations::catalog() {
            let source = channel_source("img1", 0);
            let g = GraphDoc {
                nodes: vec![
                    GraphNode {
                        id: source.clone(),
                        x: 0.,
                        y: 0.,
                        kind: NodeKind::Source { image: "img1".into(), channel: 0 },
                    },
                    GraphNode {
                        id: "op1".into(),
                        x: 260.,
                        y: 0.,
                        kind: NodeKind::Op { enabled: true, op: op.clone() },
                    },
                    GraphNode {
                        id: view_id("Result"),
                        x: 520.,
                        y: 0.,
                        kind: NodeKind::View { name: "Result".into(), style: ViewStyle::default() },
                    },
                ],
                edges: vec![
                    EdgeDoc { from: source, to: "op1".into(), port: 0 },
                    EdgeDoc { from: "op1".into(), to: view_id("Result"), port: 0 },
                ],
            };
            let back = from_pipeline(&to_pipeline(&g), &g, &Catalog::new(Vec::new()))
                .unwrap_or_else(|e| panic!("{}: {e}", op.title()));
            let kind = back.node("op1").map(|n| n.kind.clone());
            assert_eq!(kind, Some(NodeKind::Op { enabled: true, op: op.clone() }), "{}", op.title());
            assert_eq!(back.edges.len(), 2, "{}", op.title());
        }
    }

    /// blur → Otsu → output, then that output as another chain's source: in the graph the next
    /// step reads Otsu itself (nothing copied); converting again keeps it; an output that is gone
    /// says so (pipeline-and-results F8).
    #[test]
    fn an_output_feeds_another_chain_as_its_source() {
        let src = channel_source("img1", 0);
        let g = GraphDoc {
            nodes: vec![
                GraphNode {
                    id: src.clone(),
                    x: 0.,
                    y: 0.,
                    kind: NodeKind::Source { image: "img1".into(), channel: 0 },
                },
                GraphNode {
                    id: "blur".into(),
                    x: 260.,
                    y: 0.,
                    kind: NodeKind::Op { enabled: true, op: lucem_operations::Op::GaussianBlur { sigma: 2.0 } },
                },
                GraphNode {
                    id: "otsu".into(),
                    x: 520.,
                    y: 0.,
                    kind: NodeKind::Op { enabled: true, op: lucem_operations::Op::OtsuThreshold { bins: 256 } },
                },
                GraphNode {
                    id: view_id("Mask"),
                    x: 780.,
                    y: 0.,
                    kind: NodeKind::View { name: "Mask".into(), style: ViewStyle::default() },
                },
            ],
            edges: vec![
                EdgeDoc { from: src.clone(), to: "blur".into(), port: 0 },
                EdgeDoc { from: "blur".into(), to: "otsu".into(), port: 0 },
                EdgeDoc { from: "otsu".into(), to: view_id("Mask"), port: 0 },
            ],
        };
        // On the canvas: the output added as a source, into a new step's mask input
        let mut p = to_pipeline(&g);
        let out = output_source("Mask");
        assert_eq!(output_of_source(&out).as_deref(), Some("Mask"));
        assert_eq!(source_kind(&out), None, "not a channel or annotations");
        p.sources.insert(out.clone(), PortType::Mask.contract());
        let mut fill = Node::new(op_id(&lucem_operations::Op::RemoveSmall { min_size: 30 }));
        fill.params = op_params(&lucem_operations::Op::RemoveSmall { min_size: 30 });
        p.nodes.insert("clean".into(), fill);
        p.edges.push(Edge(Endpoint::source(out.clone()), Endpoint::port("clean", "mask")));
        let back = from_pipeline(&p, &g, &Catalog::new(Vec::new())).unwrap();
        assert_eq!(back.input("clean", 0), Some("otsu"), "reads the step closing the other chain");
        assert!(back.node(&out).is_none(), "no copy, no extra node");
        assert!(equivalent(&from_pipeline(&to_pipeline(&back), &back, &Catalog::new(Vec::new())).unwrap(), &back));
        // Saved, then loaded: the same graph
        let saved = serde_json::to_string(&back).unwrap();
        assert_eq!(serde_json::from_str::<GraphDoc>(&saved).unwrap(), back);
        // The output removed: its source says so
        p.outputs.remove("Mask");
        assert!(from_pipeline(&p, &g, &Catalog::new(Vec::new())).unwrap_err().contains("gone"));
    }

    /// Names are identifiers and read back whatever the image id or class holds.
    #[test]
    fn source_names_say_what_they_read() {
        let ident = |n: &str| n.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        for (kind, name) in [
            (NodeKind::Source { image: "img1".into(), channel: 3 }, "img1_ch3"),
            (NodeKind::Source { image: "my image:2".into(), channel: 0 }, ""),
            (NodeKind::Annotations { image: "img".into(), class: None }, "img_ann"),
            (NodeKind::Annotations { image: "img".into(), class: Some("Tumor".into()) }, "img_ann_Tumor"),
            (NodeKind::Annotations { image: "x1".into(), class: Some("CD3: CD8".into()) }, ""),
        ] {
            let n = source_name(&kind).unwrap();
            assert!(ident(&n), "{n}");
            if !name.is_empty() {
                assert_eq!(n, name);
            }
            assert_eq!(source_kind(&n), Some(kind));
        }
        assert_eq!(source_kind("table"), None);
    }
}
