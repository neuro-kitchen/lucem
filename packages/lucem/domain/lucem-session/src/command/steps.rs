//! Adding a step to a channel's chain (`Command::ApplyOp`): it goes at the end of the channel's
//! chain (before its output), never into a second chain on the same channel; it takes what comes
//! before it on the input that fits, and the channel on its other image inputs.

use lucem_operations::{Op, PortType};

use super::{Changed, CommandError, image, invalid, node};
use crate::graph::{COLUMN, GraphNode, NodeKind, ViewStyle};
use crate::project::ProjectDoc;

/// `op` on channel `channel` of image `img`, before `view` when given.
pub(super) fn apply_op(
    doc: &mut ProjectDoc,
    op: Op,
    view: Option<String>,
    img: String,
    channel: usize,
) -> Result<Changed, CommandError> {
    op.validate().map_err(invalid)?;
    image(doc, &img)?;
    // The channel's chain, when it has one: a step goes at its end (before its output),
    // never into a second chain on the same channel
    let (steps, end) = doc.graph.channel_chain(&img, channel);
    let view = view.or(end);
    let source = doc
        .graph
        .nodes
        .iter()
        .find(|n| matches!(&n.kind, NodeKind::Source { image: i, channel: c } if *i == img && *c == channel))
        .map(|n| n.id.clone());
    if view.is_none()
        && let Some(source) = source
    {
        let before: Vec<String> = doc.graph.nodes.iter().map(|n| n.id.clone()).collect();
        append_with_output(doc, steps.last().unwrap_or(&source).clone(), op)?;
        if let Some(id) = added_op(doc, &before) {
            feed_from_channel(doc, &id, &source)?;
        }
        return Ok(Changed::Graph);
    }
    match view {
        Some(v) => {
            let n = node(doc, &v)?;
            if !matches!(n.kind, NodeKind::View { .. }) {
                return Err(invalid(format!("{v} is not a view")));
            }
            let (x, y) = (n.x, n.y);
            let id = doc.graph.fresh_id(op.tag());
            doc.graph.nodes.push(GraphNode { id: id.clone(), x, y, kind: NodeKind::Op { enabled: true, op } });
            if let Some(n) = doc.graph.node_mut(&v) {
                n.x += COLUMN;
            }
            if let Err(e) = doc.graph.splice(&v, 0, &id) {
                return Err(invalid(e));
            }
            if let Some(source) = &source {
                feed_from_channel(doc, &id, source)?;
            }
        }
        None => {
            let y = doc.graph.next_row();
            let s = doc.graph.fresh_id("source");
            doc.graph.nodes.push(GraphNode {
                id: s.clone(),
                x: 0.0,
                y,
                kind: NodeKind::Source { image: img.clone(), channel },
            });
            let id = doc.graph.fresh_id(op.tag());
            let title = op.title().to_string();
            doc.graph.nodes.push(GraphNode {
                id: id.clone(),
                x: COLUMN,
                y,
                kind: NodeKind::Op { enabled: true, op },
            });
            let v = doc.graph.fresh_id("view");
            doc.graph.nodes.push(GraphNode {
                id: v.clone(),
                x: 2.0 * COLUMN,
                y,
                kind: NodeKind::View { name: title, style: ViewStyle::default() },
            });
            doc.graph.connect(&s, &id, 0).map_err(invalid)?;
            doc.graph.connect(&id, &v, 0).map_err(invalid)?;
        }
    }
    Ok(Changed::Graph)
}

/// `op` after `tail` (a channel's source or its last step), and an output closing the chain.
fn append_with_output(doc: &mut ProjectDoc, tail: String, op: Op) -> Result<(), CommandError> {
    let (x, y) = node(doc, &tail).map(|n| (n.x, n.y))?;
    let id = doc.graph.fresh_id(op.tag());
    let title = op.title().to_string();
    doc.graph.nodes.push(GraphNode { id: id.clone(), x: x + COLUMN, y, kind: NodeKind::Op { enabled: true, op } });
    let v = doc.graph.fresh_id("view");
    doc.graph.nodes.push(GraphNode {
        id: v.clone(),
        x: x + 2.0 * COLUMN,
        y,
        kind: NodeKind::View { name: title, style: ViewStyle::default() },
    });
    let at = doc.graph.port_for(&tail, &id).unwrap_or(0);
    doc.graph.connect(&tail, &id, at).map_err(invalid)?;
    doc.graph.connect(&id, &v, 0).map_err(invalid)?;
    Ok(())
}

/// Feeds `id`'s empty image inputs from the channel's `source` (Mask image after a threshold:
/// the channel, masked by its own threshold).
fn feed_from_channel(doc: &mut ProjectDoc, id: &str, source: &str) -> Result<(), CommandError> {
    let ports = node(doc, id)?.kind.inputs();
    for (port, (ty, _)) in ports.into_iter().enumerate() {
        if ty == Some(PortType::Image) && doc.graph.input(id, port).is_none() {
            doc.graph.connect(source, id, port).map_err(invalid)?;
        }
    }
    Ok(())
}

/// The op node `apply` just added (not in `before`).
fn added_op(doc: &ProjectDoc, before: &[String]) -> Option<String> {
    doc.graph
        .nodes
        .iter()
        .find(|n| !before.contains(&n.id) && matches!(n.kind, NodeKind::Op { .. }))
        .map(|n| n.id.clone())
}
