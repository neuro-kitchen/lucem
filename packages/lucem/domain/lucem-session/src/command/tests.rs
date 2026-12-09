//! The commands' tests.

use super::*;
use crate::annotation::Shape;

fn opened() -> ProjectDoc {
    let mut d = ProjectDoc::default();
    let ch = |l: &str| ChannelDoc {
        label: l.into(),
        visible: true,
        color: [255, 255, 255],
        min: 0.0,
        max: 4095.0,
        gamma: 1.0,
    };
    apply(
        &mut d,
        Command::AddImage {
            path: "/data/s.ome.zarr".into(),
            name: "s".into(),
            channels: vec![ch("DAPI"), ch("RFP")],
        },
    )
    .unwrap();
    d
}

#[test]
fn apply_op_builds_a_chain_then_inserts_before_the_view() {
    let mut d = opened();
    apply(
        &mut d,
        Command::ApplyOp { op: Op::GaussianBlur { sigma: 2.0 }, view: None, image: "img1".into(), channel: 0 },
    )
    .unwrap();
    assert_eq!(d.graph.nodes.len(), 3);
    apply(
        &mut d,
        Command::ApplyOp {
            op: Op::OtsuThreshold { bins: 256 },
            view: Some("view".into()),
            image: "img1".into(),
            channel: 0,
        },
    )
    .unwrap();
    assert_eq!(d.graph.input("view", 0), Some("otsu_threshold"));
    assert_eq!(d.graph.input("otsu_threshold", 0), Some("gaussian_blur"));
    // Label after a mask fits; a second Label after labels does not
    apply(
        &mut d,
        Command::ApplyOp { op: Op::Label {}, view: Some("view".into()), image: "img1".into(), channel: 0 },
    )
    .unwrap();
    let before = d.clone();
    assert!(
        apply(
            &mut d,
            Command::ApplyOp { op: Op::Label {}, view: Some("view".into()), image: "img1".into(), channel: 0 }
        )
        .is_err()
    );
    assert_eq!(d, before, "a failed command leaves the document unchanged");
}

fn sources_of(d: &ProjectDoc) -> usize {
    d.graph.nodes.iter().filter(|n| matches!(n.kind, NodeKind::Source { .. })).count()
}

fn quick_add(d: &mut ProjectDoc, op: Op) {
    apply(d, Command::ApplyOp { op, view: None, image: "img1".into(), channel: 0 }).unwrap();
}

#[test]
fn a_step_on_a_lone_source_starts_that_channels_chain() {
    // The canvas left a source with nothing after it (the user's session, 2026-12-09)
    let mut d = opened();
    d.graph.nodes.push(GraphNode {
        id: "img1_ch0".into(),
        x: 0.,
        y: 0.,
        kind: NodeKind::Source { image: "img1".into(), channel: 0 },
    });
    quick_add(&mut d, Op::GaussianBlur { sigma: 2.0 });
    assert_eq!(sources_of(&d), 1, "no second source for the same channel");
    let (steps, view) = d.graph.channel_chain("img1", 0);
    assert_eq!(steps, vec!["gaussian_blur".to_string()]);
    assert!(view.is_some(), "the chain is closed by an output");
}

#[test]
fn a_step_goes_at_the_end_of_the_chain_with_or_without_its_output() {
    let mut d = opened();
    quick_add(&mut d, Op::GaussianBlur { sigma: 2.0 });
    quick_add(&mut d, Op::OtsuThreshold { bins: 256 });
    assert_eq!(sources_of(&d), 1);
    let (steps, view) = d.graph.channel_chain("img1", 0);
    assert_eq!(steps, vec!["gaussian_blur".to_string(), "otsu_threshold".to_string()]);
    let view = view.expect("an output");
    // The output removed on the canvas: the next step still goes at the end, and gets one
    d.graph.nodes.retain(|n| n.id != view);
    d.graph.edges.retain(|e| e.to != view);
    quick_add(&mut d, Op::Label {});
    assert_eq!(sources_of(&d), 1);
    let (steps, view) = d.graph.channel_chain("img1", 0);
    assert_eq!(steps.last().map(String::as_str), Some("label"));
    assert_eq!(steps.len(), 3);
    assert!(view.is_some());
}

/// A two-input step after a threshold takes the mask on its mask input and the channel on
/// its image input; a step that cannot follow says why (pipeline-and-results I3).
#[test]
fn a_step_takes_the_chain_on_the_input_that_fits() {
    let mut d = opened();
    quick_add(&mut d, Op::OtsuThreshold { bins: 256 });
    quick_add(&mut d, Op::MaskImage {});
    let (steps, view) = d.graph.channel_chain("img1", 0);
    assert_eq!(steps, vec!["otsu_threshold".to_string(), "mask_image".to_string()]);
    assert!(view.is_some());
    assert_eq!(d.graph.input("mask_image", 1), Some("otsu_threshold"), "the mask");
    let source = d.graph.input("otsu_threshold", 0).map(str::to_string);
    assert_eq!(d.graph.input("mask_image", 0).map(str::to_string), source, "the channel");
    // Labels cannot follow an image: refused with the types, nothing added
    let before = d.clone();
    let e = apply(&mut d, Command::ApplyOp { op: Op::ExpandLabels { distance: 2.0 }, view: None, image: "img1".into(), channel: 0 });
    assert!(e.unwrap_err().to_string().contains("takes"), "says what the input takes");
    assert_eq!(d, before);
}

#[test]
fn a_step_after_the_canvas_edited_the_chain_stays_in_it() {
    let mut d = opened();
    quick_add(&mut d, Op::GaussianBlur { sigma: 2.0 });
    // Through the Pipeline workspace and back: ids become the pipeline's
    let p = crate::pipeline::to_pipeline(&d.graph);
    d.graph = crate::pipeline::from_pipeline(&p, &d.graph, &kitchen_contract::Catalog::default()).unwrap();
    quick_add(&mut d, Op::OtsuThreshold { bins: 256 });
    assert_eq!(sources_of(&d), 1);
    let (steps, view) = d.graph.channel_chain("img1", 0);
    assert_eq!(steps.len(), 2, "{steps:?}");
    assert!(view.is_some());
}

#[test]
fn annotations_are_checked_and_numbered() {
    let mut d = opened();
    let a = Annotation {
        id: String::new(),
        image: "img1".into(),
        shape: Shape::Rect { x: 0.0, y: 0.0, w: 5.0, h: 5.0 },
        class: "Tumor".into(),
        note: String::new(),
        z: None,
    };
    apply(&mut d, Command::AddAnnotation { annotation: a.clone() }).unwrap();
    assert_eq!(d.annotations[0].id, "a1");
    assert!(
        apply(&mut d, Command::AddAnnotation { annotation: Annotation { class: "Nope".into(), ..a.clone() } })
            .is_err()
    );
    apply(&mut d, Command::MoveAnnotations { ids: vec!["a1".into()], dx: 2.0, dy: 0.0 }).unwrap();
    assert_eq!(d.annotations[0].shape, Shape::Rect { x: 2.0, y: 0.0, w: 5.0, h: 5.0 });
    apply(&mut d, Command::RemoveImage { id: "img1".into() }).unwrap();
    assert!(d.annotations.is_empty() && d.active_image.is_none());
}

#[test]
fn a_class_goes_with_or_without_its_annotations() {
    let mut d = opened();
    let ann = |class: &str| Annotation {
        id: String::new(),
        image: "img1".into(),
        class: class.into(),
        shape: super::super::annotation::Shape::Rect { x: 0.0, y: 0.0, w: 4.0, h: 4.0 },
        note: String::new(),
        z: None,
    };
    let first = d.classes[0].name.clone();
    let second = d.classes[1].name.clone();
    apply(&mut d, Command::AddAnnotations { annotations: vec![ann(&first), ann(&first), ann(&second)] }).unwrap();
    apply(&mut d, Command::RemoveClass { name: first.clone(), move_to: Some(second.clone()) }).unwrap();
    assert!(
        d.class(&first).is_none() && d.annotations.iter().all(|a| a.class == second) && d.annotations.len() == 3
    );
    apply(&mut d, Command::RenameClass { from: second.clone(), to: "Nuclei".into() }).unwrap();
    assert!(d.annotations.iter().all(|a| a.class == "Nuclei"));
    apply(&mut d, Command::RemoveClass { name: "Nuclei".into(), move_to: None }).unwrap();
    assert!(d.annotations.is_empty());
    assert!(apply(&mut d, Command::RemoveClass { name: MEASUREMENT.into(), move_to: None }).is_err());
    while d.classes.iter().filter(|c| c.name != MEASUREMENT).count() > 1 {
        let n = d.classes.iter().find(|c| c.name != MEASUREMENT).unwrap().name.clone();
        apply(&mut d, Command::RemoveClass { name: n, move_to: None }).unwrap();
    }
    let last = d.classes.iter().find(|c| c.name != MEASUREMENT).unwrap().name.clone();
    assert!(apply(&mut d, Command::RemoveClass { name: last, move_to: None }).is_err());
}

#[test]
fn commands_are_json() {
    let mut d = opened();
    let cmd: Command =
        serde_json::from_str(r#"{"command": "apply_op", "op": {"op": "median", "radius": 2}, "image": "img1"}"#)
            .unwrap();
    assert_eq!(apply(&mut d, cmd), Ok(Changed::Graph));
    let cmd: Command = serde_json::from_str(r#"{"command": "set_channel", "image": "img1", "channel": 1, "display": {"label": "RFP", "color": [255, 0, 0], "min": 10, "max": 900}}"#).unwrap();
    assert_eq!(apply(&mut d, cmd), Ok(Changed::Display("img1".into())));
    assert_eq!(d.images[0].channels[1].gamma, 1.0);
}
