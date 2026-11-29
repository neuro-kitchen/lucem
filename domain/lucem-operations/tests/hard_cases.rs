//! The standard's hard cases B and C (kitchen `standard/examples/04-hard-cases.md`) on lucem's
//! domain: a pipeline run by kitchen's engine over a slide in tiles gives the same result as on
//! the whole image, labels cut by tile borders are joined, and a preview of the part on screen is
//! that part of the result.

use std::collections::{BTreeMap, HashMap};
use std::path::PathBuf;
use std::sync::Arc;

use kitchen_engine::{Cancel, Context, Endpoint, Graph, Node, ParamValue};
use lucem_core::test_support::test_targets;
use lucem_formats::{Slide, SlideOptions};
use lucem_io::{ChannelInfo, Pyramid};
use lucem_model::Value;
use lucem_operations::contract::{self, engine};

const H: usize = 300;
const W: usize = 310;

/// Round cells about 6 px across on a dim background, 37 px apart, so many sit on tile borders.
fn cells() -> Arc<Pyramid> {
    let info = vec![ChannelInfo {
        label: "nuclei".into(),
        color: [255, 255, 255],
        window: (0.0, 1.0),
        range: (0.0, 1.0),
        active: true,
    }];
    let mut v = vec![0.05f32; H * W];
    for cy in (10..H).step_by(37) {
        for cx in (12..W).step_by(37) {
            for y in cy.saturating_sub(12)..(cy + 12).min(H) {
                for x in cx.saturating_sub(12)..(cx + 12).min(W) {
                    let d2 = (y as f32 - cy as f32).powi(2) + (x as f32 - cx as f32).powi(2);
                    v[y * W + x] += (-d2 / (2.0 * 4.0f32.powi(2))).exp();
                }
            }
        }
    }
    Arc::new(Pyramid::from_volume("cells", info, vec![v], [1, H, W], None, None, "float32").unwrap())
}

/// image → blur → threshold → label: outputs `smooth` (image) and `cells` (labels).
fn pipeline() -> Graph {
    let mut g = Graph::new("lucem");
    g.sources.insert("image".into(), lucem_model::PortType::Image.contract());
    g.nodes.insert("blur".into(), Node::new("lucem:gaussian_blur").with("sigma", ParamValue::Number(1.5)));
    g.nodes.insert("mask".into(), Node::new("lucem:threshold").with("value", ParamValue::Number(0.5)));
    g.nodes.insert("objects".into(), Node::new("lucem:label"));
    g.connect(Endpoint::source("image"), Endpoint::port("blur", "image"));
    g.connect(Endpoint::port("blur", "image"), Endpoint::port("mask", "image"));
    g.connect(Endpoint::port("mask", "mask"), Endpoint::port("objects", "mask"));
    g.outputs.insert("smooth".into(), Endpoint::port("blur", "image"));
    g.outputs.insert("cells".into(), Endpoint::port("objects", "labels"));
    g
}

fn folder(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("lucem-hard-cases-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

fn read(path: &std::path::Path) -> Vec<f32> {
    Pyramid::open(path).unwrap().read_block(0, 0, [0, 0, 0], [1, H, W]).unwrap()
}

/// Runs the pipeline in tiles of `tile` px; returns the folder written and the objects' table rows.
fn run(client: lucem_core::cubecl::prelude::Client, tile: usize, name: &str) -> (PathBuf, usize) {
    let out = folder(name);
    let options = SlideOptions { tile, output: Some(out.clone()), ..SlideOptions::default() };
    let mut slide = Slide::new(client, cells(), options).unwrap();
    let e = engine(&slide);
    let report = contract::run(&e, &pipeline(), &mut slide, &Cancel::new(), &mut |_| {}).unwrap();
    assert_eq!(report.pieces, (H.div_ceil(tile)) * (W.div_ceil(tile)), "{name}: one piece per tile");
    let objects = slide.tables()["cells.objects"].rows();
    (out, objects)
}

/// Hard case B: tiled = whole for every op within its margin; labels stitched without seams.
#[test]
fn tiles_equal_the_whole_and_labels_join_across_borders() {
    for target in test_targets() {
        let client = target.client().unwrap();
        let (tiled, n_tiled) = run(client.clone(), 96, &format!("tiled-{target}"));
        let (whole, n_whole) = run(client, 4096, &format!("whole-{target}"));

        let (a, b) = (read(&tiled.join("smooth.ome.zarr")), read(&whole.join("smooth.ome.zarr")));
        let worst = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
        assert!(worst < 1e-3, "{target}: blurred image differs by {worst} between tiles and the whole");

        // The same objects: ids may differ, but each tiled object is exactly one whole object
        let (lt, lw) = (read(&tiled.join("cells.ome.zarr")), read(&whole.join("cells.ome.zarr")));
        let mut forward: HashMap<u32, u32> = HashMap::new();
        let mut back: HashMap<u32, u32> = HashMap::new();
        for (t, w) in lt.iter().zip(&lw) {
            let (t, w) = (*t as u32, *w as u32);
            assert_eq!(t == 0, w == 0, "{target}: background differs");
            if t == 0 {
                continue;
            }
            assert_eq!(*forward.entry(t).or_insert(w), w, "{target}: tiled object {t} is split in the whole");
            assert_eq!(*back.entry(w).or_insert(t), t, "{target}: whole object {w} is split in the tiles (a seam)");
        }
        assert!(n_whole > 40, "{target}: the image has many cells ({n_whole})");
        assert_eq!(n_tiled, n_whole, "{target}: as many objects in tiles as in the whole");
        assert_eq!(forward.len(), n_whole, "{target}: every object appears");
        for d in [tiled, whole] {
            std::fs::remove_dir_all(d).unwrap();
        }
    }
}

/// Hard case C: a preview is one piece (the part on screen), returned, nothing written; equal to
/// that part of the full run.
#[test]
fn a_preview_is_the_part_on_screen() {
    for target in test_targets() {
        let client = target.client().unwrap();
        let (whole, _) = run(client.clone(), 4096, &format!("preview-whole-{target}"));
        let expected = read(&whole.join("smooth.ome.zarr"));

        let mut slide = Slide::new(client.clone(), cells(), SlideOptions::default()).unwrap();
        let e = engine(&slide);
        let g = pipeline();
        let halo = contract::halo(&e, &g, 1.0).unwrap();
        use lucem_model::ImageDomain as _;
        slide.set_halo(halo);
        let piece = slide.piece_for([0, 100, 120], [1, 64, 80], Context::NONE);
        assert!(piece.read.size[1] > 64 && piece.read.size[2] > 80, "{target}: read with its margin");
        let out: BTreeMap<String, Value> = contract::preview(&e, &g, &slide, &piece).unwrap();
        let Value::Image(a) = &out["smooth"] else { panic!("{target}: smooth is an image") };
        assert_eq!(a.dims(), &[64, 80], "{target}: trimmed to the part on screen");
        let got = a.to_host(&client);
        let mut worst = 0.0f32;
        for y in 0..64 {
            for x in 0..80 {
                worst = worst.max((got[y * 80 + x] - expected[(100 + y) * W + 120 + x]).abs());
            }
        }
        assert!(worst < 1e-3, "{target}: preview differs from the run by {worst}");
        assert!(matches!(out["cells"], Value::Labels(_)), "{target}: labels previewed too");
        std::fs::remove_dir_all(whole).unwrap();
    }
}

/// Every lucem op describes itself to the contract, and an older pipeline.json converts.
#[test]
fn the_catalog_and_an_older_spec_convert() {
    let specs = contract::specs();
    assert_eq!(specs.len(), lucem_operations::catalog().len());
    for s in &specs {
        s.check().unwrap_or_else(|e| panic!("{}: {e}", s.id));
        assert!(s.id.starts_with("lucem:"), "{}", s.id);
    }
    let blur = specs.iter().find(|s| s.id == "lucem:gaussian_blur").unwrap();
    assert_eq!(blur.params[0].name, "sigma");
    let old = r#"{"sources": {"image": 0},
        "nodes": {"blur": {"op": {"op": "gaussian_blur", "sigma": 1.0}, "inputs": ["image"]},
                  "mask": {"op": {"op": "threshold", "value": 0.5}, "inputs": ["blur"]},
                  "objects": {"op": {"op": "label"}, "inputs": ["mask"]}},
        "target": "objects", "level": 1}"#;
    let (g, settings) = contract::open_pipeline(old).unwrap();
    let settings = settings.expect("an older spec has run settings");
    assert_eq!((settings.level, settings.channels["image"]), (1, 0));
    assert_eq!(g.outputs["objects"], Endpoint::port("objects", "labels"));
    assert_eq!(g.nodes["blur"].op, "lucem:gaussian_blur");
    // The contract's form reads back as itself
    let (again, none) = contract::open_pipeline(&g.to_json()).unwrap();
    assert!(none.is_none());
    assert_eq!(again, g);
}
