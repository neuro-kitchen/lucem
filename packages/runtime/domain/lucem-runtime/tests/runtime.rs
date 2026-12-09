//! lucem through kitchen's runtime API (in process): the catalog, a pipeline run on a slide on
//! disk, its outputs kept with a run record in `.lucem/`, the same run recognized again, one op
//! run alone, and a script op of the folder in the catalog.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kitchen_client::{Caller, OpsFilter, ResultsFilter, Runtime, Source, Target};
use kitchen_contract::RunStatus;
use kitchen_engine::{Endpoint, Graph, Node, ParamValue};
use lucem::io::{WriterOptions, ZarrWriter};
use lucem_core::test_support::test_targets;
use lucem_data::PortType;

const H: usize = 200;
const W: usize = 210;

fn folder(name: &str) -> PathBuf {
    let p = std::env::temp_dir().join(format!("lucem-runtime-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&p);
    std::fs::create_dir_all(&p).unwrap();
    p
}

/// Round cells on a dark background, as an OME-Zarr image in `dir`.
fn slide(dir: &Path) -> PathBuf {
    let mut v = vec![0.05f32; H * W];
    for cy in (10..H).step_by(37) {
        for cx in (12..W).step_by(37) {
            for y in cy.saturating_sub(12)..(cy + 12).min(H) {
                for x in cx.saturating_sub(12)..(cx + 12).min(W) {
                    let d2 = (y as f32 - cy as f32).powi(2) + (x as f32 - cx as f32).powi(2);
                    v[y * W + x] += (-d2 / 32.0).exp();
                }
            }
        }
    }
    let options = WriterOptions {
        name: "cells".into(),
        channels: vec!["nuclei".into()],
        shape: [1, H, W],
        chunks: [1, H, W],
        pixel_size_um: Some(0.5),
        z_spacing_um: None,
    };
    let w = ZarrWriter::create::<f32>(dir.join("cells.ome.zarr"), options).unwrap();
    w.write(0, [0, 0, 0], [1, H, W], &v).unwrap();
    w.finish::<f32>().unwrap()
}

fn pipeline() -> Graph {
    let mut g = Graph::new("lucem");
    g.sources.insert("image".into(), PortType::Image.contract());
    g.nodes.insert("blur".into(), Node::new("lucem:gaussian_blur").with("sigma", ParamValue::Number(1.5)));
    g.nodes.insert("mask".into(), Node::new("lucem:threshold").with("value", ParamValue::Number(0.5)));
    g.nodes.insert("objects".into(), Node::new("lucem:label"));
    g.connect(Endpoint::source("image"), Endpoint::port("blur", "image"));
    g.connect(Endpoint::port("blur", "image"), Endpoint::port("mask", "image"));
    g.connect(Endpoint::port("mask", "mask"), Endpoint::port("objects", "mask"));
    g.outputs.insert("cells".into(), Endpoint::port("objects", "labels"));
    g
}

#[test]
fn a_pipeline_runs_through_the_runtime_and_is_kept_with_its_record() {
    let caller = Caller::new("tester", "lucem-runtime test");
    for target in test_targets() {
        let dir = folder(&format!("{target:?}").to_lowercase());
        let image = slide(&dir);
        let (rt, problems) = lucem_runtime::local(&dir, target, 1).unwrap();
        assert!(problems.is_empty(), "{problems:?}");
        let ops = rt.ops(&caller, OpsFilter::default()).unwrap();
        assert!(ops.iter().any(|o| o.id == "lucem:gaussian_blur"), "lucem's ops are in the catalog");

        let filling = BTreeMap::from([(
            "image".to_string(),
            Source::Path {
                path: image.clone(),
                ty: PortType::Image.contract(),
                format: kitchen_contract::Format::parse("ome-zarr").unwrap(),
            },
        )]);
        let target_ = Target::Pipeline { pipeline: pipeline() };
        let run = rt.run(&caller, target_.clone(), filling.clone()).unwrap();
        let record = rt.wait(&caller, &run).unwrap();
        assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
        assert!(record.outputs.contains_key("cells"), "{:?}", record.outputs);
        assert!(record.outputs.contains_key("cells.objects"), "the objects' table too: {:?}", record.outputs);
        // Kept in the folder's store, with the run's record
        assert!(dir.join(".lucem/runs").is_dir());
        let kept = rt.results(&caller, ResultsFilter::default()).unwrap();
        assert!(kept.iter().any(|r| Some(&r.id) == record.outputs.get("cells")));
        let objects = String::from_utf8(rt.read(&caller, &record.outputs["cells.objects"]).unwrap()).unwrap();
        // 6 × 6 cells, each a row (header aside)
        assert_eq!(objects.lines().count() - 1, 36, "{objects}");

        // The same run again is recognized: its outputs are the earlier ones
        let again = rt.wait(&caller, &rt.run(&caller, target_, filling.clone()).unwrap()).unwrap();
        assert_eq!(again.outputs.get("cells"), record.outputs.get("cells"));

        // One op on its own
        let blur = Target::Op {
            op: "lucem:gaussian_blur".into(),
            params: BTreeMap::from([("sigma".to_string(), ParamValue::Number(2.0))]),
        };
        let one = rt.wait(&caller, &rt.run(&caller, blur, filling).unwrap()).unwrap();
        assert_eq!(one.status, RunStatus::Succeeded, "{one:?}");
        assert_eq!(one.outputs.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}

#[test]
fn a_folders_script_is_an_op_of_its_runtime() {
    let dir = folder("scripts");
    std::fs::create_dir_all(dir.join(".lucem/ops")).unwrap();
    std::fs::write(
        dir.join(".lucem/ops/brighten.py"),
        "import numpy as np\nimport lucem\n\n@lucem.op(family=\"Intensity\")\ndef brighten(image: np.ndarray, gain: float = 2.0) -> np.ndarray:\n    \"\"\"Multiplies the image by a gain.\"\"\"\n    return image * gain\n",
    )
    .unwrap();
    let found = lucem_runtime::scripts(&dir);
    assert_eq!(found.len(), 1);
    assert!(found[0].problems.is_empty(), "{:?}", found[0].problems);
    let (catalog, problems) = lucem_runtime::catalog(&found);
    assert!(problems.is_empty(), "{problems:?}");
    let spec = catalog.all().find(|o| o.id.contains("brighten")).expect("the script is in the catalog");
    assert!(spec.params.iter().any(|p| p.name == "gain"));
    let _ = std::fs::remove_dir_all(&dir);
}

/// The same runtime served: a client pairs with a code over WebTransport, lists lucem's ops and
/// runs the pipeline on the server's slide, as it would in process.
#[test]
fn a_paired_client_runs_a_pipeline_over_webtransport() {
    use kitchen_server::{Remote, RemoteOptions};
    let Some(target) = test_targets().into_iter().next() else { return };
    let dir = folder("served");
    let image = slide(&dir);
    let options = lucem_runtime::serve::ServeOptions::loopback(&dir);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async move {
            let (server, authority, problems) = lucem_runtime::serve::bind(&options, target).unwrap();
            assert!(problems.is_empty(), "{problems:?}");
            let code =
                lucem_runtime::serve::pairing_code(&authority, kitchen_network::pair::Permission::Control).unwrap();
            tx.send((server.url("127.0.0.1").unwrap(), server.serve_info().certificate_sha256.clone(), code)).unwrap();
            server.run().await;
        });
    });
    let (url, certificate_sha256, code) = rx.recv().unwrap();
    let remote_options = RemoteOptions { url, certificate_sha256 };
    let (remote, paired) = Remote::pair(&remote_options, &code, "tester").unwrap();
    assert!(!paired.token.is_empty());
    let me = Caller::new("anyone", "a notebook");
    let ops = remote.ops(&me, OpsFilter::default()).unwrap();
    assert!(ops.iter().any(|o| o.id == "lucem:label"));
    let filling = BTreeMap::from([(
        "image".to_string(),
        Source::Path {
            path: image,
            ty: PortType::Image.contract(),
            format: kitchen_contract::Format::parse("ome-zarr").unwrap(),
        },
    )]);
    let record =
        remote.wait(&me, &remote.run(&me, Target::Pipeline { pipeline: pipeline() }, filling).unwrap()).unwrap();
    assert_eq!(record.status, RunStatus::Succeeded, "{record:?}");
    assert_eq!(record.by, "tester", "the server records whom it let in");
    let objects = String::from_utf8(remote.read(&me, &record.outputs["cells.objects"]).unwrap()).unwrap();
    assert_eq!(objects.lines().count() - 1, 36);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A computer pairs on the runtime's own session with a code (its key made here, never sent), is
/// let in as itself at once, connects again with the certificate it got, and is refused once
/// revoked; a code works once.
#[test]
fn a_computer_pairs_for_a_certificate_and_is_refused_once_revoked() {
    use kitchen_network::auth::ClientIdentity;
    use kitchen_network::pair::Permission;
    use kitchen_server::{Remote, RemoteOptions};
    let Some(target) = test_targets().into_iter().next() else { return };
    let dir = folder("certified");
    let options = lucem_runtime::serve::ServeOptions::loopback(&dir);
    let (tx, rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build().unwrap();
        rt.block_on(async move {
            let (server, authority, _) = lucem_runtime::serve::bind(&options, target).unwrap();
            let code = lucem_runtime::serve::pairing_code(&authority, Permission::Read).unwrap();
            let sent = (server.url("127.0.0.1").unwrap(), server.serve_info().certificate_sha256.clone(), code);
            tx.send((sent, authority)).unwrap();
            server.run().await;
        });
    });
    let ((url, certificate_sha256, code), authority) = rx.recv().unwrap();
    assert!(url.ends_with("/lucem"), "lucem's own path: {url}");
    let options = RemoteOptions { url, certificate_sha256 };
    let (first, paired) = Remote::pair_certificate(&options, &code, "lab-pc").unwrap();
    assert_eq!(paired.permission, Permission::Read);
    assert_eq!(first.welcome().peer_name, "lab-pc");
    drop(first);
    assert!(Remote::pair_certificate(&options, &code, "again").is_err(), "a code works once");
    let identity = ClientIdentity::from_pem(paired.identity_pem.as_bytes()).unwrap();
    let remote = Remote::connect_with_certificate(&options, &identity).unwrap();
    assert_eq!(remote.welcome().server_name, "lucem");
    drop(remote);
    assert!(authority.clients().unwrap().iter().any(|c| c.name == "lab-pc" && c.active()));
    authority.revoke("lab-pc").unwrap();
    assert!(Remote::connect_with_certificate(&options, &identity).is_err(), "revoked: refused");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Example 03: a pipeline saved as a recipe with one parameter exposed is an op of the folder's
/// runtime; run with another value it gives other cells; its version is its pipeline's hash.
#[test]
fn a_recipe_is_an_op_and_runs_with_its_exposed_parameter() {
    use lucem_runtime::recipes::{Exposed, Recipe};
    let Some(target) = test_targets().into_iter().next() else { return };
    let caller = Caller::new("carla", "explore");
    let dir = folder("recipe");
    let image = slide(&dir);
    let (rt, _) = lucem_runtime::local(&dir, target, 1).unwrap();
    let recipe = Recipe {
        name: "cell_detect".into(),
        title: "Cell detect".into(),
        summary: "Blur, threshold, label".into(),
        pipeline: pipeline(),
        exposed: vec![Exposed { name: "threshold".into(), node: "mask".into(), param: "value".into() }],
        channels: BTreeMap::from([("image".to_string(), 0)]),
    };
    let spec = lucem_runtime::save_recipe(&rt, &dir, &recipe).unwrap();
    assert_eq!(spec.id, "recipe:cell_detect");
    assert!(spec.params.iter().any(|p| p.name == "threshold"), "{:?}", spec.params);
    assert!(matches!(&spec.source, kitchen_contract::OpSource::Recipe { hash } if hash.starts_with("sha256:")));
    assert!(rt.ops(&caller, OpsFilter::default()).unwrap().iter().any(|o| o.id == "recipe:cell_detect"));

    let filling = BTreeMap::from([(
        "image".to_string(),
        Source::Path {
            path: image,
            ty: PortType::Image.contract(),
            format: kitchen_contract::Format::parse("ome-zarr").unwrap(),
        },
    )]);
    let count = |threshold: f64| {
        let t = Target::Op {
            op: "recipe:cell_detect".into(),
            params: BTreeMap::from([("threshold".to_string(), ParamValue::Number(threshold))]),
        };
        let r = rt.wait(&caller, &rt.run(&caller, t, filling.clone()).unwrap()).unwrap();
        assert_eq!(r.status, RunStatus::Succeeded, "{r:?}");
        String::from_utf8(rt.read(&caller, &r.outputs["cells.objects"]).unwrap()).unwrap().lines().count() - 1
    };
    assert_eq!(count(0.5), 36);
    assert_eq!(count(5.0), 0, "nothing is that bright");
    // Another pipeline is another version
    let mut changed = recipe.clone();
    changed.pipeline.nodes.get_mut("blur").unwrap().params.insert("sigma".into(), ParamValue::Number(2.5));
    assert_ne!(changed.hash(), recipe.hash());
    // Read back from the folder
    let (saved, problems) = lucem_runtime::recipes::recipes(&dir);
    assert!(problems.is_empty() && saved == vec![recipe]);
    let _ = std::fs::remove_dir_all(&dir);
}

/// What a viewer asks a server (the page, after lucem-stream): the folder's images, one's
/// description, a tile read by region, a pipeline previewed on that tile (the engine's path and
/// lucem's tuned one agree), histology's own calls; nothing outside the folder.
#[test]
fn a_viewer_reads_sources_previews_and_calls_histology() {
    use kitchen_client::{Answer, Request, RuntimeError};
    let Some(target) = test_targets().into_iter().next() else { return };
    let me = Caller::new("viewer", "a page");
    let dir = folder("viewer");
    let _image = slide(&dir);
    let (rt, _) = lucem_runtime::local(&dir, target, 1).unwrap();
    let call = |r: Request| rt.call(&me, r);

    let Answer::Sources { sources } = call(Request::Sources).unwrap() else { panic!() };
    assert_eq!(sources.len(), 1);
    assert_eq!(sources[0].path, "cells.ome.zarr");
    let Answer::Described { description } = call(Request::SourceDescribe { path: "cells.ome.zarr".into() }).unwrap()
    else {
        panic!()
    };
    let info: lucem::io::description::ImageInfo = serde_json::from_value(description).unwrap();
    assert_eq!(info.levels[0][1..3], [H, W]);

    // A tile: 64 × 64 at (y, x) = (64, 64) of level 0, channel 0
    let Answer::Region { dtype, data, .. } = call(Request::SourceRange {
        path: "cells.ome.zarr".into(),
        array: "0/0".into(),
        start: vec![0, 64, 64],
        size: vec![1, 64, 64],
        compression: "".into(),
    })
    .unwrap() else {
        panic!()
    };
    assert_eq!((dtype.as_str(), data.len()), ("f32", 64 * 64 * 4));

    // The same tile, blurred: the engine's preview of a contract pipeline
    let mut g = Graph::new("lucem");
    g.sources.insert("image".into(), PortType::Image.contract());
    g.nodes.insert("blur".into(), Node::new("lucem:gaussian_blur").with("sigma", ParamValue::Number(2.0)));
    g.connect(Endpoint::source("image"), Endpoint::port("blur", "image"));
    g.outputs.insert("smooth".into(), Endpoint::port("blur", "image"));
    let filling = BTreeMap::from([(
        "image".to_string(),
        Source::Path {
            path: "cells.ome.zarr".into(),
            ty: PortType::Image.contract(),
            format: kitchen_contract::Format::parse("ome-zarr").unwrap(),
        },
    )]);
    let Answer::Previewed { outputs } = call(Request::Preview {
        target: Target::Pipeline { pipeline: g },
        filling: filling.clone(),
        start: vec![0, 64, 64],
        size: vec![1, 64, 64],
        options: BTreeMap::new(),
    })
    .unwrap() else {
        panic!()
    };
    assert_eq!(outputs.len(), 1);
    assert_eq!((outputs[0].name.as_str(), outputs[0].shape.as_slice()), ("smooth", &[64u64, 64][..]));

    // Histology's own calls
    let Answer::AppAnswer { body } =
        call(Request::AppCall { method: "hist.summary".into(), body: serde_json::json!({ "path": "cells.ome.zarr" }) })
            .unwrap()
    else {
        panic!()
    };
    assert_eq!(body["cells"], 0, "{body}");
    assert!(matches!(
        call(Request::AppCall { method: "other.thing".into(), body: serde_json::Value::Null }),
        Err(RuntimeError::Unsupported(_))
    ));

    // Nothing outside the folder
    for bad in ["../x.ome.zarr", "/etc/passwd"] {
        assert!(matches!(call(Request::SourceDescribe { path: bad.into() }), Err(RuntimeError::Forbidden(_))), "{bad}");
    }
    let _ = std::fs::remove_dir_all(&dir);
}

/// Every lucem op is in the catalog the canvas uses (none refused), and where lucem's graph lets
/// one op feed another, kitchen's types say the same: a drag the canvas allows is one the graph
/// keeps, and the other way round (pipeline-and-results I3: Otsu not connecting).
#[test]
fn every_op_is_in_the_catalog_and_its_types_agree_with_the_graph() {
    use lucem_operations::contract::op_id;
    let (catalog, problems) = lucem_runtime::catalog(&[]);
    assert!(problems.is_empty(), "refused: {problems:?}");
    let ops = lucem_operations::catalog();
    for a in &ops {
        let from = catalog.get(&op_id(a)).unwrap_or_else(|| panic!("{} is not in the catalog", a.title()));
        let out = &from.outputs[0].ty;
        for b in &ops {
            let to = catalog.get(&op_id(b)).unwrap();
            for (i, (want, name)) in b.inputs().iter().enumerate() {
                assert_eq!(
                    out.feeds(&to.inputs[i].ty),
                    a.output() == *want,
                    "{} → {}'s {name}: kitchen and lucem disagree",
                    a.title(),
                    b.title()
                );
            }
        }
    }
}
