//! Headless UI tests (dsp-kitchen's harness): the real app in a test window, a built-in sample
//! image (no data files), every frame laid out and hit-tested on the way.

use gpui_kit::{AnyWindowHandle, AppContext as _, Entity, TestAppContext};

use super::LucemApp;
use crate::data::store::{Arrangement, ViewKind};
use crate::navigation::route::Workspace;
use crate::test_support::{frame, open, open_sample, wait_until};

/// Closes whatever a command opened (Settings, the search, the help sheet), so the next starts
/// from the plain app.
fn reset(cx: &mut TestAppContext, window: AnyWindowHandle, app: &Entity<LucemApp>) {
    let shell = cx.update(|cx| app.read(cx).shell.clone());
    cx.update_window(window, |_, window, cx| {
        shell.update(cx, |s, cx| {
            s.show_settings(None, window, cx);
            s.set_overlay(None, window, cx);
            if s.search().is_some() {
                s.open_search(window, cx);
            }
        })
    })
    .unwrap();
}

/// The app opens, and every workspace draws, without and with an image.
#[gpui_kit::test]
fn every_workspace_draws(cx: &mut TestAppContext) {
    let (window, store, _app) = open(cx);
    for w in Workspace::ALL {
        cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(w, cx)));
        frame(cx, window);
    }
    open_sample(cx, window, &store);
    for w in Workspace::ALL {
        cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(w, cx)));
        frame(cx, window);
    }
}

/// Every command runs and the app draws after each (those that open a system file dialog or
/// quit aside; those that cannot run now say why, and those needing arguments say which).
#[gpui_kit::test]
fn every_command_runs(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    let commands = registry.all();
    assert!(commands.len() > 100, "every action is a command: {}", commands.len());
    // File dialogs, quitting, and the exports (they write files where the test runs)
    let dialog = [
        "file.open_image",
        "file.open_project",
        "file.save_in",
        "file.import_geojson",
        "script.from_file",
        "shell.quit",
        "file.new",
        "image.remove",
        "file.export_geojson",
        "analyze.export_csv",
    ];
    for c in commands.into_iter().filter(|c| !dialog.contains(&c.id.as_ref())) {
        let r =
            cx.update_window(window, |_, window, cx| registry.run(&c.id, serde_json::Value::Null, window, cx)).unwrap();
        if let Err(e) = r {
            assert!(!e.is_empty(), "{} says why it did not run", c.id);
        }
        frame(cx, window);
        reset(cx, window, &app);
    }
}

/// Every menu of every workspace names registered commands, its providers' entries too.
#[gpui_kit::test]
fn every_menu_entry_is_a_command(cx: &mut TestAppContext) {
    use kitchen_shell::MenuItem;
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    fn walk(items: &[MenuItem], registry: &kitchen_shell::Registry, cx: &gpui_kit::App, out: &mut Vec<String>) {
        for i in items {
            match i {
                MenuItem::Command(id) | MenuItem::Run { command: id, .. } => out.push(id.to_string()),
                MenuItem::Submenu { items, .. } => walk(items, registry, cx, out),
                MenuItem::Provided(p) => walk(&registry.provided(p, cx), registry, cx, out),
                _ => {}
            }
        }
    }
    let mut menus = crate::commands::explore_menus();
    menus.extend(kitchen_pipeline::PipelineWorkspace::menu_specs());
    menus.extend(crate::screens::analyze::AnalyzeView::menu_specs());
    let mut ids = Vec::new();
    cx.update(|cx| {
        for m in &menus {
            walk(&m.items, &registry, cx, &mut ids);
        }
        walk(&crate::commands::app_menu(), &registry, cx, &mut ids);
    });
    assert!(ids.len() > 80, "the menus hold the commands: {}", ids.len());
    for id in ids {
        assert!(registry.get(&id).is_some(), "{id} is registered");
    }
}

/// Settings chosen in the search opens (the command runs once the search has closed).
#[gpui_kit::test]
fn settings_opens_from_the_search(cx: &mut TestAppContext) {
    let (window, _store, app) = open(cx);
    let shell = cx.update(|cx| app.read(cx).shell.clone());
    cx.update_window(window, |_, window, cx| shell.update(cx, |s, cx| s.open_search(window, cx))).unwrap();
    let search = cx.update(|cx| shell.read(cx).search().expect("the search is open"));
    cx.update(|cx| search.update(cx, |_, cx| cx.emit(kitchen_shell::SearchEvent::Run("shell.settings".into()))));
    frame(cx, window);
    frame(cx, window);
    cx.update(|cx| {
        assert!(shell.read(cx).search().is_none(), "the search closed");
        assert_eq!(shell.read(cx).settings_section(), Some(0), "Settings opened");
    });
    // lucem's sections are there, after the frame's Appearance
    for (i, sec) in crate::screens::settings::Section::ALL.iter().enumerate() {
        assert_eq!(cx.update(|cx| shell.read(cx).settings_index(sec.title())), Some(i + 1));
        cx.update_window(window, |_, window, cx| shell.update(cx, |s, cx| s.show_settings(Some(i + 1), window, cx)))
            .unwrap();
        frame(cx, window);
    }
}

/// The workspace follows the store and the frame alike.
#[gpui_kit::test]
fn the_frame_and_the_store_share_the_workspace(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    let shell = cx.update(|cx| app.read(cx).shell.clone());
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx)));
    frame(cx, window);
    assert_eq!(cx.update(|cx| shell.read(cx).workspace_id()).as_ref(), "analyze");
    cx.update(|cx| shell.update(cx, |s, cx| s.set_workspace("pipeline", cx)));
    frame(cx, window);
    assert_eq!(cx.update(|cx| store.read(cx).workspace), Workspace::Pipeline);
}

/// Explore: a view of every kind is added, then every arrangement is applied.
#[gpui_kit::test]
fn explore_views_add_and_arrange(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    let explore = cx.update(|cx| app.read(cx).explore.clone());
    for kind in ViewKind::ALL {
        cx.update_window(window, |_, window, cx| explore.update(cx, |e, cx| e.add_view(kind, window, cx))).unwrap();
        frame(cx, window);
    }
    assert_eq!(cx.update(|cx| explore.read(cx).panels.len()), 1 + ViewKind::ALL.len());
    for how in Arrangement::ALL {
        cx.update_window(window, |_, window, cx| explore.update(cx, |e, cx| e.arrange(how, window, cx))).unwrap();
        frame(cx, window);
    }
}

/// Analyze: every plot kind is added beside the table, every arrangement applied, the table
/// closed and brought back.
#[gpui_kit::test]
fn analyze_views_add_arrange_and_close(cx: &mut TestAppContext) {
    use crate::screens::analyze::{PanelKind, PlotKind};
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx)));
    frame(cx, window);
    let analyze = cx.update(|cx| app.read(cx).analyze.clone());
    // Every plot kitchen-plot draws live, each drawn on the sample's table
    let live = PlotKind::live();
    for &kind in &live {
        cx.update_window(window, |_, window, cx| analyze.update(cx, |a, cx| a.add_plot(kind, window, cx))).unwrap();
        frame(cx, window);
    }
    assert_eq!(cx.update(|cx| analyze.read(cx).plot_panels.len()), live.len());
    for how in Arrangement::ALL {
        cx.update_window(window, |_, window, cx| analyze.update(cx, |a, cx| a.arrange(how, window, cx))).unwrap();
        frame(cx, window);
    }
    // The table leaves the dock and comes back
    let table = cx.update(|cx| analyze.read(cx).table_panel.clone().expect("the table is shown"));
    cx.update_window(window, |_, window, cx| {
        let dock = analyze.read(cx).dock.clone();
        dock.update(cx, |d, cx| d.remove_panel(table.clone(), window, cx));
        analyze.update(cx, |a, cx| a.removed(PanelKind::Table, cx));
    })
    .unwrap();
    frame(cx, window);
    assert!(cx.update(|cx| analyze.read(cx).table_panel.is_none()));
    cx.update_window(window, |_, window, cx| analyze.update(cx, |a, cx| a.add_table(window, cx))).unwrap();
    frame(cx, window);
    assert!(cx.update(|cx| analyze.read(cx).table_panel.is_some()));
}

/// A project saved in a folder writes its graph and its views beside it (`pipeline.json`,
/// `layout.json`); opened again in a new app, Explore's views and Analyze's plots come back.
#[gpui_kit::test]
fn a_saved_project_brings_back_its_views(cx: &mut TestAppContext) {
    use crate::screens::analyze::PlotKind;
    let folder = std::env::temp_dir().join(format!("lucem-ui-project-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    {
        let (window, store, app) = open(cx);
        open_sample(cx, window, &store);
        let explore = cx.update(|cx| app.read(cx).explore.clone());
        cx.update_window(window, |_, window, cx| explore.update(cx, |e, cx| e.add_view(ViewKind::Volume, window, cx)))
            .unwrap();
        cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx)));
        frame(cx, window);
        let analyze = cx.update(|cx| app.read(cx).analyze.clone());
        cx.update_window(window, |_, window, cx| analyze.update(cx, |a, cx| a.add_plot(PlotKind::Scatter, window, cx)))
            .unwrap();
        frame(cx, window);
        cx.update(|cx| store.update(cx, |s, cx| s.save_in(folder.clone(), cx)));
        frame(cx, window);
    }
    for f in
        [crate::domain::project::PROJECT_FILE, crate::domain::project::PIPELINE_FILE, crate::data::layout::LAYOUT_FILE]
    {
        assert!(folder.join(f).is_file(), "{f} written");
    }
    let layout = std::fs::read_to_string(folder.join(crate::data::layout::LAYOUT_FILE)).unwrap();
    // Plots by their catalog name (kitchen-plot's: "scatter")
    assert!(layout.contains("3D") && layout.contains("\"scatter\""), "the views are saved: {layout}");

    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(folder.join(crate::domain::project::PROJECT_FILE), cx)));
    for _ in 0..5 {
        frame(cx, window);
    }
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx)));
    for _ in 0..3 {
        frame(cx, window);
    }
    let explore = cx.update(|cx| app.read(cx).explore.clone());
    let analyze = cx.update(|cx| app.read(cx).analyze.clone());
    cx.update(|cx| {
        let kinds: Vec<ViewKind> = explore.read(cx).panels.iter().map(|p| p.read(cx).kind).collect();
        assert_eq!(kinds, vec![ViewKind::Plane, ViewKind::Volume], "Explore's views");
        assert_eq!(analyze.read(cx).plots.len(), 1, "Analyze's plot");
    });
    std::fs::remove_dir_all(&folder).ok();
}

/// What you do lands on the activity timeline: commands run show in Analyze's Activity view, on
/// your lane, with the workspace and how they were started.
#[gpui_kit::test]
fn the_activity_view_shows_what_was_done(cx: &mut TestAppContext) {
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    cx.update_window(window, |_, window, cx| {
        let _ = registry.run_as(
            kitchen_shell::activity::Actor::Person,
            "menu",
            "view.rulers",
            serde_json::Value::Null,
            window,
            cx,
        );
        let _ = registry.run_as(
            kitchen_shell::activity::Actor::Agent,
            "agent",
            "view.crosshair",
            serde_json::Value::Null,
            window,
            cx,
        );
    })
    .unwrap();
    cx.update(|cx| store.update(cx, |s, cx| s.set_workspace(Workspace::Analyze, cx)));
    frame(cx, window);
    let analyze = cx.update(|cx| app.read(cx).analyze.clone());
    cx.update_window(window, |_, window, cx| analyze.update(cx, |a, cx| a.add_activity(window, cx))).unwrap();
    frame(cx, window);
    let timeline = cx.update(|cx| analyze.read(cx).activity.clone().expect("the timeline is made"));
    let acts = cx.update(|cx| timeline.read(cx).activities().to_vec());
    // The log is the process's: other tests run Rulers too (from the app), so find this one's
    let rulers = acts
        .iter()
        .find(|a| a.title.as_ref() == "Rulers" && a.source.contains("menu"))
        .expect("the rulers command run from the menu is on the timeline");
    assert_eq!(rulers.lane.as_ref(), "You");
    assert!(rulers.source.contains("menu"), "{}", rulers.source);
    assert!(acts.iter().any(|a| a.lane.as_ref() == "Agent" && a.source.contains("agent")));
    assert!(acts.iter().any(|a| a.lane.as_ref() == "Focus"), "time in each workspace");
    assert!(cx.update(|cx| analyze.read(cx).activity_panel.is_some()));
}

/// What an agent does: looks (a snapshot with the shapes), draws a region and names its class.
/// (Running a histology step and waiting on its job is the histology plugin's test.)
#[gpui_kit::test]
fn an_agent_can_see_and_point(cx: &mut TestAppContext) {
    use serde_json::{Value, json};
    let (window, store, app) = open(cx);
    open_sample(cx, window, &store);
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    let run = |cx: &mut TestAppContext, id: &str, args: Value| {
        cx.update_window(window, |_, window, cx| registry.run(id, args, window, cx)).unwrap()
    };

    // A snapshot: a PNG, its size and the scale to image pixels
    let snap = run(cx, "view.snapshot", json!({"max_side": 256})).expect("snapshot");
    let png = snap["image"]["data"].as_str().expect("image data");
    assert!(png.starts_with("iVBOR"), "a base64 PNG");
    assert_eq!(snap["image"]["mime_type"], "image/png");
    let side = snap["snapshot_px"][0].as_u64().unwrap().max(snap["snapshot_px"][1].as_u64().unwrap());
    assert!(side <= 256, "fits the size asked: {side}");
    assert!(snap["image_px_per_snapshot_px"].as_f64().unwrap() >= 1.0);

    // Draw a region, then name its class (made when new)
    let drawn =
        run(cx, "shapes.draw", json!({"kind": "rect", "points": [[10.0, 10.0], [120.0, 90.0]], "class": "Region"}))
            .expect("drawn");
    let id = drawn["id"].as_str().expect("its id").to_string();
    assert!(!id.is_empty());
    run(cx, "shapes.set_class", json!({"ids": [id.clone()], "class": "Tissue core"})).expect("class set");
    frame(cx, window);
    let listed = run(cx, "shapes.list", json!({"class": "Tissue core"})).expect("listed");
    assert_eq!(listed["shapes"].as_array().map(Vec::len), Some(1));
    assert_eq!(listed["shapes"][0]["id"], json!(id));
    assert!(cx.update(|cx| store.read(cx).doc.class("Tissue core").is_some()), "the class was made");
    // Arguments that do not fit are refused with the reason
    assert!(run(cx, "shapes.draw", json!({"kind": "polygon", "points": [[0.0, 0.0]]})).is_err());
}

/// Example 03 of kitchen's standard: a pipeline built in the app is saved as a recipe with its
/// threshold exposed, pinned to Explore, and pressed on the shown image; the project's runtime
/// runs it and its labels come back as the image's objects, with their measurements.
#[cfg(not(target_family = "wasm"))]
#[gpui_kit::test]
fn a_pipeline_becomes_a_button(cx: &mut TestAppContext) {
    use lucem_operations::Op;
    use serde_json::json;
    let folder = std::env::temp_dir().join(format!("lucem-ui-recipe-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&folder);
    std::fs::create_dir_all(&folder).unwrap();
    // Round cells on a dark background, as an OME-Zarr image in the project's folder
    let (h, w) = (200usize, 210usize);
    let mut v = vec![0.05f32; h * w];
    for cy in (10..h).step_by(37) {
        for cx_ in (12..w).step_by(37) {
            for y in cy.saturating_sub(12)..(cy + 12).min(h) {
                for x in cx_.saturating_sub(12)..(cx_ + 12).min(w) {
                    let d2 = (y as f32 - cy as f32).powi(2) + (x as f32 - cx_ as f32).powi(2);
                    v[y * w + x] += (-d2 / 32.0).exp();
                }
            }
        }
    }
    let options = lucem::io::WriterOptions {
        name: "cells".into(),
        channels: vec!["nuclei".into()],
        shape: [1, h, w],
        chunks: [1, h, w],
        pixel_size_um: Some(0.5),
        z_spacing_um: None,
    };
    let zw = lucem::io::ZarrWriter::create::<f32>(folder.join("cells.ome.zarr"), options).unwrap();
    zw.write(0, [0, 0, 0], [1, h, w], &v).unwrap();
    let image = zw.finish::<f32>().unwrap();

    let (window, store, app) = open(cx);
    cx.update(|cx| store.update(cx, |s, cx| s.open(image.clone(), cx)));
    wait_until(cx, window, "the image", |cx| cx.update(|cx| store.read(cx).active_pyramid().is_some()));
    cx.update(|cx| store.update(cx, |s, cx| s.save_in(folder.clone(), cx)));
    // The pipeline: blur → threshold → label, on the shown channel
    for op in [Op::GaussianBlur { sigma: 1.5 }, Op::Threshold { value: 0.5 }, Op::Label {}] {
        cx.update(|cx| {
            store.update(cx, |s, cx| {
                let img = s.doc.active().cloned().unwrap();
                let view =
                    s.doc.graph.views().find(|v| s.doc.graph.images_of(&v.id).contains(&img.id)).map(|v| v.id.clone());
                s.execute(crate::domain::command::Command::ApplyOp { op, view, image: img.id.clone(), channel: 0 }, cx)
                    .unwrap();
            })
        });
    }
    frame(cx, window);
    let (label, threshold) = cx.update(|cx| {
        let s = store.read(cx);
        let id_of = |tag: &str| {
            s.doc
                .graph
                .nodes
                .iter()
                .find(|n| matches!(&n.kind, crate::domain::graph::NodeKind::Op { op, .. } if op.tag() == tag))
                .map(|n| n.id.clone())
                .unwrap()
        };
        (id_of("label"), id_of("threshold"))
    });
    cx.update(|cx| store.update(cx, |s, _| s.sel.node = Some(label.clone())));

    // Save it as a recipe (its threshold exposed), pin it, press it: as an agent would
    let registry = cx.update(|cx| app.read(cx).registry.clone());
    let run = |cx: &mut TestAppContext, id: &str, args: serde_json::Value| {
        cx.update_window(window, |_, window, cx| registry.run(id, args, window, cx)).unwrap()
    };
    let saved = run(
        cx,
        "pipeline.save_as_recipe",
        json!({ "name": "cell_detect", "title": "Cell detect", "expose": [format!("{threshold}.value")] }),
    )
    .expect("saved");
    assert_eq!(saved["op"], "recipe:cell_detect");
    assert!(folder.join(".lucem/recipes/cell_detect.json").is_file());
    assert_eq!(run(cx, "recipe.pin", json!({ "name": "cell_detect" })).unwrap()["pinned"], true);
    assert!(cx.update(|cx| store.read(cx).prefs.pinned_recipes.contains(&"cell_detect".to_string())));
    run(cx, "recipe.run", json!({ "name": "cell_detect", "params": { "value": 0.5 } })).expect("it starts");
    let img_id = cx.update(|cx| store.read(cx).doc.active_image.clone().unwrap());
    wait_until(cx, window, "the recipe's objects", |cx| {
        cx.update(|cx| store.read(cx).objects.cells.get(&img_id).is_some_and(|c| !c.is_empty()))
    });
    let cells = cx.update(|cx| store.read(cx).objects.cells[&img_id].clone());
    assert!(cells.len() >= 30, "{} objects", cells.len());
    assert!(cells.iter().all(|c| c.get("area").is_some_and(|a| a > 0.0)), "measured");
    assert!(folder.join(".lucem/runs").is_dir(), "the run is recorded in the project");
    let _ = std::fs::remove_dir_all(&folder);
}
