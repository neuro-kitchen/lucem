//! Runs on the page's server and taking a run's results into the project.

#[allow(unused_imports)]
use super::*;

pub(super) fn union_bounds(outlines: impl Iterator<Item = Vec<[f64; 2]>>) -> Option<(f64, f64, f64, f64)> {
    outlines
        .map(|o| lucem::objects::polygon::bounds(&o))
        .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))
}

/// Fetches a compact simplified sample of `kind` (`cells`, `tiles`) in 1 single RPC for quick
/// Analyze Region LOD summaries without downloading 10k–1M full polygons to the browser.
#[cfg(target_family = "wasm")]
pub(super) async fn server_objects_sample(
    link: &lucem_app_api::data::remote::PageLink,
    path: &str,
    kind: &str,
    limit: usize,
) -> Result<Vec<lucem::objects::HistObject>, String> {
    let mut answer = link
        .plugin_call(
            lucem_histology::service::PLUGIN,
            "objects",
            &serde_json::json!({ "path": path, "kind": kind, "offset": 0, "limit": limit, "simplify": true }),
        )
        .await
        .map_err(|e| e.to_string())?;
    let raw = answer.get_mut("objects").map(serde_json::Value::take).unwrap_or_default();
    serde_json::from_value(raw).map_err(|e| e.to_string())
}

/// The body of `Store::hist_run_on_server` (the trait method calls it).
#[cfg(target_family = "wasm")]
pub(super) fn run_on_server(store: &mut Store, actions: Vec<Action>, what: &str, cx: &mut Context<Store>) {
    let z = store.hist_selected_regions().first().map_or(0, |r| r.1);
    let Some(image) = store.doc.active_image.clone() else { return };
    let Some(link) = lucem_app_api::data::remote::page_link() else { return };
    let served = store
        .pyramids
        .get(&image)
        .and_then(|p| p.path.as_ref())
        .map(|p| p.to_string_lossy().into_owned())
        .and_then(|p| lucem_app_api::data::remote::split_remote(&p).map(|(_, s)| s.to_string()));
    let Some(path) = served else {
        return store.hist_report(
            false,
            "Histology in the page runs on the server's images: open one from the server",
            cx,
        );
    };
    let job = match lucem_app_api::data::jobs::start(HIST_JOB, what, false) {
        Ok(j) => j,
        Err(e) => return store.hist_report(false, format!("Wait: {e}"), cx),
    };
    store.plugins.hist_mut().started = Some(job.id);
    store.plugins.hist_mut().outcome = None;
    let mut a = store.hist_analysis(&image);
    let what = what.to_string();
    cx.notify();
    cx.spawn(async move |this, cx| {
        let (mut outcomes, mut error) = (Vec::new(), None);
        let mut cell_count = 0usize;
        let mut tile_count = 0usize;
        for (i, action) in actions.iter().enumerate() {
            if job.cancelled() {
                error = Some("cancelled".to_string());
                break;
            }
            job.set(&format!("{what} on the server ({}/{})", i + 1, actions.len()), None);
            let _ = this.update(cx, |_, cx| cx.notify());
            let mut body = serde_json::json!({ "path": path, "z": z, "action": action });
            if i == 0 {
                body["tissue"] = serde_json::json!(a.tissue);
            }
            let answer =
                link.plugin_call(lucem_histology::service::PLUGIN, "apply", &body).await.map_err(|e| e.to_string());
            match answer.and_then(|r| {
                serde_json::from_value::<Outcome>(r["outcome"].clone()).map(|o| (o, r)).map_err(|e| e.to_string())
            }) {
                Ok((o, r)) => {
                    if let Ok(regions) = serde_json::from_value(r["regions"].clone()) {
                        a.tissue = regions;
                    }
                    cell_count = r["cells"].as_u64().unwrap_or(0) as usize;
                    tile_count = r["tiles"].as_u64().unwrap_or(0) as usize;
                    outcomes.push(o);
                }
                Err(e) => {
                    error = Some(e);
                    break;
                }
            }
        }
        if !outcomes.is_empty() {
            // Record authoritative server counts immediately — canvas renders full-fidelity
            // overlays via server-side `hist/raster` viewport PNGs (QuPath/Cytomine pattern),
            // so the browser never freezes downloading 10k–1M JSON polygons!
            let _ = this.update(cx, |s, _| {
                if cell_count > 0 {
                    s.objects.remote_cells.insert(image.clone(), cell_count);
                } else {
                    s.objects.remote_cells.remove(&image);
                }
                if tile_count > 0 {
                    s.objects.remote_tiles.insert(image.clone(), tile_count);
                } else {
                    s.objects.remote_tiles.remove(&image);
                }
            });
            // Fetch a compact simplified sample (1 single fast RPC, <= 2,500 objects) for
            // instant Analyze Region LOD summaries & quick readout inspection.
            if cell_count > 0 {
                if let Ok(found) = server_objects_sample(&link, &path, "cells", 2_500).await {
                    a.cells = found;
                }
            }
            if tile_count > 0 {
                if let Ok(found) = server_objects_sample(&link, &path, "tiles", 2_500).await {
                    a.tiles = found;
                }
            }
        }
        let result = this.update(cx, |s, cx| s.hist_take(image, a, &actions[..outcomes.len()], &outcomes, error, cx));
        job.finish(result.unwrap_or_else(|e| Err(e.to_string())));
    })
    .detach();
}

/// The body of `Store::hist_take` (the trait method calls it).
pub(super) fn take_results(
    store: &mut Store,
    image: String,
    a: Analysis,
    done: &[Action],
    outcomes: &[Outcome],
    error: Option<String>,
    cx: &mut Context<Store>,
) -> Result<serde_json::Value, String> {
    let before: std::collections::HashSet<String> = store.doc.annotations.iter().map(|a| a.id.clone()).collect();
    for action in done {
        match action {
            Action::Tissue { .. } if !a.tissue.is_empty() => {
                let mut commands = Vec::new();
                if store.doc.class("Tissue").is_none() {
                    commands.push(Command::SetClass {
                        class: ClassDoc { name: "Tissue".into(), color: [120, 200, 120], visible: true, opacity: 1.0 },
                    });
                }
                let annotations: Vec<Annotation> = a
                    .tissue
                    .iter()
                    .map(|o| Annotation {
                        id: String::new(),
                        image: image.clone(),
                        shape: Shape::Polygon { points: o.clone() },
                        class: "Tissue".into(),
                        note: String::new(),
                        z: None,
                    })
                    .collect();
                commands.push(Command::AddAnnotations { annotations });
                let _ = store.execute(Command::Batch { commands }, cx);
            }
            Action::PixelClasses { classifier, .. } => {
                if let Some(m) = &a.class_map {
                    let colors: Vec<[u8; 3]> = m
                        .classes
                        .iter()
                        .map(|c| store.doc.class(c).map(|c| c.color).unwrap_or_else(|| hashed_color(c)))
                        .collect();
                    let mut bgra = vec![0u8; m.width * m.height * 4];
                    for (i, &k) in m.map.iter().enumerate() {
                        if k != 0 {
                            let [r, g, b] = colors[k as usize - 1];
                            bgra[i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, 110]);
                        }
                    }
                    let rect = [m.origin[0], m.origin[1], m.width as f64 * m.ds, m.height as f64 * m.ds];
                    let layer = ClassMap {
                        rect,
                        width: m.width,
                        height: m.height,
                        ds: m.ds,
                        map: m.map.clone(),
                        classes: m.classes.clone(),
                        areas: m.areas.clone(),
                        image: lucem_app_api::view::bgra_image(m.width, m.height, bgra),
                    };
                    store.objects.class_maps.insert(image.clone(), layer);
                    store.plugins.hist_mut().pixel_classifier = Some(classifier.clone());
                    store.objects.show_maps = true;
                }
            }
            Action::Density { .. } => {
                if let Some(d) = &a.density {
                    let mut bgra = vec![0u8; d.map.width * d.map.height * 4];
                    for (i, &v) in d.map.values.iter().enumerate() {
                        if v > 0.0 {
                            let t = v / d.max;
                            let [r, g, b] = lucem_app_api::view::ColormapLut::Inferno.sample_rgb(t);
                            bgra[i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, (90.0 + 120.0 * t) as u8]);
                        }
                    }
                    let rect = [
                        d.map.origin[0],
                        d.map.origin[1],
                        d.map.width as f64 * d.map.ds,
                        d.map.height as f64 * d.map.ds,
                    ];
                    store.objects.density_maps.insert(
                        image.clone(),
                        DensityLayer {
                            rect,
                            max: d.max,
                            label: d.label.clone(),
                            image: lucem_app_api::view::bgra_image(d.map.width, d.map.height, bgra),
                        },
                    );
                    store.objects.show_maps = true;
                }
            }
            _ => {}
        }
        store.hist_record(action.clone(), cx);
    }
    if !done.is_empty() {
        for (map, list) in [(&mut store.objects.cells, a.cells), (&mut store.objects.tiles, a.tiles)] {
            if list.is_empty() {
                map.remove(&image);
            } else {
                map.insert(image.clone(), std::sync::Arc::new(list));
            }
        }
        store.plugins.hist_mut().classifier = a.classifier;
        store.plugins.hist_mut().tile_classifier = a.tile_classifier;
        store.objects.rev += 1;
        store.hist_persist(vec![image], cx);
    }
    let said: Vec<String> = outcomes.iter().map(Outcome::summary).collect();
    // The shapes the steps made (tissue regions), for whoever asked
    let created: Vec<serde_json::Value> = store
        .doc
        .annotations
        .iter()
        .filter(|a| !before.contains(&a.id))
        .map(|a| {
            let (x0, y0, x1, y1) = a.shape.bounds();
            serde_json::json!({ "id": a.id, "class": a.class, "bbox_px": [x0, y0, x1, y1] })
        })
        .collect();
    let result = match error {
        Some(e) if e.contains("cancelled") => {
            store.hist_report(false, "Cancelled: what was there before is kept", cx);
            Err("cancelled: what was there before is kept".to_string())
        }
        Some(e) => {
            let msg = if said.is_empty() { e } else { format!("{}; then: {e}", said.join("; ")) };
            store.hist_report(false, msg.clone(), cx);
            Err(msg)
        }
        None => {
            store.hist_report(true, said.join("; "), cx);
            Ok(serde_json::json!({ "summary": said.join("; "), "steps": outcomes, "created": created }))
        }
    };
    cx.notify();
    result
}
