//! Histology's steps on the app's store (`HistStore for Store`): running, taking results, stains, cells,
//! classifiers, hotspots, export, saving and loading.

#[allow(unused_imports)]
use super::*;

impl HistStore for Store {
    /// The outcome of a histology step: under its button in the panel, and on the status bar.
    /// A lost GPU is said in plain words and the device is dropped (it opens again on the next
    /// run, never in a loop).
    fn hist_report(&mut self, ok: bool, msg: impl Into<String>, cx: &mut Context<Self>) {
        let mut msg = msg.into();
        if !ok && is_device_lost(&msg) {
            self.drop_device(cx);
            msg = DEVICE_LOST.to_string();
        }
        self.plugins.hist_mut().outcome = Some((ok, msg.clone()));
        self.set_status(msg, cx);
    }

    /// Records a step of the session (on the shown image) and saves it with the project.
    fn hist_record(&mut self, action: lucem_histology::session::Action, cx: &mut Context<Self>) {
        let name = self.doc.active().map(|i| i.name.clone()).unwrap_or_default();
        self.plugins.hist_mut().session.push(&name, action);
        let Some(folder) = self.folder() else { return };
        let session = self.plugins.hist_mut().session.clone();
        cx.background_spawn(async move {
            let _ = session.save(&super::session_file(&folder));
        })
        .detach();
    }

    /// Whether the image is brightfield (RGB stains) rather than fluorescence.
    fn hist_is_brightfield(&self, image: &str) -> bool {
        !matches!(self.hist_stains(image), StainChoice::Fluorescence(_))
    }

    /// The nucleus detector: a model id, or `None` for the threshold.
    fn hist_set_detector(&mut self, id: Option<String>, cx: &mut Context<Self>) {
        self.plugins.hist_mut().detector = id;
        self.plugins.hist_mut().outcome = None;
        cx.notify();
    }

    /// Stops the running step after its current tile.
    fn hist_cancel(&mut self, cx: &mut Context<Self>) {
        lucem_app_api::data::jobs::cancel(HIST_JOB);
        cx.notify();
    }

    /// Whether a histology step is running.
    fn hist_busy(&self) -> Option<lucem_app_api::data::jobs::Job> {
        lucem_app_api::data::jobs::of(HIST_JOB)
    }

    /// The stains used for `image` (chosen, else guessed: RGB is H-DAB, else fluorescence with
    /// nuclei on the channel named like a nuclear stain, else the first).
    fn hist_stains(&self, image: &str) -> StainChoice {
        if let Some(c) = self.plugins.hist().stains.get(image) {
            return c.clone();
        }
        let Some(p) = self.pyramids.get(image) else { return StainChoice::HDab };
        if p.channels.len() == 3 && p.channels.iter().all(|c| c.range.1 <= 255.0) {
            return StainChoice::HDab;
        }
        let nuclear = p
            .channels
            .iter()
            .position(|c| ["dapi", "hoechst", "nuc", "dna"].iter().any(|k| c.label.to_lowercase().contains(k)))
            .unwrap_or(0);
        StainChoice::Fluorescence(nuclear)
    }

    fn hist_set_stains(&mut self, choice: StainChoice, cx: &mut Context<Self>) {
        if let Some(img) = self.doc.active_image.clone() {
            self.plugins.hist_mut().stains.insert(img, choice);
            cx.notify();
        }
    }

    /// The selected region annotations of the shown image (their outlines, level-0 px, and plane).
    fn hist_selected_regions(&self) -> Vec<(Vec<[f64; 2]>, usize)> {
        let Some(img) = self.doc.active_image.as_deref() else { return Vec::new() };
        self.doc
            .annotations
            .iter()
            .filter(|a| a.image == img && self.sel.shapes.contains(&a.id) && a.shape.is_region())
            .map(|a| (a.shape.outline(), a.z.unwrap_or(0)))
            .collect()
    }

    /// Starts a histology job on the shown image: its id, pyramid and device, and the job (a
    /// second GPU job is refused, saying what runs).
    fn hist_job(
        &mut self,
        what: &str,
        cx: &mut Context<Self>,
    ) -> Option<(
        String,
        Arc<lucem::io::Pyramid>,
        Arc<lucem_app_api::data::device::Device>,
        lucem_app_api::data::jobs::JobHandle,
    )> {
        let image = self.doc.active_image.clone()?;
        let Some(p) = self.pyramids.get(&image).cloned() else {
            self.hist_report(false, "The image is still opening", cx);
            return None;
        };
        if p.pixel_size_um.is_none() {
            self.hist_report(false, "Histology needs the image's pixel size (µm): it has none", cx);
            return None;
        }
        let Some(device) = self.device.clone() else {
            self.ensure_device(cx);
            self.hist_report(false, "Starting the device; try again when it is up", cx);
            return None;
        };
        let job = match lucem_app_api::data::jobs::start(HIST_JOB, what, true) {
            Ok(j) => j,
            Err(e) => {
                self.hist_report(false, format!("Wait: {e}"), cx);
                return None;
            }
        };
        self.plugins.hist_mut().outcome = None;
        cx.notify();
        Some((image, p, device, job))
    }

    /// The analysis of `image` as the engine takes it: its tissue (`Tissue` annotations), cells,
    /// tiles and classifiers.
    fn hist_analysis(&self, image: &str) -> Analysis {
        Analysis {
            tissue: self
                .doc
                .annotations_of(image)
                .filter(|a| a.class == "Tissue" && a.shape.is_region())
                .map(|a| a.shape.outline())
                .collect(),
            cells: self.objects.cells.get(image).map(|c| c.to_vec()).unwrap_or_default(),
            tiles: self.objects.tiles.get(image).map(|t| t.to_vec()).unwrap_or_default(),
            classifier: self.plugins.hist().classifier.clone(),
            tile_classifier: self.plugins.hist().tile_classifier.clone(),
            ..Default::default()
        }
    }

    /// Runs `actions` on the shown image through the engine (the one way a step runs: the same
    /// as `lucem session run` and an agent), in the background as one job; the results come
    /// back into the project and each step done is recorded in the session.
    fn hist_run(&mut self, actions: Vec<Action>, what: &str, cx: &mut Context<Self>) {
        // In a browser page (both `lucem runtime --web` and the standalone GitHub Pages engine
        // worker), histology runs through the page's link (server or engine worker) so it never
        // blocks the browser main thread on `Atomics.wait`.
        #[cfg(target_family = "wasm")]
        if lucem_app_api::data::remote::page_link().is_some() {
            return self.hist_run_on_server(actions, what, cx);
        }
        let z = self.hist_selected_regions().first().map_or(0, |r| r.1);
        let Some((image, p, device, job)) = self.hist_job(what, cx) else { return };
        self.plugins.hist_mut().started = Some(job.id);
        let mut a = self.hist_analysis(&image);
        let (tx, rx) = async_channel::unbounded::<()>();
        let task = cx.background_spawn(async move {
            let mut models = AppModels;
            let mut outcomes = Vec::new();
            let mut error = None;
            {
                let mut progress = |what: &str, f: Option<f32>| {
                    job.set(what, f);
                    let _ = tx.try_send(());
                };
                for action in &actions {
                    let mut ctx = Ctx {
                        client: &device.client,
                        pyramid: &p,
                        z,
                        models: &mut models,
                        progress: &mut progress,
                        cancel: &job.cancel,
                    };
                    match apply(&mut ctx, &mut a, action) {
                        Ok(o) => outcomes.push(o),
                        Err(e) => {
                            error = Some(e.to_string());
                            break;
                        }
                    }
                }
            }
            // The job stays open until its results are in the project (see below)
            (a, actions, outcomes, error, job)
        });
        // Redrawn as the job moves on
        cx.spawn(async move |this, cx| {
            while rx.recv().await.is_ok() {
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    return;
                }
            }
        })
        .detach();
        cx.spawn(async move |this, cx| {
            let (a, actions, outcomes, error, job) = task.await;
            let result =
                this.update(cx, |s, cx| s.hist_take(image, a, &actions[..outcomes.len()], &outcomes, error, cx));
            // What an agent waiting on the job reads: each step's outcome, the shapes made
            job.finish(result.unwrap_or_else(|e| Err(e.to_string())));
            drop(job);
        })
        .detach();
    }

    /// [`Self::hist_run`] in the page a container serves: each step runs in the server's `hist`
    /// plugin (the page's tissue regions sent with the first, as people edited them); the
    /// regions and objects come back into the project as a local run's do. Pixel-class and
    /// density maps stay on the server for now (their summaries are reported).
    #[cfg(target_family = "wasm")]
    fn hist_run_on_server(&mut self, actions: Vec<Action>, what: &str, cx: &mut Context<Self>) {
        run_on_server(self, actions, what, cx)
    }

    /// Takes a run's results into the project: objects, classifiers, tissue annotations, maps;
    /// records each step done and reports.
    fn hist_take(
        &mut self,
        image: String,
        a: Analysis,
        done: &[Action],
        outcomes: &[Outcome],
        error: Option<String>,
        cx: &mut Context<Self>,
    ) -> Result<serde_json::Value, String> {
        take_results(self, image, a, done, outcomes, error, cx)
    }

    /// Fits the stains to the (first) selected region.
    fn hist_estimate_stains(&mut self, cx: &mut Context<Self>) {
        let Some((outline, z)) = self.hist_selected_regions().into_iter().next() else {
            return self.hist_report(
                false,
                "Select a region with both stains (and some background) to fit the stains to",
                cx,
            );
        };
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(p) = self.pyramids.get(&image).cloned() else { return };
        if p.channels.len() < 3 {
            return self.hist_report(false, "Stains are fitted to RGB (brightfield) images", cx);
        }
        let names = match self.hist_stains(&image) {
            StainChoice::HE => ("Hematoxylin".to_string(), "Eosin".to_string()),
            _ => ("Hematoxylin".to_string(), "DAB".to_string()),
        };
        let job = match lucem_app_api::data::jobs::start(HIST_JOB, "Fitting the stains", false) {
            Ok(j) => j,
            Err(e) => return self.hist_report(false, format!("Wait: {e}"), cx),
        };
        let task = cx.background_spawn(async move {
            let _job = job;
            let (x0, y0, x1, y1) = lucem::objects::polygon::bounds(&outline);
            let level = (0..p.levels.len())
                .find(|&l| (x1 - x0).max(y1 - y0) / p.levels[l].downsample <= 2048.0)
                .unwrap_or(p.coarsest());
            let l = &p.levels[level];
            let (x, y) = ((x0.max(0.0) / l.downsample) as usize, (y0.max(0.0) / l.downsample) as usize);
            let (w, h) = (
                ((x1 - x0) / l.downsample).ceil().max(1.0) as usize,
                ((y1 - y0) / l.downsample).ceil().max(1.0) as usize,
            );
            let planes: Vec<Vec<f32>> = (0..3)
                .map(|c| p.read_region_at(level, c, z, x, y, w, h).map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?;
            let scale: Vec<f32> = (0..3).map(|c| 255.0 / p.channels[c].range.1.max(1e-6)).collect();
            let rgb: Vec<u8> = (0..w * h)
                .flat_map(|i| (0..3).map(move |c| (i, c)))
                .map(|(i, c)| (planes[c][i] * scale[c]).round().clamp(0.0, 255.0) as u8)
                .collect();
            let bg = estimate_background(&rgb);
            estimate_macenko(&rgb, bg, (&names.0, &names.1), 0.15, 1.0).map_err(|e| e.to_string())
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| {
                match r {
                    Ok(v) => {
                        let msg = format!(
                            "Stains fitted: {}",
                            v.stains
                                .iter()
                                .take(2)
                                .map(|st| format!("{} ({:.2}, {:.2}, {:.2})", st.name, st.od[0], st.od[1], st.od[2]))
                                .collect::<Vec<_>>()
                                .join(", ")
                        );
                        s.plugins.hist_mut().stains.insert(image, StainChoice::Estimated(v));
                        s.hist_report(true, msg, cx);
                    }
                    Err(e) => s.hist_report(false, format!("Fitting the stains: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Finds the tissue at a coarse level; its regions become `Tissue` annotations.
    fn hist_detect_tissue(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let brightfield = !matches!(self.hist_stains(&image), StainChoice::Fluorescence(_));
        self.hist_run(
            vec![Action::Tissue { settings: lucem_hist::tissue::TissueSettings { brightfield, ..Default::default() } }],
            "Finding the tissue",
            cx,
        );
    }

    /// Detects cells inside the selected region annotations (tile by tile on the device); they
    /// replace the image's cells inside those regions.
    fn hist_detect_cells(&mut self, cx: &mut Context<Self>) {
        let regions = self.hist_selected_regions();
        if regions.is_empty() {
            return self.hist_report(false, "Select one or more region annotations (or draw one) to find cells in", cx);
        }
        let stains = self.doc.active_image.as_deref().map(|i| self.hist_stains(i)).unwrap_or(StainChoice::HDab);
        // A model plugin finds the nuclei, when one is chosen
        if let Some(id) = self.plugins.hist().detector.clone() {
            let id = &id;
            match self.ml.nucleus_models().into_iter().find(|(_, m)| &m.id == id) {
                None => {
                    return self.hist_report(
                        false,
                        format!("The nucleus model {id:?} is not found: Settings → Models (or choose Threshold)"),
                        cx,
                    );
                }
                Some((_, m)) if !m.installed => {
                    return self.hist_report(
                        false,
                        format!("{} is not installed: Settings → Models → Install", m.name),
                        cx,
                    );
                }
                Some(_) => {}
            }
        }
        let model = self.plugins.hist_mut().detector.clone();
        let auto =
            model.is_none() && self.plugins.hist_mut().auto_threshold && matches!(stains, StainChoice::Fluorescence(_));
        let action = Action::Cells {
            within: Within::Regions { outlines: regions.into_iter().map(|(o, _)| o).collect() },
            staining: stains.staining(),
            detection: self.plugins.hist_mut().detection.clone(),
            auto_threshold: auto,
            model: model.clone(),
        };
        self.hist_run(vec![action], if model.is_some() { "Finding cells with the model" } else { "Finding cells" }, cx);
    }

    /// The shown image's classed annotations an object classifier learns from (regions and
    /// points; not `Tissue`, `Region`, `Measurement`, `Hotspot`).
    fn hist_examples(&self, image: &str) -> Vec<Example> {
        self.doc
            .annotations_of(image)
            .filter(|a| !NOT_TRAINING.contains(&a.class.as_str()))
            .filter_map(|a| match &a.shape {
                Shape::Point { x, y } => Some(Example::Point([*x, *y], a.class.clone())),
                s if s.is_region() => Some(Example::Region(s.outline(), a.class.clone())),
                _ => None,
            })
            .collect()
    }

    /// Trains Random Trees on the shown image's cells (and, separately, its superpixel tiles)
    /// from its classed annotations; applying them is the step (the engine).
    fn hist_train_classifier(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let examples = self.hist_examples(&image);
        let mut actions = Vec::new();
        let mut errors = Vec::new();
        for tiles in [false, true] {
            let list = if tiles { self.objects.tiles.get(&image) } else { self.objects.cells.get(&image) };
            let Some(objects) = list.filter(|c| !c.is_empty()) else { continue };
            match train_random_trees(
                objects,
                &examples,
                &FeatureChoice::All,
                false,
                None,
                &lucem_hist::forest::ForestSettings::default(),
            ) {
                Ok(classifier) => actions.push(Action::ClassifyObjects { classifier, tiles }),
                Err(e) => errors.push(format!("{}: {e}", if tiles { "tiles" } else { "cells" })),
            }
        }
        if actions.is_empty() {
            return self.hist_report(
                false,
                if errors.is_empty() {
                    "Find cells or superpixels first".to_string()
                } else {
                    format!("{} — draw regions or points of each class over the objects, then train", errors.join("; "))
                },
                cx,
            );
        }
        self.hist_run(actions, "Classifying", cx);
    }

    /// Intensity classes of the shown image's cells.
    fn hist_apply_intensity(&mut self, cx: &mut Context<Self>) {
        let thresholds = self.plugins.hist_mut().intensity.clone();
        self.hist_run(vec![Action::Intensity { thresholds }], "Scoring intensity", cx);
    }

    /// The `count` densest places of the shown image's cells (within 50 µm) as point
    /// annotations of class `Hotspot`.
    fn hist_hotspots(&mut self, count: usize, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(um) = self.pyramids.get(&image).and_then(|p| p.pixel_size_um) else { return };
        let Some(cells) = self.objects.cells.get(&image).filter(|c| !c.is_empty()) else {
            return self.hist_report(false, "Find cells first", cx);
        };
        let b = cells.iter().map(|c| c.centroid).fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
            (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
        });
        let s = lucem_hist::density::DensitySettings { pixel_um: 10.0, radius_um: 50.0, ..Default::default() };
        let map = lucem_hist::density::density_map(cells, (b.0, b.1, b.2 + 1.0, b.3 + 1.0), um, &s);
        let spots = lucem_hist::density::hotspots(&map, count, 200.0, 1.0, um);
        let mut commands = Vec::new();
        if self.doc.class("Hotspot").is_none() {
            commands.push(Command::SetClass {
                class: ClassDoc { name: "Hotspot".into(), color: [255, 80, 200], visible: true, opacity: 1.0 },
            });
        }
        let annotations: Vec<Annotation> = spots
            .iter()
            .map(|(p, v)| Annotation {
                id: String::new(),
                image: image.clone(),
                shape: Shape::Point { x: p[0], y: p[1] },
                class: "Hotspot".into(),
                note: format!("{v:.0} cells within 50 µm"),
                z: None,
            })
            .collect();
        let n = annotations.len();
        commands.push(Command::AddAnnotations { annotations });
        if self.execute(Command::Batch { commands }, cx).is_ok() {
            self.hist_report(true, format!("{n} hotspot(s) marked"), cx);
        }
    }

    /// Writes the shown image's analysis to its output store (in the background): inside its
    /// OME-Zarr when it can be written, else `<project>/analysis/<image>.lucem.zarr` —
    /// `labels/cells`, `labels/nuclei`, `lucem/cells.parquet`, `lucem/tiles.parquet`,
    /// `lucem/shapes.parquet` (GeoParquet), `lucem/provenance.json` (the session, the pipeline,
    /// the version).
    fn hist_export(&mut self, cx: &mut Context<Self>) {
        #[cfg(target_family = "wasm")]
        return self.hist_report(false, "Exporting is done by the desktop app or the server for now", cx);
        #[cfg(not(target_family = "wasm"))]
        self.hist_export_native(cx);
    }

    #[cfg(not(target_family = "wasm"))]
    fn hist_export_native(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active().cloned() else { return };
        let Some(p) = self.pyramids.get(&img.id).cloned() else { return };
        let Some(um) = p.pixel_size_um else {
            return self.hist_report(false, "Export needs the image's pixel size (µm)", cx);
        };
        let cells = self.objects.cells.get(&img.id).cloned().unwrap_or_default();
        let tiles = self.objects.tiles.get(&img.id).cloned().unwrap_or_default();
        if cells.is_empty() && tiles.is_empty() {
            return self.hist_report(false, "Find cells or superpixels first: there is nothing to export", cx);
        }
        let folder = self.folder();
        let image_path = lucem_app_api::domain::project::ProjectDoc::resolve(&img.path, folder.as_deref());
        let fallback = folder.clone().or_else(|| std::env::current_dir().ok()).unwrap_or_default().join("analysis");
        let hier = self.hierarchy(&img.id);
        let cell_regions = hier.object_parent.clone();
        let tile_h = lucem_app_api::domain::hierarchy::Hierarchy::build(self.doc.annotations_of(&img.id), &tiles);
        let tile_regions = tile_h.object_parent.clone();
        let regions: Vec<(String, String, Vec<[f64; 2]>)> = self
            .doc
            .annotations_of(&img.id)
            .filter(|a| a.shape.is_region())
            .map(|a| (a.id.clone(), a.class.clone(), a.shape.outline()))
            .collect();
        self.hist_record(lucem_histology::session::Action::Export, cx);
        let provenance = serde_json::json!({
            "lucem": env!("CARGO_PKG_VERSION"),
            "run": "lucem app",
            "session": self.plugins.hist_mut().session,
            "pipeline": self.doc.graph,
        });
        let job = match lucem_app_api::data::jobs::start("export", "Exporting", false) {
            Ok(j) => j,
            Err(e) => return self.hist_report(false, format!("Wait: {e}"), cx),
        };
        cx.notify();
        let name = img.name.clone();
        let task = cx.background_spawn(async move {
            use lucem_histology::output;
            let _job = job;
            let store = output::store_for(&image_path, &name, &fallback);
            if store != image_path {
                output::ensure_group(&store).map_err(|e| e.to_string())?;
            }
            if !cells.is_empty() {
                output::write_objects(&store, "cells", &cells, &cell_regions, um).map_err(|e| e.to_string())?;
                output::write_labels(&store, "cells", &cells, false, (p.width(), p.height()), Some(um))
                    .map_err(|e| e.to_string())?;
                output::write_labels(&store, "nuclei", &cells, true, (p.width(), p.height()), Some(um))
                    .map_err(|e| e.to_string())?;
            }
            if !tiles.is_empty() {
                output::write_objects(&store, "tiles", &tiles, &tile_regions, um).map_err(|e| e.to_string())?;
            }
            let shapes: Vec<output::RegionShape> =
                regions.iter().map(|(id, class, o)| output::RegionShape { id, class, outline: o }).collect();
            output::write_shapes(&store, &[cells.as_slice(), tiles.as_slice()].concat(), &shapes)
                .map_err(|e| e.to_string())?;
            output::write_provenance(&store, &image_path, &provenance).map_err(|e| e.to_string())?;
            Ok::<_, String>((store, cells.len(), tiles.len()))
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| {
                match r {
                    Ok((store, c, t)) => s.hist_report(
                        true,
                        format!(
                            "{c} cells, {t} tiles → {} (labels, Parquet tables, GeoParquet shapes, provenance)",
                            lucem_app_api::domain::paths::short_path(&store)
                        ),
                        cx,
                    ),
                    Err(e) => s.hist_report(false, format!("Export failed: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn hist_clear(&mut self, cx: &mut Context<Self>) {
        if let Some(img) = self.doc.active_image.clone() {
            self.objects.cells.remove(&img);
            self.objects.tiles.remove(&img);
            self.objects.remote_cells.remove(&img);
            self.objects.remote_tiles.remove(&img);
            self.objects.rev += 1;
            self.hist_persist(vec![img], cx);
            self.hist_report(true, "Cells and tiles cleared", cx);
            cx.notify();
        }
    }

    /// Writes the histology settings and the objects of `images` into the project's folder (in
    /// the background); nothing until the project is saved somewhere.
    fn hist_persist(&mut self, images: Vec<String>, cx: &mut Context<Self>) {
        let Some(folder) = self.folder() else { return };
        let doc = HistDoc {
            stains: self.plugins.hist_mut().stains.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            detection: self.plugins.hist_mut().detection.clone(),
            auto_threshold: self.plugins.hist_mut().auto_threshold,
            intensity: Some(self.plugins.hist_mut().intensity.clone()),
            classifier: self.plugins.hist_mut().classifier.clone(),
            tile_classifier: self.plugins.hist_mut().tile_classifier.clone(),
            superpixel: self.plugins.hist_mut().superpixel.clone(),
            pixel_classifier: self.plugins.hist_mut().pixel_classifier.clone(),
            pixel_um: self.plugins.hist_mut().pixel_um,
            density: self.plugins.hist_mut().density.clone(),
            detector: self.plugins.hist_mut().detector.clone(),
        };
        // The objects are the app's (saved with its object layers)
        self.objects_persist(images, cx);
        let task = cx.background_spawn(async move {
            std::fs::create_dir_all(histology_dir(&folder)).map_err(|e| e.to_string())?;
            let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
            std::fs::write(histology_dir(&folder).join("settings.json"), text).map_err(|e| e.to_string())?;
            Ok::<_, String>(())
        });
        cx.spawn(async move |this, cx| {
            if let Err(e) = task.await {
                let _ = this.update(cx, |s, cx| s.set_status(format!("Histology not saved: {e}"), cx));
            }
        })
        .detach();
    }

    /// Saves every image's histology (when the project is saved somewhere new).
    fn hist_persist_all(&mut self, cx: &mut Context<Self>) {
        let images: Vec<String> = self.doc.images.iter().map(|i| i.id.clone()).collect();
        self.hist_persist(images, cx);
    }

    /// Reads the project's histology (in the background) after it opens.
    fn hist_load(&mut self, cx: &mut Context<Self>) {
        *self.plugins.hist_mut() = HistState::default();
        let Some(folder) = self.folder() else { return };
        let task = cx.background_spawn(async move { load_folder(&folder) });
        cx.spawn(async move |this, cx| {
            let (st, errors) = task.await;
            let _ = this.update(cx, |s, cx| {
                *s.plugins.hist_mut() = st;
                if !errors.is_empty() {
                    s.set_status(format!("Histology not read: {}", errors.join("; ")), cx);
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Trains the pixel classifier from the shown image's classed regions and brush strokes;
    /// classing the selected regions (or where it was trained) is the step (the engine): the
    /// class map becomes a layer and its areas are measured.
    fn hist_train_pixels(&mut self, cx: &mut Context<Self>) {
        train_pixels(self, cx)
    }

    /// The shown image's class map as region annotations of its classes (undoable).
    fn hist_class_regions(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(m) = self.objects.class_maps.get(&image) else {
            return self.hist_report(false, "Train the pixel classifier first", cx);
        };
        let um = self.pyramids.get(&image).and_then(|p| p.pixel_size_um).unwrap_or(1.0);
        let px_um2 = (m.ds * um) * (m.ds * um);
        // Pieces under 100 µm² dropped, holes under 100 µm² filled
        let min_px = (100.0 / px_um2).max(4.0);
        let grid = lucem_hist::raster::Grid::new(m.width, m.height, [m.rect[0], m.rect[1]], m.ds);
        let mut annotations = Vec::new();
        for (k, class) in m.classes.iter().enumerate() {
            for poly in lucem_hist::pixel::class_regions(&m.map, grid, k as u8 + 1, min_px, min_px) {
                annotations.push(Annotation {
                    id: String::new(),
                    image: image.clone(),
                    shape: Shape::Polygon { points: poly },
                    class: class.clone(),
                    note: "pixel classifier".into(),
                    z: None,
                });
            }
        }
        if annotations.is_empty() {
            return self.hist_report(false, "The class map has no region large enough", cx);
        }
        let n = annotations.len();
        if self.execute(Command::AddAnnotations { annotations }, cx).is_ok() {
            self.hist_report(
                true,
                format!("{n} class region(s) added (note \"pixel classifier\"); Ctrl+Z removes them"),
                cx,
            );
        }
    }

    fn hist_remove_maps(&mut self, cx: &mut Context<Self>) {
        if let Some(img) = self.doc.active_image.clone() {
            self.objects.class_maps.remove(&img);
            self.objects.density_maps.remove(&img);
            self.objects.rev += 1;
            cx.notify();
        }
    }

    /// SLIC superpixels inside the selected regions: tiles with measurements, classified by the
    /// tile classifier when there is one; they replace the tiles inside those regions.
    fn hist_superpixels(&mut self, cx: &mut Context<Self>) {
        let regions = self.hist_selected_regions();
        if regions.is_empty() {
            return self.hist_report(false, "Select one or more region annotations to cut into superpixels", cx);
        }
        let action = Action::Superpixels {
            within: Within::Regions { outlines: regions.into_iter().map(|(o, _)| o).collect() },
            settings: self.plugins.hist_mut().superpixel.clone(),
            pixel_um: self.plugins.hist_mut().pixel_um,
        };
        self.hist_run(vec![action], "Making superpixels", cx);
    }

    /// The density map of the shown image's cells as a layer (transparent where it is 0).
    fn hist_density(&mut self, cx: &mut Context<Self>) {
        let settings = self.plugins.hist_mut().density.clone();
        self.hist_run(vec![Action::Density { settings }], "Making the density map", cx);
    }
}
