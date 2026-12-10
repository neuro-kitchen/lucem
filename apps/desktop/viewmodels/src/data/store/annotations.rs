//! The threshold tool, the device's tuning, tools, GeoJSON, classes, shapes and the selection.

#[allow(unused_imports)]
use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Threshold tool
    // ------------------------------------------------------------------------

    /// Annotations from the threshold on the whole image (at a level of ≤ 4096 px a side): one
    /// region per object above (or below) the threshold, of the drawing class.
    pub fn threshold_to_annotations(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active_image.clone() else { return };
        let Some(py) = self.pyramids.get(&img).cloned() else { return };
        let t = self.tool.clone();
        let class = t.class.clone();
        // A volume: the plane shown
        let plane = self.drawing_plane();
        self.set_status("Thresholding the whole image…", cx);
        let task = cx.background_spawn(async move {
            let level = (0..py.levels.len())
                .find(|&l| py.levels[l].width.max(py.levels[l].height) <= 4096)
                .unwrap_or(py.coarsest());
            let l = py.levels[level].clone();
            let ds = l.downsample;
            let at = plane.map_or(0, |z| ((z as f64 / l.z_downsample) as usize).min(l.depth - 1));
            let mut v = py
                .read_region_at(level, t.threshold_channel, at, 0, 0, l.width, l.height)
                .map_err(|e| e.to_string())?;
            geometry::blur(&mut v, l.width, l.height, t.threshold_sigma / ds);
            let mask: Vec<u8> = v.iter().map(|&x| u8::from((x >= t.threshold_value) == t.threshold_above)).collect();
            let min_px = (t.threshold_min_area / (ds * ds)).ceil().max(1.0) as usize;
            let polys = geometry::mask_to_polygons(&mask, l.width, l.height, min_px);
            let shapes: Vec<Shape> = polys
                .into_iter()
                .map(|p| geometry::simplify(&p, 0.75))
                .filter(|p| p.len() >= 3)
                .map(|p| Shape::Polygon { points: p.into_iter().map(|[x, y]| [x * ds, y * ds]).collect() })
                .collect();
            Ok::<_, String>((shapes, level))
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| match r {
                Ok((shapes, level)) => {
                    let n = shapes.len();
                    let annotations = shapes
                        .into_iter()
                        .map(|shape| Annotation {
                            id: String::new(),
                            image: img.clone(),
                            shape,
                            class: class.clone(),
                            note: String::new(),
                            z: plane,
                        })
                        .collect();
                    if s.execute(Command::AddAnnotations { annotations }, cx).is_ok() {
                        s.set_status(format!("{n} region(s) of class {class} from the threshold (level {level})"), cx);
                    }
                }
                Err(e) => s.set_status(format!("Threshold failed: {e}"), cx),
            });
        })
        .detach();
    }

    /// The threshold as a pipeline chain: channel → blur → threshold → remove small → view.
    pub fn threshold_to_pipeline(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active().cloned() else { return };
        let t = self.tool.clone();
        // The raw threshold on the ops' scale (the channel's own range, Pyramid::ops_range)
        let (lo, hi) = self.pyramids.get(&img.id).map_or((0.0, 1.0), |p| p.ops_range(t.threshold_channel));
        let value = ((t.threshold_value - lo) / (hi - lo).abs().max(1e-12)) as f64;
        let ops = [
            lucem_operations::Op::GaussianBlur { sigma: t.threshold_sigma.max(0.5) },
            lucem_operations::Op::Threshold { value },
            lucem_operations::Op::RemoveSmall { min_size: t.threshold_min_area.round() as usize },
        ];
        let mut view: Option<String> = None;
        for op in ops {
            let before: Vec<String> = self.doc.graph.views().map(|v| v.id.clone()).collect();
            if self
                .execute(
                    Command::ApplyOp { op, view: view.clone(), image: img.id.clone(), channel: t.threshold_channel },
                    cx,
                )
                .is_err()
            {
                return;
            }
            if view.is_none() {
                view = self.doc.graph.views().map(|v| v.id.clone()).find(|v| !before.contains(v));
            }
        }
        self.set_status("Threshold added to the pipeline (sizes in level-0 px)", cx);
    }
    /// Tunes this device once, in the background (File › Tune this device), as `lucem autotune`:
    /// lucem's operators on the app's device, then every model plugin on the app's runtime. Later
    /// runs (of the app, the command line, Python) start at full speed from the saved choices.
    pub fn tune_device(&mut self, cx: &mut Context<Self>) {
        let Some(device) = self.device.clone() else {
            self.ensure_device(cx);
            self.set_status("The compute device is starting: tune again once it is up", cx);
            return;
        };
        let runtime = self.prefs.runtime.clone().filter(|r| !r.is_empty());
        self.set_status(format!("Tuning {} in the background (a few minutes)…", device.label), cx);
        let task = cx.background_spawn(async move {
            let ops = lucem_operations::autotune::autotune(
                &device.client,
                &lucem_operations::autotune::DEFAULT_SIDES,
                |_, _, _| {},
            );
            let plugins = lucem_ml::tune_plugins(runtime.as_deref(), |_| {});
            (device.label.clone(), ops, plugins)
        });
        cx.spawn(async move |this, cx| {
            let (label, ops, plugins) = task.await;
            let tuned = plugins.iter().filter(|p| p.outcome == lucem_ml::TuneOutcome::Tuned).count();
            let failed: Vec<String> = ops
                .failed
                .iter()
                .map(|(t, side, _)| format!("{t} at {side}"))
                .chain(
                    plugins
                        .iter()
                        .filter(|&p| matches!(p.outcome, lucem_ml::TuneOutcome::Failed(_)))
                        .map(|p| p.name.clone()),
                )
                .collect();
            let mut msg = format!(
                "Tuned {label}: {} operator runs, {tuned} model plugin(s), in {:.0} s",
                ops.runs - ops.failed.len(),
                ops.seconds + plugins.iter().map(|p| p.seconds).sum::<f64>()
            );
            if !failed.is_empty() {
                msg.push_str(&format!("; not tuned: {}", failed.join(", ")));
            }
            let _ = this.update(cx, |s, cx| s.set_status(msg, cx));
        })
        .detach();
    }

    /// Starts the compute device in the background; results follow once it is up.
    pub fn ensure_device(&mut self, cx: &mut Context<Self>) {
        if self.device.is_some() || self.device_pending || self.device_unavailable.is_some() {
            return;
        }
        self.device_pending = true;
        self.set_status("Starting the compute device…", cx);
        let preferred = self.prefs.runtime.clone();
        let generation = self.device_generation;
        let task = cx.background_spawn(async move { Device::discover(preferred.as_deref()) });
        cx.spawn(async move |this, cx| {
            let result = task.await;
            let _ = this.update(cx, |s, cx| {
                // A device asked for before a switch is not the one wanted now
                if s.device_generation != generation {
                    return;
                }
                s.device_pending = false;
                match result {
                    Ok(d) => {
                        let label = d.label.clone();
                        s.device = Some(Arc::new(d));
                        s.set_status(format!("Compute device: {label}"), cx);
                        s.recompute(cx);
                    }
                    Err(e) => {
                        s.device_unavailable = Some(e.clone());
                        s.set_status(e, cx);
                    }
                }
            });
        })
        .detach();
    }

    // ------------------------------------------------------------------------
    // Tools and selection
    // ------------------------------------------------------------------------

    pub fn set_tool(&mut self, tool: Tool, cx: &mut Context<Self>) {
        if self.tool.tool != tool {
            self.tool.tool = tool;
            // The Threshold tool starts at the channel's Otsu threshold
            if tool == Tool::Threshold && self.tool.threshold_value == 0.0 {
                let c = self.tool.threshold_channel;
                if let Some(h) =
                    self.doc.active_image.as_ref().and_then(|id| self.histograms.get(id)).and_then(|h| h.get(c))
                {
                    self.tool.threshold_value = h.otsu();
                }
            }
            cx.emit(AppEvent::Tool);
            cx.notify();
        }
    }

    pub fn update_tool(&mut self, f: impl FnOnce(&mut ToolState), cx: &mut Context<Self>) {
        let before = self.tool.clone();
        f(&mut self.tool);
        if self.tool.rulers != before.rulers {
            self.prefs.rulers = self.tool.rulers;
            self.save_prefs();
        }
        if self.tool.show_results != before.show_results {
            if self.tool.show_results {
                self.recompute(cx);
            } else {
                self.results.clear();
            }
        }
        cx.emit(AppEvent::Tool);
        cx.notify();
    }

    /// Explore's side tabs (`None`: that side closed).
    pub fn set_side_tabs(&mut self, left: Option<String>, right: Option<String>, cx: &mut Context<Self>) {
        self.prefs.left_tab = left;
        self.prefs.right_tab = right;
        self.save_prefs();
        cx.notify();
    }

    /// Changes the preferences and saves them.
    pub fn update_prefs(&mut self, f: impl FnOnce(&mut Prefs), cx: &mut Context<Self>) {
        f(&mut self.prefs);
        crate::data::tools::set(&self.prefs.tools);
        self.save_prefs();
        cx.notify();
    }

    pub fn set_sidebar(&mut self, open: bool, cx: &mut Context<Self>) {
        self.prefs.sidebar_open = open;
        self.save_prefs();
        cx.notify();
    }

    /// Writes the shown image's annotations as GeoJSON in the project's `results/` (or in the
    /// working folder's).
    pub fn export_geojson(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active().cloned() else { return };
        let list: Vec<&Annotation> = self.doc.annotations_of(&img.id).collect();
        let folder = self.folder().or_else(|| std::env::current_dir().ok()).unwrap_or_default();
        let path = crate::data::result_path(&folder, &format!("{}.geojson", img.name.replace([' ', '/'], "_")));
        let msg = match std::fs::write(&path, super::super::geojson::export(&list)) {
            Ok(()) => format!("{} annotation(s) written to {}", list.len(), crate::domain::paths::short_path(&path)),
            Err(e) => format!("Could not write {}: {e}", crate::domain::paths::short_path(&path)),
        };
        self.set_status(msg, cx);
    }

    /// Adds the features of a GeoJSON file to the shown image (one undo step); classes it names
    /// that the project lacks are added.
    pub fn import_geojson(&mut self, path: PathBuf, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active_image.clone() else { return self.set_status("Open an image first", cx) };
        let text = match std::fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => return self.set_status(format!("{}: {e}", crate::domain::paths::short_path(&path)), cx),
        };
        let annotations = match super::super::geojson::import(&text, &img, &self.tool.class) {
            Ok(a) => a,
            Err(e) => return self.set_status(format!("{}: {e}", crate::domain::paths::short_path(&path)), cx),
        };
        let n = annotations.len();
        let mut commands: Vec<Command> = Vec::new();
        let mut seen = std::collections::BTreeSet::new();
        for a in &annotations {
            if self.doc.class(&a.class).is_none() && seen.insert(a.class.clone()) {
                let hue = (seen.len() * 67 % 360) as f32 / 360.0;
                let c = gpui_kit::hsla(hue, 0.65, 0.55, 1.0).to_rgb();
                let class = crate::domain::annotation::ClassDoc {
                    name: a.class.clone(),
                    color: [(c.r * 255.0) as u8, (c.g * 255.0) as u8, (c.b * 255.0) as u8],
                    visible: true,
                    opacity: 1.0,
                };
                commands.push(Command::SetClass { class });
            }
        }
        commands.push(Command::AddAnnotations { annotations });
        if self.execute(Command::Batch { commands }, cx).is_ok() {
            self.set_status(format!("{n} annotation(s) imported from {}", crate::domain::paths::short_path(&path)), cx);
        }
    }

    /// Selects annotation `id`, shows its image and plane in Explore and brings it into view.
    pub fn reveal_annotation(&mut self, id: &str, cx: &mut Context<Self>) {
        let Some(a) = self.doc.annotations.iter().find(|a| a.id == id).cloned() else { return };
        if self.doc.active_image.as_deref() != Some(a.image.as_str()) {
            let _ = self.execute(Command::SelectImage { id: a.image.clone() }, cx);
        }
        self.select([a.id.clone()], cx);
        if let (Some(z), Some(mut at)) = (a.z, self.cursor_of(&a.image)) {
            at[0] = z;
            self.set_cursor_of(&a.image, at, cx);
        }
        let (x0, y0, x1, y1) = a.shape.bounds();
        self.set_workspace(Workspace::Explore, cx);
        cx.emit(AppEvent::Reveal([(x0 + x1) / 2.0, (y0 + y1) / 2.0]));
    }

    /// Deletes class `name`; its annotations move to `move_to`, else they go too. Undoable.
    pub fn delete_class(&mut self, name: String, move_to: Option<String>, cx: &mut Context<Self>) {
        let n = self.doc.annotations.iter().filter(|a| a.class == name).count();
        let what = match (&move_to, n) {
            (_, 0) => format!("Deleted class {name}"),
            (Some(to), n) => format!("Deleted class {name}; its {n} annotation(s) are now {to}"),
            (None, n) => format!("Deleted class {name} and its {n} annotation(s)"),
        };
        if self.execute(Command::RemoveClass { name, move_to }, cx).is_ok() {
            self.set_status(format!("{what} (Ctrl+Z brings it back)"), cx);
        }
    }

    /// Deletes every class without annotations in the project (not Measurement).
    pub fn delete_empty_classes(&mut self, cx: &mut Context<Self>) {
        let empty: Vec<String> = self
            .doc
            .classes
            .iter()
            .filter(|c| {
                c.name != crate::domain::command::MEASUREMENT && !self.doc.annotations.iter().any(|a| a.class == c.name)
            })
            .map(|c| c.name.clone())
            .collect();
        let keep_one =
            self.doc.classes.iter().filter(|c| c.name != crate::domain::command::MEASUREMENT).count() == empty.len();
        let commands: Vec<Command> = empty
            .iter()
            .skip(usize::from(keep_one))
            .map(|name| Command::RemoveClass { name: name.clone(), move_to: None })
            .collect();
        let n = commands.len();
        if n > 0 && self.execute(Command::Batch { commands }, cx).is_ok() {
            self.set_status(format!("Deleted {n} empty class(es)"), cx);
        }
    }

    /// Renames a class (its annotations follow).
    pub fn rename_class(&mut self, from: String, to: String, cx: &mut Context<Self>) {
        let _ = self.execute(Command::RenameClass { from, to }, cx);
    }

    /// Puts annotations in class `class`.
    pub fn move_to_class(&mut self, ids: Vec<String>, class: String, cx: &mut Context<Self>) {
        if !ids.is_empty() {
            let _ = self.execute(Command::SetAnnotationsClass { ids, class }, cx);
        }
    }

    /// Removes an image from the project (with its annotations and the nodes reading it); the
    /// file stays where it is. Undoable.
    pub fn remove_image(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(name) = self.doc.image(&id).map(|i| i.name.clone()) else { return };
        let n = self.doc.annotations.iter().filter(|a| a.image == id).count();
        if self.execute(Command::RemoveImage { id: id.clone() }, cx).is_ok() {
            self.set_status(
                format!(
                    "Removed {name} from the project{} — the file is untouched (Ctrl+Z brings it back)",
                    if n > 0 { format!(" with its {n} annotation(s)") } else { String::new() }
                ),
                cx,
            );
        }
    }

    /// Removes a result (a view node of the pipeline).
    pub fn remove_result(&mut self, id: String, cx: &mut Context<Self>) {
        let _ = self.execute(Command::RemoveNodes { nodes: vec![id] }, cx);
    }

    /// Combines the selected region shapes of the shown image into new ones (Affinity's Add,
    /// Subtract, Intersect, Xor): Subtract takes the others from the first selected. The
    /// results take the first's class; the shapes combined are removed (one undo step).
    pub fn combine_shapes(&mut self, op: crate::domain::boolean::ShapeOp, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let picked: Vec<Annotation> = self
            .doc
            .annotations_of(&image)
            .filter(|a| self.sel.shapes.contains(&a.id) && a.shape.is_region())
            .cloned()
            .collect();
        if picked.len() < 2 {
            return self.set_status(format!("{} needs two or more selected regions", op.title()), cx);
        }
        let outlines: Vec<Vec<[f64; 2]>> = picked.iter().map(|a| a.shape.outline()).collect();
        let result = crate::domain::boolean::combine(&outlines, op);
        let first = picked[0].clone();
        let made: Vec<Annotation> = result
            .into_iter()
            .map(|points| Annotation { id: String::new(), shape: Shape::Polygon { points }, ..first.clone() })
            .collect();
        let n = made.len();
        let ids: Vec<String> = picked.iter().map(|a| a.id.clone()).collect();
        let before: HashSet<String> = self.doc.annotations.iter().map(|a| a.id.clone()).collect();
        let mut commands = vec![Command::RemoveAnnotations { ids }];
        if n > 0 {
            commands.push(Command::AddAnnotations { annotations: made });
        }
        if self.execute(Command::Batch { commands }, cx).is_ok() {
            let new: Vec<String> =
                self.doc.annotations.iter().filter(|a| !before.contains(&a.id)).map(|a| a.id.clone()).collect();
            self.select(new, cx);
            self.set_status(
                if n == 0 {
                    format!("{}: nothing left", op.title())
                } else {
                    format!("{}: {n} shape(s) (Ctrl+Z undoes)", op.title())
                },
                cx,
            );
        }
    }

    pub fn delete_selection(&mut self, cx: &mut Context<Self>) {
        if self.sel.shapes.is_empty() {
            let views: Vec<String> = self
                .sel
                .layers
                .iter()
                .filter_map(|k| k.strip_prefix("view:"))
                .filter(|id| self.doc.graph.contains(id))
                .map(str::to_string)
                .collect();
            let n = views.len();
            if n > 0 && self.execute(Command::RemoveNodes { nodes: views }, cx).is_ok() {
                self.sel.layers.retain(|k| !k.starts_with("view:"));
                self.set_status(format!("Removed {n} result layer(s) (Ctrl+Z brings them back)"), cx);
            } else if self.sel.layers.iter().any(|k| k.starts_with("class:")) {
                self.set_status("A class is deleted from its menu (right-click it in Layers)", cx);
            }
            return;
        }
        let ids: Vec<String> = self.sel.shapes.iter().cloned().collect();
        let n = ids.len();
        if self.execute(Command::RemoveAnnotations { ids }, cx).is_ok() {
            self.sel.shapes.clear();
            self.set_status(format!("Deleted {n} annotation(s)"), cx);
        }
    }
}
