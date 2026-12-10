//! The runtime, tile grids, the project's steps and the object hierarchy.

#[allow(unused_imports)]
use super::*;

impl Store {
    // ------------------------------------------------------------------------
    // Results
    // ------------------------------------------------------------------------

    /// Switches the compute backend (`None`: automatic) while running: what lives on the old
    /// device is dropped and the results are computed again on the new one.
    pub fn set_runtime(&mut self, runtime: Option<String>, cx: &mut Context<Self>) {
        self.prefs.runtime = runtime;
        self.save_prefs();
        self.device = None;
        // The project's runtime ran on the old device: made again on the new one
        #[cfg(not(target_family = "wasm"))]
        {
            self.runtime = None;
        }
        self.device_pending = false;
        // Another runtime: try again (a page still has none)
        if cfg!(not(target_family = "wasm")) {
            self.device_unavailable = None;
        }
        self.device_generation += 1;
        self.results.clear();
        self.analysis = None;
        cx.emit(AppEvent::Results);
        self.ensure_device(cx);
    }

    /// Creates a regular tile grid (QuPath-style) clipped inside every selected region annotation
    /// of the active image, in one undoable batch.
    pub fn create_tile_grid(&mut self, tile_px: f64, overlap: f64, clip: bool, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let selected: Vec<Annotation> = self
            .doc
            .annotations_of(&image)
            .filter(|a| self.sel.shapes.contains(&a.id) && a.shape.is_region())
            .cloned()
            .collect();
        if selected.is_empty() {
            self.set_status("Select one or more region shapes first to create a tile grid inside them", cx);
            return;
        }
        let mut commands = Vec::new();
        for a in &selected {
            let outline = a.shape.outline();
            let tiles = crate::domain::boolean::tile_grid(&outline, tile_px, tile_px, overlap, clip);
            for pts in tiles {
                commands.push(Command::AddAnnotation {
                    annotation: Annotation {
                        id: String::new(),
                        image: image.clone(),
                        shape: crate::domain::annotation::Shape::Polygon { points: pts },
                        class: a.class.clone(),
                        note: format!("grid {} px", tile_px as usize),
                        z: a.z,
                    },
                });
            }
        }
        let n = commands.len();
        if n == 0 {
            self.set_status("No tiles fit inside the selected shape(s) at that tile size", cx);
            return;
        }
        if self.execute(Command::Batch { commands }, cx).is_ok() {
            self.set_status(
                format!(
                    "Created {n} grid tile(s) ({:.0} px) inside {} shape(s) (Ctrl+Z undoes)",
                    tile_px,
                    selected.len()
                ),
                cx,
            );
        }
    }

    /// Removes a processing step; a channel's last step takes its chain with it (its source and
    /// result view), so the channel is back to how it was. One undo step.
    pub fn remove_step(&mut self, id: String, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let n = self.doc.image(&image).map_or(0, |i| i.channels.len());
        let last_of = (0..n).find_map(|c| {
            let (steps, view) = self.doc.graph.channel_chain(&image, c);
            (steps == [id.clone()]).then(|| {
                let source = self
                    .doc
                    .graph
                    .nodes
                    .iter()
                    .find(|g| matches!(&g.kind, NodeKind::Source { image: i, channel: ch } if *i == image && *ch == c))
                    .map(|g| g.id.clone());
                view.into_iter().chain(source).collect::<Vec<String>>()
            })
        });
        let cmd = match last_of {
            Some(rest) => Command::Batch {
                commands: vec![Command::RemoveBridging { id: id.clone() }, Command::RemoveNodes { nodes: rest }],
            },
            None => Command::RemoveBridging { id },
        };
        if self.execute(cmd, cx).is_ok() {
            self.set_status("Step removed (Ctrl+Z brings it back)", cx);
        }
    }

    /// Moves a processing step up (`dir < 0`) or down (`dir > 0`) in its channel's linear chain,
    /// rewiring the surrounding edges in one undoable batch.
    pub fn move_step(&mut self, id: String, dir: i32, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let n = self.doc.image(&image).map_or(0, |i| i.channels.len());
        let Some((c, mut steps, view)) = (0..n).find_map(|c| {
            let (steps, view) = self.doc.graph.channel_chain(&image, c);
            steps.contains(&id).then_some((c, steps, view))
        }) else {
            return;
        };
        let Some(pos) = steps.iter().position(|s| s == &id) else { return };
        let target = (pos as isize + dir as isize).clamp(0, steps.len() as isize - 1) as usize;
        if target == pos {
            return;
        }
        steps.swap(pos, target);
        let Some(source) = self
            .doc
            .graph
            .nodes
            .iter()
            .find(|g| matches!(&g.kind, NodeKind::Source { image: i, channel: ch } if *i == image && *ch == c))
            .map(|g| g.id.clone())
        else {
            return;
        };
        // Rewire source -> steps[0] -> ... -> steps[last] -> view (disconnect first to avoid transient loops)
        let mut commands = Vec::new();
        for s in &steps {
            commands.push(Command::Disconnect { to: s.clone(), port: 0 });
        }
        if let Some(v) = &view {
            commands.push(Command::Disconnect { to: v.clone(), port: 0 });
        }
        let mut prev = source;
        for s in &steps {
            commands.push(Command::Connect { from: prev, to: s.clone(), port: 0 });
            prev = s.clone();
        }
        if let Some(v) = view {
            commands.push(Command::Connect { from: prev, to: v, port: 0 });
        }
        let _ = self.execute(Command::Batch { commands }, cx);
    }

    /// The object hierarchy of `image` (regions and cells), from the cache when nothing changed.
    /// The hierarchy of `image` when the cached one is current; `None` instead of building it
    /// (a view asks for it to be built off the UI thread and kept: [`Store::keep_hierarchy`]).
    pub fn hierarchy_if_current(&self, image: &str) -> Option<Arc<crate::domain::hierarchy::Hierarchy>> {
        let cached = self.hierarchy.borrow();
        let (i, a, h, hier) = cached.as_ref()?;
        (i == image && *a == self.annotations_rev && *h == self.objects.rev).then(|| hier.clone())
    }

    /// Keeps `hier`, built off the UI thread for `image` at revisions `(annotations, objects)`,
    /// when they are still the current ones.
    pub fn keep_hierarchy(&self, image: &str, revisions: (u64, u64), hier: Arc<crate::domain::hierarchy::Hierarchy>) {
        if revisions == (self.annotations_rev, self.objects.rev) {
            *self.hierarchy.borrow_mut() = Some((image.to_string(), revisions.0, revisions.1, hier));
        }
    }

    /// The hierarchy of `image` for a view drawing it: the cached one when current, else empty
    /// while it is built in the background (the store notifies its views once it is kept). Never
    /// built on the UI thread: a slide's cells number in the hundreds of thousands.
    pub fn hierarchy_or_build(
        store: &gpui_kit::Entity<Self>,
        image: &str,
        cx: &gpui_kit::App,
    ) -> Arc<crate::domain::hierarchy::Hierarchy> {
        let s = store.read(cx);
        if let Some(h) = s.hierarchy_if_current(image) {
            return h;
        }
        let revisions = (s.annotations_rev, s.objects.rev);
        let key = (image.to_string(), revisions.0, revisions.1);
        if s.hierarchy_building.borrow().as_ref() != Some(&key) {
            *s.hierarchy_building.borrow_mut() = Some(key);
            let annotations: Vec<Annotation> = s.doc.annotations_of(image).cloned().collect();
            let cells = s.objects.cells.get(image).cloned().unwrap_or_default();
            let work = cx.background_spawn(async move {
                Arc::new(crate::domain::hierarchy::Hierarchy::build(annotations.iter(), &cells))
            });
            let (weak, image) = (store.downgrade(), image.to_string());
            cx.spawn(async move |cx| {
                let h = work.await;
                let _ = weak.update(cx, |s, cx| {
                    if s.hierarchy_building
                        .borrow()
                        .as_ref()
                        .is_some_and(|(i, a, o)| *i == image && (*a, *o) == revisions)
                    {
                        *s.hierarchy_building.borrow_mut() = None;
                    }
                    s.keep_hierarchy(&image, revisions, h);
                    cx.notify();
                });
            })
            .detach();
        }
        Arc::default()
    }

    /// The hierarchy of `image`, built here when the cached one is not current: for work already
    /// off the UI thread or run once (an export), never for drawing ([`Store::hierarchy_or_build`]).
    pub fn hierarchy(&self, image: &str) -> Arc<crate::domain::hierarchy::Hierarchy> {
        if let Some((i, a, h, hier)) = self.hierarchy.borrow().as_ref()
            && i == image
            && *a == self.annotations_rev
            && *h == self.objects.rev
        {
            return hier.clone();
        }
        let cells: &[lucem::objects::HistObject] = self.objects.cells.get(image).map_or(&[], |c| c.as_slice());
        let hier = Arc::new(crate::domain::hierarchy::Hierarchy::build(self.doc.annotations_of(image), cells));
        *self.hierarchy.borrow_mut() = Some((image.to_string(), self.annotations_rev, self.objects.rev, hier.clone()));
        hier
    }

    /// Channels shown processed (see `GraphDoc::processed_channels`).
    pub fn processed_channels(&self, image: &str) -> std::collections::HashMap<usize, String> {
        let n = self.doc.image(image).map_or(0, |i| i.channels.len());
        self.doc.graph.processed_channels(image, n)
    }

    /// The device stopped responding (lost or poisoned): every handle to it is dropped and the
    /// devices are shut down in the background, so the next run opens a fresh one (never
    /// reopened here: a job that loses it again must not loop).
    pub fn drop_device(&mut self, cx: &mut Context<Self>) {
        self.device = None;
        self.device_pending = false;
        self.device_generation += 1;
        self.results.clear();
        self.eval_cache.clear();
        self.results_for = None;
        self.analysis = None;
        cx.emit(AppEvent::Results);
        cx.background_spawn(async { lucem_core::compute::shutdown_devices() }).detach();
    }
}
