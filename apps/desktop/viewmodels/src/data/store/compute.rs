//! Masks and results: mask operations, recomputing (here or on the server), live channels.

#[allow(unused_imports)]
use super::*;

impl Store {
    /// The selected layers that are masks, in selection order: mask results and annotation classes.
    pub fn selected_masks(&self) -> Vec<String> {
        self.sel
            .layers
            .iter()
            .filter(|k| match k.split_once(':') {
                Some(("class", _)) => true,
                Some(("view", id)) => {
                    self.doc.graph.input(id, 0).and_then(|i| self.doc.graph.node(i)).and_then(|n| n.kind.output())
                        == Some(PortType::Mask)
                }
                _ => false,
            })
            .cloned()
            .collect()
    }

    /// Adds the result of `op` on the selected masks as a new layer (one undo step).
    pub fn apply_mask_operation(&mut self, op: MaskOperation, cx: &mut Context<Self>) {
        let masks = self.selected_masks();
        let Some(image) = self.doc.active_image.clone() else { return };
        let needed = if matches!(op, MaskOperation::Invert | MaskOperation::Op(_)) { 1 } else { 2 };
        if masks.len() < needed {
            return;
        }
        let mut commands = Vec::new();
        let mut graph = self.doc.graph.clone();
        let y = graph.next_row();
        let mut x = 0.0f32;
        // Node ids are reserved in a copy of the graph, so they are unique within the batch
        let fresh = |graph: &mut crate::domain::graph::GraphDoc, base: &str| {
            let id = graph.fresh_id(base);
            graph.nodes.push(crate::domain::graph::GraphNode {
                id: id.clone(),
                x: 0.0,
                y: 0.0,
                kind: NodeKind::View { name: String::new(), style: ViewStyle::default() },
            });
            id
        };
        let mut sources = Vec::new();
        let mut names = Vec::new();
        for key in if needed == 1 { &masks[..1] } else { &masks[..] } {
            match key.split_once(':') {
                Some(("view", id)) => {
                    let Some(from) = self.doc.graph.input(id, 0) else { return };
                    sources.push(from.to_string());
                    if let Some(NodeKind::View { name, .. }) = self.doc.graph.node(id).map(|n| &n.kind) {
                        names.push(name.clone());
                    }
                }
                Some(("class", class)) => {
                    let existing = self.doc.graph.nodes.iter().find(|n| matches!(&n.kind, NodeKind::Annotations { image: i, class: Some(c) } if *i == image && c == class));
                    let id = match existing {
                        Some(n) => n.id.clone(),
                        None => {
                            let id = fresh(&mut graph, "annotations");
                            commands.push(Command::AddNode {
                                kind: NodeKind::Annotations { image: image.clone(), class: Some(class.to_string()) },
                                x,
                                y,
                                id: Some(id.clone()),
                                after: None,
                            });
                            x += 240.0;
                            id
                        }
                    };
                    sources.push(id);
                    names.push(class.to_string());
                }
                _ => return,
            }
        }
        let binary = match &op {
            MaskOperation::Union => Some((Op::MaskUnion {}, "∪")),
            MaskOperation::Intersect => Some((Op::MaskIntersect {}, "∩")),
            MaskOperation::Subtract => Some((Op::MaskSubtract {}, "−")),
            _ => None,
        };
        let (last, title) = if let Some((bin, sign)) = binary {
            let mut current = sources[0].clone();
            for src in &sources[1..] {
                let id = fresh(&mut graph, "mask_op");
                commands.push(Command::AddNode {
                    kind: NodeKind::Op { enabled: true, op: bin.clone() },
                    x,
                    y,
                    id: Some(id.clone()),
                    after: None,
                });
                commands.push(Command::Connect { from: current, to: id.clone(), port: 0 });
                commands.push(Command::Connect { from: src.clone(), to: id.clone(), port: 1 });
                current = id;
                x += 240.0;
            }
            (current, names.join(&format!(" {sign} ")))
        } else {
            let (one, label) = match &op {
                MaskOperation::Op(o) => (o.clone(), o.title().to_string()),
                _ => (Op::MaskInvert {}, "Invert".to_string()),
            };
            let id = fresh(&mut graph, "mask_op");
            commands.push(Command::AddNode {
                kind: NodeKind::Op { enabled: true, op: one },
                x,
                y,
                id: Some(id.clone()),
                after: None,
            });
            commands.push(Command::Connect { from: sources[0].clone(), to: id.clone(), port: 0 });
            x += 240.0;
            (id, format!("{label} {}", names.first().map_or("", String::as_str)))
        };
        let view = fresh(&mut graph, "view");
        commands.push(Command::AddNode {
            kind: NodeKind::View { name: title, style: ViewStyle::default() },
            x,
            y,
            id: Some(view.clone()),
            after: None,
        });
        commands.push(Command::Connect { from: last, to: view.clone(), port: 0 });
        if self.execute(Command::Batch { commands }, cx).is_ok() {
            self.sel.layers = vec![format!("view:{view}")];
            cx.emit(AppEvent::Selection);
        }
    }

    /// A view menu command, for Explore.
    pub fn request_view(&mut self, request: ViewRequest, cx: &mut Context<Self>) {
        if self.walkthrough_active
            && matches!(
                request,
                ViewRequest::Show(ViewKind::Volume) | ViewRequest::Add(ViewKind::Volume) | ViewRequest::TogglePipeline
            )
        {
            self.walkthrough_explored_views = true;
        }
        cx.emit(AppEvent::View(request));
    }

    /// The whole active image (its first plane, about 1024 px across), for results asked before
    /// the viewer showed it.
    fn whole_image_request(&self) -> Option<ResultRequest> {
        let image = self.doc.active_image.clone()?;
        let l0 = self.pyramids.get(&image)?.levels.first()?.clone();
        let (w, h) = (l0.width as f64, l0.height as f64);
        Some(ResultRequest { image, rect: [0.0, 0.0, w, h], zoom: 1024.0 / w.max(h).max(1.0), z: 0 })
    }

    /// What is on screen changed: compute the results there (debounced by the canvas).
    pub fn request_results(&mut self, req: ResultRequest, cx: &mut Context<Self>) {
        if self.last_request.as_ref() == Some(&req) && (self.computing || self.results_for.as_ref() == Some(&req)) {
            return;
        }
        self.last_request = Some(req);
        self.recompute(cx);
    }

    /// Computes the results again for the last place on screen.
    pub fn recompute(&mut self, cx: &mut Context<Self>) {
        // The viewer's place when it shows the active image; else (a chain built on the Pipeline
        // canvas before Explore drew that image) the whole active image, so its steps still
        // get their previews
        let active = self.doc.active_image.clone();
        let Some(req) = self
            .last_request
            .clone()
            .filter(|r| active.as_ref().is_none_or(|a| *a == r.image))
            .or_else(|| self.whole_image_request())
        else {
            return;
        };
        if self.computing {
            self.results_pending = true;
            return;
        }
        let has_nodes = self.doc.graph.nodes.iter().any(|n| self.doc.graph.images_of(&n.id).contains(&req.image));
        if !has_nodes {
            if !self.results.is_empty() || self.analysis.is_some() {
                self.results.clear();
                self.analysis = None;
                cx.emit(AppEvent::Results);
            }
            return;
        }
        // In a browser page (both `lucem runtime --web` and the standalone GitHub Pages engine
        // worker), pipeline compute runs through the page's link (server or engine worker) rather
        // than blocking the main thread on `web_client::PageLink::request`.
        #[cfg(target_family = "wasm")]
        if super::super::remote::page_link().is_some() {
            return self.recompute_on_server(req, cx);
        }
        let Some(device) = self.device.clone() else {
            self.ensure_device(cx);
            return;
        };
        let Some(pyramid) = self.pyramids.get(&req.image).cloned() else { return };
        let generation = self.results_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let latest = self.results_gen.clone();
        let doc = self.doc.clone();
        // The whole-image pass runs on the plane shown
        let key = analysis_key(&doc, &req.image) ^ (req.z as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        // The whole-image pass again only when what it depends on changed
        let cached = self.analysis.clone().filter(|a| a.key == key);
        let show = self.tool.show_results;
        let image = req.image.clone();
        let asked = req.clone();
        let eval_cache = self.eval_cache.clone();
        self.computing = true;
        cx.emit(AppEvent::Results);
        let task = cx.background_spawn(async move {
            if latest.load(Ordering::Acquire) != generation {
                return None;
            }
            let analysis = match cached {
                Some(a) => a,
                None => Arc::new(analyze(&device.client, &doc, &pyramid, &req.image, req.z)),
            };
            if latest.load(Ordering::Acquire) != generation {
                return Some((analysis, None));
            }
            let layers = show.then(|| compute_cached(&device.client, &doc, &pyramid, &req, &analysis, &eval_cache));
            Some((analysis, layers))
        });
        cx.spawn(async move |this, cx| {
            let out = task.await;
            let _ = this.update(cx, |s, cx| {
                if let Some((analysis, _)) = &out {
                    // A finished analysis is worth keeping even when a newer request waits
                    if s.analysis.as_ref().is_none_or(|a| a.key != analysis.key) {
                        s.analysis = Some(analysis.clone());
                    }
                }
                s.computing = false;
                // Shown even when something newer was asked meanwhile (each layer sits at its own
                // place); what was asked meanwhile runs next
                let current = s.results_gen.load(Ordering::Acquire) == generation;
                s.results_for = Some(asked);
                if s.results_pending || !current {
                    s.results_pending = false;
                    s.results_for = None;
                    cx.spawn(async move |this, cx| {
                        let _ = this.update(cx, |s, cx| s.recompute(cx));
                    })
                    .detach();
                }
                if let Some((analysis, Some(list))) = out {
                    // A run something newer cut short (a zoom while it ran) brings only some views:
                    // the others keep their last result until theirs comes (no raw flash between)
                    let fresh: std::collections::HashSet<&str> = list.iter().map(|r| r.view.as_str()).collect();
                    let graph = &s.doc.graph;
                    s.results.retain(|v, r| {
                        graph.contains(v) && (r.image != image || (!current && !fresh.contains(v.as_str())))
                    });
                    // The views' errors first; the whole-image pass' only when no view was computed
                    // (a model node skips that pass on purpose, and says so in Pipeline)
                    let mut errors: Vec<String> =
                        list.iter().filter_map(|r| r.error.clone().map(|e| format!("{}: {e}", r.view))).collect();
                    if list.is_empty() {
                        errors.extend(analysis.errors.iter().map(|(n, e)| format!("{n}: {e}")));
                    }
                    let ms: f64 = list.iter().map(|r| r.ms).sum();
                    if errors.iter().any(|e| crate::data::objects::is_device_lost(e)) {
                        s.drop_device(cx);
                        s.status = crate::data::objects::DEVICE_LOST.to_string();
                        cx.emit(AppEvent::Status);
                        cx.notify();
                        return;
                    }
                    for r in list {
                        s.results.insert(r.view.clone(), r);
                    }
                    s.status = match errors.first() {
                        Some(e) => e.clone(),
                        None => format!(
                            "Results in {ms:.0} ms (whole image at level {}: {:.0} ms) on {}",
                            analysis.level,
                            analysis.ms,
                            s.device.as_ref().map_or("—", |d| d.label.as_str())
                        ),
                    };
                    cx.emit(AppEvent::Status);
                }
                cx.emit(AppEvent::Results);
                cx.notify();
            });
        })
        .detach();
    }

    /// [`Self::recompute`] in a page `lucem runtime` served: each view's chain runs on the server,
    /// over the tiles of the visible region; what is asked meanwhile runs next.
    #[cfg(target_family = "wasm")]
    /// Opens what was picked or dropped in a page that runs alone: up to [`OPEN_AT_ONCE`] images
    /// at once (no list after the browser's chooser); more, by asking which. The session's images
    /// that could not open after a reload (picked before it) open again too.
    #[cfg(target_family = "wasm")]
    pub fn open_picked(&mut self, picked: Result<Vec<String>, String>, cx: &mut Context<Self>) {
        const OPEN_AT_ONCE: usize = 8;
        match picked {
            Ok(images) if images.is_empty() => {}
            Ok(images) if images.len() <= OPEN_AT_ONCE => {
                let n = images.len();
                // An image already in the session is shown, not opened twice (`open_image`)
                for name in images {
                    self.open(PathBuf::from(name), cx);
                }
                self.ensure_pyramids(cx);
                self.set_status(format!("Opened {n} image(s): read in this browser, never uploaded"), cx);
            }
            Ok(images) => {
                self.ensure_pyramids(cx);
                self.set_status(format!("{} images: pick the ones to open", images.len()), cx);
                cx.emit(AppEvent::ServerImages);
            }
            Err(e) => self.set_status(e, cx),
        }
    }

    #[cfg(target_family = "wasm")]
    pub(super) fn recompute_on_server(&mut self, req: ResultRequest, cx: &mut Context<Self>) {
        let Some(pyramid) = self.pyramids.get(&req.image).cloned() else { return };
        let generation = self.results_gen.fetch_add(1, Ordering::AcqRel) + 1;
        let latest = self.results_gen.clone();
        let (doc, image, asked, show) = (self.doc.clone(), req.image.clone(), req.clone(), self.tool.show_results);
        let key = analysis_key(&doc, &req.image) ^ (req.z as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        let cached_analysis = self.analysis.clone().filter(|a| a.key == key);
        self.computing = true;
        cx.emit(AppEvent::Results);
        let task = cx.background_spawn(async move {
            if latest.load(Ordering::Acquire) != generation {
                return None;
            }
            let analysis = match cached_analysis {
                Some(a) => a,
                None => Arc::new(super::super::results::analyze_remote(&doc, &pyramid, &req.image, req.z)),
            };
            let layers = (latest.load(Ordering::Acquire) == generation && show)
                .then(|| super::super::results::compute_remote(&doc, &pyramid, &req, &latest, generation));
            Some((analysis, layers))
        });
        cx.spawn(async move |this, cx| {
            let out = task.await;
            let _ = this.update(cx, |s, cx| {
                if let Some((analysis, _)) = &out
                    && s.analysis.as_ref().is_none_or(|a| a.key != analysis.key)
                {
                    s.analysis = Some(analysis.clone());
                }
                s.computing = false;
                let current = s.results_gen.load(Ordering::Acquire) == generation;
                s.results_for = Some(asked);
                if s.results_pending || !current {
                    s.results_pending = false;
                    s.results_for = None;
                    cx.spawn(async move |this, cx| {
                        let _ = this.update(cx, |s, cx| s.recompute(cx));
                    })
                    .detach();
                }
                if let Some((_, Some(list))) = out {
                    // A run something newer cut short (a zoom while it ran) brings only some views:
                    // the others keep their last result until theirs comes (no raw flash between)
                    let fresh: std::collections::HashSet<&str> = list.iter().map(|r| r.view.as_str()).collect();
                    let graph = &s.doc.graph;
                    s.results.retain(|v, r| {
                        graph.contains(v) && (r.image != image || (!current && !fresh.contains(v.as_str())))
                    });
                    let error = list.iter().find_map(|r| r.error.clone().map(|e| format!("{}: {e}", r.view)));
                    let ms: f64 = list.iter().map(|r| r.ms).sum();
                    for r in list {
                        s.results.insert(r.view.clone(), r);
                    }
                    s.status = error.unwrap_or_else(|| format!("Results from the server in {ms:.0} ms"));
                    cx.emit(AppEvent::Status);
                }
                cx.emit(AppEvent::Results);
                cx.notify();
            });
        })
        .detach();
    }

    // ------------------------------------------------------------------------
    // Live edits (one undo step for a whole drag)
    // ------------------------------------------------------------------------

    /// Shows channel `channel` of `image` as `display` while a drag goes on (not saved, not in the
    /// undo history yet).
    pub fn set_channel_live(&mut self, image: &str, channel: usize, display: ChannelDoc, cx: &mut Context<Self>) {
        if self.live_base.is_none() {
            self.live_base = Some(self.doc.clone());
        }
        if let Some(slot) = self.doc.image_mut(image).and_then(|i| i.channels.get_mut(channel)) {
            *slot = display;
            // A processed channel draws through its result: that layer is redrawn with the new
            // window too (the pipeline's values come from the cache), not only at the drag's end
            self.after_change(Changed::Display(image.to_string()), cx);
        }
    }

    /// The drag ended: the change becomes one command (undoable, saved).
    pub fn commit_live(&mut self, cx: &mut Context<Self>) {
        let Some(base) = self.live_base.take() else { return };
        let edited = std::mem::replace(&mut self.doc, base);
        for img in &edited.images {
            let before = self.doc.image(&img.id).map(|i| i.channels.clone()).unwrap_or_default();
            for (c, ch) in img.channels.iter().enumerate() {
                if before.get(c) != Some(ch) {
                    let _ = self
                        .execute(Command::SetChannel { image: img.id.clone(), channel: c, display: ch.clone() }, cx);
                }
            }
        }
    }
}
