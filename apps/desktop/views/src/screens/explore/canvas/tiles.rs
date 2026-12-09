//! What is drawn: the wand's start, the 3D viewer, the tiles planned for the view, the pixel readout, raw prefetching.

#[allow(unused_imports)]
use super::*;

impl ImageCanvas {
    /// Starts a wand stroke at `p`: reads the visible region of the visible channels from cache
    /// (falling back to cached coarser LOD tiles so it never blocks the UI thread on wasm32).
    pub(super) fn start_wand(&mut self, p: [f64; 2], cx: &mut Context<Self>) -> Option<Wand> {
        let shown = self.shown_channels(cx);
        let (level, x0, y0, w, h, plane) = self.wand_region()?;
        let v = self.viewer.as_ref()?;
        let ds = v.pyramid.levels[level].downsample;
        let mut channels = Vec::new();
        for (c, d) in v.display_docs.iter().enumerate().filter(|(c, _)| shown.contains(c)) {
            let cached = v.service.read_region_cached(level, plane, c, x0, y0, w, h);
            #[cfg(not(target_family = "wasm"))]
            let mut raw = match cached {
                Some(buf) => buf,
                None => v.service.read_region(level, plane, c, x0, y0, w, h).ok()?,
            };
            #[cfg(target_family = "wasm")]
            let Some(mut raw) = cached else {
                continue;
            };
            let span = (d.max - d.min).max(1e-12);
            raw.iter_mut().for_each(|x| *x = ((*x - d.min) / span).clamp(0.0, 1.0));
            let smooth_r = self.store.read(cx).tool.wand_smooth.round().max(0.0) as usize;
            let smoothed = if smooth_r > 0 { box_blur_f32(&raw, w, h, smooth_r) } else { raw };
            channels.push(smoothed);
        }
        if channels.is_empty() {
            self.prefetch_raw(cx);
            self.store.update(cx, |s, cx| {
                s.set_status("Wand: loading the pixels of this view; click again in a moment.", cx);
            });
            return None;
        }
        let s = self.store.read(cx);
        let color = s.doc.class(&s.tool.class).map_or([255, 255, 255], |c| c.color);
        let flood = s.tool.wand_flood;
        let snap_edges = s.tool.wand_snap_edges;
        let grad = sobel_gradient_map(&channels, w, h);
        let mut wand = Wand {
            level,
            ds,
            x0,
            y0,
            w,
            h,
            channels,
            grad,
            mask: vec![0; w * h],
            bbox: None,
            radius: self.brush_radius(cx),
            flood,
            snap_edges,
            last: p,
            tolerance: s.tool.wand_tolerance,
            color,
            overlay: None,
        };
        let _ = wand.level;
        wand.stamp(p, false);
        wand.refresh_overlay();
        Some(wand)
    }

    /// Asks the store for the results of what it shows.
    pub fn request_results(&mut self, cx: &mut Context<Self>) {
        let Some(v) = &self.viewer else { return };
        let req = ResultRequest {
            image: v.image.clone(),
            rect: self.visible(),
            zoom: self.zoom * self.scale as f64,
            z: self.z,
        };
        self.store.update(cx, |s, cx| s.request_results(req, cx));
    }

    /// Centres the view on level-0 point `p` (keeps the zoom).
    pub fn reveal(&mut self, p: [f64; 2], cx: &mut Context<Self>) {
        self.center = (p[0], p[1]);
        self.camera_changed(cx);
    }

    // ------------------------------------------------------------------------
    // Tiles
    // ------------------------------------------------------------------------

    /// Follows the store: the shown image (a new viewer) and its channel display.
    pub(super) fn sync_viewer(&mut self, cx: &mut Context<Self>) {
        let s = self.store.read(cx);
        let active = self.image_id(s);
        let pyramid = active.as_ref().and_then(|id| s.pyramids.get(id).cloned());
        let mut docs: Vec<ChannelDoc> =
            active.as_ref().and_then(|id| s.doc.image(id)).map(|i| i.channels.clone()).unwrap_or_default();
        // A channel shown processed is drawn by its result, not raw (non-destructive processing).
        // When `show_results` is off (e.g. while holding "Hold to compare"), draw the raw channels
        // directly so the original image is visible instead of black!
        let ov = self.overlays.unwrap_or_else(|| s.tool.overlays());
        // With the compare curtain, raw stays under it: the left side shows it, the result covers
        // only the right side
        if ov.results
            && self.curtain.is_none()
            && let Some(id) = &active
        {
            // Raw until its result has come: a step just added does not blank the channel. Only an
            // image replaces the channel; a mask or labels (a threshold) draws over it
            for (c, view) in s.processed_channels(id) {
                let ready = s.results.get(&view).is_some_and(|r| {
                    &r.image == id && r.layer.is_some() && r.port == Some(lucem_operations::PortType::Image)
                });
                if ready && let Some(d) = docs.get_mut(c) {
                    d.visible = false;
                }
            }
        }
        // A cell of the Channels view draws its one channel
        if let Some(only) = self.channel {
            for (i, d) in docs.iter_mut().enumerate() {
                d.visible = i == only;
            }
        }
        match (&active, pyramid) {
            (Some(id), Some(py)) => {
                let same = self.viewer.as_ref().is_some_and(|v| &v.image == id && Arc::ptr_eq(&v.pyramid, &py));
                if !same {
                    if let Some(old) = self.viewer.take() {
                        self.drops.extend(old.tiles.into_values().map(|t| t.image));
                    }
                    let (service, rx) = TileService::new(py.clone(), self.threads);
                    let mut rx = rx;
                    let pump = cx.spawn(async move |this, cx| {
                        while let Ok(first) = rx.recv().await {
                            let mut batch = vec![first];
                            while let Some(more) = rx.try_recv() {
                                batch.push(more);
                            }
                            if this.update(cx, |c, cx| c.on_tiles(batch, cx)).is_err() {
                                break;
                            }
                        }
                    });
                    self.viewer = Some(Viewer {
                        image: id.clone(),
                        pyramid: py,
                        service,
                        tiles: HashMap::new(),
                        failed: HashSet::new(),
                        rev: 0,
                        displays: Arc::new(Vec::new()),
                        display_docs: Vec::new(),
                        requested: Vec::new(),
                        requested_rev: u64::MAX,
                        display_changed: None,
                        last_display_change: None,
                        opened: Some(web_time::Instant::now()),
                        pending: Default::default(),
                        _pump: pump,
                    });
                    self.polygon.clear();
                    self.gesture = None;
                    self.fit_pending = true;
                    self.z = self.store.read(cx).cursor_of(id).map_or(0, |c| c[0]);
                }
                let v = self.viewer.as_mut().expect("just set");
                if v.display_docs != docs {
                    // A first display (the image just opened) is not a change being dragged
                    if !v.display_docs.is_empty() {
                        let now = web_time::Instant::now();
                        let run = v.last_display_change.is_some_and(|t| now.duration_since(t) < SETTLE);
                        v.display_changed = run.then_some(now);
                        v.last_display_change = Some(now);
                    }
                    v.display_docs = docs.clone();
                    v.rev += 1;
                    v.displays = Arc::new(
                        docs.iter()
                            .map(|c| ChannelDisplay {
                                visible: c.visible,
                                color: [
                                    c.color[0] as f32 / 255.0,
                                    c.color[1] as f32 / 255.0,
                                    c.color[2] as f32 / 255.0,
                                ],
                                min: c.min,
                                max: c.max,
                                gamma: c.gamma,
                            })
                            .collect(),
                    );
                }
            }
            _ => {
                if let Some(old) = self.viewer.take() {
                    self.drops.extend(old.tiles.into_values().map(|t| t.image));
                }
            }
        }
    }

    pub(super) fn on_tiles(&mut self, batch: Vec<TileResult>, cx: &mut Context<Self>) {
        let Some(v) = self.viewer.as_mut() else { return };
        v.pending.extend(batch);
        cx.notify();
    }

    /// Uploads up to [`UPLOADS_PER_FRAME`] finished tiles; whether more wait.
    pub(super) fn take_pending(&mut self, cx: &mut Context<Self>) -> bool {
        let _span = tracing::trace_span!("canvas.upload").entered();
        let Some(v) = self.viewer.as_mut() else { return false };
        let n = v.pending.len().min(UPLOADS_PER_FRAME);
        let batch: Vec<TileResult> = v.pending.drain(..n).collect();
        for r in batch {
            match r {
                TileResult::Ready(t) => {
                    let keep = v.tiles.get(&t.key).is_none_or(|old| old.rev <= t.rev);
                    if keep {
                        if let Some(t0) = v.opened.take()
                            && std::env::var_os("LUCEM_PREVIEW_TIMING").is_some()
                        {
                            eprintln!(
                                "[lucem-first-paint] {}: first tile {:.1} ms after opening",
                                v.image,
                                t0.elapsed().as_secs_f64() * 1e3
                            );
                        }
                        if let Some(old) = v.tiles.insert(t.key, t) {
                            self.drops.push(old.image);
                        }
                    } else {
                        self.drops.push(t.image);
                    }
                }
                TileResult::Failed(k, e) => {
                    if v.failed.insert(k) && v.failed.len() == 1 {
                        let msg = format!("Some tiles could not be read: {e}");
                        self.store.update(cx, |s, cx| s.set_status(msg, cx));
                    }
                }
            }
        }
        !v.pending.is_empty()
    }

    /// Asks for the tiles in view, evicts far ones; returns what to draw (coarse first).
    pub(super) fn plan_tiles(&mut self) -> Vec<(Bounds<Pixels>, Arc<RenderImage>)> {
        let _span = tracing::trace_span!("canvas.plan").entered();
        let (vw, vh) = self.view_size();
        let rect = self.visible();
        let (zoom, scale, center, z0) = (self.zoom, self.scale as f64, self.center, self.z);
        let Some(v) = self.viewer.as_mut() else { return Vec::new() };
        let py = v.pyramid.clone();
        let coarsest = py.coarsest();
        // While the display is being changed, one level coarser: the new look at once
        let settling = v.display_changed.is_some_and(|t| t.elapsed() < SETTLE);
        let sharp = py.level_for_zoom(zoom * scale);
        let target = if settling { (sharp + 1).min(coarsest) } else { sharp };
        let plane = |level: usize| {
            let l = &py.levels[level];
            ((z0 as f64 / l.z_downsample) as usize).min(l.depth - 1)
        };
        let tiles_in = |level: usize| -> Vec<TileKey> {
            let l = &py.levels[level];
            let ds = l.downsample;
            let z = plane(level);
            let (tw, th) = (l.tile_w as f64 * ds, l.tile_h as f64 * ds);
            let tx0 = (rect[0] / tw).floor().max(0.0) as usize;
            let ty0 = (rect[1] / th).floor().max(0.0) as usize;
            let tx1 = (((rect[0] + rect[2]) / tw).ceil().max(0.0) as usize).min(l.tiles_x());
            let ty1 = (((rect[1] + rect[3]) / th).ceil().max(0.0) as usize).min(l.tiles_y());
            let mut out = Vec::new();
            for ty in ty0..ty1 {
                for tx in tx0..tx1 {
                    out.push(TileKey { level, z, tx, ty });
                }
            }
            out
        };
        let dist = |k: &TileKey| {
            let l = &py.levels[k.level];
            let ds = l.downsample;
            let (mx, my) = ((k.tx as f64 + 0.5) * l.tile_w as f64 * ds, (k.ty as f64 + 0.5) * l.tile_h as f64 * ds);
            (mx - center.0).hypot(my - center.1)
        };
        // What to ask for: the coarsest level (whole, few tiles) first, then the target level
        let mut want: Vec<TileKey> = Vec::new();
        if coarsest != target {
            let l = &py.levels[coarsest];
            for ty in 0..l.tiles_y() {
                for tx in 0..l.tiles_x() {
                    want.push(TileKey { level: coarsest, z: plane(coarsest), tx, ty });
                }
            }
        }
        let mut fine = tiles_in(target);
        fine.sort_by(|a, b| dist(a).total_cmp(&dist(b)));
        want.extend(fine.iter().copied());
        let rev = v.rev;
        let missing: Vec<TileKey> = want
            .iter()
            .copied()
            .filter(|k| !v.failed.contains(k) && v.tiles.get(k).is_none_or(|t| t.rev < rev))
            .collect();
        if missing != v.requested || v.requested_rev != rev {
            v.service.request(rev, v.displays.clone(), missing.clone());
            v.requested = missing;
            v.requested_rev = rev;
        }
        // Evict: never the coarsest level or what is in view at the target level
        if v.tiles.len() > TILE_CAP {
            let keep: HashSet<TileKey> = fine.iter().copied().collect();
            let mut extra: Vec<TileKey> =
                v.tiles.keys().copied().filter(|k| k.level != coarsest && !keep.contains(k)).collect();
            extra.sort_by(|a, b| {
                let la = (a.level as i64 - target as i64).abs();
                let lb = (b.level as i64 - target as i64).abs();
                lb.cmp(&la).then(dist(b).total_cmp(&dist(a)))
            });
            let n = v.tiles.len() - TILE_CAP;
            for k in extra.into_iter().take(n) {
                if let Some(t) = v.tiles.remove(&k) {
                    self.drops.push(t.image);
                }
            }
        }
        // Draw: from the coarsest level down to the target, what is in view
        let mut draw = Vec::new();
        let v = self.viewer.as_ref().expect("checked");
        for level in (target..=coarsest).rev() {
            for k in tiles_in(level) {
                let Some(t) = v.tiles.get(&k) else { continue };
                // While settling, a finer tile of the old look would cover the new coarse one
                if settling && level < target && t.rev < v.rev {
                    continue;
                }
                let l = &py.levels[level];
                let ds = l.downsample;
                let x0 = (k.tx * l.tile_w) as f64 * ds;
                let y0 = (k.ty * l.tile_h) as f64 * ds;
                let (sx, sy) = (
                    ((x0 - center.0) * zoom + vw as f64 / 2.0) as f32,
                    ((y0 - center.1) * zoom + vh as f64 / 2.0) as f32,
                );
                let (sw, sh) = ((t.width as f64 * ds * zoom) as f32, (t.height as f64 * ds * zoom) as f32);
                // Half a pixel of overlap hides seams between neighbours
                // Plane-local: the paint adds where the plane is now
                let b = Bounds { origin: point(px(sx - 0.25), px(sy - 0.25)), size: size(px(sw + 0.5), px(sh + 0.5)) };
                draw.push((b, t.image.clone()));
            }
        }
        draw
    }

    /// Pyramid level and raw values under the pointer.
    pub(super) fn readout(&self) -> Option<([f64; 2], usize, Vec<Option<f32>>)> {
        let v = self.viewer.as_ref()?;
        let m = self.mouse?;
        let p = self.to_image(m);
        if p[0] < 0.0 || p[1] < 0.0 || p[0] >= v.pyramid.width() as f64 || p[1] >= v.pyramid.height() as f64 {
            return Some((p, 0, Vec::new()));
        }
        let level = v.pyramid.level_for_zoom(self.zoom * self.scale as f64);
        let ds = v.pyramid.levels[level].downsample;
        let mut vals = v.service.sample(level, self.plane_at(level), (p[0] / ds) as usize, (p[1] / ds) as usize);
        // Not cached at this level yet (or drawn from results): the nearest coarser level that is
        for l2 in (level + 1)..v.pyramid.levels.len() {
            if vals.iter().all(Option::is_some) {
                break;
            }
            let d2 = v.pyramid.levels[l2].downsample;
            let more = v.service.sample(l2, self.plane_at(l2), (p[0] / d2) as usize, (p[1] / d2) as usize);
            for (a, b) in vals.iter_mut().zip(more) {
                if a.is_none() {
                    *a = b;
                }
            }
        }
        Some((p, level, vals))
    }

    /// The channels the user shows (processed ones included), or the cell's one channel.
    pub(super) fn shown_channels(&self, cx: &App) -> Vec<usize> {
        let Some(v) = self.viewer.as_ref() else { return Vec::new() };
        if let Some(only) = self.channel {
            return vec![only];
        }
        self.store
            .read(cx)
            .doc
            .image(&v.image)
            .map(|i| i.channels.iter().enumerate().filter(|(_, d)| d.visible).map(|(c, _)| c).collect())
            .unwrap_or_default()
    }

    /// The region the wand works on: `level, x0, y0, w, h, plane`, at most 1024 px a side.
    pub(super) fn wand_region(&self) -> Option<(usize, usize, usize, usize, usize, usize)> {
        let py = &self.viewer.as_ref()?.pyramid;
        let rect = self.visible();
        let mut level = py.level_for_zoom(self.zoom * self.scale as f64);
        while level < py.coarsest()
            && ((rect[2] / py.levels[level].downsample) as usize).max((rect[3] / py.levels[level].downsample) as usize)
                > 1024
        {
            level += 1;
        }
        let l = &py.levels[level];
        let ds = l.downsample;
        let x0 = (rect[0] / ds).floor().max(0.0) as usize;
        let y0 = (rect[1] / ds).floor().max(0.0) as usize;
        let x1 = (((rect[0] + rect[2]) / ds).ceil().max(0.0) as usize).min(l.width);
        let y1 = (((rect[1] + rect[3]) / ds).ceil().max(0.0) as usize).min(l.height);
        (x1 > x0 && y1 > y0).then(|| (level, x0, y0, x1 - x0, y1 - y0, self.plane_at(level)))
    }

    /// Reads (in the background) the raw tiles of shown channels the tile service does not draw
    /// (those drawn from their results), or ALL channels when Pixel Probe is active, so the
    /// readout, probe HUD and wand always have real pixel values.
    pub(super) fn prefetch_raw(&mut self, cx: &mut Context<Self>) {
        let probe_active = self.tool(cx) == Tool::Probe;
        let chans: Vec<usize> = {
            let Some(v) = self.viewer.as_ref() else { return };
            if probe_active {
                (0..v.pyramid.channels.len()).collect()
            } else {
                self.shown_channels(cx)
                    .into_iter()
                    .filter(|c| !v.display_docs.get(*c).is_some_and(|d| d.visible))
                    .collect()
            }
        };
        if chans.is_empty() {
            return;
        }
        let Some((level, x0, y0, w, h, plane)) = self.wand_region() else { return };
        let key = (level, x0, y0, w, h, plane, chans.clone());
        if self.prefetched.as_ref() == Some(&key) {
            return;
        }
        self.prefetched = Some(key);
        let Some(v) = self.viewer.as_ref() else { return };
        let reader = v.service.region_reader();
        let coarsest = v.pyramid.coarsest();
        let (cw, ch) = (v.pyramid.levels[coarsest].width, v.pyramid.levels[coarsest].height);
        let cplane = self.plane_at(coarsest);
        let task = cx.background_spawn(async move {
            for &c in &chans {
                let _ = reader.read_region(coarsest, cplane, c, 0, 0, cw, ch);
                let _ = reader.read_region(level, plane, c, x0, y0, w, h);
            }
        });
        cx.spawn(async move |this, cx| {
            task.await;
            let _ = this.update(cx, |_, cx| cx.notify());
        })
        .detach();
    }
}
