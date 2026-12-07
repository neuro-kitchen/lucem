//! Keeping the canvas in step with the store: camera, threshold preview, cells, paint, live results, segmentation prompts.

#[allow(unused_imports)]
use super::*;

impl ImageCanvas {
    /// The camera moved: results for the new view follow once it rests (200 ms).
    pub(super) fn camera_changed(&mut self, cx: &mut Context<Self>) {
        cx.notify();
        if !self.syncing {
            cx.emit(CanvasEvent::Camera { zoom: self.zoom, center: self.center });
        }
        let results = self.results_source;
        self.refresh = Some(cx.spawn(async move |this, cx| {
            cx.background_executor().timer(Duration::from_millis(200)).await;
            let _ = this.update(cx, |c, cx| {
                if results {
                    c.request_results(cx);
                }
                c.prefetch_raw(cx);
            });
        }));
    }

    /// The Threshold tool's mask over the visible region, recomputed (off the UI thread) when
    /// the settings or the view change.
    pub(super) fn sync_threshold(&mut self, cx: &mut Context<Self>) {
        let t = self.store.read(cx).tool.clone();
        let Some(v) = &self.viewer else { return };
        if t.tool != Tool::Threshold {
            self.threshold = None;
            self.threshold_for.clear();
            return;
        }
        let py = v.pyramid.clone();
        let rect = self.visible();
        // The finest level whose visible region fits 1024 px a side
        let level = (0..py.levels.len())
            .find(|&l| (rect[2] / py.levels[l].downsample).max(rect[3] / py.levels[l].downsample) <= 1024.0)
            .unwrap_or(py.coarsest());
        let plane = self.plane_at(level);
        let key = format!(
            "{level}/{plane}/{:.0}/{:.0}/{:.0}/{:.0}/{}/{}/{}/{}",
            rect[0],
            rect[1],
            rect[2],
            rect[3],
            t.threshold_channel,
            t.threshold_value,
            t.threshold_above,
            t.threshold_sigma
        );
        if key == self.threshold_for {
            return;
        }
        self.threshold_for = key;
        let color = self.store.read(cx).doc.class(&t.class).map_or([0, 220, 255], |c| c.color);
        let task = cx.background_spawn(async move {
            let l = py.levels[level].clone();
            let ds = l.downsample;
            let x0 = (rect[0] / ds).floor().max(0.0) as usize;
            let y0 = (rect[1] / ds).floor().max(0.0) as usize;
            let x1 = (((rect[0] + rect[2]) / ds).ceil().max(0.0) as usize).min(l.width);
            let y1 = (((rect[1] + rect[3]) / ds).ceil().max(0.0) as usize).min(l.height);
            if x1 <= x0 || y1 <= y0 {
                return None;
            }
            let (w, h) = (x1 - x0, y1 - y0);
            let mut v = py.read_region_at(level, t.threshold_channel, plane, x0, y0, w, h).ok()?;
            geometry::blur(&mut v, w, h, t.threshold_sigma / ds);
            let mask: Vec<f32> =
                v.iter().map(|&x| if (x >= t.threshold_value) == t.threshold_above { 1.0 } else { 0.0 }).collect();
            let img = crate::view::render_layer(&mask, w, h, crate::view::LayerStyle::Mask { color, alpha: 0.5 });
            Some(([x0 as f64 * ds, y0 as f64 * ds, w as f64 * ds, h as f64 * ds], img))
        });
        self.threshold_task = Some(cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |c, cx| {
                if let Some(old) = std::mem::replace(&mut c.threshold, r) {
                    c.drops.push(old.1);
                }
                cx.notify();
            });
        }));
    }

    /// The paint raster of the visible region, made again (off the UI thread) when the strokes,
    /// the plane or the image change, when the view leaves what it covers, or when the zoom
    /// changes by more than half. It covers twice the view, so panning rarely needs a new one.
    /// Keeps the cell raster for the view (twice the view, at about screen resolution), made in
    /// the background when the view or the cells change.
    pub(super) fn sync_cells(&mut self, cx: &mut Context<Self>) {
        let Some(v) = &self.viewer else {
            self.cells = None;
            return;
        };
        let s = self.store.read(cx);
        let ov = self.overlays.unwrap_or_else(|| s.tool.overlays());
        let show_any = s.objects.show && ov.annotations;
        let n_cells = if show_any { s.objects.cell_count(&v.image) } else { 0 };
        let n_tiles = if show_any { s.objects.tile_count(&v.image) } else { 0 };
        let cell_style = s.objects.cell_style;
        let cell_stroke_px = s.objects.cell_stroke_px;
        let key = format!(
            "{}/{}/{}/{}/{}/{:?}/{:.1}/{}",
            v.image,
            s.objects.rev,
            n_cells,
            n_tiles,
            ov.opacity,
            cell_style,
            cell_stroke_px,
            s.sel.objects.join(",")
        );
        let (iw, ih) = (v.pyramid.width() as f64, v.pyramid.height() as f64);
        let view = self.visible();
        let ds_view = 1.0 / self.zoom.max(1e-9);
        let (vx0, vy0, vx1, vy1) =
            (view[0].max(0.0), view[1].max(0.0), (view[0] + view[2]).min(iw), (view[1] + view[3]).min(ih));
        // Fast path BEFORE touching or cloning any HistObject: zero allocations on steady frames
        if let Some(p) = &self.cells {
            let covers = p.image.is_none()
                || (p.rect[0] <= vx0
                    && p.rect[1] <= vy0
                    && p.rect[0] + p.rect[2] >= vx1
                    && p.rect[1] + p.rect[3] >= vy1);
            let ratio = p.ds / ds_view;
            if p.key == key && covers && (0.67..=1.5).contains(&ratio) {
                return;
            }
        }
        let x0 = (view[0] - view[2] * 0.5).clamp(0.0, iw);
        let y0 = (view[1] - view[3] * 0.5).clamp(0.0, ih);
        let x1 = (view[0] + view[2] * 1.5).clamp(0.0, iw);
        let y1 = (view[1] + view[3] * 1.5).clamp(0.0, ih);
        let rect = [x0, y0, (x1 - x0).max(1.0), (y1 - y0).max(1.0)];
        let ds = ds_view.max(rect[2].max(rect[3]) / PAINT_MAX_SIDE);
        let want = format!("{key}/{:.0}/{:.0}/{:.0}/{:.0}/{ds:.5}", rect[0], rect[1], rect[2], rect[3]);
        if self.cells_want == want {
            return;
        }
        self.cells_want = want;
        if n_cells == 0 && n_tiles == 0 {
            if let Some(old) = self.cells.replace(PaintLayer { rect, ds, key, image: None }).and_then(|p| p.image) {
                self.drops.push(old);
            }
            return;
        }
        // Server-side viewport rasterization (QuPath / Cytomine pattern): when connected to
        // `lucem runtime` on wasm32, ask the native server to rasterize the visible viewport into a
        // ~20 KB PNG instead of doing polygon math on the single-threaded WASM main thread.
        #[cfg(target_family = "wasm")]
        if s.objects.remote_cells.get(&v.image).copied().unwrap_or(0) > 0
            || s.objects.remote_tiles.get(&v.image).copied().unwrap_or(0) > 0
        {
            let served = v
                .pyramid
                .path
                .as_ref()
                .map(|p| p.to_string_lossy().into_owned())
                .and_then(|p| crate::data::remote::split_remote(&p).map(|(_, s)| s.to_string()));
            if let (Some(link), Some(path)) = (crate::data::remote::page_link(), served) {
                let alpha = ov.opacity;
                let selected = s.sel.objects.clone();
                self.cells_task = Some(cx.spawn(async move |this, cx| {
                    let image =
                        crate::data::objects::server_cells_raster(&link, &path, rect, ds, alpha, selected).await;
                    let _ = this.update(cx, |c, cx| {
                        if let Some(old) = c.cells.replace(PaintLayer { rect, ds, key, image }).and_then(|p| p.image) {
                            c.drops.push(old);
                        }
                        cx.notify();
                    });
                }));
                return;
            }
        }
        // Viewport-cull BEFORE cloning so 100k+ detected cells never OOM or stall the UI thread
        const MAX_RASTER_CELLS: usize = 25_000;
        let sel_set: std::collections::HashSet<&str> = s.sel.objects.iter().map(String::as_str).collect();
        let mut visible_indices: Vec<(bool, usize)> = Vec::new();
        if let Some(list) = s.objects.cells.get(&v.image) {
            for (i, o) in list.iter().enumerate() {
                let (bx0, by0, bx1, by1) = lucem::objects::polygon::bounds(&o.roi);
                if bx1 >= x0 && by1 >= y0 && bx0 <= x1 && by0 <= y1 {
                    visible_indices.push((true, i));
                }
            }
        }
        if let Some(list) = s.objects.tiles.get(&v.image) {
            for (i, o) in list.iter().enumerate() {
                let (bx0, by0, bx1, by1) = lucem::objects::polygon::bounds(&o.roi);
                if bx1 >= x0 && by1 >= y0 && bx0 <= x1 && by0 <= y1 {
                    visible_indices.push((false, i));
                }
            }
        }
        let stride = (visible_indices.len() / MAX_RASTER_CELLS).max(1);
        let mut cells: Vec<lucem::objects::HistObject> =
            Vec::with_capacity(visible_indices.len().min(MAX_RASTER_CELLS));
        let mut selected: std::collections::HashSet<usize> = std::collections::HashSet::new();
        let raw_cells = s.objects.cells.get(&v.image);
        let raw_tiles = s.objects.tiles.get(&v.image);
        for (is_cell, idx) in visible_indices.into_iter().step_by(stride) {
            let obj = if is_cell { raw_cells.and_then(|v| v.get(idx)) } else { raw_tiles.and_then(|v| v.get(idx)) };
            if let Some(o) = obj {
                let tag = format!("{}{}", if is_cell { "c" } else { "t" }, o.id);
                if sel_set.contains(tag.as_str()) {
                    selected.insert(cells.len());
                }
                cells.push(o.clone());
            }
        }
        if cells.is_empty() {
            if let Some(old) = self.cells.replace(PaintLayer { rect, ds, key, image: None }).and_then(|p| p.image) {
                self.drops.push(old);
            }
            return;
        }
        let color = s.object_color();
        let alpha = ov.opacity;
        let work = cx.background_spawn(async move {
            crate::data::objects::cells_raster(&cells, &color, rect, ds, alpha, &selected, cell_style, cell_stroke_px)
        });
        self.cells_task = Some(cx.spawn(async move |this, cx| {
            let image = work.await;
            let _ = this.update(cx, |c, cx| {
                if let Some(old) = c.cells.replace(PaintLayer { rect, ds, key, image }).and_then(|p| p.image) {
                    c.drops.push(old);
                }
                cx.notify();
            });
        }));
    }

    pub(super) fn sync_paint(&mut self, cx: &mut Context<Self>) {
        let Some(v) = &self.viewer else {
            self.paint = None;
            return;
        };
        let s = self.store.read(cx);
        let ov = self.overlays.unwrap_or_else(|| s.tool.overlays());
        let (shown, alpha) = (ov.annotations, PAINT_ALPHA * ov.opacity);
        let key = format!("{}/{}/{}/{shown}/{alpha:.3}", v.image, self.z, s.annotations_rev);
        let (iw, ih) = (v.pyramid.width() as f64, v.pyramid.height() as f64);
        let view = self.visible();
        let ds_view = 1.0 / self.zoom.max(1e-9);
        let (vx0, vy0, vx1, vy1) =
            (view[0].max(0.0), view[1].max(0.0), (view[0] + view[2]).min(iw), (view[1] + view[3]).min(ih));
        if let Some(p) = &self.paint {
            let covers = p.image.is_none()
                || (p.rect[0] <= vx0
                    && p.rect[1] <= vy0
                    && p.rect[0] + p.rect[2] >= vx1
                    && p.rect[1] + p.rect[3] >= vy1);
            let ratio = p.ds / ds_view;
            if p.key == key && covers && (0.67..=1.5).contains(&ratio) {
                return;
            }
        }
        // Twice the view, inside the image
        let x0 = (view[0] - view[2] * 0.5).clamp(0.0, iw);
        let y0 = (view[1] - view[3] * 0.5).clamp(0.0, ih);
        let x1 = (view[0] + view[2] * 1.5).clamp(0.0, iw);
        let y1 = (view[1] + view[3] * 1.5).clamp(0.0, ih);
        let rect = [x0, y0, (x1 - x0).max(1.0), (y1 - y0).max(1.0)];
        let ds = ds_view.max(rect[2].max(rect[3]) / PAINT_MAX_SIDE);
        let want = format!("{key}/{:.0}/{:.0}/{:.0}/{:.0}/{ds:.5}", rect[0], rect[1], rect[2], rect[3]);
        if self.paint_want == want {
            return;
        }
        self.paint_want = want;
        let z = self.z;
        let strokes: Vec<Annotation> = if shown {
            s.doc
                .annotations_of(&v.image)
                .filter(|a| a.on_plane(z) && matches!(a.shape, Shape::Stroke { .. }))
                .cloned()
                .collect()
        } else {
            Vec::new()
        };
        let classes: Vec<(String, [u8; 3], f32)> =
            s.doc.classes.iter().filter(|c| c.visible).map(|c| (c.name.clone(), c.color, c.opacity)).collect();
        if strokes.is_empty() {
            if let Some(old) = self.paint.replace(PaintLayer { rect, ds, key, image: None }).and_then(|p| p.image) {
                self.drops.push(old);
            }
            return;
        }
        let work = cx.background_spawn(async move { paint_raster(&strokes, &classes, rect, ds, alpha) });
        self.paint_task = Some(cx.spawn(async move |this, cx| {
            let (rect, image) = work.await;
            let _ = this.update(cx, |c, cx| {
                if let Some(old) = c.paint.replace(PaintLayer { rect, ds, key, image }).and_then(|p| p.image) {
                    c.drops.push(old);
                }
                cx.notify();
            });
        }));
    }

    /// The brush or eraser stroke in progress as a raster at screen resolution (an eraser shows
    /// as a dark wash until it is applied).
    pub(super) fn refresh_live(&mut self, cx: &App) {
        let Some(Gesture::Path { tool, points, radius }) = &self.gesture else { return };
        let (x0, y0, x1, y1) = points.iter().fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
            (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
        });
        let r = *radius;
        let rect = [x0 - r - 1.0, y0 - r - 1.0, x1 - x0 + 2.0 * r + 2.0, y1 - y0 + 2.0 * r + 2.0];
        let ds = (1.0 / self.zoom.max(1e-9)).max(rect[2].max(rect[3]) / PAINT_MAX_SIDE);
        let s = self.store.read(cx);
        let erase = *tool == Tool::Eraser;
        let color = if erase { [0, 0, 0] } else { s.doc.class(&s.tool.class).map_or([255, 255, 255], |c| c.color) };
        let stroke = Annotation {
            id: String::new(),
            image: String::new(),
            shape: Shape::Stroke { points: points.clone(), radius: r, erase: false },
            class: "live".into(),
            note: String::new(),
            z: None,
        };
        let (covered, image) = paint_raster(&[stroke], &[("live".to_string(), color, 1.0)], rect, ds, PAINT_ALPHA);
        if let Some(old) = std::mem::replace(&mut self.live, image.map(|i| (covered, i))) {
            self.drops.push(old.1);
        }
    }

    /// Sends the visible region (its shown channels as RGB, at the finest level that fits 1024 px a
    /// side) and the prompt to the segmentation model; the regions it outlines become annotations.
    pub(super) fn segment(&mut self, prompt: SamPrompt, cx: &mut Context<Self>) {
        use std::hash::{Hash, Hasher};
        let Some(v) = &self.viewer else { return };
        let py = v.pyramid.clone();
        let (iw, ih) = (py.width() as f64, py.height() as f64);
        let rect = self.visible();
        let (rx0, ry0, rx1, ry1) =
            (rect[0].max(0.0), rect[1].max(0.0), (rect[0] + rect[2]).min(iw), (rect[1] + rect[3]).min(ih));
        if rx1 <= rx0 || ry1 <= ry0 {
            return;
        }
        let level = (0..py.levels.len())
            .find(|&l| (rx1 - rx0).max(ry1 - ry0) / py.levels[l].downsample <= 1024.0)
            .unwrap_or(py.coarsest());
        let l = py.levels[level].clone();
        let ds = l.downsample;
        let (x0, y0) = ((rx0 / ds).floor() as usize, (ry0 / ds).floor() as usize);
        let w = (((rx1 - rx0) / ds).ceil() as usize).max(1).min(l.width.saturating_sub(x0));
        let h = (((ry1 - ry0) / ds).ceil() as usize).max(1).min(l.height.saturating_sub(y0));
        if w < 8 || h < 8 {
            return;
        }
        let plane = self.plane_at(level);
        let displays = v.displays.clone();
        let mut planes = Vec::new();
        for (c, d) in displays.iter().enumerate().filter(|(_, d)| d.visible) {
            match v.service.read_region(level, plane, c, x0, y0, w, h) {
                Ok(p) => planes.push((p, *d)),
                Err(e) => return self.store.update(cx, |s, cx| s.set_status(format!("Segment: {e}"), cx)),
            }
        }
        if planes.is_empty() {
            return self.store.update(cx, |s, cx| s.set_status("Segment: no channel is shown", cx));
        }
        let refs: Vec<(&[f32], ChannelDisplay)> = planes.iter().map(|(p, d)| (p.as_slice(), *d)).collect();
        let bgra = crate::view::composite_bgra(&refs, w * h);
        let rgb: Vec<u8> = bgra.as_chunks::<4>().0.iter().flat_map(|p| [p[2], p[1], p[0]]).collect();
        let mut hasher = std::collections::hash_map::DefaultHasher::new();
        (&v.image, level, plane, x0, y0, w, h, format!("{:?}", displays)).hash(&mut hasher);
        let to = |p: [f64; 2]| (((p[0] / ds) - x0 as f64) as f32, ((p[1] / ds) - y0 as f64) as f32);
        let prompts = vec![match prompt {
            SamPrompt::Point(p, positive) => {
                let (x, y) = to(p);
                lucem_ml::Prompt::Point { x, y, positive }
            }
            SamPrompt::Box(a, b) => {
                let ((ax, ay), (bx, by)) = (to(a), to(b));
                lucem_ml::Prompt::Box { x0: ax.min(bx), y0: ay.min(by), x1: ax.max(bx), y1: ay.max(by) }
            }
        }];
        let job = crate::data::ml::SegmentJob {
            image: v.image.clone(),
            z: self.plane_of_drawing(),
            class: self.store.read(cx).tool.class.clone(),
            origin: [x0 as f64 * ds, y0 as f64 * ds],
            ds,
            width: w as u32,
            height: h as u32,
            rgb,
            prompts,
            key: format!("{:016x}", hasher.finish()),
        };
        // A volume, with "Through z": the object is followed on the planes of this level
        let through = (self.store.read(cx).tool.sam_through_z && py.is_volume()).then(|| crate::data::ml::ZRun {
            reader: v.service.region_reader(),
            level,
            plane,
            depth: l.depth,
            z_downsample: l.z_downsample,
            x0,
            y0,
            displays: displays.iter().enumerate().filter(|(_, d)| d.visible).map(|(c, d)| (c, *d)).collect(),
        });
        self.store.update(cx, |s, cx| s.segment(job, through, cx));
    }
}
