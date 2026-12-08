//! Mouse, wheel and keys: drawing, selecting, resizing and moving annotations, panning and zooming.

#[allow(unused_imports)]
use super::*;

impl ImageCanvas {
    // ------------------------------------------------------------------------
    // Tools
    // ------------------------------------------------------------------------

    pub(super) fn tool(&self, cx: &App) -> Tool {
        self.store.read(cx).tool.tool
    }

    /// The brush radius in level-0 px.
    pub(super) fn brush_radius(&self, cx: &App) -> f64 {
        let t = &self.store.read(cx).tool;
        if t.brush_in_image { t.brush_image_px } else { t.brush_px as f64 / self.zoom }
    }

    pub(super) fn add_annotation(&mut self, shape: Shape, cx: &mut Context<Self>) {
        let Some(image) = self.viewer.as_ref().map(|v| v.image.clone()) else { return };
        let class = if matches!(shape, Shape::Line { .. }) {
            "Measurement".to_string()
        } else {
            self.store.read(cx).tool.class.clone()
        };
        let z = self.plane_of_drawing();
        let a = Annotation { id: String::new(), image, shape, class, note: String::new(), z };
        self.store.update(cx, |s, cx| {
            if s.execute(Command::AddAnnotation { annotation: a }, cx).is_ok()
                && let Some(last) = s.doc.annotations.last().map(|a| a.id.clone())
            {
                s.select([last], cx);
            }
        });
    }

    /// The outline(s) of what a brush stroke painted (level-0 px), traced once per version.
    pub(super) fn stroke_outlines(&self, id: &str, points: &[[f64; 2]], radius: f64) -> Vec<Vec<[f64; 2]>> {
        let key = format!("{id}/{}/{radius}/{:?}", points.len(), points.last());
        if let Some(o) = self.outlines.borrow().get(&key) {
            return o.clone();
        }
        let o = traced(points, radius, false);
        let mut cache = self.outlines.borrow_mut();
        if cache.len() > 64 {
            cache.clear();
        }
        cache.insert(key, o.clone());
        o
    }

    /// The plane new annotations belong to: the shown plane of a volume, none on a 2D image.
    pub(super) fn plane_of_drawing(&self) -> Option<usize> {
        self.viewer.as_ref().filter(|v| v.pyramid.is_volume()).map(|_| self.z)
    }

    /// The topmost annotation of the shown image at `p`.
    pub(super) fn hit(&self, p: [f64; 2], cx: &App) -> Option<String> {
        let image = self.viewer.as_ref()?.image.clone();
        let s = self.store.read(cx);
        let tol = 6.0 / self.zoom;
        s.doc
            .annotations
            .iter()
            .rev()
            .filter(|a| a.image == image && a.on_plane(self.z) && s.doc.class(&a.class).is_none_or(|c| c.visible))
            .find(|a| a.shape.hit(p[0], p[1], tol))
            .map(|a| a.id.clone())
    }

    /// Tests whether `p` is on an edge, corner, or endpoint of a selected resizable shape.
    pub(super) fn hit_resize_handle(&self, p: [f64; 2], tool: Tool, cx: &App) -> Option<(String, ResizeHandle, Shape)> {
        if !matches!(tool, Tool::Select | Tool::Rect | Tool::Ellipse | Tool::Ruler) {
            return None;
        }
        let image = self.viewer.as_ref()?.image.clone();
        let s = self.store.read(cx);
        let tol = 8.0 / self.zoom;
        for a in s.doc.annotations.iter().rev() {
            if a.image != image || !a.on_plane(self.z) || !s.sel.shapes.contains(&a.id) {
                continue;
            }
            if s.doc.class(&a.class).is_some_and(|c| !c.visible) {
                continue;
            }
            if let Shape::Line { x0, y0, x1, y1 } = &a.shape {
                if !matches!(tool, Tool::Select | Tool::Ruler) {
                    continue;
                }
                if (p[0] - x0).hypot(p[1] - y0) <= tol {
                    return Some((a.id.clone(), ResizeHandle::LineStart, a.shape.clone()));
                }
                if (p[0] - x1).hypot(p[1] - y1) <= tol {
                    return Some((a.id.clone(), ResizeHandle::LineEnd, a.shape.clone()));
                }
                continue;
            }
            let eligible = matches!(
                (&a.shape, tool),
                (Shape::Rect { .. }, Tool::Select | Tool::Rect) | (Shape::Ellipse { .. }, Tool::Select | Tool::Ellipse)
            );
            if !eligible {
                continue;
            }
            let (x0, y0, x1, y1) = a.shape.bounds();
            let near_l = (p[0] - x0).abs() <= tol;
            let near_r = (p[0] - x1).abs() <= tol;
            let near_t = (p[1] - y0).abs() <= tol;
            let near_b = (p[1] - y1).abs() <= tol;
            let in_x = p[0] >= x0 - tol && p[0] <= x1 + tol;
            let in_y = p[1] >= y0 - tol && p[1] <= y1 + tol;
            let handle = if near_l && near_t {
                Some(ResizeHandle::NorthWest)
            } else if near_r && near_t {
                Some(ResizeHandle::NorthEast)
            } else if near_l && near_b {
                Some(ResizeHandle::SouthWest)
            } else if near_r && near_b {
                Some(ResizeHandle::SouthEast)
            } else if near_t && in_x {
                Some(ResizeHandle::North)
            } else if near_b && in_x {
                Some(ResizeHandle::South)
            } else if near_l && in_y {
                Some(ResizeHandle::West)
            } else if near_r && in_y {
                Some(ResizeHandle::East)
            } else {
                None
            };
            if let Some(h) = handle {
                return Some((a.id.clone(), h, a.shape.clone()));
            }
        }
        None
    }

    pub(super) fn close_polygon(&mut self, cx: &mut Context<Self>) {
        let pts = std::mem::take(&mut self.polygon);
        if pts.len() >= 3 {
            self.add_annotation(Shape::Polygon { points: pts }, cx);
        }
        cx.notify();
    }

    pub(super) fn on_down(&mut self, e: &MouseDownEvent, window: &mut Window, cx: &mut Context<Self>) {
        window.focus(&self.focus, cx);
        if self.viewer.is_none() {
            return;
        }
        let local = self.local(e.position);
        let p = self.to_image(local);
        let tool = self.tool(cx);
        if e.button == MouseButton::Left
            && let Some(frac) = self.curtain
        {
            let cx_px = frac * self.view_size().0;
            if (local.0 - cx_px).abs() <= 10.0 {
                self.gesture = Some(Gesture::Curtain);
                cx.notify();
                return;
            }
        }
        if e.button == MouseButton::Middle || self.space || tool == Tool::Hand {
            self.gesture = Some(Gesture::Pan { mouse: local, center: self.center });
            return;
        }
        match tool {
            Tool::Zoom => self.zoom_at(if e.modifiers.alt { 0.5 } else { 2.0 }, Some(local), cx),
            Tool::Probe => {
                // Move 3D cursor to the clicked pixel and copy the multi-channel readout to clipboard
                if let Some(id) = self.viewer.as_ref().map(|v| v.image.clone()) {
                    let at = [self.z, p[1].max(0.0) as usize, p[0].max(0.0) as usize];
                    self.store.update(cx, |s, cx| s.set_cursor_of(&id, at, cx));
                }
                if let Some((pt, _, vals)) = self.readout() {
                    let s = self.store.read(cx);
                    let names: Vec<String> = s
                        .doc
                        .active()
                        .map(|i| i.channels.iter().map(|c| c.label.clone()).collect())
                        .unwrap_or_default();
                    let summary: String = names
                        .iter()
                        .enumerate()
                        .map(|(i, n)| match vals.get(i).copied().flatten() {
                            Some(v) => format!("{n}={v:.1}"),
                            None => format!("{n}=—"),
                        })
                        .collect::<Vec<_>>()
                        .join("  ");
                    let line = format!("({:.1}, {:.1})  {summary}", pt[0], pt[1]);
                    cx.write_to_clipboard(gpui_kit::ClipboardItem::new_string(line.clone()));
                    self.store.update(cx, |s, cx| s.set_status(format!("Probe copied: {line}"), cx));
                }
            }
            Tool::Select => {
                if !e.modifiers.shift
                    && let Some((id, handle, shape)) = self.hit_resize_handle(p, tool, cx)
                {
                    self.gesture = Some(Gesture::Resize { id, handle, orig: shape.clone(), current: shape });
                    cx.notify();
                    return;
                }
                match self.hit(p, cx) {
                    Some(id) => {
                        let sel = self.store.read(cx).sel.shapes.clone();
                        if e.modifiers.shift {
                            let mut s = sel.clone();
                            if !s.remove(&id) {
                                s.insert(id);
                            }
                            self.store.update(cx, |st, cx| st.select(s, cx));
                        } else if !sel.contains(&id) {
                            self.store.update(cx, |st, cx| st.select([id], cx));
                        }
                        self.gesture = Some(Gesture::Move { start: p, now: p, moved: false });
                    }
                    None => {
                        // A detected cell (or tile) under the pointer: select it
                        let object = self.store.read(cx).object_at(p);
                        match object {
                            Some(key) => self.store.update(cx, |st, cx| {
                                if !e.modifiers.shift {
                                    st.select([], cx);
                                }
                                st.select_object(key, e.modifiers.shift, cx)
                            }),
                            None if !e.modifiers.shift => self.store.update(cx, |st, cx| {
                                st.select([], cx);
                                st.sel.objects.clear();
                                cx.notify();
                            }),
                            None => {}
                        }
                        self.gesture = Some(Gesture::Pan { mouse: local, center: self.center });
                    }
                }
            }
            Tool::Rect | Tool::Ellipse | Tool::Ruler => {
                if let Some((id, handle, shape)) = self.hit_resize_handle(p, tool, cx) {
                    self.gesture = Some(Gesture::Resize { id, handle, orig: shape.clone(), current: shape });
                } else {
                    self.gesture = Some(Gesture::Drag { tool, a: p, b: p });
                }
            }
            Tool::Segment | Tool::Marquee => self.gesture = Some(Gesture::Drag { tool, a: p, b: p }),
            Tool::Lasso => self.gesture = Some(Gesture::Path { tool, points: vec![p], radius: 0.0 }),
            Tool::Brush | Tool::Eraser => {
                // Holding Alt flips Brush <-> Eraser on the fly (Photoshop/Affinity workflow)
                let active_tool =
                    if e.modifiers.alt { if tool == Tool::Brush { Tool::Eraser } else { Tool::Brush } } else { tool };
                let radius = self.brush_radius(cx);
                self.gesture = Some(Gesture::Path { tool: active_tool, points: vec![p], radius });
                self.refresh_live(cx);
            }
            Tool::Wand => {
                if let Some(w) = self.start_wand(p, cx) {
                    self.gesture = Some(Gesture::Wand(Box::new(w)));
                }
            }
            Tool::Threshold => self.gesture = Some(Gesture::Pan { mouse: local, center: self.center }),
            Tool::Polygon => {
                if e.click_count >= 2 {
                    self.close_polygon(cx);
                } else {
                    // A click on the first corner closes it too
                    let near_first = self.polygon.first().is_some_and(|f| {
                        let s = self.to_screen(*f);
                        (s.0 - local.0).hypot(s.1 - local.1) < 8.0
                    });
                    if near_first && self.polygon.len() >= 3 {
                        self.close_polygon(cx);
                    } else {
                        self.polygon.push(p);
                    }
                }
            }
            Tool::Point => self.add_annotation(Shape::Point { x: p[0], y: p[1] }, cx),
            Tool::Hand => {}
        }
        cx.notify();
    }

    pub(super) fn on_move(&mut self, e: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        let local = self.local(e.position);
        self.mouse = Some(local);
        let p = self.to_image(local);
        if e.pressed_button.is_none() && self.gesture.is_some() {
            // The button went up outside the plane
            self.gesture = None;
        }
        let zoom = self.zoom;
        let mut repaint_live = false;
        match &mut self.gesture {
            Some(Gesture::Pan { mouse, center }) => {
                self.center =
                    (center.0 - (local.0 - mouse.0) as f64 / zoom, center.1 - (local.1 - mouse.1) as f64 / zoom);
                self.camera_changed(cx);
                return;
            }
            Some(Gesture::Drag { b, .. }) => *b = p,
            // Shift: a straight line from where the stroke started
            Some(Gesture::Path { points, tool, .. }) if e.modifiers.shift && *tool != Tool::Lasso => {
                points.truncate(1);
                points.push(p);
                repaint_live = true;
            }
            Some(Gesture::Path { points, radius, tool }) => {
                let last = *points.last().expect("starts with one point");
                // Points every 2 screen px (fine enough on screen, few enough to draw fast)
                let step = if *tool == Tool::Lasso { 2.0 / zoom } else { (2.0 / zoom).max(*radius * 0.1) };
                if (p[0] - last[0]).hypot(p[1] - last[1]) >= step {
                    points.push(p);
                    repaint_live = *tool != Tool::Lasso;
                }
            }
            Some(Gesture::Wand(w)) => {
                let old = w.overlay.as_ref().map(|o| o.1.clone());
                w.stroke_to(p, e.modifiers.alt);
                if let (Some(o), Some(n)) = (old, w.overlay.as_ref())
                    && !Arc::ptr_eq(&o, &n.1)
                {
                    self.drops.push(o);
                }
            }
            Some(Gesture::Move { start, now, moved }) => {
                *now = p;
                if ((now[0] - start[0]) * zoom).hypot((now[1] - start[1]) * zoom) > 3.0 {
                    *moved = true;
                }
            }
            Some(Gesture::Resize { handle, orig, current, .. }) => {
                *current = resized_shape(orig, *handle, p, e.modifiers.shift);
            }
            Some(Gesture::Curtain) => {
                let vw = self.view_size().0.max(1.0);
                self.curtain = Some((local.0 / vw).clamp(0.05, 0.95));
            }
            None => {}
        }
        if repaint_live {
            self.refresh_live(cx);
        }
        cx.notify();
    }

    pub(super) fn on_up(&mut self, e: &MouseUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        let Some(g) = self.gesture.take() else { return };
        // Segment: a click is a point (Alt: not this), a drag a box
        if let Gesture::Drag { tool: Tool::Segment, a, b } = &g {
            let tiny = ((b[0] - a[0]) * self.zoom).abs() < 4.0 && ((b[1] - a[1]) * self.zoom).abs() < 4.0;
            let prompt = if tiny { SamPrompt::Point(*a, !e.modifiers.alt) } else { SamPrompt::Box(*a, *b) };
            self.segment(prompt, cx);
            cx.notify();
            return;
        }
        if let Some(l) = self.live.take() {
            self.drops.push(l.1);
        }
        self.live_stroke = None;
        match g {
            Gesture::Pan { .. } => {}
            Gesture::Drag { tool, a, b } => {
                let (x0, y0, x1, y1) = (a[0].min(b[0]), a[1].min(b[1]), a[0].max(b[0]), a[1].max(b[1]));
                let tiny = (x1 - x0) * self.zoom < 3.0 && (y1 - y0) * self.zoom < 3.0;
                if tool == Tool::Marquee {
                    // A box selects what is inside it; a click (no box) clears the selection
                    let add = e.modifiers.shift;
                    self.store.update(cx, |s, cx| {
                        s.select_in_rect(if tiny { None } else { Some([x0, y0, x1, y1]) }, add, cx)
                    });
                } else if !tiny {
                    let shape = match tool {
                        Tool::Rect => Shape::Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 },
                        Tool::Ellipse => Shape::Ellipse {
                            cx: (x0 + x1) / 2.0,
                            cy: (y0 + y1) / 2.0,
                            rx: (x1 - x0) / 2.0,
                            ry: (y1 - y0) / 2.0,
                        },
                        _ => Shape::Line { x0: a[0], y0: a[1], x1: b[0], y1: b[1] },
                    };
                    self.add_annotation(shape, cx);
                }
            }
            Gesture::Path { tool, points, radius } => match tool {
                Tool::Lasso if points.len() >= 3 => self.add_annotation(Shape::Freehand { points }, cx),
                Tool::Brush | Tool::Eraser => {
                    // A stroke ending near its start also fills what it encloses (when asked)
                    let closed = points.len() >= 8
                        && (points[0][0] - points[points.len() - 1][0])
                            .hypot(points[0][1] - points[points.len() - 1][1])
                            <= radius * 2.0;
                    let filled = (tool == Tool::Brush && closed && self.store.read(cx).tool.brush_fill)
                        .then(|| filled_outline(&points, radius))
                        .flatten();
                    if let Some(outline) = filled {
                        // One region: the stroke and what it encloses
                        self.add_annotation(Shape::Polygon { points: outline }, cx);
                    } else {
                        self.add_annotation(Shape::Stroke { points, radius, erase: tool == Tool::Eraser }, cx);
                    }
                }
                _ => {}
            },
            Gesture::Wand(w) => {
                if let Some(o) = &w.overlay {
                    self.drops.push(o.1.clone());
                }
                let shapes: Vec<Shape> =
                    w.polygons().into_iter().filter(|p| p.len() >= 3).map(|points| Shape::Polygon { points }).collect();
                if let Some(image) = self.viewer.as_ref().map(|v| v.image.clone()) {
                    let class = self.store.read(cx).tool.class.clone();
                    let z = self.plane_of_drawing();
                    let annotations: Vec<Annotation> = shapes
                        .into_iter()
                        .map(|shape| Annotation {
                            id: String::new(),
                            image: image.clone(),
                            shape,
                            class: class.clone(),
                            note: String::new(),
                            z,
                        })
                        .collect();
                    if !annotations.is_empty() {
                        self.store.update(cx, |s, cx| {
                            let _ = s.execute(Command::AddAnnotations { annotations }, cx);
                        });
                    }
                }
            }
            Gesture::Move { start, now, moved } => {
                if moved {
                    let ids: Vec<String> = self.store.read(cx).sel.shapes.iter().cloned().collect();
                    let (dx, dy) = (now[0] - start[0], now[1] - start[1]);
                    self.store.update(cx, |s, cx| {
                        let _ = s.execute(Command::MoveAnnotations { ids, dx, dy }, cx);
                    });
                }
            }
            Gesture::Curtain => {}
            Gesture::Resize { id, orig, current, .. } => {
                if current != orig {
                    self.store.update(cx, |s, cx| {
                        if let Some(mut ann) = s.doc.annotations.iter().find(|a| a.id == id).cloned() {
                            ann.shape = current;
                            let _ = s.execute(Command::SetAnnotation { annotation: ann }, cx);
                        }
                    });
                }
            }
        }
        cx.notify();
    }

    pub(super) fn on_wheel(&mut self, e: &ScrollEvent, _: &mut Window, cx: &mut Context<Self>) {
        let local = self.local(e.position);
        if e.modifiers.alt {
            // Alt + wheel moves through the planes
            let dy = match e.delta {
                ScrollDelta::Lines(d) => d.y as f64,
                ScrollDelta::Pixels(d) => d.y.as_f32() as f64,
            };
            let step = if dy > 0.0 {
                -1
            } else if dy < 0.0 {
                1
            } else {
                0
            };
            self.set_z((self.z as i64 + step).max(0) as usize, cx);
            cx.stop_propagation();
            return;
        }
        match e.delta {
            ScrollDelta::Lines(d) => {
                self.zoom_at(1.25f64.powf(-d.y as f64), Some(local), cx);
            }
            ScrollDelta::Pixels(d) => {
                let (dx, dy) = (d.x.as_f32() as f64, d.y.as_f32() as f64);
                if e.modifiers.control || e.modifiers.platform {
                    // Pinch (and Ctrl + swipe): zoom at the pointer
                    self.zoom_at((-dy * 0.01).exp(), Some(local), cx);
                } else {
                    self.center = (self.center.0 - dx / self.zoom, self.center.1 - dy / self.zoom);
                    self.camera_changed(cx);
                }
            }
        }
        cx.stop_propagation();
    }

    pub(super) fn on_key(&mut self, e: &KeyDownEvent, _: &mut Window, cx: &mut Context<Self>) {
        let k = &e.keystroke;
        let cmd = k.modifiers.control || k.modifiers.platform;
        let key = k.key.as_str();
        match key {
            "space" => self.space = true,
            "escape" => {
                if !self.polygon.is_empty() || self.gesture.is_some() {
                    self.polygon.clear();
                    self.gesture = None;
                } else {
                    self.store.update(cx, |s, cx| s.select([], cx));
                }
            }
            "enter" => self.close_polygon(cx),
            "backspace" if !self.polygon.is_empty() => {
                self.polygon.pop();
            }
            "delete" | "backspace" => self.store.update(cx, |s, cx| {
                if !s.sel.shapes.is_empty() {
                    s.delete_selection(cx);
                } else if !s.sel.objects.is_empty() {
                    s.delete_selected_objects(cx);
                }
            }),
            "pageup" => self.set_z(self.z.saturating_sub(1), cx),
            "pagedown" => self.set_z(self.z + 1, cx),
            // Overlay toggles: A annotations, Shift+F fill, Shift+N names
            "a" if !cmd && !k.modifiers.alt && !k.modifiers.shift => {
                self.toggle_overlay(|o| o.annotations = !o.annotations, cx)
            }
            "f" if !cmd && k.modifiers.shift => self.toggle_overlay(|o| o.fill = !o.fill, cx),
            "n" if !cmd && k.modifiers.shift => self.toggle_overlay(|o| o.names = !o.names, cx),
            "0" if cmd => self.fit(cx),
            "1" if cmd => self.actual_size(cx),
            // Ctrl+= / Ctrl+- resize the active tool (Brush, Eraser, Wand, Threshold smooth);
            // plain =/+/- without Ctrl zoom the canvas.
            "=" | "+" if cmd => {
                self.store.update(cx, |s, cx| {
                    s.update_tool(
                        |t| {
                            if t.tool == Tool::Threshold {
                                t.threshold_sigma = (t.threshold_sigma * 1.5).clamp(0.5, 200.0);
                            } else {
                                t.resize_brush(1.0);
                            }
                        },
                        cx,
                    )
                });
            }
            "-" if cmd => {
                self.store.update(cx, |s, cx| {
                    s.update_tool(
                        |t| {
                            if t.tool == Tool::Threshold {
                                t.threshold_sigma = (t.threshold_sigma / 1.5).clamp(0.0, 200.0);
                            } else {
                                t.resize_brush(-1.0);
                            }
                        },
                        cx,
                    )
                });
            }
            "=" | "+" => self.zoom_at(1.5, None, cx),
            "-" => self.zoom_at(1.0 / 1.5, None, cx),
            "f" if !cmd => self.fit(cx),
            "\\" if !cmd => self.toggle_overlay(|o| o.results = !o.results, cx),
            "[" | "]" => {
                let dir = if key == "]" { 1.0 } else { -1.0 };
                self.store.update(cx, |s, cx| {
                    s.update_tool(
                        |t| {
                            if t.tool == Tool::Threshold {
                                t.threshold_sigma = (t.threshold_sigma * if dir > 0.0 { 1.5 } else { 1.0 / 1.5 })
                                    .clamp(0.0, 200.0)
                                    .max(if dir > 0.0 { 0.5 } else { 0.0 });
                            } else {
                                t.resize_brush(dir);
                            }
                        },
                        cx,
                    )
                });
            }
            _ if !cmd && !k.modifiers.alt => match Tool::from_key(key) {
                Some(t) => {
                    self.polygon.clear();
                    self.store.update(cx, |s, cx| s.set_tool(t, cx));
                }
                None => return,
            },
            _ => return,
        }
        cx.stop_propagation();
        cx.notify();
    }

    pub(super) fn on_key_up(&mut self, e: &KeyUpEvent, _: &mut Window, cx: &mut Context<Self>) {
        if e.keystroke.key == "space" {
            self.space = false;
            cx.notify();
        }
    }
}
