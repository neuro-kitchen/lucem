//! The orthogonal view: three planes through a volume, with their crosshair.

#[allow(unused_imports)]
use super::*;

/// The colour of axis `a` of `[z, y, x]`.
pub(super) fn axis_color(a: usize) -> Hsla {
    theme::rgb8([AXIS_Z, AXIS_Y, AXIS_X][a])
}

pub(super) fn displays_of(store: &Store) -> Vec<ChannelDisplay> {
    store
        .doc
        .active()
        .map(|i| {
            i.channels
                .iter()
                .map(|c| ChannelDisplay {
                    visible: c.visible,
                    color: [c.color[0] as f32 / 255.0, c.color[1] as f32 / 255.0, c.color[2] as f32 / 255.0],
                    min: c.min,
                    max: c.max,
                    gamma: c.gamma,
                })
                .collect()
        })
        .unwrap_or_default()
}

/// The annotations of the shown image whose class is visible, and those classes.
pub(super) fn annotations_of(store: &Store) -> (Vec<Annotation>, Vec<ClassColor>) {
    let Some(id) = store.doc.active_image.as_deref() else { return (Vec::new(), Vec::new()) };
    let classes: Vec<ClassColor> =
        store.doc.classes.iter().filter(|c| c.visible).map(|c| (c.name.clone(), c.color)).collect();
    let anns = store.doc.annotations_of(id).filter(|a| classes.iter().any(|(n, _)| *n == a.class)).cloned().collect();
    (anns, classes)
}

/// The finest level whose longest side fits `side` (else the coarsest).
pub(super) fn level_under(py: &Pyramid, side: usize) -> usize {
    (0..py.levels.len())
        .find(|&l| py.levels[l].width.max(py.levels[l].height).max(py.levels[l].depth) <= side)
        .unwrap_or(py.coarsest())
}

/// Paints a line with a dark halo.
pub(super) fn paint_line(
    window: &mut Window,
    a: gpui_kit::Point<Pixels>,
    b: gpui_kit::Point<Pixels>,
    width: f32,
    c: Hsla,
) {
    for (w, col) in [(width + 2.0, gpui_kit::black().opacity(0.5)), (width, c)] {
        let mut path = PathBuilder::stroke(px(w));
        path.add_polygon(&[a, b], false);
        if let Ok(p) = path.build() {
            window.paint_path(p, col);
        }
    }
}

// ----------------------------------------------------------------------------
// 2D: three planes
// ----------------------------------------------------------------------------

/// The three planes of the view, in order: XY, XZ, YZ, each with the axis it is across (index into
/// `[z, y, x]`) and its two in-plane axes (horizontal, vertical).
pub(super) const AXES: [(PlaneAxis, usize, &str, usize, usize); 3] =
    [(PlaneAxis::Z, 0, "XY", 2, 1), (PlaneAxis::Y, 1, "XZ", 2, 0), (PlaneAxis::X, 2, "YZ", 1, 0)];

#[derive(Default)]
pub(super) struct PlaneState {
    pub(super) image: Option<Arc<RenderImage>>,
    pub(super) key: String,
    pub(super) task: Option<Task<()>>,
    /// The annotations on this plane.
    pub(super) overlay: Option<Arc<RenderImage>>,
    pub(super) overlay_key: String,
    pub(super) overlay_task: Option<Task<()>>,
}

/// XY, XZ and YZ planes crossing at the 3D cursor.
pub struct OrthoView {
    pub(super) store: Entity<Store>,
    pub(super) planes: [PlaneState; 3],
    /// Where each plane's image was drawn (window pixels).
    pub(super) drawn: [Rc<Cell<Bounds<Pixels>>>; 3],
    /// Wheel pixels not yet turned into a plane step.
    pub(super) wheel: f32,
    pub(super) drops: Vec<Arc<RenderImage>>,
    pub(super) _subs: Vec<Subscription>,
}

impl OrthoView {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&store, |_, _, _: &AppEvent, cx| cx.notify())];
        Self {
            store,
            planes: Default::default(),
            drawn: std::array::from_fn(|_| Rc::new(Cell::new(Bounds::default()))),
            wheel: 0.0,
            drops: Vec::new(),
            _subs: subs,
        }
    }

    /// Starts each plane (and its annotations) whose position, level, display or annotations
    /// changed.
    pub(super) fn sync(&mut self, cx: &mut Context<Self>) {
        let s = self.store.read(cx);
        let Some(py) = s.active_pyramid().cloned() else { return };
        let Some(cursor) = s.cursor() else { return };
        if !py.is_volume() {
            return;
        }
        let image = s.doc.active_image.clone();
        let displays = displays_of(s);
        let (anns, classes) = annotations_of(s);
        let rev = s.annotations_rev;
        let level = level_under(&py, PLANE_SIDE);
        let l = py.levels[level].clone();
        let at = [
            ((cursor[0] as f64 / l.z_downsample) as usize).min(l.depth - 1),
            ((cursor[1] as f64 / l.downsample) as usize).min(l.height - 1),
            ((cursor[2] as f64 / l.downsample) as usize).min(l.width - 1),
        ];
        for (i, (axis, a, _, _, _)) in AXES.into_iter().enumerate() {
            let key = format!("{image:?}/{level}/{}/{displays:?}", at[a]);
            if self.planes[i].key != key {
                self.planes[i].key = key;
                let (py, displays, index) = (py.clone(), displays.clone(), at[a]);
                let work = cx.background_spawn(async move {
                    let mut planes = Vec::new();
                    let (mut w, mut h) = (0, 0);
                    for (c, d) in displays.iter().enumerate().filter(|(_, d)| d.visible) {
                        let p = py.read_plane(level, c, axis, index).ok()?;
                        (w, h) = (p.width, p.height);
                        planes.push((p.data, *d));
                    }
                    if planes.is_empty() {
                        return None;
                    }
                    let refs: Vec<(&[f32], ChannelDisplay)> = planes.iter().map(|(v, d)| (v.as_slice(), *d)).collect();
                    Some(bgra_image(w, h, composite_bgra(&refs, w * h)))
                });
                self.planes[i].task = Some(cx.spawn(async move |this, cx| {
                    let done = work.await;
                    let _ = this.update(cx, |v, cx| {
                        if let Some(old) = std::mem::replace(&mut v.planes[i].image, done) {
                            v.drops.push(old);
                        }
                        cx.notify();
                    });
                }));
            }
            let overlay_key = format!("{image:?}/{level}/{}/{rev}", at[a]);
            if self.planes[i].overlay_key != overlay_key {
                self.planes[i].overlay_key = overlay_key;
                let (anns, classes, l, index) = (anns.clone(), classes.clone(), l.clone(), at[a]);
                let work = cx.background_spawn(async move {
                    plane_overlay(&anns, &classes, &l, axis, index, OVERLAY_ALPHA)
                        .map(|(bgra, w, h)| bgra_image(w, h, bgra))
                });
                self.planes[i].overlay_task = Some(cx.spawn(async move |this, cx| {
                    let done = work.await;
                    let _ = this.update(cx, |v, cx| {
                        if let Some(old) = std::mem::replace(&mut v.planes[i].overlay, done) {
                            v.drops.push(old);
                        }
                        cx.notify();
                    });
                }));
            }
        }
    }

    /// Moves the cursor to a point of plane `i`, given as fractions of its image.
    pub(super) fn point_at(&mut self, i: usize, fx: f64, fy: f64, cx: &mut Context<Self>) {
        let s = self.store.read(cx);
        let (Some(py), Some(mut at)) = (s.active_pyramid().cloned(), s.cursor()) else { return };
        let dims = [py.depth(), py.height(), py.width()];
        let (_, _, _, ha, va) = AXES[i];
        let clip = |f: f64, n: usize| ((f.clamp(0.0, 1.0) * n as f64) as usize).min(n.saturating_sub(1));
        at[ha] = clip(fx, dims[ha]);
        at[va] = clip(fy, dims[va]);
        self.store.update(cx, |s, cx| s.set_cursor(at, cx));
    }

    /// The wheel over plane `i`: through the planes along its axis.
    pub(super) fn on_wheel(&mut self, i: usize, e: &ScrollEvent, cx: &mut Context<Self>) {
        let dy = match e.delta {
            ScrollDelta::Lines(d) => d.y * WHEEL_STEP,
            ScrollDelta::Pixels(d) => d.y.as_f32(),
        };
        self.wheel += dy;
        let steps = (self.wheel / WHEEL_STEP).trunc();
        if steps != 0.0 {
            self.wheel -= steps * WHEEL_STEP;
            let axis = AXES[i].1;
            self.store.update(cx, |s, cx| s.nudge_cursor(axis, -steps as i64, cx));
        }
        cx.stop_propagation();
    }

    pub(super) fn pane(
        &self,
        i: usize,
        py: &Arc<Pyramid>,
        cursor: [usize; 3],
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let (_, axis, title, ha, va) = AXES[i];
        let dims = [py.depth(), py.height(), py.width()];
        let (px_um, dz_um) = (py.pixel_size_um.unwrap_or(1.0), py.z_spacing_um.or(py.pixel_size_um).unwrap_or(1.0));
        let unit = [dz_um, px_um, px_um];
        // Physical size of what is drawn, so voxels deeper than wide are not squashed
        let (phys_w, phys_h) = (dims[ha] as f64 * unit[ha], dims[va] as f64 * unit[va]);
        let (u, v) = ((cursor[ha] as f64 + 0.5) / dims[ha] as f64, (cursor[va] as f64 + 0.5) / dims[va] as f64);
        let (h_color, v_color) = (axis_color(ha), axis_color(va));
        let image = self.planes[i].image.clone();
        let overlay = self.planes[i].overlay.clone();
        let drawn = self.drawn[i].clone();
        let drawn_paint = drawn.clone();
        let plane = canvas(
            |_, _, _| {},
            move |bounds, _, window, _| {
                window.paint_quad(fill(bounds, color::canvas()));
                let scale =
                    (bounds.size.width.as_f32() as f64 / phys_w).min(bounds.size.height.as_f32() as f64 / phys_h);
                let (sw, sh) = ((phys_w * scale) as f32, (phys_h * scale) as f32);
                let at = point(
                    bounds.origin.x + px((bounds.size.width.as_f32() - sw) / 2.0),
                    bounds.origin.y + px((bounds.size.height.as_f32() - sh) / 2.0),
                );
                let b = Bounds { origin: at, size: size(px(sw), px(sh)) };
                drawn_paint.set(b);
                if let Some(img) = image {
                    let _ = window.paint_image(bounds, b, Corners::default(), img, 0, false);
                }
                if let Some(img) = overlay {
                    let _ = window.paint_image(bounds, b, Corners::default(), img, 0, false);
                }
                // The cursor: the line across the horizontal axis has that axis' colour
                let (cx_, cy_) = (b.origin.x + px(sw * u as f32), b.origin.y + px(sh * v as f32));
                window.paint_quad(fill(Bounds { origin: point(cx_, b.origin.y), size: size(px(1.), px(sh)) }, h_color));
                window.paint_quad(fill(Bounds { origin: point(b.origin.x, cy_), size: size(px(sw), px(1.)) }, v_color));
            },
        )
        .size_full();
        let hit = |e: gpui_kit::Point<Pixels>, b: Bounds<Pixels>| {
            (
                ((e.x - b.origin.x).as_f32() / b.size.width.as_f32().max(1.0)) as f64,
                ((e.y - b.origin.y).as_f32() / b.size.height.as_f32().max(1.0)) as f64,
            )
        };
        let (down, moved) = (drawn.clone(), drawn);
        let names = ["z", "y", "x"];
        v_flex()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .border_1()
            .border_color(color::border())
            .child(
                h_flex()
                    .flex_none()
                    .h(px(26.))
                    .px(px(theme::SM))
                    .gap(px(theme::SM))
                    .bg(color::chrome())
                    .child(
                        div()
                            .flex_none()
                            .text_xs()
                            .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                            .text_color(axis_color(axis))
                            .child(title),
                    )
                    .child(div().flex_1())
                    .child(
                        div()
                            .flex_none()
                            .text_xs()
                            .font_family("monospace")
                            .text_color(color::text_muted())
                            .child(format!("{} {} / {}", names[axis], cursor[axis], dims[axis] - 1)),
                    ),
            )
            .child(
                div()
                    .id(("ortho-plane", i))
                    .flex_1()
                    .min_h_0()
                    .relative()
                    .cursor(gpui_kit::CursorStyle::Crosshair)
                    .on_mouse_down(
                        MouseButton::Left,
                        cx.listener(move |v, e: &MouseDownEvent, _, cx| {
                            let (fx, fy) = hit(e.position, down.get());
                            v.point_at(i, fx, fy, cx);
                        }),
                    )
                    .on_mouse_move(cx.listener(move |v, e: &MouseMoveEvent, _, cx| {
                        if e.pressed_button == Some(MouseButton::Left) {
                            let (fx, fy) = hit(e.position, moved.get());
                            v.point_at(i, fx, fy, cx);
                        }
                    }))
                    .on_scroll(cx.listener(move |v, e: &ScrollEvent, _, cx| v.on_wheel(i, e, cx)))
                    .child(plane),
            )
    }

    /// The fourth cell: the cursor, one stepper per axis.
    pub(super) fn readout(
        &self,
        py: &Arc<Pyramid>,
        cursor: [usize; 3],
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let um = [py.z_spacing_um.or(py.pixel_size_um), py.pixel_size_um, py.pixel_size_um];
        let row = |a: usize, name: &'static str| {
            let store = self.store.clone();
            let position = match um[a] {
                Some(u) => format!("{:.1} µm", cursor[a] as f64 * u),
                None => String::new(),
            };
            h_flex()
                .gap(px(theme::SM))
                .child(
                    div()
                        .w(px(14.))
                        .text_sm()
                        .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                        .text_color(axis_color(a))
                        .child(name),
                )
                .child(stepper(&format!("cursor-{name}"), cursor[a].to_string(), move |d, _, cx| {
                    store.update(cx, |s, cx| s.nudge_cursor(a, d as i64, cx))
                }))
                .child(
                    div().w(px(72.)).text_xs().font_family("monospace").text_color(color::text_muted()).child(position),
                )
        };
        let _ = cx;
        v_flex()
            .flex_1()
            .min_w_0()
            .min_h_0()
            .items_center()
            .justify_center()
            .gap(px(theme::SM))
            .border_1()
            .border_color(color::border())
            .child(
                div()
                    .text_xs()
                    .font_weight(gpui_kit::FontWeight::SEMIBOLD)
                    .text_color(color::text_muted())
                    .child("CURSOR"),
            )
            .child(row(2, "x"))
            .child(row(1, "y"))
            .child(row(0, "z"))
            .child(
                div()
                    .max_w(px(240.))
                    .text_xs()
                    .text_center()
                    .text_color(color::text_muted())
                    .child("Drag in a plane to move the cursor; the wheel moves through the plane under the pointer."),
            )
    }
}

impl Render for OrthoView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        for img in std::mem::take(&mut self.drops) {
            let _ = window.drop_image(img);
        }
        self.sync(cx);
        let s = self.store.read(cx);
        let (Some(py), Some(cursor)) = (s.active_pyramid().cloned(), s.cursor()) else {
            return v_flex().size_full().into_any_element();
        };
        if !py.is_volume() {
            return v_flex()
                .size_full()
                .items_center()
                .justify_center()
                .text_sm()
                .text_color(color::text_muted())
                .child("This image has no depth: the three-plane view needs a z axis")
                .into_any_element();
        }
        // Rows are plain flex rows: `h_flex` centres its children on the cross axis, which leaves
        // the planes 0 px tall; a plain row stretches them
        v_flex()
            .size_full()
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_1()
                    .min_h_0()
                    .child(self.pane(0, &py, cursor, cx))
                    .child(self.pane(2, &py, cursor, cx)),
            )
            .child(
                div()
                    .flex()
                    .flex_row()
                    .flex_1()
                    .min_h_0()
                    .child(self.pane(1, &py, cursor, cx))
                    .child(self.readout(&py, cursor, cx)),
            )
            .into_any_element()
    }
}
