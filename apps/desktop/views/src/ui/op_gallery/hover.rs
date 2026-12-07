//! The preview shown while an operation is hovered: the op run on the view's centre.

#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// Floating Before <-> After Hover Preview Card (for any hovered op anywhere)
// ----------------------------------------------------------------------------

/// Floating animated Before ↔ After preview card driven by `Store::hovered_op`.
/// Appears whenever the user hovers an operation chip or quick-pick op, showing a looping
/// pre ↔ post wipe on the active image (or a crisp synthetic microscopy patch if none is open).
pub struct OpHoverPreview {
    pub(super) store: Entity<Store>,
    pub(super) cached_key: Option<(Option<String>, usize, usize)>,
    pub(super) cached_patch: Option<(Vec<f32>, [f32; 3], Arc<RenderImage>)>,
    pub(super) last_op: Option<Op>,
    pub(super) after_img: Option<Arc<RenderImage>>,
    pub(super) wipe: f32,
    pub(super) tick: f32,
    pub(super) _anim: Option<Task<()>>,
    pub(super) _sub: Subscription,
}

impl OpHoverPreview {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let sub = cx.observe(&store, |this, _, cx| {
            this.sync_hover(cx);
        });
        Self {
            store,
            cached_key: None,
            cached_patch: None,
            last_op: None,
            after_img: None,
            wipe: 0.5,
            tick: 0.0,
            _anim: None,
            _sub: sub,
        }
    }

    pub(super) fn sync_hover(&mut self, cx: &mut Context<Self>) {
        let op = self.store.read(cx).hovered_op.clone();
        if op == self.last_op {
            return;
        }
        self.last_op = op.clone();
        if let Some(op) = op {
            // Ensure we have a 128x128 base patch (from active image or synthetic fallback)
            let s = self.store.read(cx);
            let (key, needs_read) = match (s.doc.active(), s.active_pyramid()) {
                (Some(img), Some(py)) => {
                    let c = img.channels.iter().position(|ch| ch.visible).unwrap_or(0);
                    let z = s.cursor_of(&img.id).map(|cur| cur[0]).unwrap_or(0).min(py.depth().saturating_sub(1));
                    let k = (Some(img.id.clone()), c, z);
                    let miss = self.cached_key.as_ref() != Some(&k);
                    (k, miss)
                }
                _ => {
                    let k = (None, 0, 0);
                    let miss = self.cached_key.as_ref() != Some(&k);
                    (k, miss)
                }
            };
            if needs_read {
                let (patch, rgb) = match (s.doc.active(), s.active_pyramid()) {
                    (Some(img), Some(py)) => {
                        let c = key.1;
                        let ch = img.channels.get(c);
                        let win = ch.map(|ch| (ch.min, ch.max)).unwrap_or((0.0, 1.0));
                        let rgb = ch
                            .map(|ch| {
                                [ch.color[0] as f32 / 255.0, ch.color[1] as f32 / 255.0, ch.color[2] as f32 / 255.0]
                            })
                            .unwrap_or([1.0, 1.0, 1.0]);
                        let gamma = ch.map(|ch| ch.gamma).unwrap_or(1.0);
                        match read_center_patch(py, c, key.2, win, gamma) {
                            Ok(p) => (p, rgb),
                            Err(_) => (synthetic_cells_patch(THUMB, THUMB), [0.35, 0.85, 0.95]),
                        }
                    }
                    _ => (synthetic_cells_patch(THUMB, THUMB), [0.35, 0.85, 0.95]),
                };
                let before = bgra_image(THUMB, THUMB, render_mono_bgra(&patch, rgb));
                self.cached_key = Some(key);
                self.cached_patch = Some((patch, rgb, before));
            }
            if let Some((patch, rgb, _)) = self.cached_patch.as_ref() {
                let after_bgra = render_op_preview_bgra(patch, THUMB, THUMB, &op, *rgb);
                self.after_img = Some(bgra_image(THUMB, THUMB, after_bgra));
            }
            self.tick = 0.0;
            self.wipe = 0.5;
            self._anim = Some(cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(Duration::from_millis(40)).await;
                    let keep = this
                        .update(cx, |p, cx| {
                            if p.last_op.is_none() {
                                return false;
                            }
                            p.tick += 0.04;
                            let phase = (p.tick * std::f32::consts::TAU / 2.2).cos();
                            p.wipe = 0.5 + 0.46 * phase;
                            cx.notify();
                            true
                        })
                        .unwrap_or(false);
                    if !keep {
                        break;
                    }
                }
            }));
        } else {
            self._anim = None;
            self.after_img = None;
        }
        cx.notify();
    }
}

impl Render for OpHoverPreview {
    fn render(&mut self, _: &mut Window, _: &mut Context<Self>) -> impl IntoElement {
        let Some(op) = self.last_op.as_ref() else {
            return div().into_any_element();
        };
        let Some((_, _, before)) = self.cached_patch.as_ref() else {
            return div().into_any_element();
        };
        let Some(after) = self.after_img.as_ref() else {
            return div().into_any_element();
        };
        let box_px = 156.0f32;
        let split_px = (box_px * self.wipe).clamp(4.0, box_px - 4.0);
        v_flex()
            .id("op-hover-preview-card")
            .absolute()
            .bottom(px(44.))
            .right(px(340.))
            .w(px(184.))
            .p(px(theme::SM))
            .gap(px(theme::XS))
            .rounded(px(16.))
            .border_1()
            .border_color(color::border())
            .bg(color::raised())
            .child(
                div()
                    .relative()
                    .size(px(box_px))
                    .mx_auto()
                    .rounded(px(10.))
                    .overflow_hidden()
                    .bg(gpui_kit::hsla(0., 0., 0., 1.0))
                    .child(img(before.clone()).size(px(box_px)))
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left_0()
                            .h(px(box_px))
                            .w(px(split_px))
                            .overflow_hidden()
                            .child(img(after.clone()).size(px(box_px))),
                    )
                    .child(
                        div()
                            .absolute()
                            .top_0()
                            .left(px(split_px))
                            .w(px(1.5))
                            .h(px(box_px))
                            .bg(gpui_kit::hsla(0., 0., 1., 0.92)),
                    )
                    .child(
                        div()
                            .absolute()
                            .top(px(4.))
                            .left(px(4.))
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(999.))
                            .bg(gpui_kit::hsla(0., 0., 0., 0.68))
                            .text_size(px(9.))
                            .text_color(gpui_kit::hsla(0., 0., 1., 0.95))
                            .child("After"),
                    )
                    .child(
                        div()
                            .absolute()
                            .top(px(4.))
                            .right(px(4.))
                            .px(px(5.))
                            .py(px(1.))
                            .rounded(px(999.))
                            .bg(gpui_kit::hsla(0., 0., 0., 0.68))
                            .text_size(px(9.))
                            .text_color(gpui_kit::hsla(0., 0., 1., 0.85))
                            .child("Before"),
                    ),
            )
            .child(
                div()
                    .text_xs()
                    .font_weight(FontWeight::SEMIBOLD)
                    .text_color(color::text())
                    .truncate()
                    .child(op.title()),
            )
            .child(div().text_size(px(10.)).text_color(color::text_muted()).child(op.description()))
            .into_any_element()
    }
}
