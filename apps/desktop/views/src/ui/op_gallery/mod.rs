//! Instagram Edits-style non-blocking bottom Visual Effect Strip (`OpGallery`) and floating
//! animated Before ↔ After hover preview card (`OpHoverPreview`).
//!
//! Both reuse fast sub-millisecond pure-Rust 128 × 128 CPU preview filters so previews work
//! identically on desktop and in the browser (WASM) with zero GPU round-trip latency.

use std::sync::Arc;
use std::time::Duration;

use crate::view::bgra_image;
use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::{Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AppContext as _, Context, Entity, FontWeight, InteractiveElement as _, IntoElement, ParentElement as _, Render,
    RenderImage, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription, Task, Window, div, img, px,
};
use lucem_operations::Op;

use crate::data::store::{AppEvent, Store};
use crate::domain::command::Command;
use crate::ui::theme::{self, color};
use crate::ui::widgets::stepper;

const THUMB: usize = 128;

#[derive(Clone, Copy, PartialEq, Eq)]
enum GalleryCat {
    All,
    Filter,
    Restore,
    Threshold,
}

impl GalleryCat {
    const ALL: [Self; 4] = [Self::All, Self::Filter, Self::Restore, Self::Threshold];

    fn title(self) -> &'static str {
        match self {
            Self::All => "All",
            Self::Filter => "Filter",
            Self::Restore => "Restore",
            Self::Threshold => "Threshold",
        }
    }
}

struct StripEntry {
    title: &'static str,
    blurb: &'static str,
    cat: GalleryCat,
    op: Op,
    after: Arc<RenderImage>,
}

/// Non-blocking bottom Visual Effect Strip (Instagram Edits style) floated over the Explore
/// canvas so the full microscopy image remains visible above while browsing & tuning ops.
pub struct OpGallery {
    store: Entity<Store>,
    image_key: Option<(String, usize, usize)>,
    image_id: Option<String>,
    channel: usize,
    channel_name: String,
    ch_color: [f32; 3],
    cat: GalleryCat,
    patch: Option<Arc<Vec<f32>>>,
    before: Option<Arc<RenderImage>>,
    entries: Vec<StripEntry>,
    selected: Option<usize>,
    selected_op: Option<Op>,
    selected_preview: Option<Arc<RenderImage>>,
    hovered: Option<usize>,
    wipe: f32,
    tick: f32,
    loading: bool,
    error: Option<String>,
    _anim: Option<Task<()>>,
    _subs: Vec<Subscription>,
}

impl OpGallery {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| {
            if matches!(e, AppEvent::Document(_) | AppEvent::ImageReady(_) | AppEvent::Cursor) {
                this.refresh_if_needed(cx);
            }
        })];
        let mut this = Self {
            store,
            image_key: None,
            image_id: None,
            channel: 0,
            channel_name: String::new(),
            ch_color: [1.0, 1.0, 1.0],
            cat: GalleryCat::All,
            patch: None,
            before: None,
            entries: Vec::new(),
            selected: None,
            selected_op: None,
            selected_preview: None,
            hovered: None,
            wipe: 1.0,
            tick: 0.0,
            loading: false,
            error: None,
            _anim: None,
            _subs: subs,
        };
        this.refresh_if_needed(cx);
        this
    }

    pub fn refresh_if_needed(&mut self, cx: &mut Context<Self>) {
        let s = self.store.read(cx);
        if !s.visual_strip_open {
            return;
        }
        let (Some(img), Some(py)) = (s.doc.active().cloned(), s.active_pyramid().cloned()) else {
            self.error = Some("Open an image first to preview operations.".into());
            self.loading = false;
            return;
        };
        let c = img.channels.iter().position(|ch| ch.visible).unwrap_or(0);
        let z = s.cursor_of(&img.id).map(|cur| cur[0]).unwrap_or(0).min(py.depth().saturating_sub(1));
        let key = (img.id.clone(), c, z);
        if self.image_key.as_ref() == Some(&key) && !self.entries.is_empty() {
            return;
        }
        let ch = img.channels.get(c);
        let name = ch.map(|ch| ch.label.clone()).unwrap_or_else(|| format!("Channel {}", c + 1));
        let win = ch.map(|ch| (ch.min, ch.max)).unwrap_or((0.0, 1.0));
        let rgb = ch
            .map(|ch| [ch.color[0] as f32 / 255.0, ch.color[1] as f32 / 255.0, ch.color[2] as f32 / 255.0])
            .unwrap_or([1.0, 1.0, 1.0]);
        let gamma = ch.map(|ch| ch.gamma).unwrap_or(1.0);

        self.image_key = Some(key);
        self.image_id = Some(img.id.clone());
        self.channel = c;
        self.channel_name = name;
        self.ch_color = rgb;
        self.loading = true;
        self.error = None;

        let work = cx.background_spawn(async move {
            let patch = read_center_patch(&py, c, z, win, gamma)?;
            let before_bgra = render_mono_bgra(&patch, rgb);
            let specs = strip_specs();
            let mut results = Vec::with_capacity(specs.len());
            for (title, blurb, cat, op) in specs {
                let bgra = render_op_preview_bgra(&patch, THUMB, THUMB, &op, rgb);
                results.push((title, blurb, cat, op, bgra));
            }
            Ok::<_, String>((patch, before_bgra, results))
        });
        cx.spawn(async move |this, cx| {
            let done = work.await;
            let _ = this.update(cx, |g, cx| {
                g.loading = false;
                match done {
                    Ok((patch, before_bgra, results)) => {
                        g.patch = Some(Arc::new(patch));
                        g.before = Some(bgra_image(THUMB, THUMB, before_bgra));
                        g.entries = results
                            .into_iter()
                            .map(|(title, blurb, cat, op, bgra)| StripEntry {
                                title,
                                blurb,
                                cat,
                                op,
                                after: bgra_image(THUMB, THUMB, bgra),
                            })
                            .collect();
                        g.selected = None;
                        g.selected_op = None;
                        g.selected_preview = None;
                    }
                    Err(e) => g.error = Some(e),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn set_hovered(&mut self, idx: Option<usize>, cx: &mut Context<Self>) {
        if self.hovered == idx {
            return;
        }
        self.hovered = idx;
        if idx.is_some() {
            self.tick = 0.0;
            self.wipe = 0.5;
            self._anim = Some(cx.spawn(async move |this, cx| {
                loop {
                    cx.background_executor().timer(Duration::from_millis(40)).await;
                    let keep = this
                        .update(cx, |g, cx| {
                            if g.hovered.is_none() {
                                return false;
                            }
                            g.tick += 0.04;
                            let phase = (g.tick * std::f32::consts::TAU / 2.2).cos();
                            g.wipe = 0.5 + 0.46 * phase;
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
            self.wipe = 1.0;
        }
        cx.notify();
    }

    fn select(&mut self, idx: usize, cx: &mut Context<Self>) {
        if self.selected == Some(idx) {
            if let Some(op) = self.selected_op.clone() {
                self.apply(op, cx);
            }
            return;
        }
        if let Some(entry) = self.entries.get(idx) {
            self.selected = Some(idx);
            self.selected_op = Some(entry.op.clone());
            self.selected_preview = Some(entry.after.clone());
            cx.notify();
        }
    }

    fn nudge_selected_param(&mut self, delta: i32, cx: &mut Context<Self>) {
        let Some(op) = self.selected_op.as_mut() else { return };
        if !step_primary_param(op, delta) {
            return;
        }
        if let Some(patch) = self.patch.as_ref() {
            let bgra = render_op_preview_bgra(patch, THUMB, THUMB, op, self.ch_color);
            let img = bgra_image(THUMB, THUMB, bgra);
            self.selected_preview = Some(img.clone());
            if let Some(idx) = self.selected
                && let Some(e) = self.entries.get_mut(idx)
            {
                e.after = img;
                e.op = op.clone();
            }
        }
        cx.notify();
    }

    fn apply(&mut self, op: Op, cx: &mut Context<Self>) {
        let Some(image) = self.image_id.clone() else { return };
        let channel = self.channel;
        let title = op.title();
        self.store.update(cx, |s, cx| {
            let view =
                s.doc.graph.views().find(|v| s.doc.graph.images_of(&v.id).contains(&image)).map(|v| v.id.clone());
            if s.execute(Command::ApplyOp { op, view, image, channel }, cx).is_ok() {
                s.set_status(format!("{title} added to the pipeline"), cx);
            }
            s.set_visual_strip(false, cx);
        });
    }
}

impl Render for OpGallery {
    fn render(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        self.refresh_if_needed(cx);
        let cat = self.cat;
        let before = self.before.clone();
        let hovered = self.hovered;
        let selected = self.selected;
        let wipe = self.wipe;
        let me = cx.entity().downgrade();
        let st_close = self.store.clone();

        let visible_indices: Vec<usize> = self
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| cat == GalleryCat::All || e.cat == cat)
            .map(|(i, _)| i)
            .collect();

        // Inline primary parameter bar when an op is selected (Instagram Edits style)
        let tune_bar = self.selected_op.clone().map(|op| {
            let me_step = me.clone();
            let me_apply = me.clone();
            let param_label = primary_param_label(&op);
            let title = op.title();
            let op_apply = op.clone();
            h_flex()
                .px(px(theme::MD))
                .py(px(theme::XS))
                .gap(px(theme::SM))
                .items_center()
                .rounded(px(999.))
                .border_1()
                .border_color(color::border())
                .bg(color::raised())
                .child(div().text_xs().font_weight(FontWeight::SEMIBOLD).text_color(color::text()).child(title))
                .children(param_label.map(|(name, val)| {
                    h_flex()
                        .gap(px(theme::XS))
                        .items_center()
                        .child(div().text_xs().text_color(color::text_muted()).child(name))
                        .child(stepper("strip-param", val, move |d, _, cx| {
                            let step = if d >= 0.0 { 1 } else { -1 };
                            let _ = me_step.update(cx, |g, cx| g.nudge_selected_param(step, cx));
                        }))
                }))
                .child(Button::new("strip-apply").primary().xsmall().label("Apply").on_click(move |_, _, cx| {
                    let op = op_apply.clone();
                    let _ = me_apply.update(cx, |g, cx| g.apply(op, cx));
                }))
        });

        v_flex()
            .id("visual-effect-strip")
            .occlude()
            .absolute()
            .bottom(px(14.))
            .left(px(56.))
            .right(px(16.))
            .gap(px(theme::SM))
            .items_center()
            // Floating inline parameter scrubber pill above the filmstrip when an op is selected
            .children(tune_bar)
            // Main M3 Expressive floating pill tray
            .child(
                v_flex()
                    .w_full()
                    .p(px(theme::MD))
                    .gap(px(theme::SM))
                    .rounded(px(18.))
                    .border_1()
                    .border_color(color::border())
                    .bg(color::raised())
                    .child(
                        h_flex()
                            .gap(px(theme::SM))
                            .items_center()
                            .child(Icon::new(IconName::Sparkles).small().text_color(color::accent_mark()))
                            .child(
                                div()
                                    .text_xs()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .text_color(color::text())
                                    .child("Visual effects"),
                            )
                            .child(div().text_xs().text_color(color::text_muted()).truncate().child(format!(
                                "· {} · Hover for Before ↔ After · Click to tune, click again to apply",
                                if self.channel_name.is_empty() { "Active channel" } else { &self.channel_name }
                            )))
                            .child(div().flex_1())
                            .children(GalleryCat::ALL.into_iter().map(|c| {
                                let me = me.clone();
                                Button::new(SharedString::from(format!("strip-cat-{}", c.title())))
                                    .ghost()
                                    .xsmall()
                                    .selected(cat == c)
                                    .label(c.title())
                                    .on_click(move |_, _, cx| {
                                        let _ = me.update(cx, |g, cx| {
                                            g.cat = c;
                                            g.set_hovered(None, cx);
                                        });
                                    })
                            }))
                            .child(
                                Button::new("strip-close")
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(IconName::Close))
                                    .tooltip("Close visual strip")
                                    .on_click(move |_, _, cx| {
                                        st_close.update(cx, |s, cx| s.set_visual_strip(false, cx))
                                    }),
                            ),
                    )
                    .when(self.loading, |d| {
                        d.child(
                            div()
                                .py(px(theme::MD))
                                .text_xs()
                                .text_color(color::text_muted())
                                .child("Computing live previews…"),
                        )
                    })
                    .children(
                        self.error
                            .clone()
                            .map(|e| div().py(px(theme::SM)).text_xs().text_color(color::danger()).child(e)),
                    )
                    .when(!self.loading && self.error.is_none(), |d| {
                        d.child(
                            h_flex()
                                .id("visual-strip-scroll")
                                .w_full()
                                .overflow_x_scroll()
                                .gap(px(theme::SM))
                                .pb(px(2.))
                                .children(visible_indices.into_iter().map(|idx| {
                                    let entry = &self.entries[idx];
                                    let is_hov = hovered == Some(idx);
                                    let is_sel = selected == Some(idx);
                                    let thumb_px = 92.0f32;
                                    let split_px =
                                        if is_hov { (thumb_px * wipe).clamp(4.0, thumb_px - 4.0) } else { thumb_px };
                                    let before_img = before.clone();
                                    let after_img = entry.after.clone();
                                    let me_hov = me.clone();
                                    let me_click = me.clone();

                                    v_flex()
                                        .id(SharedString::from(format!("strip-card-{idx}")))
                                        .flex_none()
                                        .w(px(110.))
                                        .p(px(6.))
                                        .gap(px(4.))
                                        .rounded(px(12.))
                                        .border_1()
                                        .border_color(color::border())
                                        .bg(if is_sel || is_hov { color::control() } else { color::panel() })
                                        .cursor_pointer()
                                        .on_hover(move |enter, _, cx| {
                                            let enter = *enter;
                                            let _ = me_hov.update(cx, |g, cx| {
                                                if enter {
                                                    g.set_hovered(Some(idx), cx);
                                                } else if g.hovered == Some(idx) {
                                                    g.set_hovered(None, cx);
                                                }
                                            });
                                        })
                                        .on_click(move |_, _, cx| {
                                            let _ = me_click.update(cx, |g, cx| g.select(idx, cx));
                                        })
                                        .child(
                                            div()
                                                .relative()
                                                .size(px(thumb_px))
                                                .mx_auto()
                                                .rounded(px(8.))
                                                .overflow_hidden()
                                                .bg(gpui_kit::hsla(0., 0., 0., 1.0))
                                                .children(before_img.map(|b| img(b).size(px(thumb_px))))
                                                .child(
                                                    div()
                                                        .absolute()
                                                        .top_0()
                                                        .left_0()
                                                        .h(px(thumb_px))
                                                        .w(px(split_px))
                                                        .overflow_hidden()
                                                        .child(img(after_img).size(px(thumb_px))),
                                                )
                                                .when(is_hov, |box_div| {
                                                    box_div
                                                        .child(
                                                            div()
                                                                .absolute()
                                                                .top_0()
                                                                .left(px(split_px))
                                                                .w(px(1.5))
                                                                .h(px(thumb_px))
                                                                .bg(gpui_kit::hsla(0., 0., 1., 0.9)),
                                                        )
                                                        .child(
                                                            div()
                                                                .absolute()
                                                                .top(px(3.))
                                                                .left(px(3.))
                                                                .px(px(3.))
                                                                .py(px(1.))
                                                                .rounded(px(3.))
                                                                .bg(gpui_kit::hsla(0., 0., 0., 0.68))
                                                                .text_size(px(8.))
                                                                .text_color(gpui_kit::hsla(0., 0., 1., 0.95))
                                                                .child("After"),
                                                        )
                                                        .child(
                                                            div()
                                                                .absolute()
                                                                .top(px(3.))
                                                                .right(px(3.))
                                                                .px(px(3.))
                                                                .py(px(1.))
                                                                .rounded(px(3.))
                                                                .bg(gpui_kit::hsla(0., 0., 0., 0.68))
                                                                .text_size(px(8.))
                                                                .text_color(gpui_kit::hsla(0., 0., 1., 0.85))
                                                                .child("Before"),
                                                        )
                                                }),
                                        )
                                        .child(
                                            div()
                                                .text_xs()
                                                .font_weight(FontWeight::MEDIUM)
                                                .text_color(color::text())
                                                .truncate()
                                                .child(entry.title),
                                        )
                                        .child(
                                            div()
                                                .text_size(px(10.))
                                                .text_color(color::text_muted())
                                                .truncate()
                                                .child(entry.blurb),
                                        )
                                })),
                        )
                    }),
            )
    }
}

/// Builds a `PopupMenuItem` for an operation that drives the floating Before ↔ After hover
/// preview card whenever the user hovers over the menu row.
pub fn op_menu_item(
    id: impl Into<SharedString>,
    label: impl Into<SharedString>,
    icon: IconName,
    op: Op,
    store: Entity<Store>,
    on_click: impl Fn(&mut Window, &mut gpui_kit::App) + 'static,
) -> gpui_kit::component::menu::PopupMenuItem {
    let id = id.into();
    let label = label.into();
    let op_hov = op.clone();
    let st_hov = store.clone();
    let st_click = store.clone();
    gpui_kit::component::menu::PopupMenuItem::element(move |_, _| {
        let op_hov = op_hov.clone();
        let st_hov = st_hov.clone();
        h_flex()
            .id(id.clone())
            .w_full()
            .gap(px(8.))
            .items_center()
            .child(Icon::new(icon).small().text_color(color::text_muted()))
            .child(div().text_sm().child(label.clone()))
            .on_hover(move |enter, _, cx| {
                let next = (*enter).then(|| op_hov.clone());
                st_hov.update(cx, |s, cx| s.set_hovered_op(next, cx));
            })
    })
    .on_click(move |_, w, cx| {
        st_click.update(cx, |s, cx| s.set_hovered_op(None, cx));
        on_click(w, cx);
    })
}

mod hover;
#[allow(unused_imports)]
pub use hover::*;
mod preview;
#[allow(unused_imports)]
pub use preview::*;
