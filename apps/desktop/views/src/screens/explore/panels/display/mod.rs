//! The editor at the top of the Layers panel (Affinity's / Procreate's colour-over-layers): it
//! edits whatever is selected in the tree under it, and shows only what that needs.
//!
//! - **A channel**: its colour (a swatch opening the colour wheel), the histogram right under it
//!   with the black and white points to drag, gamma; then its **processing**: the steps applied
//!   to it (dsp-kitchen's Processing card), Processed / Raw, and "+ Add step".
//! - **A shape class** (or one shape: its class): colour presets, opacity, fill.
//! - **A result**: colour map (or a mask's colour), opacity.
//! - **A processing step**: its settings.
//!
//! A drag shows live and lands as one undo step.

use std::cell::Cell;
use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenu};
use gpui_kit::component::{Disableable as _, Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, AppContext as _, Bounds, Context, Entity, FontWeight, InteractiveElement as _, IntoElement,
    MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent, ParentElement as _, PathBuilder, Pixels, Render,
    SharedString, StatefulInteractiveElement as _, Styled as _, Subscription, Window, canvas, div, fill, point, px,
    size,
};
use lucem_operations::PortType;

use crate::data::results::COLORMAPS;
use crate::data::store::{AppEvent, ChannelHistogram, Store};
use crate::domain::annotation::ClassDoc;
use crate::domain::command::Command;
use crate::domain::graph::{NodeKind, ViewStyle};
use crate::domain::project::ChannelDoc;
use crate::screens::pipeline::catalog::{Template, family_icon, operations, summary};
use crate::ui::color_wheel::{ColorWheel, WheelEvent};
use crate::ui::param_editor::{Commit, EditOps as _, ParamEditor};
use crate::ui::theme::{self, color};
use crate::ui::widgets::{row, scrub_label, slider, swatch};

/// Height of a histogram (px).
const HIST_H: f32 = 84.;

/// Colours offered for a channel (the usual fluorescence and brightfield ones).
pub const CHANNEL_COLORS: [(&str, [u8; 3]); 7] = [
    ("Red", [255, 0, 0]),
    ("Green", [0, 255, 0]),
    ("Blue", [0, 0, 255]),
    ("Cyan", [0, 255, 255]),
    ("Magenta", [255, 0, 255]),
    ("Yellow", [255, 255, 0]),
    ("White", [255, 255, 255]),
];

/// One row of colour presets that share the width (they narrow with the panel, never wrap),
/// the current one outlined; `pick` gets the colour.
fn preset_row(
    id: &str,
    presets: &[(&'static str, [u8; 3])],
    current: [u8; 3],
    pick: impl Fn([u8; 3], &mut gpui_kit::App) + 'static,
) -> gpui_kit::Div {
    let pick = Rc::new(pick);
    h_flex().w_full().gap(px(theme::XS)).children(presets.iter().map(|(name, rgb)| {
        let (pick, rgb, name) = (pick.clone(), *rgb, *name);
        div()
            .id(SharedString::from(format!("{id}-{name}")))
            .flex_1()
            .min_w(px(10.))
            .h(px(20.))
            .rounded(px(4.))
            .cursor_pointer()
            .bg(theme::rgb8(rgb))
            .border_2()
            .border_color(if rgb == current { color::accent_hover() } else { color::border() })
            .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(name).build(w, cx))
            .on_click(move |_, _, cx| pick(rgb, cx))
    }))
}

/// Colours offered for a shape class.
pub const CLASS_COLORS: [(&str, [u8; 3]); 8] = [
    ("Yellow", [255, 196, 0]),
    ("Red", [230, 70, 70]),
    ("Green", [70, 190, 100]),
    ("Blue", [70, 130, 240]),
    ("Purple", [170, 90, 230]),
    ("Cyan", [0, 200, 220]),
    ("Orange", [240, 140, 40]),
    ("Grey", [150, 150, 150]),
];

#[derive(Clone, Copy, PartialEq)]
enum Marker {
    Min,
    Max,
}

/// What the editor edits.
#[derive(Clone, PartialEq)]
enum Target {
    Channel(usize),
    Class(String),
    View(String),
    Step(String),
    Nothing,
}

/// The selected layer: the last row picked in the tree, else the class of the one selected shape.
fn target(s: &Store) -> Target {
    if let Some(k) = s.sel.layers.last() {
        let (kind, rest) = k.split_once(':').unwrap_or((k.as_str(), ""));
        match kind {
            "channel" => {
                if let Ok(c) = rest.parse() {
                    return Target::Channel(c);
                }
            }
            "class" => return Target::Class(rest.to_string()),
            "view" => return Target::View(rest.to_string()),
            "node" => return Target::Step(rest.to_string()),
            _ => {}
        }
    }
    if s.sel.shapes.len() == 1
        && let Some(a) = s.doc.annotations.iter().find(|a| s.sel.shapes.contains(&a.id))
    {
        return Target::Class(a.class.clone());
    }
    Target::Nothing
}

/// The processing of channel `channel` of `image` (see `GraphDoc::channel_chain`).
pub fn chain_of(s: &Store, image: &str, channel: usize) -> (Vec<String>, Option<String>) {
    s.doc.graph.channel_chain(image, channel)
}

pub struct DisplayPanel {
    store: Entity<Store>,
    /// Histogram bounds per channel (set while painting).
    bounds: Vec<Rc<Cell<Bounds<Pixels>>>>,
    drag: Option<(usize, Marker)>,
    /// The colour wheel open, and for which layer key (`channel:2`, `class:Tumor`).
    wheel: Option<(String, Entity<ColorWheel>, Subscription)>,
    /// A slider being dragged: its key and value (committed on release, one undo step).
    sliding: Option<(String, f32)>,
    params: Entity<ParamEditor>,
    /// The channel editor's page (Affinity's Colour panel: tabs on top, one page at a time).
    page: ChannelPage,
    /// Whether the Levels histogram uses a logarithmic count scale (`true`) or linear (`false`).
    hist_log: bool,
    /// User dismissed the goal-first starter cards on the empty Layers editor.
    starters_dismissed: bool,
    _subs: Vec<Subscription>,
}

/// The pages of a channel's editor.
#[derive(Clone, Copy, PartialEq, Eq)]
enum ChannelPage {
    Colour,
    Levels,
}

/// A row of page tabs (Affinity's panel tabs): the chosen one bold and underlined.
fn page_tabs<T: Copy + PartialEq + 'static>(
    id: &'static str,
    pages: Vec<(T, String)>,
    current: T,
    pick: impl Fn(T, &mut gpui_kit::App) + 'static,
) -> impl IntoElement {
    let pick = Rc::new(pick);
    h_flex().gap(px(theme::MD)).border_b_1().border_color(color::border()).children(pages.into_iter().enumerate().map(
        |(i, (p, label))| {
            let (on, pick) = (p == current, pick.clone());
            div()
                .id((id, i))
                .pb(px(4.))
                .text_sm()
                .cursor_pointer()
                .border_b_2()
                .border_color(if on { color::accent() } else { gpui_kit::transparent_black() })
                .when(on, |d| d.font_weight(FontWeight::SEMIBOLD))
                .when(!on, |d| d.text_color(color::text_muted()).hover(|d| d.text_color(color::text())))
                .child(label.clone())
                .on_click(move |_, _, cx| pick(p, cx))
        },
    ))
}

impl DisplayPanel {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
            if !matches!(e, AppEvent::Status) {
                cx.notify();
            }
        })];
        Self {
            store,
            bounds: Vec::new(),
            drag: None,
            wheel: None,
            sliding: None,
            params: cx.new(|_| ParamEditor::new()),
            page: ChannelPage::Colour,
            hist_log: true,
            starters_dismissed: false,
            _subs: subs,
        }
    }

    fn channel(&self, c: usize, cx: &Context<Self>) -> Option<(String, ChannelDoc)> {
        let s = self.store.read(cx);
        let img = s.doc.active()?;
        Some((img.id.clone(), img.channels.get(c)?.clone()))
    }

    /// The histogram's value range for channel `c`.
    fn range(&self, c: usize, cx: &Context<Self>) -> (f32, f32) {
        let s = self.store.read(cx);
        let id = s.doc.active_image.clone().unwrap_or_default();
        match s.histograms.get(&id).and_then(|h| h.get(c)) {
            Some(h) => {
                // Include the current window, so markers outside the data stay reachable
                let ch = s.doc.active().and_then(|i| i.channels.get(c));
                (h.lo.min(ch.map_or(h.lo, |d| d.min)), h.hi.max(ch.map_or(h.hi, |d| d.max)))
            }
            None => s.active_pyramid().and_then(|p| p.channels.get(c)).map_or((0.0, 1.0), |i| i.range),
        }
    }

    fn value_at(&self, c: usize, x: Pixels, cx: &Context<Self>) -> Option<f32> {
        let b = self.bounds.get(c)?.get();
        let t = ((x - b.origin.x).as_f32() / b.size.width.as_f32().max(1.0)).clamp(0.0, 1.0);
        let (lo, hi) = self.range(c, cx);
        Some(lo + t * (hi - lo))
    }

    fn on_hist_down(&mut self, c: usize, e: &MouseDownEvent, cx: &mut Context<Self>) {
        let Some(v) = self.value_at(c, e.position.x, cx) else { return };
        let Some((_, ch)) = self.channel(c, cx) else { return };
        // The nearer marker follows the pointer
        let m = if (v - ch.min).abs() <= (v - ch.max).abs() { Marker::Min } else { Marker::Max };
        self.drag = Some((c, m));
        self.drag_to(e.position.x, cx);
    }

    fn drag_to(&mut self, x: Pixels, cx: &mut Context<Self>) {
        let Some((c, m)) = self.drag else { return };
        let Some(v) = self.value_at(c, x, cx) else { return };
        let Some((img, mut ch)) = self.channel(c, cx) else { return };
        let (lo, hi) = self.range(c, cx);
        let eps = ((hi - lo) * 0.002).max(1e-6);
        match m {
            Marker::Min => ch.min = v.min(ch.max - eps),
            Marker::Max => ch.max = v.max(ch.min + eps),
        }
        self.store.update(cx, |s, cx| s.set_channel_live(&img, c, ch, cx));
    }

    fn on_move(&mut self, e: &MouseMoveEvent, _: &mut Window, cx: &mut Context<Self>) {
        if self.drag.is_some() {
            if e.pressed_button == Some(MouseButton::Left) {
                self.drag_to(e.position.x, cx);
            } else {
                self.finish(cx);
            }
        }
    }

    fn finish(&mut self, cx: &mut Context<Self>) {
        if self.drag.take().is_some() {
            self.store.update(cx, |s, cx| s.commit_live(cx));
        }
    }

    /// Opens (or closes) the colour wheel for a channel or a class.
    fn toggle_wheel(&mut self, key: String, rgb: [u8; 3], cx: &mut Context<Self>) {
        if self.wheel.as_ref().is_some_and(|(k, _, _)| *k == key) {
            self.wheel = None;
            cx.notify();
            return;
        }
        let wheel = cx.new(|_| ColorWheel::new(rgb));
        let k = key.clone();
        let sub = cx.subscribe(&wheel, move |this, _, e: &WheelEvent, cx| {
            let (rgb, done) = match e {
                WheelEvent::Changing(c) => (*c, false),
                WheelEvent::Done(c) => (*c, true),
            };
            if let Some(c) = k.strip_prefix("channel:").and_then(|c| c.parse::<usize>().ok()) {
                let Some((img, mut ch)) = this.channel(c, cx) else { return };
                ch.color = rgb;
                this.store.update(cx, |s, cx| {
                    s.set_channel_live(&img, c, ch, cx);
                    if done {
                        s.commit_live(cx);
                    }
                });
            } else if let (Some(name), true) = (k.strip_prefix("class:"), done) {
                let name = name.to_string();
                this.store.update(cx, |s, cx| {
                    if let Some(class) = s.doc.class(&name).cloned() {
                        let _ = s.execute(Command::SetClass { class: ClassDoc { color: rgb, ..class } }, cx);
                    }
                });
            }
        });
        self.wheel = Some((key, wheel, sub));
        cx.notify();
    }

    fn histogram(
        &self,
        c: usize,
        h: Option<ChannelHistogram>,
        ch: &ChannelDoc,
        (lo, hi): (f32, f32),
        cx: &mut Context<Self>,
    ) -> impl IntoElement + use<> {
        let cell = self.bounds[c].clone();
        let col = theme::rgb8(ch.color);
        let (min, max, gamma) = (ch.min, ch.max, ch.gamma.max(0.05));
        let log_scale = self.hist_log;
        let plot = canvas(
            move |b, _, _| cell.set(b),
            move |b, _, window, _| {
                let o = b.origin;
                let (w, hh) = (b.size.width.as_f32(), b.size.height.as_f32());
                let rail_h = 10.0;
                let plot_h = (hh - rail_h).max(16.0);
                window.paint_quad(fill(b, color::canvas()));
                // Subtle horizontal reference grid lines (25%, 50%, 75%)
                for frac in [0.25, 0.5, 0.75] {
                    let gy = o.y + px(plot_h * frac);
                    window.paint_quad(fill(
                        Bounds { origin: point(o.x, gy), size: size(px(w), px(1.)) },
                        gpui_kit::white().opacity(0.06),
                    ));
                }
                let span = (hi - lo).max(1e-12);
                let xf = |v: f32| ((v - lo) / span * w).clamp(0.0, w);
                let (mx0, mx1) = (xf(min), xf(max));
                if let Some(h) = &h {
                    let val = |count: u32| if log_scale { (count as f32 + 1.0).ln() } else { count as f32 };
                    let peak = h.bins.iter().map(|&cnt| val(cnt)).fold(0.0f32, f32::max).max(1e-6);
                    let n = h.bins.len() as f32;
                    let hspan = (h.hi - h.lo).max(1e-12);
                    for (i, &count) in h.bins.iter().enumerate() {
                        if count == 0 {
                            continue;
                        }
                        let v0 = h.lo + i as f32 / n * hspan;
                        let v1 = h.lo + (i as f32 + 1.0) / n * hspan;
                        let (x0, x1) = (xf(v0), xf(v1).max(xf(v0) + 1.0));
                        let bh = (val(count) / peak * (plot_h - 4.0)).max(1.0);
                        let inside = x1 >= mx0 && x0 <= mx1;
                        let alpha = if inside { 0.85 } else { 0.28 };
                        window.paint_quad(fill(
                            Bounds {
                                origin: point(o.x + px(x0), o.y + px(plot_h - bh)),
                                size: size(px(x1 - x0), px(bh)),
                            },
                            col.opacity(alpha),
                        ));
                    }
                }
                // Outside the window: subtle dark mask
                window.paint_quad(fill(
                    Bounds { origin: o, size: size(px(mx0), px(plot_h)) },
                    gpui_kit::black().opacity(0.32),
                ));
                window.paint_quad(fill(
                    Bounds { origin: point(o.x + px(mx1), o.y), size: size(px((w - mx1).max(0.0)), px(plot_h)) },
                    gpui_kit::black().opacity(0.32),
                ));
                // Gamma transfer curve across [mx0..mx1]
                let mut curve = PathBuilder::stroke(px(1.5));
                let steps = 24;
                for s in 0..=steps {
                    let t = s as f32 / steps as f32;
                    let x = mx0 + t * (mx1 - mx0);
                    let y = (1.0 - t.powf(1.0 / gamma)) * (plot_h - 4.0) + 2.0;
                    let pt = point(o.x + px(x), o.y + px(y));
                    if s == 0 {
                        curve.move_to(pt);
                    } else {
                        curve.line_to(pt);
                    }
                }
                if let Ok(path) = curve.build() {
                    window.paint_path(path, gpui_kit::white().opacity(0.85));
                }
                // Vertical window bounds + bottom rail
                window.paint_quad(fill(
                    Bounds { origin: point(o.x, o.y + px(plot_h)), size: size(px(w), px(rail_h)) },
                    color::control(),
                ));
                for x in [mx0, mx1] {
                    window.paint_quad(fill(
                        Bounds { origin: point(o.x + px(x - 0.5), o.y), size: size(px(1.5), px(plot_h)) },
                        gpui_kit::white().opacity(0.8),
                    ));
                }
                // Draggable black & white handle triangles on the bottom rail
                for (x, is_white) in [(mx0, false), (mx1, true)] {
                    let cx_p = x.clamp(5.0, (w - 5.0).max(5.0));
                    let tip = point(o.x + px(cx_p), o.y + px(plot_h + 1.0));
                    let bl = point(o.x + px(cx_p - 5.0), o.y + px(hh - 1.0));
                    let br = point(o.x + px(cx_p + 5.0), o.y + px(hh - 1.0));
                    let mut tri = PathBuilder::fill();
                    tri.add_polygon(&[tip, br, bl], true);
                    if let Ok(p) = tri.build() {
                        window.paint_path(p, if is_white { gpui_kit::white() } else { gpui_kit::black() });
                    }
                    let mut outline = PathBuilder::stroke(px(1.0));
                    outline.add_polygon(&[tip, br, bl], true);
                    if let Ok(p) = outline.build() {
                        window.paint_path(
                            p,
                            if is_white { gpui_kit::black().opacity(0.75) } else { gpui_kit::white().opacity(0.9) },
                        );
                    }
                }
            },
        )
        .size_full();
        div()
            .id(SharedString::from(format!("hist-{c}")))
            .w_full()
            .h(px(HIST_H))
            .rounded(px(4.))
            .overflow_hidden()
            .border_1()
            .border_color(color::border())
            .cursor_ew_resize()
            .on_mouse_down(
                MouseButton::Left,
                cx.listener(move |this, e: &MouseDownEvent, _, cx| this.on_hist_down(c, e, cx)),
            )
            .child(plot)
    }

    /// The value a slider shows: its drag while dragged, else the document's.
    fn shown(&self, key: &str, doc_value: f32) -> f32 {
        self.sliding.as_ref().filter(|(k, _)| k == key).map_or(doc_value, |(_, v)| *v)
    }
}

fn hint(text: &'static str) -> AnyElement {
    div().text_xs().text_color(color::text_muted()).child(text).into_any_element()
}

fn trim(v: f32) -> String {
    if v.abs() >= 100.0 {
        format!("{v:.0}")
    } else if v.abs() >= 1.0 {
        format!("{v:.2}")
    } else {
        format!("{v:.4}")
    }
}

impl Render for DisplayPanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let s = self.store.read(cx);
        if s.doc.active().is_none() {
            return div().into_any_element();
        }
        let t = target(s);
        // The wheel belongs to the layer it was opened for
        if let Some((k, _, _)) = &self.wheel {
            let still = match &t {
                Target::Channel(c) => *k == format!("channel:{c}"),
                Target::Class(n) => *k == format!("class:{n}"),
                _ => false,
            };
            if !still {
                self.wheel = None;
            }
        }
        let body = match t {
            Target::Channel(c) => self.channel_editor(c, cx),
            Target::Class(n) => self.class_editor(&n, cx),
            Target::View(id) => self.view_editor(&id, cx),
            Target::Step(id) => self.step_editor(&id, window, cx),
            Target::Nothing => self.starter_cards(cx),
        };
        div()
            .id("layer-editor")
            .w_full()
            .p(px(theme::MD))
            .on_mouse_move(cx.listener(Self::on_move))
            .on_mouse_up(MouseButton::Left, cx.listener(|this, _: &MouseUpEvent, _, cx| this.finish(cx)))
            .child(body)
            .into_any_element()
    }
}

mod channel;
#[allow(unused_imports)]
pub use channel::*;
mod editors;
#[allow(unused_imports)]
pub use editors::*;
