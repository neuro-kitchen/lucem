//! Layers (Figma's layer tree): everything on the image as one tree, top to bottom as it is
//! drawn: the pipeline's results, then the shapes by class (each shape a row; drawn regions,
//! points and detected objects alike), then the image's channels, each unfolding to the
//! processing steps applied to it. The editor above the tree edits the row selected. Classes live here: a click picks the class the tools draw with, its menu
//! changes its colour; "New class" adds one. Rows fold; the eye shows or hides a layer; a click
//! on an annotation selects it and brings it into view, on its plane.
//!
//! **Combine**: results that are masks and annotation classes can be selected (Shift or Ctrl
//! adds) and combined (union, intersect, subtract, invert, grow, shrink); each makes a new result
//! layer through the Pipeline and leaves the originals as they were. The bar shows when masks are
//! selected; the same commands are in the right-click menu of a mask row.

use std::collections::HashSet;
use std::rc::Rc;

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::menu::{ContextMenuExt as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::{Disableable as _, Icon, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    AnyElement, App, ClickEvent, Context, Entity, InteractiveElement as _, IntoElement, ParentElement as _,
    PathBuilder, SharedString, StatefulInteractiveElement as _, Styled as _, Window, canvas, div, img, point, px,
};
use lucem_operations::{Op, PortType};

use crate::data::store::{MaskOperation, Store};
use crate::domain::annotation::{Annotation, ClassDoc, Shape};
use crate::domain::command::{Command, MEASUREMENT};
use crate::domain::graph::{NodeKind, ViewStyle};
use crate::screens::explore::canvas::ImageCanvas;
use crate::screens::pipeline::catalog::{Template, operations};
use crate::ui::theme::{self, color};
use crate::ui::widgets::group_digits;

/// Miniature 18×18 LOD silhouette preview of a shape's actual geometry for the Shapes list.
fn shape_preview_mark(shape: &Shape, rgb: [u8; 3]) -> AnyElement {
    let col = theme::rgb8(rgb);
    let (pts, closed, is_point): (Vec<[f64; 2]>, bool, bool) = match shape {
        Shape::Rect { x, y, w, h } => (vec![[*x, *y], [x + w, *y], [x + w, y + h], [*x, y + h]], true, false),
        Shape::Ellipse { cx, cy, rx, ry } => {
            let n = 20;
            let p = (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    [cx + rx * a.cos(), cy + ry * a.sin()]
                })
                .collect();
            (p, true, false)
        }
        Shape::Polygon { points } | Shape::Freehand { points } => {
            let step = (points.len() / 32).max(1);
            (points.iter().step_by(step).copied().collect(), true, false)
        }
        Shape::Stroke { points, .. } => {
            let step = (points.len() / 24).max(1);
            (points.iter().step_by(step).copied().collect(), false, false)
        }
        Shape::Line { x0, y0, x1, y1 } => (vec![[*x0, *y0], [*x1, *y1]], false, false),
        Shape::Point { x, y } => (vec![[*x, *y]], false, true),
    };
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in &pts {
        x0 = x0.min(p[0]);
        y0 = y0.min(p[1]);
        x1 = x1.max(p[0]);
        y1 = y1.max(p[1]);
    }
    let span = (x1 - x0).max(y1 - y0).max(1e-6);
    let norm: Vec<(f32, f32)> = if is_point {
        vec![(0.5, 0.5)]
    } else {
        let ox = (span - (x1 - x0)) * 0.5;
        let oy = (span - (y1 - y0)) * 0.5;
        pts.iter().map(|p| (((p[0] - x0 + ox) / span) as f32, ((p[1] - y0 + oy) / span) as f32)).collect()
    };
    div()
        .flex_none()
        .size(px(18.))
        .rounded(px(4.))
        .bg(color::canvas())
        .border_1()
        .border_color(color::border())
        .overflow_hidden()
        .child(
            canvas(
                |_, _, _| {},
                move |bounds, _, window, _| {
                    let pad = 3.0_f32;
                    let w = (bounds.size.width.as_f32() - 2.0 * pad).max(1.0);
                    let h = (bounds.size.height.as_f32() - 2.0 * pad).max(1.0);
                    let ox = bounds.origin.x.as_f32() + pad;
                    let oy = bounds.origin.y.as_f32() + pad;
                    if is_point {
                        let c = point(px(ox + w * 0.5), px(oy + h * 0.5));
                        let r = 2.5_f32;
                        let ring: Vec<_> = (0..12)
                            .map(|i| {
                                let a = i as f32 / 12.0 * std::f32::consts::TAU;
                                point(c.x + px(r * a.cos()), c.y + px(r * a.sin()))
                            })
                            .collect();
                        let mut b = PathBuilder::fill();
                        b.add_polygon(&ring, true);
                        if let Ok(path) = b.build() {
                            window.paint_path(path, col);
                        }
                        return;
                    }
                    if norm.len() < 2 {
                        return;
                    }
                    let screen: Vec<_> = norm.iter().map(|&(nx, ny)| point(px(ox + nx * w), px(oy + ny * h))).collect();
                    if closed && screen.len() >= 3 {
                        let mut bf = PathBuilder::fill();
                        bf.add_polygon(&screen, true);
                        if let Ok(path) = bf.build() {
                            window.paint_path(path, col.opacity(0.28));
                        }
                    }
                    let mut bs = PathBuilder::stroke(px(1.25));
                    bs.add_polygon(&screen, closed);
                    if let Ok(path) = bs.build() {
                        window.paint_path(path, col);
                    }
                },
            )
            .size_full(),
        )
        .into_any_element()
}

/// Thumbnail of a result at the top level of a group, and the icon / dot of other rows.
const THUMB: f32 = 28.;
const MARK: f32 = 16.;
/// Indent per level of the tree (px).
const INDENT: f32 = 14.;
/// Annotation rows listed per class before "… more".
const MAX_ROWS: usize = 200;
use super::display::{CLASS_COLORS, chain_of};

type OnEye = Box<dyn Fn(&mut App)>;
type OnRowClick = Box<dyn Fn(&ClickEvent, &mut App)>;
type MenuFn = Rc<dyn Fn(PopupMenu, &mut Window, &mut Context<PopupMenu>) -> PopupMenu>;

fn select(store: &Entity<Store>, key: &str, e: &ClickEvent, cx: &mut App) {
    let additive = e.modifiers().shift || e.modifiers().control || e.modifiers().platform;
    let key = key.to_string();
    store.update(cx, |s, cx| s.select_layer(key, additive, cx));
}

/// What a row of the tree shows and does.
struct Row {
    key: String,
    depth: usize,
    /// `Some(open)`: the row folds.
    fold: Option<bool>,
    mark: AnyElement,
    name: String,
    /// Shown after the name, muted (under it on a top-level row).
    kind: String,
    selected: bool,
    /// `Some(shown)`: the row has an eye.
    visible: Option<bool>,
    on_eye: Option<OnEye>,
    on_click: OnRowClick,
    menu: Option<MenuFn>,
}

fn row(store: &Entity<Store>, r: Row) -> AnyElement {
    let fold_key = r.key.clone();
    let st = store.clone();
    let dim = r.visible == Some(false);
    let top = r.depth == 0;
    let label = if top {
        h_flex()
            .flex_1()
            .min_w_0()
            .gap(px(theme::SM))
            .child(
                div().flex_1().min_w_0().truncate().text_sm().font_weight(gpui_kit::FontWeight::SEMIBOLD).child(r.name),
            )
            .child(div().flex_none().text_xs().text_color(color::text_muted()).child(r.kind))
            .into_any_element()
    } else {
        h_flex()
            .flex_1()
            .min_w_0()
            .gap(px(theme::SM))
            .child(
                div()
                    .flex_shrink(1.0)
                    .min_w_0()
                    .truncate()
                    .text_sm()
                    .when(dim, |d| d.text_color(color::text_muted()))
                    .child(r.name),
            )
            .child(div().flex_none().text_xs().text_color(color::text_muted()).child(r.kind))
            .into_any_element()
    };
    let eye_key = r.key.clone();
    let base = h_flex()
        .id(SharedString::from(format!("layer-{}", r.key)))
        .h(px(if top { 30. } else { 26. }))
        .when(top, |d| d.mt(px(theme::XS)))
        .pl(px(theme::XS + r.depth as f32 * INDENT))
        .pr(px(theme::XS))
        .gap(px(6.))
        .rounded(px(4.))
        .cursor_pointer()
        .when(r.selected, |d| d.bg(color::accent().opacity(0.3)))
        .when(!r.selected, |d| d.hover(|d| d.bg(color::control())))
        .child(match r.fold {
            Some(open) => Button::new(SharedString::from(format!("layer-fold-{}", r.key)))
                .ghost()
                .xsmall()
                .icon(Icon::new(if open { IconName::ChevronDown } else { IconName::ChevronRight }))
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    st.update(cx, |s, cx| s.toggle_layer_open(&fold_key, cx));
                })
                .into_any_element(),
            None => div().flex_none().w(px(20.)).into_any_element(),
        })
        .child(r.mark)
        .child(label)
        .children(r.visible.zip(r.on_eye).map(|(shown, on_eye)| {
            Button::new(SharedString::from(format!("layer-eye-{eye_key}")))
                .ghost()
                .xsmall()
                .icon(Icon::new(if shown { IconName::Eye } else { IconName::EyeOff }))
                .on_click(move |_, _, cx| {
                    cx.stop_propagation();
                    on_eye(cx);
                })
        }))
        .on_click(move |e, _, cx| (r.on_click)(e, cx));
    match r.menu {
        Some(m) => base.context_menu(move |p, w, cx| m(p, w, cx)).into_any_element(),
        None => base.into_any_element(),
    }
}

/// A colour dot.
fn dot(c: [u8; 3]) -> AnyElement {
    div()
        .flex_none()
        .size(px(MARK))
        .flex()
        .items_center()
        .justify_center()
        .child(div().size(px(10.)).rounded_full().bg(theme::rgb8(c)))
        .into_any_element()
}

fn icon_mark(icon: IconName, tint: Option<[u8; 3]>) -> AnyElement {
    let i = Icon::new(icon).small();
    div()
        .flex_none()
        .size(px(MARK))
        .flex()
        .items_center()
        .justify_center()
        .child(match tint {
            Some(c) => i.text_color(theme::rgb8(c)),
            None => i.text_color(color::text_muted()),
        })
        .into_any_element()
}

/// A shape's name and icon in the tree.
fn shape_label(shape: &Shape) -> (&'static str, IconName) {
    match shape {
        Shape::Rect { .. } => ("Rectangle", IconName::Square),
        Shape::Ellipse { .. } => ("Ellipse", IconName::Circle),
        Shape::Polygon { .. } => ("Polygon", IconName::Pentagon),
        Shape::Freehand { .. } => ("Lasso region", IconName::Lasso),
        Shape::Point { .. } => ("Point", IconName::MapPin),
        Shape::Line { .. } => ("Measurement", IconName::Ruler),
        Shape::Stroke { erase: true, .. } => ("Eraser stroke", IconName::Eraser),
        Shape::Stroke { .. } => ("Brush stroke", IconName::Brush),
    }
}

/// Selects annotation `a` (Shift adds) and brings it into view, on its plane.
fn reveal(store: &Entity<Store>, canvas: &Entity<ImageCanvas>, a: &Annotation, additive: bool, cx: &mut App) {
    let (id, image, z) = (a.id.clone(), a.image.clone(), a.z);
    let (x0, y0, x1, y1) = a.shape.bounds();
    store.update(cx, |s, cx| {
        let mut sel = if additive { s.sel.shapes.clone() } else { Default::default() };
        if !sel.remove(&id) || !additive {
            sel.insert(id.clone());
        }
        s.select(sel, cx);
        if let (Some(z), Some(mut at)) = (z, s.cursor_of(&image)) {
            at[0] = z;
            s.set_cursor_of(&image, at, cx);
        }
    });
    canvas.update(cx, |c, cx| c.reveal([(x0 + x1) / 2.0, (y0 + y1) / 2.0], cx));
}

/// The tree (the Combine commands are in Shapes ▸ Combine and the options bar, not in a panel).
fn finish(_store: &Entity<Store>, _s: &Store, list: gpui_kit::Stateful<gpui_kit::Div>) -> AnyElement {
    v_flex().size_full().child(list.flex_1().min_h_0().overflow_y_scroll().p(px(theme::SM))).into_any_element()
}

mod menus;
#[allow(unused_imports)]
pub use menus::*;
mod body;
#[allow(unused_imports)]
pub use body::*;
