//! The image tools: a tool column docked at the left edge (Affinity), so it never covers the
//! image, and the options bar on top, whose controls follow the active tool (Photoshop).

use gpui_kit::assets::IconName;
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::checkbox::Checkbox;
use gpui_kit::component::menu::{DropdownMenu as _, PopupMenu, PopupMenuItem};
use gpui_kit::component::{Disableable as _, Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, Entity, FontWeight, InteractiveElement as _, IntoElement, ParentElement as _, SharedString,
    StatefulInteractiveElement as _, Styled as _, div, px,
};

use crate::data::store::Store;
use crate::screens::explore::canvas::ImageCanvas;
use crate::ui::scrub_input::{ScrubState, scrub_number};
use crate::ui::theme::{self, color};
use crate::ui::widgets::{MenuSelect, divider_v, format_area, format_length, swatch};
use lucem_app_viewmodels::ui::tool::Tool;

/// The tool column at the left edge of Explore.
pub fn tool_bar(store: &Entity<Store>, canvas: &Entity<ImageCanvas>, cx: &App) -> impl IntoElement + use<> {
    let current = store.read(cx).tool.tool;
    let mut bar = v_flex()
        .id("tool-bar")
        .flex_none()
        .w(px(theme::TOOLBAR_W))
        .h_full()
        .py(px(theme::SM))
        .gap(px(2.))
        .items_center()
        .rounded(px(theme::RADIUS_LG))
        .bg(color::panel());
    for slot in Tool::BAR {
        match slot {
            Some(t) => {
                let (store, canvas) = (store.clone(), canvas.clone());
                bar = bar.child(
                    Button::new(SharedString::from(format!("tool-{}", t.key())))
                        .ghost()
                        .icon(Icon::new(t.icon()))
                        .selected(t == current)
                        .tooltip(format!("{} ({})  —  {}", t.name(), t.key().to_uppercase(), t.hint()))
                        .on_click(move |_, window, cx| {
                            store.update(cx, |s, cx| s.set_tool(t, cx));
                            let f = canvas.read(cx).focus.clone();
                            window.focus(&f, cx);
                        }),
                )
            }
            None => bar = bar.child(div().w(px(20.)).h(px(1.)).my(px(2.)).bg(color::border())),
        }
    }
    bar
}

fn label(text: &'static str) -> impl IntoElement {
    div().text_sm().text_color(color::text_muted()).child(text)
}

fn hint(text: impl Into<SharedString>) -> impl IntoElement {
    div().text_xs().text_color(color::text_muted()).child(text.into())
}

/// The options bar of the active tool.
pub fn options_bar(
    store: &Entity<Store>,
    canvas: &Entity<ImageCanvas>,
    scrub: &Entity<ScrubState>,
    trailing: gpui_kit::AnyElement,
    cx: &App,
) -> impl IntoElement + use<> {
    let s = store.read(cx);
    let t = s.tool.clone();
    let classes: Vec<String> =
        s.doc.classes.iter().filter(|c| c.name != "Measurement").map(|c| c.name.clone()).collect();
    let class_color = s.doc.class(&t.class).map_or([255, 255, 255], |c| c.color);
    let selected = s.sel.shapes.len();
    let um = s.active_pyramid().and_then(|p| p.pixel_size_um);
    let volume = s.active_pyramid().is_some_and(|p| p.is_volume());
    let zoom = canvas.read(cx).zoom;
    let img = s.doc.active().cloned();
    let hist = img.as_ref().and_then(|i| s.histograms.get(&i.id)).and_then(|h| h.get(t.threshold_channel).cloned());
    let mut bar = h_flex()
        .id("options-bar")
        .flex_none()
        .w_full()
        .min_h(px(theme::OPTIONS_BAR_H))
        .px(px(theme::MD))
        .py(px(theme::XS))
        .flex_wrap()
        .gap_x(px(theme::SM))
        .gap_y(px(theme::XS))
        .items_center()
        .bg(color::panel())
        .border_b_1()
        .border_color(color::border());
    let tool_tip = t.tool.hint();
    bar = bar
        .child(
            h_flex()
                .id("options-tool-badge")
                .flex_none()
                .gap(px(theme::XS))
                .items_center()
                .tooltip(move |w, cx| gpui_kit::component::tooltip::Tooltip::new(tool_tip).build(w, cx))
                .child(Icon::new(t.tool.icon()).small().text_color(color::text_muted()))
                .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(t.tool.name())),
        )
        .child(divider_v());
    // Combine (Affinity's context toolbar): only while masks or classes are selected in Layers
    let masks = s.selected_masks().len();
    if masks > 0 {
        use crate::data::store::MaskOperation;
        let r = s.mask_radius;
        let op = |id: &'static str, icon: IconName, tip: String, need: usize, o: MaskOperation| {
            let st = store.clone();
            Button::new(id)
                .ghost()
                .xsmall()
                .icon(Icon::new(icon))
                .tooltip(tip)
                .disabled(masks < need)
                .on_click(move |_, _, cx| st.update(cx, |s, cx| s.apply_mask_operation(o.clone(), cx)))
        };
        bar = bar
            .child(label("Combine"))
            .child(op("ctx-union", IconName::SquaresUnite, "Union: on where any is on".into(), 2, MaskOperation::Union))
            .child(op(
                "ctx-intersect",
                IconName::SquaresIntersect,
                "Intersect: on where all are on".into(),
                2,
                MaskOperation::Intersect,
            ))
            .child(op(
                "ctx-subtract",
                IconName::SquaresSubtract,
                "Subtract the others from the first".into(),
                2,
                MaskOperation::Subtract,
            ))
            .child(op("ctx-invert", IconName::Contrast, "Invert the first".into(), 1, MaskOperation::Invert))
            .child(op(
                "ctx-grow",
                IconName::Expand,
                format!("Grow the first by {r} px"),
                1,
                MaskOperation::Op(lucem_operations::Op::Dilate { radius: r }),
            ))
            .child(op(
                "ctx-shrink",
                IconName::Shrink,
                format!("Shrink the first by {r} px"),
                1,
                MaskOperation::Op(lucem_operations::Op::Erode { radius: r }),
            ))
            .child(divider_v());
    }
    // Shapes (Affinity's Add, Subtract, Intersect, Xor) + QuPath-style Tile Grid inside shape
    let regions = s.doc.active_image.as_ref().map_or(0, |img| {
        s.doc.annotations_of(img).filter(|a| s.sel.shapes.contains(&a.id) && a.shape.is_region()).count()
    });
    if regions >= 1 {
        let st_grid = store.clone();
        bar = bar.child(
            Button::new("ctx-shape-grid")
                .ghost()
                .xsmall()
                .icon(Icon::new(IconName::LayoutGrid))
                .label("Grid")
                .tooltip("Create a clipped tile grid inside the selected shape(s)")
                .dropdown_menu(move |mut menu: PopupMenu, _, _| {
                    menu = menu.label("Tile size inside shape");
                    for size in [128.0, 256.0, 512.0, 1024.0] {
                        let st = st_grid.clone();
                        menu = menu.item(PopupMenuItem::new(format!("{size:.0} × {size:.0} px")).on_click(
                            move |_, _, cx| {
                                st.update(cx, |s, cx| s.create_tile_grid(size, 0.0, true, cx));
                            },
                        ));
                    }
                    menu
                }),
        );
    }
    if regions >= 2 {
        use crate::domain::boolean::ShapeOp;
        bar = bar.child(label("Shapes"));
        for op in ShapeOp::ALL {
            let st = store.clone();
            let icon = match op {
                ShapeOp::Add => IconName::SquaresUnite,
                ShapeOp::Subtract => IconName::SquaresSubtract,
                ShapeOp::Intersect => IconName::SquaresIntersect,
                ShapeOp::Xor => IconName::SquaresExclude,
            };
            bar = bar.child(
                Button::new(SharedString::from(format!("ctx-shape-{}", op.title().to_lowercase())))
                    .ghost()
                    .xsmall()
                    .icon(Icon::new(icon))
                    .tooltip(op.hint())
                    .on_click(move |_, _, cx| st.update(cx, |s, cx| s.combine_shapes(op, cx))),
            );
        }
        bar = bar.child(divider_v());
    } else if regions >= 1 {
        bar = bar.child(divider_v());
    }

    let class_picker = || {
        let st = store.clone();
        let names = classes.clone();
        h_flex().gap(px(theme::XS)).child(swatch(class_color, 12.)).child(label("Class")).child(
            div().w(px(124.)).child(MenuSelect::new(
                "options-class",
                classes.iter().map(|c| SharedString::from(c.clone())).collect(),
                classes.iter().position(|c| *c == t.class),
                move |i, _, cx| {
                    let name = names[i].clone();
                    st.update(cx, |s, cx| s.update_tool(|t| t.class = name, cx));
                },
            )),
        )
    };
    let brush_size = || {
        let size_label = if t.brush_in_image {
            format_length(t.brush_image_px * 2.0, um)
        } else {
            format!("{:.0} px", t.brush_px * 2.0)
        };
        let edit_val = if t.brush_in_image {
            format!("{:.1}", t.brush_image_px * 2.0)
        } else {
            format!("{:.0}", t.brush_px * 2.0)
        };
        let (st_step, st_set, in_img) = (store.clone(), store.clone(), t.brush_in_image);
        h_flex().gap(px(theme::XS)).child(label("Size")).child(scrub_number(
            scrub,
            "brush-size",
            size_label,
            edit_val,
            "Drag to scrub · Click to type · [ ] or Ctrl+/- resize",
            move |d, _, cx| st_step.update(cx, |s, cx| s.update_tool(|t| t.resize_brush(d), cx)),
            move |v, _, cx| {
                st_set.update(cx, |s, cx| {
                    s.update_tool(
                        |t| {
                            if in_img {
                                t.brush_image_px = (v * 0.5).clamp(1.0, 2000.0);
                            } else {
                                t.brush_px = (v as f32 * 0.5).clamp(2.0, 200.0);
                            }
                        },
                        cx,
                    )
                })
            },
            cx,
        ))
    };
    match t.tool {
        Tool::Brush | Tool::Eraser | Tool::Wand => {
            bar = bar.child(class_picker());
            if t.tool == Tool::Wand {
                let (st_f1, st_f2) = (store.clone(), store.clone());
                bar = bar.child(divider_v()).child(
                    h_flex()
                        .gap(px(2.))
                        .p(px(2.))
                        .rounded(px(6.))
                        .bg(color::control())
                        .child(
                            Button::new("wand-mode-flood")
                                .ghost()
                                .xsmall()
                                .selected(t.wand_flood)
                                .label("Flood fill")
                                .tooltip("Click to select a whole contiguous region (QuPath / Photoshop Magic Wand)")
                                .on_click(move |_, _, cx| {
                                    st_f1.update(cx, |s, cx| s.update_tool(|t| t.wand_flood = true, cx))
                                }),
                        )
                        .child(
                            Button::new("wand-mode-brush")
                                .ghost()
                                .xsmall()
                                .selected(!t.wand_flood)
                                .label("Smart brush")
                                .tooltip("Drag to paint intensity-snapping strokes inside the brush circle")
                                .on_click(move |_, _, cx| {
                                    st_f2.update(cx, |s, cx| s.update_tool(|t| t.wand_flood = false, cx))
                                }),
                        ),
                );
                if !t.wand_flood {
                    bar = bar.child(divider_v()).child(brush_size());
                }
                let (st_step, st_set) = (store.clone(), store.clone());
                let (st_sm1, st_sm2) = (store.clone(), store.clone());
                bar = bar
                    .child(divider_v())
                    .child(label("Tolerance"))
                    .child(scrub_number(
                        scrub,
                        "wand-tol",
                        format!("{:.0} %", t.wand_tolerance * 100.0),
                        format!("{:.0}", t.wand_tolerance * 100.0),
                        "Drag to scrub · Click to type (%) · Intensity tolerance around clicked seed",
                        move |d, _, cx| st_step.update(cx, |s, cx| s.update_tool(|t| t.wand_tolerance = (t.wand_tolerance + d * 0.05).clamp(0.01, 1.0), cx)),
                        move |v, _, cx| st_set.update(cx, |s, cx| s.update_tool(|t| t.wand_tolerance = (v as f32 / 100.0).clamp(0.01, 1.0), cx)),
                        cx,
                    ))
                    .child(label("Smooth"))
                    .child(scrub_number(
                        scrub,
                        "wand-smooth",
                        format!("{:.0} px", t.wand_smooth),
                        format!("{:.0}", t.wand_smooth),
                        "Pre-smoothing radius (px) to eliminate speckled fluorescence holes",
                        move |d, _, cx| st_sm1.update(cx, |s, cx| s.update_tool(|t| t.wand_smooth = (t.wand_smooth + d).clamp(0.0, 8.0), cx)),
                        move |v, _, cx| st_sm2.update(cx, |s, cx| s.update_tool(|t| t.wand_smooth = (v as f32).clamp(0.0, 8.0), cx)),
                        cx,
                    ))
                    .child(divider_v())
                    .child({
                        let st_snap = store.clone();
                        Checkbox::new("wand-snap-edges")
                            .checked(t.wand_snap_edges)
                            .label("Snap to edges")
                            .tooltip("Stop selection at sharp contrast edges (Affinity / Photoshop Quick Selection). Hold Alt to erase.")
                            .on_click(move |on: &bool, _, cx| {
                                let on = *on;
                                st_snap.update(cx, |s, cx| s.update_tool(|t| t.wand_snap_edges = on, cx));
                            })
                    });
            } else {
                let st = store.clone();
                bar = bar.child(divider_v()).child(brush_size()).child(
                    Checkbox::new("brush-in-image").checked(t.brush_in_image).label("Fixed on the image").on_click(
                        move |on: &bool, _, cx| {
                            let on = *on;
                            st.update(cx, |s, cx| {
                                s.update_tool(
                                    |t| {
                                        if on {
                                            t.brush_image_px = t.brush_px as f64 / zoom;
                                        }
                                        t.brush_in_image = on;
                                    },
                                    cx,
                                )
                            });
                        },
                    ),
                );
                if t.tool == Tool::Brush {
                    let st = store.clone();
                    bar = bar.child(
                        Checkbox::new("brush-fill").checked(t.brush_fill).label("Fill when closed").on_click(
                            move |on: &bool, _, cx| {
                                let on = *on;
                                st.update(cx, |s, cx| s.update_tool(|t| t.brush_fill = on, cx));
                            },
                        ),
                    );
                }
            }
        }
        Tool::Threshold => {
            let names: Vec<SharedString> = img
                .as_ref()
                .map(|i| i.channels.iter().map(|c| SharedString::from(c.label.clone())).collect())
                .unwrap_or_default();
            let span = hist.as_ref().map_or(1.0, |h| (h.hi - h.lo).max(1e-6));
            let st_c = store.clone();
            let (st_v, st_v2) = (store.clone(), store.clone());
            let otsu = hist.as_ref().map(|h| h.otsu());
            let st_o = store.clone();
            let st_a = store.clone();
            let (st_s, st_s2) = (store.clone(), store.clone());
            let (st_m, st_m2) = (store.clone(), store.clone());
            let (st_make, st_pipe) = (store.clone(), store.clone());
            bar = bar
                .child(label("Channel"))
                .child(div().w(px(120.)).child(MenuSelect::new(
                    "thr-channel",
                    names,
                    Some(t.threshold_channel),
                    move |i, _, cx| {
                        st_c.update(cx, |s, cx| {
                            let o = s
                                .doc
                                .active_image
                                .clone()
                                .and_then(|id| s.histograms.get(&id))
                                .and_then(|h| h.get(i))
                                .map(|h| h.otsu());
                            s.update_tool(
                                |t| {
                                    t.threshold_channel = i;
                                    if let Some(o) = o {
                                        t.threshold_value = o;
                                    }
                                },
                                cx,
                            )
                        })
                    },
                )))
                .child(label("Value"))
                .child(scrub_number(
                    scrub,
                    "thr-value",
                    trim(t.threshold_value),
                    trim(t.threshold_value),
                    "Drag to scrub · Click to type exact threshold",
                    move |d, _, cx| {
                        st_v.update(cx, |s, cx| s.update_tool(|t| t.threshold_value += d * span * 0.01, cx))
                    },
                    move |v, _, cx| st_v2.update(cx, |s, cx| s.update_tool(|t| t.threshold_value = v as f32, cx)),
                    cx,
                ))
                .children(otsu.map(|o| {
                    Button::new("thr-otsu")
                        .ghost()
                        .xsmall()
                        .label("Otsu")
                        .tooltip("The Otsu threshold of the whole image (coarsest level)")
                        .on_click(move |_, _, cx| st_o.update(cx, |s, cx| s.update_tool(|t| t.threshold_value = o, cx)))
                }))
                .child(
                    Button::new("thr-above")
                        .ghost()
                        .xsmall()
                        .label(if t.threshold_above { "Above" } else { "Below" })
                        .tooltip("Keep pixels above (bright objects) or below the value")
                        .on_click(move |_, _, cx| {
                            st_a.update(cx, |s, cx| s.update_tool(|t| t.threshold_above = !t.threshold_above, cx))
                        }),
                )
                .child(divider_v())
                .child(label("Smooth"))
                .child(scrub_number(
                    scrub,
                    "thr-sigma",
                    format_length(t.threshold_sigma, um),
                    format!("{:.2}", t.threshold_sigma),
                    "Drag to scrub · Click to type (px) · [ ] or Ctrl+/-",
                    move |d, _, cx| {
                        st_s.update(cx, |s, cx| {
                            s.update_tool(
                                |t| {
                                    t.threshold_sigma = (t.threshold_sigma * if d > 0.0 { 1.2 } else { 1.0 / 1.2 })
                                        .clamp(0.0, 200.0)
                                        .max(if d > 0.0 { 0.5 } else { 0.0 })
                                },
                                cx,
                            )
                        })
                    },
                    move |v, _, cx| {
                        st_s2.update(cx, |s, cx| s.update_tool(|t| t.threshold_sigma = v.clamp(0.0, 200.0), cx))
                    },
                    cx,
                ))
                .child(label("Min"))
                .child(scrub_number(
                    scrub,
                    "thr-min",
                    format_area(t.threshold_min_area, um),
                    format!("{:.0}", t.threshold_min_area),
                    "Drag to scrub · Click to type minimum area (px²)",
                    move |d, _, cx| {
                        st_m.update(cx, |s, cx| {
                            s.update_tool(
                                |t| {
                                    t.threshold_min_area =
                                        (t.threshold_min_area * if d > 0.0 { 1.2 } else { 1.0 / 1.2 }).clamp(1.0, 1.0e9)
                                },
                                cx,
                            )
                        })
                    },
                    move |v, _, cx| {
                        st_m2.update(cx, |s, cx| s.update_tool(|t| t.threshold_min_area = v.clamp(1.0, 1.0e9), cx))
                    },
                    cx,
                ))
                .child(divider_v())
                .child(class_picker())
                .child(
                    Button::new("thr-make")
                        .primary()
                        .small()
                        .icon(Icon::new(IconName::Shapes))
                        .label("Create annotations")
                        .tooltip("Segment the whole image with these settings")
                        .on_click(move |_, _, cx| st_make.update(cx, |s, cx| s.threshold_to_annotations(cx))),
                )
                .child(
                    Button::new("thr-pipe")
                        .ghost()
                        .small()
                        .icon(Icon::new(IconName::Workflow))
                        .label("Add to pipeline")
                        .on_click(move |_, _, cx| st_pipe.update(cx, |s, cx| s.threshold_to_pipeline(cx))),
                );
        }
        Tool::Segment => {
            // The model that will run, and whether it can
            let model = s.ml.segmenter(s.prefs.ml_model.as_deref());
            let state = match (&s.ml.busy, &model) {
                (Some((what, f)), _) => {
                    format!("{what}{}", f.map_or(String::new(), |f| format!(" {:.0} %", f * 100.0)))
                }
                (None, Some((_, id, true))) => format!("Model: {id}"),
                (None, Some((_, id, false))) => format!("{id} is not installed"),
                (None, None) if !s.ml.scanned || s.ml.scanning => "Looking for model plugins…".to_string(),
                (None, None) => "No model plugin found".to_string(),
            };
            let ready = matches!(model, Some((_, _, true)));
            bar = bar
                .child(class_picker())
                .child(divider_v())
                .child(
                    div()
                        .text_sm()
                        .text_color(if ready || s.ml.busy.is_some() { color::text() } else { color::warning() })
                        .child(state),
                )
                .child(
                    Button::new("segment-models")
                        .ghost()
                        .small()
                        .icon(Icon::new(IconName::Settings))
                        .label("Models…")
                        .on_click(|_, window, cx| {
                            window.dispatch_action(
                                Box::new(kitchen_shell::RunCommand { id: "settings.models".into() }),
                                cx,
                            )
                        }),
                );
            if volume {
                let st = store.clone();
                bar = bar.child(divider_v()).child(
                    Checkbox::new("segment-through-z").checked(t.sam_through_z).label("Through z").on_click(
                        move |on: &bool, _, cx| {
                            let on = *on;
                            st.update(cx, |s, cx| s.update_tool(|t| t.sam_through_z = on, cx));
                        },
                    ),
                );
            }
        }
        Tool::Rect | Tool::Ellipse | Tool::Lasso | Tool::Point | Tool::Polygon => bar = bar.child(class_picker()),
        Tool::Ruler | Tool::Zoom | Tool::Hand | Tool::Probe => {}
        Tool::Select => {
            let st = store.clone();
            bar = bar.when(selected > 0, |b| {
                b.child(hint(format!("{selected} selected"))).child(
                    Button::new("options-delete")
                        .ghost()
                        .small()
                        .icon(Icon::new(IconName::Trash))
                        .label("Delete")
                        .on_click(move |_, _, cx| st.update(cx, |s, cx| s.delete_selection(cx))),
                )
            });
        }
        Tool::Marquee => {
            let objects = s.sel.objects.len();
            let st = store.clone();
            bar = bar.when(selected + objects > 0, |b| {
                b.child(hint(format!("{selected} shape(s), {objects} object(s)"))).when(selected > 0, |b| {
                    b.child(
                        Button::new("options-delete")
                            .ghost()
                            .small()
                            .icon(Icon::new(IconName::Trash))
                            .label("Delete")
                            .on_click(move |_, _, cx| st.update(cx, |s, cx| s.delete_selection(cx))),
                    )
                })
            });
        }
    }
    let (c1, c2) = (canvas.clone(), canvas.clone());
    let (st_r, st_v) = (store.clone(), store.clone());
    // Each tool shows its own hint above; then what the caller puts on the right (Overlays)
    let _ = (st_r, st_v, c1, c2);
    bar.child(div().flex_1().min_w_0()).child(trailing)
}

/// The Overlays popover (the reference viewer's toggles, in one place): annotations, their fill
/// and names, the pipeline's results, the crosshair, the rulers, and the annotations' opacity.
/// The overlays as buttons on the options bar (what is drawn over the image, and how opaque),
/// always in reach: the first one switches between the overlays shared by every view and the
/// focused view's own.
pub fn overlay_toggles(store: &Entity<Store>, canvas: &Entity<ImageCanvas>, cx: &App) -> impl IntoElement + use<> {
    let own = canvas.read(cx).overlays;
    let shared = store.read(cx).tool.overlays();
    let o = own.unwrap_or(shared);
    let toggle = |id: &'static str,
                  icon: IconName,
                  tip: &'static str,
                  on: bool,
                  f: fn(&mut lucem_app_viewmodels::ui::tool::Overlays)| {
        let cv = canvas.clone();
        Button::new(id)
            .ghost()
            .small()
            .icon(Icon::new(icon))
            .selected(on)
            .tooltip(tip)
            .on_click(move |_, _, cx| cv.update(cx, |c, cx| c.toggle_overlay(f, cx)))
    };
    let scope = {
        let cv = canvas.clone();
        Button::new("ov-scope")
            .ghost()
            .small()
            .icon(Icon::new(if own.is_some() { IconName::Unlink } else { IconName::Link }))
            .selected(own.is_some())
            .tooltip(if own.is_some() {
                "This view has its own overlays (click: follow the shared ones)"
            } else {
                "Overlays shared by every view (click: this view only)"
            })
            .on_click(move |_, _, cx| {
                cv.update(cx, |c, cx| {
                    c.overlays = if c.overlays.is_some() { None } else { Some(shared) };
                    cx.notify();
                })
            })
    };
    let cv = canvas.clone();
    let opacity = crate::ui::widgets::slider(
        "ov-opacity",
        o.opacity,
        (0.0, 1.0),
        |v| format!("{:.0} %", v * 100.0),
        move |v, _, _, cx| cv.update(cx, |c, cx| c.toggle_overlay(move |o| o.opacity = v, cx)),
    );
    h_flex()
        .flex_none()
        .flex_wrap()
        .gap_x(px(2.))
        .gap_y(px(theme::XS))
        .items_center()
        .child(scope)
        .child(divider_v())
        .child(toggle("ov-annotations", IconName::Shapes, "Shapes (A)", o.annotations, |o| {
            o.annotations = !o.annotations
        }))
        .child(toggle("ov-fill", IconName::PaintBucket, "Fill regions (Shift+F)", o.fill, |o| o.fill = !o.fill))
        .child(toggle("ov-names", IconName::Type, "Names (Shift+N)", o.names, |o| o.names = !o.names))
        .child(toggle("ov-results", IconName::ChartColumn, "Pipeline results", o.results, |o| o.results = !o.results))
        .child(toggle("ov-crosshair", IconName::Crosshair, "Crosshair (3D cursor)", o.crosshair, |o| {
            o.crosshair = !o.crosshair
        }))
        .child(toggle("ov-rulers", IconName::Ruler, "Rulers (Ctrl+R)", o.rulers, |o| o.rulers = !o.rulers))
        .child(divider_v())
        .child(
            div()
                .flex_none()
                .text_xs()
                .text_color(color::text_muted())
                .pl(px(theme::XS))
                .pr(px(theme::XS))
                .child("Opacity"),
        )
        .child(div().flex_none().w(px(124.)).child(opacity))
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
