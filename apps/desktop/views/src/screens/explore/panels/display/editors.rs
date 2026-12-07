//! The other editors the panel shows: a class's, a view's, a step's, and the starter cards.

#[allow(unused_imports)]
use super::*;

impl DisplayPanel {
    pub(super) fn class_editor(&mut self, name: &str, cx: &mut Context<Self>) -> AnyElement {
        let s = self.store.read(cx);
        let Some(class) = s.doc.class(name).cloned() else { return hint("That class is gone.") };
        let count = s.doc.annotations.iter().filter(|a| a.class == class.name).count();
        let drawing = s.tool.class == class.name;
        let fill_on = s.tool.fill_annotations;
        let store = self.store.clone();
        let key = format!("class:{}", class.name);
        let wheel_open = self.wheel.as_ref().filter(|(k, _, _)| *k == key).map(|(_, e, _)| e.clone());
        let (wk, rgb) = (key.clone(), class.color);
        let st_pre = store.clone();
        let cls_pre = class.clone();
        let presets = h_flex()
            .w_full()
            .gap(px(theme::XS))
            .child(preset_row("class-preset", &CLASS_COLORS, class.color, move |rgb, cx| {
                let class = ClassDoc { color: rgb, ..cls_pre.clone() };
                st_pre.update(cx, |s, cx| {
                    let _ = s.execute(Command::SetClass { class }, cx);
                });
            }))
            .child(
                Button::new("class-custom")
                    .ghost()
                    .xsmall()
                    .icon(Icon::new(IconName::Palette))
                    .tooltip("Any colour")
                    .selected(wheel_open.is_some())
                    .on_click(cx.listener(move |this, _, _, cx| this.toggle_wheel(wk.clone(), rgb, cx))),
            );
        let opacity_key = format!("{key}/opacity");
        let shown = self.shown(&opacity_key, class.opacity);
        let (st_op, cls_op, me) = (store.clone(), class.clone(), cx.entity().downgrade());
        let (st_vis, cls_vis, st_draw, name_draw, st_fill) =
            (store.clone(), class.clone(), store.clone(), class.name.clone(), store);
        v_flex()
            .gap(px(theme::MD))
            .child(
                h_flex()
                    .gap(px(theme::SM))
                    .child(Checkbox::new("class-visible").checked(class.visible).tooltip("Shown").on_click(
                        move |on: &bool, _, cx| {
                            let class = ClassDoc { visible: *on, ..cls_vis.clone() };
                            st_vis.update(cx, |s, cx| {
                                let _ = s.execute(Command::SetClass { class }, cx);
                            });
                        },
                    ))
                    .child(swatch(class.color, 20.))
                    .child(
                        div().flex_1().min_w_0().text_sm().font_weight(FontWeight::SEMIBOLD).child(class.name.clone()),
                    )
                    .child(div().text_xs().text_color(color::text_muted()).child(format!("{count} shape(s)"))),
            )
            .child(presets)
            .children(wheel_open.map(|w| h_flex().w_full().justify_center().child(w)))
            .child(row(
                "Opacity",
                slider(
                    opacity_key.clone(),
                    shown,
                    (0.0, 1.0),
                    |v| format!("{:.0} %", v * 100.0),
                    move |v, done, _, cx| {
                        let ok = opacity_key.clone();
                        let _ = me.update(cx, |p, cx| {
                            p.sliding = (!done).then_some((ok, v));
                            cx.notify();
                        });
                        if done {
                            let class = ClassDoc { opacity: v, ..cls_op.clone() };
                            st_op.update(cx, |s, cx| {
                                let _ = s.execute(Command::SetClass { class }, cx);
                            });
                        }
                    },
                ),
            ))
            .child(
                h_flex()
                    .gap(px(theme::SM))
                    .child(Checkbox::new("class-fill").checked(fill_on).label("Fill regions").on_click(
                        move |_, _, cx| {
                            st_fill.update(cx, |s, cx| s.update_tool(|t| t.fill_annotations = !t.fill_annotations, cx))
                        },
                    ))
                    .child(div().flex_1())
                    .child(
                        Button::new("class-draw")
                            .small()
                            .when(drawing, |b| b.ghost())
                            .when(!drawing, |b| b.outline())
                            .icon(Icon::new(IconName::Pencil))
                            .label(if drawing { "Drawing with it" } else { "Draw with it" })
                            .disabled(drawing)
                            .on_click(move |_, _, cx| {
                                let n = name_draw.clone();
                                st_draw.update(cx, |s, cx| s.update_tool(|t| t.class = n, cx));
                            }),
                    ),
            )
            .into_any_element()
    }

    pub(super) fn view_editor(&mut self, id: &str, cx: &mut Context<Self>) -> AnyElement {
        let s = self.store.read(cx);
        let Some(NodeKind::View { name, style }) = s.doc.graph.node(id).map(|n| n.kind.clone()) else {
            return hint("That result is gone.");
        };
        let port = s.doc.graph.input(id, 0).and_then(|i| s.doc.graph.node(i)).and_then(|n| n.kind.output());
        let store = self.store.clone();
        let set = {
            let (store, id, name, style) = (store.clone(), id.to_string(), name.clone(), style.clone());
            Rc::new(move |f: &dyn Fn(&mut ViewStyle), cx: &mut gpui_kit::App| {
                let mut st = style.clone();
                f(&mut st);
                let (id, name) = (id.clone(), name.clone());
                store.update(cx, |s, cx| {
                    let _ = s.execute(Command::SetView { id, name, style: st }, cx);
                });
            })
        };
        let colours: AnyElement = match port {
            Some(PortType::Mask) => {
                let mut row_ = h_flex().flex_wrap().gap(px(theme::XS));
                for (cname, rgb) in CLASS_COLORS {
                    let set = set.clone();
                    row_ = row_.child(
                        div()
                            .id(SharedString::from(format!("view-color-{cname}")))
                            .cursor_pointer()
                            .rounded(px(4.))
                            .p(px(2.))
                            .when(style.color == rgb, |d| d.border_1().border_color(color::accent_hover()))
                            .child(swatch(rgb, 18.))
                            .on_click(move |_, _, cx| set(&move |st: &mut ViewStyle| st.color = rgb, cx)),
                    );
                }
                row_.into_any_element()
            }
            Some(PortType::Image) => {
                let mut chips = h_flex().flex_wrap().gap(px(theme::XS));
                for m in COLORMAPS {
                    let set = set.clone();
                    let lut = crate::data::results::lut(m);
                    // A strip of the map, then its name
                    let strip = h_flex().w(px(48.)).h(px(10.)).rounded(px(2.)).overflow_hidden().children((0..12).map(
                        move |i| {
                            let [r, g, b] = lut.sample_rgb(i as f32 / 11.0);
                            div().flex_1().h_full().bg(theme::rgb8([r, g, b]))
                        },
                    ));
                    chips = chips.child(
                        v_flex()
                            .id(SharedString::from(format!("view-lut-{m}")))
                            .gap(px(2.))
                            .p(px(4.))
                            .rounded(px(4.))
                            .cursor_pointer()
                            .when(style.colormap == m, |d| d.bg(color::accent().opacity(0.3)))
                            .when(style.colormap != m, |d| d.hover(|d| d.bg(color::control())))
                            .child(strip)
                            .child(div().text_xs().child(m))
                            .on_click(move |_, _, cx| set(&move |st: &mut ViewStyle| st.colormap = m.to_string(), cx)),
                    );
                }
                chips.into_any_element()
            }
            _ => div()
                .text_xs()
                .text_color(color::text_muted())
                .child("Labels: each object in its own colour.")
                .into_any_element(),
        };
        let key = format!("view:{id}/opacity");
        let shown = self.shown(&key, style.opacity);
        let me = cx.entity().downgrade();
        let set_op = set.clone();
        let set_vis = set;
        v_flex()
            .gap(px(theme::MD))
            .child(
                h_flex()
                    .gap(px(theme::SM))
                    .child(
                        Checkbox::new("view-visible").checked(style.visible).tooltip("Drawn over the image").on_click(
                            move |on: &bool, _, cx| {
                                let on = *on;
                                set_vis(&move |st: &mut ViewStyle| st.visible = on, cx)
                            },
                        ),
                    )
                    .child(div().flex_1().min_w_0().text_sm().font_weight(FontWeight::SEMIBOLD).child(name))
                    .child(div().text_xs().text_color(color::text_muted()).child(port.map_or("—", PortType::name))),
            )
            .child(colours)
            .child(row(
                "Opacity",
                slider(
                    key.clone(),
                    shown,
                    (0.0, 1.0),
                    |v| format!("{:.0} %", v * 100.0),
                    move |v, done, _, cx| {
                        let k = key.clone();
                        let _ = me.update(cx, |p, cx| {
                            p.sliding = (!done).then_some((k, v));
                            cx.notify();
                        });
                        if done {
                            set_op(&move |st: &mut ViewStyle| st.opacity = v, cx);
                        }
                    },
                ),
            ))
            .into_any_element()
    }

    pub(super) fn step_editor(&mut self, id: &str, window: &mut Window, cx: &mut Context<Self>) -> AnyElement {
        let s = self.store.read(cx);
        let Some(node) = s.doc.graph.node(id).cloned() else { return hint("That step is gone.") };
        let store = self.store.clone();
        match &node.kind {
            NodeKind::Op { op, enabled } => {
                let commit: Commit = {
                    let (store, id) = (store.clone(), id.to_string());
                    Rc::new(move |op, cx| {
                        store
                            .update(cx, |s, cx| s.execute(Command::SetOp { id: id.clone(), op }, cx))
                            .map(|_| ())
                            .map_err(|e| e.to_string())
                    })
                };
                self.params.update(cx, |p, cx| p.set_op(id, op, commit, window, cx));
                let (st, id2, on) = (store, id.to_string(), *enabled);
                let docs_url = op.docs_url();
                let desc = op.description();
                v_flex()
                    .gap(px(theme::SM))
                    .child(
                        h_flex()
                            .gap(px(theme::SM))
                            .items_center()
                            .child(Icon::new(family_icon(op.family())).small())
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_sm()
                                    .font_weight(FontWeight::SEMIBOLD)
                                    .child(op.title()),
                            )
                            .child(
                                Button::new("step-docs")
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(IconName::ExternalLink))
                                    .label("Docs")
                                    .tooltip(format!("Open GPU kernel source ({})", op.source_rel_path()))
                                    .on_click(move |_, _, cx| cx.open_url(&docs_url)),
                            ),
                    )
                    .child(div().text_xs().text_color(color::text_muted()).child(desc))
                    .child(Checkbox::new("step-on").checked(on).label("On (off: passes its input through)").on_click(
                        move |v: &bool, _, cx| {
                            let (id, enabled) = (id2.clone(), *v);
                            st.update(cx, |s, cx| {
                                let _ = s.execute(Command::EnableNode { id, enabled }, cx);
                            });
                        },
                    ))
                    .child(self.params.clone())
                    .into_any_element()
            }
            _ => {
                let st = store;
                v_flex()
                    .gap(px(theme::SM))
                    .child(div().text_sm().font_weight(FontWeight::SEMIBOLD).child(id.to_string()))
                    .child(
                        Button::new("step-open-pipeline")
                            .outline()
                            .small()
                            .icon(Icon::new(IconName::Workflow))
                            .label("Edit in Pipeline")
                            .on_click(move |_, _, cx| {
                                st.update(cx, |s, cx| {
                                    s.set_workspace(crate::navigation::route::Workspace::Pipeline, cx)
                                })
                            }),
                    )
                    .into_any_element()
            }
        }
    }
    /// Goal-first contextual quick actions when an image is open and no layer is selected yet.
    pub(super) fn starter_cards(&self, cx: &mut Context<Self>) -> AnyElement {
        if self.starters_dismissed {
            return hint("Select a channel, shape class, result, or step below to edit it here.");
        }
        let s = self.store.read(cx);
        let Some(img) = s.doc.active().cloned() else {
            return hint("Open an image to start.");
        };
        let is_volume = s.active_pyramid().is_some_and(|p| p.is_volume());
        let store = self.store.clone();
        let img_id = img.id.clone();
        let apply =
            |id: &'static str, icon: IconName, title: &'static str, sub: &'static str, op: lucem_operations::Op| {
                let (st, img_id) = (store.clone(), img_id.clone());
                Button::new(id)
                    .ghost()
                    .small()
                    .w_full()
                    .justify_start()
                    .icon(Icon::new(icon))
                    .label(title)
                    .tooltip(sub)
                    .on_click(move |_, _, cx| {
                        let (op, image) = (op.clone(), img_id.clone());
                        st.update(cx, |s, cx| {
                            let (_, view) = s.doc.graph.channel_chain(&image, 0);
                            let name = op.title();
                            if s.execute(Command::ApplyOp { op, view, image, channel: 0 }, cx).is_ok() {
                                s.select_layer("channel:0".into(), false, cx);
                                s.set_status(format!("{name} applied to channel 0"), cx);
                            }
                        });
                    })
                    .into_any_element()
            };
        let mut actions: Vec<AnyElement> = Vec::new();
        if is_volume {
            let st_vol = store.clone();
            actions.push(
                Button::new("starter-3d")
                    .ghost()
                    .small()
                    .w_full()
                    .justify_start()
                    .icon(Icon::new(IconName::Box))
                    .label("Open 3D Volume View")
                    .tooltip("Inspect this 3D stack with clipping planes and depth-cued MIP")
                    .on_click(move |_, _, cx| {
                        st_vol.update(cx, |s, cx| {
                            s.request_view(
                                crate::data::store::ViewRequest::Add(crate::data::store::ViewKind::Volume),
                                cx,
                            )
                        });
                    })
                    .into_any_element(),
            );
            actions.push(apply(
                "starter-frangi",
                IconName::SlidersHorizontal,
                "Enhance vessels / neurites",
                "Frangi multi-scale ridge filter on channel 0",
                lucem_operations::Op::Frangi { sigma_min: 1.0, sigma_max: 5.0, black_ridges: false },
            ));
        } else {
            actions.push(apply(
                "starter-bg",
                IconName::Sparkles,
                "Subtract background",
                "Rolling ball illumination correction on channel 0",
                lucem_operations::Op::RollingBall { radius: 25.0 },
            ));
            actions.push(apply(
                "starter-li",
                IconName::Contrast,
                "Auto-threshold nuclei",
                "Li minimum cross-entropy segmentation on channel 0",
                lucem_operations::Op::LiThreshold { bins: 256 },
            ));
        }
        actions.push(apply(
            "starter-blur",
            IconName::SlidersHorizontal,
            "Denoise & smooth",
            "Gaussian blur (sigma 2) on channel 0",
            lucem_operations::Op::GaussianBlur { sigma: 2.0 },
        ));
        v_flex()
            .gap(px(theme::XS))
            .child(
                h_flex()
                    .items_center()
                    .child(
                        div()
                            .flex_1()
                            .text_xs()
                            .font_weight(FontWeight::SEMIBOLD)
                            .text_color(color::text_muted())
                            .child("QUICK START"),
                    )
                    .child(
                        Button::new("starter-dismiss")
                            .ghost()
                            .xsmall()
                            .icon(Icon::new(IconName::Close))
                            .tooltip("Dismiss quick start")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.starters_dismissed = true;
                                cx.notify();
                            })),
                    ),
            )
            .children(actions)
            .child(
                div()
                    .pt(px(2.))
                    .text_xs()
                    .text_color(color::text_muted())
                    .child("Or pick a channel below, or press F3 to search 52 GPU ops."),
            )
            .into_any_element()
    }
}
