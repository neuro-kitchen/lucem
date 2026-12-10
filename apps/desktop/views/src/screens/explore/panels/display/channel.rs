//! A channel's editor: colour, range, gamma, its histogram's markers and presets.

#[allow(unused_imports)]
use super::*;

impl DisplayPanel {
    // ------------------------------------------------------------------------
    // The editors
    // ------------------------------------------------------------------------

    pub(super) fn channel_editor(&mut self, c: usize, cx: &mut Context<Self>) -> AnyElement {
        let s = self.store.read(cx);
        let Some(img) = s.doc.active().cloned() else { return div().into_any_element() };
        let Some(ch) = img.channels.get(c).cloned() else { return hint("That channel is gone.") };
        let hist = s.histograms.get(&img.id).and_then(|h| h.get(c).cloned());
        let py = s.pyramids.get(&img.id).cloned();
        let (steps, view) = chain_of(s, &img.id, c);
        let view_style = view.as_ref().and_then(|v| match s.doc.graph.node(v).map(|n| &n.kind) {
            Some(NodeKind::View { name, style }) => Some((name.clone(), style.clone())),
            _ => None,
        });
        let step_rows: Vec<(String, String, String, IconName, bool)> = steps
            .iter()
            .filter_map(|id| {
                let n = s.doc.graph.node(id)?;
                Some(match &n.kind {
                    NodeKind::Op { op, enabled } => {
                        (id.clone(), op.title().to_string(), summary(op), family_icon(op.family()), *enabled)
                    }
                    NodeKind::Script { path, .. } => (
                        id.clone(),
                        std::path::Path::new(path)
                            .file_name()
                            .map_or(path.clone(), |f| f.to_string_lossy().into_owned()),
                        "script".into(),
                        IconName::SquareTerminal,
                        true,
                    ),
                    NodeKind::Model { model, enabled, .. } => {
                        (id.clone(), model.clone(), "model".into(), IconName::BrainCircuit, *enabled)
                    }
                    _ => return None,
                })
            })
            .collect();
        let selected_steps: Vec<String> = s.sel.layers.clone();
        while self.bounds.len() <= c {
            self.bounds.push(Rc::new(Cell::new(Bounds::default())));
        }
        let range = self.range(c, cx);
        let (store, id) = (self.store.clone(), img.id.clone());
        let auto = {
            let (store, id, ch, py) = (store.clone(), id.clone(), ch.clone(), py.clone());
            move |_: &gpui_kit::ClickEvent, _: &mut Window, cx: &mut gpui_kit::App| {
                let Some(py) = &py else { return };
                if let Ok((lo, hi)) = py.auto_window(c, 0.001, 0.998) {
                    let d = ChannelDoc { min: lo, max: hi.max(lo + 1e-6), ..ch.clone() };
                    let id = id.clone();
                    store.update(cx, |s, cx| {
                        let _ = s.execute(Command::SetChannel { image: id, channel: c, display: d }, cx);
                    });
                }
            }
        };
        let key = format!("channel:{c}");
        // The Colour page shows the wheel (made for this channel when it is not)
        if self.page == ChannelPage::Colour && !self.wheel.as_ref().is_some_and(|(k, _, _)| *k == key) {
            self.toggle_wheel(key.clone(), ch.color, cx);
        }
        let wheel_open = self.wheel.as_ref().filter(|(k, _, _)| *k == key).map(|(_, e, _)| e.clone());
        if let Some(w) = &wheel_open {
            let rgb = ch.color;
            w.update(cx, |w, cx| w.set(rgb, cx));
        }
        let page = self.page;
        let hex = format!("#{:02X}{:02X}{:02X}", ch.color[0], ch.color[1], ch.color[2]);
        // Clean channel header: colour dot + name + muted hex (visibility lives in the Layers tree)
        let head = h_flex()
            .gap(px(theme::SM))
            .items_center()
            .child(div().flex_none().size(px(10.)).rounded_full().bg(theme::rgb8(ch.color)))
            .child(
                div().flex_1().min_w_0().truncate().text_sm().font_weight(FontWeight::SEMIBOLD).child(ch.label.clone()),
            )
            .child(div().flex_none().text_xs().font_family("monospace").text_color(color::text_muted()).child(hex));
        let me = cx.entity().downgrade();
        let tabs = page_tabs(
            "ch-page",
            vec![(ChannelPage::Colour, "Colour".into()), (ChannelPage::Levels, "Levels".into())],
            page,
            move |p, cx| {
                let _ = me.update(cx, |this, cx| {
                    this.page = p;
                    cx.notify();
                });
            },
        );
        // Colour: the wheel
        let colour =
            v_flex().gap(px(theme::SM)).children(wheel_open.map(|w| h_flex().w_full().justify_center().child(w)));
        // Levels: Log/Lin toggle + Auto, upgraded histogram with gamma curve & handles, scrubbable black/white, gamma slider
        let hist_log = self.hist_log;
        let span = (range.1 - range.0).max(1e-6);
        let (st_lo, id_lo, ch_lo) = (store.clone(), id.clone(), ch.clone());
        let (st_hi, id_hi, ch_hi) = (store.clone(), id.clone(), ch.clone());
        let levels = v_flex()
            .gap(px(theme::SM))
            .child(
                h_flex()
                    .gap(px(theme::XS))
                    .items_center()
                    .child(
                        Button::new(SharedString::from(format!("ch-hist-scale-{c}")))
                            .ghost()
                            .xsmall()
                            .label(if hist_log { "Log" } else { "Lin" })
                            .tooltip("Toggle logarithmic / linear histogram count scale")
                            .on_click(cx.listener(|this, _, _, cx| {
                                this.hist_log = !this.hist_log;
                                cx.notify();
                            })),
                    )
                    .child(div().flex_1())
                    .child(
                        Button::new(SharedString::from(format!("ch-auto-{c}")))
                            .ghost()
                            .xsmall()
                            .label("Auto")
                            .tooltip("Black and white points from the 0.1–99.8 % percentiles")
                            .on_click(auto),
                    ),
            )
            .child(self.histogram(c, hist, &ch, range, cx))
            .child(
                h_flex()
                    .items_center()
                    .text_xs()
                    .text_color(color::text_muted())
                    .child(div().pr(px(2.)).child("Black"))
                    .child(scrub_label(format!("ch-black-{c}"), trim(ch.min), move |d, _, cx| {
                        let mut doc = ch_lo.clone();
                        doc.min = (doc.min + d * span * 0.01).clamp(range.0, doc.max - 1e-6);
                        let id = id_lo.clone();
                        st_lo.update(cx, |s, cx| {
                            let _ = s.execute(Command::SetChannel { image: id, channel: c, display: doc }, cx);
                        });
                    }))
                    .child(div().flex_1())
                    .child(div().pr(px(2.)).child("White"))
                    .child(scrub_label(format!("ch-white-{c}"), trim(ch.max), move |d, _, cx| {
                        let mut doc = ch_hi.clone();
                        doc.max = (doc.max + d * span * 0.01).clamp(doc.min + 1e-6, range.1);
                        let id = id_hi.clone();
                        st_hi.update(cx, |s, cx| {
                            let _ = s.execute(Command::SetChannel { image: id, channel: c, display: doc }, cx);
                        });
                    })),
            )
            .child(row("Gamma", {
                let (store, id, ch) = (store.clone(), id.clone(), ch.clone());
                slider(
                    format!("ch-gamma-{c}"),
                    ch.gamma,
                    (0.2, 3.0),
                    |v| format!("{v:.2}"),
                    move |v, done, _, cx| {
                        let d = ChannelDoc { gamma: v, ..ch.clone() };
                        let id = id.clone();
                        store.update(cx, |s, cx| {
                            s.set_channel_live(&id, c, d, cx);
                            if done {
                                s.commit_live(cx);
                            }
                        });
                    },
                )
            }));
        // M3 Expressive Split Button: left half opens the non-blocking Visual Strip in 1 click,
        // right chevron opens the categorized op menu for power users.
        let (st_add, img_add, view_add) = (store.clone(), img.id.clone(), view.clone());
        let menu_chevron = Button::new("proc-add")
            .ghost()
            .xsmall()
            .icon(Icon::new(IconName::ChevronDown))
            .tooltip("Browse all operations by category")
            .dropdown_menu(move |menu: PopupMenu, window, cx| {
                let mut m = menu;
                for cat in operations() {
                    let (st, image, view) = (st_add.clone(), img_add.clone(), view_add.clone());
                    let items: Vec<_> = cat
                        .items
                        .into_iter()
                        .filter_map(|it| match it.template {
                            Template::Op(op) => Some((it.label, op)),
                            _ => None,
                        })
                        .collect();
                    if items.is_empty() {
                        continue;
                    }
                    let icon = cat.icon;
                    m = m.submenu(cat.name, window, cx, move |mut sub, _, _| {
                        for (label, op) in &items {
                            let (st, image, view, op_click, op_hov) =
                                (st.clone(), image.clone(), view.clone(), op.clone(), op.clone());
                            let st_menu = st.clone();
                            sub = sub.item(crate::ui::op_gallery::op_menu_item(
                                format!("disp-op-{}", op_hov.tag()),
                                label.clone(),
                                icon,
                                op_hov,
                                st_menu,
                                move |_, cx| {
                                    let (op, image, view) = (op_click.clone(), image.clone(), view.clone());
                                    st.update(cx, |s, cx| {
                                        let title = op.title();
                                        if s.execute(Command::ApplyOp { op, view, image, channel: c }, cx).is_ok() {
                                            s.set_status(format!("{title} added to this channel's processing"), cx);
                                        }
                                    });
                                },
                            ));
                        }
                        sub
                    });
                }
                m
            });
        let st_gal = store.clone();
        let split_add = h_flex()
            .items_center()
            .rounded(px(999.))
            .border_1()
            .border_color(color::border())
            .bg(color::control())
            .overflow_hidden()
            .child(
                Button::new("proc-gallery")
                    .ghost()
                    .xsmall()
                    .icon(Icon::new(IconName::Sparkles))
                    .label("Visual strip")
                    .tooltip("Open the live non-blocking Visual Effect Strip over the canvas")
                    .on_click(move |_, _, cx| {
                        st_gal.update(cx, |_, cx| cx.emit(crate::data::store::AppEvent::OpenOpGallery))
                    }),
            )
            .child(div().w(px(1.)).h(px(14.)).bg(color::border()))
            .child(menu_chevron);
        let proc_bar = h_flex().gap(px(theme::XS)).child(split_add).child(div().flex_1()).children(
            view_style.clone().zip(view.clone()).map(|((name, style), vid)| {
                let (a, b) = (store.clone(), store.clone());
                let (n1, n2, s1, s2, v1, v2) = (name.clone(), name, style.clone(), style.clone(), vid.clone(), vid);
                h_flex()
                    .gap(px(2.))
                    .p(px(2.))
                    .rounded(px(6.))
                    .bg(color::control())
                    .child(
                        Button::new("proc-processed")
                            .ghost()
                            .xsmall()
                            .label("Processed")
                            .selected(style.visible)
                            .on_click(move |_, _, cx| {
                                let style = ViewStyle { visible: true, ..s1.clone() };
                                let (id, name) = (v1.clone(), n1.clone());
                                a.update(cx, |s, cx| {
                                    let _ = s.execute(Command::SetView { id, name, style }, cx);
                                });
                            }),
                    )
                    .child(Button::new("proc-raw").ghost().xsmall().label("Raw").selected(!style.visible).on_click(
                        move |_, _, cx| {
                            let style = ViewStyle { visible: false, ..s2.clone() };
                            let (id, name) = (v2.clone(), n2.clone());
                            b.update(cx, |s, cx| {
                                let _ = s.execute(Command::SetView { id, name, style }, cx);
                            });
                        },
                    ))
            }),
        );
        // M3 Expressive "What's next?" tonal card with hover Before <-> After live preview
        let last_op = {
            let s = self.store.read(cx);
            steps.last().and_then(|sid| match s.doc.graph.node(sid).map(|n| &n.kind) {
                Some(NodeKind::Op { op, .. }) => Some(op.clone()),
                _ => None,
            })
        };
        let prompt = match &last_op {
            Some(op) => op.next_step_prompt(),
            None => "Start enhancing this channel?",
        };
        let suggested_tags: &[&str] = match &last_op {
            Some(op) => op.next_steps(),
            None => &["rolling_ball", "gaussian_blur", "li_threshold"],
        };
        let next_chips: Vec<AnyElement> = suggested_tags
            .iter()
            .filter_map(|tag| lucem_operations::Op::by_tag(tag))
            .take(3)
            .map(|op| {
                let (st, st_hov, img_id, vw) = (store.clone(), store.clone(), img.id.clone(), view.clone());
                let title = op.title();
                let op_hov = op.clone();
                let op_click = op.clone();
                h_flex()
                    .id(SharedString::from(format!("next-chip-{}", op.tag())))
                    .px(px(10.))
                    .h(px(24.))
                    .gap(px(4.))
                    .items_center()
                    .rounded(px(999.))
                    .border_1()
                    .border_color(color::border())
                    .bg(color::panel())
                    .hover(|d| d.bg(color::raised()))
                    .cursor_pointer()
                    .text_xs()
                    .text_color(color::text())
                    .child(Icon::new(IconName::Plus).xsmall().text_color(color::accent_mark()))
                    .child(title)
                    .on_hover(move |enter, _, cx| {
                        let op = (*enter).then(|| op_hov.clone());
                        st_hov.update(cx, |s, cx| s.set_hovered_op(op, cx));
                    })
                    .on_click(move |_, _, cx| {
                        let (op, image, view) = (op_click.clone(), img_id.clone(), vw.clone());
                        st.update(cx, |s, cx| {
                            s.set_hovered_op(None, cx);
                            if s.execute(Command::ApplyOp { op, view, image, channel: c }, cx).is_ok() {
                                s.set_status(format!("{title} added"), cx);
                            }
                        });
                    })
                    .into_any_element()
            })
            .collect();
        let next_row = (!next_chips.is_empty()).then(|| {
            v_flex()
                .p(px(theme::SM))
                .gap(px(6.))
                .rounded(px(12.))
                .bg(color::control())
                .child(
                    h_flex()
                        .gap(px(6.))
                        .items_center()
                        .child(Icon::new(IconName::Sparkles).xsmall().text_color(color::accent_mark()))
                        .child(div().text_xs().font_weight(FontWeight::MEDIUM).text_color(color::text()).child(prompt)),
                )
                .child(h_flex().flex_wrap().gap(px(6.)).children(next_chips))
        });
        let _ = (&step_rows, &selected_steps);
        let body = match page {
            ChannelPage::Colour => colour.into_any_element(),
            ChannelPage::Levels => levels.into_any_element(),
        };
        v_flex()
            .gap(px(theme::SM))
            .child(head)
            .child(tabs)
            .child(body)
            .child(proc_bar)
            .children(next_row)
            .into_any_element()
    }
}
