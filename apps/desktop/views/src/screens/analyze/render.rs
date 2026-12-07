//! Drawing Analyze: the options bar, the hierarchy, the dock and the side pane.

#[allow(unused_imports)]
use super::*;

impl Render for AnalyzeView {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        // A project brought its own views; otherwise the views, when changed, are saved
        let (rev, saved) = (self.store.read(cx).layout_rev, self.store.read(cx).layout.analyze.clone());
        if rev != self.layout_seen {
            self.layout_seen = rev;
            self.layout_saved = Some(saved.clone());
            self.restore_layout(saved, window, cx);
        }
        let now = self.layout();
        if self.layout_saved.as_ref() != Some(&now) {
            self.layout_saved = Some(now.clone());
            self.store.update(cx, |s, _| s.set_layout(|l| l.analyze = now));
        }
        let s = self.store.read(cx);
        if s.doc.images.is_empty() {
            return div()
                .size_full()
                .child(EmptyState::new(
                    IconName::Table2,
                    "Nothing to measure yet",
                    "Open an image, draw annotations or add a Measure operation: their tables show here.",
                ))
                .into_any_element();
        }
        // Tabs: annotations, then each view with a table
        let tables: Vec<(String, String)> = s
            .doc
            .graph
            .views()
            .filter(|v| s.analysis.as_ref().is_some_and(|a| a.tables.contains_key(&v.id)))
            .map(|v| {
                (
                    v.id.clone(),
                    match &v.kind {
                        NodeKind::View { name, .. } => name.clone(),
                        _ => v.id.clone(),
                    },
                )
            })
            .collect();
        let img_now = s.doc.active_image.clone().unwrap_or_default();
        let n_cells = s.objects.cells.get(&img_now).map_or(0, |v| v.len());
        let n_tiles = s.objects.tiles.get(&img_now).map_or(0, |v| v.len());
        let valid = |t: &String| {
            (t == CELLS && n_cells > 0) || (t == TILES && n_tiles > 0) || tables.iter().any(|(id, _)| id == t)
        };
        if self.tab.as_ref().is_some_and(|t| !valid(t)) {
            self.tab = None;
        }
        let me = cx.entity().downgrade();
        let tab_button = |id: SharedString, icon: IconName, label: String, on: bool, tab: Option<String>| {
            let me = me.clone();
            Button::new(id).ghost().small().icon(icon).label(label).selected(on).on_click(move |_, _, cx| {
                let tab = tab.clone();
                let _ = me.update(cx, |a, cx| {
                    a.tab = tab;
                    a.show_result = false;
                    a.grid.update(cx, |g, cx| g.set_sort(None, cx));
                    cx.notify();
                });
            })
        };
        let mut tabs = h_flex().gap(px(2.)).child(tab_button(
            "analyze-tab-annotations".into(),
            IconName::Shapes,
            "Regions and shapes".into(),
            self.tab.is_none() && !self.show_result,
            None,
        ));
        if n_cells > 0 {
            tabs = tabs.child(tab_button(
                "analyze-tab-cells".into(),
                IconName::Sparkles,
                format!("Cells · {}", group_digits(n_cells)),
                self.tab.as_deref() == Some(CELLS) && !self.show_result,
                Some(CELLS.to_string()),
            ));
        }
        if n_tiles > 0 {
            tabs = tabs.child(tab_button(
                "analyze-tab-tiles".into(),
                IconName::Grid3x3,
                format!("Tiles · {}", group_digits(n_tiles)),
                self.tab.as_deref() == Some(TILES) && !self.show_result,
                Some(TILES.to_string()),
            ));
        }
        for (id, name) in &tables {
            tabs = tabs.child(tab_button(
                SharedString::from(format!("analyze-tab-{id}")),
                IconName::Grid2x2,
                name.clone(),
                self.tab.as_deref() == Some(id.as_str()) && !self.show_result,
                Some(id.clone()),
            ));
        }
        for name in &self.server_tables {
            let id = format!("{SERVER}{name}");
            tabs = tabs.child(tab_button(
                SharedString::from(format!("analyze-tab-{id}")),
                IconName::Server,
                name.clone(),
                self.tab.as_deref() == Some(id.as_str()) && !self.show_result,
                Some(id.clone()),
            ));
        }
        if self.result.is_some() {
            let me = me.clone();
            let n = self.steps.len();
            tabs = tabs.child(
                Button::new("analyze-tab-result")
                    .ghost()
                    .small()
                    .icon(IconName::SquareTerminal)
                    .label(format!("Result of step {n}"))
                    .selected(self.show_result)
                    .on_click(move |_, _, cx| {
                        let _ = me.update(cx, |a, cx| {
                            a.show_result = true;
                            cx.notify();
                        });
                    }),
            );
        }
        let title = match (&self.tab, self.show_result) {
            (_, true) => "result".to_string(),
            (None, _) => "regions".to_string(),
            (Some(v), _) if v == CELLS => "cells".to_string(),
            (Some(v), _) if v == TILES => "tiles".to_string(),
            (Some(v), _) => tables.iter().find(|(id, _)| id == v).map_or(v.clone(), |(_, n)| n.clone()),
        };
        let note = match (&self.tab, self.show_result) {
            (_, true) => "The result of the last step (the source table is unchanged).".to_string(),
            (None, _) => "The regions and shapes of the image shown in Explore, with their parent region and the cells they hold. Click a row to show it there.".to_string(),
            (Some(v), _) if v == CELLS || v == TILES => match &self.scope {
                Some(r) => format!("The {} of region {r} and the regions inside it (choose another in the hierarchy).", if v == CELLS { "cells" } else { "tiles" }),
                None => format!("Every {} of the image, with the region each belongs to.", if v == CELLS { "cell" } else { "tile" }),
            },
            (Some(_), _) => format!("Objects of the whole image, measured at pyramid level {}.", self.store.read(cx).analysis.as_ref().map_or(0, |a| a.level)),
        };
        let model = self.model(cx);
        let order_arc: Arc<Vec<usize>> = match &model {
            Some(m) => self.cached_order(m, cx),
            None => Arc::new(Vec::new()),
        };
        let order: &[usize] = order_arc.as_slice();
        let total = model.as_ref().map_or(0, |m| m.rows());
        let with_previews = !self.show_result
            && model.as_ref().is_some_and(|m| m.text_of("id").is_some() || m.text_of("object").is_some());
        self.shown = model.as_ref().map(|m| (m.clone(), order_arc.clone(), with_previews));
        self.note = note;
        let _ = (order, window);
        let toggle = |id: &'static str, icon: IconName, tip: &'static str, on: bool, f: fn(&mut AnalyzeView)| {
            let me = me.clone();
            Button::new(id).ghost().small().icon(icon).tooltip(tip).selected(on).on_click(move |_, _, cx| {
                let _ = me.update(cx, |a, cx| {
                    f(a);
                    cx.notify();
                });
            })
        };
        let left_toggle =
            toggle("analyze-toggle-hierarchy", IconName::PanelLeft, "Hierarchy", self.show_hierarchy, |a| {
                a.show_hierarchy = !a.show_hierarchy
            });
        let right_toggle =
            toggle("analyze-toggle-side", IconName::PanelRight, "Selection, summary and steps", self.show_side, |a| {
                a.show_side = !a.show_side
            });
        // Summary per class (annotations)
        let summary = (self.tab.is_none() && !self.show_result)
            .then(|| {
                let s = self.store.read(cx);
                let img = s.doc.active_image.clone().unwrap_or_default();
                let um = s.active_pyramid().and_then(|p| p.pixel_size_um);
                let mut sec = Section::new("Per class");
                let mut any = false;
                for c in &s.doc.classes {
                    let list: Vec<_> = s.doc.annotations_of(&img).filter(|a| a.class == c.name).collect();
                    if list.is_empty() {
                        continue;
                    }
                    any = true;
                    let area: f64 = list.iter().filter_map(|a| a.shape.area()).sum();
                    sec = sec.child(
                        h_flex()
                            .gap(px(theme::MD))
                            .child(crate::ui::widgets::swatch(c.color, 12.))
                            .child(div().w(px(100.)).text_sm().child(c.name.clone()))
                            .child(
                                div()
                                    .w(px(56.))
                                    .text_sm()
                                    .text_color(color::text_muted())
                                    .child(group_digits(list.len())),
                            )
                            .child(div().text_sm().text_color(color::text_muted()).child(if area > 0.0 {
                                crate::ui::widgets::format_area(area, um)
                            } else {
                                String::new()
                            })),
                    );
                }
                any.then_some(sec)
            })
            .flatten();
        let has_selection = {
            let s = self.store.read(cx);
            !s.sel.shapes.is_empty() || !s.sel.objects.is_empty()
        };
        // The steps run so far
        let steps = (!self.steps.is_empty()).then(|| {
            let mut sec = Section::new("Steps");
            for (i, st) in self.steps.iter().enumerate() {
                let (me, code, lang) = (me.clone(), st.code.clone(), st.lang);
                sec = sec.child(
                    div()
                        .id(("step", i))
                        .px(px(theme::XS))
                        .py(px(2.))
                        .rounded(px(4.))
                        .cursor_pointer()
                        .hover(|d| d.bg(color::control()))
                        .text_sm()
                        .child(format!("{} · {} · {} rows", i + 1, st.lang.title(), group_digits(st.rows)))
                        .on_click(move |_, window, cx| {
                            let code = code.clone();
                            let _ = me.update(cx, |a, cx| {
                                a.set_lang(lang, window, cx);
                                a.editor.update(cx, |e, cx| e.set_text(code, window, cx));
                                a.code_open = true;
                                cx.notify();
                            });
                        }),
                );
            }
            sec
        });
        // The CSV is made when Export is pressed (never on a frame)
        let export = model.as_ref().map(|m| {
            let (me, title, m, order, n) = (me.clone(), title.clone(), m.clone(), order_arc.clone(), order.len());
            Button::new("analyze-export").outline().small().icon(IconName::Download).label("Export CSV").on_click(
                move |_, _, cx| {
                    let csv = m.csv(&order);
                    let _ = me.update(cx, |a, cx| a.export(csv, &title, n, cx));
                },
            )
        });
        let code_toggle = {
            let me = me.clone();
            Button::new("analyze-code")
                .ghost()
                .small()
                .icon(IconName::SquareTerminal)
                .label("Code")
                .selected(self.code_open)
                .tooltip("Run Python or Rust on the table (Data Wrangler style)")
                .on_click(move |_, _, cx| {
                    let _ = me.update(cx, |a, cx| {
                        a.code_open = !a.code_open;
                        cx.notify();
                    });
                })
        };
        let hierarchy = self.hierarchy_pane(cx);
        let count = if order.len() == total {
            format!("{} rows", group_digits(total))
        } else {
            format!("{} of {} rows", group_digits(order.len()), group_digits(total))
        };
        v_flex()
            .size_full()
            .bg(color::panel())
            .child(
                h_flex()
                    .flex_none()
                    .h(px(theme::OPTIONS_BAR_H))
                    .px(px(theme::MD))
                    .gap(px(theme::MD))
                    .border_b_1()
                    .border_color(color::border())
                    .child(left_toggle)
                    .child(tabs)
                    .child(div().flex_1())
                    .child(div().w(px(260.)).child(Input::new(&self.filter).small()))
                    .child(div().w(px(220.)).child(Input::new(&self.search).small()))
                    .child(div().text_xs().text_color(color::text_muted()).child(count))
                    .child(code_toggle)
                    .children(export)
                    .child(right_toggle),
            )
            .child(
                h_flex()
                    .flex_1()
                    .min_h_0()
                    // Panes are cards on the chrome, PANE_GAP apart (kitchen-ui)
                    .p(px(theme::PANE_GAP))
                    .gap(px(theme::PANE_GAP))
                    .bg(color::chrome())
                    .when(self.show_hierarchy, |d| {
                        d.child(
                            v_flex()
                                .id("analyze-hierarchy")
                                .flex_none()
                                .w(px(240.))
                                .h_full()
                                .overflow_y_scroll()
                                .p(px(theme::MD))
                                .rounded(px(theme::RADIUS_LG))
                                .bg(color::panel())
                                .child(hierarchy),
                        )
                    })
                    // The views (table, plots) in Explore's container
                    .child(
                        v_flex()
                            .flex_1()
                            .min_w_0()
                            .h_full()
                            .rounded(px(theme::RADIUS_LG))
                            .overflow_hidden()
                            .bg(color::panel())
                            .child(
                                div()
                                    .relative()
                                    .flex_1()
                                    .min_h_0()
                                    .child(self.dock.clone())
                                    .children(self.dialog.as_ref().map(|(d, _)| d.clone())),
                            )
                            .when(self.code_open, |d| d.child(self.code_pane(cx))),
                    )
                    .when(self.show_side, |d| {
                        d.child(
                            v_flex()
                                .id("analyze-side")
                                .flex_none()
                                .w(px(300.))
                                .h_full()
                                .overflow_y_scroll()
                                .p(px(theme::MD))
                                .gap(px(theme::XL))
                                .rounded(px(theme::RADIUS_LG))
                                .bg(color::panel())
                                .children(
                                    has_selection
                                        .then(|| crate::screens::explore::panels::selection::summary(&self.store, cx)),
                                )
                                .children(summary)
                                .children(steps),
                        )
                    }),
            )
            .into_any_element()
    }
}
