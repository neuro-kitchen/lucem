//! The Layers panel: images, channels, steps, results and annotations as one tree.

#[allow(unused_imports)]
use super::*;

pub fn panel(store: &Entity<Store>, canvas: &Entity<ImageCanvas>, cx: &App) -> AnyElement {
    let s = store.read(cx);
    let Some(active) = s.doc.active().cloned() else {
        return div().p(px(theme::MD)).text_sm().text_color(color::text_muted()).child("No image").into_any_element();
    };
    let image = active.id.clone();
    let open = |key: &str| !s.layers_collapsed.contains(key);
    let mut list = v_flex().id("layers-list").w_full().gap(px(1.));
    let noop = |_: &ClickEvent, _: &mut App| {};
    let radius = s.mask_radius;

    // Channels first: the image itself, what everything else is drawn over
    let mut channel_views: HashSet<String> = HashSet::new();
    let key = format!("channels:{image}");
    list = list.child(row(
        store,
        Row {
            key: key.clone(),
            depth: 0,
            fold: Some(open(&key)),
            mark: icon_mark(IconName::Layers, None),
            name: "Channels".into(),
            kind: active.channels.len().to_string(),
            selected: false,
            visible: None,
            on_eye: None,
            on_click: Box::new(noop),
            menu: None,
        },
    ));
    if open(&key) {
        for (i, c) in active.channels.iter().enumerate().rev() {
            let (st, doc, img_id) = (store.clone(), c.clone(), image.clone());
            let ch_key = format!("channel:{i}");
            let (steps, view_id) = chain_of(s, &image, i);
            if let Some(vid) = &view_id {
                channel_views.insert(vid.clone());
            }
            let ch_menu = channel_menu(store, image.clone(), i, view_id, steps.clone(), s);
            let (st_sel, k_sel) = (store.clone(), ch_key.clone());
            list = list.child(row(
                store,
                Row {
                    key: ch_key.clone(),
                    depth: 1,
                    fold: (!steps.is_empty()).then(|| open(&ch_key)),
                    mark: dot(c.color),
                    name: c.label.clone(),
                    kind: if steps.is_empty() { String::new() } else { format!("{} step(s)", steps.len()) },
                    selected: s.sel.layers.contains(&ch_key),
                    visible: Some(c.visible),
                    on_eye: Some(Box::new(move |cx| {
                        let mut display = doc.clone();
                        display.visible = !display.visible;
                        let image = img_id.clone();
                        st.update(cx, |s, cx| {
                            let _ = s.execute(Command::SetChannel { image, channel: i, display }, cx);
                        });
                    })),
                    on_click: Box::new(move |e, cx| select(&st_sel, &k_sel, e, cx)),
                    menu: Some(ch_menu),
                },
            ));
            // Its processing steps, in order, nested under a subtle vertical guide line
            if !steps.is_empty() && open(&ch_key) {
                let n_steps = steps.len();
                // The indent is the wrapper's padding, not a margin on a full-width branch: that
                // made it wider than the panel and cut off the step's remove button (12-09)
                let mut branch = v_flex()
                    .flex_1()
                    .min_w_0()
                    .pl(px(theme::SM))
                    .pr(px(theme::XS))
                    .gap(px(1.))
                    .border_l_1()
                    .border_color(color::border());
                for (si, sid) in steps.iter().enumerate() {
                    let Some(n) = s.doc.graph.node(sid) else { continue };
                    let (name, on, toggleable) = match &n.kind {
                        NodeKind::Op { op, enabled } => (op.title().to_string(), *enabled, true),
                        NodeKind::Model { model, enabled, .. } => (model.clone(), *enabled, true),
                        NodeKind::Script { path, enabled, .. } => (
                            std::path::Path::new(path)
                                .file_name()
                                .map_or(path.clone(), |f| f.to_string_lossy().into_owned()),
                            *enabled,
                            true,
                        ),
                        _ => continue,
                    };
                    let key = format!("node:{sid}");
                    let selected = s.sel.layers.contains(&key);
                    let (st_sel, k_sel) = (store.clone(), key.clone());
                    let (st_on, id_on) = (store.clone(), sid.clone());
                    let (st_up, id_up) = (store.clone(), sid.clone());
                    let (st_dn, id_dn) = (store.clone(), sid.clone());
                    let (st_del, id_del) = (store.clone(), sid.clone());
                    branch = branch.child(
                        h_flex()
                            .id(SharedString::from(format!("layer-step-{sid}")))
                            .w_full()
                            .h(px(24.))
                            .px(px(theme::XS))
                            .gap(px(4.))
                            .rounded(px(4.))
                            .cursor_pointer()
                            .when(selected, |d| d.bg(color::accent().opacity(0.28)))
                            .when(!selected, |d| d.hover(|d| d.bg(color::control())))
                            .when(toggleable, |d| {
                                d.child(
                                    div()
                                        .on_mouse_down(gpui_kit::MouseButton::Left, |_, _, cx| cx.stop_propagation())
                                        .child(
                                            Checkbox::new(SharedString::from(format!("step-on-{sid}")))
                                                .checked(on)
                                                .tooltip(if on { "Turn off (passes input through)" } else { "Turn on" })
                                                .on_click(move |checked: &bool, _, cx| {
                                                    let id = id_on.clone();
                                                    let enabled = *checked;
                                                    st_on.update(cx, |s, cx| {
                                                        let _ = s.execute(Command::EnableNode { id, enabled }, cx);
                                                    });
                                                }),
                                        ),
                                )
                            })
                            .child(
                                div()
                                    .flex_1()
                                    .min_w_0()
                                    .truncate()
                                    .text_xs()
                                    .when(!on, |d| d.text_color(color::text_muted()))
                                    .child(name),
                            )
                            .child(
                                Button::new(SharedString::from(format!("step-up-{sid}")))
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(IconName::ArrowUp))
                                    .tooltip("Move earlier")
                                    .disabled(si == 0)
                                    .on_click(move |_, _, cx| {
                                        cx.stop_propagation();
                                        let id = id_up.clone();
                                        st_up.update(cx, |s, cx| s.move_step(id, -1, cx));
                                    }),
                            )
                            .child(
                                Button::new(SharedString::from(format!("step-dn-{sid}")))
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(IconName::ArrowDown))
                                    .tooltip("Move later")
                                    .disabled(si + 1 >= n_steps)
                                    .on_click(move |_, _, cx| {
                                        cx.stop_propagation();
                                        let id = id_dn.clone();
                                        st_dn.update(cx, |s, cx| s.move_step(id, 1, cx));
                                    }),
                            )
                            .child(
                                Button::new(SharedString::from(format!("step-del-{sid}")))
                                    .ghost()
                                    .xsmall()
                                    .icon(Icon::new(IconName::Close))
                                    .tooltip("Remove step (also in its right-click menu)")
                                    .on_click(move |_, _, cx| {
                                        cx.stop_propagation();
                                        let id = id_del.clone();
                                        st_del.update(cx, |s, cx| s.remove_step(id, cx));
                                    }),
                            )
                            .on_click(move |e, _, cx| select(&st_sel, &k_sel, e, cx)),
                    );
                }
                list = list.child(h_flex().w_full().min_w_0().pl(px(INDENT + 14.0)).child(branch));
            }
        }
    } else {
        for i in 0..active.channels.len() {
            if let (_, Some(vid)) = chain_of(s, &image, i) {
                channel_views.insert(vid);
            }
        }
    }
    // Results: standalone pipeline views (excluding single-channel chains already nested above)
    let views: Vec<_> = s
        .doc
        .graph
        .views()
        .filter(|v| !channel_views.contains(&v.id) && s.doc.graph.images_of(&v.id).contains(&image))
        .cloned()
        .collect();
    if !views.is_empty() {
        let key = format!("results:{image}");
        list = list.child(row(
            store,
            Row {
                key: key.clone(),
                depth: 0,
                fold: Some(open(&key)),
                mark: icon_mark(IconName::ChartColumn, None),
                name: "Results".into(),
                kind: views.len().to_string(),
                selected: false,
                visible: None,
                on_eye: None,
                on_click: Box::new(noop),
                menu: None,
            },
        ));
        if open(&key) {
            for v in views.iter().rev() {
                let NodeKind::View { name, style } = &v.kind else { continue };
                let port = s.doc.graph.input(&v.id, 0).and_then(|i| s.doc.graph.node(i)).and_then(|n| n.kind.output());
                let layer = format!("view:{}", v.id);
                let preview = s.analysis.as_ref().and_then(|a| a.previews.get(&v.id).cloned());
                let mark = match preview {
                    Some(p) => div()
                        .flex_none()
                        .size(px(THUMB))
                        .rounded(px(3.))
                        .overflow_hidden()
                        .border_1()
                        .border_color(color::border())
                        .child(img(p).size_full())
                        .into_any_element(),
                    None => dot(style.color),
                };
                let (st, id, nm, sty) = (store.clone(), v.id.clone(), name.clone(), style.clone());
                let (st2, key2) = (store.clone(), layer.clone());
                list = list.child(row(
                    store,
                    Row {
                        key: layer.clone(),
                        depth: 1,
                        fold: None,
                        mark,
                        name: name.clone(),
                        kind: port.map_or("—", PortType::name).to_string(),
                        selected: s.sel.layers.contains(&layer),
                        visible: Some(style.visible),
                        on_eye: Some(Box::new(move |cx| {
                            let style = ViewStyle { visible: !sty.visible, ..sty.clone() };
                            let (id, name) = (id.clone(), nm.clone());
                            st.update(cx, |s, cx| {
                                let _ = s.execute(Command::SetView { id, name, style }, cx);
                            });
                        })),
                        on_click: Box::new(move |e, cx| select(&st2, &key2, e, cx)),
                        menu: Some({
                            let remove: MenuFn = {
                                let (st, id) = (store.clone(), v.id.clone());
                                Rc::new(move |m: PopupMenu, _: &mut Window, _: &mut Context<PopupMenu>| {
                                    let (st, id) = (st.clone(), id.clone());
                                    m.item(
                                        PopupMenuItem::new("Remove result").icon(Icon::new(IconName::Trash)).on_click(
                                            move |_, _, cx| st.update(cx, |s, cx| s.remove_result(id.clone(), cx)),
                                        ),
                                    )
                                })
                            };
                            if port == Some(PortType::Mask) {
                                combine_menu(store, layer.clone(), radius, Some(remove))
                            } else {
                                remove
                            }
                        }),
                    },
                ));
            }
        }
    }

    // Annotations by class (every class: they are managed here), each annotation a row
    let all: Vec<&Annotation> = s.doc.annotations_of(&image).collect();
    // The hierarchy: how many cells each region holds (with the regions inside it)
    let cells: &[lucem::objects::HistObject] = s.objects.cells.get(&image).map_or(&[], |v| v.as_slice());
    let has_cells = !cells.is_empty();
    let hier = Store::hierarchy_or_build(store, &image, cx);
    let cells_in = |id: &str| hier.in_subtree.get(id).copied().unwrap_or(0);
    let key = format!("annotations:{image}");
    let all_ids: Vec<String> = all.iter().map(|a| a.id.clone()).collect();
    let st_show_all = store.clone();
    let show_all_btn = (!all.is_empty()).then(|| {
        Button::new("layers-shapes-show-all")
            .ghost()
            .xsmall()
            .label("Show all")
            .tooltip("Show all shape classes and select all shapes")
            .on_click(move |_, _, cx| {
                let ids = all_ids.clone();
                st_show_all.update(cx, |s, cx| {
                    let hidden: Vec<ClassDoc> = s.doc.classes.iter().filter(|c| !c.visible).cloned().collect();
                    for mut cls in hidden {
                        cls.visible = true;
                        let _ = s.execute(Command::SetClass { class: cls }, cx);
                    }
                    s.select(ids, cx);
                });
            })
    });
    list = list.child(
        h_flex()
            .items_center()
            .child(div().flex_1().min_w_0().child(row(
                store,
                Row {
                    key: key.clone(),
                    depth: 0,
                    fold: Some(open(&key)),
                    mark: icon_mark(IconName::Shapes, None),
                    name: "Shapes".into(),
                    kind: group_digits(all.len()),
                    selected: false,
                    visible: None,
                    on_eye: None,
                    on_click: Box::new(noop),
                    menu: None,
                },
            )))
            .children(show_all_btn),
    );
    if open(&key) {
        // Classes with annotations first; the empty ones folded under one row (closed by default),
        // Measurement (the rulers' class) only when it has rulers
        let count = |name: &str| all.iter().filter(|a| a.class == name).count();
        let mut ordered: Vec<&ClassDoc> = s.doc.classes.iter().filter(|c| count(&c.name) > 0).collect();
        let empties: Vec<&ClassDoc> =
            s.doc.classes.iter().filter(|c| count(&c.name) == 0 && c.name != "Measurement").collect();
        let show_empty_key = format!("show-empty:{image}");
        let show_empty = s.layers_collapsed.contains(&show_empty_key);
        if !empties.is_empty() {
            let names: Vec<&str> = empties.iter().map(|c| c.name.as_str()).collect();
            let _ = names;
            ordered.extend(empties.iter().copied());
        }
        let mut fold_shown = false;
        for c in ordered {
            let of: Vec<&&Annotation> = all.iter().filter(|a| a.class == c.name).collect();
            if of.is_empty() && !fold_shown {
                fold_shown = true;
                list = list.child(row(
                    store,
                    Row {
                        key: show_empty_key.clone(),
                        depth: 1,
                        fold: Some(show_empty),
                        mark: icon_mark(IconName::Shapes, None),
                        name: format!("{} empty class(es)", empties.len()),
                        kind: if show_empty {
                            String::new()
                        } else {
                            empties.iter().map(|c| c.name.as_str()).collect::<Vec<_>>().join(", ")
                        },
                        selected: false,
                        visible: None,
                        on_eye: None,
                        on_click: Box::new(noop),
                        menu: Some({
                            let st = store.clone();
                            Rc::new(move |m: PopupMenu, _: &mut Window, _: &mut Context<PopupMenu>| {
                                let st = st.clone();
                                m.item(
                                    PopupMenuItem::new("Delete the empty classes")
                                        .icon(Icon::new(IconName::Trash))
                                        .on_click(move |_, _, cx| st.update(cx, |s, cx| s.delete_empty_classes(cx))),
                                )
                            })
                        }),
                    },
                ));
            }
            if of.is_empty() && !show_empty {
                break;
            }
            let layer = format!("class:{}", c.name);
            let drawing = s.tool.class == c.name;
            let (st, cls) = (store.clone(), c.clone());
            let (st2, key2, name2) = (store.clone(), layer.clone(), c.name.clone());
            // The class's own menu items: colour, select its annotations
            let others: Vec<String> = s
                .doc
                .classes
                .iter()
                .filter(|o| o.name != c.name && o.name != MEASUREMENT)
                .map(|o| o.name.clone())
                .collect();
            let deletable = c.name != MEASUREMENT && !others.is_empty();
            let extra: MenuFn = {
                let (st, cls, ids) = (store.clone(), c.clone(), of.iter().map(|a| a.id.clone()).collect::<Vec<_>>());
                let others = others.clone();
                Rc::new(move |m: PopupMenu, w: &mut Window, cx: &mut Context<PopupMenu>| {
                    let mut m = m.label(format!("Class {}", cls.name));
                    {
                        let (st, ids) = (st.clone(), ids.clone());
                        m = m.item(
                            PopupMenuItem::new(format!("Select its {} annotation(s)", ids.len()))
                                .disabled(ids.is_empty())
                                .on_click(move |_, _, cx| st.update(cx, |s, cx| s.select(ids.clone(), cx))),
                        );
                    }
                    for (cname, rgb) in CLASS_COLORS {
                        let (st, cls) = (st.clone(), cls.clone());
                        m = m.item(PopupMenuItem::new(format!("Colour: {cname}")).checked(cls.color == rgb).on_click(
                            move |_, _, cx| {
                                let class = ClassDoc { color: rgb, ..cls.clone() };
                                st.update(cx, |s, cx| {
                                    let _ = s.execute(Command::SetClass { class }, cx);
                                });
                            },
                        ));
                    }
                    {
                        let (st, cls) = (st.clone(), cls.clone());
                        m = m.separator().submenu(
                            format!("Opacity: {:.0} %", cls.opacity * 100.0),
                            w,
                            cx,
                            move |mut sub, _, _| {
                                for pct in [100u32, 75, 50, 25] {
                                    let (st, cls) = (st.clone(), cls.clone());
                                    let v = pct as f32 / 100.0;
                                    sub = sub.item(
                                        PopupMenuItem::new(format!("{pct} %"))
                                            .checked((cls.opacity - v).abs() < 0.01)
                                            .on_click(move |_, _, cx| {
                                                let class = ClassDoc { opacity: v, ..cls.clone() };
                                                st.update(cx, |s, cx| {
                                                    let _ = s.execute(Command::SetClass { class }, cx);
                                                });
                                            }),
                                    );
                                }
                                sub
                            },
                        );
                    }
                    // Deleting: with its annotations, or keeping them in another class
                    m = m.separator();
                    if !ids.is_empty() && deletable {
                        let (st, name, others) = (st.clone(), cls.name.clone(), others.clone());
                        m = m.submenu(
                            format!("Delete class, keep its {} annotation(s) as", ids.len()),
                            w,
                            cx,
                            move |mut sub, _, _| {
                                for to in &others {
                                    let (st, name, to) = (st.clone(), name.clone(), to.clone());
                                    sub = sub.item(PopupMenuItem::new(to.clone()).on_click(move |_, _, cx| {
                                        st.update(cx, |s, cx| s.delete_class(name.clone(), Some(to.clone()), cx))
                                    }));
                                }
                                sub
                            },
                        );
                    }
                    let label = if ids.is_empty() {
                        "Delete class".to_string()
                    } else {
                        format!("Delete class and its {} annotation(s)", ids.len())
                    };
                    let (st2, name) = (st.clone(), cls.name.clone());
                    m.item(
                        PopupMenuItem::new(label)
                            .icon(Icon::new(IconName::Trash))
                            .disabled(!deletable)
                            .on_click(move |_, _, cx| st2.update(cx, |s, cx| s.delete_class(name.clone(), None, cx))),
                    )
                })
            };
            list = list.child(row(
                store,
                Row {
                    key: layer.clone(),
                    depth: 1,
                    fold: (!of.is_empty()).then(|| open(&layer)),
                    mark: dot(c.color),
                    name: c.name.clone(),
                    kind: if drawing {
                        format!("{} · drawing", group_digits(of.len()))
                    } else {
                        group_digits(of.len())
                    },
                    selected: s.sel.layers.contains(&layer),
                    visible: Some(c.visible),
                    on_eye: Some(Box::new(move |cx| {
                        let class = ClassDoc { visible: !cls.visible, ..cls.clone() };
                        st.update(cx, |s, cx| {
                            let _ = s.execute(Command::SetClass { class }, cx);
                        });
                    })),
                    // A click picks the class the tools draw with, and selects it (for Combine)
                    on_click: Box::new(move |e, cx| {
                        let name = name2.clone();
                        st2.update(cx, |s, cx| s.update_tool(|t| t.class = name, cx));
                        select(&st2, &key2, e, cx)
                    }),
                    menu: Some(combine_menu(store, layer.clone(), radius, Some(extra))),
                },
            ));
            if of.is_empty() || !open(&layer) {
                continue;
            }
            let displayed_ids: Vec<String> = of.iter().rev().take(MAX_ROWS).map(|a| a.id.clone()).collect();
            for (row_idx, a) in of.iter().rev().take(MAX_ROWS).enumerate() {
                let (label, _icon) = shape_label(&a.shape);
                let n_cells = if a.shape.is_region() && has_cells { cells_in(&a.id) } else { 0 };
                let plane =
                    [a.z.map(|z| format!("z {z}")), (n_cells > 0).then(|| format!("{} cells", group_digits(n_cells)))]
                        .into_iter()
                        .flatten()
                        .collect::<Vec<_>>()
                        .join(" · ");
                let (st, cv, ann, siblings) = (store.clone(), canvas.clone(), (**a).clone(), displayed_ids.clone());
                list = list.child(row(
                    store,
                    Row {
                        key: format!("ann:{}", a.id),
                        depth: 2,
                        fold: None,
                        mark: shape_preview_mark(&a.shape, c.color),
                        name: if a.note.is_empty() { format!("{label} {}", a.id) } else { a.note.clone() },
                        kind: plane,
                        selected: s.sel.shapes.contains(&a.id),
                        visible: None,
                        on_eye: None,
                        on_click: Box::new(move |e, cx| {
                            if e.modifiers().shift {
                                // Shift-click range selection from the last selected shape in this class
                                st.update(cx, |s, cx| {
                                    let anchor =
                                        s.sel.shapes.iter().rev().find_map(|id| siblings.iter().position(|x| x == id));
                                    if let Some(a_idx) = anchor {
                                        let (lo, hi) = (a_idx.min(row_idx), a_idx.max(row_idx));
                                        let mut next = s.sel.shapes.clone();
                                        for id in &siblings[lo..=hi] {
                                            next.insert(id.clone());
                                        }
                                        s.select(next, cx);
                                        return;
                                    }
                                    let mut next = s.sel.shapes.clone();
                                    next.insert(ann.id.clone());
                                    s.select(next, cx);
                                });
                            } else {
                                let additive = e.modifiers().control || e.modifiers().platform;
                                reveal(&st, &cv, &ann, additive, cx);
                            }
                        }),
                        menu: Some(annotation_menu(store, a, s)),
                    },
                ));
            }
            if of.len() > MAX_ROWS {
                list = list.child(
                    div()
                        .pl(px(theme::XS + 2.0 * INDENT + 26.0))
                        .py(px(2.))
                        .text_xs()
                        .text_color(color::text_muted())
                        .child(format!(
                            "… {} more (newest shown; all in the Analyze workspace)",
                            group_digits(of.len() - MAX_ROWS)
                        )),
                );
            }
        }
        // New class
        let st = store.clone();
        let n = s.doc.classes.len();
        list = list.child(
            div()
                .id("layers-new-class")
                .h(px(26.))
                .pl(px(theme::XS + INDENT + 26.0))
                .flex()
                .items_center()
                .gap(px(theme::XS))
                .rounded(px(4.))
                .cursor_pointer()
                .hover(|d| d.bg(color::control()))
                .text_sm()
                .text_color(color::text_muted())
                .child(Icon::new(IconName::Plus).small())
                .child("New class")
                .on_click(move |_, _, cx| {
                    st.update(cx, |s, cx| {
                        let name =
                            (1..).map(|i| format!("Class {i}")).find(|c| s.doc.class(c).is_none()).unwrap_or_default();
                        let class = ClassDoc {
                            name: name.clone(),
                            color: CLASS_COLORS[n % CLASS_COLORS.len()].1,
                            visible: true,
                            opacity: 1.0,
                        };
                        if s.execute(Command::SetClass { class }, cx).is_ok() {
                            s.update_tool(|t| t.class = name, cx);
                        }
                    })
                }),
        );
    }

    // Detections: the cells and tiles found, by class (thousands: drawn as a raster, listed here
    // by class; each one is in the Analyze workspace, under the region it belongs to)
    let tiles: &[lucem::objects::HistObject] = s.objects.tiles.get(&image).map_or(&[], |v| v.as_slice());
    if !cells.is_empty() || !tiles.is_empty() {
        let key = format!("detections:{image}");
        let shown = s.objects.show;
        let st = store.clone();
        list = list.child(row(
            store,
            Row {
                key: key.clone(),
                depth: 0,
                fold: Some(open(&key)),
                mark: icon_mark(IconName::Sparkles, None),
                name: "Detections".into(),
                kind: group_digits(cells.len() + tiles.len()),
                selected: false,
                visible: Some(shown),
                on_eye: Some(Box::new(move |cx| {
                    st.update(cx, |s, cx| {
                        s.objects.show = !s.objects.show;
                        s.objects.rev += 1;
                        cx.notify();
                    })
                })),
                on_click: Box::new(noop),
                menu: None,
            },
        ));
        if open(&key) {
            for (what, objects, icon) in [("Cells", cells, IconName::Sparkles), ("Tiles", tiles, IconName::Grid3x3)] {
                if objects.is_empty() {
                    continue;
                }
                let mut by_class: std::collections::BTreeMap<String, usize> = std::collections::BTreeMap::new();
                for o in objects.iter() {
                    *by_class.entry(o.class.clone().unwrap_or_else(|| "Unclassified".into())).or_default() += 1;
                }
                let gkey = format!("detections:{image}:{what}");
                list = list.child(row(
                    store,
                    Row {
                        key: gkey.clone(),
                        depth: 1,
                        fold: Some(open(&gkey)),
                        mark: icon_mark(icon, None),
                        name: what.into(),
                        kind: group_digits(objects.len()),
                        selected: false,
                        visible: None,
                        on_eye: None,
                        on_click: Box::new(noop),
                        menu: None,
                    },
                ));
                if open(&gkey) {
                    for (class, n) in by_class {
                        let color = s.doc.class(&class).map(|c| c.color).unwrap_or([90, 200, 255]);
                        list = list.child(row(
                            store,
                            Row {
                                key: format!("{gkey}:{class}"),
                                depth: 2,
                                fold: None,
                                mark: dot(color),
                                name: class,
                                kind: group_digits(n),
                                selected: false,
                                visible: None,
                                on_eye: None,
                                on_click: Box::new(noop),
                                menu: None,
                            },
                        ));
                    }
                }
            }
        }
    }
    finish(store, s, list)
}
