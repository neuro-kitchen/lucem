//! The layers' context menus: an annotation's, combining shapes, a channel's.

#[allow(unused_imports)]
use super::*;

/// An annotation's right-click menu: it acts on the whole selection when the annotation is in it,
/// else on the annotation alone.
pub(super) fn annotation_menu(store: &Entity<Store>, a: &Annotation, s: &Store) -> MenuFn {
    let ids: Vec<String> =
        if s.sel.shapes.contains(&a.id) { s.sel.shapes.iter().cloned().collect() } else { vec![a.id.clone()] };
    let classes: Vec<String> = s.doc.classes.iter().filter(|c| c.name != MEASUREMENT).map(|c| c.name.clone()).collect();
    let (store, current) = (store.clone(), a.class.clone());
    Rc::new(move |m: PopupMenu, w: &mut Window, cx: &mut Context<PopupMenu>| {
        let n = ids.len();
        let mut m = m.label(if n == 1 { "Annotation".to_string() } else { format!("{n} selected annotations") });
        {
            let (st, ids, classes, current) = (store.clone(), ids.clone(), classes.clone(), current.clone());
            m = m.submenu("Move to class", w, cx, move |mut sub, _, _| {
                for c in &classes {
                    let (st, ids, c2) = (st.clone(), ids.clone(), c.clone());
                    sub =
                        sub.item(PopupMenuItem::new(c.clone()).checked(n == 1 && *c == current).on_click(
                            move |_, _, cx| st.update(cx, |s, cx| s.move_to_class(ids.clone(), c2.clone(), cx)),
                        ));
                }
                sub
            });
        }
        {
            let (st, ids) = (store.clone(), ids.clone());
            m = m.submenu("Create tile grid inside shape", w, cx, move |mut sub, _, _| {
                for size in [128.0, 256.0, 512.0, 1024.0] {
                    let (st, ids) = (st.clone(), ids.clone());
                    sub =
                        sub.item(PopupMenuItem::new(format!("{size:.0} × {size:.0} px")).on_click(move |_, _, cx| {
                            st.update(cx, |s, cx| {
                                if !ids.iter().any(|id| s.sel.shapes.contains(id)) {
                                    s.sel.shapes = ids.iter().cloned().collect();
                                }
                                s.create_tile_grid(size, 0.0, true, cx);
                            });
                        }));
                }
                sub
            });
        }
        let (st, ids) = (store.clone(), ids.clone());
        m.separator().item(
            PopupMenuItem::new(if n == 1 { "Delete  Del".to_string() } else { format!("Delete {n}  Del") })
                .icon(Icon::new(IconName::Trash))
                .on_click(move |_, _, cx| {
                    st.update(cx, |s, cx| {
                        if s.execute(Command::RemoveAnnotations { ids: ids.clone() }, cx).is_ok() {
                            s.set_status(format!("Deleted {} annotation(s) (Ctrl+Z brings them back)", ids.len()), cx);
                        }
                    })
                }),
        )
    })
}

/// The Combine commands for the selection with `key` in it, for a row's right-click menu.
pub(super) fn combine_menu(store: &Entity<Store>, key: String, radius: usize, extra: Option<MenuFn>) -> MenuFn {
    let store = store.clone();
    Rc::new(move |menu: PopupMenu, w: &mut Window, cx: &mut Context<PopupMenu>| {
        let item = |label: String, op: MaskOperation| {
            let (st, key) = (store.clone(), key.clone());
            PopupMenuItem::new(label).on_click(move |_, _, cx| {
                st.update(cx, |s, cx| {
                    if !s.sel.layers.contains(&key) {
                        s.sel.layers.push(key.clone());
                    }
                    s.apply_mask_operation(op.clone(), cx)
                })
            })
        };
        let mut m = menu
            .label("Combine with the selected masks")
            .item(item("Union".into(), MaskOperation::Union))
            .item(item("Intersect".into(), MaskOperation::Intersect))
            .item(item("Subtract the others from it".into(), MaskOperation::Subtract))
            .separator()
            .item(item("Invert".into(), MaskOperation::Invert))
            .item(item(format!("Grow {radius} px"), MaskOperation::Op(Op::Dilate { radius })))
            .item(item(format!("Shrink {radius} px"), MaskOperation::Op(Op::Erode { radius })));
        if let Some(extra) = &extra {
            m = extra(m.separator(), w, cx);
        }
        m
    })
}

/// A channel's right-click menu: add an operation directly on the channel, toggle Processed/Raw,
/// solo/unsolo the channel, auto-levels, or clear its processing steps.
pub(super) fn channel_menu(
    store: &Entity<Store>,
    image: String,
    channel: usize,
    view: Option<String>,
    steps: Vec<String>,
    s: &Store,
) -> MenuFn {
    let view_info = view.as_ref().and_then(|v| match s.doc.graph.node(v).map(|n| &n.kind) {
        Some(NodeKind::View { name, style }) => Some((v.clone(), name.clone(), style.clone())),
        _ => None,
    });
    let soloed = s
        .doc
        .image(&image)
        .is_some_and(|img| img.channels.iter().enumerate().all(|(idx, ch)| ch.visible == (idx == channel)));
    let store = store.clone();
    Rc::new(move |menu: PopupMenu, w: &mut Window, cx: &mut Context<PopupMenu>| {
        let mut m = menu;
        {
            let (st_add, img_add, view_add) = (store.clone(), image.clone(), view.clone());
            m = m.submenu("Add operation", w, cx, move |mut sub_outer, w, cx| {
                for cat in operations() {
                    let (st, img, vw) = (st_add.clone(), img_add.clone(), view_add.clone());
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
                    sub_outer = sub_outer.submenu(cat.name, w, cx, move |mut sub, _, _| {
                        for (label, op) in &items {
                            let (st, img, vw, op_click, op_hov) =
                                (st.clone(), img.clone(), vw.clone(), op.clone(), op.clone());
                            let st_menu = st.clone();
                            sub = sub.item(crate::ui::op_gallery::op_menu_item(
                                format!("layer-op-{}", op_hov.tag()),
                                label.clone(),
                                icon,
                                op_hov,
                                st_menu,
                                move |_, cx| {
                                    let (op, img, vw) = (op_click.clone(), img.clone(), vw.clone());
                                    st.update(cx, |s, cx| {
                                        let title = op.title();
                                        if s.execute(Command::ApplyOp { op, view: vw, image: img, channel }, cx).is_ok()
                                        {
                                            s.set_status(format!("{title} added to channel"), cx);
                                        }
                                    });
                                },
                            ));
                        }
                        sub
                    });
                }
                sub_outer
            });
        }
        if let Some((vid, vname, vstyle)) = &view_info {
            let (st, vid, vname, vstyle) = (store.clone(), vid.clone(), vname.clone(), vstyle.clone());
            let label = if vstyle.visible { "Show raw (bypass processing)" } else { "Show processed" };
            m = m.item(PopupMenuItem::new(label).on_click(move |_, _, cx| {
                let style = ViewStyle { visible: !vstyle.visible, ..vstyle.clone() };
                let (id, name) = (vid.clone(), vname.clone());
                st.update(cx, |s, cx| {
                    let _ = s.execute(Command::SetView { id, name, style }, cx);
                });
            }));
        }
        m = m.separator();
        {
            let (st, img) = (store.clone(), image.clone());
            m = m.item(PopupMenuItem::new(if soloed { "Show all channels" } else { "Solo channel" }).on_click(
                move |_, _, cx| {
                    let img = img.clone();
                    st.update(cx, |s, cx| {
                        let Some(doc) = s.doc.image(&img).cloned() else { return };
                        for (idx, mut ch) in doc.channels.into_iter().enumerate() {
                            let want = if soloed { true } else { idx == channel };
                            if ch.visible != want {
                                ch.visible = want;
                                let _ = s
                                    .execute(Command::SetChannel { image: img.clone(), channel: idx, display: ch }, cx);
                            }
                        }
                    });
                },
            ));
        }
        {
            let (st, img) = (store.clone(), image.clone());
            m = m.item(PopupMenuItem::new("Auto levels").on_click(move |_, _, cx| {
                let img = img.clone();
                st.update(cx, |s, cx| {
                    let Some(py) = s.pyramids.get(&img).cloned() else { return };
                    let Some(mut ch) = s.doc.image(&img).and_then(|d| d.channels.get(channel)).cloned() else { return };
                    if let Ok((lo, hi)) = py.auto_window(channel, 0.001, 0.998) {
                        ch.min = lo;
                        ch.max = hi.max(lo + 1e-6);
                        let _ = s.execute(Command::SetChannel { image: img, channel, display: ch }, cx);
                    }
                });
            }));
        }
        if !steps.is_empty() {
            let (st, steps) = (store.clone(), steps.clone());
            m = m.separator().item(PopupMenuItem::new("Clear all steps").icon(Icon::new(IconName::Trash)).on_click(
                move |_, _, cx| {
                    let ids = steps.clone();
                    st.update(cx, |s, cx| {
                        for id in ids {
                            s.remove_step(id, cx);
                        }
                    });
                },
            ));
        }
        m
    })
}
