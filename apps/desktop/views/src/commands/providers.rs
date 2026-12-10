//! The search's providers: images, layers, operations, recipes.

#[allow(unused_imports)]
use super::*;

/// The menu entries that follow what the project holds.
pub(super) fn providers(registry: &Registry, s: &Entity<Store>) {
    let store = s.clone();
    registry.provide("remote.images", |_| {
        let mut out = Vec::new();
        for (addr, found) in crate::data::remote::last_listed() {
            out.push(MenuItem::Separator);
            match found {
                Ok(images) if images.is_empty() => out.push(MenuItem::label(format!("{addr}: no images"))),
                Ok(images) => {
                    out.push(MenuItem::label(addr.clone()));
                    out.extend(images.iter().take(40).map(|p| {
                        MenuItem::run(
                            p.clone(),
                            "file.open",
                            json!({"path": crate::data::remote::remote_name(&addr, p)}),
                        )
                        .icon(IconName::Image)
                    }));
                }
                Err(e) => out.push(MenuItem::label(e)),
            }
        }
        out
    });
    registry.provide("file.recent", move |cx| {
        let recent = store.read(cx).prefs.recent.clone();
        if recent.is_empty() {
            return vec![];
        }
        let mut out = vec![MenuItem::Separator, MenuItem::label("Recent")];
        out.extend(
            recent
                .iter()
                .take(8)
                .map(|p| MenuItem::run(crate::data::store::display_name(p), "file.open", json!({"path": p}))),
        );
        out
    });
    let store = s.clone();
    registry.provide("image.channels", move |cx| {
        let s = store.read(cx);
        let Some(img) = s.doc.active() else { return vec![MenuItem::label("No image open")] };
        img.channels
            .iter()
            .enumerate()
            .map(|(k, c)| MenuItem::run(c.label.clone(), "image.channel", json!({"index": k})).checked(c.visible))
            .collect()
    });
    let store = s.clone();
    registry.provide("image.images", move |cx| {
        let s = store.read(cx);
        s.doc
            .images
            .iter()
            .map(|i| {
                MenuItem::run(i.name.clone(), "image.select", json!({"id": i.id}))
                    .icon(IconName::Image)
                    .checked(s.doc.active_image.as_deref() == Some(i.id.as_str()))
            })
            .collect()
    });
    #[cfg(not(target_family = "wasm"))]
    {
        let store = s.clone();
        registry.provide("recipes.pinned", move |cx| {
            let s = store.read(cx);
            let saved = s.recipes();
            let pinned: Vec<MenuItem> = s
                .prefs
                .pinned_recipes
                .iter()
                .filter_map(|n| saved.iter().find(|r| &r.name == n))
                .map(|r| MenuItem::run(r.title.clone(), "recipe.run", json!({ "name": r.name })).icon(IconName::Play))
                .collect();
            if pinned.is_empty() {
                vec![MenuItem::label("No pinned recipes (Pipeline › Save as recipe, then pin it)")]
            } else {
                pinned
            }
        });
        let store = s.clone();
        registry.provide("recipes.all", move |cx| {
            let s = store.read(cx);
            s.recipes()
                .into_iter()
                .map(|r| {
                    let on = s.prefs.pinned_recipes.contains(&r.name);
                    MenuItem::run(r.title.clone(), "recipe.pin", json!({ "name": r.name })).checked(on)
                })
                .collect()
        });
    }
    registry.provide("view.kinds", |_| {
        ViewKind::ALL
            .iter()
            .map(|k| {
                MenuItem::run(format!("{}: {}", k.title(), k.hint()), "view.show", json!({"kind": k.title()}))
                    .icon(k.icon())
            })
            .collect()
    });
    registry.provide("view.add_kinds", |_| {
        let mut out: Vec<MenuItem> = ViewKind::ALL
            .iter()
            .map(|k| {
                MenuItem::run(format!("Add a {} view", k.title()), "view.add", json!({"kind": k.title()}))
                    .icon(k.icon())
            })
            .collect();
        out.push(MenuItem::command("view.close"));
        out.push(MenuItem::Separator);
        out.extend(
            Arrangement::ALL
                .iter()
                .map(|h| MenuItem::run(format!("Arrange: {}", h.title()), "view.arrange", json!({"how": h.title()}))),
        );
        out
    });
    registry.provide("process.families", |_| {
        operations()
            .into_iter()
            .map(|c| {
                let items = c
                    .items
                    .iter()
                    .filter(|i| matches!(i.template, Template::Op(_)))
                    .map(|i| MenuItem::command(op_id(&i.label)))
                    .collect();
                MenuItem::submenu_with_icon(c.name, c.icon, items)
            })
            .collect()
    });
}
