//! Analyze's commands, search providers, menus, and the layout saved with the project.

#[allow(unused_imports)]
use super::*;

impl AnalyzeView {
    /// Analyze's commands (kitchen-shell): what the table shows, its export, the views.
    pub fn commands(this: WeakEntity<Self>) -> Vec<CommandSpec> {
        let with = |f: fn(&mut Self, &mut Window, &mut Context<Self>)| {
            let this = this.clone();
            move |window: &mut Window, cx: &mut App| {
                let _ = this.update(cx, |a, cx| f(a, window, cx));
            }
        };
        let flag = |f: fn(&Self) -> bool| {
            let this = this.clone();
            move |cx: &App| this.upgrade().is_some_and(|a| f(a.read(cx)))
        };
        let (show, plot, table_off) = (this.clone(), this.clone(), this.clone());
        vec![
            CommandSpec::with_args::<TableArgs>(
                "analyze.show",
                "Show in the table",
                IconName::Table2,
                move |a, _, cx| {
                    let to = match a.what.as_deref() {
                        None | Some("shapes") => None,
                        Some("cells") => Some(CELLS.to_string()),
                        Some("tiles") => Some(TILES.to_string()),
                        Some(other) => return Err(format!("no table {other:?}: shapes, cells or tiles")),
                    };
                    show.update(cx, |a, cx| {
                        a.tab = to;
                        a.show_result = false;
                        a.grid.update(cx, |g, cx| g.set_sort(None, cx));
                        cx.notify();
                    })
                    .map_err(|e| e.to_string())?;
                    Ok(serde_json::Value::Null)
                },
            )
            .group("Analyze")
            .hint("Regions and shapes, the cells or the tiles")
            .read_only(),
            CommandSpec::new(
                "analyze.export_csv",
                "Export CSV…",
                IconName::Download,
                with(|a, _, cx| {
                    if let Some((m, _, _)) = a.shown.clone() {
                        let order = a.order(&m, cx);
                        let csv = m.csv(&order);
                        a.export(csv, "table", order.len(), cx);
                    }
                }),
            )
            .group("Analyze")
            .hint("The table as it is shown (sorted and filtered)"),
            CommandSpec::new(
                "analyze.add_dialog",
                "Add view or container…",
                IconName::Plus,
                with(|a, window, cx| a.open_dialog(window, cx)),
            )
            .group("Analyze")
            .hint("A table, a plot or a container"),
            CommandSpec::new(
                "analyze.add_table",
                "Table",
                IconName::Table2,
                with(|a, window, cx| a.add_table(window, cx)),
            )
            .group("Analyze")
            .hint("The measurement table as a view")
            .enabled(move |cx| {
                if table_off.upgrade().is_some_and(|a| a.read(cx).table_panel.is_some()) {
                    Err("The table is shown".into())
                } else {
                    Ok(())
                }
            }),
            CommandSpec::with_args::<PlotArgs>(
                "analyze.add_plot",
                "Add a plot",
                IconName::ChartColumn,
                move |a, window, cx| {
                    let live = || PlotKind::live().iter().map(|k| k.name()).collect::<Vec<_>>().join(", ");
                    let kind = PlotKind::parse(&a.kind)
                        .filter(|k| k.drawn_live())
                        .ok_or_else(|| format!("no plot {:?} here (plots: {})", a.kind, live()))?;
                    plot.update(cx, |p, cx| p.add_plot(kind, window, cx)).map_err(|e| e.to_string())?;
                    Ok(serde_json::Value::Null)
                },
            )
            .group("Analyze")
            .hint("Any plot kitchen-plot draws live: histogram, density, ECDF, box, violin, bars, scatter, hexbin, line, area, correlations…"),
            CommandSpec::new(
                "analyze.add_activity",
                "Activity timeline",
                IconName::ChartGantt,
                with(|a, window, cx| a.add_activity(window, cx)),
            )
            .group("Analyze")
            .hint("What you and the agent did, as episodes over time, with where each thing came from")
            .read_only(),
            CommandSpec::new(
                "analyze.hierarchy",
                "Hierarchy",
                IconName::PanelLeft,
                with(|a, _, cx| {
                    a.show_hierarchy = !a.show_hierarchy;
                    cx.notify();
                }),
            )
            .group("Analyze")
            .hint("The objects as a tree")
            .checked(flag(|a| a.show_hierarchy)),
            CommandSpec::new(
                "analyze.side",
                "Selection, summary and steps",
                IconName::PanelRight,
                with(|a, _, cx| {
                    a.show_side = !a.show_side;
                    cx.notify();
                }),
            )
            .group("Analyze")
            .hint("The side panel")
            .checked(flag(|a| a.show_side)),
        ]
    }

    /// Analyze's menu providers: the tables with their sizes, the plots.
    pub fn provide(registry: &Registry, this: WeakEntity<Self>) {
        let me = this;
        registry.provide("analyze.tables", move |cx| {
            let Some(a) = me.upgrade() else { return vec![] };
            let a = a.read(cx);
            let s = a.store.read(cx);
            let img = s.doc.active_image.clone().unwrap_or_default();
            let (n_cells, n_tiles) =
                (s.objects.cells.get(&img).map_or(0, |v| v.len()), s.objects.tiles.get(&img).map_or(0, |v| v.len()));
            let tab = a.tab.as_deref();
            let mut out = vec![
                MenuItem::run("Regions and shapes", "analyze.show", json!({}))
                    .icon(IconName::Shapes)
                    .checked(tab.is_none()),
            ];
            if n_cells > 0 {
                out.push(
                    MenuItem::run(
                        format!("Cells · {}", group_digits(n_cells)),
                        "analyze.show",
                        json!({"what": "cells"}),
                    )
                    .icon(IconName::Sparkles)
                    .checked(tab == Some(CELLS)),
                );
            }
            if n_tiles > 0 {
                out.push(
                    MenuItem::run(
                        format!("Tiles · {}", group_digits(n_tiles)),
                        "analyze.show",
                        json!({"what": "tiles"}),
                    )
                    .icon(IconName::Grid3x3)
                    .checked(tab == Some(TILES)),
                );
            }
            out
        });
        // The plots by family (Distribution, Correlation, …), a submenu each, as kitchen-plot's
        // catalog groups them
        registry.provide("analyze.plots", |_| {
            let mut out = Vec::new();
            for family in kitchen_plot::catalog::Family::ALL {
                let live: Vec<PlotKind> = family.plots().into_iter().filter(|k| k.drawn_live()).collect();
                if live.is_empty() {
                    continue;
                }
                let icon = plot_icon(live[0]);
                let items = live
                    .into_iter()
                    .map(|k| {
                        MenuItem::run(
                            format!("{}   {}", k.label(), k.hint()),
                            "analyze.add_plot",
                            json!({"kind": k.name()}),
                        )
                        .icon(plot_icon(k))
                    })
                    .collect();
                out.push(MenuItem::submenu_with_icon(family.label(), icon, items));
            }
            out
        });
    }

    /// Analyze's menus (in the frame's menu row while Analyze is shown): Edit, Table, View.
    pub fn menu_specs() -> Vec<MenuSpec> {
        let c = MenuItem::command;
        vec![
            MenuSpec::new("Edit", vec![c("edit.undo"), c("edit.redo")]),
            MenuSpec::new(
                "Table",
                vec![
                    MenuItem::label("Show"),
                    MenuItem::provided("analyze.tables"),
                    MenuItem::Separator,
                    c("analyze.export_csv"),
                    c("analyze.code"),
                ],
            ),
            MenuSpec::new(
                "View",
                vec![
                    c("analyze.add_dialog"),
                    MenuItem::Separator,
                    MenuItem::label("Add a view"),
                    c("analyze.add_table"),
                    MenuItem::provided("analyze.plots"),
                    c("analyze.add_activity"),
                    MenuItem::Separator,
                    c("analyze.hierarchy"),
                    c("analyze.side"),
                ],
            ),
        ]
    }

    /// Its views as `layout.json` keeps them.
    pub(super) fn layout(&self) -> crate::data::layout::AnalyzeLayout {
        crate::data::layout::AnalyzeLayout {
            table: self.table_panel.is_some(),
            plots: self
                .plots
                .iter()
                .map(|p| crate::data::layout::PlotLayout {
                    kind: p.kind.name(),
                    x: p.mapping.x.clone(),
                    y: p.mapping.y.clone(),
                    z: p.mapping.z.clone(),
                    group: p.mapping.group.clone(),
                    columns: p.mapping.columns.clone(),
                })
                .collect(),
            hierarchy: self.show_hierarchy,
            side: self.show_side,
            code: self.code_open,
        }
    }

    /// The views a project saved: its plots (with their columns), the table, the side panels.
    pub(super) fn restore_layout(
        &mut self,
        l: crate::data::layout::AnalyzeLayout,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let old: Vec<Entity<AnalyzePanel>> = self.plot_panels.drain(..).map(|(_, p)| p).collect();
        self.plots.clear();
        self.dock.update(cx, |d, cx| {
            for p in old {
                d.remove_panel(p, window, cx);
            }
        });
        for spec in &l.plots {
            // Its name, or an older lucem's title ("Box plot", "Counts")
            let Some(kind) = PlotKind::parse(&spec.kind).filter(|k| k.drawn_live()) else { continue };
            self.add_plot(kind, window, cx);
            if let Some(p) = self.plots.last_mut() {
                p.mapping = kitchen_plot::table::Mapping {
                    x: spec.x.clone(),
                    y: spec.y.clone(),
                    z: spec.z.clone(),
                    group: spec.group.clone(),
                    columns: spec.columns.clone(),
                };
                // An older histogram's measure was its x; a histogram's is its y now
                if kind == PlotKind::Histogram && p.mapping.y.is_none() {
                    p.mapping.y = p.mapping.x.take();
                }
            }
        }
        match (&self.table_panel, l.table) {
            (Some(t), false) if !self.plot_panels.is_empty() => {
                let t = t.clone();
                self.dock.update(cx, |d, cx| d.remove_panel(t, window, cx));
                self.table_panel = None;
            }
            (None, true) => self.add_table(window, cx),
            _ => {}
        }
        (self.show_hierarchy, self.show_side, self.code_open) = (l.hierarchy, l.side, l.code);
        cx.notify();
    }

    /// A plot's tab title: its kind and columns.
    pub(super) fn plot_title(&self, id: usize) -> String {
        match self.plots.iter().find(|p| p.id == id) {
            Some(p) => {
                let m = &p.mapping;
                match (p.kind.numeric_x(), &m.x, &m.y) {
                    (true, Some(x), Some(y)) => format!("{} · {y} by {x}", p.kind.label()),
                    (_, _, Some(y)) => format!("{} · {y}", p.kind.label()),
                    _ => p.kind.label().to_string(),
                }
            }
            None => "Plot".into(),
        }
    }

    pub(super) fn edit_plot(&mut self, id: usize, f: impl FnOnce(&mut PlotView), cx: &mut Context<Self>) {
        if let Some(p) = self.plots.iter_mut().find(|p| p.id == id) {
            f(p);
            cx.notify();
        }
    }
}
