//! The Analyze workspace: measurements as tables — the regions and shapes of the shown image,
//! its detected cells and tiles (with every measurement and the region each belongs to), and
//! the objects of every Measure result — that people can work with. On the left, the object
//! hierarchy (image ▸ regions ▸ the regions inside them, each with its cells): a click shows that
//! region's cells.
//! - each annotation row starts with a preview (the image around it, its outline drawn); a click
//!   shows it in Explore;
//! - the grid is kitchen-ui's `TableView`, fed a page at a time (`ModelRows`, the view-models'):
//!   sort by a column (click its name), a filter line (`area > 10; class = Tumor`: a column, then
//!   `> 10`, `10..50`, `= Tumor` or text it contains), a search over every column, "n of m";
//!   selecting rows selects their shapes or objects, and the selected rows' previews show above;
//! - plots of the rows shown (a histogram of a column, or two columns against each other);
//! - code on the table (VS Code's Data Wrangler): a Python or Rust cell run on the rows shown,
//!   whose result becomes the table shown; every run is a step, listed, re-run and exported.

use std::collections::{HashMap, HashSet};
use std::hash::{Hash, Hasher};
use std::sync::Arc;

use gpui_kit::assets::IconName;
use gpui_kit::base::Placement;
use gpui_kit::base::dock::{DockArea, DockLayout, Panel as BasePanel, PanelEvent};
use gpui_kit::component::button::{Button, ButtonVariants as _};
use gpui_kit::component::dock::{Panel, panel_handle};
use gpui_kit::component::input::{Input, InputEvent, InputState};
use kitchen_table::{
    DataFrameRows, RowView, Selection, TableEvent, TableOptions, TableView as Grid, ThumbnailState,
};
use kitchen_ui::widgets::{CodeLanguage, CodeView};

use crate::ui::container::{self, AddViewDialog, DialogEvent, ViewOption};
use crate::view::{ChannelDisplay, bgra_image, composite_bgra};
use gpui_kit::EventEmitter;
use gpui_kit::component::{Disableable as _, Icon, Selectable as _, Sizable as _, h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, AppContext as _, Context, Entity, FontWeight, InteractiveElement as _, IntoElement, KeyDownEvent,
    ParentElement as _, Render, RenderImage, SharedString, StatefulInteractiveElement as _, Styled as _, Subscription,
    Task, WeakEntity, Window, div, img, px,
};
use kitchen_dataframe::{ColumnData, Table as DataFrame, TableView as Model, parse_csv, parse_filters};
use lucem::io::Pyramid;

use crate::data::results::centroid_l0;
use crate::data::script::{self, Language};
use crate::data::store::{AppEvent, Store};
use crate::domain::annotation::{Annotation, rasterize};
use crate::domain::graph::NodeKind;
use crate::ui::theme::{self, color};
use crate::ui::widgets::{EmptyState, MenuSelect, Section, group_digits};
use kitchen_shell::{CommandSpec, MenuItem, MenuSpec, Registry};
use serde_json::json;

/// Preview side (px) and column width.
const PREVIEW: f32 = 44.;

/// A run of code on the table.
#[derive(Clone)]
struct Step {
    lang: Language,
    code: String,
    rows: usize,
}

/// A kind of plot view.
#[derive(Clone, Copy, PartialEq)]
pub(crate) enum Plot {
    Histogram,
    Scatter,
    Box,
    Counts,
}

impl Plot {
    const ALL: [Plot; 4] = [Plot::Histogram, Plot::Scatter, Plot::Box, Plot::Counts];

    fn title(self) -> &'static str {
        match self {
            Plot::Histogram => "Histogram",
            Plot::Scatter => "Scatter",
            Plot::Box => "Box plot",
            Plot::Counts => "Counts",
        }
    }

    fn hint(self) -> &'static str {
        match self {
            Plot::Histogram => "How one measurement is spread",
            Plot::Scatter => "One measurement against another",
            Plot::Box => "A measurement compared across groups (class…)",
            Plot::Counts => "How many rows each group has",
        }
    }

    fn icon(self) -> IconName {
        match self {
            Plot::Histogram => IconName::ChartColumn,
            Plot::Scatter => IconName::ChartScatter,
            Plot::Box => IconName::ChartCandlestick,
            Plot::Counts => IconName::ChartBar,
        }
    }

    /// Whether it splits the rows by a text column (always for box and counts; histograms and
    /// scatters only colour by one, when chosen).
    fn needs_group(self) -> bool {
        matches!(self, Plot::Box | Plot::Counts)
    }
}

/// A plot view of the table: it draws the rows the table shows (filters and search applied).
#[derive(Clone)]
pub(crate) struct PlotView {
    id: usize,
    kind: Plot,
    x: Option<String>,
    y: Option<String>,
    /// The text column the rows are split (or coloured) by; `None`: one group.
    group: Option<String>,
}

/// Groups drawn at most (the rest are "other").
const MAX_GROUPS: usize = 12;

/// The tabs of the detected objects (the others are Measure views' ids).
/// What the table shows.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct TableArgs {
    /// "shapes" (regions and shapes, the default), "cells" or "tiles".
    #[serde(default)]
    what: Option<String>,
}

/// A kind of plot.
#[derive(serde::Deserialize, schemars::JsonSchema)]
struct PlotArgs {
    /// "Histogram", "Scatter", "Box plot" or "Counts" (as the View menu names them).
    kind: String,
}

const CELLS: &str = "@cells";
const TILES: &str = "@tiles";
/// A table the page's runtime keeps (`server:<name>`).
const SERVER: &str = "server:";

pub struct AnalyzeView {
    store: Entity<Store>,
    /// `None`: regions and shapes; `@cells` / `@tiles`: detections; `Some(view)`: that view's
    /// objects.
    tab: Option<String>,
    /// The region whose objects (with those of the regions inside it) the Cells / Tiles tables
    /// show; `None`: the whole image.
    scope: Option<String>,
    /// The table and what it was made from; the one being made (off the UI thread).
    model: Option<(u64, Arc<Model>)>,
    /// The table shown, for code (Code's Console: there by name).
    frame: Option<(u64, Arc<DataFrame>)>,
    building: Option<(u64, Task<()>)>,
    /// The rows on screen: the table, its order, whether rows carry previews (read by the
    /// virtual list).
    shown: Option<(Arc<Model>, Arc<Vec<usize>>, bool)>,
    /// The rows that pass the filters and search (the table's order), kept until one of them or
    /// the table changes: never worked out again on a frame where nothing changed.
    order_cache: Option<(u64, Arc<Vec<usize>>)>,
    /// The grid (kitchen-table's), its rows' source and what that was made from.
    grid: Entity<Grid>,
    grid_rows: Option<(u64, Arc<DataFrameRows>)>,
    /// The tables the page's runtime keeps (a page served by `lucem runtime --web`), and those
    /// loaded.
    server_tables: Vec<String>,
    server_frames: HashMap<String, DataFrame>,
    server_asked: HashSet<String>,
    /// The filter line (`area > 10; class = Tumor`) and the search over every column.
    filter: Entity<InputState>,
    search: Entity<InputState>,
    /// Previews by annotation id and version; what is being made.
    previews: HashMap<String, Arc<RenderImage>>,
    pending: HashSet<String>,
    preview_task: Option<Task<()>>,
    /// The plot views (each a panel of the dock).
    pub(crate) plots: Vec<PlotView>,
    /// Each plot's chart (kitchen-plot's view) and what it was built from.
    plot_charts: HashMap<usize, (u64, Entity<kitchen_plot::gpui::ChartView>)>,
    next_plot: usize,
    /// Explore's container: the table and the plots are views in this dock, dragged into tabs
    /// and splits; the table's panel (when shown) and each plot's.
    pub(crate) dock: Entity<DockArea>,
    pub(crate) table_panel: Option<Entity<AnalyzePanel>>,
    pub(crate) plot_panels: Vec<(usize, Entity<AnalyzePanel>)>,
    /// The activity timeline's panel, when shown, and the timeline (made when first shown).
    pub(crate) activity_panel: Option<Entity<AnalyzePanel>>,
    pub(crate) activity: Option<Entity<kitchen_ui::timeline::Timeline>>,
    /// The hierarchy (left) and the side pane (right) shown.
    show_hierarchy: bool,
    show_side: bool,
    /// What the table view shows above its rows (set by `render`).
    note: String,
    /// "Add view or container" open.
    dialog: Option<(Entity<AddViewDialog>, Subscription)>,
    /// The project layout restored last (the Store's `layout_rev`), and the views saved last.
    layout_seen: u64,
    layout_saved: Option<crate::data::layout::AnalyzeLayout>,
    // Code on the table
    code_open: bool,
    lang: Language,
    editor: Entity<CodeView>,
    steps: Vec<Step>,
    /// The last result, shown instead of the source while `show_result`.
    result: Option<(u64, DataFrame)>,
    show_result: bool,
    running: bool,
    code_error: Option<String>,
    _subs: Vec<Subscription>,
}

/// ty for the table's code box (a file not on disk in the project's `.lucem/`), when it is on.
pub(super) fn attach_server(editor: &Entity<CodeView>, language: CodeLanguage, store: &Entity<Store>, cx: &mut App) {
    let root = store.read(cx).folder().map(|f| lucem_app_viewmodels::data::project_layout(&f).app_dir());
    let root = root.unwrap_or_else(|| std::env::temp_dir().join("lucem-table-code"));
    kitchen_editor::inline_lsp::attach(editor, language, &root, "table_steps", Default::default(), cx);
}

impl AnalyzeView {
    /// The table shown, for code: (its name, the table, its version).
    pub fn console_table(&self) -> Option<(String, Arc<DataFrame>, String)> {
        let (key, frame) = self.frame.as_ref()?;
        let name = match (self.show_result && self.result.is_some(), self.tab.as_deref()) {
            (true, _) => "result".to_string(),
            (_, None) => "regions".to_string(),
            (_, Some(CELLS)) => "cells".to_string(),
            (_, Some(TILES)) => "tiles".to_string(),
            (_, Some(t)) => t.strip_prefix(SERVER).unwrap_or(t).to_string(),
        };
        Some((name, frame.clone(), key.to_string()))
    }

    pub fn new(store: Entity<Store>, window: &mut Window, cx: &mut Context<Self>) -> Self {
        let search = cx.new(|cx| InputState::new(window, cx).placeholder("Search every column…"));
        let filter = cx.new(|cx| InputState::new(window, cx).placeholder("Filter: area > 10; class = Tumor"));
        let grid = cx.new(|_| {
            Grid::new("analyze-grid")
                .with_options(TableOptions::default().selection(Selection::Multiple))
        });
        let editor = cx.new(|cx| {
            CodeView::new(CodeLanguage::Python, script::table_template(Language::Python), window, cx).editable(true)
        });
        attach_server(&editor, CodeLanguage::Python, &store, cx);
        let subs = vec![
            cx.subscribe(&store, |_, _, e: &AppEvent, cx| {
                if matches!(e, AppEvent::Document(_) | AppEvent::Results) {
                    cx.notify();
                }
            }),
            cx.subscribe(&search, |_, _, _: &InputEvent, cx| cx.notify()),
            cx.subscribe(&filter, |_, _, _: &InputEvent, cx| cx.notify()),
            // Rows picked in the grid: their shapes (revealed in Explore) or objects selected
            cx.subscribe(&grid, |a, _, e: &TableEvent, cx| {
                if let TableEvent::RowsSelected(rows) = e {
                    a.select_rows(rows, cx);
                }
                cx.notify();
            }),
        ];
        let me = cx.weak_entity();
        let dock = container::new_dock("analyze", window, cx);
        let table_panel = cx.new(|cx| AnalyzePanel::new(me, PanelKind::Table, cx));
        dock.update(cx, |d, cx| {
            d.set_center(DockLayout::tabs().panel_view(panel_handle(table_panel.clone()), cx), window, cx)
        });
        #[allow(unused_mut)]
        let mut this = Self {
            dock,
            table_panel: Some(table_panel),
            activity_panel: None,
            activity: None,
            plot_panels: Vec::new(),
            show_hierarchy: true,
            show_side: true,
            note: String::new(),
            dialog: None,
            layout_seen: 0,
            layout_saved: None,
            store,
            tab: None,
            scope: None,
            model: None,
            frame: None,
            building: None,
            shown: None,
            order_cache: None,
            grid,
            grid_rows: None,
            server_tables: Vec::new(),
            server_frames: HashMap::new(),
            server_asked: HashSet::new(),
            filter,
            search,
            previews: HashMap::new(),
            pending: HashSet::new(),
            preview_task: None,
            plots: Vec::new(),
            plot_charts: HashMap::new(),
            next_plot: 1,
            code_open: false,
            lang: Language::Python,
            editor,
            steps: Vec::new(),
            result: None,
            show_result: false,
            running: false,
            code_error: None,
            _subs: subs,
        };
        #[cfg(target_family = "wasm")]
        this.refresh_server_tables(cx);
        this
    }

    /// Lists the tables the page's runtime keeps.
    #[cfg(target_family = "wasm")]
    fn refresh_server_tables(&mut self, cx: &mut Context<Self>) {
        if crate::data::remote::runs_alone() {
            return;
        }
        cx.spawn(async move |this, cx| {
            let res = crate::data::server_api::list_server_tables().await;
            let _ = this.update(cx, |a, cx| {
                match res {
                    Ok(list) => a.server_tables = list.into_iter().map(|t| t.name).collect(),
                    Err(e) => a.store.update(cx, |s, cx| s.set_status(format!("The server's tables: {e}"), cx)),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Loads a table the page's runtime keeps (once).
    #[allow(unused_variables)]
    fn load_server_table(&mut self, name: String, cx: &mut Context<Self>) {
        #[cfg(target_family = "wasm")]
        cx.spawn(async move |this, cx| {
            let res = crate::data::server_api::fetch_server_table(&name).await;
            let _ = this.update(cx, |a, cx| {
                match res.and_then(|t| {
                    let mut csv = t.columns.iter().map(|c| kitchen_dataframe::cell(c)).collect::<Vec<_>>().join(",");
                    for row in &t.rows {
                        csv.push('\n');
                        csv.push_str(&row.iter().map(|c| kitchen_dataframe::cell(c)).collect::<Vec<_>>().join(","));
                    }
                    parse_csv(&csv).map_err(|e| e.to_string())
                }) {
                    Ok(df) => {
                        a.server_frames.insert(name, df);
                    }
                    Err(e) => a.store.update(cx, |s, cx| s.set_status(format!("{name}: {e}"), cx)),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// The annotations of the shown image as a frame.
    /// The hierarchy as a tree: the image, then its regions and those inside them, each with
    /// the cells it holds; a click shows that region's cells.
    fn hierarchy_pane(&self, cx: &mut Context<Self>) -> impl IntoElement + use<> {
        let s = self.store.read(cx);
        let img = s.doc.active_image.clone().unwrap_or_default();
        let n_cells = s.objects.cell_count(&img);
        let anns: Vec<Annotation> = s.doc.annotations_of(&img).cloned().collect();
        let colors: HashMap<String, [u8; 3]> = s.doc.classes.iter().map(|c| (c.name.clone(), c.color)).collect();
        let notes: HashMap<String, String> = anns
            .iter()
            .map(|a| {
                (
                    a.id.clone(),
                    if a.note.is_empty() {
                        format!("{} {}", a.shape.kind(), a.id)
                    } else {
                        a.note.lines().next().unwrap_or_default().to_string()
                    },
                )
            })
            .collect();
        // Built off the UI thread with the tables (empty until then)
        let h = s.hierarchy_if_current(&img).unwrap_or_default();
        let in_sub = |id: &str| h.in_subtree.get(id).copied().unwrap_or(0);
        let me = cx.entity().downgrade();
        let scope = self.scope.clone();
        let on_cells = self.tab.as_deref() == Some(CELLS);
        let row = |key: Option<String>, depth: usize, color: Option<[u8; 3]>, name: String, count: usize| {
            let me = me.clone();
            let selected = on_cells && scope == key;
            h_flex()
                .id(SharedString::from(format!("hier-{}", key.clone().unwrap_or_else(|| "image".into()))))
                .h(px(26.))
                .pl(px(theme::XS + depth as f32 * 14.0))
                .pr(px(theme::XS))
                .gap(px(theme::SM))
                .rounded(px(4.))
                .cursor_pointer()
                .when(selected, |d| d.bg(color::accent().opacity(0.3)))
                .when(!selected, |d| d.hover(|d| d.bg(color::control())))
                .child(match color {
                    Some(c) => crate::ui::widgets::swatch(c, 10.).into_any_element(),
                    None => Icon::new(IconName::Image).small().into_any_element(),
                })
                .child(div().flex_1().min_w_0().truncate().text_sm().child(name))
                .child(div().flex_none().text_xs().text_color(color::text_muted()).child(if count > 0 {
                    format!("{} cells", group_digits(count))
                } else {
                    String::new()
                }))
                .on_click(move |_, _, cx| {
                    let key = key.clone();
                    let _ = me.update(cx, |a, cx| {
                        a.tab = Some(CELLS.to_string());
                        a.scope = key;
                        a.show_result = false;
                        cx.notify();
                    });
                })
        };
        let mut col = v_flex()
            .gap(px(1.))
            .child(div().text_base().font_weight(FontWeight::SEMIBOLD).pb(px(theme::XS)).child("Hierarchy"))
            .child(row(None, 0, None, s.doc.active().map_or("Image".to_string(), |i| i.name.clone()), n_cells));
        // Depth first, largest first at each level
        let mut stack: Vec<(String, usize)> = h.children(None).iter().rev().map(|r| (r.id.clone(), 1)).collect();
        let mut shown = 0;
        while let Some((id, depth)) = stack.pop() {
            if shown > 300 {
                col = col.child(
                    div().text_xs().text_color(color::text_muted()).child("… more regions (filter the Regions table)"),
                );
                break;
            }
            shown += 1;
            let class = h.regions.iter().find(|r| r.id == id).map(|r| r.class.clone()).unwrap_or_default();
            col = col.child(row(
                Some(id.clone()),
                depth,
                Some(colors.get(&class).copied().unwrap_or([150, 150, 150])),
                notes.get(&id).cloned().unwrap_or(id.clone()),
                in_sub(&id),
            ));
            for c in h.children(Some(&id)).iter().rev() {
                stack.push((c.id.clone(), depth + 1));
            }
        }
        if h.regions.is_empty() {
            col = col.child(div().text_xs().text_color(color::text_muted()).child("Draw regions to group the cells."));
        }
        col
    }

    /// What a Measure result's table is made from (its rows are shared, no copy) and the image's
    /// pixel size: the table itself is made off the UI thread ([`measure_frame`]).
    fn measure_source(
        &self,
        view: &str,
        cx: &Context<Self>,
    ) -> Option<(crate::data::results::TableResult, Option<f64>)> {
        let s = self.store.read(cx);
        let a = s.analysis.as_ref()?;
        let t = a.tables.get(view)?.clone();
        Some((t, s.pyramids.get(&a.image).and_then(|p| p.pixel_size_um)))
    }
}

impl AnalyzeView {
    /// What the shown table was made from (it is built again when this changes).
    fn source_key(&self, cx: &Context<Self>) -> u64 {
        let s = self.store.read(cx);
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (
            &self.tab,
            &self.scope,
            s.objects.rev,
            s.annotations_rev,
            s.doc.active_image.clone(),
            s.analysis.as_ref().map(|a| a.key),
            self.show_result,
            self.result.as_ref().map(|r| r.0),
        )
            .hash(&mut h);
        h.finish()
    }

    /// The table shown: the last code result, or the source. A new table is made off the UI
    /// thread; the one before stays on screen meanwhile.
    fn model(&mut self, cx: &mut Context<Self>) -> Option<Arc<Model>> {
        let key = self.source_key(cx);
        if let Some((k, m)) = &self.model
            && *k == key
        {
            return Some(m.clone());
        }
        if self.building.as_ref().is_some_and(|(k, _)| *k == key) {
            return self.model.as_ref().map(|(_, m)| m.clone());
        }
        enum Source {
            Ready(DataFrame),
            Measure(crate::data::results::TableResult, Option<f64>),
            Regions(Snapshot),
            Detections(Snapshot, bool, Option<String>),
        }
        // A table of the runtime's is loaded once, then shown
        if let Some(name) = self.tab.as_deref().and_then(|t| t.strip_prefix(SERVER)).map(str::to_string)
            && !self.server_frames.contains_key(&name)
            && self.server_asked.insert(name.clone())
        {
            self.load_server_table(name, cx);
        }
        let source = match (&self.result, self.show_result, &self.tab) {
            (Some((_, df)), true, _) => Some(Source::Ready(df.clone())),
            (_, _, None) => self.snapshot(cx).map(Source::Regions),
            (_, _, Some(v)) if v == CELLS => {
                self.snapshot(cx).map(|s| Source::Detections(s, false, self.scope.clone()))
            }
            (_, _, Some(v)) if v == TILES => self.snapshot(cx).map(|s| Source::Detections(s, true, self.scope.clone())),
            (_, _, Some(v)) if v.starts_with(SERVER) => {
                self.server_frames.get(&v[SERVER.len()..]).cloned().map(Source::Ready)
            }
            (_, _, Some(v)) => self.measure_source(v, cx).map(|(t, um)| Source::Measure(t, um)),
        };
        let Some(source) = source else {
            self.model = None;
            self.frame = None;
            return None;
        };
        // The table, the hierarchy it needs and the model, all off the UI thread
        let store = self.store.clone();
        let work = cx.background_spawn(async move {
            let (df, kept) = match source {
                Source::Ready(df) => (Some(df), None),
                Source::Measure(t, um) => (measure_frame(&t, um), None),
                Source::Regions(snap) => {
                    let h = snap.hierarchy();
                    (annotations_frame(&snap, &h), Some((snap.image, snap.revisions, h)))
                }
                Source::Detections(snap, tiles, scope) => {
                    let h = snap.hierarchy();
                    (detections_frame(&snap, &h, tiles, scope.as_ref()), Some((snap.image, snap.revisions, h)))
                }
            };
            (df.map(|df| (Arc::new(Model::of(&df)), Arc::new(df))), kept)
        });
        let task = cx.spawn(async move |this, cx| {
            let (m, kept) = work.await;
            // The hierarchy built here serves the canvas and the hierarchy pane too
            if let Some((image, revisions, h)) = kept {
                store.update(cx, |s, _| s.keep_hierarchy(&image, revisions, h));
            }
            let _ = this.update(cx, |a, cx| {
                a.model = m.as_ref().map(|(m, _)| (key, m.clone()));
                a.frame = m.map(|(_, f)| (key, f));
                a.building = None;
                cx.notify();
            });
        });
        self.building = Some((key, task));
        self.model.as_ref().map(|(_, m)| m.clone())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filters_read_ranges_comparisons_and_text() {
        let df = parse_csv("id,class,area\na1,Tumor,12.5\na2,Stroma,3\na3,Tumor,40\n").unwrap();
        let m = Model::of(&df);
        assert!(m.numeric[2] && !m.numeric[1]);
        assert_eq!(m.order(&[(2, "> 10".into())], "", None), vec![0, 2]);
        assert_eq!(m.order(&[(2, "1..20".into())], "", None), vec![0, 1]);
        assert_eq!(m.order(&[(1, "= stroma".into())], "", None), vec![1]);
        assert_eq!(m.order(&[], "tum", Some((2, true))), vec![2, 0]);
        assert_eq!(kitchen_dataframe::split_csv("a,\"b,c\",\"d\"\"e\""), vec!["a", "b,c", "d\"e"]);
    }
}

mod frames;
#[allow(unused_imports)]
pub use frames::*;
mod grid;
#[allow(unused_imports)]
pub use grid::*;
mod code;
#[allow(unused_imports)]
pub use code::*;
mod docking;
#[allow(unused_imports)]
pub use docking::*;
mod actions;
#[allow(unused_imports)]
pub use actions::*;
mod plots;
#[allow(unused_imports)]
pub use plots::*;
mod render;
#[allow(unused_imports)]
pub use render::*;
mod panel;
#[allow(unused_imports)]
pub use panel::*;
mod thumbnails;
