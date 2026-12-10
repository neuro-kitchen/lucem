//! The dock's panels: the table, a plot, the activity timeline, the Console on the table.

#[allow(unused_imports)]
use super::*;

/// What a panel of Analyze's dock shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PanelKind {
    Table,
    Plot(usize),
    /// The activity timeline: what you and the agent did (kitchen-ui's timeline).
    Activity,
    /// The Console on the table (kitchen-editor's, on the project's session): a view like the
    /// others, placed beside, above or under the table.
    Code,
}

/// A view of Analyze's dock (the table, or one plot): its content is drawn by the Analyze view,
/// which holds the table and the plots' settings.
pub struct AnalyzePanel {
    pub(super) analyze: gpui_kit::WeakEntity<AnalyzeView>,
    pub(super) kind: PanelKind,
    pub(super) focus: gpui_kit::FocusHandle,
    pub(super) watching: Option<Subscription>,
}

impl AnalyzePanel {
    pub(super) fn new(analyze: gpui_kit::WeakEntity<AnalyzeView>, kind: PanelKind, cx: &mut Context<Self>) -> Self {
        Self { analyze, kind, focus: cx.focus_handle(), watching: None }
    }
}

impl Render for AnalyzePanel {
    fn render(&mut self, window: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let Some(a) = self.analyze.upgrade() else { return div().into_any_element() };
        // Drawn again whenever the table or the plots' settings change
        if self.watching.is_none() {
            self.watching = Some(cx.observe(&a, |_, _, cx| cx.notify()));
        }
        let kind = self.kind;
        let body = a.update(cx, |a, cx| match kind {
            PanelKind::Table => a.table_view(window, cx),
            PanelKind::Plot(id) => a.plot_view(id, cx),
            PanelKind::Activity => a.activity_view(cx),
            PanelKind::Code => a.code_view(),
        });
        div().id("analyze-panel").track_focus(&self.focus).size_full().bg(color::panel()).child(body).into_any_element()
    }
}

/// What the Console view does, in the dialog and on its tab.
pub(super) const CODE_HINT: &str = "Python, Rust or SQL on the rows shown; its answer becomes the table shown";

impl EventEmitter<PanelEvent> for AnalyzePanel {}

impl gpui_kit::Focusable for AnalyzePanel {
    fn focus_handle(&self, _: &gpui_kit::App) -> gpui_kit::FocusHandle {
        self.focus.clone()
    }
}

impl BasePanel for AnalyzePanel {
    fn panel_name(&self) -> &'static str {
        "lucem-app.analyze"
    }

    /// Not by the dock: its "…" menu held only Close, so each tab has its own × instead
    /// ([`AnalyzePanel::can_close`]).
    fn closable(&self, _: &gpui_kit::App) -> bool {
        false
    }

    fn on_removed(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let (a, kind) = (self.analyze.clone(), self.kind);
        cx.defer(move |cx| {
            let _ = a.update(cx, |a, cx| a.removed(kind, cx));
        });
    }
}

impl AnalyzePanel {
    /// Plots close; the table only while a plot is left (a view always stays).
    pub(super) fn can_close(&self, cx: &gpui_kit::App) -> bool {
        match self.kind {
            PanelKind::Plot(_) | PanelKind::Activity | PanelKind::Code => true,
            PanelKind::Table => self.analyze.upgrade().is_some_and(|a| !a.read(cx).plot_panels.is_empty()),
        }
    }
}

impl Panel for AnalyzePanel {
    fn zoom_control(&self, _: &gpui_kit::App) -> Option<gpui_kit::component::dock::PanelControl> {
        Some(gpui_kit::component::dock::PanelControl::Toolbar)
    }

    /// A plot's kinds as one dropdown, grouped by family (beside the title).
    fn title_suffix(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Option<impl IntoElement> {
        let PanelKind::Plot(id) = self.kind else { return None };
        let a = self.analyze.clone();
        let live = PlotKind::live();
        let current = a
            .upgrade()
            .and_then(|a| a.read(cx).plots.iter().find(|p| p.id == id).map(|p| p.kind))
            .and_then(|k| live.iter().position(|x| *x == k));
        let groups = kitchen_plot::catalog::Family::ALL
            .iter()
            .filter_map(|f| {
                let options: Vec<(usize, kitchen_views::ViewOption)> = live
                    .iter()
                    .enumerate()
                    .filter(|(_, k)| k.family() == *f)
                    .map(|(i, k)| (i, kitchen_views::ViewOption::new(k.label(), plot_icon(*k), k.hint())))
                    .collect();
                (!options.is_empty()).then(|| kitchen_views::KindGroup { title: f.label().to_string(), options })
            })
            .collect();
        Some(kitchen_views::kind_menu(&format!("analyze-plot-{id}"), groups, current, move |i, _, cx| {
            let _ = a.update(cx, |a, cx| a.edit_plot(id, |p| p.kind = live[i], cx));
        }))
    }

    /// The tab's buttons: the table's, the Console's or the activity's icon; "+" (add a view or
    /// arrange them); × when it may close.
    fn toolbar_buttons(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Option<Vec<Button>> {
        let a = self.analyze.clone();
        let add = {
            let a = a.clone();
            move |window: &mut Window, cx: &mut gpui_kit::App| {
                let _ = a.update(cx, |a, cx| a.open_dialog(window, cx));
            }
        };
        let (key, options): (String, Vec<ViewOption>) = match self.kind {
            PanelKind::Table => (
                "analyze-table".into(),
                vec![ViewOption::new("Table", IconName::Table2, "The rows, filtered, searched and sorted")],
            ),
            PanelKind::Code => {
                ("analyze-code".into(), vec![ViewOption::new("Code", IconName::SquareTerminal, CODE_HINT)])
            }
            PanelKind::Activity => (
                "analyze-activity".into(),
                vec![ViewOption::new("Activity", IconName::ChartGantt, "What you and the agent did")],
            ),
            // Its kinds are the dropdown beside the title
            PanelKind::Plot(id) => (format!("analyze-plot-{id}"), Vec::new()),
        };
        let current = (!options.is_empty()).then_some(0);
        let mut buttons = container::tab_buttons(&key, &options, current, |_, _, _| {}, add);
        if self.can_close(cx) {
            let (kind, me) = (self.kind, cx.entity().downgrade());
            buttons.push(kitchen_views::close_button(&key, move |window, cx| {
                let Some(panel) = me.upgrade() else { return };
                let _ = a.update(cx, |a, cx| a.close_panel(kind, panel, window, cx));
            }));
        }
        Some(buttons)
    }

    fn title(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let text = match (self.kind, self.analyze.upgrade()) {
            (PanelKind::Table, _) => "Table".to_string(),
            (PanelKind::Activity, _) => "Activity".to_string(),
            (PanelKind::Code, _) => "Code on the table".to_string(),
            (PanelKind::Plot(id), Some(a)) => a.read(cx).plot_title(id),
            _ => String::new(),
        };
        div().max_w(px(240.)).truncate().child(text)
    }
}
