//! The dock's panels: the table, a plot, the activity timeline.

#[allow(unused_imports)]
use super::*;

/// What a panel of Analyze's dock shows.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PanelKind {
    Table,
    Plot(usize),
    /// The activity timeline: what you and the agent did (kitchen-ui's timeline).
    Activity,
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
        });
        div().id("analyze-panel").track_focus(&self.focus).size_full().bg(color::panel()).child(body).into_any_element()
    }
}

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

    /// Plots close; the table only while a plot is left (a view always stays).
    fn closable(&self, cx: &gpui_kit::App) -> bool {
        match self.kind {
            PanelKind::Plot(_) | PanelKind::Activity => true,
            PanelKind::Table => self.analyze.upgrade().is_some_and(|a| !a.read(cx).plot_panels.is_empty()),
        }
    }

    fn on_removed(&mut self, _: &mut Window, cx: &mut Context<Self>) {
        let (a, kind) = (self.analyze.clone(), self.kind);
        cx.defer(move |cx| {
            let _ = a.update(cx, |a, cx| a.removed(kind, cx));
        });
    }
}

impl Panel for AnalyzePanel {
    fn zoom_control(&self, _: &gpui_kit::App) -> Option<gpui_kit::component::dock::PanelControl> {
        Some(gpui_kit::component::dock::PanelControl::Toolbar)
    }

    /// The shared tab buttons: a plot's kinds (a click switches this plot), the table's icon;
    /// then "+" (add a view or arrange them).
    fn toolbar_buttons(&mut self, _: &mut Window, cx: &mut Context<Self>) -> Option<Vec<Button>> {
        let a = self.analyze.clone();
        let add = {
            let a = a.clone();
            move |window: &mut Window, cx: &mut gpui_kit::App| {
                let _ = a.update(cx, |a, cx| a.open_dialog(window, cx));
            }
        };
        let _ = cx;
        Some(match self.kind {
            PanelKind::Table => container::tab_buttons(
                "analyze-table",
                &[ViewOption::new("Table", IconName::Table2, "The rows, filtered, searched and sorted")],
                Some(0),
                |_, _, _| {},
                add,
            ),
            PanelKind::Activity => container::tab_buttons(
                "analyze-activity",
                &[ViewOption::new("Activity", IconName::ChartGantt, "What you and the agent did")],
                Some(0),
                |_, _, _| {},
                add,
            ),
            PanelKind::Plot(id) => {
                let current = a
                    .upgrade()
                    .and_then(|a| a.read(cx).plots.iter().find(|p| p.id == id).map(|p| p.kind))
                    .and_then(|k| Plot::ALL.iter().position(|x| *x == k));
                let options: Vec<ViewOption> =
                    Plot::ALL.iter().map(|k| ViewOption::new(k.title(), k.icon(), k.hint())).collect();
                container::tab_buttons(
                    &format!("analyze-plot-{id}"),
                    &options,
                    current,
                    move |i, _, cx| {
                        let _ = a.update(cx, |a, cx| a.edit_plot(id, |p| p.kind = Plot::ALL[i], cx));
                    },
                    add,
                )
            }
        })
    }

    fn title(&mut self, _: &mut Window, cx: &mut Context<Self>) -> impl IntoElement {
        let text = match (self.kind, self.analyze.upgrade()) {
            (PanelKind::Table, _) => "Table".to_string(),
            (PanelKind::Activity, _) => "Activity".to_string(),
            (PanelKind::Plot(id), Some(a)) => a.read(cx).plot_title(id),
            _ => String::new(),
        };
        div().max_w(px(240.)).truncate().child(text)
    }
}
