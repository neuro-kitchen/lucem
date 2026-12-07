//! Analyze's dock: plots, the activity timeline, adding views, arranging them, the table's view.

#[allow(unused_imports)]
use super::*;

impl AnalyzeView {
    // ------------------------------------------------------------------------
    // Drawing
    // ------------------------------------------------------------------------

    /// A histogram of a column, or two columns against each other, over the rows shown.
    /// Adds a plot view of `kind`, its columns chosen from the table.
    /// A new plot view: under the table for the first, then to the right of the last plot.
    pub(crate) fn add_plot(&mut self, kind: Plot, window: &mut Window, cx: &mut Context<Self>) {
        let id = self.next_plot;
        self.next_plot += 1;
        self.plots.push(PlotView { id, kind, x: None, y: None, group: None });
        let me = cx.weak_entity();
        let panel = cx.new(|cx| AnalyzePanel::new(me, PanelKind::Plot(id), cx));
        let next_to = self
            .plot_panels
            .last()
            .map(|(_, p)| (p.entity_id(), Placement::Right))
            .or_else(|| self.table_panel.as_ref().map(|p| (p.entity_id(), Placement::Bottom)));
        self.plot_panels.push((id, panel.clone()));
        self.place(panel, next_to, window, cx);
    }

    /// The table view back (after it was closed), to the left of the plots.
    pub(crate) fn add_table(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.table_panel.is_some() {
            return;
        }
        let me = cx.weak_entity();
        let panel = cx.new(|cx| AnalyzePanel::new(me, PanelKind::Table, cx));
        let next_to = self.plot_panels.first().map(|(_, p)| (p.entity_id(), Placement::Left));
        self.table_panel = Some(panel.clone());
        self.place(panel, next_to, window, cx);
    }

    pub(super) fn place(
        &mut self,
        panel: Entity<AnalyzePanel>,
        next_to: Option<(gpui_kit::EntityId, Placement)>,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        container::add_beside(&self.dock, panel, next_to, window, cx);
        cx.notify();
    }

    /// Analyze's views for the dialog: the table (once), then the plots.
    pub(super) fn view_options(&self) -> Vec<ViewOption> {
        let table = ViewOption::new("Table", IconName::Table2, "The rows, filtered, searched and sorted");
        let mut out = vec![if self.table_panel.is_some() { table.unavailable("Already shown") } else { table }];
        out.extend(Plot::ALL.iter().map(|k| ViewOption::new(k.title(), k.icon(), k.hint())));
        let activity =
            ViewOption::new("Activity", IconName::ChartGantt, "What you and the agent did, as a timeline of episodes");
        out.push(if self.activity_panel.is_some() { activity.unavailable("Already shown") } else { activity });
        out
    }

    /// Shows the activity timeline beside the other views.
    pub(crate) fn add_activity(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        if self.activity_panel.is_some() {
            return;
        }
        if self.activity.is_none() {
            self.activity = Some(kitchen_shell::activity::view("What you and the agent did", cx));
        }
        let me = cx.weak_entity();
        let panel = cx.new(|cx| AnalyzePanel::new(me, PanelKind::Activity, cx));
        let next_to = self
            .plot_panels
            .last()
            .map(|(_, p)| (p.entity_id(), Placement::Bottom))
            .or_else(|| self.table_panel.as_ref().map(|p| (p.entity_id(), Placement::Bottom)));
        self.activity_panel = Some(panel.clone());
        self.place(panel, next_to, window, cx);
    }

    pub(super) fn activity_view(&mut self, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        if self.activity.is_none() {
            self.activity = Some(kitchen_shell::activity::view("What you and the agent did", cx));
        }
        self.activity.clone().map(|t| t.into_any_element()).unwrap_or_else(|| div().into_any_element())
    }

    /// The shared "Add view or container" dialog.
    pub fn open_dialog(&mut self, window: &mut Window, cx: &mut Context<Self>) {
        let options = self.view_options();
        let dialog = cx.new(|cx| AddViewDialog::new(options, true, window, cx));
        let sub = cx.subscribe_in(&dialog, window, |this, _, e: &DialogEvent, window, cx| {
            this.dialog = None;
            match *e {
                DialogEvent::Arrange(how) => this.arrange(how, window, cx),
                DialogEvent::Add(0) => this.add_table(window, cx),
                DialogEvent::Add(i) if i <= Plot::ALL.len() => this.add_plot(Plot::ALL[i - 1], window, cx),
                DialogEvent::Add(_) => this.add_activity(window, cx),
                DialogEvent::Close => {}
            }
            cx.notify();
        });
        self.dialog = Some((dialog, sub));
        cx.notify();
    }

    /// Lays the views out as `how`: the table, then the plots.
    pub(crate) fn arrange(
        &mut self,
        how: crate::data::store::Arrangement,
        window: &mut Window,
        cx: &mut Context<Self>,
    ) {
        let panels: Vec<Entity<AnalyzePanel>> =
            self.table_panel.iter().cloned().chain(self.plot_panels.iter().map(|(_, p)| p.clone())).collect();
        if panels.is_empty() {
            return;
        }
        let layout = container::arranged(&panels, how, cx);
        self.dock.update(cx, |d, cx| d.set_center(layout, window, cx));
        cx.notify();
    }

    /// A view left the dock (closed from its tab).
    pub(crate) fn removed(&mut self, kind: PanelKind, cx: &mut Context<Self>) {
        match kind {
            PanelKind::Table => self.table_panel = None,
            PanelKind::Activity => self.activity_panel = None,
            PanelKind::Plot(id) => {
                self.plots.retain(|p| p.id != id);
                self.plot_panels.retain(|(i, _)| *i != id);
            }
        }
        cx.notify();
    }

    /// The table view's content: the note, the selected rows' previews, then the grid.
    pub(super) fn table_view(&mut self, _window: &mut Window, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let Some((m, _, with_previews)) = self.shown.clone() else {
            return div()
                .size_full()
                .p(px(theme::MD))
                .text_sm()
                .text_color(color::text_muted())
                .child("Making the table…")
                .into_any_element();
        };
        self.feed_grid(cx);
        let note = self.note.clone();
        // The selected rows' previews (the image around each, its outline drawn)
        let previews: Vec<Arc<RenderImage>> = if with_previews {
            let rows = self.grid.read(cx).selected_rows();
            rows.iter()
                .take(24)
                .filter_map(|&r| self.row_shape(&m, r, cx))
                .filter_map(|(a, _)| self.previews.get(&Self::preview_key(&a)).cloned())
                .collect()
        } else {
            Vec::new()
        };
        v_flex()
            .size_full()
            .bg(color::panel())
            .child(
                div()
                    .flex_none()
                    .px(px(theme::MD))
                    .py(px(theme::SM))
                    .text_xs()
                    .text_color(color::text_muted())
                    .child(note),
            )
            .when(!previews.is_empty(), |d| {
                d.child(
                    h_flex()
                        .id("analyze-previews")
                        .flex_none()
                        .px(px(theme::MD))
                        .pb(px(theme::SM))
                        .gap(px(theme::XS))
                        .overflow_x_scroll()
                        .children(previews.into_iter().map(|p| {
                            div()
                                .flex_none()
                                .size(px(PREVIEW))
                                .rounded(px(3.))
                                .overflow_hidden()
                                .bg(gpui_kit::black())
                                .child(img(p).size_full())
                        })),
                )
            })
            .child(div().flex_1().min_h_0().child(self.grid.clone()))
            .into_any_element()
    }

    /// A plot view's content.
    pub(super) fn plot_view(&mut self, id: usize, cx: &mut Context<Self>) -> gpui_kit::AnyElement {
        let (Some((m, order, _)), Some(v)) = (self.shown.clone(), self.plots.iter().find(|p| p.id == id).cloned())
        else {
            return div().into_any_element();
        };
        self.plot_card(&v, &m, &order, cx)
    }
}
