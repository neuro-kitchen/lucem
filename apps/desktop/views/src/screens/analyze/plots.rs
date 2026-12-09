//! Plots of the rows shown: any plot of kitchen-plot's catalog it draws live (histogram, density,
//! ECDF, box, violin, bars, scatter, hexbin, 2-D density, line, area, correlations), its columns
//! picked per input. kitchen-plot's table plots, so each zooms and pans and draws off the UI
//! thread.

#[allow(unused_imports)]
use super::*;
use kitchen_plot::gpui::ChartView;
use kitchen_plot::table::{self, Columns};
use kitchen_plot::{ChartGrid, Ink};

impl AnalyzeView {
    /// The colour of a group (`0xRRGGBB`): its class's colour when the column holds classes,
    /// else one of the class presets in turn.
    pub(super) fn group_rgb(&self, column: Option<&str>, groups: &[String], cx: &gpui_kit::App) -> Vec<u32> {
        let s = self.store.read(cx);
        let classes = column.is_some_and(|c| c.eq_ignore_ascii_case("class"));
        groups
            .iter()
            .enumerate()
            .map(|(i, g)| {
                let rgb = classes
                    .then(|| s.doc.classes.iter().find(|c| c.name == *g).map(|c| c.color))
                    .flatten()
                    .unwrap_or(crate::screens::explore::panels::display::CLASS_COLORS[i % 8].1);
                (rgb[0] as u32) << 16 | (rgb[1] as u32) << 8 | rgb[2] as u32
            })
            .collect()
    }

    /// One plot view: its kind, its columns (one field per input of the plot), the picture, a
    /// legend when split by groups. Drawn by kitchen-plot's table plots.
    pub(super) fn plot_card(
        &mut self,
        v: &PlotView,
        m: &Model,
        order: &[usize],
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let id = v.id;
        let cols = Columns { names: &m.names, numeric: &m.numeric, num: &m.num, text: &m.text };
        let mapping = table::resolve(v.kind, &v.mapping, &cols);
        // The chart, built again only when what it shows changed (kind, columns, rows, table)
        let mut key = std::collections::hash_map::DefaultHasher::new();
        (v.kind, &mapping, order.as_ptr() as usize, order.len(), m as *const Model as usize).hash(&mut key);
        let key = key.finish();
        let fresh = self.plot_charts.get(&id).is_none_or(|(k, _)| *k != key);
        // The groups (as the chart splits the rows) and their colours: a class's own when the
        // column holds classes, else the presets
        let names = table::groups::Split::new(&cols, mapping.group.as_ref().and_then(|g| cols.index(g)), order).names;
        let rgb = self.group_rgb(mapping.group.as_deref(), &names, cx);
        let drawn = fresh.then(|| {
            let ink = |g: usize, name: Option<&str>| match name {
                Some(_) => rgb.get(g).map_or(Ink::Series(g), |&c| Ink::Rgb(c)),
                None => Ink::Series(0),
            };
            table::chart(v.kind, &mapping, &cols, order, &ink)
        });
        let chart = drawn.and_then(|d| d.chart);
        let grid = Arc::new(chart.map(ChartGrid::one).unwrap_or_else(|| ChartGrid::of(Vec::new(), 1)));
        let view = match self.plot_charts.get(&id) {
            Some((_, view)) => {
                if fresh {
                    view.update(cx, |c, cx| c.set_chart(grid, false, cx));
                }
                view.clone()
            }
            None => cx.new(|cx| ChartView::new(grid, cx)),
        };
        self.plot_charts.insert(id, (key, view.clone()));
        let colors: Vec<gpui_kit::Hsla> = rgb.iter().map(|&c| gpui_kit::rgb(c).into()).collect();
        let picture = div().flex_1().min_h_0().w_full().child(view);
        let me = cx.entity().downgrade();
        // One field per input of the plot: its columns of the fitting kind; an optional one
        // can stay empty ("none", "Count of rows", "Row order")
        let (numbers, texts) = (cols.numbers(), cols.texts());
        let mut fields = h_flex().flex_wrap().gap_x(px(theme::MD)).gap_y(px(theme::XS));
        for role in v.kind.inputs() {
            if role.param == "columns" {
                // Several measures: every number column (at most 16) for now
                fields = fields.child(
                    div()
                        .text_xs()
                        .text_color(color::text_muted())
                        .child(format!("{}: {} number columns", role.label, mapping.columns.len())),
                );
                continue;
            }
            let options = if role.accepts(true) { numbers.clone() } else { texts.clone() };
            let current = match role.param {
                "x" => mapping.x.clone(),
                "y" => mapping.y.clone(),
                "z" => mapping.z.clone(),
                _ => mapping.group.clone(),
            };
            let none = role.optional.then_some(role.when_empty);
            let mut labels: Vec<SharedString> = none.iter().map(|n| SharedString::from(*n)).collect();
            labels.extend(options.iter().map(|n| SharedString::from(n.clone())));
            let off = none.is_some() as usize;
            let sel = match &current {
                Some(c) => options.iter().position(|n| n == c).map(|i| i + off),
                None => none.map(|_| 0),
            };
            let (me, param) = (me.clone(), role.param);
            let key: &'static str = match param {
                "x" => "plot-x",
                "y" => "plot-y",
                "z" => "plot-z",
                _ => "plot-g",
            };
            let pick = MenuSelect::new((key, id), labels, sel, move |i, _, cx| {
                let value = if i < off { None } else { options.get(i - off).cloned() };
                let _ = me.update(cx, |a, cx| {
                    a.edit_plot(
                        id,
                        |p| match param {
                            "x" => p.mapping.x = value,
                            "y" => p.mapping.y = value,
                            "z" => p.mapping.z = value,
                            _ => p.mapping.group = value,
                        },
                        cx,
                    )
                });
            });
            fields = fields.child(
                h_flex()
                    .gap(px(theme::XS))
                    .child(div().flex_none().text_xs().text_color(color::text_muted()).child(role.label))
                    .child(div().w(px(120.)).child(pick)),
            );
        }
        // The legend (groups in their colours), when split by groups
        let legend = (!names.is_empty()).then(|| {
            h_flex().flex_wrap().gap_x(px(theme::SM)).gap_y(px(2.)).children(names.iter().zip(&colors).map(|(n, c)| {
                h_flex()
                    .gap(px(4.))
                    .child(div().size(px(8.)).rounded(px(2.)).bg(*c))
                    .child(div().text_xs().max_w(px(110.)).truncate().child(n.clone()))
            }))
        });
        v_flex()
            .size_full()
            .p(px(theme::MD))
            .gap(px(theme::XS))
            .bg(color::panel())
            .child(fields)
            .child(picture)
            .children(legend)
            .into_any_element()
    }
}
