//! Plots of the rows shown: a histogram of a column (stacked by group), two columns against each
//! other, a column's box plot by group, rows per group. kitchen-plot's charts, so each zooms and
//! pans and draws off the UI thread.

#[allow(unused_imports)]
use super::*;
use kitchen_plot::charts::{Group, XyGroup, stat, xy};
use kitchen_plot::gpui::ChartView;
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

    /// One plot view: its kind, its columns, the picture, a legend when split by groups.
    pub(super) fn plot_card(
        &mut self,
        v: &PlotView,
        m: &Model,
        order: &[usize],
        cx: &mut Context<Self>,
    ) -> gpui_kit::AnyElement {
        let id = v.id;
        let numeric: Vec<String> =
            m.names.iter().zip(&m.numeric).filter(|(_, n)| **n).map(|(n, _)| n.clone()).collect();
        let texts: Vec<String> = m
            .names
            .iter()
            .zip(&m.numeric)
            .filter(|(_, n)| !**n)
            .map(|(n, _)| n.clone())
            .filter(|n| n != "id" && n != "object")
            .collect();
        let x =
            v.x.clone()
                .filter(|c| numeric.contains(c))
                .or_else(|| numeric.iter().find(|n| n.starts_with("area")).cloned())
                .or_else(|| numeric.first().cloned());
        let y =
            v.y.clone()
                .filter(|c| numeric.contains(c))
                .or_else(|| numeric.iter().find(|n| Some(*n) != x.as_ref()).cloned());
        let default_group =
            || texts.iter().find(|n| n.eq_ignore_ascii_case("class")).cloned().or_else(|| texts.first().cloned());
        let group = match &v.group {
            Some(g) if texts.contains(g) => Some(g.clone()),
            _ if v.kind.needs_group() => default_group(),
            _ => None,
        };
        let col = |name: &Option<String>| name.as_ref().and_then(|n| m.names.iter().position(|x| x == n));
        let (cx_, cy, cg) = (col(&x), col(&y), col(&group));
        // The groups (most rows first), at most MAX_GROUPS; each row's group
        let step = order.len().div_ceil(20_000).max(1);
        let mut names: Vec<String> = Vec::new();
        let mut gi: Vec<usize> = Vec::new();
        if let Some(c) = cg {
            let mut counts: HashMap<&str, usize> = HashMap::new();
            for &r in order {
                *counts.entry(m.text[c][r].as_str()).or_insert(0) += 1;
            }
            let mut by: Vec<(&str, usize)> = counts.into_iter().collect();
            by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));
            names = by
                .iter()
                .take(MAX_GROUPS)
                .map(|(g, _)| if g.is_empty() { "(none)".to_string() } else { g.to_string() })
                .collect();
            if by.len() > MAX_GROUPS {
                names.push("other".into());
            }
            let index: HashMap<&str, usize> =
                by.iter().enumerate().map(|(i, (g, _))| (*g, i.min(MAX_GROUPS))).collect();
            gi = (0..m.rows()).map(|r| index.get(m.text[c][r].as_str()).copied().unwrap_or(0)).collect();
        }
        let g_of = |r: usize| if gi.is_empty() { 0 } else { gi[r] };
        let rgb = self.group_rgb(group.as_deref(), &names, cx);
        // A group's ink: its class colour (or the presets'), the series colour when not split
        let ink = |g: usize| rgb.get(g).map_or(Ink::Series(0), |&c| Ink::Rgb(c));
        let num = |c: Option<usize>, r: usize| c.and_then(|c| m.num[c][r]).filter(|v| v.is_finite());
        let label = |n: &Option<String>| n.clone().unwrap_or_default();
        let group_name = |g: usize| names.get(g).cloned().unwrap_or_else(|| label(&x));
        // The values of `column` by group, for the rows shown
        let by_group = |column: Option<usize>| {
            let mut per: Vec<Vec<f64>> = vec![Vec::new(); names.len().max(1)];
            for &r in order {
                if let Some(v) = num(column, r) {
                    per[g_of(r)].push(v);
                }
            }
            per.into_iter().enumerate().map(|(g, values)| Group::new(group_name(g), ink(g), values)).collect::<Vec<_>>()
        };
        // The chart, built again only when what it shows changed (kind, columns, rows, table)
        let mut key = std::collections::hash_map::DefaultHasher::new();
        (v.kind as u8, &x, &y, &group, order.as_ptr() as usize, order.len(), m as *const Model as usize).hash(&mut key);
        let key = key.finish();
        let fresh = self.plot_charts.get(&id).is_none_or(|(k, _)| *k != key);
        let chart = fresh.then(|| match v.kind {
            Plot::Histogram => stat::histogram_stacked(&by_group(cx_), 30, None, &label(&x)),
            Plot::Scatter => {
                let mut pts: Vec<Vec<(f32, f32)>> = vec![Vec::new(); names.len().max(1)];
                for &r in order.iter().step_by(step) {
                    if let (Some(a), Some(b)) = (num(cx_, r), num(cy, r)) {
                        pts[g_of(r)].push((a as f32, b as f32));
                    }
                }
                let groups = pts.into_iter().enumerate().map(|(g, p)| XyGroup::new(ink(g), p)).collect();
                xy::scatter(groups, 1.5, &label(&x), &label(&y))
            }
            Plot::Box => stat::box_plot(&by_group(cy), &label(&y)),
            Plot::Counts => {
                let mut counts = vec![0usize; names.len().max(1)];
                for &r in order {
                    counts[g_of(r)] += 1;
                }
                let bars: Vec<(String, f64, Ink)> =
                    counts.iter().enumerate().map(|(g, &n)| (group_name(g), n as f64, ink(g))).collect();
                stat::bar(&bars, "rows")
            }
        });
        let grid = Arc::new(chart.flatten().map(ChartGrid::one).unwrap_or_else(|| ChartGrid::of(Vec::new(), 1)));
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
        let pick = |key: &'static str,
                    options: Vec<String>,
                    current: Option<String>,
                    none: Option<&'static str>,
                    set: fn(&mut PlotView, Option<String>)| {
            let me = me.clone();
            let mut labels: Vec<SharedString> = none.iter().map(|n| SharedString::from(*n)).collect();
            labels.extend(options.iter().map(|n| SharedString::from(n.clone())));
            let off = none.is_some() as usize;
            let sel = match &current {
                Some(c) => options.iter().position(|n| n == c).map(|i| i + off),
                None => none.map(|_| 0),
            };
            MenuSelect::new((key, id), labels, sel, move |i, _, cx| {
                let value = if i < off { None } else { options.get(i - off).cloned() };
                let _ = me.update(cx, |a, cx| a.edit_plot(id, |p| set(p, value), cx));
            })
        };
        let field = |label: &'static str, el: MenuSelect| {
            h_flex()
                .gap(px(theme::XS))
                .child(div().flex_none().text_xs().text_color(color::text_muted()).child(label))
                .child(div().w(px(120.)).child(el))
        };
        let mut fields = h_flex().flex_wrap().gap_x(px(theme::MD)).gap_y(px(theme::XS));
        match v.kind {
            Plot::Histogram => {
                fields =
                    fields.child(field("x", pick("plot-x", numeric.clone(), x.clone(), None, |p, v| p.x = v))).child(
                        field("colour", pick("plot-g", texts.clone(), group.clone(), Some("none"), |p, v| p.group = v)),
                    );
            }
            Plot::Scatter => {
                fields = fields
                    .child(field("x", pick("plot-x", numeric.clone(), x.clone(), None, |p, v| p.x = v)))
                    .child(field("y", pick("plot-y", numeric.clone(), y.clone(), None, |p, v| p.y = v)))
                    .child(field(
                        "colour",
                        pick("plot-g", texts.clone(), group.clone(), Some("none"), |p, v| p.group = v),
                    ));
            }
            Plot::Box => {
                fields = fields
                    .child(field("value", pick("plot-y", numeric.clone(), y.clone(), None, |p, v| p.y = v)))
                    .child(field("by", pick("plot-g", texts.clone(), group.clone(), None, |p, v| p.group = v)));
            }
            Plot::Counts => {
                fields =
                    fields.child(field("by", pick("plot-g", texts.clone(), group.clone(), None, |p, v| p.group = v)));
            }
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
