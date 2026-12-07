//! Plots of the rows shown: a histogram of a column, or two columns against each other.

#[allow(unused_imports)]
use super::*;

impl AnalyzeView {
    /// The colour of a group: its class's colour when the column holds classes, else one of
    /// the class presets in turn.
    pub(super) fn group_colors(
        &self,
        column: Option<&str>,
        groups: &[String],
        cx: &gpui_kit::App,
    ) -> Vec<gpui_kit::Hsla> {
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
                gpui_kit::Hsla::from(gpui_kit::rgb((rgb[0] as u32) << 16 | (rgb[1] as u32) << 8 | rgb[2] as u32))
            })
            .collect()
    }

    /// One plot view: its kind, its columns, the picture, a legend when split by groups.
    pub(super) fn plot_card(
        &self,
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
        let ng = names.len().max(1);
        let g_of = |r: usize| if gi.is_empty() { 0 } else { gi[r] };
        let colors =
            if names.is_empty() { vec![color::accent()] } else { self.group_colors(group.as_deref(), &names, cx) };
        let num = |c: Option<usize>, r: usize| c.and_then(|c| m.num[c][r]).filter(|v| v.is_finite());
        // What the picture draws
        enum Data {
            Hist { lo: f64, hi: f64, counts: Vec<Vec<usize>> },
            Scatter { pts: Vec<(f64, f64, usize)> },
            Box { stats: Vec<Option<[f64; 5]>>, lo: f64, hi: f64 },
            Counts { counts: Vec<usize> },
        }
        let mut axis = String::new();
        let data = match v.kind {
            Plot::Histogram => {
                let vals: Vec<(f64, usize)> = order.iter().filter_map(|&r| num(cx_, r).map(|x| (x, g_of(r)))).collect();
                let (lo, hi) = vals.iter().fold((f64::MAX, f64::MIN), |a, &(v, _)| (a.0.min(v), a.1.max(v)));
                let bins = 30usize;
                let mut counts = vec![vec![0usize; ng]; bins];
                let span = (hi - lo).max(1e-12);
                for &(v, g) in &vals {
                    counts[(((v - lo) / span) * bins as f64).floor().clamp(0.0, bins as f64 - 1.0) as usize][g] += 1;
                }
                if !vals.is_empty() {
                    axis = format!("{} · {} … {}", x.clone().unwrap_or_default(), short_num(lo), short_num(hi));
                }
                Data::Hist { lo, hi, counts }
            }
            Plot::Scatter => {
                let pts: Vec<(f64, f64, usize)> =
                    order.iter().step_by(step).filter_map(|&r| Some((num(cx_, r)?, num(cy, r)?, g_of(r)))).collect();
                if !pts.is_empty() {
                    let (xl, xh) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.0), a.1.max(p.0)));
                    let (yl, yh) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
                    axis = format!("x {} … {} · y {} … {}", short_num(xl), short_num(xh), short_num(yl), short_num(yh));
                }
                Data::Scatter { pts }
            }
            Plot::Box => {
                let mut per: Vec<Vec<f64>> = vec![Vec::new(); ng];
                for &r in order {
                    if let Some(v) = num(cy, r) {
                        per[g_of(r)].push(v);
                    }
                }
                let stats: Vec<Option<[f64; 5]>> = per
                    .iter_mut()
                    .map(|v| {
                        if v.is_empty() {
                            return None;
                        }
                        v.sort_by(|a, b| a.total_cmp(b));
                        let q = |p: f64| v[((v.len() - 1) as f64 * p).round() as usize];
                        Some([q(0.05), q(0.25), q(0.5), q(0.75), q(0.95)])
                    })
                    .collect();
                let (lo, hi) = stats.iter().flatten().fold((f64::MAX, f64::MIN), |a, s| (a.0.min(s[0]), a.1.max(s[4])));
                if lo <= hi {
                    axis = format!(
                        "{} · {} … {} (5–95 %, box 25–75 %, line median)",
                        y.clone().unwrap_or_default(),
                        short_num(lo),
                        short_num(hi)
                    );
                }
                Data::Box { stats, lo, hi }
            }
            Plot::Counts => {
                let mut counts = vec![0usize; ng];
                for &r in order {
                    counts[g_of(r)] += 1;
                }
                axis = format!("up to {}", group_digits(counts.iter().copied().max().unwrap_or(0)));
                Data::Counts { counts }
            }
        };
        let colors_paint = colors.clone();
        let picture = canvas(
            |_, _, _| {},
            move |b, _, window, _| {
                window.paint_quad(fill(b, color::raised()));
                let (w, h) = (b.size.width.as_f32(), b.size.height.as_f32());
                let o = b.origin;
                let rect = |x: f32, y: f32, ww: f32, hh: f32| Bounds {
                    origin: point(o.x + px(x), o.y + px(y)),
                    size: size(px(ww.max(1.0)), px(hh.max(1.0))),
                };
                let col = |g: usize| colors_paint[g.min(colors_paint.len() - 1)];
                match &data {
                    Data::Hist { counts, lo, hi } => {
                        if lo > hi {
                            return;
                        }
                        let top = counts.iter().map(|c| c.iter().sum::<usize>()).max().unwrap_or(1).max(1) as f32;
                        let bw = w / counts.len() as f32;
                        for (i, c) in counts.iter().enumerate() {
                            // Stacked by group
                            let mut y0 = h;
                            for (g, &n) in c.iter().enumerate() {
                                if n == 0 {
                                    continue;
                                }
                                let bh = n as f32 / top * (h - 6.0);
                                y0 -= bh;
                                window.paint_quad(fill(rect(i as f32 * bw + 1.0, y0, bw - 2.0, bh), col(g)));
                            }
                        }
                    }
                    Data::Scatter { pts } => {
                        if pts.is_empty() {
                            return;
                        }
                        let (xl, xh) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.0), a.1.max(p.0)));
                        let (yl, yh) = pts.iter().fold((f64::MAX, f64::MIN), |a, p| (a.0.min(p.1), a.1.max(p.1)));
                        let (xs, ys) = ((xh - xl).max(1e-12), (yh - yl).max(1e-12));
                        for &(vx, vy, g) in pts {
                            let px_ = ((vx - xl) / xs) as f32 * (w - 6.0) + 3.0;
                            let py_ = h - 3.0 - ((vy - yl) / ys) as f32 * (h - 6.0);
                            window.paint_quad(fill(rect(px_ - 1.5, py_ - 1.5, 3.0, 3.0), col(g).opacity(0.75)));
                        }
                    }
                    Data::Box { stats, lo, hi } => {
                        if lo > hi {
                            return;
                        }
                        let span = (hi - lo).max(1e-12);
                        let yy = |v: f64| h - 4.0 - ((v - lo) / span) as f32 * (h - 8.0);
                        let bw = w / stats.len().max(1) as f32;
                        for (g, st) in stats.iter().enumerate() {
                            let Some([p5, q1, med, q3, p95]) = *st else { continue };
                            let cxm = g as f32 * bw + bw / 2.0;
                            let bx = bw * 0.3;
                            window
                                .paint_quad(fill(rect(cxm - 0.5, yy(p95), 1.0, yy(p5) - yy(p95)), color::text_muted()));
                            window.paint_quad(fill(
                                rect(cxm - bx, yy(q3), 2.0 * bx, yy(q1) - yy(q3)),
                                col(g).opacity(0.8),
                            ));
                            window.paint_quad(fill(rect(cxm - bx, yy(med) - 1.0, 2.0 * bx, 2.0), color::text()));
                        }
                    }
                    Data::Counts { counts } => {
                        let top = counts.iter().copied().max().unwrap_or(1).max(1) as f32;
                        let bw = w / counts.len().max(1) as f32;
                        for (g, &n) in counts.iter().enumerate() {
                            let bh = n as f32 / top * (h - 6.0);
                            window.paint_quad(fill(rect(g as f32 * bw + bw * 0.15, h - bh, bw * 0.7, bh), col(g)));
                        }
                    }
                }
            },
        )
        .flex_1()
        .min_h_0()
        .w_full();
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
            .child(div().text_xs().text_color(color::text_muted()).truncate().child(axis))
            .children(legend)
            .into_any_element()
    }
}
