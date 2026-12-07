//! Annotations, labels, the cursor and the scale bar's ticks, and how strokes are painted.

#[allow(unused_imports)]
use super::*;

impl ImageCanvas {
    // ------------------------------------------------------------------------
    // Drawing
    // ------------------------------------------------------------------------

    /// Annotations (and the shape being drawn) as screen paths.
    pub(super) fn annotation_paths(&self, cx: &App) -> Vec<Stroke> {
        let Some(v) = &self.viewer else { return Vec::new() };
        let s = self.store.read(cx);
        let zoom = self.zoom as f32;
        let mut out = Vec::new();
        let delta = match &self.gesture {
            Some(Gesture::Move { start, now, moved: true }) => (now[0] - start[0], now[1] - start[1]),
            _ => (0.0, 0.0),
        };
        let rect = self.visible();
        let ov = self.overlays.unwrap_or_else(|| s.tool.overlays());
        let (shown, filled, opacity) = (ov.annotations, ov.fill, ov.opacity);
        for a in s.doc.annotations.iter().filter(|a| shown && a.image == v.image && a.on_plane(self.z)) {
            let Some(class) = s.doc.class(&a.class) else { continue };
            if !class.visible {
                continue;
            }
            let selected = s.sel.shapes.contains(&a.id);
            // Brush and eraser strokes are in the paint raster; a selected one shows the outline
            // of what it painted
            if matches!(a.shape, Shape::Stroke { .. }) && !selected {
                continue;
            }
            let shape = match &self.gesture {
                Some(Gesture::Resize { id, current, .. }) if a.id == *id => current.clone(),
                _ if selected && delta != (0.0, 0.0) => a.shape.translated(delta.0, delta.1),
                _ => a.shape.clone(),
            };
            let (bx0, by0, bx1, by1) = shape.bounds();
            if bx1 < rect[0] || by1 < rect[1] || bx0 > rect[0] + rect[2] || by0 > rect[1] + rect[3] {
                continue;
            }
            let c = theme::rgb8(class.color).opacity((opacity * class.opacity).max(0.15));
            if let Shape::Stroke { points, radius, erase: false } = &shape {
                for outline in self.stroke_outlines(&a.id, points, *radius) {
                    let pts: Vec<(f32, f32)> = outline.iter().map(|p| self.to_screen(*p)).collect();
                    out.push(Stroke {
                        points: geometry::thin(&pts, 1.5),
                        closed: true,
                        fill: None,
                        width: 2.0,
                        color: c,
                        selected: true,
                        dot: false,
                        handles: Vec::new(),
                    });
                }
                continue;
            }
            let mut st = stroke_of(&shape, c, selected, zoom, |p| self.to_screen(p));
            if let Some(Fill::Area(alpha)) = st.fill {
                st.fill = filled.then_some(Fill::Area(alpha * opacity));
            }
            out.push(st);
        }
        // In progress
        let live = theme::rgb8(s.doc.class(&s.tool.class).map_or([255, 255, 255], |c| c.color));
        match &self.gesture {
            Some(Gesture::Drag { tool, a, b }) => {
                let (x0, y0, x1, y1) = (a[0].min(b[0]), a[1].min(b[1]), a[0].max(b[0]), a[1].max(b[1]));
                let shape = match tool {
                    Tool::Rect | Tool::Segment | Tool::Marquee => {
                        Shape::Rect { x: x0, y: y0, w: (x1 - x0).max(1e-6), h: (y1 - y0).max(1e-6) }
                    }
                    Tool::Ellipse => Shape::Ellipse {
                        cx: (x0 + x1) / 2.0,
                        cy: (y0 + y1) / 2.0,
                        rx: (x1 - x0).max(1e-6) / 2.0,
                        ry: (y1 - y0).max(1e-6) / 2.0,
                    },
                    _ => Shape::Line { x0: a[0], y0: a[1], x1: b[0], y1: b[1] },
                };
                out.push(stroke_of(
                    &shape,
                    if matches!(tool, Tool::Ruler | Tool::Marquee) { gpui_kit::white() } else { live },
                    true,
                    zoom,
                    |p| self.to_screen(p),
                ));
            }
            // Brush and eraser strokes in progress are the live raster
            Some(Gesture::Path { tool: Tool::Lasso, points, .. }) => {
                let st =
                    stroke_of(&Shape::Polygon { points: points.clone() }, live, false, zoom, |p| self.to_screen(p));
                out.push(st);
            }
            _ => {}
        }
        if !self.polygon.is_empty() {
            let mut pts: Vec<(f32, f32)> = self.polygon.iter().map(|p| self.to_screen(*p)).collect();
            if let Some(m) = self.mouse {
                pts.push(m);
            }
            out.push(Stroke {
                points: pts,
                closed: false,
                fill: None,
                width: 1.5,
                color: live,
                selected: true,
                dot: false,
                handles: Vec::new(),
            });
        }
        out
    }

    /// Labels over the plane: ruler lengths, the selected region's area.
    pub(super) fn labels(&self, cx: &App) -> Vec<(f32, f32, String)> {
        let Some(v) = &self.viewer else { return Vec::new() };
        let s = self.store.read(cx);
        let um = v.pyramid.pixel_size_um;
        let (w, h) = self.view_size();
        let mut out = Vec::new();
        let mut push = |p: (f32, f32), text: String| {
            if p.0 > -50.0 && p.1 > -20.0 && p.0 < w + 50.0 && p.1 < h + 20.0 {
                out.push((p.0, p.1, text));
            }
        };
        for a in s.doc.annotations.iter().filter(|a| a.image == v.image && a.on_plane(self.z)) {
            let live_shape = match &self.gesture {
                Some(Gesture::Resize { id, current, .. }) if a.id == *id => current,
                _ => &a.shape,
            };
            match live_shape {
                Shape::Line { x0, y0, x1, y1 } => {
                    let len = live_shape.length().unwrap_or(0.0);
                    push(self.to_screen([(x0 + x1) / 2.0, (y0 + y1) / 2.0]), format_length(len, um));
                }
                shape if s.sel.shapes.contains(&a.id) && shape.is_region() => {
                    let (x0, y0, _, _) = shape.bounds();
                    let (sx, sy) = self.to_screen([x0, y0]);
                    push((sx, sy - 20.0), crate::ui::widgets::format_area(shape.area().unwrap_or(0.0), um));
                }
                _ => {}
            }
        }
        // Names (class, or the note) at the middle of each region and point
        let ov = self.overlays.unwrap_or_else(|| s.tool.overlays());
        if ov.names && ov.annotations {
            for a in s.doc.annotations.iter().filter(|a| a.image == v.image && a.on_plane(self.z)) {
                if matches!(a.shape, Shape::Line { .. } | Shape::Stroke { erase: true, .. })
                    || s.doc.class(&a.class).is_some_and(|c| !c.visible)
                {
                    continue;
                }
                let (x0, y0, x1, y1) = a.shape.bounds();
                let (sx, sy) = self.to_screen([(x0 + x1) / 2.0, (y0 + y1) / 2.0]);
                push((sx - 20.0, sy), if a.note.is_empty() { a.class.clone() } else { a.note.clone() });
            }
        }
        if let Some(Gesture::Drag { tool: Tool::Ruler, a, b }) = &self.gesture {
            let len = (b[0] - a[0]).hypot(b[1] - a[1]);
            push(self.to_screen([(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0]), format_length(len, um));
        }
        out
    }

    pub(super) fn cursor(&self, cx: &App) -> CursorStyle {
        let tool = self.tool(cx);
        if matches!(self.gesture, Some(Gesture::Curtain)) {
            return CursorStyle::ResizeLeftRight;
        }
        if self.gesture.is_none()
            && let (Some(frac), Some(m)) = (self.curtain, self.mouse)
            && (m.0 - frac * self.view_size().0).abs() <= 10.0
        {
            return CursorStyle::ResizeLeftRight;
        }
        match (&self.gesture, tool) {
            (Some(Gesture::Pan { .. }), _) => CursorStyle::ClosedHand,
            (Some(Gesture::Resize { handle, .. }), _) => handle.cursor(),
            _ if self.space => CursorStyle::OpenHand,
            (_, Tool::Hand) => CursorStyle::OpenHand,
            (None, Tool::Select | Tool::Rect | Tool::Ellipse | Tool::Ruler) => {
                if let Some(m) = self.mouse
                    && let Some((_, handle, _)) = self.hit_resize_handle(self.to_image(m), tool, cx)
                {
                    return handle.cursor();
                }
                if tool == Tool::Select { CursorStyle::Arrow } else { CursorStyle::Crosshair }
            }
            (_, Tool::Select) => CursorStyle::Arrow,
            (_, Tool::Zoom) => CursorStyle::PointingHand,
            _ => CursorStyle::Crosshair,
        }
    }

    /// Ruler ticks along one axis: (screen offset, label) every step, for `len` px of plane
    /// starting at level-0 coordinate `start`.
    pub(super) fn ticks(&self, start: f64, len: f32, um: Option<f64>) -> Vec<(f32, String)> {
        let unit = um.unwrap_or(1.0);
        // A step of about 80 screen px, rounded to 1 / 2 / 5 × 10^k units
        let raw = 80.0 / self.zoom * unit;
        let mag = 10f64.powf(raw.log10().floor());
        let step = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).find(|s| *s >= raw).unwrap_or(10.0 * mag);
        let first = (start * unit / step).floor() * step;
        let mut out = Vec::new();
        let mut v = first;
        while out.len() < 200 {
            let screen = ((v / unit - start) * self.zoom) as f32;
            if screen > len {
                break;
            }
            if screen >= 0.0 {
                out.push((screen, trim(v)));
            }
            v += step;
        }
        out
    }

    /// A scale bar of about 120 screen px: (px, label).
    pub(super) fn scale_bar(&self, um: Option<f64>) -> (f32, String) {
        let unit = um.unwrap_or(1.0);
        let raw = 120.0 / self.zoom * unit;
        let mag = 10f64.powf(raw.log10().floor());
        let len = [1.0, 2.0, 5.0, 10.0].iter().map(|m| m * mag).rev().find(|s| *s <= raw).unwrap_or(mag);
        let px_len = (len / unit * self.zoom) as f32;
        let label = match um {
            Some(_) if len >= 1000.0 => format!("{} mm", trim(len / 1000.0)),
            Some(_) => format!("{} µm", trim(len)),
            None => format!("{} px", trim(len)),
        };
        (px_len, label)
    }
}

/// A path to draw.
#[derive(Clone)]
pub(super) struct Stroke {
    pub(super) points: Vec<(f32, f32)>,
    pub(super) closed: bool,
    /// Fill of a region / brush stroke width (screen px).
    pub(super) fill: Option<Fill>,
    pub(super) width: f32,
    pub(super) color: Hsla,
    pub(super) selected: bool,
    /// A point marker.
    pub(super) dot: bool,
    /// Explicit resize handle positions (corners + edge midpoints for selected boxes/ellipses).
    pub(super) handles: Vec<(f32, f32)>,
}

#[derive(Clone, Copy)]
pub(super) enum Fill {
    Area(f32),
}

pub(super) fn stroke_of(
    shape: &Shape,
    color: Hsla,
    selected: bool,
    _zoom: f32,
    to_screen: impl Fn([f64; 2]) -> (f32, f32),
) -> Stroke {
    // At screen resolution: a long stroke seen zoomed out is a few points to draw
    let points: Vec<(f32, f32)> = geometry::thin(&shape.outline().into_iter().map(&to_screen).collect::<Vec<_>>(), 1.5);
    let handles = if selected {
        match shape {
            Shape::Rect { .. } | Shape::Ellipse { .. } => {
                let (x0, y0, x1, y1) = shape.bounds();
                let (mx, my) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
                vec![
                    to_screen([x0, y0]),
                    to_screen([mx, y0]),
                    to_screen([x1, y0]),
                    to_screen([x1, my]),
                    to_screen([x1, y1]),
                    to_screen([mx, y1]),
                    to_screen([x0, y1]),
                    to_screen([x0, my]),
                ]
            }
            Shape::Line { x0, y0, x1, y1 } => vec![to_screen([*x0, *y0]), to_screen([*x1, *y1])],
            _ => Vec::new(),
        }
    } else {
        Vec::new()
    };
    match shape {
        Shape::Point { .. } => {
            Stroke { points, closed: false, fill: None, width: 1.5, color, selected, dot: true, handles }
        }
        Shape::Line { .. } => {
            Stroke { points, closed: false, fill: None, width: 1.5, color, selected, dot: false, handles }
        }
        // A selected stroke: its path (the paint itself is a raster)
        Shape::Stroke { .. } => {
            Stroke { points, closed: false, fill: None, width: 1.5, color, selected, dot: false, handles }
        }
        // Faint fills (≤ 15 %): the image under a region stays readable; the selection is
        // its thicker outline and handles (`simultaneous-contrast`)
        _ => Stroke {
            points,
            closed: true,
            fill: Some(Fill::Area(if selected { 0.14 } else { 0.10 })),
            width: if selected { 2.0 } else { 1.5 },
            color,
            selected,
            dot: false,
            handles,
        },
    }
}

/// `120` rather than `120.0`; short decimals.
pub(super) fn trim(v: f64) -> String {
    if (v - v.round()).abs() < 1e-9 {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.3}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

pub(super) fn paint_stroke(window: &mut Window, o: gpui_kit::Point<Pixels>, s: &Stroke) {
    let at = |p: &(f32, f32)| point(o.x + px(p.0), o.y + px(p.1));
    let pts: Vec<gpui_kit::Point<Pixels>> = s.points.iter().map(at).collect();
    if s.dot {
        if let Some(c) = pts.first() {
            let r = if s.selected { 6.0 } else { 4.5 };
            let mut b = PathBuilder::fill();
            b.add_polygon(&circle(*c, r + 1.5), true);
            if let Ok(p) = b.build() {
                window.paint_path(p, gpui_kit::black().opacity(0.7));
            }
            let mut b = PathBuilder::fill();
            b.add_polygon(&circle(*c, r), true);
            if let Ok(p) = b.build() {
                window.paint_path(p, s.color);
            }
        }
        return;
    }
    if pts.len() < 2 {
        return;
    }
    match s.fill {
        Some(Fill::Area(alpha)) if pts.len() >= 3 => {
            let mut b = PathBuilder::fill();
            b.add_polygon(&pts, true);
            if let Ok(p) = b.build() {
                window.paint_path(p, s.color.opacity(alpha));
            }
        }
        _ => {}
    }
    // A dark halo under the line keeps it visible on bright tissue
    for (w, c) in [(s.width + 2.0, gpui_kit::black().opacity(0.55)), (s.width, s.color)] {
        let mut b = PathBuilder::stroke(px(w));
        b.add_polygon(&pts, s.closed);
        if let Ok(p) = b.build() {
            window.paint_path(p, c);
        }
    }
    if s.selected && !s.handles.is_empty() {
        for h in &s.handles {
            let p = at(h);
            let r = 3.5;
            window.paint_quad(fill(
                Bounds {
                    origin: point(p.x - px(r + 1.0), p.y - px(r + 1.0)),
                    size: size(px(2.0 * (r + 1.0)), px(2.0 * (r + 1.0))),
                },
                gpui_kit::black().opacity(0.65),
            ));
            window.paint_quad(fill(
                Bounds { origin: point(p.x - px(r), p.y - px(r)), size: size(px(2.0 * r), px(2.0 * r)) },
                gpui_kit::white(),
            ));
        }
    } else if s.selected && s.fill.is_some() {
        for p in pts.iter().step_by((pts.len() / 24).max(1)) {
            let r = 3.0;
            window.paint_quad(fill(
                Bounds { origin: point(p.x - px(r), p.y - px(r)), size: size(px(2.0 * r), px(2.0 * r)) },
                gpui_kit::white(),
            ));
        }
    }
}

pub(super) fn circle(c: gpui_kit::Point<Pixels>, r: f32) -> Vec<gpui_kit::Point<Pixels>> {
    let n = 48;
    (0..n)
        .map(|i| {
            let t = i as f32 / n as f32 * std::f32::consts::TAU;
            point(c.x + px(r * t.cos()), c.y + px(r * t.sin()))
        })
        .collect()
}
