//! The stroke being painted, kept as one raster between mouse moves: each move stamps only the
//! newest segment (the cost no longer grows with the stroke's length). A new raster is made when
//! the stroke leaves it or the zoom changes; it covers the view and a margin around the stroke.

use super::*;

/// The live stroke's raster (BGRA, straight alpha) over `rect` (level-0) at `ds` px per pixel.
pub(super) struct LiveStroke {
    rect: [f64; 4],
    ds: f64,
    /// The zoom it was made at (another zoom makes a new one).
    zoom: f64,
    w: usize,
    h: usize,
    bgra: Vec<u8>,
    /// Points stamped so far.
    drawn: usize,
}

impl LiveStroke {
    fn covers(&self, b: [f64; 4]) -> bool {
        b[0] >= self.rect[0]
            && b[1] >= self.rect[1]
            && b[0] + b[2] <= self.rect[0] + self.rect[2]
            && b[1] + b[3] <= self.rect[1] + self.rect[3]
    }
}

/// The level-0 box of `points` widened by `r`.
fn bounds(points: &[[f64; 2]], r: f64) -> [f64; 4] {
    let (x0, y0, x1, y1) = points.iter().fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
        (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
    });
    [x0 - r - 1.0, y0 - r - 1.0, x1 - x0 + 2.0 * r + 2.0, y1 - y0 + 2.0 * r + 2.0]
}

fn union(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    let (x0, y0) = (a[0].min(b[0]), a[1].min(b[1]));
    [x0, y0, (a[0] + a[2]).max(b[0] + b[2]) - x0, (a[1] + a[3]).max(b[1] + b[3]) - y0]
}

impl ImageCanvas {
    /// Redraws the live stroke: the new segment stamped into the kept raster.
    pub(super) fn refresh_live(&mut self, cx: &App) {
        let Some(Gesture::Path { tool, points, radius }) = &self.gesture else { return };
        let r = *radius;
        let ds_view = 1.0 / self.zoom.max(1e-9);
        let all = bounds(points, r);
        // A new raster: the view and the stroke, with a quarter view of margin
        let zoom = self.zoom;
        let keep = points.len() > 1 && self.live_stroke.as_ref().is_some_and(|l| l.zoom == zoom && l.covers(all));
        if !keep {
            let v = self.visible();
            let m = [v[0] - v[2] * 0.25, v[1] - v[3] * 0.25, v[2] * 1.5, v[3] * 1.5];
            let rect = union(m, all);
            let ds = ds_view.max(rect[2].max(rect[3]) / PAINT_MAX_SIDE);
            let (w, h) = (((rect[2] / ds).ceil() as usize).max(1), ((rect[3] / ds).ceil() as usize).max(1));
            self.live_stroke = Some(LiveStroke { rect, ds, zoom, w, h, bgra: vec![0; w * h * 4], drawn: 0 });
        }
        let s = self.store.read(cx);
        let color = if *tool == Tool::Eraser {
            [0, 0, 0]
        } else {
            s.doc.class(&s.tool.class).map_or([255, 255, 255], |c| c.color)
        };
        let a8 = (PAINT_ALPHA.clamp(0.0, 1.0) * 255.0) as u8;
        let Some(l) = self.live_stroke.as_mut() else { return };
        // The new points, from the last one stamped (so the segment joins)
        let from = l.drawn.saturating_sub(1);
        let seg = &points[from..];
        let b = bounds(seg, r);
        let to_px = |v: f64, o: f64| ((v - o) / l.ds).floor().max(0.0) as usize;
        let (sx0, sy0) = (to_px(b[0], l.rect[0]).min(l.w), to_px(b[1], l.rect[1]).min(l.h));
        let (sx1, sy1) = ((to_px(b[0] + b[2], l.rect[0]) + 1).min(l.w), (to_px(b[1] + b[3], l.rect[1]) + 1).min(l.h));
        if sx1 > sx0 && sy1 > sy0 {
            let shifted: Vec<[f64; 2]> = seg.iter().map(|p| [p[0] - l.rect[0], p[1] - l.rect[1]]).collect();
            let stroke = Annotation {
                id: String::new(),
                image: String::new(),
                shape: Shape::Stroke { points: shifted, radius: r, erase: false },
                class: "live".into(),
                note: String::new(),
                z: None,
            };
            let (sw, sh) = (sx1 - sx0, sy1 - sy0);
            let mask = crate::domain::annotation::rasterize(&[&stroke], None, sx0, sy0, sw, sh, l.ds);
            for y in 0..sh {
                for x in 0..sw {
                    if mask[y * sw + x] != 0 {
                        let i = ((sy0 + y) * l.w + sx0 + x) * 4;
                        l.bgra[i..i + 4].copy_from_slice(&[color[2], color[1], color[0], a8]);
                    }
                }
            }
        }
        l.drawn = points.len();
        let covered = [l.rect[0], l.rect[1], l.w as f64 * l.ds, l.h as f64 * l.ds];
        let image = crate::view::bgra_image(l.w, l.h, l.bgra.clone());
        if let Some(old) = self.live.replace((covered, image)) {
            self.drops.push(old.1);
        }
    }
}
