//! Shapes on the canvas: resizing by a handle, outlines of strokes, the paint layer's raster.

#[allow(unused_imports)]
use super::*;

impl ResizeHandle {
    pub(super) fn cursor(self) -> CursorStyle {
        match self {
            Self::North | Self::South => CursorStyle::ResizeUpDown,
            Self::East | Self::West => CursorStyle::ResizeLeftRight,
            Self::NorthWest | Self::SouthEast => CursorStyle::ResizeUpLeftDownRight,
            Self::NorthEast | Self::SouthWest => CursorStyle::ResizeUpRightDownLeft,
            Self::LineStart | Self::LineEnd => CursorStyle::PointingHand,
        }
    }
}

/// Computes a resized rectangle, ellipse, or ruler line when dragging `handle` to level-0 point `p`.
/// When `keep_aspect` is true on a corner handle, preserves the original aspect ratio (or 1:1 square).
pub(super) fn resized_shape(orig: &Shape, handle: ResizeHandle, p: [f64; 2], keep_aspect: bool) -> Shape {
    if let Shape::Line { x0, y0, x1, y1 } = orig {
        return match handle {
            ResizeHandle::LineStart => Shape::Line { x0: p[0], y0: p[1], x1: *x1, y1: *y1 },
            ResizeHandle::LineEnd => Shape::Line { x0: *x0, y0: *y0, x1: p[0], y1: p[1] },
            _ => orig.clone(),
        };
    }
    let (ox0, oy0, ox1, oy1) = orig.bounds();
    let orig_aspect = ((ox1 - ox0).abs() / (oy1 - oy0).abs().max(1e-6)).max(1e-3);
    let (mut x0, mut y0, mut x1, mut y1) = (ox0, oy0, ox1, oy1);
    match handle {
        ResizeHandle::North => y0 = p[1],
        ResizeHandle::South => y1 = p[1],
        ResizeHandle::West => x0 = p[0],
        ResizeHandle::East => x1 = p[0],
        ResizeHandle::NorthWest => {
            x0 = p[0];
            y0 = p[1];
            if keep_aspect {
                let dx = (x1 - x0).abs();
                let dy = (y1 - y0).abs();
                let (w, h) = if dx >= dy * orig_aspect { (dx, dx / orig_aspect) } else { (dy * orig_aspect, dy) };
                x0 = x1 - w * (x1 - x0).signum();
                y0 = y1 - h * (y1 - y0).signum();
            }
        }
        ResizeHandle::NorthEast => {
            x1 = p[0];
            y0 = p[1];
            if keep_aspect {
                let dx = (x1 - x0).abs();
                let dy = (y1 - y0).abs();
                let (w, h) = if dx >= dy * orig_aspect { (dx, dx / orig_aspect) } else { (dy * orig_aspect, dy) };
                x1 = x0 + w * (x1 - x0).signum();
                y0 = y1 - h * (y1 - y0).signum();
            }
        }
        ResizeHandle::SouthWest => {
            x0 = p[0];
            y1 = p[1];
            if keep_aspect {
                let dx = (x1 - x0).abs();
                let dy = (y1 - y0).abs();
                let (w, h) = if dx >= dy * orig_aspect { (dx, dx / orig_aspect) } else { (dy * orig_aspect, dy) };
                x0 = x1 - w * (x1 - x0).signum();
                y1 = y0 + h * (y1 - y0).signum();
            }
        }
        ResizeHandle::SouthEast => {
            x1 = p[0];
            y1 = p[1];
            if keep_aspect {
                let dx = (x1 - x0).abs();
                let dy = (y1 - y0).abs();
                let (w, h) = if dx >= dy * orig_aspect { (dx, dx / orig_aspect) } else { (dy * orig_aspect, dy) };
                x1 = x0 + w * (x1 - x0).signum();
                y1 = y0 + h * (y1 - y0).signum();
            }
        }
        ResizeHandle::LineStart | ResizeHandle::LineEnd => {}
    }
    let (nx0, nx1) = (x0.min(x1), x0.max(x1));
    let (ny0, ny1) = (y0.min(y1), y0.max(y1));
    let w = (nx1 - nx0).max(1e-3);
    let h = (ny1 - ny0).max(1e-3);
    match orig {
        Shape::Rect { .. } => Shape::Rect { x: nx0, y: ny0, w, h },
        Shape::Ellipse { .. } => Shape::Ellipse { cx: nx0 + w * 0.5, cy: ny0 + h * 0.5, rx: w * 0.5, ry: h * 0.5 },
        _ => orig.clone(),
    }
}

/// A closed brush stroke and what it encloses as one outline (level-0 px): the largest piece of
/// [`traced`] with the inside filled.
pub(super) fn filled_outline(points: &[[f64; 2]], radius: f64) -> Option<Vec<[f64; 2]>> {
    let area = |p: &Vec<[f64; 2]>| {
        p.iter().zip(p.iter().cycle().skip(1)).map(|(a, b)| a[0] * b[1] - b[0] * a[1]).sum::<f64>().abs()
    };
    traced(points, radius, true).into_iter().max_by(|a, b| area(a).total_cmp(&area(b)))
}

/// The outlines (level-0 px) of what a brush stroke paints, with the region inside its path too
/// when `fill`: rasterized at about 4 px across the brush, then traced.
pub(super) fn traced(points: &[[f64; 2]], radius: f64, fill: bool) -> Vec<Vec<[f64; 2]>> {
    if points.is_empty() {
        return Vec::new();
    }
    let (x0, y0, x1, y1) = points.iter().fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
        (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
    });
    let (ox, oy) = (x0 - radius - 2.0, y0 - radius - 2.0);
    let (bw, bh) = (x1 - x0 + 2.0 * radius + 4.0, y1 - y0 + 2.0 * radius + 4.0);
    // About 4 raster px across the brush, at most 2048 px a side
    let ds = (radius / 4.0).max(bw.max(bh) / 2048.0).max(1e-3);
    let (w, h) = (((bw / ds).ceil() as usize).max(1), ((bh / ds).ceil() as usize).max(1));
    let moved: Vec<[f64; 2]> = points.iter().map(|p| [p[0] - ox, p[1] - oy]).collect();
    let ann = |shape: Shape| Annotation {
        id: String::new(),
        image: String::new(),
        shape,
        class: "fill".into(),
        note: String::new(),
        z: None,
    };
    let (stroke, region) =
        (ann(Shape::Stroke { points: moved.clone(), radius, erase: false }), ann(Shape::Freehand { points: moved }));
    let shapes: Vec<&Annotation> = if fill { vec![&region, &stroke] } else { vec![&stroke] };
    let mask: Vec<u8> = crate::domain::annotation::rasterize(&shapes, None, 0, 0, w, h, ds)
        .into_iter()
        .map(|v| u8::from(v != 0))
        .collect();
    geometry::mask_to_polygons(&mask, w, h, 4)
        .into_iter()
        .map(|p| geometry::simplify(&p, 0.6).into_iter().map(|[x, y]| [x * ds + ox, y * ds + oy]).collect::<Vec<_>>())
        .filter(|p| p.len() >= 3)
        .collect()
}

/// Opacity of painted strokes.
pub(super) const PAINT_ALPHA: f32 = 0.45;
/// Longest side of a paint raster (px).
pub(super) const PAINT_MAX_SIDE: f64 = 4096.0;

/// The brush and eraser strokes of the shown plane over a region, one colour per class.
pub(super) struct PaintLayer {
    /// Level-0 rectangle it covers, and level-0 px per raster px.
    pub(super) rect: [f64; 4],
    pub(super) ds: f64,
    /// Image, plane and annotations revision it was made for.
    pub(super) key: String,
    pub(super) image: Option<Arc<RenderImage>>,
}

/// The strokes (`Shape::Stroke`) of each class over `rect` (level-0) at `ds` level-0 px per pixel,
/// as BGRA with straight alpha: brush strokes fill, eraser strokes of any class clear, in drawing
/// order. Returns the rectangle the raster covers and the image (`None` when nothing is painted).
/// `classes`: name, colour and opacity (times `alpha`) of each class drawn.
pub(super) fn paint_raster(
    strokes: &[Annotation],
    classes: &[(String, [u8; 3], f32)],
    rect: [f64; 4],
    ds: f64,
    alpha: f32,
) -> ([f64; 4], Option<Arc<RenderImage>>) {
    let (w, h) = (((rect[2] / ds).ceil() as usize).max(1), ((rect[3] / ds).ceil() as usize).max(1));
    // Shifted so the region starts at 0 (the rasterizer's region is in unsigned pixels)
    let shifted: Vec<Annotation> =
        strokes.iter().map(|a| Annotation { shape: a.shape.translated(-rect[0], -rect[1]), ..a.clone() }).collect();
    let mut out = vec![0u8; w * h * 4];
    let mut any = false;
    for (name, color, opacity) in classes {
        let a8 = ((alpha * opacity).clamp(0.0, 1.0) * 255.0) as u8;
        if !shifted.iter().any(|a| &a.class == name && matches!(a.shape, Shape::Stroke { erase: false, .. })) {
            continue;
        }
        let list: Vec<&Annotation> = shifted
            .iter()
            .filter(|a| &a.class == name || matches!(a.shape, Shape::Stroke { erase: true, .. }))
            .collect();
        let mask = crate::domain::annotation::rasterize(&list, None, 0, 0, w, h, ds);
        for (i, &m) in mask.iter().enumerate() {
            if m != 0 {
                out[i * 4..i * 4 + 4].copy_from_slice(&[color[2], color[1], color[0], a8]);
                any = true;
            }
        }
    }
    let covered = [rect[0], rect[1], w as f64 * ds, h as f64 * ds];
    (covered, any.then(|| crate::view::bgra_image(w, h, out)))
}
