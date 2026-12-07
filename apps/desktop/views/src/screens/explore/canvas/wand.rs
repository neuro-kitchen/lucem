//! The magic wand: grows a region from a click over the image's gradients, smoothed and filled.

#[allow(unused_imports)]
use super::*;

/// Fast separable 2-pass box blur on a 2D `f32` buffer (used to suppress fluorescence shot noise
/// before Magic Wand flood-filling so selections snap cleanly to anatomical boundaries).
pub(super) fn box_blur_f32(src: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    let mut dst = vec![0.0f32; w * h];
    let r = radius as isize;
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let x0 = (x as isize - r).max(0) as usize;
            let x1 = (x as isize + r).min(w as isize - 1) as usize;
            let mut sum = 0.0f32;
            for xi in x0..=x1 {
                sum += src[row + xi];
            }
            tmp[row + x] = sum / (x1 - x0 + 1) as f32;
        }
    }
    for x in 0..w {
        for y in 0..h {
            let y0 = (y as isize - r).max(0) as usize;
            let y1 = (y as isize + r).min(h as isize - 1) as usize;
            let mut sum = 0.0f32;
            for yi in y0..=y1 {
                sum += tmp[yi * w + x];
            }
            dst[y * w + x] = sum / (y1 - y0 + 1) as f32;
        }
    }
    dst
}

/// Computes a multi-channel Sobel edge-magnitude map (`0..=1+`) so the Magic Wand can stop cleanly
/// at sharp anatomical boundaries (Affinity Photo "Snap to edges" / Photoshop Quick Selection).
pub(super) fn sobel_gradient_map(channels: &[Vec<f32>], w: usize, h: usize) -> Vec<f32> {
    let mut grad = vec![0.0f32; w * h];
    if w < 3 || h < 3 {
        return grad;
    }
    for ch in channels {
        for y in 1..h - 1 {
            let r0 = (y - 1) * w;
            let r1 = y * w;
            let r2 = (y + 1) * w;
            for x in 1..w - 1 {
                let gx = -ch[r0 + x - 1] + ch[r0 + x + 1] - 2.0 * ch[r1 + x - 1] + 2.0 * ch[r1 + x + 1]
                    - ch[r2 + x - 1]
                    + ch[r2 + x + 1];
                let gy = -ch[r0 + x - 1] - 2.0 * ch[r0 + x] - ch[r0 + x + 1]
                    + ch[r2 + x - 1]
                    + 2.0 * ch[r2 + x]
                    + ch[r2 + x + 1];
                let mag = (gx * gx + gy * gy).sqrt() * 0.25;
                let idx = r1 + x;
                if mag > grad[idx] {
                    grad[idx] = mag;
                }
            }
        }
    }
    grad
}

/// 1-pass morphological close (3×3 dilate then erode) on a cropped binary mask to smooth 1 px
/// jagged edges before polygon contour tracing (Photoshop Auto-Enhance / Affinity Refine).
pub(super) fn morph_close_1px(mask: &[u8], w: usize, h: usize) -> Vec<u8> {
    if w < 3 || h < 3 {
        return mask.to_vec();
    }
    let mut dil = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut any = 0u8;
            'd: for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    if mask[row + nx] != 0 {
                        any = 1;
                        break 'd;
                    }
                }
            }
            dil[y * w + x] = any;
        }
    }
    let mut out = vec![0u8; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        for x in 0..w {
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut all = 1u8;
            'e: for ny in y0..=y1 {
                let row = ny * w;
                for nx in x0..=x1 {
                    if dil[row + nx] == 0 {
                        all = 0;
                        break 'e;
                    }
                }
            }
            out[y * w + x] = all;
        }
    }
    out
}

/// A wand stroke: the visible region of a level, its visible channels in display units (0–1),
/// Sobel gradient barrier map, the painted mask and its bounds.
#[derive(Debug, Clone)]
pub(super) struct Wand {
    pub(super) level: usize,
    pub(super) ds: f64,
    pub(super) x0: usize,
    pub(super) y0: usize,
    pub(super) w: usize,
    pub(super) h: usize,
    pub(super) channels: Vec<Vec<f32>>,
    /// Multi-channel Sobel edge magnitude (`0..=1+`) for Affinity/Photoshop "Snap to edges".
    pub(super) grad: Vec<f32>,
    pub(super) mask: Vec<u8>,
    /// `x0, y0, x1, y1` (exclusive) of what is painted, region px.
    pub(super) bbox: Option<(usize, usize, usize, usize)>,
    /// Brush radius, level-0 px (used when `flood == false`).
    pub(super) radius: f64,
    /// True = contiguous flood fill (Photoshop/QuPath Magic Wand); false = smart brush.
    pub(super) flood: bool,
    /// True = stop growth at strong Sobel gradient barriers & refine jagged 1 px edges.
    pub(super) snap_edges: bool,
    pub(super) last: [f64; 2],
    pub(super) tolerance: f32,
    pub(super) color: [u8; 3],
    pub(super) overlay: Option<([f64; 4], Arc<RenderImage>)>,
}

impl Wand {
    /// Edge-aware adaptive region growing inspired by Photoshop Quick Selection & Affinity Photo's
    /// Selection Brush ("Snap to edges"):
    /// - Samples a 3×3 neighborhood mean & std-dev around the seed instead of a single noisy pixel.
    /// - Combines foreground similarity, step-to-step local continuity, and a Sobel gradient barrier
    ///   when `snap_edges` is enabled.
    /// - When `erase` is true (`Alt` held), subtracts from the mask instead of adding.
    pub(super) fn stamp(&mut self, p: [f64; 2], erase: bool) {
        let (cx, cy) = (p[0] / self.ds - self.x0 as f64, p[1] / self.ds - self.y0 as f64);
        if cx < 0.0 || cy < 0.0 || cx >= self.w as f64 || cy >= self.h as f64 {
            return;
        }
        let (sx, sy) = (cx as usize, cy as usize);
        let target_val = if erase { 0u8 } else { 1u8 };
        // In flood-fill drag mode, skip redundant flood if this pixel is already in the desired state
        if self.flood && self.mask[sy * self.w + sx] == target_val {
            self.last = p;
            return;
        }
        let r = (self.radius / self.ds).max(1.0);
        let r2 = r * r;
        let (w, h) = (self.w, self.h);

        // 3×3 local neighborhood mean & std-dev around click seed (robust against fluorescence speckle)
        let n_ch = self.channels.len();
        let mut seed_mean = vec![0.0f32; n_ch];
        let mut seed_std = vec![0.0f32; n_ch];
        let x_lo = sx.saturating_sub(1);
        let x_hi = (sx + 1).min(w - 1);
        let y_lo = sy.saturating_sub(1);
        let y_hi = (sy + 1).min(h - 1);
        let count = ((x_hi - x_lo + 1) * (y_hi - y_lo + 1)) as f32;
        for (ci, ch) in self.channels.iter().enumerate() {
            let mut sum = 0.0f32;
            for ny in y_lo..=y_hi {
                for nx in x_lo..=x_hi {
                    sum += ch[ny * w + nx];
                }
            }
            let mean = sum / count;
            let mut var = 0.0f32;
            for ny in y_lo..=y_hi {
                for nx in x_lo..=x_hi {
                    let d = ch[ny * w + nx] - mean;
                    var += d * d;
                }
            }
            seed_mean[ci] = mean;
            seed_std[ci] = (var / count).sqrt();
        }

        let tol = self.tolerance;
        let local_step_tol = (tol * 0.85).max(0.035);
        let edge_barrier = (tol * 1.15).max(0.08);
        let mut seen = vec![0u8; w * h];
        let mut queue = std::collections::VecDeque::new();
        seen[sy * w + sx] = 1;
        queue.push_back((sx, sy));
        let (mut bx0, mut by0, mut bx1, mut by1) = self.bbox.unwrap_or((usize::MAX, usize::MAX, 0, 0));
        while let Some((x, y)) = queue.pop_front() {
            let i = y * w + x;
            self.mask[i] = target_val;
            if !erase {
                bx0 = bx0.min(x);
                by0 = by0.min(y);
                bx1 = bx1.max(x + 1);
                by1 = by1.max(y + 1);
            }
            let gi = self.grad[i];
            let neighbors = [
                (x + 1 < w).then(|| (x + 1, y)),
                (x > 0).then(|| (x - 1, y)),
                (y + 1 < h).then(|| (x, y + 1)),
                (y > 0).then(|| (x, y - 1)),
            ];
            for (nx, ny) in neighbors.into_iter().flatten() {
                let j = ny * w + nx;
                if seen[j] != 0 {
                    continue;
                }
                if !self.flood {
                    let (ddx, ddy) = (nx as f64 + 0.5 - cx, ny as f64 + 0.5 - cy);
                    if ddx * ddx + ddy * ddy > r2 {
                        continue;
                    }
                }
                // Gradient barrier ("Snap to edges"): block climbing onto a sharp contrast cliff
                if self.snap_edges && self.grad[j] > edge_barrier && self.grad[j] >= gi {
                    continue;
                }
                let ok = self.channels.iter().enumerate().all(|(ci, ch)| {
                    let vj = ch[j];
                    let global_ok = (vj - seed_mean[ci]).abs() <= tol + 0.5 * seed_std[ci];
                    let step_ok = !self.snap_edges || (vj - ch[i]).abs() <= local_step_tol;
                    global_ok && step_ok
                });
                if ok {
                    seen[j] = 1;
                    queue.push_back((nx, ny));
                }
            }
        }
        if !erase && bx1 > bx0 && by1 > by0 {
            self.bbox = Some((bx0, by0, bx1, by1));
            self.fill_holes(bx0, by0, bx1, by1);
        }
        self.last = p;
    }

    /// Fills enclosed interior holes inside `[bx0..bx1, by0..by1]` so fluorescence speckles don't
    /// leave swiss-cheese cutouts in the selected region.
    pub(super) fn fill_holes(&mut self, bx0: usize, by0: usize, bx1: usize, by1: usize) {
        let (bw, bh) = (bx1 - bx0, by1 - by0);
        if bw < 3 || bh < 3 {
            return;
        }
        let mut outside = vec![0u8; bw * bh];
        let mut q = std::collections::VecDeque::new();
        let mut seed_bg = |lx: usize, ly: usize| {
            let gi = (by0 + ly) * self.w + (bx0 + lx);
            let li = ly * bw + lx;
            if self.mask[gi] == 0 && outside[li] == 0 {
                outside[li] = 1;
                q.push_back((lx, ly));
            }
        };
        for lx in 0..bw {
            seed_bg(lx, 0);
            seed_bg(lx, bh - 1);
        }
        for ly in 0..bh {
            seed_bg(0, ly);
            seed_bg(bw - 1, ly);
        }
        while let Some((lx, ly)) = q.pop_front() {
            let nbs = [
                (lx + 1 < bw).then(|| (lx + 1, ly)),
                (lx > 0).then(|| (lx - 1, ly)),
                (ly + 1 < bh).then(|| (lx, ly + 1)),
                (ly > 0).then(|| (lx, ly - 1)),
            ];
            for (nx, ny) in nbs.into_iter().flatten() {
                let li = ny * bw + nx;
                let gi = (by0 + ny) * self.w + (bx0 + nx);
                if outside[li] == 0 && self.mask[gi] == 0 {
                    outside[li] = 1;
                    q.push_back((nx, ny));
                }
            }
        }
        for ly in 0..bh {
            for lx in 0..bw {
                if outside[ly * bw + lx] == 0 {
                    self.mask[(by0 + ly) * self.w + (bx0 + lx)] = 1;
                }
            }
        }
    }

    /// Sweeps along the segment from the last stamp to `p`, adding (or erasing when `Alt` is held)
    /// contiguous regions in both Flood fill (Quick Selection) and Smart brush modes.
    pub(super) fn stroke_to(&mut self, p: [f64; 2], erase: bool) {
        let step = if self.flood { (self.ds * 8.0).max(1.0) } else { (self.radius * 0.5).max(self.ds) };
        let (a, d) = (self.last, (p[0] - self.last[0]).hypot(p[1] - self.last[1]));
        if d < step {
            return;
        }
        let n = (d / step).ceil() as usize;
        for k in 1..=n {
            let t = k as f64 / n as f64;
            self.stamp([a[0] + t * (p[0] - a[0]), a[1] + t * (p[1] - a[1])], erase);
        }
        self.refresh_overlay();
    }

    /// Selection preview: calm 24% translucent interior tint + crisp bright 1 px perimeter contour.
    pub(super) fn refresh_overlay(&mut self) {
        let Some((bx0, by0, bx1, by1)) = self.bbox else { return };
        let (bw, bh) = (bx1 - bx0, by1 - by0);
        let [r, g, b] = self.color;
        // Brighten the perimeter color slightly toward white so it pops cleanly on dark fluorescence
        let er = ((r as u16 + 255) / 2) as u8;
        let eg = ((g as u16 + 255) / 2) as u8;
        let eb = ((b as u16 + 255) / 2) as u8;
        let mut out = vec![0u8; bw * bh * 4];
        for ly in 0..bh {
            let gy = by0 + ly;
            for lx in 0..bw {
                let gx = bx0 + lx;
                if self.mask[gy * self.w + gx] == 0 {
                    continue;
                }
                let is_edge = lx == 0
                    || ly == 0
                    || lx + 1 == bw
                    || ly + 1 == bh
                    || self.mask[gy * self.w + (gx - 1)] == 0
                    || self.mask[gy * self.w + (gx + 1)] == 0
                    || self.mask[(gy - 1) * self.w + gx] == 0
                    || self.mask[(gy + 1) * self.w + gx] == 0;
                let dst = (ly * bw + lx) * 4;
                if is_edge {
                    out[dst..dst + 4].copy_from_slice(&[eb, eg, er, 235]);
                } else {
                    out[dst..dst + 4].copy_from_slice(&[b, g, r, 62]);
                }
            }
        }
        let img = crate::view::bgra_image(bw, bh, out);
        let ds = self.ds;
        self.overlay =
            Some(([(self.x0 + bx0) as f64 * ds, (self.y0 + by0) as f64 * ds, bw as f64 * ds, bh as f64 * ds], img));
    }

    /// The painted regions as level-0 polygons (with optional 1 px morphological edge refine).
    pub(super) fn polygons(&self) -> Vec<Vec<[f64; 2]>> {
        let Some((bx0, by0, bx1, by1)) = self.bbox else { return Vec::new() };
        let (bw, bh) = (bx1 - bx0, by1 - by0);
        let mut crop = Vec::with_capacity(bw * bh);
        for y in by0..by1 {
            crop.extend_from_slice(&self.mask[y * self.w + bx0..y * self.w + bx1]);
        }
        let refined = if self.snap_edges && bw >= 4 && bh >= 4 { morph_close_1px(&crop, bw, bh) } else { crop };
        geometry::mask_to_polygons(&refined, bw, bh, 4)
            .into_iter()
            .map(|p| {
                geometry::simplify(&p, 0.6)
                    .into_iter()
                    .map(|[x, y]| [(x + (self.x0 + bx0) as f64) * self.ds, (y + (self.y0 + by0) as f64) * self.ds])
                    .collect()
            })
            .collect()
    }
}
