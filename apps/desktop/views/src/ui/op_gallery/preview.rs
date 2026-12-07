//! Small host versions of the operations, run on a patch for the gallery's thumbnails.

#[allow(unused_imports)]
use super::*;

// ----------------------------------------------------------------------------
// Specs, primary parameter tuning & pure-Rust 128 × 128 preview filters
// ----------------------------------------------------------------------------

pub(super) fn strip_specs() -> Vec<(&'static str, &'static str, GalleryCat, Op)> {
    vec![
        ("Gaussian blur", "Smooth sensor noise", GalleryCat::Filter, Op::GaussianBlur { sigma: 2.0 }),
        ("Median", "Remove hot pixels", GalleryCat::Filter, Op::Median { radius: 2 }),
        ("Unsharp mask", "Sharpen structures", GalleryCat::Filter, Op::UnsharpMask { sigma: 2.0, amount: 1.5 }),
        ("Sobel edges", "Highlight boundaries", GalleryCat::Filter, Op::Sobel {}),
        ("Laplace", "Emphasize rapid edges", GalleryCat::Filter, Op::Laplace {}),
        ("Rolling ball", "Subtract uneven haze", GalleryCat::Restore, Op::RollingBall { radius: 16.0 }),
        ("CLAHE", "Boost local contrast", GalleryCat::Restore, Op::Clahe { clip_limit: 2.0, tiles: 8 }),
        ("White top-hat", "Isolate bright spots", GalleryCat::Restore, Op::WhiteTophat { radius: 5 }),
        ("Invert", "Flip bright and dark", GalleryCat::Restore, Op::Invert {}),
        ("Log contrast", "Lift dim structures", GalleryCat::Restore, Op::LogContrast { gain: 1.0 }),
        ("Otsu threshold", "Auto foreground mask", GalleryCat::Threshold, Op::OtsuThreshold { bins: 256 }),
        ("Li threshold", "Dim-signal auto mask", GalleryCat::Threshold, Op::LiThreshold { bins: 256 }),
        ("Triangle", "Sparse-object mask", GalleryCat::Threshold, Op::TriangleThreshold { bins: 256 }),
        ("Canny edges", "Crisp edge contours", GalleryCat::Threshold, Op::Canny { sigma: 1.4 }),
    ]
}

pub(super) fn primary_param_label(op: &Op) -> Option<(&'static str, String)> {
    match op {
        Op::GaussianBlur { sigma } | Op::Canny { sigma } => Some(("Sigma", format!("{sigma:.1} px"))),
        Op::UnsharpMask { amount, .. } => Some(("Amount", format!("{amount:.1}×"))),
        Op::Median { radius } | Op::WhiteTophat { radius } | Op::BlackTophat { radius } => {
            Some(("Radius", format!("{radius} px")))
        }
        Op::RollingBall { radius } => Some(("Radius", format!("{radius:.0} px"))),
        Op::Clahe { clip_limit, .. } => Some(("Clip", format!("{clip_limit:.1}"))),
        Op::LogContrast { gain } => Some(("Gain", format!("{gain:.1}"))),
        _ => None,
    }
}

pub(super) fn step_primary_param(op: &mut Op, delta: i32) -> bool {
    let d = delta as f64;
    match op {
        Op::GaussianBlur { sigma } | Op::Canny { sigma } => {
            *sigma = (*sigma + d * 0.5).clamp(0.5, 12.0);
            true
        }
        Op::UnsharpMask { amount, .. } => {
            *amount = (*amount + d * 0.3).clamp(0.3, 5.0);
            true
        }
        Op::Median { radius } | Op::WhiteTophat { radius } | Op::BlackTophat { radius } => {
            *radius = (*radius as isize + delta as isize).clamp(1, 12) as usize;
            true
        }
        Op::RollingBall { radius } => {
            *radius = (*radius + d * 4.0).clamp(4.0, 64.0);
            true
        }
        Op::Clahe { clip_limit, .. } => {
            *clip_limit = (*clip_limit + d * 0.5).clamp(0.5, 8.0);
            true
        }
        Op::LogContrast { gain } => {
            *gain = (*gain + d * 0.5).clamp(0.5, 5.0);
            true
        }
        _ => false,
    }
}

pub(super) fn read_center_patch(
    py: &lucem::io::Pyramid,
    channel: usize,
    z_cur: usize,
    window: (f32, f32),
    gamma: f32,
) -> Result<Vec<f32>, String> {
    let level =
        py.levels.iter().enumerate().rev().find(|(_, l)| l.width.min(l.height) >= THUMB).map(|(i, _)| i).unwrap_or(0);
    let l = &py.levels[level];
    let z_l = ((z_cur as f64 / l.z_downsample.max(1.0)).round() as usize).min(l.depth.saturating_sub(1));
    let cw = l.width.min(THUMB * 2);
    let ch_h = l.height.min(THUMB * 2);
    let x0 = l.width.saturating_sub(cw) / 2;
    let y0 = l.height.saturating_sub(ch_h) / 2;
    let raw = py.read_region_at(level, channel, z_l, x0, y0, cw, ch_h).map_err(|e| e.to_string())?;
    Ok(resample_normalize(&raw, cw, ch_h, THUMB, THUMB, window, gamma))
}

pub(super) fn synthetic_cells_patch(w: usize, h: usize) -> Vec<f32> {
    let centers =
        [(34.0f32, 38.0, 14.0), (86.0, 42.0, 16.0), (58.0, 86.0, 18.0), (96.0, 94.0, 12.0), (26.0, 92.0, 11.0)];
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut v = 0.08 + 0.14 * (x as f32 / w as f32); // gentle uneven haze
            for &(cx, cy, r) in &centers {
                let d2 = (x as f32 - cx).powi(2) + (y as f32 - cy).powi(2);
                v += 0.85 * (-d2 / (2.0 * (r * 0.55f32).powi(2))).exp();
            }
            // subtle deterministic grain
            let hval = ((x * 73856093) ^ (y * 19349663)) & 0xff;
            v += (hval as f32 / 255.0 - 0.5) * 0.08;
            out[y * w + x] = v.clamp(0.0, 1.0);
        }
    }
    out
}

pub(super) fn render_op_preview_bgra(patch: &[f32], w: usize, h: usize, op: &Op, rgb: [f32; 3]) -> Vec<u8> {
    match op {
        Op::GaussianBlur { sigma } => {
            render_mono_bgra(&blur_separable(patch, w, h, (*sigma as f32).clamp(0.6, 8.0)), rgb)
        }
        Op::Median { radius } => render_mono_bgra(&preview_median(patch, w, h, (*radius).clamp(1, 3) as isize), rgb),
        Op::UnsharpMask { sigma, amount } => {
            let b = blur_separable(patch, w, h, (*sigma as f32).clamp(0.6, 6.0));
            let a = (*amount as f32).clamp(0.2, 5.0);
            let out: Vec<f32> = patch.iter().zip(b.iter()).map(|(&x, &y)| (x + a * (x - y)).clamp(0.0, 1.0)).collect();
            render_mono_bgra(&out, rgb)
        }
        Op::DifferenceOfGaussians { low_sigma, high_sigma } => {
            let lo = blur_separable(patch, w, h, (*low_sigma as f32).clamp(0.5, 4.0));
            let hi = blur_separable(patch, w, h, (*high_sigma as f32).clamp(1.5, 8.0));
            let mut out: Vec<f32> = lo.iter().zip(hi.iter()).map(|(&a, &b)| (a - b).max(0.0)).collect();
            normalize_peak(&mut out);
            render_mono_bgra(&out, rgb)
        }
        Op::Sobel {} | Op::MorphGradient { .. } => render_mono_bgra(&preview_sobel(patch, w, h), rgb),
        Op::Laplace {} | Op::Frangi { .. } | Op::Sato { .. } => render_mono_bgra(&preview_laplace(patch, w, h), rgb),
        Op::RollingBall { radius } => {
            render_mono_bgra(&preview_rolling_ball(patch, w, h, ((*radius / 2.0).round() as isize).clamp(3, 14)), rgb)
        }
        Op::Clahe { clip_limit, .. } => {
            render_mono_bgra(&preview_clahe(patch, w, h, (*clip_limit as f32).clamp(0.5, 6.0)), rgb)
        }
        Op::WhiteTophat { radius } => {
            render_mono_bgra(&preview_tophat(patch, w, h, (*radius as isize).clamp(2, 8)), rgb)
        }
        Op::BlackTophat { radius } => {
            let inv: Vec<f32> = patch.iter().map(|&v| 1.0 - v).collect();
            render_mono_bgra(&preview_tophat(&inv, w, h, (*radius as isize).clamp(2, 8)), rgb)
        }
        Op::Invert {} => render_mono_bgra(&patch.iter().map(|&v| 1.0 - v.clamp(0.0, 1.0)).collect::<Vec<_>>(), rgb),
        Op::LogContrast { gain } => {
            let g = (*gain as f32).clamp(0.5, 6.0);
            let denom = (1.0 + 9.0 * g).ln();
            let out: Vec<f32> =
                patch.iter().map(|&v| ((1.0 + v.clamp(0.0, 1.0) * 9.0 * g).ln() / denom).clamp(0.0, 1.0)).collect();
            render_mono_bgra(&out, rgb)
        }
        Op::SigmoidContrast { .. } => {
            let out: Vec<f32> = patch.iter().map(|&v| 1.0 / (1.0 + (-8.0 * (v - 0.5)).exp())).collect();
            render_mono_bgra(&out, rgb)
        }
        Op::OtsuThreshold { .. } | Op::Threshold { .. } | Op::SauvolaThreshold { .. } | Op::NiblackThreshold { .. } => {
            render_mask_overlay_bgra(patch, &preview_otsu(patch), rgb)
        }
        Op::LiThreshold { .. } => render_mask_overlay_bgra(patch, &preview_li(patch), rgb),
        Op::TriangleThreshold { .. } | Op::HysteresisThreshold { .. } => {
            render_mask_overlay_bgra(patch, &preview_triangle(patch), rgb)
        }
        Op::Canny { sigma } => {
            render_mask_overlay_bgra(patch, &preview_canny(patch, w, h, (*sigma as f32).clamp(0.6, 4.0)), rgb)
        }
        Op::FillHoles {}
        | Op::RemoveSmall { .. }
        | Op::RemoveSmallHoles { .. }
        | Op::Open { .. }
        | Op::Close { .. }
        | Op::Dilate { .. }
        | Op::Erode { .. } => {
            let m = morph_dilate(&morph_erode(&preview_otsu(patch), w, h, 1), w, h, 1);
            render_mask_overlay_bgra(patch, &m, rgb)
        }
        Op::Label {}
        | Op::Watershed { .. }
        | Op::ExpandLabels { .. }
        | Op::ClearBorder { .. }
        | Op::FindBoundaries {}
        | Op::Measure {} => {
            let m = preview_otsu(patch);
            let edges = preview_sobel(&m, w, h);
            let ring: Vec<f32> = edges.into_iter().map(|v| if v > 0.25 { 1.0 } else { 0.0 }).collect();
            render_mask_overlay_bgra(patch, &ring, rgb)
        }
        _ => render_mono_bgra(&blur_separable(patch, w, h, 1.5), rgb),
    }
}

pub(super) fn normalize_peak(out: &mut [f32]) {
    let mx = out.iter().copied().fold(1e-6f32, f32::max);
    for v in out {
        *v = (*v / mx).clamp(0.0, 1.0);
    }
}

pub(super) fn resample_normalize(
    src: &[f32],
    sw: usize,
    sh: usize,
    dw: usize,
    dh: usize,
    window: (f32, f32),
    gamma: f32,
) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    if sw == 0 || sh == 0 || src.is_empty() {
        return out;
    }
    let (lo, hi) = if (window.1 - window.0).abs() > 1e-9 {
        window
    } else {
        let mut mn = f32::INFINITY;
        let mut mx = f32::NEG_INFINITY;
        for &v in src {
            if v.is_finite() {
                mn = mn.min(v);
                mx = mx.max(v);
            }
        }
        if mx > mn { (mn, mx) } else { (0.0, 1.0) }
    };
    let span = (hi - lo).max(1e-9);
    let g = gamma.clamp(0.1, 5.0);
    for y in 0..dh {
        let sy = ((y as f32 + 0.5) * sh as f32 / dh as f32 - 0.5).clamp(0.0, (sh - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(sh - 1);
        let fy = sy - y0 as f32;
        for x in 0..dw {
            let sx = ((x as f32 + 0.5) * sw as f32 / dw as f32 - 0.5).clamp(0.0, (sw - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(sw - 1);
            let fx = sx - x0 as f32;
            let v00 = src[y0 * sw + x0];
            let v10 = src[y0 * sw + x1];
            let v01 = src[y1 * sw + x0];
            let v11 = src[y1 * sw + x1];
            let v = (v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy;
            let n = ((v - lo) / span).clamp(0.0, 1.0);
            out[y * dw + x] = if (g - 1.0).abs() < 1e-3 { n } else { n.powf(g) };
        }
    }
    out
}

pub(super) fn render_mono_bgra(img: &[f32], rgb: [f32; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(img.len() * 4);
    for &v in img {
        let v = v.clamp(0.0, 1.0);
        out.push((v * rgb[2] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((v * rgb[1] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((v * rgb[0] * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(255);
    }
    out
}

pub(super) fn render_mask_overlay_bgra(base: &[f32], mask: &[f32], rgb: [f32; 3]) -> Vec<u8> {
    let mut out = Vec::with_capacity(base.len() * 4);
    for (&v, &m) in base.iter().zip(mask.iter()) {
        let v = v.clamp(0.0, 1.0);
        let mut r = v * rgb[0];
        let mut g = v * rgb[1];
        let mut b = v * rgb[2];
        if m > 0.5 {
            r = r * 0.45 + 0.10;
            g = g * 0.45 + 0.85;
            b = b * 0.45 + 0.95;
        }
        out.push((b * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((g * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push((r * 255.0).round().clamp(0.0, 255.0) as u8);
        out.push(255);
    }
    out
}

pub(super) fn blur_separable(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let r = (sigma * 2.5).ceil() as isize;
    let mut k = Vec::with_capacity((2 * r + 1) as usize);
    let mut sum = 0.0f32;
    for d in -r..=r {
        let wt = (-0.5 * (d as f32 / sigma).powi(2)).exp();
        k.push(wt);
        sum += wt;
    }
    for wt in &mut k {
        *wt /= sum;
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut acc = 0.0f32;
            for (i, &wt) in k.iter().enumerate() {
                let sx = (x as isize + i as isize - r).clamp(0, w as isize - 1) as usize;
                acc += src[row + sx] * wt;
            }
            tmp[row + x] = acc;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut acc = 0.0f32;
            for (i, &wt) in k.iter().enumerate() {
                let sy = (y as isize + i as isize - r).clamp(0, h as isize - 1) as usize;
                acc += tmp[sy * w + x] * wt;
            }
            out[y * w + x] = acc;
        }
    }
    out
}

pub(super) fn preview_median(src: &[f32], w: usize, h: usize, r: isize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let mut buf = Vec::with_capacity(((2 * r + 1) * (2 * r + 1)) as usize);
    for y in 0..h {
        for x in 0..w {
            buf.clear();
            for dy in -r..=r {
                let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                for dx in -r..=r {
                    let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    buf.push(src[sy * w + sx]);
                }
            }
            buf.sort_unstable_by(|a, b| a.total_cmp(b));
            out[y * w + x] = buf[buf.len() / 2];
        }
    }
    out
}

pub(super) fn preview_sobel(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let at = |x: isize, y: isize| src[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let gx = -at(x - 1, y - 1) + at(x + 1, y - 1) - 2.0 * at(x - 1, y) + 2.0 * at(x + 1, y) - at(x - 1, y + 1)
                + at(x + 1, y + 1);
            let gy = -at(x - 1, y - 1) - 2.0 * at(x, y - 1) - at(x + 1, y - 1)
                + at(x - 1, y + 1)
                + 2.0 * at(x, y + 1)
                + at(x + 1, y + 1);
            out[y as usize * w + x as usize] = gx.hypot(gy);
        }
    }
    normalize_peak(&mut out);
    out
}

pub(super) fn preview_laplace(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let at = |x: isize, y: isize| src[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    for y in 0..h as isize {
        for x in 0..w as isize {
            let v = (4.0 * at(x, y) - at(x - 1, y) - at(x + 1, y) - at(x, y - 1) - at(x, y + 1)).abs();
            out[y as usize * w + x as usize] = v;
        }
    }
    normalize_peak(&mut out);
    out
}

pub(super) fn morph_erode(src: &[f32], w: usize, h: usize, r: isize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut m = f32::INFINITY;
            for dx in -r..=r {
                let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                m = m.min(src[row + sx]);
            }
            tmp[row + x] = m;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = f32::INFINITY;
            for dy in -r..=r {
                let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                m = m.min(tmp[sy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
}

pub(super) fn morph_dilate(src: &[f32], w: usize, h: usize, r: isize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let mut m = f32::NEG_INFINITY;
            for dx in -r..=r {
                let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                m = m.max(src[row + sx]);
            }
            tmp[row + x] = m;
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = f32::NEG_INFINITY;
            for dy in -r..=r {
                let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                m = m.max(tmp[sy * w + x]);
            }
            out[y * w + x] = m;
        }
    }
    out
}

pub(super) fn preview_rolling_ball(src: &[f32], w: usize, h: usize, r: isize) -> Vec<f32> {
    let bg = morph_dilate(&morph_erode(src, w, h, r), w, h, r);
    let bg = blur_separable(&bg, w, h, 3.0);
    let mut out: Vec<f32> = src.iter().zip(bg.iter()).map(|(&a, &b)| (a - b).max(0.0)).collect();
    normalize_peak(&mut out);
    out
}

pub(super) fn preview_tophat(src: &[f32], w: usize, h: usize, r: isize) -> Vec<f32> {
    let opened = morph_dilate(&morph_erode(src, w, h, r), w, h, r);
    let mut out: Vec<f32> = src.iter().zip(opened.iter()).map(|(&a, &b)| (a - b).max(0.0)).collect();
    normalize_peak(&mut out);
    out
}

pub(super) fn preview_clahe(src: &[f32], w: usize, h: usize, clip: f32) -> Vec<f32> {
    let mean = blur_separable(src, w, h, 8.0);
    let sq: Vec<f32> = src.iter().zip(mean.iter()).map(|(&a, &m)| (a - m) * (a - m)).collect();
    let var = blur_separable(&sq, w, h, 8.0);
    let gain = (clip * 0.45).clamp(0.4, 2.5);
    src.iter()
        .zip(mean.iter().zip(var.iter()))
        .map(|(&a, (&m, &v))| {
            let std = v.sqrt().max(0.06);
            (0.5 + gain * (a - m) / (2.2 * std)).clamp(0.0, 1.0)
        })
        .collect()
}

pub(super) fn histogram_256(src: &[f32]) -> [u32; 256] {
    let mut h = [0u32; 256];
    for &v in src {
        let bin = (v.clamp(0.0, 1.0) * 255.0).round() as usize;
        h[bin.min(255)] += 1;
    }
    h
}

pub(super) fn preview_otsu(src: &[f32]) -> Vec<f32> {
    let counts: Vec<f64> = histogram_256(src).iter().map(|&c| c as f64).collect();
    let best_t = lucem_core::stats::otsu_bin(&counts).unwrap_or(128);
    let thresh = best_t as f32 / 255.0;
    src.iter().map(|&v| if v > thresh { 1.0 } else { 0.0 }).collect()
}

pub(super) fn preview_li(src: &[f32]) -> Vec<f32> {
    let mut t = src.iter().sum::<f32>() / (src.len().max(1) as f32);
    for _ in 0..20 {
        let (mut s_lo, mut n_lo, mut s_hi, mut n_hi) = (0.0f32, 0usize, 0.0f32, 0usize);
        for &v in src {
            if v <= t {
                s_lo += v;
                n_lo += 1;
            } else {
                s_hi += v;
                n_hi += 1;
            }
        }
        if n_lo == 0 || n_hi == 0 {
            break;
        }
        let m_lo = (s_lo / n_lo as f32).max(1e-4);
        let m_hi = (s_hi / n_hi as f32).max(1e-4);
        let next = (m_hi - m_lo) / (m_hi.ln() - m_lo.ln()).max(1e-4);
        if (next - t).abs() < 1e-3 {
            t = next;
            break;
        }
        t = next;
    }
    src.iter().map(|&v| if v > t { 1.0 } else { 0.0 }).collect()
}

pub(super) fn preview_triangle(src: &[f32]) -> Vec<f32> {
    let h = histogram_256(src);
    let (peak_i, &peak_h) = h.iter().enumerate().max_by_key(|(_, c)| *c).unwrap_or((0, &1));
    let last_i = h.iter().rposition(|&c| c > 0).unwrap_or(255).max(peak_i + 1);
    let (dx, dy) = ((last_i - peak_i) as f32, -(peak_h as f32));
    let len = dx.hypot(dy).max(1.0);
    let mut best_i = peak_i;
    let mut best_d = -1.0f32;
    for (i, &hi) in h.iter().enumerate().take(last_i + 1).skip(peak_i) {
        let d = ((i - peak_i) as f32 * dy - (hi as f32 - peak_h as f32) * dx).abs() / len;
        if d > best_d {
            best_d = d;
            best_i = i;
        }
    }
    let thresh = best_i as f32 / 255.0;
    src.iter().map(|&v| if v > thresh { 1.0 } else { 0.0 }).collect()
}

pub(super) fn preview_canny(src: &[f32], w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let smooth = blur_separable(src, w, h, sigma);
    let grad = preview_sobel(&smooth, w, h);
    grad.into_iter().map(|v| if v > 0.22 { 1.0 } else { 0.0 }).collect()
}
