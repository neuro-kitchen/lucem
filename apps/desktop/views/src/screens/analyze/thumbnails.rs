//! Row thumbnail provider for lucem's Analyze table (regions and cells): renders off the UI
//! thread in four user-selectable styles (Outline, Single channel / DAPI, Display channels, and
//! Image + outline).

use std::sync::Arc;

use kitchen_table::{ThumbnailPixels, ThumbnailProvider, ThumbnailRequest, ThumbnailStyle};
use lucem::io::Pyramid;

use crate::domain::annotation::{Annotation, rasterize};
use crate::view::{ChannelDisplay, composite_bgra};

/// Renders per-row object thumbnails for [`kitchen_table::TableView`].
pub(super) struct ObjectThumbnails {
    py: Arc<Pyramid>,
    displays: Vec<ChannelDisplay>,
    cursor_z: usize,
    shapes: Vec<Option<(Annotation, [u8; 3])>>,
}

impl ObjectThumbnails {
    pub(super) fn new(
        py: Arc<Pyramid>,
        displays: Vec<ChannelDisplay>,
        cursor_z: usize,
        shapes: Vec<Option<(Annotation, [u8; 3])>>,
    ) -> Self {
        Self { py, displays, cursor_z, shapes }
    }
}

impl ThumbnailProvider for ObjectThumbnails {
    fn styles(&self) -> Vec<ThumbnailStyle> {
        vec![
            ThumbnailStyle::new("overlay", "Image + outline"),
            ThumbnailStyle::new("outline", "Outline"),
            ThumbnailStyle::new("channel0", "Single channel (DAPI)"),
            ThumbnailStyle::new("display", "Display channels"),
        ]
    }

    fn render(&self, req: &ThumbnailRequest) -> Option<ThumbnailPixels> {
        let (a, outline) = self.shapes.get(req.row)?.as_ref()?;
        let (x0, y0, x1, y1) = a.shape.bounds();
        let pad = (x1 - x0).max(y1 - y0) * 0.15 + 4.0;
        let (rx0, ry0) = ((x0 - pad).max(0.0), (y0 - pad).max(0.0));
        let (rx1, ry1) = ((x1 + pad).min(self.py.width() as f64), (y1 + pad).min(self.py.height() as f64));
        if rx1 <= rx0 || ry1 <= ry0 {
            return None;
        }
        let target = req.width.max(req.height).max(24) as f64;
        let side = (rx1 - rx0).max(ry1 - ry0);
        let level = (0..self.py.levels.len())
            .find(|&l| side / self.py.levels[l].downsample <= target)
            .unwrap_or(self.py.coarsest());
        let l = &self.py.levels[level];
        let ds = l.downsample;
        let (lx0, ly0) = ((rx0 / ds) as usize, (ry0 / ds) as usize);
        let lw = (((rx1 - rx0) / ds).ceil() as usize).max(1).min(l.width.saturating_sub(lx0)).max(1);
        let lh = (((ry1 - ry0) / ds).ceil() as usize).max(1).min(l.height.saturating_sub(ly0)).max(1);
        let plane = ((a.z.unwrap_or(self.cursor_z) as f64 / l.z_downsample) as usize).min(l.depth - 1);

        let style = req.style.as_ref();
        let draw_image = style != "outline";
        let draw_outline = matches!(style, "outline" | "overlay");

        let mut rgba = if draw_image {
            let mut planes = Vec::new();
            if style == "channel0" {
                if let Some(d) = self.displays.first() {
                    let mut mono = *d;
                    mono.visible = true;
                    mono.color = [1.0, 1.0, 1.0];
                    if let Ok(buf) = self.py.read_region_at(level, 0, plane, lx0, ly0, lw, lh) {
                        planes.push((buf, mono));
                    }
                }
            } else {
                for (c, d) in self.displays.iter().enumerate().filter(|(_, d)| d.visible) {
                    if let Ok(buf) = self.py.read_region_at(level, c, plane, lx0, ly0, lw, lh) {
                        planes.push((buf, *d));
                    }
                }
            }
            let refs: Vec<(&[f32], ChannelDisplay)> = planes.iter().map(|(v, d)| (v.as_slice(), *d)).collect();
            let mut buf = if refs.is_empty() { vec![0u8; lw * lh * 4] } else { composite_bgra(&refs, lw * lh) };
            // composite_bgra returns BGRA; convert to RGBA for ThumbnailPixels
            for px in buf.as_chunks_mut::<4>().0 {
                px.swap(0, 2);
            }
            buf
        } else {
            vec![0u8; lw * lh * 4]
        };

        if draw_outline {
            let mask = rasterize(&[a], None, lx0, ly0, lw, lh, ds);
            for y in 0..lh {
                for x in 0..lw {
                    let i = y * lw + x;
                    if mask[i] == 0 {
                        continue;
                    }
                    let edge = x == 0
                        || y == 0
                        || x + 1 == lw
                        || y + 1 == lh
                        || mask[i - 1] == 0
                        || mask[i + 1] == 0
                        || mask[i - lw] == 0
                        || mask[i + lw] == 0;
                    if edge {
                        rgba[i * 4..i * 4 + 4].copy_from_slice(&[outline[0], outline[1], outline[2], 255]);
                    }
                }
            }
        }

        ThumbnailPixels::new(lw as u32, lh as u32, rgba)
    }
}
