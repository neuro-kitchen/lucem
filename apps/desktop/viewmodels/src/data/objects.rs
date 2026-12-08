//! The objects of an analysis as the app shows them: cells and tiles by image (many more than
//! annotations: they live here, drawn from a raster, exported rather than edited one by one),
//! class maps and density maps as layers. Whatever finds them (the histology plugin, a model, a
//! pipeline) puts them here; the canvas, Layers, Selection and Analyze show them by their type.
//!
//! Saved with the project in `<folder>/objects/<image>.objects.parquet` (GeoParquet: see
//! `lucem::objects::parquet`); a project saved before as `<image>.objects.json.gz` is converted
//! when it opens.

use std::collections::HashMap;
use std::path::Path;
#[cfg(not(target_family = "wasm"))]
use std::path::PathBuf;
use std::sync::Arc;

use gpui_kit::{AppContext as _, Context, RenderImage};
use lucem::objects::{ClassArea, HistObject, IntensityClass};
#[cfg(not(target_family = "wasm"))]
use serde::Deserialize;

use crate::data::store::Store;

/// The server plugin that answers for objects kept on a server (`lucem runtime`).
#[cfg(target_family = "wasm")]
pub const SERVER_OBJECTS: &str = "hist";

/// How detected cells are rendered over the slide (Auto switches smoothly by zoom LOD).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CellStyle {
    #[default]
    Auto,
    Outlines,
    FillOutline,
    Centroids,
    Density,
}

impl CellStyle {
    pub const ALL: [Self; 5] = [Self::Auto, Self::Outlines, Self::FillOutline, Self::Centroids, Self::Density];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto LOD",
            Self::Outlines => "Outlines",
            Self::FillOutline => "Fill + outline",
            Self::Centroids => "Centroids",
            Self::Density => "Density",
        }
    }
}

/// The objects and maps of every image, and how they are drawn.
pub struct ObjectLayers {
    /// Cells by image (local or lightweight preview sample when backed by a server); shared, so
    /// a snapshot for work off the UI thread (Analyze's tables) is a pointer, not a copy.
    pub cells: HashMap<String, Arc<Vec<HistObject>>>,
    /// True server-side cell count by image when backed by `lucem runtime` (rendered via server
    /// viewport tiles without downloading 100k+ JSON polygons to the browser).
    pub remote_cells: HashMap<String, usize>,
    /// True server-side tile count by image when backed by `lucem runtime`.
    pub remote_tiles: HashMap<String, usize>,
    /// Superpixel tiles by image (shared, as `cells`).
    pub tiles: HashMap<String, Arc<Vec<HistObject>>>,
    /// Bumped when objects change (the canvas redraws them).
    pub rev: u64,
    pub show: bool,
    /// Multi-resolution rendering style for detected cells.
    pub cell_style: CellStyle,
    /// Outline stroke thickness in screen pixels (1.0..=3.0) at micro zoom.
    pub cell_stroke_px: f32,
    /// Class maps by image.
    pub class_maps: HashMap<String, ClassMap>,
    /// Density maps by image.
    pub density_maps: HashMap<String, DensityLayer>,
    /// The class and density maps drawn.
    pub show_maps: bool,
}

impl Default for ObjectLayers {
    fn default() -> Self {
        Self {
            cells: HashMap::new(),
            remote_cells: HashMap::new(),
            remote_tiles: HashMap::new(),
            tiles: HashMap::new(),
            rev: 0,
            show: true,
            cell_style: CellStyle::Auto,
            cell_stroke_px: 1.5,
            class_maps: HashMap::new(),
            density_maps: HashMap::new(),
            show_maps: true,
        }
    }
}

impl ObjectLayers {
    /// Total detected cells for `img` (server-side authoritative count if larger than local sample).
    pub fn cell_count(&self, img: &str) -> usize {
        self.cells.get(img).map_or(0, |c| c.len()).max(self.remote_cells.get(img).copied().unwrap_or(0))
    }

    /// Total superpixel tiles for `img`.
    pub fn tile_count(&self, img: &str) -> usize {
        self.tiles.get(img).map_or(0, |t| t.len()).max(self.remote_tiles.get(img).copied().unwrap_or(0))
    }
}

/// Whether an error says the GPU stopped responding (a lost or poisoned device).
pub fn is_device_lost(msg: &str) -> bool {
    let m = msg.to_lowercase();
    m.contains("poisoned") || m.contains("device is lost") || m.contains("device lost") || m.contains("devicelost")
}

/// What a lost device is called to a person.
pub const DEVICE_LOST: &str = "The GPU stopped responding (often a job too large for it). lucem restarts it on the next run: run again, or try a smaller region.";

/// A pixel classifier's output over a region of an image.
pub struct ClassMap {
    /// Level-0 `x, y, w, h` it covers; `ds` level-0 px per map pixel.
    pub rect: [f64; 4],
    pub width: usize,
    pub height: usize,
    pub ds: f64,
    /// `0`: none (outside the region), `k`: `classes[k − 1]`.
    pub map: Vec<u8>,
    pub classes: Vec<String>,
    pub areas: Vec<ClassArea>,
    pub image: Arc<RenderImage>,
}

pub struct DensityLayer {
    pub rect: [f64; 4],
    pub max: f32,
    pub label: String,
    pub image: Arc<RenderImage>,
}

/// An image's objects: its cells and its tiles (shared with the layers, never copied to save).
// In a page it is only made: saving is the desktop's
#[cfg_attr(target_family = "wasm", allow(dead_code))]
#[derive(Default)]
struct ObjectsDoc {
    cells: Arc<Vec<HistObject>>,
    tiles: Arc<Vec<HistObject>>,
}

/// `results/objects/` of the project (the detected objects are kept and shared); a project
/// saved before keeps them in `objects/`, moved there once.
#[cfg(not(target_family = "wasm"))]
fn objects_dir(folder: &Path) -> PathBuf {
    let new = crate::data::project_layout(folder).result("objects");
    let old = folder.join("objects");
    if !new.exists() && old.is_dir() {
        let _ = std::fs::create_dir_all(folder.join(kitchen_shell::project::RESULTS));
        let _ = std::fs::rename(&old, &new);
    }
    new
}

#[cfg(not(target_family = "wasm"))]
fn safe_name(image: &str) -> String {
    image.chars().map(|c| if c.is_ascii_alphanumeric() || c == '-' || c == '_' { c } else { '_' }).collect()
}

/// `<folder>/objects/<image>.objects.parquet`.
#[cfg(not(target_family = "wasm"))]
fn objects_file(folder: &Path, image: &str) -> PathBuf {
    objects_dir(folder).join(format!("{}.objects.parquet", safe_name(image)))
}

/// Where a project saved before kept them (`<image>.objects.json.gz`): converted on open.
#[cfg(not(target_family = "wasm"))]
fn old_objects_file(folder: &Path, image: &str) -> PathBuf {
    objects_dir(folder).join(format!("{}.objects.json.gz", safe_name(image)))
}

#[cfg(not(target_family = "wasm"))]
fn write_objects(path: &Path, o: &ObjectsDoc) -> Result<(), String> {
    lucem::objects::parquet::write(path, &[("cells", o.cells.as_slice()), ("tiles", o.tiles.as_slice())])
}

#[cfg(not(target_family = "wasm"))]
fn read_objects(path: &Path) -> Result<ObjectsDoc, String> {
    let mut doc = ObjectsDoc::default();
    for (layer, objects) in lucem::objects::parquet::read(path)? {
        match layer.as_str() {
            "tiles" => doc.tiles = Arc::new(objects),
            _ => doc.cells = Arc::new(objects),
        }
    }
    Ok(doc)
}

/// An old `.objects.json.gz`, read to be converted.
#[cfg(not(target_family = "wasm"))]
fn read_old(path: &Path) -> Result<ObjectsDoc, String> {
    use std::io::Read as _;
    let mut bytes = Vec::new();
    flate2::read::GzDecoder::new(std::fs::File::open(path).map_err(|e| e.to_string())?)
        .read_to_end(&mut bytes)
        .map_err(|e| e.to_string())?;
    /// What `<image>.objects.json.gz` held.
    #[derive(Default, Deserialize)]
    #[serde(default)]
    struct Old {
        cells: Vec<HistObject>,
        tiles: Vec<HistObject>,
    }
    let old: Old = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
    Ok(ObjectsDoc { cells: Arc::new(old.cells), tiles: Arc::new(old.tiles) })
}

/// The objects of `images` saved in a project folder, and what could not be read. An image's old
/// `.objects.json.gz` is written again as GeoParquet and removed.
#[cfg(not(target_family = "wasm"))]
pub(crate) fn load_folder(folder: &Path, images: &[String]) -> (ObjectLayers, Vec<String>) {
    let mut st = ObjectLayers::default();
    let mut errors = Vec::new();
    for img in images {
        let (f, old) = (objects_file(folder, img), old_objects_file(folder, img));
        let read = if f.is_file() {
            read_objects(&f).map_err(|e| format!("{}: {e}", crate::domain::paths::short_path(&f)))
        } else if old.is_file() {
            read_old(&old)
                .and_then(|o| write_objects(&f, &o).map(|()| o))
                .inspect(|_| {
                    let _ = std::fs::remove_file(&old);
                })
                .map_err(|e| format!("{}: {e}", crate::domain::paths::short_path(&old)))
        } else {
            continue;
        };
        match read {
            Ok(o) => {
                if !o.cells.is_empty() {
                    st.cells.insert(img.clone(), o.cells);
                }
                if !o.tiles.is_empty() {
                    st.tiles.insert(img.clone(), o.tiles);
                }
            }
            Err(e) => errors.push(e),
        }
    }
    (st, errors)
}

/// A page keeps no project folder.
#[cfg(target_family = "wasm")]
pub(crate) fn load_folder(_: &Path, _: &[String]) -> (ObjectLayers, Vec<String>) {
    (ObjectLayers::default(), Vec::new())
}

/// The colour of an intensity class.
pub fn intensity_color(c: IntensityClass) -> [u8; 3] {
    match c {
        IntensityClass::Negative => [80, 120, 235],
        IntensityClass::OnePlus => [250, 210, 60],
        IntensityClass::TwoPlus => [245, 140, 40],
        IntensityClass::Positive | IntensityClass::ThreePlus => [225, 50, 50],
    }
}

/// A colour per class name, stable (classes the project does not have).
pub fn hashed_color(name: &str) -> [u8; 3] {
    let h = name.bytes().fold(2_166_136_261u32, |h, b| (h ^ b as u32).wrapping_mul(16_777_619));
    crate::screens::explore::view::label_color(h | 1)
}

/// Multi-resolution Level-of-Detail (LOD) cell overlay renderer:
/// - **Macro zoom (`Density`):** smooth spatial density heatmap with weighted phenotype colors
/// - **Mid zoom (`Centroids`):** anti-aliased soft-edged centroid disks with subtle dark halos
/// - **Micro zoom (`Outlines` / `FillOutline`):** crisp contours with dark outer halo,
///   configurable stroke thickness, and nucleus/cytoplasm distinction
///
/// Selected objects (`selected`: their indices) are highlighted in bright white.
#[allow(clippy::too_many_arguments)]
pub fn cells_raster(
    cells: &[HistObject],
    color: &dyn Fn(&HistObject) -> [u8; 3],
    rect: [f64; 4],
    ds: f64,
    alpha: f32,
    selected: &std::collections::HashSet<usize>,
    style: CellStyle,
    stroke_px: f32,
) -> Option<Arc<RenderImage>> {
    // Cap raster buffer to <= 1024 px per side so large viewports never allocate oversized RGBA buffers
    let ds = ds.max(rect[2].max(rect[3]) / 1024.0);
    let (w, h) = (((rect[2] / ds).ceil() as usize).clamp(1, 1024), ((rect[3] / ds).ceil() as usize).clamp(1, 1024));
    let origin = [rect[0], rect[1]];
    let inside: Vec<(usize, &HistObject, [f64; 4])> = cells
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            let (x0, y0, x1, y1) = lucem::objects::polygon::bounds(&c.roi);
            (x1 >= rect[0] && y1 >= rect[1] && x0 <= rect[0] + rect[2] && y0 <= rect[1] + rect[3]).then_some((
                i,
                c,
                [x0, y0, x1, y1],
            ))
        })
        .collect();
    if inside.is_empty() {
        return None;
    }

    // Estimate average cell diameter in screen pixels from a quick sample
    let sample_step = (inside.len() / 64).max(1);
    let (mut sum_diam, mut n_sample) = (0.0f64, 0usize);
    for (_, _, b) in inside.iter().step_by(sample_step) {
        sum_diam += ((b[2] - b[0]) + (b[3] - b[1])) * 0.5 / ds;
        n_sample += 1;
    }
    let avg_px = if n_sample > 0 { sum_diam / n_sample as f64 } else { 12.0 };
    let effective = match style {
        CellStyle::Auto => {
            if avg_px < 3.5 {
                CellStyle::Density
            } else if avg_px < 10.0 {
                CellStyle::Centroids
            } else {
                CellStyle::FillOutline
            }
        }
        other => other,
    };

    let alpha = alpha.clamp(0.0, 1.0);
    let mut out = vec![0u8; w * h * 4];

    match effective {
        CellStyle::Density => {
            // Tier 1 (Macro LOD): 4px-binned smooth spatial density heatmap with phenotype blending
            const BIN: usize = 4;
            let (gw, gh) = (w.div_ceil(BIN), h.div_ceil(BIN));
            let mut count = vec![0.0f32; gw * gh];
            let mut sum_r = vec![0.0f32; gw * gh];
            let mut sum_g = vec![0.0f32; gw * gh];
            let mut sum_b = vec![0.0f32; gw * gh];
            for (_, c, b) in &inside {
                let cx = ((b[0] + b[2]) * 0.5 - origin[0]) / ds;
                let cy = ((b[1] + b[3]) * 0.5 - origin[1]) / ds;
                let gx = ((cx / BIN as f64).floor() as isize).clamp(0, gw as isize - 1) as usize;
                let gy = ((cy / BIN as f64).floor() as isize).clamp(0, gh as isize - 1) as usize;
                let rgb = color(c);
                // Soft 3x3 tent splat for smooth heatmap appearance
                for dy in -1isize..=1 {
                    let ny = gy as isize + dy;
                    if ny < 0 || ny >= gh as isize {
                        continue;
                    }
                    for dx in -1isize..=1 {
                        let nx = gx as isize + dx;
                        if nx < 0 || nx >= gw as isize {
                            continue;
                        }
                        let weight = match (dx.abs(), dy.abs()) {
                            (0, 0) => 1.0f32,
                            (1, 0) | (0, 1) => 0.45f32,
                            _ => 0.20f32,
                        };
                        let idx = ny as usize * gw + nx as usize;
                        count[idx] += weight;
                        sum_r[idx] += rgb[0] as f32 * weight;
                        sum_g[idx] += rgb[1] as f32 * weight;
                        sum_b[idx] += rgb[2] as f32 * weight;
                    }
                }
            }
            let max_c = count.iter().copied().fold(0.0f32, f32::max).max(1.0);
            let denom = (1.0 + max_c).ln().max(1e-3);
            for y in 0..h {
                let gy = (y / BIN).min(gh - 1);
                let row = y * w;
                for x in 0..w {
                    let gx = (x / BIN).min(gw - 1);
                    let gi = gy * gw + gx;
                    let c = count[gi];
                    if c < 0.05 {
                        continue;
                    }
                    let norm = ((1.0 + c).ln() / denom).clamp(0.0, 1.0);
                    let a = (norm.powf(0.75) * alpha * 210.0).clamp(0.0, 230.0) as u8;
                    if a == 0 {
                        continue;
                    }
                    let r = (sum_r[gi] / c).clamp(0.0, 255.0) as u8;
                    let g = (sum_g[gi] / c).clamp(0.0, 255.0) as u8;
                    let b = (sum_b[gi] / c).clamp(0.0, 255.0) as u8;
                    let i = (row + x) * 4;
                    out[i..i + 4].copy_from_slice(&[b, g, r, a]);
                }
            }
            return Some(crate::screens::explore::view::bgra_image(w, h, out));
        }
        CellStyle::Centroids => {
            // Tier 2 (Mid LOD): anti-aliased centroid disks with dark halo & selection ring
            let base_r = (avg_px as f32 * 0.36).clamp(2.2, 4.2);
            let halo_r = base_r + 1.0;
            // Density-aware alpha scaling so crowded regions stay readable
            let density = inside.len() as f32 / ((w * h) as f32 / 100.0).max(1.0);
            let a_scale = (1.0 / (1.0 + density * 0.15)).clamp(0.45, 1.0);
            let a_max = alpha * a_scale * 225.0;
            for (idx, c, b) in &inside {
                let cx = (((b[0] + b[2]) * 0.5 - origin[0]) / ds) as f32;
                let cy = (((b[1] + b[3]) * 0.5 - origin[1]) / ds) as f32;
                let picked = selected.contains(idx);
                let r = if picked { base_r + 1.2 } else { base_r };
                let hr = if picked { r + 1.4 } else { halo_r };
                let rgb = if picked { [255, 255, 255] } else { color(c) };
                let px0 = ((cx - hr - 1.0).floor() as isize).clamp(0, w as isize - 1) as usize;
                let py0 = ((cy - hr - 1.0).floor() as isize).clamp(0, h as isize - 1) as usize;
                let px1 = ((cx + hr + 1.0).ceil() as isize).clamp(0, w as isize - 1) as usize;
                let py1 = ((cy + hr + 1.0).ceil() as isize).clamp(0, h as isize - 1) as usize;
                for py in py0..=py1 {
                    let dy = py as f32 + 0.5 - cy;
                    let row = py * w;
                    for px in px0..=px1 {
                        let dx = px as f32 + 0.5 - cx;
                        let dist = dx.hypot(dy);
                        if dist > hr {
                            continue;
                        }
                        let i = (row + px) * 4;
                        if dist <= r {
                            // Anti-aliased interior edge
                            let cov = (r + 0.6 - dist).clamp(0.0, 1.0);
                            let a = if picked { (cov * 255.0) as u8 } else { (cov * a_max) as u8 };
                            if a >= out[i + 3] {
                                out[i..i + 4].copy_from_slice(&[rgb[2], rgb[1], rgb[0], a]);
                            }
                        } else {
                            // Subtle dark halo ring
                            let cov = (hr - dist).clamp(0.0, 1.0);
                            let ha = (cov * alpha * 140.0) as u8;
                            if ha > out[i + 3] {
                                out[i..i + 4].copy_from_slice(&[0, 0, 0, ha]);
                            }
                        }
                    }
                }
            }
            return Some(crate::screens::explore::view::bgra_image(w, h, out));
        }
        CellStyle::Outlines | CellStyle::FillOutline | CellStyle::Auto => {}
    }

    // Tier 3 (Micro LOD): crisp contours with dark outer halo, configurable stroke, & nucleus tint
    let (mut nuc, mut cell) = (vec![0u32; w * h], vec![0u32; w * h]);
    let (mut min_px, mut min_py, mut max_px, mut max_py) = (w, h, 0usize, 0usize);
    for (i, c, b) in &inside {
        let id = *i as u32 + 1;
        let px0 = (((b[0] - origin[0]) / ds).floor() as isize).clamp(0, w as isize - 1) as usize;
        let py0 = (((b[1] - origin[1]) / ds).floor() as isize).clamp(0, h as isize - 1) as usize;
        let px1 = (((b[2] - origin[0]) / ds).ceil() as isize).clamp(0, w as isize - 1) as usize;
        let py1 = (((b[3] - origin[1]) / ds).ceil() as isize).clamp(0, h as isize - 1) as usize;
        min_px = min_px.min(px0);
        min_py = min_py.min(py0);
        max_px = max_px.max(px1);
        max_py = max_py.max(py1);
        if px1.saturating_sub(px0) <= 2 && py1.saturating_sub(py0) <= 2 {
            for py in py0..=py1 {
                let row = py * w;
                for px in px0..=px1 {
                    cell[row + px] = id;
                    nuc[row + px] = id;
                }
            }
            continue;
        }
        lucem::objects::polygon::fill(&c.roi, &mut cell, w, h, origin, ds, id);
        if effective != CellStyle::Outlines {
            match &c.nucleus {
                Some(n) => lucem::objects::polygon::fill(n, &mut nuc, w, h, origin, ds, id),
                None if c.class.is_some() || c.intensity.is_some() => {
                    lucem::objects::polygon::fill(&c.roi, &mut nuc, w, h, origin, ds, id)
                }
                None => {}
            }
        }
    }
    if min_px > max_px || min_py > max_py {
        return None;
    }
    let y_start = min_py.saturating_sub(1);
    let y_end = (max_py + 1).min(h - 1);
    let x_start = min_px.saturating_sub(1);
    let x_end = (max_px + 1).min(w - 1);
    let thick = stroke_px.round().clamp(1.0, 3.0) as isize;
    let a_fill = (alpha * 72.0) as u8;
    let a_nuc = (alpha * 115.0) as u8;
    let a_line = (alpha * 238.0) as u8;
    let a_halo = (alpha * 145.0) as u8;
    for y in y_start..=y_end {
        let row = y * w;
        for x in x_start..=x_end {
            let i = row + x;
            let (n, c) = (nuc[i], cell[i]);
            if c == 0 && n == 0 {
                // Dark 1px outer halo around cell exterior for crisp contrast on bright tissue
                let adj = (x > 0 && cell[i - 1] != 0)
                    || (x + 1 < w && cell[i + 1] != 0)
                    || (y > 0 && cell[i - w] != 0)
                    || (y + 1 < h && cell[i + w] != 0);
                if adj {
                    out[i * 4..i * 4 + 4].copy_from_slice(&[0, 0, 0, a_halo]);
                }
                continue;
            }
            let mut is_edge = false;
            if c != 0 {
                'edge_check: for dy in -thick..=thick {
                    let ny = y as isize + dy;
                    if ny < 0 || ny >= h as isize {
                        is_edge = true;
                        break;
                    }
                    let nrow = ny as usize * w;
                    for dx in -thick..=thick {
                        if dx * dx + dy * dy > thick * thick {
                            continue;
                        }
                        let nx = x as isize + dx;
                        if nx < 0 || nx >= w as isize || cell[nrow + nx as usize] != c {
                            is_edge = true;
                            break 'edge_check;
                        }
                    }
                }
            }
            let is_nuc_edge = n != 0
                && effective != CellStyle::Outlines
                && (x == 0
                    || y == 0
                    || x + 1 == w
                    || y + 1 == h
                    || nuc[i - 1] != n
                    || nuc[i + 1] != n
                    || nuc[i - w] != n
                    || nuc[i + w] != n);

            let (id, a) = if is_edge {
                (c, a_line)
            } else if is_nuc_edge {
                (n, (a_line as f32 * 0.72) as u8)
            } else if effective != CellStyle::Outlines && n != 0 {
                (n, a_nuc)
            } else if effective != CellStyle::Outlines && c != 0 {
                (c, a_fill)
            } else {
                continue;
            };
            let picked = selected.contains(&(id as usize - 1));
            let (rgb, a) = if picked && is_edge {
                ([255, 255, 255], 255)
            } else if picked {
                let base = color(&cells[id as usize - 1]);
                (
                    [
                        (base[0] as u16 + 120).min(255) as u8,
                        (base[1] as u16 + 120).min(255) as u8,
                        (base[2] as u16 + 120).min(255) as u8,
                    ],
                    a.max(120),
                )
            } else {
                (color(&cells[id as usize - 1]), a)
            };
            out[i * 4..i * 4 + 4].copy_from_slice(&[rgb[2], rgb[1], rgb[0], a]);
        }
    }
    Some(crate::screens::explore::view::bgra_image(w, h, out))
}

impl Store {
    /// Removes the currently selected detected cells/tiles on the active image.
    pub fn delete_selected_objects(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active_image.clone() else { return };
        if self.sel.objects.is_empty() {
            return;
        }
        let sel: std::collections::HashSet<&str> = self.sel.objects.iter().map(String::as_str).collect();
        let mut removed = 0usize;
        if let Some(cells) = self.objects.cells.get_mut(&img).map(Arc::make_mut) {
            let before = cells.len();
            cells.retain(|o| !sel.contains(format!("c{}", o.id).as_str()));
            removed += before - cells.len();
        }
        if let Some(tiles) = self.objects.tiles.get_mut(&img).map(Arc::make_mut) {
            let before = tiles.len();
            tiles.retain(|o| !sel.contains(format!("t{}", o.id).as_str()));
            removed += before - tiles.len();
        }
        if removed > 0 {
            self.sel.objects.clear();
            self.objects.rev = self.objects.rev.wrapping_add(1);
            self.set_status(format!("Deleted {removed} detected object(s)"), cx);
            cx.notify();
        }
    }

    /// Merges 2+ selected detected cells on the active image into their convex hull.
    pub fn merge_selected_objects(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active_image.clone() else { return };
        let sel: std::collections::HashSet<&str> = self.sel.objects.iter().map(String::as_str).collect();
        let Some(cells) = self.objects.cells.get_mut(&img).map(Arc::make_mut) else { return };
        let picked: Vec<usize> = cells
            .iter()
            .enumerate()
            .filter_map(|(i, o)| sel.contains(format!("c{}", o.id).as_str()).then_some(i))
            .collect();
        if picked.len() < 2 {
            return;
        }
        // Gather all ROI vertices and build a simple monotone-chain convex hull
        let mut pts: Vec<[f64; 2]> = picked.iter().flat_map(|&i| cells[i].roi.iter().copied()).collect();
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
        pts.dedup();
        if pts.len() < 3 {
            return;
        }
        let cross =
            |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
        let mut lower: Vec<[f64; 2]> = Vec::new();
        for &p in &pts {
            while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], p) <= 0.0 {
                lower.pop();
            }
            lower.push(p);
        }
        let mut upper: Vec<[f64; 2]> = Vec::new();
        for &p in pts.iter().rev() {
            while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], p) <= 0.0 {
                upper.pop();
            }
            upper.push(p);
        }
        lower.pop();
        upper.pop();
        lower.extend(upper);
        let keep_idx = picked[0];
        let keep_id = cells[keep_idx].id;
        cells[keep_idx].roi = lower;
        let remove_set: std::collections::HashSet<usize> = picked[1..].iter().copied().collect();
        let mut idx = 0usize;
        cells.retain(|_| {
            let keep = !remove_set.contains(&idx);
            idx += 1;
            keep
        });
        self.sel.objects = vec![format!("c{keep_id}")];
        self.objects.rev = self.objects.rev.wrapping_add(1);
        self.set_status(format!("Merged {} cells into cell #{keep_id}", picked.len()), cx);
        cx.notify();
    }

    /// The colour a cell is drawn in: its intensity class, else its class's colour.
    pub fn object_color(&self) -> impl Fn(&HistObject) -> [u8; 3] + use<> {
        let classes: HashMap<String, [u8; 3]> = self.doc.classes.iter().map(|c| (c.name.clone(), c.color)).collect();
        move |c: &HistObject| match (c.intensity, &c.class) {
            (Some(i), _) => intensity_color(i),
            (None, Some(name)) => classes.get(name).copied().unwrap_or_else(|| hashed_color(name)),
            (None, None) => [90, 200, 255],
        }
    }

    /// Writes the objects of `images` into the project's folder (in the background); nothing
    /// until the project is saved somewhere.
    pub fn objects_persist(&mut self, images: Vec<String>, cx: &mut Context<Self>) {
        let Some(folder) = self.folder() else { return };
        // The lists are shared, not copied: the UI thread only takes their handles
        let objects: Vec<(String, ObjectsDoc)> = images
            .into_iter()
            .map(|i| {
                let d = ObjectsDoc {
                    cells: self.objects.cells.get(&i).cloned().unwrap_or_default(),
                    tiles: self.objects.tiles.get(&i).cloned().unwrap_or_default(),
                };
                (i, d)
            })
            .collect();
        #[cfg(target_family = "wasm")]
        let _ = (folder, objects);
        #[cfg(target_family = "wasm")]
        let task = cx.background_spawn(async move { Ok::<_, String>(()) });
        #[cfg(not(target_family = "wasm"))]
        let task = cx.background_spawn(async move {
            std::fs::create_dir_all(objects_dir(&folder)).map_err(|e| e.to_string())?;
            for (img, o) in objects {
                let f = objects_file(&folder, &img);
                let _ = std::fs::remove_file(old_objects_file(&folder, &img));
                if o.cells.is_empty() && o.tiles.is_empty() {
                    let _ = std::fs::remove_file(&f);
                    continue;
                }
                write_objects(&f, &o).map_err(|e| format!("{}: {e}", crate::domain::paths::short_path(&f)))?;
            }
            Ok::<_, String>(())
        });
        cx.spawn(async move |this, cx| {
            if let Err(e) = task.await {
                let _ = this.update(cx, |s, cx| s.set_status(format!("Objects not saved: {e}"), cx));
            }
        })
        .detach();
    }

    /// Reads the project's objects (in the background) after it opens.
    pub(crate) fn objects_load(&mut self, cx: &mut Context<Self>) {
        self.objects = ObjectLayers::default();
        let Some(folder) = self.folder() else { return };
        let images: Vec<String> = self.doc.images.iter().map(|i| i.id.clone()).collect();
        let task = cx.background_spawn(async move { load_folder(&folder, &images) });
        cx.spawn(async move |this, cx| {
            let (st, errors) = task.await;
            let _ = this.update(cx, |s, cx| {
                let n: usize = st.cells.values().map(|c| c.len()).sum();
                // Keep the drawing choices made before the objects were read
                let (show, style, stroke, rev) =
                    (s.objects.show, s.objects.cell_style, s.objects.cell_stroke_px, s.objects.rev);
                s.objects = ObjectLayers { show, cell_style: style, cell_stroke_px: stroke, rev: rev + 1, ..st };
                if !errors.is_empty() {
                    s.set_status(format!("Objects not read: {}", errors.join("; ")), cx);
                } else if n > 0 {
                    s.set_status(format!("Opened project {} ({n} cells)", s.doc.name), cx);
                }
                cx.notify();
            });
        })
        .detach();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cell() -> HistObject {
        let mut cell =
            HistObject::new(1, lucem::objects::ObjectKind::Cell, vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]);
        cell.class = Some("Tumor".into());
        cell.measurements.insert("Nucleus: Area µm^2".into(), 12.5);
        cell
    }

    #[test]
    fn objects_are_read_back_from_the_project_folder() {
        let folder = std::env::temp_dir().join(format!("lucem-objects-roundtrip-{}", std::process::id()));
        std::fs::create_dir_all(objects_dir(&folder)).unwrap();
        let tile = HistObject::new(1, lucem::objects::ObjectKind::Tile, vec![[0.0, 0.0], [9.0, 0.0], [9.0, 9.0]]);
        let objects = ObjectsDoc { cells: Arc::new(vec![cell()]), tiles: Arc::new(vec![tile.clone()]) };
        write_objects(&objects_file(&folder, "img1"), &objects).unwrap();
        let (st, errors) = load_folder(&folder, &["img1".to_string(), "img2".to_string()]);
        std::fs::remove_dir_all(&folder).ok();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(st.cells.get("img1").map(|c| c.as_slice()), Some(&[cell()][..]));
        assert_eq!(st.tiles.get("img1").map(|c| c.as_slice()), Some(&[tile][..]));
        assert!(!st.cells.contains_key("img2"));
    }

    /// A project saved before (`.objects.json.gz`) opens with its objects, written again as
    /// GeoParquet; the old file is gone.
    #[test]
    fn old_object_files_are_converted_on_open() {
        use std::io::Write as _;
        let folder = std::env::temp_dir().join(format!("lucem-objects-convert-{}", std::process::id()));
        std::fs::create_dir_all(objects_dir(&folder)).unwrap();
        let json = serde_json::to_vec(&serde_json::json!({"cells": [cell()], "tiles": []})).unwrap();
        let mut gz = flate2::write::GzEncoder::new(
            std::fs::File::create(old_objects_file(&folder, "img1")).unwrap(),
            flate2::Compression::fast(),
        );
        gz.write_all(&json).unwrap();
        gz.finish().unwrap();
        let (st, errors) = load_folder(&folder, &["img1".to_string()]);
        let (converted, old_left) =
            (objects_file(&folder, "img1").is_file(), old_objects_file(&folder, "img1").exists());
        std::fs::remove_dir_all(&folder).ok();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(st.cells.get("img1").map(|c| c.as_slice()), Some(&[cell()][..]));
        assert!(converted && !old_left, "written as GeoParquet, the old file removed");
    }
}

#[cfg(target_family = "wasm")]
pub fn base64_decode(s: &str) -> Option<Vec<u8>> {
    let mut out = Vec::with_capacity(s.len() * 3 / 4);
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in s.bytes() {
        let v = match b {
            b'A'..=b'Z' => (b - b'A') as u32,
            b'a'..=b'z' => (b - b'a' + 26) as u32,
            b'0'..=b'9' => (b - b'0' + 52) as u32,
            b'+' => 62,
            b'/' => 63,
            b'=' | b'\n' | b'\r' | b' ' => continue,
            _ => return None,
        };
        buf = (buf << 6) | v;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xff) as u8);
        }
    }
    Some(out)
}

/// Fetches a server-rasterized viewport PNG overlay of all detected cells/tiles intersecting `rect`
/// (QuPath / Cytomine server-tile architecture: zero client polygon work, instant even for 1M cells).
#[cfg(target_family = "wasm")]
pub async fn server_cells_raster(
    link: &crate::data::remote::PageLink,
    path: &str,
    rect: [f64; 4],
    ds: f64,
    alpha: f32,
    selected: Vec<String>,
) -> Option<Arc<RenderImage>> {
    let answer = link
        .plugin_call(
            SERVER_OBJECTS,
            "raster",
            &serde_json::json!({
                "path": path,
                "rect": rect,
                "ds": ds,
                "alpha": alpha,
                "selected": selected,
            }),
        )
        .await
        .ok()?;
    if answer["empty"].as_bool().unwrap_or(true) {
        return None;
    }
    let png_b64 = answer["png"].as_str()?;
    let png_bytes = base64_decode(png_b64)?;
    let img = image::load_from_memory_with_format(&png_bytes, image::ImageFormat::Png).ok()?.to_rgba8();
    let (w, h) = (img.width() as usize, img.height() as usize);
    let mut bgra = img.into_raw();
    for px in bgra.chunks_exact_mut(4) {
        px.swap(0, 2);
    }
    Some(crate::screens::explore::view::bgra_image(w, h, bgra))
}
