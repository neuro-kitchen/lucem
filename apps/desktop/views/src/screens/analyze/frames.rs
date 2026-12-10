//! The tables Analyze shows, made from the project: regions and shapes, cells and tiles, a Measure
//! result; and a row's preview (the image around a shape, its outline drawn).

#[allow(unused_imports)]
use super::*;

/// A Measure result's objects on the whole image, positions in level-0 units (µm when known).
/// A table from named columns (names owned, as a screen builds them).
pub(super) fn frame(cols: Vec<(String, ColumnData)>) -> Option<DataFrame> {
    let (names, data): (Vec<String>, Vec<ColumnData>) = cols.into_iter().unzip();
    DataFrame::from_columns(names.iter().map(String::as_str).zip(data).collect()).ok()
}

pub(super) fn measure_frame(t: &crate::data::results::TableResult, um: Option<f64>) -> Option<DataFrame> {
    let u1 = um.unwrap_or(1.0);
    let k = u1 * t.downsample;
    let (mut label, mut area, mut x, mut y, mut diam, mut ecc, mut mean, mut max) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for f in t.rows.iter() {
        label.push(f.label);
        area.push(f.area as f64 * k * k);
        let (px_, py_) = centroid_l0(f, t.downsample).unwrap_or((0.0, 0.0));
        x.push(px_ * u1);
        y.push(py_ * u1);
        diam.push(f.equivalent_diameter * k);
        ecc.push(f.eccentricity);
        mean.push(f.mean_intensity);
        max.push(f.max_intensity);
    }
    let u = if um.is_some() { "um" } else { "px" };
    frame(vec![
        ("label".into(), ColumnData::U32(label)),
        (format!("area_{u}2"), ColumnData::F64(area)),
        (format!("x_{u}"), ColumnData::F64(x)),
        (format!("y_{u}"), ColumnData::F64(y)),
        (format!("diameter_{u}"), ColumnData::F64(diam)),
        ("eccentricity".into(), ColumnData::F64(ecc)),
        ("mean_intensity".into(), ColumnData::F64(mean)),
        ("max_intensity".into(), ColumnData::F64(max)),
    ])
}

/// The image around an annotation, its outline drawn in its class colour (≈ 64 px a side).
pub(super) fn preview(
    py: &Pyramid,
    displays: &[ChannelDisplay],
    a: &Annotation,
    outline: [u8; 3],
    cursor_z: usize,
) -> Option<Arc<RenderImage>> {
    let (x0, y0, x1, y1) = a.shape.bounds();
    let pad = (x1 - x0).max(y1 - y0) * 0.15 + 4.0;
    let (rx0, ry0) = ((x0 - pad).max(0.0), (y0 - pad).max(0.0));
    let (rx1, ry1) = ((x1 + pad).min(py.width() as f64), (y1 + pad).min(py.height() as f64));
    if rx1 <= rx0 || ry1 <= ry0 {
        return None;
    }
    let side = (rx1 - rx0).max(ry1 - ry0);
    let level = (0..py.levels.len()).find(|&l| side / py.levels[l].downsample <= 64.0).unwrap_or(py.coarsest());
    let l = &py.levels[level];
    let ds = l.downsample;
    let (lx0, ly0) = ((rx0 / ds) as usize, (ry0 / ds) as usize);
    let lw = (((rx1 - rx0) / ds).ceil() as usize).max(1).min(l.width.saturating_sub(lx0)).max(1);
    let lh = (((ry1 - ry0) / ds).ceil() as usize).max(1).min(l.height.saturating_sub(ly0)).max(1);
    let plane = ((a.z.unwrap_or(cursor_z) as f64 / l.z_downsample) as usize).min(l.depth - 1);
    let mut planes = Vec::new();
    for (c, d) in displays.iter().enumerate().filter(|(_, d)| d.visible) {
        planes.push((py.read_region_at(level, c, plane, lx0, ly0, lw, lh).ok()?, *d));
    }
    let refs: Vec<(&[f32], ChannelDisplay)> = planes.iter().map(|(v, d)| (v.as_slice(), *d)).collect();
    let mut bgra = if refs.is_empty() { vec![0u8; lw * lh * 4] } else { composite_bgra(&refs, lw * lh) };
    // The outline: pixels of the shape next to one outside it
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
                bgra[i * 4..i * 4 + 4].copy_from_slice(&[outline[2], outline[1], outline[0], 255]);
            }
        }
    }
    Some(bgra_image(lw, lh, bgra))
}

/// What Analyze's region and cell tables are made from, taken on the UI thread at no cost (the
/// object lists are shared) and turned into a table off it.
pub(super) struct Snapshot {
    pub(super) image: String,
    pub(super) annotations: Vec<Annotation>,
    pub(super) cells: Arc<Vec<lucem::objects::HistObject>>,
    pub(super) tiles: Arc<Vec<lucem::objects::HistObject>>,
    pub(super) um: Option<f64>,
    /// The cached hierarchy, when current; built off the UI thread otherwise.
    pub(super) hierarchy: Option<Arc<crate::domain::hierarchy::Hierarchy>>,
    /// The revisions it was taken at (annotations, objects): a hierarchy built from it is kept
    /// only while they are current.
    pub(super) revisions: (u64, u64),
}

impl Snapshot {
    /// The hierarchy of the cells, cached or built now (off the UI thread).
    pub(super) fn hierarchy(&self) -> Arc<crate::domain::hierarchy::Hierarchy> {
        self.hierarchy.clone().unwrap_or_else(|| {
            Arc::new(crate::domain::hierarchy::Hierarchy::build(self.annotations.iter(), &self.cells))
        })
    }
}

/// The shown image's shapes: each with its class, geometry, parent region, and the cells it
/// holds (with those of the regions inside it).
pub(super) fn annotations_frame(snap: &Snapshot, h: &crate::domain::hierarchy::Hierarchy) -> Option<DataFrame> {
    let um = snap.um;
    let (k, k2) = (um.unwrap_or(1.0), um.unwrap_or(1.0).powi(2));
    let rows: Vec<&Annotation> = snap.annotations.iter().collect();
    let cells = &snap.cells;
    let (mut parent, mut n_cells, mut positive) = (vec![], vec![], vec![]);
    let (mut id, mut class, mut kind, mut area, mut length, mut cx_, mut cy_, mut z) =
        (vec![], vec![], vec![], vec![], vec![], vec![], vec![], vec![]);
    for a in &rows {
        if a.shape.is_region() {
            let sub = h.subtree(&a.id);
            let inside: Vec<usize> = h
                .object_parent
                .iter()
                .enumerate()
                .filter(|(_, p)| p.as_ref().is_some_and(|p| sub.contains(p)))
                .map(|(i, _)| i)
                .collect();
            parent.push(h.region_parent.get(&a.id).cloned().flatten().unwrap_or_default());
            n_cells.push(Some(inside.len() as f64));
            let scored: Vec<&lucem::objects::HistObject> =
                inside.iter().map(|&i| &cells[i]).filter(|c| c.intensity.is_some()).collect();
            positive.push((!scored.is_empty()).then(|| {
                100.0 * scored.iter().filter(|c| c.intensity.is_some_and(|k| k.is_positive())).count() as f64
                    / scored.len() as f64
            }));
        } else {
            parent.push(String::new());
            n_cells.push(None);
            positive.push(None);
        }
        id.push(a.id.clone());
        class.push(a.class.clone());
        kind.push(a.shape.kind().to_string());
        area.push(a.shape.area().map(|v| v * k2));
        length.push(a.shape.length().map(|v| v * k));
        let (x0, y0, x1, y1) = a.shape.bounds();
        cx_.push((x0 + x1) / 2.0 * k);
        cy_.push((y0 + y1) / 2.0 * k);
        z.push(a.z.map(|v| v as f64));
    }
    let u = if um.is_some() { "um" } else { "px" };
    let mut cols: Vec<(String, ColumnData)> = vec![
        ("id".into(), ColumnData::Text(id)),
        ("class".into(), ColumnData::Text(class)),
        ("shape".into(), ColumnData::Text(kind)),
        (format!("area_{u}2"), ColumnData::OptF64(area)),
        (format!("length_{u}"), ColumnData::OptF64(length)),
        (format!("x_{u}"), ColumnData::F64(cx_)),
        (format!("y_{u}"), ColumnData::F64(cy_)),
    ];
    if z.iter().any(Option::is_some) {
        cols.push(("z".into(), ColumnData::OptF64(z)));
    }
    cols.push(("parent".into(), ColumnData::Text(parent)));
    if !cells.is_empty() {
        cols.push(("cells".into(), ColumnData::OptF64(n_cells)));
        if positive.iter().any(Option::is_some) {
            cols.push(("positive_pct".into(), ColumnData::OptF64(positive)));
        }
    }
    frame(cols)
}

pub(super) fn detections_frame(
    snap: &Snapshot,
    cells_hierarchy: &Arc<crate::domain::hierarchy::Hierarchy>,
    tiles: bool,
    scope: Option<&String>,
) -> Option<DataFrame> {
    let um = snap.um;
    let k = um.unwrap_or(1.0);
    let objects = if tiles { &snap.tiles } else { &snap.cells };
    // Cells: the cells' hierarchy; tiles: their own (fewer, built with the table)
    let h = if tiles {
        Arc::new(crate::domain::hierarchy::Hierarchy::build(snap.annotations.iter(), objects))
    } else {
        cells_hierarchy.clone()
    };
    let scope = scope.map(|r| h.subtree(r));
    let class_of: HashMap<String, String> = h.regions.iter().map(|r| (r.id.clone(), r.class.clone())).collect();
    let keep: Vec<usize> = (0..objects.len())
        .filter(|&i| scope.as_ref().is_none_or(|sub| h.object_parent[i].as_ref().is_some_and(|p| sub.contains(p))))
        .collect();
    let names: Vec<String> = keep
        .iter()
        .flat_map(|&i| objects[i].measurements.keys().cloned())
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let u = if um.is_some() { "um" } else { "px" };
    let text = |f: &dyn Fn(usize) -> String| ColumnData::Text(keep.iter().map(|&i| f(i)).collect());
    let mut cols: Vec<(String, ColumnData)> = vec![
        ("object".into(), text(&|i| format!("{}{}", if tiles { "t" } else { "c" }, objects[i].id))),
        ("class".into(), text(&|i| objects[i].class.clone().unwrap_or_default())),
        ("intensity".into(), text(&|i| objects[i].intensity.map_or(String::new(), |c| c.name().to_string()))),
        ("region".into(), text(&|i| h.object_parent[i].clone().unwrap_or_default())),
        (
            "region_class".into(),
            text(&|i| h.object_parent[i].as_ref().and_then(|p| class_of.get(p).cloned()).unwrap_or_default()),
        ),
        (format!("x_{u}"), ColumnData::F64(keep.iter().map(|&i| objects[i].centroid[0] * k).collect())),
        (format!("y_{u}"), ColumnData::F64(keep.iter().map(|&i| objects[i].centroid[1] * k).collect())),
    ];
    for n in &names {
        cols.push((
            n.clone(),
            ColumnData::OptF64(keep.iter().map(|&i| objects[i].measurements.get(n).copied()).collect()),
        ));
    }
    frame(cols)
}
