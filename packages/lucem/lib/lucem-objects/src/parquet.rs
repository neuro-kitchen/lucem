//! Objects as GeoParquet (1.1): one row per object, its outline in `geometry` and its nucleus in
//! `nucleus` (WKB polygons, level-0 pixel coordinates), then `id`, `layer` (`cells`, `tiles`),
//! `kind`, `class`, `intensity`, the centroid (`x`, `y`) and one nullable column per
//! measurement. GeoPandas, QGIS, DuckDB and Polars read it; [`read`] gives back what [`write`]
//! was given.

use std::collections::BTreeSet;
use std::path::Path;

use lucem_table::polars::prelude::*;

use crate::objects::{HistObject, IntensityClass, ObjectKind, Polygon};

/// The columns that are not measurements.
const FIXED: [&str; 9] = ["id", "layer", "kind", "class", "intensity", "x", "y", "geometry", "nucleus"];
/// A measurement named as a fixed column is stored under this prefix.
const CLASHING: &str = "measurement: ";

fn err(e: impl std::fmt::Display) -> String {
    e.to_string()
}

/// A closed polygon as WKB (little-endian Polygon of one ring).
pub fn wkb(p: &Polygon) -> Vec<u8> {
    let closed = p.len() > 1 && p.first() != p.last();
    let n = p.len() + usize::from(closed);
    let mut out = Vec::with_capacity(13 + n * 16);
    out.push(1u8);
    out.extend(3u32.to_le_bytes());
    out.extend(1u32.to_le_bytes());
    out.extend((n as u32).to_le_bytes());
    for [x, y] in p.iter().chain(closed.then(|| &p[0])) {
        out.extend(x.to_le_bytes());
        out.extend(y.to_le_bytes());
    }
    out
}

/// The outer ring of a WKB polygon, without its closing point.
pub fn from_wkb(b: &[u8]) -> Result<Polygon, String> {
    let le = match b.first() {
        Some(1) => true,
        Some(0) => false,
        _ => return Err("not WKB".into()),
    };
    let u32_at = |at: usize| -> Result<u32, String> {
        let w: [u8; 4] = b.get(at..at + 4).and_then(|s| s.try_into().ok()).ok_or("WKB cut short")?;
        Ok(if le { u32::from_le_bytes(w) } else { u32::from_be_bytes(w) })
    };
    let f64_at = |at: usize| -> Result<f64, String> {
        let w: [u8; 8] = b.get(at..at + 8).and_then(|s| s.try_into().ok()).ok_or("WKB cut short")?;
        Ok(if le { f64::from_le_bytes(w) } else { f64::from_be_bytes(w) })
    };
    if u32_at(1)? != 3 {
        return Err("WKB: not a polygon".into());
    }
    if u32_at(5)? == 0 {
        return Ok(Vec::new());
    }
    let n = u32_at(9)? as usize;
    let mut ring: Polygon = (0..n).map(|i| Ok([f64_at(13 + i * 16)?, f64_at(21 + i * 16)?])).collect::<Result<_, String>>()?;
    if ring.len() > 1 && ring.first() == ring.last() {
        ring.pop();
    }
    Ok(ring)
}

/// An enum's serde name (`Cell`, `TwoPlus`).
fn name_of<T: serde::Serialize>(v: &T) -> String {
    serde_json::to_value(v).ok().and_then(|v| v.as_str().map(str::to_string)).unwrap_or_default()
}

fn parse_name<T: serde::de::DeserializeOwned>(s: &str) -> Result<T, String> {
    serde_json::from_value(serde_json::Value::String(s.to_string())).map_err(|e| format!("{s:?}: {e}"))
}

/// Writes `layers` (each a name, `cells` or `tiles`, and its objects) to `path` as one
/// GeoParquet file (through a temporary file: a reader never sees half of it).
pub fn write(path: &Path, layers: &[(&str, &[HistObject])]) -> Result<(), String> {
    let all: Vec<(&str, &HistObject)> = layers.iter().flat_map(|(l, objects)| objects.iter().map(move |o| (*l, o))).collect();
    let n = all.len();
    let keys: Vec<String> = all.iter().flat_map(|(_, o)| o.measurements.keys().cloned()).collect::<BTreeSet<_>>().into_iter().collect();
    let mut cols = vec![
        Column::new("id".into(), all.iter().map(|(_, o)| o.id).collect::<Vec<u32>>()),
        Column::new("layer".into(), all.iter().map(|(l, _)| l.to_string()).collect::<Vec<String>>()),
        Column::new("kind".into(), all.iter().map(|(_, o)| name_of(&o.kind)).collect::<Vec<String>>()),
        Column::new("class".into(), all.iter().map(|(_, o)| o.class.clone()).collect::<Vec<Option<String>>>()),
        Column::new("intensity".into(), all.iter().map(|(_, o)| o.intensity.map(|i| name_of(&i))).collect::<Vec<Option<String>>>()),
        Column::new("x".into(), all.iter().map(|(_, o)| o.centroid[0]).collect::<Vec<f64>>()),
        Column::new("y".into(), all.iter().map(|(_, o)| o.centroid[1]).collect::<Vec<f64>>()),
        Column::new("geometry".into(), all.iter().map(|(_, o)| Some(wkb(&o.roi))).collect::<Vec<Option<Vec<u8>>>>()),
        Column::new("nucleus".into(), all.iter().map(|(_, o)| o.nucleus.as_ref().map(wkb)).collect::<Vec<Option<Vec<u8>>>>()),
    ];
    for k in &keys {
        let name = if FIXED.contains(&k.as_str()) || k.starts_with(CLASHING) { format!("{CLASHING}{k}") } else { k.clone() };
        cols.push(Column::new(name.into(), all.iter().map(|(_, o)| o.measurements.get(k).copied()).collect::<Vec<Option<f64>>>()));
    }
    let mut df = DataFrame::new(n, cols).map_err(err)?;
    let polygon = serde_json::json!({"encoding": "WKB", "geometry_types": ["Polygon"], "crs": null, "edges": "planar"});
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": "geometry",
        "columns": {"geometry": polygon, "nucleus": polygon},
    });
    let tmp = path.with_extension("parquet.tmp");
    let file = std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    ParquetWriter::new(file)
        .with_compression(ParquetCompression::Zstd(None))
        .with_key_value_metadata(Some(KeyValueMetadata::from_static(vec![("geo".into(), geo.to_string())])))
        .finish(&mut df)
        .map_err(err)?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The objects of a file [`write`] wrote, by layer (`cells`, `tiles`), in the order written.
pub fn read(path: &Path) -> Result<Vec<(String, Vec<HistObject>)>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let df = ParquetReader::new(file).finish().map_err(err)?;
    let col = |name: &str| df.column(name).map_err(err);
    let ids = col("id")?.u32().map_err(err)?.clone();
    let layer = col("layer")?.str().map_err(err)?.clone();
    let kind = col("kind")?.str().map_err(err)?.clone();
    let class = col("class")?.str().map_err(err)?.clone();
    let intensity = col("intensity")?.str().map_err(err)?.clone();
    let x = col("x")?.f64().map_err(err)?.clone();
    let y = col("y")?.f64().map_err(err)?.clone();
    let geometry = col("geometry")?.binary().map_err(err)?.clone();
    let nucleus = col("nucleus")?.binary().map_err(err)?.clone();
    let measures: Vec<(String, Float64Chunked)> = df
        .get_column_names()
        .into_iter()
        .filter(|c| !FIXED.contains(&c.as_str()))
        .map(|c| {
            let name = c.as_str().strip_prefix(CLASHING).unwrap_or(c.as_str()).to_string();
            df.column(c.as_str()).and_then(|v| v.f64().cloned()).map(|v| (name, v)).map_err(err)
        })
        .collect::<Result<_, _>>()?;
    let mut out: Vec<(String, Vec<HistObject>)> = Vec::new();
    for i in 0..df.height() {
        let roi = from_wkb(geometry.get(i).ok_or("an object without its outline")?)?;
        let mut o = HistObject::new(ids.get(i).unwrap_or(0), parse_name::<ObjectKind>(kind.get(i).unwrap_or("Detection"))?, roi);
        o.nucleus = nucleus.get(i).map(from_wkb).transpose()?;
        if let (Some(cx), Some(cy)) = (x.get(i), y.get(i)) {
            o.centroid = [cx, cy];
        }
        o.class = class.get(i).map(str::to_string);
        o.intensity = intensity.get(i).map(parse_name::<IntensityClass>).transpose()?;
        for (name, v) in &measures {
            if let Some(v) = v.get(i) {
                o.measurements.insert(name.clone(), v);
            }
        }
        let l = layer.get(i).unwrap_or("cells");
        match out.iter_mut().find(|(n, _)| n == l) {
            Some((_, list)) => list.push(o),
            None => out.push((l.to_string(), vec![o])),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells and tiles, with nuclei, classes, intensities and measurements (one named as a fixed
    /// column), come back as they were written.
    #[test]
    fn objects_round_trip() {
        let mut cell = HistObject::new(7, ObjectKind::Cell, vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]]);
        cell.nucleus = Some(vec![[1.0, 1.0], [2.0, 1.0], [2.0, 2.0]]);
        cell.class = Some("Tumor".into());
        cell.intensity = Some(IntensityClass::TwoPlus);
        cell.measurements.insert("Nucleus: Area µm^2".into(), 12.5);
        cell.measurements.insert("x".into(), 3.0);
        let mut other = HistObject::new(8, ObjectKind::Detection, vec![[5.0, 5.0], [6.0, 5.0], [6.0, 6.0]]);
        other.measurements.insert("Circularity".into(), 0.9);
        let tile = HistObject::new(1, ObjectKind::Tile, vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]]);
        let dir = std::env::temp_dir().join(format!("lucem-objects-parquet-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("img.objects.parquet");
        write(&path, &[("cells", &[cell.clone(), other.clone()]), ("tiles", &[tile.clone()])]).unwrap();
        let back = read(&path).unwrap();
        std::fs::remove_dir_all(&dir).ok();
        assert_eq!(back, vec![("cells".to_string(), vec![cell, other]), ("tiles".to_string(), vec![tile])]);
    }

    #[test]
    fn wkb_rings_are_closed_and_read_open() {
        let p = vec![[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]];
        let b = wkb(&p);
        assert_eq!(b.len(), 13 + 4 * 16, "closed: the first point again");
        assert_eq!(from_wkb(&b).unwrap(), p);
    }
}
