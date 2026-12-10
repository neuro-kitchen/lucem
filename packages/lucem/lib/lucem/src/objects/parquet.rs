//! Objects as GeoParquet (1.1): one row per object, its outline in `geometry` and its nucleus in
//! `nucleus` (WKB polygons, level-0 pixel coordinates), then `id`, `layer` (`cells`, `tiles`),
//! `kind`, `class`, `intensity`, the centroid (`x`, `y`) and one nullable column per
//! measurement. GeoPandas, QGIS, DuckDB and Polars read it; [`read`] gives back what [`write`]
//! was given. Written with Arrow and the `parquet` crate (the versions kitchen-table builds):
//! GeoParquet needs binary geometry columns and the `geo` key in the file's metadata.

use std::collections::BTreeSet;
use std::path::Path;
use std::sync::Arc;

use arrow::array::{Array, ArrayRef, BinaryArray, Float64Array, RecordBatch, StringArray, UInt32Array};
use arrow::compute::concat_batches;
use parquet::arrow::ArrowWriter;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::basic::{Compression, ZstdLevel};
use parquet::file::metadata::KeyValue;
use parquet::file::properties::WriterProperties;

use super::object::{HistObject, IntensityClass, ObjectKind, Polygon};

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
    let mut ring: Polygon =
        (0..n).map(|i| Ok([f64_at(13 + i * 16)?, f64_at(21 + i * 16)?])).collect::<Result<_, String>>()?;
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
    let all: Vec<(&str, &HistObject)> =
        layers.iter().flat_map(|(l, objects)| objects.iter().map(move |o| (*l, o))).collect();
    let keys: Vec<String> =
        all.iter().flat_map(|(_, o)| o.measurements.keys().cloned()).collect::<BTreeSet<_>>().into_iter().collect();
    let text = |f: &dyn Fn(&HistObject, &str) -> Option<String>| -> ArrayRef {
        Arc::new(all.iter().map(|(l, o)| f(o, l)).collect::<StringArray>())
    };
    let mut cols: Vec<(String, ArrayRef)> = vec![
        ("id".into(), Arc::new(all.iter().map(|(_, o)| o.id).collect::<UInt32Array>())),
        ("layer".into(), text(&|_, l| Some(l.to_string()))),
        ("kind".into(), text(&|o, _| Some(name_of(&o.kind)))),
        ("class".into(), text(&|o, _| o.class.clone())),
        ("intensity".into(), text(&|o, _| o.intensity.map(|i| name_of(&i)))),
        ("x".into(), Arc::new(all.iter().map(|(_, o)| Some(o.centroid[0])).collect::<Float64Array>())),
        ("y".into(), Arc::new(all.iter().map(|(_, o)| Some(o.centroid[1])).collect::<Float64Array>())),
        ("geometry".into(), Arc::new(all.iter().map(|(_, o)| Some(wkb(&o.roi))).collect::<BinaryArray>())),
        ("nucleus".into(), Arc::new(all.iter().map(|(_, o)| o.nucleus.as_ref().map(wkb)).collect::<BinaryArray>())),
    ];
    for k in &keys {
        let name =
            if FIXED.contains(&k.as_str()) || k.starts_with(CLASHING) { format!("{CLASHING}{k}") } else { k.clone() };
        cols.push((name, Arc::new(all.iter().map(|(_, o)| o.measurements.get(k).copied()).collect::<Float64Array>())));
    }
    write_geo(path, cols, &["geometry", "nucleus"])
}

/// Writes `columns` to `path` as GeoParquet 1.1: `geometry` names the WKB polygon columns (the
/// first is the primary one), described in the file's `geo` metadata; Zstd; through a temporary
/// file, so a reader never sees half of it.
pub fn write_geo(path: &Path, columns: Vec<(String, ArrayRef)>, geometry: &[&str]) -> Result<(), String> {
    let batch = RecordBatch::try_from_iter(columns).map_err(err)?;
    let polygon = serde_json::json!({"encoding": "WKB", "geometry_types": ["Polygon"], "crs": null, "edges": "planar"});
    let geo = serde_json::json!({
        "version": "1.1.0",
        "primary_column": geometry.first().copied().unwrap_or("geometry"),
        "columns": geometry.iter().map(|g| (g.to_string(), polygon.clone())).collect::<serde_json::Map<_, _>>(),
    });
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::default()))
        .set_key_value_metadata(Some(vec![KeyValue::new("geo".into(), geo.to_string())]))
        .build();
    let tmp = path.with_extension("parquet.tmp");
    let file = std::fs::File::create(&tmp).map_err(|e| format!("{}: {e}", tmp.display()))?;
    let mut writer = ArrowWriter::try_new(file, batch.schema(), Some(props)).map_err(err)?;
    writer.write(&batch).map_err(err)?;
    writer.close().map_err(err)?;
    std::fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
}

/// The objects of a file [`write`] wrote, by layer (`cells`, `tiles`), in the order written.
pub fn read(path: &Path) -> Result<Vec<(String, Vec<HistObject>)>, String> {
    let file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).map_err(err)?;
    let schema = builder.schema().clone();
    let reader = builder.build().map_err(err)?;
    let batches = reader.collect::<Result<Vec<_>, _>>().map_err(err)?;
    let df = concat_batches(&schema, &batches).map_err(err)?;
    fn typed<'a, T: 'static>(df: &'a RecordBatch, name: &str) -> Result<&'a T, String> {
        df.column_by_name(name)
            .ok_or_else(|| format!("no column {name:?}"))?
            .as_any()
            .downcast_ref::<T>()
            .ok_or_else(|| format!("column {name:?}: another type"))
    }
    let opt = |a: &dyn Array, i: usize| !a.is_null(i);
    let ids = typed::<UInt32Array>(&df, "id")?;
    let layer = typed::<StringArray>(&df, "layer")?;
    let kind = typed::<StringArray>(&df, "kind")?;
    let class = typed::<StringArray>(&df, "class")?;
    let intensity = typed::<StringArray>(&df, "intensity")?;
    let x = typed::<Float64Array>(&df, "x")?;
    let y = typed::<Float64Array>(&df, "y")?;
    let geometry = typed::<BinaryArray>(&df, "geometry")?;
    let nucleus = typed::<BinaryArray>(&df, "nucleus")?;
    let measures: Vec<(String, &Float64Array)> = df
        .schema()
        .fields()
        .iter()
        .map(|f| f.name().clone())
        .filter(|c| !FIXED.contains(&c.as_str()))
        .map(|c| {
            let name = c.strip_prefix(CLASHING).unwrap_or(&c).to_string();
            typed::<Float64Array>(&df, &c).map(|v| (name, v))
        })
        .collect::<Result<_, _>>()?;
    fn str_at(a: &StringArray, i: usize) -> Option<&str> {
        (!a.is_null(i)).then(|| a.value(i))
    }
    let mut out: Vec<(String, Vec<HistObject>)> = Vec::new();
    for i in 0..df.num_rows() {
        if !opt(geometry, i) {
            return Err("an object without its outline".into());
        }
        let roi = from_wkb(geometry.value(i))?;
        let id = if opt(ids, i) { ids.value(i) } else { 0 };
        let mut o = HistObject::new(id, parse_name::<ObjectKind>(str_at(kind, i).unwrap_or("Detection"))?, roi);
        o.nucleus = opt(nucleus, i).then(|| from_wkb(nucleus.value(i))).transpose()?;
        if opt(x, i) && opt(y, i) {
            o.centroid = [x.value(i), y.value(i)];
        }
        o.class = str_at(class, i).map(str::to_string);
        o.intensity = str_at(intensity, i).map(parse_name::<IntensityClass>).transpose()?;
        for (name, v) in &measures {
            if opt(*v, i) {
                o.measurements.insert(name.clone(), v.value(i));
            }
        }
        let l = str_at(layer, i).unwrap_or("cells");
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
        write(&path, &[("cells", &[cell.clone(), other.clone()]), ("tiles", std::slice::from_ref(&tile))]).unwrap();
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
