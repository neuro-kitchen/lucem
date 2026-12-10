//! How a slide's values travel to a script and back (kitchen-scripts' [`Exchange`]): rasters as
//! `.npy` (`float32` images, `uint32` masks and labels, `[height, width]`), tables as `.csv` (one
//! row per object). A script's raster comes back to the device; its table does not yet (lucem's
//! ops take tables only as the last step).

use std::path::Path;

use kitchen_engine::{EngineError, Exchange, ExchangeFile, PortType as Type};
use lucem_core::Shape;
use lucem_core::memory::DeviceArray;
use lucem_data::{ImageDomain as _, PortType, Value};

use crate::slide::Slide;

fn io(e: impl std::fmt::Display) -> EngineError {
    EngineError::Io(e.to_string())
}

/// `data` (`[h, w]`) as an `.npy` file's bytes, `descr` `<f4` or `<u4`.
fn npy(descr: &str, h: usize, w: usize, data: &[u8]) -> Vec<u8> {
    let mut header = format!("{{'descr': '{descr}', 'fortran_order': False, 'shape': ({h}, {w}), }}");
    // Magic (6) + version (2) + length (2) + header + newline: a multiple of 64
    let pad = (64 - (10 + header.len() + 1) % 64) % 64;
    header.push_str(&" ".repeat(pad));
    header.push('\n');
    let mut out = b"\x93NUMPY\x01\x00".to_vec();
    out.extend_from_slice(&(header.len() as u16).to_le_bytes());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(data);
    out
}

/// An `.npy` file: its `descr`, shape and data bytes (C order, little-endian).
pub fn read_npy(bytes: &[u8]) -> Result<(String, Vec<usize>, &[u8]), String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not an .npy file".into());
    }
    let (len, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10),
        _ => (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12),
    };
    let header =
        std::str::from_utf8(bytes.get(start..start + len).ok_or("a short .npy header")?).map_err(|e| e.to_string())?;
    let field = |key: &str| -> Option<&str> {
        let at = header.find(&format!("'{key}'"))? + key.len() + 2;
        Some(header[at..].trim_start_matches([':', ' ']))
    };
    let descr = field("descr")
        .and_then(|s| s.strip_prefix('\''))
        .and_then(|s| s.split('\'').next())
        .ok_or("no descr")?
        .to_string();
    if field("fortran_order").is_some_and(|s| s.starts_with("True")) {
        return Err("a Fortran-order array (give a C-order one: np.ascontiguousarray)".into());
    }
    let shape_text =
        field("shape").and_then(|s| s.strip_prefix('(')).and_then(|s| s.split(')').next()).ok_or("no shape")?;
    let shape: Vec<usize> = shape_text
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| s.parse().map_err(|_| format!("shape {shape_text}")))
        .collect::<Result<_, _>>()?;
    Ok((descr, shape, &bytes[start + len..]))
}

impl Exchange<Value> for Slide {
    fn put(&self, data: &Value, _ty: &Type, dir: &Path, name: &str) -> kitchen_engine::Result<ExchangeFile> {
        let client = self.client();
        let (file, bytes) = match data {
            Value::Channels(_) | Value::Volume(_) => {
                return Err(io(
                    "stacks (channels, volumes) are not written yet: add Z project, Slice or Split channel before the output",
                ));
            }
            Value::Image(a) => {
                let (h, w) = data.dims().ok_or_else(|| io("an image of more than two axes"))?;
                let host = a.to_host(client);
                (
                    format!("{name}.npy"),
                    npy("<f4", h, w, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
                )
            }
            Value::Mask(a) | Value::Labels(a) => {
                let (h, w) = data.dims().ok_or_else(|| io("a raster of more than two axes"))?;
                let host = a.to_host(client);
                (
                    format!("{name}.npy"),
                    npy("<u4", h, w, &host.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>()),
                )
            }
            Value::Table(rows) => {
                let mut text = String::from(
                    "label,area,centroid_y,centroid_x,eccentricity,perimeter,mean_intensity,min_intensity,max_intensity\n",
                );
                for r in rows {
                    let (cy, cx) = (
                        r.centroid.first().copied().unwrap_or(f64::NAN),
                        r.centroid.get(1).copied().unwrap_or(f64::NAN),
                    );
                    text.push_str(&format!(
                        "{},{},{cy},{cx},{},{},{},{},{}\n",
                        r.label,
                        r.area,
                        r.eccentricity,
                        r.perimeter,
                        r.mean_intensity,
                        r.min_intensity,
                        r.max_intensity
                    ));
                }
                (format!("{name}.csv"), text.into_bytes())
            }
        };
        std::fs::write(dir.join(&file), bytes).map_err(io)?;
        let format = if file.ends_with(".csv") { "csv" } else { "npy" };
        Ok(ExchangeFile { file, format: format.into() })
    }

    fn take(&self, file: &ExchangeFile, ty: &Type, dir: &Path, like: Option<&Value>) -> kitchen_engine::Result<Value> {
        let port = PortType::of_contract(ty)
            .ok_or_else(|| io(format!("lucem cannot take a {} from a script", ty.as_str())))?;
        if port == PortType::Table {
            return Err(io("a script's table is not read back yet: make the table the pipeline's output"));
        }
        let bytes = std::fs::read(dir.join(&file.file)).map_err(io)?;
        let (descr, shape, data) = read_npy(&bytes).map_err(io)?;
        let (h, w) = match shape.as_slice() {
            [h, w] => (*h, *w),
            _ => return Err(io(format!("{}: a [height, width] array, not {shape:?}", file.file))),
        };
        if let Some(dims) = like.and_then(Value::dims)
            && dims != (h, w)
        {
            return Err(io(format!("{}: {h} × {w}, the input was {} × {}", file.file, dims.0, dims.1)));
        }
        let n = h * w;
        // Every numeric type a script may hand back, as f32 or u32
        let floats: Vec<f32> = match descr.as_str() {
            "<f4" => data.as_chunks::<4>().0.iter().take(n).map(|b| f32::from_le_bytes(*b)).collect(),
            "<f8" => data.as_chunks::<8>().0.iter().take(n).map(|b| f64::from_le_bytes(*b) as f32).collect(),
            "<u4" => data.as_chunks::<4>().0.iter().take(n).map(|b| u32::from_le_bytes(*b) as f32).collect(),
            "<i4" => data.as_chunks::<4>().0.iter().take(n).map(|b| i32::from_le_bytes(*b) as f32).collect(),
            "<i8" => data.as_chunks::<8>().0.iter().take(n).map(|b| i64::from_le_bytes(*b) as f32).collect(),
            "|u1" | "|b1" => data.iter().take(n).map(|&b| b as f32).collect(),
            other => {
                return Err(io(format!("{}: arrays of {other} are not read (float32, uint32, int, bool)", file.file)));
            }
        };
        if floats.len() != n {
            return Err(io(format!("{}: {} values for {h} × {w}", file.file, floats.len())));
        }
        let client = self.client();
        Ok(match port {
            PortType::Image => Value::Image(DeviceArray::from_host(client, Shape::new([h, w]), floats).map_err(io)?),
            PortType::Mask => {
                let v: Vec<u32> = floats.into_iter().map(|x| u32::from(x > 0.0)).collect();
                Value::Mask(DeviceArray::from_host(client, Shape::new([h, w]), v).map_err(io)?)
            }
            _ => {
                let v: Vec<u32> = floats.into_iter().map(|x| x.max(0.0).round() as u32).collect();
                Value::Labels(DeviceArray::from_host(client, Shape::new([h, w]), v).map_err(io)?)
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_npy_written_reads_back() {
        let data: Vec<u8> = [1.5f32, -2.0, 3.25, 0.0, 7.0, 8.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        let bytes = npy("<f4", 2, 3, &data);
        assert_eq!((bytes.len() - data.len()) % 64, 0, "the header is padded to 64 bytes");
        let (descr, shape, back) = read_npy(&bytes).unwrap();
        assert_eq!(descr, "<f4");
        assert_eq!(shape, [2, 3]);
        assert_eq!(back, &data[..]);
        assert!(read_npy(b"not numpy").is_err());
    }
}
