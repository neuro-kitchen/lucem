//! TIFF stacks, downsampling and the sample volume.

#[allow(unused_imports)]
use super::*;

/// Elements of a read, refused when it would be unreasonably large.
pub(super) fn checked_read_len(d: usize, h: usize, w: usize) -> IoResult<usize> {
    d.checked_mul(h)
        .and_then(|v| v.checked_mul(w))
        .filter(|n| *n <= MAX_READ_ELEMENTS)
        .ok_or_else(|| IoError::OmeZarr(format!("a read of {d} × {h} × {w} is too large")))
}

/// A TIFF file with several same-sized grey pages, as one volume; `None` for anything else (the
/// usual image reader takes those).
pub(super) fn read_tiff_stack(path: &Path) -> IoResult<Option<Pyramid>> {
    use tiff::ColorType;
    use tiff::decoder::{Decoder, DecodingResult};
    let is_tiff = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("tif") || e.eq_ignore_ascii_case("tiff"));
    if !is_tiff || !path.is_file() {
        return Ok(None);
    }
    let Ok(mut decoder) = Decoder::new(std::io::BufReader::new(fs::File::open(path)?)) else { return Ok(None) };
    let Ok((w, h)) = decoder.dimensions() else { return Ok(None) };
    let (w, h) = (w as usize, h as usize);
    if !decoder.more_images() {
        return Ok(None);
    }
    let mut values = Vec::new();
    let mut depth = 0usize;
    let mut range = (0.0f32, 1.0f32);
    let mut dtype = "float32";
    loop {
        if !matches!(decoder.colortype(), Ok(ColorType::Gray(_)))
            || decoder.dimensions().ok() != Some((w as u32, h as u32))
        {
            return Ok(None);
        }
        let page = match decoder.read_image() {
            Ok(p) => p,
            Err(_) => return Ok(None),
        };
        let before = values.len();
        match page {
            DecodingResult::U8(v) => {
                range = (0.0, 255.0);
                dtype = "uint8";
                values.extend(v.into_iter().map(|x| x as f32));
            }
            DecodingResult::U16(v) => {
                range = (0.0, 65535.0);
                dtype = "uint16";
                values.extend(v.into_iter().map(|x| x as f32));
            }
            DecodingResult::F32(v) => values.extend(v),
            _ => return Ok(None),
        }
        if values.len() - before != w * h {
            return Ok(None);
        }
        depth += 1;
        checked_read_len(depth, h, w)?;
        if !decoder.more_images() {
            break;
        }
        if decoder.next_image().is_err() {
            return Ok(None);
        }
    }
    if depth < 2 {
        return Ok(None);
    }
    let name = path.file_name().map_or_else(|| "stack".to_string(), |n| n.to_string_lossy().into_owned());
    let info =
        vec![ChannelInfo { label: "Intensity".into(), color: [255, 255, 255], window: range, range, active: true }];
    let mut py = Pyramid::from_volume(name, info, vec![values], [depth, h, w], None, None, dtype)?;
    py.path = Some(path.to_path_buf());
    Ok(Some(py))
}

/// 2 × 2 box average.
pub(super) fn downsample2(p: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0.0f32; nw * nh];
    for y in 0..nh {
        for x in 0..nw {
            let (mut s, mut n) = (0.0f32, 0.0f32);
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (yy, xx) = (2 * y + dy, 2 * x + dx);
                if yy < h && xx < w {
                    s += p[yy * w + xx];
                    n += 1.0;
                }
            }
            out[y * nw + x] = s / n.max(1.0);
        }
    }
    out
}

/// Halves x and y (and z when `halve_z`) with a box average.
pub(super) fn downsample_volume(p: &[f32], [d, h, w]: Zyx, halve_z: bool) -> Vec<f32> {
    let nd = if halve_z { d.div_ceil(2) } else { d };
    let (nh, nw) = (h.div_ceil(2), w.div_ceil(2));
    let mut out = Vec::with_capacity(nd * nh * nw);
    let zs: &[usize] = if halve_z { &[0, 1] } else { &[0] };
    let zstep = if halve_z { 2 } else { 1 };
    for z in 0..nd {
        for y in 0..nh {
            for x in 0..nw {
                let (mut s, mut n) = (0.0f32, 0.0f32);
                for &dz in zs {
                    for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                        let (zz, yy, xx) = (zstep * z + dz, 2 * y + dy, 2 * x + dx);
                        if zz < d && yy < h && xx < w {
                            s += p[(zz * h + yy) * w + xx];
                            n += 1.0;
                        }
                    }
                }
                out.push(s / n.max(1.0));
            }
        }
    }
    out
}

/// A synthetic volume for trying the 3D paths: bright spheres in one channel and a helical tube
/// in another, `depth` planes of `size × size` with voxels twice as deep as they are wide.
pub fn sample_volume(size: usize, depth: usize) -> IoResult<Pyramid> {
    let (w, h, d) = (size.max(8), size.max(8), depth.max(8));
    let n = checked_read_len(d, h, w)?;
    let mut blobs = vec![0.0f32; n];
    let mut tube = vec![0.0f32; n];
    let mut seed = 0x2545_F491u64;
    let mut rnd = move || {
        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (seed >> 33) as f32 / (1u64 << 31) as f32
    };
    let centres: Vec<[f32; 4]> = (0..48)
        .map(|_| [rnd() * d as f32, rnd() * h as f32, rnd() * w as f32, 3.0 + rnd() * size as f32 / 16.0])
        .collect();
    for z in 0..d {
        // Scaled so the spheres are round in micrometres (voxels are twice as deep as wide)
        let (zf, turn) = (z as f32, z as f32 / d as f32 * std::f32::consts::TAU * 2.0);
        let (ty, tx) = (h as f32 * (0.5 + 0.3 * turn.sin()), w as f32 * (0.5 + 0.3 * turn.cos()));
        for y in 0..h {
            for x in 0..w {
                let i = (z * h + y) * w + x;
                let (yf, xf) = (y as f32, x as f32);
                let dt = (yf - ty).powi(2) + (xf - tx).powi(2);
                tube[i] = (-dt / (2.0 * (size as f32 / 40.0).powi(2))).exp();
                let mut v = 0.0f32;
                for c in &centres {
                    let r2 = (2.0 * (zf - c[0])).powi(2) + (yf - c[1]).powi(2) + (xf - c[2]).powi(2);
                    v = v.max((-r2 / (2.0 * c[3] * c[3])).exp());
                }
                blobs[i] = v;
            }
        }
    }
    let info = vec![
        ChannelInfo {
            label: "Nuclei".into(),
            color: [64, 128, 255],
            window: (0.0, 1.0),
            range: (0.0, 1.0),
            active: true,
        },
        ChannelInfo {
            label: "Filament".into(),
            color: [64, 255, 96],
            window: (0.0, 1.0),
            range: (0.0, 1.0),
            active: true,
        },
    ];
    Pyramid::from_volume("Sample volume", info, vec![blobs, tube], [d, h, w], Some(1.0), Some(2.0), "float32")
}
