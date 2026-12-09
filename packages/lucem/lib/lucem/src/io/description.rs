//! An image's description, as whoever has it (a server, a page's engine, a runtime's
//! `source.describe`) tells whoever draws it: its name, element type, channels and how they are
//! shown, pixel sizes, and each pyramid level's shape and tiles. [`pyramid_parts`] turns it back
//! into what [`crate::io::Pyramid::from_source`] needs, so a pyramid read over a link is opened like a
//! local one.

use serde::{Deserialize, Serialize};

/// One image's description.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ImageInfo {
    pub name: String,
    pub dtype: String,
    pub channels: Vec<String>,
    pub pixel_size_um: Option<f64>,
    pub z_spacing_um: Option<f64>,
    /// `[depth, height, width, tile_d, tile_h, tile_w]` of each level, finest first.
    pub levels: Vec<[usize; 6]>,
    /// How each channel is shown, as the file suggests (same order as `channels`; empty from an
    /// older server: defaults then).
    #[serde(default)]
    pub display: Vec<ChannelDisplay>,
}

/// One channel's suggested display: colour (RGB), window and range (raw values), shown at first.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ChannelDisplay {
    pub color: [u8; 3],
    pub window: (f32, f32),
    pub range: (f32, f32),
    pub active: bool,
    /// The range the ops scale it from ([`crate::io::Pyramid::ops_range`]), measured by whoever has
    /// the data: a page never reads a whole level to find it (its thread may not wait).
    #[serde(default)]
    pub ops_range: Option<(f32, f32)>,
}

/// The ops' ranges of `info`'s channels, when it gives them all.
pub fn ops_ranges(info: &ImageInfo) -> Option<Vec<(f32, f32)>> {
    if info.display.is_empty() {
        return None;
    }
    info.display.iter().map(|d| d.ops_range).collect()
}

/// The levels and channels of a pyramid described by `info` (whoever has the image: a server
/// over QUIC, or a page's server over WebTransport), to open it with
/// [`crate::io::Pyramid::from_source`].
pub fn pyramid_parts(info: &ImageInfo) -> (Vec<crate::io::LevelInfo>, Vec<crate::io::ChannelInfo>) {
    let first = info.levels.first().copied().unwrap_or([1, 1, 1, 1, 1, 1]);
    let (d0, w0) = (first[0].max(1) as f64, first[2].max(1) as f64);
    let levels = info
        .levels
        .iter()
        .enumerate()
        .map(|(i, &[depth, height, width, tile_d, tile_h, tile_w])| crate::io::LevelInfo {
            path: format!("{i}"),
            width,
            height,
            tile_w,
            tile_h,
            downsample: w0 / width.max(1) as f64,
            depth,
            tile_d: tile_d.max(1),
            z_downsample: d0 / depth.max(1) as f64,
        })
        .collect();
    let channels = info
        .channels
        .iter()
        .enumerate()
        .map(|(i, label)| match info.display.get(i) {
            Some(d) => crate::io::ChannelInfo {
                label: label.clone(),
                color: d.color,
                window: d.window,
                range: d.range,
                active: d.active,
            },
            None => crate::io::ChannelInfo {
                label: label.clone(),
                color: [255, 255, 255],
                window: (0.0, 65535.0),
                range: (0.0, 65535.0),
                active: true,
            },
        })
        .collect();
    (levels, channels)
}

/// What a server (or a page's engine worker) says about an image it has.
pub fn describe(p: &crate::io::Pyramid) -> ImageInfo {
    ImageInfo {
        name: p.name.clone(),
        dtype: p.dtype.clone(),
        channels: p.channels.iter().map(|c| c.label.clone()).collect(),
        pixel_size_um: p.pixel_size_um,
        z_spacing_um: p.z_spacing_um,
        levels: p.levels.iter().map(|l| [l.depth, l.height, l.width, l.tile_d, l.tile_h, l.tile_w]).collect(),
        display: p
            .channels
            .iter()
            .enumerate()
            .map(|(i, c)| ChannelDisplay {
                color: c.color,
                window: c.window,
                range: c.range,
                active: c.active,
                ops_range: Some(p.ops_range(i)),
            })
            .collect(),
    }
}
