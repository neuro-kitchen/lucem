//! Multiscale images, 2D or 3D, read piece by piece: an OME-Zarr container (v0.4, Zarr v2), a
//! TIFF z-stack, or a plain image file (PNG, TIFF, JPEG, …) turned into an in-memory pyramid.
//!
//! Nothing is decoded until a piece is asked for: [`Pyramid::read_tile_at`] reads one tile of one
//! plane, [`Pyramid::read_block`] any box and [`Pyramid::read_plane`] a plane along any axis. Values
//! are raw `f32` (not normalized; the display decides the window). Axes, levels, channel names,
//! colours and display windows, and the voxel size come from the metadata (`axes`, `multiscales`,
//! `omero`), whatever the levels are called. A 3D image is never guessed from its array's shape.
//!
//! Everything in a file's metadata is untrusted: paths must stay inside the container and sizes
//! are checked before anything is allocated.
//!
//! The reader is `Sync`: a pool of threads reads tiles of one pyramid at once.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use lucem_core::Zyx;

use serde::Deserialize;

use crate::io::error::{IoError, IoResult};
use crate::io::image_io::{LoadedImage, load_image_file};
use crate::io::ome_zarr::{blosc_decompress, find_ome_zarr_root, is_safe_relative_path, zstd_decompress};

/// A cached chunk and when it was last used.
type CachedChunk = (Arc<Vec<f32>>, u64);

/// Edge of the tiles of an in-memory pyramid (logical tile; Zarr levels use their chunk size).
pub const MEMORY_TILE: usize = 512;
/// An in-memory volume's levels halve until they fit this many voxels a side.
pub const VOLUME_COARSEST: usize = 64;
/// Most elements of an array a file may declare.
pub const MAX_ARRAY_ELEMENTS: u128 = 1 << 48;
/// Most bytes one decoded chunk may hold.
pub const MAX_CHUNK_BYTES: u128 = 1 << 31;
/// Most elements of one read.
/// (A 32-bit build, a browser page, has 4 GiB in all: 2^28 elements there.)
pub const MAX_READ_ELEMENTS: usize = if usize::BITS >= 64 { (1u64 << 34) as usize } else { 1 << 28 };
/// Most resolution levels a file may declare.
pub const MAX_LEVELS: usize = 32;
/// Decoded multi-plane chunks kept for repeated plane reads (bytes).
pub const CHUNK_CACHE_BYTES: usize = 1 << 30;

/// One resolution level.
#[derive(Debug, Clone, PartialEq)]
pub struct LevelInfo {
    /// The array's path in the container (`s0`, `0`, …), or `memory/<n>`.
    pub path: String,
    pub width: usize,
    pub height: usize,
    /// Tile size (the chunk size along y and x).
    pub tile_w: usize,
    pub tile_h: usize,
    /// Level-0 pixels per pixel of this level (1 for level 0, about 2 for the next, …).
    pub downsample: f64,
    /// Planes along z (1 for a 2D image).
    pub depth: usize,
    /// Chunk size along z.
    pub tile_d: usize,
    /// Level-0 planes per plane of this level.
    pub z_downsample: f64,
}

impl LevelInfo {
    pub fn tiles_x(&self) -> usize {
        self.width.div_ceil(self.tile_w.max(1))
    }

    pub fn tiles_y(&self) -> usize {
        self.height.div_ceil(self.tile_h.max(1))
    }
}

/// One channel and how the file suggests to show it.
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelInfo {
    pub label: String,
    /// Display colour (RGB, 0–255).
    pub color: [u8; 3],
    /// Suggested display window (raw values).
    pub window: (f32, f32),
    /// The range the values can take (raw values).
    pub range: (f32, f32),
    /// Shown when the image opens (OME-Zarr `omero` `active`; on when the file does not say): a
    /// highly multiplexed image opens with a few markers, not all of them added together.
    pub active: bool,
}

/// An axis a plane is cut across.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PlaneAxis {
    /// An XY plane, at a position along z.
    Z,
    /// An XZ plane, at a position along y.
    Y,
    /// A YZ plane, at a position along x.
    X,
}

/// A plane of one channel: `width × height` raw values, row-major.
#[derive(Debug, Clone)]
pub struct Plane {
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// One decoded tile of one channel: `width × height` raw values, row-major.
#[derive(Debug, Clone)]
pub struct Tile {
    pub level: usize,
    pub channel: usize,
    pub tx: usize,
    pub ty: usize,
    pub width: usize,
    pub height: usize,
    pub data: Vec<f32>,
}

/// A multiscale image opened for tile reads.
#[derive(Debug)]
pub struct Pyramid {
    pub name: String,
    /// The file or container on disk (`None` for generated images).
    pub path: Option<PathBuf>,
    /// Finest first.
    pub levels: Vec<LevelInfo>,
    pub channels: Vec<ChannelInfo>,
    /// Size of a level-0 pixel, if the metadata says (µm).
    pub pixel_size_um: Option<f64>,
    /// Distance between level-0 planes, if the metadata says (µm).
    pub z_spacing_um: Option<f64>,
    /// Stored element type (`uint16`, `float32`, …).
    pub dtype: String,
    /// Label images in the container (`labels/<name>`).
    pub label_groups: Vec<String>,
    backend: Backend,
    chunks: ChunkCache,
    /// Each channel's [`Pyramid::ops_range`], measured once.
    ops_ranges: std::sync::OnceLock<Vec<(f32, f32)>>,
}

#[derive(Debug)]
enum Backend {
    Zarr(Vec<ZarrArray>),
    /// `planes[level][channel]`: `depth × height × width` values.
    Memory(Vec<Vec<Vec<f32>>>),
    /// Tiles from somewhere else (a server): [`Pyramid::from_source`].
    Source(SourceBox),
}

/// Where a pyramid's tiles come from when they are not in a file here: a server (`lucem-stream`
/// opens a served image this way), a cache, a test. One tile of one channel of plane `z`, as
/// `(width, height, values)`, row-major; edge tiles cut to the image. Called from many threads.
pub trait TileSource: Send + Sync {
    fn tile(
        &self,
        level: usize,
        channel: usize,
        z: usize,
        tx: usize,
        ty: usize,
    ) -> Result<(usize, usize, Vec<f32>), String>;

    /// A whole plane in one piece, when the source can give one (a server cuts it from its
    /// files): an XZ or YZ plane read through tiles would take a tile per z-plane and tile row.
    /// `None`: read it through tiles.
    #[allow(clippy::type_complexity)]
    fn plane(
        &self,
        _level: usize,
        _channel: usize,
        _axis: PlaneAxis,
        _index: usize,
    ) -> Option<Result<(usize, usize, Vec<f32>), String>> {
        None
    }
}

struct SourceBox(Arc<dyn TileSource>);

impl Pyramid {
    /// A plain image (PNG, TIFF, JPEG) from its bytes, as an in-memory pyramid: a file a browser
    /// page was given.
    pub fn from_image_bytes(name: &str, bytes: &[u8]) -> IoResult<Self> {
        Ok(Self::from_loaded(crate::io::image_io::load_image_bytes(name, bytes)?))
    }

    /// Whether the tiles come from a [`TileSource`] (a server), not a file here.
    pub fn is_remote(&self) -> bool {
        matches!(self.backend, Backend::Source(_))
    }

    /// Planes along z at level 0 (1 for a 2D image).
    pub fn depth(&self) -> usize {
        self.levels[0].depth
    }

    /// Whether the image has more than one plane along z.
    pub fn is_volume(&self) -> bool {
        self.depth() > 1
    }

    pub fn width(&self) -> usize {
        self.levels[0].width
    }

    pub fn height(&self) -> usize {
        self.levels[0].height
    }

    /// The coarsest level.
    pub fn coarsest(&self) -> usize {
        self.levels.len() - 1
    }

    /// The level to draw at `zoom` screen px per level-0 px: the coarsest whose pixels are not
    /// larger than a screen pixel (sharp), never coarser than the last level.
    pub fn level_for_zoom(&self, zoom: f64) -> usize {
        let want = 1.0 / zoom.max(1e-9);
        let mut best = 0;
        for (i, l) in self.levels.iter().enumerate() {
            if l.downsample <= want * 1.001 {
                best = i;
            }
        }
        best
    }

    /// One tile of the first plane of one channel at `level`.
    pub fn read_tile(&self, level: usize, channel: usize, tx: usize, ty: usize) -> IoResult<Tile> {
        self.read_tile_at(level, channel, 0, tx, ty)
    }

    /// One tile of plane `z` of one channel at `level`; edge tiles are cut to the image.
    pub fn read_tile_at(&self, level: usize, channel: usize, z: usize, tx: usize, ty: usize) -> IoResult<Tile> {
        self.read_tile_from(level, channel, z, tx, ty, None)
    }

    /// [`Self::read_tile_at`], its chunk's bytes from `fetched` when they were read ahead.
    fn read_tile_from(
        &self,
        level: usize,
        channel: usize,
        z: usize,
        tx: usize,
        ty: usize,
        fetched: Option<&zarr::Fetched>,
    ) -> IoResult<Tile> {
        let l = self.levels.get(level).ok_or_else(|| IoError::OmeZarr(format!("no level {level}")))?;
        if z >= l.depth {
            return Err(IoError::OmeZarr(format!("plane {z} is outside level {level} ({} planes)", l.depth)));
        }
        let x0 = tx * l.tile_w;
        let y0 = ty * l.tile_h;
        if x0 >= l.width || y0 >= l.height {
            return Err(IoError::OmeZarr(format!("tile {tx},{ty} is outside level {level}")));
        }
        let (w, h) = ((l.width - x0).min(l.tile_w), (l.height - y0).min(l.tile_h));
        let data = match &self.backend {
            Backend::Memory(planes) => {
                let p = &planes[level][channel.min(planes[level].len() - 1)];
                let base = z * l.height * l.width;
                let mut out = Vec::with_capacity(w * h);
                for y in y0..y0 + h {
                    out.extend_from_slice(&p[base + y * l.width + x0..base + y * l.width + x0 + w]);
                }
                out
            }
            Backend::Zarr(arrays) => {
                arrays[level].read_chunk(level, &self.chunks, channel, z, ty, tx, w, h, fetched)?
            }
            Backend::Source(source) => {
                // Kept like decoded chunks: a tile asked twice (a pan back, an operator) is read once
                let key = (level, vec![usize::MAX, channel, z, tx, ty]);
                match self.chunks.get(&key) {
                    Some(data) => data.as_ref().clone(),
                    None => {
                        let (tw, th, data) = source.0.tile(level, channel, z, tx, ty).map_err(IoError::OmeZarr)?;
                        if (tw, th) != (w, h) || data.len() != w * h {
                            return Err(IoError::OmeZarr(format!(
                                "tile {tx},{ty} of level {level}: {tw} × {th} with {} values, expected {w} × {h}",
                                data.len()
                            )));
                        }
                        self.chunks.put(key, Arc::new(data.clone()));
                        data
                    }
                }
            }
        };
        Ok(Tile { level, channel, tx, ty, width: w, height: h, data })
    }

    /// A region of the first plane of one channel at `level`.
    pub fn read_region(
        &self,
        level: usize,
        channel: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> IoResult<Vec<f32>> {
        self.read_region_at(level, channel, 0, x0, y0, w, h)
    }

    /// A region of plane `z` of one channel at `level` (`x0, y0, w, h` in that level's pixels,
    /// clipped to it), assembled from its tiles.
    #[allow(clippy::too_many_arguments)]
    pub fn read_region_at(
        &self,
        level: usize,
        channel: usize,
        z: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> IoResult<Vec<f32>> {
        let l = self.levels.get(level).ok_or_else(|| IoError::OmeZarr(format!("no level {level}")))?.clone();
        let (x1, y1) = ((x0 + w).min(l.width), (y0 + h).min(l.height));
        checked_read_len(1, h, w)?;
        let mut out = vec![0.0f32; w * h];
        if x0 >= x1 || y0 >= y1 {
            return Ok(out);
        }
        // The chunks under the region, read in parallel (each is its own file), then assembled
        let coords: Vec<(usize, usize)> = (y0 / l.tile_h..=(y1 - 1) / l.tile_h)
            .flat_map(|ty| (x0 / l.tile_w..=(x1 - 1) / l.tile_w).map(move |tx| (tx, ty)))
            .collect();
        // A store bound to its thread (a browser's picked files): the chunks' bytes read here, on
        // that thread; only their decompressing and decoding split over the others
        let fetched = match &self.backend {
            Backend::Zarr(arrays) if arrays[level].dir.store.thread_bound() => {
                Some(arrays[level].fetch(&coords, channel, z)?)
            }
            _ => None,
        };
        let tiles: Vec<_> = {
            let read = |&(tx, ty): &(usize, usize)| {
                self.read_tile_from(level, channel, z, tx, ty, fetched.as_ref()).map(|t| (tx, ty, t))
            };
            // Split over kitchen's threads: rayon's, a page's web workers, or one
            kitchen_threads::map(&coords, read).into_iter().collect::<IoResult<Vec<_>>>()?
        };
        for (tx, ty, t) in tiles {
            {
                let (tx0, ty0) = (tx * l.tile_w, ty * l.tile_h);
                let (ax0, ax1) = (x0.max(tx0), x1.min(tx0 + t.width));
                let (ay0, ay1) = (y0.max(ty0), y1.min(ty0 + t.height));
                for y in ay0..ay1 {
                    let src = (y - ty0) * t.width + (ax0 - tx0);
                    let dst = (y - y0) * w + (ax0 - x0);
                    out[dst..dst + (ax1 - ax0)].copy_from_slice(&t.data[src..src + (ax1 - ax0)]);
                }
            }
        }
        Ok(out)
    }

    /// A box of one channel at `level`: `size` values from `origin` (both `[z, y, x]`, in that
    /// level's pixels), C-ordered. It must lie inside the level.
    pub fn read_block(&self, level: usize, channel: usize, origin: Zyx, size: Zyx) -> IoResult<Vec<f32>> {
        let l = self.levels.get(level).ok_or_else(|| IoError::OmeZarr(format!("no level {level}")))?;
        let dims = [l.depth, l.height, l.width];
        if (0..3).any(|a| origin[a].checked_add(size[a]).is_none_or(|end| end > dims[a])) {
            return Err(IoError::OmeZarr(format!("block {size:?} at {origin:?} is outside level {level} {dims:?}")));
        }
        let n = checked_read_len(size[0], size[1], size[2])?;
        let mut out = Vec::with_capacity(n);
        for z in origin[0]..origin[0] + size[0] {
            out.extend(self.read_region_at(level, channel, z, origin[2], origin[1], size[2], size[1])?);
        }
        Ok(out)
    }

    /// A plane of one channel at `level`, across `axis` at `index` (that level's pixels): an XY
    /// plane is `width × height`, an XZ plane `width × depth`, a YZ plane `height × depth`.
    pub fn read_plane(&self, level: usize, channel: usize, axis: PlaneAxis, index: usize) -> IoResult<Plane> {
        let l = self.levels.get(level).ok_or_else(|| IoError::OmeZarr(format!("no level {level}")))?.clone();
        // A source that cuts planes itself (a server): one request, not one per tile
        if let Backend::Source(source) = &self.backend
            && let Some(answer) = source.0.plane(level, channel, axis, index)
        {
            let (width, height, data) = answer.map_err(IoError::OmeZarr)?;
            if data.len() != width * height {
                return Err(IoError::OmeZarr(format!("a plane of {width} × {height} came with {} values", data.len())));
            }
            return Ok(Plane { width, height, data });
        }
        let (d, h, w) = (l.depth, l.height, l.width);
        Ok(match axis {
            PlaneAxis::Z => {
                Plane { width: w, height: h, data: self.read_block(level, channel, [index, 0, 0], [1, h, w])? }
            }
            PlaneAxis::Y => {
                Plane { width: w, height: d, data: self.read_block(level, channel, [0, index, 0], [d, 1, w])? }
            }
            PlaneAxis::X => {
                Plane { width: h, height: d, data: self.read_block(level, channel, [0, 0, index], [d, h, 1])? }
            }
        })
    }

    /// Low and high percentiles of a channel at the coarsest level (an automatic window).
    pub fn auto_window(&self, channel: usize, low: f64, high: f64) -> IoResult<(f32, f32)> {
        let level = self.coarsest();
        let l = &self.levels[level];
        let mut values = self.read_block(level, channel, [0, 0, 0], [l.depth, l.height, l.width])?;
        values.retain(|v| v.is_finite());
        if values.is_empty() {
            return Ok((0.0, 1.0));
        }
        values.sort_by(|a, b| a.total_cmp(b));
        let at = |q: f64| values[((values.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize];
        let (lo, hi) = (at(low), at(high));
        Ok(if hi > lo { (lo, hi) } else { (lo, lo + 1.0) })
    }
}

mod cache;
#[allow(unused_imports)]
pub use cache::*;
mod zarr;
#[allow(unused_imports)]
pub use zarr::*;
mod helpers;
pub use helpers::{ChunkCodec, ChunkJob, ChunkSlot, decode_chunk_bytes};
mod open;
mod ops_range;
#[allow(unused_imports)]
pub use open::*;
mod volume;
#[allow(unused_imports)]
pub use volume::*;
#[cfg(test)]
mod tests;
