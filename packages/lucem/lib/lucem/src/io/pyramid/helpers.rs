//! Chunks for helpers: a browser engine hands the chunks near the view to workers on the device's
//! other cores (kitchen-web's helpers), which decode them; their values come back into the chunk
//! cache, so a read finds them decoded. A chunk no helper did is decoded by the read itself.

#[allow(unused_imports)]
use super::*;

/// How a chunk's stored bytes become values, for a helper that has no pyramid.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChunkCodec {
    /// `"none"`, `"blosc"` or `"zstd"`.
    pub compressor: String,
    /// The Zarr v2 dtype (`"<u2"`, `">f4"`, …).
    pub dtype: String,
    /// The bytes of the chunk once decompressed.
    pub bytes: usize,
}

/// A chunk's values from its stored bytes (as a read decodes them).
pub fn decode_chunk_bytes(raw: &[u8], codec: &ChunkCodec) -> IoResult<Vec<f32>> {
    let compressor = match codec.compressor.as_str() {
        "none" => zarr::Compressor::None,
        "blosc" => zarr::Compressor::Blosc,
        "zstd" => zarr::Compressor::Zstd,
        c => return Err(IoError::OmeZarr(format!("unknown compressor {c:?}"))),
    };
    zarr::decode_raw(raw, compressor, zarr::Dtype::parse(&codec.dtype)?, codec.bytes)
}

/// Where a chunk's values go in its pyramid ([`Pyramid::put_chunk`]).
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ChunkSlot {
    level: usize,
    idx: Vec<usize>,
}

/// A chunk not decoded yet: its key in the store the pyramid was opened on, how to decode it,
/// and where its values go.
#[derive(Debug, Clone)]
pub struct ChunkJob {
    pub key: String,
    pub codec: ChunkCodec,
    pub slot: ChunkSlot,
}

/// At most this many chunks of the next finer level under a region (zooming in).
const FINER_CHUNKS: usize = 16;

impl zarr::ZarrArray {
    fn codec(&self) -> ChunkCodec {
        let compressor = match self.compressor {
            zarr::Compressor::None => "none",
            zarr::Compressor::Blosc => "blosc",
            zarr::Compressor::Zstd => "zstd",
        };
        let d = self.dtype;
        ChunkCodec {
            compressor: compressor.into(),
            dtype: format!("{}{}{}", if d.little { '<' } else { '>' }, d.kind, d.size),
            bytes: self.chunks.iter().product::<usize>() * d.size,
        }
    }
}

impl Pyramid {
    /// The chunks a helper could decode next around region `x0, y0, w, h` of plane `z` of
    /// `channel` at `level` (that level's pixels): one ring of chunks around it, then those of the
    /// next finer level under it (at most [`FINER_CHUNKS`]). Chunks already decoded are left out;
    /// nothing for an image that is not a Zarr store.
    #[allow(clippy::too_many_arguments)]
    pub fn chunk_jobs_near(
        &self,
        level: usize,
        channel: usize,
        z: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Vec<ChunkJob> {
        let Backend::Zarr(arrays) = &self.backend else { return Vec::new() };
        let Some(l) = self.levels.get(level) else { return Vec::new() };
        if w == 0 || h == 0 || l.tile_w == 0 || l.tile_h == 0 {
            return Vec::new();
        }
        let (nx, ny) = (l.width.div_ceil(l.tile_w), l.height.div_ceil(l.tile_h));
        let (tx0, ty0) = (x0 / l.tile_w, y0 / l.tile_h);
        let (tx1, ty1) = (((x0 + w - 1) / l.tile_w).min(nx - 1), ((y0 + h - 1) / l.tile_h).min(ny - 1));
        let mut out = Vec::new();
        // The ring around the region
        for ty in ty0.saturating_sub(1)..=(ty1 + 1).min(ny - 1) {
            for tx in tx0.saturating_sub(1)..=(tx1 + 1).min(nx - 1) {
                if (tx0..=tx1).contains(&tx) && (ty0..=ty1).contains(&ty) {
                    continue;
                }
                self.push_job(arrays, level, channel, z, tx, ty, &mut out);
            }
        }
        // The next finer level under it
        if level > 0
            && let Some(f) = self.levels.get(level - 1)
            && f.tile_w > 0
            && f.tile_h > 0
            && z < f.depth
        {
            let (sx, sy) = (f.width as f64 / l.width as f64, f.height as f64 / l.height as f64);
            let (fx0, fy0) = ((x0 as f64 * sx) as usize / f.tile_w, (y0 as f64 * sy) as usize / f.tile_h);
            let fx1 =
                ((((x0 + w) as f64 * sx) as usize).saturating_sub(1) / f.tile_w).min(f.width.div_ceil(f.tile_w) - 1);
            let fy1 =
                ((((y0 + h) as f64 * sy) as usize).saturating_sub(1) / f.tile_h).min(f.height.div_ceil(f.tile_h) - 1);
            let mut n = 0;
            'finer: for ty in fy0..=fy1 {
                for tx in fx0..=fx1 {
                    if n == FINER_CHUNKS {
                        break 'finer;
                    }
                    self.push_job(arrays, level - 1, channel, z, tx, ty, &mut out);
                    n += 1;
                }
            }
        }
        out
    }

    #[allow(clippy::too_many_arguments)]
    fn push_job(
        &self,
        arrays: &[zarr::ZarrArray],
        level: usize,
        channel: usize,
        z: usize,
        tx: usize,
        ty: usize,
        out: &mut Vec<ChunkJob>,
    ) {
        let Some(a) = arrays.get(level) else { return };
        if z >= self.levels[level].depth {
            return;
        }
        let idx = a.chunk_index(channel, z, ty, tx).0;
        let slot = ChunkSlot { level, idx };
        if self.has_chunk(&slot) || out.iter().any(|j| j.slot == slot) {
            return;
        }
        out.push(ChunkJob { key: a.dir.key(&a.chunk_name(&slot.idx)), codec: a.codec(), slot });
    }

    /// Whether the chunk in `slot` is decoded already.
    pub fn has_chunk(&self, slot: &ChunkSlot) -> bool {
        self.chunks.get(&(slot.level, slot.idx.clone())).is_some()
    }

    /// A helper's values for the chunk in `slot`: kept with the decoded chunks when they are a
    /// whole chunk of its level (else dropped). Returns whether they were kept.
    pub fn put_chunk(&self, slot: &ChunkSlot, values: Vec<f32>) -> bool {
        let Backend::Zarr(arrays) = &self.backend else { return false };
        let Some(a) = arrays.get(slot.level) else { return false };
        if values.len() != a.chunks.iter().product::<usize>() {
            return false;
        }
        self.chunks.put((slot.level, slot.idx.clone()), Arc::new(values));
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_helpers_chunk_is_what_the_read_decodes() {
        // An 8 x 8 u16 image in 2 x 2 chunks, uncompressed: chunk (cy, cx) holds 4 values of its own
        let root = std::env::temp_dir().join(format!("lucem-helpers-zarr-{}", std::process::id()));
        fs::create_dir_all(root.join("0")).unwrap();
        fs::write(root.join(".zgroup"), r#"{"zarr_format":2}"#).unwrap();
        fs::write(root.join(".zattrs"), r#"{"multiscales":[{"axes":["y","x"],"datasets":[{"path":"0"}]}]}"#).unwrap();
        fs::write(
            root.join("0/.zarray"),
            r#"{"shape":[8,8],"chunks":[2,2],"dtype":"<u2","compressor":null,"fill_value":0,"order":"C","zarr_format":2}"#,
        )
        .unwrap();
        for cy in 0..4u16 {
            for cx in 0..4u16 {
                let v: Vec<u8> = (0..4u16).flat_map(|i| (cy * 100 + cx * 10 + i).to_le_bytes()).collect();
                fs::write(root.join(format!("0/{cy}.{cx}")), v).unwrap();
            }
        }
        let p = Pyramid::open_zarr(&root).unwrap();
        // Around chunk (1, 1): its ring of 8 chunks
        let jobs = p.chunk_jobs_near(0, 0, 0, 2, 2, 2, 2);
        assert_eq!(jobs.len(), 8, "the ring around one chunk");
        let Backend::Zarr(arrays) = &p.backend else { panic!("a zarr store") };
        for job in &jobs {
            let raw = arrays[0].dir.store.get(&job.key).unwrap().expect("the chunk is stored");
            let values = decode_chunk_bytes(&raw, &job.codec).unwrap();
            assert_eq!(values, arrays[0].decode_chunk(&job.slot.idx, None).unwrap().unwrap());
            assert!(p.put_chunk(&job.slot, values));
        }
        assert!(p.chunk_jobs_near(0, 0, 0, 2, 2, 2, 2).is_empty(), "each chunk once");
        // A read finds the helpers' chunks (chunk (0, 0) holds 0, 1, 2, 3)
        assert_eq!(p.read_region(0, 0, 0, 0, 2, 2).unwrap(), [0.0, 1.0, 2.0, 3.0]);
        assert!(!p.put_chunk(&jobs[0].slot, vec![0.0; 3]), "a part of a chunk is not kept");
        fs::remove_dir_all(&root).unwrap();
    }
}
