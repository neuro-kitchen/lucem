//! OME-Zarr: stores, array metadata (v2 and v3), dtypes and codecs, reading and decoding chunks.

#[allow(unused_imports)]
use super::*;

/// Where a Zarr container's keys are read from: a folder on disk ([`DirStore`]), or what a browser
/// page has (the files the user picked, the site's own files). A key is a path inside the
/// container (`.zattrs`, `0/.zarray`, `0/1.2`); `None`: no such key (a missing chunk holds the
/// fill value). Called from many threads.
pub trait ZarrStore: Send + Sync {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>>;

    /// Whether `get` must run on the thread that made the store (a browser's picked files, held
    /// by its worker): a region's chunks are then fetched on the calling thread, and only
    /// decompressed and decoded on others.
    fn thread_bound(&self) -> bool {
        false
    }
}

/// Raw chunk bytes fetched ahead, by chunk name (`None`: no such chunk, the fill value).
pub(super) type Fetched = std::collections::HashMap<String, Option<Vec<u8>>>;

/// A Zarr container in a folder on disk.
#[derive(Debug, Clone)]
pub struct DirStore(pub PathBuf);

impl ZarrStore for DirStore {
    fn get(&self, key: &str) -> std::io::Result<Option<Vec<u8>>> {
        match fs::read(self.0.join(key)) {
            Ok(b) => Ok(Some(b)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(e),
        }
    }
}

/// A store and the folder of one array inside it.
#[derive(Clone)]
pub(super) struct ArrayStore {
    pub(super) store: Arc<dyn ZarrStore>,
    pub(super) prefix: String,
}

impl std::fmt::Debug for ArrayStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.prefix)
    }
}

impl ArrayStore {
    pub(super) fn get(&self, name: &str) -> std::io::Result<Option<Vec<u8>>> {
        self.store.get(&self.key(name))
    }

    /// The store's key of `name` inside this array.
    pub(super) fn key(&self, name: &str) -> String {
        if self.prefix.is_empty() { name.to_string() } else { format!("{}/{name}", self.prefix) }
    }
}

pub(super) fn store_text(store: &dyn ZarrStore, key: &str) -> Option<String> {
    store.get(key).ok().flatten().and_then(|b| String::from_utf8(b).ok())
}

impl std::fmt::Debug for SourceBox {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("TileSource")
    }
}

/// One Zarr v2 or v3 array (a level).
#[derive(Debug, Clone)]
pub(super) struct ZarrArray {
    pub(super) dir: ArrayStore,
    pub(super) shape: Vec<usize>,
    pub(super) chunks: Vec<usize>,
    pub(super) dtype: Dtype,
    pub(super) compressor: Compressor,
    /// `"c/"` for Zarr v3 default chunk keys, `""` for Zarr v2.
    pub(super) chunk_prefix: String,
    pub(super) sep: String,
    pub(super) fill: f32,
    /// Index of the channel, z, y and x axes in `shape`.
    pub(super) c_axis: Option<usize>,
    pub(super) z_axis: Option<usize>,
    pub(super) y_axis: usize,
    pub(super) x_axis: usize,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) enum Compressor {
    None,
    Blosc,
    Zstd,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Dtype {
    pub(super) kind: char,
    pub(super) size: usize,
    pub(super) little: bool,
}

impl Dtype {
    pub(super) fn parse(s: &str) -> IoResult<Self> {
        let b = s.as_bytes();
        if b.len() < 3 {
            return Err(IoError::OmeZarr(format!("unsupported dtype {s:?}")));
        }
        let little = b[0] != b'>';
        let kind = b[1] as char;
        let size: usize = s[2..].parse().map_err(|_| IoError::OmeZarr(format!("unsupported dtype {s:?}")))?;
        match (kind, size) {
            ('u', 1 | 2 | 4) | ('i', 1 | 2 | 4) | ('f', 4 | 8) | ('b', 1) => Ok(Self { kind, size, little }),
            _ => Err(IoError::OmeZarr(format!("unsupported dtype {s:?}"))),
        }
    }

    pub(super) fn label(&self) -> String {
        match self.kind {
            'u' => format!("uint{}", self.size * 8),
            'i' => format!("int{}", self.size * 8),
            'f' => format!("float{}", self.size * 8),
            _ => "bool".into(),
        }
    }

    /// The values this type can hold.
    pub(super) fn range(&self) -> (f32, f32) {
        match (self.kind, self.size) {
            ('u', 1) | ('b', _) => (0.0, 255.0),
            ('u', 2) => (0.0, 65535.0),
            ('u', 4) => (0.0, u32::MAX as f32),
            ('i', 1) => (-128.0, 127.0),
            ('i', 2) => (-32768.0, 32767.0),
            ('i', 4) => (i32::MIN as f32, i32::MAX as f32),
            _ => (0.0, 1.0),
        }
    }

    pub(super) fn decode(&self, raw: &[u8], out: &mut Vec<f32>) {
        let n = raw.len() / self.size;
        out.clear();
        out.reserve(n);
        macro_rules! read {
            ($t:ty, $n:expr) => {
                for c in raw.chunks_exact($n) {
                    let mut a = [0u8; $n];
                    a.copy_from_slice(c);
                    let v = if self.little { <$t>::from_le_bytes(a) } else { <$t>::from_be_bytes(a) };
                    out.push(v as f32);
                }
            };
        }
        match (self.kind, self.size) {
            ('u', 1) | ('b', 1) => out.extend(raw.iter().map(|&b| b as f32)),
            ('i', 1) => out.extend(raw.iter().map(|&b| b as i8 as f32)),
            ('u', 2) => read!(u16, 2),
            ('i', 2) => read!(i16, 2),
            ('u', 4) => read!(u32, 4),
            ('i', 4) => read!(i32, 4),
            ('f', 4) => read!(f32, 4),
            ('f', 8) => read!(f64, 8),
            _ => {}
        }
    }
}

#[derive(Debug, Deserialize)]
pub(super) struct ZArray {
    pub(super) shape: Vec<usize>,
    pub(super) chunks: Vec<usize>,
    pub(super) dtype: String,
    #[serde(default)]
    pub(super) dimension_separator: Option<String>,
    #[serde(default)]
    pub(super) compressor: Option<ZCompressor>,
    #[serde(default)]
    pub(super) fill_value: Option<serde_json::Value>,
    #[serde(default)]
    pub(super) order: Option<String>,
}

#[derive(Debug, Deserialize)]
pub(super) struct ZCompressor {
    pub(super) id: String,
    #[serde(default)]
    pub(super) cname: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct RootAttrs {
    #[serde(default)]
    pub(super) multiscales: Vec<Multiscale>,
    #[serde(default)]
    pub(super) omero: Option<Omero>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct Multiscale {
    #[serde(default)]
    pub(super) name: Option<String>,
    #[serde(default)]
    pub(super) axes: Vec<serde_json::Value>,
    #[serde(default)]
    pub(super) datasets: Vec<Dataset>,
}

#[derive(Debug, Deserialize)]
pub(super) struct Dataset {
    pub(super) path: String,
    #[serde(default, rename = "coordinateTransformations")]
    pub(super) transforms: Vec<serde_json::Value>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct Omero {
    #[serde(default)]
    pub(super) channels: Vec<OmeroChannel>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct OmeroChannel {
    #[serde(default)]
    pub(super) label: Option<String>,
    #[serde(default)]
    pub(super) color: Option<String>,
    #[serde(default)]
    pub(super) window: Option<OmeroWindow>,
    #[serde(default)]
    pub(super) active: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct OmeroWindow {
    #[serde(default)]
    pub(super) start: Option<f64>,
    #[serde(default)]
    pub(super) end: Option<f64>,
    #[serde(default)]
    pub(super) min: Option<f64>,
    #[serde(default)]
    pub(super) max: Option<f64>,
}

#[derive(Debug, Deserialize, Default)]
pub(super) struct LabelsAttrs {
    #[serde(default)]
    pub(super) labels: Vec<String>,
}

/// Default colours of channels without one (fluorescence first: blue, green, red, …).
pub(super) const DEFAULT_COLORS: [[u8; 3]; 7] =
    [[64, 128, 255], [64, 255, 96], [255, 64, 64], [255, 0, 255], [0, 255, 255], [255, 255, 0], [255, 255, 255]];

impl ZarrArray {
    pub(super) fn open(dir: ArrayStore, axis_names: &[String]) -> IoResult<Self> {
        if let Some(text) = dir.get(".zarray").ok().flatten().and_then(|b| String::from_utf8(b).ok()) {
            return Self::open_v2(dir, &text, axis_names);
        }
        if let Some(text) = dir.get("zarr.json").ok().flatten().and_then(|b| String::from_utf8(b).ok()) {
            return Self::open_v3(dir, &text, axis_names);
        }
        Err(IoError::OmeZarr(format!("{}: neither .zarray nor zarr.json found", dir.prefix)))
    }

    pub(super) fn open_v3(dir: ArrayStore, text: &str, axis_names: &[String]) -> IoResult<Self> {
        let v: serde_json::Value = serde_json::from_str(text)?;
        let shape: Vec<usize> = serde_json::from_value(v.get("shape").cloned().unwrap_or_default())?;
        let chunks: Vec<usize> = serde_json::from_value(
            v.get("chunk_grid")
                .and_then(|g| g.get("configuration"))
                .and_then(|c| c.get("chunk_shape"))
                .cloned()
                .unwrap_or_default(),
        )?;
        let dt_str = v.get("data_type").and_then(|d| d.as_str()).unwrap_or("");
        let mut little = true;
        let mut compressor = Compressor::None;
        if let Some(codecs) = v.get("codecs").and_then(|c| c.as_array()) {
            for codec in codecs {
                match codec.get("name").and_then(|n| n.as_str()) {
                    Some("bytes") => {
                        if codec.get("configuration").and_then(|c| c.get("endian")).and_then(|e| e.as_str())
                            == Some("big")
                        {
                            little = false;
                        }
                    }
                    Some("zstd") => compressor = Compressor::Zstd,
                    Some("blosc") => compressor = Compressor::Blosc,
                    Some("sharding_indexed") => {
                        return Err(IoError::OmeZarr("Zarr v3 sharded arrays are not supported yet".into()));
                    }
                    _ => {}
                }
            }
        }
        let dtype = match dt_str {
            "uint8" => Dtype { kind: 'u', size: 1, little },
            "uint16" => Dtype { kind: 'u', size: 2, little },
            "uint32" => Dtype { kind: 'u', size: 4, little },
            "int8" => Dtype { kind: 'i', size: 1, little },
            "int16" => Dtype { kind: 'i', size: 2, little },
            "int32" => Dtype { kind: 'i', size: 4, little },
            "float32" => Dtype { kind: 'f', size: 4, little },
            "float64" => Dtype { kind: 'f', size: 8, little },
            "bool" => Dtype { kind: 'b', size: 1, little },
            other => return Err(IoError::OmeZarr(format!("unsupported Zarr v3 data_type {other:?}"))),
        };
        let enc_name =
            v.get("chunk_key_encoding").and_then(|e| e.get("name")).and_then(|n| n.as_str()).unwrap_or("default");
        let sep = v
            .get("chunk_key_encoding")
            .and_then(|e| e.get("configuration"))
            .and_then(|c| c.get("separator"))
            .and_then(|s| s.as_str())
            .unwrap_or(if enc_name == "v2" { "." } else { "/" })
            .to_string();
        let chunk_prefix = if enc_name == "v2" { String::new() } else { format!("c{sep}") };
        let dim_names: Vec<String> = v
            .get("dimension_names")
            .and_then(|d| d.as_array())
            .map(|arr| arr.iter().filter_map(|x| x.as_str().map(str::to_string)).collect())
            .filter(|d: &Vec<String>| !d.is_empty())
            .unwrap_or_else(|| axis_names.to_vec());
        let fill = v.get("fill_value").and_then(|f| f.as_f64()).unwrap_or(0.0) as f32;
        Self::finish_open(dir, shape, chunks, dtype, compressor, chunk_prefix, sep, fill, &dim_names)
    }

    pub(super) fn open_v2(dir: ArrayStore, text: &str, axis_names: &[String]) -> IoResult<Self> {
        let meta: ZArray = serde_json::from_str(text)?;
        if meta.order.as_deref() == Some("F") {
            return Err(IoError::OmeZarr("Fortran-ordered Zarr arrays are not supported".into()));
        }
        let dtype = Dtype::parse(&meta.dtype)?;
        let compressor = match meta.compressor.as_ref().map(|c| c.id.as_str()) {
            None => Compressor::None,
            Some("blosc") => {
                let cname = meta.compressor.as_ref().and_then(|c| c.cname.as_deref()).unwrap_or("lz4");
                if cname != "lz4" {
                    return Err(IoError::OmeZarr(format!("Blosc with {cname} is not supported yet (lz4 is)")));
                }
                Compressor::Blosc
            }
            Some("zstd") => Compressor::Zstd,
            Some(other) => {
                return Err(IoError::OmeZarr(format!(
                    "Zarr compressor {other:?} is not supported yet (blosc-lz4, zstd and none are)"
                )));
            }
        };
        if meta.dimension_separator.as_deref().is_some_and(|s| s != "." && s != "/") {
            return Err(IoError::OmeZarr(format!("unsupported dimension separator {:?}", meta.dimension_separator)));
        }
        let fill = meta.fill_value.as_ref().and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
        let sep = meta.dimension_separator.unwrap_or_else(|| ".".into());
        Self::finish_open(dir, meta.shape, meta.chunks, dtype, compressor, String::new(), sep, fill, axis_names)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn finish_open(
        dir: ArrayStore,
        shape: Vec<usize>,
        chunks: Vec<usize>,
        dtype: Dtype,
        compressor: Compressor,
        chunk_prefix: String,
        sep: String,
        fill: f32,
        axis_names: &[String],
    ) -> IoResult<Self> {
        let nd = shape.len();
        if !(2..=6).contains(&nd) || chunks.len() != nd {
            return Err(IoError::OmeZarr(format!("unsupported Zarr shape {shape:?}")));
        }
        if chunks.contains(&0) || shape.contains(&0) {
            return Err(IoError::OmeZarr(format!("Zarr shape {shape:?} / chunks {chunks:?} has an empty axis")));
        }
        let elements = shape.iter().try_fold(1u128, |a, &v| a.checked_mul(v as u128));
        if elements.is_none_or(|e| e > MAX_ARRAY_ELEMENTS) {
            return Err(IoError::OmeZarr(format!("Zarr shape {shape:?} is too large")));
        }
        let chunk_bytes = chunks.iter().try_fold(dtype.size as u128, |a, &v| a.checked_mul(v as u128));
        if chunk_bytes.is_none_or(|b| b > MAX_CHUNK_BYTES) {
            return Err(IoError::OmeZarr(format!("Zarr chunks {chunks:?} are too large")));
        }
        let find = |name: &str| axis_names.iter().position(|a| a == name).filter(|&i| i < nd);
        let (y_axis, x_axis) = (find("y").unwrap_or(nd - 2), find("x").unwrap_or(nd - 1));
        let c_axis = find("c").or(if nd >= 3 && axis_names.is_empty() { Some(nd - 3) } else { None });
        let z_axis = find("z");
        Ok(Self { dir, shape, chunks, dtype, compressor, chunk_prefix, sep, fill, c_axis, z_axis, y_axis, x_axis })
    }

    /// Chunk `(ty, tx)` of `channel` at plane `z` (other axes at 0), cut to `w × h`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn read_chunk(
        &self,
        level: usize,
        cache: &ChunkCache,
        channel: usize,
        z: usize,
        ty: usize,
        tx: usize,
        w: usize,
        h: usize,
        fetched: Option<&Fetched>,
    ) -> IoResult<Vec<f32>> {
        let nd = self.shape.len();
        let (idx, c_in_chunk, z_in_chunk) = self.chunk_index(channel, z, ty, tx);
        // Chunks holding several planes or several channels are read again for each plane/channel:
        // keep them decoded. Any chunk a helper decoded ahead is in the cache too.
        let multi_slice =
            self.z_axis.is_some_and(|a| self.chunks[a] > 1) || self.c_axis.is_some_and(|a| self.chunks[a] > 1);
        let key = (level, idx);
        let values = match cache.get(&key) {
            Some(v) => v,
            None => {
                let Some(v) = self.decode_chunk(&key.1, fetched)? else { return Ok(vec![self.fill; w * h]) };
                let v = Arc::new(v);
                if multi_slice {
                    cache.put(key, v.clone());
                }
                v
            }
        };
        // The chunk is a full block (edges padded): strides of the chunk's dims, C order
        let mut strides = vec![1usize; nd];
        for d in (0..nd - 1).rev() {
            strides[d] = strides[d + 1] * self.chunks[d + 1];
        }
        let base =
            self.c_axis.map_or(0, |c| c_in_chunk * strides[c]) + self.z_axis.map_or(0, |a| z_in_chunk * strides[a]);
        let (sy, sx) = (strides[self.y_axis], strides[self.x_axis]);
        let mut out = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                out.push(values.get(base + y * sy + x * sx).copied().unwrap_or(self.fill));
            }
        }
        Ok(out)
    }

    /// The chunk holding tile `(ty, tx)` of `channel` at plane `z`, and the channel's and the
    /// plane's place inside it.
    pub(super) fn chunk_index(&self, channel: usize, z: usize, ty: usize, tx: usize) -> (Vec<usize>, usize, usize) {
        let mut idx = vec![0usize; self.shape.len()];
        idx[self.y_axis] = ty;
        idx[self.x_axis] = tx;
        let mut c_in_chunk = 0;
        if let Some(c) = self.c_axis {
            let ch = channel.min(self.shape[c].saturating_sub(1));
            idx[c] = ch / self.chunks[c];
            c_in_chunk = ch % self.chunks[c];
        }
        let mut z_in_chunk = 0;
        if let Some(a) = self.z_axis {
            idx[a] = z / self.chunks[a];
            z_in_chunk = z % self.chunks[a];
        }
        (idx, c_in_chunk, z_in_chunk)
    }

    /// The key of chunk `idx` inside its array.
    pub(super) fn chunk_name(&self, idx: &[usize]) -> String {
        let joined = idx.iter().map(|i| i.to_string()).collect::<Vec<_>>().join(&self.sep);
        if self.chunk_prefix.is_empty() { joined } else { format!("{}{joined}", self.chunk_prefix) }
    }

    /// The raw bytes of the chunks under tiles `coords` (`(tx, ty)`) of `channel` at plane `z`,
    /// read here, one after another: for a [`ZarrStore::thread_bound`] store.
    pub(super) fn fetch(&self, coords: &[(usize, usize)], channel: usize, z: usize) -> IoResult<Fetched> {
        let mut out = Fetched::new();
        for &(tx, ty) in coords {
            let name = self.chunk_name(&self.chunk_index(channel, z, ty, tx).0);
            if !out.contains_key(&name) {
                let raw = self.dir.get(&name)?;
                out.insert(name, raw);
            }
        }
        Ok(out)
    }

    /// The values of a chunk; `None` when its file does not exist (it holds the fill value). Its
    /// bytes from `fetched` when they were read ahead, else from the store.
    pub(super) fn decode_chunk(&self, idx: &[usize], fetched: Option<&Fetched>) -> IoResult<Option<Vec<f32>>> {
        let name = self.chunk_name(idx);
        let raw: std::borrow::Cow<'_, [u8]> = match fetched.and_then(|f| f.get(&name)) {
            Some(Some(b)) => std::borrow::Cow::Borrowed(b),
            Some(None) => return Ok(None),
            None => match self.dir.get(&name)? {
                Some(b) => std::borrow::Cow::Owned(b),
                None => return Ok(None),
            },
        };
        let expected = self.chunks.iter().product::<usize>() * self.dtype.size;
        decode_raw(&raw, self.compressor, self.dtype, expected).map(Some)
    }
}

/// A chunk's values from its stored bytes: decompressed (`expected` bytes once it is) and decoded.
pub(super) fn decode_raw(raw: &[u8], compressor: Compressor, dtype: Dtype, expected: usize) -> IoResult<Vec<f32>> {
    let bytes = match compressor {
        Compressor::None => std::borrow::Cow::Borrowed(raw),
        Compressor::Blosc => {
            let declared = raw.get(4..8).map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize);
            if declared != Some(expected) {
                return Err(IoError::OmeZarr(format!(
                    "chunk declares {declared:?} bytes, its array needs {expected}"
                )));
            }
            std::borrow::Cow::Owned(blosc_decompress(raw)?)
        }
        Compressor::Zstd => {
            let bytes = zstd_decompress(raw)?;
            if bytes.len() != expected {
                return Err(IoError::OmeZarr(format!(
                    "a zstd chunk holds {} bytes, its array needs {expected}",
                    bytes.len()
                )));
            }
            std::borrow::Cow::Owned(bytes)
        }
    };
    let mut values = Vec::new();
    dtype.decode(&bytes, &mut values);
    Ok(values)
}

/// The `scale` transform of a dataset.
pub(super) fn scale_of(transforms: &[serde_json::Value]) -> Option<Vec<f64>> {
    transforms
        .iter()
        .find(|t| t.get("type").and_then(|t| t.as_str()) == Some("scale"))
        .and_then(|t| t.get("scale"))
        .and_then(|s| s.as_array())
        .map(|a| a.iter().filter_map(|v| v.as_f64()).collect())
}

pub(super) fn to_micrometres(v: f64, unit: Option<&str>) -> f64 {
    match unit {
        Some("nanometer") => v / 1000.0,
        Some("millimeter") => v * 1000.0,
        Some("centimeter") => v * 10_000.0,
        Some("meter") => v * 1_000_000.0,
        _ => v,
    }
}

pub(super) fn parse_hex(s: &str) -> Option<[u8; 3]> {
    let s = s.trim_start_matches('#');
    if s.len() != 6 {
        return None;
    }
    let p = |i: usize| u8::from_str_radix(&s[i..i + 2], 16).ok();
    Some([p(0)?, p(2)?, p(4)?])
}
