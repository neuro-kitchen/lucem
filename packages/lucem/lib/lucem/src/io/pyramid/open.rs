//! Opening a pyramid: an OME-Zarr container, an image file or its bytes, a loaded image, a volume, a tile source.

#[allow(unused_imports)]
use super::*;

impl Pyramid {
    /// Opens an OME-Zarr container (or any path inside one), or an image file.
    pub fn open(path: &Path) -> IoResult<Self> {
        if let Some(root) = find_ome_zarr_root(path) {
            return Self::open_zarr(&root);
        }
        if path.is_dir() && (path.join(".zgroup").is_file() || path.join("zarr.json").is_file()) {
            return Self::open_zarr(path);
        }
        if let Some(stack) = read_tiff_stack(path)? {
            return Ok(stack);
        }
        let img = load_image_file(path)?;
        Ok(Self::from_loaded(img))
    }

    /// Reads the container's metadata (no pixel data).
    pub fn open_zarr(root: &Path) -> IoResult<Self> {
        let name = root.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_else(|| "image".into());
        let mut py = Self::open_store(&name, Arc::new(DirStore(root.to_path_buf())))?;
        py.path = Some(root.to_path_buf());
        Ok(py)
    }

    /// An OME-Zarr container read through `store` (a browser page's files, a site's), its
    /// metadata now and its chunks when tiles are asked for. `name`: what to call it when its
    /// metadata names nothing.
    pub fn open_store(name: &str, store: Arc<dyn ZarrStore>) -> IoResult<Self> {
        let attrs: RootAttrs = if let Some(text) = store_text(store.as_ref(), ".zattrs") {
            serde_json::from_str(&text)?
        } else if let Some(text) = store_text(store.as_ref(), "zarr.json") {
            // OME-Zarr v0.5 (Zarr v3): multiscales & omero live under `attributes.ome` (or `attributes`)
            let v: serde_json::Value = serde_json::from_str(&text)?;
            let attrs_val = v
                .get("attributes")
                .and_then(|a| a.get("ome").or(Some(a)))
                .cloned()
                .unwrap_or(serde_json::Value::Object(Default::default()));
            serde_json::from_value(attrs_val).unwrap_or_default()
        } else {
            RootAttrs::default()
        };
        let ms = attrs.multiscales.into_iter().next().unwrap_or_default();
        let axis_names: Vec<String> = ms
            .axes
            .iter()
            .map(|a| match a {
                serde_json::Value::String(s) => s.clone(),
                serde_json::Value::Object(o) => o.get("name").and_then(|n| n.as_str()).unwrap_or("").to_string(),
                _ => String::new(),
            })
            .collect();
        let unit = ms.axes.iter().rev().find_map(|a| a.get("unit").and_then(|u| u.as_str()).map(str::to_string));
        let mut datasets: Vec<Dataset> = ms.datasets;
        if datasets.len() > MAX_LEVELS {
            return Err(IoError::OmeZarr(format!(
                "{} resolution levels declared (at most {MAX_LEVELS})",
                datasets.len()
            )));
        }
        if let Some(bad) = datasets.iter().find(|d| !is_safe_relative_path(&d.path)) {
            return Err(IoError::OmeZarr(format!("level path {:?} leaves the container", bad.path)));
        }
        if datasets.is_empty() {
            for cand in ["0", "1", "2", "3", "4", "5", "s0", "s1", "s2", "s3", "s4", "s5"] {
                if store.get(&format!("{cand}/.zarray")).ok().flatten().is_some()
                    || store.get(&format!("{cand}/zarr.json")).ok().flatten().is_some()
                {
                    datasets.push(Dataset { path: cand.into(), transforms: Vec::new() });
                }
            }
        }
        if datasets.is_empty() {
            return Err(IoError::OmeZarr(format!("no multiscale levels in {name}")));
        }

        let mut arrays = Vec::new();
        let mut levels = Vec::new();
        let mut pixel_size_um = None;
        let mut z_spacing_um = None;
        for (i, ds) in datasets.iter().enumerate() {
            let dir = ArrayStore { store: store.clone(), prefix: ds.path.trim_matches('/').to_string() };
            let arr = ZarrArray::open(dir, &axis_names)?;
            let (h, w) = (arr.shape[arr.y_axis], arr.shape[arr.x_axis]);
            let (th, tw) = (arr.chunks[arr.y_axis], arr.chunks[arr.x_axis]);
            if i == 0 {
                // Level 0's scale along x is the pixel size
                pixel_size_um = scale_of(&ds.transforms)
                    .and_then(|s| s.last().copied())
                    .filter(|v| *v > 0.0)
                    .map(|v| to_micrometres(v, unit.as_deref()));
            }
            let (d, td) = arr.z_axis.map_or((1, 1), |z| (arr.shape[z], arr.chunks[z]));
            if i == 0 {
                z_spacing_um = arr
                    .z_axis
                    .and_then(|z| scale_of(&ds.transforms).and_then(|s| s.get(z).copied()))
                    .filter(|v| *v > 0.0)
                    .map(|v| to_micrometres(v, unit.as_deref()));
            }
            levels.push(LevelInfo {
                path: ds.path.clone(),
                width: w,
                height: h,
                tile_w: tw,
                tile_h: th,
                downsample: 1.0,
                depth: d,
                tile_d: td,
                z_downsample: 1.0,
            });
            arrays.push(arr);
        }
        let (w0, d0) = (levels[0].width.max(1) as f64, levels[0].depth.max(1) as f64);
        for l in &mut levels {
            l.downsample = w0 / l.width.max(1) as f64;
            l.z_downsample = d0 / l.depth.max(1) as f64;
        }
        // Finest first, whatever order the metadata lists them in
        let mut order: Vec<usize> = (0..levels.len()).collect();
        order.sort_by(|&a, &b| levels[b].width.cmp(&levels[a].width));
        let levels: Vec<LevelInfo> = order.iter().map(|&i| levels[i].clone()).collect();
        let arrays: Vec<ZarrArray> = order.iter().map(|&i| arrays[i].clone()).collect();

        let a0 = &arrays[0];
        let n_channels = a0.c_axis.map_or(1, |c| a0.shape[c]);
        let range = a0.dtype.range();
        let omero = attrs.omero.unwrap_or_default();
        let channels = (0..n_channels)
            .map(|c| {
                let o = omero.channels.get(c);
                let label =
                    o.and_then(|o| o.label.clone()).filter(|l| !l.is_empty()).unwrap_or_else(|| format!("Channel {c}"));
                let color = o.and_then(|o| o.color.as_deref()).and_then(parse_hex).unwrap_or(if n_channels == 1 {
                    [255, 255, 255]
                } else {
                    DEFAULT_COLORS[c % DEFAULT_COLORS.len()]
                });
                let win = o.and_then(|o| o.window.as_ref());
                let window = match win {
                    Some(w) => (w.start.unwrap_or(range.0 as f64) as f32, w.end.unwrap_or(range.1 as f64) as f32),
                    None => range,
                };
                let range = match win {
                    Some(w) => (w.min.unwrap_or(range.0 as f64) as f32, w.max.unwrap_or(range.1 as f64) as f32),
                    None => range,
                };
                let active = o.and_then(|o| o.active).unwrap_or(true);
                ChannelInfo { label, color, window, range, active }
            })
            .collect();

        let mut label_groups = Vec::new();
        if let Some(text) = store_text(store.as_ref(), "labels/.zattrs")
            && let Ok(l) = serde_json::from_str::<LabelsAttrs>(&text)
        {
            label_groups = l
                .labels
                .into_iter()
                .filter(|g| {
                    is_safe_relative_path(g) && store.get(&format!("labels/{g}/.zattrs")).ok().flatten().is_some()
                })
                .collect();
        }
        let name = ms.name.filter(|n| !n.is_empty()).unwrap_or_else(|| name.to_string());
        Ok(Self {
            name,
            path: None,
            levels,
            channels,
            pixel_size_um,
            z_spacing_um,
            dtype: a0.dtype.label(),
            label_groups,
            backend: Backend::Zarr(arrays),
            chunks: ChunkCache::default(),
            ops_ranges: Default::default(),
        })
    }

    /// An in-memory pyramid of a decoded image: one channel for grey images, three (R, G, B)
    /// for colour ones; each level halves the previous until it fits one tile.
    pub fn from_loaded(img: LoadedImage) -> Self {
        let (w, h) = (img.width, img.height);
        let n = w * h;
        let colour = img.channels >= 3 && img.rgba_f32.len() >= n * 4;
        let base: Vec<Vec<f32>> = if colour {
            (0..3).map(|c| (0..n).map(|i| img.rgba_f32[i * 4 + c]).collect()).collect()
        } else {
            vec![img.luminance_f32.clone()]
        };
        let channels = if colour {
            vec![
                ChannelInfo {
                    label: "Red".into(),
                    color: [255, 0, 0],
                    window: (0.0, 1.0),
                    range: (0.0, 1.0),
                    active: true,
                },
                ChannelInfo {
                    label: "Green".into(),
                    color: [0, 255, 0],
                    window: (0.0, 1.0),
                    range: (0.0, 1.0),
                    active: true,
                },
                ChannelInfo {
                    label: "Blue".into(),
                    color: [0, 0, 255],
                    window: (0.0, 1.0),
                    range: (0.0, 1.0),
                    active: true,
                },
            ]
        } else {
            vec![ChannelInfo {
                label: "Intensity".into(),
                color: [255, 255, 255],
                window: (0.0, 1.0),
                range: (0.0, 1.0),
                active: true,
            }]
        };
        let mut levels = vec![LevelInfo {
            path: "memory/0".into(),
            width: w,
            height: h,
            tile_w: MEMORY_TILE,
            tile_h: MEMORY_TILE,
            downsample: 1.0,
            depth: 1,
            tile_d: 1,
            z_downsample: 1.0,
        }];
        let mut planes = vec![base];
        while {
            let l = levels.last().expect("one level");
            l.width.max(l.height) > MEMORY_TILE && l.width > 1 && l.height > 1
        } {
            let prev = levels.last().expect("one level").clone();
            let (nw, nh) = (prev.width.div_ceil(2), prev.height.div_ceil(2));
            let down: Vec<Vec<f32>> =
                planes.last().expect("one level").iter().map(|p| downsample2(p, prev.width, prev.height)).collect();
            levels.push(LevelInfo {
                path: format!("memory/{}", levels.len()),
                width: nw,
                height: nh,
                tile_w: MEMORY_TILE,
                tile_h: MEMORY_TILE,
                downsample: w as f64 / nw as f64,
                depth: 1,
                tile_d: 1,
                z_downsample: 1.0,
            });
            planes.push(down);
        }
        Self {
            name: img.name,
            path: img.path,
            levels,
            channels,
            pixel_size_um: None,
            z_spacing_um: None,
            dtype: img.dtype_label,
            label_groups: Vec::new(),
            backend: Backend::Memory(planes),
            chunks: ChunkCache::default(),
            ops_ranges: Default::default(),
        }
    }

    /// An in-memory pyramid of a volume: each element of `channels` holds `depth × height × width`
    /// values. Levels halve x and y, and z too while the voxels stay about cubic.
    pub fn from_volume(
        name: impl Into<String>,
        channel_info: Vec<ChannelInfo>,
        channels: Vec<Vec<f32>>,
        [d, h, w]: Zyx,
        pixel_size_um: Option<f64>,
        z_spacing_um: Option<f64>,
        dtype: impl Into<String>,
    ) -> IoResult<Self> {
        let n = d
            .checked_mul(h)
            .and_then(|v| v.checked_mul(w))
            .filter(|n| *n > 0 && *n <= MAX_READ_ELEMENTS)
            .ok_or(IoError::InvalidDimensions { width: w, height: h, reason: "volume is empty or too large" })?;
        if channels.is_empty() || channels.len() != channel_info.len() || channels.iter().any(|c| c.len() != n) {
            return Err(IoError::InvalidDimensions {
                width: w,
                height: h,
                reason: "each channel must hold depth × height × width values",
            });
        }
        let mut levels = vec![LevelInfo {
            path: "memory/0".into(),
            width: w,
            height: h,
            tile_w: MEMORY_TILE,
            tile_h: MEMORY_TILE,
            downsample: 1.0,
            depth: d,
            tile_d: 1,
            z_downsample: 1.0,
        }];
        let mut planes = vec![channels];
        let mut ratio = match (pixel_size_um, z_spacing_um) {
            (Some(p), Some(z)) if p > 0.0 => z / p,
            _ => 1.0,
        };
        loop {
            let prev = levels.last().expect("one level").clone();
            if prev.width.max(prev.height).max(prev.depth) <= VOLUME_COARSEST
                || (prev.width <= 1 && prev.height <= 1 && prev.depth <= 1)
            {
                break;
            }
            let halve_z = prev.depth > 1 && ratio <= 1.5;
            let down: Vec<Vec<f32>> = planes
                .last()
                .expect("one level")
                .iter()
                .map(|p| downsample_volume(p, [prev.depth, prev.height, prev.width], halve_z))
                .collect();
            let (nw, nh, nd) = (
                prev.width.div_ceil(2),
                prev.height.div_ceil(2),
                if halve_z { prev.depth.div_ceil(2) } else { prev.depth },
            );
            ratio = if halve_z { ratio } else { ratio / 2.0 };
            levels.push(LevelInfo {
                path: format!("memory/{}", levels.len()),
                width: nw,
                height: nh,
                tile_w: MEMORY_TILE,
                tile_h: MEMORY_TILE,
                downsample: w as f64 / nw as f64,
                depth: nd,
                tile_d: 1,
                z_downsample: d as f64 / nd as f64,
            });
            planes.push(down);
        }
        Ok(Self {
            name: name.into(),
            path: None,
            levels,
            channels: channel_info,
            pixel_size_um,
            z_spacing_um,
            dtype: dtype.into(),
            label_groups: Vec::new(),
            backend: Backend::Memory(planes),
            chunks: ChunkCache::default(),
            ops_ranges: Default::default(),
        })
    }

    /// A pyramid whose tiles come from `source` (a served image): its levels (finest first) and
    /// channels as described by whoever has the image. Checked as a file's metadata would be.
    #[allow(clippy::too_many_arguments)]
    pub fn from_source(
        name: impl Into<String>,
        path: Option<PathBuf>,
        levels: Vec<LevelInfo>,
        channels: Vec<ChannelInfo>,
        pixel_size_um: Option<f64>,
        z_spacing_um: Option<f64>,
        dtype: impl Into<String>,
        source: Arc<dyn TileSource>,
    ) -> IoResult<Self> {
        if levels.is_empty() || levels.len() > MAX_LEVELS {
            return Err(IoError::OmeZarr(format!("{} levels (1 to {MAX_LEVELS})", levels.len())));
        }
        if channels.is_empty() {
            return Err(IoError::OmeZarr("no channels".into()));
        }
        for (i, l) in levels.iter().enumerate() {
            let elements = (l.width as u128) * (l.height as u128) * (l.depth.max(1) as u128) * channels.len() as u128;
            if l.width == 0
                || l.height == 0
                || l.depth == 0
                || l.tile_w == 0
                || l.tile_h == 0
                || elements > MAX_ARRAY_ELEMENTS
            {
                return Err(IoError::OmeZarr(format!(
                    "level {i}: {} × {} × {} in tiles of {} × {}",
                    l.width, l.height, l.depth, l.tile_w, l.tile_h
                )));
            }
            if (l.tile_w as u128) * (l.tile_h as u128) * 4 > MAX_CHUNK_BYTES {
                return Err(IoError::OmeZarr(format!("level {i}: tiles of {} × {} are too large", l.tile_w, l.tile_h)));
            }
        }
        Ok(Self {
            name: name.into(),
            path,
            levels,
            channels,
            pixel_size_um,
            z_spacing_um,
            dtype: dtype.into(),
            label_groups: Vec::new(),
            backend: Backend::Source(SourceBox(source)),
            chunks: ChunkCache::default(),
            ops_ranges: Default::default(),
        })
    }
}
