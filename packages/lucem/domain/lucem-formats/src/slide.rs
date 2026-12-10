//! A slide as kitchen-engine's [`Domain`]: tiles of one pyramid level, plane by plane.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use kitchen_engine::{Context, Domain, EngineError, Graph, Piece, PortType as Type};
use lucem::io::{Pyramid, Sample, WriterOptions, ZarrWriter};
use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::DeviceArray;
use lucem_core::{Block, Shape, Zyx};
use lucem_data::stitch::LabelStitcher;
use lucem_data::table::Table;
use lucem_data::{APP, ImageDomain, PortType, Value};

/// The side of a tile when none is given (pixels of the level walked).
pub const DEFAULT_TILE: usize = 1024;

/// How a slide is walked.
#[derive(Debug, Clone)]
pub struct SlideOptions {
    /// The pyramid level read (0: full resolution). A run at a level is recorded as such
    /// (decision 0015, 9).
    pub level: usize,
    /// The pipeline's sources, by name: the channel each reads.
    pub sources: BTreeMap<String, usize>,
    /// Each channel's values mapped from its range to 0–1 as read.
    pub normalize: bool,
    /// The side of a tile, in pixels of the level walked.
    pub tile: usize,
    /// Where outputs are written (`<name>.ome.zarr`, `<name>.csv`); `None`: kept in memory only
    /// (tables), for tests and previews.
    pub output: Option<PathBuf>,
    /// An output's exact path, in place of `<output>/<name>.<ext>` (`lucem run`'s output argument).
    pub paths: BTreeMap<String, PathBuf>,
}

impl Default for SlideOptions {
    fn default() -> Self {
        Self {
            level: 0,
            sources: BTreeMap::from([("image".to_string(), 0)]),
            normalize: false,
            tile: DEFAULT_TILE,
            output: None,
            paths: BTreeMap::new(),
        }
    }
}

/// Where one output's tiles go.
enum Sink {
    Image(ZarrWriter),
    Mask(ZarrWriter),
    Labels(ZarrWriter, Box<LabelStitcher>),
    Table(Table),
}

/// A slide at one level, walked tile by tile.
pub struct Slide {
    client: Client,
    pyramid: Arc<Pyramid>,
    options: SlideOptions,
    halo: usize,
    sinks: BTreeMap<String, Sink>,
    written: BTreeMap<String, PathBuf>,
    tables: BTreeMap<String, Table>,
}

fn io(e: impl std::fmt::Display) -> EngineError {
    EngineError::Io(e.to_string())
}

impl Slide {
    /// `pyramid` walked as `options` say, on `client`'s device.
    pub fn new(client: Client, pyramid: Arc<Pyramid>, options: SlideOptions) -> kitchen_engine::Result<Self> {
        if pyramid.levels.get(options.level).is_none() {
            return Err(io(format!("{} has no level {}", pyramid.name, options.level)));
        }
        if let Some((name, c)) = options.sources.iter().find(|(_, c)| **c >= pyramid.channels.len()) {
            return Err(io(format!("source {name}: no channel {c} (the image has {})", pyramid.channels.len())));
        }
        Ok(Self {
            client,
            pyramid,
            options,
            halo: 0,
            sinks: BTreeMap::new(),
            written: BTreeMap::new(),
            tables: BTreeMap::new(),
        })
    }

    /// The shape walked, `[planes, height, width]`, at the level read.
    pub fn shape(&self) -> Zyx {
        let l = &self.pyramid.levels[self.options.level];
        [l.depth.max(1), l.height, l.width]
    }

    /// The files written, by output name (after [`Domain::finish`]).
    pub fn written(&self) -> &BTreeMap<String, PathBuf> {
        &self.written
    }

    /// The tables made, by output name (after [`Domain::finish`]): an output of type `table`, and
    /// every `labels` output's objects (`<name>.objects`).
    pub fn tables(&self) -> &BTreeMap<String, Table> {
        &self.tables
    }

    /// The piece covering `own` (`[z, y, x]` start and size at the level read) with the context
    /// this slide reads around it: what a preview of the part on screen runs on.
    pub fn piece_for(&self, start: Zyx, size: Zyx, context: Context) -> Piece {
        let shape = self.shape();
        let margin = self.margin(context);
        let mut own = kitchen_engine::Region { start, size };
        for a in 0..3 {
            own.start[a] = own.start[a].min(shape[a].saturating_sub(1));
            own.size[a] = own.size[a].min(shape[a] - own.start[a]).max(1);
        }
        let mut read = own;
        for a in 0..3 {
            let s = own.start[a].saturating_sub(margin.before[a]);
            let e = (own.start[a] + own.size[a] + margin.after[a]).min(shape[a]);
            read.start[a] = s;
            read.size[a] = e - s;
        }
        Piece { index: 0, own, read }
    }

    /// The context read: the engine's (the contract's margins) or the pipeline's halo, whichever
    /// is larger, in y and x; none in z (planes are walked one by one).
    fn margin(&self, context: Context) -> Context {
        let mut m = context;
        for a in 1..3 {
            m.before[a] = m.before[a].max(self.halo);
            m.after[a] = m.after[a].max(self.halo);
        }
        m.before[0] = 0;
        m.after[0] = 0;
        m
    }

    fn block(piece: &Piece) -> Block {
        Block {
            index: piece.index,
            origin: piece.own.start,
            size: piece.own.size,
            read_origin: piece.read.start,
            read_size: piece.read.size,
        }
    }

    fn writer_options(&self, name: &str) -> WriterOptions {
        let l = &self.pyramid.levels[self.options.level];
        let shape = self.shape();
        let tile = self.options.tile.max(1);
        WriterOptions {
            name: format!("{} · {name}", self.pyramid.name),
            channels: vec![name.to_string()],
            shape,
            chunks: [1, tile.min(shape[1]), tile.min(shape[2])],
            pixel_size_um: self.pyramid.pixel_size_um.map(|p| p * l.downsample),
            z_spacing_um: self.pyramid.z_spacing_um.map(|z| z * l.z_downsample),
        }
    }

    fn path(&self, name: &str, ext: &str) -> kitchen_engine::Result<PathBuf> {
        let p = match self.options.paths.get(name) {
            Some(p) => p.clone(),
            None => self
                .options
                .output
                .as_ref()
                .ok_or_else(|| io(format!("output {name}: no folder to write it to")))?
                .join(format!("{name}.{ext}")),
        };
        if p.exists() {
            return Err(io(format!("{} already exists", p.display())));
        }
        Ok(p)
    }

    fn sink(&mut self, name: &str, ty: PortType) -> kitchen_engine::Result<&mut Sink> {
        if !self.sinks.contains_key(name) {
            let tile = self.options.tile.max(1);
            let sink = match ty {
                PortType::Channels | PortType::Volume => {
                    return Err(io(
                        "stacks (channels, volumes) are not written yet: add Z project, Slice or Split channel before the output",
                    ));
                }
                PortType::Image => Sink::Image(
                    ZarrWriter::create::<f32>(self.path(name, "ome.zarr")?, self.writer_options(name)).map_err(io)?,
                ),
                PortType::Mask => Sink::Mask(
                    ZarrWriter::create::<u32>(self.path(name, "ome.zarr")?, self.writer_options(name)).map_err(io)?,
                ),
                PortType::Labels => Sink::Labels(
                    ZarrWriter::create::<u32>(self.path(name, "ome.zarr")?, self.writer_options(name)).map_err(io)?,
                    Box::new(LabelStitcher::new([1, tile, tile], false)),
                ),
                PortType::Table => Sink::Table(Table::new()),
            };
            self.sinks.insert(name.to_string(), sink);
        }
        Ok(self.sinks.get_mut(name).expect("inserted"))
    }

    /// The owned part of the first source's pixels (the intensity measured with stitched labels).
    fn first_source_owned(&self, piece: &Piece) -> kitchen_engine::Result<Option<Vec<f32>>> {
        let Some((name, _)) = self.options.sources.iter().next() else { return Ok(None) };
        let read = self.read(name, &PortType::Image.contract(), piece)?;
        let Value::Image(a) = self.trim(read, &PortType::Image.contract(), piece)? else { return Ok(None) };
        Ok(Some(a.to_host(&self.client)))
    }
}

fn host_u32(client: &Client, a: &DeviceArray<u32>) -> Vec<u32> {
    a.to_host(client)
}

fn put<T: Sample>(w: &ZarrWriter, piece: &Piece, data: &[T]) -> kitchen_engine::Result<()> {
    w.write(0, piece.own.start, piece.own.size, data).map_err(io)
}

impl Domain for Slide {
    type Data = Value;

    fn name(&self) -> &str {
        APP
    }

    fn port_types(&self) -> Vec<Type> {
        PortType::ALL.iter().map(|p| p.contract()).collect()
    }

    fn pieces(&self, _graph: &Graph, context: Context) -> kitchen_engine::Result<Vec<Piece>> {
        let tile = self.options.tile.max(1);
        Ok(kitchen_engine::domain::tiles(self.shape(), [1, tile, tile], self.margin(context)))
    }

    fn read(&self, name: &str, ty: &Type, piece: &Piece) -> kitchen_engine::Result<Value> {
        if PortType::of_contract(ty) != Some(PortType::Image) {
            return Err(io(format!("source {name}: a slide gives images, not {}", ty.as_str())));
        }
        let channel = *self.options.sources.get(name).ok_or_else(|| io(format!("no source {name}")))?;
        let r = piece.read;
        let data = self
            .pyramid
            .read_region_at(self.options.level, channel, r.start[0], r.start[2], r.start[1], r.size[2], r.size[1])
            .map_err(io)?;
        let data = if self.options.normalize {
            let (lo, hi) = self.pyramid.ops_range(channel);
            let span = (hi - lo).abs().max(1e-12);
            data.into_iter().map(|v| (v - lo) / span).collect()
        } else {
            data
        };
        let a = DeviceArray::from_host(&self.client, Shape::new([r.size[1], r.size[2]]), data).map_err(io)?;
        Ok(Value::Image(a))
    }

    fn exchange(&self) -> Option<&dyn kitchen_engine::Exchange<Value>> {
        Some(self)
    }

    fn trim(&self, data: Value, _ty: &Type, piece: &Piece) -> kitchen_engine::Result<Value> {
        let inner = piece.inner();
        let (h, w) = (piece.read.size[1], piece.read.size[2]);
        let widths = [(inner[1].start, h - inner[1].end), (inner[2].start, w - inner[2].end)];
        let whole = widths.iter().all(|&(a, b)| a == 0 && b == 0);
        let crop_f = |a: DeviceArray<f32>| {
            if whole { Ok(a) } else { lucem_ops::intensity::convert::crop(&self.client, &a, &widths).map_err(io) }
        };
        let crop_u = |a: DeviceArray<u32>| {
            if whole { Ok(a) } else { lucem_ops::intensity::convert::crop(&self.client, &a, &widths).map_err(io) }
        };
        let channels = matches!(data, Value::Channels(_));
        Ok(match data {
            Value::Image(a) => Value::Image(crop_f(a)?),
            // Every plane cropped alike
            Value::Channels(a) | Value::Volume(a) if !whole => {
                let mut w3 = vec![(0, 0)];
                w3.extend(widths.iter().copied());
                let c = lucem_ops::intensity::convert::crop(&self.client, &a, &w3).map_err(io)?;
                if channels { Value::Channels(c) } else { Value::Volume(c) }
            }
            v @ (Value::Channels(_) | Value::Volume(_)) => v,
            Value::Mask(a) => Value::Mask(crop_u(a)?),
            Value::Labels(a) => Value::Labels(crop_u(a)?),
            // An object belongs to the piece owning its centroid, so it is counted once
            Value::Table(rows) => Value::Table(
                rows.into_iter()
                    .filter(|r| {
                        r.centroid.len() == 2 && {
                            let (cy, cx) = (r.centroid[0].max(0.0) as usize, r.centroid[1].max(0.0) as usize);
                            inner[1].contains(&cy) && inner[2].contains(&cx)
                        }
                    })
                    .collect(),
            ),
        })
    }

    fn write(&mut self, name: &str, ty: &Type, piece: &Piece, data: Value) -> kitchen_engine::Result<()> {
        let port = PortType::of_contract(ty)
            .ok_or_else(|| io(format!("output {name}: lucem cannot write {}", ty.as_str())))?;
        let client = self.client.clone();
        let intensity = if port == PortType::Labels { self.first_source_owned(piece)? } else { None };
        let sink = self.sink(name, port)?;
        match (sink, data) {
            (Sink::Image(w), Value::Image(a)) => put(w, piece, &a.to_host(&client)),
            (Sink::Mask(w), Value::Mask(a)) => put(w, piece, &host_u32(&client, &a)),
            (Sink::Labels(w, s), Value::Labels(a)) => {
                let ids = s.add(&Slide::block(piece), &host_u32(&client, &a), intensity.as_deref());
                put(w, piece, &ids)
            }
            (Sink::Table(t), Value::Table(rows)) => {
                for r in rows {
                    t.push_row(&[
                        ("z".into(), piece.own.start[0] as f64),
                        ("centroid_y".into(), piece.read.start[1] as f64 + r.centroid[0]),
                        ("centroid_x".into(), piece.read.start[2] as f64 + r.centroid[1]),
                        ("area".into(), r.area as f64),
                        ("eccentricity".into(), r.eccentricity),
                        ("perimeter".into(), r.perimeter),
                        ("mean_intensity".into(), r.mean_intensity),
                        ("min_intensity".into(), r.min_intensity),
                        ("max_intensity".into(), r.max_intensity),
                    ]);
                }
                Ok(())
            }
            _ => Err(io(format!("output {name}: its type changed between pieces"))),
        }
    }

    fn finish(&mut self) -> kitchen_engine::Result<()> {
        let mut tables = BTreeMap::new();
        let mut written = BTreeMap::new();
        for (name, sink) in std::mem::take(&mut self.sinks) {
            match sink {
                Sink::Image(w) => {
                    written.insert(name, w.finish::<f32>().map_err(io)?);
                }
                Sink::Mask(w) => {
                    written.insert(name, w.finish::<u32>().map_err(io)?);
                }
                Sink::Labels(w, s) => {
                    let done = s.finish();
                    w.remap_labels(&done.map).map_err(io)?;
                    written.insert(name.clone(), w.finish::<u32>().map_err(io)?);
                    tables.insert(format!("{name}.objects"), done.table);
                }
                Sink::Table(t) => {
                    if self.options.output.is_some() || self.options.paths.contains_key(&name) {
                        let p = self.path(&name, "csv")?;
                        t.write_csv(&p).map_err(io)?;
                        written.insert(name.clone(), p);
                    }
                    tables.insert(name, t);
                }
            }
        }
        self.written = written;
        self.tables = tables;
        Ok(())
    }
}

impl ImageDomain for Slide {
    fn client(&self) -> &Client {
        &self.client
    }

    fn downsample(&self) -> f64 {
        self.pyramid.levels[self.options.level].downsample
    }

    fn set_halo(&mut self, halo: usize) {
        self.halo = halo;
    }
}

/// Where a run's outputs go when none is given: `<image folder>/<image name>.lucem/`.
pub fn default_output(pyramid: &Pyramid) -> Option<PathBuf> {
    pyramid.path.as_deref().map(|p: &Path| p.with_extension("lucem"))
}
