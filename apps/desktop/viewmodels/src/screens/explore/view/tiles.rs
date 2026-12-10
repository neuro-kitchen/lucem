//! Display tiles of a multiscale image, made on worker threads.
//!
//! The viewer asks for the tiles it can see ([`TileService::request`]), nearest the centre first;
//! a new request replaces every tile still waiting (so a pan or zoom never waits behind tiles that
//! went off screen). A worker reads each visible channel's raw tile (kept in a byte-budgeted LRU
//! cache, so a display change does not read the disk again), blends the channels in their colours
//! and windows ([`composite_bgra`]) and sends the finished image back on a channel.
//!
//! Each request carries a revision (`rev`): the viewer keeps a tile until a newer revision of it
//! arrives, so the screen never goes blank while it refines.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, Weak};
use std::thread;

use gpui_kit::RenderImage;
use image::{Frame, ImageBuffer, Rgba};
use lucem::io::Pyramid;
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

use super::tonemap::ColormapLut;

/// How one channel is drawn.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ChannelDisplay {
    pub visible: bool,
    /// Linear RGB, 0–1.
    pub color: [f32; 3],
    /// Raw values mapped to black and to full colour.
    pub min: f32,
    pub max: f32,
    /// Display gamma (1 = linear).
    pub gamma: f32,
}

impl ChannelDisplay {
    pub fn new(color: [u8; 3], window: (f32, f32)) -> Self {
        Self {
            visible: true,
            color: [color[0] as f32 / 255.0, color[1] as f32 / 255.0, color[2] as f32 / 255.0],
            min: window.0,
            max: window.1,
            gamma: 1.0,
        }
    }
}

/// A display tile: `(level, z, tx, ty)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct TileKey {
    pub level: usize,
    /// Plane along z at that level (0 for a 2D image).
    pub z: usize,
    pub tx: usize,
    pub ty: usize,
}

/// A finished display tile.
#[derive(Clone)]
pub struct TileImage {
    pub key: TileKey,
    pub rev: u64,
    pub width: usize,
    pub height: usize,
    pub image: Arc<RenderImage>,
}

/// What came back for a key.
pub enum TileResult {
    Ready(TileImage),
    Failed(TileKey, String),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct RawKey {
    level: usize,
    z: usize,
    channel: usize,
    tx: usize,
    ty: usize,
}

/// A raw tile: its values, width, height and when it was last used.
type RawEntry = (Arc<Vec<f32>>, usize, usize, u64);

/// Raw tiles by key, least recently used dropped first once over `budget` bytes.
struct RawCache {
    map: HashMap<RawKey, RawEntry>,
    bytes: usize,
    budget: usize,
    clock: u64,
}

impl RawCache {
    fn get(&mut self, k: &RawKey) -> Option<(Arc<Vec<f32>>, usize, usize)> {
        self.clock += 1;
        let clock = self.clock;
        self.map.get_mut(k).map(|e| {
            e.3 = clock;
            (e.0.clone(), e.1, e.2)
        })
    }

    fn put(&mut self, k: RawKey, data: Arc<Vec<f32>>, w: usize, h: usize) {
        self.clock += 1;
        self.bytes += data.len() * 4;
        if let Some(old) = self.map.insert(k, (data, w, h, self.clock)) {
            self.bytes -= old.0.len() * 4;
        }
        while self.bytes > self.budget && self.map.len() > 1 {
            let Some((&oldest, _)) = self.map.iter().min_by_key(|(_, e)| e.3) else { break };
            if let Some(e) = self.map.remove(&oldest) {
                self.bytes -= e.0.len() * 4;
            }
        }
    }
}

/// Locks `m` without ever calling `Atomics.wait` on the `wasm32` browser main thread.
/// On native builds (and inside Web Workers on `wasm32`, or when uncontended), this acquires the
/// lock immediately; on `wasm32` if a background worker holds the lock for a few microseconds, we
/// spin with `try_lock` so the browser main thread never throws
/// `RuntimeError: Atomics.wait cannot be called in this context`.
#[inline]
fn lock_main_safe<T>(
    m: &Mutex<T>,
) -> Result<std::sync::MutexGuard<'_, T>, std::sync::PoisonError<std::sync::MutexGuard<'_, T>>> {
    #[cfg(not(target_family = "wasm"))]
    {
        m.lock()
    }
    #[cfg(target_family = "wasm")]
    {
        loop {
            match m.try_lock() {
                Ok(g) => return Ok(g),
                Err(std::sync::TryLockError::Poisoned(p)) => return Err(p),
                Err(std::sync::TryLockError::WouldBlock) => core::hint::spin_loop(),
            }
        }
    }
}

/// The raw cache of a pyramid, shared by every service of it: views of the same image read a
/// tile from disk once and share one memory budget.
fn shared_raw_cache(pyramid: &Arc<Pyramid>) -> Arc<Mutex<RawCache>> {
    type Caches = Vec<(Weak<Pyramid>, Weak<Mutex<RawCache>>)>;
    static CACHES: Mutex<Caches> = Mutex::new(Vec::new());
    let new = || Arc::new(Mutex::new(RawCache { map: HashMap::new(), bytes: 0, budget: RAW_BUDGET, clock: 0 }));
    let Ok(mut caches) = lock_main_safe(&CACHES) else { return new() };
    caches.retain(|(p, c)| p.strong_count() > 0 && c.strong_count() > 0);
    if let Some(c) = caches
        .iter()
        .find(|(p, _)| p.upgrade().is_some_and(|p| Arc::ptr_eq(&p, pyramid)))
        .and_then(|(_, c)| c.upgrade())
    {
        return c;
    }
    let c = new();
    caches.push((Arc::downgrade(pyramid), Arc::downgrade(&c)));
    c
}

struct Request {
    rev: u64,
    displays: Arc<Vec<ChannelDisplay>>,
    keys: VecDeque<TileKey>,
}

struct Shared {
    pyramid: Arc<Pyramid>,
    queue: Mutex<Option<Request>>,
    ready: Condvar,
    raw: Arc<Mutex<RawCache>>,
    closed: Mutex<bool>,
}

/// Worker threads making display tiles of one pyramid.
pub struct TileService {
    shared: Arc<Shared>,
}

/// Default budget of the raw tile cache (bytes).
pub const RAW_BUDGET: usize = 768 * 1024 * 1024;

impl TileService {
    /// Starts `threads` workers; finished tiles arrive on the returned receiver.
    pub fn new(pyramid: Arc<Pyramid>, threads: usize) -> (Self, kitchen_threads::channel::Receiver<TileResult>) {
        // No lock on either side: the page's main thread receives, and it may never wait on one
        let (tx, rx) = kitchen_threads::channel::unbounded();
        let raw = shared_raw_cache(&pyramid);
        let shared = Arc::new(Shared {
            pyramid,
            queue: Mutex::new(None),
            ready: Condvar::new(),
            raw,
            closed: Mutex::new(false),
        });
        for i in 0..threads.max(1) {
            let (shared, tx) = (shared.clone(), tx.clone());
            #[cfg(not(target_family = "wasm"))]
            thread::Builder::new()
                .name(format!("lucem-tiles-{i}"))
                .spawn(move || worker(shared, tx))
                .expect("failed to spawn a tile worker");
            // A page's workers: where the tiles wait for the server and are coloured
            #[cfg(target_family = "wasm")]
            wasm_thread::Builder::new()
                .name(format!("lucem-tiles-{i}"))
                .spawn(move || worker(shared, tx))
                .expect("failed to start a tile worker");
        }
        (Self { shared }, rx)
    }

    /// Threads a viewer uses by default (leaves a core for the UI).
    pub fn default_threads() -> usize {
        thread::available_parallelism().map(|n| n.get()).unwrap_or(4).saturating_sub(1).clamp(1, 8)
    }

    pub fn pyramid(&self) -> &Arc<Pyramid> {
        &self.shared.pyramid
    }

    /// Replaces the waiting tiles with `keys` (made in this order) at revision `rev`.
    pub fn request(&self, rev: u64, displays: Arc<Vec<ChannelDisplay>>, keys: Vec<TileKey>) {
        let mut q = lock_main_safe(&self.shared.queue).expect("tile queue");
        *q = Some(Request { rev, displays, keys: keys.into() });
        self.shared.ready.notify_all();
    }

    /// Raw values of every channel at pixel `(x, y)` of plane `z` of `level`, from tiles already
    /// read (`None` where the tile is not in the cache; never reads the disk).
    pub fn sample(&self, level: usize, z: usize, x: usize, y: usize) -> Vec<Option<f32>> {
        let py = &self.shared.pyramid;
        let Some(l) = py.levels.get(level) else { return Vec::new() };
        if x >= l.width || y >= l.height {
            return vec![None; py.channels.len()];
        }
        let (tx, ty) = (x / l.tile_w, y / l.tile_h);
        // Never block the browser main thread on `Atomics.wait` if a tile worker is inserting.
        let Ok(mut raw) = self.shared.raw.try_lock() else { return vec![None; py.channels.len()] };
        (0..py.channels.len())
            .map(|c| {
                raw.get(&RawKey { level, z, channel: c, tx, ty })
                    .and_then(|(d, w, _)| d.get((y - ty * l.tile_h) * w + (x - tx * l.tile_w)).copied())
            })
            .collect()
    }

    /// A region of plane `z` of one channel at `level` (that level's pixels, clipped), from the
    /// raw cache; tiles not cached yet are read and kept.
    #[allow(clippy::too_many_arguments)]
    pub fn read_region(
        &self,
        level: usize,
        z: usize,
        channel: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Result<Vec<f32>, String> {
        read_region(&self.shared.pyramid, &self.shared.raw, level, z, channel, x0, y0, w, h)
    }

    /// Non-blocking cache-only read of a region at `level`: reads strictly from the raw tile cache
    /// (falling back to any cached coarser level via nearest-neighbor when a tile at `level` isn't
    /// cached yet). Never performs disk or network I/O, so it is safe on the UI thread (including
    /// `wasm32`) for interactive tools like Magic Wand.
    #[allow(clippy::too_many_arguments)]
    pub fn read_region_cached(
        &self,
        level: usize,
        z: usize,
        channel: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Option<Vec<f32>> {
        let py = &self.shared.pyramid;
        let l = py.levels.get(level)?;
        let (x1, y1) = ((x0 + w).min(l.width), (y0 + h).min(l.height));
        if x0 >= x1 || y0 >= y1 || w == 0 || h == 0 {
            return None;
        }
        let mut out = vec![0.0f32; w * h];
        let mut any_hit = false;
        let Ok(mut raw) = lock_main_safe(&self.shared.raw) else { return None };
        for ty in y0 / l.tile_h..=(y1 - 1) / l.tile_h {
            for tx in x0 / l.tile_w..=(x1 - 1) / l.tile_w {
                let rk = RawKey { level, z, channel, tx, ty };
                let (ox, oy) = (tx * l.tile_w, ty * l.tile_h);
                if let Some((data, tw, th)) = raw.get(&rk) {
                    any_hit = true;
                    let (ax0, ax1) = (x0.max(ox), x1.min(ox + tw));
                    let (ay0, ay1) = (y0.max(oy), y1.min(oy + th));
                    for y in ay0..ay1 {
                        let src = (y - oy) * tw + (ax0 - ox);
                        let dst = (y - y0) * w + (ax0 - x0);
                        out[dst..dst + (ax1 - ax0)].copy_from_slice(&data[src..src + (ax1 - ax0)]);
                    }
                    continue;
                }
                // Fallback: nearest cached coarser level covering this tile's region
                let (ax0, ax1) = (x0.max(ox), x1.min(ox + l.tile_w));
                let (ay0, ay1) = (y0.max(oy), y1.min(oy + l.tile_h));
                for (cl, cl_info) in py.levels.iter().enumerate().skip(level + 1) {
                    let ratio = cl_info.downsample / l.downsample;
                    if ratio <= 0.0 {
                        continue;
                    }
                    let cz = ((z as f64 * l.z_downsample / cl_info.z_downsample) as usize)
                        .min(cl_info.depth.saturating_sub(1));
                    let ctx = ((ax0 as f64 / ratio) as usize) / cl_info.tile_w;
                    let cty = ((ay0 as f64 / ratio) as usize) / cl_info.tile_h;
                    let ck = RawKey { level: cl, z: cz, channel, tx: ctx, ty: cty };
                    if let Some((cdata, ctw, cth)) = raw.get(&ck) {
                        any_hit = true;
                        let (cox, coy) = (ctx * cl_info.tile_w, cty * cl_info.tile_h);
                        for y in ay0..ay1 {
                            let cy = ((y as f64 / ratio) as usize).saturating_sub(coy).min(cth.saturating_sub(1));
                            let dst_row = (y - y0) * w;
                            for x in ax0..ax1 {
                                let cx = ((x as f64 / ratio) as usize).saturating_sub(cox).min(ctw.saturating_sub(1));
                                out[dst_row + (x - x0)] = cdata[cy * ctw + cx];
                            }
                        }
                        break;
                    }
                }
            }
        }
        any_hit.then_some(out)
    }

    /// A handle that reads regions through this service's raw cache from any thread (it does not
    /// keep the workers alive).
    pub fn region_reader(&self) -> RegionReader {
        RegionReader { pyramid: self.shared.pyramid.clone(), raw: self.shared.raw.clone() }
    }

    /// Bytes held by the raw tile cache.
    pub fn cached_bytes(&self) -> usize {
        self.shared.raw.try_lock().map(|r| r.bytes).unwrap_or(0)
    }
}

/// Reads regions of a pyramid through its shared raw cache, from any thread.
#[derive(Clone)]
pub struct RegionReader {
    pyramid: Arc<Pyramid>,
    raw: Arc<Mutex<RawCache>>,
}

impl RegionReader {
    /// As [`TileService::read_region`].
    #[allow(clippy::too_many_arguments)]
    pub fn read_region(
        &self,
        level: usize,
        z: usize,
        channel: usize,
        x0: usize,
        y0: usize,
        w: usize,
        h: usize,
    ) -> Result<Vec<f32>, String> {
        read_region(&self.pyramid, &self.raw, level, z, channel, x0, y0, w, h)
    }

    pub fn pyramid(&self) -> &Arc<Pyramid> {
        &self.pyramid
    }
}

#[allow(clippy::too_many_arguments)]
fn read_region(
    py: &Arc<Pyramid>,
    raw: &Mutex<RawCache>,
    level: usize,
    z: usize,
    channel: usize,
    x0: usize,
    y0: usize,
    w: usize,
    h: usize,
) -> Result<Vec<f32>, String> {
    let l = py.levels.get(level).ok_or_else(|| format!("no level {level}"))?.clone();
    let mut out = vec![0.0f32; w * h];
    let (x1, y1) = ((x0 + w).min(l.width), (y0 + h).min(l.height));
    if x0 >= x1 || y0 >= y1 {
        return Ok(out);
    }
    for ty in y0 / l.tile_h..=(y1 - 1) / l.tile_h {
        for tx in x0 / l.tile_w..=(x1 - 1) / l.tile_w {
            let rk = RawKey { level, z, channel, tx, ty };
            let hit = raw.lock().map_err(|e| e.to_string())?.get(&rk);
            let (data, tw, th) = match hit {
                Some(t) => t,
                None => {
                    let t = py.read_tile_at(level, channel, z, tx, ty).map_err(|e| e.to_string())?;
                    let d = Arc::new(t.data);
                    raw.lock().map_err(|e| e.to_string())?.put(rk, d.clone(), t.width, t.height);
                    (d, t.width, t.height)
                }
            };
            let (ox, oy) = (tx * l.tile_w, ty * l.tile_h);
            let (ax0, ax1) = (x0.max(ox), x1.min(ox + tw));
            let (ay0, ay1) = (y0.max(oy), y1.min(oy + th));
            for y in ay0..ay1 {
                let src = (y - oy) * tw + (ax0 - ox);
                let dst = (y - y0) * w + (ax0 - x0);
                out[dst..dst + (ax1 - ax0)].copy_from_slice(&data[src..src + (ax1 - ax0)]);
            }
        }
    }
    Ok(out)
}

impl Drop for TileService {
    fn drop(&mut self) {
        if let Ok(mut c) = lock_main_safe(&self.shared.closed) {
            *c = true;
        }
        self.shared.ready.notify_all();
    }
}

fn worker(shared: Arc<Shared>, tx: kitchen_threads::channel::Sender<TileResult>) {
    loop {
        let job = {
            let mut q = shared.queue.lock().expect("tile queue");
            loop {
                if *shared.closed.lock().expect("closed flag") {
                    return;
                }
                if let Some(r) = q.as_mut()
                    && let Some(k) = r.keys.pop_front()
                {
                    break (k, r.rev, r.displays.clone());
                }
                q = shared.ready.wait(q).expect("tile queue");
            }
        };
        let (key, rev, displays) = job;
        let result = match make_tile(&shared, key, &displays) {
            Ok((w, h, bgra)) => {
                TileResult::Ready(TileImage { key, rev, width: w, height: h, image: bgra_image(w, h, bgra) })
            }
            Err(e) => TileResult::Failed(key, e),
        };
        // Unbounded: never waits (send_blocking does not exist in a browser build)
        if tx.try_send(result).is_err() {
            return;
        }
    }
}

fn make_tile(shared: &Shared, key: TileKey, displays: &[ChannelDisplay]) -> Result<(usize, usize, Vec<u8>), String> {
    let _span = tracing::trace_span!("tile", level = key.level, tx = key.tx, ty = key.ty).entered();
    let py = &shared.pyramid;
    let mut planes: Vec<(Arc<Vec<f32>>, ChannelDisplay)> = Vec::new();
    let (mut w, mut h) = (0, 0);
    for (c, d) in displays.iter().enumerate().take(py.channels.len()) {
        if !d.visible {
            continue;
        }
        let rk = RawKey { level: key.level, z: key.z, channel: c, tx: key.tx, ty: key.ty };
        let cached = shared.raw.lock().map_err(|e| e.to_string())?.get(&rk);
        let (data, tw, th) = match cached {
            Some(hit) => hit,
            None => {
                let t = py.read_tile_at(key.level, c, key.z, key.tx, key.ty).map_err(|e| e.to_string())?;
                let data = Arc::new(t.data);
                shared.raw.lock().map_err(|e| e.to_string())?.put(rk, data.clone(), t.width, t.height);
                (data, t.width, t.height)
            }
        };
        (w, h) = (tw, th);
        planes.push((data, *d));
    }
    if planes.is_empty() {
        let l = &py.levels[key.level];
        w = (l.width - key.tx * l.tile_w).min(l.tile_w);
        h = (l.height - key.ty * l.tile_h).min(l.tile_h);
    }
    let refs: Vec<(&[f32], ChannelDisplay)> = planes.iter().map(|(d, c)| (d.as_slice(), *c)).collect();
    let _colour = tracing::trace_span!("tile.colour").entered();
    Ok((w, h, composite_bgra(&refs, w * h)))
}

/// Size of the per-channel transfer table.
const LUT: usize = 1024;

/// Blends channels additively in their colours: each raw value goes through its window and
/// gamma to 0–1, times its colour. BGRA8, opaque.
pub fn composite_bgra(planes: &[(&[f32], ChannelDisplay)], n: usize) -> Vec<u8> {
    let mut acc = vec![[0.0f32; 3]; n];
    for (data, d) in planes {
        let span = (d.max - d.min).abs().max(1e-12);
        let inv_gamma = 1.0 / d.gamma.max(0.05);
        let table: Vec<f32> = (0..LUT).map(|i| (i as f32 / (LUT - 1) as f32).powf(inv_gamma)).collect();
        let scale = (LUT - 1) as f32 / span;
        for (a, &v) in acc.iter_mut().zip(data.iter()) {
            let i = ((v - d.min) * scale).clamp(0.0, (LUT - 1) as f32).round() as usize;
            let t = table[i];
            a[0] += d.color[0] * t;
            a[1] += d.color[1] * t;
            a[2] += d.color[2] * t;
        }
    }
    let mut out = vec![0u8; n * 4];
    for (px, a) in out.as_chunks_mut::<4>().0.iter_mut().zip(acc.iter()) {
        px[0] = (a[2].min(1.0) * 255.0).round() as u8;
        px[1] = (a[1].min(1.0) * 255.0).round() as u8;
        px[2] = (a[0].min(1.0) * 255.0).round() as u8;
        px[3] = 255;
    }
    out
}

/// How a pipeline result is drawn over the image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LayerStyle {
    /// Intensities through a window and a colour map, at `alpha`.
    Intensity { min: f32, max: f32, lut: ColormapLut, alpha: f32 },
    /// Non-zero pixels in one colour.
    Mask { color: [u8; 3], alpha: f32 },
    /// Each label in its own colour, 0 clear.
    Labels { alpha: f32 },
}

/// A result layer as an image (BGRA8, straight alpha).
pub fn render_layer(values: &[f32], width: usize, height: usize, style: LayerStyle) -> Arc<RenderImage> {
    let n = width * height;
    let mut out = vec![0u8; n * 4];
    match style {
        LayerStyle::Intensity { min, max, lut, alpha } => {
            let span = (max - min).abs().max(1e-12);
            let a = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
            for (px, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                let [r, g, b] = lut.sample_rgb(((v - min) / span).clamp(0.0, 1.0));
                px.copy_from_slice(&[b, g, r, a]);
            }
        }
        LayerStyle::Mask { color, alpha } => {
            let a = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
            for (px, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                if v != 0.0 {
                    px.copy_from_slice(&[color[2], color[1], color[0], a]);
                }
            }
        }
        LayerStyle::Labels { alpha } => {
            let a = (alpha.clamp(0.0, 1.0) * 255.0) as u8;
            for (px, &v) in out.as_chunks_mut::<4>().0.iter_mut().zip(values.iter()) {
                let id = v as u32;
                if id != 0 {
                    let [r, g, b] = label_color(id);
                    px.copy_from_slice(&[b, g, r, a]);
                }
            }
        }
    }
    bgra_image(width, height, out)
}

/// A bright, distinct colour per label id.
pub fn label_color(id: u32) -> [u8; 3] {
    let h = (id.wrapping_mul(2_654_435_761) >> 8) as f32 / (1u32 << 24) as f32;
    let (r, g, b) = hsv(h, 0.75, 1.0);
    [(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8]
}

fn hsv(h: f32, s: f32, v: f32) -> (f32, f32, f32) {
    let i = (h * 6.0).floor();
    let f = h * 6.0 - i;
    let (p, q, t) = (v * (1.0 - s), v * (1.0 - f * s), v * (1.0 - (1.0 - f) * s));
    match i as i32 % 6 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    }
}

/// Wraps BGRA8 bytes as a GPUI image.
pub fn bgra_image(width: usize, height: usize, bgra: Vec<u8>) -> Arc<RenderImage> {
    let (w, h) = (width.max(1) as u32, height.max(1) as u32);
    let buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(w, h, bgra).unwrap_or_else(|| ImageBuffer::from_pixel(1, 1, Rgba([0, 0, 0, 0])));
    Arc::new(RenderImage::new(SmallVec::from_elem(Frame::new(buf), 1)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn services_of_one_pyramid_share_their_raw_cache() {
        let py = Arc::new(lucem::io::sample_volume(64, 1).unwrap());
        let (a, _ra) = TileService::new(py.clone(), 1);
        let (b, _rb) = TileService::new(py.clone(), 1);
        assert!(Arc::ptr_eq(&a.shared.raw, &b.shared.raw));
        let other = Arc::new(lucem::io::sample_volume(64, 1).unwrap());
        let (c, _rc) = TileService::new(other, 1);
        assert!(!Arc::ptr_eq(&a.shared.raw, &c.shared.raw));
    }

    #[test]
    fn two_channels_blend_in_their_colours() {
        let a = [0.0f32, 100.0];
        let b = [100.0f32, 0.0];
        let red = ChannelDisplay::new([255, 0, 0], (0.0, 100.0));
        let blue = ChannelDisplay::new([0, 0, 255], (0.0, 100.0));
        let out = composite_bgra(&[(&a, red), (&b, blue)], 2);
        assert_eq!(&out[0..4], &[255, 0, 0, 255], "pixel 0: blue only (BGRA)");
        assert_eq!(&out[4..8], &[0, 0, 255, 255], "pixel 1: red only");
    }

    #[test]
    fn a_service_makes_the_tiles_it_is_asked_for() {
        let img = lucem::io::generate_phantom(lucem::io::PhantomKind::SiemensStarTarget, 700, 600);
        let py = Arc::new(Pyramid::from_loaded(img));
        let displays = Arc::new(py.channels.iter().map(|c| ChannelDisplay::new(c.color, c.window)).collect::<Vec<_>>());
        let (svc, mut rx) = TileService::new(py, 2);
        let keys = vec![TileKey { level: 0, z: 0, tx: 0, ty: 0 }, TileKey { level: 0, z: 0, tx: 1, ty: 1 }];
        svc.request(1, displays, keys);
        let mut got = 0;
        while got < 2 {
            // The workers' tiles, waited for here (a test thread may wait)
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            let next = loop {
                if let Some(r) = rx.try_recv() {
                    break r;
                }
                assert!(std::time::Instant::now() < deadline, "no tile within 30 s");
                std::thread::sleep(std::time::Duration::from_millis(1));
            };
            match next {
                TileResult::Ready(t) => {
                    assert_eq!(t.rev, 1);
                    got += 1;
                }
                TileResult::Failed(_, e) => panic!("{e}"),
            }
        }
    }
}
