//! The image canvas: the shown image drawn from its pyramid, tile by tile, with the pipeline's
//! results, the annotations, the tools at work, rulers, a scale bar and a readout.
//!
//! - **Tiles.** Each frame asks the tile service for the tiles it can see at the level the zoom
//!   needs (sharp on this display), nearest the centre first, and for the coarsest level whole (a
//!   few tiles), so something is always on screen: coarser tiles are drawn first and the finer
//!   ones cover them as they arrive. A display change (a channel's colour or window) bumps a
//!   revision; old tiles stay until their new version replaces them. Tiles far away are dropped
//!   (and their textures freed) past [`TILE_CAP`].
//! - **Camera.** `zoom` is screen px per level-0 px, `center` the level-0 point at the middle.
//!   The wheel zooms at the pointer; a two-finger swipe, Space+drag, the middle button or the
//!   Hand tool move the image.
//! - **Tools** turn pointer input into commands (an annotation added, moved, deleted), so every
//!   stroke is undoable and saved.

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;
use std::time::Duration;

use crate::view::{ChannelDisplay, TileImage, TileKey, TileResult, TileService};
use gpui_kit::component::{h_flex, v_flex};
use gpui_kit::prelude::FluentBuilder as _;
use gpui_kit::{
    App, AppContext as _, Bounds, Context, Corners, CursorStyle, Entity, FocusHandle, Hsla, InteractiveElement as _,
    IntoElement, KeyDownEvent, KeyUpEvent, MouseButton, MouseDownEvent, MouseMoveEvent, MouseUpEvent,
    ParentElement as _, PathBuilder, Pixels, Render, RenderImage, ScrollDelta, ScrollEvent,
    StatefulInteractiveElement as _, Styled as _, Subscription, Task, Window, canvas, div, fill, point, px, size,
};
use lucem::io::Pyramid;

use crate::data::results::ResultRequest;
use crate::data::store::{AppEvent, Store};
use crate::domain::annotation::{Annotation, Shape};
use crate::domain::command::Command;
use crate::domain::geometry;
use crate::domain::project::ChannelDoc;
use crate::ui::theme::{self, color};
use crate::ui::widgets::format_length;
use lucem_app_viewmodels::ui::tool::{Overlays, Tool};

/// Most display tiles kept.
const TILE_CAP: usize = 384;
/// New tile textures uploaded per frame at most: a burst of tiles (a zoom, a contrast change)
/// spreads over a few frames instead of stalling one (games' per-frame upload budget).
const UPLOADS_PER_FRAME: usize = 24;
/// After a display change (a window or colour being dragged), how long the canvas asks for one
/// level coarser first, so the new look is on screen at once; the sharp level follows.
const SETTLE: std::time::Duration = std::time::Duration::from_millis(150);
const MIN_ZOOM: f64 = 1.0 / 512.0;
const MAX_ZOOM: f64 = 64.0;

/// What was clicked for the segmentation model (level-0 px).
#[derive(Debug, Clone, Copy)]
enum SamPrompt {
    /// A point on the object (`true`) or off it.
    Point([f64; 2], bool),
    /// A box around it.
    Box([f64; 2], [f64; 2]),
}

/// Which edge, corner, or endpoint of a box/ellipse/ruler is being dragged to resize it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResizeHandle {
    North,
    South,
    East,
    West,
    NorthWest,
    NorthEast,
    SouthWest,
    SouthEast,
    LineStart,
    LineEnd,
}

/// What the pointer is doing.
#[derive(Debug, Clone)]
enum Gesture {
    Pan {
        mouse: (f32, f32),
        center: (f64, f64),
    },
    /// Rectangle, ellipse or ruler from `a` to `b` (level-0 px).
    Drag {
        tool: Tool,
        a: [f64; 2],
        b: [f64; 2],
    },
    /// Lasso, brush or eraser path.
    Path {
        tool: Tool,
        points: Vec<[f64; 2]>,
        radius: f64,
    },
    /// Moving the selected annotations.
    Move {
        start: [f64; 2],
        now: [f64; 2],
        moved: bool,
    },
    /// Resizing a selected rectangle, ellipse, or ruler line by an edge, corner, or endpoint.
    Resize {
        id: String,
        handle: ResizeHandle,
        orig: Shape,
        current: Shape,
    },
    /// Dragging the vertical split-screen compare curtain.
    Curtain,
    /// The wand painting: a mask grown from each stamp over similar pixels.
    Wand(Box<Wand>),
}

struct Viewer {
    image: String,
    pyramid: Arc<Pyramid>,
    service: TileService,
    tiles: HashMap<TileKey, TileImage>,
    failed: HashSet<TileKey>,
    rev: u64,
    displays: Arc<Vec<ChannelDisplay>>,
    display_docs: Vec<ChannelDoc>,
    requested: Vec<TileKey>,
    requested_rev: u64,
    /// When a run of display changes (a slider dragged) last moved: while it is recent, coarse tiles
    /// of the new look first. A single change (a channel turned on, a step added) is not a run: the
    /// sharp tiles stay until the new ones come, so nothing flickers.
    display_changed: Option<web_time::Instant>,
    /// When the display last changed at all (two changes within [`SETTLE`] make a run).
    last_display_change: Option<web_time::Instant>,
    /// When the image opened, until its first tile is shown (`LUCEM_PREVIEW_TIMING` prints the gap).
    opened: Option<web_time::Instant>,
    /// Finished tiles not uploaded yet (at most [`UPLOADS_PER_FRAME`] a frame).
    pending: std::collections::VecDeque<TileResult>,
    _pump: Task<()>,
}

pub struct ImageCanvas {
    store: Entity<Store>,
    pub focus: FocusHandle,
    viewer: Option<Viewer>,
    pub zoom: f64,
    pub center: (f64, f64),
    /// The plane shown, level-0 planes (0 for a 2D image): the z of the store's 3D cursor.
    pub z: usize,
    /// Screen px on the left covered by the floating tool bar (Fit leaves them free).
    pub inset_left: f32,
    fit_pending: bool,
    /// The plane's bounds in the window (set while painting).
    bounds: Rc<Cell<Bounds<Pixels>>>,
    scale: f32,
    gesture: Option<Gesture>,
    /// Corners of the polygon being drawn.
    polygon: Vec<[f64; 2]>,
    /// Pointer, plane-local px.
    mouse: Option<(f32, f32)>,
    space: bool,
    /// Textures to free at the next paint.
    drops: Vec<Arc<RenderImage>>,
    /// The pending result refresh (replaced by each camera move: one timer, not one per move).
    refresh: Option<Task<()>>,
    /// The Threshold tool's live mask over the view, and what it was made for.
    threshold: Option<([f64; 4], Arc<RenderImage>)>,
    threshold_for: String,
    threshold_task: Option<Task<()>>,
    /// Brush and eraser strokes of the shown plane as one raster per class, so overlapping parts
    /// of a stroke are not drawn twice (translucent paths double their alpha where they overlap,
    /// and their joins spike at sharp turns).
    paint: Option<PaintLayer>,
    paint_want: String,
    paint_task: Option<Task<()>>,
    /// Histology cells of the shown image as a raster (nuclei filled, cell outlines).
    cells: Option<PaintLayer>,
    cells_want: String,
    cells_task: Option<Task<()>>,
    /// The stroke being painted, as a raster.
    /// The live stroke as drawn: one image per tile of its raster.
    live: Vec<([f64; 4], Arc<RenderImage>)>,
    /// Its raster kept between moves (each move stamps the new segment only).
    live_stroke: Option<LiveStroke>,
    /// Outlines of selected brush strokes (traced from their paint), by id and version.
    outlines: std::cell::RefCell<HashMap<String, Vec<Vec<[f64; 2]>>>>,
    /// The last region whose raw tiles were read for channels drawn from results
    /// (`level, x0, y0, w, h, plane, channels`), so the readout, probe and wand have their values.
    #[allow(clippy::type_complexity)]
    prefetched: Option<(usize, usize, usize, usize, usize, usize, Vec<usize>)>,
    /// An image shown whatever is selected (`None`: the selected image).
    pub pinned: Option<String>,
    /// Only this channel is drawn (a cell of the Channels view).
    pub channel: Option<usize>,
    /// No plane strip, footer or scale bar (a cell of a grid).
    pub compact: bool,
    /// Its own footer (position, values, level, zoom); off in Explore, whose bottom bar shows the
    /// focused view's.
    pub footer: bool,
    /// This view's own overlays; `None`: the shared ones (the tool state's).
    pub overlays: Option<Overlays>,
    /// Asks for the pipeline's results when its camera moves (the focused view does; the others
    /// draw what it gets).
    pub results_source: bool,
    /// Threads reading its tiles.
    pub threads: usize,
    /// The camera is being set from a linked view: not sent back.
    syncing: bool,
    /// Vertical split-screen compare curtain position (0.0..1.0 of canvas width) when active.
    curtain: Option<f32>,
    _subs: Vec<Subscription>,
}

/// What the bottom bar shows of a view.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CanvasStatus {
    /// The pointer's position (µm when the pixel size is known) and the values under it.
    pub position: Option<String>,
    pub values: Option<String>,
    /// The pyramid level drawn and its downsample.
    pub level: Option<String>,
    pub zoom: f64,
    pub cached_mb: usize,
}

/// What a canvas tells the views linked to it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CanvasEvent {
    /// Its camera moved: screen px per level-0 px, and the level-0 point at the middle.
    Camera { zoom: f64, center: (f64, f64) },
}

impl gpui_kit::EventEmitter<CanvasEvent> for ImageCanvas {}

impl ImageCanvas {
    pub fn new(store: Entity<Store>, cx: &mut Context<Self>) -> Self {
        let subs = vec![cx.subscribe(&store, |this, _, e: &AppEvent, cx| {
            match e {
                AppEvent::ImageReady(_) => this.fit_pending = true,
                AppEvent::Cursor => {
                    let s = this.store.read(cx);
                    let z = this.viewer.as_ref().and_then(|v| s.cursor_of(&v.image)).map_or(0, |c| c[0]);
                    if z != this.z && this.viewer.is_some() {
                        this.z = z;
                        this.camera_changed(cx);
                    }
                }
                AppEvent::Document(crate::domain::command::Changed::Images) => {
                    this.fit_pending =
                        this.viewer.as_ref().map(|v| v.image.clone()) != this.image_id(this.store.read(cx))
                }
                _ => {}
            }
            cx.notify();
        })];
        Self {
            store,
            focus: cx.focus_handle(),
            viewer: None,
            zoom: 1.0,
            center: (0.0, 0.0),
            z: 0,
            inset_left: 0.0,
            fit_pending: true,
            bounds: Rc::new(Cell::new(Bounds::default())),
            scale: 1.0,
            gesture: None,
            polygon: Vec::new(),
            mouse: None,
            space: false,
            drops: Vec::new(),
            refresh: None,
            threshold: None,
            threshold_for: String::new(),
            threshold_task: None,
            paint: None,
            cells: None,
            cells_want: String::new(),
            cells_task: None,
            paint_want: String::new(),
            paint_task: None,
            live: Vec::new(),
            live_stroke: None,
            outlines: Default::default(),
            prefetched: None,
            pinned: None,
            channel: None,
            compact: false,
            footer: true,
            overlays: None,
            results_source: true,
            threads: TileService::default_threads(),
            syncing: false,
            curtain: None,
            _subs: subs,
        }
    }

    // ------------------------------------------------------------------------
    // Camera
    // ------------------------------------------------------------------------

    /// The image it shows: the pinned one while it is in the project, else the selected one.
    pub fn image_id(&self, s: &Store) -> Option<String> {
        self.pinned.clone().filter(|p| s.doc.image(p).is_some()).or_else(|| s.doc.active_image.clone())
    }

    /// The pointer's position and values, the level and the zoom (for the bottom bar).
    /// Changes an overlay: this view's own when it has them, else the shared ones.
    pub fn toggle_overlay(&mut self, f: impl FnOnce(&mut Overlays), cx: &mut Context<Self>) {
        match self.overlays.as_mut() {
            Some(o) => {
                f(o);
                cx.notify();
            }
            None => self.store.update(cx, |s, cx| {
                s.update_tool(
                    |t| {
                        let mut o = t.overlays();
                        f(&mut o);
                        t.set_overlays(o);
                    },
                    cx,
                )
            }),
        }
    }

    pub fn status(&self, cx: &App) -> CanvasStatus {
        let Some(v) = &self.viewer else { return CanvasStatus::default() };
        let um = v.pyramid.pixel_size_um;
        let names: Vec<String> = self
            .store
            .read(cx)
            .doc
            .image(&v.image)
            .map(|i| i.channels.iter().map(|c| c.label.clone()).collect())
            .unwrap_or_default();
        let (mut position, mut values) = (None, None);
        if let Some((p, _, vals)) = self.readout() {
            position = Some(match um {
                Some(u) => format!("x {:.1}  y {:.1} µm", p[0] * u, p[1] * u),
                None => format!("x {:.0}  y {:.0} px", p[0], p[1]),
            });
            let v: Vec<String> = vals
                .iter()
                .enumerate()
                .map(|(i, x)| {
                    format!(
                        "{} {}",
                        names.get(i).map_or("", String::as_str),
                        x.map_or("–".to_string(), |x| trim(x as f64))
                    )
                })
                .collect();
            values = (!v.is_empty()).then(|| v.join("  "));
        }
        let l = v.pyramid.level_for_zoom(self.zoom * self.scale as f64);
        CanvasStatus {
            position,
            values,
            // Plain: the scale shown ("1:4"), not the pyramid's internals
            level: Some({
                let ds = v.pyramid.levels[l].downsample;
                if (ds - ds.round()).abs() < 0.05 { format!("1:{}", ds.round() as i64) } else { format!("1:{ds:.1}") }
            }),
            zoom: self.zoom,
            cached_mb: v.service.cached_bytes() / (1024 * 1024),
        }
    }

    /// Takes the camera of a linked view (not sent back to it).
    pub fn set_camera(&mut self, zoom: f64, center: (f64, f64), cx: &mut Context<Self>) {
        if self.zoom == zoom && self.center == center {
            return;
        }
        self.zoom = zoom;
        self.center = center;
        self.fit_pending = false;
        self.syncing = true;
        self.camera_changed(cx);
        self.syncing = false;
    }

    fn view_size(&self) -> (f32, f32) {
        let b = self.bounds.get().size;
        (b.width.as_f32(), b.height.as_f32())
    }

    /// Plane-local px → level-0 px.
    pub fn to_image(&self, (x, y): (f32, f32)) -> [f64; 2] {
        let (w, h) = self.view_size();
        [
            self.center.0 + (x as f64 - w as f64 / 2.0) / self.zoom,
            self.center.1 + (y as f64 - h as f64 / 2.0) / self.zoom,
        ]
    }

    /// Level-0 px → plane-local px.
    pub fn to_screen(&self, [x, y]: [f64; 2]) -> (f32, f32) {
        let (w, h) = self.view_size();
        (
            ((x - self.center.0) * self.zoom + w as f64 / 2.0) as f32,
            ((y - self.center.1) * self.zoom + h as f64 / 2.0) as f32,
        )
    }

    fn local(&self, p: gpui_kit::Point<Pixels>) -> (f32, f32) {
        let o = self.bounds.get().origin;
        ((p.x - o.x).as_f32(), (p.y - o.y).as_f32())
    }

    /// The visible level-0 rectangle `x, y, w, h`.
    pub fn visible(&self) -> [f64; 4] {
        let (w, h) = self.view_size();
        let a = self.to_image((0.0, 0.0));
        [a[0], a[1], w as f64 / self.zoom, h as f64 / self.zoom]
    }

    pub fn zoom_at(&mut self, factor: f64, anchor: Option<(f32, f32)>, cx: &mut Context<Self>) {
        let (w, h) = self.view_size();
        let anchor = anchor.unwrap_or((w / 2.0, h / 2.0));
        let before = self.to_image(anchor);
        self.zoom = (self.zoom * factor).clamp(MIN_ZOOM, MAX_ZOOM);
        let after = self.to_image(anchor);
        self.center = (self.center.0 + before[0] - after[0], self.center.1 + before[1] - after[1]);
        self.camera_changed(cx);
    }

    /// The whole image in view.
    pub fn fit(&mut self, cx: &mut Context<Self>) {
        let (w, h) = self.view_size();
        let Some(v) = &self.viewer else { return };
        if w < 10.0 || h < 10.0 {
            self.fit_pending = true;
            return;
        }
        self.fit_pending = false;
        let (iw, ih) = (v.pyramid.width() as f64, v.pyramid.height() as f64);
        let inset = self.inset_left as f64;
        self.zoom = ((w as f64 - 48.0 - inset) / iw).min((h as f64 - 48.0) / ih).clamp(MIN_ZOOM, MAX_ZOOM);
        // The image sits in the part the tool bar leaves free
        self.center = (iw / 2.0 - inset / 2.0 / self.zoom, ih / 2.0);
        self.camera_changed(cx);
    }

    /// One image pixel per screen pixel (of the display).
    pub fn actual_size(&mut self, cx: &mut Context<Self>) {
        let f = (1.0 / self.scale as f64) / self.zoom;
        self.zoom_at(f, None, cx);
    }

    /// `self.z` at `level`.
    fn plane_at(&self, level: usize) -> usize {
        let Some(v) = &self.viewer else { return 0 };
        let l = &v.pyramid.levels[level];
        ((self.z as f64 / l.z_downsample) as usize).min(l.depth - 1)
    }

    /// Shows plane `z` (level-0 planes).
    pub fn set_z(&mut self, z: usize, cx: &mut Context<Self>) {
        let Some(v) = &self.viewer else { return };
        let z = z.min(v.pyramid.depth() - 1);
        let id = v.image.clone();
        if z != self.z {
            self.z = z;
            self.camera_changed(cx);
            // The other views follow the cursor
            self.store.update(cx, |s, cx| {
                if let Some(mut at) = s.cursor_of(&id) {
                    at[0] = z;
                    s.set_cursor_of(&id, at, cx);
                }
            });
        }
    }
}

mod wand;
#[allow(unused_imports)]
pub use wand::*;
mod shapes;
#[allow(unused_imports)]
pub use shapes::*;
mod sync;
#[allow(unused_imports)]
pub use sync::*;
mod tiles;
#[allow(unused_imports)]
pub use tiles::*;
mod input;
#[allow(unused_imports)]
pub use input::*;
mod paint;
#[allow(unused_imports)]
pub use paint::*;
mod render;
#[allow(unused_imports)]
pub use render::*;
mod live_stroke;
use live_stroke::LiveStroke;
