//! The shared state every screen reads: the project document (changed only through commands,
//! with undo and redo, saved after each change when the project has a folder), the images opened
//! for tile reads, the tool settings, the annotation selection, and the results of the graph over
//! what is on screen. Slow work (opening an image, starting the GPU, computing results) runs off
//! the UI thread and comes back as events.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use gpui_kit::{AppContext as _, Context, EventEmitter};
use lucem::io::{PhantomKind, Pyramid, generate_phantom};
use lucem_operations::{Op, PortType};

use crate::domain::annotation::{Annotation, Shape};
use crate::domain::command::{Changed, Command};
use crate::domain::geometry;
use crate::domain::graph::{NodeKind, ViewStyle};
use crate::domain::project::{ChannelDoc, PROJECT_FILE, ProjectDoc};
use crate::navigation::route::Workspace;
use crate::ui::tool::{Tool, ToolState};

use super::device::Device;
use super::prefs::Prefs;
use super::results::{Analysis, ResultRequest, Results, analysis_key, analyze, compute_cached};

/// Undo steps kept.
pub(crate) const UNDO_DEPTH: usize = 200;

/// What changed, for the screens that follow it.
#[derive(Debug, Clone, PartialEq)]
pub enum AppEvent {
    Document(Changed),
    /// An image finished opening (its id).
    ImageReady(String),
    Workspace,
    Status,
    Results,
    Tool,
    Selection,
    /// A view was asked for from the menu.
    View(ViewRequest),
    /// The 3D cursor of the shown image moved.
    Cursor,
    /// Bring a level-0 point of the shown image into the focused view.
    Reveal([f64; 2]),
    /// Select this Pipeline node and show the Pipeline (a new script node: its code opens in the
    /// Inspector's editor).
    RevealNode(String),
    /// Show the images of the server (a browser page's "Open image…": it has no file dialog).
    ServerImages,
    /// Open the live 128 × 128 Visual Operation Gallery overlay.
    OpenOpGallery,
    /// Switch to the Zed-style Code workspace and open the given script path.
    OpenScriptInCode(String),
}

/// What a pane of Explore shows.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewKind {
    /// One plane, full canvas.
    Plane,
    /// The XY, XZ and YZ planes together.
    Ortho,
    /// The volume rendered.
    Volume,
    /// Each channel on its own, and the channels together, side by side (linked).
    Channels,
}

impl ViewKind {
    pub const ALL: [ViewKind; 4] = [ViewKind::Plane, ViewKind::Ortho, ViewKind::Volume, ViewKind::Channels];

    pub fn title(self) -> &'static str {
        match self {
            ViewKind::Plane => "Plane",
            ViewKind::Ortho => "2D",
            ViewKind::Volume => "3D",
            ViewKind::Channels => "Channels",
        }
    }

    pub fn hint(self) -> &'static str {
        match self {
            ViewKind::Plane => "One plane, full canvas",
            ViewKind::Ortho => "The XY, XZ and YZ planes through the cursor",
            ViewKind::Volume => "The volume rendered",
            ViewKind::Channels => "Each channel on its own and all together, moving together",
        }
    }

    pub fn icon(self) -> gpui_kit::assets::IconName {
        use gpui_kit::assets::IconName;
        match self {
            ViewKind::Plane => IconName::Square,
            ViewKind::Ortho => IconName::LayoutGrid,
            ViewKind::Volume => IconName::Box,
            ViewKind::Channels => IconName::Columns3,
        }
    }

    /// Whether it needs an image with depth.
    pub fn needs_depth(self) -> bool {
        matches!(self, ViewKind::Ortho | ViewKind::Volume)
    }
}

/// How the views of Explore are laid out (dsp-kitchen's containers).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Arrangement {
    /// One tab group holding every view.
    Tabs,
    /// Side by side.
    Horizontal,
    /// Stacked.
    Vertical,
    /// Rows of up to ⌈√n⌉ views.
    Grid,
}

impl Arrangement {
    pub const ALL: [Arrangement; 4] =
        [Arrangement::Tabs, Arrangement::Horizontal, Arrangement::Vertical, Arrangement::Grid];

    pub fn title(self) -> &'static str {
        match self {
            Arrangement::Tabs => "Tabs",
            Arrangement::Horizontal => "Side by side",
            Arrangement::Vertical => "Stacked",
            Arrangement::Grid => "Grid",
        }
    }
}

/// A view menu command.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ViewRequest {
    /// The focused view shows this.
    Show(ViewKind),
    /// A new view of this kind beside the focused one.
    Add(ViewKind),
    /// Closes the focused view (the last one stays).
    ClosePane,
    Arrange(Arrangement),
    /// The Pipeline docked under the views, shown or hidden.
    TogglePipeline,
    /// Views move and zoom together, or not.
    ToggleLink,
    /// Explore's side panel (beside the right rail): Layers, or the last panel shown, shown or
    /// hidden (ToggleSides as ToggleRight).
    ToggleLeft,
    ToggleRight,
    ToggleSides,
    /// The side docks back to how they come (and forget the saved arrangement).
    ResetLayout,
}

/// What the Layers panel can do with the selected masks.
#[derive(Debug, Clone, PartialEq)]
pub enum MaskOperation {
    Union,
    Intersect,
    Subtract,
    Invert,
    /// A one-input operator on the first selected mask.
    Op(Op),
}

/// A user-facing notification shown as a toast and collected in the bottom-bar Bell popover.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Notification {
    pub id: u64,
    pub message: String,
    pub is_error: bool,
}

/// Which guided 60-second walkthrough is active.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WalkthroughKind {
    TwoD,
    ThreeD,
}

pub struct Store {
    pub doc: ProjectDoc,
    /// The project file (`<folder>/project.lucem.json`); `None` until saved somewhere.
    pub project_file: Option<PathBuf>,
    /// The changes made to `doc`, to undo and redo (see `super::document`).
    pub(crate) undo: super::document::History,
    pub prefs: Prefs,
    prefs_path: Option<PathBuf>,
    pub workspace: Workspace,
    pub status: String,
    /// Recent notifications collected from status/error updates (newest last, capped at 20).
    pub notifications: Vec<Notification>,
    pub unread_notifications: usize,
    pub active_toast: Option<Notification>,
    pub notifications_open: bool,
    next_notification_id: u64,
    /// 60-second guided walkthrough state (launched from Home, auto-checked in Explore).
    pub walkthrough_active: bool,
    pub walkthrough_kind: WalkthroughKind,
    pub walkthrough_channel_edited: bool,
    pub walkthrough_explored_views: bool,
    /// Operation currently hovered in a menu or "What's next?" chip — drives the floating
    /// Before ↔ After animated preview card.
    pub hovered_op: Option<Op>,
    /// Whether the Instagram Edits-style non-blocking bottom Visual Effect Strip is open.
    pub visual_strip_open: bool,
    /// Server-discovered plugin script ops (populated on wasm32 when connected to `lucem runtime`).
    #[cfg(target_family = "wasm")]
    pub server_plugin_ops: Vec<crate::data::server_api::ServerPluginOp>,
    /// Names of images being opened.
    pub opening: Vec<String>,
    /// Images open for tile reads, by image id.
    pub pyramids: HashMap<String, Arc<Pyramid>>,
    opening_ids: HashSet<String>,
    pub tool: ToolState,
    pub results: Results,
    /// Device-resident cache of uploaded source regions and intermediate node outputs for
    /// incremental recompute when editing pipeline parameters.
    eval_cache: Arc<lucem_operations::EvalCache>,
    /// The whole-image pass of the shown image (previews, Otsu thresholds, tables).
    pub analysis: Option<Arc<Analysis>>,
    /// Per image, per channel: the histogram of the coarsest level.
    pub histograms: HashMap<String, Vec<ChannelHistogram>>,
    /// The document before a live edit (a drag on a histogram or colour wheel), to undo it in
    /// one step.
    live_base: Option<ProjectDoc>,
    /// Results are being computed.
    pub computing: bool,
    last_request: Option<ResultRequest>,
    /// The request the results on show answer (asked again: nothing to do).
    pub(crate) results_for: Option<ResultRequest>,
    /// Asked while computing: run once more when the computation ends (one at a time, so slow
    /// steps such as model nodes are never started over and over, nor thrown away).
    results_pending: bool,
    results_gen: Arc<AtomicU64>,
    pub device: Option<Arc<Device>>,
    device_pending: bool,
    /// Why there is no compute device (it failed to start, or a browser page has none): asked
    /// for again only when the runtime changes. Without it, every frame that wants a device would
    /// start another discovery (a page spun its CPU and GPU so).
    pub device_unavailable: Option<String>,
    /// A keeping of the session is scheduled ([`Store::keep_session_soon`]).
    pub(crate) keep_pending: bool,
    /// Bumped when the device changes: what lives on the old one (3D volumes) is dropped.
    pub device_generation: u64,
    /// Machine-learning plugins and their jobs.
    pub ml: super::ml::MlState,
    /// Pixels a mask grows or shrinks by.
    pub mask_radius: usize,
    /// Rows of the Layers tree folded shut (view state).
    pub layers_collapsed: HashSet<String>,
    /// When each script node's file was last seen changed (the watcher runs while there are any).
    script_seen: HashMap<String, std::time::SystemTime>,
    script_watch: bool,
    /// The 3D cursor `[z, y, x]` (level-0 voxels) of each image: the plane every view shows and
    /// where the three planes of the 2D view cross. View state, not in the undo history.
    cursors: HashMap<String, [usize; 3]>,
    /// Bumped whenever annotations or classes change (views that rasterize them follow it).
    pub annotations_rev: u64,
    /// The views of each workspace (`layout.json`), and a counter bumped when a project brings
    /// its own (the workspaces restore their views when it moves).
    pub layout: super::layout::Layout,
    pub layout_rev: u64,
    /// The objects found in the images (cells, tiles) and the maps made of them, as layers.
    pub objects: super::objects::ObjectLayers,
    /// What the domain plugins keep (histology: the stains, classifiers, the session).
    pub plugins: crate::plugin::PluginState,
    /// The project's runtime (its recipes, runs and results in `.lucem/`), for the folder it was
    /// made for; made on first use.
    #[cfg(not(target_family = "wasm"))]
    pub runtime: Option<(PathBuf, crate::data::recipes_run::ProjectRuntime)>,
    /// What is selected: shapes, detected objects, Layers rows, the Pipeline node.
    pub sel: super::selection::Selection,
    /// The object hierarchy of the shown image, kept until its shapes or cells change (built
    /// once per change, never per frame).
    #[allow(clippy::type_complexity)]
    hierarchy: std::cell::RefCell<Option<(String, u64, u64, Arc<crate::domain::hierarchy::Hierarchy>)>>,
    /// The hierarchy being built off the UI thread: its image and revisions.
    hierarchy_building: std::cell::RefCell<Option<(String, u64, u64)>>,
    /// Scripts made from the template here, and the template: one nobody wrote in is removed
    /// when its node goes (and written back if the node comes back).
    pub(crate) new_scripts: Vec<(PathBuf, String)>,
}

impl EventEmitter<AppEvent> for Store {}

impl Store {
    pub fn new(prefs: Prefs, prefs_path: Option<PathBuf>) -> Self {
        crate::data::tools::set(&prefs.tools);
        let tool = ToolState { rulers: prefs.rulers, ..ToolState::default() };
        Self {
            doc: ProjectDoc::default(),
            project_file: None,
            undo: Default::default(),
            prefs,
            prefs_path,
            workspace: Workspace::Explore,
            status: "Ready".into(),
            notifications: Vec::new(),
            unread_notifications: 0,
            active_toast: None,
            notifications_open: false,
            next_notification_id: 1,
            walkthrough_active: false,
            walkthrough_kind: WalkthroughKind::ThreeD,
            walkthrough_channel_edited: false,
            walkthrough_explored_views: false,
            hovered_op: None,
            visual_strip_open: false,
            #[cfg(target_family = "wasm")]
            server_plugin_ops: Vec::new(),
            opening: Vec::new(),
            pyramids: HashMap::new(),
            opening_ids: HashSet::new(),
            tool,
            results: Results::new(),
            eval_cache: Arc::new(lucem_operations::EvalCache::default()),
            analysis: None,
            histograms: HashMap::new(),
            live_base: None,
            computing: false,
            last_request: None,
            results_for: None,
            results_pending: false,
            results_gen: Arc::new(AtomicU64::new(0)),
            device: None,
            device_pending: false,
            keep_pending: false,
            device_unavailable: cfg!(target_family = "wasm").then(|| {
                "Processing runs on the server or in the desktop app: this page views and annotates".to_string()
            }),
            device_generation: 0,
            ml: Default::default(),
            mask_radius: 2,
            layers_collapsed: HashSet::new(),
            script_seen: HashMap::new(),
            script_watch: false,
            cursors: HashMap::new(),
            annotations_rev: 0,
            layout: Default::default(),
            layout_rev: 0,
            objects: Default::default(),
            plugins: crate::plugin::PluginState::new(),
            #[cfg(not(target_family = "wasm"))]
            runtime: None,
            hierarchy: Default::default(),
            hierarchy_building: Default::default(),
            new_scripts: Vec::new(),
            sel: Default::default(),
        }
    }

    /// Changes the saved views (`layout.json`, written when the project has a folder). View state:
    /// no event, no redraw.
    pub fn set_layout(&mut self, f: impl FnOnce(&mut super::layout::Layout)) {
        let before = self.layout.clone();
        f(&mut self.layout);
        if self.layout != before
            && let Some(folder) = self.folder()
        {
            let _ = self.layout.save(&folder);
        }
    }

    pub fn set_status(&mut self, s: impl Into<String>, cx: &mut Context<Self>) {
        let msg = s.into();
        self.status = msg.clone();
        let trimmed = msg.trim();
        if !trimmed.is_empty() && trimmed != "Ready" {
            let lower = trimmed.to_ascii_lowercase();
            let is_error = lower.starts_with("could not")
                || lower.starts_with("failed")
                || lower.contains("error")
                || lower.contains("not applied")
                || lower.contains("cannot ");
            let id = self.next_notification_id;
            self.next_notification_id += 1;
            let n = Notification { id, message: trimmed.to_string(), is_error };
            if self.notifications.last().map(|last| last.message.as_str()) != Some(trimmed) {
                self.notifications.push(n.clone());
                if self.notifications.len() > 20 {
                    self.notifications.remove(0);
                }
            }
            if !self.notifications_open {
                self.unread_notifications = (self.unread_notifications + 1).min(99);
            }
            self.active_toast = Some(n);
        }
        cx.emit(AppEvent::Status);
        cx.notify();
    }

    pub fn dismiss_toast(&mut self, id: Option<u64>, cx: &mut Context<Self>) {
        let should_clear = match (id, &self.active_toast) {
            (Some(target), Some(cur)) => cur.id == target,
            (None, Some(_)) => true,
            _ => false,
        };
        if should_clear {
            self.active_toast = None;
            cx.emit(AppEvent::Status);
            cx.notify();
        }
    }

    pub fn toggle_notifications(&mut self, cx: &mut Context<Self>) {
        self.notifications_open = !self.notifications_open;
        if self.notifications_open {
            self.unread_notifications = 0;
            self.active_toast = None;
        }
        cx.emit(AppEvent::Status);
        cx.notify();
    }

    pub fn clear_notifications(&mut self, cx: &mut Context<Self>) {
        self.notifications.clear();
        self.unread_notifications = 0;
        self.active_toast = None;
        self.notifications_open = false;
        cx.emit(AppEvent::Status);
        cx.notify();
    }

    /// Starts a 60-second guided walkthrough (2D fluorescence/histology or 3D volume).
    pub fn start_walkthrough(&mut self, kind: WalkthroughKind, cx: &mut Context<Self>) {
        self.walkthrough_active = true;
        self.walkthrough_kind = kind;
        self.walkthrough_channel_edited = false;
        self.walkthrough_explored_views = false;
        let path = match kind {
            WalkthroughKind::TwoD => PathBuf::from(format!("sample:{}", sample_name(PhantomKind::ALL[0]))),
            WalkthroughKind::ThreeD => PathBuf::from("sample:volume"),
        };
        self.open(path, cx);
    }

    /// Marks the 60-second guided walkthrough complete/dismissed and persists the choice.
    pub fn finish_walkthrough(&mut self, cx: &mut Context<Self>) {
        self.walkthrough_active = false;
        self.update_prefs(|p| p.walkthrough_done = true, cx);
    }

    /// Sets or clears the hovered operation for the floating live Before ↔ After preview card.
    pub fn set_hovered_op(&mut self, op: Option<Op>, cx: &mut Context<Self>) {
        if self.hovered_op != op {
            self.hovered_op = op;
            cx.notify();
        }
    }

    /// Opens or closes the non-blocking bottom Visual Effect Strip.
    pub fn set_visual_strip(&mut self, open: bool, cx: &mut Context<Self>) {
        if self.visual_strip_open != open {
            self.visual_strip_open = open;
            cx.notify();
        }
    }

    pub fn set_workspace(&mut self, w: Workspace, cx: &mut Context<Self>) {
        if self.workspace != w {
            self.workspace = w;
            if w == Workspace::Pipeline && self.walkthrough_active {
                self.walkthrough_explored_views = true;
            }
            cx.emit(AppEvent::Workspace);
            cx.notify();
        }
    }

    pub(crate) fn save_prefs(&self) {
        self.prefs.save(self.prefs_path.as_deref());
    }
}

/// Bins of a channel histogram.
pub const HIST_BINS: usize = 256;

/// A channel's histogram over `[lo, hi]` (raw values of the coarsest level).
#[derive(Debug, Clone, PartialEq)]
pub struct ChannelHistogram {
    pub bins: Vec<u32>,
    pub lo: f32,
    pub hi: f32,
}

impl ChannelHistogram {
    /// The Otsu threshold of the channel (raw value).
    pub fn otsu(&self) -> f32 {
        geometry::otsu(&self.bins, self.lo, self.hi)
    }
}

/// Opens a pyramid from a path or a `sample:<name>`.
pub fn open_pyramid(path: &Path) -> Result<Pyramid, String> {
    let s = path.to_string_lossy();
    // A page does not generate samples (seconds of CPU there): it opens them as files, from its
    // server (`lucem runtime --samples`) or from the site (the docs viewer)
    #[cfg(target_family = "wasm")]
    if let Some(id) = s.strip_prefix("sample:") {
        let id = if id == "volume" { SAMPLE_VOLUME_ID } else { id };
        let link = super::remote::page_link().ok_or("the page is not connected yet")?;
        let mut py =
            super::remote::open(&crate::data::remote::remote_name(link.host(), &format!("samples/{id}.ome.zarr")))?;
        py.path = Some(path.to_path_buf());
        return Ok(py);
    }
    if s == "sample:volume" {
        let mut py = lucem::io::sample_volume(256, 128).map_err(|e| e.to_string())?;
        py.path = Some(path.to_path_buf());
        return Ok(py);
    }
    if let Some(name) = s.strip_prefix("sample:") {
        let kind = PhantomKind::ALL
            .iter()
            .copied()
            .find(|k| sample_name(*k) == name)
            .ok_or_else(|| format!("no sample {name:?}"))?;
        let mut img = generate_phantom(kind, 2048, 2048);
        img.name = kind.title().to_string();
        img.path = Some(path.to_path_buf());
        return Ok(Pyramid::from_loaded(img));
    }
    if super::remote::is_remote(path) {
        return super::remote::open(&s);
    }
    Pyramid::open(path).map_err(|e| e.to_string())
}

/// The id of a sample in `sample:<name>` paths.
pub fn sample_name(kind: PhantomKind) -> String {
    kind.id()
}

/// The sample volume's file id (`samples/sample-volume.ome.zarr`, written by `lucem samples`).
pub const SAMPLE_VOLUME_ID: &str = "sample-volume";

/// How each channel starts: the file's colour, and its window, or the 0.1–99.8 % percentiles of
/// the coarsest level when the file gives the full range of the type.
pub fn default_channels(py: &Pyramid) -> Vec<ChannelDoc> {
    py.channels
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let (min, max) = if c.window == c.range && c.range.1 > 1.0 {
                py.auto_window(i, 0.001, 0.998).unwrap_or(c.window)
            } else {
                c.window
            };
            let (min, max) = if max > min { (min, max) } else { (min, min + 1.0) };
            ChannelDoc { label: c.label.clone(), visible: c.active, color: c.color, min, max, gamma: 1.0 }
        })
        .collect()
}

/// A file's name for messages.
pub fn display_name(path: &Path) -> String {
    let s = path.to_string_lossy();
    if let Some(n) = s.strip_prefix("sample:") {
        return n.to_string();
    }
    path.file_name().map_or_else(|| s.into_owned(), |n| n.to_string_lossy().into_owned())
}

mod project;
#[allow(unused_imports)]
pub use project::*;
mod steps;
#[allow(unused_imports)]
pub use steps::*;
mod models;
#[allow(unused_imports)]
pub use models::*;
mod scripts;
#[allow(unused_imports)]
pub use scripts::*;
mod compute;
#[allow(unused_imports)]
pub use compute::*;
mod annotations;
#[allow(unused_imports)]
pub use annotations::*;
