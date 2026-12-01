//! Histology in the app: the `lucem-hist` workflows run on the shown image through the domain's
//! steps (`lucem-histology`); the cells and tiles they find go to the app's object layers
//! (`lucem_app_api::data::objects`), which draw and export them.
//!
//! - Stains: the separation used (H-DAB, H&E, H-E-DAB, fitted to a selected region, or a
//!   fluorescence nuclear channel).
//! - Tissue: regions become `Tissue` annotations (undoable).
//! - Cells: detected inside the selected region annotations, tile by tile on the device.
//! - Classifiers: Random Trees trained from the image's classed annotations (regions and points),
//!   and intensity classes from one measurement.
//! - Hotspots: the densest places become point annotations; Export: a table and a summary.
//! - Pixel classifier: Random Trees on multiscale pixel features, trained from classed regions
//!   and brush strokes; the class map is a layer, its areas are measured, its regions can become
//!   annotations.
//! - Superpixels: SLIC tiles inside the selected regions, classified like cells.
//! - Density map: cells (of a class, or positive ones) within a radius, as a layer.
//!
//! Saved with the project in `<folder>/histology/`: `settings.json` (stains, settings,
//! classifiers) and `<image>.objects.parquet` (cells and tiles, GeoParquet).

use std::collections::HashMap;
use std::sync::Arc;

use std::path::{Path, PathBuf};

use gpui_kit::{AppContext as _, Context};
use lucem_hist::cells::CellDetection;
use lucem_hist::classify::{Example, FeatureChoice, ObjectClassifier, train_random_trees};
use lucem_hist::density::DensitySettings;
use lucem_hist::intensity::IntensityThresholds;
use lucem_hist::pixel::PixelClassifier;
use lucem_hist::slide::Staining;
use lucem_hist::stains::{StainVectors, estimate_background, estimate_macenko};
use lucem_hist::superpixel::SuperpixelSettings;
use lucem_histology::engine::{Analysis, Ctx, Outcome, apply};
use lucem_histology::session::{Action, Within};
use serde::{Deserialize, Serialize};

use lucem_app_api::data::objects::{ClassMap, DEVICE_LOST, DensityLayer, hashed_color, is_device_lost};
use lucem_app_api::data::store::Store;
use lucem_app_api::domain::annotation::{Annotation, ClassDoc, Shape};
use lucem_app_api::domain::command::Command;
use lucem_app_api::plugin::PluginState;

/// How nuclei show in the image.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum StainChoice {
    HDab,
    HE,
    HEDab,
    /// Fitted to a region of this image (Macenko).
    Estimated(StainVectors),
    /// Fluorescence: nuclei on this channel.
    Fluorescence(usize),
}

impl StainChoice {
    pub fn label(&self) -> String {
        match self {
            StainChoice::HDab => "H-DAB".into(),
            StainChoice::HE => "H&E".into(),
            StainChoice::HEDab => "H-E-DAB".into(),
            StainChoice::Estimated(s) => {
                format!("{} (fitted)", s.stains.iter().take(2).map(|v| v.name.as_str()).collect::<Vec<_>>().join("-"))
            }
            StainChoice::Fluorescence(c) => format!("Fluorescence, nuclei on channel {}", c + 1),
        }
    }

    fn staining(&self) -> Staining {
        match self {
            StainChoice::HDab => Staining::Brightfield { stains: StainVectors::h_dab() },
            StainChoice::HE => Staining::Brightfield { stains: StainVectors::h_e() },
            StainChoice::HEDab => Staining::Brightfield { stains: StainVectors::h_e_dab() },
            StainChoice::Estimated(s) => Staining::Brightfield { stains: s.clone() },
            StainChoice::Fluorescence(c) => Staining::Fluorescence { nuclear: *c },
        }
    }
}

pub struct HistState {
    /// The stains by image (a guess from the image until chosen).
    pub stains: HashMap<String, StainChoice>,
    pub detection: CellDetection,
    /// Fluorescence: the threshold from the image (Otsu's) rather than `detection.threshold`.
    pub auto_threshold: bool,
    pub intensity: IntensityThresholds,
    pub classifier: Option<ObjectClassifier>,
    pub tile_classifier: Option<ObjectClassifier>,
    pub superpixel: SuperpixelSettings,
    /// The pixel classifier and the resolution it works at (µm per pixel).
    pub pixel_classifier: Option<PixelClassifier>,
    pub pixel_um: f64,
    pub density: DensitySettings,
    /// The model plugin that finds nuclei (its model id), else the threshold of `detection`.
    pub detector: Option<String>,
    /// The recipe card open in the Histology panel.
    pub recipe: Recipe,
    /// How the last step went (`true`: done; `false`: a problem or what is missing), shown
    /// under the button that ran it.
    pub outcome: Option<(bool, String)>,
    /// The job the last step started (a command returns it, so an agent can wait for it).
    pub started: Option<u64>,
    /// Every step that changed the analysis, in order (`session.json` next to the project;
    /// `lucem session run` runs it again on other images).
    pub session: lucem_histology::session::Session,
}

/// The Histology panel's recipes: a named protocol each, run on the selected regions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Recipe {
    #[default]
    Count,
    Positivity,
    CellClasses,
    TissueClasses,
    Superpixels,
    Density,
}

impl Recipe {
    pub const ALL: [Recipe; 6] = [
        Recipe::Count,
        Recipe::Positivity,
        Recipe::CellClasses,
        Recipe::TissueClasses,
        Recipe::Superpixels,
        Recipe::Density,
    ];

    pub fn title(self) -> &'static str {
        match self {
            Recipe::Count => "Count cells",
            Recipe::Positivity => "Positive % and H-score",
            Recipe::CellClasses => "Cell classes",
            Recipe::TissueClasses => "Tissue classes",
            Recipe::Superpixels => "Superpixel classes",
            Recipe::Density => "Density and hotspots",
        }
    }

    /// One line: what it gives.
    pub fn purpose(self) -> &'static str {
        match self {
            Recipe::Count => "Every cell in the selected regions, measured.",
            Recipe::Positivity => "Cells scored negative, 1+, 2+, 3+ by one stain.",
            Recipe::CellClasses => "Cells classed like the shapes you class over them.",
            Recipe::TissueClasses => "Every pixel classed from painted examples; areas measured.",
            Recipe::Superpixels => "Tiles that follow edges, classed without finding cells.",
            Recipe::Density => "Cells per area as a map, and the densest spots.",
        }
    }

    pub fn icon(self) -> gpui_kit::assets::IconName {
        use gpui_kit::assets::IconName;
        match self {
            Recipe::Count => IconName::Sparkles,
            Recipe::Positivity => IconName::Gauge,
            Recipe::CellClasses => IconName::BrainCircuit,
            Recipe::TissueClasses => IconName::Palette,
            Recipe::Superpixels => IconName::Grid3x3,
            Recipe::Density => IconName::Flame,
        }
    }
}

/// What `settings.json` holds.
#[derive(Default, Serialize, Deserialize)]
#[serde(default)]
struct HistDoc {
    stains: std::collections::BTreeMap<String, StainChoice>,
    detection: CellDetection,
    auto_threshold: bool,
    intensity: Option<IntensityThresholds>,
    classifier: Option<ObjectClassifier>,
    tile_classifier: Option<ObjectClassifier>,
    superpixel: SuperpixelSettings,
    pixel_classifier: Option<PixelClassifier>,
    pixel_um: f64,
    density: DensitySettings,
    detector: Option<String>,
}

/// The kind of a histology job (see `super::jobs`).
const HIST_JOB: &str = "histology";

/// The engine reaches nucleus models through the app's running plugin servers.
struct AppModels;

impl lucem_histology::engine::Models for AppModels {
    fn channels(&mut self, id: &str) -> lucem_hist::HistResult<usize> {
        lucem_app_api::data::ml::find_model(id)
            .map(|(_, m)| m.channels as usize)
            .ok_or_else(|| lucem_hist::HistError::Invalid(format!("the model {id} is not found: Settings → Models")))
    }

    fn request(&mut self, id: &str, req: &lucem_ml::Request) -> Result<serde_json::Value, String> {
        let (program, _) =
            lucem_app_api::data::ml::find_model(id).ok_or_else(|| format!("the model {id} is not found"))?;
        let server = lucem_app_api::data::ml::shared_server(&program);
        lucem_app_api::data::ml::request(&server, &program, req, &mut |_, _| {})
    }
}

/// Classes a pixel or object classifier never learns from.
const NOT_TRAINING: [&str; 5] = ["Tissue", "Region", "Measurement", "Hotspot", "Ignore*"];

fn histology_dir(folder: &Path) -> PathBuf {
    folder.join("histology")
}

/// The histology settings and session of a project folder.
pub(crate) fn load_folder(folder: &Path) -> (HistState, Vec<String>) {
    let mut st = HistState::default();
    let mut errors = Vec::new();
    let dir = histology_dir(folder);
    let session_path = folder.join("session.json");
    if session_path.is_file() {
        match lucem_histology::session::Session::load(&session_path) {
            Ok(sess) => st.session = sess,
            Err(e) => errors.push(e.to_string()),
        }
    }
    if let Ok(text) = std::fs::read_to_string(dir.join("settings.json")) {
        match serde_json::from_str::<HistDoc>(&text) {
            Ok(d) => {
                st.stains = d.stains.into_iter().collect();
                st.detection = d.detection;
                st.auto_threshold = d.auto_threshold;
                if let Some(t) = d.intensity {
                    st.intensity = t;
                }
                st.classifier = d.classifier;
                st.tile_classifier = d.tile_classifier;
                st.superpixel = d.superpixel;
                st.pixel_classifier = d.pixel_classifier;
                if d.pixel_um > 0.0 {
                    st.pixel_um = d.pixel_um;
                }
                if d.density.pixel_um > 0.0 {
                    st.density = d.density;
                }
                st.detector = d.detector;
            }
            Err(e) => errors.push(format!("histology settings: {e}")),
        }
    }
    (st, errors)
}

impl Default for HistState {
    fn default() -> Self {
        Self {
            stains: HashMap::new(),
            detection: CellDetection::default(),
            auto_threshold: true,
            intensity: IntensityThresholds {
                measurement: "Nucleus: DAB OD mean".into(),
                thresholds: vec![0.2, 0.4, 0.6],
                filter: None,
            },
            classifier: None,
            tile_classifier: None,
            superpixel: SuperpixelSettings::default(),
            pixel_classifier: None,
            pixel_um: 2.0,
            density: DensitySettings::default(),
            detector: None,
            recipe: Recipe::Count,
            outcome: None,
            started: None,
            session: Default::default(),
        }
    }
}

/// The histology plugin's state in the store.
pub trait HistSlot {
    fn hist(&self) -> &HistState;
    fn hist_mut(&mut self) -> &mut HistState;
}

impl HistSlot for PluginState {
    fn hist(&self) -> &HistState {
        self.get::<HistState>().expect("the histology plugin's state is installed")
    }

    fn hist_mut(&mut self) -> &mut HistState {
        self.get_mut::<HistState>().expect("the histology plugin's state is installed")
    }
}

/// The histology steps on the app's store: run on the shown image (or on the server it came
/// from), their outcome shown under the button that ran it, recorded in the session.
pub trait HistStore {
    /// The outcome of a histology step: under its button in the panel, and on the status bar.
    /// A lost GPU is said in plain words and the device is dropped (it opens again on the next
    /// run, never in a loop).
    fn hist_report(&mut self, ok: bool, msg: impl Into<String>, cx: &mut Context<Store>);

    /// Records a step of the session (on the shown image) and saves it with the project.
    fn hist_record(&mut self, action: lucem_histology::session::Action, cx: &mut Context<Store>);

    /// Whether the image is brightfield (RGB stains) rather than fluorescence.
    fn hist_is_brightfield(&self, image: &str) -> bool;

    /// The nucleus detector: a model id, or `None` for the threshold.
    fn hist_set_detector(&mut self, id: Option<String>, cx: &mut Context<Store>);

    /// Stops the running step after its current tile.
    fn hist_cancel(&mut self, cx: &mut Context<Store>);

    /// Whether a histology step is running.
    fn hist_busy(&self) -> Option<lucem_app_api::data::jobs::Job>;

    /// The stains used for `image` (chosen, else guessed: RGB is H-DAB, else fluorescence with
    /// nuclei on the channel named like a nuclear stain, else the first).
    fn hist_stains(&self, image: &str) -> StainChoice;

    fn hist_set_stains(&mut self, choice: StainChoice, cx: &mut Context<Store>);

    /// The selected region annotations of the shown image (their outlines, level-0 px, and plane).
    fn hist_selected_regions(&self) -> Vec<(Vec<[f64; 2]>, usize)>;

    /// Starts a histology job on the shown image: its id, pyramid and device, and the job (a
    /// second GPU job is refused, saying what runs).
    fn hist_job(
        &mut self,
        what: &str,
        cx: &mut Context<Store>,
    ) -> Option<(
        String,
        Arc<lucem::io::Pyramid>,
        Arc<lucem_app_api::data::device::Device>,
        lucem_app_api::data::jobs::JobHandle,
    )>;

    /// The analysis of `image` as the engine takes it: its tissue (`Tissue` annotations), cells,
    /// tiles and classifiers.
    fn hist_analysis(&self, image: &str) -> Analysis;

    /// Runs `actions` on the shown image through the engine (the one way a step runs: the same
    /// as `lucem session run` and an agent), in the background as one job; the results come
    /// back into the project and each step done is recorded in the session.
    fn hist_run(&mut self, actions: Vec<Action>, what: &str, cx: &mut Context<Store>);

    #[cfg(target_family = "wasm")]
    fn hist_run_on_server(&mut self, actions: Vec<Action>, what: &str, cx: &mut Context<Store>);

    /// Takes a run's results into the project: objects, classifiers, tissue annotations, maps;
    /// records each step done and reports.
    fn hist_take(
        &mut self,
        image: String,
        a: Analysis,
        done: &[Action],
        outcomes: &[Outcome],
        error: Option<String>,
        cx: &mut Context<Store>,
    ) -> Result<serde_json::Value, String>;

    /// Fits the stains to the (first) selected region.
    fn hist_estimate_stains(&mut self, cx: &mut Context<Store>);

    /// Finds the tissue at a coarse level; its regions become `Tissue` annotations.
    fn hist_detect_tissue(&mut self, cx: &mut Context<Store>);

    /// Detects cells inside the selected region annotations (tile by tile on the device); they
    /// replace the image's cells inside those regions.
    fn hist_detect_cells(&mut self, cx: &mut Context<Store>);

    /// The shown image's classed annotations an object classifier learns from (regions and
    /// points; not `Tissue`, `Region`, `Measurement`, `Hotspot`).
    fn hist_examples(&self, image: &str) -> Vec<Example>;

    /// Trains Random Trees on the shown image's cells (and, separately, its superpixel tiles)
    /// from its classed annotations; applying them is the step (the engine).
    fn hist_train_classifier(&mut self, cx: &mut Context<Store>);

    /// Intensity classes of the shown image's cells.
    fn hist_apply_intensity(&mut self, cx: &mut Context<Store>);

    /// The `count` densest places of the shown image's cells (within 50 µm) as point
    /// annotations of class `Hotspot`.
    fn hist_hotspots(&mut self, count: usize, cx: &mut Context<Store>);

    /// Writes the shown image's analysis to its output store (in the background): inside its
    /// OME-Zarr when it can be written, else `<project>/analysis/<image>.lucem.zarr` —
    /// `labels/cells`, `labels/nuclei`, `lucem/cells.parquet`, `lucem/tiles.parquet`,
    /// `lucem/shapes.parquet` (GeoParquet), `lucem/provenance.json` (the session, the pipeline,
    /// the version).
    fn hist_export(&mut self, cx: &mut Context<Store>);

    #[cfg(not(target_family = "wasm"))]
    fn hist_export_native(&mut self, cx: &mut Context<Store>);

    fn hist_clear(&mut self, cx: &mut Context<Store>);

    /// Writes the histology settings and the objects of `images` into the project's folder (in
    /// the background); nothing until the project is saved somewhere.
    fn hist_persist(&mut self, images: Vec<String>, cx: &mut Context<Store>);

    /// Saves every image's histology (when the project is saved somewhere new).
    fn hist_persist_all(&mut self, cx: &mut Context<Store>);

    /// Reads the project's histology (in the background) after it opens.
    fn hist_load(&mut self, cx: &mut Context<Store>);

    /// Trains the pixel classifier from the shown image's classed regions and brush strokes;
    /// classing the selected regions (or where it was trained) is the step (the engine): the
    /// class map becomes a layer and its areas are measured.
    fn hist_train_pixels(&mut self, cx: &mut Context<Store>);

    /// The shown image's class map as region annotations of its classes (undoable).
    fn hist_class_regions(&mut self, cx: &mut Context<Store>);

    fn hist_remove_maps(&mut self, cx: &mut Context<Store>);

    /// SLIC superpixels inside the selected regions: tiles with measurements, classified by the
    /// tile classifier when there is one; they replace the tiles inside those regions.
    fn hist_superpixels(&mut self, cx: &mut Context<Store>);

    /// The density map of the shown image's cells as a layer (transparent where it is 0).
    fn hist_density(&mut self, cx: &mut Context<Store>);
}

impl HistStore for Store {
    /// The outcome of a histology step: under its button in the panel, and on the status bar.
    /// A lost GPU is said in plain words and the device is dropped (it opens again on the next
    /// run, never in a loop).
    fn hist_report(&mut self, ok: bool, msg: impl Into<String>, cx: &mut Context<Self>) {
        let mut msg = msg.into();
        if !ok && is_device_lost(&msg) {
            self.drop_device(cx);
            msg = DEVICE_LOST.to_string();
        }
        self.plugins.hist_mut().outcome = Some((ok, msg.clone()));
        self.set_status(msg, cx);
    }

    /// Records a step of the session (on the shown image) and saves it with the project.
    fn hist_record(&mut self, action: lucem_histology::session::Action, cx: &mut Context<Self>) {
        let name = self.doc.active().map(|i| i.name.clone()).unwrap_or_default();
        self.plugins.hist_mut().session.push(&name, action);
        let Some(folder) = self.folder() else { return };
        let session = self.plugins.hist_mut().session.clone();
        cx.background_spawn(async move {
            let _ = session.save(&folder.join("session.json"));
        })
        .detach();
    }

    /// Whether the image is brightfield (RGB stains) rather than fluorescence.
    fn hist_is_brightfield(&self, image: &str) -> bool {
        !matches!(self.hist_stains(image), StainChoice::Fluorescence(_))
    }

    /// The nucleus detector: a model id, or `None` for the threshold.
    fn hist_set_detector(&mut self, id: Option<String>, cx: &mut Context<Self>) {
        self.plugins.hist_mut().detector = id;
        self.plugins.hist_mut().outcome = None;
        cx.notify();
    }

    /// Stops the running step after its current tile.
    fn hist_cancel(&mut self, cx: &mut Context<Self>) {
        lucem_app_api::data::jobs::cancel(HIST_JOB);
        cx.notify();
    }

    /// Whether a histology step is running.
    fn hist_busy(&self) -> Option<lucem_app_api::data::jobs::Job> {
        lucem_app_api::data::jobs::of(HIST_JOB)
    }

    /// The stains used for `image` (chosen, else guessed: RGB is H-DAB, else fluorescence with
    /// nuclei on the channel named like a nuclear stain, else the first).
    fn hist_stains(&self, image: &str) -> StainChoice {
        if let Some(c) = self.plugins.hist().stains.get(image) {
            return c.clone();
        }
        let Some(p) = self.pyramids.get(image) else { return StainChoice::HDab };
        if p.channels.len() == 3 && p.channels.iter().all(|c| c.range.1 <= 255.0) {
            return StainChoice::HDab;
        }
        let nuclear = p
            .channels
            .iter()
            .position(|c| ["dapi", "hoechst", "nuc", "dna"].iter().any(|k| c.label.to_lowercase().contains(k)))
            .unwrap_or(0);
        StainChoice::Fluorescence(nuclear)
    }

    fn hist_set_stains(&mut self, choice: StainChoice, cx: &mut Context<Self>) {
        if let Some(img) = self.doc.active_image.clone() {
            self.plugins.hist_mut().stains.insert(img, choice);
            cx.notify();
        }
    }

    /// The selected region annotations of the shown image (their outlines, level-0 px, and plane).
    fn hist_selected_regions(&self) -> Vec<(Vec<[f64; 2]>, usize)> {
        let Some(img) = self.doc.active_image.as_deref() else { return Vec::new() };
        self.doc
            .annotations
            .iter()
            .filter(|a| a.image == img && self.sel.shapes.contains(&a.id) && a.shape.is_region())
            .map(|a| (a.shape.outline(), a.z.unwrap_or(0)))
            .collect()
    }

    /// Starts a histology job on the shown image: its id, pyramid and device, and the job (a
    /// second GPU job is refused, saying what runs).
    fn hist_job(
        &mut self,
        what: &str,
        cx: &mut Context<Self>,
    ) -> Option<(
        String,
        Arc<lucem::io::Pyramid>,
        Arc<lucem_app_api::data::device::Device>,
        lucem_app_api::data::jobs::JobHandle,
    )> {
        let image = self.doc.active_image.clone()?;
        let Some(p) = self.pyramids.get(&image).cloned() else {
            self.hist_report(false, "The image is still opening", cx);
            return None;
        };
        if p.pixel_size_um.is_none() {
            self.hist_report(false, "Histology needs the image's pixel size (µm): it has none", cx);
            return None;
        }
        let Some(device) = self.device.clone() else {
            self.ensure_device(cx);
            self.hist_report(false, "Starting the device; try again when it is up", cx);
            return None;
        };
        let job = match lucem_app_api::data::jobs::start(HIST_JOB, what, true) {
            Ok(j) => j,
            Err(e) => {
                self.hist_report(false, format!("Wait: {e}"), cx);
                return None;
            }
        };
        self.plugins.hist_mut().outcome = None;
        cx.notify();
        Some((image, p, device, job))
    }

    /// The analysis of `image` as the engine takes it: its tissue (`Tissue` annotations), cells,
    /// tiles and classifiers.
    fn hist_analysis(&self, image: &str) -> Analysis {
        Analysis {
            tissue: self
                .doc
                .annotations_of(image)
                .filter(|a| a.class == "Tissue" && a.shape.is_region())
                .map(|a| a.shape.outline())
                .collect(),
            cells: self.objects.cells.get(image).map(|c| c.to_vec()).unwrap_or_default(),
            tiles: self.objects.tiles.get(image).map(|t| t.to_vec()).unwrap_or_default(),
            classifier: self.plugins.hist().classifier.clone(),
            tile_classifier: self.plugins.hist().tile_classifier.clone(),
            ..Default::default()
        }
    }

    /// Runs `actions` on the shown image through the engine (the one way a step runs: the same
    /// as `lucem session run` and an agent), in the background as one job; the results come
    /// back into the project and each step done is recorded in the session.
    fn hist_run(&mut self, actions: Vec<Action>, what: &str, cx: &mut Context<Self>) {
        // In a browser page (both `lucem runtime --web` and the standalone GitHub Pages engine
        // worker), histology runs through the page's link (server or engine worker) so it never
        // blocks the browser main thread on `Atomics.wait`.
        #[cfg(target_family = "wasm")]
        if lucem_app_api::data::remote::page_link().is_some() {
            return self.hist_run_on_server(actions, what, cx);
        }
        let z = self.hist_selected_regions().first().map_or(0, |r| r.1);
        let Some((image, p, device, job)) = self.hist_job(what, cx) else { return };
        self.plugins.hist_mut().started = Some(job.id);
        let mut a = self.hist_analysis(&image);
        let (tx, rx) = async_channel::unbounded::<()>();
        let task = cx.background_spawn(async move {
            let mut models = AppModels;
            let mut outcomes = Vec::new();
            let mut error = None;
            {
                let mut progress = |what: &str, f: Option<f32>| {
                    job.set(what, f);
                    let _ = tx.try_send(());
                };
                for action in &actions {
                    let mut ctx = Ctx {
                        client: &device.client,
                        pyramid: &p,
                        z,
                        models: &mut models,
                        progress: &mut progress,
                        cancel: &job.cancel,
                    };
                    match apply(&mut ctx, &mut a, action) {
                        Ok(o) => outcomes.push(o),
                        Err(e) => {
                            error = Some(e.to_string());
                            break;
                        }
                    }
                }
            }
            // The job stays open until its results are in the project (see below)
            (a, actions, outcomes, error, job)
        });
        // Redrawn as the job moves on
        cx.spawn(async move |this, cx| {
            while rx.recv().await.is_ok() {
                if this.update(cx, |_, cx| cx.notify()).is_err() {
                    return;
                }
            }
        })
        .detach();
        cx.spawn(async move |this, cx| {
            let (a, actions, outcomes, error, job) = task.await;
            let result =
                this.update(cx, |s, cx| s.hist_take(image, a, &actions[..outcomes.len()], &outcomes, error, cx));
            // What an agent waiting on the job reads: each step's outcome, the shapes made
            job.finish(result.unwrap_or_else(|e| Err(e.to_string())));
            drop(job);
        })
        .detach();
    }

    /// [`Self::hist_run`] in the page a container serves: each step runs in the server's `hist`
    /// plugin (the page's tissue regions sent with the first, as people edited them); the
    /// regions and objects come back into the project as a local run's do. Pixel-class and
    /// density maps stay on the server for now (their summaries are reported).
    #[cfg(target_family = "wasm")]
    fn hist_run_on_server(&mut self, actions: Vec<Action>, what: &str, cx: &mut Context<Self>) {
        let z = self.hist_selected_regions().first().map_or(0, |r| r.1);
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(link) = lucem_app_api::data::remote::page_link() else { return };
        let served = self
            .pyramids
            .get(&image)
            .and_then(|p| p.path.as_ref())
            .map(|p| p.to_string_lossy().into_owned())
            .and_then(|p| lucem_app_api::data::remote::split_remote(&p).map(|(_, s)| s.to_string()));
        let Some(path) = served else {
            return self.hist_report(
                false,
                "Histology in the page runs on the server's images: open one from the server",
                cx,
            );
        };
        let job = match lucem_app_api::data::jobs::start(HIST_JOB, what, false) {
            Ok(j) => j,
            Err(e) => return self.hist_report(false, format!("Wait: {e}"), cx),
        };
        self.plugins.hist_mut().started = Some(job.id);
        self.plugins.hist_mut().outcome = None;
        let mut a = self.hist_analysis(&image);
        let what = what.to_string();
        cx.notify();
        cx.spawn(async move |this, cx| {
            let (mut outcomes, mut error) = (Vec::new(), None);
            let mut cell_count = 0usize;
            let mut tile_count = 0usize;
            for (i, action) in actions.iter().enumerate() {
                if job.cancelled() {
                    error = Some("cancelled".to_string());
                    break;
                }
                job.set(&format!("{what} on the server ({}/{})", i + 1, actions.len()), None);
                let _ = this.update(cx, |_, cx| cx.notify());
                let mut body = serde_json::json!({ "path": path, "z": z, "action": action });
                if i == 0 {
                    body["tissue"] = serde_json::json!(a.tissue);
                }
                let answer =
                    link.plugin_call(lucem_histology::service::PLUGIN, "apply", &body).await.map_err(|e| e.to_string());
                match answer.and_then(|r| {
                    serde_json::from_value::<Outcome>(r["outcome"].clone()).map(|o| (o, r)).map_err(|e| e.to_string())
                }) {
                    Ok((o, r)) => {
                        if let Ok(regions) = serde_json::from_value(r["regions"].clone()) {
                            a.tissue = regions;
                        }
                        cell_count = r["cells"].as_u64().unwrap_or(0) as usize;
                        tile_count = r["tiles"].as_u64().unwrap_or(0) as usize;
                        outcomes.push(o);
                    }
                    Err(e) => {
                        error = Some(e);
                        break;
                    }
                }
            }
            if !outcomes.is_empty() {
                // Record authoritative server counts immediately — canvas renders full-fidelity
                // overlays via server-side `hist/raster` viewport PNGs (QuPath/Cytomine pattern),
                // so the browser never freezes downloading 10k–1M JSON polygons!
                let _ = this.update(cx, |s, _| {
                    if cell_count > 0 {
                        s.objects.remote_cells.insert(image.clone(), cell_count);
                    } else {
                        s.objects.remote_cells.remove(&image);
                    }
                    if tile_count > 0 {
                        s.objects.remote_tiles.insert(image.clone(), tile_count);
                    } else {
                        s.objects.remote_tiles.remove(&image);
                    }
                });
                // Fetch a compact simplified sample (1 single fast RPC, <= 2,500 objects) for
                // instant Analyze Region LOD summaries & quick readout inspection.
                if cell_count > 0 {
                    if let Ok(found) = server_objects_sample(&link, &path, "cells", 2_500).await {
                        a.cells = found;
                    }
                }
                if tile_count > 0 {
                    if let Ok(found) = server_objects_sample(&link, &path, "tiles", 2_500).await {
                        a.tiles = found;
                    }
                }
            }
            let result =
                this.update(cx, |s, cx| s.hist_take(image, a, &actions[..outcomes.len()], &outcomes, error, cx));
            job.finish(result.unwrap_or_else(|e| Err(e.to_string())));
        })
        .detach();
    }

    /// Takes a run's results into the project: objects, classifiers, tissue annotations, maps;
    /// records each step done and reports.
    fn hist_take(
        &mut self,
        image: String,
        a: Analysis,
        done: &[Action],
        outcomes: &[Outcome],
        error: Option<String>,
        cx: &mut Context<Self>,
    ) -> Result<serde_json::Value, String> {
        let before: std::collections::HashSet<String> = self.doc.annotations.iter().map(|a| a.id.clone()).collect();
        for action in done {
            match action {
                Action::Tissue { .. } if !a.tissue.is_empty() => {
                    let mut commands = Vec::new();
                    if self.doc.class("Tissue").is_none() {
                        commands.push(Command::SetClass {
                            class: ClassDoc {
                                name: "Tissue".into(),
                                color: [120, 200, 120],
                                visible: true,
                                opacity: 1.0,
                            },
                        });
                    }
                    let annotations: Vec<Annotation> = a
                        .tissue
                        .iter()
                        .map(|o| Annotation {
                            id: String::new(),
                            image: image.clone(),
                            shape: Shape::Polygon { points: o.clone() },
                            class: "Tissue".into(),
                            note: String::new(),
                            z: None,
                        })
                        .collect();
                    commands.push(Command::AddAnnotations { annotations });
                    let _ = self.execute(Command::Batch { commands }, cx);
                }
                Action::PixelClasses { classifier, .. } => {
                    if let Some(m) = &a.class_map {
                        let colors: Vec<[u8; 3]> = m
                            .classes
                            .iter()
                            .map(|c| self.doc.class(c).map(|c| c.color).unwrap_or_else(|| hashed_color(c)))
                            .collect();
                        let mut bgra = vec![0u8; m.width * m.height * 4];
                        for (i, &k) in m.map.iter().enumerate() {
                            if k != 0 {
                                let [r, g, b] = colors[k as usize - 1];
                                bgra[i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, 110]);
                            }
                        }
                        let rect = [m.origin[0], m.origin[1], m.width as f64 * m.ds, m.height as f64 * m.ds];
                        let layer = ClassMap {
                            rect,
                            width: m.width,
                            height: m.height,
                            ds: m.ds,
                            map: m.map.clone(),
                            classes: m.classes.clone(),
                            areas: m.areas.clone(),
                            image: lucem_app_api::view::bgra_image(m.width, m.height, bgra),
                        };
                        self.objects.class_maps.insert(image.clone(), layer);
                        self.plugins.hist_mut().pixel_classifier = Some(classifier.clone());
                        self.objects.show_maps = true;
                    }
                }
                Action::Density { .. } => {
                    if let Some(d) = &a.density {
                        let mut bgra = vec![0u8; d.map.width * d.map.height * 4];
                        for (i, &v) in d.map.values.iter().enumerate() {
                            if v > 0.0 {
                                let t = v / d.max;
                                let [r, g, b] = lucem_app_api::view::ColormapLut::Inferno.sample_rgb(t);
                                bgra[i * 4..i * 4 + 4].copy_from_slice(&[b, g, r, (90.0 + 120.0 * t) as u8]);
                            }
                        }
                        let rect = [
                            d.map.origin[0],
                            d.map.origin[1],
                            d.map.width as f64 * d.map.ds,
                            d.map.height as f64 * d.map.ds,
                        ];
                        self.objects.density_maps.insert(
                            image.clone(),
                            DensityLayer {
                                rect,
                                max: d.max,
                                label: d.label.clone(),
                                image: lucem_app_api::view::bgra_image(d.map.width, d.map.height, bgra),
                            },
                        );
                        self.objects.show_maps = true;
                    }
                }
                _ => {}
            }
            self.hist_record(action.clone(), cx);
        }
        if !done.is_empty() {
            for (map, list) in [(&mut self.objects.cells, a.cells), (&mut self.objects.tiles, a.tiles)] {
                if list.is_empty() {
                    map.remove(&image);
                } else {
                    map.insert(image.clone(), std::sync::Arc::new(list));
                }
            }
            self.plugins.hist_mut().classifier = a.classifier;
            self.plugins.hist_mut().tile_classifier = a.tile_classifier;
            self.objects.rev += 1;
            self.hist_persist(vec![image], cx);
        }
        let said: Vec<String> = outcomes.iter().map(Outcome::summary).collect();
        // The shapes the steps made (tissue regions), for whoever asked
        let created: Vec<serde_json::Value> = self
            .doc
            .annotations
            .iter()
            .filter(|a| !before.contains(&a.id))
            .map(|a| {
                let (x0, y0, x1, y1) = a.shape.bounds();
                serde_json::json!({ "id": a.id, "class": a.class, "bbox_px": [x0, y0, x1, y1] })
            })
            .collect();
        let result = match error {
            Some(e) if e.contains("cancelled") => {
                self.hist_report(false, "Cancelled: what was there before is kept", cx);
                Err("cancelled: what was there before is kept".to_string())
            }
            Some(e) => {
                let msg = if said.is_empty() { e } else { format!("{}; then: {e}", said.join("; ")) };
                self.hist_report(false, msg.clone(), cx);
                Err(msg)
            }
            None => {
                self.hist_report(true, said.join("; "), cx);
                Ok(serde_json::json!({ "summary": said.join("; "), "steps": outcomes, "created": created }))
            }
        };
        cx.notify();
        result
    }

    /// Fits the stains to the (first) selected region.
    fn hist_estimate_stains(&mut self, cx: &mut Context<Self>) {
        let Some((outline, z)) = self.hist_selected_regions().into_iter().next() else {
            return self.hist_report(
                false,
                "Select a region with both stains (and some background) to fit the stains to",
                cx,
            );
        };
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(p) = self.pyramids.get(&image).cloned() else { return };
        if p.channels.len() < 3 {
            return self.hist_report(false, "Stains are fitted to RGB (brightfield) images", cx);
        }
        let names = match self.hist_stains(&image) {
            StainChoice::HE => ("Hematoxylin".to_string(), "Eosin".to_string()),
            _ => ("Hematoxylin".to_string(), "DAB".to_string()),
        };
        let job = match lucem_app_api::data::jobs::start(HIST_JOB, "Fitting the stains", false) {
            Ok(j) => j,
            Err(e) => return self.hist_report(false, format!("Wait: {e}"), cx),
        };
        let task = cx.background_spawn(async move {
            let _job = job;
            let (x0, y0, x1, y1) = lucem::objects::polygon::bounds(&outline);
            let level = (0..p.levels.len())
                .find(|&l| (x1 - x0).max(y1 - y0) / p.levels[l].downsample <= 2048.0)
                .unwrap_or(p.coarsest());
            let l = &p.levels[level];
            let (x, y) = ((x0.max(0.0) / l.downsample) as usize, (y0.max(0.0) / l.downsample) as usize);
            let (w, h) = (
                ((x1 - x0) / l.downsample).ceil().max(1.0) as usize,
                ((y1 - y0) / l.downsample).ceil().max(1.0) as usize,
            );
            let planes: Vec<Vec<f32>> = (0..3)
                .map(|c| p.read_region_at(level, c, z, x, y, w, h).map_err(|e| e.to_string()))
                .collect::<Result<_, _>>()?;
            let scale: Vec<f32> = (0..3).map(|c| 255.0 / p.channels[c].range.1.max(1e-6)).collect();
            let rgb: Vec<u8> = (0..w * h)
                .flat_map(|i| (0..3).map(move |c| (i, c)))
                .map(|(i, c)| (planes[c][i] * scale[c]).round().clamp(0.0, 255.0) as u8)
                .collect();
            let bg = estimate_background(&rgb);
            estimate_macenko(&rgb, bg, (&names.0, &names.1), 0.15, 1.0).map_err(|e| e.to_string())
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| {
                match r {
                    Ok(v) => {
                        let msg = format!(
                            "Stains fitted: {}",
                            v.stains
                                .iter()
                                .take(2)
                                .map(|st| format!("{} ({:.2}, {:.2}, {:.2})", st.name, st.od[0], st.od[1], st.od[2]))
                                .collect::<Vec<_>>()
                                .join(", ")
                        );
                        s.plugins.hist_mut().stains.insert(image, StainChoice::Estimated(v));
                        s.hist_report(true, msg, cx);
                    }
                    Err(e) => s.hist_report(false, format!("Fitting the stains: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Finds the tissue at a coarse level; its regions become `Tissue` annotations.
    fn hist_detect_tissue(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let brightfield = !matches!(self.hist_stains(&image), StainChoice::Fluorescence(_));
        self.hist_run(
            vec![Action::Tissue { settings: lucem_hist::tissue::TissueSettings { brightfield, ..Default::default() } }],
            "Finding the tissue",
            cx,
        );
    }

    /// Detects cells inside the selected region annotations (tile by tile on the device); they
    /// replace the image's cells inside those regions.
    fn hist_detect_cells(&mut self, cx: &mut Context<Self>) {
        let regions = self.hist_selected_regions();
        if regions.is_empty() {
            return self.hist_report(false, "Select one or more region annotations (or draw one) to find cells in", cx);
        }
        let stains = self.doc.active_image.as_deref().map(|i| self.hist_stains(i)).unwrap_or(StainChoice::HDab);
        // A model plugin finds the nuclei, when one is chosen
        if let Some(id) = self.plugins.hist().detector.clone() {
            let id = &id;
            match self.ml.nucleus_models().into_iter().find(|(_, m)| &m.id == id) {
                None => {
                    return self.hist_report(
                        false,
                        format!("The nucleus model {id:?} is not found: Settings → Models (or choose Threshold)"),
                        cx,
                    );
                }
                Some((_, m)) if !m.installed => {
                    return self.hist_report(
                        false,
                        format!("{} is not installed: Settings → Models → Install", m.name),
                        cx,
                    );
                }
                Some(_) => {}
            }
        }
        let model = self.plugins.hist_mut().detector.clone();
        let auto =
            model.is_none() && self.plugins.hist_mut().auto_threshold && matches!(stains, StainChoice::Fluorescence(_));
        let action = Action::Cells {
            within: Within::Regions { outlines: regions.into_iter().map(|(o, _)| o).collect() },
            staining: stains.staining(),
            detection: self.plugins.hist_mut().detection.clone(),
            auto_threshold: auto,
            model: model.clone(),
        };
        self.hist_run(vec![action], if model.is_some() { "Finding cells with the model" } else { "Finding cells" }, cx);
    }

    /// The shown image's classed annotations an object classifier learns from (regions and
    /// points; not `Tissue`, `Region`, `Measurement`, `Hotspot`).
    fn hist_examples(&self, image: &str) -> Vec<Example> {
        self.doc
            .annotations_of(image)
            .filter(|a| !NOT_TRAINING.contains(&a.class.as_str()))
            .filter_map(|a| match &a.shape {
                Shape::Point { x, y } => Some(Example::Point([*x, *y], a.class.clone())),
                s if s.is_region() => Some(Example::Region(s.outline(), a.class.clone())),
                _ => None,
            })
            .collect()
    }

    /// Trains Random Trees on the shown image's cells (and, separately, its superpixel tiles)
    /// from its classed annotations; applying them is the step (the engine).
    fn hist_train_classifier(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let examples = self.hist_examples(&image);
        let mut actions = Vec::new();
        let mut errors = Vec::new();
        for tiles in [false, true] {
            let list = if tiles { self.objects.tiles.get(&image) } else { self.objects.cells.get(&image) };
            let Some(objects) = list.filter(|c| !c.is_empty()) else { continue };
            match train_random_trees(
                objects,
                &examples,
                &FeatureChoice::All,
                false,
                None,
                &lucem_hist::forest::ForestSettings::default(),
            ) {
                Ok(classifier) => actions.push(Action::ClassifyObjects { classifier, tiles }),
                Err(e) => errors.push(format!("{}: {e}", if tiles { "tiles" } else { "cells" })),
            }
        }
        if actions.is_empty() {
            return self.hist_report(
                false,
                if errors.is_empty() {
                    "Find cells or superpixels first".to_string()
                } else {
                    format!("{} — draw regions or points of each class over the objects, then train", errors.join("; "))
                },
                cx,
            );
        }
        self.hist_run(actions, "Classifying", cx);
    }

    /// Intensity classes of the shown image's cells.
    fn hist_apply_intensity(&mut self, cx: &mut Context<Self>) {
        let thresholds = self.plugins.hist_mut().intensity.clone();
        self.hist_run(vec![Action::Intensity { thresholds }], "Scoring intensity", cx);
    }

    /// The `count` densest places of the shown image's cells (within 50 µm) as point
    /// annotations of class `Hotspot`.
    fn hist_hotspots(&mut self, count: usize, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(um) = self.pyramids.get(&image).and_then(|p| p.pixel_size_um) else { return };
        let Some(cells) = self.objects.cells.get(&image).filter(|c| !c.is_empty()) else {
            return self.hist_report(false, "Find cells first", cx);
        };
        let b = cells.iter().map(|c| c.centroid).fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
            (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
        });
        let s = lucem_hist::density::DensitySettings { pixel_um: 10.0, radius_um: 50.0, ..Default::default() };
        let map = lucem_hist::density::density_map(cells, (b.0, b.1, b.2 + 1.0, b.3 + 1.0), um, &s);
        let spots = lucem_hist::density::hotspots(&map, count, 200.0, 1.0, um);
        let mut commands = Vec::new();
        if self.doc.class("Hotspot").is_none() {
            commands.push(Command::SetClass {
                class: ClassDoc { name: "Hotspot".into(), color: [255, 80, 200], visible: true, opacity: 1.0 },
            });
        }
        let annotations: Vec<Annotation> = spots
            .iter()
            .map(|(p, v)| Annotation {
                id: String::new(),
                image: image.clone(),
                shape: Shape::Point { x: p[0], y: p[1] },
                class: "Hotspot".into(),
                note: format!("{v:.0} cells within 50 µm"),
                z: None,
            })
            .collect();
        let n = annotations.len();
        commands.push(Command::AddAnnotations { annotations });
        if self.execute(Command::Batch { commands }, cx).is_ok() {
            self.hist_report(true, format!("{n} hotspot(s) marked"), cx);
        }
    }

    /// Writes the shown image's analysis to its output store (in the background): inside its
    /// OME-Zarr when it can be written, else `<project>/analysis/<image>.lucem.zarr` —
    /// `labels/cells`, `labels/nuclei`, `lucem/cells.parquet`, `lucem/tiles.parquet`,
    /// `lucem/shapes.parquet` (GeoParquet), `lucem/provenance.json` (the session, the pipeline,
    /// the version).
    fn hist_export(&mut self, cx: &mut Context<Self>) {
        #[cfg(target_family = "wasm")]
        return self.hist_report(false, "Exporting is done by the desktop app or the server for now", cx);
        #[cfg(not(target_family = "wasm"))]
        self.hist_export_native(cx);
    }

    #[cfg(not(target_family = "wasm"))]
    fn hist_export_native(&mut self, cx: &mut Context<Self>) {
        let Some(img) = self.doc.active().cloned() else { return };
        let Some(p) = self.pyramids.get(&img.id).cloned() else { return };
        let Some(um) = p.pixel_size_um else {
            return self.hist_report(false, "Export needs the image's pixel size (µm)", cx);
        };
        let cells = self.objects.cells.get(&img.id).cloned().unwrap_or_default();
        let tiles = self.objects.tiles.get(&img.id).cloned().unwrap_or_default();
        if cells.is_empty() && tiles.is_empty() {
            return self.hist_report(false, "Find cells or superpixels first: there is nothing to export", cx);
        }
        let folder = self.folder();
        let image_path = lucem_app_api::domain::project::ProjectDoc::resolve(&img.path, folder.as_deref());
        let fallback = folder.clone().or_else(|| std::env::current_dir().ok()).unwrap_or_default().join("analysis");
        let hier = self.hierarchy(&img.id);
        let cell_regions = hier.object_parent.clone();
        let tile_h = lucem_app_api::domain::hierarchy::Hierarchy::build(self.doc.annotations_of(&img.id), &tiles);
        let tile_regions = tile_h.object_parent.clone();
        let regions: Vec<(String, String, Vec<[f64; 2]>)> = self
            .doc
            .annotations_of(&img.id)
            .filter(|a| a.shape.is_region())
            .map(|a| (a.id.clone(), a.class.clone(), a.shape.outline()))
            .collect();
        self.hist_record(lucem_histology::session::Action::Export, cx);
        let provenance = serde_json::json!({
            "lucem": env!("CARGO_PKG_VERSION"),
            "run": "lucem app",
            "session": self.plugins.hist_mut().session,
            "pipeline": self.doc.graph,
        });
        let job = match lucem_app_api::data::jobs::start("export", "Exporting", false) {
            Ok(j) => j,
            Err(e) => return self.hist_report(false, format!("Wait: {e}"), cx),
        };
        cx.notify();
        let name = img.name.clone();
        let task = cx.background_spawn(async move {
            use lucem_histology::output;
            let _job = job;
            let store = output::store_for(&image_path, &name, &fallback);
            if store != image_path {
                output::ensure_group(&store).map_err(|e| e.to_string())?;
            }
            if !cells.is_empty() {
                output::write_objects(&store, "cells", &cells, &cell_regions, um).map_err(|e| e.to_string())?;
                output::write_labels(&store, "cells", &cells, false, (p.width(), p.height()), Some(um))
                    .map_err(|e| e.to_string())?;
                output::write_labels(&store, "nuclei", &cells, true, (p.width(), p.height()), Some(um))
                    .map_err(|e| e.to_string())?;
            }
            if !tiles.is_empty() {
                output::write_objects(&store, "tiles", &tiles, &tile_regions, um).map_err(|e| e.to_string())?;
            }
            let shapes: Vec<output::RegionShape> =
                regions.iter().map(|(id, class, o)| output::RegionShape { id, class, outline: o }).collect();
            output::write_shapes(&store, &[cells.as_slice(), tiles.as_slice()].concat(), &shapes)
                .map_err(|e| e.to_string())?;
            output::write_provenance(&store, &image_path, &provenance).map_err(|e| e.to_string())?;
            Ok::<_, String>((store, cells.len(), tiles.len()))
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| {
                match r {
                    Ok((store, c, t)) => s.hist_report(
                        true,
                        format!(
                            "{c} cells, {t} tiles → {} (labels, Parquet tables, GeoParquet shapes, provenance)",
                            lucem_app_api::domain::paths::short_path(&store)
                        ),
                        cx,
                    ),
                    Err(e) => s.hist_report(false, format!("Export failed: {e}"), cx),
                }
                cx.notify();
            });
        })
        .detach();
    }

    fn hist_clear(&mut self, cx: &mut Context<Self>) {
        if let Some(img) = self.doc.active_image.clone() {
            self.objects.cells.remove(&img);
            self.objects.tiles.remove(&img);
            self.objects.remote_cells.remove(&img);
            self.objects.remote_tiles.remove(&img);
            self.objects.rev += 1;
            self.hist_persist(vec![img], cx);
            self.hist_report(true, "Cells and tiles cleared", cx);
            cx.notify();
        }
    }

    /// Writes the histology settings and the objects of `images` into the project's folder (in
    /// the background); nothing until the project is saved somewhere.
    fn hist_persist(&mut self, images: Vec<String>, cx: &mut Context<Self>) {
        let Some(folder) = self.folder() else { return };
        let doc = HistDoc {
            stains: self.plugins.hist_mut().stains.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
            detection: self.plugins.hist_mut().detection.clone(),
            auto_threshold: self.plugins.hist_mut().auto_threshold,
            intensity: Some(self.plugins.hist_mut().intensity.clone()),
            classifier: self.plugins.hist_mut().classifier.clone(),
            tile_classifier: self.plugins.hist_mut().tile_classifier.clone(),
            superpixel: self.plugins.hist_mut().superpixel.clone(),
            pixel_classifier: self.plugins.hist_mut().pixel_classifier.clone(),
            pixel_um: self.plugins.hist_mut().pixel_um,
            density: self.plugins.hist_mut().density.clone(),
            detector: self.plugins.hist_mut().detector.clone(),
        };
        // The objects are the app's (saved with its object layers)
        self.objects_persist(images, cx);
        let task = cx.background_spawn(async move {
            std::fs::create_dir_all(histology_dir(&folder)).map_err(|e| e.to_string())?;
            let text = serde_json::to_string_pretty(&doc).map_err(|e| e.to_string())?;
            std::fs::write(histology_dir(&folder).join("settings.json"), text).map_err(|e| e.to_string())?;
            Ok::<_, String>(())
        });
        cx.spawn(async move |this, cx| {
            if let Err(e) = task.await {
                let _ = this.update(cx, |s, cx| s.set_status(format!("Histology not saved: {e}"), cx));
            }
        })
        .detach();
    }

    /// Saves every image's histology (when the project is saved somewhere new).
    fn hist_persist_all(&mut self, cx: &mut Context<Self>) {
        let images: Vec<String> = self.doc.images.iter().map(|i| i.id.clone()).collect();
        self.hist_persist(images, cx);
    }

    /// Reads the project's histology (in the background) after it opens.
    fn hist_load(&mut self, cx: &mut Context<Self>) {
        *self.plugins.hist_mut() = HistState::default();
        let Some(folder) = self.folder() else { return };
        let task = cx.background_spawn(async move { load_folder(&folder) });
        cx.spawn(async move |this, cx| {
            let (st, errors) = task.await;
            let _ = this.update(cx, |s, cx| {
                *s.plugins.hist_mut() = st;
                if !errors.is_empty() {
                    s.set_status(format!("Histology not read: {}", errors.join("; ")), cx);
                }
                cx.notify();
            });
        })
        .detach();
    }

    /// Trains the pixel classifier from the shown image's classed regions and brush strokes;
    /// classing the selected regions (or where it was trained) is the step (the engine): the
    /// class map becomes a layer and its areas are measured.
    fn hist_train_pixels(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let training: Vec<Annotation> = self
            .doc
            .annotations_of(&image)
            .filter(|a| {
                matches!(a.shape, Shape::Stroke { erase: true, .. })
                    || (!NOT_TRAINING.contains(&a.class.as_str())
                        && (a.shape.is_region() || matches!(a.shape, Shape::Stroke { erase: false, .. })))
            })
            .cloned()
            .collect();
        let classes: Vec<String> = training
            .iter()
            .filter(|a| !matches!(a.shape, Shape::Stroke { erase: true, .. }))
            .map(|a| a.class.clone())
            .collect::<std::collections::BTreeSet<_>>()
            .into_iter()
            .collect();
        if classes.len() < 2 {
            return self.hist_report(
                false,
                "Draw regions or brush strokes of at least two classes (Tumor, Stroma, …) to train a pixel classifier",
                cx,
            );
        }
        let selected: Vec<Annotation> = self
            .doc
            .annotations_of(&image)
            .filter(|a| self.sel.shapes.contains(&a.id) && a.shape.is_region() && !classes.contains(&a.class))
            .cloned()
            .collect();
        let target_um = self.plugins.hist_mut().pixel_um;
        let z = training.iter().find_map(|a| a.z).unwrap_or(0);
        let Some((_image, p, device, job)) = self.hist_job("Training the pixel classifier", cx) else { return };
        let task = cx.background_spawn(async move {
            let _job = job;
            let um = p.pixel_size_um.unwrap_or(1.0);
            let train_b = union_bounds(training.iter().map(|a| a.shape.outline())).ok_or("nothing to train on")?;
            let level = lucem_histology::engine::level_for(
                &p,
                um,
                target_um,
                train_b.2 - train_b.0,
                train_b.3 - train_b.1,
                4096.0,
            );
            let (channels, [x, y, w, h], ds) =
                lucem_histology::engine::read_channels(&p, level, z, train_b).map_err(|e| e.to_string())?;
            let refs: Vec<(String, &[f32])> = channels.iter().map(|(n, v)| (n.clone(), v.as_slice())).collect();
            let mut labels = vec![0u8; w * h];
            for (k, class) in classes.iter().enumerate() {
                let list: Vec<&Annotation> = training
                    .iter()
                    .filter(|a| &a.class == class || matches!(a.shape, Shape::Stroke { erase: true, .. }))
                    .collect();
                let m = lucem_app_api::domain::annotation::rasterize(&list, Some(class), x, y, w, h, ds);
                for (l, v) in labels.iter_mut().zip(m) {
                    if v != 0 {
                        *l = k as u8 + 1;
                    }
                }
            }
            let c = lucem_hist::pixel::train(
                &device.client,
                &refs,
                w,
                h,
                &labels,
                &classes,
                &lucem_hist::pixel::PixelTraining::default(),
            )
            .map_err(|e| e.to_string())?;
            // Where it classes: the selected regions, else where it was trained
            let within = if selected.is_empty() {
                Within::Regions {
                    outlines: vec![vec![
                        [train_b.0, train_b.1],
                        [train_b.2, train_b.1],
                        [train_b.2, train_b.3],
                        [train_b.0, train_b.3],
                    ]],
                }
            } else {
                Within::Regions { outlines: selected.iter().map(|a| a.shape.outline()).collect() }
            };
            Ok::<_, String>((c, within))
        });
        cx.spawn(async move |this, cx| {
            let r = task.await;
            let _ = this.update(cx, |s, cx| match r {
                Ok((classifier, within)) => s.hist_run(
                    vec![Action::PixelClasses { classifier, pixel_um: target_um, within }],
                    "Classing pixels",
                    cx,
                ),
                Err(e) => s.hist_report(false, format!("Pixel classifier: {e}"), cx),
            });
        })
        .detach();
    }

    /// The shown image's class map as region annotations of its classes (undoable).
    fn hist_class_regions(&mut self, cx: &mut Context<Self>) {
        let Some(image) = self.doc.active_image.clone() else { return };
        let Some(m) = self.objects.class_maps.get(&image) else {
            return self.hist_report(false, "Train the pixel classifier first", cx);
        };
        let um = self.pyramids.get(&image).and_then(|p| p.pixel_size_um).unwrap_or(1.0);
        let px_um2 = (m.ds * um) * (m.ds * um);
        // Pieces under 100 µm² dropped, holes under 100 µm² filled
        let min_px = (100.0 / px_um2).max(4.0);
        let grid = lucem_hist::raster::Grid::new(m.width, m.height, [m.rect[0], m.rect[1]], m.ds);
        let mut annotations = Vec::new();
        for (k, class) in m.classes.iter().enumerate() {
            for poly in lucem_hist::pixel::class_regions(&m.map, grid, k as u8 + 1, min_px, min_px) {
                annotations.push(Annotation {
                    id: String::new(),
                    image: image.clone(),
                    shape: Shape::Polygon { points: poly },
                    class: class.clone(),
                    note: "pixel classifier".into(),
                    z: None,
                });
            }
        }
        if annotations.is_empty() {
            return self.hist_report(false, "The class map has no region large enough", cx);
        }
        let n = annotations.len();
        if self.execute(Command::AddAnnotations { annotations }, cx).is_ok() {
            self.hist_report(
                true,
                format!("{n} class region(s) added (note \"pixel classifier\"); Ctrl+Z removes them"),
                cx,
            );
        }
    }

    fn hist_remove_maps(&mut self, cx: &mut Context<Self>) {
        if let Some(img) = self.doc.active_image.clone() {
            self.objects.class_maps.remove(&img);
            self.objects.density_maps.remove(&img);
            self.objects.rev += 1;
            cx.notify();
        }
    }

    /// SLIC superpixels inside the selected regions: tiles with measurements, classified by the
    /// tile classifier when there is one; they replace the tiles inside those regions.
    fn hist_superpixels(&mut self, cx: &mut Context<Self>) {
        let regions = self.hist_selected_regions();
        if regions.is_empty() {
            return self.hist_report(false, "Select one or more region annotations to cut into superpixels", cx);
        }
        let action = Action::Superpixels {
            within: Within::Regions { outlines: regions.into_iter().map(|(o, _)| o).collect() },
            settings: self.plugins.hist_mut().superpixel.clone(),
            pixel_um: self.plugins.hist_mut().pixel_um,
        };
        self.hist_run(vec![action], "Making superpixels", cx);
    }

    /// The density map of the shown image's cells as a layer (transparent where it is 0).
    fn hist_density(&mut self, cx: &mut Context<Self>) {
        let settings = self.plugins.hist_mut().density.clone();
        self.hist_run(vec![Action::Density { settings }], "Making the density map", cx);
    }
}

fn union_bounds(outlines: impl Iterator<Item = Vec<[f64; 2]>>) -> Option<(f64, f64, f64, f64)> {
    outlines
        .map(|o| lucem::objects::polygon::bounds(&o))
        .reduce(|a, b| (a.0.min(b.0), a.1.min(b.1), a.2.max(b.2), a.3.max(b.3)))
}

/// Fetches a compact simplified sample of `kind` (`cells`, `tiles`) in 1 single RPC for quick
/// Analyze Region LOD summaries without downloading 10k–1M full polygons to the browser.
#[cfg(target_family = "wasm")]
async fn server_objects_sample(
    link: &lucem_app_api::data::remote::PageLink,
    path: &str,
    kind: &str,
    limit: usize,
) -> Result<Vec<lucem::objects::HistObject>, String> {
    let mut answer = link
        .plugin_call(
            lucem_histology::service::PLUGIN,
            "objects",
            &serde_json::json!({ "path": path, "kind": kind, "offset": 0, "limit": limit, "simplify": true }),
        )
        .await
        .map_err(|e| e.to_string())?;
    let raw = answer.get_mut("objects").map(serde_json::Value::take).unwrap_or_default();
    serde_json::from_value(raw).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn histology_is_read_back_from_the_project_folder() {
        let folder = std::env::temp_dir().join(format!("lucem-hist-roundtrip-{}", std::process::id()));
        std::fs::create_dir_all(histology_dir(&folder)).unwrap();
        let doc = HistDoc {
            stains: [("img1".to_string(), StainChoice::Fluorescence(2))].into_iter().collect(),
            auto_threshold: false,
            pixel_um: 4.0,
            ..Default::default()
        };
        std::fs::write(histology_dir(&folder).join("settings.json"), serde_json::to_string(&doc).unwrap()).unwrap();
        let (st, errors) = load_folder(&folder);
        std::fs::remove_dir_all(&folder).ok();
        assert!(errors.is_empty(), "{errors:?}");
        assert_eq!(st.stains.get("img1"), Some(&StainChoice::Fluorescence(2)));
        assert!(!st.auto_threshold);
        assert_eq!(st.pixel_um, 4.0);
    }
}
