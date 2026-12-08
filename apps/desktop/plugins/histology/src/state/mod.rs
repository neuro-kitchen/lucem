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
    /// The recipe card open in the Histology panel (the one the tools follow), and whether it is
    /// folded (every card closed).
    pub recipe: Recipe,
    pub recipe_folded: bool,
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

/// The analysis session of a project: `.lucem/session.json` (what happened); one kept in the
/// folder by an earlier version moves there once.
pub(crate) fn session_file(folder: &Path) -> PathBuf {
    use kitchen_shell::project::ProjectLayout;
    let layout = ProjectLayout::new(folder, "lucem");
    let file = layout.session_file();
    if layout.ensure().is_ok() {
        let _ = ProjectLayout::adopt(&folder.join("session.json"), &file);
    }
    file
}

/// The histology settings and session of a project folder.
pub(crate) fn load_folder(folder: &Path) -> (HistState, Vec<String>) {
    let mut st = HistState::default();
    let mut errors = Vec::new();
    let dir = histology_dir(folder);
    let session_path = session_file(folder);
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
            recipe_folded: false,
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

mod store_impl;
#[allow(unused_imports)]
pub use store_impl::*;
mod server;
#[allow(unused_imports)]
pub use server::*;
mod pixels;
#[allow(unused_imports)]
pub use pixels::*;
