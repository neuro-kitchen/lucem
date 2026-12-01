//! What a model program implements, as dsp-kitchen's sorters implement their `Sorter`: its
//! manifest (each model's parameters as a JSON Schema, [`crate::ModelInfo::parameters`]),
//! installing a model or its runtime, and answering the protocol's requests. One `main`
//! (`lucem-model-cli`) runs any [`ModelFamily`]: the command line, `serve` with its requests and
//! events, progress, errors; a program is its family's table and a call.

use crate::{InstancesResult, PluginInfo, Prompt, RasterRef, SegmentResult};

/// How a family reports what it is doing: a stage, and the fraction done when known (0–1).
pub type Progress<'a> = &'a mut dyn FnMut(&str, Option<f32>);

/// [`crate::Request::Segment`]'s fields: masks of what the prompts point at.
#[derive(Debug, Clone, Copy)]
pub struct SegmentRequest<'a> {
    pub model: &'a str,
    pub image: &'a RasterRef,
    /// The image's content: the same key lets a model reuse what it computed for it.
    pub image_key: &'a str,
    pub prompts: &'a [Prompt],
    pub multimask: bool,
    pub out_dir: &'a str,
}

/// [`crate::Request::Instances`]'s fields: every object of an image as labels.
#[derive(Debug, Clone, Copy)]
pub struct InstancesRequest<'a> {
    pub model: &'a str,
    pub image: &'a RasterRef,
    pub pixel_um: Option<f64>,
    pub out_dir: &'a str,
}

/// A model family, as its program serves it. Loaded models are the family's to keep between
/// requests.
pub trait ModelFamily {
    /// The program (`lucem-ml-sam`).
    fn program(&self) -> &'static str;
    /// What it is, for its usage text (`Segment Anything for lucem`).
    fn about(&self) -> &'static str;
    /// The licence of the program and its models (SPDX).
    fn licence(&self) -> &'static str;

    /// The manifest: the models, whether each is installed, the runtime.
    fn info(&self) -> PluginInfo;

    /// Downloads and verifies a model's weights, or the runtime ([`crate::RUNTIME_ID`] and the
    /// family's own runtime ids).
    fn install(&self, id: &str, progress: Progress<'_>) -> Result<(), String>;

    /// Masks of what the prompts point at (interactive segmentation).
    fn segment(&mut self, request: SegmentRequest<'_>, progress: Progress<'_>) -> Result<SegmentResult, String> {
        let _ = (request, progress);
        Err(format!(
            "{} finds every object of an image (instances); to segment what you point at use Segment Anything",
            self.about()
        ))
    }

    /// Every object of an image as labels (nuclei, cells).
    fn instances(&mut self, request: InstancesRequest<'_>, progress: Progress<'_>) -> Result<InstancesResult, String> {
        let _ = (request, progress);
        Err(format!(
            "{} segments what it is pointed at; for every nucleus of a region use a nucleus model plugin",
            self.about()
        ))
    }

    /// Its own commands' usage lines (`tune [model]...`), after the shared ones.
    fn commands(&self) -> &'static [&'static str] {
        &[]
    }

    /// Runs its own command `name` (`tune`, `bench`): `None` when it has none of that name.
    fn command(&mut self, name: &str, args: &[String]) -> Option<Result<(), String>> {
        let _ = (name, args);
        None
    }
}
