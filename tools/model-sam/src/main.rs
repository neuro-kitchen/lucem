//! `lucem-ml-sam`: lucem's Segment Anything plugin, a separate program (Apache-2.0, as SAM 2).
//! lucem finds it by its name (`lucem-ml-*`, see `lucem-ml`) and runs it; it never links it, so
//! ONNX Runtime and the model's weights stay out of lucem itself. The command line and `serve`
//! are `lucem-model-cli`'s; besides a model, `install` takes `runtime` (ONNX Runtime into lucem's
//! cache) and `runtime-cuda` (its GPU build, CUDA 13; used when cuDNN 9 is found).

use std::collections::HashMap;

use lucem_ml::{MaskOut, ModelFamily, PluginInfo, Progress, RasterRef, SegmentRequest, SegmentResult};
use lucem_model_sam::{self as sam, Sam2};

/// Segment Anything, with the models loaded so far.
#[derive(Default)]
struct Family {
    models: HashMap<String, Sam2>,
}

impl ModelFamily for Family {
    fn program(&self) -> &'static str {
        "lucem-ml-sam"
    }

    fn about(&self) -> &'static str {
        "Segment Anything"
    }

    fn licence(&self) -> &'static str {
        "Apache-2.0"
    }

    fn info(&self) -> PluginInfo {
        PluginInfo {
            name: "Segment Anything".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            licence: "Apache-2.0".into(),
            runtime: sam::init_runtime(),
            models: sam::MODELS.iter().map(sam::info).collect(),
            program: String::new(),
        }
    }

    fn install(&self, id: &str, progress: Progress<'_>) -> Result<(), String> {
        if id == sam::RUNTIME_ID || id == sam::RUNTIME_CUDA_ID {
            let gpu = id == sam::RUNTIME_CUDA_ID;
            let stage = if gpu { "downloading ONNX Runtime (GPU)" } else { "downloading ONNX Runtime" };
            let mut report = |done: u64, total: u64| progress(stage, Some(done as f32 / total.max(1) as f32));
            return if gpu { sam::install_runtime_cuda(&mut report) } else { sam::install_runtime(&mut report) };
        }
        let s = sam::spec(id).ok_or_else(|| {
            format!("no model {id:?}; models: {}", sam::MODELS.iter().map(|m| m.id).collect::<Vec<_>>().join(", "))
        })?;
        let stage = format!("downloading {}", s.name);
        sam::install(s, &mut |done, total| progress(&stage, Some(done as f32 / total.max(1) as f32)))
    }

    fn segment(&mut self, r: SegmentRequest<'_>, progress: Progress<'_>) -> Result<SegmentResult, String> {
        let s = sam::spec(r.model).ok_or_else(|| format!("no model {:?}", r.model))?;
        if !self.models.contains_key(r.model) {
            progress(&format!("loading {}", s.name), None);
            self.models.insert(r.model.to_string(), Sam2::load(s)?);
        }
        let m = self.models.get_mut(r.model).ok_or("model not loaded")?;
        let image = r.image;
        if image.channels != 3 {
            return Err("the image must be RGB (3 channels)".into());
        }
        let rgb = std::fs::read(&image.path).map_err(|e| format!("{}: {e}", image.path))?;
        if rgb.len() != image.len() {
            return Err(format!(
                "{} holds {} bytes, not {} × {} × 3",
                image.path,
                rgb.len(),
                image.width,
                image.height
            ));
        }
        progress("segmenting", None);
        let (cands, encode_ms, decode_ms) =
            m.segment(&rgb, image.width, image.height, r.image_key, r.prompts, r.multimask)?;
        let mut masks = Vec::new();
        for (i, c) in cands.into_iter().enumerate() {
            let path = std::path::Path::new(r.out_dir).join(format!("mask_{i}.u8"));
            std::fs::write(&path, &c.mask).map_err(|e| format!("{}: {e}", path.display()))?;
            masks.push(MaskOut {
                raster: RasterRef {
                    path: path.to_string_lossy().into_owned(),
                    width: image.width,
                    height: image.height,
                    channels: 1,
                },
                score: c.score,
            });
        }
        Ok(SegmentResult { masks, encode_ms, decode_ms })
    }
}

fn main() {
    lucem_model_cli::main(&mut Family::default())
}
