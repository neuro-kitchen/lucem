//! `lucem-ml-stardist`: lucem's StarDist plugin, a separate program (BSD-3-Clause, as StarDist).
//! lucem finds it by its name (`lucem-ml-*`, see `lucem-ml`) and runs it; the network runs on
//! Burn (CUDA, wgpu or the CPU: `LUCEM_BACKEND`).
//! The command line and `serve` are `lucem-model-cli`'s; its own commands: `tune [model]...`
//! (every installed model, or those named, on every tile shape, so tuned kernels are cached;
//! `lucem autotune` runs it) and `bench` (whole images timed, cold and warm).

use std::collections::HashMap;

use lucem_ml::{
    InstanceClass, InstancesRequest, InstancesResult, ModelFamily, PluginInfo, Progress, RasterRef, RuntimeStatus,
};
use lucem_model_stardist::{self as sd, StarDist};

/// Tunes the installed models (or `ids`) on this machine's device (`LUCEM_BACKEND`).
fn tune(ids: &[String]) -> Result<(), String> {
    let specs: Vec<&'static sd::Spec> = if ids.is_empty() {
        sd::MODELS.iter().filter(|s| sd::installed(s)).collect()
    } else {
        ids.iter().map(|id| sd::spec(id).ok_or_else(|| format!("no model {id:?}"))).collect::<Result<_, _>>()?
    };
    if specs.is_empty() {
        eprintln!("stardist: no model installed, nothing to tune (lucem-ml-stardist install <model>)");
        return Ok(());
    }
    let device = sd::device()?;
    for s in specs {
        if !sd::installed(s) {
            install_weights(s.id, &mut lucem_model_cli::terminal())?;
        }
        let model = StarDist::load(s, device.clone())?;
        let r = sd::tune(&model, |d, t| eprint!("\rstardist: {}: shape {d} of {t}", s.id))?;
        eprintln!("\rstardist: {}: {} tile shapes tuned in {:.0} s", s.id, r.shapes, r.seconds);
    }
    Ok(())
}

/// A deterministic test image: round nuclei about 8–14 px across on a textured background,
/// dark purple on pink for 3 channels, bright on dark for 1.
fn synthetic(w: usize, h: usize, channels: usize) -> Vec<u8> {
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let mut next = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        (state >> 11) as f64 / (1u64 << 53) as f64
    };
    let mut amount = vec![0f32; w * h];
    for cy in (0..h).step_by(20) {
        for cx in (0..w).step_by(20) {
            if next() < 0.15 {
                continue;
            }
            let (y0, x0, r) = (cy as f64 + next() * 20.0, cx as f64 + next() * 20.0, 4.0 + next() * 3.0);
            for y in ((y0 - r - 1.0).max(0.0) as usize)..((y0 + r + 2.0) as usize).min(h) {
                for x in ((x0 - r - 1.0).max(0.0) as usize)..((x0 + r + 2.0) as usize).min(w) {
                    let d = (((y as f64 - y0).powi(2) + (x as f64 - x0).powi(2)).sqrt() - r).clamp(-1.0, 1.0);
                    let a = &mut amount[y * w + x];
                    *a = a.max((0.5 - d * 0.5) as f32);
                }
            }
        }
    }
    amount
        .into_iter()
        .flat_map(|a| {
            let a = (a + (next() - 0.5) as f32 * 0.08).clamp(0.0, 1.0);
            let px = if channels == 1 {
                vec![(20.0 + 200.0 * a) as u8]
            } else {
                [230.0 - 140.0 * a, 190.0 - 130.0 * a, 210.0 - 70.0 * a].map(|v| v.clamp(0.0, 255.0) as u8).to_vec()
            };
            px
        })
        .collect()
}

/// The value after `flag` in `args`, if given.
fn flag(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

/// Times whole images (the network and the polygons), cold and the median of `--runs` warm runs.
fn bench(args: &[String]) -> Result<(), String> {
    let id = flag(args, "--model").unwrap_or_else(|| sd::MODELS[0].id.to_string());
    let s = sd::spec(&id).ok_or_else(|| format!("no model {id:?}"))?;
    let sizes: Vec<usize> = match flag(args, "--sizes") {
        Some(v) => v
            .split(',')
            .map(|x| x.trim().parse::<usize>().map_err(|e| format!("--sizes {x:?}: {e}")))
            .collect::<Result<_, _>>()?,
        None => vec![512, 1024, 2048, 4096],
    };
    let runs: usize =
        flag(args, "--runs").map(|v| v.parse().map_err(|e| format!("--runs: {e}"))).transpose()?.unwrap_or(3);
    if !sd::installed(s) {
        install_weights(s.id, &mut lucem_model_cli::terminal())?;
    }
    let device = sd::device()?;
    let label = format!("{device:?}");
    let model = StarDist::load(s, device)?;
    eprintln!("{}: {label}, {:?}, {runs} warm run(s) per size", s.name, model.precision());
    println!("{:>6} {:>7} {:>9} {:>9}", "side", "nuclei", "cold ms", "warm ms");
    for side in sizes {
        let px = synthetic(side, side, s.channels);
        let t0 = std::time::Instant::now();
        let r = model.instances(&px, side, side, None, &mut |_, _| {})?;
        let cold = t0.elapsed().as_secs_f64() * 1e3;
        let mut warm: Vec<f64> = (0..runs.max(1))
            .map(|_| model.instances(&px, side, side, None, &mut |_, _| {}).map(|r| r.ms))
            .collect::<Result<_, _>>()?;
        warm.sort_by(f64::total_cmp);
        println!("{side:>6} {:>7} {cold:>9.0} {:>9.1}", r.nuclei.len(), warm[warm.len() / 2]);
    }
    Ok(())
}

/// Downloads and verifies a model's weights (the runtime, Burn, is built in).
fn install_weights(id: &str, progress: Progress<'_>) -> Result<(), String> {
    if id == lucem_ml::RUNTIME_ID {
        // Burn is built in: nothing to fetch
        return Ok(());
    }
    let s = sd::spec(id).ok_or_else(|| {
        format!("no model {id:?}; models: {}", sd::MODELS.iter().map(|m| m.id).collect::<Vec<_>>().join(", "))
    })?;
    let stage = format!("downloading {}", s.name);
    sd::install(s, &mut |done, total| progress(&stage, Some(done as f32 / total.max(1) as f32)))
}

/// StarDist, with the models loaded so far.
#[derive(Default)]
struct Family {
    models: HashMap<String, StarDist>,
}

impl ModelFamily for Family {
    fn program(&self) -> &'static str {
        "lucem-ml-stardist"
    }

    fn about(&self) -> &'static str {
        "StarDist"
    }

    fn licence(&self) -> &'static str {
        "BSD-3-Clause"
    }

    fn info(&self) -> PluginInfo {
        PluginInfo {
            name: "StarDist".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            licence: "BSD-3-Clause".into(),
            runtime: match sd::device() {
                Ok(d) => RuntimeStatus { ready: true, detail: format!("Burn on {d:?}"), gpu: None },
                Err(e) => RuntimeStatus { ready: false, detail: e, gpu: None },
            },
            models: sd::MODELS.iter().map(sd::info).collect(),
            program: String::new(),
        }
    }

    fn install(&self, id: &str, progress: Progress<'_>) -> Result<(), String> {
        install_weights(id, progress)
    }

    fn instances(&mut self, r: InstancesRequest<'_>, progress: Progress<'_>) -> Result<InstancesResult, String> {
        let image = r.image;
        let s = sd::spec(r.model).ok_or_else(|| format!("no model {:?}", r.model))?;
        if !self.models.contains_key(r.model) {
            progress(&format!("loading {}", s.name), None);
            self.models.insert(r.model.to_string(), StarDist::load(s, sd::device()?)?);
        }
        let m = self.models.get(r.model).ok_or("model not loaded")?;
        if image.channels as usize != s.channels {
            return Err(format!("{} takes images of {} channel(s), not {}", s.name, s.channels, image.channels));
        }
        let rgb = std::fs::read(&image.path).map_err(|e| format!("{}: {e}", image.path))?;
        if rgb.len() != image.len() {
            return Err(format!(
                "{} holds {} bytes, not {} × {} × {}",
                image.path,
                rgb.len(),
                image.width,
                image.height,
                image.channels
            ));
        }
        let (w, h) = (image.width as usize, image.height as usize);
        let found = m.instances(&rgb, w, h, r.pixel_um, &mut |d, t| {
            progress(&format!("finding nuclei: tile {d} of {t}"), Some(d as f32 / t.max(1) as f32))
        })?;
        let path = std::path::Path::new(r.out_dir).join("labels.u32");
        let bytes: Vec<u8> = found.labels.iter().flat_map(|l| l.to_le_bytes()).collect();
        std::fs::write(&path, bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        let classes = found
            .nuclei
            .iter()
            .map(|n| InstanceClass { label: n.label, class: "Nucleus".into(), score: Some(n.prob) })
            .collect();
        Ok(InstancesResult {
            labels: RasterRef {
                path: path.to_string_lossy().into_owned(),
                width: image.width,
                height: image.height,
                channels: 1,
            },
            classes,
            ms: found.ms,
        })
    }

    fn commands(&self) -> &'static [&'static str] {
        &["tune [model]...", "bench [--model ID] [--sizes 512,1024] [--runs N]"]
    }

    fn command(&mut self, name: &str, args: &[String]) -> Option<Result<(), String>> {
        match name {
            "tune" => Some(tune(args)),
            "bench" => Some(bench(args)),
            _ => None,
        }
    }
}

fn main() {
    lucem_model_cli::main(&mut Family::default())
}
