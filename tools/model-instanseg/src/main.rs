//! `lucem-ml-instanseg`: lucem's InstanSeg plugin, a separate program (Apache-2.0, as InstanSeg).
//! lucem finds it by its name (`lucem-ml-*`, see `lucem-ml`) and runs it; the network runs on
//! Burn (CUDA, wgpu or the CPU: `LUCEM_BACKEND`).
//! The command line and `serve` are `lucem-model-cli`'s; its own commands: `tune [model]...`
//! (every installed model, or those named, on every tile shape, so tuned kernels are cached;
//! `lucem autotune` runs it) and `bench` (whole images timed, cold and warm).

use std::collections::HashMap;

use lucem_ml::{
    InstanceClass, InstancesRequest, InstancesResult, ModelFamily, PluginInfo, Progress, RasterRef, RuntimeStatus,
};
use lucem_model_instanseg::{self as sd, InstanSeg};

/// Tunes the installed models (or `ids`) on this machine's device (`LUCEM_BACKEND`).
fn tune(ids: &[String]) -> Result<(), String> {
    let specs: Vec<&'static sd::Spec> = if ids.is_empty() {
        sd::MODELS.iter().filter(|s| sd::installed(s)).collect()
    } else {
        ids.iter().map(|id| sd::spec(id).ok_or_else(|| format!("no model {id:?}"))).collect::<Result<_, _>>()?
    };
    if specs.is_empty() {
        eprintln!("instanseg: no model installed, nothing to tune (lucem-ml-instanseg install <model>)");
        return Ok(());
    }
    let device = sd::device()?;
    for s in specs {
        if !sd::installed(s) {
            install_weights(s.id, &mut lucem_model_cli::terminal())?;
        }
        let model = InstanSeg::load(s, device.clone())?;
        let r =
            sd::bench::tune(&model, sd::Tiling::default(), |d, t| eprint!("\rinstanseg: {}: shape {d} of {t}", s.id))?;
        eprintln!("\rinstanseg: {}: {} tile shapes tuned in {:.0} s", s.id, r.shapes, r.seconds);
    }
    Ok(())
}

/// The value after `flag` in `args`, if given.
fn flag(args: &[String], flag: &str) -> Option<String> {
    args.iter().position(|a| a == flag).and_then(|i| args.get(i + 1)).cloned()
}

fn bench(args: &[String]) -> Result<(), String> {
    let id = flag(args, "--model").unwrap_or_else(|| sd::MODELS[0].id.to_string());
    let s = sd::spec(&id).ok_or_else(|| format!("no model {id:?}"))?;
    let sizes: Vec<usize> = match flag(args, "--sizes") {
        Some(v) => v
            .split(',')
            .map(|x| x.trim().parse::<usize>().map_err(|e| format!("--sizes {x:?}: {e}")))
            .collect::<Result<_, _>>()?,
        None => sd::bench::DEFAULT_SIZES.to_vec(),
    };
    let runs: usize =
        flag(args, "--runs").map(|v| v.parse().map_err(|e| format!("--runs: {e}"))).transpose()?.unwrap_or(3);
    let mut tiling = sd::Tiling::default();
    if let Some(t) = flag(args, "--tile") {
        tiling.tile = t.parse().map_err(|e| format!("--tile: {e}"))?;
    }
    let json = args.iter().any(|a| a == "--json");
    if !sd::installed(s) {
        install_weights(s.id, &mut lucem_model_cli::terminal())?;
    }
    let device = sd::device()?;
    let runtime = format!("{device:?}");
    let model = InstanSeg::load(s, device)?;
    if !json {
        eprintln!(
            "{}: {runtime}, {:?}, tile {} + halo {}, {runs} warm run(s) per size",
            s.name, model.precision, tiling.tile, tiling.halo
        );
        println!(
            "{:>6} {:>7} {:>6} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9} {:>9}",
            "side",
            "nuclei",
            "tiles",
            "computed",
            "cold ms",
            "warm ms",
            "normal",
            "prepare",
            "network",
            "readback",
            "post"
        );
    }
    let rows = sd::bench::bench(&model, &sizes, runs, tiling, |r| {
        if !json {
            let w = &r.warm;
            println!(
                "{:>6} {:>7} {:>6} {:>8.2}x {:>9.0} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>9.1} {:>9.1}",
                r.side,
                r.nuclei,
                w.tiles,
                w.overhead,
                r.cold.total(),
                w.total(),
                w.normalize,
                w.prepare,
                w.compute,
                w.readback,
                w.post
            );
        }
    })?;
    if json {
        let t = |t: &sd::Timings| serde_json::json!({"total": t.total(), "normalize": t.normalize, "prepare": t.prepare, "network": t.compute, "readback": t.readback, "post": t.post, "tiles": t.tiles, "computed_per_pixel": t.overhead});
        let out = serde_json::json!({
            "model": s.id, "runtime": runtime, "tile": tiling.tile, "halo": tiling.halo, "version": env!("CARGO_PKG_VERSION"),
            "sizes": rows.iter().map(|r| serde_json::json!({"side": r.side, "nuclei": r.nuclei, "runs": r.runs, "cold": t(&r.cold), "warm": t(&r.warm)})).collect::<Vec<_>>(),
        });
        println!("{}", serde_json::to_string_pretty(&out).map_err(|e| e.to_string())?);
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

/// InstanSeg, with the models loaded so far.
#[derive(Default)]
struct Family {
    models: HashMap<String, InstanSeg>,
}

impl ModelFamily for Family {
    fn program(&self) -> &'static str {
        "lucem-ml-instanseg"
    }

    fn about(&self) -> &'static str {
        "InstanSeg"
    }

    fn licence(&self) -> &'static str {
        "Apache-2.0"
    }

    fn info(&self) -> PluginInfo {
        PluginInfo {
            name: "InstanSeg".into(),
            version: env!("CARGO_PKG_VERSION").into(),
            licence: "Apache-2.0".into(),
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
            self.models.insert(r.model.to_string(), InstanSeg::load(s, sd::device()?)?);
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
            .found
            .iter()
            .map(|n| InstanceClass { label: n.label, class: "Nucleus".into(), score: Some(n.score) })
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
        &["tune [model]...", "bench [--model ID] [--sizes 512,1024] [--runs N] [--tile N] [--json]"]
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
