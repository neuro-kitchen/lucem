//! Command-line interface of lucem: run pipelines over images, check devices, serve a folder's runtime.

use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;

use lucem::io::Pyramid;
use lucem_core::compute::ComputeTask;
use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::DeviceArray;
use lucem_core::{ComputeTarget, Shape};
use lucem_operations::PipelineSpec;

const USAGE: &str = "lucem — GPU image analysis

USAGE
  lucem info <image>                     Describe an image
  lucem doctor                           Which compute runtimes are usable
  lucem autotune [--runtime NAME] [--sides 256,1024,2048] [--operators-only | --models-only]
                                         Tune this device once: lucem's operators and every
                                         model plugin, on every usable runtime
  lucem run <spec.json> <image> <output> [--block N] [--runtime NAME]
                                         Run a pipeline over a whole image
  lucem samples <dir>                    Every sample as OME-Zarr files (pages open these: the site, --samples)
  lucem bench-codecs <image> [--level N (0)] [--tiles N (64)]
                                         Ratio and speed of zstd, LZ4 and Pcodec on its tiles
  lucem sample <output.ome.zarr> [--size N] [--depth N]
                                         Write a synthetic image (a volume with --depth)
  lucem runtime [--data DIR] [--bind ADDR] [--name HOST]... [--web DIST] [--workers N] [--runtime NAME] [--pair]
                                         Serve lucem's runtime for DIR (kitchen's runtime API:
                                         WebTransport, Connect on TCP): its ops and scripts, runs
                                         and results kept in DIR/.lucem. Computers connect with a
                                         client certificate its authority signed; --pair shows
                                         a one-time pairing link on a terminal (never in a log),
                                         accepted on the runtime's own address
  lucem clients [--data DIR] [list | enroll NAME [--read] [--out FILE] | pair [--read] [--page URL] [--out FILE] | revoke NAME]
                                         Who the runtime serving DIR lets in: list them, enroll a
                                         computer (a certificate file to hand over), make a
                                         one-time pairing link (a running runtime accepts it at
                                         once), revoke one
  lucem pair                             Pair this computer with a `lucem runtime`: paste the
                                         pairing link it printed (asked for, so the code stays
                                         out of the shell's history); the computer gets a
                                         certificate for a key made here, which never leaves it.
                                         The app then lists its images (lucem://host:port/…)
  lucem pair <url> <code> --certificate HEX [--name NAME]
  lucem pair <url> --identity FILE --certificate HEX
                                         The same with the pieces (scripts), or with the file
                                         `lucem clients enroll` wrote
  lucem hist stains | tissue | cells <image> …
                                         Histology: stain vectors, tissue, cells (lucem hist)
  lucem plugins [list | install <stardist|instanseg|sam|all> [--version V]]
                                         Manage prebuilt ML model plugin binaries
  lucem ops [--json]                     Every pipeline operation: family, types, parameters
  lucem mcp [--runtime NAME]             lucem's tools for an agent (MCP over stdio), e.g.
                                         claude mcp add lucem -- lucem mcp
  lucem session run <session.json> <image>... [--out DIR] [--runtime NAME]
                                         Run an analysis saved by the app on many images
";

mod access;
mod autotune;
mod bench;
mod hist;
mod ops;
mod plugins;
mod session;

fn main() -> ExitCode {
    lucem_core::init();
    // lucem's names on the wire, before any authority or connection is made
    lucem_runtime::init();
    lucem_ml::legacy::adopt();
    // RUST_LOG when set; else warnings, and who connects to the runtime (kitchen_server's info)
    let filter = std::env::var("RUST_LOG")
        .ok()
        .filter(|f| !f.trim().is_empty())
        .unwrap_or_else(|| "warn,kitchen_server=info".into());
    let _ = tracing_subscriber::fmt().with_env_filter(filter).with_writer(std::io::stderr).try_init();
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match run(args) {
        Ok(()) => ExitCode::SUCCESS,
        Err(e) => {
            eprintln!("error: {e}");
            ExitCode::FAILURE
        }
    }
}

/// Arguments: flags with values, on/off flags, and what remains in order.
pub(crate) struct Args {
    pub(crate) rest: Vec<String>,
}

impl Args {
    pub(crate) fn take_value(&mut self, name: &str) -> Result<Option<String>, String> {
        let Some(i) = self.rest.iter().position(|a| a == name) else { return Ok(None) };
        if i + 1 >= self.rest.len() {
            return Err(format!("{name} needs a value"));
        }
        self.rest.remove(i);
        Ok(Some(self.rest.remove(i)))
    }

    fn take_values(&mut self, name: &str) -> Result<Vec<String>, String> {
        let mut out = Vec::new();
        while let Some(v) = self.take_value(name)? {
            out.push(v);
        }
        Ok(out)
    }

    pub(crate) fn take_flag(&mut self, name: &str) -> bool {
        match self.rest.iter().position(|a| a == name) {
            Some(i) => {
                self.rest.remove(i);
                true
            }
            None => false,
        }
    }

    fn number(&mut self, name: &str) -> Result<Option<usize>, String> {
        self.take_value(name)?.map(|v| v.parse().map_err(|_| format!("{name}: {v:?} is not a number"))).transpose()
    }

    /// Nothing but `n` positional arguments may remain.
    pub(crate) fn positional(self, n: usize) -> Result<Vec<String>, String> {
        if let Some(flag) = self.rest.iter().find(|a| a.starts_with("--")) {
            return Err(format!("unknown option {flag}"));
        }
        if self.rest.len() != n {
            return Err(format!("expected {n} argument(s), got {}\n\n{USAGE}", self.rest.len()));
        }
        Ok(self.rest)
    }

    /// The positional arguments left (no option may remain).
    pub(crate) fn positional_any(self) -> Result<Vec<String>, String> {
        if let Some(flag) = self.rest.iter().find(|a| a.starts_with("--")) {
            return Err(format!("unknown option {flag}"));
        }
        Ok(self.rest)
    }
}

fn run(mut args: Vec<String>) -> Result<(), String> {
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" || args[0] == "help" {
        print!("{USAGE}");
        return Ok(());
    }
    if args[0] == "--version" {
        println!("lucem {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    let command = args.remove(0);
    let args = Args { rest: args };
    match command.as_str() {
        "info" => info(args),
        "doctor" => doctor(args),
        "autotune" => autotune::autotune(args),
        "run" => run_pipeline(args),
        "sample" => sample(args),
        "samples" => samples(args),
        "bench-codecs" => bench_codecs(args),
        "runtime" => serve_runtime(args),
        "clients" => access::clients(args),
        "pair" => access::pair(args),
        "hist" => hist::hist(args),
        "plugins" => plugins::run(args.rest),
        "session" => session::session(args),
        "ops" => ops::ops(args),
        "mcp" => mcp(args),
        other => Err(format!("unknown command {other:?}\n\n{USAGE}")),
    }
}

fn info(args: Args) -> Result<(), String> {
    let a = args.positional(1)?;
    let p = Pyramid::open(Path::new(&a[0])).map_err(|e| e.to_string())?;
    println!("{}", p.name);
    println!("  {} × {} × {} (z, y, x), {}", p.depth(), p.height(), p.width(), p.dtype);
    if let Some(u) = p.pixel_size_um {
        println!("  pixel {u} µm");
    }
    if let Some(z) = p.z_spacing_um {
        println!("  z spacing {z} µm");
    }
    for c in &p.channels {
        println!("  channel {}", c.label);
    }
    for (i, l) in p.levels.iter().enumerate() {
        println!(
            "  level {i}: {} × {} × {}, tiles {} × {} × {}",
            l.depth, l.height, l.width, l.tile_d, l.tile_h, l.tile_w
        );
    }
    Ok(())
}

/// A small computation that proves a runtime works.
struct Probe;

impl ComputeTask for Probe {
    type Output = bool;
    fn run(self, client: Client) -> bool {
        let Ok(a) = DeviceArray::<f32>::from_host(&client, Shape::new([4, 4]), vec![1.0; 16]) else { return false };
        lucem_ops::filter::gaussian::gaussian_blur(&client, &a, &[1.0, 1.0], &Default::default())
            .is_ok_and(|b| b.to_host(&client).iter().all(|v| (v - 1.0).abs() < 1e-3))
    }
}

fn doctor(args: Args) -> Result<(), String> {
    args.positional(0)?;
    let mut selected_works = false;
    let selected = ComputeTarget::from_env().map_err(|e| e.to_string())?;
    for target in ComputeTarget::ALL {
        if !target.is_available() {
            println!("{target}: not compiled in");
            continue;
        }
        if let Some(why) = target.unusable_reason() {
            println!("{target}: not usable ({why})");
            continue;
        }
        // A runtime without its driver panics when opened
        let result = std::panic::catch_unwind(|| target.run(Probe));
        let ok = matches!(result, Ok(Ok(true)));
        println!("{target}: {}", if ok { "usable" } else { "not usable (no device or driver)" });
        if target == selected {
            selected_works = ok;
        }
    }
    println!("Selected: {selected}");
    if !selected_works {
        return Err(format!("the selected runtime {selected} has no device: set LUCEM_BACKEND to a usable one"));
    }
    Ok(())
}

fn run_pipeline(mut args: Args) -> Result<(), String> {
    let block = args.number("--block")?;
    let runtime = args.take_value("--runtime")?;
    let a = args.positional(3)?;
    let text = std::fs::read_to_string(&a[0]).map_err(|e| format!("{}: {e}", a[0]))?;
    let spec: PipelineSpec = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", a[0]))?;
    let target = match runtime {
        Some(r) => ComputeTarget::parse(&r).and_then(ComputeTarget::checked).map_err(|e| e.to_string())?,
        None => ComputeTarget::from_env().map_err(|e| e.to_string())?,
    };
    let progress: std::sync::Arc<dyn Fn(usize, usize) + Send + Sync> = Arc::new(|done: usize, total: usize| {
        if done == total || done.is_multiple_of(16) {
            eprintln!("{done} / {total} blocks");
        }
    });
    let done =
        lucem_mcp::work::run_pipeline(&target, &spec, Path::new(&a[1]), Path::new(&a[2]), block, Some(progress))?;
    for w in &done.warnings {
        eprintln!("warning: {w}");
    }
    println!("wrote {} ({} blocks)", done.output.display(), done.blocks);
    if let Some(n) = done.objects {
        println!("{n} objects");
    }
    println!("spec: {}", done.spec.display());
    Ok(())
}

fn bench_codecs(mut args: Args) -> Result<(), String> {
    let level = args.number("--level")?.unwrap_or(0);
    let tiles = args.number("--tiles")?.unwrap_or(64);
    let a = args.positional(1)?;
    print!("{}", bench::bench_codecs(Path::new(&a[0]), level, tiles)?);
    Ok(())
}

/// Writes every sample the app offers (the volume and the phantoms) as OME-Zarr under `dir`,
/// with `index.json` naming them: what a page opens instead of generating them (the docs
/// viewer's site, a container's `--samples`).
fn samples(args: Args) -> Result<(), String> {
    let a = args.positional(1)?;
    let written = lucem::io::samples::write_all(Path::new(&a[0])).map_err(|e| e.to_string())?;
    eprintln!("wrote {} sample(s) into {}", written.len(), a[0]);
    Ok(())
}

fn sample(mut args: Args) -> Result<(), String> {
    let size = args.number("--size")?.unwrap_or(256);
    let depth = args.number("--depth")?;
    let a = args.positional(1)?;
    let py = lucem::io::sample_volume(size, depth.unwrap_or(8)).map_err(|e| e.to_string())?;
    let d = if depth.is_some() { py.depth() } else { 1 };
    let (h, w) = (py.height(), py.width());
    let options = lucem::io::WriterOptions {
        name: py.name.clone(),
        channels: py.channels.iter().map(|c| c.label.clone()).collect(),
        shape: [d, h, w],
        chunks: [d.min(32), 128.min(h), 128.min(w)],
        pixel_size_um: py.pixel_size_um,
        z_spacing_um: py.z_spacing_um,
    };
    let chunks = options.chunks;
    let writer = lucem::io::ZarrWriter::create::<f32>(&a[0], options).map_err(|e| e.to_string())?;
    for b in lucem_core::tiling::schedule([d, h, w], chunks, [0; 3]) {
        for c in 0..py.channels.len() {
            // A 2D sample is the volume's middle plane
            let z = if d == 1 { py.depth() / 2 } else { b.origin[0] };
            let values = py.read_block(0, c, [z, b.origin[1], b.origin[2]], b.size).map_err(|e| e.to_string())?;
            writer.write(c, b.origin, b.size, &values).map_err(|e| e.to_string())?;
        }
    }
    println!("wrote {}", writer.finish::<f32>().map_err(|e| e.to_string())?.display());
    Ok(())
}

/// Serves lucem's runtime for a folder (kitchen-server): the runtime API over WebTransport, and
/// Connect, gRPC and gRPC-Web on TCP; a pairing code for the first client.
fn serve_runtime(mut args: Args) -> Result<(), String> {
    let data = PathBuf::from(args.take_value("--data")?.unwrap_or_else(|| ".".into()));
    let bind: std::net::SocketAddr = args
        .take_value("--bind")?
        .unwrap_or_else(|| "127.0.0.1:4443".into())
        .parse()
        .map_err(|e| format!("--bind: {e}"))?;
    let names = args.take_values("--name")?;
    let web_root = args.take_value("--web")?.map(PathBuf::from);
    let pair = args.take_flag("--pair");
    let workers = args
        .take_value("--workers")?
        .map(|w| w.parse::<usize>().map_err(|e| format!("--workers: {e}")))
        .transpose()?
        .unwrap_or(1);
    let target = match args.take_value("--runtime")? {
        Some(r) => ComputeTarget::parse(&r).and_then(ComputeTarget::checked).map_err(|e| e.to_string())?,
        None => ComputeTarget::from_env().map_err(|e| e.to_string())?,
    };
    let options = lucem_runtime::serve::ServeOptions {
        folder: data.clone(),
        bind,
        names,
        server_name: kitchen_server::admin::computer_name(),
        web_root,
        workers,
    };
    runtime()?.block_on(async move {
        let (server, authority, problems) = lucem_runtime::serve::bind(&options, target)?;
        for p in problems {
            eprintln!("left out: {p}");
        }
        let host = if bind.ip().is_unspecified() { "127.0.0.1".to_string() } else { bind.ip().to_string() };
        eprintln!("lucem runtime for {} on {target:?}", data.display());
        eprintln!("  webtransport {}", server.url(&host).map_err(|e| e.to_string())?);
        if let Some(http) = server.http_url(&host).map_err(|e| e.to_string())? {
            eprintln!("  connect      {http}");
        }
        eprintln!(
            "  certificate  {}",
            server.serve_info().certificate_sha256.iter().map(|b| format!("{b:02x}")).collect::<String>()
        );
        // Where it is, for `lucem clients pair`'s links: the name it is reached by (the first
        // --name), its port and its certificate's hash; never a code
        let port = server.serve_info().webtransport_port.unwrap_or(bind.port());
        let reached = options.names.first().cloned().unwrap_or_else(|| host.clone());
        let running = kitchen_server::admin::Running {
            addr: format!("{}:{port}", if reached.contains(':') { format!("[{reached}]") } else { reached }),
            certificate_sha256: server.serve_info().certificate_sha256.clone(),
        };
        let _running_guard = running.keep(&lucem_runtime::serve::state_dir(&data))?;
        // Computers and pages pair on the runtime's own session (SPAKE2 with a one-time code; a
        // computer gets a certificate for a key it made). A code is a secret: on the terminal
        // itself only, never in a log
        if pair {
            if kitchen_server::admin::has_terminal() {
                let code = lucem_runtime::serve::pairing_code(&authority, kitchen_network::pair::Permission::Control)?;
                let text = format!(
                    "  pairing link {}\n               once, 10 minutes: open it in a browser, or paste it into `lucem pair` on a computer",
                    running.link(&code)
                );
                kitchen_server::admin::show_secret(&text, None)?;
            } else {
                eprintln!("  pairing      `lucem clients pair --data {} --out FILE` writes a link", data.display());
            }
        } else {
            eprintln!("  clients      `lucem clients --data {}` (enroll, pair, list, revoke)", data.display());
        }
        server.run().await;
        Ok::<_, String>(())
    })
}

/// Serves lucem's tools to an agent over stdin/stdout (MCP). Nothing else may print to stdout.
fn mcp(mut args: Args) -> Result<(), String> {
    let name = args.take_value("--runtime")?;
    args.positional(0)?;
    runtime()?.block_on(lucem_mcp::serve_stdio(name))
}

fn runtime() -> Result<tokio::runtime::Runtime, String> {
    tokio::runtime::Runtime::new().map_err(|e| e.to_string())
}
