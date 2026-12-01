//! The `main` of every model program (`lucem-ml-sam`, `lucem-ml-stardist`, `lucem-ml-instanseg`),
//! on lucem-ml's contract: a program is its family ([`ModelFamily`]) and a call to [`main`]; this
//! crate is the rest, the same for every family. Its command line:
//!
//! ```text
//! <program> info                 the manifest (JSON): models, whether installed, the runtime
//! <program> install <model>      downloads and verifies a model's weights (or `runtime`)
//! <program> serve                requests on stdin, events on stdout, one JSON object per line
//!                                (lucem-ml's protocol); models stay loaded between requests
//! <program> <command> …          the family's own commands (`tune`, `bench`)
//! ```

use std::io::{BufRead, Write};

use lucem_ml::{Event, InstancesRequest, ModelFamily, Request, SegmentRequest};

/// Writes one event on stdout (`serve`).
pub fn emit(e: &Event) {
    let mut out = std::io::stdout().lock();
    let _ = writeln!(out, "{}", e.line());
    let _ = out.flush();
}

/// Progress as events (`serve`): each stage once per whole percent, and every stage without a
/// fraction.
fn events() -> impl FnMut(&str, Option<f32>) {
    let mut last: Option<(String, i64)> = None;
    move |stage, fraction| {
        if let Some(f) = fraction {
            let pct = (f * 100.0).floor() as i64;
            if last.as_ref().is_some_and(|(s, p)| s == stage && *p == pct) {
                return;
            }
            last = Some((stage.to_string(), pct));
        }
        emit(&Event::Progress { stage: stage.to_string(), fraction });
    }
}

/// Progress on stderr (`install` from a terminal, a family's own commands): `stage  42 %`,
/// rewritten in place.
pub fn terminal() -> impl FnMut(&str, Option<f32>) {
    let mut last: Option<(String, i64)> = None;
    move |stage, fraction| match fraction {
        Some(f) => {
            let pct = (f * 100.0).floor() as i64;
            if last.as_ref().is_some_and(|(s, p)| s == stage && *p == pct) {
                return;
            }
            last = Some((stage.to_string(), pct));
            eprint!("\r{stage} {pct:3} %");
        }
        None => eprintln!("{stage}"),
    }
}

fn to_value<T: serde::Serialize>(v: T) -> Result<serde_json::Value, String> {
    serde_json::to_value(v).map_err(|e| e.to_string())
}

/// Requests on stdin until `quit` or the end of input; each answered with progress events, then
/// one `done` or `error`.
fn serve(family: &mut dyn ModelFamily) {
    for line in std::io::stdin().lock().lines() {
        let Ok(line) = line else { break };
        if line.trim().is_empty() {
            continue;
        }
        let req: Request = match serde_json::from_str(&line) {
            Ok(r) => r,
            Err(e) => {
                emit(&Event::Error { message: format!("the request does not read: {e}") });
                continue;
            }
        };
        let mut progress = events();
        let answer = match req {
            Request::Quit => break,
            Request::Info => to_value(family.info()),
            Request::Install { model } => family.install(&model, &mut progress).map(|()| serde_json::Value::Null),
            Request::Segment { model, image, image_key, prompts, multimask, out_dir } => family
                .segment(
                    SegmentRequest {
                        model: &model,
                        image: &image,
                        image_key: &image_key,
                        prompts: &prompts,
                        multimask,
                        out_dir: &out_dir,
                    },
                    &mut progress,
                )
                .and_then(to_value),
            Request::Instances { model, image, pixel_um, out_dir } => family
                .instances(
                    InstancesRequest { model: &model, image: &image, pixel_um, out_dir: &out_dir },
                    &mut progress,
                )
                .and_then(to_value),
        };
        emit(&match answer {
            Ok(result) => Event::Done { result },
            Err(message) => Event::Error { message },
        });
    }
}

fn usage(family: &dyn ModelFamily) -> String {
    let p = family.program();
    let mut lines = vec![format!("{p} info"), format!("{p} install <model>")];
    lines.extend(family.commands().iter().map(|c| format!("{p} {c}")));
    lines.push(format!("{p} serve"));
    format!(
        "{p} {}: {} ({})\n\nusage:\n  {}",
        env!("CARGO_PKG_VERSION"),
        family.about(),
        family.licence(),
        lines.join("\n  ")
    )
}

/// Runs `family`'s program with the process's arguments, and exits.
pub fn main(family: &mut dyn ModelFamily) -> ! {
    lucem_ml::legacy::adopt();
    let args: Vec<String> = std::env::args().skip(1).collect();
    let status = match args.first().map(String::as_str) {
        Some("info") => {
            println!("{}", serde_json::to_string_pretty(&family.info()).unwrap_or_default());
            0
        }
        Some("install") => match args.get(1) {
            None => {
                eprintln!("usage: {} install <model>", family.program());
                2
            }
            Some(id) => {
                let mut progress = terminal();
                let done = family.install(id, &mut progress);
                eprintln!();
                match done {
                    Ok(()) => 0,
                    Err(e) => {
                        eprintln!("{e}");
                        1
                    }
                }
            }
        },
        Some("serve") => {
            serve(family);
            0
        }
        Some(name) => match family.command(name, &args[1..]) {
            Some(Ok(())) => 0,
            Some(Err(e)) => {
                eprintln!("{e}");
                1
            }
            None => {
                eprintln!("{}", usage(family));
                2
            }
        },
        None => {
            eprintln!("{}", usage(family));
            2
        }
    };
    std::process::exit(status)
}
