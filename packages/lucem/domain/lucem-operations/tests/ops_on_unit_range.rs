//! Every op of the catalogue, with its default settings, on a normalized (0–1) image as Explore
//! gives it: nuclei over a dim, uneven background. An op whose settings are on another scale
//! (pixels as grey levels, 0–255 levels) answers a blank, constant or all-zero result here; this
//! prints what each answers and fails on any that says nothing about the nuclei. Found so far:
//! Rolling ball (its ball's height in pixels) and Frangi (γ = 15, for 0–255), both fixed 12-09.

use lucem_core::Shape;
use lucem_core::memory::DeviceArray;
use lucem_core::test_support::test_targets;
use lucem_operations::{Op, PortType, Value, catalog};

const H: usize = 160;
const W: usize = 160;

/// Nuclei 5 px in radius at 0.6 (with a little texture) over a background rising from 0.05 to
/// 0.25 across the image.
fn nuclei() -> (Vec<f32>, Vec<(usize, usize)>) {
    let mut v: Vec<f32> = (0..H * W).map(|i| 0.05 + 0.2 * (i % W) as f32 / W as f32).collect();
    let centres: Vec<(usize, usize)> =
        (20..H - 10).step_by(30).flat_map(|y| (20..W - 10).step_by(30).map(move |x| (y, x))).collect();
    for &(cy, cx) in &centres {
        for y in cy - 6..=cy + 6 {
            for x in cx - 6..=cx + 6 {
                let d2 = (y as f32 - cy as f32).powi(2) + (x as f32 - cx as f32).powi(2);
                if d2 <= 25.0 {
                    v[y * W + x] += 0.6 - 0.004 * d2;
                }
            }
        }
    }
    (v, centres)
}

struct Summary {
    min: f32,
    max: f32,
    /// Mean over the nuclei's centres minus mean over the background corners.
    contrast: f32,
    nonzero: usize,
}

fn summary(v: &[f32], centres: &[(usize, usize)]) -> Summary {
    let at = |y: usize, x: usize| v[y * W + x];
    let inside = centres.iter().map(|&(y, x)| at(y, x)).sum::<f32>() / centres.len() as f32;
    let corners = [(4, 4), (4, W - 5), (H - 5, 4), (H - 5, W - 5), (5, 80), (80, 5)];
    let outside = corners.iter().map(|&(y, x)| at(y, x)).sum::<f32>() / corners.len() as f32;
    Summary {
        min: v.iter().copied().fold(f32::INFINITY, f32::min),
        max: v.iter().copied().fold(f32::NEG_INFINITY, f32::max),
        contrast: inside - outside,
        nonzero: v.iter().filter(|x| **x != 0.0).count(),
    }
}

#[test]
fn every_op_answers_something_about_the_nuclei_on_a_normalized_image() {
    let (v, centres) = nuclei();
    let target = test_targets().into_iter().next().expect("a compute target");
    let client = target.client().unwrap();
    let image = || Value::Image(DeviceArray::<f32>::from_host(&client, Shape::new([H, W]), v.clone()).unwrap());
    let second = || {
        let b: Vec<f32> = v.iter().map(|x| 0.5 * x + 0.1).collect();
        Value::Image(DeviceArray::<f32>::from_host(&client, Shape::new([H, W]), b).unwrap())
    };
    let mask = || {
        let m: Vec<u32> = v.iter().map(|x| u32::from(*x > 0.45)).collect();
        Value::Mask(DeviceArray::<u32>::from_host(&client, Shape::new([H, W]), m).unwrap())
    };
    let labels = || Op::Label {}.run(&client, &[mask()]).unwrap();
    let mut wrong = Vec::new();
    for op in catalog() {
        let inputs: Vec<Value> = op
            .inputs()
            .iter()
            .enumerate()
            .map(|(i, (port, _))| match (port, i) {
                (PortType::Image, 0) => image(),
                (PortType::Image, _) => second(),
                (PortType::Mask, 0) => mask(),
                (PortType::Mask, _) => {
                    let m: Vec<u32> = v.iter().map(|x| u32::from(*x > 0.6)).collect();
                    Value::Mask(DeviceArray::<u32>::from_host(&client, Shape::new([H, W]), m).unwrap())
                }
                (PortType::Labels, _) => labels(),
                // Stacks: the nuclei in every plane (and a dimmer copy for the second)
                (PortType::Channels | PortType::Volume, _) => {
                    let mut d = v.clone();
                    d.extend(v.iter().map(|x| 0.5 * x + 0.1));
                    d.extend(v.iter().copied());
                    let a = DeviceArray::<f32>::from_host(&client, Shape::new([3, H, W]), d).unwrap();
                    if *port == PortType::Channels { Value::Channels(a) } else { Value::Volume(a) }
                }
                (PortType::Table, _) => unreachable!("no op takes a table"),
            })
            .collect();
        let name = op.title();
        let out = match op.run(&client, &inputs) {
            Ok(out) => out,
            Err(e) => {
                eprintln!("{name:<24} ERROR {e}");
                wrong.push(format!("{name}: {e}"));
                continue;
            }
        };
        if let Value::Table(rows) = &out {
            eprintln!("{name:<24} table, {} rows (of {} nuclei)", rows.len(), centres.len());
            if rows.len() != centres.len() {
                wrong.push(format!("{name}: {} rows", rows.len()));
            }
            continue;
        }
        let host = out.to_host(&client).unwrap();
        let s = summary(&host, &centres);
        eprintln!(
            "{name:<24} {:?}  min {:>9.4}  max {:>9.4}  nuclei − background {:>9.4}  nonzero {:>6}/{}",
            out.port(),
            s.min,
            s.max,
            s.contrast,
            s.nonzero,
            H * W
        );
        // Edges and rings mark each nucleus's rim, not its centre: looked for 5 px out
        let rim = matches!(
            op,
            Op::Sobel {} | Op::Canny { .. } | Op::FindBoundaries {} | Op::MorphGradient { .. }
        );
        let marked_rims = centres.iter().filter(|&&(y, x)| host[y * W + x + 5] > host[4 * W + 4]).count();
        if rim {
            eprintln!("{:<24} rims marked on {marked_rims} of {} nuclei", "", centres.len());
        }
        // Local thresholds also mark a flat, noise-free background (Sauvola, Niblack): every
        // nucleus centre must be in the mask
        let local = matches!(op, Op::SauvolaThreshold { .. } | Op::NiblackThreshold { .. });
        let centres_in = centres.iter().all(|&(y, x)| host[y * W + x] == 1.0);
        // A − B (two thresholds of the same nuclei): a ring whose width follows the background,
        // so only that it is there
        let says_something = if matches!(op, Op::MaskSubtract {}) {
            s.nonzero > 0
        } else if rim {
            marked_rims == centres.len()
        } else if local {
            centres_in
        } else {
            s.max - s.min >= 1e-4 && s.contrast.abs() >= 1e-3
        };
        if !says_something {
            wrong.push(format!("{name}: min {} max {} contrast {}", s.min, s.max, s.contrast));
        }
    }
    assert!(wrong.is_empty(), "ops that say nothing about the nuclei on a 0–1 image:\n{}", wrong.join("\n"));
}
