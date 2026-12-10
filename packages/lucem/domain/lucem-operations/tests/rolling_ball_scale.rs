//! Rolling ball on a normalized (0–1) image, as Explore runs it: nuclei on a dim, uneven
//! background keep their brightness over the background (the ball's height follows the image's
//! intensity range, not its pixel radius).

use lucem_core::Shape;
use lucem_core::memory::DeviceArray;
use lucem_core::test_support::test_targets;
use lucem_operations::{Op, Value};

const H: usize = 120;
const W: usize = 120;

/// Nuclei 5 px in radius at 0.6 over a background rising from 0.05 to 0.25 across the image.
fn nuclei() -> (Vec<f32>, Vec<(usize, usize)>) {
    let mut v: Vec<f32> = (0..H * W).map(|i| 0.05 + 0.2 * (i % W) as f32 / W as f32).collect();
    let centres: Vec<(usize, usize)> =
        (20..H).step_by(30).flat_map(|y| (20..W).step_by(30).map(move |x| (y, x))).collect();
    for &(cy, cx) in &centres {
        for y in cy - 5..=cy + 5 {
            for x in cx - 5..=cx + 5 {
                if (y as f32 - cy as f32).powi(2) + (x as f32 - cx as f32).powi(2) <= 25.0 {
                    v[y * W + x] += 0.6;
                }
            }
        }
    }
    (v, centres)
}

#[test]
fn rolling_ball_keeps_nuclei_on_a_normalized_image() {
    let (v, centres) = nuclei();
    for target in test_targets() {
        let client = target.client().unwrap();
        let a = DeviceArray::<f32>::from_host(&client, Shape::new([H, W]), v.clone()).unwrap();
        let out = Op::RollingBall { radius: 12.0 }.run(&client, &[Value::Image(a)]).unwrap();
        let Value::Image(out) = out else { panic!("an image") };
        let out = out.to_host(&client);
        let kept: Vec<f32> = centres.iter().map(|&(y, x)| out[y * W + x]).collect();
        let background = out[5 * W + 5];
        eprintln!("{target}: nucleus centres {kept:?}, background {background}");
        // Each nucleus is 0.6 over its background: most of it stays, the background goes
        assert!(kept.iter().all(|k| *k > 0.4), "{target}: nuclei lost: {kept:?}");
        assert!(background.abs() < 0.05, "{target}: background left: {background}");
    }
}
