//! Axes: the ops that take planes out of a stack or put them together (as ImageJ's Split
//! Channels, Merge Channels, RGB to luminance, Z Project, Stack to Hyperstack), and an image op
//! run on every plane of a stack ("process all slices").
//!
//! Planes are cut out and stacked through the host for now (one plane's read and write each); Z
//! project runs on the device ([`lucem_ops::core::reduce::reduce_axis`]).

use lucem_core::Shape;
use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::{DeviceArray, Workspace};
use lucem_ops::core::reduce::{ReduceOp, reduce_axis};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use super::{Op, PortType, Value};

/// How [`Op::ZProject`] flattens z.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    Max,
    Mean,
    Sum,
    Min,
}

fn err(e: impl ToString) -> String {
    e.to_string()
}

/// Plane `i` of a `N × H × W` stack, as a `H × W` image.
fn plane(client: &Client, a: &DeviceArray<f32>, i: usize) -> Result<DeviceArray<f32>, String> {
    let d = a.dims();
    let (n, h, w) = (d[0], d[1], d[2]);
    if i >= n {
        return Err(format!("plane {i} asked of {n} (counted from 0)"));
    }
    let data = a.to_host_range(client, i * h * w, h * w);
    DeviceArray::from_host(client, Shape::new([h, w]), data).map_err(err)
}

/// `H × W` planes, all the same size, as one `N × H × W` stack.
fn stack(client: &Client, planes: &[&DeviceArray<f32>]) -> Result<DeviceArray<f32>, String> {
    let (h, w) = match planes.first().map(|p| p.dims()) {
        Some([h, w]) => (*h, *w),
        _ => return Err("a stack needs planes of two axes".into()),
    };
    let mut data = Vec::with_capacity(planes.len() * h * w);
    for p in planes {
        if p.dims() != [h, w] {
            return Err("the planes differ in size".into());
        }
        data.extend(p.to_host(client));
    }
    DeviceArray::from_host(client, Shape::new([planes.len(), h, w]), data).map_err(err)
}

/// The stack inside a value of kind `want` (a channel stack or a volume).
fn stack_of(op: &Op, inputs: &[Value], want: PortType) -> Result<DeviceArray<f32>, String> {
    match (inputs.first(), want) {
        (Some(Value::Channels(a)), PortType::Channels) | (Some(Value::Volume(a)), PortType::Volume) => Ok(a.clone()),
        (other, _) => Err(format!(
            "{} takes {}, got {}",
            op.title(),
            want.name(),
            other.map_or("nothing", |v| v.port().name())
        )),
    }
}

/// Runs an axis op, or `None` when `op` is not one.
pub(super) fn run_axes(op: &Op, client: &Client, inputs: &[Value]) -> Option<Result<Value, String>> {
    let out = match op {
        Op::SplitChannel { index } => {
            stack_of(op, inputs, PortType::Channels).and_then(|a| plane(client, &a, *index)).map(Value::Image)
        }
        Op::Slice { index } => {
            stack_of(op, inputs, PortType::Volume).and_then(|a| plane(client, &a, *index)).map(Value::Image)
        }
        Op::AsVolume {} => stack_of(op, inputs, PortType::Channels).map(Value::Volume),
        Op::AsChannels {} => stack_of(op, inputs, PortType::Volume).map(Value::Channels),
        Op::MergeRgb {} => {
            let planes: Result<Vec<&DeviceArray<f32>>, String> = (0..3)
                .map(|i| match inputs.get(i) {
                    Some(Value::Image(a)) => Ok(a),
                    other => Err(format!(
                        "Merge to RGB: input {} must be an image, got {}",
                        i + 1,
                        other.map_or("nothing", |v| v.port().name())
                    )),
                })
                .collect();
            planes.and_then(|p| stack(client, &p)).map(Value::Channels)
        }
        Op::Luminance {} => stack_of(op, inputs, PortType::Channels).and_then(|a| luminance(client, &a)).map(Value::Image),
        Op::ZProject { method } => stack_of(op, inputs, PortType::Volume)
            .and_then(|a| {
                let how = match method {
                    Projection::Max => ReduceOp::Max,
                    Projection::Mean => ReduceOp::Mean,
                    Projection::Sum => ReduceOp::Sum,
                    Projection::Min => ReduceOp::Min,
                };
                reduce_axis(client, &a, 0, how, &mut Workspace::new(client)).map_err(err)
            })
            .map(Value::Image),
        _ => return None,
    };
    Some(out)
}

/// Rec. 709 luma for three channels, the mean otherwise (on the host: one pass).
fn luminance(client: &Client, a: &DeviceArray<f32>) -> Result<DeviceArray<f32>, String> {
    let d = a.dims();
    let (n, h, w) = (d[0], d[1], d[2]);
    let weights: Vec<f32> = if n == 3 { vec![0.2126, 0.7152, 0.0722] } else { vec![1.0 / n.max(1) as f32; n] };
    let all = a.to_host(client);
    let mut out = vec![0.0f32; h * w];
    for (c, k) in weights.iter().enumerate() {
        for (o, v) in out.iter_mut().zip(&all[c * h * w..(c + 1) * h * w]) {
            *o += k * v;
        }
    }
    DeviceArray::from_host(client, Shape::new([h, w]), out).map_err(err)
}

/// An `Image → Image` op on a stack: run on every plane, the planes stacked again in the same
/// kind (channels stay channels, a volume a volume). Its other inputs (a second image, a mask)
/// are used as given, for every plane.
pub(super) fn per_plane(op: &Op, client: &Client, inputs: &[Value]) -> Option<Result<Value, String>> {
    let at = inputs.iter().position(Value::is_stack)?;
    if op.output() != PortType::Image || op.inputs().get(at).map(|p| p.0) != Some(PortType::Image) {
        return Some(Err(format!(
            "{} works on single images: add Split channel, Slice or Z project before it",
            op.title()
        )));
    }
    let (Value::Channels(a) | Value::Volume(a)) = &inputs[at] else { return None };
    let channels = matches!(inputs[at], Value::Channels(_));
    let run = || -> Result<Value, String> {
        let mut outs = Vec::with_capacity(a.dims()[0]);
        for i in 0..a.dims()[0] {
            let mut each = inputs.to_vec();
            each[at] = Value::Image(plane(client, a, i)?);
            match op.run(client, &each)? {
                Value::Image(o) => outs.push(o),
                other => return Err(format!("{} gave {} on a plane", op.title(), other.port().name())),
            }
        }
        let refs: Vec<&DeviceArray<f32>> = outs.iter().collect();
        let s = stack(client, &refs)?;
        Ok(if channels { Value::Channels(s) } else { Value::Volume(s) })
    };
    Some(run())
}

#[cfg(test)]
mod tests {
    use super::*;
    use lucem_core::test_support::test_targets;

    #[test]
    fn planes_split_merge_project_and_process_one_by_one() {
        let target = test_targets().into_iter().next().expect("a compute target");
        let client = target.client().unwrap();
        // Three 2 × 2 planes: 1s, 2s, 3s
        let data: Vec<f32> = (0..3).flat_map(|c| [c as f32 + 1.0; 4]).collect();
        let vol = Value::Volume(DeviceArray::from_host(&client, Shape::new([3, 2, 2]), data).unwrap());
        let host = |v: Value| match v {
            Value::Image(a) => a.to_host(&client),
            other => panic!("an image, got {}", other.port().name()),
        };
        let max = Op::ZProject { method: Projection::Max }.run(&client, std::slice::from_ref(&vol)).unwrap();
        assert_eq!(host(max), vec![3.0; 4]);
        let mean = Op::ZProject { method: Projection::Mean }.run(&client, std::slice::from_ref(&vol)).unwrap();
        assert_eq!(host(mean), vec![2.0; 4]);
        assert_eq!(host(Op::Slice { index: 1 }.run(&client, std::slice::from_ref(&vol)).unwrap()), vec![2.0; 4]);
        // Volume → channels → one channel; luminance of 1, 2, 3
        let ch = Op::AsChannels {}.run(&client, &[vol.clone()]).unwrap();
        assert_eq!(ch.port(), PortType::Channels);
        assert_eq!(host(Op::SplitChannel { index: 2 }.run(&client, std::slice::from_ref(&ch)).unwrap()), vec![3.0; 4]);
        let y = host(Op::Luminance {}.run(&client, std::slice::from_ref(&ch)).unwrap());
        assert!((y[0] - (0.2126 + 2.0 * 0.7152 + 3.0 * 0.0722)).abs() < 1e-5);
        // An image op on every plane keeps the stack's kind
        let inv = Op::Invert {}.run(&client, std::slice::from_ref(&vol)).unwrap();
        assert_eq!(inv.port(), PortType::Volume);
        assert_eq!(inv.planes(), 3);
        // A threshold does not run on a stack: it says what to add
        let e = Op::OtsuThreshold { bins: 256 }.run(&client, &[vol]).err().unwrap();
        assert!(e.contains("Z project"), "{e}");
        // Three images merged
        let img = |v: f32| Value::Image(DeviceArray::from_host(&client, Shape::new([2, 2]), vec![v; 4]).unwrap());
        let rgb = Op::MergeRgb {}.run(&client, &[img(1.0), img(2.0), img(3.0)]).unwrap();
        assert_eq!((rgb.port(), rgb.planes()), (PortType::Channels, 3));
    }
}
