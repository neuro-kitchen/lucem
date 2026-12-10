//! Checking an operation's parameters and running it on the device.

#[allow(unused_imports)]
use super::*;

impl Op {
    /// Checks the parameters (positive sizes, finite numbers).
    pub fn validate(&self) -> Result<(), String> {
        let pos = |name: &str, v: f64| {
            if v.is_finite() && v > 0.0 { Ok(()) } else { Err(format!("{name} must be a positive number")) }
        };
        let fin = |name: &str, v: f64| if v.is_finite() { Ok(()) } else { Err(format!("{name} must be a number")) };
        match self {
            Op::GaussianBlur { sigma } | Op::Canny { sigma } => pos("sigma", *sigma),
            Op::UnsharpMask { sigma, amount } => pos("sigma", *sigma).and(fin("amount", *amount)),
            Op::DifferenceOfGaussians { low_sigma, high_sigma } => {
                pos("low sigma", *low_sigma)?;
                pos("high sigma", *high_sigma)?;
                if high_sigma <= low_sigma { Err("high sigma must be larger than low sigma".into()) } else { Ok(()) }
            }
            Op::Frangi { sigma_min, sigma_max, .. } | Op::Sato { sigma_min, sigma_max, .. } => {
                pos("sigma min", *sigma_min)?;
                pos("sigma max", *sigma_max)?;
                if sigma_max < sigma_min { Err("sigma max must be ≥ sigma min".into()) } else { Ok(()) }
            }
            Op::Gamma { gamma, gain } => pos("gamma", *gamma).and(pos("gain", *gain)),
            Op::LogContrast { gain } => pos("gain", *gain),
            Op::SigmoidContrast { cutoff, gain } => fin("cutoff", *cutoff).and(pos("gain", *gain)),
            Op::Rescale { min, max } => {
                if min.is_finite() && max.is_finite() && max > min {
                    Ok(())
                } else {
                    Err("max must be larger than min".into())
                }
            }
            Op::Clahe { clip_limit, tiles } => {
                pos("clip limit", *clip_limit)?;
                if *tiles >= 2 { Ok(()) } else { Err("tiles must be at least 2".into()) }
            }
            Op::RollingBall { radius } => pos("radius", *radius),
            Op::TvDenoise { weight, iterations } => {
                pos("weight", *weight)?;
                if *iterations >= 1 { Ok(()) } else { Err("iterations must be at least 1".into()) }
            }
            Op::Bilateral { sigma_spatial, sigma_color } => {
                pos("sigma spatial", *sigma_spatial).and(pos("sigma color", *sigma_color))
            }
            Op::Median { radius }
            | Op::WhiteTophat { radius }
            | Op::BlackTophat { radius }
            | Op::MorphGradient { radius }
            | Op::Open { radius }
            | Op::Close { radius }
            | Op::Erode { radius }
            | Op::Dilate { radius } => {
                if *radius >= 1 && *radius <= 64 {
                    Ok(())
                } else {
                    Err("radius must be 1–64 px".into())
                }
            }
            Op::OtsuThreshold { bins } | Op::LiThreshold { bins } | Op::TriangleThreshold { bins } => {
                if (16..=4096).contains(bins) { Ok(()) } else { Err("bins must be 16–4096".into()) }
            }
            Op::SauvolaThreshold { window_size, k } | Op::NiblackThreshold { window_size, k } => {
                if *window_size < 3 || window_size % 2 == 0 {
                    return Err("window size must be an odd integer ≥ 3".into());
                }
                fin("k", *k)
            }
            Op::HysteresisThreshold { low, high } => {
                fin("low", *low)?;
                fin("high", *high)?;
                if high < low { Err("high must be ≥ low".into()) } else { Ok(()) }
            }
            Op::Threshold { value } => fin("value", *value),
            Op::Watershed { compactness } => {
                if compactness.is_finite() && *compactness >= 0.0 {
                    Ok(())
                } else {
                    Err("compactness must be ≥ 0".into())
                }
            }
            Op::ExpandLabels { distance } => {
                if distance.is_finite() && *distance >= 0.0 {
                    Ok(())
                } else {
                    Err("distance must be ≥ 0".into())
                }
            }
            Op::Combine { a, b } => fin("a", *a).and(fin("b", *b)),
            Op::ChannelRatio { eps } | Op::NormalizedDiff { eps } => pos("eps", *eps),
            Op::ChannelProduct {} => Ok(()),
            Op::RemoveSmall { .. }
            | Op::RemoveSmallHoles { .. }
            | Op::FillHoles {}
            | Op::Skeletonize {}
            | Op::DistanceTransform {}
            | Op::ClearBorder { .. }
            | Op::FindBoundaries {}
            | Op::Invert {}
            | Op::Sobel {}
            | Op::Laplace {}
            | Op::Label {}
            | Op::MaskImage {}
            | Op::Measure {}
            | Op::MaskUnion {}
            | Op::MaskIntersect {}
            | Op::MaskSubtract {}
            | Op::MaskInvert {}
            | Op::SplitChannel { .. }
            | Op::MergeRgb {}
            | Op::Luminance {}
            | Op::ZProject { .. }
            | Op::Slice { .. }
            | Op::AsVolume {}
            | Op::AsChannels {} => Ok(()),
        }
    }

    /// Runs the op on its inputs (in port order, already type-checked by the caller).
    pub fn run(&self, client: &Client, inputs: &[Value]) -> Result<Value, String> {
        self.validate()?;
        // Planes taken out or put together; an image op on a stack, plane by plane
        if let Some(out) = super::axes::run_axes(self, client, inputs) {
            return out;
        }
        if let Some(out) = super::axes::per_plane(self, client, inputs) {
            return out;
        }
        let e = |err: lucem_ops::OpsError| err.to_string();
        let image = |i: usize| match inputs.get(i) {
            Some(Value::Image(a)) => Ok(a),
            other => Err(format!(
                "{}: input {} must be an image, got {}",
                self.title(),
                i + 1,
                other.map_or("nothing", |v| v.port().name())
            )),
        };
        let mask = |i: usize| match inputs.get(i) {
            Some(Value::Mask(a)) => Ok(a),
            other => Err(format!(
                "{}: input {} must be a mask, got {}",
                self.title(),
                i + 1,
                other.map_or("nothing", |v| v.port().name())
            )),
        };
        let labels = |i: usize| match inputs.get(i) {
            Some(Value::Labels(a)) => Ok(a),
            other => Err(format!(
                "{}: input {} must be labels, got {}",
                self.title(),
                i + 1,
                other.map_or("nothing", |v| v.port().name())
            )),
        };
        let disk = |r: usize| StructuringElement::disk(r);
        Ok(match self {
            Op::GaussianBlur { sigma } => {
                Value::Image(gaussian_blur(client, image(0)?, &[*sigma, *sigma], &GaussianBlur::default()).map_err(e)?)
            }
            Op::Median { radius } => {
                Value::Image(median_filter(client, image(0)?, &disk(*radius), &OrderFilter::default()).map_err(e)?)
            }
            Op::UnsharpMask { sigma, amount } => Value::Image(
                unsharp_mask(client, image(0)?, &[*sigma, *sigma], *amount, &GaussianBlur::default()).map_err(e)?,
            ),
            Op::DifferenceOfGaussians { low_sigma, high_sigma } => Value::Image(
                difference_of_gaussians(
                    client,
                    image(0)?,
                    &[*low_sigma, *low_sigma],
                    &[*high_sigma, *high_sigma],
                    &GaussianBlur::default(),
                )
                .map_err(e)?,
            ),
            Op::Sobel {} => Value::Image(sobel(client, image(0)?, &GradientFilter::default()).map_err(e)?),
            Op::Laplace {} => {
                Value::Image(laplace(client, image(0)?, lucem_ops::core::PadMode::Reflect, 0.0).map_err(e)?)
            }
            Op::Frangi { sigma_min, sigma_max, black_ridges } => {
                let sigmas = ridge_sigmas(*sigma_min, *sigma_max);
                Value::Image(
                    frangi(
                        client,
                        image(0)?,
                        // γ (structureness) is scikit-image's 15 for 0–255 images; channels reach the
                        // ops in 0–1, where 15 suppresses every ridge: 15 / 255 here
                        &RidgeFilter {
                            sigmas,
                            black_ridges: *black_ridges,
                            gamma: 15.0 / 255.0,
                            ..RidgeFilter::default()
                        },
                    )
                    .map_err(e)?,
                )
            }
            Op::Sato { sigma_min, sigma_max, black_ridges } => {
                let sigmas = ridge_sigmas(*sigma_min, *sigma_max);
                Value::Image(
                    sato(
                        client,
                        image(0)?,
                        &RidgeFilter { sigmas, black_ridges: *black_ridges, ..RidgeFilter::default() },
                    )
                    .map_err(e)?,
                )
            }
            Op::Gamma { gamma, gain } => Value::Image(adjust_gamma(client, image(0)?, *gamma, *gain).map_err(e)?),
            Op::Rescale { min, max } => {
                let a = image(0)?;
                let out = DeviceArray::<f32>::empty(client, a.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::rescale_clip_into(client, a, &out, (*min, *max), (0.0, 1.0)).map_err(e)?;
                Value::Image(out)
            }
            Op::Invert {} => {
                let a = image(0)?;
                let out = DeviceArray::<f32>::empty(client, a.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::affine_into(client, a, &out, -1.0, 1.0).map_err(e)?;
                Value::Image(out)
            }
            Op::LogContrast { gain } => Value::Image(adjust_log(client, image(0)?, *gain, false).map_err(e)?),
            Op::SigmoidContrast { cutoff, gain } => {
                Value::Image(adjust_sigmoid(client, image(0)?, *cutoff, *gain, false).map_err(e)?)
            }
            Op::Clahe { clip_limit, tiles } => Value::Image(
                clahe(
                    client,
                    image(0)?,
                    ClaheSettings { grid_size: (*tiles, *tiles), clip_limit: *clip_limit, num_bins: 256 },
                )
                .map_err(e)?,
            ),
            Op::RollingBall { radius } => {
                let a = image(0)?;
                // Channels reach the ops in 0–1: the ball's height follows that range
                let bg = rolling_ball(client, a, &RollingBall::for_unit_range(*radius, a.ndim())).map_err(e)?;
                let out = DeviceArray::<f32>::empty(client, a.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::linear_combination_into(client, a, &bg, &out, 1.0, -1.0, 0.0).map_err(e)?;
                Value::Image(out)
            }
            Op::TvDenoise { weight, iterations } => Value::Image(
                tv_chambolle(
                    client,
                    image(0)?,
                    &TvChambolle { weight: *weight, max_num_iter: *iterations, ..TvChambolle::default() },
                )
                .map_err(e)?,
            ),
            Op::Bilateral { sigma_spatial, sigma_color } => Value::Image(
                bilateral(
                    client,
                    image(0)?,
                    &Bilateral {
                        sigma_spatial: *sigma_spatial,
                        sigma_color: Some(*sigma_color),
                        ..Bilateral::default()
                    },
                )
                .map_err(e)?,
            ),
            Op::WhiteTophat { radius } => {
                Value::Image(white_tophat(client, image(0)?, &disk(*radius), &GrayMorphology::default()).map_err(e)?)
            }
            Op::BlackTophat { radius } => {
                Value::Image(black_tophat(client, image(0)?, &disk(*radius), &GrayMorphology::default()).map_err(e)?)
            }
            Op::MorphGradient { radius } => {
                Value::Image(morph_gradient(client, image(0)?, &disk(*radius), &GrayMorphology::default()).map_err(e)?)
            }
            Op::Canny { sigma } => {
                Value::Mask(canny(client, image(0)?, &Canny { sigma: *sigma, ..Canny::default() }).map_err(e)?)
            }
            Op::OtsuThreshold { bins } => {
                let a = image(0)?;
                let t = otsu(client, a, *bins).map_err(e)?;
                Value::Mask(threshold(client, a, t)?)
            }
            Op::LiThreshold { bins } => {
                let a = image(0)?;
                let t = li(client, a, *bins).map_err(e)?;
                Value::Mask(threshold(client, a, t)?)
            }
            Op::TriangleThreshold { bins } => {
                let a = image(0)?;
                let t = triangle(client, a, *bins).map_err(e)?;
                Value::Mask(threshold(client, a, t)?)
            }
            Op::SauvolaThreshold { window_size, k } => {
                let a = image(0)?;
                let surface = sauvola(
                    client,
                    a,
                    &WindowThreshold { window_size: *window_size, k: *k, ..WindowThreshold::default() },
                )
                .map_err(e)?;
                Value::Mask(threshold_surface(client, a, &surface)?)
            }
            Op::NiblackThreshold { window_size, k } => {
                let a = image(0)?;
                let surface = niblack(
                    client,
                    a,
                    &WindowThreshold { window_size: *window_size, k: *k, ..WindowThreshold::default() },
                )
                .map_err(e)?;
                Value::Mask(threshold_surface(client, a, &surface)?)
            }
            Op::HysteresisThreshold { low, high } => {
                Value::Mask(hysteresis_threshold(client, image(0)?, *low, *high).map_err(e)?)
            }
            Op::Threshold { value } => Value::Mask(threshold(client, image(0)?, *value)?),
            Op::Open { radius } => {
                Value::Mask(binary_open(client, mask(0)?, &disk(*radius), &BinaryMorphology::default()).map_err(e)?)
            }
            Op::Close { radius } => {
                Value::Mask(binary_close(client, mask(0)?, &disk(*radius), &BinaryMorphology::default()).map_err(e)?)
            }
            Op::Erode { radius } => {
                Value::Mask(binary_erode(client, mask(0)?, &disk(*radius), &BinaryMorphology::default()).map_err(e)?)
            }
            Op::Dilate { radius } => {
                Value::Mask(binary_dilate(client, mask(0)?, &disk(*radius), &BinaryMorphology::default()).map_err(e)?)
            }
            Op::FillHoles {} => Value::Mask(fill_holes(client, mask(0)?, None).map_err(e)?),
            Op::RemoveSmallHoles { max_size } => {
                Value::Mask(remove_small_holes(client, mask(0)?, *max_size, None).map_err(e)?)
            }
            Op::RemoveSmall { min_size } => {
                Value::Mask(remove_small_objects(client, mask(0)?, *min_size, None).map_err(e)?)
            }
            Op::Skeletonize {} => Value::Mask(skeletonize(client, mask(0)?).map_err(e)?),
            Op::DistanceTransform {} => {
                Value::Image(euclidean_distance::<u32, f32>(client, mask(0)?, None).map_err(e)?)
            }
            Op::Label {} => Value::Labels(label_components(client, mask(0)?, None).map_err(e)?.labels),
            Op::Watershed { compactness } => {
                let opts = WatershedOptions { compactness: *compactness, ..WatershedOptions::default() };
                Value::Labels(watershed(client, image(0)?, labels(1)?, None, None, &opts).map_err(e)?)
            }
            Op::ExpandLabels { distance } => {
                Value::Labels(expand_labels(client, labels(0)?, *distance, None).map_err(e)?)
            }
            Op::ClearBorder { buffer_size } => {
                Value::Labels(clear_border(client, labels(0)?, *buffer_size, 0).map_err(e)?)
            }
            Op::FindBoundaries {} => {
                Value::Mask(find_boundaries(client, labels(0)?, 1, BoundaryMode::Thick, 0).map_err(e)?)
            }
            Op::MaskUnion {} => Value::Mask(mask_pair(client, mask(0)?, mask(1)?, self.title(), 0)?),
            Op::MaskIntersect {} => Value::Mask(mask_pair(client, mask(0)?, mask(1)?, self.title(), 1)?),
            Op::MaskSubtract {} => Value::Mask(mask_pair(client, mask(0)?, mask(1)?, self.title(), 2)?),
            Op::MaskInvert {} => {
                let m = mask(0)?;
                let out = DeviceArray::<u32>::empty(client, m.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::mask_invert_into(client, m, &out).map_err(e)?;
                Value::Mask(out)
            }
            Op::MaskImage {} => {
                let (a, m) = (image(0)?, mask(1)?);
                if a.dims() != m.dims() {
                    return Err("Mask image: the image and the mask differ in size".into());
                }
                let out = DeviceArray::<f32>::empty(client, a.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::mask_image_into(client, a, m, &out).map_err(e)?;
                Value::Image(out)
            }
            Op::Combine { a, b } => {
                let (x, y) = (image(0)?, image(1)?);
                if x.dims() != y.dims() {
                    return Err("Combine: A and B differ in size".into());
                }
                let out = DeviceArray::<f32>::empty(client, x.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::linear_combination_into(client, x, y, &out, *a, *b, 0.0).map_err(e)?;
                Value::Image(out)
            }
            Op::ChannelRatio { eps } => {
                let (x, y) = (image(0)?, image(1)?);
                if x.dims() != y.dims() {
                    return Err("Channel ratio: A and B differ in size".into());
                }
                let out = DeviceArray::<f32>::empty(client, x.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::ratio_into(client, x, y, &out, *eps).map_err(e)?;
                Value::Image(out)
            }
            Op::NormalizedDiff { eps } => {
                let (x, y) = (image(0)?, image(1)?);
                if x.dims() != y.dims() {
                    return Err("Normalized diff: A and B differ in size".into());
                }
                let out = DeviceArray::<f32>::empty(client, x.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::norm_diff_into(client, x, y, &out, *eps).map_err(e)?;
                Value::Image(out)
            }
            Op::ChannelProduct {} => {
                let (x, y) = (image(0)?, image(1)?);
                if x.dims() != y.dims() {
                    return Err("Channel product: A and B differ in size".into());
                }
                let out = DeviceArray::<f32>::empty(client, x.shape().clone()).map_err(|err| err.to_string())?;
                elementwise::mul_into(client, x, y, &out).map_err(e)?;
                Value::Image(out)
            }
            Op::Measure {} => Value::Table(region_features(client, labels(0)?, Some(image(1)?)).map_err(e)?),
            // Run above (axes::run_axes)
            Op::SplitChannel { .. }
            | Op::MergeRgb {}
            | Op::Luminance {}
            | Op::ZProject { .. }
            | Op::Slice { .. }
            | Op::AsVolume {}
            | Op::AsChannels {} => unreachable!("axis ops run in axes::run_axes"),
        })
    }
}

/// A pixel-by-pixel device combination of two masks (0 / 1): `op` `0` = union, `1` = intersect, `2` = subtract.
pub(super) fn mask_pair(
    client: &Client,
    a: &DeviceArray<u32>,
    b: &DeviceArray<u32>,
    name: &str,
    op: u32,
) -> Result<DeviceArray<u32>, String> {
    if a.dims() != b.dims() {
        return Err(format!("{name}: the masks differ in size"));
    }
    let out = DeviceArray::<u32>::empty(client, a.shape().clone()).map_err(|e| e.to_string())?;
    elementwise::mask_pair_into(client, a, b, &out, op).map_err(|e| e.to_string())?;
    Ok(out)
}

pub(super) fn threshold(client: &Client, a: &DeviceArray<f32>, t: f64) -> Result<DeviceArray<u32>, String> {
    let m = DeviceArray::<u32>::empty(client, a.shape().clone()).map_err(|e| e.to_string())?;
    elementwise::threshold_scalar_into(client, a, t, true, &m).map_err(|e| e.to_string())?;
    Ok(m)
}

/// Binarizes `a >= surface` entirely on the device (`a - surface >= 0`).
pub(super) fn threshold_surface(
    client: &Client,
    a: &DeviceArray<f32>,
    surface: &DeviceArray<f32>,
) -> Result<DeviceArray<u32>, String> {
    let diff = DeviceArray::<f32>::empty(client, a.shape().clone()).map_err(|e| e.to_string())?;
    elementwise::linear_combination_into(client, a, surface, &diff, 1.0, -1.0, 0.0).map_err(|e| e.to_string())?;
    threshold(client, &diff, 0.0)
}

/// Builds 4–5 evenly spaced Gaussian scales across `[sigma_min, sigma_max]` for ridge filters.
pub(super) fn ridge_sigmas(min_s: f64, max_s: f64) -> Vec<f64> {
    if (max_s - min_s).abs() < 1e-6 {
        return vec![min_s];
    }
    let steps = 4usize;
    (0..=steps).map(|i| min_s + (max_s - min_s) * (i as f64 / steps as f64)).collect()
}
