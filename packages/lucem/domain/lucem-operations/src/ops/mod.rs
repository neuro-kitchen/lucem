//! Operators as data: each [`Op`] is one node of a pipeline graph, serialized as
//! `{"op": "gaussian_blur", "sigma": 2.0}`. An op has typed inputs ([`Op::inputs`]) and one typed
//! output ([`Op::output`]), so the graph can check a connection before it runs; it runs on the
//! device ([`Op::run`]) and says how many pixels of context it reads around a pixel ([`Op::halo`]),
//! so a region can be processed with the margin it needs.

use lucem_core::cubecl::prelude::Client;
use lucem_core::memory::DeviceArray;
use lucem_ops::core::distance::euclidean_distance;
use lucem_ops::core::{StructuringElement, elementwise};
use lucem_ops::feature::{Canny, canny};
use lucem_ops::filter::gaussian::{GaussianBlur, difference_of_gaussians, gaussian_blur, unsharp_mask};
use lucem_ops::filter::gradient::{GradientFilter, laplace, sobel};
use lucem_ops::filter::order::{OrderFilter, median_filter};
use lucem_ops::filter::ridge::{RidgeFilter, frangi, sato};
use lucem_ops::intensity::contrast::{adjust_gamma, adjust_log, adjust_sigmoid};
use lucem_ops::intensity::equalize::{ClaheSettings, clahe};
use lucem_ops::measure::regions::{label_components, region_features};
use lucem_ops::morphology::binary::{
    BinaryMorphology, binary_close, binary_dilate, binary_erode, binary_open, fill_holes,
};
use lucem_ops::morphology::geodesic::{remove_small_holes, remove_small_objects};
use lucem_ops::morphology::grayscale::{GrayMorphology, black_tophat, morph_gradient, white_tophat};
use lucem_ops::morphology::skeleton::skeletonize;
use lucem_ops::restore::background::{RollingBall, rolling_ball};
use lucem_ops::restore::denoise::{Bilateral, TvChambolle, bilateral, tv_chambolle};
use lucem_ops::segment::labels::{BoundaryMode, clear_border, expand_labels, find_boundaries};
use lucem_ops::segment::watershed::{WatershedOptions, watershed};
use lucem_ops::threshold::global::{li, otsu, triangle};
use lucem_ops::threshold::hysteresis::hysteresis_threshold;
use lucem_ops::threshold::local::{WindowThreshold, niblack, sauvola};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

pub use lucem_data::{PortType, Value};

/// One operator and its parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum Op {
    /// Gaussian smoothing.
    GaussianBlur {
        sigma: f64,
    },
    /// Median in a disk of `radius` px.
    Median {
        radius: usize,
    },
    /// Sharpening: `x + amount · (x − blur(x))`.
    UnsharpMask {
        sigma: f64,
        amount: f64,
    },
    /// Band-pass: `blur(low) − blur(high)` (blob enhancement).
    DifferenceOfGaussians {
        low_sigma: f64,
        high_sigma: f64,
    },
    /// Gradient magnitude.
    Sobel {},
    /// Second derivative (edges, spots).
    Laplace {},
    /// Frangi multi-scale vessel / neurite ridge filter.
    Frangi {
        sigma_min: f64,
        sigma_max: f64,
        black_ridges: bool,
    },
    /// Sato multi-scale tubular structure filter.
    Sato {
        sigma_min: f64,
        sigma_max: f64,
        black_ridges: bool,
    },
    /// `gain · x^gamma` (values in 0–1).
    Gamma {
        gamma: f64,
        gain: f64,
    },
    /// Maps `[min, max]` to `[0, 1]`, clipped.
    Rescale {
        min: f64,
        max: f64,
    },
    /// Inverts intensities (`1 − x`, fused pointwise).
    Invert {},
    /// Logarithmic contrast adjustment (`gain · log2(1 + x)`).
    LogContrast {
        gain: f64,
    },
    /// Sigmoid contrast curve (`1 / (1 + exp(gain · (cutoff − x)))`).
    SigmoidContrast {
        cutoff: f64,
        gain: f64,
    },
    /// Contrast-limited adaptive histogram equalization.
    Clahe {
        clip_limit: f64,
        tiles: usize,
    },
    /// Subtracts the rolling-ball background.
    RollingBall {
        radius: f64,
    },
    /// Total-variation denoising.
    TvDenoise {
        weight: f64,
        iterations: usize,
    },
    /// Edge-preserving bilateral denoising.
    Bilateral {
        sigma_spatial: f64,
        sigma_color: f64,
    },
    /// Bright details smaller than the disk (background removal).
    WhiteTophat {
        radius: usize,
    },
    /// Dark details smaller than the disk.
    BlackTophat {
        radius: usize,
    },
    /// Dilation − erosion (outlines).
    MorphGradient {
        radius: usize,
    },
    /// Edges as a mask.
    Canny {
        sigma: f64,
    },
    /// Pixels above the Otsu threshold.
    OtsuThreshold {
        bins: usize,
    },
    /// Pixels above the Li minimum cross-entropy threshold.
    LiThreshold {
        bins: usize,
    },
    /// Pixels above the Triangle threshold (good for sparse fluorescence).
    TriangleThreshold {
        bins: usize,
    },
    /// Local adaptive Sauvola threshold.
    SauvolaThreshold {
        window_size: usize,
        k: f64,
    },
    /// Local adaptive Niblack threshold.
    NiblackThreshold {
        window_size: usize,
        k: f64,
    },
    /// Dual-threshold connected hysteresis binarization.
    HysteresisThreshold {
        low: f64,
        high: f64,
    },
    /// Pixels at or above `value`.
    Threshold {
        value: f64,
    },
    /// Mask opening (removes specks).
    Open {
        radius: usize,
    },
    /// Mask closing (fills gaps).
    Close {
        radius: usize,
    },
    Erode {
        radius: usize,
    },
    Dilate {
        radius: usize,
    },
    /// Fills all enclosed background holes in a mask.
    FillHoles {},
    /// Fills enclosed background holes smaller than `max_size` px.
    RemoveSmallHoles {
        max_size: usize,
    },
    /// Drops objects smaller than `min_size` px.
    RemoveSmall {
        min_size: usize,
    },
    /// Reduces foreground objects to 1-px skeletons.
    Skeletonize {},
    /// Euclidean distance transform from background (`Mask → Image`).
    DistanceTransform {},
    /// On where A or B is on.
    MaskUnion {},
    /// On where A and B are on.
    MaskIntersect {},
    /// On where A is on and B is off.
    MaskSubtract {},
    /// On where the mask is off.
    MaskInvert {},
    /// Connected objects of a mask, numbered.
    Label {},
    /// Grows the marker labels over the relief image (splits touching objects).
    Watershed {
        compactness: f64,
    },
    /// Dilates labels into background by up to `distance` px without overlapping.
    ExpandLabels {
        distance: f64,
    },
    /// Removes labeled objects touching the outer `buffer_size` px border.
    ClearBorder {
        buffer_size: usize,
    },
    /// Boundary pixels between distinct labels (`Labels → Mask`).
    FindBoundaries {},
    /// The image where the mask is on, 0 elsewhere.
    MaskImage {},
    /// `a · A + b · B`.
    Combine {
        a: f64,
        b: f64,
    },
    /// Pixelwise ratio `A / (B + eps)`.
    ChannelRatio {
        eps: f64,
    },
    /// Normalized difference `(A − B) / (A + B + eps)`.
    NormalizedDiff {
        eps: f64,
    },
    /// Pixelwise product `A · B`.
    ChannelProduct {},
    /// One row per labelled object: area, shape, intensity.
    Measure {},
    /// One channel of a channel stack (`Channels → Image`), counted from 0.
    SplitChannel {
        index: usize,
    },
    /// Three images as the red, green and blue channels of one image (`Image ×3 → Channels`).
    MergeRgb {},
    /// A channel stack's brightness (`Channels → Image`): Rec. 709 weights for three channels,
    /// else their mean.
    Luminance {},
    /// A volume flattened along z (`Volume → Image`).
    ZProject {
        method: Projection,
    },
    /// One plane of a volume (`Volume → Image`), counted from 0.
    Slice {
        index: usize,
    },
    /// A channel stack read as planes along z (`Channels → Volume`).
    AsVolume {},
    /// A volume read as a channel stack (`Volume → Channels`).
    AsChannels {},
}

impl Op {
    /// The `op` tag (`gaussian_blur`, …).
    pub fn tag(&self) -> &'static str {
        match self {
            Op::GaussianBlur { .. } => "gaussian_blur",
            Op::Median { .. } => "median",
            Op::UnsharpMask { .. } => "unsharp_mask",
            Op::DifferenceOfGaussians { .. } => "difference_of_gaussians",
            Op::Sobel {} => "sobel",
            Op::Laplace {} => "laplace",
            Op::Frangi { .. } => "frangi",
            Op::Sato { .. } => "sato",
            Op::Gamma { .. } => "gamma",
            Op::Rescale { .. } => "rescale",
            Op::Invert {} => "invert",
            Op::LogContrast { .. } => "log_contrast",
            Op::SigmoidContrast { .. } => "sigmoid_contrast",
            Op::Clahe { .. } => "clahe",
            Op::RollingBall { .. } => "rolling_ball",
            Op::TvDenoise { .. } => "tv_denoise",
            Op::Bilateral { .. } => "bilateral",
            Op::WhiteTophat { .. } => "white_tophat",
            Op::BlackTophat { .. } => "black_tophat",
            Op::MorphGradient { .. } => "morph_gradient",
            Op::Canny { .. } => "canny",
            Op::OtsuThreshold { .. } => "otsu_threshold",
            Op::LiThreshold { .. } => "li_threshold",
            Op::TriangleThreshold { .. } => "triangle_threshold",
            Op::SauvolaThreshold { .. } => "sauvola_threshold",
            Op::NiblackThreshold { .. } => "niblack_threshold",
            Op::HysteresisThreshold { .. } => "hysteresis_threshold",
            Op::Threshold { .. } => "threshold",
            Op::Open { .. } => "open",
            Op::Close { .. } => "close",
            Op::Erode { .. } => "erode",
            Op::Dilate { .. } => "dilate",
            Op::FillHoles {} => "fill_holes",
            Op::RemoveSmallHoles { .. } => "remove_small_holes",
            Op::RemoveSmall { .. } => "remove_small",
            Op::Skeletonize {} => "skeletonize",
            Op::DistanceTransform {} => "distance_transform",
            Op::MaskUnion {} => "mask_union",
            Op::MaskIntersect {} => "mask_intersect",
            Op::MaskSubtract {} => "mask_subtract",
            Op::MaskInvert {} => "mask_invert",
            Op::Label {} => "label",
            Op::Watershed { .. } => "watershed",
            Op::ExpandLabels { .. } => "expand_labels",
            Op::ClearBorder { .. } => "clear_border",
            Op::FindBoundaries {} => "find_boundaries",
            Op::MaskImage {} => "mask_image",
            Op::Combine { .. } => "combine",
            Op::ChannelRatio { .. } => "channel_ratio",
            Op::NormalizedDiff { .. } => "normalized_diff",
            Op::ChannelProduct {} => "channel_product",
            Op::Measure {} => "measure",
            Op::SplitChannel { .. } => "split_channel",
            Op::MergeRgb {} => "merge_rgb",
            Op::Luminance {} => "luminance",
            Op::ZProject { .. } => "z_project",
            Op::Slice { .. } => "slice",
            Op::AsVolume {} => "as_volume",
            Op::AsChannels {} => "as_channels",
        }
    }

    /// Its name for people.
    pub fn title(&self) -> &'static str {
        match self {
            Op::GaussianBlur { .. } => "Gaussian blur",
            Op::Median { .. } => "Median",
            Op::UnsharpMask { .. } => "Unsharp mask",
            Op::DifferenceOfGaussians { .. } => "Difference of Gaussians",
            Op::Sobel {} => "Sobel",
            Op::Laplace {} => "Laplace",
            Op::Frangi { .. } => "Frangi ridges",
            Op::Sato { .. } => "Sato ridges",
            Op::Gamma { .. } => "Gamma",
            Op::Rescale { .. } => "Rescale",
            Op::Invert {} => "Invert",
            Op::LogContrast { .. } => "Log contrast",
            Op::SigmoidContrast { .. } => "Sigmoid contrast",
            Op::Clahe { .. } => "CLAHE",
            Op::RollingBall { .. } => "Rolling ball",
            Op::TvDenoise { .. } => "TV denoise",
            Op::Bilateral { .. } => "Bilateral denoise",
            Op::WhiteTophat { .. } => "White top-hat",
            Op::BlackTophat { .. } => "Black top-hat",
            Op::MorphGradient { .. } => "Morph. gradient",
            Op::Canny { .. } => "Canny edges",
            Op::OtsuThreshold { .. } => "Otsu threshold",
            Op::LiThreshold { .. } => "Li threshold",
            Op::TriangleThreshold { .. } => "Triangle threshold",
            Op::SauvolaThreshold { .. } => "Sauvola local threshold",
            Op::NiblackThreshold { .. } => "Niblack local threshold",
            Op::HysteresisThreshold { .. } => "Hysteresis threshold",
            Op::Threshold { .. } => "Threshold",
            Op::Open { .. } => "Open",
            Op::Close { .. } => "Close",
            Op::Erode { .. } => "Erode",
            Op::Dilate { .. } => "Dilate",
            Op::FillHoles {} => "Fill holes",
            Op::RemoveSmallHoles { .. } => "Remove small holes",
            Op::RemoveSmall { .. } => "Remove small",
            Op::Skeletonize {} => "Skeletonize",
            Op::DistanceTransform {} => "Distance transform",
            Op::MaskUnion {} => "Mask union",
            Op::MaskIntersect {} => "Mask intersect",
            Op::MaskSubtract {} => "Mask subtract",
            Op::MaskInvert {} => "Mask invert",
            Op::Label {} => "Label objects",
            Op::Watershed { .. } => "Watershed",
            Op::ExpandLabels { .. } => "Expand labels",
            Op::ClearBorder { .. } => "Clear border",
            Op::FindBoundaries {} => "Find boundaries",
            Op::MaskImage {} => "Mask image",
            Op::Combine { .. } => "Combine",
            Op::ChannelRatio { .. } => "Channel ratio",
            Op::NormalizedDiff { .. } => "Normalized diff",
            Op::ChannelProduct {} => "Channel product",
            Op::Measure {} => "Measure",
            Op::SplitChannel { .. } => "Split channel",
            Op::MergeRgb {} => "Merge to RGB",
            Op::Luminance {} => "Luminance",
            Op::ZProject { .. } => "Z project",
            Op::Slice { .. } => "Slice",
            Op::AsVolume {} => "As volume",
            Op::AsChannels {} => "As channels",
        }
    }

    /// Its family (menus, colours).
    pub fn family(&self) -> &'static str {
        match self {
            Op::GaussianBlur { .. }
            | Op::Median { .. }
            | Op::UnsharpMask { .. }
            | Op::DifferenceOfGaussians { .. }
            | Op::Sobel {}
            | Op::Laplace {}
            | Op::Frangi { .. }
            | Op::Sato { .. } => "Filter",
            Op::Gamma { .. }
            | Op::Rescale { .. }
            | Op::Invert {}
            | Op::LogContrast { .. }
            | Op::SigmoidContrast { .. }
            | Op::Clahe { .. }
            | Op::Combine { .. }
            | Op::ChannelRatio { .. }
            | Op::NormalizedDiff { .. }
            | Op::ChannelProduct {}
            | Op::MaskImage {} => "Intensity",
            Op::RollingBall { .. }
            | Op::TvDenoise { .. }
            | Op::Bilateral { .. }
            | Op::WhiteTophat { .. }
            | Op::BlackTophat { .. }
            | Op::MorphGradient { .. } => "Restore",
            Op::Canny { .. }
            | Op::OtsuThreshold { .. }
            | Op::LiThreshold { .. }
            | Op::TriangleThreshold { .. }
            | Op::SauvolaThreshold { .. }
            | Op::NiblackThreshold { .. }
            | Op::HysteresisThreshold { .. }
            | Op::Threshold { .. } => "Threshold",
            Op::Open { .. }
            | Op::Close { .. }
            | Op::Erode { .. }
            | Op::Dilate { .. }
            | Op::FillHoles {}
            | Op::RemoveSmallHoles { .. }
            | Op::RemoveSmall { .. }
            | Op::Skeletonize {}
            | Op::DistanceTransform {}
            | Op::MaskUnion {}
            | Op::MaskIntersect {}
            | Op::MaskSubtract {}
            | Op::MaskInvert {} => "Mask",
            Op::Label {}
            | Op::Watershed { .. }
            | Op::ExpandLabels { .. }
            | Op::ClearBorder { .. }
            | Op::FindBoundaries {} => "Segment",
            Op::Measure {} => "Measure",
            Op::SplitChannel { .. }
            | Op::MergeRgb {}
            | Op::Luminance {}
            | Op::ZProject { .. }
            | Op::Slice { .. }
            | Op::AsVolume {}
            | Op::AsChannels {} => "Axes",
        }
    }

    /// Input types, in port order, with a name for each port.
    pub fn inputs(&self) -> Vec<(PortType, &'static str)> {
        use PortType::*;
        match self {
            Op::Open { .. }
            | Op::Close { .. }
            | Op::Erode { .. }
            | Op::Dilate { .. }
            | Op::FillHoles {}
            | Op::RemoveSmallHoles { .. }
            | Op::RemoveSmall { .. }
            | Op::Skeletonize {}
            | Op::DistanceTransform {}
            | Op::Label {}
            | Op::MaskInvert {} => vec![(Mask, "mask")],
            Op::MaskUnion {} | Op::MaskIntersect {} | Op::MaskSubtract {} => vec![(Mask, "A"), (Mask, "B")],
            Op::ExpandLabels { .. } | Op::ClearBorder { .. } | Op::FindBoundaries {} => vec![(Labels, "labels")],
            Op::Watershed { .. } => vec![(Image, "relief"), (Labels, "markers")],
            Op::MaskImage {} => vec![(Image, "image"), (Mask, "mask")],
            Op::Combine { .. } | Op::ChannelRatio { .. } | Op::NormalizedDiff { .. } | Op::ChannelProduct {} => {
                vec![(Image, "A"), (Image, "B")]
            }
            Op::Measure {} => vec![(Labels, "labels"), (Image, "intensity")],
            Op::SplitChannel { .. } | Op::Luminance {} | Op::AsVolume {} => vec![(Channels, "channels")],
            Op::ZProject { .. } | Op::Slice { .. } | Op::AsChannels {} => vec![(Volume, "volume")],
            Op::MergeRgb {} => vec![(Image, "red"), (Image, "green"), (Image, "blue")],
            _ => vec![(Image, "image")],
        }
    }

    pub fn output(&self) -> PortType {
        use PortType::*;
        match self {
            Op::Canny { .. }
            | Op::OtsuThreshold { .. }
            | Op::LiThreshold { .. }
            | Op::TriangleThreshold { .. }
            | Op::SauvolaThreshold { .. }
            | Op::NiblackThreshold { .. }
            | Op::HysteresisThreshold { .. }
            | Op::Threshold { .. }
            | Op::Open { .. }
            | Op::Close { .. }
            | Op::Erode { .. }
            | Op::Dilate { .. }
            | Op::FillHoles {}
            | Op::RemoveSmallHoles { .. }
            | Op::RemoveSmall { .. }
            | Op::Skeletonize {}
            | Op::MaskUnion {}
            | Op::MaskIntersect {}
            | Op::MaskSubtract {}
            | Op::MaskInvert {}
            | Op::FindBoundaries {} => Mask,
            Op::Label {} | Op::Watershed { .. } | Op::ExpandLabels { .. } | Op::ClearBorder { .. } => Labels,
            Op::Measure {} => Table,
            Op::MergeRgb {} | Op::AsChannels {} => Channels,
            Op::AsVolume {} => Volume,
            _ => Image,
        }
    }

    /// Pixels of context read around each output pixel (at the level it runs on). Ops that look
    /// at the whole input (thresholds, CLAHE, labelling) give their usual margin; their result on a
    /// region can differ from the whole image's.
    pub fn halo(&self) -> usize {
        let s = |sigma: f64| (4.0 * sigma.max(0.0)).ceil() as usize;
        match self {
            Op::GaussianBlur { sigma } | Op::UnsharpMask { sigma, .. } => s(*sigma),
            Op::DifferenceOfGaussians { low_sigma, high_sigma } => s(low_sigma.max(*high_sigma)),
            Op::Frangi { sigma_max, .. } | Op::Sato { sigma_max, .. } => s(*sigma_max),
            Op::Bilateral { sigma_spatial, .. } => (3.0 * sigma_spatial.max(0.0)).ceil() as usize + 1,
            Op::Canny { sigma } => s(*sigma) + 2,
            Op::Median { radius }
            | Op::WhiteTophat { radius }
            | Op::BlackTophat { radius }
            | Op::MorphGradient { radius }
            | Op::Erode { radius }
            | Op::Dilate { radius } => *radius,
            Op::Open { radius } | Op::Close { radius } => 2 * radius,
            Op::SauvolaThreshold { window_size, .. } | Op::NiblackThreshold { window_size, .. } => window_size / 2 + 1,
            Op::ExpandLabels { distance } => distance.ceil() as usize + 1,
            Op::Sobel {} | Op::Laplace {} | Op::FindBoundaries {} => 1,
            Op::RollingBall { radius } => (2.0 * radius).ceil() as usize,
            Op::TvDenoise { iterations, .. } => (*iterations).min(32),
            Op::Clahe { .. } => 32,
            _ => 0,
        }
    }

    /// The op for a level whose pixels are `ds` level-0 pixels: sizes (sigmas, radii, areas) are
    /// given in level-0 px, so a result looks the same at every pyramid level.
    pub fn at_downsample(&self, ds: f64) -> Op {
        let ds = ds.max(1e-9);
        let s = |v: f64| (v / ds).max(0.3);
        let r = |v: usize| ((v as f64 / ds).round() as usize).max(1);
        let odd_w = |v: usize| {
            let w = ((v as f64 / ds).round() as usize).max(3);
            if w.is_multiple_of(2) { w + 1 } else { w }
        };
        match self.clone() {
            Op::GaussianBlur { sigma } => Op::GaussianBlur { sigma: s(sigma) },
            Op::Median { radius } => Op::Median { radius: r(radius) },
            Op::UnsharpMask { sigma, amount } => Op::UnsharpMask { sigma: s(sigma), amount },
            Op::DifferenceOfGaussians { low_sigma, high_sigma } => {
                let (lo, hi) = (s(low_sigma), s(high_sigma));
                Op::DifferenceOfGaussians { low_sigma: lo, high_sigma: hi.max(lo * 1.01) }
            }
            Op::Frangi { sigma_min, sigma_max, black_ridges } => {
                let (lo, hi) = (s(sigma_min), s(sigma_max));
                Op::Frangi { sigma_min: lo, sigma_max: hi.max(lo), black_ridges }
            }
            Op::Sato { sigma_min, sigma_max, black_ridges } => {
                let (lo, hi) = (s(sigma_min), s(sigma_max));
                Op::Sato { sigma_min: lo, sigma_max: hi.max(lo), black_ridges }
            }
            Op::Bilateral { sigma_spatial, sigma_color } => {
                Op::Bilateral { sigma_spatial: s(sigma_spatial), sigma_color }
            }
            Op::RollingBall { radius } => Op::RollingBall { radius: (radius / ds).max(1.0) },
            Op::WhiteTophat { radius } => Op::WhiteTophat { radius: r(radius) },
            Op::BlackTophat { radius } => Op::BlackTophat { radius: r(radius) },
            Op::MorphGradient { radius } => Op::MorphGradient { radius: r(radius) },
            Op::Canny { sigma } => Op::Canny { sigma: s(sigma) },
            Op::SauvolaThreshold { window_size, k } => Op::SauvolaThreshold { window_size: odd_w(window_size), k },
            Op::NiblackThreshold { window_size, k } => Op::NiblackThreshold { window_size: odd_w(window_size), k },
            Op::Open { radius } => Op::Open { radius: r(radius) },
            Op::Close { radius } => Op::Close { radius: r(radius) },
            Op::Erode { radius } => Op::Erode { radius: r(radius) },
            Op::Dilate { radius } => Op::Dilate { radius: r(radius) },
            Op::RemoveSmallHoles { max_size } => {
                Op::RemoveSmallHoles { max_size: ((max_size as f64) / (ds * ds)).round() as usize }
            }
            Op::RemoveSmall { min_size } => {
                Op::RemoveSmall { min_size: ((min_size as f64) / (ds * ds)).round() as usize }
            }
            Op::ExpandLabels { distance } => Op::ExpandLabels { distance: (distance / ds).max(0.0) },
            other => other,
        }
    }

    /// Whether its result depends on statistics of its whole input (so a region of the image
    /// needs the value computed on the whole image).
    pub fn is_global(&self) -> bool {
        matches!(self, Op::OtsuThreshold { .. } | Op::LiThreshold { .. } | Op::TriangleThreshold { .. })
    }
}

/// Every op with its default parameters, in menu order.
pub fn catalog() -> Vec<Op> {
    vec![
        Op::GaussianBlur { sigma: 2.0 },
        Op::Median { radius: 2 },
        Op::UnsharpMask { sigma: 2.0, amount: 1.0 },
        Op::DifferenceOfGaussians { low_sigma: 1.0, high_sigma: 4.0 },
        Op::Sobel {},
        Op::Laplace {},
        Op::Frangi { sigma_min: 1.0, sigma_max: 5.0, black_ridges: false },
        Op::Sato { sigma_min: 1.0, sigma_max: 5.0, black_ridges: false },
        Op::Gamma { gamma: 0.7, gain: 1.0 },
        Op::Rescale { min: 0.0, max: 0.25 },
        Op::Invert {},
        Op::LogContrast { gain: 1.0 },
        Op::SigmoidContrast { cutoff: 0.5, gain: 10.0 },
        Op::Clahe { clip_limit: 0.01, tiles: 8 },
        Op::Combine { a: 1.0, b: -1.0 },
        Op::ChannelRatio { eps: 0.01 },
        Op::NormalizedDiff { eps: 0.01 },
        Op::ChannelProduct {},
        Op::MaskImage {},
        Op::RollingBall { radius: 25.0 },
        Op::TvDenoise { weight: 0.1, iterations: 50 },
        Op::Bilateral { sigma_spatial: 2.0, sigma_color: 0.1 },
        Op::WhiteTophat { radius: 8 },
        Op::BlackTophat { radius: 8 },
        Op::MorphGradient { radius: 2 },
        Op::OtsuThreshold { bins: 256 },
        Op::LiThreshold { bins: 256 },
        Op::TriangleThreshold { bins: 256 },
        Op::SauvolaThreshold { window_size: 15, k: 0.2 },
        Op::NiblackThreshold { window_size: 15, k: 0.2 },
        Op::HysteresisThreshold { low: 0.1, high: 0.3 },
        Op::Threshold { value: 0.1 },
        Op::Canny { sigma: 1.5 },
        Op::Open { radius: 2 },
        Op::Close { radius: 2 },
        Op::Erode { radius: 1 },
        Op::Dilate { radius: 1 },
        Op::FillHoles {},
        Op::RemoveSmallHoles { max_size: 64 },
        Op::RemoveSmall { min_size: 30 },
        Op::Skeletonize {},
        Op::DistanceTransform {},
        Op::MaskUnion {},
        Op::MaskIntersect {},
        Op::MaskSubtract {},
        Op::MaskInvert {},
        Op::Label {},
        Op::Watershed { compactness: 0.0 },
        Op::ExpandLabels { distance: 5.0 },
        Op::ClearBorder { buffer_size: 1 },
        Op::FindBoundaries {},
        Op::Measure {},
        Op::SplitChannel { index: 0 },
        Op::MergeRgb {},
        Op::Luminance {},
        Op::ZProject { method: Projection::Max },
        Op::Slice { index: 0 },
        Op::AsVolume {},
        Op::AsChannels {},
    ]
}

mod describe;
#[allow(unused_imports)]
pub use describe::*;
mod run;
#[allow(unused_imports)]
pub use run::*;
mod axes;
pub use axes::Projection;
#[cfg(test)]
mod tests;
