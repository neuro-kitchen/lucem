//! The compute layer (`compute` feature): kitchen-compute's, the single entry point through which
//! every crate reaches a CubeCL backend, plus what is lucem's own.
//!
//! - From kitchen-compute: [`ComputeTask`] / [`ComputeTarget::run`] to run generic work on the
//!   selected backend, [`ComputeTarget::client`] for a client; [`configure_backend`] (compiled
//!   kernels and autotune decisions persist across processes); [`shutdown_devices`];
//!   [`LaunchGeometry`] and the position helpers kernels index with; [`tune`], [`pinning`],
//!   [`mod@bench`], [`limits`].
//! - lucem's own: [`batch`] (canonical image batches and tiles) and [`pointwise`] (op codes).
//!
//! Algorithm crates (`lucem-ops`, `lucem-hist`, the models) take a `Client` and use these; they
//! never inspect or special-case the device.

pub mod batch;
pub mod pointwise;

pub use kitchen_compute::*;
pub use kitchen_compute::{bench, launch, limits, pinning, tune};

pub use batch::{canonical_batch_size, canonical_tile_side, plan_tile_grid, TileSlice};
pub use pointwise::{apply_pointwise, POINTWISE_AFFINE, POINTWISE_CLAMP, POINTWISE_GAMMA, POINTWISE_RESCALE};
