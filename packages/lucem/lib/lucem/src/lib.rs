//! lucem: GPU image processing for biology, written once in CubeCL, and the stable parts around
//! it, a feature each:
//!
//! - [`core`]: shapes, tiling, device memory and the compute target (lucem-core).
//! - [`ops`] (feature `ops`): the image operations (lucem-ops).
//! - [`io`] (feature `io`): reading and writing images (TIFF, OME-Zarr, pyramids), projects,
//!   procedural phantoms and the app's samples.
//! - [`objects`] (feature `objects`; `parquet` for GeoParquet): what an analysis finds (outlines,
//!   cells, tiles, their measurements), as data every layer shares.
//!
//! The models' contract is `lucem-ml` (packages/models), not part of this crate.

pub use lucem_core as core;
#[cfg(feature = "ops")]
pub use lucem_ops as ops;

#[cfg(feature = "io")]
pub mod io;
#[cfg(feature = "objects")]
pub mod objects;

pub use lucem_core::memory::{DeviceArray, DeviceCache, Scratch, Workspace};
pub use lucem_core::{AxisSplit, ComputeError, ComputeTarget, CoreError, CoreResult, Shape};
#[cfg(feature = "ops")]
pub use lucem_ops::{OpsError, OpsResult};
