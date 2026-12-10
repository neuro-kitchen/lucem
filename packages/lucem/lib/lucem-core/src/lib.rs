//! Core of lucem: the one place every crate reaches a GPU (or the CPU runtime) through.
//!
//! - [`ComputeTarget`]: the name of a CubeCL backend across the workspace (CLI flag, Python
//!   argument, app setting, `LUCEM_BACKEND`), from kitchen-compute. Needs no GPU libraries.
//! - [`init`]: call first in every front end, so the environment variables read are `LUCEM_*`.
//! - [`stats`]: host statistics shared by lucem's crates (Otsu's split; percentiles are
//!   kitchen-math's).
//! - [`shape`]: [`Shape`] of C-contiguous arrays and [`AxisSplit`], the `[outer, len, inner]` view of
//!   one axis that lets a 1-D kernel work along any axis.
//! - [`compute`] (`compute` feature): kitchen-compute's layer (clients, persisted kernel and
//!   autotune caches, device shutdown at exit, launch geometry, autotune, timing), plus lucem's own
//!   image batches and pointwise op codes.
//! - [`memory`] (`compute` feature): [`DeviceArray`](memory::DeviceArray), typed buffers,
//!   [`Workspace`](memory::Workspace) and [`DeviceCache`](memory::DeviceCache) for reusing device
//!   memory, and the memory budget.
//! - [`element`] (`compute` feature): the element types kernels are generic over.
//!
//! The compute layer is kitchen-compute's, shared with every neuro-kitchen project (decision 0018);
//! buffers were ported from dsp-kitchen's `dspk-ops::core`. The reasons behind each rule are in the
//! maintainers' notes (`neuro-kitchen/knowledge/cubecl/`, outside this repository).

pub mod error;
/// lucem's names on the wire, as plain values: the runtime and the page both build kitchen-network's
/// `Service` from them (`lucem_runtime::SERVICE`, the page's start).
pub mod wire {
    /// The service's name: `/lucem`, `/lucem-serve.json`, `lucem-token`, `~/.config/lucem/`.
    pub const NAME: &str = "lucem";
    /// The session's protocol.
    pub const ALPN: &[u8] = b"lucem-stream/1";
    /// The pairing protocol.
    pub const PAIR_ALPN: &[u8] = b"lucem-pair/1";
}
pub mod shape;
pub mod stats;
pub mod tiling;

#[cfg(feature = "compute")]
pub mod compute;
#[cfg(feature = "compute")]
pub mod element;
#[cfg(feature = "compute")]
pub mod memory;
#[cfg(feature = "compute")]
#[doc(hidden)]
pub mod test_support;

/// The CubeCL every lucem crate builds on: kitchen-compute's (one version across the workspace;
/// used by [`runtime_test!`]).
#[cfg(feature = "compute")]
pub use kitchen_compute::cubecl;

pub use kitchen_compute::{ComputeError, ComputeTarget};

/// The names a backend was known by before kitchen-compute (`lucem_core::device::ComputeTarget`).
pub mod device {
    pub use kitchen_compute::{ComputeError, ComputeTarget};
}

/// The prefix of every environment variable lucem reads (`LUCEM_BACKEND`, `LUCEM_TEST_BACKENDS`,
/// `LUCEM_KERNEL_CACHE`, `LUCEM_CACHE_DIR`; the older `LUCEM_RUNTIME` and `LUCEM_TEST_RUNTIMES`
/// are still read).
pub const ENV_PREFIX: &str = "LUCEM";

/// Sets up lucem's compute layer: environment variables under `LUCEM_`. Call it first in every
/// front end (the app, the command line, the Python module, the web worker, the model programs);
/// calling it again does nothing.
pub fn init() {
    kitchen_compute::set_env_prefix(ENV_PREFIX);
}
pub use error::{CoreError, CoreResult};
pub use shape::{AxisSplit, Shape};
pub use tiling::{Block, Zyx};
