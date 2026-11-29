//! lucem's operations (kitchen's architecture: an app's ops, described to the contract; formerly
//! `lucem-pipeline`): operators as typed graph nodes ([`ops`]), described to the neuro-kitchen
//! contract and run by kitchen's engine over a slide's tiles ([`contract`]); the interactive
//! preview over image regions ([`eval`]); your own functions over images of any size
//! ([`custom`]); the older pipeline format, converted on open ([`spec`]); and the older
//! single-input modifier stack with live analytics ([`modifier`], [`executor`]).

pub mod autotune;
pub mod contract;
pub mod custom;
pub mod eval;
#[cfg(not(target_family = "wasm"))]
pub mod executor;
pub mod modifier;
pub mod ops;
pub mod spec;

pub use eval::{align_region, at_downsample, crop_and_download, crop_and_download_async, evaluate, evaluate_all, evaluate_cached, halo, EvalCache, EvalTimings, Plan, PlanNode, READ_GRID};
#[cfg(not(target_family = "wasm"))]
pub use executor::{PipelineExecutionResult, PipelineExecutor};
pub use modifier::{ModifierKind, ModifierNode};
pub use custom::{measure, run_spec, segment, transform, BlockContext, RunError, RunOptions, RunSummary, Walk};
pub use ops::{catalog, Op, PortType, Value};
pub use spec::{PipelineSpec, SpecNode};
pub use lucem_model::stitch::{LabelStitcher, Stitched};
pub use lucem_model::table::Table;
pub use lucem_model::{stitch, table};
