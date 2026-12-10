//! `lucem-histology`: lucem's histology domain, on the `lucem-hist` family's algorithms.
//!
//! | module | what it does |
//! |---|---|
//! | [`session`] | a step ([`session::Action`]) and the steps of an analysis, kept as JSON, run again on other images |
//! | [`engine`] | the one way a step runs ([`engine::apply`]) on an image's [`engine::Analysis`], and what it did ([`engine::Outcome`]) |
//! | [`contract`] | each step as the neuro-kitchen contract describes an op (`hist:cells`), and back |
//! | [`service`] | the steps and their results by method, as JSON: what a server answers its pages with |
//! | [`output`] | where an analysis is stored: labels, Parquet tables, GeoParquet shapes, provenance |
//! | [`models`] | histology models as plugins (`plugins/tools/lucem-ml-<family>`): their families, tasks and licences |
//!
//! The app shows these through its histology plugin (`apps/desktop/plugins/histology`, lucem-app-hist); the app's
//! core, the session document and the command line's general commands never depend on them.

pub mod contract;
pub mod engine;
pub mod models;
#[cfg(not(target_family = "wasm"))]
pub mod output;
pub mod service;
pub mod session;

pub use lucem::objects::{HistObject, IntensityClass, ObjectKind, Point, Polygon};
pub use lucem_hist::{HistError, HistResult};
