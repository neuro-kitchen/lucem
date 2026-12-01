//! The screens: home, Explore, Pipeline, Analyze, Settings' sections.

/// Tables (Polars) on desktop; server-backed table curation on wasm32.
#[cfg(not(target_family = "wasm"))]
pub mod analyze;
#[cfg(target_family = "wasm")]
pub mod analyze_web;
/// A page's Code workspace (its scripts on the server); a computer has kitchen-editor's.
#[cfg(target_family = "wasm")]
pub mod code;
#[cfg(target_family = "wasm")]
pub mod code_lsp;
pub mod explore;
pub mod figure;
pub mod home;
pub mod pipeline;
pub mod pipeline_host;
pub mod server_images;
pub mod settings;
pub mod sign_in;
