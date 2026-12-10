//! The lucem app's view-models (MVVM, kitchen's decision 0010): the state of every screen and the
//! commands that change it, with no drawing, so they are tested without a window. The views
//! (`lucem-app-views`) draw them; the desktop and browser builds put the two together.
//!
//! - [`data`]: the store (the project, its images and results, the selection, the tools, jobs),
//!   the device, what is remembered between runs, the objects found and their layers.
//! - [`domain`]: the project document, its graph, annotations and commands (`lucem-session`).
//! - [`screens`]: each screen's state: Explore's viewing (tiles, viewport, volume), figures, the
//!   pipeline's catalog, the table's rows.
//! - [`ui`]: the app's tools and shared view state.
//! - [`navigation`]: the workspaces.
//! - [`platform`]: what differs between the desktop and a browser tab (lucem-app-runtime's).
//! - [`plugin`]: how a domain (histology) adds its state, its project files and its steps; its
//!   screens arrive through the views' `ViewPlugin`.

/// What a computer kept under lucem's old name (lumen) keeps working.
pub use lucem_ml::legacy;
pub mod data;
pub mod domain;
pub mod navigation;
pub mod plugin;
pub mod screens;
pub mod ui;

pub use lucem_app_runtime::platform;
