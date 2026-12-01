//! The lucem app's view-models (MVVM, kitchen's decision 0010): the state of every screen and the
//! commands that change it, with no drawing, so they are tested without a window. The views
//! (`lucem-views`) draw them; the desktop and browser builds put the two together.
//!
//! - [`data`]: the store (the project, its images and results, the selection, the tools, jobs),
//!   the device, what is remembered between runs, the objects found and their layers.
//! - [`domain`]: plain models: the project document, its graph, annotations and commands
//!   (`lucem-session`), figures, tools.
//! - [`navigation`]: the workspaces.
//! - [`platform`]: what differs between the desktop and a browser tab.
//! - [`plugin`]: how a domain (histology) adds its state, its project files and its steps; its
//!   screens arrive through the views' `ViewPlugin`.

/// What a computer kept under lucem's old name (lumen) keeps working.
pub use lucem_ml::legacy;
pub mod data;
pub mod domain;
pub mod navigation;
pub mod platform;
pub mod plugin;
