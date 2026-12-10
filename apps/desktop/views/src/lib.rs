//! The lucem app's views (MVVM, kitchen's decision 0010): drawing only, over the view-models
//! (`lucem-app-viewmodels`). The workstation on kitchen-shell's frame (title bar, workspaces, menus,
//! search, status bar, Settings), the screens, the image canvas and the widgets. The `lucem-app`
//! and `lucem-app-web` binaries are these views and their plugins.
//!
//! Layout: `commands` (what the app can do, declared once for menus, keys, search and agents),
//! `navigation` (key bindings), `screens/<feature>`, `ui` (theme tokens, widgets), `plugin` (how
//! a domain plugin adds its commands, menus and panel). `data`, `domain` and `platform` are the
//! view-models', re-exported so a screen's paths stay `crate::data::…`.

pub mod app;
pub mod commands;
pub mod navigation;
/// The plugin contract: lucem-app-api's (what a plugin may use).
pub use lucem_app_api::plugin;
pub mod screens;
#[cfg(any(test, feature = "test-support"))]
pub mod test_support;
pub mod ui;

/// The canvas' viewing (tiles, tonemap, viewport, volume): the view-models'.
pub use lucem_app_viewmodels::screens::explore::view;
pub use lucem_app_viewmodels::{data, domain, legacy, platform};
