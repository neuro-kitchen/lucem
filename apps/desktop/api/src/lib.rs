//! What a plugin of the lucem app may use (dsp-kitchen's rule 3: a plugin sees the packages and
//! this crate, nothing else of the app):
//!
//! - [`plugin`]: the contract a plugin implements ([`plugin::ViewPlugin`] for what it draws and
//!   adds to the frame, [`plugin::AppPlugin`] for its state and steps) and registers.
//! - [`data`], [`domain`], [`navigation`], [`platform`]: the store and the session, the domain's
//!   documents, the jobs, the platform's calls (lucem-viewmodels, under the paths the app uses).
//! - [`view`]: colormaps and images for the canvas (lucem-view).
//! - [`ui`]: the app's UI kit: theme and widgets.
//!
//! `lucem-views` draws the screens on it.

pub use lucem_view as view;
pub use lucem_viewmodels::{data, domain, legacy, navigation, platform};

pub mod plugin;
pub mod ui;
