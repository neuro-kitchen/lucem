//! Data layer: the shared store (project document, undo, open images, tool state, results), the
//! GPU device, what is remembered between runs, and the result computation.

pub mod document;
pub mod geojson;
pub mod jobs;
pub mod labels;
pub mod layout;
pub mod ml;
pub mod model_node;
pub mod objects;
pub mod prefs;
pub mod python_worker;
#[cfg(not(target_family = "wasm"))]
pub mod recipes_run;
pub mod results;
pub mod script;
pub mod selection;
pub mod settings;
pub mod store;
pub mod tools;

/// The runtime's (lucem-app-runtime), under the paths the app uses.
pub use lucem_app_runtime::data::{device, recipes, remote, server_api};
