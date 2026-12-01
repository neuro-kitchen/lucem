//! lucem's model (kitchen's architecture: an app's domain, its Model in MVVM): what flows on an
//! edge of a pipeline, and what the operations need from the data they walk.
//!
//! - [`Value`] and [`PortType`]: an image, a mask or labels on the device, or a table; their names
//!   are the contract's shared types.
//! - [`table`]: measurements gathered over a walk.
//! - [`stitch`]: objects cut by tile borders joined after the walk (the `finish` of labels,
//!   standard §4.3, hard case B).
//! - [`ImageDomain`]: a kitchen-engine [`Domain`](kitchen_engine::Domain) over images, as the
//!   operations see it (`lucem-formats` implements it for slides).

pub mod stitch;
pub mod table;
mod value;

pub use value::{PortType, Value};

use lucem_core::cubecl::prelude::Client;

/// The app's name, as its pipelines and run records give it.
pub const APP: &str = "lucem";

/// What lucem's operations need from the data they run on, besides kitchen-engine's walk.
pub trait ImageDomain: kitchen_engine::Domain<Data = Value> {
    /// The device every piece is on.
    fn client(&self) -> &Client;

    /// Level-0 pixels per pixel of the level walked (1 at full resolution). Sizes in parameters
    /// (sigmas, radii, areas) are in level-0 pixels, so a result looks the same at every level.
    fn downsample(&self) -> f64;

    /// The context to read around each piece, in pixels of the level walked: the most any path
    /// of the pipeline looks beyond a pixel. A lucem op's margin depends on its parameters (a
    /// blur's sigma), so it is worked out from the pipeline before each run and given here; the
    /// domain reads at least this much, and at least the contract's margin.
    fn set_halo(&mut self, halo: usize);
}
