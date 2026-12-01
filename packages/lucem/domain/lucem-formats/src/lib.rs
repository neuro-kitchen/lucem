//! lucem's formats (kitchen's architecture: an app's domain, readers and writers): a slide walked
//! by kitchen's engine.
//!
//! - [`Slide`]: an image `lucem::io` reads (OME-Zarr, OME-TIFF, a plain image, a volume), at one level
//!   of its pyramid, as a kitchen-engine [`Domain`](kitchen_engine::Domain): tiles with the context
//!   the pipeline needs around them, each read on the device; outputs written next to each other
//!   as OME-Zarr (images, masks, labels) and CSV (tables); labels cut by tile borders joined after
//!   the walk (hard case B).
//! - [`exchange`]: a slide's values handed to a script and back (`.npy`, `.csv`), so kitchen-scripts'
//!   Python and Rust ops run on a slide.

pub mod exchange;
mod slide;

pub use slide::{DEFAULT_TILE, Slide, SlideOptions, default_output};
