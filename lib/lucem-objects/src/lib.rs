//! `lucem-objects`: what an image analysis finds, as data every layer shares. Histology makes
//! them, the app draws and selects them, the session places them in regions.
//!
//! - [`objects`]: an object ([`HistObject`]: an annotation, a detection, a cell, a tile), its
//!   outline, centroid, class, intensity class and measurements.
//! - [`polygon`]: outlines: area, perimeter, centroid, bounds, point inside, labels traced into
//!   outlines and outlines filled into a raster.
//!
//! Coordinates are level-0 pixels of the slide.

pub mod objects;
pub mod polygon;

pub use objects::{ClassArea, HistObject, IntensityClass, Measurements, ObjectKind, Point, Polygon};
