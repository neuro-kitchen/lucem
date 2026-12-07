//! The lucem app's runtime side (as dsp-kitchen's `dspk-app-runtime`): what differs between the
//! desktop and a browser tab ([`platform`]), the compute device, the images on paired servers,
//! the page's calls to its server, and the recipes the app keeps. No drawing and no gpui: the
//! view-models (`lucem-app-viewmodels`) re-export it under their own paths.

pub mod data;
pub mod paths;
pub mod platform;
