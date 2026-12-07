//! Viewing support for `lucem`: interactive viewport camera math (`zoom`, `pan`, `fit_to_viewport`,
//! `screen_to_image`, `image_to_screen`), colormaps, and BGRA `RenderImage` tonemapping.

pub mod tiles;
pub mod tonemap;
pub mod viewport;
pub mod volume;

pub use tiles::{
    ChannelDisplay, LayerStyle, RegionReader, TileImage, TileKey, TileResult, TileService, bgra_image, composite_bgra,
    label_color, render_layer,
};
pub use tonemap::{ColormapLut, TonemapSettings, build_render_image};
pub use viewport::ViewportCamera;
pub use volume::{
    OrbitCamera, VolumeChannel, VolumeClip, VolumeMode, VolumeQuality, project_point, ray_midpoint_frac, render_volume,
    render_volume_rgba, render_volume_rgba_clipped, render_volume_rgba_cpu, unpack_bgra,
};
