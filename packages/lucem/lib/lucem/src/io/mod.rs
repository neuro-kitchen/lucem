//! Image readers, writers, procedural phantoms, and project manifest I/O for `lucem`.

pub mod description;
pub mod error;
pub mod image_io;
pub mod loader;
pub mod ome_zarr;
pub mod phantoms;
pub mod project_io;
pub mod pyramid;
pub mod samples;
pub mod zarr_writer;

pub use error::{IoError, IoResult};
pub use image_io::{LoadedImage, load_image_file, save_image_file};
pub use loader::{BlockLoader, LoadedBlock};
pub use ome_zarr::{
    OmeZarrContainerInfo, discover_workspace_data_paths, find_ome_zarr_root, inspect_ome_zarr_container,
    is_ome_zarr_path, load_ome_zarr, load_ome_zarr_with_options, workspace_data_dir,
};
pub use phantoms::{PhantomKind, generate_phantom};
pub use project_io::{ProjectManifest, SavedModifier};
pub use pyramid::{
    ChannelInfo, ChunkCodec, ChunkJob, ChunkSlot, DirStore, LevelInfo, MEMORY_TILE, Plane, PlaneAxis, Pyramid, Tile,
    TileSource, ZarrStore, decode_chunk_bytes, sample_volume,
};
pub use zarr_writer::{Sample, SampleType, WriterOptions, ZarrWriter};
