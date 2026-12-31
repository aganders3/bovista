pub mod atlas;
pub mod clip_region;
mod colormap;
pub mod custom;
pub mod geometry;
pub mod image;
pub mod label_colors;
pub mod labels;
pub mod lines;
pub mod page_table;
pub mod points;
pub mod primitives;
pub mod gpu_structs;
pub(crate) mod tile_border;
pub mod tiled;
pub mod virtual_texture;
pub mod volume;

/// Device features that visuals make use of if they're there, mostly to draw volumes
/// faster. Request the ones the adapter has.
pub const OPTIONAL_FEATURES: wgpu::Features = {
    let features =
        wgpu::Features::FLOAT32_FILTERABLE.union(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM);
    if cfg!(target_vendor = "apple") {
        // see `VirtualTextureData::atlas_usage`
        features.union(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES)
    } else {
        features
    }
};

pub use clip_region::{ClipRegion, ClipSpace};
pub use custom::Custom;
pub use geometry::{Geometry, Markers, Mesh, Segments, Sprites};
pub use image::{Image, SlicePlane, Sliced};
pub use labels::Labels;
pub use lines::Lines;
pub use points::Points;
pub use tiled::{AtlasOptions, LabelColors, Tiled};
pub use virtual_texture::LodLevelConfig;
pub use volume::{
    LabelVolume, SurfaceColor, Volume, VolumeDebug, VolumeRendering,
};
