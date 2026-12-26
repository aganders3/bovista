pub mod atlas;
mod colormap;
pub mod custom;
pub mod geometry;
pub mod image;
pub mod label_colors;
pub mod labels;
pub mod lines;
pub mod page_table;
pub mod points;
pub mod gpu_structs;
mod tile_border;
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

pub use custom::Custom;
pub use geometry::{Markers, Mesh, Segments, Sprites};
pub use image::{Image, SliceOrientation, SlicePlane};
pub use labels::Labels;
pub use lines::Lines;
pub use points::Points;
pub use virtual_texture::LodLevelConfig;
pub use volume::{
    AverageVolume, DirectVolume, IsosurfaceVolume, LabelVolume, MinipVolume, MipVolume, Volume,
};
