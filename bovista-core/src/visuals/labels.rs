//! Labels visual — 2D segmentation-mask rendering (napari "Labels" layer).
//!
//! It's an [`Image`] in most ways: page table, slice geometry, LOD walk, blend modes,
//! timepoints, prefetch. The differences are:
//!
//!   * tiles are compressed, without loss, instead of being in an atlas;
//!   * each integer ID has its own color, by a hash into a palette or from a table, and 0 is
//!     transparent (see `label_slice.wgsl`);
//!   * the default palette is categorical.

use crate::renderer::Renderer;
use crate::visuals::image::{Image, Slice, Sliced};
use crate::visuals::tiled::{wrap_tiled, LabelColors};
use crate::visuals::virtual_texture::LodLevelConfig;

/// Segmentation-mask visual. See the module docs; behaves like [`Image`] but
/// renders integer label IDs as flat hashed colors (ID 0 = transparent).
pub struct Labels {
    inner: Image,
}

impl Labels {
    /// `lod_levels` go from high to low resolution. The tiles take up to `max_bytes` of GPU
    /// memory, but only as much as they need. As they're compressed, that's often far less than
    /// a byte per voxel.
    pub fn new(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, max_bytes: u64) -> Self {
        Self { inner: Image::of_labels(renderer, lod_levels, max_bytes) }
    }
}

wrap_tiled!(Labels, inner);

impl Sliced for Labels {
    fn slice(&self) -> &Slice { self.inner.slice() }
    fn slice_mut(&mut self) -> &mut Slice { self.inner.slice_mut() }
}

impl LabelColors for Labels {}
