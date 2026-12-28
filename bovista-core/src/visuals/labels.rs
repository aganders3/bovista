//! Labels visual — 2D segmentation-mask rendering (napari "Labels" layer).
//!
//! Labels reuse the entire virtual-texture slice path of [`Image`]: atlas,
//! page table, slice geometry, LOD walk, nearest sampling, blend modes,
//! timepoints, prefetch. The *only* differences are:
//!
//!   * the fragment shader runs in `ColorMode::LabelHash` — it reads the atlas
//!     sample as an integer ID, treats 0 as transparent background, and hashes
//!     every other ID to a stable colormap coordinate (see `virtual_tile.wgsl`);
//!   * label data is packed into the R16Float atlas *by magnitude* (exact to
//!     2048), not normalized — [`TileLoader`](crate::packing::TileLoader) does that;
//!   * the default palette is categorical.

use crate::renderer::Renderer;
use crate::visuals::image::{Image, Slice, Sliced};
use crate::visuals::tiled::{wrap_tiled, AtlasOptions, LabelColors};
use crate::visuals::virtual_texture::LodLevelConfig;

/// Segmentation-mask visual. See the module docs; behaves like [`Image`] but
/// renders integer label IDs as flat hashed colors (ID 0 = transparent).
pub struct Labels {
    inner: Image,
}

impl Labels {
    /// `lod_levels` go from high to low resolution. It's an error if any has a size of 0, or
    /// chunks that are too large for the device.
    pub fn new(renderer: &Renderer, lod_levels: Vec<LodLevelConfig>, atlas: AtlasOptions) -> Result<Self, String> {
        Ok(Self { inner: Image::build(renderer, lod_levels, atlas, true)? })
    }
}

wrap_tiled!(Labels, inner);

impl Sliced for Labels {
    fn slice(&self) -> &Slice { self.inner.slice() }
    fn slice_mut(&mut self) -> &mut Slice { self.inner.slice_mut() }
}

impl LabelColors for Labels {}
