//! Virtual-texture page table backed by a wgpu Rgba32Uint 2D-array texture.
//!
//! ```text
//! Layout:
//!   - One array layer per LOD level.
//!   - Width  = max_linear rounded up to a power of two (which the shaders rely
//!     on), at most max_texture_dimension_2d.
//!   - Height = ceil(max_linear / width).
//!   - Each texel encodes a single tile. Green and blue hold its lowest and highest
//!     value (f32 bits, or u32 for labels), so that ray marching can skip it. Alpha is the position of
//!     its slot in the atlas, in slots: 8 bits x, 8 bits y, 16 bits z. Red:
//!       bit 31     : resident
//!       bits 29-30 : atlas_id (2 bits, 0..=3) — which of up to MAX_ATLAS_COUNT
//!                    physical atlas textures holds this tile's voxel data
//!       bits  0-28 : timepoint `t`
//!     The shader compares the texel's t against a `desired_t` uniform; a
//!     mismatch is treated identically to non-resident, so the LOD fallback
//!     walks to a coarser tile rather than displaying stale-t data.
//!
//! Coordinate mapping (must match the shader):
//!   linear_index = tz * gy * gx + ty * gx + tx
//!   texel_x = linear_index % width
//!   texel_y = linear_index / width
//! ```

use crate::visuals::tile_border::ValueRange;
use crate::visuals::virtual_texture::LodLevelConfig;

/// The last timepoint that fits in an entry.
pub const MAX_TIMEPOINT: u32 = (1 << 29) - 1;

pub struct PageTable {
    pub texture: wgpu::Texture,
    pub texture_view: wgpu::TextureView,
    /// Width of the 2D page table texture (used for linear→2D coord mapping).
    pub width: u32,
    // (gx, gy, gz) for each LOD
    lod_grids: Vec<(u32, u32, u32)>,
}

impl PageTable {
    /// The longest row of tiles: a power of two, which the shaders rely on.
    fn max_width(device: &wgpu::Device) -> u32 {
        1 << device.limits().max_texture_dimension_2d.ilog2()
    }

    /// How many tiles a level can have.
    pub fn max_tiles(device: &wgpu::Device) -> u64 {
        let height = device.limits().max_texture_dimension_2d;
        u64::from(Self::max_width(device)) * u64::from(height)
    }

    /// No level may have more than [`Self::max_tiles`].
    pub fn new(device: &wgpu::Device, levels: &[LodLevelConfig]) -> Self {
        assert!(!levels.is_empty(), "PageTable requires at least one LOD level");

        let mut lod_grids = Vec::with_capacity(levels.len());
        let mut max_linear = 0u32;

        for level in levels {
            let (gz, gy, gx) = level.grid_size();
            lod_grids.push((gx, gy, gz));
            max_linear = max_linear.max(gz * gy * gx);
        }

        let pt_width  = max_linear.next_power_of_two().min(Self::max_width(device));
        let pt_height = max_linear.div_ceil(pt_width);
        let num_lods  = levels.len() as u32;

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("VT Page Table"),
            size: wgpu::Extent3d {
                width: pt_width,
                height: pt_height,
                // Pad to >= 2 layers so wgpu-hal-GL creates a real
                // GL_TEXTURE_2D_ARRAY object — its heuristic maps a
                // single-layer descriptor to plain GL_TEXTURE_2D, which
                // can't be sampled through a D2Array binding. The
                // shader's lod_count uniform bounds reads to the real
                // LOD count, so the padding layer is never read.
                depth_or_array_layers: num_lods.max(2),
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Rgba32Uint,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });

        let texture_view = texture.create_view(&wgpu::TextureViewDescriptor {
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });

        Self { texture, texture_view, width: pt_width, lod_grids }
    }

    /// Mark a tile as resident at the given atlas slot, tagged with the
    /// timepoint `t` whose data the slot currently holds. The shader
    /// compares `t` to its `desired_t` uniform; mismatched-t reads are
    /// treated as non-resident, so stale-t entries left behind after a
    /// scrub gracefully fall through to coarser LODs without needing
    /// explicit clearing on every desired_t change.
    #[allow(clippy::too_many_arguments)]
    pub fn update(&self, queue: &wgpu::Queue, lod: usize, tz: u32, ty: u32, tx: u32,
                  atlas_id: u32, t: u32, slot_position: [u32; 3], range: ValueRange) {
        let (gx, gy, _gz) = self.lod_grids[lod];
        let linear = tz * gy * gx + ty * gx + tx;
        let resident = 1 << 31 | (atlas_id & 0x3) << 29 | t & MAX_TIMEPOINT;
        let [x, y, z] = slot_position;
        let [low, high] = range.to_bits();
        let value = [resident, low, high, x | y << 8 | z << 16];
        self.write_texel(queue, lod as u32, linear, value);
    }

    /// Mark a tile as non-resident (clear its entry).
    pub fn clear(&self, queue: &wgpu::Queue, lod: usize, tz: u32, ty: u32, tx: u32) {
        let (gx, gy, _gz) = self.lod_grids[lod];
        let linear = tz * gy * gx + ty * gx + tx;
        self.write_texel(queue, lod as u32, linear, [0; 4]);
    }

    fn write_texel(&self, queue: &wgpu::Queue, layer: u32, linear: u32, value: [u32; 4]) {
        let px = linear % self.width;
        let py = linear / self.width;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin: wgpu::Origin3d { x: px, y: py, z: layer },
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::bytes_of(&value),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(self.width * 16),
                rows_per_image: None,
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
    }
}
