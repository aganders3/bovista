//! Virtual-texture page table backed by a wgpu Rgba32Uint 2D-array texture.
//!
//! ```text
//! Layout:
//!   - The tiles of all levels follow each other, finest first, so that coarse levels only
//!     take the room they need.
//!   - Width, and the number of array layers, are powers of two, which the shaders rely on.
//!   - Rows alternate between the layers. There are at least 2: wgpu-hal-GL makes a plain
//!     GL_TEXTURE_2D out of a single one, which can't be bound as an array.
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
//!   index   = first tile of the level + (tz * gy + ty) * gx + tx
//!   texel_x = index % width
//!   row     = index / width
//!   layer   = row % layers
//!   texel_y = row / layers
//! ```

use crate::visuals::tile_border::ValueRange;
use crate::visuals::virtual_texture::LodLevelConfig;

/// The last timepoint that fits in an entry.
pub const MAX_TIMEPOINT: u32 = (1 << 29) - 1;

pub struct PageTable {
    pub texture: wgpu::Texture,
    pub texture_view: wgpu::TextureView,
    layout: Layout,
}

/// Where the entry of each tile is.
#[derive(Clone, Debug)]
struct Layout {
    width: u32,
    height: u32,
    layers: u32,
    levels: Vec<LevelLayout>,
}

#[derive(Clone, Debug)]
struct LevelLayout {
    /// How many tiles the levels before it have.
    first: u32,
    /// (gx, gy, gz)
    grid: (u32, u32, u32),
}

impl Layout {
    /// `largest` is the longest side a texture can have, and `most_layers` how many layers.
    fn new(levels: &[LodLevelConfig], largest: u32, most_layers: u32) -> Result<Self, String> {
        let mut count = 0u64;
        let levels = levels
            .iter()
            .map(|level| {
                let first = count as u32;
                let (gz, gy, gx) = level.grid_size();
                count += u64::from(gz) * u64::from(gy) * u64::from(gx);
                LevelLayout { first, grid: (gx, gy, gz) }
            })
            .collect();
        let width = count.next_power_of_two().min(longest_row(largest).into());
        let rows = count.div_ceil(width);
        let layers = rows.div_ceil(largest.into()).next_power_of_two().max(2);
        if layers > most_layers.into() || count > u32::MAX.into() {
            return Err(format!("all levels together have {count} chunks, but this device can't show that many. Larger ones would do"));
        }
        Ok(Self { width: width as u32, height: rows.div_ceil(layers) as u32, layers: layers as u32, levels })
    }

    fn texel(&self, lod: usize, tz: u32, ty: u32, tx: u32) -> wgpu::Origin3d {
        let LevelLayout { first, grid: (gx, gy, _) } = self.levels[lod];
        let index = first + (tz * gy + ty) * gx + tx;
        let row = index / self.width;
        wgpu::Origin3d { x: index % self.width, y: row / self.layers, z: row % self.layers }
    }
}

/// How many tiles fit in a row: a power of two, which the shaders rely on.
fn longest_row(largest: u32) -> u32 {
    1 << largest.ilog2()
}

impl PageTable {
    /// How many tiles a level can have.
    pub fn max_tiles(device: &wgpu::Device) -> u64 {
        let largest = device.limits().max_texture_dimension_2d;
        u64::from(longest_row(largest)) * u64::from(largest)
    }

    /// No level may have more than [`Self::max_tiles`]. It's an error if they have too many together.
    pub fn new(device: &wgpu::Device, levels: &[LodLevelConfig]) -> Result<Self, String> {
        let limits = device.limits();
        let layout = Layout::new(levels, limits.max_texture_dimension_2d, limits.max_texture_array_layers)?;

        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("VT Page Table"),
            size: wgpu::Extent3d {
                width: layout.width,
                height: layout.height,
                depth_or_array_layers: layout.layers,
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

        Ok(Self { texture, texture_view, layout })
    }

    /// For the shaders: log2 of the width in the lower 16 bits, and of the number of layers in the others.
    pub fn shifts(&self) -> u32 {
        self.layout.width.ilog2() | self.layout.layers.ilog2() << 16
    }

    /// How many tiles the levels before this one have.
    pub fn first_tile(&self, lod: usize) -> u32 {
        self.layout.levels[lod].first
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
        let resident = 1 << 31 | (atlas_id & 0x3) << 29 | t & MAX_TIMEPOINT;
        let [x, y, z] = slot_position;
        let [low, high] = range.to_bits();
        let value = [resident, low, high, x | y << 8 | z << 16];
        self.write_texel(queue, self.layout.texel(lod, tz, ty, tx), value);
    }

    /// Mark a tile as non-resident (clear its entry).
    pub fn clear(&self, queue: &wgpu::Queue, lod: usize, tz: u32, ty: u32, tx: u32) {
        self.write_texel(queue, self.layout.texel(lod, tz, ty, tx), [0; 4]);
    }

    fn write_texel(&self, queue: &wgpu::Queue, origin: wgpu::Origin3d, value: [u32; 4]) {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &self.texture,
                mip_level: 0,
                origin,
                aspect: wgpu::TextureAspect::All,
            },
            bytemuck::bytes_of(&value),
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(16),
                rows_per_image: None,
            },
            wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashSet;

    fn levels(sizes: &[(u32, u32, u32)]) -> Vec<LodLevelConfig> {
        sizes
            .iter()
            .map(|&volume_size| LodLevelConfig {
                volume_size,
                tile_size: (1, 1, 1),
                voxel_size: (1.0, 1.0, 1.0),
                translation: (0.0, 0.0, 0.0),
            })
            .collect()
    }

    #[test]
    fn every_tile_has_a_texel_of_its_own() {
        let sizes = [(7, 5, 3), (4, 3, 2), (1, 1, 1)];
        for (largest, layers) in [(1024, 2), (16, 2), (10, 2), (8, 4), (4, 16)] {
            let layout = Layout::new(&levels(&sizes), largest, 256).unwrap();
            assert_eq!(layout.layers, layers);
            assert!(layout.width <= largest && layout.height <= largest);
            let mut texels = HashSet::new();
            for (lod, &(gz, gy, gx)) in sizes.iter().enumerate() {
                for (z, y, x) in (0..gz).flat_map(|z| (0..gy).flat_map(move |y| (0..gx).map(move |x| (z, y, x)))) {
                    let texel = layout.texel(lod, z, y, x);
                    assert!(texel.x < layout.width && texel.y < layout.height && texel.z < layout.layers);
                    assert!(texels.insert((texel.x, texel.y, texel.z)));
                }
            }
        }
        assert!(Layout::new(&levels(&sizes), 4, 8).is_err());
    }

    #[test]
    fn coarse_levels_take_little_room() {
        // 10,000 voxels along each side, in tiles of 64
        let sizes: Vec<_> = (0..8).map(|level| 157u32.div_ceil(1 << level)).map(|n| (n, n, n)).collect();
        let tiles: u64 = sizes.iter().map(|&(n, _, _)| u64::from(n).pow(3)).sum();
        let Layout { width, height, layers, .. } = Layout::new(&levels(&sizes), 8192, 256).unwrap();
        let texels = u64::from(width) * u64::from(height) * u64::from(layers);
        assert!(texels < tiles + tiles / 100, "{texels} for {tiles}");
    }
}
