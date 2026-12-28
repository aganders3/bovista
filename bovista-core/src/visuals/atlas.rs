//! Keeps tiles as they are, in 3D textures that are a grid of slots.

use crate::visuals::gpu_structs::{TileData, TileKey};
use crate::visuals::page_table;
use crate::visuals::tile_border::{padded_tile, value_range, LowFaces, NEIGHBORS};
use crate::visuals::virtual_texture::MAX_ATLAS_COUNT;
use std::collections::{HashMap, HashSet};

/// Up to `MAX_ATLAS_COUNT` textures of the same size, each with its own free list.
pub struct Atlas {
    /// Slots that aren't in use, by texture.
    free_slots: Vec<Vec<u32>>,
    textures: Vec<wgpu::Texture>,
    /// Always `MAX_ATLAS_COUNT` of them: entries past the textures in use are of 1×1×1
    /// dummies, so that the shader's bind group is always complete.
    views: Vec<wgpu::TextureView>,
    /// `R16Float` (2 bytes/voxel) or `R32Float` (exact for u16 and for
    /// integers up to 2^24, at twice the memory), or `R16Unorm` (2 bytes/voxel,
    /// exact for u16; see `supported_format`), or `R8Unorm` (1 byte/voxel, exact for
    /// u8). `Rgba8Unorm` and `Rgba16Float` hold
    /// colors with straight alpha.
    format: wgpu::TextureFormat,
    cols: u32,
    rows: u32,
    /// Slots of all textures together.
    capacity: usize,
    /// Voxels (z, y, x).
    tile_size: (u32, u32, u32),
    /// Whether slots have room for one more voxel at the end of each axis, holding
    /// the start of the next tiles. Linear filtering then works everywhere in a
    /// tile. Only volumes do this.
    apron: u32,
    tiles: HashMap<TileKey, AtlasTile>,
}

struct AtlasTile {
    atlas: u32,
    slot: u32,
    /// Lowest and highest value, including the apron.
    range: (f32, f32),
    /// The voxels that go in the aprons of the tiles before this one.
    low_faces: Option<LowFaces>,
}

/// The range of tiles outside of volumes, where it's of no use.
const ANY_VALUE: (f32, f32) = (f32::MIN, f32::MAX);

impl Atlas {
    /// `max_tiles` is the *total* slot budget; it's split evenly between `count` textures,
    /// from 1 to `MAX_ATLAS_COUNT`. For ray marching, it keeps track of the range of values
    /// in each tile, and gives tiles a border that makes the atlas filterable.
    pub fn new(
        device: &wgpu::Device,
        tile_size: (u32, u32, u32),
        max_tiles: usize,
        count: usize,
        format: wgpu::TextureFormat,
        for_volume: bool,
    ) -> Self {
        let count = count.clamp(1, MAX_ATLAS_COUNT);
        let apron = for_volume as u32;

        // From here on, sizes are those of a slot.
        let (tile_d, tile_h, tile_w) = (tile_size.0 + apron, tile_size.1 + apron, tile_size.2 + apron);

        // Per-atlas slot budget. Round up so the sum >= max_tiles.
        let capacity_per_atlas = max_tiles.div_ceil(count);

        // Clamp the PER-ATLAS grid to the device's 3D texture dimension
        // limits. Multi-atlas multiplies *capacity*, not per-texture size.
        let max_dim = device.limits().max_texture_dimension_3d;
        let max_cols   = (max_dim / tile_w).max(1);
        let max_rows   = (max_dim / tile_h).max(1);
        let max_layers = (max_dim / tile_d).max(1);
        let effective_per_atlas =
            capacity_per_atlas.min((max_cols * max_rows * max_layers) as usize);

        // Distribute slots evenly across the three axes of each atlas.
        let cbrt_cap = (effective_per_atlas as f64).cbrt().ceil() as u32;
        let cols   = cbrt_cap.min(max_cols).max(1);
        let rows   = cbrt_cap.min(max_rows).max(1);
        let layers = (effective_per_atlas as u32).div_ceil(cols * rows)
            .min(max_layers)
            .max(1);

        // cols*rows*layers may exceed effective_per_atlas due to grid rounding.
        let per_atlas_capacity = effective_per_atlas.min((cols * rows * layers) as usize);
        let capacity = per_atlas_capacity * count;
        if capacity < max_tiles {
            log::warn!(
                "VT atlas clamped from {} to {} slots ({} × {}/atlas) by GPU \
                 max_texture_dimension_3d={} (tile={}x{}x{} → max grid {}x{}x{}).",
                max_tiles, capacity, count, per_atlas_capacity, max_dim,
                tile_w, tile_h, tile_d,
                max_cols, max_rows, max_layers,
            );
        }

        let textures: Vec<wgpu::Texture> = (0..MAX_ATLAS_COUNT)
            .map(|i| {
                let is_real = i < count;
                let (width, height, depth_or_array_layers) =
                    if is_real { (tile_w * cols, tile_h * rows, tile_d * layers) } else { (1, 1, 1) };
                device.create_texture(&wgpu::TextureDescriptor {
                    label: Some(if is_real { "VT Atlas" } else { "VT Atlas (dummy)" }),
                    size: wgpu::Extent3d { width, height, depth_or_array_layers },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D3,
                    format,
                    usage: Self::usage(device, format, for_volume),
                    view_formats: &[],
                })
            })
            .collect();
        Self {
            // In reverse, so that slot 0 is the first to go.
            free_slots: vec![(0..per_atlas_capacity as u32).rev().collect(); count],
            views: textures.iter().map(|texture| texture.create_view(&Default::default())).collect(),
            textures,
            format,
            cols,
            rows,
            capacity,
            tile_size,
            apron,
            tiles: HashMap::new(),
        }
    }

    /// The voxel format to use when `wanted` is asked for. That's what it returns,
    /// except that not all devices have `R16Unorm`.
    pub fn supported_format(device: &wgpu::Device, wanted: wgpu::TextureFormat) -> wgpu::TextureFormat {
        if device.features().contains(wanted.required_features()) {
            wanted
        } else {
            wgpu::TextureFormat::R32Float
        }
    }

    fn usage(device: &wgpu::Device, format: wgpu::TextureFormat, for_volume: bool) -> wgpu::TextureUsages {
        let usage = wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST;
        // Apple GPUs compress textures that shaders only read. That makes ray
        // marching take about twice as long (measured on an M4 Pro), so say that
        // shaders may write to them.
        let can_store = matches!(
            format,
            wgpu::TextureFormat::R32Float | wgpu::TextureFormat::Rgba8Unorm | wgpu::TextureFormat::Rgba16Float
        )
            || device.features().contains(wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES);
        if for_volume && cfg!(target_vendor = "apple") && can_store {
            usage | wgpu::TextureUsages::STORAGE_BINDING
        } else {
            usage
        }
    }

    pub fn format(&self) -> wgpu::TextureFormat { self.format }
    pub fn views(&self) -> &[wgpu::TextureView] { &self.views }
    /// How many textures are in use.
    pub fn count(&self) -> usize { self.free_slots.len() }
    pub fn cols(&self) -> u32 { self.cols }
    pub fn rows(&self) -> u32 { self.rows }
    pub fn capacity(&self) -> usize { self.capacity }
    /// How many voxels of the next tiles each slot holds, per axis.
    pub fn apron(&self) -> u32 { self.apron }

    pub fn len(&self) -> usize { self.tiles.len() }
    pub fn contains(&self, key: &TileKey) -> bool { self.tiles.contains_key(key) }
    pub fn keys(&self) -> impl Iterator<Item = &TileKey> { self.tiles.keys() }

    /// What values in the data's own units are divided by in the atlas. `R16Unorm` and
    /// `R8Unorm` textures hold integers, but shaders read them as 0 to 1.
    pub fn value_scale(&self) -> f32 {
        match self.format {
            wgpu::TextureFormat::R16Unorm => u16::MAX as f32,
            wgpu::TextureFormat::R8Unorm => u8::MAX as f32,
            _ => 1.0,
        }
    }

    /// Whether voxels are colors rather than values.
    pub fn holds_colors(&self) -> bool { self.format.components() == 4 }

    /// Whether a tile has the atlas's format, fits a slot, and has as many bytes
    /// as its shape says.
    pub fn accepts(&self, data: &TileData) -> bool {
        let (tile_d, tile_h, tile_w) = self.tile_size;
        let voxels = data.z_shape as usize * data.y_shape as usize * data.x_shape as usize;
        data.format == self.format
            && data.data.len() == voxels * data.bytes_per_voxel() as usize
            && data.x_shape <= tile_w
            && data.y_shape <= tile_h
            && data.z_shape <= tile_d
    }

    /// The page-table entry of a tile. See page_table.rs.
    pub fn entry(&self, key: &TileKey) -> Option<[u32; 4]> {
        let &AtlasTile { atlas, slot, range, .. } = self.tiles.get(key)?;
        let [x, y, z] = self.slot_position(slot);
        Some([
            page_table::RESIDENT | (atlas & 0x3) << 29 | page_table::time_bits(key.t) | (slot & 0xFFFF),
            range.0.to_bits(), range.1.to_bits(), x | y << 8 | z << 16,
        ])
    }

    /// Give a tile a slot if there's a free one, or it has one already.
    pub fn reserve(&mut self, key: TileKey) -> bool {
        if self.tiles.contains_key(&key) { return true; }
        for (atlas, slots) in (0..).zip(&mut self.free_slots) {
            if let Some(slot) = slots.pop() {
                self.tiles.insert(key, AtlasTile { atlas, slot, range: ANY_VALUE, low_faces: None });
                return true;
            }
        }
        false
    }

    pub fn remove(&mut self, key: &TileKey) {
        if let Some(tile) = self.tiles.remove(key) { self.free_slots[tile.atlas as usize].push(tile.slot); }
    }

    /// Upload tiles, which have to be accepted, to the slots they were given. It takes them
    /// together so that new neighbors are in each other's aprons from the start. Returns the
    /// tiles whose entry changed, and the number of writes.
    pub fn write(&mut self, queue: &wgpu::Queue, new: &[(TileKey, TileData)]) -> (Vec<TileKey>, usize) {
        // Those that lost their slot to another since don't count.
        let new: Vec<&(TileKey, TileData)> = new.iter().filter(|(key, _)| self.contains(key)).collect();
        let keys: HashSet<TileKey> = new.iter().map(|(key, _)| *key).collect();
        let mut changed: Vec<TileKey> = keys.iter().copied().collect();
        if self.apron > 0 {
            for (key, data) in &new { self.tiles.get_mut(key).unwrap().low_faces = Some(LowFaces::new(data)); }
        }
        let mut writes = new.len();
        for (key, data) in &new { self.write_tile(queue, *key, data); }
        if self.apron > 0 {
            for (key, data) in &new { writes += self.update_aprons_before(queue, *key, data, &keys, &mut changed); }
        }
        (changed, writes)
    }

    /// Put the start of a new tile in the aprons of the tiles before it, except
    /// for `new` ones, which have it already. Returns the number of writes.
    fn update_aprons_before(
        &mut self, queue: &wgpu::Queue, key: TileKey, data: &TileData, new: &HashSet<TileKey>, changed: &mut Vec<TileKey>,
    ) -> usize {
        let mut writes = 0;
        for (dz, dy, dx) in NEIGHBORS {
            let (Some(z), Some(y), Some(x)) =
                (key.z.checked_sub(dz), key.y.checked_sub(dy), key.x.checked_sub(dx)) else { continue };
            let before = TileKey { z, y, x, ..key };
            if new.contains(&before) { continue; }
            let Some(tile) = self.tiles.get_mut(&before) else { continue };
            // One voxel thick towards that tile, and all of it in other directions.
            let shape = (
                if dz > 0 { 1 } else { data.z_shape },
                if dy > 0 { 1 } else { data.y_shape },
                if dx > 0 { 1 } else { data.x_shape },
            );
            let bytes = LowFaces::block(data, shape);
            let range = value_range(&bytes, data.format);
            tile.range = (tile.range.0.min(range.0), tile.range.1.max(range.1));
            let (atlas, slot) = (tile.atlas, tile.slot);
            let mut origin = self.slot_origin(slot);
            origin.z += dz * self.tile_size.0;
            origin.y += dy * self.tile_size.1;
            origin.x += dx * self.tile_size.2;
            self.write_block(queue, atlas, origin, &bytes, shape);
            writes += 1;
            changed.push(before);
        }
        writes
    }

    /// Where a slot is in its atlas (x, y, z), in slots.
    fn slot_position(&self, slot: u32) -> [u32; 3] {
        [slot % self.cols, slot / self.cols % self.rows, slot / (self.cols * self.rows)]
    }

    /// First texel of a slot in its atlas.
    fn slot_origin(&self, slot: u32) -> wgpu::Origin3d {
        let (tile_d, tile_h, tile_w) = self.tile_size;
        let [x, y, z] = self.slot_position(slot);
        wgpu::Origin3d {
            x: x * (tile_w + self.apron),
            y: y * (tile_h + self.apron),
            z: z * (tile_d + self.apron),
        }
    }

    /// Copy voxels in the atlas's format, shaped (z, y, x), to an atlas.
    fn write_block(
        &self, queue: &wgpu::Queue, atlas: u32, origin: wgpu::Origin3d, bytes: &[u8], shape: (u32, u32, u32),
    ) {
        let (depth, height, width) = shape;
        queue.write_texture(
            wgpu::TexelCopyTextureInfo { origin, ..self.textures[atlas as usize].as_image_copy() },
            bytes,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: self.format.block_copy_size(None).map(|voxel| width * voxel),
                rows_per_image: Some(height),
            },
            wgpu::Extent3d { width, height, depth_or_array_layers: depth },
        );
    }

    fn write_tile(&mut self, queue: &wgpu::Queue, key: TileKey, data: &TileData) {
        let AtlasTile { atlas, slot, .. } = self.tiles[&key];
        let (tile_d, tile_h, tile_w) = self.tile_size;
        let origin = self.slot_origin(slot);
        let bpv = data.bytes_per_voxel() as usize;

        if self.apron > 0 {
            let next = |(dz, dy, dx): (u32, u32, u32)| {
                let key = TileKey { z: key.z + dz, y: key.y + dy, x: key.x + dx, ..key };
                self.tiles.get(&key).and_then(|tile| tile.low_faces.as_ref())
            };
            let bytes = padded_tile(data, self.tile_size, next);
            self.tiles.get_mut(&key).unwrap().range = value_range(&bytes, data.format);
            self.write_block(queue, atlas, origin, &bytes, (tile_d + 1, tile_h + 1, tile_w + 1));
            return;
        }

        // Boundary tiles (z/y/x edge of the volume at this LOD) have
        // smaller extent than the slot. Without zero-padding, the
        // remainder of the slot would still hold whatever a previous
        // tile left there, and the shader's per-LOD data_scale would
        // sample into that stale data.
        let is_full = data.x_shape == tile_w && data.y_shape == tile_h && data.z_shape == tile_d;
        if is_full {
            self.write_block(queue, atlas, origin, &data.data, (data.z_shape, data.y_shape, data.x_shape));
        } else {
            let stride_row_dst = tile_w as usize * bpv;
            let stride_slice_dst = stride_row_dst * tile_h as usize;
            let stride_row_src = data.x_shape as usize * bpv;
            let mut padded = vec![0u8; stride_slice_dst * tile_d as usize];
            for z in 0..data.z_shape as usize {
                for y in 0..data.y_shape as usize {
                    let dst = z * stride_slice_dst + y * stride_row_dst;
                    let src = z * (data.y_shape as usize) * stride_row_src + y * stride_row_src;
                    padded[dst..dst + stride_row_src].copy_from_slice(&data.data[src..src + stride_row_src]);
                }
            }
            self.write_block(queue, atlas, origin, &padded, self.tile_size);
        }
    }
}
