//! Turns arrays into tiles for the virtual-texture visuals.
//!
//! A tile has to be in its atlas's format, and labels need their exact integers back from
//! it, so this is here once rather than in each language's bindings.

use crate::visuals::gpu_structs::{TileData, TileKey};
use crate::visuals::tile_border::{PreparedTile, TileLayout};
use std::borrow::Cow;
use std::cmp::Reverse;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use wgpu::TextureFormat;

/// Knows which tiles a [`Tiled`](crate::Tiled) visual wants, and takes them. Those that are
/// given as arrays are `shape` voxels along z, y and x, with x varying the fastest.
///
/// Pushing a tile also gets it ready for the atlas, which can take longer than the upload.
/// So do that in the threads that load tiles, not in the one that draws. Clones are for the
/// same visual.
#[derive(Clone)]
pub struct TileLoader(Arc<Queue>);

struct Queue {
    layout: TileLayout,
    /// Tiles to upload. None are those that can't be.
    pending: Mutex<HashMap<TileKey, Option<PreparedTile>>>,
    /// Tiles to load, with the priority. The next prepare makes this again from scratch.
    wanted: Mutex<HashMap<TileKey, i32>>,
}

impl TileLoader {
    pub(crate) fn new(layout: TileLayout) -> Self {
        Self(Arc::new(Queue { layout, pending: Mutex::default(), wanted: Mutex::default() }))
    }

    pub(crate) fn layout(&self) -> &TileLayout {
        &self.0.layout
    }

    /// The tiles to load, most urgent first, with their priority: 0 if they're for what's shown
    /// now, or else how many timepoints ahead they are. Coarse ones come before fine ones.
    pub fn wanted(&self) -> Vec<(TileKey, i32)> {
        let wanted = self.0.wanted.lock().unwrap();
        let mut wanted: Vec<_> = wanted.iter().map(|(&key, &priority)| (key, priority)).collect();
        wanted.sort_by_key(|(key, priority)| (*priority, Reverse(key.lod_level)));
        wanted
    }

    /// Whether a tile is still to be loaded. The view can move on in the meantime.
    pub fn is_wanted(&self, key: &TileKey) -> bool {
        self.0.wanted.lock().unwrap().contains_key(key)
    }

    /// Replace what's wanted, except for what was pushed in the meantime.
    pub(crate) fn set_wanted(&self, mut wanted: HashMap<TileKey, i32>) {
        // Locked in the same order as in `push_tile`, which could otherwise come in between.
        let pending = self.0.pending.lock().unwrap();
        wanted.retain(|key, _| !pending.contains_key(key));
        *self.0.wanted.lock().unwrap() = wanted;
    }

    /// Tiles that were pushed but not uploaded yet.
    pub fn pending_keys(&self) -> Vec<TileKey> {
        self.0.pending.lock().unwrap().keys().copied().collect()
    }

    pub(crate) fn take_pending(&self) -> Vec<(TileKey, Option<PreparedTile>)> {
        self.0.pending.lock().unwrap().drain().collect()
    }

    /// Keep tiles for the next frame, unless newer ones came for the same keys.
    pub(crate) fn put_back(&self, tiles: Vec<(TileKey, PreparedTile)>) {
        let mut pending = self.0.pending.lock().unwrap();
        for (key, tile) in tiles {
            pending.entry(key).or_insert(Some(tile));
        }
    }

    /// Number of tiles that were pushed but not uploaded yet. If this is nonzero after a
    /// frame, draw another one to show more of them.
    pub fn pending_count(&self) -> usize {
        self.0.pending.lock().unwrap().len()
    }

    /// Hand over a tile that's in the atlas's format already. Other ones, and those that are too
    /// large, are left out with a warning in the log, and not wanted again.
    pub fn push_tile(&self, key: TileKey, tile: TileData) {
        // A bad shape can come from a caller that supplies it separately from the
        // data (the WASM binding), e.g. with transposed axes. Writing that would
        // panic, which in WASM breaks the viewer for good.
        let layout = self.layout();
        let prepared = if layout.fits(key.lod_level, &tile) {
            Some(PreparedTile::new(tile, layout))
        } else {
            log::warn!(
                "skipping malformed tile {key:?}: {} bytes, shape {}x{}x{}, {:?}, for slots of {:?}, {:?}",
                tile.data.len(), tile.z_shape, tile.y_shape, tile.x_shape, tile.format, layout.slot_size, layout.format,
            );
            None
        };
        let mut pending = self.0.pending.lock().unwrap();
        pending.insert(key, prepared);
        // That's only made again by the next prepare, and nobody should load it until then.
        self.0.wanted.lock().unwrap().remove(&key);
    }

    /// In an `R16Float` atlas, the full u8 range maps to 0 to 1. An `R8Unorm` one and those
    /// of labels store it as is. Others don't take it.
    pub fn push_u8(&self, key: TileKey, shape: [u32; 3], data: Cow<[u8]>) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        let bytes = match self.layout().format {
            TextureFormat::R16Float => half_floats(data.iter().map(|&v| v as f32 / u8::MAX as f32)),
            TextureFormat::R8Unorm | TextureFormat::R8Uint => data.into_owned(),
            format if self.kind() == VoxelKind::Ids => ids(&data, format)?,
            _ => return Err("only r16float and r8unorm atlases take uint8 tiles; convert them to float32".into()),
        };
        self.push(key, shape, bytes);
        Ok(())
    }

    /// In an `R16Float` atlas, the full u16 range maps to 0 to 1. Others store it as is, so
    /// that contrast limits are in the data's units. It's an error if a label doesn't fit.
    pub fn push_u16(&self, key: TileKey, shape: [u32; 3], data: &[u16]) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        let bytes = match self.layout().format {
            TextureFormat::R16Float => half_floats(data.iter().map(|&v| v as f32 / u16::MAX as f32)),
            TextureFormat::R16Unorm | TextureFormat::R16Uint => bytemuck::cast_slice(data).to_vec(),
            format if self.kind() == VoxelKind::Ids => ids(data, format)?,
            _ => self.exact(&data.iter().map(|&v| v as f32).collect::<Vec<_>>()),
        };
        self.push(key, shape, bytes);
        Ok(())
    }

    /// For labels only. It's an error if one doesn't fit.
    pub fn push_u32(&self, key: TileKey, shape: [u32; 3], data: &[u32]) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        let bytes = match self.layout().format {
            TextureFormat::R32Uint => bytemuck::cast_slice(data).to_vec(),
            format if self.kind() == VoxelKind::Ids => ids(data, format)?,
            _ => return Err("only labels take uint32 tiles; convert them to float32".into()),
        };
        self.push(key, shape, bytes);
        Ok(())
    }

    /// Stored as is, or rounded to what the atlas holds: contrast limits are in the data's
    /// units. Labels don't take it.
    pub fn push_f32(&self, key: TileKey, shape: [u32; 3], data: &[f32]) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        if self.kind() == VoxelKind::Ids {
            return Err("labels are integers; convert them to uint8, uint16 or uint32".into());
        }
        self.push(key, shape, self.exact(data));
        Ok(())
    }

    /// Colors for an `Rgba8Unorm` atlas: `channels` (3 or 4) bytes per voxel, with straight
    /// alpha. For the contrast limits, the full u8 range maps to 0 to 1.
    pub fn push_rgba8(&self, key: TileKey, shape: [u32; 3], channels: usize, data: Cow<[u8]>) -> Result<(), String> {
        if self.layout().format != TextureFormat::Rgba8Unorm {
            return Err("uint8 colors need an rgba8unorm atlas".into());
        }
        check_colors(shape, channels, data.len())?;
        self.push(key, shape, if channels == 4 { data.into_owned() } else { add_alpha(&data) });
        Ok(())
    }

    /// Colors for an `Rgba16Float` atlas: `channels` (3 or 4) values per voxel, with straight
    /// alpha in 0 to 1. The others may have any range.
    pub fn push_rgba_f32(&self, key: TileKey, shape: [u32; 3], channels: usize, data: &[f32]) -> Result<(), String> {
        if self.layout().format != TextureFormat::Rgba16Float {
            return Err("float32 colors need an rgba16float atlas".into());
        }
        check_colors(shape, channels, data.len())?;
        self.push(key, shape, half_float_colors(data, channels));
        Ok(())
    }

    fn kind(&self) -> VoxelKind {
        VoxelKind::of(self.layout().format)
    }

    fn push(&self, key: TileKey, [z_shape, y_shape, x_shape]: [u32; 3], data: Vec<u8>) {
        self.push_tile(key, TileData { data, z_shape, y_shape, x_shape, format: self.layout().format });
    }

    fn check_values(&self, shape: [u32; 3], length: usize) -> Result<(), String> {
        if self.kind() == VoxelKind::Colors {
            return Err("the atlas holds colors, so tiles need to as well".into());
        }
        check_length(shape, 1, length)
    }

    fn exact(&self, data: &[f32]) -> Vec<u8> {
        match self.layout().format {
            TextureFormat::R32Float => bytemuck::cast_slice(data).to_vec(),
            TextureFormat::R16Unorm => data.iter().flat_map(|&v| (v.round() as u16).to_le_bytes()).collect(),
            TextureFormat::R8Unorm => data.iter().map(|&v| v.round() as u8).collect(),
            _ => half_floats(data.iter().copied()),
        }
    }
}

/// What the voxels of an atlas are.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub(crate) enum VoxelKind {
    Values,
    Colors,
    /// Of labels.
    Ids,
}

impl VoxelKind {
    pub fn of(format: TextureFormat) -> Self {
        match format {
            TextureFormat::R8Uint | TextureFormat::R16Uint | TextureFormat::R32Uint => Self::Ids,
            TextureFormat::Rgba8Unorm | TextureFormat::Rgba16Float => Self::Colors,
            _ => Self::Values,
        }
    }
}

/// Labels in an atlas's format, if all of them fit.
fn ids<T: Copy + Ord + Into<u32>>(data: &[T], format: TextureFormat) -> Result<Vec<u8>, String> {
    let (limit, size) = match format {
        TextureFormat::R8Uint => (u8::MAX.into(), 1),
        TextureFormat::R16Uint => (u16::MAX.into(), 2),
        _ => (u32::MAX, 4),
    };
    let highest = data.iter().copied().max().map_or(0, T::into);
    if highest > limit {
        return Err(format!(
            "label {highest} doesn't fit in the atlas, which holds up to {limit}; r32uint holds all"
        ));
    }
    Ok(data.iter().flat_map(|&id| id.into().to_le_bytes().into_iter().take(size)).collect())
}

fn check_length(shape: [u32; 3], channels: usize, length: usize) -> Result<(), String> {
    let expected = shape.iter().try_fold(channels, |product, &n| product.checked_mul(n as usize));
    if expected != Some(length) {
        let of = if channels == 1 { String::new() } else { format!(" of {channels} channels") };
        return Err(format!("a tile of {shape:?} voxels{of} can't have {length} values"));
    }
    Ok(())
}

fn check_colors(shape: [u32; 3], channels: usize, length: usize) -> Result<(), String> {
    if !(3..=4).contains(&channels) {
        return Err("data must have 3 or 4 channels".into());
    }
    check_length(shape, channels, length)
}

fn half_floats(data: impl Iterator<Item = f32>) -> Vec<u8> {
    data.flat_map(|v| half::f16::from_f32(v).to_le_bytes()).collect()
}

fn add_alpha(rgb: &[u8]) -> Vec<u8> {
    rgb.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, u8::MAX]).collect()
}

pub(crate) fn half_float_colors(data: &[f32], channels: usize) -> Vec<u8> {
    // Shaders can't count on infinities and NaNs.
    let limit = half::f16::MAX.to_f32();
    let finite = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(-limit, limit) };
    half_floats(data.chunks_exact(channels).flat_map(|color| {
        let alpha = color.get(3).map_or(1.0, |&a| finite(a).clamp(0.0, 1.0));
        [finite(color[0]), finite(color[1]), finite(color[2]), alpha]
    }))
}

/// The atlas format with this name in the Python and JavaScript packages.
pub fn atlas_format(name: &str) -> Result<TextureFormat, String> {
    match name {
        "r16float" => Ok(TextureFormat::R16Float),
        "r32float" => Ok(TextureFormat::R32Float),
        "r8unorm" => Ok(TextureFormat::R8Unorm),
        "r16unorm" => Ok(TextureFormat::R16Unorm),
        "rgba8unorm" => Ok(TextureFormat::Rgba8Unorm),
        "rgba16float" => Ok(TextureFormat::Rgba16Float),
        "r8uint" => Ok(TextureFormat::R8Uint),
        "r16uint" => Ok(TextureFormat::R16Uint),
        "r32uint" => Ok(TextureFormat::R32Uint),
        other => Err(format!(
            "atlas_format must be 'r16float', 'r32float', 'r16unorm', 'r8unorm', 'rgba8unorm' or 'rgba16float', \
             or for labels, 'r8uint', 'r16uint' or 'r32uint', not '{other}'"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: TileKey = TileKey { lod_level: 0, t: 0, z: 0, y: 0, x: 0 };

    fn loader(format: TextureFormat) -> TileLoader {
        let slot_size = (1, 1, 4);
        let tile_sizes = vec![slot_size];
        TileLoader::new(TileLayout { format, tile_sizes, slot_size, apron: 0, track_ranges: false })
    }

    #[test]
    fn tiles_that_wait_do_not_replace_newer_ones() {
        let loader = loader(TextureFormat::R8Unorm);
        let (edited, other) = (KEY, TileKey { x: 1, ..KEY });
        let push = |key, value| loader.push_u8(key, [1; 3], vec![value].into()).unwrap();
        push(edited, 1);
        push(other, 1);
        let old = loader.take_pending().into_iter().map(|(key, tile)| (key, tile.unwrap())).collect();
        push(edited, 2); // comes from another thread
        loader.put_back(old);
        let pending = loader.0.pending.lock().unwrap();
        let first = |key| pending[&key].as_ref().unwrap().bytes[0];
        assert_eq!((first(edited), first(other)), (2, 1));
    }

    /// What's in the atlas after `push`.
    fn pushed(
        format: TextureFormat, push: impl FnOnce(&TileLoader) -> Result<(), String>,
    ) -> Result<Vec<u8>, String> {
        let loader = loader(format);
        push(&loader)?;
        let [(key, Some(tile))] = &mut loader.take_pending()[..] else { panic!("no tile") };
        assert_eq!(*key, KEY);
        let (z, y, x) = tile.shape;
        assert_eq!((z, y), (1, 1)); // so that all of it comes before what fills the slot
        tile.bytes.truncate(x as usize * loader.layout().bytes_per_voxel());
        Ok(std::mem::take(&mut tile.bytes))
    }

    fn decode_f16(data: Result<Vec<u8>, String>) -> Vec<f32> {
        data.unwrap().chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
    }

    #[test]
    fn labels_keep_their_ids() {
        use TextureFormat::{R16Uint, R32Uint, R8Uint};
        let small = [0u8, 1, 200, 255];
        let medium = [0u16, 2049, 40_000, u16::MAX];
        let large = [0u32, 70_000, 16_777_217, u32::MAX];
        let bytes = |ids: &[u32], size: usize| -> Vec<u8> {
            ids.iter().flat_map(|id| id.to_le_bytes()[..size].to_vec()).collect()
        };
        for (format, size) in [(R8Uint, 1), (R16Uint, 2), (R32Uint, 4)] {
            let data = pushed(format, |l| l.push_u8(KEY, [1, 1, 4], small[..].into())).unwrap();
            assert_eq!(data, bytes(&small.map(u32::from), size));
        }
        for (format, size) in [(R16Uint, 2), (R32Uint, 4)] {
            let data = pushed(format, |l| l.push_u16(KEY, [1, 1, 4], &medium)).unwrap();
            assert_eq!(data, bytes(&medium.map(u32::from), size));
        }
        assert_eq!(pushed(R32Uint, |l| l.push_u32(KEY, [1, 1, 4], &large)).unwrap(), bytes(&large, 4));
        assert_eq!(pushed(R8Uint, |l| l.push_u32(KEY, [1, 1, 2], &[0, 255])).unwrap(), [0, 255]);
    }

    #[test]
    fn labels_that_do_not_fit_are_refused() {
        use TextureFormat::{R16Float, R16Uint, R8Uint};
        let error = pushed(R16Uint, |l| l.push_u32(KEY, [1, 1, 2], &[1, 65_536])).unwrap_err();
        assert!(error.contains("65536") && error.contains("r32uint"), "{error}");
        assert!(pushed(R8Uint, |l| l.push_u16(KEY, [1; 3], &[256])).is_err());
        assert!(pushed(R16Uint, |l| l.push_f32(KEY, [1; 3], &[1.0])).is_err());
        assert!(pushed(R16Float, |l| l.push_u32(KEY, [1; 3], &[1])).is_err());
    }

    #[test]
    fn half_floats_hold_the_full_range_as_0_to_1() {
        let data = pushed(TextureFormat::R16Float, |loader| loader.push_u16(KEY, [1, 1, 2], &[0, u16::MAX]));
        assert_eq!(decode_f16(data), [0.0, 1.0]);
        let data = pushed(TextureFormat::R16Float, |loader| loader.push_u8(KEY, [1, 1, 2], vec![0, 255].into()));
        assert_eq!(decode_f16(data), [0.0, 1.0]);
    }

    #[test]
    fn other_formats_hold_values_as_they_are() {
        let u16_bytes = |values: [u16; 2]| Ok(bytemuck::cast_slice(&values).to_vec());
        let f32_bytes = |values: [f32; 2]| Ok(bytemuck::cast_slice(&values).to_vec());
        let shape = [1, 1, 2];
        assert_eq!(pushed(TextureFormat::R16Unorm, |l| l.push_u16(KEY, shape, &[7, 65535])), u16_bytes([7, 65535]));
        assert_eq!(pushed(TextureFormat::R16Unorm, |l| l.push_f32(KEY, shape, &[6.7, 1e9])), u16_bytes([7, 65535]));
        assert_eq!(pushed(TextureFormat::R32Float, |l| l.push_u16(KEY, shape, &[7, 65535])), f32_bytes([7.0, 65535.0]));
        assert_eq!(pushed(TextureFormat::R8Unorm, |l| l.push_u8(KEY, shape, vec![7, 255].into())), Ok(vec![7, 255]));
        assert_eq!(pushed(TextureFormat::R8Unorm, |l| l.push_f32(KEY, shape, &[6.7, -1.0])), Ok(vec![7, 0]));
    }

    #[test]
    fn colors_get_alpha_and_no_infinities() {
        let data = pushed(TextureFormat::Rgba8Unorm, |loader| {
            loader.push_rgba8(KEY, [1, 1, 2], 3, vec![1, 2, 3, 4, 5, 6].into())
        });
        assert_eq!(data.unwrap(), [1, 2, 3, 255, 4, 5, 6, 255]);
        let color = |channels, data: &[f32]| {
            decode_f16(pushed(TextureFormat::Rgba16Float, |l| l.push_rgba_f32(KEY, [1; 3], channels, data)))
        };
        assert_eq!(color(4, &[0.5, f32::NAN, 1e9, 2.0]), [0.5, 0.0, 65504.0, 1.0]);
        assert_eq!(color(3, &[0.5; 3]), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        use TextureFormat::{R16Float, R32Float, Rgba16Float, Rgba8Unorm};
        let refused = |format, push: fn(&TileLoader) -> Result<(), String>| {
            assert!(pushed(format, push).is_err());
        };
        refused(R16Float, |l| l.push_f32(KEY, [1, 1, 2], &[0.0; 3]));
        refused(R16Float, |l| l.push_f32(KEY, [u32::MAX; 3], &[0.0; 3]));
        refused(R32Float, |l| l.push_u8(KEY, [1; 3], vec![0].into()));
        refused(Rgba8Unorm, |l| l.push_u8(KEY, [1; 3], vec![0].into()));
        refused(R16Float, |l| l.push_rgba8(KEY, [1; 3], 4, vec![0; 4].into()));
        refused(Rgba16Float, |l| l.push_rgba_f32(KEY, [1; 3], 2, &[0.0; 2]));
        refused(Rgba16Float, |l| l.push_rgba_f32(KEY, [1; 3], 4, &[0.0; 3]));
    }
}
