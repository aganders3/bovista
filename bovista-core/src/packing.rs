//! Turns arrays into tiles for the virtual-texture visuals.
//!
//! A tile has to be in its atlas's format, and labels need their exact integers back from
//! it, so this is here once rather than in each language's bindings.

use crate::visuals::gpu_structs::{TileData, TileKey};
use crate::visuals::virtual_texture::{push_tile, wanted_sorted, PendingChunks, Wanted};
use std::borrow::Cow;
use wgpu::TextureFormat;

/// Takes the tiles that a [`Tiled`](crate::Tiled) visual wants as arrays. They're `shape`
/// voxels along z, y and x, with x varying the fastest.
#[derive(Clone)]
pub struct TileLoader {
    pending: PendingChunks,
    wanted: Wanted,
    atlas_format: TextureFormat,
    is_labels: bool,
}

impl TileLoader {
    pub(crate) fn new(pending: PendingChunks, wanted: Wanted, atlas_format: TextureFormat, is_labels: bool) -> Self {
        Self { pending, wanted, atlas_format, is_labels }
    }

    /// See [`wanted_sorted`].
    pub fn wanted(&self) -> Vec<(usize, u32, u32, u32, u32, i32)> {
        wanted_sorted(&self.wanted)
    }

    /// Number of tiles that were pushed but not uploaded yet. If this is nonzero after a
    /// frame, draw another one to show more of them.
    pub fn pending_count(&self) -> usize {
        self.pending.lock().unwrap().len()
    }

    /// In an `R16Float` atlas, the full u8 range maps to 0 to 1, except for labels. An
    /// `R8Unorm` one stores it as is. Others don't take it.
    pub fn push_u8(&self, key: TileKey, shape: [u32; 3], data: Cow<[u8]>) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        let bytes = match self.atlas_format {
            TextureFormat::R16Float => half_floats(data.iter().map(|&v| v as f32 / self.full_range(u8::MAX as f32))),
            TextureFormat::R8Unorm => data.into_owned(),
            _ => return Err("only r16float and r8unorm atlases take uint8 tiles; convert them to float32".into()),
        };
        self.push(key, shape, bytes);
        Ok(())
    }

    /// In an `R16Float` atlas, the full u16 range maps to 0 to 1, except for labels. Others
    /// store it as is, so that contrast limits are in the data's units.
    pub fn push_u16(&self, key: TileKey, shape: [u32; 3], data: &[u16]) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        let bytes = match self.atlas_format {
            TextureFormat::R16Float => half_floats(data.iter().map(|&v| v as f32 / self.full_range(u16::MAX as f32))),
            TextureFormat::R16Unorm => bytemuck::cast_slice(data).to_vec(),
            _ => self.exact(&data.iter().map(|&v| v as f32).collect::<Vec<_>>()),
        };
        self.push(key, shape, bytes);
        Ok(())
    }

    /// Stored as is, or rounded to what the atlas holds: contrast limits and label IDs are
    /// in the data's units.
    pub fn push_f32(&self, key: TileKey, shape: [u32; 3], data: &[f32]) -> Result<(), String> {
        self.check_values(shape, data.len())?;
        self.push(key, shape, self.exact(data));
        Ok(())
    }

    /// Colors for an `Rgba8Unorm` atlas: `channels` (3 or 4) bytes per voxel, with straight
    /// alpha. For the contrast limits, the full u8 range maps to 0 to 1.
    pub fn push_rgba8(&self, key: TileKey, shape: [u32; 3], channels: usize, data: Cow<[u8]>) -> Result<(), String> {
        if self.atlas_format != TextureFormat::Rgba8Unorm {
            return Err("uint8 colors need an rgba8unorm atlas".into());
        }
        check_colors(shape, channels, data.len())?;
        self.push(key, shape, if channels == 4 { data.into_owned() } else { add_alpha(&data) });
        Ok(())
    }

    /// Colors for an `Rgba16Float` atlas: `channels` (3 or 4) values per voxel, with straight
    /// alpha in 0 to 1. The others may have any range.
    pub fn push_rgba_f32(&self, key: TileKey, shape: [u32; 3], channels: usize, data: &[f32]) -> Result<(), String> {
        if self.atlas_format != TextureFormat::Rgba16Float {
            return Err("float32 colors need an rgba16float atlas".into());
        }
        check_colors(shape, channels, data.len())?;
        self.push(key, shape, half_float_colors(data, channels));
        Ok(())
    }

    fn push(&self, key: TileKey, [z_shape, y_shape, x_shape]: [u32; 3], data: Vec<u8>) {
        let tile = TileData { data, z_shape, y_shape, x_shape, format: self.atlas_format };
        push_tile(&self.pending, &self.wanted, key, tile);
    }

    fn check_values(&self, shape: [u32; 3], length: usize) -> Result<(), String> {
        if self.atlas_format.components() == 4 {
            return Err("the atlas holds colors, so tiles need to as well".into());
        }
        check_length(shape, 1, length)
    }

    /// What integers of a type that goes up to `max` are divided by. Labels need to stay
    /// what they are: half floats are exact up to 2048.
    fn full_range(&self, max: f32) -> f32 {
        if self.is_labels { 1.0 } else { max }
    }

    fn exact(&self, data: &[f32]) -> Vec<u8> {
        match self.atlas_format {
            TextureFormat::R32Float => bytemuck::cast_slice(data).to_vec(),
            TextureFormat::R16Unorm => data.iter().flat_map(|&v| (v.round() as u16).to_le_bytes()).collect(),
            TextureFormat::R8Unorm => data.iter().map(|&v| v.round() as u8).collect(),
            _ => half_floats(data.iter().copied()),
        }
    }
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
        other => Err(format!(
            "atlas_format must be 'r16float', 'r32float', 'r16unorm', 'r8unorm', 'rgba8unorm' or 'rgba16float', not '{other}'"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const KEY: TileKey = TileKey { lod_level: 0, t: 0, z: 0, y: 0, x: 0 };

    /// What's in the atlas after `push`.
    fn pushed(
        format: TextureFormat, is_labels: bool, push: impl FnOnce(&TileLoader) -> Result<(), String>,
    ) -> Result<Vec<u8>, String> {
        let loader = TileLoader::new(Default::default(), Default::default(), format, is_labels);
        push(&loader)?;
        let tile = loader.pending.lock().unwrap().remove(&KEY).unwrap();
        assert_eq!(tile.format, format);
        Ok(tile.data)
    }

    fn decode_f16(data: Result<Vec<u8>, String>) -> Vec<f32> {
        data.unwrap().chunks_exact(2).map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32()).collect()
    }

    #[test]
    fn labels_keep_their_ids() {
        // f16 is integer-exact up to 2048.
        let ids = [0, 1, 2, 5, 42, 255, 2048];
        let data = pushed(TextureFormat::R16Float, true, |loader| loader.push_u16(KEY, [1, 1, 7], &ids));
        assert_eq!(decode_f16(data), ids.map(f32::from));
        let ids = [0, 1, 7, 200, 255];
        let data = pushed(TextureFormat::R16Float, true, |loader| loader.push_u8(KEY, [1, 1, 5], ids[..].into()));
        assert_eq!(decode_f16(data), ids.map(f32::from));
    }

    #[test]
    fn half_floats_hold_the_full_range_as_0_to_1() {
        let data = pushed(TextureFormat::R16Float, false, |loader| loader.push_u16(KEY, [1, 1, 2], &[0, u16::MAX]));
        assert_eq!(decode_f16(data), [0.0, 1.0]);
        let data = pushed(TextureFormat::R16Float, false, |loader| loader.push_u8(KEY, [1, 1, 2], vec![0, 255].into()));
        assert_eq!(decode_f16(data), [0.0, 1.0]);
    }

    #[test]
    fn other_formats_hold_values_as_they_are() {
        let u16_bytes = |values: [u16; 2]| Ok(bytemuck::cast_slice(&values).to_vec());
        let f32_bytes = |values: [f32; 2]| Ok(bytemuck::cast_slice(&values).to_vec());
        let shape = [1, 2, 1];
        assert_eq!(pushed(TextureFormat::R16Unorm, false, |l| l.push_u16(KEY, shape, &[7, 65535])), u16_bytes([7, 65535]));
        assert_eq!(pushed(TextureFormat::R16Unorm, false, |l| l.push_f32(KEY, shape, &[6.7, 1e9])), u16_bytes([7, 65535]));
        assert_eq!(pushed(TextureFormat::R32Float, false, |l| l.push_u16(KEY, shape, &[7, 65535])), f32_bytes([7.0, 65535.0]));
        assert_eq!(pushed(TextureFormat::R8Unorm, false, |l| l.push_u8(KEY, shape, vec![7, 255].into())), Ok(vec![7, 255]));
        assert_eq!(pushed(TextureFormat::R8Unorm, false, |l| l.push_f32(KEY, shape, &[6.7, -1.0])), Ok(vec![7, 0]));
    }

    #[test]
    fn colors_get_alpha_and_no_infinities() {
        let data = pushed(TextureFormat::Rgba8Unorm, false, |loader| {
            loader.push_rgba8(KEY, [1, 1, 2], 3, vec![1, 2, 3, 4, 5, 6].into())
        });
        assert_eq!(data.unwrap(), [1, 2, 3, 255, 4, 5, 6, 255]);
        let color = |channels, data: &[f32]| {
            decode_f16(pushed(TextureFormat::Rgba16Float, false, |l| l.push_rgba_f32(KEY, [1; 3], channels, data)))
        };
        assert_eq!(color(4, &[0.5, f32::NAN, 1e9, 2.0]), [0.5, 0.0, 65504.0, 1.0]);
        assert_eq!(color(3, &[0.5; 3]), [0.5, 0.5, 0.5, 1.0]);
    }

    #[test]
    fn what_does_not_fit_is_refused() {
        use TextureFormat::{R16Float, R32Float, Rgba16Float, Rgba8Unorm};
        let refused = |format, push: fn(&TileLoader) -> Result<(), String>| {
            assert!(pushed(format, false, push).is_err());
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
