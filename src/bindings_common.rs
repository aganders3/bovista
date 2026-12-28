//! Shared utilities for Python and WASM bindings
//!
//! This module provides common functionality to reduce duplication between
//! the Python (PyO3) and WASM (wasm-bindgen) bindings.

use std::any::Any;

#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex};
#[cfg(target_arch = "wasm32")]
use std::rc::Rc;
#[cfg(target_arch = "wasm32")]
use std::cell::RefCell;

use crate::visual::Visual;
use crate::visuals::gpu_structs::{ClipPlanes, TileData, MAX_CLIP_PLANES};

/// Pack a uint16 tile into `TileData`, normalizing the full u16 range to
/// [0, 1] and storing as R16Float (the atlas format).
///
/// Shared by both bindings so the half-float packing — which is
/// correctness-sensitive — lives in exactly one place.
pub fn pack_u16_tile(
    data: impl IntoIterator<Item = u16>,
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
) -> TileData {
    let bytes = data
        .into_iter()
        .flat_map(|v| half::f16::from_f32(v as f32 / u16::MAX as f32).to_le_bytes())
        .collect();
    TileData { data: bytes, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::R16Float }
}

/// Pack a uint8 tile into `TileData`, normalizing the full u8 range to
/// [0, 1] and storing as R16Float. Lets callers push native 8-bit data
/// without pre-scaling it to u16 themselves.
pub fn pack_u8_tile(
    data: impl IntoIterator<Item = u8>,
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
) -> TileData {
    let bytes = data
        .into_iter()
        .flat_map(|v| half::f16::from_f32(v as f32 / u8::MAX as f32).to_le_bytes())
        .collect();
    TileData { data: bytes, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::R16Float }
}

/// Pack a label tile: store the raw integer ID *by magnitude* into R16Float
/// (no normalization), so the shader's LabelHash mode can recover the exact
/// ID. f16 is integer-exact up to 2048 — dense IDs beyond that must be
/// relabelled loader-side (see the labels roadmap). Shared by both bindings
/// and by `pack_u16_label_tile`.
pub fn pack_u16_label_tile(
    data: impl IntoIterator<Item = u16>,
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
) -> TileData {
    let bytes = data
        .into_iter()
        .flat_map(|v| half::f16::from_f32(v as f32).to_le_bytes())
        .collect();
    TileData { data: bytes, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::R16Float }
}

/// Pack a uint8 label tile by magnitude (see [`pack_u16_label_tile`]). u8 IDs
/// are always within the f16-exact range.
pub fn pack_u8_label_tile(
    data: impl IntoIterator<Item = u8>,
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
) -> TileData {
    let bytes = data
        .into_iter()
        .flat_map(|v| half::f16::from_f32(v as f32).to_le_bytes())
        .collect();
    TileData { data: bytes, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::R16Float }
}

/// Pack a float tile without any normalization, in the atlas's own format
/// (`R32Float`; `R16Float`, `R16Unorm` or `R8Unorm` with rounding). Contrast limits and label IDs are
/// then in the data's own units.
pub fn pack_f32_tile(
    data: &[f32],
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
    format: wgpu::TextureFormat,
) -> TileData {
    let bytes = match format {
        wgpu::TextureFormat::R32Float => bytemuck::cast_slice(data).to_vec(),
        wgpu::TextureFormat::R16Unorm => {
            data.iter().flat_map(|&v| (v.round() as u16).to_le_bytes()).collect()
        }
        wgpu::TextureFormat::R8Unorm => data.iter().map(|&v| v.round() as u8).collect(),
        _ => data.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect(),
    };
    TileData { data: bytes, z_shape, y_shape, x_shape, format }
}

/// Pack a uint16 tile without any normalization, for an `R16Unorm` or `R32Float`
/// atlas. See [`pack_f32_tile`].
pub fn pack_exact_u16_tile(
    data: &[u16],
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
    format: wgpu::TextureFormat,
) -> TileData {
    if format != wgpu::TextureFormat::R16Unorm {
        let floats: Vec<f32> = data.iter().map(|&v| v as f32).collect();
        return pack_f32_tile(&floats, z_shape, y_shape, x_shape, format);
    }
    TileData { data: bytemuck::cast_slice(data).to_vec(), z_shape, y_shape, x_shape, format }
}

/// A uint8 tile without any normalization, for an `R8Unorm` atlas. See [`pack_f32_tile`].
pub fn pack_exact_u8_tile(data: Vec<u8>, z_shape: u32, y_shape: u32, x_shape: u32) -> TileData {
    TileData { data, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::R8Unorm }
}

/// The atlas format with this name in the bindings.
pub fn atlas_format(name: &str) -> Result<wgpu::TextureFormat, String> {
    match name {
        "r16float" => Ok(wgpu::TextureFormat::R16Float),
        "r32float" => Ok(wgpu::TextureFormat::R32Float),
        "r8unorm" => Ok(wgpu::TextureFormat::R8Unorm),
        "r16unorm" => Ok(wgpu::TextureFormat::R16Unorm),
        "rgba8unorm" => Ok(wgpu::TextureFormat::Rgba8Unorm),
        "rgba16float" => Ok(wgpu::TextureFormat::Rgba16Float),
        other => Err(format!(
            "atlas_format must be 'r16float', 'r32float', 'r16unorm', 'r8unorm', 'rgba8unorm' or 'rgba16float', not '{other}'"
        )),
    }
}

/// Pack a color tile for an `Rgba8Unorm` atlas. `data` has `channels` (3 or 4) bytes
/// per voxel, with straight alpha. In the atlas, they're 0 to 1.
pub fn pack_rgba8_tile(
    data: &[u8],
    channels: usize,
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
) -> TileData {
    let bytes = if channels == 4 {
        data.to_vec()
    } else {
        data.as_chunks::<3>().0.iter().flat_map(|&[r, g, b]| [r, g, b, u8::MAX]).collect()
    };
    TileData { data: bytes, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::Rgba8Unorm }
}

/// Pack a color tile for an `Rgba16Float` atlas. `data` has `channels` (3 or 4) values
/// per voxel, with straight alpha in 0 to 1. The others may have any range.
pub fn pack_rgba_f32_tile(
    data: &[f32],
    channels: usize,
    z_shape: u32,
    y_shape: u32,
    x_shape: u32,
) -> TileData {
    // Shaders can't count on infinities and NaNs.
    let limit = half::f16::MAX.to_f32();
    let finite = |v: f32| if v.is_nan() { 0.0 } else { v.clamp(-limit, limit) };
    let mut bytes = Vec::with_capacity(data.len() / channels * 8);
    for color in data.chunks_exact(channels) {
        let alpha = color.get(3).map_or(1.0, |&a| finite(a).clamp(0.0, 1.0));
        for v in [finite(color[0]), finite(color[1]), finite(color[2]), alpha] {
            bytes.extend_from_slice(&half::f16::from_f32(v).to_le_bytes());
        }
    }
    TileData { data: bytes, z_shape, y_shape, x_shape, format: wgpu::TextureFormat::Rgba16Float }
}

/// Whether color tiles of one format can go in an atlas of another. If not, says why.
pub fn check_color_tile(
    atlas: wgpu::TextureFormat, tile: wgpu::TextureFormat, channels: usize,
) -> Result<(), &'static str> {
    if !(3..=4).contains(&channels) {
        return Err("data must have 3 or 4 channels");
    }
    match tile {
        _ if atlas == tile => Ok(()),
        wgpu::TextureFormat::Rgba8Unorm => Err("uint8 colors need an rgba8unorm atlas"),
        _ => Err("float32 colors need an rgba16float atlas"),
    }
}

/// Clip planes from positions and normals, or why there can't be that many.
pub fn clip_planes(planes: &[[[f32; 3]; 2]]) -> Result<ClipPlanes, String> {
    if planes.len() > MAX_CLIP_PLANES {
        return Err(format!("at most {MAX_CLIP_PLANES} clip planes are supported, got {}", planes.len()));
    }
    Ok(ClipPlanes::new(planes))
}

/// Whether an array has a row for each element. If not, says so.
pub fn check_length(name: &str, length: usize, expected: usize) -> Result<(), String> {
    if length == expected {
        Ok(())
    } else {
        Err(format!("{name} has {length} rows, expected {expected}"))
    }
}

// Type alias that works for both platforms
#[cfg(not(target_arch = "wasm32"))]
pub type VisualRef = Arc<Mutex<dyn Visual>>;
#[cfg(target_arch = "wasm32")]
pub type VisualRef = Rc<RefCell<dyn Visual>>;

/// Generic downcast helper for mutable access - Native version
///
/// Safely downcasts a VisualRef to a specific Visual type and applies a closure.
/// This handles the platform-specific synchronization primitives (Arc<Mutex<>> on native).
#[cfg(not(target_arch = "wasm32"))]
pub fn with_visual_mut<T, F, R>(visual_ref: &VisualRef, f: F) -> Result<R, String>
where
    T: Visual + 'static,
    F: FnOnce(&mut T) -> R,
{
    let mut visual = visual_ref.lock()
        .map_err(|e| format!("Lock error: {}", e))?;
    let visual_any: &mut dyn Any = &mut *visual;
    visual_any.downcast_mut::<T>()
        .map(f)
        .ok_or_else(|| format!("Failed to downcast to {}", std::any::type_name::<T>()))
}

/// Generic downcast helper for mutable access - WASM version
///
/// Safely downcasts a VisualRef to a specific Visual type and applies a closure.
/// This handles the platform-specific synchronization primitives (Rc<RefCell<>> on WASM).
#[cfg(target_arch = "wasm32")]
pub fn with_visual_mut<T, F, R>(visual_ref: &VisualRef, f: F) -> Result<R, String>
where
    T: Visual + 'static,
    F: FnOnce(&mut T) -> R,
{
    let mut visual = visual_ref.try_borrow_mut()
        .map_err(|e| format!("Borrow error: {}", e))?;
    let visual_any: &mut dyn Any = &mut *visual;
    visual_any.downcast_mut::<T>()
        .map(f)
        .ok_or_else(|| format!("Failed to downcast to {}", std::any::type_name::<T>()))
}

/// Generic downcast helper for immutable access - Native version
///
/// Safely downcasts a VisualRef to a specific Visual type and applies a closure.
/// Use this for read-only access to the visual.
#[cfg(not(target_arch = "wasm32"))]
pub fn with_visual_ref<T, F, R>(visual_ref: &VisualRef, f: F) -> Result<R, String>
where
    T: Visual + 'static,
    F: FnOnce(&T) -> R,
{
    let visual = visual_ref.lock()
        .map_err(|e| format!("Lock error: {}", e))?;
    let visual_any: &dyn Any = &*visual;
    visual_any.downcast_ref::<T>()
        .map(f)
        .ok_or_else(|| format!("Failed to downcast to {}", std::any::type_name::<T>()))
}

/// Generic downcast helper for immutable access - WASM version
///
/// Safely downcasts a VisualRef to a specific Visual type and applies a closure.
/// Use this for read-only access to the visual.
#[cfg(target_arch = "wasm32")]
pub fn with_visual_ref<T, F, R>(visual_ref: &VisualRef, f: F) -> Result<R, String>
where
    T: Visual + 'static,
    F: FnOnce(&T) -> R,
{
    let visual = visual_ref.try_borrow()
        .map_err(|e| format!("Borrow error: {}", e))?;
    let visual_any: &dyn Any = &*visual;
    visual_any.downcast_ref::<T>()
        .map(f)
        .ok_or_else(|| format!("Failed to downcast to {}", std::any::type_name::<T>()))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn decode_f16(tile: &TileData) -> Vec<f32> {
        tile.data
            .chunks_exact(2)
            .map(|b| half::f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect()
    }

    #[test]
    fn label_packer_preserves_integer_ids() {
        // The whole Labels feature rests on integer identity surviving the
        // R16Float atlas. f16 is integer-exact up to 2048.
        let ids: Vec<u16> = vec![0, 1, 2, 5, 42, 255, 2048];
        let tile = pack_u16_label_tile(ids.iter().copied(), 1, 1, ids.len() as u32);
        let got = decode_f16(&tile);
        for (id, v) in ids.iter().zip(got) {
            assert_eq!(v, *id as f32, "label id {id} must round-trip exactly");
        }
    }

    #[test]
    fn normalized_packer_would_destroy_ids() {
        // Contrast for *why* labels need their own packer: the normalized path
        // maps id 5 to 5/65535, nothing like an integer id — so it must NOT be
        // used for labels.
        let tile = pack_u16_tile([5u16].into_iter(), 1, 1, 1);
        let v = decode_f16(&tile)[0];
        assert!(v < 1e-3, "normalized value {v} is nothing like the id 5");
        assert_ne!(v, 5.0);
    }

    #[test]
    fn u8_label_packer_preserves_ids() {
        let ids: Vec<u8> = vec![0, 1, 7, 200, 255];
        let tile = pack_u8_label_tile(ids.iter().copied(), 1, 1, ids.len() as u32);
        for (id, v) in ids.iter().zip(decode_f16(&tile)) {
            assert_eq!(v, *id as f32);
        }
    }

    #[test]
    fn color_packers_add_alpha_and_avoid_infinities() {
        assert_eq!(pack_rgba8_tile(&[1, 2, 3, 4, 5, 6], 3, 1, 1, 2).data, [1, 2, 3, 255, 4, 5, 6, 255]);
        let tile = pack_rgba_f32_tile(&[0.5, f32::NAN, 1e9, 2.0], 4, 1, 1, 1);
        assert_eq!(decode_f16(&tile), [0.5, 0.0, 65504.0, 1.0]);
        assert_eq!(decode_f16(&pack_rgba_f32_tile(&[0.5; 3], 3, 1, 1, 1)), [0.5, 0.5, 0.5, 1.0]);
    }
}
