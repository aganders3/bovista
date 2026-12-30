//! What tests that need a GPU have in common.

use std::sync::LazyLock;

use bovista::visuals::gpu_structs::{TileData, TileKey};
use bovista::visuals::virtual_texture::{push_tile, wanted_sorted, PendingChunks, Wanted};
use bovista::{LodLevelConfig, Renderer};

pub const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

pub fn renderer() -> Option<Renderer> {
    // One for all tests, which run in parallel: with one each, the Vulkan loader crashes
    // now and then.
    static INSTANCE: LazyLock<wgpu::Instance> = LazyLock::new(Default::default);
    let adapter = match pollster::block_on(INSTANCE.request_adapter(&Default::default())) {
        Ok(adapter) => adapter,
        Err(error) if std::env::var_os("CI").is_some() => panic!("nothing was tested: {error}"),
        Err(_) => return None,
    };
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: adapter.features() & bovista::visuals::OPTIONAL_FEATURES,
        ..Default::default()
    }))
    .unwrap();
    Some(pollster::block_on(Renderer::new(device, queue, FORMAT)))
}

/// A cube of `size` voxels in LOD 0, and half of that in each level after it.
pub fn pyramid(size: u32, levels: u32, tile: u32) -> Vec<LodLevelConfig> {
    (0..levels)
        .map(|level| {
            let scale = 1u32 << level;
            LodLevelConfig {
                volume_size: (size / scale, size / scale, size / scale),
                tile_size: (tile, tile, tile),
                voxel_size: (scale as f32, scale as f32, scale as f32),
                scale_factor: scale as f32,
                translation: (0.0, 0.0, 0.0),
            }
        })
        .collect()
}

/// A square canvas, and its depth.
pub fn canvas(r: &Renderer, pixels: u32) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
    let texture = r.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: pixels, height: pixels, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let color = texture.create_view(&Default::default());
    (texture, color, r.create_depth_texture(pixels, pixels))
}

/// All pixels of such a canvas, row by row. Its size must be a multiple of 64.
pub fn pixels(r: &Renderer, texture: &wgpu::Texture) -> Vec<[u8; 4]> {
    let bytes_per_row = 4 * texture.width();
    let buffer = r.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (bytes_per_row * texture.height()) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(bytes_per_row), rows_per_image: None },
        },
        texture.size(),
    );
    r.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
    r.device().poll(wgpu::PollType::Wait).unwrap();
    let bytes = buffer.slice(..).get_mapped_range();
    bytes.as_chunks::<4>().0.to_vec()
}

pub fn tile(size: u32) -> TileData {
    TileData {
        data: vec![0; (size * size * size * 2) as usize],
        z_shape: size,
        y_shape: size,
        x_shape: size,
        format: wgpu::TextureFormat::R16Float,
    }
}

pub fn keys(wanted: &Wanted) -> Vec<TileKey> {
    wanted_sorted(wanted)
        .into_iter()
        .map(|(lod_level, t, z, y, x, _)| TileKey { lod_level, t, z, y, x })
        .collect()
}

/// Give a visual the tiles that it asks for now: `voxel(x, scale)` is what's at `x` along that
/// axis, in voxels of `scale`.
pub fn push_wanted(
    pending: &PendingChunks, wanted: &Wanted, levels: &[LodLevelConfig], voxel: impl Fn(u32, f32) -> f32,
) {
    for key in keys(wanted) {
        let level = &levels[key.lod_level];
        let size = level.tile_size.2;
        let row = (key.x * size..(key.x + 1) * size)
            .flat_map(|x| half::f16::from_f32(voxel(x, level.voxel_size.2)).to_le_bytes());
        let data = row.collect::<Vec<u8>>().repeat((size * size) as usize);
        push_tile(pending, wanted, key, TileData { data, ..tile(size) });
    }
}
