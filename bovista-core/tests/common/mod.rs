//! What the tests that draw have in common.

use std::sync::LazyLock;

use bovista::{LodLevelConfig, Renderer};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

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
#[allow(dead_code)] // not all of them use it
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

pub fn canvas(r: &Renderer, width: u32, height: u32) -> wgpu::Texture {
    r.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    })
}

/// Of a canvas whose width is a multiple of 64, row by row.
pub fn pixels(r: &Renderer, canvas: &wgpu::Texture) -> Vec<[u8; 4]> {
    let row = canvas.width() * 4;
    let buffer = r.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (row * canvas.height()) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        canvas.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
        },
        canvas.size(),
    );
    r.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
    r.device().poll(wgpu::PollType::Wait).unwrap();
    let pixels = buffer.slice(..).get_mapped_range().as_chunks::<4>().0.to_vec();
    pixels
}
