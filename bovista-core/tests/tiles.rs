//! Which tiles visuals ask for, and what becomes of those they get.
//!
//! These need a GPU, though no window. They pass without testing anything if there's none,
//! except in CI, which has a software one.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock, Mutex};

use bovista::visual::CameraInfo;
use bovista::visuals::gpu_structs::{TileData, TileKey};
use bovista::visuals::virtual_texture::{push_tile, wanted_sorted, PendingChunks, Wanted};
use bovista::prelude::*;
use bovista::{AtlasOptions, Camera, Image, LabelVolume, LodLevelConfig, ProjectionMode, Renderer, Scene, SurfaceColor, Volume, VolumeDebug, VolumeRendering};
use glam::Vec3;

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;

fn renderer() -> Option<Renderer> {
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
fn pyramid(size: u32, levels: u32, tile: u32) -> Vec<LodLevelConfig> {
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

/// All of the cube, on a canvas of `pixels` by `pixels`.
fn view_of(size: u32, pixels: u32) -> CameraInfo {
    let size = size as f32;
    let mut camera = Camera::new(1.0);
    camera.target = Vec3::splat(size / 2.0);
    camera.position = camera.target + Vec3::Z * size * 2.0;
    (camera.near, camera.far) = (1.0, size * 5.0);
    camera.projection_mode = ProjectionMode::Orthographic;
    camera.ortho_height = size;
    CameraInfo::new(&camera, pixels, pixels)
}

fn image(r: &Renderer, levels: Vec<LodLevelConfig>, tiles: usize, z: f32) -> Image {
    let mut image = Image::new(r, levels, AtlasOptions::new(tiles));
    image.set_slice_z(z);
    image
}

fn tile(size: u32) -> TileData {
    TileData {
        data: vec![0; (size * size * size * 2) as usize],
        z_shape: size,
        y_shape: size,
        x_shape: size,
        format: wgpu::TextureFormat::R16Float,
    }
}

fn keys(wanted: &Wanted) -> Vec<TileKey> {
    wanted_sorted(wanted)
        .into_iter()
        .map(|(lod_level, t, z, y, x, _)| TileKey { lod_level, t, z, y, x })
        .collect()
}

fn handles(image: &Image) -> (PendingChunks, Wanted) {
    (image.pending_chunks(), image.wanted_handle())
}

#[test]
fn volumes_are_as_fine_as_the_screen() {
    let Some(r) = renderer() else { return };
    for lod in 0..5 {
        // that many voxels of LOD 0 per pixel is one of this level
        let camera = view_of(512, 512 >> lod);
        let mut volume = Volume::new(&r, pyramid(512, 5, 16), AtlasOptions::new(40_000));
        volume.prepare(r.device(), r.queue(), &camera);
        let mut levels: BTreeMap<usize, usize> = BTreeMap::new();
        for key in volume.visible_spatial_keys() {
            *levels.entry(key.lod_level).or_default() += 1;
        }
        let tiles_across = 32usize >> lod;
        assert_eq!(levels.first_key_value(), Some((&lod, &tiles_across.pow(3))), "{levels:?}");
        assert!(levels.keys().all(|&level| level == lod || level == 4), "{levels:?}");

        // as slices are
        let mut image = image(&r, pyramid(512, 5, 16), 2000, 100.0);
        image.prepare(r.device(), r.queue(), &camera);
        assert_eq!(keys(&image.wanted_handle()).iter().map(|key| key.lod_level).min(), Some(lod));
    }
}

#[test]
fn prefetching_stops_when_the_atlas_is_full() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    // 16 tiles are in view, so two timepoints fit, and not the four after them
    let mut image = image(&r, pyramid(64, 1, 16), 32, 8.0);
    image.set_prefetch(4, 100);
    let (pending, wanted) = handles(&image);
    let mut fetch = |t: u32, frames: usize| {
        image.set_desired_timepoint(t);
        let mut fetched: HashMap<TileKey, usize> = HashMap::new();
        for _ in 0..frames {
            image.prepare(r.device(), r.queue(), &camera);
            assert_eq!(image.stats().tiles_dropped, 0);
            for key in keys(&wanted) {
                *fetched.entry(key).or_default() += 1;
                push_tile(&pending, &wanted, key, tile(16));
            }
        }
        assert!(fetched.values().all(|&count| count == 1));
        let mut by_time: BTreeMap<u32, usize> = BTreeMap::new();
        for key in fetched.keys() {
            *by_time.entry(key.t).or_default() += 1;
        }
        by_time.into_iter().collect::<Vec<_>>()
    };
    assert_eq!(fetch(0, 20), [(0, 16), (1, 16)]);
    assert_eq!(fetch(1, 20), []); // the one before is as close as the one after
    assert_eq!(fetch(2, 20), [(2, 16)]);
    assert_eq!(fetch(50, 20), [(50, 16), (51, 16)]);
}

#[test]
fn more_in_view_than_fits_is_not_fetched_over_and_over() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    let mut image = image(&r, pyramid(64, 1, 16), 8, 8.0);
    let (pending, wanted) = handles(&image);
    let mut fetched = 0;
    for _ in 0..20 {
        image.prepare(r.device(), r.queue(), &camera);
        for key in keys(&wanted) {
            fetched += 1;
            push_tile(&pending, &wanted, key, tile(16));
        }
    }
    assert_eq!(fetched, 8);
}

#[test]
fn hidden_and_removed_visuals_ask_for_nothing() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    let visual = Arc::new(Mutex::new(image(&r, pyramid(64, 1, 16), 32, 8.0)));
    let wanted = visual.lock().unwrap().wanted_handle();
    let count = || wanted.lock().unwrap().len();
    let mut scene = Scene::new();
    let index = scene.add(visual.clone());
    let frame = |scene: &mut Scene| scene.prepare(r.device(), r.queue(), &camera);

    frame(&mut scene);
    assert_eq!(count(), 16);
    visual.lock().unwrap().set_visible(false);
    frame(&mut scene);
    assert_eq!(count(), 0);
    visual.lock().unwrap().set_visible(true);
    frame(&mut scene);
    assert_eq!(count(), 16);

    // as is done for every frame by some
    scene.clear();
    assert_eq!(count(), 16);
    scene.add(visual.clone());
    frame(&mut scene);
    assert_eq!(count(), 16);

    scene.remove(index);
    frame(&mut scene);
    assert_eq!(count(), 0);
}

#[test]
fn coarse_tiles_come_first() {
    let Some(r) = renderer() else { return };
    let camera = view_of(1024, 1024);
    let mut image = image(&r, pyramid(1024, 4, 64), 2000, 500.0);
    let (pending, wanted) = handles(&image);
    image.prepare(r.device(), r.queue(), &camera);
    let fetched = keys(&wanted);
    let coarse = fetched.iter().filter(|key| key.lod_level == 3).count();
    assert!(coarse > 0 && coarse <= 16 && fetched.len() > 100);
    assert!(fetched.is_sorted_by_key(|key| std::cmp::Reverse(key.lod_level)));

    for key in fetched {
        push_tile(&pending, &wanted, key, tile(64));
    }
    image.prepare(r.device(), r.queue(), &camera); // uploads 16
    assert!(pending.lock().unwrap().keys().all(|key| key.lod_level != 3));
}

#[test]
fn malformed_tiles_are_left_out() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    let mut image = image(&r, pyramid(64, 1, 16), 32, 8.0);
    let (pending, wanted) = handles(&image);
    let mut frame = || {
        image.prepare(r.device(), r.queue(), &camera);
        (image.stats().tiles_installed, image.stats().page_table_writes, image.get_stats().0)
    };
    frame();
    let key = TileKey::new(0, 0, 0, 0, 0);
    let is_wanted = || wanted.lock().unwrap().contains_key(&key);
    assert!(is_wanted());
    for bad in [
        TileData { data: vec![1, 2, 3], ..tile(16) },
        TileData { x_shape: 32, y_shape: 8, ..tile(16) }, // as many bytes, but too wide
        TileData { format: wgpu::TextureFormat::R32Float, ..tile(16) },
    ] {
        push_tile(&pending, &wanted, key, bad);
        assert_eq!(frame(), (0, 0, 0));
        assert!(!is_wanted()); // it would only be the same again
    }
    push_tile(&pending, &wanted, key, tile(16));
    assert_eq!(frame(), (1, 1, 1));
    // doesn't replace what's there
    push_tile(&pending, &wanted, key, TileData { data: vec![], ..tile(16) });
    assert_eq!(frame(), (0, 0, 1));
}

#[test]
fn pushed_tiles_are_not_wanted_any_more() {
    let Some(r) = renderer() else { return };
    let mut image = image(&r, pyramid(64, 1, 16), 32, 8.0);
    let (pending, wanted) = handles(&image);
    image.prepare(r.device(), r.queue(), &view_of(64, 64));
    let all = keys(&wanted);
    push_tile(&pending, &wanted, all[0], tile(16));
    assert_eq!(keys(&wanted).len(), all.len() - 1);
    assert!(!keys(&wanted).contains(&all[0]));
}

#[test]
fn a_volume_draws_in_every_rendering() {
    let Some(r) = renderer() else { return };
    let texture = r.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: 64, height: 64, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    });
    let (color, depth) = (texture.create_view(&Default::default()), r.create_depth_texture(64, 64));
    let volume = Arc::new(Mutex::new(Volume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(64))));
    let mut scene = Scene::new();
    scene.add(volume.clone());
    let camera = view_of(64, 64);
    let translucent = |debug| VolumeRendering::Translucent { density_scale: 0.1, early_exit_alpha: 0.9, debug };
    for rendering in [
        translucent(None),
        translucent(Some(VolumeDebug::LodTint)),
        translucent(Some(VolumeDebug::Atlas)),
        translucent(Some(VolumeDebug::Steps)),
        VolumeRendering::Mip { attenuation: 0.0, colormap_alpha: false },
        VolumeRendering::Mip { attenuation: 0.0, colormap_alpha: true },
        VolumeRendering::Mip { attenuation: 0.5, colormap_alpha: false },
        VolumeRendering::Mip { attenuation: 0.5, colormap_alpha: true },
        VolumeRendering::Minip { colormap_alpha: false },
        VolumeRendering::Minip { colormap_alpha: true },
        VolumeRendering::Average { colormap_alpha: false },
        VolumeRendering::Average { colormap_alpha: true },
        VolumeRendering::Iso { threshold: 0.5, color: SurfaceColor::Solid([1.0, 0.5, 0.0]) },
        VolumeRendering::Iso { threshold: 0.5, color: SurfaceColor::Colormap },
        VolumeRendering::Iso { threshold: 0.5, color: SurfaceColor::ColormapAlpha },
    ] {
        volume.lock().unwrap().set_rendering(rendering);
        r.device().push_error_scope(wgpu::ErrorFilter::Validation);
        scene.prepare(r.device(), r.queue(), &camera);
        r.render(&scene, &color, &depth, wgpu::Color::BLACK);
        let error = pollster::block_on(r.device().pop_error_scope());
        assert!(error.is_none(), "{rendering:?}: {error:?}");
    }
}

#[test]
fn volumes_show_from_inside_too() {
    const PIXELS: u32 = 64;
    let Some(r) = renderer() else { return };
    let texture = r.device().create_texture(&wgpu::TextureDescriptor {
        label: None,
        size: wgpu::Extent3d { width: PIXELS, height: PIXELS, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let (color, depth) = (texture.create_view(&Default::default()), r.create_depth_texture(PIXELS, PIXELS));

    // Ones everywhere.
    let mut volume = Volume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(64));
    volume.set_rendering(VolumeRendering::Mip { attenuation: 0.0, colormap_alpha: false });
    let mut labels = LabelVolume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(64));
    let ones = [0x00, 0x3c].repeat(16 * 16 * 16);
    for (pending, wanted, prepare) in [
        (volume.pending_chunks(), volume.wanted_handle(), &mut volume as &mut dyn Visual),
        (labels.pending_chunks(), labels.wanted_handle(), &mut labels),
    ] {
        prepare.prepare(r.device(), r.queue(), &view_of(64, 64));
        let all = keys(&wanted);
        assert_eq!(all.len(), 64);
        for key in all {
            push_tile(&pending, &wanted, key, TileData { data: ones.clone(), ..tile(16) });
        }
    }

    let visuals: [(&str, Arc<Mutex<dyn Visual>>); 2] =
        [("Volume", Arc::new(Mutex::new(volume))), ("LabelVolume", Arc::new(Mutex::new(labels)))];
    for (name, visual) in visuals {
        let mut scene = Scene::new();
        scene.add(visual);
        for (distance, mirrored) in [(200.0, false), (200.0, true), (10.0, false), (10.0, true)] {
            let mut camera = Camera::new(1.0);
            camera.target = Vec3::splat(32.0);
            camera.position = camera.target + Vec3::Z * distance;
            (camera.near, camera.far) = (1.0, 500.0);
            camera.mirrored = mirrored;
            r.update_camera(&camera);
            // More than once, as only so many tiles are uploaded per frame.
            for _ in 0..64 {
                scene.prepare(r.device(), r.queue(), &CameraInfo::new(&camera, PIXELS, PIXELS));
            }
            r.render(&scene, &color, &depth, wgpu::Color::TRANSPARENT);
            let middle = pixel(&r, &texture, PIXELS / 2, PIXELS / 2);
            assert_ne!(middle, [0; 4], "{name} from {distance} away, mirrored: {mirrored}");
        }
    }
}

fn pixel(r: &Renderer, texture: &wgpu::Texture, x: u32, y: u32) -> [u8; 4] {
    let buffer = r.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: 256,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        wgpu::TexelCopyTextureInfo { origin: wgpu::Origin3d { x, y, z: 0 }, ..texture.as_image_copy() },
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(256), rows_per_image: None },
        },
        wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
    );
    r.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
    r.device().poll(wgpu::PollType::Wait).unwrap();
    let bytes = buffer.slice(..).get_mapped_range();
    bytes[..4].try_into().unwrap()
}
