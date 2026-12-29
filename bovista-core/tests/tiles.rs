//! Which tiles visuals ask for, and what becomes of those they get.
//!
//! These need a GPU, though no window. They pass without testing anything if there's none,
//! except in CI, which has a software one.

use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, LazyLock, Mutex};

use bovista::visual::CameraInfo;
use bovista::visuals::gpu_structs::{TileData, TileKey};
use bovista::visuals::page_table::MAX_TIMEPOINT;
use bovista::visuals::virtual_texture::{push_tile, wanted_sorted, PendingChunks, Wanted};
use bovista::prelude::*;
use bovista::scene::{share, VisualRef};
use bovista::{
    AtlasOptions, Camera, Image, LabelVolume, Labels, Lines, LodLevelConfig, Points, ProjectionMode, Renderer, Scene,
    SurfaceColor, Volume, VolumeDebug, VolumeRendering,
};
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

/// All of the cube.
fn camera_for(size: u32) -> Camera {
    let size = size as f32;
    let mut camera = Camera::new(1.0);
    camera.target = Vec3::splat(size / 2.0);
    camera.position = camera.target + Vec3::Z * size * 2.0;
    (camera.near, camera.far) = (1.0, size * 5.0);
    camera.projection_mode = ProjectionMode::Orthographic;
    camera.ortho_height = size;
    camera
}

/// The same, on a canvas of `pixels` by `pixels`.
fn view_of(size: u32, pixels: u32) -> CameraInfo {
    CameraInfo::new(&camera_for(size), pixels, pixels)
}

/// A square canvas, and its depth.
fn canvas(r: &Renderer, pixels: u32) -> (wgpu::Texture, wgpu::TextureView, wgpu::TextureView) {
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

/// Pixels of a cube of 64 voxels, one for each.
fn drawn<const N: usize>(r: &Renderer, visual: VisualRef, pixels: [[u32; 2]; N]) -> [[u8; 4]; N] {
    let (texture, color, depth) = canvas(r, 64);
    let mut scene = Scene::new();
    scene.add(visual);
    r.update_camera(&camera_for(64));
    scene.prepare(r.device(), r.queue(), &view_of(64, 64));
    r.render(&scene, &color, &depth, wgpu::Color::TRANSPARENT);
    pixels.map(|[x, y]| pixel(r, &texture, x, y))
}

/// Give a visual all that it asks for: `voxel(x, scale)` is what's at `x` along that axis,
/// in voxels of `scale`.
fn fill(r: &Renderer, visual: &mut dyn Tiled, levels: &[LodLevelConfig], voxel: impl Fn(u32, f32) -> f32) {
    let (pending, wanted) = (visual.pending_chunks(), visual.wanted_handle());
    for _ in 0..20 {
        visual.prepare(r.device(), r.queue(), &view_of(64, 64));
        for key in keys(&wanted) {
            let level = &levels[key.lod_level];
            let size = level.tile_size.2;
            let row = (key.x * size..(key.x + 1) * size)
                .flat_map(|x| half::f16::from_f32(voxel(x, level.voxel_size.2)).to_le_bytes());
            let data = row.collect::<Vec<u8>>().repeat((size * size) as usize);
            push_tile(&pending, &wanted, key, TileData { data, ..tile(size) });
        }
    }
    let (loaded, visible) = visual.current_t_load_status();
    assert_eq!(loaded, visible);
}

fn image(r: &Renderer, levels: Vec<LodLevelConfig>, tiles: usize, z: f32) -> Image {
    let mut image = Image::new(r, levels, AtlasOptions::new(tiles)).unwrap();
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
        let mut volume = Volume::new(&r, pyramid(512, 5, 16), AtlasOptions::new(40_000)).unwrap();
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
    scene.add(visual.clone());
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

    assert!(scene.remove(&visual));
    frame(&mut scene);
    assert_eq!(count(), 0);
}

#[test]
fn prefetching_everything_takes_no_more_than_the_atlas() {
    let Some(r) = renderer() else { return };
    let mut image = image(&r, pyramid(64, 1, 16), 40, 8.0); // 16 tiles are in view
    image.set_prefetch(u32::MAX, u32::MAX);
    for (shown, times) in [(0, vec![0, 1, 2]), (u32::MAX, vec![MAX_TIMEPOINT])] {
        image.set_desired_timepoint(shown);
        image.prepare(r.device(), r.queue(), &view_of(64, 64));
        let wanted: std::collections::BTreeSet<u32> = keys(&image.wanted_handle()).iter().map(|key| key.t).collect();
        assert_eq!(wanted.into_iter().collect::<Vec<_>>(), times);
    }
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
    let (_, color, depth) = canvas(&r, 64);
    let volume = Arc::new(Mutex::new(Volume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(64)).unwrap()));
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
    let (texture, color, depth) = canvas(&r, PIXELS);

    // Ones everywhere.
    let mut volume = Volume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(64)).unwrap();
    volume.set_rendering(VolumeRendering::Mip { attenuation: 0.0, colormap_alpha: false });
    let mut labels = LabelVolume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(64)).unwrap();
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

#[test]
fn late_timepoints_show() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(64, 1, 16);
    for t in [3, 8191, 8192, 100_000] {
        let mut image = image(&r, levels.clone(), 32, 8.0);
        image.set_desired_timepoint(t);
        fill(&r, &mut image, &levels, |_, _| 1.0);
        assert_eq!(drawn(&r, share(image), [[32, 32]]), [[255; 4]], "t = {t}");
    }
}

#[test]
fn labels_have_the_same_color_in_slices_and_volumes() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(64, 1, 16);
    for id in [1.0, 2.0, 7.0, 40.0, 1000.0] {
        let mut slice = Labels::new(&r, levels.clone(), AtlasOptions::new(64)).unwrap();
        slice.set_slice_z(8.0);
        slice.set_display_colors(true);
        fill(&r, &mut slice, &levels, |_, _| id);
        let mut volume = LabelVolume::new(&r, levels.clone(), AtlasOptions::new(64)).unwrap();
        volume.set_display_colors(true);
        fill(&r, &mut volume, &levels, |_, _| id);
        let [slice] = drawn(&r, share(slice), [[32, 32]]);
        let [volume] = drawn(&r, share(volume), [[32, 32]]);
        for channel in 0..3 {
            // Seen head on, a surface has all of its color, and highlights.
            let expected = (f32::from(slice[channel]) + 0.2 * 255.0).min(255.0);
            assert!((f32::from(volume[channel]) - expected).abs() < 3.0, "label {id}: {slice:?} and {volume:?}");
        }
    }
}

#[test]
fn label_surfaces_have_their_color_at_any_depth() {
    const PIXELS: u32 = 64;
    let Some(r) = renderer() else { return };
    // Seen along an axis, the search for the surface ends right between two voxels. With
    // offsets such as these, rounding may put that in either.
    for translation in [0.0, -1.2, -1.4] {
        let voxel_size = 2.8 / 64.0;
        let mut levels = pyramid(64, 1, 16);
        levels[0].voxel_size = (voxel_size, voxel_size, voxel_size);
        levels[0].translation = (translation, translation, translation);
        let mut labels = LabelVolume::new(&r, levels, AtlasOptions::new(64)).unwrap();
        labels.set_label_table(&[0, 0, 0, 0, 255, 255, 255, 255]);

        let mut camera = Camera::new(1.0);
        camera.target = Vec3::splat(translation + 1.4);
        camera.position = camera.target - Vec3::X * 5.0;
        (camera.near, camera.far) = (0.1, 20.0);
        camera.projection_mode = ProjectionMode::Orthographic;
        camera.ortho_height = 2.8;
        let view = CameraInfo::new(&camera, PIXELS, PIXELS);

        // Stairs: each row of voxels starts one further away.
        let (pending, wanted) = (labels.pending_chunks(), labels.wanted_handle());
        for _ in 0..20 {
            labels.prepare(r.device(), r.queue(), &view);
            for key in keys(&wanted) {
                let mut data = Vec::new();
                for _z in 0..16 {
                    for y in key.y * 16..(key.y + 1) * 16 {
                        for x in key.x * 16..(key.x + 1) * 16 {
                            data.extend(half::f16::from_f32(f32::from(u8::from(x >= y))).to_le_bytes());
                        }
                    }
                }
                push_tile(&pending, &wanted, key, TileData { data, ..tile(16) });
            }
        }

        let (texture, color, depth) = canvas(&r, PIXELS);
        let mut scene = Scene::new();
        scene.add(share(labels));
        r.update_camera(&camera);
        scene.prepare(r.device(), r.queue(), &view);
        r.render(&scene, &color, &depth, wgpu::Color::TRANSPARENT);
        let black: Vec<u32> = (0..PIXELS).filter(|&y| pixel(&r, &texture, PIXELS / 2, y)[0] < 100).collect();
        assert!(black.is_empty(), "offset {translation}: rows {black:?} don't have the color of the label");
    }
}

#[test]
fn slices_seen_edge_on_fit_in_the_atlas() {
    let Some(r) = renderer() else { return };
    // Within the plane, so that all of it is at the same distance from its nearest point.
    let mut camera = Camera::new(1.0);
    camera.target = Vec3::new(512.0, 512.0, 500.0);
    camera.position = camera.target + Vec3::X * 1500.0;
    camera.up = Vec3::Z;
    (camera.near, camera.far) = (1.0, 5000.0);
    let mut image = image(&r, pyramid(1024, 5, 64), 60, 500.0);
    image.prepare(r.device(), r.queue(), &CameraInfo::new(&camera, 1000, 1000));
    let (_, visible) = image.get_stats();
    assert!(visible <= 60, "{visible} tiles");
}

#[test]
fn prefetching_stays_within_the_timepoints() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    for (lookahead, count, expected) in [(2, 1, 1), (2, 2, 2), (u32::MAX, 3, 3)] {
        let mut image = image(&r, pyramid(64, 1, 16), 100, 8.0);
        image.set_prefetch(lookahead, count);
        image.prepare(r.device(), r.queue(), &camera);
        let times: std::collections::BTreeSet<u32> = keys(&image.wanted_handle()).iter().map(|key| key.t).collect();
        assert_eq!(times, (0..expected).collect(), "{lookahead} of {count}");
    }
}

/// Voxels are as bright as they're far along x.
fn check_brightness<T: Tiled + 'static>(r: &Renderer, mut visual: T, levels: &[LodLevelConfig], bias: f32) {
    visual.set_lod_bias(bias);
    visual.set_display_colors(true);
    visual.set_max_tiles_per_frame(7); // so that neighbors come at different times
    fill(r, &mut visual, levels, |x, scale| (x as f32 + 0.5) * scale / 64.0);
    let finest = visual.visible_spatial_keys().iter().map(|key| key.lod_level).min();
    assert_eq!(finest, Some(if bias < 0.0 { 1 } else { 0 }));
    let columns = [1, 15, 16, 31, 33, 47, 62];
    let name = visual.name().to_owned();
    for (x, color) in columns.iter().zip(drawn(r, share(visual), columns.map(|x| [x, 20]))) {
        let (brightness, expected) = (f32::from(color[0]) / 255.0, (*x as f32 + 0.5) / 64.0);
        let chunks = [levels[0].tile_size.0, levels[1].tile_size.0];
        assert!((brightness - expected).abs() < 0.02, "{name}, chunks {chunks:?}, bias {bias}: {brightness} at {expected}");
    }
}

#[test]
fn levels_can_have_chunks_of_different_sizes() {
    let Some(r) = renderer() else { return };
    for chunks in [[16, 16], [16, 32], [16, 8]] {
        let mut levels = pyramid(64, 2, chunks[0]);
        levels[1].tile_size = (chunks[1], chunks[1], chunks[1]);
        for bias in [0.0, -1.0] {
            check_brightness(&r, image(&r, levels.clone(), 200, 8.0), &levels, bias);
            for interpolate in [false, true] {
                let mut volume = Volume::new(&r, levels.clone(), AtlasOptions::new(200)).unwrap();
                volume.set_interpolation(interpolate);
                check_brightness(&r, volume, &levels, bias);
            }
        }
    }
}

#[test]
fn unusable_levels_are_refused() {
    let Some(r) = renderer() else { return };
    let check = |change: fn(&mut LodLevelConfig)| {
        let mut levels = pyramid(64, 2, 16);
        change(&mut levels[1]);
        Volume::new(&r, levels, AtlasOptions::new(8)).map(|_| ())
    };
    assert_eq!(check(|_| {}), Ok(()));
    assert!(check(|level| level.tile_size.0 = 0).is_err());
    assert!(check(|level| level.volume_size.1 = 0).is_err());
    assert!(check(|level| level.voxel_size.2 = 0.0).is_err());
    assert!(check(|level| level.voxel_size.2 = f32::NAN).is_err());
    assert!(check(|level| level.tile_size.2 = 1 << 20).is_err());
    assert!(check(|level| level.volume_size = (u32::MAX, u32::MAX, u32::MAX)).is_err());
    assert!(Volume::new(&r, vec![], AtlasOptions::new(8)).is_err());
    assert!(Volume::new(&r, pyramid(64, 1, 16), AtlasOptions::new(0)).is_err());
}

#[test]
fn colormaps_have_256_colors() {
    let Some(r) = renderer() else { return };
    let mut image = image(&r, pyramid(64, 1, 16), 100, 8.0);
    assert_eq!(image.set_colormap(&[0; 1024]), Ok(()));
    assert_eq!(image.set_colormap(&[]), Ok(()));
    assert!(image.set_colormap(&[0; 40]).is_err());
}

#[test]
fn visuals_without_vertices_draw_nothing() {
    let Some(r) = renderer() else { return };
    assert_eq!(drawn(&r, share(Points::new(&r, vec![])), [[32, 32]]), [[0; 4]]);
    assert_eq!(drawn(&r, share(Lines::new(&r, vec![])), [[32, 32]]), [[0; 4]]);
}

#[test]
fn slices_start_in_the_middle_of_the_volume() {
    let Some(r) = renderer() else { return };
    let mut levels = pyramid(64, 1, 16);
    levels[0].voxel_size.0 = 10.0;
    levels[0].translation = (100.0, 0.0, 0.0);
    let image = Image::new(&r, levels, AtlasOptions::new(100)).unwrap();
    assert_eq!(image.slice_plane().position[2], 420.0);
}
