//! Which tiles visuals ask for, and what becomes of those they get.
//!
//! These need a GPU, though no window. They pass without testing anything if there's none,
//! except in CI, which has a software one.

mod common;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::{Arc, Mutex};

use bovista::visual::CameraInfo;
use bovista::visuals::gpu_structs::{TileData, TileKey};
use bovista::visuals::page_table::MAX_TIMEPOINT;
use bovista::prelude::*;
use bovista::packing::Voxels;
use bovista::scene::{share, VisualRef};
use bovista::{
    AtlasOptions, Camera, ClipRegion, ClipSpace, Image, LabelVolume, Labels, Lines, LodLevelConfig, Points,
    ProjectionMode, Renderer, Scene, SurfaceColor, Transform, Volume, VolumeDebug, VolumeRendering,
};
use common::*;
use glam::Vec3;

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

/// Pixels of a cube of 64 voxels, one for each.
fn drawn<const N: usize>(r: &Renderer, visual: VisualRef, places: [[u32; 2]; N]) -> [[u8; 4]; N] {
    let (texture, color, depth) = canvas(r, 64);
    let mut scene = Scene::new();
    scene.add(visual);
    r.update_camera(&camera_for(64));
    scene.prepare(r.device(), r.queue(), &view_of(64, 64));
    r.render(&scene, &color, &depth, wgpu::Color::TRANSPARENT);
    let pixels = pixels(r, &texture);
    places.map(|[x, y]| pixels[(y * 64 + x) as usize])
}

/// Give a visual all that it asks for; see [`push_wanted`].
fn fill(r: &Renderer, visual: &mut dyn Tiled, levels: &[LodLevelConfig], voxel: impl Fn(u32, f32) -> f32) {
    let loader = visual.loader();
    for _ in 0..20 {
        visual.prepare(r.device(), r.queue(), &view_of(64, 64));
        push_wanted(&loader, levels, &voxel);
    }
    let (loaded, visible) = visual.current_t_load_status();
    assert_eq!(loaded, visible);
}

/// Give a visual of labels all that it asks for: `id(x, y)` is the label there, in tiles of 16.
fn fill_labels(r: &Renderer, visual: &mut dyn Tiled, view: &CameraInfo, id: impl Fn(u32, u32) -> u32) {
    let loader = visual.loader();
    for _ in 0..20 {
        visual.prepare(r.device(), r.queue(), view);
        for key in keys(&loader) {
            let rows = (key.y * 16..(key.y + 1) * 16).flat_map(|y| {
                (key.x * 16..(key.x + 1) * 16).map(move |x| (x, y))
            });
            let slice: Vec<u32> = rows.map(|(x, y)| id(x, y)).collect();
            loader.push(key, [16; 3], Voxels::U32(&slice.repeat(16))).unwrap();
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
        assert_eq!(keys(&image.loader()).iter().map(|key| key.lod_level).min(), Some(lod));
    }
}

#[test]
fn volumes_change_little_by_little_as_they_turn() {
    let Some(r) = renderer() else { return };
    // Longer along z, so that they need finer levels from the side.
    let mut levels = pyramid(1024, 5, 64);
    for level in &mut levels {
        level.volume_size.0 /= 2;
        level.voxel_size.0 *= 1.3;
    }
    let mut camera = Camera::new(1.0);
    camera.target = Vec3::new(512.0, 512.0, 333.0);
    (camera.near, camera.far) = (1.0, 10_000.0);
    for tiles in [150, 600] { // more would be ideal
        let mut volume = Volume::new(&r, levels.clone(), AtlasOptions::new(tiles)).unwrap();
        let mut last: Option<BTreeSet<_>> = None;
        for degrees in 0..180 {
            let angle = (degrees as f32 / 2.0).to_radians();
            camera.position = camera.target + Vec3::new(angle.sin(), 0.0, angle.cos()) * 900.0;
            volume.prepare(r.device(), r.queue(), &CameraInfo::new(&camera, 1000, 1000));
            let shown: BTreeSet<_> =
                volume.visible_spatial_keys().iter().map(|key| (key.lod_level, key.z, key.y, key.x)).collect();
            assert!((tiles / 2..=tiles).contains(&shown.len()), "{} of {tiles} at {degrees}", shown.len());
            if let Some(last) = last {
                let new = shown.difference(&last).count();
                assert!(new <= tiles / 4, "{new} new ones of {tiles} at {degrees}");
            }
            last = Some(shown);
        }
    }
}

#[test]
fn long_voxels_need_finer_levels_from_the_side() {
    let Some(r) = renderer() else { return };
    // Four times as long along z, in all levels.
    let mut levels = pyramid(512, 4, 16);
    for level in &mut levels {
        level.volume_size.0 /= 4;
        level.voxel_size.0 *= 4.0;
    }
    let finest = |visual: &mut dyn Tiled, camera: &Camera| {
        visual.prepare(r.device(), r.queue(), &CameraInfo::new(camera, 128, 128)); // 4 units per pixel
        visual.visible_spatial_keys().iter().map(|key| key.lod_level).min()
    };
    let front = camera_for(512);
    let mut side = camera_for(512);
    side.position = side.target + Vec3::X * 1024.0;
    let mut volume = Volume::new(&r, levels.clone(), AtlasOptions::new(40_000)).unwrap();
    assert_eq!(finest(&mut volume, &front), Some(2));
    assert_eq!(finest(&mut volume, &side), Some(0));

    let mut image = image(&r, levels, 40_000, 256.0);
    assert_eq!(finest(&mut image, &front), Some(2));
    image.set_slice_x(256.0);
    assert_eq!(finest(&mut image, &side), Some(0));
}

#[test]
fn prefetching_stops_when_the_atlas_is_full() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    // 16 tiles are in view, so two timepoints fit, and not the four after them
    let mut image = image(&r, pyramid(64, 1, 16), 32, 8.0);
    image.set_prefetch(4, 100);
    let loader = image.loader();
    let mut fetch = |t: u32, frames: usize| {
        image.set_desired_timepoint(t);
        let mut fetched: HashMap<TileKey, usize> = HashMap::new();
        for _ in 0..frames {
            image.prepare(r.device(), r.queue(), &camera);
            assert_eq!(image.stats().tiles_dropped, 0);
            for key in keys(&loader) {
                *fetched.entry(key).or_default() += 1;
                loader.push_tile(key, tile(16));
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
fn what_was_shown_last_stays_loaded() {
    let Some(r) = renderer() else { return };
    // room for two of the four slabs of 16 tiles
    let mut image = image(&r, pyramid(64, 1, 16), 32, 0.0);
    let loader = image.loader();
    let mut fetched = |slab: u32| {
        image.set_slice_z(slab as f32 * 16.0 + 8.0);
        let mut count = 0;
        for _ in 0..5 {
            image.prepare(r.device(), r.queue(), &view_of(64, 64));
            for key in keys(&loader) {
                count += 1;
                loader.push_tile(key, tile(16));
            }
        }
        count
    };
    assert_eq!([0, 1].map(&mut fetched), [16, 16]);
    assert_eq!(fetched(0), 0); // now it's 1 that wasn't shown for longest
    assert_eq!(fetched(2), 16);
    assert_eq!(fetched(0), 0);
    assert_eq!(fetched(1), 16); // instead of 2
    assert_eq!(fetched(0), 0);
}

#[test]
fn more_in_view_than_fits_is_not_fetched_over_and_over() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    let mut image = image(&r, pyramid(64, 1, 16), 8, 8.0);
    let loader = image.loader();
    let mut fetched = 0;
    for _ in 0..20 {
        image.prepare(r.device(), r.queue(), &camera);
        for key in keys(&loader) {
            fetched += 1;
            loader.push_tile(key, tile(16));
        }
    }
    assert_eq!(fetched, 8);
}

#[test]
fn what_fits_shows_around_the_target() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(256, 1, 16);
    let mut camera = Camera::new(1.0);
    camera.target = Vec3::new(100.0, 120.0, 140.0);
    (camera.near, camera.far) = (1.0, 5000.0);
    let mut volume = Volume::new(&r, levels.clone(), AtlasOptions::new(300)).unwrap();
    let mut slice = image(&r, levels, 30, 140.0);
    let visuals: [(&mut dyn Tiled, usize); 2] = [(&mut volume, 300), (&mut slice, 30)];
    for (visual, tiles) in visuals {
        let mut first = None;
        for degrees in [0.0_f32, 1.0, 50.0] {
            let angle = degrees.to_radians();
            camera.position = camera.target + Vec3::new(angle.sin(), 0.0, angle.cos()) * 1500.0;
            visual.prepare(r.device(), r.queue(), &CameraInfo::new(&camera, 1000, 1000));
            assert_eq!(visual.stats().choices, 0); // no other level would help
            let shown: BTreeSet<_> = visual.visible_spatial_keys().iter().map(|key| (key.z, key.y, key.x)).collect();
            assert_eq!(shown.len(), tiles);
            assert!(shown.contains(&(8, 7, 6)));
            // All of it is in view from everywhere, so that turning doesn't load other tiles.
            assert_eq!(*first.get_or_insert(shown.clone()), shown);
        }
        // Of a small part, all that's in view fits.
        let mut narrow = camera.clone();
        narrow.fov_y = 0.01;
        visual.prepare(r.device(), r.queue(), &CameraInfo::new(&narrow, 100, 100));
        assert!(visual.visible_spatial_keys().len() < tiles);
    }
}

#[test]
fn tiles_are_only_chosen_again_if_something_changed() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(1024, 5, 32);
    let new_volume = || Volume::new(&r, levels.clone(), AtlasOptions::new(300)).unwrap();
    let new_slice = || image(&r, levels.clone(), 60, 500.0);
    let camera = |x: f32| {
        let mut camera = Camera::new(1.0);
        camera.target = Vec3::splat(512.0);
        camera.position = Vec3::new(x, 600.0, 1600.0);
        (camera.near, camera.far) = (1.0, 5000.0);
        CameraInfo::new(&camera, 800, 800)
    };
    fn settle(r: &Renderer, visual: &mut dyn Tiled, camera: &CameraInfo) -> BTreeSet<(usize, u32, u32, u32)> {
        for _ in 0..5 { visual.prepare(r.device(), r.queue(), camera); }
        assert_eq!(visual.stats().choices, 0);
        visual.visible_spatial_keys().iter().map(|key| (key.lod_level, key.z, key.y, key.x)).collect()
    }
    let clip = || ClipRegion::planes(&[[[400.0; 3], [1.0, 0.0, 0.0]]]).unwrap();
    type Change<'a> = &'a dyn Fn(&mut dyn Tiled);
    let changes: [Change; 3] = [
        &|visual| visual.set_lod_bias(-4.0),
        &|visual| visual.set_clip_region(clip(), ClipSpace::Data),
        &|visual| visual.set_transform(Transform { matrix: glam::Mat4::from_translation(Vec3::X * 300.0) }),
    ];
    for change in changes {
        let visuals: [[Box<dyn Tiled>; 2]; 2] =
            [[Box::new(new_volume()), Box::new(new_volume())], [Box::new(new_slice()), Box::new(new_slice())]];
        for [mut changed, mut fresh] in visuals {
            let before = settle(&r, &mut *changed, &camera(500.0));
            change(&mut *changed);
            changed.prepare(r.device(), r.queue(), &camera(500.0));
            assert_ne!(changed.stats().choices, 0);
            change(&mut *fresh);
            let after = settle(&r, &mut *changed, &camera(500.0));
            assert_ne!(after, before);
            // It may keep finer tiles, or be coarser until there's more room, but shows as much.
            assert!(!settle(&r, &mut *fresh, &camera(500.0)).is_disjoint(&after));
        }
    }
    let mut slice = new_slice();
    let before = settle(&r, &mut slice, &camera(500.0));
    slice.set_slice_z(100.0);
    assert_ne!(settle(&r, &mut slice, &camera(500.0)), before);
    let mut volume = new_volume();
    let before = settle(&r, &mut volume, &camera(500.0));
    assert_ne!(settle(&r, &mut volume, &camera(-900.0)), before);
}

#[test]
fn hidden_and_removed_visuals_ask_for_nothing() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    let visual = Arc::new(Mutex::new(image(&r, pyramid(64, 1, 16), 32, 8.0)));
    let loader = visual.lock().unwrap().loader();
    let count = || loader.wanted().len();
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
        let wanted: std::collections::BTreeSet<u32> = keys(&image.loader()).iter().map(|key| key.t).collect();
        assert_eq!(wanted.into_iter().collect::<Vec<_>>(), times);
    }
}

#[test]
fn coarse_tiles_come_first() {
    let Some(r) = renderer() else { return };
    let camera = view_of(1024, 1024);
    let mut image = image(&r, pyramid(1024, 4, 64), 2000, 500.0);
    let loader = image.loader();
    image.prepare(r.device(), r.queue(), &camera);
    let fetched = keys(&loader);
    let coarse = fetched.iter().filter(|key| key.lod_level == 3).count();
    assert!(coarse > 0 && coarse <= 16 && fetched.len() > 100);
    assert!(fetched.is_sorted_by_key(|key| std::cmp::Reverse(key.lod_level)));

    for key in fetched {
        loader.push_tile(key, tile(64));
    }
    image.set_max_bytes_per_frame(Some(8 << 20)); // these are half a megabyte each
    image.prepare(r.device(), r.queue(), &camera);
    assert_eq!(image.stats().tiles_installed, 16);
    assert!(loader.pending_keys().iter().all(|key| key.lod_level != 3));
}

#[test]
fn malformed_tiles_are_left_out() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    let mut image = image(&r, pyramid(64, 1, 16), 32, 8.0);
    let loader = image.loader();
    let mut frame = || {
        image.prepare(r.device(), r.queue(), &camera);
        (image.stats().tiles_installed, image.stats().page_table_writes, image.get_stats().0)
    };
    frame();
    let key = TileKey::new(0, 0, 0, 0, 0);
    let is_wanted = || loader.is_wanted(&key);
    assert!(is_wanted());
    for bad in [
        TileData { data: vec![1, 2, 3], ..tile(16) },
        TileData { x_shape: 32, y_shape: 8, ..tile(16) }, // as many bytes, but too wide
        TileData { format: wgpu::TextureFormat::R32Float, ..tile(16) },
    ] {
        loader.push_tile(key, bad);
        assert_eq!(frame(), (0, 0, 0));
        assert!(!is_wanted()); // it would only be the same again
    }
    loader.push_tile(key, tile(16));
    assert_eq!(frame(), (1, 1, 1));
    // doesn't replace what's there
    loader.push_tile(key, TileData { data: vec![], ..tile(16) });
    assert_eq!(frame(), (0, 0, 1));
}

#[test]
fn pushed_tiles_are_not_wanted_any_more() {
    let Some(r) = renderer() else { return };
    let mut image = image(&r, pyramid(64, 1, 16), 32, 8.0);
    let loader = image.loader();
    image.prepare(r.device(), r.queue(), &view_of(64, 64));
    let all = keys(&loader);
    loader.push_tile(all[0], tile(16));
    assert_eq!(keys(&loader).len(), all.len() - 1);
    assert!(!keys(&loader).contains(&all[0]));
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
    let mut labels = LabelVolume::new(&r, pyramid(64, 1, 16), AtlasOptions::for_labels(64)).unwrap();
    for visual in [&mut volume as &mut dyn Tiled, &mut labels] {
        visual.prepare(r.device(), r.queue(), &view_of(64, 64));
        let all = keys(&visual.loader());
        assert_eq!(all.len(), 64);
        for key in all {
            visual.loader().push(key, [16; 3], Voxels::U16(&[u16::MAX; 16 * 16 * 16])).unwrap();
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
            let middle = pixels(&r, &texture)[(PIXELS / 2 * PIXELS + PIXELS / 2) as usize];
            assert_ne!(middle, [0; 4], "{name} from {distance} away, mirrored: {mirrored}");
        }
    }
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
    let atlas = AtlasOptions { format: wgpu::TextureFormat::R32Uint, ..AtlasOptions::new(64) };
    for id in [1, 2, 7, 40, 1000, 16_777_217, u32::MAX] {
        let mut slice = Labels::new(&r, levels.clone(), atlas).unwrap();
        slice.set_slice_z(8.0);
        slice.set_display_colors(true);
        fill_labels(&r, &mut slice, &view_of(64, 64), |_, _| id);
        let mut volume = LabelVolume::new(&r, levels.clone(), atlas).unwrap();
        volume.set_display_colors(true);
        fill_labels(&r, &mut volume, &view_of(64, 64), |_, _| id);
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
fn labels_next_to_each_other_never_look_the_same() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(64, 1, 16);
    let atlas = AtlasOptions { format: wgpu::TextureFormat::R32Uint, ..AtlasOptions::new(64) };
    // Floats would round each of these pairs to one number.
    for first in [16_777_216, 1 << 31, u32::MAX - 1] {
        let mut slice = Labels::new(&r, levels.clone(), atlas).unwrap();
        slice.set_slice_z(8.0);
        let mut volume = LabelVolume::new(&r, levels.clone(), atlas).unwrap();
        for visual in [&mut slice as &mut dyn Tiled, &mut volume] {
            fill_labels(&r, visual, &view_of(64, 64), |x, _| first + u32::from(x >= 32));
        }
        for visual in [share(slice) as VisualRef, share(volume)] {
            let [left, right] = drawn(&r, visual, [[16, 32], [48, 32]]);
            assert!(left != right && left[3] == 255 && right[3] == 255, "{first}: {left:?} and {right:?}");
        }
    }
}

#[test]
fn atlases_hold_either_labels_or_values() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(64, 1, 16);
    assert!(Labels::new(&r, levels.clone(), AtlasOptions::new(64)).is_err());
    assert!(LabelVolume::new(&r, levels.clone(), AtlasOptions::new(64)).is_err());
    assert!(Image::new(&r, levels.clone(), AtlasOptions::for_labels(64)).is_err());
    assert!(Volume::new(&r, levels, AtlasOptions::for_labels(64)).is_err());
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
        let mut labels = LabelVolume::new(&r, levels, AtlasOptions::for_labels(64)).unwrap();
        labels.set_label_table(&[0, 0, 0, 0, 255, 255, 255, 255]);

        let mut camera = Camera::new(1.0);
        camera.target = Vec3::splat(translation + 1.4);
        camera.position = camera.target - Vec3::X * 5.0;
        (camera.near, camera.far) = (0.1, 20.0);
        camera.projection_mode = ProjectionMode::Orthographic;
        camera.ortho_height = 2.8;
        let view = CameraInfo::new(&camera, PIXELS, PIXELS);

        // Stairs: each row of voxels starts one further away.
        fill_labels(&r, &mut labels, &view, |x, y| (x >= y).into());

        let (texture, color, depth) = canvas(&r, PIXELS);
        let mut scene = Scene::new();
        scene.add(share(labels));
        r.update_camera(&camera);
        scene.prepare(r.device(), r.queue(), &view);
        r.render(&scene, &color, &depth, wgpu::Color::TRANSPARENT);
        let pixels = pixels(&r, &texture);
        let is_black = |y: &u32| pixels[(y * PIXELS + PIXELS / 2) as usize][0] < 100;
        let black: Vec<u32> = (0..PIXELS).filter(is_black).collect();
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

/// Low above a slice at z = 8 of a pyramid of 1024 voxels, looking along y to the horizon.
fn low_camera() -> Camera {
    let mut camera = Camera::new(1.0);
    camera.position = Vec3::new(512.0, -20.0, 48.0);
    camera.target = Vec3::new(512.0, 180.0, 8.0);
    camera.up = Vec3::Z;
    (camera.near, camera.far) = (1.0, 5000.0);
    camera
}

#[test]
fn slices_are_coarser_further_away() {
    let Some(r) = renderer() else { return };
    let mut image = image(&r, pyramid(1024, 5, 16), 10_000, 8.0);
    image.prepare(r.device(), r.queue(), &CameraInfo::new(&low_camera(), 256, 256));
    let mut nearest: BTreeMap<usize, u32> = BTreeMap::new();
    for key in image.visible_spatial_keys() {
        let y = key.y * (16 << key.lod_level);
        nearest.entry(key.lod_level).and_modify(|nearest| *nearest = y.min(*nearest)).or_insert(y);
    }
    nearest.remove(&4); // also there to show while others load
    assert_eq!(nearest.keys().copied().collect::<Vec<_>>(), [0, 1, 2], "{nearest:?}");
    assert!(nearest.values().is_sorted_by(|a, b| a < b), "{nearest:?}");
}

#[test]
fn slices_show_the_level_that_each_pixel_needs() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(1024, 5, 16);
    let view = CameraInfo::new(&low_camera(), 256, 256);
    let mut image = image(&r, levels.clone(), 10_000, 8.0);
    image.set_display_colors(true);
    image.set_max_bytes_per_frame(None);
    let loader = image.loader();
    // First with finer levels, which stay loaded.
    for bias in [2.0, 0.0] {
        image.set_lod_bias(bias);
        for _ in 0..20 {
            image.prepare(r.device(), r.queue(), &view);
            push_wanted(&loader, &levels, |_, scale| scale.log2() / 4.0);
        }
        let (loaded, visible) = image.current_t_load_status();
        assert_eq!(loaded, visible);
    }

    let (texture, color, depth) = canvas(&r, 256);
    let mut scene = Scene::new();
    scene.add(share(image));
    r.update_camera(&low_camera());
    scene.prepare(r.device(), r.queue(), &view);
    r.render(&scene, &color, &depth, wgpu::Color::TRANSPARENT);
    let pixels = pixels(&r, &texture);
    let column: Vec<u8> = (0..256).rev().map(|y| pixels[y * 256 + 128]).filter(|p| p[3] > 0).map(|p| p[0]).collect();
    let mut shown: Vec<u8> = column.iter().map(|&value| (f32::from(value) / 255.0 * 4.0).round() as u8).collect();
    shown.dedup();
    assert_eq!(shown, [0, 1, 2]); // from the bottom of the canvas to the horizon
}

#[test]
fn prefetching_stays_within_the_timepoints() {
    let Some(r) = renderer() else { return };
    let camera = view_of(64, 64);
    for (lookahead, count, expected) in [(2, 1, 1), (2, 2, 2), (u32::MAX, 3, 3)] {
        let mut image = image(&r, pyramid(64, 1, 16), 100, 8.0);
        image.set_prefetch(lookahead, count);
        image.prepare(r.device(), r.queue(), &camera);
        let times: BTreeSet<u32> = keys(&image.loader()).iter().map(|key| key.t).collect();
        assert_eq!(times, (0..expected).collect(), "{lookahead} of {count}");
    }
}

/// What small tiles count as.
const SMALL_TILE: usize = 512 << 10;

#[test]
fn uploads_are_limited_by_their_size() {
    let Some(r) = renderer() else { return };
    for (size, limit, expected) in [
        (16, Some(5 * SMALL_TILE), 5),
        (16, Some(0), 1), // or nothing would ever show
        (16, None, 64),
        (128, Some(32 << 20), 7), // with the apron, they're 4.3 MB each
    ] {
        let mut volume = Volume::new(&r, pyramid(4 * size, 1, size), AtlasOptions::new(64)).unwrap();
        volume.set_max_bytes_per_frame(limit);
        let (loader, camera) = (volume.loader(), view_of(4 * size, 4 * size));
        volume.prepare(r.device(), r.queue(), &camera);
        let wanted = keys(&loader);
        assert_eq!(wanted.len(), 64);
        for key in wanted {
            loader.push_tile(key, tile(size));
        }
        volume.prepare(r.device(), r.queue(), &camera);
        assert_eq!(volume.stats().tiles_installed, expected, "{size}, {limit:?}");
        assert_eq!(loader.pending_count(), 64 - expected);
    }
}

/// Voxels are as bright as they're far along x.
fn check_brightness<T: Tiled + 'static>(r: &Renderer, mut visual: T, levels: &[LodLevelConfig], bias: f32) {
    visual.set_lod_bias(bias);
    visual.set_display_colors(true);
    visual.set_max_bytes_per_frame(Some(7 * SMALL_TILE)); // so that neighbors come at different times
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
fn levels_can_have_any_size() {
    let Some(r) = renderer() else { return };
    // so that each is 1.6 or 2.46 times as coarse, and tiles don't line up
    for size in [40, 26] {
        let mut levels = pyramid(64, 2, 16);
        let scale = 64.0 / size as f32;
        levels[1].volume_size = (size, size, size);
        levels[1].voxel_size = (scale, scale, scale);
        for bias in [0.0, -1.3] {
            check_brightness(&r, image(&r, levels.clone(), 200, 8.0), &levels, bias);
            let volume = Volume::new(&r, levels.clone(), AtlasOptions::new(200)).unwrap();
            check_brightness(&r, volume, &levels, bias);
        }
    }
}

/// Loads levels 0 and 1, though the latter only on the left, and then looks at level 2.
fn check_finer_tiles<T: Tiled + 'static>(r: &Renderer, mut visual: T) {
    visual.set_display_colors(true);
    let loader = visual.loader();
    for (bias, level, tiles_across, value) in [(0.0, 0, 4, 0.75), (-1.0, 1, 1, 0.25)] {
        visual.set_lod_bias(bias);
        for _ in 0..20 {
            visual.prepare(r.device(), r.queue(), &view_of(64, 64));
            for key in keys(&loader).into_iter().filter(|key| key.lod_level == level && key.x < tiles_across) {
                let data = half::f16::from_f32(value).to_le_bytes().repeat(16 * 16 * 16);
                loader.push_tile(key, TileData { data, ..tile(16) });
            }
        }
    }
    visual.set_lod_bias(-2.0);
    visual.prepare(r.device(), r.queue(), &view_of(64, 64));
    assert_eq!(visual.current_t_load_status(), (0, 1));
    let name = visual.name().to_owned();
    let [left, right] = drawn(r, share(visual), [[10, 20], [50, 20]]).map(|color| f32::from(color[0]) / 255.0);
    assert!((left - 0.25).abs() < 0.01 && (right - 0.75).abs() < 0.01, "{name}: {left} and {right}");
}

#[test]
fn finer_tiles_show_until_the_right_ones_come() {
    let Some(r) = renderer() else { return };
    let levels = pyramid(64, 3, 16);
    check_finer_tiles(&r, image(&r, levels.clone(), 200, 8.0));
    check_finer_tiles(&r, Volume::new(&r, levels, AtlasOptions::new(200)).unwrap());
}

#[test]
fn everything_shows_if_levels_are_rounded_down() {
    let Some(r) = renderer() else { return };
    // 63 voxels, 31, 15 and 7, so the last ones have none of their own in the coarser levels
    let levels = pyramid(63, 4, 16);
    let camera = view_of(63, 63);
    for bias in [0.0, -1.0, -2.0, -3.0] {
        for i in 0..63 {
            let mut image = image(&r, levels.clone(), 200, i as f32 + 0.5);
            image.set_lod_bias(bias);
            image.prepare(r.device(), r.queue(), &camera);
            let visible: BTreeSet<_> = image.visible_spatial_keys().iter().map(|key| key.lod_level).collect();
            assert_eq!(visible, BTreeSet::from([-bias as usize, 3]), "slice {i}");
        }
    }
}

#[test]
fn slices_between_tiles_show_the_finest_level() {
    let Some(r) = renderer() else { return };
    // As in OME-Zarr, where a level's translation is the center of its first voxel.
    let mut levels = pyramid(64, 3, 16);
    for level in &mut levels {
        let center = (level.voxel_size.0 - 1.0) / 2.0;
        level.translation = (center, center, center);
    }
    for bias in [0.0, -1.0] {
        let mut image = image(&r, levels.clone(), 200, 32.0);
        image.set_lod_bias(bias);
        image.set_display_colors(true);
        fill(&r, &mut image, &levels, |_, scale| scale / 4.0);
        let [color] = drawn(&r, share(image), [[20, 20]]);
        let expected = if bias < 0.0 { 128 } else { 64 };
        assert!(color[0].abs_diff(expected) < 3, "bias {bias}: {color:?}, not {expected}");
    }
}

#[test]
fn volumes_show_every_voxel_of_levels_that_are_coarser_along_some_axes() {
    let Some(r) = renderer() else { return };
    let mut levels = pyramid(64, 2, 16);
    (levels[1].volume_size.0, levels[1].voxel_size.0) = (64, 1.0); // like z often is
    for bias in [0.0, -1.0] {
        for bright in 16..32 {
            let mut volume = Volume::new(&r, levels.clone(), AtlasOptions::new(200)).unwrap();
            volume.set_lod_bias(bias);
            let loader = volume.loader();
            for _ in 0..20 {
                volume.prepare(r.device(), r.queue(), &view_of(64, 64));
                for key in keys(&loader) {
                    let plane = |z| half::f16::from_f32(if key.z * 16 + z == bright { 1.0 } else { 0.0 });
                    let data = (0..16).flat_map(|z| plane(z).to_le_bytes().repeat(16 * 16)).collect();
                    loader.push_tile(key, TileData { data, ..tile(16) });
                }
            }
            let finest = volume.visible_spatial_keys().iter().map(|key| key.lod_level).min();
            assert_eq!(finest, Some(-bias as usize));
            let [color] = drawn(&r, share(volume), [[20, 20]]);
            assert!(color[0] > 250, "bias {bias}, plane {bright}: {color:?}");
        }
    }
}

#[test]
fn images_can_be_tiny() {
    let Some(r) = renderer() else { return };
    // An atlas could have more tiles of this size than fit in 32 bits.
    for size in [1, 2, 4] {
        let mut image = image(&r, pyramid(size, 1, size), 1, 0.5);
        image.prepare(r.device(), r.queue(), &view_of(size, 64));
        assert_eq!(keys(&image.loader()).len(), 1, "{size}");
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
