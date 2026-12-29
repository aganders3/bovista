//! Whether clip regions show the right part of images and volumes, and load no more than that.
//!
//! These need a GPU, like those in tiles.rs.

use std::sync::{Arc, LazyLock, Mutex};

use bovista::prelude::*;
use bovista::scene::share;
use bovista::visual::CameraInfo;
use bovista::visuals::gpu_structs::{TileData, TileKey};
use bovista::visuals::virtual_texture::{push_tile, wanted_sorted};
use bovista::{
    AtlasOptions, Camera, ClipPlanes, ClipRegion, Image, LodLevelConfig, ProjectionMode, Renderer, Scene, SlicePlane,
    Transform, Viewport, Volume, VolumeRendering,
};
use glam::{Mat4, Quat, Vec3};

const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
const PIXELS: u32 = 128;
/// Voxels along each side of the volume, which are 1 in size.
const SIZE: f32 = 64.0;

fn renderer() -> Option<Renderer> {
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

fn levels() -> Vec<LodLevelConfig> {
    vec![LodLevelConfig {
        volume_size: (64, 64, 64),
        tile_size: (16, 16, 16),
        voxel_size: (1.0, 1.0, 1.0),
        scale_factor: 1.0,
        translation: (0.0, 0.0, 0.0),
    }]
}

fn camera(position: Vec3, mode: ProjectionMode, mirrored: bool) -> Camera {
    let mut camera = Camera::new(1.0);
    camera.target = Vec3::splat(SIZE / 2.0);
    camera.position = position;
    (camera.near, camera.far) = (1.0, 1000.0);
    camera.projection_mode = mode;
    camera.ortho_height = 90.0;
    camera.mirrored = mirrored;
    camera
}

/// All of the canvas, after loading what the visual wants: voxels are brighter along x.
fn picture<T: Tiled + 'static>(r: &Renderer, visual: &Arc<Mutex<T>>, camera: &Camera, viewport: Option<Viewport>) -> Vec<[u8; 4]> {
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
    let mut scene = Scene::new();
    match viewport {
        Some(viewport) => scene.add_in_viewport(visual.clone(), viewport),
        None => scene.add(visual.clone()),
    }
    r.update_camera(camera);
    let (pending, wanted) = {
        let visual = visual.lock().unwrap();
        (visual.pending_chunks(), visual.wanted_handle())
    };
    for _ in 0..16 {
        scene.prepare(r.device(), r.queue(), &CameraInfo::new(camera, PIXELS, PIXELS));
        for (lod_level, t, z, y, x, _) in wanted_sorted(&wanted) {
            let row = (0..16).flat_map(|i| half::f16::from_f32(0.2 + (x * 16 + i) as f32 / 80.0).to_le_bytes());
            let data = row.collect::<Vec<u8>>().repeat(256);
            let tile = TileData { data, z_shape: 16, y_shape: 16, x_shape: 16, format: wgpu::TextureFormat::R16Float };
            push_tile(&pending, &wanted, TileKey { lod_level, t, z, y, x }, tile);
        }
    }
    let (loaded, visible) = visual.lock().unwrap().current_t_load_status();
    assert_eq!(loaded, visible);
    let depth = r.create_depth_texture(PIXELS, PIXELS);
    r.render(&scene, &texture.create_view(&Default::default()), &depth, wgpu::Color::TRANSPARENT);

    let buffer = r.device().create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: (PIXELS * PIXELS * 4) as u64,
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut encoder = r.device().create_command_encoder(&Default::default());
    encoder.copy_texture_to_buffer(
        texture.as_image_copy(),
        wgpu::TexelCopyBufferInfo {
            buffer: &buffer,
            layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(PIXELS * 4), rows_per_image: None },
        },
        texture.size(),
    );
    r.queue().submit([encoder.finish()]);
    buffer.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
    r.device().poll(wgpu::PollType::Wait).unwrap();
    let bytes = buffer.slice(..).get_mapped_range();
    bytes.as_chunks::<4>().0.to_vec()
}

fn shown(picture: &[[u8; 4]]) -> usize {
    picture.iter().filter(|pixel| pixel[3] > 0).count()
}

/// Pixels that aren't about the same. Along edges, either may be right.
fn different(a: &[[u8; 4]], b: &[[u8; 4]]) -> usize {
    a.iter().zip(b).filter(|(a, b)| a.iter().zip(*b).any(|(a, b)| a.abs_diff(*b) > 12)).count()
}

fn volume(r: &Renderer) -> Volume {
    let mut volume = Volume::new(r, levels(), AtlasOptions::new(64)).unwrap();
    volume.set_rendering(VolumeRendering::Translucent { density_scale: 0.03, early_exit_alpha: 1.0, debug: None });
    volume
}

/// A region, and planes in world space that cut the same.
fn cases() -> Vec<(&'static str, ClipRegion, Vec<[Vec3; 2]>)> {
    let (min, max) = (Vec3::new(10.0, 5.0, 20.0), Vec3::new(50.0, 40.0, 45.0));
    let mut sides = Vec::new();
    for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
        sides.extend([[min, axis], [max, -axis]]);
    }
    let normal = Vec3::new(1.0, -0.5, 2.0).normalize();
    let middle = Vec3::new(30.0, 32.0, 34.0);
    let slab = |width| ClipRegion::slab(middle.into(), normal.into(), 14.0, width).unwrap();
    let faces = vec![[middle - normal * 7.0, normal], [middle + normal * 7.0, -normal]];
    vec![
        ("box", ClipRegion::cuboid(min.into(), max.into()).unwrap(), sides),
        ("slab", slab(400.0), faces.clone()),
        ("wide slab", slab(20_000.0), faces),
    ]
}

#[test]
fn regions_cut_like_planes() {
    let Some(r) = renderer() else { return };
    let placed = Transform {
        matrix: Mat4::from_translation(Vec3::new(4.0, 60.0, -3.0))
            * Mat4::from_quat(Quat::from_rotation_z(0.2))
            * Mat4::from_scale(Vec3::new(0.9, -1.0, 1.1)),
    };
    let oblique = SlicePlane::new([32.0; 3], [0.3, 0.2, 1.0]);
    let cameras = [
        ("far", Vec3::new(70.0, 90.0, 130.0)),
        ("behind", Vec3::new(20.0, 10.0, -90.0)),
        ("inside", Vec3::new(28.0, 30.0, 36.0)),
    ];
    for (shape, region, planes) in cases() {
        for transform in [Transform::identity(), placed.clone()] {
            let to_local = transform.matrix.inverse();
            let local: Vec<_> = planes
                .iter()
                .map(|&[position, normal]| {
                    let normal = transform.matrix.transpose().transform_vector3(normal);
                    [to_local.transform_point3(position).into(), normal.into()]
                })
                .collect();

            let set = |visual: &mut dyn Tiled, by_region: bool| {
                visual.set_transform(transform.clone());
                match by_region {
                    true => visual.set_clip_region(Some(region.clone())),
                    false => visual.set_clip_planes(ClipPlanes::new(&local)),
                }
            };
            let volumes = [true, false].map(|by_region| {
                let mut volume = volume(&r);
                set(&mut volume, by_region);
                share(volume)
            });
            let images = [true, false].map(|by_region| {
                let mut image = Image::new(&r, levels(), AtlasOptions::new(64)).unwrap();
                image.set_slice_plane(oblique);
                set(&mut image, by_region);
                share(image)
            });

            for mode in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
                for (place, position) in cameras {
                    for mirrored in [false, true] {
                        let camera = camera(position, mode, mirrored);
                        let what = format!("{shape} from {place}, {mode:?}, mirrored: {mirrored}, {:?}", transform.matrix);
                        let [a, b] = volumes.each_ref().map(|v| picture(&r, v, &camera, None));
                        let count = shown(&b);
                        assert!(count > 300, "volume, {what}: {count}");
                        assert!(different(&a, &b) <= count / 100, "volume, {what}: {} of {count}", different(&a, &b));
                        let [a, b] = images.each_ref().map(|v| picture(&r, v, &camera, None));
                        let count = shown(&b);
                        assert!(different(&a, &b) <= count / 100 + 2, "image, {what}: {} of {count}", different(&a, &b));
                    }
                }
            }
        }
    }
}

#[test]
fn spheres_are_round_and_can_be_taken_away() {
    let Some(r) = renderer() else { return };
    let front = camera(Vec3::new(32.0, 32.0, 200.0), ProjectionMode::Orthographic, false);
    let scale = PIXELS as f32 / 90.0;
    let area = std::f32::consts::PI * (20.0 * scale).powi(2);
    let all = (SIZE * scale).powi(2);
    let is_near = |count: usize, expected: f32| (count as f32 - expected).abs() < 0.03 * expected; // pixels are whole
    let sphere = ClipRegion::sphere([32.0; 3], 20.0).unwrap();

    let visual = share(volume(&r));
    for (region, expected) in [(None, all), (Some(sphere.clone()), area), (None, all)] {
        visual.lock().unwrap().set_clip_region(region);
        let count = shown(&picture(&r, &visual, &front, None));
        assert!(is_near(count, expected), "{count} instead of {expected}");
    }

    // A slice through the middle, and one that only just gets into the sphere.
    let mut image = Image::new(&r, levels(), AtlasOptions::new(64)).unwrap();
    image.set_clip_region(Some(sphere));
    let image = share(image);
    for z in [32.5f32, 48.5, 53.0] {
        image.lock().unwrap().set_slice_z(z);
        let expected = (area - std::f32::consts::PI * ((z - 32.0) * scale).powi(2)).max(0.0);
        let count = shown(&picture(&r, &image, &front, None));
        assert!(is_near(count, expected) || expected == 0.0 && count == 0, "{count} instead of {expected} at {z}");
    }
}

#[test]
fn slices_in_a_face_of_the_region_have_no_holes() {
    let Some(r) = renderer() else { return };
    let region = ClipRegion::cuboid([-10.0, -10.0, 10.3], [75.0, 75.0, 30.7]).unwrap();
    for mode in [ProjectionMode::Perspective, ProjectionMode::Orthographic] {
        let camera = camera(Vec3::new(60.0, 50.0, 150.0), mode, false);
        for z in [10.3, 30.7] {
            let mut image = Image::new(&r, levels(), AtlasOptions::new(64)).unwrap();
            image.set_slice_z(z);
            let image = share(image);
            let whole = shown(&picture(&r, &image, &camera, None));
            image.lock().unwrap().set_clip_region(Some(region.clone()));
            let cut = shown(&picture(&r, &image, &camera, None));
assert!(cut == whole && whole > 3000, "{mode:?} at {z}: {cut} of {whole}");
        }
    }
}

#[test]
fn regions_work_in_viewports() {
    let Some(r) = renderer() else { return };
    let mut volume = volume(&r);
    // The right half of the volume.
    volume.set_clip_region(Some(ClipRegion::cuboid([32.0, -1.0, -1.0], [65.0; 3]).unwrap()));
    let half = PIXELS / 2;
    let viewport = Viewport { x: half, y: half, width: half, height: half };
    let front = camera(Vec3::new(32.0, 32.0, 200.0), ProjectionMode::Orthographic, false);
    let picture = picture(&r, &share(volume), &front, Some(viewport));
    let at = |x: u32, y: u32| picture[(y * PIXELS + x) as usize][3] > 0;
    let middle = half + half / 2;
    assert!(at(middle + 5, middle));
    assert!(!at(middle - 5, middle));
    assert!(!at(middle - half + 5, middle - half));
}

#[test]
fn tiles_outside_of_the_region_are_not_loaded() {
    let Some(r) = renderer() else { return };
    let camera = camera(Vec3::new(32.0, 32.0, 200.0), ProjectionMode::Orthographic, false);
    let info = CameraInfo::new(&camera, PIXELS, PIXELS);
    let corner = ClipRegion::cuboid([2.0; 3], [14.0; 3]).unwrap();

    let mut volume = volume(&r);
    let mut image = Image::new(&r, levels(), AtlasOptions::new(64)).unwrap();
    image.set_slice_z(8.0);
    for (visual, all) in [(&mut volume as &mut dyn Tiled, 64), (&mut image, 16)] {
        let mut count = |region: Option<&ClipRegion>| {
            visual.set_clip_region(region.cloned());
            visual.prepare(r.device(), r.queue(), &info);
            let count = visual.wanted_handle().lock().unwrap().len();
            count
        };
        assert_eq!(count(None), all);
        assert_eq!(count(Some(&corner)), 1);
        assert_eq!(count(Some(&ClipRegion::sphere([500.0; 3], 10.0).unwrap())), 0);
        assert_eq!(count(None), all);
    }

    // It's in world space, so it's another tile if the visual is elsewhere.
    volume.set_clip_region(Some(corner));
    volume.set_transform(Transform { matrix: Mat4::from_translation(Vec3::new(-16.0, 0.0, 0.0)) });
    volume.prepare(r.device(), r.queue(), &info);
    let keys = volume.visible_spatial_keys();
    assert_eq!(keys, [TileKey { lod_level: 0, t: 0, z: 0, y: 0, x: 1 }]);
}
