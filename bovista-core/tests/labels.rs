//! Whether slices and surfaces of labels show the right ones, compared to looking them up voxel
//! by voxel. Like those in tiles.rs, these need a GPU.

mod common;

use std::sync::{Arc, Mutex};

use bovista::prelude::*;
use bovista::visual::CameraInfo;
use bovista::visuals::gpu_structs::TileKey;
use bovista::{
    Camera, LabelDebug, LabelVolume, Labels, LodLevelConfig, ProjectionMode, Renderer, Scene, SlicePlane, TileLoader,
};
use common::{canvas, pixels, renderer};
use glam::{DVec3, Vec3};

const PIXELS: u32 = 192;
/// x, y and z.
const SIZE: [u32; 3] = [96, 80, 56];

struct Random(u32);

impl Random {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_mul(1664525).wrapping_add(1013904223);
        ((self.0 as u64 * n as u64) >> 32) as u32
    }
}

/// Boxes with labels up to 40, at multiples of 4: then all three levels have the same picture.
struct Volume(Vec<u32>);

impl Volume {
    fn new(seed: u32, boxes: u32) -> Self {
        let mut random = Random(seed);
        let mut voxels = vec![0; SIZE.iter().product::<u32>() as usize];
        for _ in 0..boxes {
            let label = random.below(41);
            let low = SIZE.map(|n| random.below(n / 4) * 4);
            let high: [u32; 3] = std::array::from_fn(|i| (low[i] + 4 + 4 * random.below(6)).min(SIZE[i]));
            for z in low[2]..high[2] {
                for y in low[1]..high[1] {
                    for x in low[0]..high[0] { voxels[Self::index([x, y, z])] = label; }
                }
            }
        }
        Self(voxels)
    }

    fn index([x, y, z]: [u32; 3]) -> usize { (x + SIZE[0] * (y + SIZE[1] * z)) as usize }

    /// A tile of a level where each voxel is that of `scale` along each axis.
    fn tile(&self, key: TileKey, level: &LodLevelConfig, map: impl Fn(u32) -> u32) -> ([u32; 3], Vec<u32>) {
        let scale = level.scale_factor as u32;
        let (size, tile) = (level.volume_size, level.tile_size);
        let low = [key.z * tile.0, key.y * tile.1, key.x * tile.2];
        let shape = [size.0.min(low[0] + tile.0) - low[0], size.1.min(low[1] + tile.1) - low[1], size.2.min(low[2] + tile.2) - low[2]];
        let mut voxels = Vec::new();
        for z in 0..shape[0] {
            for y in 0..shape[1] {
                for x in 0..shape[2] {
                    voxels.push(map(self.0[Self::index([low[2] + x, low[1] + y, low[0] + z].map(|i| i * scale))]));
                }
            }
        }
        (shape, voxels)
    }

    /// The first label on a ray that's shown.
    fn trace(&self, origin: DVec3, direction: DVec3, shown: &dyn Fn(u32) -> bool) -> u32 {
        let (o, d) = (origin.to_array(), direction.to_array());
        let size = SIZE.map(|n| n as f64);
        let (mut t, mut end) = (0f64, f64::INFINITY);
        for i in 0..3 {
            let (a, b) = (-o[i] / d[i], (size[i] - o[i]) / d[i]);
            t = t.max(a.min(b));
            end = end.min(a.max(b));
        }
        if t >= end { return 0; }
        let mut voxel: [i64; 3] = std::array::from_fn(|i| (o[i] + d[i] * t).floor().clamp(0.0, size[i] - 1.0) as i64);
        loop {
            let label = self.0[Self::index(voxel.map(|i| i as u32))];
            if shown(label) { return label; }
            let exits: [f64; 3] = std::array::from_fn(|i| (voxel[i] as f64 + (d[i] > 0.0) as u8 as f64 - o[i]) / d[i]);
            let axis = (0..3).min_by(|&a, &b| exits[a].total_cmp(&exits[b])).unwrap();
            voxel[axis] += if d[axis] > 0.0 { 1 } else { -1 };
            if voxel[axis] < 0 || voxel[axis] >= SIZE[axis] as i64 { return 0; }
        }
    }
}

fn levels(count: u32, tile: (u32, u32, u32)) -> Vec<LodLevelConfig> {
    (0..count)
        .map(|level| {
            let scale = 1 << level;
            LodLevelConfig {
                volume_size: (SIZE[2] / scale, SIZE[1] / scale, SIZE[0] / scale),
                tile_size: tile,
                voxel_size: (scale as f32, scale as f32, scale as f32),
                scale_factor: scale as f32,
                translation: (0.0, 0.0, 0.0),
            }
        })
        .collect()
}

/// Entries for `count` labels, of which some are transparent.
fn table(count: u32, shown: &dyn Fn(u32) -> bool) -> Vec<u8> {
    (0..count).flat_map(|label| [label as u8, 0, 0, 255 * shown(label) as u8]).collect()
}

fn cameras() -> Vec<(&'static str, Camera)> {
    let middle = Vec3::from(SIZE.map(|n| n as f32 / 2.0));
    let look = |offset: Vec3, ortho: Option<f32>| {
        let mut camera = Camera::new(1.0);
        (camera.target, camera.position) = (middle, middle + offset);
        (camera.near, camera.far) = (0.5, 1000.0);
        if let Some(height) = ortho {
            camera.projection_mode = ProjectionMode::Orthographic;
            camera.ortho_height = height;
        }
        camera
    };
    vec![
        ("from a corner", look(Vec3::new(80.0, 60.0, 90.0), None)),
        ("from the other side", look(Vec3::new(-70.0, 31.0, -100.0), None)),
        ("in parallel", look(Vec3::new(20.0, 50.0, 100.0), Some(120.0))),
        ("from inside", look(Vec3::new(9.3, 4.1, 12.7), None)),
    ]
}

struct Stage {
    r: Renderer,
    canvas: wgpu::Texture,
    depth: wgpu::TextureView,
}

impl Stage {
    fn new() -> Option<Self> {
        let r = renderer()?;
        Some(Self { canvas: canvas(&r, PIXELS, PIXELS), depth: r.create_depth_texture(PIXELS, PIXELS), r })
    }

    fn prepare(&self, visual: &Arc<Mutex<impl Visual>>, camera: &Camera) {
        let info = CameraInfo::new(camera, PIXELS, PIXELS);
        visual.lock().unwrap().prepare(self.r.device(), self.r.queue(), &info);
    }

    /// Give it what it wants, until that's nothing. `skip` is for tiles to leave out.
    fn load(
        &self, visual: &Arc<Mutex<impl Visual>>, loader: &TileLoader, camera: &Camera, levels: &[LodLevelConfig],
        volume: &Volume, map: impl Fn(u32) -> u32, skip: impl Fn(&TileKey) -> bool,
    ) {
        for _ in 0..500 {
            self.prepare(visual, camera);
            let wanted: Vec<TileKey> = loader.wanted().into_iter()
                .map(|(lod_level, t, z, y, x, _)| TileKey { lod_level, t, z, y, x })
                .filter(|key| !skip(key))
                .collect();
            if wanted.is_empty() && loader.pending_count() == 0 { return; }
            for key in wanted {
                let (shape, voxels) = volume.tile(key, &levels[key.lod_level], &map);
                loader.push_u32(key, shape, voxels.into()).unwrap();
            }
        }
        panic!("it keeps asking for tiles");
    }

    fn draw(&self, visual: &Arc<Mutex<impl Visual + 'static>>, camera: &Camera) -> Vec<[u8; 4]> {
        let mut scene = Scene::new();
        scene.add(visual.clone());
        self.r.update_camera(camera);
        self.r.device().push_error_scope(wgpu::ErrorFilter::Validation);
        scene.prepare(self.r.device(), self.r.queue(), &CameraInfo::new(camera, PIXELS, PIXELS));
        self.r.render(&scene, &self.canvas.create_view(&Default::default()), &self.depth, wgpu::Color::TRANSPARENT);
        let error = pollster::block_on(self.r.device().pop_error_scope());
        assert!(error.is_none(), "{error:?}");
        pixels(&self.r, &self.canvas)
    }

    /// Compare a volume that shows IDs with what should be there. A few pixels at edges may be
    /// off, from rounding.
    fn check(
        &self, visual: &Arc<Mutex<LabelVolume>>, camera: &Camera, volume: &Volume, map: &dyn Fn(u32) -> u32,
        shown: &dyn Fn(u32) -> bool, what: &str,
    ) {
        let drawn = self.draw(visual, camera);
        let inverse = camera.view_projection_matrix().as_dmat4().inverse();
        let (mut wrong, mut hits) = (0, 0);
        for (i, &[r, g, b, _]) in drawn.iter().enumerate() {
            let at = [i as u32 % PIXELS, i as u32 / PIXELS].map(|v| (v as f64 + 0.5) / PIXELS as f64 * 2.0 - 1.0);
            let [near, far] = [0.0, 1.0].map(|z| inverse.project_point3(DVec3::new(at[0], -at[1], z)));
            let origin =
                if camera.projection_mode == ProjectionMode::Perspective { camera.position.as_dvec3() } else { near };
            let label = map(volume.trace(origin, (far - near).normalize(), shown));
            hits += (label != 0) as usize;
            wrong += (r as u32 | (g as u32) << 8 | (b as u32) << 16 != label & 0xffffff) as usize;
        }
        assert!(hits > drawn.len() / 50, "{what}: nothing to see");
        assert!(wrong <= drawn.len() / 2000, "{what}: {wrong} of {} pixels are wrong", drawn.len());
    }
}

fn label_volume(stage: &Stage, levels: &[LodLevelConfig], max_bytes: u64) -> (Arc<Mutex<LabelVolume>>, TileLoader) {
    let mut volume = LabelVolume::new(&stage.r, levels.to_vec(), max_bytes);
    volume.set_debug(Some(LabelDebug::Ids));
    let loader = volume.loader();
    (Arc::new(Mutex::new(volume)), loader)
}

const AS_IS: fn(u32) -> u32 = |label| label;
const NOT_0: fn(u32) -> bool = |label| label != 0;

#[test]
fn surfaces_are_exact_for_all_tiles_and_levels() {
    let Some(stage) = Stage::new() else { return };
    let volume = Volume::new(1, 60);
    // Of whole blocks, not of those, longer along some axes, and flat.
    for (count, tile) in [(1, (32, 32, 32)), (3, (16, 16, 16)), (1, (18, 25, 31)), (2, (8, 64, 16)), (1, (1, 40, 48))] {
        let levels = levels(count, tile);
        for (view, camera) in cameras() {
            let (visual, loader) = label_volume(&stage, &levels, 1 << 24);
            // Some tiles never arrive in the finer levels, so rays go from level to level.
            let skip = |key: &TileKey| key.lod_level + 1 < levels.len() && (key.x + key.y * 3 + key.z) % 3 == 0;
            stage.load(&visual, &loader, &camera, &levels, &volume, AS_IS, skip);
            stage.check(&visual, &camera, &volume, &AS_IS, &NOT_0, &format!("{tile:?}, {count} levels, {view}"));
            visual.lock().unwrap().set_debug(None);
            assert!(stage.draw(&visual, &camera).iter().any(|pixel| pixel[3] == 255));
        }
    }
}

#[test]
fn large_ids_are_exact() {
    let Some(stage) = Stage::new() else { return };
    let (volume, levels) = (Volume::new(2, 40), levels(1, (32, 32, 32)));
    let map = |label: u32| if label == 0 { 0 } else { 0xfff0_0000 + label * 1021 };
    let (visual, loader) = label_volume(&stage, &levels, 1 << 24);
    let (view, camera) = cameras().swap_remove(0);
    stage.load(&visual, &loader, &camera, &levels, &volume, map, |_| false);
    stage.check(&visual, &camera, &volume, &map, &NOT_0, view);
}

#[test]
fn hiding_and_showing_labels_works_right_away() {
    let Some(stage) = Stage::new() else { return };
    let (volume, levels) = (Volume::new(3, 120), levels(1, (16, 16, 16)));
    let (view, camera) = cameras().swap_remove(0);
    let (visual, loader) = label_volume(&stage, &levels, 1 << 24);
    visual.lock().unwrap().set_max_tiles_per_frame(1000);
    stage.load(&visual, &loader, &camera, &levels, &volume, AS_IS, |_| false);
    let sets: [&dyn Fn(u32) -> bool; 6] = [
        &|label| label % 5 == 1,
        &|label| label % 5 == 2,
        &|label| label != 0,
        &|label| label == 7 || label == 8,
        // 0 needn't be background.
        &|label| label % 7 == 0,
        &|label| label > 20,
    ];
    for (i, shown) in sets.into_iter().enumerate() {
        visual.lock().unwrap().set_label_table(&table(41, shown));
        // In the first frame,
        stage.check(&visual, &camera, &volume, &AS_IS, shown, &format!("set {i}, {view}"));
        // and when all tiles are compressed again.
        for _ in 0..200 {
            stage.prepare(&visual, &camera);
            if loader.pending_count() == 0 { break; }
        }
        assert_eq!(loader.pending_count(), 0);
        assert_eq!(loader.wanted().len(), 0, "nothing has to be loaded for that");
        stage.check(&visual, &camera, &volume, &AS_IS, shown, &format!("set {i} later, {view}"));
    }
}

#[test]
fn new_tiles_replace_others_when_memory_is_short() {
    let Some(stage) = Stage::new() else { return };
    // Many small boxes, so that most tiles take a few KB.
    let (volume, levels) = (Volume::new(4, 900), levels(3, (16, 16, 16)));
    let mut near = cameras().swap_remove(3).1;
    near.fov_y = 0.5;
    // The coarsest level is always there, so that's the least it takes.
    let (visual, loader) = label_volume(&stage, &levels[2..], 1 << 24);
    let mut far = cameras().swap_remove(0).1;
    far.position = far.target + (far.position - far.target) * 3.0;
    stage.load(&visual, &loader, &far, &levels[2..], &volume, AS_IS, |_| false);
    let coarsest = visual.lock().unwrap().tile_bytes();
    assert!(coarsest > 0);

    // It has to choose coarser levels now and then, but always settles, and what's there is right.
    for times in [2, 4] {
        let max_bytes = coarsest * times;
        let (visual, loader) = label_volume(&stage, &levels, max_bytes);
        let mut random = Random(5);
        for i in 0..12 {
            let mut camera = near.clone();
            camera.position += Vec3::new(random.below(60) as f32, random.below(40) as f32, random.below(50) as f32) - 25.0;
            stage.load(&visual, &loader, &camera, &levels, &volume, AS_IS, |_| false);
            let bytes = visual.lock().unwrap().tile_bytes();
            assert!(bytes > 0 && bytes <= max_bytes);
            stage.check(&visual, &camera, &volume, &AS_IS, &NOT_0, &format!("{times} times the coarsest level, view {i}"));
        }
    }
}

#[test]
fn timepoints_with_the_same_tiles_do_not_mix() {
    let Some(stage) = Stage::new() else { return };
    let levels = levels(1, (32, 32, 32));
    // Two are the same, and one is empty: its tiles take no memory.
    let volumes = [Volume::new(6, 30), Volume::new(6, 30), Volume::new(7, 0), Volume::new(8, 30)];
    let (view, camera) = cameras().swap_remove(0);
    let (visual, loader) = label_volume(&stage, &levels, 1 << 24);
    for t in [0, 1, 0, 3, 2, 3, 1, 0] {
        visual.lock().unwrap().set_desired_timepoint(t);
        stage.load(&visual, &loader, &camera, &levels, &volumes[t as usize], AS_IS, |_| false);
        if t == 2 {
            assert!(stage.draw(&visual, &camera).iter().all(|pixel| *pixel == [0; 4]));
        } else {
            stage.check(&visual, &camera, &volumes[t as usize], &AS_IS, &NOT_0, &format!("time {t}, {view}"));
        }
    }
}

#[test]
fn slices_are_exact() {
    let Some(stage) = Stage::new() else { return };
    let volume = Volume::new(9, 80);
    let shown = |label: u32| label % 4 != 0;
    for (count, tile) in [(1, (32, 32, 32)), (3, (16, 16, 16)), (1, (18, 25, 31)), (1, (1, 40, 48))] {
        let levels = levels(count, tile);
        let mut labels = Labels::new(&stage.r, levels.clone(), 1 << 24);
        labels.set_label_table(&table(41, &shown));
        labels.set_display_colors(true);
        let loader = labels.loader();
        let visual = Arc::new(Mutex::new(labels));
        // 1.5 pixels to a voxel, so that none is at an edge.
        for (plane, normal, up) in [
            (SlicePlane::xy(20.5), Vec3::Z, Vec3::Y),
            (SlicePlane::xz(41.25), Vec3::Y, Vec3::X),
            (SlicePlane::yz(63.75), Vec3::X, Vec3::Y),
        ] {
            visual.lock().unwrap().set_slice_plane(plane);
            let mut camera = Camera::new(1.0);
            camera.target = Vec3::from(SIZE.map(|n| n as f32 / 2.0)) * (Vec3::ONE - normal)
                + Vec3::from(plane.position) + Vec3::splat(0.17) * (Vec3::ONE - normal);
            camera.position = camera.target + normal * 100.0;
            camera.up = up;
            (camera.near, camera.far) = (1.0, 200.0);
            camera.projection_mode = ProjectionMode::Orthographic;
            camera.ortho_height = 128.0;
            let skip = |key: &TileKey| key.lod_level + 1 < levels.len() && (key.x + key.y + key.z) % 3 == 0;
            stage.load(&visual, &loader, &camera, &levels, &volume, AS_IS, skip);
            let drawn = stage.draw(&visual, &camera);
            let inverse = camera.view_projection_matrix().as_dmat4().inverse();
            let (mut wrong, mut hits) = (0, 0);
            for (i, &pixel) in drawn.iter().enumerate() {
                let at = [i as u32 % PIXELS, i as u32 / PIXELS].map(|v| (v as f64 + 0.5) / PIXELS as f64 * 2.0 - 1.0);
                let point = inverse.project_point3(DVec3::new(at[0], -at[1], 0.0)).as_vec3();
                let point = (point * (Vec3::ONE - normal) + Vec3::from(plane.position)).floor();
                let is_in = point.cmpge(Vec3::ZERO).all() && point.cmplt(Vec3::from(SIZE.map(|n| n as f32))).all();
                let label = if is_in { volume.0[Volume::index(point.to_array().map(|v| v as u32))] } else { 0 };
                let expected = if shown(label) { [label as u8, 0, 0, 255] } else { [0; 4] };
                hits += shown(label) as usize;
                wrong += (pixel != expected) as usize;
            }
            assert!(hits > drawn.len() / 50);
            assert!(wrong <= drawn.len() / 2000, "{tile:?}, {normal}: {wrong} of {} are wrong", drawn.len());
        }
    }
}
