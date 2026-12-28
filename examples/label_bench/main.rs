//! How fast labels are drawn and how much memory they take, and whether it's the right ones.
//! There's no window.
//!
//!     cargo run --release --example label_bench -- cells_512x512x512.u32 [--only N] [--levels N] [--out DIR]
//!
//! The file has raw little-endian u32 labels, x varying the fastest, with its size as x, y, z
//! in its name. `--only N` hides all but the N largest labels. With `--levels N`, it's also
//! drawn with N levels of detail, each half as fine as the last.

use std::sync::{Arc, Mutex};
use std::time::Instant;

use bovista::prelude::*;
use bovista::visual::CameraInfo;
use bovista::visuals::gpu_structs::TileKey;
use bovista::{
    AtlasOptions, Camera, Image, LabelDebug, LabelVolume, LodLevelConfig, ProjectionMode, Renderer, Scene, SlicePlane,
};
use glam::{DVec3, Vec3};
use wgpu::TextureFormat::{R32Float, Rgba8Unorm};

const CANVAS: (u32, u32) = (1920, 1080);
/// Frames in flight at once, so that the GPU doesn't clock down in between.
const FRAMES: u32 = 12;
const ROUNDS: usize = 7;

struct Labels {
    data: Vec<u32>,
    size: [u32; 3],
    /// Whether each label is shown.
    shown: Vec<bool>,
}

impl Labels {
    fn read(path: &str, only: Option<usize>) -> Self {
        let bytes = std::fs::read(path).expect("can't read the labels");
        let size: Vec<u32> = path
            .rsplit('/').next().unwrap()
            .split(['_', '.'])
            .find_map(|part| part.split('x').map(|n| n.parse().ok()).collect::<Option<Vec<u32>>>().filter(|s| s.len() == 3))
            .expect("the file name has no size");
        let data: Vec<u32> = bytes.chunks_exact(4).map(|b| u32::from_le_bytes(b.try_into().unwrap())).collect();
        assert_eq!(data.len(), size.iter().map(|&n| n as usize).product::<usize>());
        let mut counts = vec![0usize; *data.iter().max().unwrap() as usize + 1];
        for &label in &data { counts[label as usize] += 1; }
        let mut by_count: Vec<usize> = (1..counts.len()).collect();
        by_count.sort_by_key(|&label| std::cmp::Reverse(counts[label]));
        let mut shown = vec![false; counts.len()];
        for &label in by_count.iter().take(only.unwrap_or(usize::MAX)) { shown[label] = true; }
        Self { data, size: size.try_into().unwrap(), shown }
    }

    fn at(&self, [x, y, z]: [i64; 3]) -> u32 {
        let [sx, sy, _] = self.size.map(|n| n as i64);
        self.data[(x + sx * (y + sy * z)) as usize]
    }

    /// The first shown label on a ray, one voxel at a time.
    fn trace(&self, origin: DVec3, direction: DVec3) -> u32 {
        let size = self.size.map(|n| n as f64);
        let (o, d) = (origin.to_array(), direction.to_array());
        let mut t = 0f64;
        let mut end = f64::INFINITY;
        for i in 0..3 {
            let (a, b) = (-o[i] / d[i], (size[i] - o[i]) / d[i]);
            t = t.max(a.min(b));
            end = end.min(a.max(b));
        }
        if t >= end { return 0; }
        let mut voxel: [i64; 3] = std::array::from_fn(|i| ((o[i] + d[i] * t).floor()).clamp(0.0, size[i] - 1.0) as i64);
        loop {
            let label = self.at(voxel);
            if self.shown[label as usize] { return label; }
            let exits: [f64; 3] = std::array::from_fn(|i| (voxel[i] as f64 + (d[i] > 0.0) as u8 as f64 - o[i]) / d[i]);
            let axis = (0..3).min_by(|&a, &b| exits[a].total_cmp(&exits[b])).unwrap();
            voxel[axis] += if d[axis] > 0.0 { 1 } else { -1 };
            if voxel[axis] < 0 || voxel[axis] >= self.size[axis] as i64 { return 0; }
        }
    }

    fn table(&self) -> Vec<u8> {
        (0..self.shown.len())
            .flat_map(|label| {
                let hue = |shift: f32| {
                    let turn = (label as f32 * 0.618_034).fract() + shift;
                    (150.0 + 105.0 * (turn * std::f32::consts::TAU).cos()) as u8
                };
                [hue(0.0), hue(1.0 / 3.0), hue(2.0 / 3.0), 255 * self.shown[label] as u8]
            })
            .collect()
    }
}

fn views(size: [u32; 3]) -> Vec<(&'static str, Camera)> {
    let extent = Vec3::from(size.map(|n| n as f32));
    let longest = extent.max_element();
    let look = |direction: Vec3, distance: f32, target: Vec3, ortho: Option<f32>| {
        let mut camera = Camera::new(CANVAS.0 as f32 / CANVAS.1 as f32);
        camera.target = target * extent;
        camera.position = camera.target + direction.normalize() * distance * longest;
        (camera.near, camera.far) = (longest * 0.001, longest * 6.0);
        if let Some(height) = ortho {
            camera.projection_mode = ProjectionMode::Orthographic;
            camera.ortho_height = height * longest;
        }
        camera
    };
    let middle = Vec3::splat(0.5);
    let close = (0.65 * extent.z / longest).max(0.45);
    vec![
        ("overview", look(Vec3::new(0.5, 0.6, 1.0), 1.7, middle, None)),
        ("facing", look(Vec3::new(0.001, 0.002, 1.0), 2.0, middle, Some(0.8))),
        ("edge-on", look(Vec3::new(1.0, 0.15, 0.1), 1.5, middle, None)),
        ("close", look(Vec3::new(0.4, 0.5, 1.0), close, middle, None)),
    ]
}

struct Gpu {
    renderer: Renderer,
    color: wgpu::Texture,
    depth: wgpu::TextureView,
}

impl Gpu {
    fn new() -> Self {
        let instance = wgpu::Instance::default();
        let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .unwrap();
        println!("{} ({:?})", adapter.get_info().name, adapter.get_info().backend);
        let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
            required_features: adapter.features() & bovista::visuals::OPTIONAL_FEATURES,
            required_limits: wgpu::Limits { max_buffer_size: adapter.limits().max_buffer_size, ..Default::default() },
            ..Default::default()
        }))
        .unwrap();
        let renderer = pollster::block_on(Renderer::new(device, queue, Rgba8Unorm));
        let color = renderer.device().create_texture(&wgpu::TextureDescriptor {
            label: None,
            size: wgpu::Extent3d { width: CANVAS.0, height: CANVAS.1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: Rgba8Unorm,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let depth = renderer.create_depth_texture(CANVAS.0, CANVAS.1);
        Self { renderer, color, depth }
    }

    fn wait(&self) { self.renderer.device().poll(wgpu::PollType::Wait).unwrap(); }

    /// Milliseconds per frame.
    fn draw(&self, scene: &mut Scene, camera: &Camera, frames: u32) -> f64 {
        let r = &self.renderer;
        r.update_camera(camera);
        scene.prepare(r.device(), r.queue(), &CameraInfo::new(camera, CANVAS.0, CANVAS.1));
        let view = self.color.create_view(&Default::default());
        self.wait();
        let start = Instant::now();
        for _ in 0..frames { r.render(scene, &view, &self.depth, wgpu::Color::TRANSPARENT); }
        self.wait();
        start.elapsed().as_secs_f64() * 1e3 / frames as f64
    }

    fn pixels(&self, scene: &mut Scene, camera: &Camera) -> Vec<[u8; 4]> {
        self.draw(scene, camera, 1);
        let (device, queue) = (self.renderer.device(), self.renderer.queue());
        let row = CANVAS.0 * 4; // a multiple of 256
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: (row * CANVAS.1) as u64,
            usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        let mut encoder = device.create_command_encoder(&Default::default());
        encoder.copy_texture_to_buffer(
            self.color.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer: &buffer,
                layout: wgpu::TexelCopyBufferLayout { offset: 0, bytes_per_row: Some(row), rows_per_image: None },
            },
            self.color.size(),
        );
        queue.submit([encoder.finish()]);
        buffer.slice(..).map_async(wgpu::MapMode::Read, |result| result.unwrap());
        self.wait();
        let pixels = bytemuck::cast_slice(&buffer.slice(..).get_mapped_range()).to_vec();
        pixels
    }
}

/// Levels that are each half as fine as the last, with their voxels.
fn pyramid(labels: &Labels, count: u32, tile: u32) -> (Vec<LodLevelConfig>, Vec<Vec<u32>>) {
    let [x, y, z] = labels.size;
    (0..count)
        .map(|level| {
            let scale = 1 << level;
            let size = [x, y, z].map(|n| n.div_ceil(scale));
            let config = LodLevelConfig {
                volume_size: (size[2], size[1], size[0]),
                tile_size: (tile, tile, tile),
                voxel_size: (scale as f32, scale as f32, scale as f32),
                scale_factor: scale as f32,
                translation: (0.0, 0.0, 0.0),
            };
            let voxels = if level == 0 { Vec::new() } else {
                (0..size.iter().product::<u32>())
                    .map(|i| labels.at([i % size[0], i / size[0] % size[1], i / size[0] / size[1]].map(|i| (i * scale) as i64)))
                    .collect()
            };
            (config, voxels)
        })
        .unzip()
}

/// Give a visual all that it wants from here. Returns how long making the tiles took, and
/// frames.
fn load<T: Tiled>(
    gpu: &Gpu, visual: &mut T, camera: &CameraInfo, labels: &Labels, levels: &[LodLevelConfig], coarse: &[Vec<u32>],
    push: impl Fn(&bovista::TileLoader, TileKey, [u32; 3], &[u32]),
) -> (f64, f64) {
    let loader = visual.loader();
    let (mut pushing, mut preparing) = (0.0, 0.0);
    loop {
        let start = Instant::now();
        visual.prepare(gpu.renderer.device(), gpu.renderer.queue(), camera);
        preparing += start.elapsed().as_secs_f64();
        gpu.renderer.queue().submit([]);
        let wanted = loader.wanted();
        if wanted.is_empty() && loader.pending_count() == 0 { return (pushing, preparing); }
        for (lod_level, t, tz, ty, tx, _) in wanted {
            let level = &levels[lod_level];
            let data = if lod_level == 0 { &labels.data } else { &coarse[lod_level] };
            let (size, tile) = (level.volume_size, level.tile_size.0);
            let low = [tz, ty, tx].map(|i| i * tile);
            let shape = [size.0 - low[0], size.1 - low[1], size.2 - low[2]].map(|n| n.min(tile));
            let mut voxels = Vec::with_capacity(shape.iter().product::<u32>() as usize);
            for z in low[0]..low[0] + shape[0] {
                for y in low[1]..low[1] + shape[1] {
                    let start = low[2] as usize + size.2 as usize * (y as usize + size.1 as usize * z as usize);
                    voxels.extend_from_slice(&data[start..start + shape[2] as usize]);
                }
            }
            let start = Instant::now();
            push(&loader, TileKey { lod_level, t, z: tz, y: ty, x: tx }, shape, &voxels);
            pushing += start.elapsed().as_secs_f64();
        }
    }
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn save(path: &str, pixels: &[[u8; 4]]) {
    let mut out = format!("P6 {} {} 255\n", CANVAS.0, CANVAS.1).into_bytes();
    out.extend(pixels.iter().flat_map(|p| [p[0], p[1], p[2]]));
    std::fs::write(path, out).unwrap();
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let option = |name: &str| args.iter().position(|a| a == name).map(|i| args[i + 1].clone());
    let only = option("--only").map(|n| n.parse().unwrap());
    let labels = Labels::read(&args[0], only);
    let megabytes = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    println!("{} — {:?} voxels, {} labels, {} shown", args[0], labels.size, labels.shown.len() - 1,
        labels.shown.iter().filter(|&&s| s).count());

    let gpu = Gpu::new();
    let mut scenes: Vec<(String, Scene, Arc<Mutex<LabelVolume>>)> = Vec::new();
    let mut add = |name: String, tile: u32, count: u32| {
        let (levels, coarse) = pyramid(&labels, count, tile);
        let mut volume = LabelVolume::new(&gpu.renderer, levels.clone(), 2 << 30);
        volume.set_max_tiles_per_frame(256);
        // From far away, all tiles are in view. With levels, that's for the first view.
        let mut camera = views(labels.size).remove(1).1;
        camera.ortho_height *= 4.0;
        let camera = if count == 1 { CameraInfo::new(&camera, 65536, 65536) } else {
            CameraInfo::new(&views(labels.size)[0].1, CANVAS.0, CANVAS.1)
        };
        let (pushing, preparing) = load(&gpu, &mut volume, &camera, &labels, &levels, &coarse, |loader, key, shape, voxels| {
            loader.push_u32(key, shape, voxels.into()).unwrap()
        });
        println!("  {name}: {} tiles, {:.2} MiB; compressed in {:.0} ms, uploaded in {:.0} ms", volume.get_stats().0,
            megabytes(volume.tile_bytes()), pushing * 1e3, preparing * 1e3);

        let loader = volume.loader();
        volume.set_label_table(&labels.table());
        let (mut frames, mut longest) = (0, 0f64);
        let start = Instant::now();
        while frames == 0 || loader.pending_count() > 0 {
            let start = Instant::now();
            volume.prepare(gpu.renderer.device(), gpu.renderer.queue(), &camera);
            longest = longest.max(start.elapsed().as_secs_f64() * 1e3);
            gpu.renderer.queue().submit([]);
            frames += 1;
        }
        println!("    hiding labels: {:.0} ms in {frames} frames of up to {longest:.1} ms", start.elapsed().as_secs_f64() * 1e3);
        let volume = Arc::new(Mutex::new(volume));
        let mut scene = Scene::new();
        scene.add(volume.clone());
        scenes.push((name, scene, volume));
    };
    add("64³ tiles".into(), 64, 1);
    add("128³ tiles".into(), 128, 1);
    if let Some(levels) = option("--levels") { add(format!("64³, {levels} levels"), 64, levels.parse().unwrap()); }

    for (view, camera) in views(labels.size) {
        println!("\n  {view}");
        let mut times = vec![Vec::new(); scenes.len()];
        for round in 0..=ROUNDS {
            for (i, (_, scene, _)) in scenes.iter_mut().enumerate() {
                let time = gpu.draw(scene, &camera, FRAMES);
                // The first is to warm up.
                if round > 0 { times[i].push(time); }
            }
        }

        // What should be there, at every fourth pixel of every fourth row.
        let inverse = camera.view_projection_matrix().as_dmat4().inverse();
        let expected: Vec<(usize, u32)> = (2..CANVAS.1).step_by(4)
            .flat_map(|y| (2..CANVAS.0).step_by(4).map(move |x| (x, y)))
            .map(|(x, y)| {
                let ndc = |z: f64| DVec3::new(
                    (x as f64 + 0.5) / CANVAS.0 as f64 * 2.0 - 1.0,
                    1.0 - (y as f64 + 0.5) / CANVAS.1 as f64 * 2.0, z);
                let near = inverse.project_point3(ndc(0.0));
                let far = inverse.project_point3(ndc(1.0));
                // The shader starts at the camera, not at the near plane.
                let origin = if camera.projection_mode == ProjectionMode::Perspective { camera.position.as_dvec3() } else { near };
                ((y * CANVAS.0 + x) as usize, labels.trace(origin, (far - near).normalize()))
            })
            .collect();
        let hits = expected.iter().filter(|(_, label)| *label != 0).count();
        println!("    {:.1}% of pixels show a label", hits as f64 * 100.0 / expected.len() as f64);

        for (i, (name, scene, volume)) in scenes.iter_mut().enumerate() {
            let shaded = gpu.pixels(scene, &camera);
            if let Some(dir) = option("--out") {
                if name == "64³ tiles" {
                    save(&format!("{dir}/{view}.ppm"), &shaded);
                }
            }
            let covers = expected.iter().filter(|&&(at, label)| (shaded[at][3] != 0) != (label != 0)).count();
            let line = format!("    {name:<20} {:7.2} ms   wrong coverage {:5.3}%", median(times[i].clone()),
                covers as f64 * 100.0 / expected.len() as f64);
            {
                volume.lock().unwrap().set_debug(Some(LabelDebug::Ids));
                let without_normals = median((0..5).map(|_| gpu.draw(scene, &camera, FRAMES)).collect());
                let ids = gpu.pixels(scene, &camera);
                let wrong = expected.iter().filter(|&&(at, label)| {
                    let [r, g, b, _] = ids[at].map(|v| v as u32);
                    (r | g << 8 | b << 16) != label
                }).count();
                volume.lock().unwrap().set_debug(Some(LabelDebug::Lookups));
                let lookups = gpu.pixels(scene, &camera);
                let counts: Vec<f64> = lookups.iter().filter(|p| p[3] != 0).map(|p| p[0] as f64 + 256.0 * p[1] as f64).collect();
                volume.lock().unwrap().set_debug(None);
                println!("{line}");
                println!("      wrong label {:5.3}%   without normals {without_normals:5.2} ms   lookups/ray: mean {:.1}, max {:.0}",
                    wrong as f64 * 100.0 / expected.len() as f64,
                    counts.iter().sum::<f64>() / counts.len().max(1) as f64, counts.iter().copied().fold(0.0, f64::max));
            }
        }
    }
    slices(&gpu, &labels);
}

/// Slices of labels, and of the same voxels as an image, which aren't compressed.
fn slices(gpu: &Gpu, labels: &Labels) {
    let (levels, _) = pyramid(labels, 1, 64);
    let middle = Vec3::from(labels.size.map(|n| n as f32 / 2.0));
    println!("\n  slices of 64³ tiles");
    for (name, normal, up) in [("across z", Vec3::Z, Vec3::Y), ("across x", Vec3::X, Vec3::Y), ("oblique", Vec3::new(0.5, 0.4, 0.7), Vec3::Y)] {
        let mut camera = Camera::new(CANVAS.0 as f32 / CANVAS.1 as f32);
        (camera.target, camera.position, camera.up) = (middle, middle + normal.normalize() * 3000.0, up);
        (camera.near, camera.far) = (1.0, 10000.0);
        camera.projection_mode = ProjectionMode::Orthographic;
        camera.ortho_height = labels.size[1] as f32 * 0.5; // fills the canvas, mostly
        let info = CameraInfo::new(&camera, CANVAS.0, CANVAS.1);
        let plane = SlicePlane::new(middle.into(), normal.into());

        let mut image = Image::new(&gpu.renderer, levels.clone(), AtlasOptions { max_tiles: 1024, count: 1, format: R32Float });
        image.set_slice_plane(plane);
        image.set_max_tiles_per_frame(256);
        load(gpu, &mut image, &info, labels, &levels, &[], |loader, key, shape, voxels| {
            loader.push_f32(key, shape, &voxels.iter().map(|&v| v as f32).collect::<Vec<_>>()).unwrap()
        });
        let tiles = image.get_stats().0;
        let mut slice = bovista::Labels::new(&gpu.renderer, levels.clone(), 2 << 30);
        slice.set_slice_plane(plane);
        slice.set_max_tiles_per_frame(256);
        slice.set_label_table(&labels.table());
        load(gpu, &mut slice, &info, labels, &levels, &[], |loader, key, shape, voxels| {
            loader.push_u32(key, shape, voxels.into()).unwrap()
        });
        let bytes = slice.tile_bytes() as f64 / (1 << 20) as f64;
        let time = |visual: Arc<Mutex<dyn Visual>>| {
            let mut scene = Scene::new();
            scene.add(visual);
            median((0..ROUNDS).map(|_| gpu.draw(&mut scene, &camera, FRAMES)).collect())
        };
        println!("    {name:<10} image {:.2} ms, {tiles} MiB   labels {:.2} ms, {bytes:.2} MiB",
            time(Arc::new(Mutex::new(image))), time(Arc::new(Mutex::new(slice))));
    }
}
