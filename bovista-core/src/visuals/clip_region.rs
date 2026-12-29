//! Convex shapes to keep images and volumes inside of.

use crate::visual::{CameraInfo, Transform};
use crate::visuals::tiled::{uniform_buffer, UNIFORM_BINDING};
use glam::{DVec3, Mat4, Quat, Vec3, Vec4};
use std::collections::HashMap;
use std::sync::Arc;

/// A closed convex shape in world space. [`Styled::set_clip_region`] hides what's outside of
/// it: a box crops, a slab is a thick slice at any angle, a sphere shows what's around a
/// point, and a mesh can be anything else.
///
/// Clones share their data, so one region can cut any number of visuals. How many faces it
/// has makes next to no difference to how long those take to draw.
///
/// [`Styled::set_clip_region`]: crate::Styled::set_clip_region
#[derive(Clone, Debug)]
pub struct ClipRegion(Arc<Shape>);

#[derive(Debug)]
struct Shape {
    positions: Vec<[f32; 3]>,
    /// Counterclockwise from outside.
    triangles: Vec<[u32; 3]>,
    /// Of the faces, visible where `dot(xyz, p) + w >= 0`.
    planes: Vec<Vec4>,
    /// Few planes, with all of the shape on their visible side.
    bounds: Vec<Vec4>,
}

/// With more faces than this, [`Shape::bounds`] are planes in fixed directions instead.
/// geometry.wgsl has this too.
pub(crate) const MAX_BOUNDS: usize = 32;

impl ClipRegion {
    /// The inside of a closed convex mesh: three vertices, by index, for each triangle. They
    /// can be in any order, but triangles have to share the vertices where they meet. It's an
    /// error if the mesh has holes or dents, or no inside.
    pub fn mesh(positions: Vec<[f32; 3]>, triangles: Vec<[u32; 3]>) -> Result<Self, String> {
        if positions.iter().flatten().any(|x| !x.is_finite()) {
            return Err("the vertices of a clip region must be finite".into());
        }
        if triangles.iter().flatten().any(|&i| i as usize >= positions.len()) {
            return Err(format!("a clip region has {} vertices, but its triangles have others", positions.len()));
        }

        let mut edges: HashMap<[u32; 2], u32> = HashMap::new();
        for &[a, b, c] in &triangles {
            for [from, to] in [[a, b], [b, c], [c, a]] {
                *edges.entry([from.min(to), from.max(to)]).or_default() += 1;
            }
        }
        if edges.is_empty() || edges.values().any(|&count| count != 2) {
            return Err("the mesh of a clip region must be closed, with vertices shared between its triangles".into());
        }

        let points: Vec<DVec3> = positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let center = points.iter().sum::<DVec3>() / points.len() as f64;
        let size = points.iter().map(|p| p.distance(center)).fold(0.0, f64::max);
        let farthest = points.iter().map(|p| p.abs().max_element()).fold(0.0, f64::max);
        let mut shape = Shape { positions, triangles: vec![], planes: vec![], bounds: vec![] };
        let mut has_inside = false;
        for [a, b, c] in triangles {
            let corners = [a, b, c].map(|i| points[i as usize]);
            let [ab, bc, ca] = [corners[1] - corners[0], corners[2] - corners[1], corners[0] - corners[2]];
            let cross = ab.cross(-ca);
            // Triangles without a surface can be there to close the mesh. They cover no pixels.
            let Some(mut outward) = cross.try_normalize() else { continue };
            let is_inward = outward.dot(center - corners[0]) > 0.0;
            if is_inward { outward = -outward; }
            has_inside |= outward.dot(corners[0] - center) > 1e-9 * size;

            // Rounding of the vertices turns a narrow triangle more than a wide one.
            let height = cross.length() / ab.length().max(bc.length()).max(ca.length());
            let tolerance = size * (1e-4 + 4e-7 * farthest / height);
            let reach = shape.reach(outward);
            if reach > outward.dot(corners[0]) + tolerance {
                return Err("the mesh of a clip region must be convex".into());
            }
            shape.triangles.push(if is_inward { [a, c, b] } else { [a, b, c] });
            shape.planes.push((-outward).extend(reach).as_vec4());
        }
        if !has_inside {
            return Err("a clip region must have an inside".into());
        }

        shape.bounds = if shape.planes.len() <= MAX_BOUNDS {
            shape.planes.clone()
        } else {
            // Those of a cube's faces, edges and corners.
            (0..27)
                .map(|i| DVec3::new((i % 3) as f64, (i / 3 % 3) as f64, (i / 9) as f64) - 1.0)
                .filter(|&direction| direction != DVec3::ZERO)
                .map(|direction| (-direction).extend(shape.reach(direction)).as_vec4())
                .collect()
        };
        Ok(Self(Arc::new(shape)))
    }

    /// A box along the axes, between two opposite corners.
    pub fn cuboid(min: [f32; 3], max: [f32; 3]) -> Result<Self, String> {
        let (min, max) = (Vec3::from(min), Vec3::from(max));
        if !min.cmplt(max).all() {
            return Err(format!("min must be less than max along each axis, not {min} and {max}"));
        }
        Self::from_corners(|corner| min + corner * (max - min))
    }

    /// What's within half of `thickness` from a plane, as far as half of `width` from
    /// `position` in the directions along it. The width has to be some multiple of the size of
    /// the data to not cut it there too. A much larger one is less precise.
    pub fn slab(position: [f32; 3], normal: [f32; 3], thickness: f32, width: f32) -> Result<Self, String> {
        let normal = Vec3::from(normal).try_normalize().ok_or("the normal must have a direction")?;
        if !(thickness > 0.0 && width > 0.0) {
            return Err(format!("the thickness and width must be more than 0, not {thickness} and {width}"));
        }
        let rotation = Quat::from_rotation_arc(Vec3::Z, normal);
        let size = Vec3::new(width, width, thickness);
        Self::from_corners(|corner| Vec3::from(position) + rotation * ((corner - 0.5) * size))
    }

    /// A sphere, made of enough triangles to look like one.
    pub fn sphere(center: [f32; 3], radius: f32) -> Result<Self, String> {
        const AROUND: u32 = 64;
        const RINGS: u32 = AROUND / 2;
        if radius.is_nan() || radius <= 0.0 {
            return Err(format!("the radius must be more than 0, not {radius}"));
        }
        // The poles, and the rings between them.
        let mut directions = vec![Vec3::Y, Vec3::NEG_Y];
        for ring in 1..RINGS {
            let (sin, cos) = (std::f32::consts::PI * ring as f32 / RINGS as f32).sin_cos();
            directions.extend((0..AROUND).map(|k| {
                let (z, x) = (std::f32::consts::TAU * k as f32 / AROUND as f32).sin_cos();
                Vec3::new(sin * x, cos, sin * z)
            }));
        }
        let at = |ring: u32, k: u32| 2 + (ring - 1) * AROUND + k % AROUND;
        let mut triangles = Vec::new();
        for k in 0..AROUND {
            triangles.push([0, at(1, k), at(1, k + 1)]);
            triangles.push([1, at(RINGS - 1, k), at(RINGS - 1, k + 1)]);
            for ring in 1..RINGS - 1 {
                triangles.push([at(ring, k), at(ring + 1, k), at(ring, k + 1)]);
                triangles.push([at(ring, k + 1), at(ring + 1, k), at(ring + 1, k + 1)]);
            }
        }
        let center = Vec3::from(center);
        Self::mesh(directions.into_iter().map(|d| (center + radius * d).into()).collect(), triangles)
    }

    /// A box, given what the corners of a cube from 0 to 1 become.
    fn from_corners(place: impl Fn(Vec3) -> Vec3) -> Result<Self, String> {
        const TRIANGLES: [[u32; 3]; 12] = [
            [0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4],
            [2, 6, 3], [3, 6, 7], [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5],
        ];
        let corners = (0..8u32).map(|i| Vec3::new((i & 1) as f32, (i >> 1 & 1) as f32, (i >> 2) as f32));
        Self::mesh(corners.map(|corner| place(corner).into()).collect(), TRIANGLES.to_vec())
    }

    /// Whether a point in world space is inside.
    pub fn contains(&self, point: [f32; 3]) -> bool {
        let point = Vec3::from(point).extend(1.0);
        self.0.planes.iter().all(|plane| plane.dot(point) >= 0.0)
    }

    /// Planes around the region, at most [`MAX_BOUNDS`]. What's behind any of them is outside.
    pub(crate) fn bounds(&self) -> &[Vec4] {
        &self.0.bounds
    }

    /// Whether all that's in front of the [`Self::bounds`] is inside.
    pub(crate) fn has_exact_bounds(&self) -> bool {
        self.0.planes.len() <= MAX_BOUNDS
    }

    /// The [`Self::bounds`] in the space that `transform` is from.
    pub(crate) fn bounds_before(&self, transform: &Transform) -> Vec<Vec4> {
        let to_local = transform.matrix.transpose();
        self.0.bounds.iter().map(|&plane| to_local * plane).collect()
    }
}

impl Shape {
    /// How far the shape gets in a direction.
    fn reach(&self, direction: DVec3) -> f64 {
        self.positions.iter().map(|&p| direction.dot(Vec3::from(p).as_dvec3())).fold(f64::MIN, f64::max)
    }
}

/// Where the rays of a visual's pixels enter and leave its [`ClipRegion`], as a texture. Each
/// visual has its own, since the size of viewports can differ.
pub(crate) struct ClipSpans {
    /// The one that `gpu` and the texture are for.
    region: Option<ClipRegion>,
    /// A single texel without a region.
    view: wgpu::TextureView,
    gpu: Option<Gpu>,
    /// What the texture was drawn for.
    drawn: Option<(Mat4, [u32; 2])>,
}

/// To draw a region. Only exists while there's one.
struct Gpu {
    vertices: wgpu::Buffer,
    /// All triangles, and then all again the other way around, for when the camera mirrors.
    indices: wgpu::Buffer,
    index_count: u32,
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// For the faces where rays enter, and for those where they leave.
    pipelines: [wgpu::RenderPipeline; 2],
}

/// Two floats, which can be drawn to and read everywhere, though not blended.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// What the texture has where there's no such face. The shaders have this too.
const NOTHING: f64 = -1e30;

impl ClipSpans {
    pub fn new(device: &wgpu::Device) -> Self {
        Self { region: None, view: create_view(device, [1, 1]), gpu: None, drawn: None }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Draw the region, unless the texture has it already. `camera` is that of the world.
    /// Returns whether `view` is another one than before.
    pub fn prepare(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, camera: &CameraInfo, region: Option<&ClipRegion>,
    ) -> bool {
        let is_same = match (&self.region, region) {
            (Some(old), Some(new)) => Arc::ptr_eq(&old.0, &new.0),
            (old, new) => old.is_none() && new.is_none(),
        };
        if !is_same {
            self.region = region.cloned();
            self.gpu = None;
            self.drawn = None;
        }
        let size = match region {
            Some(_) => [camera.viewport_width.max(1), camera.viewport_height.max(1)],
            None => [1, 1],
        };
        let texture = self.view.texture();
        let is_new = [texture.width(), texture.height()] != size;
        if is_new {
            self.view = create_view(device, size);
            self.drawn = None;
        }
        let Some(region) = region else { return is_new };
        if self.drawn == Some((camera.view_proj, size)) {
            return is_new;
        }

        let gpu = self.gpu.get_or_insert_with(|| Gpu::new(device, &region.0));
        queue.write_buffer(&gpu.uniforms, 0, bytemuck::cast_slice(&camera.view_proj.to_cols_array()));
        // As for the box of a volume, see `VolumeCore::prepare`.
        let mirrored = camera.view_proj.as_dmat4().determinant() > 0.0;
        gpu.draw(device, queue, &self.view, mirrored);
        self.drawn = Some((camera.view_proj, size));
        is_new
    }
}

fn create_view(device: &wgpu::Device, [width, height]: [u32; 2]) -> wgpu::TextureView {
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("Clip Region Texture"),
        size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: FORMAT,
        usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        view_formats: &[],
    });
    texture.create_view(&wgpu::TextureViewDescriptor::default())
}

impl Gpu {
    fn new(device: &wgpu::Device, shape: &Shape) -> Self {
        use wgpu::util::DeviceExt;
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Clip Region Vertex Buffer"),
            contents: bytemuck::cast_slice(&shape.positions),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let mirrored = shape.triangles.iter().map(|&[a, b, c]| [a, c, b]);
        let triangles: Vec<[u32; 3]> = shape.triangles.iter().copied().chain(mirrored).collect();
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Clip Region Index Buffer"),
            contents: bytemuck::cast_slice(&triangles),
            usage: wgpu::BufferUsages::INDEX,
        });

        let uniforms = uniform_buffer::<Mat4>(device, "Clip Region Uniform Buffer");
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("Clip Region Bind Group Layout"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: UNIFORM_BINDING,
                count: None,
            }],
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("Clip Region Bind Group"),
            layout: &layout,
            entries: &[wgpu::BindGroupEntry { binding: 0, resource: uniforms.as_entire_binding() }],
        });

        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("Clip Region Shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("../shaders/clip_region.wgsl").into()),
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("Clip Region Pipeline Layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        // The shape is convex, so a ray enters and leaves it once: no need for a depth buffer.
        let pipelines = [
            (wgpu::Face::Back, wgpu::ColorWrites::RED),
            (wgpu::Face::Front, wgpu::ColorWrites::GREEN),
        ].map(|(hidden, channel)| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some("Clip Region Pipeline"),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    buffers: &[wgpu::VertexBufferLayout {
                        array_stride: std::mem::size_of::<[f32; 3]>() as u64,
                        step_mode: wgpu::VertexStepMode::Vertex,
                        attributes: &wgpu::vertex_attr_array![0 => Float32x3],
                    }],
                    compilation_options: Default::default(),
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some("fs_main"),
                    targets: &[Some(wgpu::ColorTargetState { format: FORMAT, blend: None, write_mask: channel })],
                    compilation_options: Default::default(),
                }),
                primitive: wgpu::PrimitiveState { cull_mode: Some(hidden), ..Default::default() },
                depth_stencil: None,
                multisample: wgpu::MultisampleState::default(),
                multiview: None,
                cache: None,
            })
        });
        Self { vertices, indices, index_count: 3 * shape.triangles.len() as u32, uniforms, bind_group, pipelines }
    }

    fn draw(&self, device: &wgpu::Device, queue: &wgpu::Queue, view: &wgpu::TextureView, mirrored: bool) {
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
            label: Some("Clip Region Encoder"),
        });
        let mut render_pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Clip Region Pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view,
                resolve_target: None,
                depth_slice: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color { r: NOTHING, g: NOTHING, b: 0.0, a: 0.0 }),
                    store: wgpu::StoreOp::Store,
                },
            })],
            depth_stencil_attachment: None,
            timestamp_writes: None,
            occlusion_query_set: None,
        });
        let first = if mirrored { self.index_count } else { 0 };
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, self.vertices.slice(..));
        render_pass.set_index_buffer(self.indices.slice(..), wgpu::IndexFormat::Uint32);
        for pipeline in &self.pipelines {
            render_pass.set_pipeline(pipeline);
            render_pass.draw_indexed(first..first + self.index_count, 0, 0..1);
        }
        drop(render_pass);
        queue.submit([encoder.finish()]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CORNERS: [[f32; 3]; 4] = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    const TETRAHEDRON: [[u32; 3]; 4] = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];

    #[test]
    fn shapes_contain_what_is_inside() {
        let cuboid = ClipRegion::cuboid([0.0; 3], [2.0, 4.0, 6.0]).unwrap();
        assert!(cuboid.contains([1.0, 2.0, 3.0]));
        assert!(!cuboid.contains([1.0, 2.0, 6.5]));

        let sphere = ClipRegion::sphere([10.0, 0.0, 0.0], 2.0).unwrap();
        for direction in [Vec3::X, Vec3::NEG_Y, Vec3::Z, Vec3::ONE.normalize(), Vec3::new(-0.6, 0.0, 0.8)] {
            assert!(sphere.contains((Vec3::X * 10.0 + direction * 1.99).into()), "{direction}");
            assert!(!sphere.contains((Vec3::X * 10.0 + direction * 2.01).into()), "{direction}");
        }

        for normal in [[1.0, 1.0, 0.0], [0.0, 0.0, -5.0]] {
            let slab = ClipRegion::slab([3.0; 3], normal, 2.0, 100.0).unwrap();
            let normal = Vec3::from(normal).normalize();
            let along = normal.any_orthonormal_vector();
            assert!(slab.contains((3.0 + normal * 0.99 + along * 40.0).into()));
            assert!(!slab.contains((3.0 + normal * 1.01).into()));
            assert!(!slab.contains((3.0 - normal * 1.01).into()));
        }
    }

    #[test]
    fn triangles_can_go_either_way_around() {
        for flipped in 0..16u32 {
            let mut triangles = TETRAHEDRON;
            for (i, triangle) in triangles.iter_mut().enumerate() {
                if flipped >> i & 1 == 1 { triangle.reverse(); }
            }
            let region = ClipRegion::mesh(CORNERS.to_vec(), triangles.to_vec()).unwrap();
            assert!(region.contains([0.2; 3]));
            assert!(!region.contains([0.4; 3]));
            for &[a, b, c] in &region.0.triangles {
                let [a, b, c] = [a, b, c].map(|i| Vec3::from(region.0.positions[i as usize]));
                assert!((b - a).cross(c - a).dot(a - 0.2) > 0.0);
            }
        }
    }

    #[test]
    fn bounds_are_close_around_the_region() {
        let transform = Transform {
            matrix: Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 1.0, -0.5), Quat::from_rotation_x(0.7), Vec3::new(5.0, -3.0, 1.0),
            ),
        };
        let center = Vec3::new(10.0, 20.0, 30.0);
        let sphere = ClipRegion::sphere(center.into(), 4.0).unwrap();
        let bounds = sphere.bounds_before(&transform);
        assert_eq!(bounds.len(), 26);
        let is_within = |world: Vec3| {
            let local = transform.matrix.inverse().transform_point3(world);
            bounds.iter().all(|plane| plane.dot(local.extend(1.0)) >= 0.0)
        };
        for i in 0..200 {
            let (y, around) = (1.0 - i as f32 / 100.0, i as f32 * 2.4);
            let ring = (1.0 - y * y).max(0.0).sqrt();
            let direction = Vec3::new(ring * around.cos(), y, ring * around.sin());
            assert!(is_within(center + direction * 3.95), "{direction}");
            assert!(!is_within(center + direction * 4.7), "{direction}");
        }
    }

    #[test]
    fn unusable_shapes_are_refused() {
        let error = |positions: &[[f32; 3]], triangles: &[[u32; 3]]| {
            ClipRegion::mesh(positions.to_vec(), triangles.to_vec()).unwrap_err()
        };
        assert!(error(&[], &[]).contains("closed"));
        assert!(error(&CORNERS, &TETRAHEDRON[..3]).contains("closed"));
        assert!(error(&CORNERS[..3], &TETRAHEDRON).contains("vertices"));
        assert!(error(&[[f32::NAN; 3]; 4], &TETRAHEDRON).contains("finite"));
        // the last corner in the plane of the others
        assert!(error(&[CORNERS[0], CORNERS[1], CORNERS[2], [1.0, 1.0, 0.0]], &TETRAHEDRON).contains("inside"));
        // a dent in the last face
        let dented = [CORNERS[0], CORNERS[1], CORNERS[2], CORNERS[3], [0.3, 0.3, 0.3]];
        let faces = [[0, 2, 1], [0, 1, 3], [0, 3, 2], [4, 1, 2], [4, 2, 3], [4, 3, 1]];
        assert!(error(&dented, &faces).contains("convex"));

        for size in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert!(ClipRegion::sphere([0.0; 3], size).is_err());
            assert!(ClipRegion::cuboid([0.0; 3], [1.0, size, 1.0]).is_err());
            assert!(ClipRegion::slab([0.0; 3], [0.0, 0.0, 1.0], size, 1.0).is_err());
        }
        assert!(ClipRegion::slab([0.0; 3], [0.0; 3], 1.0, 1.0).is_err());
    }
}
