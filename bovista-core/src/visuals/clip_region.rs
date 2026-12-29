//! Convex shapes to keep visuals inside of.

use crate::visual::Transform;
use crate::visuals::gpu_structs::{AABB, MAX_PLANES};
use crate::visuals::tiled::{uniform_buffer, UNIFORM_BINDING};
use crate::visuals::volume::{BOX_INDICES, BOX_VERTICES};
use glam::{DMat4, DVec3, DVec4, Mat4, Quat, Vec3};
use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

/// A convex shape, which can be open to infinity. [`Styled::set_clip_region`] hides what's
/// outside of it: planes cut something off, a box crops, a slab is a thick slice at any angle,
/// a sphere shows what's around a point, and a mesh can be any other closed shape.
/// [`Self::intersect`] combines them.
///
/// Clones share their data, so one region can cut any number of visuals.
///
/// [`Styled::set_clip_region`]: crate::Styled::set_clip_region
#[derive(Clone, Debug)]
pub struct ClipRegion(Arc<Shape>);

/// What the coordinates of a visual's [`ClipRegion`] are.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ClipSpace {
    /// The region stays where it is, and the visual can move through it.
    World,
    /// The region is in the space of the visual's data, before the transform, and moves along.
    Data,
}

impl std::str::FromStr for ClipSpace {
    type Err = String;

    fn from_str(name: &str) -> Result<Self, String> {
        match name {
            "world" => Ok(Self::World),
            "data" => Ok(Self::Data),
            _ => Err(format!("the space of a clip region is 'world' or 'data', not '{name}'")),
        }
    }
}

#[derive(Debug)]
struct Shape {
    /// Unit normal and offset of each face: inside where `dot(xyz, p) + w >= 0`. Some may be
    /// further out than others, and so make no difference.
    planes: Vec<DVec4>,
    /// Only of closed shapes. There always is one if there are more than [`MAX_PLANES`].
    surface: Option<Surface>,
    /// At most [`MAX_PLANES`], with all of the shape on their inside.
    bounds: Vec<DVec4>,
}

#[derive(Clone, Debug)]
struct Surface {
    positions: Vec<[f32; 3]>,
    /// All the same way around, seen from outside.
    triangles: Vec<[u32; 3]>,
}

impl ClipRegion {
    /// What's in front of all of these planes, each a position and a normal. The side that the
    /// normal points to is inside. There can be up to 32; without any, everything is inside.
    pub fn planes(planes: &[[[f32; 3]; 2]]) -> Result<Self, String> {
        if planes.len() > MAX_PLANES {
            return Err(format!("a clip region can have at most {MAX_PLANES} planes, not {}; use a mesh", planes.len()));
        }
        let planes = planes.iter().map(|&[position, normal]| {
            let (position, normal) = (Vec3::from(position).as_dvec3(), Vec3::from(normal).as_dvec3());
            if !position.is_finite() {
                return Err("the position of a plane must be finite".to_string());
            }
            let normal = normal.try_normalize().ok_or("the normal of a plane must have a direction")?;
            Ok(normal.extend(-normal.dot(position)))
        });
        Ok(Self::new(planes.collect::<Result<_, _>>()?, None))
    }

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
        let mut surface = Surface { positions, triangles: vec![] };
        let mut planes: Vec<DVec4> = vec![];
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
            let reach = surface.reach(outward);
            if reach > outward.dot(corners[0]) + tolerance {
                return Err("the mesh of a clip region must be convex".into());
            }
            surface.triangles.push(if is_inward { [a, c, b] } else { [a, b, c] });

            // A flat face can have many triangles. Once there are too many planes for a shader
            // anyway, it's enough to find those that come one after the other.
            let is_on = |plane: &DVec4| {
                plane.truncate().dot(outward) < 0.0
                    && corners.iter().all(|c| plane.dot(c.extend(1.0)).abs() < 1e-7 * size + 2e-7 * farthest)
            };
            let others = if planes.len() > MAX_PLANES { planes.len() - 1 } else { 0 };
            if !planes[others..].iter().any(is_on) {
                planes.push((-outward).extend(reach));
            }
        }
        if !has_inside {
            return Err("a clip region must have an inside".into());
        }
        Ok(Self::new(planes, Some(surface)))
    }

    /// A box along the axes, between two opposite corners.
    pub fn cuboid(min: [f32; 3], max: [f32; 3]) -> Result<Self, String> {
        if !Vec3::from(min).cmplt(max.into()).all() {
            return Err(format!("min must be less than max along each axis, not {min:?} and {max:?}"));
        }
        let corners = BOX_VERTICES.iter().map(|corner| [0, 1, 2].map(|i| if corner[i] == 0.0 { min[i] } else { max[i] }));
        let triangles = BOX_INDICES.as_chunks().0.iter().map(|triangle| triangle.map(u32::from));
        Self::mesh(corners.collect(), triangles.collect())
    }

    /// What's within half of `thickness` from a plane.
    pub fn slab(position: [f32; 3], normal: [f32; 3], thickness: f32) -> Result<Self, String> {
        if !(thickness > 0.0 && thickness.is_finite()) {
            return Err(format!("the thickness must be more than 0, not {thickness}"));
        }
        let middle = Self::planes(&[[position, normal]])?.0.planes[0];
        let half = DVec4::W * 0.5 * thickness as f64;
        Ok(Self::new(vec![middle + half, half - middle], None))
    }

    /// A sphere, made of enough triangles to look like one.
    pub fn sphere(center: [f32; 3], radius: f32) -> Result<Self, String> {
        // To check its faces takes a while, so that's only done once.
        static UNIT_SPHERE: OnceLock<ClipRegion> = OnceLock::new();
        if !(radius > 0.0 && radius.is_finite()) {
            return Err(format!("the radius must be more than 0, not {radius}"));
        }
        let center = Vec3::from(center);
        if !(center.abs() + radius).is_finite() {
            return Err("a sphere must be somewhere finite".into());
        }
        if (center + radius).cmpeq(center).any() {
            return Err(format!("a radius of {radius} is too small to be at {center}"));
        }
        let matrix = Mat4::from_scale_rotation_translation(Vec3::splat(radius), Quat::IDENTITY, center);
        UNIT_SPHERE.get_or_init(Self::unit_sphere).transformed(&Transform { matrix })
    }

    fn unit_sphere() -> Self {
        const AROUND: u32 = 64;
        const RINGS: u32 = AROUND / 2;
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
        Self::mesh(directions.into_iter().map(Into::into).collect(), triangles).expect("it's convex")
    }

    /// What's in both. It's an error if that has more than 32 planes and neither is closed.
    pub fn intersect(&self, other: &Self) -> Result<Self, String> {
        let planes: Vec<_> = self.0.planes.iter().chain(&other.0.planes).copied().collect();
        // The one with fewer faces cuts the other, if that's closed.
        let (mut cut, mut by) = (&self.0, &other.0);
        if cut.surface.is_none() || by.surface.is_some() && by.planes.len() > cut.planes.len() {
            (cut, by) = (by, cut);
        }
        match &cut.surface {
            Some(surface) => Ok(match surface.cut(&by.planes) {
                Some(surface) => Self::new(planes, Some(surface)),
                None => Self::new(vec![DVec4::NEG_W], None), // nothing is inside of this one
            }),
            None if planes.len() > MAX_PLANES => {
                Err(format!("an open clip region can have at most {MAX_PLANES} planes, not {}", planes.len()))
            }
            None => Ok(Self::new(planes, None)),
        }
    }

    /// Where a transform takes the region. This turns one in the space of a visual's data into
    /// one in world space, given the visual's transform. It's an error if that makes it flat.
    pub fn transformed(&self, transform: &Transform) -> Result<Self, String> {
        let inverse = transform.matrix.as_dmat4().inverse();
        if !inverse.is_finite() {
            return Err("the transform of a clip region must have an inverse".into());
        }
        let surface = self.0.surface.as_ref().map(|surface| Surface {
            positions: surface.positions.iter().map(|&p| transform.matrix.transform_point3(p.into()).into()).collect(),
            triangles: surface.triangles.clone(),
        });
        Ok(Self::new(self.0.planes.iter().map(|&plane| plane_before(plane, inverse)).collect(), surface))
    }

    /// Whether a point is inside, in the coordinates of the region.
    pub fn contains(&self, point: [f32; 3]) -> bool {
        let point = Vec3::from(point).as_dvec3().extend(1.0);
        self.0.planes.iter().all(|plane| plane.dot(point) >= 0.0)
    }

    fn new(planes: Vec<DVec4>, surface: Option<Surface>) -> Self {
        let bounds = match &surface {
            // Those of a cube's faces, edges and corners.
            Some(surface) if planes.len() > MAX_PLANES => (0..27)
                .map(|i| DVec3::new((i % 3) as f64, (i / 3 % 3) as f64, (i / 9) as f64) - 1.0)
                .filter_map(|direction| direction.try_normalize())
                .map(|direction| (-direction).extend(surface.reach(direction)))
                .collect(),
            _ => planes.clone(),
        };
        Self(Arc::new(Shape { planes, surface, bounds }))
    }

    /// Whether the [`Self::bounds`] aren't all, and shaders need [`ClipSpans`] too.
    pub(crate) fn has_many_faces(&self) -> bool {
        self.0.planes.len() > MAX_PLANES
    }

    /// Planes around the region, at most [`MAX_PLANES`], in the space of the data of a visual
    /// with this transform. What's behind any of them is outside.
    pub(crate) fn bounds(&self, space: ClipSpace, transform: &Transform) -> Vec<DVec4> {
        match space {
            ClipSpace::Data => self.0.bounds.clone(),
            ClipSpace::World => {
                self.0.bounds.iter().map(|&plane| plane_before(plane, transform.matrix.as_dmat4())).collect()
            }
        }
    }
}

/// A plane in the space that `matrix` is from, given one in the space that it's to.
fn plane_before(plane: DVec4, matrix: DMat4) -> DVec4 {
    let plane = matrix.transpose() * plane;
    let length = plane.truncate().length();
    if length > 0.0 { plane / length } else { plane }
}

/// Planes for coordinates that go from 0 to 1 across `aabb`. They're slightly further out than
/// they were: rounding would make holes in what's in a face.
pub(crate) fn planes_in_uv(planes: &[DVec4], aabb: &AABB) -> Vec<DVec4> {
    let (min, max) = (aabb.min.as_dvec3(), aabb.max.as_dvec3());
    let farthest = min.abs().max(max.abs());
    let place = |plane: &DVec4| {
        let normal = plane.truncate();
        let margin = 1e-6 * (normal.abs().dot(farthest) + plane.w.abs());
        (normal * (max - min)).extend(plane.w + normal.dot(min) + margin)
    };
    planes.iter().map(place).collect()
}

impl Surface {
    /// How far the shape gets in a direction.
    fn reach(&self, direction: DVec3) -> f64 {
        self.positions.iter().map(|&p| direction.dot(Vec3::from(p).as_dvec3())).fold(f64::MIN, f64::max)
    }

    /// What's inside of these planes, closed again where they cut. None if nothing is.
    fn cut(&self, planes: &[DVec4]) -> Option<Self> {
        let mut points: Vec<DVec3> = self.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        // Not as triangles, since later planes would turn those into more and more slivers.
        let mut faces: Vec<Vec<u32>> = self.triangles.iter().map(|triangle| triangle.to_vec()).collect();
        // Vertices are rounded, so ones that are this close to a plane are in it.
        let farthest = points.iter().map(|p| p.abs().max_element()).fold(0.0, f64::max);
        let rounding = 2e-7 * farthest;
        // Points that were cut off are still there, but no face has them.
        let mut left: Vec<u32> = (0..points.len() as u32).collect();
        let mut distances = vec![];
        for plane in planes {
            distances.resize(points.len(), 0.0);
            for &i in &left {
                distances[i as usize] = plane.dot(points[i as usize].extend(1.0));
            }
            let is_outside = |i: u32| distances[i as usize] < -rounding;
            if !left.iter().any(|&i| is_outside(i)) { continue; }
            let count = points.len() as u32;

            // Where the plane cuts an edge, both faces at the edge get the same new vertex.
            // That's what keeps the surface closed.
            let mut cuts: HashMap<[u32; 2], u32> = HashMap::new();
            let mut cut_between = |a: u32, b: u32| {
                let [a, b] = [a.min(b), a.max(b)];
                *cuts.entry([a, b]).or_insert_with(|| {
                    let [from, to] = [distances[a as usize], distances[b as usize]];
                    let along = (from / (from - to)).clamp(0.0, 1.0);
                    points.push(points[a as usize].lerp(points[b as usize], along));
                    points.len() as u32 - 1
                })
            };
            // From each vertex of the new face to the next one, which is the other way around
            // than in the face next to it.
            let mut rim: HashMap<u32, u32> = HashMap::new();
            faces.retain_mut(|face| {
                if !face.iter().any(|&i| is_outside(i)) { return true; }
                let Some(start) = face.iter().position(|&i| !is_outside(i)) else { return false };
                face.rotate_left(start);
                let mut kept = Vec::with_capacity(face.len() + 1);
                let mut leaves_at = 0;
                for (k, &corner) in face.iter().enumerate() {
                    let next = face[(k + 1) % face.len()];
                    if !is_outside(corner) { kept.push(corner); }
                    match (is_outside(corner), is_outside(next)) {
                        (false, true) => {
                            leaves_at = cut_between(corner, next);
                            kept.push(leaves_at);
                        }
                        (true, false) => {
                            let enters_at = cut_between(corner, next);
                            kept.push(enters_at);
                            rim.insert(enters_at, leaves_at);
                        }
                        _ => {}
                    }
                }
                *face = kept;
                true
            });
            while let Some(&first) = rim.keys().next() {
                let mut face = vec![first];
                while let Some(next) = rim.remove(face.last().unwrap()) {
                    if next == first { break; }
                    face.push(next);
                }
                faces.push(face);
            }
            left.retain(|&i| !is_outside(i));
            left.extend(count..points.len() as u32);
            // If nothing is left, or only a face in this plane, there's no inside.
            if faces.iter().flatten().all(|&i| plane.dot(points[i as usize].extend(1.0)) <= rounding) { return None; }
        }

        let mut new_index = HashMap::new();
        let mut positions = Vec::new();
        for i in faces.iter_mut().flatten() {
            *i = *new_index.entry(*i).or_insert_with(|| {
                positions.push(points[*i as usize].as_vec3().into());
                positions.len() as u32 - 1
            });
        }
        let triangles = faces.iter().flat_map(|face| face[1..].windows(2).map(|side| [face[0], side[0], side[1]]));
        Some(Self { triangles: triangles.collect(), positions })
    }
}

/// Where the rays of a visual's pixels enter and leave its [`ClipRegion`], as a texture, if that
/// has many faces. How many makes next to no difference to how long this takes. Each visual
/// has its own, since the size of viewports can differ.
pub(crate) struct ClipSpans {
    /// A single texel without such a region.
    view: wgpu::TextureView,
    /// None without such a region.
    drawn: Option<Drawn>,
    /// Made for the first such region.
    painter: Option<Painter>,
}

/// The surface of a region with many faces.
struct Drawn {
    region: ClipRegion,
    vertices: wgpu::Buffer,
    indices: wgpu::Buffer,
    /// From the space of the region to clip space, when it was last drawn to the texture.
    to_clip_space: Option<Mat4>,
}

/// What draws any region.
struct Painter {
    uniforms: wgpu::Buffer,
    bind_group: wgpu::BindGroup,
    /// For the faces that are one way around, and for the others.
    pipelines: [wgpu::RenderPipeline; 2],
}

/// Two floats, which can be drawn to and read everywhere, though not blended.
const FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Float;
/// What the texture has where there's no such face. The shaders have this too.
const NOTHING: f64 = -1e30;

impl ClipSpans {
    pub fn new(device: &wgpu::Device) -> Self {
        Self { view: create_view(device, [1, 1]), drawn: None, painter: None }
    }

    pub fn view(&self) -> &wgpu::TextureView {
        &self.view
    }

    /// Whether shaders need the texture, as the [`ClipRegion::bounds`] aren't all of the region.
    pub fn is_needed(&self) -> bool {
        self.drawn.is_some()
    }

    /// Draw the region of a visual with this transform, if it has many faces and the texture
    /// doesn't have it already. `size` is that of the viewport in pixels. Returns whether `view`
    /// is another one than before.
    pub fn prepare(
        &mut self, device: &wgpu::Device, queue: &wgpu::Queue, clip: Option<&(ClipRegion, ClipSpace)>,
        transform: &Transform, view_proj: Mat4, size: [u32; 2],
    ) -> bool {
        let clip = clip.filter(|(region, _)| region.has_many_faces());
        let size = if clip.is_some() { size.map(|pixels| pixels.max(1)) } else { [1, 1] };
        let texture = self.view.texture();
        let is_new = [texture.width(), texture.height()] != size;
        if is_new {
            self.view = create_view(device, size);
        }

        let Some((region, space)) = clip else {
            self.drawn = None;
            return is_new;
        };
        let to_clip_space = match space {
            ClipSpace::World => view_proj,
            ClipSpace::Data => view_proj * transform.matrix,
        };
        let drawn = match self.drawn.take() {
            Some(drawn) if Arc::ptr_eq(&drawn.region.0, &region.0) => drawn,
            _ => Drawn::new(device, region),
        };
        let drawn = self.drawn.insert(drawn);
        if is_new || drawn.to_clip_space != Some(to_clip_space) {
            drawn.to_clip_space = Some(to_clip_space);
            self.painter.get_or_insert_with(|| Painter::new(device)).draw(device, queue, drawn, to_clip_space, &self.view);
        }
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

impl Drawn {
    fn new(device: &wgpu::Device, region: &ClipRegion) -> Self {
        use wgpu::util::DeviceExt;
        let surface = region.0.surface.as_ref().expect("open regions have few faces");
        let vertices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Clip Region Vertex Buffer"),
            contents: bytemuck::cast_slice(&surface.positions),
            usage: wgpu::BufferUsages::VERTEX,
        });
        let indices = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("Clip Region Index Buffer"),
            contents: bytemuck::cast_slice(&surface.triangles),
            usage: wgpu::BufferUsages::INDEX,
        });
        Self { region: region.clone(), vertices, indices, to_clip_space: None }
    }
}

impl Painter {
    fn new(device: &wgpu::Device) -> Self {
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
        // Which of these is which depends on the camera and the region, but not within a picture.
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
        Self { uniforms, bind_group, pipelines }
    }

    fn draw(
        &self, device: &wgpu::Device, queue: &wgpu::Queue, region: &Drawn, to_clip_space: Mat4, view: &wgpu::TextureView,
    ) {
        queue.write_buffer(&self.uniforms, 0, bytemuck::bytes_of(&to_clip_space.to_cols_array()));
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
        render_pass.set_bind_group(0, &self.bind_group, &[]);
        render_pass.set_vertex_buffer(0, region.vertices.slice(..));
        render_pass.set_index_buffer(region.indices.slice(..), wgpu::IndexFormat::Uint32);
        for pipeline in &self.pipelines {
            render_pass.set_pipeline(pipeline);
            render_pass.draw_indexed(0..(region.indices.size() / 4) as u32, 0, 0..1);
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

    /// All triangles face away from `center`, or all towards it, and each edge is in two of them,
    /// both ways.
    fn assert_is_closed_around(region: &ClipRegion, center: Vec3) {
        let surface = region.0.surface.as_ref().unwrap();
        let mut edges: HashMap<[u32; 2], i32> = HashMap::new();
        let mut facing = vec![];
        for &[a, b, c] in &surface.triangles {
            for [from, to] in [[a, b], [b, c], [c, a]] {
                *edges.entry([from, to]).or_default() += 1;
                *edges.entry([to, from]).or_default() -= 1;
            }
            let [a, b, c] = [a, b, c].map(|i| Vec3::from(surface.positions[i as usize]));
            let normal = (b - a).cross(c - a);
            if normal.length() >= 1e-4 { facing.push(normal.dot(a - center) > 0.0); }
        }
        assert!(!facing.is_empty() && facing.iter().all(|&is_away| is_away == facing[0]));
        assert!(edges.values().all(|&count| count == 0));
    }

    /// Points in a cube around 0.
    fn points(size: f32) -> impl Iterator<Item = Vec3> {
        let along = move |i: i32| (i as f32 / 10.0 - 1.003) * size;
        (0..9261).map(move |i| Vec3::new(along(i % 21), along(i / 21 % 21), along(i / 441)))
    }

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
            let slab = ClipRegion::slab([3.0; 3], normal, 2.0).unwrap();
            let normal = Vec3::from(normal).normalize();
            let along = normal.any_orthonormal_vector();
            assert!(slab.contains((3.0 + normal * 0.99 + along * 1e6).into()));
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
            assert_is_closed_around(&region, Vec3::splat(0.2));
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
        let bounds = sphere.bounds(ClipSpace::World, &transform);
        assert_eq!(bounds.len(), 26);
        let is_within = |world: Vec3| {
            let local = transform.matrix.inverse().transform_point3(world);
            bounds.iter().all(|plane| plane.dot(local.as_dvec3().extend(1.0)) >= 0.0)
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
            assert!(ClipRegion::slab([0.0; 3], [0.0, 0.0, 1.0], size).is_err());
        }
        for center in [f32::NAN, f32::INFINITY, 1e9] {
            assert!(ClipRegion::sphere([0.0, center, 0.0], 1.0).is_err());
        }
        assert!(ClipRegion::slab([0.0; 3], [0.0; 3], 1.0).is_err());
        assert!(ClipRegion::planes(&[[[0.0; 3], [0.0; 3]]]).is_err());
        assert!(ClipRegion::planes(&[[[f32::NAN; 3], [1.0; 3]]]).is_err());
        assert!(ClipRegion::planes(&[[[0.0; 3], [1.0; 3]]; MAX_PLANES + 1]).is_err());
    }

    #[test]
    fn planes_can_be_open() {
        let corner = ClipRegion::planes(&[[[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], [[0.0, 5.0, 0.0], [0.0, -1.0, 0.0]]]).unwrap();
        assert!(corner.contains([1e9, -1e9, 1e9]));
        assert!(!corner.contains([0.9, 0.0, 0.0]));
        assert!(!corner.contains([2.0, 5.1, 0.0]));
        assert!(ClipRegion::planes(&[]).unwrap().contains([1e9; 3]));
    }

    #[test]
    fn flat_faces_are_one_plane() {
        let cuboid = ClipRegion::cuboid([1000.0, 2000.0, 3000.0], [1000.5, 2100.0, 3010.0]).unwrap();
        assert_eq!(cuboid.0.planes.len(), 6);
        let matrix = Mat4::from_quat(Quat::from_rotation_x(0.7) * Quat::from_rotation_y(0.4));
        let corners = cuboid.0.surface.as_ref().unwrap().positions.iter();
        let corners = corners.map(|&p| matrix.transform_point3(p.into()).into()).collect();
        let turned = ClipRegion::mesh(corners, cuboid.0.surface.as_ref().unwrap().triangles.clone()).unwrap();
        assert_eq!(turned.0.planes.len(), 6);
        assert!(ClipRegion::sphere([0.0; 3], 1.0).unwrap().has_many_faces());
    }

    #[test]
    fn intersections_have_what_is_in_both() {
        let cuboid = ClipRegion::cuboid([-2.0, -1.0, -3.0], [0.5, 2.0, 1.0]).unwrap();
        let sphere = ClipRegion::sphere([0.0; 3], 1.6).unwrap();
        let other_sphere = ClipRegion::sphere([1.0, 0.5, 0.0], 1.4).unwrap();
        let slab = ClipRegion::slab([0.1; 3], [1.0, 2.0, -0.5], 0.8).unwrap();
        let plane = ClipRegion::planes(&[[[0.2; 3], [0.3, -1.0, 0.1]]]).unwrap();
        let regions = [cuboid, sphere, other_sphere, slab, plane];
        for (i, a) in regions.iter().enumerate() {
            for (k, b) in regions.iter().enumerate() {
                let both = a.intersect(b).unwrap();
                let expected: Vec<Vec3> =
                    points(3.0).filter(|&p| a.contains(p.into()) && b.contains(p.into())).collect();
                assert!(expected.len() > 20);
                assert!(points(3.0).filter(|&p| both.contains(p.into())).eq(expected.iter().copied()), "{i} and {k}");
                assert_eq!(both.0.surface.is_some(), i < 3 || k < 3);
                let Some(surface) = &both.0.surface else { continue };
                assert_is_closed_around(&both, expected.iter().sum::<Vec3>() / expected.len() as f32);
                // The surface is that of the same shape.
                for plane in &both.0.planes {
                    assert!(surface.positions.iter().all(|&p| plane.dot(Vec3::from(p).as_dvec3().extend(1.0)) > -1e-5));
                }
                for point in &expected {
                    for direction in [Vec3::X, Vec3::NEG_Y, Vec3::ONE.normalize()] {
                        assert!(surface.reach(direction.as_dvec3()) > direction.dot(*point) as f64 - 1e-5);
                    }
                }
            }
        }
    }

    #[test]
    fn intersections_can_be_empty_or_have_too_many_planes() {
        let at = |x: f32| ClipRegion::sphere([x, 0.0, 0.0], 1.0).unwrap();
        let nothing = at(0.0).intersect(&at(5.0)).unwrap();
        assert_eq!(points(6.0).filter(|&p| nothing.contains(p.into())).count(), 0);
        assert_eq!(nothing.bounds(ClipSpace::World, &Transform::identity()).len(), 1);
        assert!(nothing.intersect(&at(0.0)).unwrap().bounds(ClipSpace::Data, &Transform::identity()).contains(&DVec4::NEG_W));

        let open = ClipRegion::planes(&[[[0.0; 3], [1.0; 3]]; 20]).unwrap();
        assert!(open.intersect(&open).is_err());
        assert!(open.intersect(&at(0.0)).unwrap().intersect(&open).is_ok());
    }

    #[test]
    fn regions_move_with_a_transform() {
        let transform = Transform {
            matrix: Mat4::from_scale_rotation_translation(
                Vec3::new(2.0, 1.0, -0.5), Quat::from_rotation_x(0.7), Vec3::new(5.0, -3.0, 1.0),
            ),
        };
        let slab = ClipRegion::slab([0.1; 3], [1.0, 2.0, -0.5], 0.8).unwrap();
        for region in [ClipRegion::sphere([0.1, 0.2, 0.3], 1.6).unwrap(), slab] {
            let moved = region.transformed(&transform).unwrap();
            for point in points(2.0) {
                let there = transform.matrix.transform_point3(point);
                assert_eq!(region.contains(point.into()), moved.contains(there.into()), "{point}");
            }
            if moved.0.surface.is_some() {
                assert_is_closed_around(&moved, transform.matrix.transform_point3(Vec3::new(0.1, 0.2, 0.3)));
            }
            // In the space that the transform is from, it's the first one again.
            for (a, b) in moved.bounds(ClipSpace::World, &transform).iter().zip(&region.0.planes) {
                assert!(region.has_many_faces() || a.distance(*b) < 1e-6);
            }
        }
        let flat = Transform { matrix: Mat4::from_scale(Vec3::new(1.0, 1.0, 0.0)) };
        assert!(ClipRegion::sphere([0.0; 3], 1.0).unwrap().transformed(&flat).is_err());
    }

    #[test]
    fn planes_are_the_same_in_uv() {
        let plane = ClipRegion::planes(&[[[1.0, 2.0, 3.0], [2.0, -1.0, 0.5]]]).unwrap().0.planes[0];
        let aabb = AABB::new(Vec3::new(-1.0, 0.0, 2.0), Vec3::new(4.0, 8.0, 5.0));
        let uv = planes_in_uv(&[plane], &aabb)[0].as_vec4();
        for point in [Vec3::new(1.0, 2.0, 3.0), Vec3::new(3.0, 1.0, 4.0), Vec3::new(0.0, 7.0, 2.5)] {
            let distance = plane.dot(point.as_dvec3().extend(1.0)) as f32;
            let in_uv = (point - aabb.min) / (aabb.max - aabb.min);
            assert!((distance - uv.dot(in_uv.extend(1.0))).abs() < 3e-5);
        }
    }
}
