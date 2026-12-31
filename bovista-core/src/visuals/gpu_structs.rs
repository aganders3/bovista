//! Types that are shared with the GPU or by several visuals, and geometry of slices.

use crate::visual::BlendMode;
use crate::visuals::image::SlicePlane;
use bytemuck::{Pod, Zeroable};
use glam::{DVec4, Vec3};

/// Additive blend (`src + dst` on both color and alpha). Correct only on
/// premultiplied-alpha output (which both the image and volume shaders now
/// produce). Used for the `BlendMode::Additive` pipeline variant, which is the
/// basis for order-independent multi-channel compositing.
pub const ADDITIVE_BLENDING: wgpu::BlendState = wgpu::BlendState {
    color: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
    alpha: wgpu::BlendComponent {
        src_factor: wgpu::BlendFactor::One,
        dst_factor: wgpu::BlendFactor::One,
        operation: wgpu::BlendOperation::Add,
    },
};

/// Pipeline blend state for a [`BlendMode`]. Every state assumes the premultiplied output the VT shaders produce.
pub fn blend_state(mode: BlendMode) -> wgpu::BlendState {
    use wgpu::{BlendComponent, BlendFactor, BlendOperation};
    // Alpha never drops below what's already there, so an opaque canvas stays opaque.
    let keep_alpha = BlendComponent {
        src_factor: BlendFactor::One,
        dst_factor: BlendFactor::One,
        operation: BlendOperation::Max,
    };
    match mode {
        BlendMode::Normal | BlendMode::NormalNoDepth => {
            wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING
        }
        BlendMode::Additive | BlendMode::AdditiveNoDepth => ADDITIVE_BLENDING,
        BlendMode::Opaque | BlendMode::OpaqueNoDepth => wgpu::BlendState {
            color: BlendComponent::REPLACE,
            alpha: keep_alpha,
        },
        BlendMode::Minimum => wgpu::BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Min,
            },
            alpha: keep_alpha,
        },
        BlendMode::Multiplicative => wgpu::BlendState {
            color: BlendComponent {
                src_factor: BlendFactor::Dst,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
            alpha: keep_alpha,
        },
    }
}

/// Of all textures that depth is written to.
pub const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;

/// Depth state for what is drawn with `mode`. Order-independent and
/// no-depth modes never write depth, so coplanar layers can't occlude each other.
pub fn depth_state(mode: BlendMode) -> wgpu::DepthStencilState {
    wgpu::DepthStencilState {
        format: DEPTH_FORMAT,
        depth_write_enabled: matches!(mode, BlendMode::Normal | BlendMode::Opaque),
        depth_compare: if mode.tests_depth() { wgpu::CompareFunction::LessEqual } else { wgpu::CompareFunction::Always },
        stencil: wgpu::StencilState::default(),
        bias: wgpu::DepthBiasState::default(),
    }
}

/// Layout of bind group 3 of visuals that read depth ([`DepthUse::Reads`]): two textures
/// with the depths between which to draw. The renderer binds it.
///
/// [`DepthUse::Reads`]: crate::visual::DepthUse::Reads
pub fn depth_range_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            // Not `Depth`, which naga can't load texels of on OpenGL.
            sample_type: wgpu::TextureSampleType::Float { filterable: false },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Depth Range Bind Group Layout"),
        entries: &[entry(0), entry(1)],
    })
}

/// For pipelines that use bind group 3 but not 2, which can't be left out.
pub fn empty_bind_group(device: &wgpu::Device) -> (wgpu::BindGroupLayout, wgpu::BindGroup) {
    let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("Empty Bind Group Layout"),
        entries: &[],
    });
    let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("Empty Bind Group"),
        layout: &layout,
        entries: &[],
    });
    (layout, bind_group)
}

/// Response containing tile/chunk data.
///
/// Shape uses the numpy convention: `z_shape`, `y_shape`, `x_shape` are voxel
/// counts along each axis. The struct field order is z/y/x to match how the
/// data is typically indexed (slowest-varying first). For a 2D image the
/// `z_shape` is 1.
#[derive(Debug, Clone)]
pub struct TileData {
    /// Raw voxel data as bytes (layout determined by `format`)
    pub data: Vec<u8>,

    /// Voxel count along Z (slowest-varying axis).
    pub z_shape: u32,
    /// Voxel count along Y.
    pub y_shape: u32,
    /// Voxel count along X (fastest-varying axis).
    pub x_shape: u32,

    /// GPU texture format for this data (determines bytes-per-voxel)
    pub format: wgpu::TextureFormat,
}

impl TileData {
    /// Bytes per voxel for the stored format
    pub fn bytes_per_voxel(&self) -> u32 {
        self.format.block_copy_size(None).unwrap_or(1)
    }
}

/// Axis-aligned bounding box in 3D space
#[derive(Debug, Clone, Copy)]
pub struct AABB {
    pub min: Vec3,
    pub max: Vec3,
}

impl AABB {
    pub fn new(min: Vec3, max: Vec3) -> Self {
        Self { min, max }
    }
}

/// Unique identifier for a tile. `t` discriminates timepoints for temporal
/// datasets (OME-Zarr's time axis); non-temporal callers always pass 0.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TileKey {
    /// LOD level (0 = highest resolution)
    pub lod_level: usize,

    /// Timepoint index. 0 for non-temporal data.
    pub t: u32,

    /// Z coordinate in chunk grid
    pub z: u32,

    /// Y coordinate in chunk grid
    pub y: u32,

    /// X coordinate in chunk grid
    pub x: u32,
}

impl TileKey {
    pub fn new(lod_level: usize, t: u32, z: u32, y: u32, x: u32) -> Self {
        Self { lod_level, t, z, y, x }
    }

    /// The spatial-only key for visibility comparisons (t forced to 0).
    pub fn spatial(self) -> TileKey {
        self.at(0)
    }

    /// The same tile at another timepoint.
    pub fn at(self, t: u32) -> TileKey {
        TileKey { t, ..self }
    }
}

/// Vertex for tile rendering (3D positioned quad with texture coordinates)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TileVertex {
    pub position: [f32; 3],     // 3D position in world space
    pub texcoord: [f32; 3],     // 3D texture coordinates
}

impl TileVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 2] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3];

    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<TileVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

// ── VT uniform types ─────────────────────────────────────────────────────────

pub const VT_MAX_LODS: usize = 16;

/// Per-LOD data in the VT uniforms block.
/// Layout must match `VTLodInfo` in `vt_common.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VTLodInfo {
    /// Number of tiles in (x, y, z) at this LOD (ceil).
    pub grid_dims: [u32; 3],
    /// How many tiles the levels before this one have, which come first in the page table.
    pub first_tile: u32,
    /// Voxels of this LOD per unit of volume UV, per axis (x, y, z). From the
    /// LOD-0 extent and this level's voxel size, so it needn't equal
    /// `volume_dims` when a pyramid level was rounded up or down.
    pub uv_to_voxel: [f32; 3],
    /// How far from the camera a slice needs this LOD. Volumes don't use it.
    pub reach: f32,
    /// Voxel counts of this LOD (x, y, z).
    pub volume_dims: [u32; 3],
    pub _pad4: u32,
    /// Voxel counts of one tile (x, y, z).
    pub tile_dims: [u32; 3],
    pub _pad5: u32,
}

impl Default for VTLodInfo {
    fn default() -> Self {
        Self {
            grid_dims: [1; 3], first_tile: 0,
            uv_to_voxel: [1.0; 3], reach: 0.0,
            volume_dims: [1; 3], _pad4: 0,
            tile_dims: [1; 3], _pad5: 0,
        }
    }
}

/// Uniform block for the VT pipeline.
/// Layout must match `VTUniforms` in `vt_common.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VTUniforms {
    pub lod_count: u32,
    pub contrast_min: f32,
    pub contrast_max: f32,
    /// Non-zero enables debug LOD tinting (green=LOD0, red=coarsest).
    pub debug_mode: u32,
    /// The size of the page table: see `PageTable::shifts`.
    pub page_table_shifts: u32,
    /// The finest LOD in use in this frame (accounts for lod_bias and camera distance).
    /// Volumes start their page-table walk here rather than at LOD 0; slices have
    /// [`VTLodInfo::reach`].
    pub target_lod: u32,
    /// Currently-displayed timepoint. The shader compares this against the
    /// `t` embedded in each page-table texel; a mismatch is treated as
    /// non-resident, which keeps the display strictly on this t (no
    /// blending across timepoints) while letting stale entries from a
    /// previous t persist harmlessly in the page table.
    pub desired_t: u32,
    /// Per-visual opacity multiplier in [0, 1], applied to the final
    /// (premultiplied) fragment output.
    pub opacity: f32,
    /// Fragment color path: 0 = Intensity (contrast + colormap), 1 = LabelHash
    /// (integer ID → hashed colormap coordinate, ID 0 transparent),
    /// 2 = LabelTable (integer ID → colormap entry), 3 = Rgba. See
    /// `crate::visual::ColorMode`.
    pub color_mode: u32,
    /// Reshuffle seed for `LabelHash` — perturbs the ID→color hash so the same
    /// segmentation can be recolored (napari's "shuffle colors"). Unused in
    /// Intensity mode.
    pub label_seed: f32,
    /// 0 = colormap colors are linear light and get sRGB-encoded on output;
    /// 1 = they are already display values and pass through unchanged.
    pub display_colors: u32,
    /// 1 = blend neighboring voxels linearly instead of showing the nearest.
    pub interpolate: u32,
    /// Size of an atlas slot (x, y, z) in voxels, including the apron.
    pub slot_dims: [u32; 3],
    /// Voxels of the next tiles that each atlas slot holds after its own, per axis.
    pub apron: u32,
    pub lods: [VTLodInfo; VT_MAX_LODS],
    /// In volume UV; see `clip_region::planes_in_uv`.
    pub clip: ClipUniforms,
}

impl Default for VTUniforms {
    fn default() -> Self {
        Self {
            lod_count: 1,
            contrast_min: 0.0,
            contrast_max: 1.0,
            debug_mode: 0,
            page_table_shifts: 0,
            target_lod: 0,
            desired_t: 0,
            opacity: 1.0,
            color_mode: 0,
            label_seed: 0.0,
            display_colors: 0,
            interpolate: 0,
            slot_dims: [1; 3],
            apron: 0,
            lods: [VTLodInfo::default(); VT_MAX_LODS],
            clip: ClipUniforms::zeroed(),
        }
    }
}

/// Shaders test this many planes one by one. The surface of a region with more faces is drawn
/// to a texture instead, see `clip_region::ClipSpans`. The shaders have this too.
pub(crate) const MAX_PLANES: usize = 32;

/// A clip region, as part of the uniforms of a visual.
/// Layout must match `ClipUniforms` in `clip_span.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct ClipUniforms {
    planes: [[f32; 4]; MAX_PLANES],
    count: u32,
    has_texture: u32,
    _pad: [u32; 2],
}

impl ClipUniforms {
    pub(crate) fn new(planes: &[DVec4], has_texture: bool) -> Self {
        let mut uniforms = Self { count: planes.len() as u32, has_texture: has_texture as u32, ..Self::zeroed() };
        for (entry, plane) in uniforms.planes.iter_mut().zip(planes) {
            *entry = plane.as_vec4().into();
        }
        uniforms
    }
}

/// Vertex for volume rendering — just world-space position.
/// The fragment shader derives volume UVs from the world position and AABB bounds.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VolumeVertex {
    pub position: [f32; 3],
}

impl VolumeVertex {
    pub const ATTRIBS: [wgpu::VertexAttribute; 1] =
        wgpu::vertex_attr_array![0 => Float32x3];

    pub fn desc() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<VolumeVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Uniform block for the volume ray-marching pipeline.
/// Layout must match `VolumeUniforms` in `volume_raymarch.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VolumeUniforms {
    pub vol_min: [f32; 3],
    /// Step size in LOD-0 voxels. At coarser LODs the advance scales up so you always sample
    /// once per equivalent voxel. 1.0 = Nyquist at finest LOD; larger = faster but lower quality.
    /// The shader converts this to world-space units using lod0_dims.
    pub relative_step_size: f32,
    pub vol_max: [f32; 3],
    pub density_scale: f32,
    pub camera_pos: [f32; 3],
    /// Stop accumulating once front-to-back alpha exceeds this. Lower saves steps in dense
    /// regions, higher is more accurate.
    pub early_exit_alpha: f32,
    /// Voxel dimensions of the full volume at LOD 0 (x, y, z).
    pub lod0_dims: [u32; 3],
    /// 0=normal DVR, 1=LOD tint + tile wireframe, 2=atlas direct, 3=step heatmap.
    /// Only honoured by fs_translucent_debug.
    pub debug_mode: u32,
    /// Isosurface threshold in contrast-normalised raw units (0..1). Used by fs_iso.
    pub iso_threshold: f32,
    /// Attenuated-MIP falloff coefficient per accumulated normalised density.
    /// Used by fs_attenuated_mip.
    pub attenuation: f32,
    /// Per-visual opacity multiplier in [0, 1], applied to the final
    /// (premultiplied) fragment output.
    pub opacity: f32,
    /// 1 = orthographic: rays run along `view_dir` instead of from `camera_pos`.
    pub orthographic: u32,
    /// View direction in volume-local space (unit length).
    pub view_dir: [f32; 3],
    /// Isosurface color: 0 = `iso_color`, 1 = colormap at the surface's value.
    pub iso_colormap: u32,
    /// Volume-local → world transform.
    pub model: [[f32; 4]; 4],
    /// Opaque.
    pub iso_color: [f32; 4],
}

// ============================================================================
// Geometry Utilities
// ============================================================================

/// Compute the intersection polygon between a plane and an AABB
///
/// Returns vertices and indices for rendering the slice, or None if no intersection.
/// The vertices are sorted to form a convex polygon in counter-clockwise order.
pub fn compute_plane_aabb_intersection(
    plane: &SlicePlane,
    aabb: &AABB,
) -> Option<(Vec<TileVertex>, Vec<u16>)> {
    let plane_pos = Vec3::from(plane.position);
    let plane_normal = Vec3::from(plane.normal);
    let min = aabb.min;
    let max = aabb.max;

    // 12 edges of the AABB
    let edges = [
        // Bottom face (y = min)
        (Vec3::new(min.x, min.y, min.z), Vec3::new(max.x, min.y, min.z)),
        (Vec3::new(max.x, min.y, min.z), Vec3::new(max.x, min.y, max.z)),
        (Vec3::new(max.x, min.y, max.z), Vec3::new(min.x, min.y, max.z)),
        (Vec3::new(min.x, min.y, max.z), Vec3::new(min.x, min.y, min.z)),
        // Top face (y = max)
        (Vec3::new(min.x, max.y, min.z), Vec3::new(max.x, max.y, min.z)),
        (Vec3::new(max.x, max.y, min.z), Vec3::new(max.x, max.y, max.z)),
        (Vec3::new(max.x, max.y, max.z), Vec3::new(min.x, max.y, max.z)),
        (Vec3::new(min.x, max.y, max.z), Vec3::new(min.x, max.y, min.z)),
        // Vertical edges
        (Vec3::new(min.x, min.y, min.z), Vec3::new(min.x, max.y, min.z)),
        (Vec3::new(max.x, min.y, min.z), Vec3::new(max.x, max.y, min.z)),
        (Vec3::new(max.x, min.y, max.z), Vec3::new(max.x, max.y, max.z)),
        (Vec3::new(min.x, min.y, max.z), Vec3::new(min.x, max.y, max.z)),
    ];

    let mut intersection_points = Vec::new();

    // Find intersections with each edge
    for (p0, p1) in edges.iter() {
        if let Some(t) = line_plane_intersection(*p0, *p1, plane_pos, plane_normal) {
            if (0.0..=1.0).contains(&t) {
                let point = p0.lerp(*p1, t);
                // Calculate 3D texture coordinate
                let texcoord = Vec3::new(
                    (point.x - min.x) / (max.x - min.x),
                    (point.y - min.y) / (max.y - min.y),
                    (point.z - min.z) / (max.z - min.z),
                );
                intersection_points.push((point, texcoord));
            }
        }
    }

    // Need at least 3 points for a polygon
    if intersection_points.len() < 3 {
        return None;
    }

    // Remove ALL duplicate points (not just consecutive ones). Compared as a fraction
    // of each axis: next to the diagonal, a thin box's opposite sides are the same.
    const TOLERANCE: f32 = 1e-5;
    let mut unique_points = Vec::new();
    for point in intersection_points {
        let is_duplicate = unique_points.iter().any(|(_, texcoord): &(Vec3, Vec3)| {
            texcoord.distance(point.1) < TOLERANCE
        });
        if !is_duplicate {
            unique_points.push(point);
        }
    }

    if unique_points.len() < 3 {
        return None;
    }

    let intersection_points = unique_points;

    // Sort points to form a convex polygon
    let sorted_points = sort_points_on_plane(&intersection_points, plane_normal);

    // Convert to vertices
    let vertices: Vec<TileVertex> = sorted_points
        .iter()
        .map(|(pos, tex)| TileVertex {
            position: [pos.x, pos.y, pos.z],
            texcoord: [tex.x, tex.y, tex.z],
        })
        .collect();

    // Generate indices as a triangle fan (0,1,2, 0,2,3, 0,3,4, ...)
    let mut indices = Vec::new();
    for i in 1..(vertices.len() - 1) {
        indices.push(0);
        indices.push(i as u16);
        indices.push((i + 1) as u16);
    }

    Some((vertices, indices))
}

/// Find the intersection point of a line segment with a plane
///
/// Returns t value where intersection = p0 + t * (p1 - p0)
fn line_plane_intersection(p0: Vec3, p1: Vec3, plane_pos: Vec3, plane_normal: Vec3) -> Option<f32> {
    let ray_dir = p1 - p0;
    let denom = plane_normal.dot(ray_dir);

    // Line is parallel to plane, whatever the length of either vector
    if denom.abs() <= 1e-6 * ray_dir.length() * plane_normal.length() {
        return None;
    }

    let t = plane_normal.dot(plane_pos - p0) / denom;
    Some(t)
}

/// Sort points to form a convex polygon in counter-clockwise order
fn sort_points_on_plane(points: &[(Vec3, Vec3)], plane_normal: Vec3) -> Vec<(Vec3, Vec3)> {
    if points.is_empty() {
        return Vec::new();
    }

    // Find centroid
    let centroid = points.iter().map(|(p, _)| *p).sum::<Vec3>() / points.len() as f32;

    // Create a coordinate system on the plane
    let up = if plane_normal.y.abs() < 0.9 {
        Vec3::Y
    } else {
        Vec3::X
    };

    let tangent_unnormalized = plane_normal.cross(up);
    let tangent = if tangent_unnormalized.length() > 1e-6 {
        tangent_unnormalized.normalize()
    } else {
        // Fallback if cross product is too small
        Vec3::X
    };

    let bitangent_unnormalized = plane_normal.cross(tangent);
    let bitangent = if bitangent_unnormalized.length() > 1e-6 {
        bitangent_unnormalized.normalize()
    } else {
        Vec3::Y
    };

    // Sort by angle around centroid
    let mut sorted = points.to_vec();
    sorted.sort_by(|(a, _), (b, _)| {
        let va = *a - centroid;
        let vb = *b - centroid;

        let angle_a = va.dot(tangent).atan2(va.dot(bitangent));
        let angle_b = vb.dot(tangent).atan2(vb.dot(bitangent));

        // Handle NaN safely
        angle_a.partial_cmp(&angle_b).unwrap_or(std::cmp::Ordering::Equal)
    });

    sorted
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slices_of_any_size_have_four_corners() {
        for size in [
            [1e4, 1e4, 100.0], [1e4, 1e4, 10.0], [1e5, 1e5, 0.1], // much thinner than wide
            [1e-4, 1e-4, 1e-5], [1e-4, 1e-4, 5e-7], [1e-9; 3], // micrometers, in meters
            [1.0; 3], [1e6; 3],
        ] {
            let size = Vec3::from(size);
            for normal in [Vec3::X, Vec3::Y, Vec3::Z] {
                for depth in [0.0, 0.5, 1.0] {
                    let plane = SlicePlane { position: (size * depth).into(), normal: normal.into() };
                    let (vertices, indices) =
                        compute_plane_aabb_intersection(&plane, &AABB::new(Vec3::ZERO, size))
                            .unwrap_or_else(|| panic!("no slice: {size} along {normal} at {depth}"));
                    assert_eq!((vertices.len(), indices.len()), (4, 6), "{size} along {normal} at {depth}");
                }
            }
        }
    }

    #[test]
    fn slices_through_corners_have_no_duplicates() {
        let count = |normal: [f32; 3]| {
            let plane = SlicePlane { position: [0.5; 3], normal };
            compute_plane_aabb_intersection(&plane, &AABB::new(Vec3::ZERO, Vec3::ONE)).unwrap().0.len()
        };
        assert_eq!(count([1.0, 1.0, 0.0]), 4); // along two edges
        assert_eq!(count([1.0, 1.0, 1.0]), 6);
        assert_eq!(count([1.0, 1.0, 2.0]), 4); // through two corners
    }
}
