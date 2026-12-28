//! Shared infrastructure for tile-based image rendering
//!
//! This module provides common types and utilities used by both simple and tiled
//! image strategies for managing and rendering image data in chunks/tiles.

use crate::visual::BlendMode;
use bytemuck::{Pod, Zeroable};
use glam::{Vec3, Vec4};
use std::sync::Arc;
use wgpu::{BindGroup, Buffer, Texture, TextureView};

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

/// Depth state for what is drawn with `mode`. Order-independent and
/// no-depth modes never write depth, so coplanar layers can't occlude each other.
pub fn depth_state(mode: BlendMode) -> wgpu::DepthStencilState {
    let (depth_write_enabled, depth_compare) = match mode {
        BlendMode::Normal | BlendMode::Opaque => (true, wgpu::CompareFunction::LessEqual),
        BlendMode::Additive => (false, wgpu::CompareFunction::LessEqual),
        BlendMode::NormalNoDepth
        | BlendMode::AdditiveNoDepth
        | BlendMode::OpaqueNoDepth
        | BlendMode::Minimum
        | BlendMode::Multiplicative => (false, wgpu::CompareFunction::Always),
    };
    wgpu::DepthStencilState {
        format: wgpu::TextureFormat::Depth24PlusStencil8,
        depth_write_enabled,
        depth_compare,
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
        match self.format {
            wgpu::TextureFormat::R8Unorm => 1,
            wgpu::TextureFormat::R16Float | wgpu::TextureFormat::R16Unorm => 2,
            wgpu::TextureFormat::R32Float | wgpu::TextureFormat::Rgba8Unorm => 4,
            wgpu::TextureFormat::Rgba16Float => 8,
            _ => 1,
        }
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

    pub fn center(&self) -> Vec3 {
        (self.min + self.max) * 0.5
    }

    pub fn size(&self) -> Vec3 {
        self.max - self.min
    }
}

/// A single tile of image data with associated GPU resources
///
/// Tiles are the fundamental rendering unit. A simple image has one tile,
/// while a large tiled image has many tiles. Each tile has its own texture
/// and geometry, but shares the rendering pipeline with other tiles.
pub struct Tile {
    /// Unique identifier for this tile
    pub key: TileKey,

    /// GPU texture containing the voxel data
    pub texture: Arc<Texture>,

    /// Texture view for binding
    pub texture_view: Arc<TextureView>,

    /// World-space bounding box for this tile
    pub bounds: AABB,

    /// Size of this tile in voxels (Z, Y, X)
    pub voxel_count: (u32, u32, u32),

    /// Physical size of each voxel in world units (Z, Y, X)
    pub voxel_size: (f32, f32, f32),

    /// LOD level (0 = highest resolution, higher = coarser)
    pub lod_level: usize,

    /// Last frame this tile was accessed (for LRU eviction)
    pub last_used_frame: u64,

    /// Bind group for this tile's resources (texture, sampler, uniforms)
    /// Created on-demand during rendering
    pub bind_group: Option<Arc<BindGroup>>,

    /// Vertex buffer containing the tile's geometry (slice intersection polygon)
    /// Updated when slice plane changes
    pub vertex_buffer: Option<Buffer>,

    /// Number of vertices currently in the vertex buffer
    pub vertex_count: u32,

    /// Index buffer for rendering the tile geometry
    pub index_buffer: Option<Buffer>,

    /// Whether this tile is a placeholder (no real data loaded yet)
    pub is_placeholder: bool,

    /// Debug visualization color (for debugging LOD levels or spatial structure)
    pub debug_color: Option<[f32; 3]>,
}

impl Tile {
    /// Create a new tile with the given parameters
    pub fn new(
        key: TileKey,
        texture: Arc<Texture>,
        texture_view: Arc<TextureView>,
        bounds: AABB,
        voxel_count: (u32, u32, u32),
        voxel_size: (f32, f32, f32),
        lod_level: usize,
    ) -> Self {
        Self {
            key,
            texture,
            texture_view,
            bounds,
            voxel_count,
            voxel_size,
            lod_level,
            last_used_frame: 0,
            bind_group: None,
            vertex_buffer: None,
            vertex_count: 0,
            index_buffer: None,
            is_placeholder: false,
            debug_color: None,
        }
    }

    /// Mark this tile as accessed in the current frame
    pub fn touch(&mut self, frame: u64) {
        self.last_used_frame = frame;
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
        TileKey { lod_level: self.lod_level, t: 0, z: self.z, y: self.y, x: self.x }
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
/// Layout must match `VTLodInfo` in `virtual_tile.wgsl`.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VTLodInfo {
    /// Number of tiles in (x, y, z) at this LOD (ceil).
    pub grid_dims: [u32; 3],
    pub _pad: u32,
    /// Extent of one tile in volume UV, per axis (x, y, z).
    pub tile_scale: [f32; 3],
    pub _pad2: f32,
    /// Voxels of this LOD per unit of volume UV, per axis (x, y, z). From the
    /// LOD-0 extent and this level's voxel size, so it needn't equal
    /// `volume_dims` when a pyramid level was rounded up or down.
    pub uv_to_voxel: [f32; 3],
    pub _pad3: f32,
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
            grid_dims: [1; 3], _pad: 0,
            tile_scale: [1.0; 3], _pad2: 0.0,
            uv_to_voxel: [1.0; 3], _pad3: 0.0,
            volume_dims: [1; 3], _pad4: 0,
            tile_dims: [1; 3], _pad5: 0,
        }
    }
}

/// Most clip planes that a visual can have. The shaders have this too.
pub const MAX_CLIP_PLANES: usize = 8;

/// Planes that cut away part of a visual, in its local space. A point is
/// visible if it's on the side that the normal points to, for every plane.
#[derive(Clone, Debug, Default)]
pub struct ClipPlanes {
    /// Unit normal and offset: visible where `dot(xyz, p) + w >= 0`.
    planes: Vec<Vec4>,
}

impl ClipPlanes {
    /// From positions and normals. Planes without a direction are ignored,
    /// as are those after the first [`MAX_CLIP_PLANES`].
    pub fn new(planes: &[[[f32; 3]; 2]]) -> Self {
        let planes = planes
            .iter()
            .filter_map(|&[position, normal]| {
                let normal = Vec3::from(normal).try_normalize()?;
                Some(normal.extend(-normal.dot(position.into())))
            })
            .take(MAX_CLIP_PLANES)
            .collect();
        Self { planes }
    }

    pub fn len(&self) -> usize {
        self.planes.len()
    }

    pub fn is_empty(&self) -> bool {
        self.planes.is_empty()
    }

    /// The planes as uploaded to a shader that works in local space.
    pub fn to_array(&self) -> [[f32; 4]; MAX_CLIP_PLANES] {
        self.map(|plane| plane)
    }

    /// The planes for coordinates that go from 0 to 1 across `aabb`.
    pub fn in_volume_uv(&self, aabb: &AABB) -> [[f32; 4]; MAX_CLIP_PLANES] {
        let (min, max) = (aabb.min, aabb.max);
        self.map(|plane| {
            let normal = plane.truncate();
            (normal * (max - min)).extend(plane.w + normal.dot(min))
        })
    }

    fn map(&self, f: impl Fn(Vec4) -> Vec4) -> [[f32; 4]; MAX_CLIP_PLANES] {
        let mut array = [[0.0; 4]; MAX_CLIP_PLANES];
        for (entry, &plane) in array.iter_mut().zip(&self.planes) {
            *entry = f(plane).into();
        }
        array
    }
}

/// Uniform block for the VT pipeline.
/// Layout must match `VTUniforms` in `vt_common.wgsl`.
///
/// Slot linearisation (cols-major, then rows, then layers):
///   col   = slot % atlas_cols
///   row   = (slot / atlas_cols) % atlas_rows
///   layer = slot / (atlas_cols * atlas_rows)
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct VTUniforms {
    pub atlas_cols: u32,
    pub atlas_rows: u32,
    pub lod_count: u32,
    pub contrast_min: f32,
    pub contrast_max: f32,
    /// Non-zero enables debug LOD tinting (green=LOD0, red=coarsest).
    pub debug_mode: u32,
    /// Width of the page table texture (for linear→2D index mapping in the shader).
    pub page_table_width: u32,
    /// CPU-computed ideal LOD for this frame (accounts for lod_bias and camera distance).
    /// The shader starts its page-table walk here rather than at LOD 0.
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
    /// 2 = LabelTable (integer ID → colormap entry). See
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
    pub clip_count: u32,
    /// Voxels of the next tiles that each atlas slot holds after its own, per axis.
    pub apron: u32,
    pub lods: [VTLodInfo; VT_MAX_LODS],
    /// Clip planes in volume UV; see [`ClipPlanes::in_volume_uv`].
    pub clip_planes: [[f32; 4]; MAX_CLIP_PLANES],
}

impl Default for VTUniforms {
    fn default() -> Self {
        Self {
            atlas_cols: 1,
            atlas_rows: 1,
            lod_count: 1,
            contrast_min: 0.0,
            contrast_max: 1.0,
            debug_mode: 0,
            page_table_width: 1,
            target_lod: 0,
            desired_t: 0,
            opacity: 1.0,
            color_mode: 0,
            label_seed: 0.0,
            display_colors: 0,
            interpolate: 0,
            clip_count: 0,
            apron: 0,
            lods: [VTLodInfo::default(); VT_MAX_LODS],
            clip_planes: [[0.0; 4]; MAX_CLIP_PLANES],
        }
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
    /// Stop accumulating once front-to-back alpha exceeds this. 0.95 is a good default;
    /// lower saves steps in dense regions, higher is more accurate.
    pub early_exit_alpha: f32,
    /// Voxel dimensions of the full volume at LOD 0 (x, y, z).
    pub lod0_dims: [u32; 3],
    /// 0=normal DVR, 1=LOD tint + tile wireframe, 2=atlas direct, 3=step heatmap.
    /// Only honoured by the translucent pipeline .
    pub debug_mode: u32,
    /// Isosurface threshold in contrast-normalised raw units (0..1). Used by fs_iso.
    pub iso_threshold: f32,
    /// Attenuated-MIP falloff coefficient per accumulated normalised density.
    /// Used by fs_mip; 0.0 makes it plain MIP.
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

/// Shared uniforms for tile rendering
///
/// These uniforms are used by both simple and tiled strategies.
#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct TileUniforms {
    /// Minimum value for contrast adjustment
    pub contrast_min: f32,

    /// Maximum value for contrast adjustment
    pub contrast_max: f32,

    /// Debug mode flag (0.0 = off, 1.0 = on)
    pub debug_mode: f32,

    pub _padding1: f32,

    /// Slice plane position in world space
    pub plane_position: [f32; 3],

    pub _padding2: f32,

    /// Slice plane normal vector
    pub plane_normal: [f32; 3],

    pub _padding3: f32,

    /// Volume size in voxels (Z, Y, X)
    pub volume_size: [f32; 3],

    pub _padding4: f32,

    /// Debug visualization color
    pub debug_color: [f32; 3],

    pub _padding5: f32,
}

impl Default for TileUniforms {
    fn default() -> Self {
        Self {
            contrast_min: 0.0,
            contrast_max: 1.0,
            debug_mode: 0.0,
            _padding1: 0.0,
            plane_position: [0.0, 0.0, 0.0],
            _padding2: 0.0,
            plane_normal: [0.0, 0.0, 1.0],
            _padding3: 0.0,
            volume_size: [1.0, 1.0, 1.0],
            _padding4: 0.0,
            debug_color: [1.0, 1.0, 1.0],
            _padding5: 0.0,
        }
    }
}

// ============================================================================
// Geometry Utilities
// ============================================================================

/// Represents a slice plane in 3D space
#[derive(Debug, Clone, Copy)]
pub struct SlicePlane {
    pub position: [f32; 3],
    pub normal: [f32; 3],
}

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
    fn clip_planes_are_the_same_in_volume_uv() {
        let planes = ClipPlanes::new(&[
            [[1.0, 2.0, 3.0], [0.0, 0.0, 0.0]], // no direction, so ignored
            [[1.0, 2.0, 3.0], [2.0, -1.0, 0.5]],
        ]);
        assert_eq!(planes.len(), 1);
        let aabb = AABB::new(Vec3::new(-1.0, 0.0, 2.0), Vec3::new(4.0, 8.0, 5.0));
        let local = Vec4::from(planes.to_array()[0]);
        let uv = Vec4::from(planes.in_volume_uv(&aabb)[0]);
        for point in [Vec3::new(1.0, 2.0, 3.0), Vec3::new(3.0, 1.0, 4.0), Vec3::new(0.0, 7.0, 2.5)] {
            let distance = local.dot(point.extend(1.0));
            let in_uv = (point - aabb.min) / (aabb.max - aabb.min);
            assert!((distance - uv.dot(in_uv.extend(1.0))).abs() < 1e-5);
        }
        assert!(local.dot(Vec4::new(1.0, 2.0, 3.0, 1.0)).abs() < 1e-6);
        assert!(local.dot(Vec4::new(2.0, 2.0, 3.0, 1.0)) > 0.0);
    }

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

    #[test]
    fn extra_clip_planes_are_ignored() {
        assert_eq!(ClipPlanes::new(&[[[0.0; 3], [1.0; 3]]; 12]).len(), MAX_CLIP_PLANES);
    }
}
