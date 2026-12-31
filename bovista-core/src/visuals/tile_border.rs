//! Tiles of a volume overlap by one voxel in the atlas, so that the GPU can
//! interpolate up to where the next tile takes over.
//!
//! A slot holds a tile, and after it on every axis, one layer of voxels of the
//! next tiles: its *apron*. Tiles arrive in any order. So each one takes what it
//! needs from those that are there, and gives what they lack to those before it.

use crate::packing::VoxelKind;
use crate::visuals::gpu_structs::TileData;

/// Steps (z, y, x) to the tiles that share a face, an edge or a corner with the
/// end of a tile.
pub const NEIGHBORS: [(u32, u32, u32); 7] =
    [(0, 0, 1), (0, 1, 0), (0, 1, 1), (1, 0, 0), (1, 0, 1), (1, 1, 0), (1, 1, 1)];

/// How the atlases of a visual store tiles.
#[derive(Clone, Debug)]
pub struct TileLayout {
    pub format: wgpu::TextureFormat,
    /// Size of the tiles of each level, along z, y and x.
    pub tile_sizes: Vec<(u32, u32, u32)>,
    /// That of the largest, without the apron.
    pub slot_size: (u32, u32, u32),
    /// How many voxels of the next tiles each slot holds, per axis: 1 or 0.
    pub apron: u32,
    /// Whether the shader needs to know what voxels are between.
    pub track_ranges: bool,
}

impl TileLayout {
    /// Size of a slot with the apron, along z, y and x.
    pub fn padded_size(&self) -> (u32, u32, u32) {
        let (d, h, w) = self.slot_size;
        (d + self.apron, h + self.apron, w + self.apron)
    }

    pub fn bytes_per_voxel(&self) -> usize {
        self.format.block_copy_size(None).unwrap_or(1) as usize
    }

    pub fn slot_bytes(&self) -> usize {
        let (d, h, w) = self.padded_size();
        d as usize * h as usize * w as usize * self.bytes_per_voxel()
    }

    /// Whether a tile has the atlas's format, isn't larger than those of its level, and
    /// has as many bytes as its shape says.
    pub fn fits(&self, lod_level: usize, tile: &TileData) -> bool {
        let Some(&(tile_d, tile_h, tile_w)) = self.tile_sizes.get(lod_level) else {
            return false;
        };
        let voxels = tile.z_shape as usize * tile.y_shape as usize * tile.x_shape as usize;
        tile.format == self.format
            && voxels > 0
            && tile.data.len() == voxels * self.bytes_per_voxel()
            && tile.x_shape <= tile_w
            && tile.y_shape <= tile_h
            && tile.z_shape <= tile_d
    }
}

/// The voxels at the start of a tile that go in the apron of the one before it.
pub struct Start {
    /// See [`NEIGHBORS`].
    pub step: (u32, u32, u32),
    /// Along z, y and x: one voxel thick towards that tile, and all of it in other directions.
    pub shape: (u32, u32, u32),
    pub bytes: Vec<u8>,
    pub range: ValueRange,
}

impl Start {
    fn new(tile: &TileData, step: (u32, u32, u32)) -> Self {
        let along = |step: u32, shape: u32| if step > 0 { 1 } else { shape };
        let shape = (along(step.0, tile.z_shape), along(step.1, tile.y_shape), along(step.2, tile.x_shape));
        let bpv = tile.bytes_per_voxel() as usize;
        let row = tile.x_shape as usize * bpv;
        let mut bytes = Vec::with_capacity(shape.0 as usize * shape.1 as usize * shape.2 as usize * bpv);
        for z in 0..shape.0 as usize {
            for y in 0..shape.1 as usize {
                let from = (z * tile.y_shape as usize + y) * row;
                bytes.extend_from_slice(&tile.data[from..from + shape.2 as usize * bpv]);
            }
        }
        Self { step, shape, range: ValueRange::of(&bytes, tile.format), bytes }
    }
}

/// A tile as the atlas takes it. Making one takes longer than uploading it, so that's done
/// where tiles are pushed, usually in threads of their own.
pub struct PreparedTile {
    /// Those of a whole slot.
    pub bytes: Vec<u8>,
    /// Without what's added to fill the slot, along z, y and x.
    pub shape: (u32, u32, u32),
    /// If ranges are tracked.
    pub range: Option<ValueRange>,
    /// If there's an apron.
    pub starts: Vec<Start>,
}

impl PreparedTile {
    /// `tile` has to fit the layout. The apron repeats the last voxels, until there's a next tile.
    pub fn new(tile: TileData, layout: &TileLayout) -> Self {
        Self {
            shape: (tile.z_shape, tile.y_shape, tile.x_shape),
            range: layout.track_ranges.then(|| ValueRange::of(&tile.data, tile.format)),
            starts: if layout.apron > 0 { NEIGHBORS.map(|step| Start::new(&tile, step)).into() } else { vec![] },
            bytes: slot_bytes(tile, layout),
        }
    }

    /// Put the start of a next tile in the apron.
    pub fn fill_apron(&mut self, start: &Start, layout: &TileLayout) {
        let bpv = layout.bytes_per_voxel();
        let (_, slot_h, slot_w) = layout.padded_size();
        let (row, layer) = (slot_w as usize * bpv, slot_w as usize * slot_h as usize * bpv);
        let (d, h, w) = self.shape;
        // Shaders don't read past the end of the volume, which is where these differ.
        let along = |step: u32, own: u32, next: u32| if step > 0 { 1 } else { own.min(next) } as usize;
        let length = along(start.step.2, w, start.shape.2) * bpv;
        let origin = (start.step.0 * d) as usize * layer
            + (start.step.1 * h) as usize * row
            + (start.step.2 * w) as usize * bpv;
        for z in 0..along(start.step.0, d, start.shape.0) {
            for y in 0..along(start.step.1, h, start.shape.1) {
                let from = (z * start.shape.1 as usize + y) * start.shape.2 as usize * bpv;
                let to = origin + z * layer + y * row;
                self.bytes[to..to + length].copy_from_slice(&start.bytes[from..from + length]);
            }
        }
        self.range = self.range.map(|range| range.joined(start.range));
    }
}

/// The bytes of a slot with a tile. The rest is 0, except for the apron.
fn slot_bytes(tile: TileData, layout: &TileLayout) -> Vec<u8> {
    let bpv = layout.bytes_per_voxel();
    let [d, h, w] = [tile.z_shape as usize, tile.y_shape as usize, tile.x_shape as usize];
    let (_, slot_h, slot_w) = layout.padded_size();
    let (row, layer) = (slot_w as usize * bpv, slot_w as usize * slot_h as usize * bpv);
    if tile.data.len() == layout.slot_bytes() {
        return tile.data;
    }
    let mut slot = vec![0u8; layout.slot_bytes()];
    for z in 0..d {
        for y in 0..h {
            let from = (z * h + y) * w * bpv;
            let to = z * layer + y * row;
            slot[to..to + w * bpv].copy_from_slice(&tile.data[from..from + w * bpv]);
            if layout.apron > 0 {
                slot.copy_within(to + (w - 1) * bpv..to + w * bpv, to + w * bpv);
            }
        }
        if layout.apron > 0 {
            slot.copy_within(z * layer + (h - 1) * row..z * layer + h * row, z * layer + h * row);
        }
    }
    if layout.apron > 0 {
        slot.copy_within((d - 1) * layer..d * layer, d * layer);
    }
    slot
}

/// What the voxels of a tile are between, for the shader to skip those that can't show.
#[derive(Copy, Clone, Debug, PartialEq)]
pub enum ValueRange {
    /// See [`value_range`].
    Values(f32, f32),
    /// The lowest and highest label.
    Ids(u32, u32),
}

impl ValueRange {
    /// For tiles without a known range: they're never skipped.
    pub(crate) fn any(kind: VoxelKind) -> Self {
        match kind {
            VoxelKind::Ids => Self::Ids(u32::MIN, u32::MAX),
            VoxelKind::Values | VoxelKind::Colors => Self::Values(f32::MIN, f32::MAX),
        }
    }

    pub fn of(bytes: &[u8], format: wgpu::TextureFormat) -> Self {
        let ids = |(low, high)| Self::Ids(low, high);
        match format {
            wgpu::TextureFormat::R8Uint => ids(extremes(bytes, |[id]: [u8; 1]| id.into(), u32::MAX, 0)),
            wgpu::TextureFormat::R16Uint => ids(extremes(bytes, |id| u16::from_le_bytes(id).into(), u32::MAX, 0)),
            wgpu::TextureFormat::R32Uint => ids(extremes(bytes, u32::from_le_bytes, u32::MAX, 0)),
            _ => {
                let (low, high) = value_range(bytes, format);
                Self::Values(low, high)
            }
        }
    }

    /// That of both together. They have to be of the same kind.
    pub fn joined(self, other: Self) -> Self {
        match (self, other) {
            (Self::Values(low, high), Self::Values(a, b)) => Self::Values(low.min(a), high.max(b)),
            (Self::Ids(low, high), Self::Ids(a, b)) => Self::Ids(low.min(a), high.max(b)),
            _ => unreachable!("an atlas has one format"),
        }
    }

    /// As in the page table.
    pub fn to_bits(self) -> [u32; 2] {
        match self {
            Self::Values(low, high) => [low.to_bits(), high.to_bits()],
            Self::Ids(low, high) => [low, high],
        }
    }
}

/// The lowest and highest of some voxels, as the shader reads them. NaNs don't
/// count; if there's nothing else, the first is higher than the second.
///
/// For colors, it's about their luminance times alpha, also after blending any of
/// them, or those of two tiles whose ranges were joined. The first is higher than the
/// second if there's no color at all.
fn value_range(bytes: &[u8], format: wgpu::TextureFormat) -> (f32, f32) {
    // Shaders can't count on infinities.
    let finite = |v: f32| v.clamp(f32::MIN, f32::MAX);
    match format {
        wgpu::TextureFormat::R32Float => {
            let (low, high) = extremes(bytes, f32::from_le_bytes, f32::MAX, f32::MIN);
            (finite(low), finite(high))
        }
        wgpu::TextureFormat::R16Unorm => {
            let (low, high) = extremes(bytes, u16::from_le_bytes, u16::MAX, u16::MIN);
            (low as f32 / u16::MAX as f32, high as f32 / u16::MAX as f32)
        }
        wgpu::TextureFormat::R8Unorm => {
            let (low, high) = extremes(bytes, |[v]: [u8; 1]| v, u8::MAX, u8::MIN);
            (low as f32 / u8::MAX as f32, high as f32 / u8::MAX as f32)
        }
        wgpu::TextureFormat::Rgba8Unorm => {
            // Integers are faster to compare than floats.
            const WEIGHTS: [u32; 3] = [2126, 7152, 722];
            let (low, high) = extremes(bytes, |c: [u8; 4]| {
                WEIGHTS[0] * c[0] as u32 + WEIGHTS[1] * c[1] as u32 + WEIGHTS[2] * c[2] as u32
            }, u32::MAX, u32::MIN);
            let (alpha, _) = extremes(bytes, |c: [u8; 4]| c[3], u8::MAX, u8::MIN);
            let scale = 10000.0 * u8::MAX as f32;
            color_range(bytes, alpha == u8::MAX, low as f32 / scale, high as f32 / scale)
        }
        wgpu::TextureFormat::Rgba16Float => {
            let channel = |c: &[u8; 8], i: usize| half::f16::from_le_bytes([c[2 * i], c[2 * i + 1]]).to_f32();
            let (low, high) = extremes(bytes, |c: [u8; 8]| {
                0.2126 * channel(&c, 0) + 0.7152 * channel(&c, 1) + 0.0722 * channel(&c, 2)
            }, f32::MAX, f32::MIN);
            let (alpha, _) = extremes(bytes, |c: [u8; 8]| channel(&c, 3), 1.0, 0.0);
            color_range(bytes, alpha == 1.0, low, high)
        }
        _ => {
            // Without their sign, half floats sort like integers. Those are much
            // faster to compare.
            const INFINITY: i16 = 0x7c00;
            // NaNs become a value that's never the highest, or never the lowest.
            let sortable = |b: [u8; 2], nan: i16| {
                let bits = i16::from_le_bytes(b);
                let size = bits & i16::MAX;
                if size > INFINITY { nan } else if bits < 0 { -size } else { size }
            };
            let (low, _) = extremes(bytes, |b| sortable(b, i16::MAX), i16::MAX, i16::MIN);
            let (_, high) = extremes(bytes, |b| sortable(b, i16::MIN), i16::MAX, i16::MIN);
            if low > high {
                return (f32::MAX, f32::MIN);
            }
            let value = |v: i16| {
                let size = half::f16::from_bits(v.unsigned_abs()).to_f32();
                finite(if v < 0 { -size } else { size })
            };
            (value(low), value(high))
        }
    }
}

/// See [`value_range`]; `low` and `high` are of the luminance alone. Blending goes for
/// luminance and alpha separately, so a dark opaque voxel next to a bright clear one
/// makes something brighter than both.
fn color_range(bytes: &[u8], is_opaque: bool, low: f32, high: f32) -> (f32, f32) {
    // The GPU may round differently.
    const MARGIN: f32 = 1e-5;
    let (low, high) = (low - MARGIN * low.abs(), high + MARGIN * high.abs());
    if is_opaque {
        (low, high)
    } else if bytes.iter().all(|&b| b == 0) {
        (0.0, -1.0)
    } else {
        (low.min(0.0), high.max(0.0))
    }
}

/// The extremes of the numbers in `bytes`, starting from `low` and `high`. Goes
/// through them side by side in lanes, which compilers can turn into vector code.
fn extremes<const N: usize, T: Copy + PartialOrd>(
    bytes: &[u8], read: impl Fn([u8; N]) -> T, low: T, high: T,
) -> (T, T) {
    const LANES: usize = 16;
    let (mut lows, mut highs) = ([low; LANES], [high; LANES]);
    let (numbers, _) = bytes.as_chunks::<N>();
    for group in numbers.chunks(LANES) {
        for ((number, low), high) in group.iter().zip(&mut lows).zip(&mut highs) {
            let v = read(*number);
            *low = if v < *low { v } else { *low };
            *high = if v > *high { v } else { *high };
        }
    }
    let lowest = lows.into_iter().fold(low, |a, b| if b < a { b } else { a });
    let highest = highs.into_iter().fold(high, |a, b| if b > a { b } else { a });
    (lowest, highest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::packing::half_float_colors;
    use wgpu::TextureFormat;

    /// The tile at `index` of a volume with these voxels: z * 100 + y * 10 + x.
    fn tile(index: [u32; 3], size: u32, volume: u32) -> TileData {
        let range = |i: u32| i * size..((i + 1) * size).min(volume);
        let mut data = Vec::new();
        for z in range(index[0]) {
            for y in range(index[1]) {
                for x in range(index[2]) {
                    data.extend_from_slice(&((z * 100 + y * 10 + x) as f32).to_le_bytes());
                }
            }
        }
        let n = |i: u32| range(i).len() as u32;
        TileData {
            data, z_shape: n(index[0]), y_shape: n(index[1]), x_shape: n(index[2]),
            format: TextureFormat::R32Float,
        }
    }

    fn layout() -> TileLayout {
        TileLayout {
            format: TextureFormat::R32Float,
            tile_sizes: vec![(4, 4, 4)],
            slot_size: (4, 4, 4),
            apron: 1,
            track_ranges: true,
        }
    }

    fn value(slot: &[u8], [z, y, x]: [usize; 3]) -> f32 {
        let i = ((z * 5 + y) * 5 + x) * 4;
        f32::from_le_bytes(slot[i..i + 4].try_into().unwrap())
    }

    #[test]
    fn aprons_hold_the_start_of_the_next_tiles() {
        // two tiles of four, the last with only three voxels
        let mut first = PreparedTile::new(tile([0, 0, 0], 4, 7), &layout());
        for step in NEIGHBORS {
            let next = PreparedTile::new(tile([step.0, step.1, step.2], 4, 7), &layout());
            let start = next.starts.iter().find(|start| start.step == step).unwrap();
            first.fill_apron(start, &layout());
        }
        assert_eq!(first.range, Some(ValueRange::Values(0.0, 444.0)));
        let slot = first.bytes;
        for z in 0..5 {
            for y in 0..5 {
                for x in 0..5 {
                    assert_eq!(value(&slot, [z, y, x]), (z * 100 + y * 10 + x) as f32);
                }
            }
        }
    }

    #[test]
    fn aprons_repeat_the_last_voxels_without_a_next_tile() {
        let PreparedTile { bytes: slot, range, .. } = PreparedTile::new(tile([1, 1, 1], 4, 7), &layout());
        assert_eq!(range, Some(ValueRange::Values(444.0, 666.0)));
        assert_eq!(value(&slot, [0, 0, 0]), 444.0);
        assert_eq!(value(&slot, [3, 3, 3]), 666.0);
        assert_eq!(value(&slot, [0, 1, 3]), 456.0);
    }

    #[test]
    fn ranges() {
        let f16s = |v: &[f32]| -> Vec<u8> {
            v.iter().flat_map(|&v| half::f16::from_f32(v).to_le_bytes()).collect()
        };
        assert_eq!(value_range(&f16s(&[1.5, -2.0, f32::NAN, 0.25]), TextureFormat::R16Float), (-2.0, 1.5));
        assert_eq!(value_range(&f16s(&[-3.0, -2.0]), TextureFormat::R16Float), (-3.0, -2.0));
        let (low, high) = value_range(&f16s(&[f32::NAN]), TextureFormat::R16Float);
        assert!(low > high);
        let f32s: Vec<u8> = [3.0f32, f32::NAN, -1.0].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(value_range(&f32s, TextureFormat::R32Float), (-1.0, 3.0));
        let u16s: Vec<u8> = [0u16, 65535].iter().flat_map(|v| v.to_le_bytes()).collect();
        assert_eq!(value_range(&u16s, TextureFormat::R16Unorm), (0.0, 1.0));
        assert_eq!(value_range(&[51, 255, 102], TextureFormat::R8Unorm), (0.2, 1.0));
    }

    #[test]
    fn label_ranges_are_exact() {
        let u32s: Vec<u8> = [16_777_217u32, u32::MAX].iter().flat_map(|v| v.to_le_bytes()).collect();
        let range = ValueRange::of(&u32s, TextureFormat::R32Uint);
        assert_eq!(range, ValueRange::Ids(16_777_217, u32::MAX));
        assert_eq!(range.to_bits(), [16_777_217, u32::MAX]);
        assert_eq!(ValueRange::of(&[1, 2, 0, 1], TextureFormat::R16Uint), ValueRange::Ids(256, 513));
        assert_eq!(ValueRange::of(&[7, 3], TextureFormat::R8Uint), ValueRange::Ids(3, 7));
    }

    #[test]
    fn color_ranges() {
        let close = |(low, high): (f32, f32), expected: (f32, f32)| {
            assert!((low - expected.0).abs() < 1e-3 && (high - expected.1).abs() < 1e-3, "{low} {high}");
        };
        let white = [255u8; 4];
        for format in [TextureFormat::Rgba8Unorm, TextureFormat::Rgba16Float] {
            let range = |colors: &[[u8; 4]]| {
                let bytes = colors.as_flattened();
                let floats: Vec<f32> = bytes.iter().map(|&v| v as f32 / 255.0).collect();
                match format {
                    TextureFormat::Rgba8Unorm => value_range(bytes, format),
                    _ => value_range(&half_float_colors(&floats, 4), format),
                }
            };
            close(range(&[white, [255, 0, 0, 255]]), (0.2126, 1.0));
            // blending these gives something brighter than both
            close(range(&[[255, 255, 255, 0], [0, 0, 0, 255]]), (0.0, 1.0));
            let (low, high) = range(&[[0; 4]; 20]);
            assert!(low > high);
            assert!(range(&[white]).1 >= 1.0);
        }
    }
}
