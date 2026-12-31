/* tslint:disable */
/* eslint-disable */

/**
 * What becomes of see-through surfaces that are behind each other. That's visuals with
 * `BlendMode.Normal`, except volumes that fill space.
 *
 * - `inOrder`: They're blended in the order they are drawn in, and what's drawn after
 *   something in front of it is hidden. The fastest.
 * - `weighted`: Their average color, in which what's near the camera counts for more. Fast,
 *   however many there are, but only approximate.
 * - `peeled`: The nearest `layers` at each pixel are blended from back to front, which is
 *   exact. Those behind them are left out. Draws everything but volumes once per
 *   layer.
 */
export type Transparency =
| { type: 'inOrder' }
| { type: 'weighted' }
| {
    type: 'peeled',
    /** By default 4, at most 32. */
    layers?: number,
    /**
     * Whether labels and isosurfaces also show their own surfaces behind the first, each of
     * which takes a layer. By default false.
     */
    innerSurfaces?: boolean,
};



/** How a `Volume` is drawn, with the settings that has. */
export type VolumeRendering =
| {
    type: 'translucent',
    /** Opacity per world unit, for the colormap's alpha. By default 0.01. */
    densityScale?: number,
    /** Opacity at which rays stop. By default 0.9. */
    earlyExitAlpha?: number,
    /** Shows how it's drawn. */
    debug?: 'lodTint' | 'atlas' | 'steps' | null,
}
| {
    type: 'mip',
    /** More than 0, the default, makes what's near the camera stand out. */
    attenuation?: number,
    /**
     * Whether the colormap's alpha counts, instead of being opaque. By default false.
     * If it does, it's drawn around what's inside the volume.
     */
    colormapAlpha?: boolean,
}
| {
    type: 'minip',
    /** Whether the colormap's alpha counts, instead of being opaque. By default false. */
    colormapAlpha?: boolean,
}
| {
    type: 'average',
    /** Whether the colormap's alpha counts, instead of being opaque. By default false. */
    colormapAlpha?: boolean,
}
| {
    type: 'iso',
    /** From 0 to 1 within the contrast limits. By default 0.5. */
    threshold?: number,
    /**
     * Red, green and blue from 0 to 1, by default white, which are taken like those of
     * a colormap. Or that of its value in the colormap: opaque with 'colormap', as
     * opaque as the colormap says with 'colormapAlpha'.
     */
    color?: readonly [number, number, number] | 'colormap' | 'colormapAlpha',
};



/**
 * How a visual composites with the framebuffer. `Additive` (order-independent)
 * is the basis for multi-channel compositing.
 */
export enum BlendMode {
    Normal = 0,
    Additive = 1,
    /**
     * Like Normal but ignores depth: visuals composite in scene order.
     */
    NormalNoDepth = 2,
    /**
     * Replace what's already drawn.
     */
    Opaque = 3,
    /**
     * Per-channel minimum with what's already drawn.
     */
    Minimum = 4,
    /**
     * Per-channel product with what's already drawn.
     */
    Multiplicative = 5,
    /**
     * Like Additive but ignores depth.
     */
    AdditiveNoDepth = 6,
    /**
     * Like Opaque but ignores depth.
     */
    OpaqueNoDepth = 7,
}

/**
 * A convex shape for `setClipRegion`, which can be open to infinity. Any number of visuals
 * can have the same one. All coordinates are [x, y, z].
 */
export class ClipRegion {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * A box along the axes, between two opposite corners.
     */
    static box(min: Float32Array, max: Float32Array): ClipRegion;
    /**
     * Whether a point is inside, in the coordinates of the region.
     */
    contains(point: Float32Array): boolean;
    /**
     * What's in both. It's an error if that has more than 32 planes and neither is closed.
     */
    intersect(other: ClipRegion): ClipRegion;
    /**
     * The inside of a closed convex mesh: three values per vertex, and three indices of
     * vertices per triangle, in any order. It's an error if the mesh has holes or dents.
     */
    static mesh(vertices: Float32Array, faces: Uint32Array): ClipRegion;
    /**
     * What's in front of all planes, up to 32. There are six values for each: a position and
     * a normal. The side that the normal points to is inside.
     */
    static planes(planes: Float32Array): ClipRegion;
    /**
     * What's within half of `thickness` from a plane.
     */
    static slab(position: Float32Array, normal: Float32Array, thickness: number): ClipRegion;
    static sphere(center: Float32Array, radius: number): ClipRegion;
    /**
     * Where a transform takes the region, as for `setTransform`: from the space of a visual's
     * data to world space, given that of the visual.
     */
    transformed(matrix: Float32Array): ClipRegion;
}

/**
 * Vertices drawn by a shader of your own.
 */
export class Custom {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Create a visual with a WGSL shader, which has the entry points `vs_main` and `fs_main`,
     * and the camera at `@group(0) @binding(0)`. Fails if anything is wrong with it.
     *
     * `vertex_data` is the bytes of all vertices, such as `new Uint8Array(floats.buffer)`.
     * `topology` is "point_list", "line_list", "line_strip", "triangle_list" or
     * "triangle_strip".
     */
    static new(viewer: Viewer, shader_source: string, vertex_data: Uint8Array, vertex_layout: VertexBufferLayout, topology: string): Promise<Custom>;
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
}

/**
 * A slice of a volume.
 */
export class Image {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    /**
     * Returns [loaded, visible] tile counts.
     */
    getStats(): Uint32Array;
    /**
     * `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm" for
     * values, "rgba8unorm" or "rgba16float" for colors, and "r8uint", "r16uint"
     * (default) or "r32uint" for labels, which can't have any other.
     * r32float holds uint16 and float32 data exactly at twice the
     * memory. r16unorm holds uint16 data exactly at no extra memory;
     * where the device doesn't support it, it means r32float.
     * Both take tiles through `setChunkDataF32` and `setChunkDataU16`.
     * r8unorm holds uint8 data exactly at half the memory, and takes it through
     * `setChunkDataU8` too.
     * rgba8unorm takes them through `setChunkDataRgba8`, and rgba16float
     * through `setChunkDataRgbaF32`. Contrast limits and the colormap then
     * apply to each channel.
     * Those for labels hold IDs up to 255, 65535 and 4294967295, through
     * `setChunkDataU8`, `setChunkDataU16` and `setChunkDataU32`.
     *
     * This takes the `LevelMetadata` objects: make new ones for another visual.
     */
    constructor(viewer: Viewer, levels: LevelMetadata[], max_tiles: number, atlas_count?: number | null, atlas_format?: string | null);
    /**
     * Number of tiles that were pushed but not uploaded yet. If this is
     * nonzero after a frame, draw another one to show more of them.
     */
    pendingCount(): number;
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Provide float32 tile data, stored as is (rounded to half floats
     * in an r16float atlas): contrast limits are in the data's units. Labels
     * don't take it.
     */
    setChunkDataF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide color tile data for an rgba8unorm atlas: `channels` (3 or 4) bytes
     * per voxel, with straight alpha. For the contrast limits, 0 to 255 maps to
     * [0, 1].
     */
    setChunkDataRgba8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide color tile data for an rgba16float atlas: `channels` (3 or 4) values
     * per voxel, with straight alpha in 0 to 1. They're rounded to half floats,
     * and contrast limits are in the data's units.
     */
    setChunkDataRgbaF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide uint16 tile data. In an r16float atlas, the full u16 range
     * maps to [0, 1]. Others store it as is, so that contrast limits are in the
     * data's units. It's an error if a label doesn't fit in the atlas.
     */
    setChunkDataU16(lod: number, t: number, z: number, y: number, x: number, data: Uint16Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint32 tile data for labels. It's an error if one doesn't fit in the
     * atlas; r32uint ones hold all.
     */
    setChunkDataU32(lod: number, t: number, z: number, y: number, x: number, data: Uint32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint8 tile data. In an r16float atlas, the full u8 range maps to
     * [0, 1]. An r8unorm one and those of labels store it as is.
     */
    setChunkDataU8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Set a colormap LUT (Uint8Array of 1024 bytes: 256 RGBA entries, values 0-255).
     * Pass a zero-length array to reset to grayscale, or to many colors for labels.
     * Any other length is an error.
     */
    setColormap(rgba: Uint8Array): void;
    /**
     * The values that the ends of the colormap stand for. Labels ignore this.
     */
    setContrast(min: number, max: number): void;
    /**
     * Enable or disable debug LOD tinting (green=LOD0, red=coarsest).
     */
    setDebugMode(enabled: boolean): void;
    /**
     * Show timepoint `t`, the `t` of `wantedKeys()` and
     * `setChunkData*`. Tiles of other timepoints stay cached.
     */
    setDesiredTimepoint(t: number): void;
    /**
     * Treat colormap colors as display (sRGB) values and output them
     * unchanged. By default they are linear light and get encoded.
     */
    setDisplayColors(enabled: boolean): void;
    /**
     * Blend neighboring voxels linearly instead of showing the nearest
     * one (the default). Labels ignore this.
     */
    setInterpolation(linear: boolean): void;
    /**
     * LOD bias: positive = prefer finer LOD, negative = prefer coarser.
     */
    setLodBias(bias: number): void;
    /**
     * How much to upload per frame (32 MB by default), or undefined for all that's
     * there. At least one tile always goes, and small ones count as 512 KB.
     */
    setMaxBytesPerFrame(bytes?: number | null): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Also ask for the tiles of the next `lookahead` timepoints, of `t_count` in
     * all, once those of the one that's shown are there. None by default.
     * `wantedKeys()` has them last, with how many timepoints ahead they are as the
     * priority.
     */
    setPrefetch(lookahead: number, t_count: number): void;
    /**
     * Set an oblique slice plane from two angles + an offset about `center`,
     * returning the resulting unit normal `[nx, ny, nz]` — pass it to
     * `Viewer.alignCameraToSlice` to face the slice head-on.
     */
    setSliceFromAngles(cx: number, cy: number, cz: number, angle_x: number, angle_y: number, offset: number): Float32Array;
    /**
     * Set an arbitrary slice plane from a point and normal.
     */
    setSlicePlane(px: number, py: number, pz: number, nx: number, ny: number, nz: number): void;
    /**
     * Show the slice at this X.
     */
    setSliceX(x: number): void;
    /**
     * Show the slice at this Y.
     */
    setSliceY(y: number): void;
    /**
     * Show the slice at this Z, in the space of the data (see `voxel_size`).
     */
    setSliceZ(z: number): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
    /**
     * Snapshot of the tile keys bovista currently wants. Returned as a
     * flat Uint32Array `[lod, t, z, y, x, priority, lod, t, ...]`
     * sorted by priority.
     */
    wantedKeys(): Uint32Array;
}

/**
 * The surface of a 3D segmentation, with a color for each label.
 */
export class LabelVolume {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    /**
     * Returns [loaded, visible] tile counts.
     */
    getStats(): Uint32Array;
    /**
     * `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm" for
     * values, "rgba8unorm" or "rgba16float" for colors, and "r8uint", "r16uint"
     * (default) or "r32uint" for labels, which can't have any other.
     * r32float holds uint16 and float32 data exactly at twice the
     * memory. r16unorm holds uint16 data exactly at no extra memory;
     * where the device doesn't support it, it means r32float.
     * Both take tiles through `setChunkDataF32` and `setChunkDataU16`.
     * r8unorm holds uint8 data exactly at half the memory, and takes it through
     * `setChunkDataU8` too.
     * rgba8unorm takes them through `setChunkDataRgba8`, and rgba16float
     * through `setChunkDataRgbaF32`. Contrast limits and the colormap then
     * apply to each channel.
     * Those for labels hold IDs up to 255, 65535 and 4294967295, through
     * `setChunkDataU8`, `setChunkDataU16` and `setChunkDataU32`.
     *
     * This takes the `LevelMetadata` objects: make new ones for another visual.
     */
    constructor(viewer: Viewer, levels: LevelMetadata[], max_tiles: number, atlas_count?: number | null, atlas_format?: string | null);
    /**
     * Number of tiles that were pushed but not uploaded yet. If this is
     * nonzero after a frame, draw another one to show more of them.
     */
    pendingCount(): number;
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Provide float32 tile data, stored as is (rounded to half floats
     * in an r16float atlas): contrast limits are in the data's units. Labels
     * don't take it.
     */
    setChunkDataF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide color tile data for an rgba8unorm atlas: `channels` (3 or 4) bytes
     * per voxel, with straight alpha. For the contrast limits, 0 to 255 maps to
     * [0, 1].
     */
    setChunkDataRgba8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide color tile data for an rgba16float atlas: `channels` (3 or 4) values
     * per voxel, with straight alpha in 0 to 1. They're rounded to half floats,
     * and contrast limits are in the data's units.
     */
    setChunkDataRgbaF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide uint16 tile data. In an r16float atlas, the full u16 range
     * maps to [0, 1]. Others store it as is, so that contrast limits are in the
     * data's units. It's an error if a label doesn't fit in the atlas.
     */
    setChunkDataU16(lod: number, t: number, z: number, y: number, x: number, data: Uint16Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint32 tile data for labels. It's an error if one doesn't fit in the
     * atlas; r32uint ones hold all.
     */
    setChunkDataU32(lod: number, t: number, z: number, y: number, x: number, data: Uint32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint8 tile data. In an r16float atlas, the full u8 range maps to
     * [0, 1]. An r8unorm one and those of labels store it as is.
     */
    setChunkDataU8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Set a colormap LUT (Uint8Array of 1024 bytes: 256 RGBA entries, values 0-255).
     * Pass a zero-length array to reset to grayscale, or to many colors for labels.
     * Any other length is an error.
     */
    setColormap(rgba: Uint8Array): void;
    /**
     * The values that the ends of the colormap stand for. Labels ignore this.
     */
    setContrast(min: number, max: number): void;
    /**
     * Show timepoint `t`, the `t` of `wantedKeys()` and
     * `setChunkData*`. Tiles of other timepoints stay cached.
     */
    setDesiredTimepoint(t: number): void;
    /**
     * Treat colormap colors as display (sRGB) values and output them
     * unchanged. By default they are linear light and get encoded.
     */
    setDisplayColors(enabled: boolean): void;
    /**
     * Blend neighboring voxels linearly instead of showing the nearest
     * one (the default). Labels ignore this.
     */
    setInterpolation(linear: boolean): void;
    /**
     * Reshuffle the label→color mapping (napari "shuffle colors").
     */
    setLabelSeed(seed: number): void;
    /**
     * Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
     * ID `i` gets entry `i`. Alpha 0 makes a label background.
     */
    setLabelTable(rgba: Uint8Array): void;
    /**
     * LOD bias: positive = prefer finer LOD, negative = prefer coarser.
     */
    setLodBias(bias: number): void;
    /**
     * How much to upload per frame (32 MB by default), or undefined for all that's
     * there. At least one tile always goes, and small ones count as 512 KB.
     */
    setMaxBytesPerFrame(bytes?: number | null): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Also ask for the tiles of the next `lookahead` timepoints, of `t_count` in
     * all, once those of the one that's shown are there. None by default.
     * `wantedKeys()` has them last, with how many timepoints ahead they are as the
     * priority.
     */
    setPrefetch(lookahead: number, t_count: number): void;
    /**
     * Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
     */
    setRelativeStepSize(step: number): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
    /**
     * Snapshot of the tile keys bovista currently wants. Returned as a
     * flat Uint32Array `[lod, t, z, y, x, priority, lod, t, ...]`
     * sorted by priority.
     */
    wantedKeys(): Uint32Array;
}

/**
 * A slice of a segmentation: voxels are integer IDs, each with a color of its own, and 0
 * is transparent.
 */
export class Labels {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    /**
     * Returns [loaded, visible] tile counts.
     */
    getStats(): Uint32Array;
    /**
     * `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm" for
     * values, "rgba8unorm" or "rgba16float" for colors, and "r8uint", "r16uint"
     * (default) or "r32uint" for labels, which can't have any other.
     * r32float holds uint16 and float32 data exactly at twice the
     * memory. r16unorm holds uint16 data exactly at no extra memory;
     * where the device doesn't support it, it means r32float.
     * Both take tiles through `setChunkDataF32` and `setChunkDataU16`.
     * r8unorm holds uint8 data exactly at half the memory, and takes it through
     * `setChunkDataU8` too.
     * rgba8unorm takes them through `setChunkDataRgba8`, and rgba16float
     * through `setChunkDataRgbaF32`. Contrast limits and the colormap then
     * apply to each channel.
     * Those for labels hold IDs up to 255, 65535 and 4294967295, through
     * `setChunkDataU8`, `setChunkDataU16` and `setChunkDataU32`.
     *
     * This takes the `LevelMetadata` objects: make new ones for another visual.
     */
    constructor(viewer: Viewer, levels: LevelMetadata[], max_tiles: number, atlas_count?: number | null, atlas_format?: string | null);
    /**
     * Number of tiles that were pushed but not uploaded yet. If this is
     * nonzero after a frame, draw another one to show more of them.
     */
    pendingCount(): number;
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Provide float32 tile data, stored as is (rounded to half floats
     * in an r16float atlas): contrast limits are in the data's units. Labels
     * don't take it.
     */
    setChunkDataF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide color tile data for an rgba8unorm atlas: `channels` (3 or 4) bytes
     * per voxel, with straight alpha. For the contrast limits, 0 to 255 maps to
     * [0, 1].
     */
    setChunkDataRgba8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide color tile data for an rgba16float atlas: `channels` (3 or 4) values
     * per voxel, with straight alpha in 0 to 1. They're rounded to half floats,
     * and contrast limits are in the data's units.
     */
    setChunkDataRgbaF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide uint16 tile data. In an r16float atlas, the full u16 range
     * maps to [0, 1]. Others store it as is, so that contrast limits are in the
     * data's units. It's an error if a label doesn't fit in the atlas.
     */
    setChunkDataU16(lod: number, t: number, z: number, y: number, x: number, data: Uint16Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint32 tile data for labels. It's an error if one doesn't fit in the
     * atlas; r32uint ones hold all.
     */
    setChunkDataU32(lod: number, t: number, z: number, y: number, x: number, data: Uint32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint8 tile data. In an r16float atlas, the full u8 range maps to
     * [0, 1]. An r8unorm one and those of labels store it as is.
     */
    setChunkDataU8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Set a colormap LUT (Uint8Array of 1024 bytes: 256 RGBA entries, values 0-255).
     * Pass a zero-length array to reset to grayscale, or to many colors for labels.
     * Any other length is an error.
     */
    setColormap(rgba: Uint8Array): void;
    /**
     * The values that the ends of the colormap stand for. Labels ignore this.
     */
    setContrast(min: number, max: number): void;
    /**
     * Enable or disable debug LOD tinting (green=LOD0, red=coarsest).
     */
    setDebugMode(enabled: boolean): void;
    /**
     * Show timepoint `t`, the `t` of `wantedKeys()` and
     * `setChunkData*`. Tiles of other timepoints stay cached.
     */
    setDesiredTimepoint(t: number): void;
    /**
     * Treat colormap colors as display (sRGB) values and output them
     * unchanged. By default they are linear light and get encoded.
     */
    setDisplayColors(enabled: boolean): void;
    /**
     * Blend neighboring voxels linearly instead of showing the nearest
     * one (the default). Labels ignore this.
     */
    setInterpolation(linear: boolean): void;
    /**
     * Reshuffle the label→color mapping (napari "shuffle colors").
     */
    setLabelSeed(seed: number): void;
    /**
     * Color labels by exact lookup: `rgba` holds 4 bytes per entry, and
     * ID `i` gets entry `i`. Alpha 0 makes a label background.
     */
    setLabelTable(rgba: Uint8Array): void;
    /**
     * LOD bias: positive = prefer finer LOD, negative = prefer coarser.
     */
    setLodBias(bias: number): void;
    /**
     * How much to upload per frame (32 MB by default), or undefined for all that's
     * there. At least one tile always goes, and small ones count as 512 KB.
     */
    setMaxBytesPerFrame(bytes?: number | null): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Also ask for the tiles of the next `lookahead` timepoints, of `t_count` in
     * all, once those of the one that's shown are there. None by default.
     * `wantedKeys()` has them last, with how many timepoints ahead they are as the
     * priority.
     */
    setPrefetch(lookahead: number, t_count: number): void;
    /**
     * Set an oblique slice plane from two angles + an offset about `center`,
     * returning the resulting unit normal `[nx, ny, nz]` — pass it to
     * `Viewer.alignCameraToSlice` to face the slice head-on.
     */
    setSliceFromAngles(cx: number, cy: number, cz: number, angle_x: number, angle_y: number, offset: number): Float32Array;
    /**
     * Set an arbitrary slice plane from a point and normal.
     */
    setSlicePlane(px: number, py: number, pz: number, nx: number, ny: number, nz: number): void;
    /**
     * Show the slice at this X.
     */
    setSliceX(x: number): void;
    /**
     * Show the slice at this Y.
     */
    setSliceY(y: number): void;
    /**
     * Show the slice at this Z, in the space of the data (see `voxel_size`).
     */
    setSliceZ(z: number): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
    /**
     * Snapshot of the tile keys bovista currently wants. Returned as a
     * flat Uint32Array `[lod, t, z, y, x, priority, lod, t, ...]`
     * sorted by priority.
     */
    wantedKeys(): Uint32Array;
}

/**
 * Level metadata for multi-resolution LOD images
 *
 * Describes a single LOD level in a chunked image.
 */
export class LevelMetadata {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Construct a level descriptor. Each array is `[z, y, x]` numpy order.
     *
     * ```js
     * new LevelMetadata(
     *   [1024, 1024, 1024],   // volume_size:  voxel counts along z, y, x
     *   [64, 64, 64],         // chunk_size:   tile voxel counts
     *   [1.0, 1.0, 1.0],      // voxel_size:   world-space units per voxel
     *   1.0,                  // scale_factor: relative to LOD 0
     *   [0.0, 0.0, 0.0],      // translation:  world-space origin offset
     * );
     * ```
     */
    constructor(volume_size: Uint32Array, chunk_size: Uint32Array, voxel_size: Float32Array, scale_factor: number, translation: Float32Array);
    /**
     * Chunk shape as `[z, y, x]` voxel counts.
     */
    readonly chunk_size: Uint32Array;
    /**
     * How much larger its voxels are than those of the finest level.
     */
    readonly scale_factor: number;
    /**
     * Where the first voxel starts, as `[z, y, x]` in world-space units.
     */
    readonly translation: Float32Array;
    /**
     * Volume shape as `[z, y, x]` voxel counts.
     */
    readonly volume_size: Uint32Array;
    /**
     * Voxel size as `[z, y, x]` world-space units per voxel.
     */
    readonly voxel_size: Float32Array;
}

/**
 * Lines of one pixel. See also `Segments`.
 */
export class Lines {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Create a 3-axis helper (X=red, Y=green, Z=blue).
     */
    static axisHelper(viewer: Viewer, length: number): Lines;
    /**
     * Create a lines visual from flat Float32Arrays.
     *
     * Each consecutive pair of vertices defines one line segment.
     * `positions` and `colors` are flat arrays of length 3 × n_vertices.
     */
    constructor(viewer: Viewer, positions: Float32Array, colors: Float32Array);
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * Create a wireframe unit cube.
     */
    static testCube(viewer: Viewer): Lines;
}

/**
 * Symbols at 3D positions, always facing the camera. Colors are RGBA in 0-1
 * with straight alpha, in display (sRGB) values. All arrays are flat.
 */
export class Markers {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    constructor(viewer: Viewer);
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * Width of antialiased edges in pixels (default 1); 0 for sharp ones.
     */
    setAntialias(pixels: number): void;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Replace all markers. Per marker: `centers` has 3 values, `sizes`
     * (diameters) and `edge_widths` one each, in world units, the colors 4,
     * and `symbols` an index into `Markers.symbols()`.
     */
    setData(centers: Float32Array, sizes: Float32Array, face_colors: Float32Array, edge_colors: Float32Array, edge_widths: Float32Array, symbols: Uint32Array): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Take positions as pixels from the top left corner of the viewport,
     * y down, instead of world coordinates. The camera then has no effect.
     */
    setScreenSpace(enabled: boolean): void;
    /**
     * Keep diameters on screen between `min` and `max` pixels.
     */
    setSizeLimits(min: number, max: number): void;
    /**
     * Light markers as if they were spheres, and let them intersect as such.
     */
    setSpherical(enabled: boolean): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
    /**
     * Marker shapes, in the order `setData` numbers them.
     */
    static symbols(): string[];
}

/**
 * A triangle mesh, seen from both sides.
 */
export class Mesh {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    constructor(viewer: Viewer);
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Replace the mesh. Per vertex: 3 values in `vertices`, 4 in `colors`
     * (multiplied with the texture), 3 in `normals` (only used with a light)
     * and 2 in `uvs`. `faces` has 3 vertex indices per triangle.
     */
    setData(vertices: Float32Array, faces: Uint32Array, colors: Float32Array, normals?: Float32Array | null, uvs?: Float32Array | null): void;
    /**
     * Direction `[x, y, z]` towards a light in world space, or nothing for
     * flat colors.
     */
    setLight(direction?: Float32Array | null): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Take positions as pixels from the top left corner of the viewport,
     * y down, instead of world coordinates. The camera then has no effect.
     */
    setScreenSpace(enabled: boolean): void;
    /**
     * Set an RGBA8 texture, or nothing for plain vertex colors.
     */
    setTexture(rgba: Uint8Array | null | undefined, width: number, height: number): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
}

/**
 * Points of one pixel. See also `Markers`.
 */
export class Points {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Create a point cloud from flat Float32Arrays.
     *
     * `positions` is a flat array of XYZ triples; `colors` is a flat array of RGB triples
     * (values 0–1). Both must have length 3 × n_points.
     */
    constructor(viewer: Viewer, positions: Float32Array, colors: Float32Array);
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * Create a test cube of points.
     */
    static testCube(viewer: Viewer, size: number): Points;
}

/**
 * Camera projection mode
 */
export enum ProjectionMode {
    /**
     * Perspective projection with field of view
     */
    Perspective = 0,
    /**
     * Orthographic projection with fixed size
     */
    Orthographic = 1,
}

/**
 * Line segments with a width in pixels and round caps.
 */
export class Segments {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    constructor(viewer: Viewer);
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Replace all segments. Per segment, the ends have 3 values and their
     * colors 4. Colors are interpolated between the ends.
     */
    setData(starts: Float32Array, ends: Float32Array, start_colors: Float32Array, end_colors: Float32Array): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Take positions as pixels from the top left corner of the viewport,
     * y down, instead of world coordinates. The camera then has no effect.
     */
    setScreenSpace(enabled: boolean): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
    /**
     * Width of the lines in pixels (default 1).
     */
    setWidth(pixels: number): void;
}

/**
 * Pieces of a texture that keep their size on screen, like labels.
 */
export class Sprites {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    constructor(viewer: Viewer);
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Replace all sprites. Per sprite: `anchors` has 3 values, `rects` (left,
     * top, width, height in pixels relative to the anchor, y down), `uvs`
     * (the same in texture coordinates) and `colors` 4, and `rotations` one
     * angle, clockwise in radians.
     */
    setData(anchors: Float32Array, rects: Float32Array, uvs: Float32Array, colors: Float32Array, rotations: Float32Array): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Take positions as pixels from the top left corner of the viewport,
     * y down, instead of world coordinates. The camera then has no effect.
     */
    setScreenSpace(enabled: boolean): void;
    /**
     * Set an RGBA8 texture with premultiplied alpha, or nothing for white.
     */
    setTexture(rgba: Uint8Array | null | undefined, width: number, height: number): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
}

/**
 * Where a vertex has what, for `Custom`.
 */
export class VertexBufferLayout {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * `stride` is the number of bytes from one vertex to the next. `attributes` has a
     * `[location, format, offset]` for each input of the shader, with the offset in bytes from
     * the start of a vertex. Formats are "Float32", "Float32x2", "Float32x3" and "Float32x4",
     * and the same with "Uint32".
     */
    constructor(stride: number, attributes: readonly (readonly [location: number, format: string, offset: number])[]);
}

/**
 * JavaScript viewer for Bovista
 */
export class Viewer {
    private constructor();
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Face an oblique slice plane head-on: position the camera `distance`
     * away from `(cx, cy, cz)` along the slice normal `(nx, ny, nz)`.
     */
    alignCameraToSlice(cx: number, cy: number, cz: number, nx: number, ny: number, nz: number, distance: number): void;
    /**
     * Remove all visuals. They keep the tiles they have, and can be added again.
     */
    clearVisuals(): void;
    /**
     * From the camera to its target.
     */
    getCameraDistance(): number;
    /**
     * How much of the world an orthographic view shows from top to bottom.
     */
    getCameraOrthoHeight(): number;
    /**
     * Perspective or orthographic.
     */
    getCameraProjectionMode(): ProjectionMode;
    /**
     * Create a new viewer from a canvas element ID
     *
     * This will initialize WebGPU and set up the render context
     */
    static new(canvas_id: string): Promise<Viewer>;
    /**
     * Turn around the target: `delta_x` about the world's Y axis, and `delta_y` up or down, in radians.
     */
    orbitCamera(delta_x: number, delta_y: number): void;
    /**
     * Move the camera and its target sideways, in world units.
     */
    panCamera(delta_x: number, delta_y: number): void;
    /**
     * Render a single frame
     */
    renderFrame(): void;
    /**
     * Resize the viewer when canvas dimensions change. Does nothing if either is 0.
     */
    resize(width: number, height: number): void;
    /**
     * Set the color the canvas is cleared to, as display (sRGB) values in 0..1.
     */
    setBackgroundColor(r: number, g: number, b: number): void;
    /**
     * Set the whole camera state at once. `position`, `target` and `up` are
     * `[x, y, z]`.
     *
     * Pass `ortho_height` (world units across the viewport's height) for an
     * orthographic view, or `fov_y` (degrees) for perspective. `mirrored` flips
     * the view left-right. `aspect_ratio` is the width of the view over its
     * height, by default that of the canvas.
     */
    setCamera(position: Float32Array, target: Float32Array, up: Float32Array, near: number, far: number, ortho_height: number | null | undefined, fov_y: number | null | undefined, mirrored: boolean, aspect_ratio?: number | null): void;
    /**
     * Only what's between these distances from the camera is drawn. They start as 0.1 and 100.
     */
    setCameraClipPlanes(near: number, far: number): void;
    /**
     * How much of the world an orthographic view shows from top to bottom.
     */
    setCameraOrthoHeight(height: number): void;
    /**
     * Where the camera is. It starts at (0, 0, 5).
     */
    setCameraPosition(x: number, y: number, z: number): void;
    /**
     * Perspective, which it starts with, or orthographic, which has a size of its own: the ortho height.
     */
    setCameraProjectionMode(mode: ProjectionMode): void;
    /**
     * The point that the camera looks at, and turns around. It starts at the origin.
     */
    setCameraTarget(x: number, y: number, z: number): void;
    /**
     * The direction that's up in the picture. It starts as +Y.
     */
    setCameraUp(x: number, y: number, z: number): void;
    /**
     * Set what becomes of see-through surfaces that are behind each other, such as
     * `{ type: 'peeled', layers: 8 }`: at first `{ type: 'inOrder' }`.
     */
    setTransparency(transparency: Transparency): void;
    /**
     * The first error of the GPU since the last call, if any, such as "Out of Memory" for
     * a visual with too many tiles. What it's about isn't drawn.
     */
    takeError(): string | undefined;
    /**
     * How many visuals there are, counting each viewport of one.
     */
    visualCount(): number;
    /**
     * Zoom in if `delta` is negative, or out: the distance to the target, or the ortho height,
     * becomes 1.001 to the power of `delta` times what it was.
     */
    zoomCamera(delta: number): void;
}

/**
 * Ray marching through a volume.
 */
export class Volume {
    free(): void;
    [Symbol.dispose](): void;
    /**
     * Add this to the scene, in all of the canvas or in the viewport
     * `[x, y, width, height]` (pixels from the top left).
     */
    addTo(viewer: Viewer, viewport?: Uint32Array | null): void;
    /**
     * Show everything again.
     */
    clearClipRegion(): void;
    /**
     * Returns [loaded, visible] tile counts.
     */
    getStats(): Uint32Array;
    /**
     * `atlas_format` is "r16float" (default), "r32float", "r16unorm" or "r8unorm" for
     * values, "rgba8unorm" or "rgba16float" for colors, and "r8uint", "r16uint"
     * (default) or "r32uint" for labels, which can't have any other.
     * r32float holds uint16 and float32 data exactly at twice the
     * memory. r16unorm holds uint16 data exactly at no extra memory;
     * where the device doesn't support it, it means r32float.
     * Both take tiles through `setChunkDataF32` and `setChunkDataU16`.
     * r8unorm holds uint8 data exactly at half the memory, and takes it through
     * `setChunkDataU8` too.
     * rgba8unorm takes them through `setChunkDataRgba8`, and rgba16float
     * through `setChunkDataRgbaF32`. Contrast limits and the colormap then
     * apply to each channel.
     * Those for labels hold IDs up to 255, 65535 and 4294967295, through
     * `setChunkDataU8`, `setChunkDataU16` and `setChunkDataU32`.
     *
     * This takes the `LevelMetadata` objects: make new ones for another visual.
     */
    constructor(viewer: Viewer, levels: LevelMetadata[], max_tiles: number, atlas_count?: number | null, atlas_format?: string | null);
    /**
     * Number of tiles that were pushed but not uploaded yet. If this is
     * nonzero after a frame, draw another one to show more of them.
     */
    pendingCount(): number;
    /**
     * Remove this from the scene, and from all of its viewports, and return whether
     * it was there. It keeps the tiles it has, and can be added again.
     */
    removeFrom(viewer: Viewer): boolean;
    /**
     * How it's combined with what's behind it. `Additive` doesn't depend on the
     * order, so it's for several channels.
     */
    setBlendMode(mode: BlendMode): void;
    /**
     * Provide float32 tile data, stored as is (rounded to half floats
     * in an r16float atlas): contrast limits are in the data's units. Labels
     * don't take it.
     */
    setChunkDataF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide color tile data for an rgba8unorm atlas: `channels` (3 or 4) bytes
     * per voxel, with straight alpha. For the contrast limits, 0 to 255 maps to
     * [0, 1].
     */
    setChunkDataRgba8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide color tile data for an rgba16float atlas: `channels` (3 or 4) values
     * per voxel, with straight alpha in 0 to 1. They're rounded to half floats,
     * and contrast limits are in the data's units.
     */
    setChunkDataRgbaF32(lod: number, t: number, z: number, y: number, x: number, data: Float32Array, z_shape: number, y_shape: number, x_shape: number, channels: number): void;
    /**
     * Provide uint16 tile data. In an r16float atlas, the full u16 range
     * maps to [0, 1]. Others store it as is, so that contrast limits are in the
     * data's units. It's an error if a label doesn't fit in the atlas.
     */
    setChunkDataU16(lod: number, t: number, z: number, y: number, x: number, data: Uint16Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint32 tile data for labels. It's an error if one doesn't fit in the
     * atlas; r32uint ones hold all.
     */
    setChunkDataU32(lod: number, t: number, z: number, y: number, x: number, data: Uint32Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Provide uint8 tile data. In an r16float atlas, the full u8 range maps to
     * [0, 1]. An r8unorm one and those of labels store it as is.
     */
    setChunkDataU8(lod: number, t: number, z: number, y: number, x: number, data: Uint8Array, z_shape: number, y_shape: number, x_shape: number): void;
    /**
     * Only show what's inside of `region`. `space` is 'world', where the region
     * stays if the visual has another transform and which it is if not given, or
     * 'data', where it's before the transform and moves along. Tiles outside of it
     * aren't loaded. Markers and sprites are shown if their position is inside.
     * Regions in 'world' do nothing to what's in screen space.
     */
    setClipRegion(region: ClipRegion, space: 'world' | 'data'): void;
    /**
     * Set a colormap LUT (Uint8Array of 1024 bytes: 256 RGBA entries, values 0-255).
     * Pass a zero-length array to reset to grayscale, or to many colors for labels.
     * Any other length is an error.
     */
    setColormap(rgba: Uint8Array): void;
    /**
     * The values that the ends of the colormap stand for. Labels ignore this.
     */
    setContrast(min: number, max: number): void;
    /**
     * Show timepoint `t`, the `t` of `wantedKeys()` and
     * `setChunkData*`. Tiles of other timepoints stay cached.
     */
    setDesiredTimepoint(t: number): void;
    /**
     * Treat colormap colors as display (sRGB) values and output them
     * unchanged. By default they are linear light and get encoded.
     */
    setDisplayColors(enabled: boolean): void;
    /**
     * Blend neighboring voxels linearly instead of showing the nearest
     * one (the default). Labels ignore this.
     */
    setInterpolation(linear: boolean): void;
    /**
     * LOD bias: positive = prefer finer LOD, negative = prefer coarser.
     */
    setLodBias(bias: number): void;
    /**
     * How much to upload per frame (32 MB by default), or undefined for all that's
     * there. At least one tile always goes, and small ones count as 512 KB.
     */
    setMaxBytesPerFrame(bytes?: number | null): void;
    /**
     * Set per-visual opacity in [0, 1].
     */
    setOpacity(opacity: number): void;
    /**
     * Also ask for the tiles of the next `lookahead` timepoints, of `t_count` in
     * all, once those of the one that's shown are there. None by default.
     * `wantedKeys()` has them last, with how many timepoints ahead they are as the
     * priority.
     */
    setPrefetch(lookahead: number, t_count: number): void;
    /**
     * Step size in LOD-0 voxels (1.0 = Nyquist at finest LOD).
     */
    setRelativeStepSize(step: number): void;
    /**
     * What it looks like, such as `{ type: 'mip', attenuation: 0.5 }`: a MIP at first.
     * Tiles stay loaded.
     */
    setRendering(rendering: VolumeRendering): void;
    /**
     * Place the visual in the world: a row-major 4x4 matrix taking (x, y, z, 1) in
     * the space of its data, or of `LevelMetadata`, to world space.
     */
    setTransform(matrix: Float32Array): void;
    /**
     * Snapshot of the tile keys bovista currently wants. Returned as a
     * flat Uint32Array `[lod, t, z, y, x, priority, lod, t, ...]`
     * sorted by priority.
     */
    wantedKeys(): Uint32Array;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_clipregion_free: (a: number, b: number) => void;
    readonly __wbg_custom_free: (a: number, b: number) => void;
    readonly __wbg_image_free: (a: number, b: number) => void;
    readonly __wbg_labels_free: (a: number, b: number) => void;
    readonly __wbg_labelvolume_free: (a: number, b: number) => void;
    readonly __wbg_levelmetadata_free: (a: number, b: number) => void;
    readonly __wbg_lines_free: (a: number, b: number) => void;
    readonly __wbg_markers_free: (a: number, b: number) => void;
    readonly __wbg_mesh_free: (a: number, b: number) => void;
    readonly __wbg_points_free: (a: number, b: number) => void;
    readonly __wbg_segments_free: (a: number, b: number) => void;
    readonly __wbg_sprites_free: (a: number, b: number) => void;
    readonly __wbg_vertexbufferlayout_free: (a: number, b: number) => void;
    readonly __wbg_viewer_free: (a: number, b: number) => void;
    readonly __wbg_volume_free: (a: number, b: number) => void;
    readonly clipregion_box: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly clipregion_contains: (a: number, b: number, c: number) => [number, number, number];
    readonly clipregion_intersect: (a: number, b: number) => [number, number, number];
    readonly clipregion_mesh: (a: number, b: number, c: number, d: number) => [number, number, number];
    readonly clipregion_planes: (a: number, b: number) => [number, number, number];
    readonly clipregion_slab: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly clipregion_sphere: (a: number, b: number, c: number) => [number, number, number];
    readonly clipregion_transformed: (a: number, b: number, c: number) => [number, number, number];
    readonly jscustom_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jscustom_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => [number, number, number];
    readonly jscustom_removeFrom: (a: number, b: number) => number;
    readonly jsimage_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsimage_clearClipRegion: (a: number) => [number, number];
    readonly jsimage_getStats: (a: number) => [number, number, number, number];
    readonly jsimage_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly jsimage_pendingCount: (a: number) => number;
    readonly jsimage_removeFrom: (a: number, b: number) => number;
    readonly jsimage_setBlendMode: (a: number, b: number) => [number, number];
    readonly jsimage_setChunkDataF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsimage_setChunkDataRgba8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jsimage_setChunkDataRgbaF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jsimage_setChunkDataU16: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsimage_setChunkDataU32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsimage_setChunkDataU8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsimage_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsimage_setColormap: (a: number, b: number, c: number) => [number, number];
    readonly jsimage_setContrast: (a: number, b: number, c: number) => [number, number];
    readonly jsimage_setDebugMode: (a: number, b: number) => [number, number];
    readonly jsimage_setDesiredTimepoint: (a: number, b: number) => [number, number];
    readonly jsimage_setDisplayColors: (a: number, b: number) => [number, number];
    readonly jsimage_setInterpolation: (a: number, b: number) => [number, number];
    readonly jsimage_setLodBias: (a: number, b: number) => [number, number];
    readonly jsimage_setMaxBytesPerFrame: (a: number, b: number) => [number, number];
    readonly jsimage_setOpacity: (a: number, b: number) => [number, number];
    readonly jsimage_setPrefetch: (a: number, b: number, c: number) => [number, number];
    readonly jsimage_setSliceFromAngles: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly jsimage_setSlicePlane: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number];
    readonly jsimage_setSliceX: (a: number, b: number) => [number, number];
    readonly jsimage_setSliceY: (a: number, b: number) => [number, number];
    readonly jsimage_setSliceZ: (a: number, b: number) => [number, number];
    readonly jsimage_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jsimage_wantedKeys: (a: number) => [number, number];
    readonly jslabels_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jslabels_clearClipRegion: (a: number) => [number, number];
    readonly jslabels_getStats: (a: number) => [number, number, number, number];
    readonly jslabels_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly jslabels_pendingCount: (a: number) => number;
    readonly jslabels_removeFrom: (a: number, b: number) => number;
    readonly jslabels_setBlendMode: (a: number, b: number) => [number, number];
    readonly jslabels_setChunkDataF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabels_setChunkDataRgba8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jslabels_setChunkDataRgbaF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jslabels_setChunkDataU16: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabels_setChunkDataU32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabels_setChunkDataU8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabels_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jslabels_setColormap: (a: number, b: number, c: number) => [number, number];
    readonly jslabels_setContrast: (a: number, b: number, c: number) => [number, number];
    readonly jslabels_setDebugMode: (a: number, b: number) => [number, number];
    readonly jslabels_setDesiredTimepoint: (a: number, b: number) => [number, number];
    readonly jslabels_setDisplayColors: (a: number, b: number) => [number, number];
    readonly jslabels_setInterpolation: (a: number, b: number) => [number, number];
    readonly jslabels_setLabelSeed: (a: number, b: number) => [number, number];
    readonly jslabels_setLabelTable: (a: number, b: number, c: number) => [number, number];
    readonly jslabels_setLodBias: (a: number, b: number) => [number, number];
    readonly jslabels_setMaxBytesPerFrame: (a: number, b: number) => [number, number];
    readonly jslabels_setOpacity: (a: number, b: number) => [number, number];
    readonly jslabels_setPrefetch: (a: number, b: number, c: number) => [number, number];
    readonly jslabels_setSliceFromAngles: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number, number];
    readonly jslabels_setSlicePlane: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number];
    readonly jslabels_setSliceX: (a: number, b: number) => [number, number];
    readonly jslabels_setSliceY: (a: number, b: number) => [number, number];
    readonly jslabels_setSliceZ: (a: number, b: number) => [number, number];
    readonly jslabels_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jslabels_wantedKeys: (a: number) => [number, number];
    readonly jslabelvolume_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jslabelvolume_clearClipRegion: (a: number) => [number, number];
    readonly jslabelvolume_getStats: (a: number) => [number, number, number, number];
    readonly jslabelvolume_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly jslabelvolume_pendingCount: (a: number) => number;
    readonly jslabelvolume_removeFrom: (a: number, b: number) => number;
    readonly jslabelvolume_setBlendMode: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setChunkDataF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabelvolume_setChunkDataRgba8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jslabelvolume_setChunkDataRgbaF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jslabelvolume_setChunkDataU16: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabelvolume_setChunkDataU32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabelvolume_setChunkDataU8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jslabelvolume_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jslabelvolume_setColormap: (a: number, b: number, c: number) => [number, number];
    readonly jslabelvolume_setContrast: (a: number, b: number, c: number) => [number, number];
    readonly jslabelvolume_setDesiredTimepoint: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setDisplayColors: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setInterpolation: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setLabelSeed: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setLabelTable: (a: number, b: number, c: number) => [number, number];
    readonly jslabelvolume_setLodBias: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setMaxBytesPerFrame: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setOpacity: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setPrefetch: (a: number, b: number, c: number) => [number, number];
    readonly jslabelvolume_setRelativeStepSize: (a: number, b: number) => [number, number];
    readonly jslabelvolume_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jslabelvolume_wantedKeys: (a: number) => [number, number];
    readonly jslevelmetadata_chunk_size: (a: number) => [number, number];
    readonly jslevelmetadata_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number, number];
    readonly jslevelmetadata_scale_factor: (a: number) => number;
    readonly jslevelmetadata_translation: (a: number) => [number, number];
    readonly jslevelmetadata_volume_size: (a: number) => [number, number];
    readonly jslevelmetadata_voxel_size: (a: number) => [number, number];
    readonly jslines_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jslines_axisHelper: (a: number, b: number) => number;
    readonly jslines_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly jslines_removeFrom: (a: number, b: number) => number;
    readonly jslines_testCube: (a: number) => number;
    readonly jsmarkers_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsmarkers_clearClipRegion: (a: number) => [number, number];
    readonly jsmarkers_new: (a: number) => number;
    readonly jsmarkers_removeFrom: (a: number, b: number) => number;
    readonly jsmarkers_setAntialias: (a: number, b: number) => [number, number];
    readonly jsmarkers_setBlendMode: (a: number, b: number) => [number, number];
    readonly jsmarkers_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsmarkers_setData: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number];
    readonly jsmarkers_setOpacity: (a: number, b: number) => [number, number];
    readonly jsmarkers_setScreenSpace: (a: number, b: number) => [number, number];
    readonly jsmarkers_setSizeLimits: (a: number, b: number, c: number) => [number, number];
    readonly jsmarkers_setSpherical: (a: number, b: number) => [number, number];
    readonly jsmarkers_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jsmarkers_symbols: () => [number, number];
    readonly jsmesh_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsmesh_clearClipRegion: (a: number) => [number, number];
    readonly jsmesh_new: (a: number) => number;
    readonly jsmesh_removeFrom: (a: number, b: number) => number;
    readonly jsmesh_setBlendMode: (a: number, b: number) => [number, number];
    readonly jsmesh_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsmesh_setData: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsmesh_setLight: (a: number, b: number, c: number) => [number, number];
    readonly jsmesh_setOpacity: (a: number, b: number) => [number, number];
    readonly jsmesh_setScreenSpace: (a: number, b: number) => [number, number];
    readonly jsmesh_setTexture: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly jsmesh_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jspoints_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jspoints_new: (a: number, b: number, c: number, d: number, e: number) => [number, number, number];
    readonly jspoints_removeFrom: (a: number, b: number) => number;
    readonly jspoints_testCube: (a: number, b: number) => number;
    readonly jssegments_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jssegments_clearClipRegion: (a: number) => [number, number];
    readonly jssegments_new: (a: number) => number;
    readonly jssegments_removeFrom: (a: number, b: number) => number;
    readonly jssegments_setBlendMode: (a: number, b: number) => [number, number];
    readonly jssegments_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jssegments_setData: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number) => [number, number];
    readonly jssegments_setOpacity: (a: number, b: number) => [number, number];
    readonly jssegments_setScreenSpace: (a: number, b: number) => [number, number];
    readonly jssegments_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jssegments_setWidth: (a: number, b: number) => [number, number];
    readonly jssprites_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jssprites_clearClipRegion: (a: number) => [number, number];
    readonly jssprites_new: (a: number) => number;
    readonly jssprites_removeFrom: (a: number, b: number) => number;
    readonly jssprites_setBlendMode: (a: number, b: number) => [number, number];
    readonly jssprites_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jssprites_setData: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jssprites_setOpacity: (a: number, b: number) => [number, number];
    readonly jssprites_setScreenSpace: (a: number, b: number) => [number, number];
    readonly jssprites_setTexture: (a: number, b: number, c: number, d: number, e: number) => [number, number];
    readonly jssprites_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jsvertexbufferlayout_new: (a: number, b: any) => [number, number, number];
    readonly jsviewer_alignCameraToSlice: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number) => void;
    readonly jsviewer_clearVisuals: (a: number) => void;
    readonly jsviewer_getCameraDistance: (a: number) => number;
    readonly jsviewer_getCameraOrthoHeight: (a: number) => number;
    readonly jsviewer_getCameraProjectionMode: (a: number) => number;
    readonly jsviewer_new: (a: number, b: number) => any;
    readonly jsviewer_orbitCamera: (a: number, b: number, c: number) => void;
    readonly jsviewer_panCamera: (a: number, b: number, c: number) => void;
    readonly jsviewer_renderFrame: (a: number) => [number, number];
    readonly jsviewer_resize: (a: number, b: number, c: number) => void;
    readonly jsviewer_setBackgroundColor: (a: number, b: number, c: number, d: number) => void;
    readonly jsviewer_setCamera: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number, m: number) => [number, number];
    readonly jsviewer_setCameraClipPlanes: (a: number, b: number, c: number) => void;
    readonly jsviewer_setCameraOrthoHeight: (a: number, b: number) => void;
    readonly jsviewer_setCameraPosition: (a: number, b: number, c: number, d: number) => void;
    readonly jsviewer_setCameraProjectionMode: (a: number, b: number) => void;
    readonly jsviewer_setCameraTarget: (a: number, b: number, c: number, d: number) => void;
    readonly jsviewer_setCameraUp: (a: number, b: number, c: number, d: number) => void;
    readonly jsviewer_setTransparency: (a: number, b: any) => [number, number];
    readonly jsviewer_takeError: (a: number) => [number, number];
    readonly jsviewer_visualCount: (a: number) => number;
    readonly jsviewer_zoomCamera: (a: number, b: number) => void;
    readonly jsvolume_addTo: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsvolume_clearClipRegion: (a: number) => [number, number];
    readonly jsvolume_getStats: (a: number) => [number, number, number, number];
    readonly jsvolume_new: (a: number, b: number, c: number, d: number, e: number, f: number, g: number) => [number, number, number];
    readonly jsvolume_pendingCount: (a: number) => number;
    readonly jsvolume_removeFrom: (a: number, b: number) => number;
    readonly jsvolume_setBlendMode: (a: number, b: number) => [number, number];
    readonly jsvolume_setChunkDataF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsvolume_setChunkDataRgba8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jsvolume_setChunkDataRgbaF32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number, l: number) => [number, number];
    readonly jsvolume_setChunkDataU16: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsvolume_setChunkDataU32: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsvolume_setChunkDataU8: (a: number, b: number, c: number, d: number, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => [number, number];
    readonly jsvolume_setClipRegion: (a: number, b: number, c: number, d: number) => [number, number];
    readonly jsvolume_setColormap: (a: number, b: number, c: number) => [number, number];
    readonly jsvolume_setContrast: (a: number, b: number, c: number) => [number, number];
    readonly jsvolume_setDesiredTimepoint: (a: number, b: number) => [number, number];
    readonly jsvolume_setDisplayColors: (a: number, b: number) => [number, number];
    readonly jsvolume_setInterpolation: (a: number, b: number) => [number, number];
    readonly jsvolume_setLodBias: (a: number, b: number) => [number, number];
    readonly jsvolume_setMaxBytesPerFrame: (a: number, b: number) => [number, number];
    readonly jsvolume_setOpacity: (a: number, b: number) => [number, number];
    readonly jsvolume_setPrefetch: (a: number, b: number, c: number) => [number, number];
    readonly jsvolume_setRelativeStepSize: (a: number, b: number) => [number, number];
    readonly jsvolume_setRendering: (a: number, b: any) => [number, number];
    readonly jsvolume_setTransform: (a: number, b: number, c: number) => [number, number];
    readonly jsvolume_wantedKeys: (a: number) => [number, number];
    readonly wasm_bindgen_a0c3c95190c59f21___convert__closures_____invoke___wasm_bindgen_a0c3c95190c59f21___JsValue__core_37adf5fa73ae8b92___result__Result_____wasm_bindgen_a0c3c95190c59f21___JsError___true_: (a: number, b: number, c: any) => [number, number];
    readonly wasm_bindgen_a0c3c95190c59f21___convert__closures_____invoke___js_sys_7a185c957018bf71___Function_fn_wasm_bindgen_a0c3c95190c59f21___JsValue_____wasm_bindgen_a0c3c95190c59f21___sys__Undefined___js_sys_7a185c957018bf71___Function_fn_wasm_bindgen_a0c3c95190c59f21___JsValue_____wasm_bindgen_a0c3c95190c59f21___sys__Undefined_______true_: (a: number, b: number, c: any, d: any) => void;
    readonly wasm_bindgen_a0c3c95190c59f21___convert__closures_____invoke___wasm_bindgen_a0c3c95190c59f21___JsValue______true_: (a: number, b: number, c: any) => void;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_realloc: (a: number, b: number, c: number, d: number) => number;
    readonly __wbindgen_exn_store: (a: number) => void;
    readonly __externref_table_alloc: () => number;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_destroy_closure: (a: number, b: number) => void;
    readonly __externref_table_dealloc: (a: number) => void;
    readonly __externref_drop_slice: (a: number, b: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
