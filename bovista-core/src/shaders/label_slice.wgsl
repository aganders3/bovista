// Slices of labels. It's put after vt_common.wgsl, slice_common.wgsl and label_tree.wgsl.
//
// Like for images, each pixel shows the best level of detail that's there: the ideal one, else
// coarser ones, else finer ones.

@fragment
fn fs_main(input: VertexOutput) -> @location(0) vec4<f32> {
    for (var i = 0u; i < vt.clip_count; i++) {
        if dot(vt.clip_planes[i].xyz, input.vol_uv) + vt.clip_planes[i].w < 0.0 { discard; }
    }

    let lod_count = i32(vt.lod_count);
    for (var i = 0; i < lod_count; i++) {
        var lod = i32(vt.target_lod) + i;
        if lod >= lod_count { lod = lod_count - 1 - i; }
        let info = vt.lods[lod];
        let voxel = min(vec3u(max(input.vol_uv, vec3f(0.0)) * info.uv_to_voxel), info.volume_dims - vec3u(1u));
        let tc = voxel / info.tile_dims;
        let tree = find_tree(tc, lod);
        if tree.levels == NOT_THERE { continue; }

        var color = label_color(label_of(find(tree, voxel - tc * info.tile_dims, vec3u(0u))));
        if vt.debug_mode != 0u {
            // Green (LOD 0) → yellow → red (coarsest), over the background too.
            let at = select(0.5, f32(lod) / f32(lod_count - 1), lod_count > 1);
            let tint = clamp(vec3f(at * 2.0, 2.0 - at * 2.0, 0.0), vec3f(0.0), vec3f(1.0));
            color = vec4f(tint * mix(0.3, 1.0, dot(color.rgb * color.a, vec3f(1.0 / 3.0))), 1.0);
        }
        let a = color.a * vt.opacity;
        return vec4f(encode_output(vec4f(color.rgb * a, 1.0)).rgb, a);
    }
    // What's below shows through where nothing is loaded.
    return vec4f(0.0);
}
