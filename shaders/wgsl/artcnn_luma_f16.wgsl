enable f16;

// ArtCNN C4F16 / C4F32 Y-Channel 2x Super-Resolution Compute Shaders (WebGPU f16)
// RDNA 2 / RDNA 3 / RDNA 4 (RX 6000 / 7000 / 9000) optimized:
//  - Compile-time pipeline override `GROUPS` (4 for C4F16, 8 for C4F32)
//  - 2x1 horizontal pixel-pair per thread (@workgroup_size(8, 16, 1) -> 16x16 output tile):
//      * 2x fewer weight loads (each mat4x4<f16> multiplies 2 pixels)
//      * Shares 6 of 9 halo taps between (2*lx, ly) and (2*lx+1, ly) -> 12 LDS loads instead of 18
//      * Single Z-pass over feat_in (half the global VRAM bandwidth)
//      * Explicit VGPR accumulators (zero local array scratch spilling!)

override GROUPS: u32 = 8u;

struct ArtCnnParams {
    width: u32,
    height: u32,
    groups: u32,
    layer_idx: u32,       // 0..4 for hidden layers 1..5
    off_l0: u32,
    off_hidden: u32,
    off_l6: u32,
    apply_relu: u32,      // 1 = ReLU (layers 1..4), 0 = fused long skip + feat_skip (layer 5)
    anti_ringing: f32,    // 0.0..1.0 subtle local min/max anti-ringing in conv6_d2s
    _pad0: u32,
    _pad1: u32,
    _pad2: u32,
};

const TILE_DIM: u32 = 16u;
const HALO_DIM: u32 = 18u;
const HALO_PIXELS: u32 = 324u; // 18 * 18

@group(0) @binding(0) var<uniform> params: ArtCnnParams;
@group(0) @binding(1) var<storage, read> weights: array<vec4<f16>>;
@group(0) @binding(2) var<storage, read> luma_in: array<f16>;
@group(0) @binding(3) var<storage, read> feat_in: array<vec4<f16>>;
@group(0) @binding(4) var<storage, read> feat_skip: array<vec4<f16>>;
@group(0) @binding(5) var<storage, read_write> feat_out: array<vec4<f16>>;
@group(0) @binding(6) var<storage, read_write> luma_2x_out: array<f16>;

var<workgroup> tile_y: array<f16, 324>;
var<workgroup> tile_feat: array<vec4<f16>, 1296>;

// ---------------------------------------------------------------------------
// Entry 1: Layer 0 — Conv2d(1 -> F, 3x3, zero-pad, no activation) -> feat_out (skip)
// Dispatch: (ceil(W/16), ceil(H/16), 1)
// ---------------------------------------------------------------------------
@compute @workgroup_size(8, 16, 1)
fn conv0(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.y * 8u + lid.x; // 0..127
    let base_x = i32(wid.x * TILE_DIM) - 1;
    let base_y = i32(wid.y * TILE_DIM) - 1;
    let w_i = i32(params.width);
    let h_i = i32(params.height);

    for (var i = tid; i < HALO_PIXELS; i += 128u) {
        let sy = i / HALO_DIM;
        let sx = i % HALO_DIM;
        let gx = base_x + i32(sx);
        let gy = base_y + i32(sy);
        var v = 0.0h;
        if (gx >= 0 && gx < w_i && gy >= 0 && gy < h_i) {
            v = luma_in[u32(gy) * params.width + u32(gx)];
        }
        tile_y[i] = v;
    }
    workgroupBarrier();

    let gx0 = wid.x * TILE_DIM + lid.x * 2u;
    let gx1 = gx0 + 1u;
    let gy = wid.y * TILE_DIM + lid.y;
    if (gy >= params.height || gx0 >= params.width) {
        return;
    }

    let r0 = (lid.y + 0u) * HALO_DIM + lid.x * 2u;
    let r1 = (lid.y + 1u) * HALO_DIM + lid.x * 2u;
    let r2 = (lid.y + 2u) * HALO_DIM + lid.x * 2u;

    let y00 = tile_y[r0 + 0u]; let y01 = tile_y[r0 + 1u]; let y02 = tile_y[r0 + 2u]; let y03 = tile_y[r0 + 3u];
    let y10 = tile_y[r1 + 0u]; let y11 = tile_y[r1 + 1u]; let y12 = tile_y[r1 + 2u]; let y13 = tile_y[r1 + 3u];
    let y20 = tile_y[r2 + 0u]; let y21 = tile_y[r2 + 1u]; let y22 = tile_y[r2 + 2u]; let y23 = tile_y[r2 + 3u];

    let out0 = (gy * params.width + gx0) * GROUPS;
    let out1 = (gy * params.width + gx1) * GROUPS;
    let has_x1 = gx1 < params.width;

    for (var og = 0u; og < GROUPS; og += 1u) {
        let b = params.off_l0 + og * 10u;
        let bias = weights[b];
        let w0 = weights[b + 1u]; let w1 = weights[b + 2u]; let w2 = weights[b + 3u];
        let w3 = weights[b + 4u]; let w4 = weights[b + 5u]; let w5 = weights[b + 6u];
        let w6 = weights[b + 7u]; let w7 = weights[b + 8u]; let w8 = weights[b + 9u];

        feat_out[out0 + og] = bias
            + w0 * y00 + w1 * y01 + w2 * y02
            + w3 * y10 + w4 * y11 + w5 * y12
            + w6 * y20 + w7 * y21 + w8 * y22;

        if (has_x1) {
            feat_out[out1 + og] = bias
                + w0 * y01 + w1 * y02 + w2 * y03
                + w3 * y11 + w4 * y12 + w5 * y13
                + w6 * y21 + w7 * y22 + w8 * y23;
        }
    }
}

// ---------------------------------------------------------------------------
// Entry 2: Hidden Layers 1..5 — Conv2d(F -> F, 3x3) + ReLU (1..4) or + LongSkip (5)
// Dispatch: (ceil(W/16), ceil(H/16), 1)
// ---------------------------------------------------------------------------
struct Pair {
    p0: vec4<f16>,
    p1: vec4<f16>,
};

fn conv3x3_pair_accum(
    acc: Pair,
    m0: u32,
    v00: vec4<f16>, v01: vec4<f16>, v02: vec4<f16>, v03: vec4<f16>,
    v10: vec4<f16>, v11: vec4<f16>, v12: vec4<f16>, v13: vec4<f16>,
    v20: vec4<f16>, v21: vec4<f16>, v22: vec4<f16>, v23: vec4<f16>,
) -> Pair {
    var r0 = acc.p0;
    var r1 = acc.p1;
    let k0 = mat4x4<f16>(weights[m0 +  0u], weights[m0 +  1u], weights[m0 +  2u], weights[m0 +  3u]);
    r0 += k0 * v00; r1 += k0 * v01;
    let k1 = mat4x4<f16>(weights[m0 +  4u], weights[m0 +  5u], weights[m0 +  6u], weights[m0 +  7u]);
    r0 += k1 * v01; r1 += k1 * v02;
    let k2 = mat4x4<f16>(weights[m0 +  8u], weights[m0 +  9u], weights[m0 + 10u], weights[m0 + 11u]);
    r0 += k2 * v02; r1 += k2 * v03;
    let k3 = mat4x4<f16>(weights[m0 + 12u], weights[m0 + 13u], weights[m0 + 14u], weights[m0 + 15u]);
    r0 += k3 * v10; r1 += k3 * v11;
    let k4 = mat4x4<f16>(weights[m0 + 16u], weights[m0 + 17u], weights[m0 + 18u], weights[m0 + 19u]);
    r0 += k4 * v11; r1 += k4 * v12;
    let k5 = mat4x4<f16>(weights[m0 + 20u], weights[m0 + 21u], weights[m0 + 22u], weights[m0 + 23u]);
    r0 += k5 * v12; r1 += k5 * v13;
    let k6 = mat4x4<f16>(weights[m0 + 24u], weights[m0 + 25u], weights[m0 + 26u], weights[m0 + 27u]);
    r0 += k6 * v20; r1 += k6 * v21;
    let k7 = mat4x4<f16>(weights[m0 + 28u], weights[m0 + 29u], weights[m0 + 30u], weights[m0 + 31u]);
    r0 += k7 * v21; r1 += k7 * v22;
    let k8 = mat4x4<f16>(weights[m0 + 32u], weights[m0 + 33u], weights[m0 + 34u], weights[m0 + 35u]);
    r0 += k8 * v22; r1 += k8 * v23;
    return Pair(r0, r1);
}

@compute @workgroup_size(8, 16, 1)
fn conv_hidden(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.y * 8u + lid.x; // 0..127
    let base_x = i32(wid.x * TILE_DIM) - 1;
    let base_y = i32(wid.y * TILE_DIM) - 1;
    let w_i = i32(params.width);
    let h_i = i32(params.height);

    let hidden_stride = GROUPS + GROUPS * GROUPS * 36u;
    let l_base = params.off_hidden + params.layer_idx * hidden_stride;

    let b0 = weights[l_base + 0u]; var p0 = Pair(b0, b0);
    let b1 = weights[l_base + 1u]; var p1 = Pair(b1, b1);
    let b2 = weights[l_base + 2u]; var p2 = Pair(b2, b2);
    let b3 = weights[l_base + 3u]; var p3 = Pair(b3, b3);
    var p4 = Pair(vec4<f16>(0.0h), vec4<f16>(0.0h));
    var p5 = Pair(vec4<f16>(0.0h), vec4<f16>(0.0h));
    var p6 = Pair(vec4<f16>(0.0h), vec4<f16>(0.0h));
    var p7 = Pair(vec4<f16>(0.0h), vec4<f16>(0.0h));
    if (GROUPS == 8u) {
        let b4 = weights[l_base + 4u]; p4 = Pair(b4, b4);
        let b5 = weights[l_base + 5u]; p5 = Pair(b5, b5);
        let b6 = weights[l_base + 6u]; p6 = Pair(b6, b6);
        let b7 = weights[l_base + 7u]; p7 = Pair(b7, b7);
    }

    let gx0 = wid.x * TILE_DIM + lid.x * 2u;
    let gx1 = gx0 + 1u;
    let gy = wid.y * TILE_DIM + lid.y;
    let in_bounds = gy < params.height && gx0 < params.width;

    let r0 = (lid.y + 0u) * HALO_DIM + lid.x * 2u;
    let r1 = (lid.y + 1u) * HALO_DIM + lid.x * 2u;
    let r2 = (lid.y + 2u) * HALO_DIM + lid.x * 2u;

    for (var ig_base = 0u; ig_base < GROUPS; ig_base += 4u) {
        for (var idx = tid; idx < 1296u; idx += 128u) {
            let p_idx = idx >> 2u;
            let ig_loc = idx & 3u;
            let sy = p_idx / HALO_DIM;
            let sx = p_idx % HALO_DIM;
            let gx = base_x + i32(sx);
            let gy_s = base_y + i32(sy);
            var v = vec4<f16>(0.0h);
            if (gx >= 0 && gx < w_i && gy_s >= 0 && gy_s < h_i) {
                v = feat_in[(u32(gy_s) * params.width + u32(gx)) * GROUPS + (ig_base + ig_loc)];
            }
            tile_feat[ig_loc * HALO_PIXELS + p_idx] = v;
        }
        workgroupBarrier();

        if (in_bounds) {
            for (var ig_loc = 0u; ig_loc < 4u; ig_loc += 1u) {
                let ig = ig_base + ig_loc;
                let t = ig_loc * HALO_PIXELS;
                let v00 = tile_feat[t + r0 + 0u]; let v01 = tile_feat[t + r0 + 1u]; let v02 = tile_feat[t + r0 + 2u]; let v03 = tile_feat[t + r0 + 3u];
                let v10 = tile_feat[t + r1 + 0u]; let v11 = tile_feat[t + r1 + 1u]; let v12 = tile_feat[t + r1 + 2u]; let v13 = tile_feat[t + r1 + 3u];
                let v20 = tile_feat[t + r2 + 0u]; let v21 = tile_feat[t + r2 + 1u]; let v22 = tile_feat[t + r2 + 2u]; let v23 = tile_feat[t + r2 + 3u];

                let wb = l_base + GROUPS;
                p0 = conv3x3_pair_accum(p0, wb + (0u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                p1 = conv3x3_pair_accum(p1, wb + (1u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                p2 = conv3x3_pair_accum(p2, wb + (2u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                p3 = conv3x3_pair_accum(p3, wb + (3u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                if (GROUPS == 8u) {
                    p4 = conv3x3_pair_accum(p4, wb + (4u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                    p5 = conv3x3_pair_accum(p5, wb + (5u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                    p6 = conv3x3_pair_accum(p6, wb + (6u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                    p7 = conv3x3_pair_accum(p7, wb + (7u * GROUPS + ig) * 36u, v00, v01, v02, v03, v10, v11, v12, v13, v20, v21, v22, v23);
                }
            }
        }
        workgroupBarrier();
    }

    if (!in_bounds) {
        return;
    }

    let out0 = (gy * params.width + gx0) * GROUPS;
    let out1 = (gy * params.width + gx1) * GROUPS;
    let has_x1 = gx1 < params.width;

    if (params.apply_relu == 1u) {
        let z = vec4<f16>(0.0h);
        feat_out[out0 + 0u] = max(p0.p0, z);
        feat_out[out0 + 1u] = max(p1.p0, z);
        feat_out[out0 + 2u] = max(p2.p0, z);
        feat_out[out0 + 3u] = max(p3.p0, z);
        if (GROUPS == 8u) {
            feat_out[out0 + 4u] = max(p4.p0, z);
            feat_out[out0 + 5u] = max(p5.p0, z);
            feat_out[out0 + 6u] = max(p6.p0, z);
            feat_out[out0 + 7u] = max(p7.p0, z);
        }
        if (has_x1) {
            feat_out[out1 + 0u] = max(p0.p1, z);
            feat_out[out1 + 1u] = max(p1.p1, z);
            feat_out[out1 + 2u] = max(p2.p1, z);
            feat_out[out1 + 3u] = max(p3.p1, z);
            if (GROUPS == 8u) {
                feat_out[out1 + 4u] = max(p4.p1, z);
                feat_out[out1 + 5u] = max(p5.p1, z);
                feat_out[out1 + 6u] = max(p6.p1, z);
                feat_out[out1 + 7u] = max(p7.p1, z);
            }
        }
    } else {
        // Layer 5: fused long skip connection `Conv_5 + Conv_0`
        feat_out[out0 + 0u] = p0.p0 + feat_skip[out0 + 0u];
        feat_out[out0 + 1u] = p1.p0 + feat_skip[out0 + 1u];
        feat_out[out0 + 2u] = p2.p0 + feat_skip[out0 + 2u];
        feat_out[out0 + 3u] = p3.p0 + feat_skip[out0 + 3u];
        if (GROUPS == 8u) {
            feat_out[out0 + 4u] = p4.p0 + feat_skip[out0 + 4u];
            feat_out[out0 + 5u] = p5.p0 + feat_skip[out0 + 5u];
            feat_out[out0 + 6u] = p6.p0 + feat_skip[out0 + 6u];
            feat_out[out0 + 7u] = p7.p0 + feat_skip[out0 + 7u];
        }
        if (has_x1) {
            feat_out[out1 + 0u] = p0.p1 + feat_skip[out1 + 0u];
            feat_out[out1 + 1u] = p1.p1 + feat_skip[out1 + 1u];
            feat_out[out1 + 2u] = p2.p1 + feat_skip[out1 + 2u];
            feat_out[out1 + 3u] = p3.p1 + feat_skip[out1 + 3u];
            if (GROUPS == 8u) {
                feat_out[out1 + 4u] = p4.p1 + feat_skip[out1 + 4u];
                feat_out[out1 + 5u] = p5.p1 + feat_skip[out1 + 5u];
                feat_out[out1 + 6u] = p6.p1 + feat_skip[out1 + 6u];
                feat_out[out1 + 7u] = p7.p1 + feat_skip[out1 + 7u];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Entry 3: Layer 6 — Conv2d(F -> 4, 3x3) + Fused 2x Depth-To-Space + Anti-Ringing + Clip
// Dispatch: (ceil(W/16), ceil(H/16), 1)
// ---------------------------------------------------------------------------
fn write_subpixels(gx: u32, gy: u32, val4: vec4<f16>) {
    var res = vec4<f32>(val4);
    if (params.anti_ringing > 0.001) {
        let w_i = i32(params.width);
        let h_i = i32(params.height);
        var mn = 1.0;
        var mx = 0.0;
        for (var dy = -1; dy <= 1; dy += 1) {
            for (var dx = -1; dx <= 1; dx += 1) {
                let nx = u32(clamp(i32(gx) + dx, 0, w_i - 1));
                let ny = u32(clamp(i32(gy) + dy, 0, h_i - 1));
                let lv = f32(luma_in[ny * params.width + nx]);
                mn = min(mn, lv);
                mx = max(mx, lv);
            }
        }
        let clamped = clamp(res, vec4<f32>(mn - 0.03), vec4<f32>(mx + 0.03));
        res = mix(res, clamped, clamp(params.anti_ringing, 0.0, 1.0));
    }
    res = clamp(res, vec4<f32>(0.0), vec4<f32>(1.0));

    let out_w = params.width * 2u;
    let ox = gx * 2u;
    let oy = gy * 2u;
    let row0 = oy * out_w + ox;
    let row1 = (oy + 1u) * out_w + ox;
    luma_2x_out[row0]      = f16(res.x);
    luma_2x_out[row0 + 1u] = f16(res.y);
    luma_2x_out[row1]      = f16(res.z);
    luma_2x_out[row1 + 1u] = f16(res.w);
}

@compute @workgroup_size(8, 16, 1)
fn conv6_d2s(
    @builtin(local_invocation_id) lid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>,
) {
    let tid = lid.y * 8u + lid.x; // 0..127
    let base_x = i32(wid.x * TILE_DIM) - 1;
    let base_y = i32(wid.y * TILE_DIM) - 1;
    let w_i = i32(params.width);
    let h_i = i32(params.height);

    let bias = weights[params.off_l6];
    var out_pair = Pair(bias, bias);

    let gx0 = wid.x * TILE_DIM + lid.x * 2u;
    let gx1 = gx0 + 1u;
    let gy = wid.y * TILE_DIM + lid.y;
    let in_bounds = gy < params.height && gx0 < params.width;

    let r0 = (lid.y + 0u) * HALO_DIM + lid.x * 2u;
    let r1 = (lid.y + 1u) * HALO_DIM + lid.x * 2u;
    let r2 = (lid.y + 2u) * HALO_DIM + lid.x * 2u;

    for (var ig_base = 0u; ig_base < GROUPS; ig_base += 4u) {
        for (var idx = tid; idx < 1296u; idx += 128u) {
            let p_idx = idx >> 2u;
            let ig_loc = idx & 3u;
            let sy = p_idx / HALO_DIM;
            let sx = p_idx % HALO_DIM;
            let gx = base_x + i32(sx);
            let gy_s = base_y + i32(sy);
            var v = vec4<f16>(0.0h);
            if (gx >= 0 && gx < w_i && gy_s >= 0 && gy_s < h_i) {
                v = feat_in[(u32(gy_s) * params.width + u32(gx)) * GROUPS + (ig_base + ig_loc)];
            }
            tile_feat[ig_loc * HALO_PIXELS + p_idx] = v;
        }
        workgroupBarrier();

        if (in_bounds) {
            for (var ig_loc = 0u; ig_loc < 4u; ig_loc += 1u) {
                let ig = ig_base + ig_loc;
                let t = ig_loc * HALO_PIXELS;
                let m0 = params.off_l6 + 1u + ig * 36u;
                out_pair = conv3x3_pair_accum(
                    out_pair,
                    m0,
                    tile_feat[t + r0 + 0u], tile_feat[t + r0 + 1u], tile_feat[t + r0 + 2u], tile_feat[t + r0 + 3u],
                    tile_feat[t + r1 + 0u], tile_feat[t + r1 + 1u], tile_feat[t + r1 + 2u], tile_feat[t + r1 + 3u],
                    tile_feat[t + r2 + 0u], tile_feat[t + r2 + 1u], tile_feat[t + r2 + 2u], tile_feat[t + r2 + 3u],
                );
            }
        }
        workgroupBarrier();
    }

    if (!in_bounds) {
        return;
    }

    write_subpixels(gx0, gy, out_pair.p0);
    if (gx1 < params.width) {
        write_subpixels(gx1, gy, out_pair.p1);
    }
}
