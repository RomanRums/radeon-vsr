// Radeon VSR — Pre-Deband, Native HDR / 4K-HF Analysis & Static 512x512 NCHW FP16 Tile Packer
// Compiled offline via dxc.exe (-T cs_6_2 -enable-16bit-types) into DXIL.

cbuffer PrePackParams : register(b0) {
    uint src_width;
    uint src_height;
    uint crop_x;
    uint crop_y;
    uint crop_w;
    uint crop_h;
    uint tile_origin_x;     // Top-left in logical processing resolution (can be negative via int cast)
    uint tile_origin_y;
    uint proc_width;        // Logical input width fed to 2x DirectML (<= 1920; downscaled from soft 4K)
    uint proc_height;       // Logical input height fed to 2x DirectML (<= 1080)
    uint channels;          // 3 = RGB (SPAN / OpenProteus), 1 = Y Luma (ArtCNN)
    uint is_scrgb;          // 1 = WGC R16G16B16A16_FLOAT linear scRGB, 0 = UNORM sRGB
    float sdr_white_scale;  // sdr_white_nits / 80.0 (used ONLY when is_scrgb == 1)
    float deband_strength;  // 0.0..1.0
    float deblock_strength; // 0.0..1.0
    uint _pad0;
};

Texture2D<float4> src_tex : register(t0);
SamplerState linear_clamp : register(s0);

// NCHW FP16 output buffer for static [1, C, 512, 512] DirectML tensor (zero-copy ID3D12Resource)
RWStructuredBuffer<float16_t> tile_nchw_fp16 : register(u0);

// Frame statistics UAV: [0]=total_samples, [1]=hdr_gt_1_10_count, [2]=hf_energy_scaled, [3]=lf_energy_scaled
RWStructuredBuffer<uint> frame_stats : register(u1);

static const uint TILE_SIZE = 512;

float hash12(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

// Converts raw WGC texel into display-referred [0..1] SDR (Gamma 2.2) for neural models,
// WITHOUT double-applying Gamma 2.2 to linear scRGB!
float3 wgc_to_sdr_encoded(float3 raw, out float max_linear_sdr) {
    if (is_scrgb != 0) {
        float3 lin_sdr = max(raw / max(sdr_white_scale, 1.0), 0.0);
        max_linear_sdr = max(lin_sdr.r, max(lin_sdr.g, lin_sdr.b));
        return pow(saturate(lin_sdr), 1.0 / 2.2);
    }
    max_linear_sdr = max(raw.r, max(raw.g, raw.b));
    return saturate(raw);
}

float3 sample_crop_sdr(float2 proc_px) {
    float2 uv_crop = (proc_px + 0.5) / float2(max(proc_width, 1), max(proc_height, 1));
    float2 src_uv = (float2(crop_x, crop_y) + saturate(uv_crop) * float2(crop_w, crop_h))
                  / float2(max(src_width, 1), max(src_height, 1));
    float dummy_max;
    return wgc_to_sdr_encoded(src_tex.SampleLevel(linear_clamp, src_uv, 0.0).rgb, dummy_max);
}

// ---------------------------------------------------------------------------
// Entry 1: Fast frame analysis (native HDR >1.10 detection + 4K optical HF sharpness)
// Dispatch: (ceil(crop_w / 32), ceil(crop_h / 32), 1) — samples every 2nd pixel in 16x16 threads
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void analyze_frame(uint3 gid : SV_DispatchThreadID) {
    uint px = crop_x + gid.x * 2;
    uint py = crop_y + gid.y * 2;
    if (px >= crop_x + crop_w || py >= crop_y + crop_h) {
        return;
    }
    if (px + 2 >= src_width || py + 2 >= src_height) {
        return;
    }

    float3 c00 = src_tex.Load(int3(px, py, 0)).rgb;
    float max_lin;
    float3 s00 = wgc_to_sdr_encoded(c00, max_lin);

    InterlockedAdd(frame_stats[0], 1);
    if (is_scrgb != 0 && max_lin > 1.10) {
        InterlockedAdd(frame_stats[1], 1);
    }

    // Compare 1px Nyquist Laplacian vs 2px coarser gradient to distinguish real 4K from soft upscaled 1080p
    float dummy;
    float y00 = dot(s00, float3(0.2126, 0.7152, 0.0722));
    float y10 = dot(wgc_to_sdr_encoded(src_tex.Load(int3(px + 1, py, 0)).rgb, dummy), float3(0.2126, 0.7152, 0.0722));
    float y01 = dot(wgc_to_sdr_encoded(src_tex.Load(int3(px, py + 1, 0)).rgb, dummy), float3(0.2126, 0.7152, 0.0722));
    float y20 = dot(wgc_to_sdr_encoded(src_tex.Load(int3(px + 2, py, 0)).rgb, dummy), float3(0.2126, 0.7152, 0.0722));
    float y02 = dot(wgc_to_sdr_encoded(src_tex.Load(int3(px, py + 2, 0)).rgb, dummy), float3(0.2126, 0.7152, 0.0722));

    float hf = abs(y00 - 0.5 * (y10 + y01)) + abs(y10 - 0.5 * (y00 + y20));
    float lf = abs(y00 - y20) + abs(y00 - y02);

    uint hf_q = (uint)min(hf * 256.0, 255.0);
    uint lf_q = (uint)min(lf * 256.0, 255.0);
    if (hf_q > 0) InterlockedAdd(frame_stats[2], hf_q);
    if (lf_q > 0) InterlockedAdd(frame_stats[3], lf_q);
}

// ---------------------------------------------------------------------------
// Entry 2: Pack a static [1, C, 512, 512] NCHW FP16 tile with OLED pre-deband + 8x8 deblock
// Dispatch: (32, 32, 1) -> 512x512 threads
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void pack_tile_nchw_fp16(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= TILE_SIZE || gid.y >= TILE_SIZE) {
        return;
    }

    int ox = asint(tile_origin_x);
    int oy = asint(tile_origin_y);
    float2 pf = float2(
        clamp((float)(ox + (int)gid.x), 0.0, (float)(proc_width - 1)),
        clamp((float)(oy + (int)gid.y), 0.0, (float)(proc_height - 1))
    );

    float3 rgb = sample_crop_sdr(pf);

    // 1. OLED Shadow Debanding
    if (deband_strength > 0.001) {
        float ang = hash12(pf) * 6.2831853;
        float rad = lerp(2.0, 4.5, hash12(pf + float2(13.7, 29.1)));
        float2 d1 = float2(cos(ang), sin(ang)) * rad;
        float2 d2 = float2(-d1.y, d1.x);

        float3 s1 = sample_crop_sdr(pf + d1);
        float3 s2 = sample_crop_sdr(pf - d1);
        float3 s3 = sample_crop_sdr(pf + d2);
        float3 s4 = sample_crop_sdr(pf - d2);
        float3 avg = 0.25 * (s1 + s2 + s3 + s4);

        float luma = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        float shadow_boost = lerp(1.0, 1.45, saturate((0.25 - luma) * 4.0));
        float thr = (0.012 + 0.014 * deband_strength) * shadow_boost;
        float3 max_d = max(max(abs(s1 - rgb), abs(s2 - rgb)), max(abs(s3 - rgb), abs(s4 - rgb)));
        float d_max = max(max_d.r, max(max_d.g, max_d.b));
        float w = smoothstep(thr, thr * 0.25, d_max) * deband_strength * 0.65;
        rgb = lerp(rgb, avg, w);
    }

    // 2. Adaptive 8x8 Macroblock Deblocking
    if (deblock_strength > 0.001) {
        uint bx = ((uint)pf.x) & 7u;
        uint by = ((uint)pf.y) & 7u;
        bool on_x = (bx == 0u || bx == 7u);
        bool on_y = (by == 0u || by == 7u);
        if (on_x || on_y) {
            float2 dir = on_x ? float2(1.0, 0.0) : float2(0.0, 1.0);
            float3 na = sample_crop_sdr(pf - dir);
            float3 nb = sample_crop_sdr(pf + dir);
            float step_l = abs(dot(na - nb, float3(0.2126, 0.7152, 0.0722)));
            float bw = smoothstep(0.065, 0.015, step_l) * deblock_strength * 0.45;
            rgb = lerp(rgb, 0.5 * (na + nb), bw);
        }
    }

    rgb = saturate(rgb);
    uint plane_stride = TILE_SIZE * TILE_SIZE;
    uint idx = gid.y * TILE_SIZE + gid.x;

    if (channels == 1) {
        float y = dot(rgb, float3(0.2126, 0.7152, 0.0722));
        tile_nchw_fp16[idx] = (float16_t)y;
    } else {
        tile_nchw_fp16[0 * plane_stride + idx] = (float16_t)rgb.r;
        tile_nchw_fp16[1 * plane_stride + idx] = (float16_t)rgb.g;
        tile_nchw_fp16[2 * plane_stride + idx] = (float16_t)rgb.b;
    }
}
