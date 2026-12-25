// Radeon VSR — Tile Unpacker & OLED-Safe Inverse Tone Mapping (HDR10 BT.2020 PQ / Linear scRGB)
// Implements:
//  - Seamless unpack of [1, C, 1024, 1024] DirectML FP16 NCHW output tiles (stripping 2*overlap=32px seams)
//  - Native HDR auto-bypass when WGC scRGB >1% pixels exceed 1.10
//  - Hard 0.0 nits OLED black floor (zero shadow noise glow)
//  - Subtitle & white-UI protection (high-contrast monochrome white glyphs capped at sdr_white_nits)
//  - Skin-tone protection + BT.2446-style Knee Shoulder anchored to real sdr_white_nits
//  - TPDF Blue-Noise-style Dithering + Split-Screen (Alt+Shift+V)

cbuffer ItmParams : register(b0) {
    uint dst_width;
    uint dst_height;
    uint tile_dst_x;        // Destination offset of tile interior in full upscaled canvas
    uint tile_dst_y;
    uint tile_interior_w;   // Valid interior width after stripping overlap
    uint tile_interior_h;   // Valid interior height after stripping overlap
    uint tile_src_off_x;    // Overlap skip inside 1024x1024 tile (0 on border, 32 on interior seam)
    uint tile_src_off_y;
    uint tile_channels;     // 3 = RGB (SPAN/OpenProteus), 1 = Y Luma (ArtCNN)
    uint output_mode;       // 0 = Linear scRGB (R16G16B16A16F), 1 = BT.2020 ST.2084 PQ (R10G10B10A2)
    uint hdr_itm_active;    // 1 = apply OLED ITM, 0 = SDR passthrough / native HDR bypass
    uint native_hdr_bypass; // 1 = source WGC scRGB is already native HDR -> copy untouched!
    uint split_screen;      // 1 = Alt+Shift+V Split-Screen
    float split_pos;        // default 0.5
    float max_luminance_nits;
    float sdr_white_nits;
    float blend_strength;   // 1.0 full AI, <1.0 gentle blend for Q2
    uint is_src_scrgb;      // 1 = orig_tex is R16G16B16A16F scRGB
    uint _pad0;
    uint _pad1;
};

static const uint OUT_TILE_SIZE = 1024;

// DirectML output tensor [1, C, 1024, 1024] NCHW FP16 (used by unpack_tile_to_hdr)
StructuredBuffer<float16_t> tile_out_nchw_fp16 : register(t0);
// Original WGC frame (for Split-Screen Left, Native HDR bypass, Q2 blend, and CbCr when channels==1)
Texture2D<float4> orig_tex : register(t1);
// 1x restored SDR texture (used by apply_1x_to_hdr)
Texture2D<float4> restore_1x_tex : register(t2);
SamplerState linear_clamp : register(s0);

RWTexture2D<float4> hdr_backbuffer : register(u0);

// Exact Linear BT.709 (D65) -> Linear BT.2020 (D65)
float3 bt709_to_bt2020(float3 rgb) {
    return float3(
        0.6274040 * rgb.r + 0.3292820 * rgb.g + 0.0433136 * rgb.b,
        0.0690970 * rgb.r + 0.9195400 * rgb.g + 0.0113612 * rgb.b,
        0.0163916 * rgb.r + 0.0880132 * rgb.g + 0.8955950 * rgb.b
    );
}

// SMPTE ST.2084 PQ OETF (input in absolute nits / 10000.0)
float3 linear_nits_to_pq(float3 nits) {
    const float m1 = 0.1593017578125;
    const float m2 = 78.84375;
    const float c1 = 0.8359375;
    const float c2 = 18.8515625;
    const float c3 = 18.6875;
    float3 y = saturate(max(nits, 0.0) / 10000.0);
    float3 ym1 = pow(y, m1);
    return pow((c1 + c2 * ym1) / (1.0 + c3 * ym1), m2);
}

float tpdf_dither(float2 pos) {
    float r1 = frac(sin(dot(pos, float2(12.9898, 78.233))) * 43758.5453);
    float r2 = frac(sin(dot(pos + float2(1.7, 3.1), float2(39.346, 11.135))) * 24634.6345);
    return (r1 + r2 - 1.0) * (0.5 / 1023.0);
}

float3 encode_hdr_output(float3 linear_bt709_nits, float2 px_pos) {
    if (output_mode == 1) {
        // HDR10: BT.2020 + ST.2084 PQ + Blue-Noise TPDF dither (prevents 10-bit OLED banding)
        float3 bt2020_nits = max(bt709_to_bt2020(linear_bt709_nits), 0.0);
        return saturate(linear_nits_to_pq(bt2020_nits) + tpdf_dither(px_pos));
    }
    // Linear scRGB (1.0 = 80 nits, exact Windows 11 DirectComposition scRGB convention)
    return max(linear_bt709_nits / 80.0, 0.0);
}

float3 apply_oled_itm(float3 sdr_encoded, float local_edge_contrast, float2 px_pos, bool enable_itm) {
    // 1. Pure Gamma 2.2 EOTF
    float3 lin = pow(saturate(sdr_encoded), 2.2);

    // 2. Hard OLED 0.0 black floor (crushes shadow compression haze to true off-pixel black)
    float luma = dot(lin, float3(0.2126, 0.7152, 0.0722));
    lin *= smoothstep(0.00035, 0.0018, luma);

    float sdr_white = clamp(sdr_white_nits, 80.0, 480.0);
    if (!enable_itm) {
        return encode_hdr_output(lin * sdr_white, px_pos);
    }

    float peak_nits = max(max_luminance_nits, sdr_white);
    float peak_ratio = clamp(peak_nits / sdr_white, 1.0, 12.0);
    float luma_clean = dot(lin, float3(0.2126, 0.7152, 0.0722));

    if (luma_clean > 0.62 && peak_ratio > 1.05) {
        float max_c = max(lin.r, max(lin.g, lin.b));
        float min_c = min(lin.r, min(lin.g, lin.b));
        float sat = (max_c - min_c) / max(max_c, 1e-4);

        // Skin-tone protection (preserve natural faces)
        float is_skin = smoothstep(0.0, 0.18, lin.r - lin.g)
                      * smoothstep(0.0, 0.15, lin.g - lin.b)
                      * smoothstep(0.65, 0.25, sat);

        // Subtitle / bright white UI protection (high-contrast pure white monochrome glyphs)
        float is_white_glyph = smoothstep(0.84, 0.95, min_c)
                             * smoothstep(0.07, 0.015, sat)
                             * smoothstep(0.10, 0.35, local_edge_contrast);

        float protect = saturate(1.0 - 0.55 * is_skin - 0.92 * is_white_glyph);

        float knee = 0.62;
        float t = saturate((luma_clean - knee) / (1.0 - knee));
        float smooth_t = t * t * (3.0 - 2.0 * t);
        float target_peak = lerp(1.0, peak_ratio, 0.85 * protect);
        float expanded_luma = lerp(luma_clean, knee + (target_peak - knee) * pow(t, 1.35), smooth_t);
        float gain = expanded_luma / max(luma_clean, 1e-5);
        lin *= gain;
    }

    return encode_hdr_output(lin * sdr_white, px_pos);
}

void write_final_pixel(uint2 dst_px, float3 enhanced_sdr, float edge_contrast) {
    float2 uv = (float2(dst_px) + 0.5) / float2(max(dst_width, 1), max(dst_height, 1));
    float3 raw_orig = orig_tex.SampleLevel(linear_clamp, uv, 0.0).rgb;

    // Native HDR WGC frame -> full ITM bypass (preserve native 10-bit/scRGB HDR untouched!)
    if (native_hdr_bypass != 0) {
        if (is_src_scrgb != 0 && output_mode == 0) {
            hdr_backbuffer[dst_px] = float4(raw_orig, 1.0);
        } else if (is_src_scrgb != 0) {
            hdr_backbuffer[dst_px] = float4(encode_hdr_output(max(raw_orig * 80.0, 0.0), float2(dst_px)), 1.0);
        } else {
            hdr_backbuffer[dst_px] = float4(raw_orig, 1.0);
        }
        return;
    }

    float sdr_scale = max(sdr_white_nits / 80.0, 1.0);
    float3 orig_sdr = (is_src_scrgb != 0)
        ? pow(saturate(max(raw_orig / sdr_scale, 0.0)), 1.0 / 2.2)
        : saturate(raw_orig);

    if (split_screen != 0) {
        float split_x = split_pos * float(dst_width);
        if (abs(float(dst_px.x) - split_x) <= 1.25) {
            // Crisp AMD Red (#ED1C24) Split-Screen divider
            float3 red_nits = float3(0.85, 0.015, 0.02) * clamp(sdr_white_nits, 80.0, 220.0);
            hdr_backbuffer[dst_px] = float4(encode_hdr_output(red_nits, float2(dst_px)), 1.0);
            return;
        }
        if (float(dst_px.x) < split_x) {
            hdr_backbuffer[dst_px] = float4(apply_oled_itm(orig_sdr, 0.0, float2(dst_px), false), 1.0);
            return;
        }
    }

    float3 blended = (blend_strength < 0.999)
        ? lerp(orig_sdr, enhanced_sdr, saturate(blend_strength))
        : enhanced_sdr;

    float3 out_hdr = apply_oled_itm(blended, edge_contrast, float2(dst_px), hdr_itm_active != 0);
    hdr_backbuffer[dst_px] = float4(out_hdr, 1.0);
}

// ---------------------------------------------------------------------------
// Entry 1: Unpack 1024x1024 DirectML NCHW FP16 tile interior -> HDR Backbuffer
// Dispatch: (ceil(tile_interior_w / 16), ceil(tile_interior_h / 16), 1)
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void unpack_tile_to_hdr(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= tile_interior_w || gid.y >= tile_interior_h) {
        return;
    }
    uint2 dst_px = uint2(tile_dst_x + gid.x, tile_dst_y + gid.y);
    if (dst_px.x >= dst_width || dst_px.y >= dst_height) {
        return;
    }

    uint tx = tile_src_off_x + gid.x;
    uint ty = tile_src_off_y + gid.y;
    uint plane = OUT_TILE_SIZE * OUT_TILE_SIZE;
    uint idx = ty * OUT_TILE_SIZE + tx;

    float3 enhanced;
    float edge_contrast = 0.0;

    if (tile_channels == 1) {
        // Y-channel ArtCNN output + source CbCr chroma
        float y = saturate((float)tile_out_nchw_fp16[idx]);
        float y_r = saturate((float)tile_out_nchw_fp16[ty * OUT_TILE_SIZE + min(tx + 1, OUT_TILE_SIZE - 1)]);
        float y_d = saturate((float)tile_out_nchw_fp16[min(ty + 1, OUT_TILE_SIZE - 1) * OUT_TILE_SIZE + tx]);
        edge_contrast = max(abs(y - y_r), abs(y - y_d));

        float2 uv = (float2(dst_px) + 0.5) / float2(max(dst_width, 1), max(dst_height, 1));
        float3 raw_o = orig_tex.SampleLevel(linear_clamp, uv, 0.0).rgb;
        float sdr_scale = max(sdr_white_nits / 80.0, 1.0);
        float3 o_sdr = (is_src_scrgb != 0)
            ? pow(saturate(max(raw_o / sdr_scale, 0.0)), 1.0 / 2.2)
            : saturate(raw_o);
        float oy = dot(o_sdr, float3(0.2126, 0.7152, 0.0722));
        float cb = (o_sdr.b - oy) / 1.8556;
        float cr = (o_sdr.r - oy) / 1.5748;
        enhanced = saturate(float3(
            y + 1.5748 * cr,
            y - 0.187324 * cb - 0.468124 * cr,
            y + 1.8556 * cb
        ));
    } else {
        float r = saturate((float)tile_out_nchw_fp16[0 * plane + idx]);
        float g = saturate((float)tile_out_nchw_fp16[1 * plane + idx]);
        float b = saturate((float)tile_out_nchw_fp16[2 * plane + idx]);
        enhanced = float3(r, g, b);

        uint idx_r = ty * OUT_TILE_SIZE + min(tx + 1, OUT_TILE_SIZE - 1);
        uint idx_d = min(ty + 1, OUT_TILE_SIZE - 1) * OUT_TILE_SIZE + tx;
        float y0 = dot(enhanced, float3(0.2126, 0.7152, 0.0722));
        float yr = (float)tile_out_nchw_fp16[1 * plane + idx_r];
        float yd = (float)tile_out_nchw_fp16[1 * plane + idx_d];
        edge_contrast = max(abs(y0 - yr), abs(y0 - yd));
    }

    write_final_pixel(dst_px, enhanced, edge_contrast);
}

// ---------------------------------------------------------------------------
// Entry 2: Apply 1x Restored Texture -> HDR Backbuffer (native sharp 4K path)
// Dispatch: (ceil(dst_width / 16), ceil(dst_height / 16), 1)
// ---------------------------------------------------------------------------
[numthreads(16, 16, 1)]
void apply_1x_to_hdr(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= dst_width || gid.y >= dst_height) {
        return;
    }
    float3 c = restore_1x_tex.Load(int3(gid.xy, 0)).rgb;
    float3 cr = restore_1x_tex.Load(int3(min(gid.x + 1, dst_width - 1), gid.y, 0)).rgb;
    float3 cd = restore_1x_tex.Load(int3(gid.x, min(gid.y + 1, dst_height - 1), 0)).rgb;
    float edge = max(abs(c.g - cr.g), abs(c.g - cd.g));
    write_final_pixel(gid.xy, c, edge);
}
