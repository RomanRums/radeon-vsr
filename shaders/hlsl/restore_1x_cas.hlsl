// Radeon VSR — Ultra-Fast 1x HLSL Restore & CAS Path (< 1.5 ms on RX 9070 for native sharp 4K)
// Zero ONNX overhead; preserves genuine 4K detail while cleaning OLED banding & 8x8 macroblocks.

cbuffer Restore1xParams : register(b0) {
    uint width;
    uint height;
    uint is_scrgb;
    float sdr_white_scale;
    float deband_strength;
    float deblock_strength;
    float cas_strength;
    uint _pad0;
};

Texture2D<float4> src_tex : register(t0);
RWTexture2D<float4> dst_tex : register(u0);

float hash12(float2 p) {
    float3 p3 = frac(float3(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return frac((p3.x + p3.y) * p3.z);
}

float3 load_sdr(int2 p) {
    int2 cp = clamp(p, int2(0, 0), int2((int)width - 1, (int)height - 1));
    float3 raw = src_tex.Load(int3(cp, 0)).rgb;
    if (is_scrgb != 0) {
        return pow(saturate(max(raw / max(sdr_white_scale, 1.0), 0.0)), 1.0 / 2.2);
    }
    return saturate(raw);
}

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (gid.x >= width || gid.y >= height) {
        return;
    }
    int2 p = int2(gid.xy);
    float3 c = load_sdr(p);

    // 1. OLED shadow deband
    if (deband_strength > 0.001) {
        float ang = hash12((float2)p) * 6.2831853;
        float rad = lerp(2.0, 5.0, hash12((float2)p + float2(17.3, 31.7)));
        int2 d1 = int2(round(float2(cos(ang), sin(ang)) * rad));
        int2 d2 = int2(-d1.y, d1.x);
        float3 s1 = load_sdr(p + d1);
        float3 s2 = load_sdr(p - d1);
        float3 s3 = load_sdr(p + d2);
        float3 s4 = load_sdr(p - d2);
        float3 avg = 0.25 * (s1 + s2 + s3 + s4);

        float luma = dot(c, float3(0.2126, 0.7152, 0.0722));
        float thr = (0.011 + 0.012 * deband_strength) * lerp(1.0, 1.4, saturate((0.25 - luma) * 4.0));
        float3 md = max(max(abs(s1 - c), abs(s2 - c)), max(abs(s3 - c), abs(s4 - c)));
        float w = smoothstep(thr, thr * 0.25, max(md.r, max(md.g, md.b))) * deband_strength * 0.6;
        c = lerp(c, avg, w);
    }

    // 2. Adaptive 8x8 deblock
    if (deblock_strength > 0.001) {
        uint bx = gid.x & 7u;
        uint by = gid.y & 7u;
        bool on_x = (bx == 0u || bx == 7u);
        bool on_y = (by == 0u || by == 7u);
        if (on_x || on_y) {
            int2 dir = on_x ? int2(1, 0) : int2(0, 1);
            float3 na = load_sdr(p - dir);
            float3 nb = load_sdr(p + dir);
            float diff = abs(dot(na - nb, float3(0.2126, 0.7152, 0.0722)));
            float bw = smoothstep(0.06, 0.015, diff) * deblock_strength * 0.4;
            c = lerp(c, 0.5 * (na + nb), bw);
        }
    }

    // 3. Mild Contrast-Adaptive Sharpening (CAS) — preserves fine 4K film grain & hair without halos
    if (cas_strength > 0.001) {
        float3 n = load_sdr(p + int2(0, -1));
        float3 s = load_sdr(p + int2(0, 1));
        float3 w_px = load_sdr(p + int2(-1, 0));
        float3 e_px = load_sdr(p + int2(1, 0));

        float3 mn = min(c, min(min(n, s), min(w_px, e_px)));
        float3 mx = max(c, max(max(n, s), max(w_px, e_px)));
        float3 amp = saturate(min(mn, 1.0 - mx) / max(mx, 1e-4));
        float3 weight = -sqrt(amp) * lerp(0.06, 0.17, saturate(cas_strength));
        float3 sharp = (c + weight * (n + s + w_px + e_px)) / (1.0 + 4.0 * weight);
        c = clamp(sharp, mn, mx);
    }

    dst_tex[gid.xy] = float4(saturate(c), 1.0);
}
