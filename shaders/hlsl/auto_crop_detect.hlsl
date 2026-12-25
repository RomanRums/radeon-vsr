// Radeon VSR — Asymmetric Auto-Crop Content Bounds Detector
// Scans WGC frame for non-black content pixels (luma > black_threshold) to detect letterbox/pillarbox bars.
// CPU controller enforces asymmetric hysteresis: 0 ms instant expansion, 5.0 s stability before shrinking.

cbuffer CropDetectParams : register(b0) {
    uint width;
    uint height;
    uint is_scrgb;
    float sdr_white_scale;
    float black_threshold; // default ~0.016 normalized SDR luma
    uint stride;           // subsampling stride (e.g., 4px -> < 0.05 ms on 4K)
    uint _pad0;
    uint _pad1;
};

Texture2D<float4> src_tex : register(t0);
// bounds UAV initialized by CPU/clear before dispatch to: [0]=width, [1]=height, [2]=0, [3]=0
// Outputs: [0]=min_x, [1]=min_y, [2]=max_x, [3]=max_y
RWStructuredBuffer<uint> content_bounds : register(u0);

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    uint px = gid.x * max(stride, 1u);
    uint py = gid.y * max(stride, 1u);
    if (px >= width || py >= height) {
        return;
    }

    float3 raw = src_tex.Load(int3(px, py, 0)).rgb;
    float3 sdr = raw;
    if (is_scrgb != 0) {
        sdr = pow(saturate(max(raw / max(sdr_white_scale, 1.0), 0.0)), 1.0 / 2.2);
    }
    float luma = dot(sdr, float3(0.2126, 0.7152, 0.0722));
    if (luma > black_threshold) {
        InterlockedMin(content_bounds[0], px);
        InterlockedMin(content_bounds[1], py);
        InterlockedMax(content_bounds[2], px);
        InterlockedMax(content_bounds[3], py);
    }
}
