enable f16;

struct PreParams {
    width: u32,
    height: u32,
    deband_strength: f32,  // 0.0..1.0 (OLED shadow gradient deband)
    deblock_strength: f32, // 0.0..1.0 (8x8 JPEG/H.264/VP9 block smoothing)
    mode_1x: u32,          // 1 = native 4K 1x CAS path (skip 2x ArtCNN)
    cas_strength: f32,     // 0.0..0.6 mild Contrast Adaptive Sharpening for 1x mode
    _pad0: u32,
    _pad1: u32,
};

@group(0) @binding(0) var<uniform> params: PreParams;
@group(0) @binding(1) var video_tex: texture_external;
@group(0) @binding(2) var video_sampler: sampler;
@group(0) @binding(3) var<storage, read_write> luma_out: array<f16>;
@group(0) @binding(4) var<storage, read_write> cbcr_out: array<vec2<f16>>;

fn rgb_to_ycbcr_bt709(rgb: vec3<f32>) -> vec3<f32> {
    let y = dot(rgb, vec3<f32>(0.2126, 0.7152, 0.0722));
    let cb = (rgb.b - y) / 1.8556;
    let cr = (rgb.r - y) / 1.5748;
    return vec3<f32>(y, cb, cr);
}

fn hash12(p: vec2<f32>) -> f32 {
    var p3 = fract(vec3<f32>(p.xyx) * 0.1031);
    p3 += dot(p3, p3.yzx + 33.33);
    return fract((p3.x + p3.y) * p3.z);
}

fn sample_video(px: vec2<f32>, inv_dim: vec2<f32>) -> vec3<f32> {
    let uv = (px + vec2<f32>(0.5, 0.5)) * inv_dim;
    return textureSampleBaseClampToEdge(video_tex, video_sampler, uv).rgb;
}

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    let inv_dim = vec2<f32>(1.0 / f32(params.width), 1.0 / f32(params.height));
    let pf = vec2<f32>(f32(gid.x), f32(gid.y));

    let center_rgb = sample_video(pf, inv_dim);
    var ycc = rgb_to_ycbcr_bt709(center_rgb);

    // 1. OLED-Safe Adaptive Debanding (targets 8-bit dark gradient banding without blurring edges)
    if (params.deband_strength > 0.001) {
        let angle = hash12(pf) * 6.2831853;
        let radius = mix(2.0, 5.0, hash12(pf + vec2<f32>(17.3, 31.7)));
        let d1 = vec2<f32>(cos(angle), sin(angle)) * radius;
        let d2 = vec2<f32>(-d1.y, d1.x);

        let s1 = rgb_to_ycbcr_bt709(sample_video(pf + d1, inv_dim));
        let s2 = rgb_to_ycbcr_bt709(sample_video(pf - d1, inv_dim));
        let s3 = rgb_to_ycbcr_bt709(sample_video(pf + d2, inv_dim));
        let s4 = rgb_to_ycbcr_bt709(sample_video(pf - d2, inv_dim));
        let avg = (s1 + s2 + s3 + s4) * 0.25;

        // Higher sensitivity in OLED near-black shadows (y < 0.25)
        let shadow_boost = mix(1.0, 1.45, clamp((0.25 - ycc.x) * 4.0, 0.0, 1.0));
        let threshold = (0.012 + 0.014 * params.deband_strength) * shadow_boost;
        let max_diff = max(
            max(abs(s1.x - ycc.x), abs(s2.x - ycc.x)),
            max(abs(s3.x - ycc.x), abs(s4.x - ycc.x))
        );
        let weight = smoothstep(threshold, threshold * 0.25, max_diff) * params.deband_strength;
        ycc = mix(ycc, avg, weight * 0.65);
    }

    // 2. Adaptive 8x8 Macroblock Boundary Deblocking (H.264/VP9/JPEG artifacts)
    if (params.deblock_strength > 0.001) {
        let bx = gid.x & 7u;
        let by = gid.y & 7u;
        let on_x_edge = (bx == 0u || bx == 7u);
        let on_y_edge = (by == 0u || by == 7u);
        if (on_x_edge || on_y_edge) {
            let dir = select(vec2<f32>(0.0, 1.0), vec2<f32>(1.0, 0.0), on_x_edge);
            let n_a = rgb_to_ycbcr_bt709(sample_video(pf - dir, inv_dim));
            let n_b = rgb_to_ycbcr_bt709(sample_video(pf + dir, inv_dim));
            let avg_n = 0.5 * (n_a + n_b);
            let step_diff = abs(n_a.x - n_b.x);
            // Smooth mild block boundaries (< 0.065), never smear strong real edges
            let blk_w = smoothstep(0.065, 0.015, step_diff) * params.deblock_strength * 0.45;
            ycc = mix(ycc, avg_n, blk_w);
        }
    }

    // 3. Native 4K (>= 1800p) Fast 1x CAS Path (0 neural overhead, < 1.5 ms)
    if (params.mode_1x == 1u && params.cas_strength > 0.001) {
        let yn = dot(sample_video(pf + vec2<f32>(0.0, -1.0), inv_dim), vec3<f32>(0.2126, 0.7152, 0.0722));
        let ys = dot(sample_video(pf + vec2<f32>(0.0,  1.0), inv_dim), vec3<f32>(0.2126, 0.7152, 0.0722));
        let yw = dot(sample_video(pf + vec2<f32>(-1.0, 0.0), inv_dim), vec3<f32>(0.2126, 0.7152, 0.0722));
        let ye = dot(sample_video(pf + vec2<f32>( 1.0, 0.0), inv_dim), vec3<f32>(0.2126, 0.7152, 0.0722));

        let mn = min(ycc.x, min(min(yn, ys), min(yw, ye)));
        let mx = max(ycc.x, max(max(yn, ys), max(yw, ye)));
        let amp = clamp(min(mn, 1.0 - mx) / max(mx, 1e-4), 0.0, 1.0);
        let w = -sqrt(amp) * mix(0.08, 0.19, clamp(params.cas_strength, 0.0, 1.0));
        let sharpened = (ycc.x + w * (yn + ys + yw + ye)) / (1.0 + 4.0 * w);
        ycc.x = clamp(sharpened, mn, mx);
    }

    let idx = gid.y * params.width + gid.x;
    luma_out[idx] = f16(clamp(ycc.x, 0.0, 1.0));
    cbcr_out[idx] = vec2<f16>(f16(clamp(ycc.y, -0.5, 0.5)), f16(clamp(ycc.z, -0.5, 0.5)));
}
