enable f16;

// Final Composite + Catmull-Rom Chroma + OLED-Safe Inverse Tone Mapping (Extended Display-P3 OETF)
// Renders directly into an `rgba16float` WebGPU canvas configured with:
//   colorSpace: "display-p3", toneMapping: { mode: "extended" }

struct DisplayParams {
    src_width: u32,
    src_height: u32,
    luma_width: u32,      // 2*src_width (ArtCNN) or src_width (1x mode)
    luma_height: u32,     // 2*src_height (ArtCNN) or src_height (1x mode)
    canvas_width: u32,
    canvas_height: u32,
    hdr_itm_active: u32,  // 1 when display is HDR AND user Video HDR is On
    split_screen: u32,    // 1 when Alt+Shift+V Split-Screen comparison is active
    max_luminance_nits: f32,
    sdr_white_nits: f32,
    split_pos: f32,       // default 0.5
    blend_strength: f32,  // 1.0 full ArtCNN, <1.0 gentle blend in Q2
    uv_rect: vec4<f32>,   // xy = source UV offset, zw = source UV scale (object-fit: cover crop)
};

@group(0) @binding(0) var<uniform> params: DisplayParams;
@group(0) @binding(1) var<storage, read> luma_buf: array<f16>;
@group(0) @binding(2) var<storage, read> cbcr_buf: array<vec2<f16>>;
@group(0) @binding(3) var video_tex: texture_external;
@group(0) @binding(4) var video_sampler: sampler;

struct VsOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vid: u32) -> VsOut {
    var positions = array<vec2<f32>, 3>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>( 3.0, -1.0),
        vec2<f32>(-1.0,  3.0),
    );
    var uvs = array<vec2<f32>, 3>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(2.0, 1.0),
        vec2<f32>(0.0, -1.0),
    );
    var out: VsOut;
    out.pos = vec4<f32>(positions[vid], 0.0, 1.0);
    out.uv = uvs[vid];
    return out;
}

fn load_luma(ix: i32, iy: i32) -> f32 {
    let x = u32(clamp(ix, 0, i32(params.luma_width) - 1));
    let y = u32(clamp(iy, 0, i32(params.luma_height) - 1));
    return f32(luma_buf[y * params.luma_width + x]);
}

fn load_cbcr(ix: i32, iy: i32) -> vec2<f32> {
    let x = u32(clamp(ix, 0, i32(params.src_width) - 1));
    let y = u32(clamp(iy, 0, i32(params.src_height) - 1));
    return vec2<f32>(cbcr_buf[y * params.src_width + x]);
}

fn catmull_rom_weights(t: f32) -> vec4<f32> {
    let t2 = t * t;
    let t3 = t2 * t;
    return vec4<f32>(
        -0.5 * t + t2 - 0.5 * t3,
         1.0 - 2.5 * t2 + 1.5 * t3,
         0.5 * t + 2.0 * t2 - 1.5 * t3,
        -0.5 * t2 + 0.5 * t3
    );
}

fn sample_luma_bilinear(uv: vec2<f32>) -> f32 {
    let pos = uv * vec2<f32>(f32(params.luma_width), f32(params.luma_height)) - vec2<f32>(0.5, 0.5);
    let p0 = vec2<i32>(floor(pos));
    let f = fract(pos);
    let a = mix(load_luma(p0.x, p0.y), load_luma(p0.x + 1, p0.y), f.x);
    let b = mix(load_luma(p0.x, p0.y + 1), load_luma(p0.x + 1, p0.y + 1), f.x);
    return mix(a, b, f.y);
}

// 4x4 Catmull-Rom bicubic chroma upscaling (zero chroma shift, crisp edges, clamped anti-ring)
fn sample_cbcr_catmull_rom(uv: vec2<f32>) -> vec2<f32> {
    let pos = uv * vec2<f32>(f32(params.src_width), f32(params.src_height)) - vec2<f32>(0.5, 0.5);
    let p0 = vec2<i32>(floor(pos));
    let f = fract(pos);
    let wx = catmull_rom_weights(f.x);
    let wy = catmull_rom_weights(f.y);

    var acc = vec2<f32>(0.0, 0.0);
    var mn = vec2<f32>(1.0, 1.0);
    var mx = vec2<f32>(-1.0, -1.0);

    for (var j = -1; j <= 2; j += 1) {
        let wj = wy[j + 1];
        var row = vec2<f32>(0.0, 0.0);
        for (var i = -1; i <= 2; i += 1) {
            let s = load_cbcr(p0.x + i, p0.y + j);
            row += s * wx[i + 1];
            if (i >= 0 && i <= 1 && j >= 0 && j <= 1) {
                mn = min(mn, s);
                mx = max(mx, s);
            }
        }
        acc += row * wj;
    }
    return clamp(acc, mn, mx);
}

fn ycbcr_to_rgb_bt709(y: f32, cbcr: vec2<f32>) -> vec3<f32> {
    let r = y + 1.5748 * cbcr.y;
    let g = y - 0.187324 * cbcr.x - 0.468124 * cbcr.y;
    let b = y + 1.8556 * cbcr.x;
    return clamp(vec3<f32>(r, g, b), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact Linear BT.709 (D65) -> Linear Display-P3 (D65)
fn bt709_to_display_p3_linear(rgb: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        0.8224620 * rgb.r + 0.1775380 * rgb.g,
        0.0331942 * rgb.r + 0.9668058 * rgb.g,
        0.0170826 * rgb.r + 0.0723974 * rgb.g + 0.9105200 * rgb.b
    );
}

// Extended Display-P3 OETF (`sign(x) * srgb_oetf(abs(x))`) for WebGPU extended HDR canvas
fn srgb_oetf_scalar(x: f32) -> f32 {
    if (x <= 0.0031308) {
        return 12.92 * x;
    }
    return 1.055 * pow(x, 1.0 / 2.4) - 0.055;
}

fn extended_p3_oetf(lin: vec3<f32>) -> vec3<f32> {
    return vec3<f32>(
        sign(lin.r) * srgb_oetf_scalar(abs(lin.r)),
        sign(lin.g) * srgb_oetf_scalar(abs(lin.g)),
        sign(lin.b) * srgb_oetf_scalar(abs(lin.b))
    );
}

fn tpdf_dither(pixel_coord: vec2<f32>) -> f32 {
    let r1 = fract(sin(dot(pixel_coord, vec2<f32>(12.9898, 78.233))) * 43758.5453);
    let r2 = fract(sin(dot(pixel_coord + vec2<f32>(1.7, 3.1), vec2<f32>(39.346, 11.135))) * 24634.6345);
    return (r1 + r2 - 1.0) * (0.5 / 1023.0);
}

fn apply_oled_itm_p3(sdr_bt709: vec3<f32>, enable_hdr: bool) -> vec3<f32> {
    // 1. Pure Gamma 2.2 EOTF (matches calibrated OLED SDR mastering)
    var lin_709 = pow(max(sdr_bt709, vec3<f32>(0.0)), vec3<f32>(2.2));

    // 2. True OLED 0.0 Black Floor: smoothly crush near-black compression noise to 0.0 nits
    let luma_709 = dot(lin_709, vec3<f32>(0.2126, 0.7152, 0.0722));
    let black_floor_gate = smoothstep(0.00035, 0.0018, luma_709);
    lin_709 *= black_floor_gate;

    // 3. Convert to linear Display-P3 (1.0 = user's real sdr_white_nits on Windows 11!)
    var p3_lin = bt709_to_display_p3_linear(lin_709);

    if (!enable_hdr) {
        return extended_p3_oetf(p3_lin);
    }

    // 4. Perceptual BT.2446-inspired Knee Shoulder anchored to real sdr_white_nits
    let sdr_white = max(params.sdr_white_nits, 80.0);
    let peak_ratio = clamp(params.max_luminance_nits / sdr_white, 1.0, 10.0);
    let luma_p3 = dot(p3_lin, vec3<f32>(0.2289746, 0.6917385, 0.0792869));

    if (luma_p3 > 0.62 && peak_ratio > 1.05) {
        let max_c = max(p3_lin.r, max(p3_lin.g, p3_lin.b));
        let min_c = min(p3_lin.r, min(p3_lin.g, p3_lin.b));
        let sat = (max_c - min_c) / max(max_c, 1e-4);

        // Skin-tone protection (attenuate highlight boost in warm skin hues)
        let is_warm_skin = smoothstep(0.0, 0.18, p3_lin.r - p3_lin.g)
            * smoothstep(0.0, 0.15, p3_lin.g - p3_lin.b)
            * smoothstep(0.65, 0.25, sat);
        // Hardsub / white-UI protection (keep flat bright white text comfortable)
        let is_pure_white_glyph = smoothstep(0.86, 0.96, min_c) * smoothstep(0.06, 0.01, sat);

        let protect = clamp(1.0 - 0.55 * is_warm_skin - 0.70 * is_pure_white_glyph, 0.2, 1.0);

        // Smooth C1 knee shoulder starting at 0.62 -> expands specular highlights to peak_ratio
        let knee = 0.62;
        let t = clamp((luma_p3 - knee) / (1.0 - knee), 0.0, 1.0);
        let smooth_t = t * t * (3.0 - 2.0 * t);
        let target_peak = mix(1.0, peak_ratio, 0.85 * protect);
        let expanded_luma = mix(luma_p3, knee + (target_peak - knee) * pow(t, 1.35), smooth_t);
        let gain = expanded_luma / max(luma_p3, 1e-5);

        p3_lin *= gain;
    }

    return extended_p3_oetf(p3_lin);
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
    let screen_uv = clamp(in.uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let uv = params.uv_rect.xy + screen_uv * params.uv_rect.zw;
    let orig_rgb = textureSampleBaseClampToEdge(video_tex, video_sampler, uv).rgb;

    // Split-Screen comparison (Alt+Shift+V): Left = Original SDR, Right = ArtCNN + OLED HDR
    if (params.split_screen == 1u) {
        let px_x = screen_uv.x * f32(params.canvas_width);
        let split_x = params.split_pos * f32(params.canvas_width);
        if (abs(px_x - split_x) <= 1.25) {
            // Crisp AMD Red (#ED1C24) split divider
            return vec4<f32>(0.929, 0.110, 0.141, 1.0);
        }
        if (px_x < split_x) {
            let orig_p3 = apply_oled_itm_p3(orig_rgb, false);
            return vec4<f32>(orig_p3, 1.0);
        }
    }

    let y_up = sample_luma_bilinear(uv);
    let cbcr_up = sample_cbcr_catmull_rom(uv);
    var enhanced_rgb = ycbcr_to_rgb_bt709(y_up, cbcr_up);

    // Optional blend strength (e.g., Q2 Balanced slightly blends with source for ultra-natural film)
    if (params.blend_strength < 0.999) {
        enhanced_rgb = mix(orig_rgb, enhanced_rgb, clamp(params.blend_strength, 0.0, 1.0));
    }

    let out_p3 = apply_oled_itm_p3(enhanced_rgb, params.hdr_itm_active == 1u);
    let dither = tpdf_dither(in.pos.xy);
    return vec4<f32>(out_p3 + vec3<f32>(dither), 1.0);
}
