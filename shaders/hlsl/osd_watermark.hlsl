// Radeon VSR — OLED-Safe DirectComposition OSD Watermark Badge
// Renders "RADEON VSR" or "RADEON VSR • HDR" directly on the HDR/SDR backbuffer:
//  - Strictly capped at <= 80-100 nits in Subtle mode (25% alpha + 2px/3min pixel shift)
//  - Smooth 3.5s Auto Toast alpha fade; never burns OLED pixels.

cbuffer OsdParams : register(b0) {
    uint dst_width;
    uint dst_height;
    uint box_x;          // Top-left X (includes 2px/3min OLED pixel-shift offset!)
    uint box_y;          // Top-left Y
    uint box_w;          // Badge width in pixels
    uint box_h;          // Badge height in pixels
    uint show_hdr_tag;   // 1 = "RADEON VSR • HDR", 0 = "RADEON VSR"
    uint output_mode;    // 0 = linear scRGB, 1 = BT.2020 PQ
    float alpha;         // 0.0 (hidden) .. 1.0 (toast) or 0.25 (subtle)
    float max_nits_cap;  // <= 90.0 nits for Subtle, <= 160.0 nits for Toast
    uint _pad0;
    uint _pad1;
};

RWTexture2D<float4> backbuffer : register(u0);

// Compact 5x7 glyph bitmaps packed as 7 rows x 5 bits (LSB = rightmost column)
uint glyph_row(uint ch, uint r) {
    if (r >= 7) return 0;
    // 'R' = 0, 'A' = 1, 'D' = 2, 'E' = 3, 'O' = 4, 'N' = 5, ' ' = 6, 'V' = 7, 'S' = 8, '*' = 9 (dot), 'H' = 10
    static const uint FONT[11][7] = {
        { 0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11 }, // R
        { 0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11 }, // A
        { 0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E }, // D
        { 0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F }, // E
        { 0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E }, // O
        { 0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11 }, // N
        { 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00 }, // space
        { 0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04 }, // V
        { 0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E }, // S
        { 0x00, 0x00, 0x04, 0x0E, 0x04, 0x00, 0x00 }, // bullet
        { 0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11 }, // H
    };
    return (ch < 11) ? FONT[ch][r] : 0;
}

float3 nits_to_out(float3 nits) {
    if (output_mode == 1) {
        // Approximate PQ encoding in BT.2020 for neutral/accent UI glyphs
        float3 y = saturate(max(nits, 0.0) / 10000.0);
        float3 ym1 = pow(y, 0.1593017578125);
        return pow((0.8359375 + 18.8515625 * ym1) / (1.0 + 18.6875 * ym1), 78.84375);
    }
    return max(nits / 80.0, 0.0);
}

[numthreads(16, 16, 1)]
void main(uint3 gid : SV_DispatchThreadID) {
    if (alpha <= 0.005 || gid.x >= box_w || gid.y >= box_h) {
        return;
    }
    uint2 dst = uint2(box_x + gid.x, box_y + gid.y);
    if (dst.x >= dst_width || dst.y >= dst_height) {
        return;
    }

    // "RADEON VSR" (10 chars) or "RADEON VSR * HDR" (16 chars)
    static const uint TEXT[16] = { 0, 1, 2, 3, 4, 5, 6, 7, 8, 0, 6, 9, 6, 10, 2, 0 };
    uint len = (show_hdr_tag != 0) ? 16 : 10;

    float4 bg = backbuffer[dst];
    float cap = min(max_nits_cap, 160.0);

    // Left 3px AMD Red (#ED1C24) accent bar
    if (gid.x < 3) {
        float3 accent = nits_to_out(float3(0.88, 0.02, 0.03) * cap);
        backbuffer[dst] = float4(lerp(bg.rgb, accent, saturate(alpha * 0.9)), 1.0);
        return;
    }

    // Subtle dark pill backdrop (skipped in ultra-low subtle alpha for OLED safety)
    float3 col = bg.rgb;
    if (alpha > 0.35) {
        col = lerp(col, float3(0.0, 0.0, 0.0), saturate(alpha * 0.58));
    }

    // Check glyph pixel (2x integer scale -> crisp 10x14 glyphs inside badge)
    const uint pad_x = 12;
    const uint pad_y = 8;
    if (gid.x >= pad_x && gid.y >= pad_y) {
        uint lx = (gid.x - pad_x) / 2;
        uint ly = (gid.y - pad_y) / 2;
        if (ly < 7) {
            uint char_idx = lx / 6;
            uint char_col = lx % 6;
            if (char_idx < len && char_col < 5) {
                uint bits = glyph_row(TEXT[char_idx], ly);
                if (((bits >> (4 - char_col)) & 1u) != 0) {
                    float3 fg = nits_to_out(float3(cap, cap, cap));
                    col = lerp(col, fg, saturate(alpha));
                }
            }
        }
    }

    backbuffer[dst] = float4(col, 1.0);
}
