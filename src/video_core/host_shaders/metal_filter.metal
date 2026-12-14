// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// The scale_force filter functions below (filter_cubic, sample_bicubic, scale_force_dist,
// filter_scale_force_fs) are ported from https://github.com/BreadFish64/ScaleFish/tree/master/scale_force:
//
// MIT License
//
// Copyright (c) 2020 BreadFish64
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

// The Anime4K filter functions below (anime4k_x_gradient_fs, anime4k_y_gradient_fs,
// anime4k_refine_fs and helpers) are ported from Anime4K:
//
// MIT License
//
// Copyright (c) 2019 bloc97
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <metal_stdlib>
using namespace metal;

struct FilterUniforms {
    float2 tex_scale;
    float2 tex_offset;
    float scale;
    float3 pad;
};

struct FilterVertexOut {
    float4 position [[position]];
    float2 tex_coord;
};

vertex FilterVertexOut filter_fullscreen_vs(uint vid [[vertex_id]],
                                          constant FilterUniforms& uniforms [[buffer(0)]]) {
    FilterVertexOut out;
    const float x = float((vid & 1) << 2);
    const float y = float((vid & 2) << 1);
    out.position = float4(x - 1.0, 1.0 - y, 0.0, 1.0);
    out.tex_coord = fma(float2(x, y) * 0.5, uniforms.tex_scale, uniforms.tex_offset);
    return out;
}

static float4 filter_cubic(float v) {
    const float4 n = float4(1.0, 2.0, 3.0, 4.0) - v;
    const float4 s = n * n * n;
    const float x = s.x;
    const float y = s.y - 4.0 * s.x;
    const float z = s.z - 4.0 * s.y + 6.0 * s.x;
    const float w = 6.0 - x - y - z;
    return float4(x, y, z, w) * (1.0 / 6.0);
}

static float4 sample_bicubic(texture2d<float> tex, sampler samp, float2 tex_coords,
                             float2 tex_size, float2 inv_tex_size) {
    float2 coords = tex_coords * tex_size - 0.5;
    const float2 fxy = fract(coords);
    coords -= fxy;

    const float4 xcubic = filter_cubic(fxy.x);
    const float4 ycubic = filter_cubic(fxy.y);

    const float4 c = coords.xxyy + float2(-0.5, +1.5).xyxy;
    const float4 s = float4(xcubic.xz + xcubic.yw, ycubic.xz + ycubic.yw);
    float4 offset = c + float4(xcubic.yw, ycubic.yw) / s;
    offset *= inv_tex_size.xxyy;

    const float4 sample0 = tex.sample(samp, offset.xz, level(0.0));
    const float4 sample1 = tex.sample(samp, offset.yz, level(0.0));
    const float4 sample2 = tex.sample(samp, offset.xw, level(0.0));
    const float4 sample3 = tex.sample(samp, offset.yw, level(0.0));

    const float sx = s.x / (s.x + s.y);
    const float sy = s.z / (s.z + s.w);
    return mix(mix(sample3, sample2, sx), mix(sample1, sample0, sx), sy);
}

fragment float4 filter_bicubic_fs(FilterVertexOut in [[stage_in]],
                                  texture2d<float> input_texture [[texture(0)]],
                                  sampler samp [[sampler(0)]]) {
    const float2 tex_size = float2(input_texture.get_width(), input_texture.get_height());
    return sample_bicubic(input_texture, samp, in.tex_coord, tex_size, 1.0 / tex_size);
}

static float4 scale_force_dist(float4 A, float4 B, float4 C, float4 D, float4x3 center_matrix,
                               float4 center_alpha) {
    constexpr float3 K = float3(0.2627, 0.6780, 0.0593);
    constexpr float LUMINANCE_WEIGHT = 0.6;
    const float3x3 YCBCR_MATRIX = float3x3(
        K * LUMINANCE_WEIGHT,
        float3(-0.5 * K.r / (1.0 - K.b), -0.5 * K.g / (1.0 - K.b), 0.5),
        float3(0.5, -0.5 * K.g / (1.0 - K.r), -0.5 * K.b / (1.0 - K.r)));

    const float4x3 colors = float4x3(A.rgb, B.rgb, C.rgb, D.rgb) - center_matrix;
    const float4x3 YCbCr = YCBCR_MATRIX * colors;
    float4 color_dist = float3(1.0) * YCbCr;
    color_dist *= color_dist;
    const float4 alpha = float4(A.a, B.a, C.a, D.a);
    return sqrt((color_dist + abs(center_alpha - alpha)) * alpha * center_alpha);
}

fragment float4 filter_scale_force_fs(FilterVertexOut in [[stage_in]],
                                      texture2d<float> input_texture [[texture(0)]],
                                      sampler samp [[sampler(0)]]) {
    const float4 bl = input_texture.sample(samp, in.tex_coord, level(0.0), int2(-1, -1));
    const float4 bc = input_texture.sample(samp, in.tex_coord, level(0.0), int2(0, -1));
    const float4 br = input_texture.sample(samp, in.tex_coord, level(0.0), int2(1, -1));
    const float4 cl = input_texture.sample(samp, in.tex_coord, level(0.0), int2(-1, 0));
    const float4 cc = input_texture.sample(samp, in.tex_coord, level(0.0));
    const float4 cr = input_texture.sample(samp, in.tex_coord, level(0.0), int2(1, 0));
    const float4 tl = input_texture.sample(samp, in.tex_coord, level(0.0), int2(-1, 1));
    const float4 tc = input_texture.sample(samp, in.tex_coord, level(0.0), int2(0, 1));
    const float4 tr = input_texture.sample(samp, in.tex_coord, level(0.0), int2(1, 1));

    const float2 tex_size = float2(input_texture.get_width(), input_texture.get_height());
    const float2 inv_tex_size = 1.0 / tex_size;
    const float4x3 center_matrix = float4x3(cc.rgb, cc.rgb, cc.rgb, cc.rgb);
    const float4 center_alpha = cc.aaaa;

    const float4 offset_tl = scale_force_dist(tl, tc, tr, cr, center_matrix, center_alpha);
    const float4 offset_br = scale_force_dist(br, bc, bl, cl, center_matrix, center_alpha);

    const float total_dist = dot(offset_tl + offset_br, float4(1.0));
    const float4 tmp = offset_tl - offset_br;
    const float2 total_offset = tmp.wy + tmp.zz + float2(-tmp.x, tmp.x);

    if (total_dist == 0.0) {
        return cc;
    }

    const float clamp_val = length(total_offset) / total_dist;
    const float2 final_offset = clamp(total_offset, -clamp_val, clamp_val) * inv_tex_size;
    return sample_bicubic(input_texture, samp, in.tex_coord - final_offset, tex_size, inv_tex_size);
}

static float xbrz_color_dist(float4 a, float4 b) {
    constexpr float3 K = float3(0.2627, 0.6780, 0.0593);
    const float3x3 MATRIX = float3x3(
        K,
        float3(-0.5 * K.r / (1.0 - K.b), -0.5 * K.g / (1.0 - K.b), 0.5),
        float3(0.5, -0.5 * K.g / (1.0 - K.r), -0.5 * K.b / (1.0 - K.r)));
    const float4 diff = a - b;
    const float3 YCbCr = diff.rgb * MATRIX;
    const float d = length(YCbCr);
    return sqrt(a.a * b.a * d * d + diff.a * diff.a);
}

static bool xbrz_eq(float4 pixA, float4 pixB) {
    constexpr float EQUAL_COLOR_TOLERANCE = 30.0 / 255.0;
    return xbrz_color_dist(pixA, pixB) < EQUAL_COLOR_TOLERANCE;
}

static float xbrz_left_ratio(float2 center, float2 origin, float2 direction, float scale) {
    const float2 P0 = center - origin;
    const float2 proj = direction * (dot(P0, direction) / dot(direction, direction));
    const float2 distv = P0 - proj;
    const float2 orth = float2(-direction.y, direction.x);
    const float side = sign(dot(P0, orth));
    const float v = side * length(distv * scale);
    return smoothstep(-sqrt(2.0) / 2.0, sqrt(2.0) / 2.0, v);
}

fragment float4 filter_xbrz_fs(FilterVertexOut in [[stage_in]],
                               constant FilterUniforms& uniforms [[buffer(0)]],
                               texture2d<float> tex [[texture(0)]],
                               sampler samp [[sampler(0)]]) {
    constexpr int BLEND_NONE = 0;
    constexpr int BLEND_NORMAL = 1;
    constexpr int BLEND_DOMINANT = 2;
    constexpr float STEEP_DIRECTION_THRESHOLD = 2.2;
    constexpr float DOMINANT_DIRECTION_THRESHOLD = 3.6;

    const float2 source_size = float2(tex.get_width(), tex.get_height());
    const float2 pos = fract(in.tex_coord * source_size) - float2(0.5, 0.5);
    const float2 coord = in.tex_coord - pos / source_size;

    const float4 A = tex.sample(samp, coord, int2(-1, -1));
    const float4 B = tex.sample(samp, coord, int2(0, -1));
    const float4 C = tex.sample(samp, coord, int2(1, -1));
    const float4 D = tex.sample(samp, coord, int2(-1, 0));
    const float4 E = tex.sample(samp, coord);
    const float4 F = tex.sample(samp, coord, int2(1, 0));
    const float4 G = tex.sample(samp, coord, int2(-1, 1));
    const float4 H = tex.sample(samp, coord, int2(0, 1));
    const float4 I = tex.sample(samp, coord, int2(1, 1));

    const float4 P_0_2 = tex.sample(samp, coord, int2(0, 2));
    const float4 P_2_0 = tex.sample(samp, coord, int2(2, 0));
    const float4 P_1_2 = tex.sample(samp, coord, int2(1, 2));
    const float4 P_2_1 = tex.sample(samp, coord, int2(2, 1));
    const float4 P_n2_1 = tex.sample(samp, coord, int2(-2, 1));
    const float4 P_n1_2 = tex.sample(samp, coord, int2(-1, 2));
    const float4 P_n2_0 = tex.sample(samp, coord, int2(-2, 0));
    const float4 P_1_n2 = tex.sample(samp, coord, int2(1, -2));
    const float4 P_2_n1 = tex.sample(samp, coord, int2(2, -1));
    const float4 P_0_n2 = tex.sample(samp, coord, int2(0, -2));
    const float4 P_n2_n1 = tex.sample(samp, coord, int2(-2, -1));
    const float4 P_n1_n2 = tex.sample(samp, coord, int2(-1, -2));

    int4 blendResult = int4(BLEND_NONE);

    if (!(all(E == F) && all(H == I)) && !(all(E == H) && all(F == I))) {
        const float dist_H_F = xbrz_color_dist(G, E) + xbrz_color_dist(E, C) +
                               xbrz_color_dist(P_0_2, I) + xbrz_color_dist(I, P_2_0) +
                               4.0 * xbrz_color_dist(H, F);
        const float dist_E_I = xbrz_color_dist(D, H) + xbrz_color_dist(H, P_1_2) +
                               xbrz_color_dist(B, F) + xbrz_color_dist(F, P_2_1) +
                               4.0 * xbrz_color_dist(E, I);
        const bool dominant = (DOMINANT_DIRECTION_THRESHOLD * dist_H_F) < dist_E_I;
        blendResult.z = ((dist_H_F < dist_E_I) && any(E != F) && any(E != H))
                            ? (dominant ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    if (!(all(D == E) && all(G == H)) && !(all(D == G) && all(E == H))) {
        const float dist_G_E = xbrz_color_dist(P_n2_1, D) + xbrz_color_dist(D, B) +
                               xbrz_color_dist(P_n1_2, H) + xbrz_color_dist(H, F) +
                               4.0 * xbrz_color_dist(G, E);
        const float dist_D_H = xbrz_color_dist(P_n2_0, G) + xbrz_color_dist(G, P_0_2) +
                               xbrz_color_dist(A, E) + xbrz_color_dist(E, I) +
                               4.0 * xbrz_color_dist(D, H);
        const bool dominant = (DOMINANT_DIRECTION_THRESHOLD * dist_D_H) < dist_G_E;
        blendResult.w = ((dist_G_E > dist_D_H) && any(E != D) && any(E != H))
                            ? (dominant ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    if (!(all(B == C) && all(E == F)) && !(all(B == E) && all(C == F))) {
        const float dist_E_C = xbrz_color_dist(D, B) + xbrz_color_dist(B, P_1_n2) +
                               xbrz_color_dist(H, F) + xbrz_color_dist(F, P_2_n1) +
                               4.0 * xbrz_color_dist(E, C);
        const float dist_B_F = xbrz_color_dist(A, E) + xbrz_color_dist(E, I) +
                               xbrz_color_dist(P_0_n2, C) + xbrz_color_dist(C, P_2_0) +
                               4.0 * xbrz_color_dist(B, F);
        const bool dominant = (DOMINANT_DIRECTION_THRESHOLD * dist_B_F) < dist_E_C;
        blendResult.y = ((dist_E_C > dist_B_F) && any(E != B) && any(E != F))
                            ? (dominant ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    if (!(all(A == B) && all(D == E)) && !(all(A == D) && all(B == E))) {
        const float dist_D_B = xbrz_color_dist(P_n2_0, A) + xbrz_color_dist(A, P_0_n2) +
                               xbrz_color_dist(G, E) + xbrz_color_dist(E, C) +
                               4.0 * xbrz_color_dist(D, B);
        const float dist_A_E = xbrz_color_dist(P_n2_n1, D) + xbrz_color_dist(D, H) +
                               xbrz_color_dist(P_n1_n2, B) + xbrz_color_dist(B, F) +
                               4.0 * xbrz_color_dist(A, E);
        const bool dominant = (DOMINANT_DIRECTION_THRESHOLD * dist_D_B) < dist_A_E;
        blendResult.x = ((dist_D_B < dist_A_E) && any(E != D) && any(E != B))
                            ? (dominant ? BLEND_DOMINANT : BLEND_NORMAL)
                            : BLEND_NONE;
    }

    float4 res = E;
    if (blendResult.z != BLEND_NONE) {
        const float dist_F_G = xbrz_color_dist(F, G);
        const float dist_H_C = xbrz_color_dist(H, C);
        const bool doLineBlend =
            (blendResult.z == BLEND_DOMINANT ||
             !((blendResult.y != BLEND_NONE && !xbrz_eq(E, G)) ||
               (blendResult.w != BLEND_NONE && !xbrz_eq(E, C)) ||
               (xbrz_eq(G, H) && xbrz_eq(H, I) && xbrz_eq(I, F) && xbrz_eq(F, C) &&
                !xbrz_eq(E, I))));
        float2 origin = float2(0.0, 1.0 / sqrt(2.0));
        float2 direction = float2(1.0, -1.0);
        if (doLineBlend) {
            const bool haveShallow =
                (STEEP_DIRECTION_THRESHOLD * dist_F_G <= dist_H_C) && any(E != G) && any(D != G);
            const bool haveSteep =
                (STEEP_DIRECTION_THRESHOLD * dist_H_C <= dist_F_G) && any(E != C) && any(B != C);
            origin = haveShallow ? float2(0.0, 0.25) : float2(0.0, 0.5);
            direction.x += haveShallow ? 1.0 : 0.0;
            direction.y -= haveSteep ? 1.0 : 0.0;
        }
        const float4 blendPix = mix(H, F, step(xbrz_color_dist(E, F), xbrz_color_dist(E, H)));
        res = mix(res, blendPix, xbrz_left_ratio(pos, origin, direction, uniforms.scale));
    }

    if (blendResult.w != BLEND_NONE) {
        const float dist_H_A = xbrz_color_dist(H, A);
        const float dist_D_I = xbrz_color_dist(D, I);
        const bool doLineBlend =
            (blendResult.w == BLEND_DOMINANT ||
             !((blendResult.z != BLEND_NONE && !xbrz_eq(E, A)) ||
               (blendResult.x != BLEND_NONE && !xbrz_eq(E, I)) ||
               (xbrz_eq(A, D) && xbrz_eq(D, G) && xbrz_eq(G, H) && xbrz_eq(H, I) &&
                !xbrz_eq(E, G))));
        float2 origin = float2(-1.0 / sqrt(2.0), 0.0);
        float2 direction = float2(1.0, 1.0);
        if (doLineBlend) {
            const bool haveShallow =
                (STEEP_DIRECTION_THRESHOLD * dist_H_A <= dist_D_I) && any(E != A) && any(B != A);
            const bool haveSteep =
                (STEEP_DIRECTION_THRESHOLD * dist_D_I <= dist_H_A) && any(E != I) && any(F != I);
            origin = haveShallow ? float2(-0.25, 0.0) : float2(-0.5, 0.0);
            direction.y += haveShallow ? 1.0 : 0.0;
            direction.x += haveSteep ? 1.0 : 0.0;
        }
        const float4 blendPix = mix(H, D, step(xbrz_color_dist(E, D), xbrz_color_dist(E, H)));
        res = mix(res, blendPix, xbrz_left_ratio(pos, origin, direction, uniforms.scale));
    }

    if (blendResult.y != BLEND_NONE) {
        const float dist_B_I = xbrz_color_dist(B, I);
        const float dist_F_A = xbrz_color_dist(F, A);
        const bool doLineBlend =
            (blendResult.y == BLEND_DOMINANT ||
             !((blendResult.x != BLEND_NONE && !xbrz_eq(E, I)) ||
               (blendResult.z != BLEND_NONE && !xbrz_eq(E, A)) ||
               (xbrz_eq(I, F) && xbrz_eq(F, C) && xbrz_eq(C, B) && xbrz_eq(B, A) &&
                !xbrz_eq(E, C))));
        float2 origin = float2(1.0 / sqrt(2.0), 0.0);
        float2 direction = float2(-1.0, -1.0);
        if (doLineBlend) {
            const bool haveShallow =
                (STEEP_DIRECTION_THRESHOLD * dist_B_I <= dist_F_A) && any(E != I) && any(H != I);
            const bool haveSteep =
                (STEEP_DIRECTION_THRESHOLD * dist_F_A <= dist_B_I) && any(E != A) && any(D != A);
            origin = haveShallow ? float2(0.25, 0.0) : float2(0.5, 0.0);
            direction.y -= haveShallow ? 1.0 : 0.0;
            direction.x -= haveSteep ? 1.0 : 0.0;
        }
        const float4 blendPix = mix(F, B, step(xbrz_color_dist(E, B), xbrz_color_dist(E, F)));
        res = mix(res, blendPix, xbrz_left_ratio(pos, origin, direction, uniforms.scale));
    }

    if (blendResult.x != BLEND_NONE) {
        const float dist_D_C = xbrz_color_dist(D, C);
        const float dist_B_G = xbrz_color_dist(B, G);
        const bool doLineBlend =
            (blendResult.x == BLEND_DOMINANT ||
             !((blendResult.w != BLEND_NONE && !xbrz_eq(E, C)) ||
               (blendResult.y != BLEND_NONE && !xbrz_eq(E, G)) ||
               (xbrz_eq(C, B) && xbrz_eq(B, A) && xbrz_eq(A, D) && xbrz_eq(D, G) &&
                !xbrz_eq(E, A))));
        float2 origin = float2(0.0, -1.0 / sqrt(2.0));
        float2 direction = float2(-1.0, 1.0);
        if (doLineBlend) {
            const bool haveShallow =
                (STEEP_DIRECTION_THRESHOLD * dist_D_C <= dist_B_G) && any(E != C) && any(F != C);
            const bool haveSteep =
                (STEEP_DIRECTION_THRESHOLD * dist_B_G <= dist_D_C) && any(E != G) && any(H != G);
            origin = haveShallow ? float2(0.0, -0.25) : float2(0.0, -0.5);
            direction.x -= haveShallow ? 1.0 : 0.0;
            direction.y += haveSteep ? 1.0 : 0.0;
        }
        const float4 blendPix = mix(D, B, step(xbrz_color_dist(E, B), xbrz_color_dist(E, D)));
        res = mix(res, blendPix, xbrz_left_ratio(pos, origin, direction, uniforms.scale));
    }

    return res;
}

static float mmpx_luma(float4 col) {
    return dot(col.rgb, float3(0.2126, 0.7152, 0.0722)) * (1.0 - col.a);
}

static bool mmpx_same(float4 B, float4 A0) {
    return all(B == A0);
}

static bool mmpx_notsame(float4 B, float4 A0) {
    return any(B != A0);
}

static bool mmpx_all_eq2(float4 B, float4 A0, float4 A1) {
    return mmpx_same(B, A0) && mmpx_same(B, A1);
}

static bool mmpx_all_eq3(float4 B, float4 A0, float4 A1, float4 A2) {
    return mmpx_same(B, A0) && mmpx_same(B, A1) && mmpx_same(B, A2);
}

static bool mmpx_all_eq4(float4 B, float4 A0, float4 A1, float4 A2, float4 A3) {
    return mmpx_same(B, A0) && mmpx_same(B, A1) && mmpx_same(B, A2) && mmpx_same(B, A3);
}

static bool mmpx_any_eq3(float4 B, float4 A0, float4 A1, float4 A2) {
    return mmpx_same(B, A0) || mmpx_same(B, A1) || mmpx_same(B, A2);
}

static bool mmpx_none_eq2(float4 B, float4 A0, float4 A1) {
    return mmpx_notsame(B, A0) && mmpx_notsame(B, A1);
}

static bool mmpx_none_eq4(float4 B, float4 A0, float4 A1, float4 A2, float4 A3) {
    return mmpx_notsame(B, A0) && mmpx_notsame(B, A1) && mmpx_notsame(B, A2) &&
           mmpx_notsame(B, A3);
}

#define MMPX_SRC(x, y) tex.sample(samp, coord + float2(x, y) / source_size)

fragment float4 filter_mmpx_fs(FilterVertexOut in [[stage_in]],
                               texture2d<float> tex [[texture(0)]],
                               sampler samp [[sampler(0)]]) {
    const float2 source_size = float2(tex.get_width(), tex.get_height());
    const float2 pos = fract(in.tex_coord * source_size) - float2(0.5, 0.5);
    const float2 coord = in.tex_coord - pos / source_size;

    const float4 E = MMPX_SRC(0.0, 0.0);
    const float4 A = MMPX_SRC(-1.0, -1.0);
    const float4 B = MMPX_SRC(0.0, -1.0);
    const float4 C = MMPX_SRC(1.0, -1.0);
    const float4 D = MMPX_SRC(-1.0, 0.0);
    const float4 F = MMPX_SRC(1.0, 0.0);
    const float4 G = MMPX_SRC(-1.0, 1.0);
    const float4 H = MMPX_SRC(0.0, 1.0);
    const float4 I = MMPX_SRC(1.0, 1.0);

    float4 J = E;
    float4 K = E;
    float4 L = E;
    float4 M = E;

    if (mmpx_same(E, A) && mmpx_same(E, B) && mmpx_same(E, C) && mmpx_same(E, D) &&
        mmpx_same(E, F) && mmpx_same(E, G) && mmpx_same(E, H) && mmpx_same(E, I)) {
        return E;
    }

    const float4 P = MMPX_SRC(0.0, 2.0);
    const float4 Q = MMPX_SRC(-2.0, 0.0);
    const float4 R = MMPX_SRC(2.0, 0.0);
    const float4 S = MMPX_SRC(0.0, -2.0);

    const float Bl = mmpx_luma(B);
    const float Dl = mmpx_luma(D);
    const float El = mmpx_luma(E);
    const float Fl = mmpx_luma(F);
    const float Hl = mmpx_luma(H);

    if ((mmpx_same(D, B) && mmpx_notsame(D, H) && mmpx_notsame(D, F)) &&
        ((El >= Dl) || mmpx_same(E, A)) && mmpx_any_eq3(E, A, C, G) &&
        ((El < Dl) || mmpx_notsame(A, D) || mmpx_notsame(E, P) || mmpx_notsame(E, Q))) {
        J = mix(D, J, 0.5);
    }
    if ((mmpx_same(B, F) && mmpx_notsame(B, D) && mmpx_notsame(B, H)) &&
        ((El >= Bl) || mmpx_same(E, C)) && mmpx_any_eq3(E, A, C, I) &&
        ((El < Bl) || mmpx_notsame(C, B) || mmpx_notsame(E, P) || mmpx_notsame(E, R))) {
        K = mix(B, K, 0.5);
    }
    if ((mmpx_same(H, D) && mmpx_notsame(H, F) && mmpx_notsame(H, B)) &&
        ((El >= Hl) || mmpx_same(E, G)) && mmpx_any_eq3(E, A, G, I) &&
        ((El < Hl) || mmpx_notsame(G, H) || mmpx_notsame(E, S) || mmpx_notsame(E, Q))) {
        L = mix(H, L, 0.5);
    }
    if ((mmpx_same(F, H) && mmpx_notsame(F, B) && mmpx_notsame(F, D)) &&
        ((El >= Fl) || mmpx_same(E, I)) && mmpx_any_eq3(E, C, G, I) &&
        ((El < Fl) || mmpx_notsame(I, H) || mmpx_notsame(E, R) || mmpx_notsame(E, S))) {
        M = mix(F, M, 0.5);
    }

    if (mmpx_notsame(E, F) && mmpx_all_eq4(E, C, I, D, Q) && mmpx_all_eq2(F, B, H) &&
        mmpx_notsame(F, MMPX_SRC(3.0, 0.0))) {
        M = mix(M, F, 0.5);
        K = mix(K, M, 0.5);
    }
    if (mmpx_notsame(E, D) && mmpx_all_eq4(E, A, G, F, R) && mmpx_all_eq2(D, B, H) &&
        mmpx_notsame(D, MMPX_SRC(-3.0, 0.0))) {
        L = mix(L, D, 0.5);
        J = mix(J, L, 0.5);
    }
    if (mmpx_notsame(E, H) && mmpx_all_eq4(E, G, I, B, P) && mmpx_all_eq2(H, D, F) &&
        mmpx_notsame(H, MMPX_SRC(0.0, 3.0))) {
        M = mix(M, H, 0.5);
        L = mix(L, M, 0.5);
    }
    if (mmpx_notsame(E, B) && mmpx_all_eq4(E, A, C, H, S) && mmpx_all_eq2(B, D, F) &&
        mmpx_notsame(B, MMPX_SRC(0.0, -3.0))) {
        K = mix(K, B, 0.5);
        J = mix(J, K, 0.5);
    }

    if ((Bl < El) && mmpx_all_eq4(E, G, H, I, S) && mmpx_none_eq4(E, A, D, C, F)) {
        K = mix(K, B, 0.5);
        J = mix(J, K, 0.5);
    }
    if ((Hl < El) && mmpx_all_eq4(E, A, B, C, P) && mmpx_none_eq4(E, D, G, I, F)) {
        M = mix(M, H, 0.5);
        L = mix(L, M, 0.5);
    }
    if ((Fl < El) && mmpx_all_eq4(E, A, D, G, Q) && mmpx_none_eq4(E, B, C, I, H)) {
        M = mix(M, F, 0.5);
        K = mix(K, M, 0.5);
    }
    if ((Dl < El) && mmpx_all_eq4(E, C, F, I, R) && mmpx_none_eq4(E, B, A, G, H)) {
        L = mix(L, D, 0.5);
        J = mix(J, L, 0.5);
    }

    if (mmpx_notsame(H, B)) {
        if (mmpx_notsame(H, A) && mmpx_notsame(H, E) && mmpx_notsame(H, C)) {
            if (mmpx_all_eq3(H, G, F, R) && mmpx_none_eq2(H, D, MMPX_SRC(2.0, -1.0))) {
                L = mix(M, L, 0.5);
            }
            if (mmpx_all_eq3(H, I, D, Q) && mmpx_none_eq2(H, F, MMPX_SRC(-2.0, -1.0))) {
                M = mix(L, M, 0.5);
            }
        }
        if (mmpx_notsame(B, I) && mmpx_notsame(B, G) && mmpx_notsame(B, E)) {
            if (mmpx_all_eq3(B, A, F, R) && mmpx_none_eq2(B, D, MMPX_SRC(2.0, 1.0))) {
                J = mix(K, L, 0.5);
            }
            if (mmpx_all_eq3(B, C, D, Q) && mmpx_none_eq2(B, F, MMPX_SRC(-2.0, 1.0))) {
                K = mix(J, K, 0.5);
            }
        }
    }

    if (mmpx_notsame(F, D)) {
        if (mmpx_notsame(D, I) && mmpx_notsame(D, E) && mmpx_notsame(D, C)) {
            if (mmpx_all_eq3(D, A, H, S) && mmpx_none_eq2(D, B, MMPX_SRC(1.0, 2.0))) {
                J = mix(L, J, 0.5);
            }
            if (mmpx_all_eq3(D, G, B, P) && mmpx_none_eq2(D, H, MMPX_SRC(1.0, 2.0))) {
                L = mix(J, L, 0.5);
            }
        }
        if (mmpx_notsame(F, E) && mmpx_notsame(F, A) && mmpx_notsame(F, G)) {
            if (mmpx_all_eq3(F, C, H, S) && mmpx_none_eq2(F, B, MMPX_SRC(-1.0, 2.0))) {
                K = mix(M, K, 0.5);
            }
            if (mmpx_all_eq3(F, I, B, P) && mmpx_none_eq2(F, H, MMPX_SRC(-1.0, -2.0))) {
                M = mix(K, M, 0.5);
            }
        }
    }

    const float2 a = fract(in.tex_coord * source_size);
    return (a.x < 0.5) ? (a.y < 0.5 ? J : L) : (a.y < 0.5 ? K : M);
}

#undef MMPX_SRC

#define GET_LUM(xoffset) \
    dot(K, tex_input.sample(samp, in.tex_coord, level(0.0), int2(xoffset, 0)).rgb)

fragment float2 anime4k_x_gradient_fs(FilterVertexOut in [[stage_in]],
                                      texture2d<float> tex_input [[texture(0)]],
                                      sampler samp [[sampler(0)]]) {
    constexpr float3 K = float3(0.2627, 0.6780, 0.0593);
    const float l = GET_LUM(-1);
    const float c = GET_LUM(0);
    const float r = GET_LUM(1);
    return float2(r - l, l + 2.0 * c + r);
}

#undef GET_LUM

fragment float anime4k_y_gradient_fs(FilterVertexOut in [[stage_in]],
                                     texture2d<float> tex_input [[texture(0)]],
                                     sampler samp [[sampler(0)]]) {
    const float2 t = tex_input.sample(samp, in.tex_coord, level(0.0), int2(0, 1)).xy;
    const float2 c = tex_input.sample(samp, in.tex_coord, level(0.0)).xy;
    const float2 b = tex_input.sample(samp, in.tex_coord, level(0.0), int2(0, -1)).xy;
    const float2 grad = float2(t.x + 2.0 * c.x + b.x, b.y - t.y);
    return 1.0 - length(grad);
}

struct RGBAL {
    float4 c;
    float l;
};

static float4 anime4k_average(float4 cc, float4 a, float4 b, float4 c) {
    constexpr float STRENGTH = 0.6;
    return cc * (1.0 - STRENGTH) + ((a + b + c) / 3.0) * STRENGTH;
}

static float min3v(float a, float b, float c) {
    return min(min(a, b), c);
}

static float max3v(float a, float b, float c) {
    return max(max(a, b), c);
}

#define GET_RGBAL(x_offset, y_offset)                                                             \
    RGBAL{HOOKED.sample(samp, in.tex_coord, level(0.0), int2(x_offset, y_offset)),                \
          LUMAD.sample(samp, in.tex_coord, level(0.0), int2(x_offset, y_offset)).x}

fragment float4 anime4k_refine_fs(FilterVertexOut in [[stage_in]],
                                  texture2d<float> HOOKED [[texture(0)]],
                                  texture2d<float> LUMAD [[texture(1)]],
                                  sampler samp [[sampler(0)]]) {
    constexpr float LINE_DETECT_THRESHOLD = 0.4;

    const RGBAL cc = GET_RGBAL(0, 0);
    if (cc.l > LINE_DETECT_THRESHOLD) {
        return cc.c;
    }

    const RGBAL tl = GET_RGBAL(-1, -1);
    const RGBAL t = GET_RGBAL(0, -1);
    const RGBAL tr = GET_RGBAL(1, -1);
    const RGBAL l = GET_RGBAL(-1, 0);
    const RGBAL r = GET_RGBAL(1, 0);
    const RGBAL bl = GET_RGBAL(-1, 1);
    const RGBAL b = GET_RGBAL(0, 1);
    const RGBAL br = GET_RGBAL(1, 1);

    float maxDark = max3v(br.l, b.l, bl.l);
    float minLight = min3v(tl.l, t.l, tr.l);
    if (minLight > cc.l && minLight > maxDark) {
        return anime4k_average(cc.c, tl.c, t.c, tr.c);
    }
    maxDark = max3v(tl.l, t.l, tr.l);
    minLight = min3v(br.l, b.l, bl.l);
    if (minLight > cc.l && minLight > maxDark) {
        return anime4k_average(cc.c, br.c, b.c, bl.c);
    }

    maxDark = max3v(cc.l, l.l, b.l);
    minLight = min3v(r.l, t.l, tr.l);
    if (minLight > maxDark) {
        return anime4k_average(cc.c, r.c, t.c, tr.c);
    }
    maxDark = max3v(cc.l, r.l, t.l);
    minLight = min3v(bl.l, l.l, b.l);
    if (minLight > maxDark) {
        return anime4k_average(cc.c, bl.c, l.c, b.c);
    }

    maxDark = max3v(l.l, tl.l, bl.l);
    minLight = min3v(r.l, br.l, tr.l);
    if (minLight > cc.l && minLight > maxDark) {
        return anime4k_average(cc.c, r.c, br.c, tr.c);
    }
    maxDark = max3v(r.l, br.l, tr.l);
    minLight = min3v(l.l, tl.l, bl.l);
    if (minLight > cc.l && minLight > maxDark) {
        return anime4k_average(cc.c, l.c, tl.c, bl.c);
    }

    maxDark = max3v(cc.l, l.l, t.l);
    minLight = min3v(r.l, br.l, b.l);
    if (minLight > maxDark) {
        return anime4k_average(cc.c, r.c, br.c, b.c);
    }
    maxDark = max3v(cc.l, r.l, b.l);
    minLight = min3v(t.l, l.l, tl.l);
    if (minLight > maxDark) {
        return anime4k_average(cc.c, t.c, l.c, tl.c);
    }

    return cc.c;
}

#undef GET_RGBAL
