// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <metal_stdlib>
using namespace metal;

struct DepthEnhanceParams {
    uint full_w;
    uint full_h;
    uint half_w;
    uint half_h;

    uint qtr_w;
    uint qtr_h;
    uint flags;
    uint viz_mode;

    float2 p00;
    float2 du_x;

    float2 du_y;
    float2 tan_half_fov;

    float far_near_ratio;
    float sky_threshold;
    float ui_near_cutoff;
    float ao_strength;

    float ao_radius;
    float ao_depth_sigma;
    float sun_shadow_strength;
    float sun_shadow_length;

    float sun_azimuth_deg;
    float sun_elevation_deg;
    float relight_strength;
    float grade_strength;

    float bloom_threshold;
    float bloom_strength;
    float dof_strength;
    float dof_focus;

    float dof_range;
    float kuwahara_radius;
    float split_pos;
    float rim_angle_deg;

    float4 rim_color_strength; // xyz = sRGB rim color, w = rim_strength
    float4 fog_color_strength; // xyz = sRGB fog color, w = fog_strength

    float fog_start;
    float fog_end;
    float outline_strength;
    float outline_threshold;

    float4 shadow_light_right;
    float4 shadow_light_up;
    float4 shadow_light_fwd;
    float4 shadow_box_params; // x=center_z, y=inv_half_extent, z=depth_half, w=inv_depth_span
};

struct DepthEnhanceProbe {
    float z_min;
    float z_max;
    float d_min;
    float d_max;
    uint sky_count;
    uint valid_count;
    uint near_ui_count;
    uint ao_sum_fixed;
    uint edge_total;
    uint edge_matched;
    uint edge_flat;
    uint luma_sum_fixed;
};

constant uint kFlagInvertDepth = 1u << 0;
constant uint kFlagWBuffering = 1u << 1;
constant uint kFlagSSAO = 1u << 2;
constant uint kFlagRim = 1u << 3;
constant uint kFlagFog = 1u << 4;
constant uint kFlagOutline = 1u << 5;
constant uint kFlagFogAffectSky = 1u << 6;
constant uint kFlagSunShadows = 1u << 7;
constant uint kFlagRelight = 1u << 8;
constant uint kFlagBloom = 1u << 9;
constant uint kFlagDoF = 1u << 10;
constant uint kFlagKuwahara = 1u << 11;
constant uint kFlagSplit = 1u << 12;
constant uint kFlagShadowMap3D = 1u << 13;

constant float kSkyZLinThreshold = 0.9995f;
constant float kPi = 3.14159265359f;
constant float kHalfPi = 1.57079632679f;
constant float kDegToRad = 0.01745329252f;

inline float3 srgb_to_linear(float3 c) {
    c = saturate(c);
    float3 lo = c / 12.92f;
    float3 hi = pow((c + 0.055f) / 1.055f, float3(2.4f));
    return select(hi, lo, c <= 0.04045f);
}

inline float3 linear_to_srgb(float3 c) {
    c = max(c, float3(0.0f));
    float3 lo = c * 12.92f;
    float3 hi = 1.055f * pow(c, float3(1.0f / 2.4f)) - 0.055f;
    return saturate(select(hi, lo, c <= 0.0031308f));
}

inline bool is_sky_zlin(float z_lin) {
    return z_lin >= kSkyZLinThreshold;
}

inline float zlin_to_eye(float z_lin, float far_near_ratio) {
    return 1.0f + z_lin * (max(far_near_ratio, 1.01f) - 1.0f);
}

inline float zlin_to_ref(float z_lin, float far_near_ratio, uint flags) {
    // Map hardware depth back through the canonical v0.4.5 k_ref=100 curve so all visual
    // presets (DoF focus/range, fog, rim/outline distance fades, near-UI cutoff) stay identical
    // regardless of each game's real near/far ratio (e.g. ACNL=35, ORAS=62.5, MK7=16667).
    if (is_sky_zlin(z_lin)) {
        return 1.0f;
    }
    if ((flags & kFlagWBuffering) != 0u) {
        return clamp(z_lin, 0.0f, 0.999f);
    }
    float k = max(far_near_ratio, 1.01f);
    float d = (z_lin * k) / max(1.0f + z_lin * (k - 1.0f), 1e-5f);
    return clamp(d / max(100.0f - d * 99.0f, 1e-5f), 0.0f, 0.999f);
}

inline bool is_near_ui_z(float z_lin, float far_near_ratio, uint flags, float ui_near_cutoff) {
    return zlin_to_ref(z_lin, far_near_ratio, flags) <= ui_near_cutoff;
}

inline float3 reconstruct_view_pos(float2 uv, float z_eye, float2 tan_half_fov) {
    // Screen UV (0,0) = top-left, (1,1) = bottom-right.
    // View space: +X right, +Y up, +Z into screen away from camera.
    float2 ndc = float2(uv.x * 2.0f - 1.0f, 1.0f - uv.y * 2.0f);
    return float3(ndc * tan_half_fov * z_eye, z_eye);
}

inline float2 project_view_pos(float3 p, float2 tan_half_fov) {
    float2 ndc = p.xy / (max(p.z, 1e-4f) * max(tan_half_fov, float2(1e-4f)));
    return float2(ndc.x * 0.5f + 0.5f, 0.5f - ndc.y * 0.5f);
}

inline float3 compute_sun_dir(float azimuth_deg, float elevation_deg) {
    float az = azimuth_deg * kDegToRad;
    float el = clamp(elevation_deg, 8.0f, 82.0f) * kDegToRad;
    float ce = cos(el);
    return normalize(float3(ce * cos(az), sin(el), ce * sin(az)));
}

inline int2 clamp_coord(int2 p, uint w, uint h) {
    return clamp(p, int2(0), int2(int(w) - 1, int(h) - 1));
}

inline float load_zlin(texture2d<float, access::read> z_tex, int2 p, uint w, uint h) {
    return z_tex.read(uint2(clamp_coord(p, w, h))).r;
}

inline float luma_srgb(float3 c) {
    return dot(c, float3(0.2126f, 0.7152f, 0.0722f));
}

// Optional Pass 0: Smooth-weighted 4-sector Kuwahara painterly filter (inspired by reDS).
// Preserves crisp edges and shields high-contrast 2D text / near UI from smearing.
kernel void de_kuwahara(texture2d<half, access::read> in_color [[texture(0)]],
                        texture2d<float, access::read> zlin_tex [[texture(1)]],
                        texture2d<half, access::write> out_color [[texture(2)]],
                        constant DepthEnhanceParams& params [[buffer(0)]],
                        uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    int2 c = int2(gid);
    float3 orig = float3(in_color.read(gid).rgb);
    float zC = zlin_tex.read(gid).r;
    if (is_sky_zlin(zC) ||
        is_near_ui_z(zC, params.far_near_ratio, params.flags, params.ui_near_cutoff)) {
        out_color.write(half4(half3(orig), 1.0h), gid);
        return;
    }

    int r = clamp(int(round(params.kuwahara_radius)), 1, 4);
    float3 mean[4] = {float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f)};
    float3 sq[4] = {float3(0.0f), float3(0.0f), float3(0.0f), float3(0.0f)};
    float min_l = 1.0f;
    float max_l = 0.0f;
    float inv_cnt = 1.0f / float((r + 1) * (r + 1));

    for (int s = 0; s < 4; ++s) {
        int x0 = (s & 1) ? 0 : -r;
        int y0 = (s & 2) ? 0 : -r;
        float3 sum = float3(0.0f);
        float3 sum2 = float3(0.0f);
        for (int dy = 0; dy <= r; ++dy) {
            for (int dx = 0; dx <= r; ++dx) {
                int2 sc = clamp_coord(c + int2(x0 + dx, y0 + dy), params.full_w, params.full_h);
                float3 col = float3(in_color.read(uint2(sc)).rgb);
                sum += col;
                sum2 += col * col;
                float l = luma_srgb(col);
                min_l = min(min_l, l);
                max_l = max(max_l, l);
            }
        }
        mean[s] = sum * inv_cnt;
        sq[s] = max(sum2 * inv_cnt - mean[s] * mean[s], float3(0.0f));
    }

    // Soft polynomial variance weighting avoids harsh blocky flips between quadrants.
    float3 acc = float3(0.0f);
    float wsum = 0.0f;
    for (int s = 0; s < 4; ++s) {
        float var = sq[s].r + sq[s].g + sq[s].b;
        float w = 1.0f / (1.0f + pow(var * 64.0f, 3.0f));
        acc += mean[s] * w;
        wsum += w;
    }
    float3 painted = (wsum > 1e-6f) ? (acc / wsum) : orig;

    // Protect razor-sharp black-on-white 2D dialogue text (including anti-aliased glyph edges)
    // from painterly softening.
    float orig_l = luma_srgb(orig);
    float ui_text_guard = smoothstep(0.42f, 0.70f, max_l - min_l) *
                          smoothstep(0.78f, 0.94f, max_l);
    float blend = 1.0f - ui_text_guard * (orig_l < 0.72f || orig_l > 0.88f ? 0.96f : 0.65f);
    out_color.write(half4(half3(mix(orig, painted, blend)), 1.0h), gid);
}

// Pass 1: Sample raw hardware depth in screen orientation and linearize into R32Float [0, 1].
kernel void de_linearize_depth(texture2d<float, access::sample> src_depth [[texture(0)]],
                               texture2d<float, access::write> out_zlin [[texture(1)]],
                               constant DepthEnhanceParams& params [[buffer(0)]],
                               uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    constexpr sampler s_near(coord::normalized, address::clamp_to_edge, filter::nearest);
    float2 uv = (float2(gid) + 0.5f) / float2(params.full_w, params.full_h);
    float2 src_uv = clamp(params.p00 + params.du_x * uv.x + params.du_y * uv.y,
                          float2(0.0f), float2(1.0f));
    float d = src_depth.sample(s_near, src_uv).r;
    if (!isfinite(d)) {
        out_zlin.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }
    d = saturate(d);
    if ((params.flags & kFlagInvertDepth) != 0u) {
        d = 1.0f - d;
    }
    if (d >= params.sky_threshold) {
        out_zlin.write(float4(1.0f, 0.0f, 0.0f, 1.0f), gid);
        return;
    }
    float z_lin;
    if ((params.flags & kFlagWBuffering) != 0u) {
        z_lin = d;
    } else {
        float k = max(params.far_near_ratio, 1.01f);
        z_lin = d / max(k - d * (k - 1.0f), 1e-5f);
    }
    z_lin = clamp(z_lin, 0.0f, 0.999f);
    out_zlin.write(float4(z_lin, 0.0f, 0.0f, 1.0f), gid);
}

// Pass 2: Shared edge-aware view-space normal reconstruction (2nd-order finite difference
// best-fit side selector, Jimenez / XeGTAO). Oriented against -pC so steep side walls never invert.
kernel void de_reconstruct_normals(texture2d<float, access::read> zlin_tex [[texture(0)]],
                                   texture2d<half, access::write> out_normal [[texture(1)]],
                                   constant DepthEnhanceParams& params [[buffer(0)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    int2 c = int2(gid);
    float zC = load_zlin(zlin_tex, c, params.full_w, params.full_h);
    if (is_sky_zlin(zC) ||
        is_near_ui_z(zC, params.far_near_ratio, params.flags, params.ui_near_cutoff)) {
        out_normal.write(half4(0.0h, 0.0h, -1.0h, 0.0h), gid);
        return;
    }

    float k = params.far_near_ratio;
    float zE_C = zlin_to_eye(zC, k);

    float zL = load_zlin(zlin_tex, c + int2(-1, 0), params.full_w, params.full_h);
    float zL2 = load_zlin(zlin_tex, c + int2(-2, 0), params.full_w, params.full_h);
    float zR = load_zlin(zlin_tex, c + int2(1, 0), params.full_w, params.full_h);
    float zR2 = load_zlin(zlin_tex, c + int2(2, 0), params.full_w, params.full_h);

    float zT = load_zlin(zlin_tex, c + int2(0, -1), params.full_w, params.full_h);
    float zT2 = load_zlin(zlin_tex, c + int2(0, -2), params.full_w, params.full_h);
    float zB = load_zlin(zlin_tex, c + int2(0, 1), params.full_w, params.full_h);
    float zB2 = load_zlin(zlin_tex, c + int2(0, 2), params.full_w, params.full_h);

    float zE_L = zlin_to_eye(zL, k);
    float zE_L2 = zlin_to_eye(zL2, k);
    float zE_R = zlin_to_eye(zR, k);
    float zE_R2 = zlin_to_eye(zR2, k);
    float zE_T = zlin_to_eye(zT, k);
    float zE_T2 = zlin_to_eye(zT2, k);
    float zE_B = zlin_to_eye(zB, k);
    float zE_B2 = zlin_to_eye(zB2, k);

    float err_L = abs((2.0f * zE_L - zE_L2) - zE_C) +
                  (is_sky_zlin(zL) ? k * 2.0f : 0.0f) +
                  (is_sky_zlin(zL2) ? abs(zE_L - zE_C) * 0.5f : 0.0f);
    float err_R = abs((2.0f * zE_R - zE_R2) - zE_C) +
                  (is_sky_zlin(zR) ? k * 2.0f : 0.0f) +
                  (is_sky_zlin(zR2) ? abs(zE_R - zE_C) * 0.5f : 0.0f);
    float err_T = abs((2.0f * zE_T - zE_T2) - zE_C) +
                  (is_sky_zlin(zT) ? k * 2.0f : 0.0f) +
                  (is_sky_zlin(zT2) ? abs(zE_T - zE_C) * 0.5f : 0.0f);
    float err_B = abs((2.0f * zE_B - zE_B2) - zE_C) +
                  (is_sky_zlin(zB) ? k * 2.0f : 0.0f) +
                  (is_sky_zlin(zB2) ? abs(zE_B - zE_C) * 0.5f : 0.0f);

    float2 inv_size = 1.0f / float2(params.full_w, params.full_h);
    float2 uv = (float2(gid) + 0.5f) * inv_size;
    float3 pC = reconstruct_view_pos(uv, zE_C, params.tan_half_fov);

    bool pick_L = (err_L < err_R);
    bool pick_T = (err_T < err_B);

    float zE_X = pick_L ? zE_L : zE_R;
    float zE_Y = pick_T ? zE_T : zE_B;
    float3 dp_dx = pick_L
                       ? (pC - reconstruct_view_pos(uv + float2(-inv_size.x, 0.0f), zE_X,
                                                      params.tan_half_fov))
                       : (reconstruct_view_pos(uv + float2(inv_size.x, 0.0f), zE_X,
                                                 params.tan_half_fov) - pC);
    float3 dp_dy = pick_T
                       ? (pC - reconstruct_view_pos(uv + float2(0.0f, -inv_size.y), zE_Y,
                                                      params.tan_half_fov))
                       : (reconstruct_view_pos(uv + float2(0.0f, inv_size.y), zE_Y,
                                                 params.tan_half_fov) - pC);

    float3 n_raw = cross(dp_dx, dp_dy);
    float n_len = length(n_raw);
    if (!isfinite(n_len) || n_len < 1e-8f) {
        out_normal.write(half4(0.0h, 0.0h, -1.0h, 0.0h), gid);
        return;
    }
    float3 n = n_raw / n_len;
    if (dot(n, -pC) < 0.0f) {
        n = -n;
    }

    float rel_x = abs(zE_X - zE_C) / max(zE_C, 1e-4f);
    float rel_y = abs(zE_Y - zE_C) / max(zE_C, 1e-4f);
    float max_rel = max(rel_x, rel_y);
    float edge_mask = 1.0f - smoothstep(0.08f, 0.25f, max_rel);
    if ((pick_L && is_sky_zlin(zL)) || (!pick_L && is_sky_zlin(zR)) ||
        (pick_T && is_sky_zlin(zT)) || (!pick_T && is_sky_zlin(zB))) {
        edge_mask = 0.0f;
    }

    out_normal.write(half4(half3(n), half(edge_mask)), gid);
}

// Pass 2b: Separable depth- and angle-aware bilateral normal smoothing.
// Turns flat per-triangle depth-buffer normals into smooth curved normals on faces, hair,
// and organic props while preserving crisp silhouettes and sharp ~90 degree architectural corners.
kernel void de_smooth_normals(texture2d<half, access::read> in_normal [[texture(0)]],
                              texture2d<float, access::read> zlin_tex [[texture(1)]],
                              texture2d<half, access::write> out_normal [[texture(2)]],
                              constant DepthEnhanceParams& params [[buffer(0)]],
                              constant int2& axis [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    int2 c = int2(gid);
    float zC = zlin_tex.read(gid).r;
    float4 c_sample = float4(in_normal.read(gid));
    if (is_sky_zlin(zC) ||
        is_near_ui_z(zC, params.far_near_ratio, params.flags, params.ui_near_cutoff) ||
        c_sample.a <= 0.02f) {
        out_normal.write(half4(c_sample), gid);
        return;
    }
    float k = params.far_near_ratio;
    float zE_C = zlin_to_eye(zC, k);
    float c_len = length(c_sample.xyz);
    if (c_len < 1e-4f) {
        out_normal.write(half4(c_sample), gid);
        return;
    }
    float3 nC = c_sample.xyz / c_len;
    float sigma_z = max(zE_C * 0.025f, 0.01f);
    float inv_2sigma_z2 = 0.5f / (sigma_z * sigma_z);

    constexpr float kGauss[5] = {1.0f, 0.90f, 0.68f, 0.42f, 0.22f};
    float3 sum = nC * kGauss[0];
    float w_sum = kGauss[0];
    for (int t = -4; t <= 4; ++t) {
        if (t == 0) {
            continue;
        }
        int2 sc = clamp_coord(c + axis * t, params.full_w, params.full_h);
        float zS = zlin_tex.read(uint2(sc)).r;
        if (is_sky_zlin(zS) || is_near_ui_z(zS, k, params.flags, params.ui_near_cutoff)) {
            continue;
        }
        float zE_S = zlin_to_eye(zS, k);
        float dz = zE_S - zE_C;
        float wz = exp(-(dz * dz) * inv_2sigma_z2);
        if (wz < 0.02f) {
            continue;
        }
        float4 s_sample = float4(in_normal.read(uint2(sc)));
        float s_len = length(s_sample.xyz);
        if (s_len < 1e-4f) {
            continue;
        }
        float3 nS = s_sample.xyz / s_len;
        // Blend across low-poly curved facets (dot ~ 0.6..1.0), keep 90 deg corners sharp (dot ~ 0).
        float wn = smoothstep(0.38f, 0.78f, dot(nS, nC));
        float w = kGauss[abs(t)] * wz * wn;
        sum += nS * w;
        w_sum += w;
    }
    float sum_len = length(sum);
    float3 n_out = (sum_len > 1e-4f) ? (sum / sum_len) : nC;
    out_normal.write(half4(half3(n_out), half(c_sample.a)), gid);
}

// Pass 3: Half-res multi-scale GTAO (MXAO feel) + screen-space directional sun shadow raymarch
// packed together into RG16Float (.r = ao, .g = sun_visibility).
kernel void de_ao_sun_half(texture2d<float, access::read> zlin_tex [[texture(0)]],
                           texture2d<half, access::read> normal_tex [[texture(1)]],
                           texture2d<half, access::write> out_ao_sun [[texture(2)]],
                           constant DepthEnhanceParams& params [[buffer(0)]],
                           uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.half_w || gid.y >= params.half_h) {
        return;
    }
    uint2 full_coord = min(gid * 2u, uint2(params.full_w - 1u, params.full_h - 1u));
    float zC = zlin_tex.read(full_coord).r;
    if (is_sky_zlin(zC) ||
        is_near_ui_z(zC, params.far_near_ratio, params.flags, params.ui_near_cutoff)) {
        out_ao_sun.write(half4(1.0h, 1.0h, 0.0h, 1.0h), gid);
        return;
    }

    float4 n_sample = float4(normal_tex.read(full_coord));
    if (n_sample.a <= 0.02f) {
        out_ao_sun.write(half4(1.0h, 1.0h, 0.0h, 1.0h), gid);
        return;
    }
    float3 nC = normalize(n_sample.xyz);
    float k = params.far_near_ratio;
    float zE_C = zlin_to_eye(zC, k);
    float2 inv_full = 1.0f / float2(params.full_w, params.full_h);
    float2 uvC = (float2(full_coord) + 0.5f) * inv_full;
    float3 pC = reconstruct_view_pos(uvC, zE_C, params.tan_half_fov);
    float3 view_dir = normalize(-pC);
    float proj_scale = 0.5f * float(params.full_h) / max(params.tan_half_fov.y, 1e-4f);

    float ign = fract(52.9829189f * fract(dot(float2(gid), float2(0.06711056f, 0.00583715f))));
    float step_jitter = fract(dot(float2(gid), float2(0.754877666f, 0.569840291f)));

    // --- A. Multi-scale GTAO (tight contact + broad bounce inside 4x5 taps) ---
    float ao = 1.0f;
    bool do_ao = ((params.flags & kFlagSSAO) != 0u && params.ao_strength > 0.001f) ||
                 params.viz_mode == 2u || params.viz_mode == 3u;
    if (do_ao) {
        float world_radius = max(params.ao_radius, 0.1f) * 0.028f * 100.0f;
        float max_px = float(params.full_h) * 0.075f;
        float radius_px = clamp(world_radius * proj_scale / max(zE_C, 1e-4f), 5.0f, max_px);
        float eff_r = radius_px * zE_C / max(proj_scale, 1e-4f);
        float falloff_start = eff_r * 0.28f;
        float inv_falloff = 1.0f / max(eff_r - falloff_start, 1e-4f);

        constexpr uint kSlices = 4u;
        constexpr uint kSteps = 5u;
        float ao_sum = 0.0f;
        float w_sum = 0.0f;
        for (uint s = 0u; s < kSlices; ++s) {
            float phi = (float(s) + ign) * (kPi / float(kSlices));
            float cp = cos(phi);
            float sp = sin(phi);
            float2 px_dir = float2(cp, -sp);
            float3 view_slice_dir = float3(cp, sp, 0.0f);

            float3 ortho_dir = view_slice_dir - dot(view_slice_dir, view_dir) * view_dir;
            float ortho_len = length(ortho_dir);
            if (ortho_len < 1e-5f) {
                continue;
            }
            ortho_dir /= ortho_len;
            float3 axis = normalize(cross(ortho_dir, view_dir));
            float3 proj_n = nC - axis * dot(nC, axis);
            float proj_n_len = length(proj_n);
            if (proj_n_len < 1e-4f) {
                continue;
            }
            float cos_n = clamp(dot(proj_n, view_dir) / proj_n_len, -1.0f, 1.0f);
            float sign_n = (dot(proj_n, ortho_dir) >= 0.0f) ? 1.0f : -1.0f;
            float n_ang = sign_n * acos(cos_n);
            float sin_n = sin(n_ang);

            float c_pos = -1.0f;
            float c_neg = -1.0f;
            for (uint j = 0u; j < kSteps; ++j) {
                float t = (float(j) + step_jitter) / float(kSteps);
                t = t * t * 0.88f + 0.12f;
                float offset_px = max(1.5f, t * radius_px);
                for (int side = -1; side <= 1; side += 2) {
                    int2 sc = clamp_coord(
                        int2(round(float2(full_coord) + px_dir * (float(side) * offset_px))),
                        params.full_w, params.full_h);
                    float zS = zlin_tex.read(uint2(sc)).r;
                    if (is_sky_zlin(zS) || is_near_ui_z(zS, k, params.flags, params.ui_near_cutoff)) {
                        continue;
                    }
                    float zE_S = zlin_to_eye(zS, k);
                    float2 uvS = (float2(sc) + 0.5f) * inv_full;
                    float3 pS = reconstruct_view_pos(uvS, zE_S, params.tan_half_fov);
                    float3 diff = pS - pC;
                    float dist = length(diff);
                    if (dist < 1e-4f || dist >= eff_r) {
                        continue;
                    }
                    float sh = dot(diff, view_dir) / dist;
                    float falloff = saturate((dist - falloff_start) * inv_falloff);
                    float weighted_sh = mix(sh, -1.0f, falloff * falloff);
                    if (side > 0) {
                        c_pos = max(c_pos, weighted_sh);
                    } else {
                        c_neg = max(c_neg, weighted_sh);
                    }
                }
            }
            float h_neg = n_ang + max(-acos(clamp(c_neg, -1.0f, 1.0f)) - n_ang, -kHalfPi);
            float h_pos = n_ang + min(acos(clamp(c_pos, -1.0f, 1.0f)) - n_ang, kHalfPi);
            float iarc0 = (-cos(2.0f * h_neg - n_ang) + cos_n + 2.0f * h_neg * sin_n) * 0.25f;
            float iarc1 = (-cos(2.0f * h_pos - n_ang) + cos_n + 2.0f * h_pos * sin_n) * 0.25f;
            float max_arc = max(cos_n + n_ang * sin_n, 1e-4f);
            float slice_ao = saturate((iarc0 + iarc1) / max_arc);
            ao_sum += proj_n_len * slice_ao;
            w_sum += proj_n_len;
        }
        ao = (w_sum > 1e-4f) ? saturate(ao_sum / w_sum) : 1.0f;
    }

    // --- B. Screen-Space Directional Sun Shadows (skipped when 3D Shadow Map is active) ---
    float sun_vis = 1.0f;
    bool use_shadow_map_3d = (params.flags & kFlagShadowMap3D) != 0u;
    bool do_sun = !use_shadow_map_3d &&
                  (((params.flags & kFlagSunShadows) != 0u && params.sun_shadow_strength > 0.001f) ||
                   params.viz_mode == 9u);
    if (do_sun) {
        float3 sun_dir = compute_sun_dir(params.sun_azimuth_deg, params.sun_elevation_deg);
        float ndotl = dot(nC, sun_dir);
        if (ndotl <= 0.0f) {
            // Back-facing surfaces fall softly into self-shadow.
            sun_vis = smoothstep(-0.35f, 0.05f, ndotl) * 0.35f;
        } else {
            float ray_len = clamp(params.sun_shadow_length, 0.2f, 3.0f) * 0.055f * 100.0f;
            float bias = max(0.0012f * 100.0f, 0.008f * zE_C) * (1.0f + (1.0f - ndotl) * 1.4f);
            float max_thick = ray_len * 0.55f;

            constexpr uint kRaySteps = 18u;
            float occ = 0.0f;
            for (uint j = 0u; j < kRaySteps; ++j) {
                float t = (float(j) + step_jitter) / float(kRaySteps);
                float t_dist = mix(t, t * t, 0.35f);
                float3 p_ray = pC + sun_dir * (t_dist * ray_len);
                if (p_ray.z <= 0.2f) {
                    break;
                }
                float2 uv_ray = project_view_pos(p_ray, params.tan_half_fov);
                if (uv_ray.x < 0.0f || uv_ray.x > 1.0f || uv_ray.y < 0.0f || uv_ray.y > 1.0f) {
                    break;
                }
                int2 sc = clamp_coord(int2(uv_ray * float2(params.full_w, params.full_h)),
                                      params.full_w, params.full_h);
                float zS = zlin_tex.read(uint2(sc)).r;
                if (is_sky_zlin(zS) || zS <= params.ui_near_cutoff) {
                    continue;
                }
                float zE_S = zlin_to_eye(zS, k);
                float dz = p_ray.z - zE_S;
                if (dz > bias && dz < max_thick) {
                    float dist_fade = 1.0f - smoothstep(0.15f, 1.0f, t);
                    float thick_fade = 1.0f - smoothstep(max_thick * 0.55f, max_thick, dz);
                    float edge_fade = smoothstep(0.0f, 0.04f, min(min(uv_ray.x, 1.0f - uv_ray.x),
                                                                   min(uv_ray.y, 1.0f - uv_ray.y)));
                    // Keep cast shadows crisp close to feet/bases and softly tapering far away.
                    float hit = saturate(dist_fade * 1.15f) * thick_fade * edge_fade;
                    occ = max(occ, hit);
                }
            }
            sun_vis = saturate(1.0f - occ);
        }
    }

    out_ao_sun.write(half4(half(ao), half(sun_vis), 0.0h, 1.0h), gid);
}

// Pass 4: Separable half-res depth- & normal-aware bilateral blur for packed (ao, sun_vis).
kernel void de_bilateral_blur_rg(texture2d<half, access::read> in_tex [[texture(0)]],
                                 texture2d<float, access::read> zlin_tex [[texture(1)]],
                                 texture2d<half, access::read> normal_tex [[texture(2)]],
                                 texture2d<half, access::write> out_tex [[texture(3)]],
                                 constant DepthEnhanceParams& params [[buffer(0)]],
                                 constant int2& axis [[buffer(1)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.half_w || gid.y >= params.half_h) {
        return;
    }
    uint2 full_c = min(gid * 2u, uint2(params.full_w - 1u, params.full_h - 1u));
    float zC = zlin_tex.read(full_c).r;
    if (is_sky_zlin(zC) ||
        is_near_ui_z(zC, params.far_near_ratio, params.flags, params.ui_near_cutoff)) {
        out_tex.write(half4(1.0h, 1.0h, 0.0h, 1.0h), gid);
        return;
    }
    float k = params.far_near_ratio;
    float zE_C = zlin_to_eye(zC, k);
    float3 nC = float3(normal_tex.read(full_c).xyz);
    float sigma_z = max(zE_C * max(params.ao_depth_sigma, 0.01f), 0.01f);
    float inv_2sigma_z2 = 0.5f / (sigma_z * sigma_z);

    constexpr float kGauss[5] = {1.0f, 0.88f, 0.60f, 0.34f, 0.14f};
    float2 sum = float2(0.0f);
    float w_sum = 0.0f;

    for (int t = -4; t <= 4; ++t) {
        int2 hs = clamp_coord(int2(gid) + axis * t, params.half_w, params.half_h);
        uint2 fs = min(uint2(hs) * 2u, uint2(params.full_w - 1u, params.full_h - 1u));
        float zS = zlin_tex.read(fs).r;
        if (is_sky_zlin(zS) || is_near_ui_z(zS, k, params.flags, params.ui_near_cutoff)) {
            continue;
        }
        float zE_S = zlin_to_eye(zS, k);
        float dz = zE_S - zE_C;
        float wz = exp(-(dz * dz) * inv_2sigma_z2);
        float3 nS = float3(normal_tex.read(fs).xyz);
        float wn = pow(saturate(dot(nS, nC)), 4.0f);
        float w = kGauss[abs(t)] * wz * mix(0.1f, 1.0f, wn);
        sum += float2(in_tex.read(uint2(hs)).rg) * w;
        w_sum += w;
    }

    float2 res = (w_sum > 1e-5f) ? (sum / w_sum) : float2(in_tex.read(gid).rg);
    out_tex.write(half4(half2(saturate(res)), 0.0h, 1.0h), gid);
}

// Pass 5a: Extract bright highlights into quarter-res RGBA16Float for silky bloom.
kernel void de_bloom_extract(texture2d<half, access::sample> in_color [[texture(0)]],
                             texture2d<half, access::write> out_bloom [[texture(1)]],
                             constant DepthEnhanceParams& params [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.qtr_w || gid.y >= params.qtr_h) {
        return;
    }
    constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 uv = (float2(gid) + 0.5f) / float2(params.qtr_w, params.qtr_h);
    float2 step = 0.5f / float2(params.qtr_w, params.qtr_h);
    // 4-tap box downsample reduces aliasing shimmer on thin specular edges.
    float3 c = 0.25f * (float3(in_color.sample(s_lin, uv + float2(-step.x, -step.y)).rgb) +
                        float3(in_color.sample(s_lin, uv + float2( step.x, -step.y)).rgb) +
                        float3(in_color.sample(s_lin, uv + float2(-step.x,  step.y)).rgb) +
                        float3(in_color.sample(s_lin, uv + float2( step.x,  step.y)).rgb));
    float l = luma_srgb(c);
    float th = clamp(params.bloom_threshold, 0.3f, 0.98f);
    float knee = 0.14f;
    float soft = clamp(l - th + knee, 0.0f, 2.0f * knee);
    soft = (soft * soft) / (4.0f * knee + 1e-5f);
    float contrib = max(soft, l - th) / max(l, 1e-4f);
    float3 lin = srgb_to_linear(c) * saturate(contrib * 1.4f);
    out_bloom.write(half4(half3(lin), 1.0h), gid);
}

// Pass 5b: Wide separable Gaussian bloom blur at quarter-res.
kernel void de_bloom_blur(texture2d<half, access::sample> in_bloom [[texture(0)]],
                          texture2d<half, access::write> out_bloom [[texture(1)]],
                          constant DepthEnhanceParams& params [[buffer(0)]],
                          constant int2& axis [[buffer(1)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.qtr_w || gid.y >= params.qtr_h) {
        return;
    }
    constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 inv_q = 1.0f / float2(params.qtr_w, params.qtr_h);
    float2 uv = (float2(gid) + 0.5f) * inv_q;
    float2 dir = float2(axis) * inv_q * 1.85f;
    constexpr float kW[5] = {0.227027f, 0.194595f, 0.121622f, 0.054054f, 0.016216f};
    float3 acc = float3(in_bloom.sample(s_lin, uv).rgb) * kW[0];
    for (int i = 1; i <= 4; ++i) {
        float2 off = dir * float(i);
        acc += (float3(in_bloom.sample(s_lin, uv + off).rgb) +
                float3(in_bloom.sample(s_lin, uv - off).rgb)) * kW[i];
    }
    out_bloom.write(half4(half3(acc), 1.0h), gid);
}

static float2 upsample_rg_joint(texture2d<half, access::read> rg_tex,
                                texture2d<float, access::read> zlin_tex,
                                uint2 gid, float zE_C, constant DepthEnhanceParams& params) {
    float2 hf = float2(gid) * 0.5f;
    int2 base = int2(floor(hf));
    float2 frac_uv = fract(hf);
    float k = params.far_near_ratio;
    float sigma_z = max(zE_C * max(params.ao_depth_sigma * 0.85f, 0.01f), 0.01f);
    float inv_2sigma_z2 = 0.5f / (sigma_z * sigma_z);

    float2 sum = float2(0.0f);
    float w_sum = 0.0f;
    for (int dy = 0; dy <= 1; ++dy) {
        for (int dx = 0; dx <= 1; ++dx) {
            int2 hc = clamp_coord(base + int2(dx, dy), params.half_w, params.half_h);
            uint2 fc = min(uint2(hc) * 2u, uint2(params.full_w - 1u, params.full_h - 1u));
            float zS = zlin_tex.read(fc).r;
            if (is_sky_zlin(zS) || is_near_ui_z(zS, k, params.flags, params.ui_near_cutoff)) {
                continue;
            }
            float zE_S = zlin_to_eye(zS, k);
            float dz = zE_S - zE_C;
            float bil = (dx == 0 ? (1.0f - frac_uv.x) : frac_uv.x) *
                        (dy == 0 ? (1.0f - frac_uv.y) : frac_uv.y);
            float wz = exp(-(dz * dz) * inv_2sigma_z2);
            float w = max(bil, 0.001f) * wz;
            sum += float2(rg_tex.read(uint2(hc)).rg) * w;
            w_sum += w;
        }
    }
    if (w_sum > 1e-5f) {
        return saturate(sum / w_sum);
    }
    int2 nearest = clamp_coord(int2(gid / 2u), params.half_w, params.half_h);
    return saturate(float2(rg_tex.read(uint2(nearest)).rg));
}

// Pass 6: Linear-light composite of MXAO GTAO, Screen-Space Sun Shadows + Warm/Cool Relighting,
// Rim Light, Depth Fog, Outlines, Soft Bloom, Vibrance/Contrast Grade, and Split-Screen.
kernel void de_composite(texture2d<half, access::read> in_color [[texture(0)]],
                         texture2d<float, access::read> zlin_tex [[texture(1)]],
                         texture2d<half, access::read> normal_tex [[texture(2)]],
                         texture2d<half, access::read> ao_sun_blur [[texture(3)]],
                         texture2d<half, access::read> ao_sun_raw [[texture(4)]],
                         texture2d<half, access::sample> bloom_tex [[texture(5)]],
                         texture2d<half, access::write> out_color [[texture(6)]],
                         texture2d<half, access::read> raw_orig_tex [[texture(7)]],
                         texture2d<float, access::sample> shadow_map [[texture(8)]],
                         constant DepthEnhanceParams& params [[buffer(0)]],
                         uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }

    float3 orig_raw = float3(raw_orig_tex.read(gid).rgb);
    float3 base_srgb = float3(in_color.read(gid).rgb);
    float2 uv = (float2(gid) + 0.5f) / float2(params.full_w, params.full_h);
    float zC = zlin_tex.read(gid).r;
    bool is_sky = is_sky_zlin(zC);
    float k = params.far_near_ratio;
    bool is_near_ui = is_near_ui_z(zC, k, params.flags, params.ui_near_cutoff);
    float zE_C = zlin_to_eye(zC, k);
    float z_rel = zlin_to_ref(zC, k, params.flags);

    float4 n_sample = float4(normal_tex.read(gid));
    float3 nC = n_sample.xyz;
    float n_len = length(nC);
    nC = (n_len > 1e-4f) ? (nC / n_len) : float3(0.0f, 0.0f, -1.0f);
    float n_mask = saturate(n_sample.a);

    float2 ao_sun = float2(1.0f, 1.0f);
    if (((params.flags & (kFlagSSAO | kFlagSunShadows)) != 0u ||
         params.viz_mode == 2u || params.viz_mode == 9u) &&
        !is_sky && !is_near_ui) {
        ao_sun = upsample_rg_joint(ao_sun_blur, zlin_tex, gid, zE_C, params);
    }
    float ao = ao_sun.x;
    float sun_vis = ao_sun.y;

    float3 color_lin = srgb_to_linear(base_srgb);

    // 1. Multi-Scale GTAO (cool subtle tint in crevices keeps shadows rich instead of gray)
    if ((params.flags & kFlagSSAO) != 0u && params.ao_strength > 0.001f && !is_sky && !is_near_ui) {
        float ao_factor = pow(max(ao, 0.06f), clamp(params.ao_strength, 0.0f, 2.5f));
        float3 ao_tint = mix(float3(0.76f, 0.80f, 0.94f), float3(1.0f), ao_factor);
        color_lin *= mix(ao_tint * ao_factor, float3(1.0f), 0.0f);
    }

    // 2. Directional Sun Shadows (3D Shadow Map PCF or Screen-Space raymarch) + Relighting
    float3 sun_dir = compute_sun_dir(params.sun_azimuth_deg, params.sun_elevation_deg);
    float ndotl = saturate(dot(nC, sun_dir));
    if ((params.flags & kFlagShadowMap3D) != 0u && !is_sky && !is_near_ui &&
        ((params.flags & kFlagSunShadows) != 0u || params.viz_mode == 9u)) {
        constexpr sampler s_sm(coord::normalized, address::clamp_to_edge, filter::nearest);
        float3 pC = reconstruct_view_pos(uv, zE_C, params.tan_half_fov);
        float lx = (dot(pC, params.shadow_light_right.xyz) - params.shadow_light_right.w) *
                   params.shadow_box_params.y;
        float ly = (dot(pC, params.shadow_light_up.xyz) - params.shadow_light_up.w) *
                   params.shadow_box_params.y;
        float lz = (dot(pC, params.shadow_light_fwd.xyz) - params.shadow_light_fwd.w +
                    params.shadow_box_params.z) *
                   params.shadow_box_params.w;
        float2 sm_uv = float2(lx * 0.5f + 0.5f, 0.5f - ly * 0.5f);
        float max_box = max(abs(lx), abs(ly));
        if (max_box < 1.0f && lz > 0.0f && lz < 1.0f) {
            // Slope-scaled depth bias prevents acne on curved floors/characters while staying tight.
            float bias = 0.0028f + (1.0f - ndotl) * 0.0085f;
            float inv_sm = 1.0f / max(float(shadow_map.get_width()), 1.0f);
            float pcf_radius = inv_sm * 1.45f;
            constexpr float2 kPoisson[9] = {
                float2(0.0f, 0.0f),
                float2(-0.707f, -0.707f), float2(0.0f, -1.0f), float2(0.707f, -0.707f),
                float2(-1.0f, 0.0f),                              float2(1.0f, 0.0f),
                float2(-0.707f,  0.707f), float2(0.0f,  1.0f), float2(0.707f,  0.707f),
            };
            float lit_sum = 0.0f;
            for (int i = 0; i < 9; ++i) {
                float sd = shadow_map.sample(s_sm, clamp(sm_uv + kPoisson[i] * pcf_radius,
                                                         float2(0.0f), float2(1.0f))).r;
                lit_sum += ((lz - bias) <= sd) ? 1.0f : 0.0f;
            }
            // Softer outer border fade hides shadow-map box transitions smoothly.
            float box_fade = 1.0f - smoothstep(0.76f, 1.0f, max_box);
            float sm_vis = mix(1.0f, lit_sum * (1.0f / 9.0f), box_fade);
            // Softly wrap back-facing self-shadowing so low-poly character faces stay smooth.
            float geom_vis = smoothstep(-0.40f, 0.50f, dot(nC, sun_dir));
            sun_vis = min(sm_vis, mix(0.58f, 1.0f, geom_vis));
        } else {
            sun_vis = 1.0f;
        }
    }
    if (!is_sky && !is_near_ui) {
        bool use_sun_shadow = (params.flags & kFlagSunShadows) != 0u && params.sun_shadow_strength > 0.001f;
        bool use_relight = (params.flags & kFlagRelight) != 0u && params.relight_strength > 0.001f;
        if (use_sun_shadow || use_relight) {
            // Suppress relighting/shadows slightly on pure bright white 2D speech bubbles.
            float orig_l = luma_srgb(orig_raw);
            float orig_sat = max(orig_raw.r, max(orig_raw.g, orig_raw.b)) -
                             min(orig_raw.r, min(orig_raw.g, orig_raw.b));
            float ui_card_guard = 1.0f - smoothstep(0.88f, 0.97f, orig_l) *
                                         (1.0f - smoothstep(0.05f, 0.14f, orig_sat)) * 0.92f;
            float shadow_mask = use_sun_shadow ? mix(1.0f, sun_vis, saturate(params.sun_shadow_strength) * ui_card_guard) : 1.0f;
            float lit_geom = use_relight ? saturate(dot(nC, sun_dir) * 0.55f + 0.45f) : 1.0f;
            float sun_factor = shadow_mask * mix(1.0f, lit_geom, use_relight ? 0.50f : 0.0f);
            float3 cool_shadow = float3(0.56f, 0.65f, 0.86f);
            float3 warm_sun = float3(1.16f, 1.08f, 0.94f);
            if (use_relight) {
                float3 grade_mul = mix(mix(float3(1.0f), cool_shadow, clamp(params.relight_strength, 0.0f, 1.5f)),
                                       mix(float3(1.0f), warm_sun, clamp(params.relight_strength, 0.0f, 1.5f)),
                                       sun_factor);
                color_lin *= grade_mul;
            }
            if (use_sun_shadow) {
                // Crisp cool-blue drop for cast shadows (reDS ACWW / Zelda PH feel).
                float3 s_drop = mix(float3(0.38f, 0.45f, 0.63f), float3(1.0f), shadow_mask);
                color_lin *= s_drop;
            }
        }
    }

    // 3. Depth Fog / atmospheric depth
    float fog_strength = saturate(params.fog_color_strength.w);
    float fog_t = 0.0f;
    if ((params.flags & kFlagFog) != 0u && fog_strength > 0.001f) {
        float fog_end = max(params.fog_end, params.fog_start + 1e-3f);
        if (is_sky) {
            fog_t = ((params.flags & kFlagFogAffectSky) != 0u) ? 1.0f : 0.0f;
        } else if (!is_near_ui) {
            fog_t = smoothstep(params.fog_start, fog_end, z_rel);
        }
        float3 fog_lin = srgb_to_linear(params.fog_color_strength.xyz);
        color_lin = mix(color_lin, fog_lin, fog_t * fog_strength);
    }

    // 4. Punchy Contour Rim Light (still shields flat floors & 2D dialogue text)
    float rim_strength = clamp(params.rim_color_strength.w, 0.0f, 2.0f);
    float rim_term = 0.0f;
    if ((params.flags & kFlagRim) != 0u && rim_strength > 0.001f && !is_sky && !is_near_ui) {
        float3 pC = reconstruct_view_pos(uv, zE_C, params.tan_half_fov);
        float3 V = normalize(-pC);
        float fresnel = pow(saturate(1.0f - saturate(dot(nC, V))), 2.6f);
        float a = params.rim_angle_deg * kDegToRad;
        float3 light_dir = normalize(float3(cos(a), sin(a) * 0.45f + 0.15f, -0.25f));
        float dir_w = smoothstep(-0.15f, 0.65f, dot(nC, light_dir));
        float horiz_floor = smoothstep(0.76f, 0.92f, nC.y);
        float floor_guard = 1.0f - horiz_floor * 0.90f;
        float dist_fade = 1.0f - smoothstep(0.65f, 0.95f, z_rel);
        rim_term = fresnel * dir_w * n_mask * floor_guard * dist_fade * rim_strength;
        color_lin += srgb_to_linear(params.rim_color_strength.xyz) * rim_term;
    }

    // 5. Optional foreground-only log-depth Outline
    float outline_t = 0.0f;
    if ((params.flags & kFlagOutline) != 0u && params.outline_strength > 0.001f &&
        !is_sky && !is_near_ui) {
        int2 c = int2(gid);
        float logC = log(max(zE_C, 1e-4f));
        float zL = zlin_to_eye(load_zlin(zlin_tex, c + int2(-1, 0), params.full_w, params.full_h), k);
        float zR = zlin_to_eye(load_zlin(zlin_tex, c + int2(1, 0), params.full_w, params.full_h), k);
        float zT = zlin_to_eye(load_zlin(zlin_tex, c + int2(0, -1), params.full_w, params.full_h), k);
        float zB = zlin_to_eye(load_zlin(zlin_tex, c + int2(0, 1), params.full_w, params.full_h), k);
        float fg = 0.0f;
        fg = max(fg, log(max(zL, 1e-4f)) - logC);
        fg = max(fg, log(max(zR, 1e-4f)) - logC);
        fg = max(fg, log(max(zT, 1e-4f)) - logC);
        fg = max(fg, log(max(zB, 1e-4f)) - logC);
        float th = max(params.outline_threshold, 0.01f);
        float dist_fade = 1.0f - smoothstep(0.55f, 0.92f, z_rel);
        float fog_fade = 1.0f - fog_t * fog_strength;
        outline_t = smoothstep(th, th * 2.1f, fg) * dist_fade * fog_fade;
        color_lin = mix(color_lin, color_lin * 0.14f, outline_t * saturate(params.outline_strength));
    }

    // 6. Soft Bloom
    float3 bloom_rgb = float3(0.0f);
    if ((params.flags & kFlagBloom) != 0u && params.bloom_strength > 0.001f) {
        constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);
        bloom_rgb = float3(bloom_tex.sample(s_lin, uv).rgb);
        color_lin += bloom_rgb * clamp(params.bloom_strength, 0.0f, 1.5f);
    }

    // 7. Gentle modern contrast + vibrance grading
    if (params.grade_strength > 0.001f && !is_near_ui) {
        float g = clamp(params.grade_strength, 0.0f, 1.0f);
        float3 graded = color_lin;
        // Soft filmlike S-curve lift/contrast in linear space
        graded = mix(graded, graded * graded * (3.0f - 2.0f * saturate(graded)), 0.16f * g);
        // Subtle vibrance boost protects already saturated colors
        float gl = dot(graded, float3(0.2126f, 0.7152f, 0.0722f));
        float sat = max(graded.r, max(graded.g, graded.b)) - min(graded.r, min(graded.g, graded.b));
        float vib = 1.0f + 0.28f * g * (1.0f - saturate(sat));
        graded = max(mix(float3(gl), graded, vib), float3(0.0f));
        color_lin = graded;
    }

    // Mild highlight roll-off prevents harsh clipping from stacked bloom + rim + sun.
    color_lin = color_lin / (1.0f + color_lin * 0.12f);
    float3 out_srgb = linear_to_srgb(color_lin);

    // Diagnostic viz modes
    if (params.viz_mode != 0u) {
        switch (params.viz_mode) {
        case 1u:
            out_srgb = is_sky ? float3(0.05f, 0.05f, 0.10f)
                              : (nC * float3(0.5f, 0.5f, -0.5f) + 0.5f) * mix(0.25f, 1.0f, n_mask);
            break;
        case 2u:
            out_srgb = float3(is_sky ? 1.0f : ao);
            break;
        case 3u: {
            int2 hc = clamp_coord(int2(gid / 2u), params.half_w, params.half_h);
            out_srgb = float3(is_sky ? 1.0f : float(ao_sun_raw.read(uint2(hc)).r));
            break;
        }
        case 4u:
            out_srgb = is_sky ? float3(0.0f, 0.15f, 0.35f) : float3(pow(saturate(zC), 0.5f));
            break;
        case 5u:
            out_srgb = mix(orig_raw * 0.35f, float3(1.0f, 0.25f, 0.15f), outline_t);
            break;
        case 6u:
            out_srgb = saturate(params.rim_color_strength.xyz * (rim_term * 2.0f));
            break;
        case 7u:
            out_srgb = mix(float3(0.05f), params.fog_color_strength.xyz, fog_t);
            break;
        case 9u: // Sun shadow visibility
            out_srgb = float3(is_sky ? 1.0f : sun_vis);
            break;
        case 10u: // Bloom buffer
            out_srgb = linear_to_srgb(bloom_rgb * 2.0f);
            break;
        default:
            break;
        }
    }

    // Live A/B split-screen slider (either via Settings toggle or AZAHAR_METAL_ENHANCE_VIZ=split).
    if ((params.flags & kFlagSplit) != 0u || params.viz_mode == 8u) {
        uint split_x = uint(clamp(params.split_pos, 0.0f, 1.0f) * float(params.full_w));
        if (gid.x < split_x) {
            out_srgb = orig_raw;
        } else if (gid.x == split_x || gid.x == split_x + 1u) {
            out_srgb = float3(1.0f, 0.90f, 0.20f);
        }
    }

    out_color.write(half4(half3(out_srgb), 1.0h), gid);
}

// Pass 7 (optional): Diorama Tilt-Shift + Depth-of-Field gather (12-tap Vogel disk).
// Focuses the top horizon gently (like Link's Awakening Switch / reDS) while keeping bottom
// HUD elements and dialogue boxes razor-sharp.
kernel void de_dof(texture2d<half, access::sample> in_color [[texture(0)]],
                   texture2d<float, access::read> zlin_tex [[texture(1)]],
                   texture2d<half, access::read> raw_orig_tex [[texture(2)]],
                   texture2d<half, access::write> out_color [[texture(3)]],
                   constant DepthEnhanceParams& params [[buffer(0)]],
                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);
    float2 inv_full = 1.0f / float2(params.full_w, params.full_h);
    float2 uv = (float2(gid) + 0.5f) * inv_full;
    float3 center = float3(in_color.sample(s_lin, uv).rgb);

    if ((params.flags & kFlagSplit) != 0u || params.viz_mode == 8u) {
        uint split_x = uint(clamp(params.split_pos, 0.0f, 1.0f) * float(params.full_w));
        if (gid.x <= split_x + 1u) {
            out_color.write(half4(half3(gid.x < split_x ? float3(raw_orig_tex.read(gid).rgb)
                                                        : center), 1.0h), gid);
            return;
        }
    }

    float zC = zlin_tex.read(gid).r;
    if (is_near_ui_z(zC, params.far_near_ratio, params.flags, params.ui_near_cutoff)) {
        out_color.write(half4(half3(center), 1.0h), gid);
        return;
    }

    float zC_rel = zlin_to_ref(zC, params.far_near_ratio, params.flags);
    float range = max(params.dof_range, 0.02f);
    float coc_depth = is_sky_zlin(zC)
                          ? 0.90f
                          : smoothstep(params.dof_focus + range * 0.25f,
                                       params.dof_focus + range, zC_rel);
    // Top tilt-shift diorama band (never blurs bottom speech bubbles/clocks).
    float coc_tilt = smoothstep(0.32f, 0.01f, uv.y) * 0.85f;
    float coc = saturate(max(coc_depth, coc_tilt)) * clamp(params.dof_strength, 0.0f, 1.0f);

    if (params.viz_mode == 11u) {
        out_color.write(half4(half(coc), half(coc * 0.6f), 0.1h, 1.0h), gid);
        return;
    }
    if (coc < 0.03f) {
        out_color.write(half4(half3(center), 1.0h), gid);
        return;
    }

    float max_blur_px = float(params.full_h) * 0.0085f;
    float radius_px = coc * max_blur_px;
    constexpr int kTaps = 12;
    constexpr float kGoldenAngle = 2.39996323f;

    float3 acc = center;
    float w_sum = 1.0f;
    for (int i = 1; i <= kTaps; ++i) {
        float r = sqrt(float(i) / float(kTaps)) * radius_px;
        float th = float(i) * kGoldenAngle;
        float2 su = clamp(uv + float2(cos(th), sin(th)) * r * inv_full, float2(0.0f), float2(1.0f));
        int2 sc = clamp_coord(int2(su * float2(params.full_w, params.full_h)),
                              params.full_w, params.full_h);
        float zS = zlin_tex.read(uint2(sc)).r;
        float zS_rel = zlin_to_ref(zS, params.far_near_ratio, params.flags);
        // Smooth depth weighting avoids 1px stippling on thin geometry (e.g. rails/rooflines)
        // inside the tilt-shift/DoF band while blocking sharp foreground bleeding.
        float w = is_near_ui_z(zS, params.far_near_ratio, params.flags, params.ui_near_cutoff)
                      ? 0.0f
                      : mix(0.20f, 1.0f, smoothstep(zC_rel - 0.032f, zC_rel - 0.002f, zS_rel));
        acc += float3(in_color.sample(s_lin, su).rgb) * w;
        w_sum += w;
    }
    out_color.write(half4(half3(acc / w_sum), 1.0h), gid);
}

// Zero-stall scene bounds & depth-vs-color silhouette consistency probe.
kernel void de_probe_depth(texture2d<float, access::sample> src_depth [[texture(0)]],
                           texture2d<float, access::sample> zlin_tex [[texture(1)]],
                           texture2d<half, access::sample> ao_sun_tex [[texture(2)]],
                           texture2d<half, access::read> in_color [[texture(3)]],
                           constant DepthEnhanceParams& params [[buffer(0)]],
                           device DepthEnhanceProbe* out_probe [[buffer(1)]],
                           uint tid [[thread_index_in_threadgroup]]) {
    constexpr sampler s_near(coord::normalized, address::clamp_to_edge, filter::nearest);
    const uint gx = tid & 15u;
    const uint gy = tid >> 4u;
    float2 uv = (float2(gx, gy) + 0.5f) / 16.0f;
    float2 src_uv = clamp(params.p00 + params.du_x * uv.x + params.du_y * uv.y,
                          float2(0.0f), float2(1.0f));
    float d = saturate(src_depth.sample(s_near, src_uv).r);
    if ((params.flags & kFlagInvertDepth) != 0u) {
        d = 1.0f - d;
    }
    float z = zlin_tex.sample(s_near, uv).r;
    float ao = float(ao_sun_tex.sample(s_near, uv).r);
    int2 luma_px = clamp_coord(int2(uv * float2(params.full_w, params.full_h)),
                               params.full_w, params.full_h);
    float luma = luma_srgb(float3(in_color.read(uint2(luma_px)).rgb));

    // Check 2nd-order inverse-depth curvature (0 on any flat plane/slope, huge at silhouettes)
    // across a 64x64 grid (4x4 sub-samples per thread) against local color contrast.
    uint local_edge_total = 0u;
    uint local_edge_matched = 0u;
    uint local_edge_flat = 0u;
    const int step = max(2, int(params.full_h) / 160);
    const int half_step = max(1, step / 2);
    const float k = max(params.far_near_ratio, 1.01f);
    for (uint sy = 0u; sy < 4u; ++sy) {
        for (uint sx = 0u; sx < 4u; ++sx) {
            float2 suv = (float2(gx * 4u + sx, gy * 4u + sy) + 0.5f) / 64.0f;
            int2 p = int2(suv * float2(params.full_w, params.full_h));
            if (p.x < step || p.y < step ||
                p.x + step >= int(params.full_w) || p.y + step >= int(params.full_h)) {
                continue;
            }
            float zC = zlin_tex.read(uint2(p)).r;
            bool uiC = is_near_ui_z(zC, k, params.flags, params.ui_near_cutoff);
            if (uiC) {
                continue;
            }
            bool skyC = is_sky_zlin(zC);
            float invC = skyC ? 0.0f : (1.0f / zlin_to_eye(zC, k));
            for (int axis = 0; axis < 2; ++axis) {
                int2 dir = (axis == 0) ? int2(step, 0) : int2(0, step);
                int2 hdir = (axis == 0) ? int2(half_step, 0) : int2(0, half_step);
                float zA = zlin_tex.read(uint2(p - dir)).r;
                float zB = zlin_tex.read(uint2(p + dir)).r;
                if (is_near_ui_z(zA, k, params.flags, params.ui_near_cutoff) ||
                    is_near_ui_z(zB, k, params.flags, params.ui_near_cutoff)) {
                    continue;
                }
                bool skyA = is_sky_zlin(zA);
                bool skyB = is_sky_zlin(zB);
                if (skyA || skyB || skyC) {
                    continue;
                }
                float invA = 1.0f / zlin_to_eye(zA, k);
                float invB = 1.0f / zlin_to_eye(zB, k);
                float max_inv = max(invC, max(invA, invB));
                if (max_inv <= 1e-6f) {
                    continue;
                }
                float curv = abs(invA - 2.0f * invC + invB) / max_inv;
                if (curv > 0.12f) {
                    float3 c0 = float3(in_color.read(uint2(p - dir)).rgb);
                    float3 c1 = float3(in_color.read(uint2(p - hdir)).rgb);
                    float3 c2 = float3(in_color.read(uint2(p)).rgb);
                    float3 c3 = float3(in_color.read(uint2(p + hdir)).rgb);
                    float3 c4 = float3(in_color.read(uint2(p + dir)).rgb);
                    float3 cmin = min(min(c0, c1), min(c2, min(c3, c4)));
                    float3 cmax = max(max(c0, c1), max(c2, max(c3, c4)));
                    float3 cd = cmax - cmin;
                    float cspan = max(cd.r, max(cd.g, cd.b));
                    ++local_edge_total;
                    if (cspan >= 0.055f) {
                        ++local_edge_matched;
                    } else if (cspan < 0.030f) {
                        ++local_edge_flat;
                    }
                }
            }
        }
    }

    threadgroup float s_dmin[256];
    threadgroup float s_dmax[256];
    threadgroup float s_zmin[256];
    threadgroup float s_zmax[256];
    threadgroup uint s_sky[256];
    threadgroup uint s_val[256];
    threadgroup uint s_ui[256];
    threadgroup uint s_ao[256];
    threadgroup uint s_etot[256];
    threadgroup uint s_emat[256];
    threadgroup uint s_eflt[256];
    threadgroup uint s_luma[256];

    bool sky = is_sky_zlin(z);
    bool ui = is_near_ui_z(z, params.far_near_ratio, params.flags, params.ui_near_cutoff);
    s_dmin[tid] = isfinite(d) ? d : 1.0f;
    s_dmax[tid] = isfinite(d) ? d : 0.0f;
    s_zmin[tid] = (!sky) ? z : 1.0f;
    s_zmax[tid] = (!sky) ? z : 0.0f;
    s_sky[tid] = sky ? 1u : 0u;
    s_val[tid] = (!sky && !ui) ? 1u : 0u;
    s_ui[tid] = ui ? 1u : 0u;
    s_ao[tid] = (!sky && !ui) ? uint(clamp(ao, 0.0f, 1.0f) * 1024.0f) : 0u;
    s_etot[tid] = local_edge_total;
    s_emat[tid] = local_edge_matched;
    s_eflt[tid] = local_edge_flat;
    s_luma[tid] = uint(clamp(luma, 0.0f, 1.0f) * 1024.0f);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            s_dmin[tid] = min(s_dmin[tid], s_dmin[tid + stride]);
            s_dmax[tid] = max(s_dmax[tid], s_dmax[tid + stride]);
            s_zmin[tid] = min(s_zmin[tid], s_zmin[tid + stride]);
            s_zmax[tid] = max(s_zmax[tid], s_zmax[tid + stride]);
            s_sky[tid] += s_sky[tid + stride];
            s_val[tid] += s_val[tid + stride];
            s_ui[tid] += s_ui[tid + stride];
            s_ao[tid] += s_ao[tid + stride];
            s_etot[tid] += s_etot[tid + stride];
            s_emat[tid] += s_emat[tid + stride];
            s_eflt[tid] += s_eflt[tid + stride];
            s_luma[tid] += s_luma[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_probe->d_min = s_dmin[0];
        out_probe->d_max = s_dmax[0];
        out_probe->z_min = s_zmin[0];
        out_probe->z_max = s_zmax[0];
        out_probe->sky_count = s_sky[0];
        out_probe->valid_count = s_val[0];
        out_probe->near_ui_count = s_ui[0];
        out_probe->ao_sum_fixed = s_ao[0];
        out_probe->edge_total = s_etot[0];
        out_probe->edge_matched = s_emat[0];
        out_probe->edge_flat = s_eflt[0];
        out_probe->luma_sum_fixed = s_luma[0];
    }
}
