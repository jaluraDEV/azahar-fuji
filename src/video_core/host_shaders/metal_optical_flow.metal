// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <metal_stdlib>
using namespace metal;

struct SceneCutState {
    uint cut_flag;
    float mean_diff;
    uint is_dup;
    float frac_changed;
    float mid_vs_curr;
    float mid_vs_prev;
    float mean_abs_mv;
    float max_diff;
    float depth_min;
    float depth_max;
    uint depth_nonfinite;
    uint bypass_interp;
};

struct VizParams {
    uint mode; // 1=mv, 2=depth, 3=cut/dup, 4=diff, 5=split
    uint width;
    uint height;
    float mv_max_px;
    float depth_min;
    float depth_max;
    uint pad0;
    uint pad1;
};

struct DepthNormParams {
    uint invert_depth;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct ComposeMVParams {
    uint full_w;
    uint full_h;
    float2 p00;
    float2 du_x;
    float2 du_y;
    float max_mv_px;
    float pad0;
};

struct FlowLevelParams {
    uint width;
    uint height;
    uint prev_width;
    uint prev_height;
    uint subpixel;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct UpsampleParams {
    uint full_w;
    uint full_h;
    uint flow_w;
    uint flow_h;
    float mv_scale;
    float edge_sharpness;
    uint pad0;
    uint pad1;
};

static inline float Rec709Luma(float3 rgb) {
    return dot(rgb, float3(0.2126f, 0.7152f, 0.0722f));
}

// Level 0 color+luma pyramid (half-resolution RGB + Rec.709 luma from normalized BGRA8Unorm top screen).
kernel void of_luma_level0(texture2d<half, access::sample> color_tex [[texture(0)]],
                           texture2d<half, access::write> out_pyr [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint w = out_pyr.get_width();
    const uint h = out_pyr.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    const float3 rgb = float3(color_tex.sample(s, uv).rgb);
    out_pyr.write(half4(half3(rgb), half(Rec709Luma(rgb))), gid);
}

// Generic 2x2 bilinear downsample between RGBA16Float color+luma pyramid levels.
kernel void of_downsample_luma(texture2d<half, access::sample> src_pyr [[texture(0)]],
                               texture2d<half, access::write> dst_pyr [[texture(1)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint w = dst_pyr.get_width();
    const uint h = dst_pyr.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(gid) + 0.5f) / float2(w, h);
    const half4 v = src_pyr.sample(s, uv);
    dst_pyr.write(v, gid);
}

static inline float SampleColorDiff(float4 c, float4 p) {
    return dot(abs(c.rgb - p.rgb), float3(0.32f, 0.48f, 0.20f)) + 0.40f * abs(c.a - p.a);
}

// Single-threadgroup photometric scene-cut & black-wipe detector (RGB+luma, zero CPU stalls).
kernel void of_scene_diff(texture2d<half, access::sample> prev_pyr [[texture(0)]],
                          texture2d<half, access::sample> curr_pyr [[texture(1)]],
                          device SceneCutState* out_state [[buffer(0)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const uint gx = tid & 15u;
    const uint gy = tid >> 4u;

    threadgroup float diff_sum[256];
    threadgroup float diff_max[256];
    threadgroup float changed_sum[256];
    threadgroup float big_changed_sum[256];
    threadgroup float black_c_sum[256];
    threadgroup float black_p_sum[256];
    threadgroup float black_flip_sum[256];
    threadgroup float luma_diff_sum[256];
    threadgroup float signed_luma_sum[256];
    threadgroup float darker_sum[256];
    threadgroup float brighter_sum[256];

    float d_acc = 0.0f;
    float d_max = 0.0f;
    float chg_acc = 0.0f;
    float big_acc = 0.0f;
    float bc_acc = 0.0f;
    float bp_acc = 0.0f;
    float bf_acc = 0.0f;
    float ld_acc = 0.0f;
    float sl_acc = 0.0f;
    float dk_acc = 0.0f;
    float br_acc = 0.0f;

    // 2x2 sub-grid per thread (1024 samples total) to catch small loading icons and tiny irises.
    for (uint sy = 0u; sy < 2u; ++sy) {
        for (uint sx = 0u; sx < 2u; ++sx) {
            const float2 uv = (float2(gx * 2u + sx, gy * 2u + sy) + 0.5f) / 32.0f;
            const float4 p = float4(prev_pyr.sample(s, uv));
            const float4 c = float4(curr_pyr.sample(s, uv));
            const float signed_ld = c.a - p.a;
            const float luma_d = abs(signed_ld);
            const float col_d = clamp(SampleColorDiff(c, p) / 1.40f, 0.0f, 1.0f);
            const float d = max(luma_d, col_d);
            d_acc += d;
            d_max = max(d_max, d);
            chg_acc += (d > 0.004f) ? 1.0f : 0.0f;
            big_acc += (d > 0.14f) ? 1.0f : 0.0f;
            ld_acc += luma_d;
            sl_acc += signed_ld;
            dk_acc += (signed_ld < -0.008f) ? 1.0f : 0.0f;
            br_acc += (signed_ld > 0.008f) ? 1.0f : 0.0f;

            const float c_peak = max(max(c.r, c.g), c.b);
            const float p_peak = max(max(p.r, p.g), p.b);
            const bool c_black = (c_peak < 0.015f);
            const bool p_black = (p_peak < 0.015f);
            bc_acc += c_black ? 1.0f : 0.0f;
            bp_acc += p_black ? 1.0f : 0.0f;
            bf_acc += ((c_black != p_black) && (max(c_peak, p_peak) > 0.05f)) ? 1.0f : 0.0f;
        }
    }

    diff_sum[tid] = d_acc * 0.25f;
    diff_max[tid] = d_max;
    changed_sum[tid] = chg_acc * 0.25f;
    big_changed_sum[tid] = big_acc * 0.25f;
    black_c_sum[tid] = bc_acc * 0.25f;
    black_p_sum[tid] = bp_acc * 0.25f;
    black_flip_sum[tid] = bf_acc * 0.25f;
    luma_diff_sum[tid] = ld_acc * 0.25f;
    signed_luma_sum[tid] = sl_acc * 0.25f;
    darker_sum[tid] = dk_acc * 0.25f;
    brighter_sum[tid] = br_acc * 0.25f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            diff_sum[tid] += diff_sum[tid + stride];
            diff_max[tid] = max(diff_max[tid], diff_max[tid + stride]);
            changed_sum[tid] += changed_sum[tid + stride];
            big_changed_sum[tid] += big_changed_sum[tid + stride];
            black_c_sum[tid] += black_c_sum[tid + stride];
            black_p_sum[tid] += black_p_sum[tid + stride];
            black_flip_sum[tid] += black_flip_sum[tid + stride];
            luma_diff_sum[tid] += luma_diff_sum[tid + stride];
            signed_luma_sum[tid] += signed_luma_sum[tid + stride];
            darker_sum[tid] += darker_sum[tid + stride];
            brighter_sum[tid] += brighter_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float mean_diff = diff_sum[0] / 256.0f;
        const float frac_big = big_changed_sum[0] / 256.0f;
        const float frac_black_c = black_c_sum[0] / 256.0f;
        const float frac_black_p = black_p_sum[0] / 256.0f;
        const float frac_black_flip = black_flip_sum[0] / 256.0f;
        const float mean_luma_diff = luma_diff_sum[0] / 256.0f;
        const float signed_luma_diff = signed_luma_sum[0] / 256.0f;
        const float frac_darker = darker_sum[0] / 256.0f;
        const float frac_brighter = brighter_sum[0] / 256.0f;
        const float max_dir = max(frac_darker, frac_brighter);
        const float dir_ratio =
            (mean_luma_diff > 1e-4f) ? (abs(signed_luma_diff) / mean_luma_diff) : 0.0f;
        const bool black_wipe =
            (frac_black_flip >= 0.015f) && (max(frac_black_c, frac_black_p) >= 0.02f);
        const bool near_full_black_change =
            (max(frac_black_c, frac_black_p) >= 0.94f) && (mean_diff > 0.0005f);
        const bool global_fade =
            ((abs(signed_luma_diff) >= 0.008f) && (max_dir >= 0.65f) && (dir_ratio >= 0.50f)) ||
            ((abs(signed_luma_diff) >= 0.004f) && (max_dir >= 0.85f) && (dir_ratio >= 0.85f));

        out_state->mean_diff = mean_diff;
        // Catch both global luma jumps and iso-luminant hard scene/camera cuts.
        out_state->cut_flag = (mean_diff > 0.22f || frac_big > 0.65f) ? 1u : 0u;
        out_state->is_dup = (mean_diff < 0.0005f) ? 1u : 0u;
        out_state->frac_changed = changed_sum[0] / 256.0f;
        out_state->mid_vs_curr = 0.0f;
        out_state->mid_vs_prev = 0.0f;
        out_state->mean_abs_mv = 0.0f;
        out_state->max_diff = diff_max[0];
        out_state->depth_min = 0.0f;
        out_state->depth_max = 0.0f;
        out_state->depth_nonfinite = 0u;
        // Bypass interpolation on black iris/wipe masks, full-screen fades, and loading icons
        // vanishing/appearing on pure black without triggering a hard scene-cut history reset.
        out_state->bypass_interp =
            (black_wipe || near_full_black_change || global_fade) ? 1u : 0u;
    }
}

// 13-tap RGB+luma patch matching (5x5 sparse corners + 3x3 cross) to eliminate repeating-pattern
// and luminance-alias mismatches (e.g. blue/white stripes vs grey stone).
static inline float PatchSAD(texture2d<half, access::sample> curr_pyr,
                             texture2d<half, access::sample> prev_pyr,
                             float2 base_uv, float2 mv_px, float2 inv_size) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 mv_uv = mv_px * inv_size;
    float sad = 0.0f;
    constexpr float2 offsets[13] = {
        float2(0.0f, 0.0f),
        float2(-1.0f, 0.0f), float2(1.0f, 0.0f), float2(0.0f, -1.0f), float2(0.0f, 1.0f),
        float2(-2.0f, -2.0f), float2(0.0f, -2.0f), float2(2.0f, -2.0f),
        float2(-2.0f, 0.0f), float2(2.0f, 0.0f),
        float2(-2.0f, 2.0f), float2(0.0f, 2.0f), float2(2.0f, 2.0f),
    };
    for (uint i = 0u; i < 13u; ++i) {
        const float2 off = offsets[i] * inv_size;
        const float4 c = float4(curr_pyr.sample(s, base_uv + off));
        const float4 p = float4(prev_pyr.sample(s, base_uv + off + mv_uv));
        const float w = (i == 0u) ? 1.5f : ((i < 5u) ? 1.0f : 0.7f);
        sad += SampleColorDiff(c, p) * w;
    }
    return sad;
}

// Coarsest pyramid level block-matching search (curr -> prev pixel units).
kernel void of_search_flow_coarse(texture2d<half, access::sample> prev_luma [[texture(0)]],
                                  texture2d<half, access::sample> curr_luma [[texture(1)]],
                                  texture2d<half, access::write> out_flow [[texture(2)]],
                                  constant FlowLevelParams& params [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    const float2 inv_size = 1.0f / float2(max(params.width, 1u), max(params.height, 1u));
    const float2 base_uv = (float2(gid) + 0.5f) * inv_size;

    float2 best_mv = float2(0.0f, 0.0f);
    float best_cost = PatchSAD(curr_luma, prev_luma, base_uv, best_mv, inv_size);

    // Search [-4..+4] at L3 (covers +-64 full-res pixels per frame).
    for (int dy = -4; dy <= 4; ++dy) {
        for (int dx = -4; dx <= 4; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const float2 cand = float2(dx, dy);
            const float sad = PatchSAD(curr_luma, prev_luma, base_uv, cand, inv_size);
            // Zero-motion bias locks static ground/shadows/UI firmly to (0, 0).
            const float cost = sad + 0.020f * length(cand);
            if (cost < best_cost) {
                best_cost = cost;
                best_mv = cand;
            }
        }
    }

    out_flow.write(half4(half(best_mv.x), half(best_mv.y), 0.0h, 0.0h), gid);
}

// Refinement pass: seeds from upsampled coarse flow + neighbors + zero vector, refines locally
// ([-2..+2] on coarse refine levels, [-1..+1] + parabolic sub-pixel on L0).
kernel void of_search_flow_refine(texture2d<half, access::sample> prev_luma [[texture(0)]],
                                  texture2d<half, access::sample> curr_luma [[texture(1)]],
                                  texture2d<half, access::sample> coarse_flow [[texture(2)]],
                                  texture2d<half, access::write> out_flow [[texture(3)]],
                                  constant FlowLevelParams& params [[buffer(0)]],
                                  uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 inv_size = 1.0f / float2(max(params.width, 1u), max(params.height, 1u));
    const float2 coarse_inv = 1.0f / float2(max(params.prev_width, 1u), max(params.prev_height, 1u));
    const float2 base_uv = (float2(gid) + 0.5f) * inv_size;

    const float2 seed_c = float2(coarse_flow.sample(s, base_uv).rg) * 2.0f;
    const float2 seed_l = float2(coarse_flow.sample(s, base_uv + float2(-coarse_inv.x, 0.0f)).rg) * 2.0f;
    const float2 seed_r = float2(coarse_flow.sample(s, base_uv + float2(coarse_inv.x, 0.0f)).rg) * 2.0f;
    const float2 seed_u = float2(coarse_flow.sample(s, base_uv + float2(0.0f, -coarse_inv.y)).rg) * 2.0f;
    const float2 seed_d = float2(coarse_flow.sample(s, base_uv + float2(0.0f, coarse_inv.y)).rg) * 2.0f;

    float2 best_mv = float2(0.0f, 0.0f);
    float best_cost = PatchSAD(curr_luma, prev_luma, base_uv, best_mv, inv_size);

    const float2 seeds[5] = {seed_c, seed_l, seed_r, seed_u, seed_d};
    for (uint i = 0u; i < 5u; ++i) {
        const float2 cand = seeds[i];
        const float sad = PatchSAD(curr_luma, prev_luma, base_uv, cand, inv_size);
        const float penalty = (i == 0u) ? 0.006f : 0.014f;
        const float cost = sad + penalty * length(cand);
        if (cost < best_cost) {
            best_cost = cost;
            best_mv = cand;
        }
    }

    // Local refinement around best seed with smoothness regularization toward seed_c.
    const float2 center = best_mv;
    const int radius = (params.subpixel != 0u) ? 1 : 2;
    const float center_sad = PatchSAD(curr_luma, prev_luma, base_uv, center, inv_size);
    float best_local_cost = center_sad + 0.004f * length(center - seed_c);
    for (int dy = -radius; dy <= radius; ++dy) {
        for (int dx = -radius; dx <= radius; ++dx) {
            if (dx == 0 && dy == 0) {
                continue;
            }
            const float2 cand = center + float2(dx, dy);
            const float sad = PatchSAD(curr_luma, prev_luma, base_uv, cand, inv_size);
            const float cost = sad + 0.004f * length(cand - seed_c) + 0.006f * length(cand);
            if (cost < best_local_cost) {
                best_local_cost = cost;
                best_mv = cand;
            }
        }
    }

    // Parabolic sub-pixel fit at level 0 to smooth slow camera pans.
    if (params.subpixel != 0u) {
        const float sad_c = PatchSAD(curr_luma, prev_luma, base_uv, best_mv, inv_size);
        const float sad_xm = PatchSAD(curr_luma, prev_luma, base_uv, best_mv + float2(-1.0f, 0.0f), inv_size);
        const float sad_xp = PatchSAD(curr_luma, prev_luma, base_uv, best_mv + float2(1.0f, 0.0f), inv_size);
        const float sad_ym = PatchSAD(curr_luma, prev_luma, base_uv, best_mv + float2(0.0f, -1.0f), inv_size);
        const float sad_yp = PatchSAD(curr_luma, prev_luma, base_uv, best_mv + float2(0.0f, 1.0f), inv_size);

        const float denom_x = sad_xm - 2.0f * sad_c + sad_xp;
        if (denom_x > 1e-4f) {
            best_mv.x += clamp(0.5f * (sad_xm - sad_xp) / denom_x, -0.5f, 0.5f);
        }
        const float denom_y = sad_ym - 2.0f * sad_c + sad_yp;
        if (denom_y > 1e-4f) {
            best_mv.y += clamp(0.5f * (sad_ym - sad_yp) / denom_y, -0.5f, 0.5f);
        }
    }

    best_mv = clamp(best_mv, float2(-64.0f), float2(64.0f));
    out_flow.write(half4(half(best_mv.x), half(best_mv.y), 0.0h, 0.0h), gid);
}

static inline void SortPair(thread float& a, thread float& b) {
    const float lo = min(a, b);
    const float hi = max(a, b);
    a = lo;
    b = hi;
}

static inline float Median9(thread float v[9]) {
    SortPair(v[1], v[2]); SortPair(v[4], v[5]); SortPair(v[7], v[8]);
    SortPair(v[0], v[1]); SortPair(v[3], v[4]); SortPair(v[6], v[7]);
    SortPair(v[1], v[2]); SortPair(v[4], v[5]); SortPair(v[7], v[8]);
    SortPair(v[0], v[3]); SortPair(v[5], v[8]); SortPair(v[4], v[7]);
    SortPair(v[3], v[6]); SortPair(v[1], v[4]); SortPair(v[2], v[5]);
    SortPair(v[4], v[7]); SortPair(v[4], v[2]); SortPair(v[6], v[4]);
    SortPair(v[4], v[2]);
    return v[4];
}

// 3x3 vector median filter on L0 flow removes isolated salt-and-pepper vector outliers inside
// high-frequency stripes and thin character silhouettes.
kernel void of_median_flow(texture2d<half, access::read> in_flow [[texture(0)]],
                           texture2d<half, access::write> out_flow [[texture(1)]],
                           uint2 gid [[thread_position_in_grid]]) {
    const uint w = out_flow.get_width();
    const uint h = out_flow.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    float vx[9];
    float vy[9];
    uint k = 0u;
    for (int dy = -1; dy <= 1; ++dy) {
        const uint y = uint(clamp(int(gid.y) + dy, 0, int(h) - 1));
        for (int dx = -1; dx <= 1; ++dx) {
            const uint x = uint(clamp(int(gid.x) + dx, 0, int(w) - 1));
            const float2 mv = float2(in_flow.read(uint2(x, y)).rg);
            vx[k] = mv.x;
            vy[k] = mv.y;
            ++k;
        }
    }
    out_flow.write(half4(half(Median9(vx)), half(Median9(vy)), 0.0h, 0.0h), gid);
}

// Edge-preserving RGB bilateral upsample from filtered L0 (W/2 x H/2) to full-res RG16Float.
kernel void of_upsample_smooth_flow(texture2d<half, access::sample> flow_l0 [[texture(0)]],
                                    texture2d<half, access::sample> pyr_l0 [[texture(1)]],
                                    texture2d<half, access::write> out_motion [[texture(2)]],
                                    constant UpsampleParams& params [[buffer(0)]],
                                    constant SceneCutState& cut_state [[buffer(1)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    if (cut_state.cut_flag != 0u || cut_state.is_dup != 0u || cut_state.bypass_interp != 0u) {
        out_motion.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        return;
    }
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 uv = (float2(gid) + 0.5f) / float2(max(params.full_w, 1u), max(params.full_h, 1u));
    const float2 inv_f = 1.0f / float2(max(params.flow_w, 1u), max(params.flow_h, 1u));

    const float4 center_cl = float4(pyr_l0.sample(s, uv));
    float2 sum_mv = float2(0.0f);
    float sum_w = 0.0f;

    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const float2 q_uv = uv + float2(dx, dy) * inv_f;
            const float4 q_cl = float4(pyr_l0.sample(s, q_uv));
            const float dc = SampleColorDiff(q_cl, center_cl);
            const float spatial_w = (dx == 0 && dy == 0) ? 2.0f : ((dx == 0 || dy == 0) ? 1.0f : 0.7f);
            const float w = spatial_w * exp(-dc * params.edge_sharpness);
            sum_mv += float2(flow_l0.sample(s, q_uv).rg) * w;
            sum_w += w;
        }
    }

    const float2 mv = (sum_w > 1e-5f) ? (sum_mv / sum_w) * params.mv_scale : float2(0.0f);
    out_motion.write(half4(half(mv.x), half(mv.y), 0.0h, 0.0h), gid);
}

// GPU-side scene-cut/duplicate/black-wipe safeguard: replace midpoint with clean current frame
// on whole-frame cuts, duplicates, or black iris/loading transitions.
kernel void of_select_output(texture2d<half, access::read> curr_color [[texture(0)]],
                             texture2d<half, access::read_write> interp_out [[texture(1)]],
                             constant SceneCutState& cut_state [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (cut_state.cut_flag == 0u && cut_state.is_dup == 0u && cut_state.bypass_interp == 0u) {
        return;
    }
    if (gid.x >= interp_out.get_width() || gid.y >= interp_out.get_height()) {
        return;
    }
    interp_out.write(curr_color.read(gid), gid);
}

struct DepthNormVert {
    float2 pos;
    float2 uv;
};

struct DepthNormOut {
    float4 pos [[position]];
    float2 uv;
};

struct DepthFragOut {
    float depth [[depth(any)]];
};

vertex DepthNormOut of_depth_norm_vs(constant DepthNormVert* verts [[buffer(0)]],
                                     uint vid [[vertex_id]]) {
    DepthNormOut out;
    out.pos = float4(verts[vid].pos, 0.0f, 1.0f);
    out.uv = verts[vid].uv;
    return out;
}

fragment DepthFragOut of_depth_norm_fs(DepthNormOut in [[stage_in]],
                                       texture2d<float, access::sample> src_depth [[texture(0)]],
                                       constant DepthNormParams& params [[buffer(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    DepthFragOut out;
    const float2 uv = clamp(in.uv, float2(0.0f), float2(1.0f));
    float d = src_depth.sample(s, uv).r;
    d = isfinite(d) ? clamp(d, 0.001f, 0.9999f) : 0.5f;
    out.depth = (params.invert_depth != 0u) ? (1.0f - d) : d;
    return out;
}

// Single-threadgroup zero-stall telemetry probe measuring midpoint separation, optical flow
// magnitude, and depth range/validity.
kernel void of_probe_output(texture2d<half, access::sample> prev_color [[texture(0)]],
                            texture2d<half, access::sample> curr_color [[texture(1)]],
                            texture2d<half, access::sample> interp_out [[texture(2)]],
                            texture2d<half, access::sample> motion_tex [[texture(3)]],
                            texture2d<float, access::sample> depth_tex [[texture(4)]],
                            device SceneCutState* out_state [[buffer(0)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr sampler s_near(coord::normalized, address::clamp_to_edge, filter::nearest);
    const uint gx = tid & 15u;
    const uint gy = tid >> 4u;
    const float2 uv = (float2(gx, gy) + 0.5f) / 16.0f;

    const float p = Rec709Luma(float3(prev_color.sample(s, uv).rgb));
    const float c = Rec709Luma(float3(curr_color.sample(s, uv).rgb));
    const float m = Rec709Luma(float3(interp_out.sample(s, uv).rgb));
    const float2 mv = float2(motion_tex.sample(s, uv).rg);
    const float dv = depth_tex.sample(s_near, uv).r;

    threadgroup float sum_mc[256];
    threadgroup float sum_mp[256];
    threadgroup float sum_mv[256];
    threadgroup float min_d[256];
    threadgroup float max_d[256];
    threadgroup uint nf_d[256];
    sum_mc[tid] = abs(m - c);
    sum_mp[tid] = abs(m - p);
    sum_mv[tid] = length(mv);
    const bool d_ok = isfinite(dv);
    const bool d_interior = d_ok && dv > 0.0001f && dv < 0.9999f;
    min_d[tid] = d_interior ? dv : 1.0f;
    max_d[tid] = d_interior ? dv : 0.0f;
    nf_d[tid] = d_ok ? 0u : 1u;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sum_mc[tid] += sum_mc[tid + stride];
            sum_mp[tid] += sum_mp[tid + stride];
            sum_mv[tid] += sum_mv[tid + stride];
            min_d[tid] = min(min_d[tid], min_d[tid + stride]);
            max_d[tid] = max(max_d[tid], max_d[tid + stride]);
            nf_d[tid] += nf_d[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_state->mid_vs_curr = sum_mc[0] / 256.0f;
        out_state->mid_vs_prev = sum_mp[0] / 256.0f;
        out_state->mean_abs_mv = sum_mv[0] / 256.0f;
        out_state->depth_min = (min_d[0] <= max_d[0]) ? min_d[0] : 0.0f;
        out_state->depth_max = (min_d[0] <= max_d[0]) ? max_d[0] : 1.0f;
        out_state->depth_nonfinite = nf_d[0];
    }
}

static inline float3 HsvToRgb(float h, float s, float v) {
    const float3 k = float3(1.0f, 2.0f / 3.0f, 1.0f / 3.0f);
    const float3 p = abs(fract(float3(h) + k) * 6.0f - 3.0f);
    return v * mix(float3(1.0f), clamp(p - 1.0f, 0.0f, 1.0f), s);
}

static inline float ComposePatchDiff(texture2d<half, access::sample> curr_pyr,
                                     texture2d<half, access::sample> prev_pyr,
                                     float2 base_uv, float2 mv_uv, float2 pyr_inv, float radius) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    constexpr float2 offsets[5] = {
        float2(0.0f, 0.0f),
        float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
        float2(0.0f, -1.0f), float2(0.0f, 1.0f),
    };
    float sum = 0.0f;
    for (uint i = 0u; i < 5u; ++i) {
        const float2 off = offsets[i] * (pyr_inv * radius);
        const float4 c = float4(curr_pyr.sample(s, base_uv + off));
        const float4 p = float4(prev_pyr.sample(s, base_uv + off + mv_uv));
        const float w = (i == 0u) ? 1.5f : 1.0f;
        sum += SampleColorDiff(c, p) * w;
    }
    return sum / (5.5f * 1.40f);
}

// Rejects false optical-flow vectors on newly-appearing/scaling UI/text glyphs and pop-ins:
//   1) poor photometric match quality (candidate is merely "less bad" than zero motion),
//   2) incoherent/static-source collision (prev pixel is still unchanged in place or moves
//      differently than base_uv), and
//   3) radial/chaotic singularities (e.g. scaling glyphs collapsing toward a center dot).
kernel void of_reject_static_source(texture2d<half, access::sample> prev_pyr [[texture(0)]],
                                    texture2d<half, access::sample> curr_pyr [[texture(1)]],
                                    texture2d<half, access::sample> in_flow [[texture(2)]],
                                    texture2d<half, access::write> out_flow [[texture(3)]],
                                    uint2 gid [[thread_position_in_grid]]) {
    const uint w = out_flow.get_width();
    const uint h = out_flow.get_height();
    if (gid.x >= w || gid.y >= h) {
        return;
    }
    constexpr sampler s_near(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 inv_size = 1.0f / float2(max(w, 1u), max(h, 1u));
    const float2 base_uv = (float2(gid) + 0.5f) * inv_size;
    const float2 mv = float2(in_flow.sample(s_near, base_uv).rg);
    const float mv_len = length(mv);
    if (mv_len <= 1.5f) {
        out_flow.write(half4(half(mv.x), half(mv.y), 0.0h, 0.0h), gid);
        return;
    }
    const float2 mv_uv = mv * inv_size;
    const float2 src_uv = base_uv + mv_uv;
    if (any(src_uv < float2(0.0f)) || any(src_uv > float2(1.0f))) {
        out_flow.write(half4(half(mv.x), half(mv.y), 0.0h, 0.0h), gid);
        return;
    }
    // 1) Absolute match-quality gate: reject poor "best-of-bad" matches on pop-in/scaling glyphs.
    const float match_err = ComposePatchDiff(curr_pyr, prev_pyr, base_uv, mv_uv, inv_size, 1.0f);
    if (match_err > 0.09f) {
        out_flow.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        return;
    }
    // 2) Static/incoherent textured-source collision check.
    const float2 src_mv = float2(in_flow.sample(s_near, src_uv).rg);
    const bool src_incoherent = length(src_mv - mv) > max(1.75f, mv_len * 0.50f);
    if (src_incoherent) {
        const float4 pc_src = float4(prev_pyr.sample(s_lin, src_uv));
        const float4 cc_src = float4(curr_pyr.sample(s_lin, src_uv));
        const float src_self_err = SampleColorDiff(cc_src, pc_src) / 1.40f;
        const float4 pc_base = float4(prev_pyr.sample(s_lin, base_uv));
        const float4 cc_base = float4(curr_pyr.sample(s_lin, base_uv));
        const float base_zero_err = SampleColorDiff(cc_base, pc_base) / 1.40f;
        if (src_self_err < 0.12f &&
            (src_self_err < 0.04f || src_self_err < base_zero_err * 0.45f)) {
            float src_contrast = 0.0f;
            constexpr float2 dirs[8] = {
                float2(-1.0f, 0.0f), float2(1.0f, 0.0f),
                float2(0.0f, -1.0f), float2(0.0f, 1.0f),
                float2(-2.0f, 0.0f), float2(2.0f, 0.0f),
                float2(0.0f, -2.0f), float2(0.0f, 2.0f),
            };
            for (uint i = 0u; i < 8u; ++i) {
                const float4 pn = float4(prev_pyr.sample(s_lin, src_uv + dirs[i] * inv_size));
                src_contrast = max(src_contrast, SampleColorDiff(pc_src, pn));
            }
            if (src_contrast > 0.08f) {
                out_flow.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
                return;
            }
        }
    }
    // 3) Local directional coherence & support check: reject radial singularities and isolated
    // 1-2 px glyph slivers inside a stationary region without affecting real moving objects.
    constexpr float2 ring[8] = {
        float2(1.0f, 0.0f), float2(-1.0f, 0.0f),
        float2(0.0f, 1.0f), float2(0.0f, -1.0f),
        float2(0.707f, 0.707f), float2(-0.707f, 0.707f),
        float2(0.707f, -0.707f), float2(-0.707f, -0.707f),
    };
    float2 v_sum = mv;
    float m_sum = mv_len;
    uint support = 0u;
    for (uint i = 0u; i < 8u; ++i) {
        const float2 n1 = float2(in_flow.sample(s_near, base_uv + ring[i] * (3.0f * inv_size)).rg);
        const float l1 = length(n1);
        v_sum += n1;
        m_sum += l1;
        if (dot(n1, mv) > 0.5f * mv_len * max(l1, 1.0f)) {
            ++support;
        }
        const float2 n2 = float2(in_flow.sample(s_near, base_uv + ring[i] * (6.0f * inv_size)).rg);
        const float l2 = length(n2);
        v_sum += n2;
        m_sum += l2;
        if (dot(n2, mv) > 0.5f * mv_len * max(l2, 1.0f)) {
            ++support;
        }
    }
    if (length(v_sum) < m_sum * 0.65f || support < 3u) {
        out_flow.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        return;
    }
    out_flow.write(half4(half(mv.x), half(mv.y), 0.0h, 0.0h), gid);
}

// Composes pixel-exact geometry motion vectors (when photometrically consistent) over the
// optical-flow fallback so rigid repeating geometry stays sharp while rotating/disoccluded
// skeletal meshes never warp mismatched colors onto faces or limbs.
kernel void of_compose_motion(texture2d<half, access::sample> geo_mv [[texture(0)]],
                              texture2d<half, access::read_write> out_motion [[texture(1)]],
                              texture2d<half, access::sample> prev_pyr [[texture(2)]],
                              texture2d<half, access::sample> curr_pyr [[texture(3)]],
                              constant ComposeMVParams& params [[buffer(0)]],
                              constant SceneCutState& cut_state [[buffer(1)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.full_w || gid.y >= params.full_h) {
        return;
    }
    if (cut_state.cut_flag != 0u || cut_state.is_dup != 0u || cut_state.bypass_interp != 0u) {
        out_motion.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        return;
    }
    constexpr sampler s_near(coord::normalized, address::clamp_to_edge, filter::nearest);
    constexpr sampler s_lin(coord::normalized, address::clamp_to_edge, filter::linear);
    const float2 full_sz = float2(max(params.full_w, 1u), max(params.full_h, 1u));
    const float2 uv_s = (float2(gid) + 0.5f) / full_sz;
    const float3 c_rgb = float3(curr_pyr.sample(s_lin, uv_s).rgb);
    const float3 p_rgb = float3(prev_pyr.sample(s_lin, uv_s).rgb);
    if (max(max(c_rgb.r, c_rgb.g), c_rgb.b) < 0.015f &&
        max(max(p_rgb.r, p_rgb.g), p_rgb.b) < 0.015f) {
        out_motion.write(half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
        return;
    }
    const float2 mv_uv = clamp(params.p00 + uv_s.x * params.du_x + uv_s.y * params.du_y,
                               float2(0.0f), float2(1.0f));
    const float4 g = float4(geo_mv.sample(s_near, mv_uv));
    if (g.b < 0.5f) {
        return; // Keep optical-flow fallback for unmatched pixels / sky / particles.
    }
    const float det = params.du_x.x * params.du_y.y - params.du_x.y * params.du_y.x;
    if (abs(det) < 1e-8f) {
        return;
    }
    const float2 m = g.xy;
    const float sx = (m.x * params.du_y.y - m.y * params.du_y.x) / det;
    const float sy = (-m.x * params.du_x.y + m.y * params.du_x.x) / det;
    const float2 mv_px = float2(sx * float(params.full_w), sy * float(params.full_h));
    const float mv_len = length(mv_px);
    if (!all(isfinite(mv_px)) || mv_len > params.max_mv_px) {
        return;
    }
    const float2 inv_full = 1.0f / full_sz;
    const float2 geo_uv = mv_px * inv_full;
    const float2 prev_geo_uv = uv_s + geo_uv;
    if (any(prev_geo_uv < float2(0.0f)) || any(prev_geo_uv > float2(1.0f))) {
        return;
    }
    const float2 pyr_inv =
        1.0f / float2(max(curr_pyr.get_width(), 1u), max(curr_pyr.get_height(), 1u));
    const float geo_err = ComposePatchDiff(curr_pyr, prev_pyr, uv_s, geo_uv, pyr_inv, 1.0f);
    if (geo_err > 0.085f) {
        return;
    }
    if (mv_len > 1.5f) {
        // Keep optical-flow zero motion on stationary flat UI/text-box overlays sitting over
        // fast-moving 3D geometry (e.g. blended dialog boxes with no depth write), but only when
        // nearby pixels actually show stationary content mismatched against geo_mv (like glyphs or
        // box corners) so flat/horizontal moving 3D surfaces (e.g. roof tiles) keep exact geo_mv.
        const float zero_err =
            ComposePatchDiff(curr_pyr, prev_pyr, uv_s, float2(0.0f), pyr_inv, 1.0f);
        if (zero_err < 0.015f && geo_err + 0.004f >= zero_err) {
            constexpr float2 dirs[8] = {
                float2(1.0f, 0.0f), float2(-1.0f, 0.0f),
                float2(0.0f, 1.0f), float2(0.0f, -1.0f),
                float2(0.707f, 0.707f), float2(-0.707f, 0.707f),
                float2(0.707f, -0.707f), float2(-0.707f, -0.707f),
            };
            bool near_static_mismatch = false;
            for (uint r = 0u; r < 2u && !near_static_mismatch; ++r) {
                const float rad = (r == 0u) ? 5.0f : 14.0f;
                for (uint i = 0u; i < 8u; ++i) {
                    const float2 n_uv = clamp(uv_s + dirs[i] * (rad * pyr_inv),
                                              float2(0.0f), float2(1.0f));
                    const float2 n_prev_uv = n_uv + geo_uv;
                    if (any(n_prev_uv < float2(0.0f)) || any(n_prev_uv > float2(1.0f))) {
                        continue;
                    }
                    const float4 cn = float4(curr_pyr.sample(s_lin, n_uv));
                    const float4 pn = float4(prev_pyr.sample(s_lin, n_uv));
                    const float n_zero = SampleColorDiff(cn, pn) / 1.40f;
                    if (n_zero < 0.020f) {
                        const float4 pgn = float4(prev_pyr.sample(s_lin, n_prev_uv));
                        const float n_geo = SampleColorDiff(cn, pgn) / 1.40f;
                        if (n_geo > 0.095f) {
                            near_static_mismatch = true;
                            break;
                        }
                    }
                }
            }
            if (near_static_mismatch) {
                return;
            }
        }
    }
    if (mv_len > 12.0f) {
        const float wide_err = ComposePatchDiff(curr_pyr, prev_pyr, uv_s, geo_uv, pyr_inv, 3.0f);
        if (wide_err > 0.14f) {
            return;
        }
    }
    // Skip comparing against OF when geo_mv already matches tightly so aperture-ambiguous OF on
    // flat horizontal rails/stairs cannot displace pixel-exact geometry motion vectors.
    if (geo_err > 0.045f) {
        const float2 of_mv_px = float2(out_motion.read(gid).rg);
        const float of_err =
            ComposePatchDiff(curr_pyr, prev_pyr, uv_s, of_mv_px * inv_full, pyr_inv, 1.0f);
        if (geo_err > of_err + 0.045f) {
            return;
        }
    }
    out_motion.write(half4(half(mv_px.x), half(mv_px.y), 0.0h, 0.0h), gid);
}

// Diagnostic overlay shader (enabled only via AZAHAR_METAL_FI_VIZ).
kernel void of_viz_output(texture2d<half, access::read> curr_color [[texture(0)]],
                          texture2d<half, access::read> motion_tex [[texture(1)]],
                          texture2d<float, access::read> depth_tex [[texture(2)]],
                          texture2d<half, access::read_write> interp_out [[texture(3)]],
                          texture2d<half, access::sample> geo_mv [[texture(4)]],
                          constant VizParams& params [[buffer(0)]],
                          constant SceneCutState& cut_state [[buffer(1)]],
                          constant ComposeMVParams& mv_params [[buffer(2)]],
                          uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }
    const half4 curr = curr_color.read(gid);
    const half4 mid = interp_out.read(gid);

    if (params.mode == 1u) {
        // Motion vectors: hue = direction, brightness = magnitude, subtle curr backdrop.
        const float2 mv = float2(motion_tex.read(gid).rg);
        const float mag = length(mv);
        const float hue = (atan2(mv.y, mv.x) + 3.14159265f) / 6.2831853f;
        const float norm_mag = clamp(mag / max(params.mv_max_px, 1.0f), 0.0f, 1.0f);
        const float3 vis = HsvToRgb(hue, 1.0f, norm_mag);
        const float3 out_rgb = mix(float3(curr.rgb) * 0.25f, vis, clamp(norm_mag * 1.5f, 0.0f, 0.92f));
        interp_out.write(half4(half3(out_rgb), 1.0h), gid);
    } else if (params.mode == 2u) {
        // Depth buffer: auto-stretched grayscale, magenta for non-finite values.
        const float d = depth_tex.read(gid).r;
        if (!isfinite(d)) {
            interp_out.write(half4(1.0h, 0.0h, 1.0h, 1.0h), gid);
            return;
        }
        const float lo = params.depth_min;
        const float hi = max(params.depth_max, lo + 1e-4f);
        const float t = clamp((d - lo) / (hi - lo), 0.0f, 1.0f);
        // Pure yellow for exact 1.0, cyan for exact 0.0 to spot clears/clamps immediately.
        const float3 out_rgb = (d <= 0.0f) ? float3(0.0f, 0.9f, 1.0f)
                             : (d >= 1.0f) ? float3(1.0f, 1.0f, 0.2f)
                                           : float3(t, t, t);
        interp_out.write(half4(half3(out_rgb), 1.0h), gid);
    } else if (params.mode == 3u) {
        // Scene cut (red) / duplicate (green) tint overlay.
        float3 tint = float3(mid.rgb);
        if (cut_state.cut_flag != 0u) {
            tint = mix(tint, float3(1.0f, 0.1f, 0.1f), 0.45f);
        } else if (cut_state.is_dup != 0u) {
            tint = mix(tint, float3(0.1f, 1.0f, 0.2f), 0.35f);
        }
        interp_out.write(half4(half3(tint), 1.0h), gid);
    } else if (params.mode == 4u) {
        // Heat map of |mid - curr|.
        const float diff = clamp(length(float3(mid.rgb) - float3(curr.rgb)) * 6.0f, 0.0f, 1.0f);
        const float3 heat = float3(diff, clamp(diff * 2.0f - 0.5f, 0.0f, 1.0f), 1.0f - diff);
        interp_out.write(half4(half3(heat), 1.0h), gid);
    } else if (params.mode == 5u) {
        // Splitscreen: left = curr, right = mid, 2px white divider.
        const uint half_w = params.width / 2u;
        if (gid.x + 1u == half_w || gid.x == half_w) {
            interp_out.write(half4(1.0h, 1.0h, 1.0h, 1.0h), gid);
        } else if (gid.x < half_w) {
            interp_out.write(curr, gid);
        }
    } else if (params.mode == 6u) {
        // Color + depth silhouette edge overlay to verify pixel-exact depth alignment.
        const float d = depth_tex.read(gid).r;
        if (!isfinite(d)) {
            interp_out.write(half4(1.0h, 0.0h, 1.0h, 1.0h), gid);
            return;
        }
        const float lo = params.depth_min;
        const float hi = max(params.depth_max, lo + 1e-4f);
        const float t = clamp((d - lo) / (hi - lo), 0.0f, 1.0f);
        const uint rx = min(gid.x + 2u, params.width - 1u);
        const uint dy = min(gid.y + 2u, params.height - 1u);
        const float dr = depth_tex.read(uint2(rx, gid.y)).r;
        const float dd = depth_tex.read(uint2(gid.x, dy)).r;
        const float edge = clamp((abs(d - dr) + abs(d - dd)) / max(hi - lo, 1e-4f) * 8.0f,
                                 0.0f, 1.0f);
        const float3 base = (d <= 0.0f) ? float3(0.0f, 0.9f, 1.0f)
                                        : mix(float3(curr.rgb), float3(t), 0.45f);
        const float3 out_rgb = mix(base, float3(1.0f, 0.15f, 0.1f), edge);
        interp_out.write(half4(half3(out_rgb), 1.0h), gid);
    } else if (params.mode == 7u) {
        // Motion source coverage: green = dynamic geo MV, blue = static geo MV,
        // red = optical-flow fallback.
        constexpr sampler s_near(coord::normalized, address::clamp_to_edge, filter::nearest);
        const float2 uv_s =
            (float2(gid) + 0.5f) / float2(max(params.width, 1u), max(params.height, 1u));
        const float2 mv_uv = clamp(mv_params.p00 + uv_s.x * mv_params.du_x + uv_s.y * mv_params.du_y,
                                   float2(0.0f), float2(1.0f));
        const float4 g = float4(geo_mv.sample(s_near, mv_uv));
        const float3 tag = (g.b >= 0.5f)
                               ? ((g.a > 0.5f) ? float3(0.2f, 0.45f, 1.0f)
                                               : float3(0.15f, 1.0f, 0.25f))
                               : float3(1.0f, 0.15f, 0.15f);
        interp_out.write(half4(half3(mix(float3(curr.rgb), tag, 0.6f)), 1.0h), gid);
    }
}
