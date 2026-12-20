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

// Single-threadgroup photometric scene-cut detector (zero CPU stalls).
kernel void of_scene_diff(texture2d<half, access::sample> prev_pyr [[texture(0)]],
                          texture2d<half, access::sample> curr_pyr [[texture(1)]],
                          device SceneCutState* out_state [[buffer(0)]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const uint gx = tid & 15u;
    const uint gy = tid >> 4u;
    const float2 uv = (float2(gx, gy) + 0.5f) / 16.0f;
    const float p = float(prev_pyr.sample(s, uv).a);
    const float c = float(curr_pyr.sample(s, uv).a);

    threadgroup float diff_sum[256];
    threadgroup float diff_max[256];
    threadgroup float changed_sum[256];
    const float d = abs(c - p);
    diff_sum[tid] = d;
    diff_max[tid] = d;
    changed_sum[tid] = (d > 0.004f) ? 1.0f : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            diff_sum[tid] += diff_sum[tid + stride];
            diff_max[tid] = max(diff_max[tid], diff_max[tid + stride]);
            changed_sum[tid] += changed_sum[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        const float mean_diff = diff_sum[0] / 256.0f;
        out_state->mean_diff = mean_diff;
        // High mean luma jump indicates a scene cut, room transition, or full-screen flash/fade.
        out_state->cut_flag = (mean_diff > 0.22f) ? 1u : 0u;
        out_state->is_dup = (mean_diff < 0.0005f) ? 1u : 0u;
        out_state->frac_changed = changed_sum[0] / 256.0f;
        out_state->mid_vs_curr = 0.0f;
        out_state->mid_vs_prev = 0.0f;
        out_state->mean_abs_mv = 0.0f;
        out_state->max_diff = diff_max[0];
    }
}

static inline float SampleColorDiff(float4 c, float4 p) {
    return dot(abs(c.rgb - p.rgb), float3(0.32f, 0.48f, 0.20f)) + 0.40f * abs(c.a - p.a);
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
    if (cut_state.cut_flag != 0u || cut_state.is_dup != 0u) {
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

// GPU-side scene-cut/duplicate safeguard: replace midpoint with clean current frame only on
// whole-frame cuts or duplicates so moving limbs never snap back to t=1.0 inside a t=0.5 frame.
kernel void of_select_output(texture2d<half, access::read> curr_color [[texture(0)]],
                             texture2d<half, access::read_write> interp_out [[texture(1)]],
                             constant SceneCutState& cut_state [[buffer(0)]],
                             uint2 gid [[thread_position_in_grid]]) {
    if (cut_state.cut_flag == 0u && cut_state.is_dup == 0u) {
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
                                       depth2d<float, access::sample> src_depth [[texture(0)]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::nearest);
    DepthFragOut out;
    const float d = src_depth.sample(s, in.uv);
    out.depth = isfinite(d) ? clamp(d, 0.0f, 1.0f) : 0.5f;
    return out;
}

// Single-threadgroup zero-stall telemetry probe measuring midpoint separation and optical flow magnitude.
kernel void of_probe_output(texture2d<half, access::sample> prev_color [[texture(0)]],
                            texture2d<half, access::sample> curr_color [[texture(1)]],
                            texture2d<half, access::sample> interp_out [[texture(2)]],
                            texture2d<half, access::sample> motion_tex [[texture(3)]],
                            device SceneCutState* out_state [[buffer(0)]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr sampler s(coord::normalized, address::clamp_to_edge, filter::linear);
    const uint gx = tid & 15u;
    const uint gy = tid >> 4u;
    const float2 uv = (float2(gx, gy) + 0.5f) / 16.0f;

    const float p = Rec709Luma(float3(prev_color.sample(s, uv).rgb));
    const float c = Rec709Luma(float3(curr_color.sample(s, uv).rgb));
    const float m = Rec709Luma(float3(interp_out.sample(s, uv).rgb));
    const float2 mv = float2(motion_tex.sample(s, uv).rg);

    threadgroup float sum_mc[256];
    threadgroup float sum_mp[256];
    threadgroup float sum_mv[256];
    sum_mc[tid] = abs(m - c);
    sum_mp[tid] = abs(m - p);
    sum_mv[tid] = length(mv);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            sum_mc[tid] += sum_mc[tid + stride];
            sum_mp[tid] += sum_mp[tid + stride];
            sum_mv[tid] += sum_mv[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        out_state->mid_vs_curr = sum_mc[0] / 256.0f;
        out_state->mid_vs_prev = sum_mp[0] / 256.0f;
        out_state->mean_abs_mv = sum_mv[0] / 256.0f;
    }
}
