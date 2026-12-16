// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <metal_stdlib>
using namespace metal;

struct BlitQuadParams {
    float2 tex_scale;
    float2 tex_offset;
    int src_fmt;
    int dst_fmt;
    int2 src_offset;
    int2 dst_offset;
    uint2 extent;
};

struct ClearParams {
    float4 color;
    float depth;
    float3 pad;
};

struct BlitVertexOut {
    float4 position [[position]];
    float2 tex_coord;
};

vertex BlitVertexOut blit_fullscreen_vs(uint vid [[vertex_id]],
                                        constant BlitQuadParams& params [[buffer(0)]]) {
    BlitVertexOut out;
    const float x = float((vid & 1) << 2);
    const float y = float((vid & 2) << 1);
    out.position = float4(x - 1.0, 1.0 - y, 0.0, 1.0);
    out.tex_coord = fma(float2(x, y) * 0.5, params.tex_scale, params.tex_offset);
    return out;
}

vertex float4 clear_vs(uint vid [[vertex_id]]) {
    const float x = float((vid & 1) << 2);
    const float y = float((vid & 2) << 1);
    return float4(x - 1.0, 1.0 - y, 0.0, 1.0);
}

fragment float4 clear_color_fs(constant ClearParams& params [[buffer(0)]]) {
    return params.color;
}

struct DepthOut {
    float depth [[depth(any)]];
};

fragment DepthOut clear_depth_fs(constant ClearParams& params [[buffer(0)]]) {
    return DepthOut{params.depth};
}

fragment float4 blit_color_fs(BlitVertexOut in [[stage_in]],
                              texture2d<float> src_tex [[texture(0)]],
                              sampler samp [[sampler(0)]]) {
    return src_tex.sample(samp, in.tex_coord);
}

fragment DepthOut blit_depth_fs(BlitVertexOut in [[stage_in]],
                                texture2d<float> depth_tex [[texture(0)]],
                                sampler samp [[sampler(0)]]) {
    return DepthOut{depth_tex.sample(samp, in.tex_coord).r};
}

struct DepthStencilOut {
    float depth [[depth(any)]];
    uint stencil [[stencil]];
};

fragment DepthStencilOut blit_depth_stencil_fs(BlitVertexOut in [[stage_in]],
                                               texture2d<float> depth_tex [[texture(0)]],
                                               texture2d<uint> stencil_tex [[texture(1)]],
                                               sampler samp [[sampler(0)]]) {
    DepthStencilOut out;
    out.depth = depth_tex.sample(samp, in.tex_coord).r;
    const float2 stencil_size = float2(stencil_tex.get_width(), stencil_tex.get_height());
    const uint2 icoord = uint2(clamp(in.tex_coord * stencil_size, float2(0.0),
                                     stencil_size - float2(1.0)));
    out.stencil = stencil_tex.read(icoord).r;
    return out;
}

fragment float4 color16_reinterpret_fs(BlitVertexOut in [[stage_in]],
                                       constant BlitQuadParams& params [[buffer(0)]],
                                       texture2d<float> src_tex [[texture(0)]]) {
    const uint2 tex_size = uint2(src_tex.get_width(), src_tex.get_height());
    const uint2 coord = uint2(clamp(in.tex_coord * float2(tex_size), float2(0.0),
                                    float2(tex_size) - float2(1.0)));
    const uint4 color = uint4(round(src_tex.read(coord) * 255.0));

    uint raw = 0;
    if (params.src_fmt == 0) {
        // RGB565
        const uint3 src = (color.rgb >> uint3(3u, 2u, 3u)) << uint3(11u, 5u, 0u);
        raw = src.r | src.g | src.b;
    } else if (params.src_fmt == 1) {
        // RGB5A1
        const uint4 src = (color >> uint4(3u, 3u, 3u, 7u)) << uint4(11u, 6u, 1u, 0u);
        raw = src.r | src.g | src.b | src.a;
    } else {
        // RGBA4
        const uint4 src = (color >> 4u) << uint4(12u, 8u, 4u, 0u);
        raw = src.r | src.g | src.b | src.a;
    }

    uint4 result = uint4(0u);
    if (params.dst_fmt == 0) {
        const uint3 dst = (uint3(raw) >> uint3(11u, 5u, 0u)) & uint3(0x1Fu, 0x3Fu, 0x1Fu);
        result = uint4((dst << uint3(3u, 2u, 3u)) | (dst >> uint3(2u, 4u, 2u)), 255u);
    } else if (params.dst_fmt == 1) {
        const uint4 dst = (uint4(raw) >> uint4(11u, 6u, 1u, 0u)) & uint4(0x1Fu, 0x1Fu, 0x1Fu, 0x1u);
        result = uint4((dst.rgb << 3u) | (dst.rgb >> 2u), dst.a * 255u);
    } else {
        result = ((uint4(raw) >> uint4(12u, 8u, 4u, 0u)) & 0xFu) * 17u;
    }

    return float4(result) / 255.0;
}

struct ComputeCopyParams {
    int2 src_offset;
    int2 dst_offset;
    uint2 extent;
    uint row_stride;
    uint res_scale;
};

inline float4 sample_downscaled_color(texture2d<float, access::read> color_tex,
                                      constant ComputeCopyParams& params,
                                      uint2 gid) {
    const uint scale = max(params.res_scale, 1u);
    const uint2 max_coord = uint2(color_tex.get_width() - 1u, color_tex.get_height() - 1u);
    const uint2 sample_offset = uint2(floor((float2(gid) + 0.5f) * float(scale)));
    const uint2 src_coord = min(uint2(max(params.src_offset, int2(0))) + sample_offset, max_coord);
    return color_tex.read(src_coord);
}

kernel void color_rgba8_to_buffer_cs(texture2d<float, access::read> color_tex [[texture(0)]],
                                     device uint* out_buf [[buffer(0)]],
                                     constant ComputeCopyParams& params [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const float4 c = sample_downscaled_color(color_tex, params, gid);
    const uint4 q = uint4(rint(clamp(c, 0.0f, 1.0f) * 255.0f));
    out_buf[gid.y * params.row_stride + gid.x] =
        q.r | (q.g << 8u) | (q.b << 16u) | (q.a << 24u);
}

kernel void color_rgb565_to_buffer_cs(texture2d<float, access::read> color_tex [[texture(0)]],
                                      device ushort* out_buf [[buffer(0)]],
                                      constant ComputeCopyParams& params [[buffer(1)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const float4 c = sample_downscaled_color(color_tex, params, gid);
    const uint r = uint(rint(clamp(c.r, 0.0f, 1.0f) * 31.0f)) & 0x1Fu;
    const uint g = uint(rint(clamp(c.g, 0.0f, 1.0f) * 63.0f)) & 0x3Fu;
    const uint b = uint(rint(clamp(c.b, 0.0f, 1.0f) * 31.0f)) & 0x1Fu;
    out_buf[gid.y * params.row_stride + gid.x] = ushort((r << 11u) | (g << 5u) | b);
}

kernel void color_rgb5a1_to_buffer_cs(texture2d<float, access::read> color_tex [[texture(0)]],
                                      device ushort* out_buf [[buffer(0)]],
                                      constant ComputeCopyParams& params [[buffer(1)]],
                                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const float4 c = sample_downscaled_color(color_tex, params, gid);
    const uint r = uint(rint(clamp(c.r, 0.0f, 1.0f) * 31.0f)) & 0x1Fu;
    const uint g = uint(rint(clamp(c.g, 0.0f, 1.0f) * 31.0f)) & 0x1Fu;
    const uint b = uint(rint(clamp(c.b, 0.0f, 1.0f) * 31.0f)) & 0x1Fu;
    const uint a = (clamp(c.a, 0.0f, 1.0f) >= 0.5f) ? 1u : 0u;
    out_buf[gid.y * params.row_stride + gid.x] = ushort((r << 11u) | (g << 6u) | (b << 1u) | a);
}

kernel void color_rgba4_to_buffer_cs(texture2d<float, access::read> color_tex [[texture(0)]],
                                     device ushort* out_buf [[buffer(0)]],
                                     constant ComputeCopyParams& params [[buffer(1)]],
                                     uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const float4 c = sample_downscaled_color(color_tex, params, gid);
    const uint4 q = uint4(rint(clamp(c, 0.0f, 1.0f) * 15.0f)) & 0xFu;
    out_buf[gid.y * params.row_stride + gid.x] =
        ushort((q.r << 12u) | (q.g << 8u) | (q.b << 4u) | q.a);
}

kernel void d24s8_to_rgba8_cs(texture2d<float, access::read> depth_tex [[texture(0)]],
                              texture2d<uint, access::read> stencil_tex [[texture(1)]],
                              texture2d<float, access::write> out_tex [[texture(2)]],
                              constant ComputeCopyParams& params [[buffer(0)]],
                              uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const uint2 src_coord = uint2(params.src_offset + int2(gid));
    const uint2 dst_coord = uint2(params.dst_offset + int2(gid));
    const uint depth_val = uint(clamp(depth_tex.read(src_coord).r, 0.0f, 1.0f) * 4294967295.0);
    const uint stencil_val = stencil_tex.read(src_coord).r & 0xFFu;
    const uint4 components =
        uint4(stencil_val, (uint3(depth_val) >> uint3(24u, 16u, 8u)) & 0xFFu);
    out_tex.write(float4(components) / 255.0, dst_coord);
}

fragment float4 d24s8_to_rgba8_ms_fs(BlitVertexOut in [[stage_in]],
                                     uint sample_id [[sample_id]],
                                     constant BlitQuadParams& params [[buffer(0)]],
                                     texture2d_ms<float> depth_tex [[texture(0)]],
                                     texture2d_ms<uint> stencil_tex [[texture(1)]]) {
    const int2 local_coord = int2(in.position.xy) - params.dst_offset;
    const uint2 src_coord = uint2(params.src_offset + local_coord);
    const uint depth_val =
        uint(clamp(depth_tex.read(src_coord, sample_id).r, 0.0f, 1.0f) * 4294967295.0);
    const uint stencil_val = stencil_tex.read(src_coord, sample_id).r & 0xFFu;
    const uint4 components =
        uint4(stencil_val, (uint3(depth_val) >> uint3(24u, 16u, 8u)) & 0xFFu);
    return float4(components) / 255.0;
}

kernel void depth16_to_buffer_cs(texture2d<float, access::read> depth_tex [[texture(0)]],
                                 device ushort* out_buf [[buffer(0)]],
                                 constant ComputeCopyParams& params [[buffer(1)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const uint2 src_coord = uint2(params.src_offset + int2(gid));
    const float depth = clamp(depth_tex.read(src_coord).r, 0.0f, 1.0f);
    out_buf[gid.y * params.row_stride + gid.x] = ushort(round(depth * 65535.0f));
}

kernel void depth24_to_buffer_cs(texture2d<float, access::read> depth_tex [[texture(0)]],
                                 device float* out_buf [[buffer(0)]],
                                 constant ComputeCopyParams& params [[buffer(1)]],
                                 uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const uint2 src_coord = uint2(params.src_offset + int2(gid));
    out_buf[gid.y * params.row_stride + gid.x] = clamp(depth_tex.read(src_coord).r, 0.0f, 1.0f);
}

kernel void depth24s8_to_buffer_cs(texture2d<float, access::read> depth_tex [[texture(0)]],
                                   texture2d<uint, access::read> stencil_tex [[texture(1)]],
                                   device uint* out_buf [[buffer(0)]],
                                   constant ComputeCopyParams& params [[buffer(1)]],
                                   uint2 gid [[thread_position_in_grid]]) {
    if (gid.x >= params.extent.x || gid.y >= params.extent.y) {
        return;
    }
    const uint2 src_coord = uint2(params.src_offset + int2(gid));
    const float depth = clamp(depth_tex.read(src_coord).r, 0.0f, 1.0f);
    const uint depth24 = uint(round(depth * 16777215.0f)) & 0xFFFFFFu;
    const uint stencil8 = stencil_tex.read(src_coord).r & 0xFFu;
    out_buf[gid.y * params.row_stride + gid.x] = (depth24 << 8u) | stencil8;
}
