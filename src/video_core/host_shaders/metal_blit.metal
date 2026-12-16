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

struct RawByteEncodeParams {
    uint first_pixel;
    uint pixel_count;
    uint stride_lod;
    uint level_w;
    uint level_h;
    uint res_scale;
    uint dst_byte_offset;
    uint format;   // 0 = RGBA8 (4 Bpp), 1 = RGB8 (3 Bpp), 2 = D24S8 (4 Bpp)
    uint is_tiled; // 0 = linear, 1 = Morton 8x8 tiled
    uint pad;
};

inline bool compute_raw_encode_src_coord(constant RawByteEncodeParams& params,
                                         uint tid,
                                         uint2 tex_size,
                                         thread uint2& out_coord) {
    if (tid >= params.pixel_count || tex_size.x == 0u || tex_size.y == 0u) {
        return false;
    }

    const uint p_global = params.first_pixel + tid;
    uint ram_x = 0u;
    uint ram_y = 0u;
    uint tex_y = 0u;
    if (params.is_tiled != 0u) {
        const uint tile_idx = p_global >> 6u;
        const uint morton_p = p_global & 63u;
        const uint tiles_per_row = params.stride_lod >> 3u;
        const uint tile_x = tile_idx % tiles_per_row;
        const uint tile_y = tile_idx / tiles_per_row;
        const uint mx = (morton_p & 1u) | ((morton_p >> 1u) & 2u) | ((morton_p >> 2u) & 4u);
        const uint my = ((morton_p >> 1u) & 1u) | ((morton_p >> 2u) & 2u) | ((morton_p >> 3u) & 4u);
        ram_x = (tile_x << 3u) | mx;
        ram_y = (tile_y << 3u) | my;
        if (ram_x >= params.level_w || ram_y >= params.level_h) {
            return false;
        }
        tex_y = params.level_h - 1u - ram_y;
    } else {
        ram_x = p_global % params.stride_lod;
        ram_y = p_global / params.stride_lod;
        if (ram_x >= params.level_w || ram_y >= params.level_h) {
            return false;
        }
        tex_y = ram_y;
    }

    const uint scale = max(params.res_scale, 1u);
    const uint2 max_coord = tex_size - 1u;
    const uint2 sample_offset = uint2(floor((float2(ram_x, tex_y) + 0.5f) * float(scale)));
    out_coord = min(sample_offset, max_coord);
    return true;
}

kernel void encode_surface_to_raw_bytes_cs(texture2d<float, access::read> src_tex [[texture(0)]],
                                           device uchar* raw_buf [[buffer(0)]],
                                           constant RawByteEncodeParams& params [[buffer(1)]],
                                           uint tid [[thread_position_in_grid]]) {
    uint2 src_coord;
    if (!compute_raw_encode_src_coord(params, tid,
                                      uint2(src_tex.get_width(), src_tex.get_height()),
                                      src_coord)) {
        return;
    }

    const float4 c = src_tex.read(src_coord);
    const uint4 q = uint4(rint(clamp(c, 0.0f, 1.0f) * 255.0f));

    if (params.format == 0u) {
        const uint out_off = params.dst_byte_offset + tid * 4u;
        raw_buf[out_off + 0u] = uchar(q.a);
        raw_buf[out_off + 1u] = uchar(q.b);
        raw_buf[out_off + 2u] = uchar(q.g);
        raw_buf[out_off + 3u] = uchar(q.r);
    } else {
        const uint out_off = params.dst_byte_offset + tid * 3u;
        raw_buf[out_off + 0u] = uchar(q.b);
        raw_buf[out_off + 1u] = uchar(q.g);
        raw_buf[out_off + 2u] = uchar(q.r);
    }
}

kernel void encode_d24s8_to_raw_bytes_cs(texture2d<float, access::read> depth_tex [[texture(0)]],
                                         texture2d<uint, access::read> stencil_tex [[texture(1)]],
                                         device uchar* raw_buf [[buffer(0)]],
                                         constant RawByteEncodeParams& params [[buffer(1)]],
                                         uint tid [[thread_position_in_grid]]) {
    uint2 src_coord;
    if (!compute_raw_encode_src_coord(params, tid,
                                      uint2(depth_tex.get_width(), depth_tex.get_height()),
                                      src_coord)) {
        return;
    }

    const float depth = clamp(depth_tex.read(src_coord).r, 0.0f, 1.0f);
    const uint depth24 = uint(round(depth * 16777215.0f)) & 0xFFFFFFu;
    const uint stencil8 = stencil_tex.read(src_coord).r & 0xFFu;
    const uint out_off = params.dst_byte_offset + tid * 4u;
    raw_buf[out_off + 0u] = uchar(depth24 & 0xFFu);
    raw_buf[out_off + 1u] = uchar((depth24 >> 8u) & 0xFFu);
    raw_buf[out_off + 2u] = uchar((depth24 >> 16u) & 0xFFu);
    raw_buf[out_off + 3u] = uchar(stencil8);
}

struct RawByteDecodeParams {
    uint dst_left;
    uint dst_bottom;
    uint width;
    uint height;
    uint stride;
    uint write_scale;
    uint format;   // 0 = RGBA8 (4 Bpp), 1 = RGB8 (3 Bpp)
    uint is_tiled; // 0 = linear, 1 = Morton 8x8 tiled
};

kernel void decode_raw_bytes_to_surface_cs(device const uchar* raw_buf [[buffer(0)]],
                                           texture2d<float, access::write> dst_tex [[texture(0)]],
                                           constant RawByteDecodeParams& params [[buffer(1)]],
                                           uint2 gid [[thread_position_in_grid]]) {
    const uint scale = max(params.write_scale, 1u);
    if (gid.x >= params.width || gid.y >= params.height) {
        return;
    }

    const uint lx = gid.x;
    const uint ly = gid.y;
    const uint ram_x = lx;
    const uint ram_y = (params.is_tiled != 0u) ? (params.height - 1u - ly) : ly;

    uint pixel_idx = 0u;
    if (params.is_tiled != 0u) {
        const uint tiles_per_row = params.stride >> 3u;
        const uint tile_idx = (ram_y >> 3u) * tiles_per_row + (ram_x >> 3u);
        const uint mx = ram_x & 7u;
        const uint my = ram_y & 7u;
        const uint morton = (mx & 1u) | ((my & 1u) << 1u) | ((mx & 2u) << 1u) |
                            ((my & 2u) << 2u) | ((mx & 4u) << 2u) | ((my & 4u) << 3u);
        pixel_idx = (tile_idx << 6u) + morton;
    } else {
        pixel_idx = ram_y * params.stride + ram_x;
    }

    float4 color;
    if (params.format == 0u) {
        const uint off = pixel_idx * 4u;
        const uchar4 b = uchar4(raw_buf[off + 0u], raw_buf[off + 1u],
                                raw_buf[off + 2u], raw_buf[off + 3u]);
        color = float4(float(b.w), float(b.z), float(b.y), float(b.x)) / 255.0f;
    } else {
        const uint off = pixel_idx * 3u;
        const uchar3 b = uchar3(raw_buf[off + 0u], raw_buf[off + 1u], raw_buf[off + 2u]);
        color = float4(float(b.z), float(b.y), float(b.x), 255.0f) / 255.0f;
    }

    const uint base_x = (params.dst_left + lx) * scale;
    const uint base_y = (params.dst_bottom + ly) * scale;
    for (uint sy = 0u; sy < scale; ++sy) {
        for (uint sx = 0u; sx < scale; ++sx) {
            dst_tex.write(color, uint2(base_x + sx, base_y + sy));
        }
    }
}
