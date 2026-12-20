// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <tuple>
#include <unordered_map>
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "video_core/host_shaders/metal_blit_metal.h"
#include "video_core/host_shaders/metal_filter_metal.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_metal/mtl_blit_helper.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"

namespace Metal {

namespace {

struct BlitQuadParams {
    std::array<f32, 2> tex_scale{};
    std::array<f32, 2> tex_offset{};
    s32 src_fmt = 0;
    s32 dst_fmt = 0;
    std::array<s32, 2> src_offset{};
    std::array<s32, 2> dst_offset{};
    std::array<u32, 2> extent{};
};
static_assert(sizeof(BlitQuadParams) == 48);

struct ClearParams {
    alignas(16) std::array<f32, 4> color{};
    f32 depth = 0.0f;
    alignas(16) std::array<f32, 4> pad{};
};
static_assert(sizeof(ClearParams) == 48);

struct ComputeCopyParams {
    std::array<s32, 2> src_offset{};
    std::array<s32, 2> dst_offset{};
    std::array<u32, 2> extent{};
    u32 row_stride = 0;
    u32 res_scale = 1;
};
static_assert(sizeof(ComputeCopyParams) == 32);

struct RawByteEncodeParams {
    u32 first_pixel = 0;
    u32 pixel_count = 0;
    u32 stride_lod = 0;
    u32 level_w = 0;
    u32 level_h = 0;
    u32 res_scale = 1;
    u32 dst_byte_offset = 0;
    u32 format = 0;
    u32 is_tiled = 0;
    u32 pad = 0;
};
static_assert(sizeof(RawByteEncodeParams) == 40);

struct RawByteDecodeParams {
    u32 dst_left = 0;
    u32 dst_bottom = 0;
    u32 width = 0;
    u32 height = 0;
    u32 stride = 0;
    u32 write_scale = 1;
    u32 format = 0;
    u32 is_tiled = 0;
};
static_assert(sizeof(RawByteDecodeParams) == 32);

struct PicaTexDecodeParams {
    u32 dst_left = 0;
    u32 dst_bottom = 0;
    u32 width = 0;
    u32 height = 0;
    u32 format = 0;
    u32 is_tiled = 0;
    u32 has_alpha = 0;
    u32 src_byte_off = 0;
};
static_assert(sizeof(PicaTexDecodeParams) == 32);

struct PicaBufferUnpackParams {
    u32 width = 0;
    u32 height = 0;
    u32 is_tiled = 0;
    u32 raw_pica_order = 0;
    u32 stencil_bpr = 0;
    u32 src_byte_off = 0;
    u32 pad0 = 0;
    u32 pad1 = 0;
};
static_assert(sizeof(PicaBufferUnpackParams) == 32);

struct FilterUniforms {
    std::array<f32, 2> tex_scale{};
    std::array<f32, 2> tex_offset{};
    f32 scale = 1.0f;
    std::array<f32, 3> pad{};
};
static_assert(sizeof(FilterUniforms) == 32);

struct PipelineCacheKey {
    const char* vert_name;
    const char* frag_name;
    u32 color_fmt;
    u32 depth_fmt;
    u32 stencil_fmt;
    u32 sample_count;
    bool disable_color_write;

    bool operator==(const PipelineCacheKey& o) const noexcept {
        return vert_name == o.vert_name && frag_name == o.frag_name &&
               color_fmt == o.color_fmt && depth_fmt == o.depth_fmt &&
               stencil_fmt == o.stencil_fmt && sample_count == o.sample_count &&
               disable_color_write == o.disable_color_write;
    }
};

struct PipelineCacheKeyHash {
    std::size_t operator()(const PipelineCacheKey& k) const noexcept {
        std::size_t h = std::hash<const char*>{}(k.vert_name);
        h ^= std::hash<const char*>{}(k.frag_name) + 0x9e3779b9 + (h << 6) + (h >> 2);
        h ^= std::hash<u64>{}((static_cast<u64>(k.color_fmt) << 32) | k.depth_fmt) + 0x9e3779b9 +
             (h << 6) + (h >> 2);
        h ^= std::hash<u64>{}((static_cast<u64>(k.stencil_fmt) << 16) | k.sample_count |
                              (k.disable_color_write ? (1ull << 48) : 0ull)) +
             0x9e3779b9 + (h << 6) + (h >> 2);
        return h;
    }
};

s32 ToColor16Index(VideoCore::PixelFormat format) {
    switch (format) {
    case VideoCore::PixelFormat::RGB565:
        return 0;
    case VideoCore::PixelFormat::RGB5A1:
        return 1;
    case VideoCore::PixelFormat::RGBA4:
        return 2;
    default:
        return -1;
    }
}

id<MTLTexture> CreateSliceView(id<MTLTexture> tex, u32 level, u32 slice) {
    if (!tex) {
        return nil;
    }
    if (level == 0 && slice == 0 && tex.textureType == MTLTextureType2D) {
        return tex;
    }
    const MTLTextureType view_type =
        tex.sampleCount > 1 ? MTLTextureType2DMultisample : MTLTextureType2D;
    id<MTLTexture> view = [tex newTextureViewWithPixelFormat:tex.pixelFormat
                                               textureType:view_type
                                                    levels:NSMakeRange(level, 1)
                                                    slices:NSMakeRange(slice, 1)];
    return view;
}

struct SignedBlitCoords {
    std::array<f32, 2> tex_scale{};
    std::array<f32, 2> tex_offset{};
    u32 dst_x{};
    u32 dst_y{};
    u32 dst_w{};
    u32 dst_h{};
};

SignedBlitCoords ComputeBlitCoords(Common::Rectangle<u32> src_rect, u32 src_w, u32 src_h,
                                   Common::Rectangle<u32> dst_rect) {
    const f32 inv_w = 1.0f / static_cast<f32>(std::max(src_w, 1u));
    const f32 inv_h = 1.0f / static_cast<f32>(std::max(src_h, 1u));

    const bool flip_dst_x = dst_rect.left > dst_rect.right;
    const bool flip_dst_y = dst_rect.bottom > dst_rect.top;

    const u32 src_x0 = flip_dst_x ? src_rect.right : src_rect.left;
    const u32 src_x1 = flip_dst_x ? src_rect.left : src_rect.right;
    const u32 src_y0 = flip_dst_y ? src_rect.top : src_rect.bottom;
    const u32 src_y1 = flip_dst_y ? src_rect.bottom : src_rect.top;

    const s32 dx = static_cast<s32>(src_x1) - static_cast<s32>(src_x0);
    const s32 dy = static_cast<s32>(src_y1) - static_cast<s32>(src_y0);

    return SignedBlitCoords{
        .tex_scale = {static_cast<f32>(dx) * inv_w, static_cast<f32>(dy) * inv_h},
        .tex_offset = {static_cast<f32>(src_x0) * inv_w, static_cast<f32>(src_y0) * inv_h},
        .dst_x = std::min(dst_rect.left, dst_rect.right),
        .dst_y = std::min(dst_rect.bottom, dst_rect.top),
        .dst_w = dst_rect.GetWidth(),
        .dst_h = dst_rect.GetHeight(),
    };
}

MTLScissorRect MakeClampedScissor(u32 x, u32 y, u32 w, u32 h, u32 target_w, u32 target_h) {
    const u32 cx = std::min(x, target_w);
    const u32 cy = std::min(y, target_h);
    return MTLScissorRect{
        .x = cx,
        .y = cy,
        .width = std::min(w, target_w - cx),
        .height = std::min(h, target_h - cy),
    };
}

struct BlitRenderEnc {
    id encoder = nil;
    bool is_mtl4 = false;
    explicit operator bool() const noexcept {
        return encoder != nil;
    }
};

template <typename FillDescFn>
BlitRenderEnc BeginOrReuseRenderPass(Scheduler& scheduler, const RenderPassKey& key,
                                     bool allow_coalesce, FillDescFn&& fill_desc) {
    if (scheduler.SupportsMetal4()) {
        if (@available(macOS 26.0, *)) {
            if (id<MTL4RenderCommandEncoder> reused =
                    scheduler.TryReuseMetal4RenderPass(key, allow_coalesce)) {
                return BlitRenderEnc{reused, true};
            }
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            fill_desc(pass);
            return BlitRenderEnc{scheduler.BeginMetal4RenderPass(key, pass, allow_coalesce), true};
        }
    }
    if (id<MTLRenderCommandEncoder> reused = scheduler.TryReuseRenderPass(key, allow_coalesce)) {
        return BlitRenderEnc{reused, false};
    }
    MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
    fill_desc(pass);
    return BlitRenderEnc{scheduler.BeginRenderPass(key, pass, allow_coalesce), false};
}

inline void BindBlitRenderArgs(Scheduler& scheduler, const BlitRenderEnc& enc,
                               const void* vs_bytes, std::size_t vs_len,
                               const void* fs_bytes, std::size_t fs_len,
                               id<MTLTexture> tex0, id<MTLTexture> tex1,
                               id<MTLSamplerState> samp0) {
    if (enc.is_mtl4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4RenderCommandEncoder> enc4 = (id<MTL4RenderCommandEncoder>)enc.encoder;
            if (vs_bytes != nullptr && vs_len > 0) {
                id<MTL4ArgumentTable> vs_tbl = scheduler.GetMetal4VertexArgTable();
                const MTLGPUAddress addr = scheduler.WriteMetal4InlineBytes(vs_bytes, vs_len);
                [vs_tbl setAddress:addr atIndex:0];
                [enc4 setArgumentTable:vs_tbl atStages:MTLRenderStageVertex];
            }
            if ((fs_bytes != nullptr && fs_len > 0) || tex0 != nil || tex1 != nil || samp0 != nil) {
                id<MTL4ArgumentTable> fs_tbl = scheduler.GetMetal4FragArgTable();
                if (fs_bytes != nullptr && fs_len > 0) {
                    const MTLGPUAddress addr = scheduler.WriteMetal4InlineBytes(fs_bytes, fs_len);
                    [fs_tbl setAddress:addr atIndex:0];
                }
                if (tex0 != nil) {
                    [fs_tbl setTexture:tex0.gpuResourceID atIndex:0];
                }
                if (tex1 != nil) {
                    [fs_tbl setTexture:tex1.gpuResourceID atIndex:1];
                }
                if (samp0 != nil) {
                    [fs_tbl setSamplerState:samp0.gpuResourceID atIndex:0];
                }
                [enc4 setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
            }
        }
        return;
    }
    id<MTLRenderCommandEncoder> enc3 = (id<MTLRenderCommandEncoder>)enc.encoder;
    if (vs_bytes != nullptr && vs_len > 0) {
        [enc3 setVertexBytes:vs_bytes length:vs_len atIndex:0];
    }
    if (fs_bytes != nullptr && fs_len > 0) {
        [enc3 setFragmentBytes:fs_bytes length:fs_len atIndex:0];
    }
    if (tex0 != nil) {
        [enc3 setFragmentTexture:tex0 atIndex:0];
    }
    if (tex1 != nil) {
        [enc3 setFragmentTexture:tex1 atIndex:1];
    }
    if (samp0 != nil) {
        [enc3 setFragmentSamplerState:samp0 atIndex:0];
    }
}

struct BlitComputeEnc {
    Scheduler* scheduler = nullptr;
    id encoder = nil;
    bool is_mtl4 = false;
    bool has_args = false;

    static BlitComputeEnc Begin(Scheduler& sched) {
        if (sched.SupportsMetal4()) {
            if (@available(macOS 26.0, *)) {
                return BlitComputeEnc{&sched, sched.GetMetal4ComputeEncoder(true), true, false};
            }
        }
        return BlitComputeEnc{&sched, sched.GetComputeEncoder(), false, false};
    }

    explicit operator bool() const noexcept {
        return encoder != nil;
    }

    void SetPipeline(id<MTLComputePipelineState> pso) const {
        [encoder setComputePipelineState:pso];
    }

    void SetBuffer(id<MTLBuffer> buf, NSUInteger offset, NSUInteger index) {
        if (is_mtl4) {
            if (@available(macOS 26.0, *)) {
                [scheduler->GetMetal4ComputeArgTable() setAddress:(buf.gpuAddress + offset)
                                                           atIndex:index];
                has_args = true;
            }
        } else {
            [(id<MTLComputeCommandEncoder>)encoder setBuffer:buf offset:offset atIndex:index];
        }
    }

    void SetBytes(const void* data, std::size_t size, NSUInteger index) {
        if (is_mtl4) {
            if (@available(macOS 26.0, *)) {
                const MTLGPUAddress addr = scheduler->WriteMetal4InlineBytes(data, size);
                [scheduler->GetMetal4ComputeArgTable() setAddress:addr atIndex:index];
                has_args = true;
            }
        } else {
            [(id<MTLComputeCommandEncoder>)encoder setBytes:data length:size atIndex:index];
        }
    }

    void SetTexture(id<MTLTexture> tex, NSUInteger index) {
        if (is_mtl4) {
            if (@available(macOS 26.0, *)) {
                [scheduler->GetMetal4ComputeArgTable() setTexture:tex.gpuResourceID atIndex:index];
                has_args = true;
            }
        } else {
            [(id<MTLComputeCommandEncoder>)encoder setTexture:tex atIndex:index];
        }
    }

    void DispatchThreadgroups(MTLSize grid, MTLSize tg) const {
        if (is_mtl4) {
            if (@available(macOS 26.0, *)) {
                id<MTL4ComputeCommandEncoder> enc4 = (id<MTL4ComputeCommandEncoder>)encoder;
                if (has_args) {
                    [enc4 setArgumentTable:scheduler->GetMetal4ComputeArgTable()];
                }
                [enc4 dispatchThreadgroups:grid threadsPerThreadgroup:tg];
            }
        } else {
            [(id<MTLComputeCommandEncoder>)encoder dispatchThreadgroups:grid
                                                  threadsPerThreadgroup:tg];
        }
    }
};

void ConfigureColorLoadAttachment(MTLRenderPassDescriptor* pass, id<MTLTexture> tex, u32 level,
                                  u32 slice) {
    pass.colorAttachments[0].texture = tex;
    pass.colorAttachments[0].level = level;
    pass.colorAttachments[0].slice = slice;
    pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
    pass.colorAttachments[0].storeAction = MTLStoreActionStore;
}

} // namespace

struct BlitHelper::Impl {
    id<MTLLibrary> blit_library = nil;
    id<MTLLibrary> filter_library = nil;

    id<MTLSamplerState> nearest_sampler = nil;
    id<MTLSamplerState> linear_sampler = nil;

    id<MTLDepthStencilState> depth_write_state = nil;
    id<MTLDepthStencilState> depth_noop_state = nil;
    id<MTLDepthStencilState> depth_stencil_write_state = nil;
    id<MTLDepthStencilState> stencil_write_state = nil;

    id<MTLComputePipelineState> d24s8_to_rgba8_pipeline = nil;
    id<MTLComputePipelineState> depth16_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> depth24_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> depth24s8_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> color_rgba8_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> color_rgb565_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> color_rgb5a1_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> color_rgba4_to_buffer_pipeline = nil;
    id<MTLComputePipelineState> encode_surface_to_raw_bytes_pipeline = nil;
    id<MTLComputePipelineState> encode_d24s8_to_raw_bytes_pipeline = nil;
    id<MTLComputePipelineState> decode_raw_bytes_to_surface_pipeline = nil;
    id<MTLComputePipelineState> decode_pica_to_rgba8_pipeline = nil;
    id<MTLComputePipelineState> etc1_repack_to_etc2_pipeline = nil;
    id<MTLComputePipelineState> etc1_decode_rgba8_pipeline = nil;
    id<MTLComputePipelineState> unswizzle_16bit_pipeline = nil;
    id<MTLComputePipelineState> unpack_d24_pipeline = nil;
    id<MTLComputePipelineState> unpack_d24s8_pipeline = nil;

    id<MTLBuffer> raw_bytes_scratch_buffer = nil;
    u64 raw_bytes_scratch_size = 0;

    bool DispatchTextureToBuffer(Scheduler& scheduler, id<MTLComputePipelineState> pso,
                                 id<MTLTexture> tex0, id<MTLTexture> tex1,
                                 id<MTLBuffer> dest_buffer, u64 buffer_offset,
                                 const ComputeCopyParams& params) {
        if (!pso || !tex0 || !dest_buffer) {
            return false;
        }
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        compute.SetPipeline(pso);
        compute.SetTexture(tex0, 0);
        if (tex1) {
            compute.SetTexture(tex1, 1);
        }
        compute.SetBuffer(dest_buffer, buffer_offset, 0);
        compute.SetBytes(&params, sizeof(params), 1);

        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid =
            MTLSizeMake((params.extent[0] + 7u) / 8u, (params.extent[1] + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }

    bool DispatchEncodeToRawBytes(Scheduler& scheduler, id<MTLComputePipelineState> pso,
                                  id<MTLTexture> tex0, id<MTLTexture> tex1, const Surface& source,
                                  u32 first_pixel, u32 pixel_count, u32 stride_lod, u32 level_w,
                                  u32 level_h, u32 dst_byte_offset, u32 format_idx,
                                  id<MTLBuffer> raw_buffer) {
        if (!pso || !tex0 || !raw_buffer || pixel_count == 0) {
            return pixel_count == 0;
        }
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const RawByteEncodeParams params{
            .first_pixel = first_pixel,
            .pixel_count = pixel_count,
            .stride_lod = stride_lod,
            .level_w = level_w,
            .level_h = level_h,
            .res_scale = std::max(source.res_scale, 1u),
            .dst_byte_offset = dst_byte_offset,
            .format = format_idx,
            .is_tiled = source.is_tiled ? 1u : 0u,
        };
        compute.SetPipeline(pso);
        compute.SetTexture(tex0, 0);
        if (tex1) {
            compute.SetTexture(tex1, 1);
        }
        compute.SetBuffer(raw_buffer, 0, 0);
        compute.SetBytes(&params, sizeof(params), 1);

        const MTLSize tg = MTLSizeMake(64, 1, 1);
        const MTLSize grid = MTLSizeMake((pixel_count + 63u) / 64u, 1, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }

    std::unordered_map<PipelineCacheKey, id<MTLRenderPipelineState>, PipelineCacheKeyHash>
        render_pipelines;

    id<MTLTexture> temp_tex = nil;
    u32 temp_width = 0;
    u32 temp_height = 0;
    MTLPixelFormat temp_format = MTLPixelFormatInvalid;

    id<MTLTexture> a4k_x_grad = nil;
    id<MTLTexture> a4k_y_grad = nil;
    u32 a4k_width = 0;
    u32 a4k_height = 0;

    u64 msaa_inline_resolves = 0;
    u64 msaa_legacy_resolves = 0;
    u64 msaa_seed_passes = 0;
};

BlitHelper::BlitHelper(const Device& device_, Scheduler& scheduler_)
    : impl{std::make_unique<Impl>()}, device{device_}, scheduler{scheduler_} {
    @autoreleasepool {
        if (!device.IsValid()) {
            return;
        }
        id<MTLDevice> mtl_device = device.GetDevice();

        impl->blit_library =
            device.CompileShaderLibrary(HostShaders::METAL_BLIT_METAL, "metal_blit");
        impl->filter_library =
            device.CompileShaderLibrary(HostShaders::METAL_FILTER_METAL, "metal_filter");

        const auto make_sampler = [&](MTLSamplerMinMagFilter filter) {
            MTLSamplerDescriptor* desc = [[MTLSamplerDescriptor alloc] init];
            desc.minFilter = filter;
            desc.magFilter = filter;
            desc.mipFilter = MTLSamplerMipFilterNearest;
            desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
            desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
            return [mtl_device newSamplerStateWithDescriptor:desc];
        };
        impl->nearest_sampler = make_sampler(MTLSamplerMinMagFilterNearest);
        impl->linear_sampler = make_sampler(MTLSamplerMinMagFilterLinear);

        MTLDepthStencilDescriptor* depth_desc = [[MTLDepthStencilDescriptor alloc] init];
        depth_desc.depthCompareFunction = MTLCompareFunctionAlways;
        depth_desc.depthWriteEnabled = YES;
        impl->depth_write_state = [mtl_device newDepthStencilStateWithDescriptor:depth_desc];

        MTLDepthStencilDescriptor* depth_noop_desc = [[MTLDepthStencilDescriptor alloc] init];
        depth_noop_desc.depthCompareFunction = MTLCompareFunctionAlways;
        depth_noop_desc.depthWriteEnabled = NO;
        impl->depth_noop_state = [mtl_device newDepthStencilStateWithDescriptor:depth_noop_desc];

        MTLStencilDescriptor* stencil_replace = [[MTLStencilDescriptor alloc] init];
        stencil_replace.stencilCompareFunction = MTLCompareFunctionAlways;
        stencil_replace.stencilFailureOperation = MTLStencilOperationReplace;
        stencil_replace.depthFailureOperation = MTLStencilOperationReplace;
        stencil_replace.depthStencilPassOperation = MTLStencilOperationReplace;
        stencil_replace.readMask = 0xFF;
        stencil_replace.writeMask = 0xFF;

        MTLDepthStencilDescriptor* ds_desc = [[MTLDepthStencilDescriptor alloc] init];
        ds_desc.depthCompareFunction = MTLCompareFunctionAlways;
        ds_desc.depthWriteEnabled = YES;
        ds_desc.frontFaceStencil = stencil_replace;
        ds_desc.backFaceStencil = stencil_replace;
        impl->depth_stencil_write_state = [mtl_device newDepthStencilStateWithDescriptor:ds_desc];

        MTLDepthStencilDescriptor* s_desc = [[MTLDepthStencilDescriptor alloc] init];
        s_desc.depthCompareFunction = MTLCompareFunctionAlways;
        s_desc.depthWriteEnabled = NO;
        s_desc.frontFaceStencil = stencil_replace;
        s_desc.backFaceStencil = stencil_replace;
        impl->stencil_write_state = [mtl_device newDepthStencilStateWithDescriptor:s_desc];

        if (impl->blit_library) {
            const auto make_compute = [&](const char* name) {
                id<MTLFunction> fn = [impl->blit_library
                    newFunctionWithName:[NSString stringWithUTF8String:name]];
                if (!fn) {
                    LOG_ERROR(Render_Metal, "Missing blit compute kernel: {}", name);
                    return id<MTLComputePipelineState>(nil);
                }
                NSError* error = nil;
                id<MTLComputePipelineState> pso =
                    [mtl_device newComputePipelineStateWithFunction:fn error:&error];
                if (!pso) {
                    LOG_ERROR(Render_Metal, "Failed to create compute pipeline {}: {}", name,
                              error ? [[error localizedDescription] UTF8String] : "Unknown error");
                }
                return pso;
            };
            impl->d24s8_to_rgba8_pipeline = make_compute("d24s8_to_rgba8_cs");
            impl->depth16_to_buffer_pipeline = make_compute("depth16_to_buffer_cs");
            impl->depth24_to_buffer_pipeline = make_compute("depth24_to_buffer_cs");
            impl->depth24s8_to_buffer_pipeline = make_compute("depth24s8_to_buffer_cs");
            impl->color_rgba8_to_buffer_pipeline = make_compute("color_rgba8_to_buffer_cs");
            impl->color_rgb565_to_buffer_pipeline = make_compute("color_rgb565_to_buffer_cs");
            impl->color_rgb5a1_to_buffer_pipeline = make_compute("color_rgb5a1_to_buffer_cs");
            impl->color_rgba4_to_buffer_pipeline = make_compute("color_rgba4_to_buffer_cs");
            impl->encode_surface_to_raw_bytes_pipeline =
                make_compute("encode_surface_to_raw_bytes_cs");
            impl->encode_d24s8_to_raw_bytes_pipeline =
                make_compute("encode_d24s8_to_raw_bytes_cs");
            impl->decode_raw_bytes_to_surface_pipeline =
                make_compute("decode_raw_bytes_to_surface_cs");
            impl->decode_pica_to_rgba8_pipeline = make_compute("decode_pica_to_rgba8_cs");
            impl->etc1_repack_to_etc2_pipeline = make_compute("etc1_repack_to_etc2_cs");
            impl->etc1_decode_rgba8_pipeline = make_compute("etc1_decode_rgba8_cs");
            impl->unswizzle_16bit_pipeline = make_compute("unswizzle_16bit_cs");
            impl->unpack_d24_pipeline = make_compute("unpack_d24_cs");
            impl->unpack_d24s8_pipeline = make_compute("unpack_d24s8_cs");
        }
        PrewarmBasePipelines();
    }
}

BlitHelper::~BlitHelper() {
    if (impl) {
        if (impl->raw_bytes_scratch_buffer != nil) {
            device.RemoveResidencyAllocation(impl->raw_bytes_scratch_buffer, 0);
        }
        if (impl->temp_tex != nil) {
            device.RemoveResidencyAllocation(impl->temp_tex, 0);
        }
        if (impl->a4k_x_grad != nil) {
            device.RemoveResidencyAllocation(impl->a4k_x_grad, 0);
        }
        if (impl->a4k_y_grad != nil) {
            device.RemoveResidencyAllocation(impl->a4k_y_grad, 0);
        }
    }
}

BlitHelper::MSAAMetrics BlitHelper::GetMSAAMetrics() const noexcept {
    return MSAAMetrics{
        .inline_resolves = impl->msaa_inline_resolves,
        .legacy_resolves = impl->msaa_legacy_resolves,
        .seed_passes = impl->msaa_seed_passes,
    };
}

std::size_t BlitHelper::GetCachedRenderPipelineCount() const noexcept {
    return impl->render_pipelines.size();
}

void BlitHelper::PrewarmBasePipelines() {
    if (!device.IsValid()) {
        return;
    }
    const bool has_packed_16 = device.SupportsPacked16BitFormats();
    const std::array<MTLPixelFormat, 4> color_formats{
        MTLPixelFormatRGBA8Unorm,
        MTLPixelFormatB5G6R5Unorm,
        MTLPixelFormatA1BGR5Unorm,
        MTLPixelFormatABGR4Unorm,
    };
    for (const MTLPixelFormat fmt : color_formats) {
        if (fmt != MTLPixelFormatRGBA8Unorm && !has_packed_16) {
            continue;
        }
        GetOrCreateBlitPipeline("blit_fullscreen_vs", "blit_color_fs", fmt,
                                MTLPixelFormatInvalid, MTLPixelFormatInvalid, 1);
        GetOrCreateBlitPipeline("clear_vs", "clear_color_fs", fmt, MTLPixelFormatInvalid,
                                MTLPixelFormatInvalid, 1);
    }

    struct DepthPrewarmSpec {
        const char* blit_frag;
        MTLPixelFormat depth_fmt;
        MTLPixelFormat stencil_fmt;
    };
    const std::array<DepthPrewarmSpec, 3> depth_specs{{
        {"blit_depth_fs", MTLPixelFormatDepth16Unorm, MTLPixelFormatInvalid},
        {"blit_depth_fs", MTLPixelFormatDepth32Float, MTLPixelFormatInvalid},
        {"blit_depth_stencil_fs", MTLPixelFormatDepth32Float_Stencil8,
         MTLPixelFormatDepth32Float_Stencil8},
    }};
    for (const auto& spec : depth_specs) {
        GetOrCreateBlitPipeline("blit_fullscreen_vs", spec.blit_frag, MTLPixelFormatInvalid,
                                spec.depth_fmt, spec.stencil_fmt, 1);
        GetOrCreateBlitPipeline("clear_vs", "clear_depth_fs", MTLPixelFormatInvalid,
                                spec.depth_fmt, spec.stencil_fmt, 1);
    }

    switch (Settings::values.texture_filter.GetValue()) {
    case Settings::TextureFilter::Bicubic:
        GetOrCreateFilterPipeline("filter_bicubic_fs", MTLPixelFormatRGBA8Unorm, 1);
        break;
    case Settings::TextureFilter::ScaleForce:
        GetOrCreateFilterPipeline("filter_scale_force_fs", MTLPixelFormatRGBA8Unorm, 1);
        break;
    case Settings::TextureFilter::xBRZ:
        GetOrCreateFilterPipeline("filter_xbrz_fs", MTLPixelFormatRGBA8Unorm, 1);
        break;
    case Settings::TextureFilter::MMPX:
        GetOrCreateFilterPipeline("filter_mmpx_fs", MTLPixelFormatRGBA8Unorm, 1);
        break;
    case Settings::TextureFilter::Anime4K:
        GetOrCreateFilterPipeline("anime4k_x_gradient_fs", MTLPixelFormatRG16Float, 1);
        GetOrCreateFilterPipeline("anime4k_y_gradient_fs", MTLPixelFormatR16Float, 1);
        GetOrCreateFilterPipeline("anime4k_refine_fs", MTLPixelFormatRGBA8Unorm, 1);
        break;
    case Settings::TextureFilter::NoFilter:
    default:
        break;
    }
}

id<MTLRenderPipelineState> BlitHelper::GetOrCreateBlitPipeline(const char* vert_name,
                                                               const char* frag_name,
                                                               MTLPixelFormat color_fmt,
                                                               MTLPixelFormat depth_fmt,
                                                               MTLPixelFormat stencil_fmt,
                                                               u32 sample_count,
                                                               bool disable_color_write) {
    const PipelineCacheKey key{
        .vert_name = vert_name,
        .frag_name = frag_name,
        .color_fmt = static_cast<u32>(color_fmt),
        .depth_fmt = static_cast<u32>(depth_fmt),
        .stencil_fmt = static_cast<u32>(stencil_fmt),
        .sample_count = std::max(sample_count, 1u),
        .disable_color_write = disable_color_write,
    };
    if (auto it = impl->render_pipelines.find(key); it != impl->render_pipelines.end()) {
        return it->second;
    }

    @autoreleasepool {
        if (!impl->blit_library) {
            return nil;
        }
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = [NSString stringWithFormat:@"Blit_%s_%s", vert_name, frag_name];
        desc.vertexFunction = [impl->blit_library
            newFunctionWithName:[NSString stringWithUTF8String:vert_name]];
        desc.fragmentFunction = [impl->blit_library
            newFunctionWithName:[NSString stringWithUTF8String:frag_name]];
        desc.colorAttachments[0].pixelFormat = color_fmt;
        if (color_fmt != MTLPixelFormatInvalid && disable_color_write) {
            desc.colorAttachments[0].writeMask = MTLColorWriteMaskNone;
        }
        desc.depthAttachmentPixelFormat = depth_fmt;
        desc.stencilAttachmentPixelFormat = stencil_fmt;
        desc.rasterSampleCount = std::max(sample_count, 1u);

        NSError* error = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&error];
        if (!pso) {
            LOG_ERROR(Render_Metal, "Failed to create blit pipeline ({} / {}): {}", vert_name,
                      frag_name,
                      error ? [[error localizedDescription] UTF8String] : "Unknown error");
            return nil;
        }
        impl->render_pipelines.emplace(key, pso);
        return pso;
    }
}

id<MTLRenderPipelineState> BlitHelper::GetOrCreateFilterPipeline(const char* frag_name,
                                                                 MTLPixelFormat dst_format,
                                                                 u32 sample_count) {
    const PipelineCacheKey key{
        .vert_name = "filter_fullscreen_vs",
        .frag_name = frag_name,
        .color_fmt = static_cast<u32>(dst_format),
        .depth_fmt = static_cast<u32>(MTLPixelFormatInvalid),
        .stencil_fmt = static_cast<u32>(MTLPixelFormatInvalid),
        .sample_count = std::max(sample_count, 1u),
    };
    if (auto it = impl->render_pipelines.find(key); it != impl->render_pipelines.end()) {
        return it->second;
    }

    @autoreleasepool {
        if (!impl->filter_library) {
            return nil;
        }
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = [NSString stringWithFormat:@"Filter_%s", frag_name];
        desc.vertexFunction = [impl->filter_library newFunctionWithName:@"filter_fullscreen_vs"];
        desc.fragmentFunction = [impl->filter_library
            newFunctionWithName:[NSString stringWithUTF8String:frag_name]];
        desc.colorAttachments[0].pixelFormat = dst_format;
        desc.rasterSampleCount = std::max(sample_count, 1u);

        NSError* error = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&error];
        if (!pso) {
            LOG_ERROR(Render_Metal, "Failed to create filter pipeline {}: {}", frag_name,
                      error ? [[error localizedDescription] UTF8String] : "Unknown error");
            return nil;
        }
        impl->render_pipelines.emplace(key, pso);
        return pso;
    }
}

void BlitHelper::EnsureTempTexture(u32 width, u32 height, MTLPixelFormat format) {
    @autoreleasepool {
        if (impl->temp_tex && impl->temp_width == width && impl->temp_height == height &&
            impl->temp_format == format) {
            return;
        }
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:format
                                                               width:std::max(width, 1u)
                                                              height:std::max(height, 1u)
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        if (impl->temp_tex != nil) {
            device.RemoveResidencyAllocation(impl->temp_tex, scheduler.CurrentTick());
        }
        impl->temp_tex = [device.GetDevice() newTextureWithDescriptor:desc];
        impl->temp_tex.label = @"MetalBlitTemp";
        device.AddResidencyAllocation(impl->temp_tex);
        impl->temp_width = width;
        impl->temp_height = height;
        impl->temp_format = format;
    }
}

void BlitHelper::EnsureAnime4KTextures(u32 width, u32 height) {
    @autoreleasepool {
        if (impl->a4k_x_grad && impl->a4k_y_grad && impl->a4k_width == width &&
            impl->a4k_height == height) {
            return;
        }
        if (impl->a4k_x_grad != nil) {
            device.RemoveResidencyAllocation(impl->a4k_x_grad, scheduler.CurrentTick());
        }
        if (impl->a4k_y_grad != nil) {
            device.RemoveResidencyAllocation(impl->a4k_y_grad, scheduler.CurrentTick());
        }
        const auto create = [&](MTLPixelFormat fmt, NSString* label) {
            MTLTextureDescriptor* desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                   width:std::max(width, 1u)
                                                                  height:std::max(height, 1u)
                                                               mipmapped:NO];
            desc.storageMode = MTLStorageModePrivate;
            desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
            id<MTLTexture> tex = [device.GetDevice() newTextureWithDescriptor:desc];
            tex.label = label;
            device.AddResidencyAllocation(tex);
            return tex;
        };
        impl->a4k_x_grad = create(MTLPixelFormatRG16Float, @"MetalAnime4KXGrad");
        impl->a4k_y_grad = create(MTLPixelFormatR16Float, @"MetalAnime4KYGrad");
        impl->a4k_width = width;
        impl->a4k_height = height;
    }
}

bool BlitHelper::RunFilterPass(const char* frag_name, id<MTLTexture> src_tex, id<MTLTexture> dst_tex,
                               u32 dst_level, u32 dst_layer, Common::Rectangle<u32> src_rect,
                               Common::Rectangle<u32> dst_rect, float scale, bool linear,
                               id<MTLTexture> extra_tex) {
    @autoreleasepool {
        id<MTLRenderPipelineState> pso = GetOrCreateFilterPipeline(
            frag_name, dst_tex.pixelFormat, static_cast<u32>(dst_tex.sampleCount));
        if (!pso) {
            return false;
        }

        const u32 src_w = std::max<u32>(static_cast<u32>(src_tex.width), 1u);
        const u32 src_h = std::max<u32>(static_cast<u32>(src_tex.height), 1u);
        const SignedBlitCoords coords = ComputeBlitCoords(src_rect, src_w, src_h, dst_rect);
        const u32 dst_lw = std::max<u32>(static_cast<u32>(dst_tex.width) >> dst_level, 1u);
        const u32 dst_lh = std::max<u32>(static_cast<u32>(dst_tex.height) >> dst_level, 1u);
        const MTLScissorRect scissor = MakeClampedScissor(
            coords.dst_x, coords.dst_y, coords.dst_w, coords.dst_h, dst_lw, dst_lh);
        if (scissor.width == 0 || scissor.height == 0) {
            return true;
        }

        const FilterUniforms uniforms{
            .tex_scale = coords.tex_scale,
            .tex_offset = coords.tex_offset,
            .scale = scale,
        };

        const RenderPassKey key{
            .color =
                {
                    .texture = (__bridge const void*)dst_tex,
                    .level = dst_level,
                    .slice = dst_layer,
                },
        };
        BlitRenderEnc enc = BeginOrReuseRenderPass(
            scheduler, key, true, [&](MTLRenderPassDescriptor* pass) {
                ConfigureColorLoadAttachment(pass, dst_tex, dst_level, dst_layer);
            });
        if (!enc) {
            return false;
        }

        [enc.encoder setViewport:MTLViewport{static_cast<double>(coords.dst_x),
                                             static_cast<double>(coords.dst_y),
                                             static_cast<double>(coords.dst_w),
                                             static_cast<double>(coords.dst_h), 0.0, 1.0}];
        [enc.encoder setScissorRect:scissor];
        [enc.encoder setRenderPipelineState:pso];
        BindBlitRenderArgs(scheduler, enc, &uniforms, sizeof(uniforms), &uniforms, sizeof(uniforms),
                           src_tex, extra_tex, linear ? impl->linear_sampler : impl->nearest_sampler);
        [enc.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.InvalidateRenderEncoderState();
        return true;
    }
}

bool BlitHelper::Filter(Surface& surface, const VideoCore::TextureBlit& blit) {
    const auto filter = Settings::values.texture_filter.GetValue();
    if (filter == Settings::TextureFilter::NoFilter ||
        surface.type == VideoCore::SurfaceType::Depth ||
        surface.type == VideoCore::SurfaceType::DepthStencil || surface.res_scale == 1) {
        return false;
    }

    @autoreleasepool {
        id<MTLTexture> src_view =
            CreateSliceView(surface.Handle(0), blit.src_level, blit.src_layer);
        id<MTLTexture> dst_tex = surface.Handle(1);
        if (!src_view || !dst_tex) {
            return false;
        }

        switch (filter) {
        case Settings::TextureFilter::Bicubic:
            return RunFilterPass("filter_bicubic_fs", src_view, dst_tex, blit.dst_level,
                                 blit.dst_layer, blit.src_rect, blit.dst_rect,
                                 static_cast<f32>(surface.res_scale), true);
        case Settings::TextureFilter::ScaleForce:
            return RunFilterPass("filter_scale_force_fs", src_view, dst_tex, blit.dst_level,
                                 blit.dst_layer, blit.src_rect, blit.dst_rect,
                                 static_cast<f32>(surface.res_scale), true);
        case Settings::TextureFilter::xBRZ:
            return RunFilterPass("filter_xbrz_fs", src_view, dst_tex, blit.dst_level,
                                 blit.dst_layer, blit.src_rect, blit.dst_rect,
                                 static_cast<f32>(surface.res_scale), false);
        case Settings::TextureFilter::MMPX:
            return RunFilterPass("filter_mmpx_fs", src_view, dst_tex, blit.dst_level,
                                 blit.dst_layer, blit.src_rect, blit.dst_rect,
                                 static_cast<f32>(surface.res_scale), false);
        case Settings::TextureFilter::Anime4K: {
            const u32 w = std::max<u32>(blit.dst_rect.GetWidth(), 1u);
            const u32 h = std::max<u32>(blit.dst_rect.GetHeight(), 1u);
            EnsureTempTexture(w, h, dst_tex.pixelFormat);
            EnsureAnime4KTextures(w, h);
            const Common::Rectangle<u32> full_dst{0, h, w, 0};

            // 1. Bilinear upscale source rect into temp_tex.
            if (!BlitTextureRaw(src_view, impl->temp_tex, 0, 0, 0, 0, blit.src_rect, full_dst,
                                impl->temp_tex.pixelFormat, 1, true)) {
                return false;
            }
            // 2. X gradient -> a4k_x_grad
            if (!RunFilterPass("anime4k_x_gradient_fs", impl->temp_tex, impl->a4k_x_grad, 0, 0,
                               full_dst, full_dst, 1.0f, true)) {
                return false;
            }
            // 3. Y gradient -> a4k_y_grad
            if (!RunFilterPass("anime4k_y_gradient_fs", impl->a4k_x_grad, impl->a4k_y_grad, 0, 0,
                               full_dst, full_dst, 1.0f, true)) {
                return false;
            }
            // 4. Refine (temp_tex + a4k_y_grad) -> dst_tex
            return RunFilterPass("anime4k_refine_fs", impl->temp_tex, dst_tex, blit.dst_level,
                                 blit.dst_layer, full_dst, blit.dst_rect,
                                 static_cast<f32>(surface.res_scale), true, impl->a4k_y_grad);
        }
        default:
            return false;
        }
    }
}

bool BlitHelper::BlitTextureRaw(id<MTLTexture> src_tex, id<MTLTexture> dst_tex, u32 src_level,
                                u32 src_layer, u32 dst_level, u32 dst_layer,
                                Common::Rectangle<u32> src_rect, Common::Rectangle<u32> dst_rect,
                                MTLPixelFormat dst_format, u32 dst_samples, bool linear) {
    @autoreleasepool {
        id<MTLTexture> src_view = CreateSliceView(src_tex, src_level, src_layer);
        if (!src_view || !dst_tex) {
            return false;
        }

        id<MTLRenderPipelineState> pso =
            GetOrCreateBlitPipeline("blit_fullscreen_vs", "blit_color_fs", dst_format,
                                    MTLPixelFormatInvalid, MTLPixelFormatInvalid, dst_samples);
        if (!pso) {
            return false;
        }

        const u32 src_w = std::max<u32>(static_cast<u32>(src_view.width), 1u);
        const u32 src_h = std::max<u32>(static_cast<u32>(src_view.height), 1u);
        const SignedBlitCoords coords = ComputeBlitCoords(src_rect, src_w, src_h, dst_rect);
        const u32 dst_lw = std::max<u32>(static_cast<u32>(dst_tex.width) >> dst_level, 1u);
        const u32 dst_lh = std::max<u32>(static_cast<u32>(dst_tex.height) >> dst_level, 1u);
        const MTLScissorRect scissor = MakeClampedScissor(
            coords.dst_x, coords.dst_y, coords.dst_w, coords.dst_h, dst_lw, dst_lh);
        if (scissor.width == 0 || scissor.height == 0) {
            return true;
        }

        const BlitQuadParams params{
            .tex_scale = coords.tex_scale,
            .tex_offset = coords.tex_offset,
        };

        const RenderPassKey key{
            .color =
                {
                    .texture = (__bridge const void*)dst_tex,
                    .level = dst_level,
                    .slice = dst_layer,
                },
        };

        BlitRenderEnc enc = BeginOrReuseRenderPass(
            scheduler, key, true, [&](MTLRenderPassDescriptor* pass) {
                ConfigureColorLoadAttachment(pass, dst_tex, dst_level, dst_layer);
            });
        if (!enc) {
            return false;
        }

        [enc.encoder setViewport:MTLViewport{static_cast<double>(coords.dst_x),
                                             static_cast<double>(coords.dst_y),
                                             static_cast<double>(coords.dst_w),
                                             static_cast<double>(coords.dst_h), 0.0, 1.0}];
        [enc.encoder setScissorRect:scissor];
        [enc.encoder setRenderPipelineState:pso];
        BindBlitRenderArgs(scheduler, enc, &params, sizeof(params), nullptr, 0, src_view, nil,
                           linear ? impl->linear_sampler : impl->nearest_sampler);
        [enc.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.InvalidateRenderEncoderState();
        return true;
    }
}

bool BlitHelper::BlitColor(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit,
                           bool src_use_msaa, bool dst_use_msaa) {
    if (dst_use_msaa && dest.IsMSAAMemoryless()) {
        dst_use_msaa = false;
    }
    if (src_use_msaa && source.IsMSAAMemoryless()) {
        src_use_msaa = false;
    }
    if (source.sample_count > 1 && !src_use_msaa && (&source != &dest || !dst_use_msaa)) {
        ResolveTexture(source, blit.src_level, blit.src_layer);
    }

    const u32 src_idx = src_use_msaa ? 3u : (source.res_scale > 1 ? 1u : 0u);
    const u32 dst_idx = dst_use_msaa ? 3u : (dest.res_scale > 1 ? 1u : 0u);
    id<MTLTexture> src_tex = source.Handle(src_idx);
    id<MTLTexture> dst_tex = dest.Handle(dst_idx);
    if (!src_tex || !dst_tex) {
        return false;
    }

    // Never bilinear-filter when blitting PICA framebuffers / shadow maps.
    return BlitTextureRaw(src_tex, dst_tex, blit.src_level, blit.src_layer, blit.dst_level,
                          blit.dst_layer, blit.src_rect, blit.dst_rect, dst_tex.pixelFormat,
                          static_cast<u32>(dst_tex.sampleCount), false);
}

bool BlitHelper::BlitDepthStencilRaw(id<MTLTexture> src_tex, id<MTLTexture> src_stencil_tex,
                                     id<MTLTexture> dst_tex, u32 src_level, u32 src_layer,
                                     u32 dst_level, u32 dst_layer,
                                     Common::Rectangle<u32> src_rect,
                                     Common::Rectangle<u32> dst_rect, bool has_stencil) {
    @autoreleasepool {
        if (!src_tex || !dst_tex) {
            return false;
        }

        const MTLPixelFormat dst_fmt = dst_tex.pixelFormat;
        const MTLPixelFormat stencil_fmt = has_stencil ? dst_fmt : MTLPixelFormatInvalid;
        const char* frag_name = has_stencil ? "blit_depth_stencil_fs" : "blit_depth_fs";

        id<MTLTexture> src_depth_view = CreateSliceView(src_tex, src_level, src_layer);
        id<MTLTexture> src_stencil_view =
            has_stencil ? CreateSliceView(src_stencil_tex, src_level, src_layer) : nil;
        if (!src_depth_view || (has_stencil && !src_stencil_view)) {
            return false;
        }

        id<MTLRenderPipelineState> pso =
            GetOrCreateBlitPipeline("blit_fullscreen_vs", frag_name, MTLPixelFormatInvalid, dst_fmt,
                                    stencil_fmt, static_cast<u32>(dst_tex.sampleCount));
        if (!pso) {
            return false;
        }

        const u32 src_w = std::max<u32>(static_cast<u32>(src_depth_view.width), 1u);
        const u32 src_h = std::max<u32>(static_cast<u32>(src_depth_view.height), 1u);
        const SignedBlitCoords coords = ComputeBlitCoords(src_rect, src_w, src_h, dst_rect);
        const u32 dst_lw = std::max<u32>(static_cast<u32>(dst_tex.width) >> dst_level, 1u);
        const u32 dst_lh = std::max<u32>(static_cast<u32>(dst_tex.height) >> dst_level, 1u);
        const MTLScissorRect scissor = MakeClampedScissor(
            coords.dst_x, coords.dst_y, coords.dst_w, coords.dst_h, dst_lw, dst_lh);
        if (scissor.width == 0 || scissor.height == 0) {
            return true;
        }

        const BlitQuadParams params{
            .tex_scale = coords.tex_scale,
            .tex_offset = coords.tex_offset,
        };

        RenderPassKey key{
            .depth =
                {
                    .texture = (__bridge const void*)dst_tex,
                    .level = dst_level,
                    .slice = dst_layer,
                },
        };
        if (has_stencil) {
            key.stencil = key.depth;
        }

        BlitRenderEnc enc = BeginOrReuseRenderPass(
            scheduler, key, true, [&](MTLRenderPassDescriptor* pass) {
                pass.depthAttachment.texture = dst_tex;
                pass.depthAttachment.level = dst_level;
                pass.depthAttachment.slice = dst_layer;
                pass.depthAttachment.loadAction = MTLLoadActionLoad;
                pass.depthAttachment.storeAction = MTLStoreActionStore;
                if (has_stencil) {
                    pass.stencilAttachment.texture = dst_tex;
                    pass.stencilAttachment.level = dst_level;
                    pass.stencilAttachment.slice = dst_layer;
                    pass.stencilAttachment.loadAction = MTLLoadActionLoad;
                    pass.stencilAttachment.storeAction = MTLStoreActionStore;
                }
            });
        if (!enc) {
            return false;
        }

        [enc.encoder setViewport:MTLViewport{static_cast<double>(coords.dst_x),
                                             static_cast<double>(coords.dst_y),
                                             static_cast<double>(coords.dst_w),
                                             static_cast<double>(coords.dst_h), 0.0, 1.0}];
        [enc.encoder setScissorRect:scissor];
        [enc.encoder setRenderPipelineState:pso];
        [enc.encoder setDepthStencilState:(has_stencil ? impl->depth_stencil_write_state
                                                       : impl->depth_write_state)];
        BindBlitRenderArgs(scheduler, enc, &params, sizeof(params), nullptr, 0, src_depth_view,
                           has_stencil ? src_stencil_view : nil, impl->nearest_sampler);
        [enc.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.InvalidateRenderEncoderState();
        return true;
    }
}

bool BlitHelper::BlitDepthStencil(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    if (source.sample_count > 1) {
        ResolveTexture(source, blit.src_level, blit.src_layer);
    }

    const u32 src_idx = source.res_scale > 1 ? 1u : 0u;
    const u32 dst_idx = dest.res_scale > 1 ? 1u : 0u;
    const bool has_stencil = source.traits.is_stencil && dest.traits.is_stencil;
    return BlitDepthStencilRaw(source.Handle(src_idx),
                               has_stencil ? source.StencilView(src_idx) : nil,
                               dest.Handle(dst_idx), blit.src_level, blit.src_layer,
                               blit.dst_level, blit.dst_layer, blit.src_rect, blit.dst_rect,
                               has_stencil);
}

bool BlitHelper::ConvertD24S8ToRGBA8(Surface& source, Surface& dest,
                                     const VideoCore::TextureCopy& copy) {
    @autoreleasepool {
        if (!source.traits.is_stencil || !dest.Handle()) {
            return false;
        }

        if (source.sample_count > 1 && dest.sample_count == source.sample_count) {
            id<MTLTexture> src_depth = source.Handle(3);
            id<MTLTexture> src_stencil = source.StencilView(3);
            id<MTLTexture> dst_tex = dest.Handle(3);
            id<MTLTexture> dst_resolve = dest.Handle(1);
            const bool dst_memoryless = dest.IsMSAAMemoryless();
            if (!src_depth || !src_stencil || !dst_tex) {
                return false;
            }

            id<MTLRenderPipelineState> pso = GetOrCreateBlitPipeline(
                "blit_fullscreen_vs", "d24s8_to_rgba8_ms_fs", dst_tex.pixelFormat,
                MTLPixelFormatInvalid, MTLPixelFormatInvalid, source.sample_count);
            if (!pso) {
                return false;
            }

            const BlitQuadParams params{
                .tex_scale = {1.0f, 1.0f},
                .tex_offset = {0.0f, 0.0f},
                .src_offset = {static_cast<s32>(copy.src_offset.x),
                               static_cast<s32>(copy.src_offset.y)},
                .dst_offset = {static_cast<s32>(copy.dst_offset.x),
                               static_cast<s32>(copy.dst_offset.y)},
                .extent = {copy.extent.width, copy.extent.height},
            };

            const RenderPassKey key{
                .color =
                    {
                        .texture = (__bridge const void*)dst_tex,
                        .resolve_texture =
                            dst_memoryless ? (__bridge const void*)dst_resolve : nullptr,
                        .level = copy.dst_level,
                        .slice = copy.dst_layer,
                    },
            };

            const u32 dst_w = std::max<u32>(static_cast<u32>(dst_tex.width) >> copy.dst_level, 1u);
            const u32 dst_h =
                std::max<u32>(static_cast<u32>(dst_tex.height) >> copy.dst_level, 1u);
            const bool covers_full = copy.dst_offset.x == 0 && copy.dst_offset.y == 0 &&
                                     copy.extent.width >= dst_w && copy.extent.height >= dst_h;
            bool need_seed = false;
            BlitRenderEnc enc = BeginOrReuseRenderPass(
                scheduler, key, true, [&](MTLRenderPassDescriptor* pass) {
                    pass.colorAttachments[0].texture = dst_tex;
                    pass.colorAttachments[0].level = copy.dst_level;
                    pass.colorAttachments[0].slice = copy.dst_layer;
                    if (dst_memoryless) {
                        pass.colorAttachments[0].resolveTexture = dst_resolve;
                        pass.colorAttachments[0].resolveLevel = copy.dst_level;
                        pass.colorAttachments[0].resolveSlice = copy.dst_layer;
                        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                        pass.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
                        need_seed = !covers_full && (dst_resolve != nil);
                    } else {
                        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    }
                });
            if (!enc) {
                return false;
            }
            if (need_seed) {
                if (enc.is_mtl4) {
                    if (@available(macOS 26.0, *)) {
                        SeedAttachmentFromResolvedMTL4(
                            (id<MTL4RenderCommandEncoder>)enc.encoder, dst_resolve, copy.dst_level,
                            false, dst_tex.pixelFormat, MTLPixelFormatInvalid,
                            MTLPixelFormatInvalid, source.sample_count, dst_w, dst_h);
                    }
                } else {
                    SeedAttachmentFromResolved((id<MTLRenderCommandEncoder>)enc.encoder,
                                               dst_resolve, copy.dst_level, false,
                                               dst_tex.pixelFormat, MTLPixelFormatInvalid,
                                               MTLPixelFormatInvalid, source.sample_count, dst_w,
                                               dst_h);
                }
            }
            dest.SetMSAANeedsResolve(!dst_memoryless);

            [enc.encoder setViewport:MTLViewport{static_cast<double>(copy.dst_offset.x),
                                                 static_cast<double>(copy.dst_offset.y),
                                                 static_cast<double>(copy.extent.width),
                                                 static_cast<double>(copy.extent.height), 0.0, 1.0}];
            [enc.encoder setScissorRect:MTLScissorRect{copy.dst_offset.x, copy.dst_offset.y,
                                                       copy.extent.width, copy.extent.height}];
            [enc.encoder setRenderPipelineState:pso];
            BindBlitRenderArgs(scheduler, enc, &params, sizeof(params), &params, sizeof(params),
                               src_depth, src_stencil, nil);
            [enc.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            scheduler.InvalidateRenderEncoderState();
            return true;
        }

        if (source.sample_count > 1) {
            ResolveTexture(source, copy.src_level, copy.src_layer);
        }

        id<MTLTexture> depth_view =
            CreateSliceView(source.Handle(1), copy.src_level, copy.src_layer);
        id<MTLTexture> stencil_view =
            CreateSliceView(source.StencilView(1), copy.src_level, copy.src_layer);
        id<MTLTexture> dst_view = CreateSliceView(dest.Handle(1), copy.dst_level, copy.dst_layer);
        if (!depth_view || !stencil_view || !dst_view || !impl->d24s8_to_rgba8_pipeline) {
            return false;
        }

        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }

        const ComputeCopyParams params{
            .src_offset = {static_cast<s32>(copy.src_offset.x),
                           static_cast<s32>(copy.src_offset.y)},
            .dst_offset = {static_cast<s32>(copy.dst_offset.x),
                           static_cast<s32>(copy.dst_offset.y)},
            .extent = {copy.extent.width, copy.extent.height},
        };

        compute.SetPipeline(impl->d24s8_to_rgba8_pipeline);
        compute.SetTexture(depth_view, 0);
        compute.SetTexture(stencil_view, 1);
        compute.SetTexture(dst_view, 2);
        compute.SetBytes(&params, sizeof(params), 0);

        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((copy.extent.width + 7) / 8, (copy.extent.height + 7) / 8, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::ReinterpretColor16(Surface& source, Surface& dest,
                                    const VideoCore::TextureCopy& copy) {
    const s32 src_fmt = ToColor16Index(source.pixel_format);
    const s32 dst_fmt = ToColor16Index(dest.pixel_format);
    if (src_fmt < 0 || dst_fmt < 0) {
        return false;
    }

    @autoreleasepool {
        if (source.sample_count > 1) {
            ResolveTexture(source, copy.src_level, copy.src_layer);
        }

        id<MTLTexture> src_view = CreateSliceView(source.Handle(1), copy.src_level, copy.src_layer);
        id<MTLTexture> dst_tex = dest.Handle(1);
        if (!src_view || !dst_tex) {
            return false;
        }

        id<MTLRenderPipelineState> pso = GetOrCreateBlitPipeline(
            "blit_fullscreen_vs", "color16_reinterpret_fs", dst_tex.pixelFormat,
            MTLPixelFormatInvalid, MTLPixelFormatInvalid, static_cast<u32>(dst_tex.sampleCount));
        if (!pso) {
            return false;
        }

        const u32 src_w = std::max<u32>(static_cast<u32>(src_view.width), 1u);
        const u32 src_h = std::max<u32>(static_cast<u32>(src_view.height), 1u);
        const BlitQuadParams params{
            .tex_scale = {static_cast<f32>(copy.extent.width) / src_w,
                          static_cast<f32>(copy.extent.height) / src_h},
            .tex_offset = {static_cast<f32>(copy.src_offset.x) / src_w,
                           static_cast<f32>(copy.src_offset.y) / src_h},
            .src_fmt = src_fmt,
            .dst_fmt = dst_fmt,
        };

        const RenderPassKey key{
            .color =
                {
                    .texture = (__bridge const void*)dst_tex,
                    .level = copy.dst_level,
                    .slice = copy.dst_layer,
                },
        };

        BlitRenderEnc enc = BeginOrReuseRenderPass(
            scheduler, key, true, [&](MTLRenderPassDescriptor* pass) {
                ConfigureColorLoadAttachment(pass, dst_tex, copy.dst_level, copy.dst_layer);
            });
        if (!enc) {
            return false;
        }

        [enc.encoder setViewport:MTLViewport{static_cast<double>(copy.dst_offset.x),
                                             static_cast<double>(copy.dst_offset.y),
                                             static_cast<double>(copy.extent.width),
                                             static_cast<double>(copy.extent.height), 0.0, 1.0}];
        [enc.encoder setScissorRect:MTLScissorRect{copy.dst_offset.x, copy.dst_offset.y,
                                                   copy.extent.width, copy.extent.height}];
        [enc.encoder setRenderPipelineState:pso];
        BindBlitRenderArgs(scheduler, enc, &params, sizeof(params), &params, sizeof(params),
                           src_view, nil, nil);
        [enc.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.InvalidateRenderEncoderState();
        return true;
    }
}

bool BlitHelper::SeedAttachmentFromResolved(id<MTLRenderCommandEncoder> encoder,
                                            id<MTLTexture> resolved_src, u32 src_level,
                                            bool is_depth, MTLPixelFormat color_fmt,
                                            MTLPixelFormat depth_fmt, MTLPixelFormat stencil_fmt,
                                            u32 sample_count, u32 width, u32 height) {
    if (!encoder || !resolved_src || width == 0 || height == 0) {
        return false;
    }
    @autoreleasepool {
        const char* frag_name = is_depth ? "blit_depth_fs" : "blit_color_fs";
        const bool disable_color_write = is_depth && (color_fmt != MTLPixelFormatInvalid);
        id<MTLRenderPipelineState> pso = GetOrCreateBlitPipeline(
            "blit_fullscreen_vs", frag_name, color_fmt, depth_fmt, stencil_fmt, sample_count,
            disable_color_write);
        if (!pso) {
            return false;
        }

        id<MTLTexture> src_view = CreateSliceView(resolved_src, src_level, 0);
        if (!src_view) {
            return false;
        }

        const BlitQuadParams params{
            .tex_scale = {1.0f, 1.0f},
            .tex_offset = {0.0f, 0.0f},
        };
        [encoder setViewport:MTLViewport{0.0, 0.0, static_cast<double>(width),
                                         static_cast<double>(height), 0.0, 1.0}];
        [encoder setScissorRect:MTLScissorRect{0, 0, width, height}];
        [encoder setRenderPipelineState:pso];
        if (is_depth) {
            [encoder setDepthStencilState:impl->depth_write_state];
        } else if (depth_fmt != MTLPixelFormatInvalid) {
            [encoder setDepthStencilState:impl->depth_noop_state];
        }
        [encoder setVertexBytes:&params length:sizeof(params) atIndex:0];
        [encoder setFragmentTexture:src_view atIndex:0];
        [encoder setFragmentSamplerState:impl->nearest_sampler atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.InvalidateRenderEncoderState();
        ++impl->msaa_seed_passes;
        return true;
    }
}

bool BlitHelper::SeedAttachmentFromResolvedMTL4(id<MTL4RenderCommandEncoder> encoder,
                                                id<MTLTexture> resolved_src, u32 src_level,
                                                bool is_depth, MTLPixelFormat color_fmt,
                                                MTLPixelFormat depth_fmt,
                                                MTLPixelFormat stencil_fmt, u32 sample_count,
                                                u32 width, u32 height) {
    if (@available(macOS 26.0, *)) {
        if (!encoder || !resolved_src || width == 0 || height == 0) {
            return false;
        }
        @autoreleasepool {
            const char* frag_name = is_depth ? "blit_depth_fs" : "blit_color_fs";
            const bool disable_color_write = is_depth && (color_fmt != MTLPixelFormatInvalid);
            id<MTLRenderPipelineState> pso = GetOrCreateBlitPipeline(
                "blit_fullscreen_vs", frag_name, color_fmt, depth_fmt, stencil_fmt, sample_count,
                disable_color_write);
            if (!pso) {
                return false;
            }
            id<MTLTexture> src_view = CreateSliceView(resolved_src, src_level, 0);
            if (!src_view) {
                return false;
            }
            id<MTL4ArgumentTable> vs_tbl = scheduler.GetMetal4VertexArgTable();
            id<MTL4ArgumentTable> fs_tbl = scheduler.GetMetal4FragArgTable();
            const BlitQuadParams params{
                .tex_scale = {1.0f, 1.0f},
                .tex_offset = {0.0f, 0.0f},
            };
            const MTLGPUAddress params_addr =
                scheduler.WriteMetal4InlineBytes(&params, sizeof(params));
            if (!vs_tbl || !fs_tbl || params_addr == 0) {
                return false;
            }
            [encoder setViewport:MTLViewport{0.0, 0.0, static_cast<double>(width),
                                             static_cast<double>(height), 0.0, 1.0}];
            [encoder setScissorRect:MTLScissorRect{0, 0, width, height}];
            [encoder setRenderPipelineState:pso];
            if (is_depth) {
                [encoder setDepthStencilState:impl->depth_write_state];
            } else if (depth_fmt != MTLPixelFormatInvalid) {
                [encoder setDepthStencilState:impl->depth_noop_state];
            }
            [vs_tbl setAddress:params_addr atIndex:0];
            [fs_tbl setTexture:src_view.gpuResourceID atIndex:0];
            [fs_tbl setSamplerState:impl->nearest_sampler.gpuResourceID atIndex:0];
            [encoder setArgumentTable:vs_tbl atStages:MTLRenderStageVertex];
            [encoder setArgumentTable:fs_tbl atStages:MTLRenderStageFragment];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            scheduler.InvalidateRenderEncoderState();
            ++impl->msaa_seed_passes;
            return true;
        }
    }
    return false;
}

void BlitHelper::ClearSubRect(Surface& surface, const VideoCore::TextureClear& clear,
                              bool use_msaa) {
    @autoreleasepool {
        const bool is_msaa_target = use_msaa && surface.sample_count > 1;
        const bool is_memoryless = is_msaa_target && surface.IsMSAAMemoryless();
        id<MTLTexture> target =
            surface.Handle(is_msaa_target ? 3u : (surface.res_scale > 1 ? 1u : 0u));
        id<MTLTexture> resolve_tex = is_msaa_target ? surface.Handle(1) : nil;
        if (!target) {
            return;
        }

        const u32 level_w = std::max<u32>(static_cast<u32>(target.width) >> clear.texture_level, 1u);
        const u32 level_h =
            std::max<u32>(static_cast<u32>(target.height) >> clear.texture_level, 1u);
        const auto& rect = clear.texture_rect;
        const bool is_full = rect.left == 0 && rect.bottom == 0 && rect.GetWidth() >= level_w &&
                             rect.GetHeight() >= level_h;

        const bool is_depth = surface.type == VideoCore::SurfaceType::Depth ||
                              surface.type == VideoCore::SurfaceType::DepthStencil;
        const bool has_stencil = surface.type == VideoCore::SurfaceType::DepthStencil;

        if (is_full) {
            MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
            RenderPassKey key{};
            const MTLStoreAction msaa_store = is_memoryless
                                                  ? MTLStoreActionMultisampleResolve
                                                  : MTLStoreActionStoreAndMultisampleResolve;
            if (!is_depth) {
                pass.colorAttachments[0].texture = target;
                pass.colorAttachments[0].level = clear.texture_level;
                pass.colorAttachments[0].slice = clear.texture_layer;
                pass.colorAttachments[0].loadAction = MTLLoadActionClear;
                pass.colorAttachments[0].storeAction =
                    is_msaa_target ? msaa_store : MTLStoreActionStore;
                pass.colorAttachments[0].clearColor =
                    MTLClearColorMake(clear.value.color.r(), clear.value.color.g(),
                                      clear.value.color.b(), clear.value.color.a());
                if (is_msaa_target && resolve_tex != nil) {
                    pass.colorAttachments[0].resolveTexture = resolve_tex;
                    pass.colorAttachments[0].resolveLevel = clear.texture_level;
                    pass.colorAttachments[0].resolveSlice = clear.texture_layer;
                }
                key.color = {
                    .texture = (__bridge const void*)target,
                    .resolve_texture =
                        is_msaa_target ? (__bridge const void*)resolve_tex : nullptr,
                    .level = clear.texture_level,
                    .slice = clear.texture_layer,
                    .has_clear = true,
                };
            } else {
                pass.depthAttachment.texture = target;
                pass.depthAttachment.level = clear.texture_level;
                pass.depthAttachment.slice = clear.texture_layer;
                pass.depthAttachment.loadAction = MTLLoadActionClear;
                pass.depthAttachment.storeAction =
                    is_msaa_target ? msaa_store : MTLStoreActionStore;
                pass.depthAttachment.clearDepth = clear.value.depth;
                if (is_msaa_target && resolve_tex != nil) {
                    pass.depthAttachment.resolveTexture = resolve_tex;
                    pass.depthAttachment.resolveLevel = clear.texture_level;
                    pass.depthAttachment.resolveSlice = clear.texture_layer;
                    pass.depthAttachment.depthResolveFilter =
                        MTLMultisampleDepthResolveFilterSample0;
                }
                key.depth = {
                    .texture = (__bridge const void*)target,
                    .resolve_texture =
                        is_msaa_target ? (__bridge const void*)resolve_tex : nullptr,
                    .level = clear.texture_level,
                    .slice = clear.texture_layer,
                    .has_clear = true,
                };
                if (has_stencil) {
                    pass.stencilAttachment.texture = target;
                    pass.stencilAttachment.level = clear.texture_level;
                    pass.stencilAttachment.slice = clear.texture_layer;
                    pass.stencilAttachment.loadAction = MTLLoadActionClear;
                    pass.stencilAttachment.storeAction =
                        is_msaa_target ? msaa_store : MTLStoreActionStore;
                    pass.stencilAttachment.clearStencil = clear.value.stencil;
                    if (is_msaa_target && resolve_tex != nil) {
                        pass.stencilAttachment.resolveTexture = resolve_tex;
                        pass.stencilAttachment.resolveLevel = clear.texture_level;
                        pass.stencilAttachment.resolveSlice = clear.texture_layer;
                        pass.stencilAttachment.stencilResolveFilter =
                            MTLMultisampleStencilResolveFilterSample0;
                    }
                    key.stencil = key.depth;
                }
            }
            if (is_msaa_target) {
                surface.SetMSAANeedsResolve(false);
            }
            if (scheduler.SupportsMetal4()) {
                if (@available(macOS 26.0, *)) {
                    scheduler.BeginMetal4RenderPass(key, pass, false);
                }
            } else {
                scheduler.BeginRenderPass(key, pass, false);
            }
            return;
        }

        const MTLPixelFormat color_fmt = !is_depth ? target.pixelFormat : MTLPixelFormatInvalid;
        const MTLPixelFormat depth_fmt = is_depth ? target.pixelFormat : MTLPixelFormatInvalid;
        const MTLPixelFormat stencil_fmt = has_stencil ? target.pixelFormat : MTLPixelFormatInvalid;
        const char* frag_name = is_depth ? "clear_depth_fs" : "clear_color_fs";

        id<MTLRenderPipelineState> pso =
            GetOrCreateBlitPipeline("clear_vs", frag_name, color_fmt, depth_fmt, stencil_fmt,
                                    static_cast<u32>(target.sampleCount));
        if (!pso) {
            return;
        }

        const MTLScissorRect scissor = MakeClampedScissor(
            std::min(rect.left, rect.right), std::min(rect.bottom, rect.top), rect.GetWidth(),
            rect.GetHeight(), level_w, level_h);
        if (scissor.width == 0 || scissor.height == 0) {
            return;
        }

        RenderPassKey key{};
        if (!is_depth) {
            key.color = {.texture = (__bridge const void*)target,
                         .resolve_texture =
                             is_msaa_target ? (__bridge const void*)resolve_tex : nullptr,
                         .level = clear.texture_level,
                         .slice = clear.texture_layer};
        } else {
            key.depth = {.texture = (__bridge const void*)target,
                         .resolve_texture =
                             is_msaa_target ? (__bridge const void*)resolve_tex : nullptr,
                         .level = clear.texture_level,
                         .slice = clear.texture_layer};
            if (has_stencil) {
                key.stencil = key.depth;
            }
        }

        bool need_seed = false;
        BlitRenderEnc enc = BeginOrReuseRenderPass(
            scheduler, key, true, [&](MTLRenderPassDescriptor* pass) {
                const MTLStoreAction msaa_store = is_memoryless
                                                      ? MTLStoreActionMultisampleResolve
                                                      : MTLStoreActionStoreAndMultisampleResolve;
                if (!is_depth) {
                    pass.colorAttachments[0].texture = target;
                    pass.colorAttachments[0].level = clear.texture_level;
                    pass.colorAttachments[0].slice = clear.texture_layer;
                    if (is_msaa_target && resolve_tex != nil) {
                        pass.colorAttachments[0].resolveTexture = resolve_tex;
                        pass.colorAttachments[0].resolveLevel = clear.texture_level;
                        pass.colorAttachments[0].resolveSlice = clear.texture_layer;
                        pass.colorAttachments[0].loadAction =
                            is_memoryless ? MTLLoadActionDontCare : MTLLoadActionLoad;
                        pass.colorAttachments[0].storeAction = msaa_store;
                        need_seed = is_memoryless;
                    } else {
                        pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
                        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
                    }
                } else {
                    pass.depthAttachment.texture = target;
                    pass.depthAttachment.level = clear.texture_level;
                    pass.depthAttachment.slice = clear.texture_layer;
                    if (is_msaa_target && resolve_tex != nil) {
                        pass.depthAttachment.resolveTexture = resolve_tex;
                        pass.depthAttachment.resolveLevel = clear.texture_level;
                        pass.depthAttachment.resolveSlice = clear.texture_layer;
                        pass.depthAttachment.depthResolveFilter =
                            MTLMultisampleDepthResolveFilterSample0;
                        pass.depthAttachment.loadAction =
                            is_memoryless ? MTLLoadActionDontCare : MTLLoadActionLoad;
                        pass.depthAttachment.storeAction = msaa_store;
                        need_seed = is_memoryless;
                    } else {
                        pass.depthAttachment.loadAction = MTLLoadActionLoad;
                        pass.depthAttachment.storeAction = MTLStoreActionStore;
                    }
                    if (has_stencil) {
                        pass.stencilAttachment.texture = target;
                        pass.stencilAttachment.level = clear.texture_level;
                        pass.stencilAttachment.slice = clear.texture_layer;
                        if (is_msaa_target && resolve_tex != nil) {
                            pass.stencilAttachment.resolveTexture = resolve_tex;
                            pass.stencilAttachment.resolveLevel = clear.texture_level;
                            pass.stencilAttachment.resolveSlice = clear.texture_layer;
                            pass.stencilAttachment.stencilResolveFilter =
                                MTLMultisampleStencilResolveFilterSample0;
                            pass.stencilAttachment.loadAction = MTLLoadActionLoad;
                            pass.stencilAttachment.storeAction = msaa_store;
                        } else {
                            pass.stencilAttachment.loadAction = MTLLoadActionLoad;
                            pass.stencilAttachment.storeAction = MTLStoreActionStore;
                        }
                    }
                }
            });
        if (!enc) {
            return;
        }
        if (need_seed && resolve_tex != nil) {
            if (enc.is_mtl4) {
                if (@available(macOS 26.0, *)) {
                    SeedAttachmentFromResolvedMTL4((id<MTL4RenderCommandEncoder>)enc.encoder,
                                                   resolve_tex, clear.texture_level, is_depth,
                                                   color_fmt, depth_fmt, stencil_fmt,
                                                   static_cast<u32>(target.sampleCount), level_w,
                                                   level_h);
                }
            } else {
                SeedAttachmentFromResolved((id<MTLRenderCommandEncoder>)enc.encoder, resolve_tex,
                                           clear.texture_level, is_depth, color_fmt, depth_fmt,
                                           stencil_fmt, static_cast<u32>(target.sampleCount),
                                           level_w, level_h);
            }
        }
        if (is_msaa_target) {
            surface.SetMSAANeedsResolve(false);
        }

        const ClearParams params{
            .color = {clear.value.color.r(), clear.value.color.g(), clear.value.color.b(),
                      clear.value.color.a()},
            .depth = clear.value.depth,
        };

        [enc.encoder setViewport:MTLViewport{0.0, 0.0, static_cast<double>(level_w),
                                             static_cast<double>(level_h), 0.0, 1.0}];
        [enc.encoder setScissorRect:scissor];
        [enc.encoder setRenderPipelineState:pso];
        if (has_stencil) {
            [enc.encoder setDepthStencilState:impl->depth_stencil_write_state];
            [enc.encoder setStencilReferenceValue:clear.value.stencil];
        } else if (is_depth) {
            [enc.encoder setDepthStencilState:impl->depth_write_state];
        }
        BindBlitRenderArgs(scheduler, enc, nullptr, 0, &params, sizeof(params), nil, nil, nil);
        [enc.encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.InvalidateRenderEncoderState();
    }
}

bool BlitHelper::ColorToBuffer(Surface& source, const VideoCore::BufferTextureCopy& copy,
                               id<MTLBuffer> dest_buffer, u64 buffer_offset, bool upscaled) {
    @autoreleasepool {
        if (!dest_buffer || source.custom_format != VideoCore::CustomPixelFormat::Invalid) {
            return false;
        }
        const u32 w = copy.texture_rect.GetWidth();
        const u32 h = copy.texture_rect.GetHeight();
        if (w == 0 || h == 0) {
            return true;
        }
        if ((buffer_offset & 3u) != 0u) {
            return false;
        }

        const u32 tex_idx = upscaled ? 1u : 0u;
        id<MTLTexture> base_tex = source.Handle(tex_idx);
        if (!base_tex) {
            return false;
        }

        id<MTLComputePipelineState> pso = nil;
        u32 expected_bpp = 0;
        switch (base_tex.pixelFormat) {
        case MTLPixelFormatRGBA8Unorm:
            pso = impl->color_rgba8_to_buffer_pipeline;
            expected_bpp = 4u;
            break;
        case MTLPixelFormatB5G6R5Unorm:
            pso = impl->color_rgb565_to_buffer_pipeline;
            expected_bpp = 2u;
            break;
        case MTLPixelFormatA1BGR5Unorm:
            pso = impl->color_rgb5a1_to_buffer_pipeline;
            expected_bpp = 2u;
            break;
        case MTLPixelFormatABGR4Unorm:
            pso = impl->color_rgba4_to_buffer_pipeline;
            expected_bpp = 2u;
            break;
        default:
            return false;
        }
        if (!pso || source.GetInternalBytesPerPixel() != expected_bpp) {
            return false;
        }

        if (source.sample_count > 1 && upscaled) {
            ResolveTexture(source, copy.texture_level, 0);
        }

        id<MTLTexture> color_view =
            CreateSliceView(source.Handle(tex_idx), copy.texture_level, 0);
        const u32 scale = upscaled ? std::max(source.res_scale, 1u) : 1u;
        const ComputeCopyParams params{
            .src_offset = {static_cast<s32>(copy.texture_rect.left * scale),
                           static_cast<s32>(copy.texture_rect.bottom * scale)},
            .dst_offset = {0, 0},
            .extent = {w, h},
            .row_stride = w,
            .res_scale = scale,
        };
        return impl->DispatchTextureToBuffer(scheduler, pso, color_view, nil, dest_buffer,
                                             buffer_offset, params);
    }
}

bool BlitHelper::DepthToBuffer(Surface& source, const VideoCore::BufferTextureCopy& copy,
                               id<MTLBuffer> dest_buffer, u64 buffer_offset, bool upscaled) {
    @autoreleasepool {
        if (!dest_buffer) {
            return false;
        }
        if (source.sample_count > 1 && upscaled) {
            ResolveTexture(source, copy.texture_level, 0);
        }

        const u32 tex_idx = upscaled ? 1u : 0u;
        id<MTLTexture> depth_view =
            CreateSliceView(source.Handle(tex_idx), copy.texture_level, 0);
        if (!depth_view) {
            return false;
        }

        id<MTLComputePipelineState> pso = nil;
        id<MTLTexture> stencil_view = nil;
        switch (source.pixel_format) {
        case VideoCore::PixelFormat::D16:
            pso = impl->depth16_to_buffer_pipeline;
            break;
        case VideoCore::PixelFormat::D24:
            pso = impl->depth24_to_buffer_pipeline;
            break;
        case VideoCore::PixelFormat::D24S8:
            pso = impl->depth24s8_to_buffer_pipeline;
            stencil_view = CreateSliceView(source.StencilView(tex_idx), copy.texture_level, 0);
            if (!stencil_view) {
                return false;
            }
            break;
        default:
            return false;
        }

        const u32 w = copy.texture_rect.GetWidth();
        const u32 h = copy.texture_rect.GetHeight();
        const ComputeCopyParams params{
            .src_offset = {static_cast<s32>(copy.texture_rect.left),
                           static_cast<s32>(copy.texture_rect.bottom)},
            .dst_offset = {0, 0},
            .extent = {w, h},
            .row_stride = w,
            .res_scale = 1,
        };
        return impl->DispatchTextureToBuffer(scheduler, pso, depth_view, stencil_view, dest_buffer,
                                             buffer_offset, params);
    }
}

void BlitHelper::ResolveTexture(Surface& surface, u32 level, u32 layer) {
    @autoreleasepool {
        if (surface.sample_count <= 1) {
            return;
        }
        id<MTLTexture> msaa_tex = surface.Handle(3);
        id<MTLTexture> resolve_tex = surface.Handle(1);
        if (!msaa_tex || !resolve_tex || msaa_tex == resolve_tex) {
            return;
        }

        if (scheduler.EndEncodingIfResolving((__bridge const void*)resolve_tex)) {
            surface.SetMSAANeedsResolve(false);
            ++impl->msaa_inline_resolves;
            return;
        }
        if (surface.IsMSAAMemoryless()) {
            // Memoryless MSAA attachments resolve automatically on render-pass end.
            surface.SetMSAANeedsResolve(false);
            ++impl->msaa_inline_resolves;
            return;
        }
        if (!surface.MSAANeedsResolve()) {
            return;
        }

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        RenderPassKey key{};

        const bool is_depth = surface.type == VideoCore::SurfaceType::Depth ||
                              surface.type == VideoCore::SurfaceType::DepthStencil;
        if (!is_depth) {
            pass.colorAttachments[0].texture = msaa_tex;
            pass.colorAttachments[0].level = level;
            pass.colorAttachments[0].slice = layer;
            pass.colorAttachments[0].resolveTexture = resolve_tex;
            pass.colorAttachments[0].resolveLevel = level;
            pass.colorAttachments[0].resolveSlice = layer;
            pass.colorAttachments[0].loadAction = MTLLoadActionLoad;
            pass.colorAttachments[0].storeAction = MTLStoreActionStoreAndMultisampleResolve;
            key.color = {
                .texture = (__bridge const void*)msaa_tex,
                .resolve_texture = (__bridge const void*)resolve_tex,
                .level = level,
                .slice = layer,
            };
        } else {
            pass.depthAttachment.texture = msaa_tex;
            pass.depthAttachment.level = level;
            pass.depthAttachment.slice = layer;
            pass.depthAttachment.resolveTexture = resolve_tex;
            pass.depthAttachment.resolveLevel = level;
            pass.depthAttachment.resolveSlice = layer;
            pass.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
            pass.depthAttachment.loadAction = MTLLoadActionLoad;
            pass.depthAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
            key.depth = {
                .texture = (__bridge const void*)msaa_tex,
                .resolve_texture = (__bridge const void*)resolve_tex,
                .level = level,
                .slice = layer,
            };
            if (surface.type == VideoCore::SurfaceType::DepthStencil) {
                pass.stencilAttachment.texture = msaa_tex;
                pass.stencilAttachment.level = level;
                pass.stencilAttachment.slice = layer;
                pass.stencilAttachment.resolveTexture = resolve_tex;
                pass.stencilAttachment.resolveLevel = level;
                pass.stencilAttachment.resolveSlice = layer;
                pass.stencilAttachment.stencilResolveFilter =
                    MTLMultisampleStencilResolveFilterSample0;
                pass.stencilAttachment.loadAction = MTLLoadActionLoad;
                pass.stencilAttachment.storeAction = MTLStoreActionStoreAndMultisampleResolve;
                key.stencil = key.depth;
            }
        }

        if (scheduler.SupportsMetal4()) {
            if (@available(macOS 26.0, *)) {
                scheduler.BeginMetal4RenderPass(key, pass, false);
            }
        } else {
            scheduler.BeginRenderPass(key, pass, false);
        }
        scheduler.EndEncoding();
        surface.SetMSAANeedsResolve(false);
        ++impl->msaa_legacy_resolves;
    }
}

id<MTLBuffer> BlitHelper::EnsureRawBytesScratchBuffer(u64 required_bytes) {
    if (!device.IsValid() || required_bytes == 0) {
        return nil;
    }
    @autoreleasepool {
        if (!impl->raw_bytes_scratch_buffer || impl->raw_bytes_scratch_size < required_bytes) {
            if (impl->raw_bytes_scratch_buffer != nil) {
                device.RemoveResidencyAllocation(impl->raw_bytes_scratch_buffer,
                                                 scheduler.CurrentTick());
            }
            constexpr u64 kInitialScratchBytes = 512ULL * 1024ULL;
            const u64 alloc_bytes =
                std::max<u64>(required_bytes, std::max<u64>(impl->raw_bytes_scratch_size * 2ULL,
                                                            kInitialScratchBytes));
            id<MTLBuffer> new_buf =
                [device.GetDevice() newBufferWithLength:alloc_bytes
                                                options:MTLResourceStorageModePrivate];
            if (!new_buf) {
                return nil;
            }
            new_buf.label = @"MetalRawByteReinterpretScratch";
            device.AddResidencyAllocation(new_buf);
            impl->raw_bytes_scratch_buffer = new_buf;
            impl->raw_bytes_scratch_size = new_buf.length;
        }
        return impl->raw_bytes_scratch_buffer;
    }
}

bool BlitHelper::EncodeSurfaceToRawBytes(Surface& source, u32 level, u32 first_pixel,
                                         u32 pixel_count, u32 stride_lod, u32 level_w, u32 level_h,
                                         u32 dst_byte_offset, id<MTLBuffer> raw_buffer) {
    if (pixel_count == 0) {
        return true;
    }
    const u32 format_idx =
        (source.pixel_format == VideoCore::PixelFormat::RGBA8) ? 0u : 1u;
    const u32 tex_idx = source.res_scale > 1u ? 1u : 0u;
    @autoreleasepool {
        id<MTLTexture> src_view = CreateSliceView(source.Handle(tex_idx), level, 0);
        if (!src_view) {
            return false;
        }
        return impl->DispatchEncodeToRawBytes(
            scheduler, impl->encode_surface_to_raw_bytes_pipeline, src_view, nil, source,
            first_pixel, pixel_count, stride_lod, level_w, level_h, dst_byte_offset, format_idx,
            raw_buffer);
    }
}

bool BlitHelper::EncodeD24S8ToRawBytes(Surface& source, u32 level, u32 first_pixel, u32 pixel_count,
                                       u32 stride_lod, u32 level_w, u32 level_h,
                                       u32 dst_byte_offset, id<MTLBuffer> raw_buffer) {
    if (pixel_count == 0) {
        return true;
    }
    const u32 tex_idx = source.res_scale > 1u ? 1u : 0u;
    @autoreleasepool {
        id<MTLTexture> depth_view = CreateSliceView(source.Handle(tex_idx), level, 0);
        id<MTLTexture> stencil_view = CreateSliceView(source.StencilView(tex_idx), level, 0);
        if (!depth_view || !stencil_view) {
            return false;
        }
        return impl->DispatchEncodeToRawBytes(
            scheduler, impl->encode_d24s8_to_raw_bytes_pipeline, depth_view, stencil_view, source,
            first_pixel, pixel_count, stride_lod, level_w, level_h, dst_byte_offset, 2u,
            raw_buffer);
    }
}

bool BlitHelper::DecodeRawBytesToSurface(Surface& dest, u32 level, u32 dst_tex_idx,
                                         const Common::Rectangle<u32>& dst_rect, u32 width,
                                         u32 height, u32 stride, u32 write_scale, bool is_tiled,
                                         id<MTLBuffer> raw_buffer) {
    if (!impl->decode_raw_bytes_to_surface_pipeline || !raw_buffer || width == 0 || height == 0) {
        return width == 0 || height == 0;
    }
    const u32 format_idx = (dest.pixel_format == VideoCore::PixelFormat::RGBA8) ? 0u : 1u;
    const u32 scale = std::max(write_scale, 1u);

    @autoreleasepool {
        id<MTLTexture> dst_view = CreateSliceView(dest.Handle(dst_tex_idx), level, 0);
        if (!dst_view) {
            return false;
        }
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }

        const RawByteDecodeParams params{
            .dst_left = dst_rect.left,
            .dst_bottom = dst_rect.bottom,
            .width = width,
            .height = height,
            .stride = stride,
            .write_scale = scale,
            .format = format_idx,
            .is_tiled = is_tiled ? 1u : 0u,
        };
        compute.SetPipeline(impl->decode_raw_bytes_to_surface_pipeline);
        compute.SetBuffer(raw_buffer, 0, 0);
        compute.SetTexture(dst_view, 0);
        compute.SetBytes(&params, sizeof(params), 1);

        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((width + 7u) / 8u, (height + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::DecodePicaTextureToRGBA8(id<MTLBuffer> raw_buf, u32 src_byte_off,
                                          id<MTLTexture> dst_tex, u32 dst_left, u32 dst_bottom,
                                          u32 width, u32 height, u32 format_idx, bool is_tiled) {
    if (!raw_buf || !dst_tex || width == 0 || height == 0 ||
        !impl->decode_pica_to_rgba8_pipeline) {
        return false;
    }
    @autoreleasepool {
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const PicaTexDecodeParams params{
            .dst_left = dst_left,
            .dst_bottom = dst_bottom,
            .width = width,
            .height = height,
            .format = format_idx,
            .is_tiled = is_tiled ? 1u : 0u,
            .has_alpha = 0u,
            .src_byte_off = src_byte_off,
        };
        compute.SetPipeline(impl->decode_pica_to_rgba8_pipeline);
        compute.SetBuffer(raw_buf, 0, 0);
        compute.SetTexture(dst_tex, 0);
        compute.SetBytes(&params, sizeof(params), 1);
        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((width + 7u) / 8u, (height + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::DecodeETC1ToRGBA8(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLTexture> dst_tex,
                                   u32 dst_left, u32 dst_bottom, u32 width, u32 height,
                                   bool has_alpha) {
    if (!raw_buf || !dst_tex || width == 0 || height == 0 || !impl->etc1_decode_rgba8_pipeline) {
        return false;
    }
    @autoreleasepool {
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const PicaTexDecodeParams params{
            .dst_left = dst_left,
            .dst_bottom = dst_bottom,
            .width = width,
            .height = height,
            .format = 0u,
            .is_tiled = 1u,
            .has_alpha = has_alpha ? 1u : 0u,
            .src_byte_off = src_byte_off,
        };
        compute.SetPipeline(impl->etc1_decode_rgba8_pipeline);
        compute.SetBuffer(raw_buf, 0, 0);
        compute.SetTexture(dst_tex, 0);
        compute.SetBytes(&params, sizeof(params), 1);
        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((width + 7u) / 8u, (height + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::RepackETC1ToETC2Buffer(id<MTLBuffer> raw_buf, u32 src_byte_off,
                                        id<MTLBuffer> out_buf, u64 out_offset, u32 width,
                                        u32 height) {
    if (!raw_buf || !out_buf || width == 0 || height == 0 || (width % 8) != 0 ||
        (height % 8) != 0 || !impl->etc1_repack_to_etc2_pipeline) {
        return false;
    }
    @autoreleasepool {
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const PicaTexDecodeParams params{
            .dst_left = 0u,
            .dst_bottom = 0u,
            .width = width,
            .height = height,
            .format = 0u,
            .is_tiled = 1u,
            .has_alpha = 0u,
            .src_byte_off = src_byte_off,
        };
        compute.SetPipeline(impl->etc1_repack_to_etc2_pipeline);
        compute.SetBuffer(raw_buf, 0, 0);
        compute.SetBuffer(out_buf, out_offset, 1);
        compute.SetBytes(&params, sizeof(params), 2);
        const u32 block_cols = width >> 2u;
        const u32 block_rows = height >> 2u;
        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((block_cols + 7u) / 8u, (block_rows + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::Unswizzle16BitToBuffer(id<MTLBuffer> raw_buf, u32 src_byte_off,
                                        id<MTLBuffer> out_buf, u64 out_offset, u32 width,
                                        u32 height, bool is_tiled) {
    if (!raw_buf || !out_buf || width == 0 || height == 0 || !impl->unswizzle_16bit_pipeline) {
        return false;
    }
    @autoreleasepool {
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const PicaBufferUnpackParams params{
            .width = width,
            .height = height,
            .is_tiled = is_tiled ? 1u : 0u,
            .raw_pica_order = 1u,
            .stencil_bpr = 0u,
            .src_byte_off = src_byte_off,
        };
        compute.SetPipeline(impl->unswizzle_16bit_pipeline);
        compute.SetBuffer(raw_buf, 0, 0);
        compute.SetBuffer(out_buf, out_offset, 1);
        compute.SetBytes(&params, sizeof(params), 2);
        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((width + 7u) / 8u, (height + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::UnpackD24ToBuffer(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLBuffer> depth_buf,
                                   u64 depth_offset, u32 width, u32 height, bool is_tiled) {
    if (!raw_buf || !depth_buf || width == 0 || height == 0 || !impl->unpack_d24_pipeline) {
        return false;
    }
    @autoreleasepool {
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const PicaBufferUnpackParams params{
            .width = width,
            .height = height,
            .is_tiled = is_tiled ? 1u : 0u,
            .raw_pica_order = 1u,
            .stencil_bpr = 0u,
            .src_byte_off = src_byte_off,
        };
        compute.SetPipeline(impl->unpack_d24_pipeline);
        compute.SetBuffer(raw_buf, 0, 0);
        compute.SetBuffer(depth_buf, depth_offset, 1);
        compute.SetBytes(&params, sizeof(params), 2);
        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((width + 7u) / 8u, (height + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

bool BlitHelper::UnpackD24S8ToBuffers(id<MTLBuffer> raw_buf, u32 src_byte_off,
                                      id<MTLBuffer> depth_buf, u64 depth_offset,
                                      id<MTLBuffer> stencil_buf, u64 stencil_offset,
                                      u32 stencil_bpr, u32 width, u32 height, bool is_tiled,
                                      bool raw_pica_order) {
    if (!raw_buf || !depth_buf || !stencil_buf || width == 0 || height == 0 ||
        !impl->unpack_d24s8_pipeline) {
        return false;
    }
    @autoreleasepool {
        BlitComputeEnc compute = BlitComputeEnc::Begin(scheduler);
        if (!compute) {
            return false;
        }
        const PicaBufferUnpackParams params{
            .width = width,
            .height = height,
            .is_tiled = is_tiled ? 1u : 0u,
            .raw_pica_order = raw_pica_order ? 1u : 0u,
            .stencil_bpr = stencil_bpr,
            .src_byte_off = src_byte_off,
        };
        compute.SetPipeline(impl->unpack_d24s8_pipeline);
        compute.SetBuffer(raw_buf, 0, 0);
        compute.SetBuffer(depth_buf, depth_offset, 1);
        compute.SetBuffer(stencil_buf, stencil_offset, 2);
        compute.SetBytes(&params, sizeof(params), 3);
        const MTLSize tg = MTLSizeMake(8, 8, 1);
        const MTLSize grid = MTLSizeMake((width + 7u) / 8u, (height + 7u) / 8u, 1);
        compute.DispatchThreadgroups(grid, tg);
        return true;
    }
}

} // namespace Metal
