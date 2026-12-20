// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstddef>
#include <memory>
#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/rasterizer_cache/pixel_format.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace VideoCore {
struct BufferTextureCopy;
struct TextureBlit;
struct TextureClear;
struct TextureCopy;
} // namespace VideoCore

namespace Metal {

class Device;
class Scheduler;
class StreamBuffer;
class Surface;

class BlitHelper {
public:
    explicit BlitHelper(const Device& device, Scheduler& scheduler);
    ~BlitHelper();

    BlitHelper(const BlitHelper&) = delete;
    BlitHelper& operator=(const BlitHelper&) = delete;

    bool Filter(Surface& surface, const VideoCore::TextureBlit& blit);

    bool BlitColor(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit,
                   bool src_use_msaa = false, bool dst_use_msaa = false);

    bool BlitDepthStencil(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit);

    bool ConvertD24S8ToRGBA8(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    bool ReinterpretColor16(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    void ClearSubRect(Surface& surface, const VideoCore::TextureClear& clear, bool use_msaa);

    void ResolveTexture(Surface& surface, u32 level = 0, u32 layer = 0);

    [[nodiscard]] std::size_t GetCachedRenderPipelineCount() const noexcept;
    struct MSAAMetrics {
        u64 inline_resolves{};
        u64 legacy_resolves{};
        u64 seed_passes{};
    };
    [[nodiscard]] MSAAMetrics GetMSAAMetrics() const noexcept;

#ifdef __OBJC__
    bool SeedAttachmentFromResolved(id<MTLRenderCommandEncoder> encoder,
                                    id<MTLTexture> resolved_src, u32 src_level, bool is_depth,
                                    MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt,
                                    MTLPixelFormat stencil_fmt, u32 sample_count, u32 width,
                                    u32 height);
    bool SeedAttachmentFromResolvedMTL4(id<MTL4RenderCommandEncoder> encoder,
                                        id<MTLTexture> resolved_src, u32 src_level, bool is_depth,
                                        MTLPixelFormat color_fmt, MTLPixelFormat depth_fmt,
                                        MTLPixelFormat stencil_fmt, u32 sample_count, u32 width,
                                        u32 height) API_AVAILABLE(macos(26.0));
    bool ColorToBuffer(Surface& source, const VideoCore::BufferTextureCopy& copy,
                       id<MTLBuffer> dest_buffer, u64 buffer_offset, bool upscaled);
    id<MTLBuffer> EnsureRawBytesScratchBuffer(u64 required_bytes);
    bool EncodeSurfaceToRawBytes(Surface& source, u32 level, u32 first_pixel, u32 pixel_count,
                                 u32 stride_lod, u32 level_w, u32 level_h, u32 dst_byte_offset,
                                 id<MTLBuffer> raw_buffer);
    bool EncodeD24S8ToRawBytes(Surface& source, u32 level, u32 first_pixel, u32 pixel_count,
                               u32 stride_lod, u32 level_w, u32 level_h, u32 dst_byte_offset,
                               id<MTLBuffer> raw_buffer);
    bool DecodeRawBytesToSurface(Surface& dest, u32 level, u32 dst_tex_idx,
                                 const Common::Rectangle<u32>& dst_rect, u32 width, u32 height,
                                 u32 stride, u32 write_scale, bool is_tiled,
                                 id<MTLBuffer> raw_buffer);
    bool DecodePicaTextureToRGBA8(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLTexture> dst_tex,
                                  u32 dst_left, u32 dst_bottom, u32 width, u32 height,
                                  u32 format_idx, bool is_tiled);
    bool DecodeETC1ToRGBA8(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLTexture> dst_tex,
                           u32 dst_left, u32 dst_bottom, u32 width, u32 height, bool has_alpha);
    bool RepackETC1ToETC2Buffer(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLBuffer> out_buf,
                                u64 out_offset, u32 width, u32 height);
    bool Unswizzle16BitToBuffer(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLBuffer> out_buf,
                                u64 out_offset, u32 width, u32 height, bool is_tiled);
    bool UnpackD24ToBuffer(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLBuffer> depth_buf,
                           u64 depth_offset, u32 width, u32 height, bool is_tiled);
    bool UnpackD24S8ToBuffers(id<MTLBuffer> raw_buf, u32 src_byte_off, id<MTLBuffer> depth_buf,
                              u64 depth_offset, id<MTLBuffer> stencil_buf, u64 stencil_offset,
                              u32 stencil_bpr, u32 width, u32 height, bool is_tiled,
                              bool raw_pica_order);
#endif

private:
    void PrewarmBasePipelines();
#ifdef __OBJC__
    bool DepthToBuffer(Surface& source, const VideoCore::BufferTextureCopy& copy,
                       id<MTLBuffer> dest_buffer, u64 buffer_offset, bool upscaled);
    friend class Surface;
    bool BlitTextureRaw(id<MTLTexture> src_tex, id<MTLTexture> dst_tex, u32 src_level, u32 src_layer,
                        u32 dst_level, u32 dst_layer, Common::Rectangle<u32> src_rect,
                        Common::Rectangle<u32> dst_rect, MTLPixelFormat dst_format,
                        u32 dst_samples, bool linear = false);
    bool BlitDepthStencilRaw(id<MTLTexture> src_tex, id<MTLTexture> src_stencil_tex,
                             id<MTLTexture> dst_tex, u32 src_level, u32 src_layer,
                             u32 dst_level, u32 dst_layer, Common::Rectangle<u32> src_rect,
                             Common::Rectangle<u32> dst_rect, bool has_stencil);
    id<MTLRenderPipelineState> GetOrCreateFilterPipeline(const char* frag_name,
                                                         MTLPixelFormat dst_format,
                                                         u32 sample_count);
    id<MTLRenderPipelineState> GetOrCreateBlitPipeline(const char* vert_name, const char* frag_name,
                                                       MTLPixelFormat color_fmt,
                                                       MTLPixelFormat depth_fmt,
                                                       MTLPixelFormat stencil_fmt,
                                                       u32 sample_count,
                                                       bool disable_color_write = false);
    bool RunFilterPass(const char* frag_name, id<MTLTexture> src_tex, id<MTLTexture> dst_tex,
                       u32 dst_level, u32 dst_layer, Common::Rectangle<u32> src_rect,
                       Common::Rectangle<u32> dst_rect, float scale, bool linear = false,
                       id<MTLTexture> extra_tex = nil);
    void EnsureTempTexture(u32 width, u32 height, MTLPixelFormat format);
    void EnsureAnime4KTextures(u32 width, u32 height);
#endif

    struct Impl;
    std::unique_ptr<Impl> impl;

    const Device& device;
    Scheduler& scheduler;
};

} // namespace Metal
