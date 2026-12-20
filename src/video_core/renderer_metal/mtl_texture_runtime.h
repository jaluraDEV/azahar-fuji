// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <memory>
#include <span>
#include <string_view>
#include <vector>
#include <fmt/format.h>
#include "common/common_types.h"
#include "common/vector_math.h"
#include "video_core/rasterizer_cache/framebuffer_base.h"
#include "video_core/rasterizer_cache/rasterizer_cache_base.h"
#include "video_core/rasterizer_cache/surface_base.h"
#include "video_core/renderer_metal/mtl_blit_helper.h"
#include "video_core/renderer_metal/mtl_device.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace VideoCore {
struct Material;
class RendererBase;
} // namespace VideoCore

namespace Metal {

class Scheduler;
class StreamBuffer;
class Surface;

class TextureRuntime {
    friend class Surface;
    friend class Framebuffer;

public:
    enum class DownloadCaller : u8 {
        InternalCache = 0,
        ExternalFlushRegion = 1,
        FlushAndInvalidate = 2,
        UploadVertexArray = 3,
        InvalidateRegion = 4,
        ClearAll = 5,
    };

    class DownloadCallerScope {
    public:
        DownloadCallerScope(TextureRuntime& runtime_, DownloadCaller caller) noexcept
            : runtime{runtime_}, prev_caller{runtime_.current_download_caller} {
            runtime.current_download_caller = caller;
        }
        ~DownloadCallerScope() {
            runtime.current_download_caller = prev_caller;
        }

        DownloadCallerScope(const DownloadCallerScope&) = delete;
        DownloadCallerScope& operator=(const DownloadCallerScope&) = delete;

    private:
        TextureRuntime& runtime;
        DownloadCaller prev_caller;
    };

    struct RuntimeMetrics {
        u64 surface_downloads{};
        u64 surface_copy_handles{};
        u64 staging_overflows{};
        u64 reinterpret_hits{};
        u64 reinterpret_fallbacks{};
        u64 reinterpret_raw_bytes_calls{};
        u64 reinterpret_raw_bytes_slices{};
        u64 downloads_upscaled{};
        u64 downloads_unscaled{};
        u64 downloads_compute{};
        u64 downloads_color{};
        u64 downloads_texture{};
        u64 downloads_small_le64{};
        u64 downloads_large{};
        u64 dl_rgba8{};
        u64 dl_rgb8{};
        u64 dl_16bit{};
        u64 dl_src_internal{};
        u64 dl_src_ext_flush{};
        u64 dl_src_flush_inv{};
        u64 dl_src_inv_reg{};
        u64 dl_src_upload_va{};
        u64 dl_src_clear_all{};
        u32 dl_last_w{};
        u32 dl_last_h{};
        u32 dl_top_w{};
        u32 dl_top_h{};
        u64 dl_top_count{};
        u64 blit_from_upload{};
        u64 blit_from_download{};
        u64 blit_from_copy{};
        u64 blit_from_mipmaps{};
        u64 blit_from_reinterpret{};
        u64 blit_from_fb_fallback{};
        u64 blit_from_fill{};
        u64 heap_texture_allocs{};
        u64 standalone_texture_allocs{};
        u64 heap_count{};
        u64 heap_allocated_bytes{};
        u64 heap_used_bytes{};
        u64 memoryless_texture_allocs{};
        u64 memoryless_msaa_passes{};
        u64 msaa_inline_resolves{};
        u64 msaa_seed_passes{};
        u64 msaa_legacy_resolves{};
        u64 gpu_tex_decodes{};
        u64 gpu_etc2_uploads{};
        u64 gpu_etc1a4_decodes{};
        u64 gpu_d24s8_unpacks{};
        u64 cpu_tex_upload_fallbacks{};
    };

    explicit TextureRuntime(const Device& device, Scheduler& scheduler);
    ~TextureRuntime();

    TextureRuntime(const TextureRuntime&) = delete;
    TextureRuntime& operator=(const TextureRuntime&) = delete;

    [[nodiscard]] const Device& GetDevice() const noexcept {
        return device;
    }

    [[nodiscard]] Scheduler& GetScheduler() noexcept {
        return scheduler;
    }

    [[nodiscard]] BlitHelper& GetBlitHelper() noexcept {
        return blit_helper;
    }

    [[nodiscard]] u64 GetResourceTick() const noexcept;
    [[nodiscard]] u64 GetResourceFreeTick() const noexcept;
    [[nodiscard]] u64 GetResourceRecycleTick() const noexcept {
        return GetResourceFreeTick();
    }

    void Finish();

    [[nodiscard]] bool NeedsConversion(const Surface& surface) const;

    /// Uploads raw guest PICA texture bytes directly via GPU compute kernels (and native hardware
    /// `MTLPixelFormatETC2_RGB8` for tiled 2D ETC1). Returns false to fall back to CPU DecodeTexture.
    bool TryUploadRawSurface(Surface& surface, const VideoCore::SurfaceParams& load_info,
                             std::span<const u8> raw_data,
                             const Common::Rectangle<u32>& sub_rect, u32 level);

    [[nodiscard]] VideoCore::StagingData FindStaging(u32 size, bool upload);

    [[nodiscard]] bool SupportsCustomFormat(VideoCore::CustomPixelFormat format) const;

    struct RawByteReinterpretSource {
        Surface* src{nullptr};
        PAddr src_start{0};
        PAddr src_end{0};
        u32 dst_byte_offset{0};
    };

    bool Reinterpret(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);
    bool ReinterpretRawBytes(Surface& dst, const VideoCore::SurfaceParams& params,
                             std::span<const RawByteReinterpretSource> sources);

    void ClearTexture(Surface& surface, const VideoCore::TextureClear& clear);

    bool CopyTextures(Surface& source, Surface& dest,
                      std::span<const VideoCore::TextureCopy> copies);

    bool CopyTextures(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy) {
        return CopyTextures(source, dest, std::array{copy});
    }

    bool BlitTextures(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit);

    void GenerateMipmaps(Surface& surface);

    void ResolveTexture(Surface& surface, u32 level = 0, u32 layer = 0) {
        blit_helper.ResolveTexture(surface, level, layer);
    }

    [[nodiscard]] RuntimeMetrics GetRuntimeMetrics() const noexcept;
    void RecordFBBlitFallback() noexcept;
    void RecordFillBlit() noexcept;
    void RecordMemorylessMSAAPass() noexcept;

#ifdef __OBJC__
    [[nodiscard]] id<MTLTexture> AllocateManagedTexture(MTLTextureDescriptor* desc,
                                                        bool is_render_target, bool is_memoryless,
                                                        NSString* label);
    void RetireTexture(id<MTLTexture> texture) noexcept;
    [[nodiscard]] id<MTLBuffer> GetTransientUploadBuffer(u32 size);
    bool CopyTextureBitsViaBuffer(id<MTLTexture> src_tex, u32 src_slice, u32 src_level,
                                  MTLOrigin src_origin, id<MTLTexture> dst_tex, u32 dst_slice,
                                  u32 dst_level, MTLOrigin dst_origin, MTLSize size);
#endif

private:
    bool CopyTexturesInternal(Surface& source, Surface& dest,
                              std::span<const VideoCore::TextureCopy> copies,
                              bool from_reinterpret);

    struct Impl;
    std::unique_ptr<Impl> impl;

    const Device& device;
    Scheduler& scheduler;
    BlitHelper blit_helper;
    DownloadCaller current_download_caller{DownloadCaller::InternalCache};
};

class Surface : public VideoCore::SurfaceBase {
    friend class TextureRuntime;
    friend class Framebuffer;
    friend class BlitHelper;

public:
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceParams& params,
                     const VideoCore::SurfaceFlagBits& initial_flag_bits = {});
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceBase& surface,
                     const VideoCore::Material* material);
    ~Surface();

    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;

    Surface(Surface&& o) noexcept;
    Surface& operator=(Surface&& o) noexcept;

    [[nodiscard]] const FormatTraits& Traits() const noexcept {
        return traits;
    }

    [[nodiscard]] bool HasNormalMap() const noexcept;
    [[nodiscard]] bool IsNativeETC2() const noexcept;
    [[nodiscard]] bool UsesUnflippedETC2() const noexcept;
    [[nodiscard]] bool IsMSAAMemoryless() const noexcept;
    [[nodiscard]] bool MSAANeedsResolve() const noexcept;
    void SetMSAANeedsResolve(bool dirty) noexcept;

    void Upload(const VideoCore::BufferTextureCopy& upload, const VideoCore::StagingData& staging);

    void UploadCustom(const VideoCore::Material* material, u32 level);

    void Download(const VideoCore::BufferTextureCopy& download,
                  const VideoCore::StagingData& staging);

#ifdef ENABLE_SURFACE_VIEWER
    void DownloadScaledForDebug(const VideoCore::BufferTextureCopy& download,
                                const VideoCore::StagingData& staging);
#endif

    void ScaleUp(u32 new_scale, u8 new_sample_count);

    [[nodiscard]] u32 GetInternalBytesPerPixel() const;

#ifdef __OBJC__
    [[nodiscard]] id<MTLTexture> Handle(u32 index = 1) const noexcept;
    [[nodiscard]] id<MTLTexture> StencilView(u32 index = 1) const noexcept;
    [[nodiscard]] id<MTLTexture> CopyHandle() noexcept;
    [[nodiscard]] MTLPixelFormat GetMTLPixelFormat(u32 index = 1) const noexcept;
#endif

private:
    void BlitScale(const VideoCore::TextureBlit& blit, bool up_scale);

    struct Impl;
    std::unique_ptr<Impl> impl;

    const Device* device = nullptr;
    TextureRuntime* runtime = nullptr;
    FormatTraits traits{};
    bool copy_need_transient_fallback = false;
};

class Framebuffer : public VideoCore::FramebufferParams {
public:
    explicit Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         const Surface* color, const Surface* depth_stencil);
    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;

    Framebuffer(Framebuffer&& o) noexcept;
    Framebuffer& operator=(Framebuffer&& o) noexcept;

    [[nodiscard]] u32 Scale() const noexcept {
        return res_scale;
    }

    [[nodiscard]] u32 Samples() const noexcept {
        return sample_count;
    }

    [[nodiscard]] u32 Width() const noexcept {
        return width;
    }

    [[nodiscard]] u32 Height() const noexcept {
        return height;
    }

    [[nodiscard]] bool IsValid() const noexcept {
        return has_color || has_depth || shadow_rendering;
    }

    [[nodiscard]] VideoCore::PixelFormat Format(VideoCore::SurfaceType type) const noexcept;

    [[nodiscard]] bool HasAttachment(VideoCore::SurfaceType type) const noexcept;

    [[nodiscard]] bool IsColorMSAAMemoryless() const noexcept;
    [[nodiscard]] bool IsDepthMSAAMemoryless() const noexcept;

#ifdef __OBJC__
    [[nodiscard]] id<MTLTexture> ColorTexture() const noexcept;
    [[nodiscard]] id<MTLTexture> ColorResolveTexture() const noexcept;
    [[nodiscard]] id<MTLTexture> DepthTexture() const noexcept;
    [[nodiscard]] id<MTLTexture> DepthResolveTexture() const noexcept;
    [[nodiscard]] id<MTLTexture> ShadowTexture() const noexcept;
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl;

    u32 res_scale{1};
    u32 sample_count{1};
    u32 width{1};
    u32 height{1};
    bool has_color{false};
    bool has_depth{false};
    std::array<VideoCore::PixelFormat, 2> formats{
        VideoCore::PixelFormat::Invalid,
        VideoCore::PixelFormat::Invalid,
    };
};

class Sampler {
public:
    explicit Sampler(TextureRuntime& runtime, VideoCore::SamplerParams params);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;

    Sampler(Sampler&& o) noexcept;
    Sampler& operator=(Sampler&& o) noexcept;

#ifdef __OBJC__
    [[nodiscard]] id<MTLSamplerState> Handle() const noexcept;
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

class DebugScope {
public:
    template <typename... T>
    explicit DebugScope(TextureRuntime& runtime, [[maybe_unused]] Common::Vec4f color,
                        fmt::format_string<T...> format, T... args)
        : DebugScope{runtime, color, fmt::format(format, std::forward<T>(args)...)} {}
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f, std::string_view label);
    ~DebugScope();

private:
    Scheduler* scheduler = nullptr;
};

struct Traits {
    using Runtime = Metal::TextureRuntime;
    using Sampler = Metal::Sampler;
    using Surface = Metal::Surface;
    using Framebuffer = Metal::Framebuffer;
    using DebugScope = Metal::DebugScope;
};

using RasterizerCache = VideoCore::RasterizerCache<Traits>;

} // namespace Metal
