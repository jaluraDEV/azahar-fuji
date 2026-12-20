// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cstring>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "video_core/custom_textures/material.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"

namespace Metal {

namespace {

id AcquireBlitEncoder(Scheduler& scheduler) {
    if (@available(macOS 26.0, *)) {
        if (scheduler.SupportsMetal4()) {
            return scheduler.GetMetal4BlitEncoder();
        }
    }
    return scheduler.GetBlitEncoder();
}

constexpr u64 UPLOAD_STAGING_SIZE = 32ULL * 1024 * 1024;
constexpr u64 DOWNLOAD_STAGING_SIZE = 16ULL * 1024 * 1024;
constexpr u64 DEPTH_UNPACK_SIZE = 8ULL * 1024 * 1024;
constexpr u64 HEAP_INITIAL_CHUNK_BYTES = 16ULL * 1024 * 1024;
constexpr u64 HEAP_GROWTH_CHUNK_BYTES = 32ULL * 1024 * 1024;
constexpr u64 HEAP_MAX_SINGLE_TEX_BYTES = 8ULL * 1024 * 1024;

struct TextureHeapPool {
    std::vector<id<MTLHeap>> heaps;
    NSString* label_prefix = @"AzaharTexHeap";

    id<MTLTexture> Allocate(const Device& device, Scheduler& scheduler, MTLTextureDescriptor* desc,
                            bool& out_from_heap) {
        out_from_heap = false;
        id<MTLDevice> mtl_device = device.GetDevice();
        if (!mtl_device) {
            return nil;
        }
        const MTLSizeAndAlign sa = [mtl_device heapTextureSizeAndAlignWithDescriptor:desc];
        if (sa.size == 0 || sa.size > HEAP_MAX_SINGLE_TEX_BYTES) {
            return nil;
        }

        // Clean up surplus empty heaps (keep at most one spare chunk to avoid thrashing).
        std::size_t empty_seen = 0;
        for (std::size_t i = heaps.size(); i > 0; --i) {
            id<MTLHeap> h = heaps[i - 1];
            if (h.usedSize == 0) {
                if (empty_seen == 0) {
                    ++empty_seen;
                } else {
                    device.RemoveResidencyAllocation(h, scheduler.CurrentTick());
                    heaps.erase(heaps.begin() + static_cast<std::ptrdiff_t>(i - 1));
                }
            }
        }

        for (id<MTLHeap> h : heaps) {
            if ([h maxAvailableSizeWithAlignment:sa.align] >= sa.size) {
                id<MTLTexture> tex = [h newTextureWithDescriptor:desc];
                if (tex != nil) {
                    out_from_heap = true;
                    return tex;
                }
            }
        }

        const u64 chunk_bytes = heaps.empty() ? HEAP_INITIAL_CHUNK_BYTES : HEAP_GROWTH_CHUNK_BYTES;
        MTLHeapDescriptor* hdesc = [[MTLHeapDescriptor alloc] init];
        hdesc.type = MTLHeapTypeAutomatic;
        hdesc.storageMode = MTLStorageModePrivate;
        hdesc.hazardTrackingMode = MTLHazardTrackingModeTracked;
        hdesc.size = static_cast<NSUInteger>(std::max<u64>(chunk_bytes, sa.size));
        id<MTLHeap> new_heap = [mtl_device newHeapWithDescriptor:hdesc];
        if (new_heap == nil) {
            return nil;
        }
        new_heap.label = [NSString stringWithFormat:@"%@_%zu", label_prefix, heaps.size()];
        device.AddResidencyAllocation(new_heap);
        heaps.push_back(new_heap);

        id<MTLTexture> tex = [new_heap newTextureWithDescriptor:desc];
        if (tex != nil) {
            out_from_heap = true;
        }
        return tex;
    }

    void RetireAll(const Device& device) {
        for (id<MTLHeap> h : heaps) {
            device.RemoveResidencyAllocation(h, 0);
        }
        heaps.clear();
    }

    void AccumulateStats(u64& out_count, u64& out_allocated, u64& out_used) const noexcept {
        for (id<MTLHeap> h : heaps) {
            ++out_count;
            out_allocated += static_cast<u64>(h.currentAllocatedSize);
            out_used += static_cast<u64>(h.usedSize);
        }
    }
};

std::pair<u32, u32> ComputeCompressedBytesPerRowAndImage(VideoCore::CustomPixelFormat format,
                                                         u32 width, u32 height) {
    u32 block_dim = 4;
    u32 block_bytes = 16;
    switch (format) {
    case VideoCore::CustomPixelFormat::BC1:
        block_dim = 4;
        block_bytes = 8;
        break;
    case VideoCore::CustomPixelFormat::BC3:
    case VideoCore::CustomPixelFormat::BC5:
    case VideoCore::CustomPixelFormat::BC7:
    case VideoCore::CustomPixelFormat::ASTC4:
        block_dim = 4;
        block_bytes = 16;
        break;
    case VideoCore::CustomPixelFormat::ASTC6:
        block_dim = 6;
        block_bytes = 16;
        break;
    case VideoCore::CustomPixelFormat::ASTC8:
        block_dim = 8;
        block_bytes = 16;
        break;
    default:
        return {width * 4, width * height * 4};
    }
    const u32 blocks_w = std::max<u32>((width + block_dim - 1) / block_dim, 1u);
    const u32 blocks_h = std::max<u32>((height + block_dim - 1) / block_dim, 1u);
    const u32 bpr = blocks_w * block_bytes;
    return {bpr, bpr * blocks_h};
}

id<MTLTexture> AllocateTexture(TextureRuntime& runtime, MTLPixelFormat pixel_format,
                               MTLTextureType tex_type, u32 width, u32 height, u32 levels,
                               u32 sample_count, bool is_depth, bool is_stencil,
                               bool is_compressed, bool is_memoryless, NSString* label) {
    if (!runtime.GetDevice().IsValid() || pixel_format == MTLPixelFormatInvalid) {
        return nil;
    }

    MTLTextureDescriptor* desc = [[MTLTextureDescriptor alloc] init];
    desc.textureType = tex_type;
    desc.pixelFormat = pixel_format;
    desc.width = std::max(width, 1u);
    desc.height = std::max(height, 1u);
    desc.depth = 1;
    desc.mipmapLevelCount = std::max(levels, 1u);
    desc.sampleCount = std::max(sample_count, 1u);
    desc.arrayLength = 1;

    if (is_memoryless) {
        desc.storageMode = MTLStorageModeMemoryless;
        desc.usage = MTLTextureUsageRenderTarget;
        return runtime.AllocateManagedTexture(desc, true, true, label);
    }

    desc.storageMode = MTLStorageModePrivate;
    MTLTextureUsage usage = MTLTextureUsageShaderRead;
    if (!is_compressed) {
        usage |= MTLTextureUsageRenderTarget;
    }
    if (!is_depth && !is_compressed && sample_count <= 1) {
        usage |= MTLTextureUsageShaderWrite;
    }
    if (is_stencil) {
        usage |= MTLTextureUsagePixelFormatView;
    }
    desc.usage = usage;

    const bool is_render_target = (usage & MTLTextureUsageRenderTarget) != 0;
    return runtime.AllocateManagedTexture(desc, is_render_target, false, label);
}

bool ShouldUseMemorylessMSAA(const Device& device, u8 sample_count, const FormatTraits& traits,
                             VideoCore::SurfaceType type) noexcept {
    return sample_count > 1 && device.SupportsMemoryless() && !traits.is_compressed &&
           !traits.is_stencil && type != VideoCore::SurfaceType::Texture;
}

id<MTLTexture> CreateStencilViewIfNeeded(id<MTLTexture> tex, bool is_stencil) {
    if (!tex || !is_stencil) {
        return nil;
    }
    return [tex newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
}

u8 ClampSampleCount(const Device& device, u8 requested) {
    u8 clamped = std::max<u8>(requested, 1);
    while (clamped > 1 && !device.SupportsSampleCount(clamped)) {
        clamped >>= 1;
    }
    return clamped;
}

MTLSamplerMinMagFilter ToMTLFilter(Pica::TexturingRegs::TextureConfig::TextureFilter filter) {
    return filter == Pica::TexturingRegs::TextureConfig::TextureFilter::Nearest
               ? MTLSamplerMinMagFilterNearest
               : MTLSamplerMinMagFilterLinear;
}

MTLSamplerMipFilter ToMTLMipFilter(Pica::TexturingRegs::TextureConfig::TextureFilter filter) {
    return filter == Pica::TexturingRegs::TextureConfig::TextureFilter::Nearest
               ? MTLSamplerMipFilterNearest
               : MTLSamplerMipFilterLinear;
}

MTLSamplerAddressMode ToMTLAddressMode(Pica::TexturingRegs::TextureConfig::WrapMode mode) {
    using Wrap = Pica::TexturingRegs::TextureConfig::WrapMode;
    switch (mode) {
    case Wrap::ClampToEdge:
    case Wrap::ClampToEdge2:
        return MTLSamplerAddressModeClampToEdge;
    case Wrap::ClampToBorder:
    case Wrap::ClampToBorder2:
        return MTLSamplerAddressModeClampToBorderColor;
    case Wrap::Repeat:
    case Wrap::Repeat2:
    case Wrap::Repeat3:
        return MTLSamplerAddressModeRepeat;
    case Wrap::MirroredRepeat:
        return MTLSamplerAddressModeMirrorRepeat;
    default:
        return MTLSamplerAddressModeClampToEdge;
    }
}

MTLSamplerBorderColor ToMTLBorderColor(u32 rgba8) {
    const u32 r = rgba8 & 0xFF;
    const u32 g = (rgba8 >> 8) & 0xFF;
    const u32 b = (rgba8 >> 16) & 0xFF;
    const u32 a = (rgba8 >> 24) & 0xFF;
    if (a < 128 && r < 128 && g < 128 && b < 128) {
        return MTLSamplerBorderColorTransparentBlack;
    }
    if (r >= 128 && g >= 128 && b >= 128) {
        return MTLSamplerBorderColorOpaqueWhite;
    }
    return MTLSamplerBorderColorOpaqueBlack;
}

u32 ComputeTargetAnisotropy(const Device& device, const VideoCore::SamplerParams& params) {
    using TextureFilter = Pica::TexturingRegs::TextureConfig::TextureFilter;
    if (params.mag_filter != TextureFilter::Linear ||
        params.min_filter != TextureFilter::Linear) {
        return 1u;
    }
    const auto af = Settings::values.metal_anisotropic_filtering.GetValue();
    if (af == Settings::AnisotropicFiltering::Off) {
        return 1u;
    }
    const u32 requested = 1u << static_cast<u32>(af);
    return std::clamp(requested, 1u, device.GetMaxAnisotropy());
}

bool IsColor16Format(VideoCore::PixelFormat fmt) {
    return fmt == VideoCore::PixelFormat::RGB565 || fmt == VideoCore::PixelFormat::RGB5A1 ||
           fmt == VideoCore::PixelFormat::RGBA4;
}

u32 MTLPixelFormatBytesPerPixel(MTLPixelFormat fmt) noexcept {
    switch (fmt) {
    case MTLPixelFormatR8Unorm:
    case MTLPixelFormatR8Snorm:
    case MTLPixelFormatR8Uint:
    case MTLPixelFormatR8Sint:
    case MTLPixelFormatA8Unorm:
        return 1u;
    case MTLPixelFormatR16Unorm:
    case MTLPixelFormatR16Snorm:
    case MTLPixelFormatR16Uint:
    case MTLPixelFormatR16Sint:
    case MTLPixelFormatR16Float:
    case MTLPixelFormatRG8Unorm:
    case MTLPixelFormatRG8Snorm:
    case MTLPixelFormatRG8Uint:
    case MTLPixelFormatRG8Sint:
    case MTLPixelFormatB5G6R5Unorm:
    case MTLPixelFormatA1BGR5Unorm:
    case MTLPixelFormatABGR4Unorm:
        return 2u;
    case MTLPixelFormatRGBA8Unorm:
    case MTLPixelFormatRGBA8Unorm_sRGB:
    case MTLPixelFormatRGBA8Snorm:
    case MTLPixelFormatRGBA8Uint:
    case MTLPixelFormatRGBA8Sint:
    case MTLPixelFormatBGRA8Unorm:
    case MTLPixelFormatBGRA8Unorm_sRGB:
    case MTLPixelFormatRGB10A2Unorm:
    case MTLPixelFormatR32Uint:
    case MTLPixelFormatR32Sint:
    case MTLPixelFormatR32Float:
    case MTLPixelFormatRG16Unorm:
    case MTLPixelFormatRG16Snorm:
    case MTLPixelFormatRG16Uint:
    case MTLPixelFormatRG16Sint:
    case MTLPixelFormatRG16Float:
        return 4u;
    default:
        return 0u;
    }
}

} // namespace

struct TextureRuntime::Impl {
    std::unique_ptr<StreamBuffer> upload_staging;
    std::unique_ptr<StreamBuffer> download_staging;
    std::unique_ptr<StreamBuffer> depth_unpack_buffer;
    TextureHeapPool rt_heap_pool{.label_prefix = @"AzaharRTHeap"};
    TextureHeapPool sampled_heap_pool{.label_prefix = @"AzaharTexHeap"};
    id<MTLBuffer> transient_upload_buffer = nil;
    id<MTLBuffer> transient_download_buffer = nil;
    id<MTLBuffer> reinterpret_scratch_buffer = nil;
    u32 transient_upload_size = 0;
    u32 transient_download_size = 0;
    u64 reinterpret_scratch_size = 0;
    bool pending_upload_transient = false;
    bool pending_download_transient = false;
    struct DownloadSizeBucket {
        u32 w = 0;
        u32 h = 0;
        u64 count = 0;
    };
    std::array<DownloadSizeBucket, 8> dl_size_buckets{};
    std::array<DownloadSizeBucket, 8> dl_rgba8_buckets{};
    std::array<DownloadSizeBucket, 8> dl_rgb8_buckets{};
    RuntimeMetrics metrics{};

    static void RecordSizeBucket(std::array<DownloadSizeBucket, 8>& buckets, u32 w, u32 h) noexcept {
        DownloadSizeBucket* target = nullptr;
        DownloadSizeBucket* empty = nullptr;
        DownloadSizeBucket* min_bucket = &buckets[0];
        for (auto& bucket : buckets) {
            if (bucket.count > 0 && bucket.w == w && bucket.h == h) {
                target = &bucket;
                break;
            }
            if (bucket.count == 0 && !empty) {
                empty = &bucket;
            }
            if (bucket.count < min_bucket->count) {
                min_bucket = &bucket;
            }
        }
        if (target) {
            ++target->count;
        } else {
            target = empty ? empty : min_bucket;
            target->w = w;
            target->h = h;
            target->count = 1;
        }
    }

    static DownloadSizeBucket TopBucket(const std::array<DownloadSizeBucket, 8>& buckets) noexcept {
        DownloadSizeBucket best{};
        for (const auto& b : buckets) {
            if (b.count > best.count) {
                best = b;
            }
        }
        return best;
    }

    void RecordColorDownloadSize(VideoCore::PixelFormat fmt, u32 w, u32 h) noexcept {
        RecordSizeBucket(dl_size_buckets, w, h);
        const auto top = TopBucket(dl_size_buckets);
        metrics.dl_top_w = top.w;
        metrics.dl_top_h = top.h;
        metrics.dl_top_count = top.count;
        if (fmt == VideoCore::PixelFormat::RGBA8) {
            RecordSizeBucket(dl_rgba8_buckets, w, h);
        } else if (fmt == VideoCore::PixelFormat::RGB8) {
            RecordSizeBucket(dl_rgb8_buckets, w, h);
        }
    }
};

TextureRuntime::TextureRuntime(const Device& device_, Scheduler& scheduler_)
    : impl{std::make_unique<Impl>()},
      device{device_},
      scheduler{scheduler_},
      blit_helper{device_, scheduler_} {
    impl->upload_staging =
        std::make_unique<StreamBuffer>(device, scheduler, UPLOAD_STAGING_SIZE, "MetalUploadStaging");
    impl->download_staging = std::make_unique<StreamBuffer>(
        device, scheduler, DOWNLOAD_STAGING_SIZE, "MetalDownloadStaging", true);
    impl->depth_unpack_buffer =
        std::make_unique<StreamBuffer>(device, scheduler, DEPTH_UNPACK_SIZE, "MetalDepthUnpack");
}

TextureRuntime::~TextureRuntime() {
    if (impl) {
        if (impl->transient_upload_buffer != nil) {
            device.RemoveResidencyAllocation(impl->transient_upload_buffer, 0);
        }
        if (impl->transient_download_buffer != nil) {
            device.RemoveResidencyAllocation(impl->transient_download_buffer, 0);
        }
        if (impl->reinterpret_scratch_buffer != nil) {
            device.RemoveResidencyAllocation(impl->reinterpret_scratch_buffer, 0);
        }
        impl->rt_heap_pool.RetireAll(device);
        impl->sampled_heap_pool.RetireAll(device);
    }
    const auto m = GetRuntimeMetrics();
    auto sorted_sizes = impl->dl_size_buckets;
    std::sort(sorted_sizes.begin(), sorted_sizes.end(),
              [](const Impl::DownloadSizeBucket& a, const Impl::DownloadSizeBucket& b) {
                  return a.count > b.count;
              });
    const auto rgba8_top = Impl::TopBucket(impl->dl_rgba8_buckets);
    const auto rgb8_top = Impl::TopBucket(impl->dl_rgb8_buckets);

    LOG_INFO(Render_Metal,
             "Metal TextureRuntime runtime metrics: surface_downloads={} (upscaled={}, "
             "unscaled={}, compute={}, color={}, texture={}, small_le64={}, large={}, "
             "dl_fmt=(rgba8={}, rgb8={}, 16bit={}), dl_src=(internal={}, ext_flush={}, "
             "flush_inv={}, inv_reg={}, upload_va={}, clear_all={}), dl_size=(last={}x{}, "
             "top1={}x{} ({}x), top2={}x{} ({}x), top3={}x{} ({}x), rgba8_top={}x{} ({}x), "
             "rgb8_top={}x{} ({}x))), surface_copy_handles={}, staging_overflows={}, "
             "reinterpret=(hits={}, fallbacks={}, raw_bytes={} (slices={})), blits=(upload={}, "
             "download={}, copy={}, mipmaps={}, reinterpret={}, fb_fallback={}, fill={}), "
             "memory=(heap_allocs={}, standalone_allocs={}, heaps={}, heap_alloc_bytes={}, "
             "heap_used_bytes={}, memoryless_allocs={}, memoryless_passes={}), "
             "msaa=(inline_resolves={}, seed_passes={}, legacy_resolves={}), "
             "gpu_decode=(total={}, etc2={}, etc1a4={}, d24s8_unpack={}, cpu_fallbacks={})",
             m.surface_downloads, m.downloads_upscaled, m.downloads_unscaled, m.downloads_compute,
             m.downloads_color, m.downloads_texture, m.downloads_small_le64, m.downloads_large,
             m.dl_rgba8, m.dl_rgb8, m.dl_16bit, m.dl_src_internal, m.dl_src_ext_flush,
             m.dl_src_flush_inv, m.dl_src_inv_reg, m.dl_src_upload_va, m.dl_src_clear_all,
             m.dl_last_w, m.dl_last_h, sorted_sizes[0].w, sorted_sizes[0].h,
             sorted_sizes[0].count, sorted_sizes[1].w, sorted_sizes[1].h, sorted_sizes[1].count,
             sorted_sizes[2].w, sorted_sizes[2].h, sorted_sizes[2].count, rgba8_top.w,
             rgba8_top.h, rgba8_top.count, rgb8_top.w, rgb8_top.h, rgb8_top.count,
             m.surface_copy_handles, m.staging_overflows, m.reinterpret_hits,
             m.reinterpret_fallbacks, m.reinterpret_raw_bytes_calls, m.reinterpret_raw_bytes_slices,
             m.blit_from_upload, m.blit_from_download, m.blit_from_copy, m.blit_from_mipmaps,
             m.blit_from_reinterpret, m.blit_from_fb_fallback, m.blit_from_fill,
             m.heap_texture_allocs, m.standalone_texture_allocs, m.heap_count,
             m.heap_allocated_bytes, m.heap_used_bytes, m.memoryless_texture_allocs,
             m.memoryless_msaa_passes, m.msaa_inline_resolves, m.msaa_seed_passes,
             m.msaa_legacy_resolves, m.gpu_tex_decodes, m.gpu_etc2_uploads, m.gpu_etc1a4_decodes,
             m.gpu_d24s8_unpacks, m.cpu_tex_upload_fallbacks);
}

TextureRuntime::RuntimeMetrics TextureRuntime::GetRuntimeMetrics() const noexcept {
    RuntimeMetrics out = impl->metrics;
    u64 heap_count = 0;
    u64 heap_allocated = 0;
    u64 heap_used = 0;
    impl->rt_heap_pool.AccumulateStats(heap_count, heap_allocated, heap_used);
    impl->sampled_heap_pool.AccumulateStats(heap_count, heap_allocated, heap_used);
    out.heap_count = heap_count;
    out.heap_allocated_bytes = heap_allocated;
    out.heap_used_bytes = heap_used;
    const auto msaa = blit_helper.GetMSAAMetrics();
    out.msaa_inline_resolves = msaa.inline_resolves;
    out.msaa_legacy_resolves = msaa.legacy_resolves;
    out.msaa_seed_passes = msaa.seed_passes;
    return out;
}

void TextureRuntime::RecordFBBlitFallback() noexcept {
    ++impl->metrics.blit_from_fb_fallback;
}

void TextureRuntime::RecordFillBlit() noexcept {
    ++impl->metrics.blit_from_fill;
}

void TextureRuntime::RecordMemorylessMSAAPass() noexcept {
    ++impl->metrics.memoryless_msaa_passes;
}

id<MTLTexture> TextureRuntime::AllocateManagedTexture(MTLTextureDescriptor* desc,
                                                      bool is_render_target, bool is_memoryless,
                                                      NSString* label) {
    if (!device.IsValid() || !desc) {
        return nil;
    }
    @autoreleasepool {
        id<MTLTexture> tex = nil;
        if (is_memoryless) {
            tex = [device.GetDevice() newTextureWithDescriptor:desc];
            if (tex != nil) {
                ++impl->metrics.memoryless_texture_allocs;
            }
        } else {
            bool from_heap = false;
            TextureHeapPool& pool =
                is_render_target ? impl->rt_heap_pool : impl->sampled_heap_pool;
            tex = pool.Allocate(device, scheduler, desc, from_heap);
            if (tex != nil && from_heap) {
                ++impl->metrics.heap_texture_allocs;
            } else {
                tex = [device.GetDevice() newTextureWithDescriptor:desc];
                if (tex != nil) {
                    ++impl->metrics.standalone_texture_allocs;
                    device.AddResidencyAllocation(tex);
                }
            }
        }
        if (tex != nil && label != nil) {
            tex.label = label;
        }
        return tex;
    }
}

void TextureRuntime::RetireTexture(id<MTLTexture> texture) noexcept {
    if (texture == nil) {
        return;
    }
    if (texture.storageMode != MTLStorageModeMemoryless && texture.heap == nil) {
        device.RemoveResidencyAllocation(texture, scheduler.CurrentTick());
    }
}

u64 TextureRuntime::GetResourceTick() const noexcept {
    return scheduler.CurrentTick();
}

u64 TextureRuntime::GetResourceFreeTick() const noexcept {
    return scheduler.CompletedTick();
}

void TextureRuntime::Finish() {
    scheduler.Finish();
}

bool TextureRuntime::NeedsConversion(const Surface& surface) const {
    return surface.traits.needs_conversion;
}

bool TextureRuntime::TryUploadRawSurface(Surface& surface,
                                         const VideoCore::SurfaceParams& load_info,
                                         std::span<const u8> raw_data,
                                         const Common::Rectangle<u32>& sub_rect, u32 level) {
    if (!device.IsValid() || surface.custom_format != VideoCore::CustomPixelFormat::Invalid) {
        return false;
    }
    const u32 w = load_info.width;
    const u32 h = load_info.height;
    if (w == 0 || h == 0 || load_info.stride != w || level >= surface.levels ||
        sub_rect.GetWidth() != w || sub_rect.GetHeight() != h) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }
    const u32 bpp_bits = VideoCore::GetFormatBpp(load_info.pixel_format);
    if (bpp_bits == 0) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }
    const u64 expected_bytes = (static_cast<u64>(w) * h * bpp_bits) / 8ull;
    if (expected_bytes == 0 || raw_data.size() < expected_bytes ||
        expected_bytes > static_cast<u64>(UINT32_MAX)) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }
    if (load_info.is_tiled && ((w % 8u) != 0u || (h % 8u) != 0u)) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }

    const u32 level_w = std::max<u32>(surface.width >> level, 1u);
    const u32 level_h = std::max<u32>(surface.height >> level, 1u);
    if (sub_rect.right > level_w || sub_rect.top > level_h) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }

    id<MTLTexture> dst_tex = surface.Handle(0);
    if (!dst_tex) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }

    using VideoCore::PixelFormat;
    const PixelFormat fmt = load_info.pixel_format;
    const bool is_etc1 = (fmt == PixelFormat::ETC1);
    const bool is_etc1a4 = (fmt == PixelFormat::ETC1A4);
    const bool is_4bit = (fmt == PixelFormat::I4 || fmt == PixelFormat::A4);
    if ((is_etc1 || is_etc1a4 || is_4bit) && !load_info.is_tiled) {
        ++impl->metrics.cpu_tex_upload_fallbacks;
        return false;
    }

    @autoreleasepool {
        const u32 copy_bytes = static_cast<u32>(expected_bytes);
        const auto staging = FindStaging(copy_bytes, true);
        if (staging.mapped.size() < copy_bytes) {
            ++impl->metrics.cpu_tex_upload_fallbacks;
            return false;
        }
        std::memcpy(staging.mapped.data(), raw_data.data(), copy_bytes);

        id<MTLBuffer> src_buf = impl->pending_upload_transient
                                    ? impl->transient_upload_buffer
                                    : impl->upload_staging->GetBuffer();
        auto commit_upload_staging = [&](bool used) {
            if (!impl->pending_upload_transient) {
                impl->upload_staging->Commit(used ? copy_bytes : 0u);
            }
        };

        auto create_mip_view = [&]() -> id<MTLTexture> {
            if (level == 0 && dst_tex.mipmapLevelCount == 1 &&
                dst_tex.textureType == MTLTextureType2D) {
                return dst_tex;
            }
            return [dst_tex newTextureViewWithPixelFormat:dst_tex.pixelFormat
                                              textureType:MTLTextureType2D
                                                   levels:NSMakeRange(level, 1)
                                                   slices:NSMakeRange(0, 1)];
        };

        bool ok = false;
        if (is_etc1 && surface.IsNativeETC2()) {
            const u32 unflipped_y = level_h - sub_rect.top;
            if ((sub_rect.left % 4u) == 0u && (unflipped_y % 4u) == 0u) {
                const u64 etc2_bytes = static_cast<u64>(w >> 2u) * (h >> 2u) * 8ull;
                id<MTLBuffer> scratch = blit_helper.EnsureRawBytesScratchBuffer(etc2_bytes);
                if (scratch &&
                    blit_helper.RepackETC1ToETC2Buffer(src_buf, staging.offset, scratch, 0, w,
                                                       h)) {
                    if (id blit = AcquireBlitEncoder(scheduler)) {
                        ++impl->metrics.blit_from_upload;
                        const NSUInteger bpr = static_cast<NSUInteger>(w >> 2u) * 8u;
                        [blit copyFromBuffer:scratch
                                   sourceOffset:0
                              sourceBytesPerRow:bpr
                            sourceBytesPerImage:etc2_bytes
                                     sourceSize:MTLSizeMake(w, h, 1)
                                      toTexture:dst_tex
                               destinationSlice:0
                               destinationLevel:level
                              destinationOrigin:MTLOriginMake(sub_rect.left, unflipped_y, 0)
                                        options:MTLBlitOptionNone];
                        ++impl->metrics.gpu_etc2_uploads;
                        ok = true;
                    }
                }
            }
        } else if (is_etc1 || is_etc1a4) {
            if (dst_tex.pixelFormat == MTLPixelFormatRGBA8Unorm) {
                id<MTLTexture> dst_view = create_mip_view();
                if (dst_view &&
                    blit_helper.DecodeETC1ToRGBA8(src_buf, staging.offset, dst_view, sub_rect.left,
                                                  sub_rect.bottom, w, h, is_etc1a4)) {
                    if (is_etc1a4) {
                        ++impl->metrics.gpu_etc1a4_decodes;
                    }
                    ok = true;
                }
            }
        } else if (fmt == PixelFormat::RGB565 || fmt == PixelFormat::RGB5A1 ||
                   fmt == PixelFormat::RGBA4 || fmt == PixelFormat::D16) {
            const bool is_native_16 =
                (fmt == PixelFormat::D16) || device.SupportsPacked16BitFormats();
            if (is_native_16) {
                const u64 out_bytes = static_cast<u64>(w) * h * 2ull;
                id<MTLBuffer> scratch = blit_helper.EnsureRawBytesScratchBuffer(out_bytes);
                if (scratch &&
                    blit_helper.Unswizzle16BitToBuffer(src_buf, staging.offset, scratch, 0, w, h,
                                                       load_info.is_tiled)) {
                    if (id blit = AcquireBlitEncoder(scheduler)) {
                        ++impl->metrics.blit_from_upload;
                        [blit copyFromBuffer:scratch
                                   sourceOffset:0
                              sourceBytesPerRow:w * 2u
                            sourceBytesPerImage:out_bytes
                                     sourceSize:MTLSizeMake(w, h, 1)
                                      toTexture:dst_tex
                               destinationSlice:0
                               destinationLevel:level
                              destinationOrigin:MTLOriginMake(sub_rect.left, sub_rect.bottom, 0)
                                        options:MTLBlitOptionNone];
                        ok = true;
                    }
                }
            }
        } else if (fmt == PixelFormat::D24) {
            const u64 depth_bytes = static_cast<u64>(w) * h * 4ull;
            id<MTLBuffer> scratch = blit_helper.EnsureRawBytesScratchBuffer(depth_bytes);
            if (scratch &&
                blit_helper.UnpackD24ToBuffer(src_buf, staging.offset, scratch, 0, w, h,
                                              load_info.is_tiled)) {
                if (id blit = AcquireBlitEncoder(scheduler)) {
                    ++impl->metrics.blit_from_upload;
                    [blit copyFromBuffer:scratch
                               sourceOffset:0
                          sourceBytesPerRow:w * 4u
                        sourceBytesPerImage:depth_bytes
                                 sourceSize:MTLSizeMake(w, h, 1)
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:level
                          destinationOrigin:MTLOriginMake(sub_rect.left, sub_rect.bottom, 0)
                                    options:MTLBlitOptionNone];
                    ok = true;
                }
            }
        } else if (fmt == PixelFormat::D24S8) {
            const u64 depth_bytes = Common::AlignUp<u64>(static_cast<u64>(w) * h * 4ull, 16ull);
            const u32 stencil_bpr = Common::AlignUp(w, 4u);
            const u64 stencil_bytes = static_cast<u64>(stencil_bpr) * h;
            const u64 total_bytes = depth_bytes + stencil_bytes;
            id<MTLBuffer> scratch = blit_helper.EnsureRawBytesScratchBuffer(total_bytes);
            if (scratch &&
                blit_helper.UnpackD24S8ToBuffers(src_buf, staging.offset, scratch, 0, scratch,
                                                 depth_bytes, stencil_bpr, w, h,
                                                 load_info.is_tiled, true)) {
                if (id blit = AcquireBlitEncoder(scheduler)) {
                    ++impl->metrics.blit_from_upload;
                    const MTLOrigin origin = MTLOriginMake(sub_rect.left, sub_rect.bottom, 0);
                    const MTLSize size = MTLSizeMake(w, h, 1);
                    [blit copyFromBuffer:scratch
                               sourceOffset:0
                          sourceBytesPerRow:w * 4u
                        sourceBytesPerImage:static_cast<u64>(w) * h * 4ull
                                 sourceSize:size
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:level
                          destinationOrigin:origin
                                    options:MTLBlitOptionDepthFromDepthStencil];
                    [blit copyFromBuffer:scratch
                               sourceOffset:depth_bytes
                          sourceBytesPerRow:stencil_bpr
                        sourceBytesPerImage:stencil_bytes
                                 sourceSize:size
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:level
                          destinationOrigin:origin
                                    options:MTLBlitOptionStencilFromDepthStencil];
                    ++impl->metrics.gpu_d24s8_unpacks;
                    ok = true;
                }
            }
        } else {
            u32 fmt_idx = UINT32_MAX;
            switch (fmt) {
            case PixelFormat::RGBA8:
                fmt_idx = 0u;
                break;
            case PixelFormat::RGB8:
                fmt_idx = 1u;
                break;
            case PixelFormat::IA8:
                fmt_idx = 2u;
                break;
            case PixelFormat::RG8:
                fmt_idx = 3u;
                break;
            case PixelFormat::I8:
                fmt_idx = 4u;
                break;
            case PixelFormat::A8:
                fmt_idx = 5u;
                break;
            case PixelFormat::IA4:
                fmt_idx = 6u;
                break;
            case PixelFormat::I4:
                fmt_idx = 7u;
                break;
            case PixelFormat::A4:
                fmt_idx = 8u;
                break;
            default:
                break;
            }
            if (fmt_idx != UINT32_MAX && dst_tex.pixelFormat == MTLPixelFormatRGBA8Unorm) {
                id<MTLTexture> dst_view = create_mip_view();
                if (dst_view &&
                    blit_helper.DecodePicaTextureToRGBA8(src_buf, staging.offset, dst_view,
                                                         sub_rect.left, sub_rect.bottom, w, h,
                                                         fmt_idx, load_info.is_tiled)) {
                    ok = true;
                }
            }
        }

        if (!ok) {
            commit_upload_staging(false);
            ++impl->metrics.cpu_tex_upload_fallbacks;
            return false;
        }

        commit_upload_staging(true);
        ++impl->metrics.gpu_tex_decodes;

        const VideoCore::TextureBlit blit_info = {
            .src_level = level,
            .dst_level = level,
            .src_rect = sub_rect,
            .dst_rect = sub_rect * surface.res_scale,
        };
        if (surface.res_scale != 1) {
            if (surface.IsNativeETC2() || !blit_helper.Filter(surface, blit_info)) {
                surface.BlitScale(blit_info, true);
            }
        }
        if (surface.sample_count > 1 && !surface.IsMSAAMemoryless() &&
            surface.type != VideoCore::SurfaceType::Depth &&
            surface.type != VideoCore::SurfaceType::DepthStencil) {
            const VideoCore::TextureBlit msaa_blit = {
                .src_level = level,
                .dst_level = level,
                .src_rect = sub_rect * surface.res_scale,
                .dst_rect = sub_rect * surface.res_scale,
            };
            blit_helper.BlitColor(surface, surface, msaa_blit, false, true);
        }
        return true;
    }
}

id<MTLBuffer> TextureRuntime::GetTransientUploadBuffer(u32 size) {
    @autoreleasepool {
        if (!impl->transient_upload_buffer || impl->transient_upload_size < size) {
            if (impl->transient_upload_buffer != nil) {
                device.RemoveResidencyAllocation(impl->transient_upload_buffer,
                                                 scheduler.CurrentTick());
            }
            impl->transient_upload_buffer =
                [device.GetDevice() newBufferWithLength:std::max(size, 4096u)
                                                options:MTLResourceStorageModeShared |
                                                        MTLResourceCPUCacheModeWriteCombined];
            impl->transient_upload_buffer.label = @"MetalTransientUpload";
            device.AddResidencyAllocation(impl->transient_upload_buffer);
            impl->transient_upload_size = size;
        }
        return impl->transient_upload_buffer;
    }
}

VideoCore::StagingData TextureRuntime::FindStaging(u32 size, bool upload) {
    if (size == 0 || !device.IsValid()) {
        return {};
    }

    @autoreleasepool {
        if (upload) {
            if (size <= impl->upload_staging->GetSize()) {
                impl->pending_upload_transient = false;
                auto [mapped, offset, _] = impl->upload_staging->Map(size, 16);
                return VideoCore::StagingData{
                    .size = size,
                    .offset = static_cast<u32>(offset),
                    .mapped = std::span<u8>{mapped, size},
                };
            }
            impl->pending_upload_transient = true;
            ++impl->metrics.staging_overflows;
            scheduler.Finish();
            id<MTLBuffer> buf = GetTransientUploadBuffer(size);
            return VideoCore::StagingData{
                .size = size,
                .offset = 0,
                .mapped = std::span<u8>{static_cast<u8*>([buf contents]), size},
            };
        }

        if (size <= impl->download_staging->GetSize()) {
            impl->pending_download_transient = false;
            auto [mapped, offset, _] = impl->download_staging->Map(size, 16);
            return VideoCore::StagingData{
                .size = size,
                .offset = static_cast<u32>(offset),
                .mapped = std::span<u8>{mapped, size},
            };
        }

        impl->pending_download_transient = true;
        ++impl->metrics.staging_overflows;
        scheduler.Finish();
        if (!impl->transient_download_buffer || impl->transient_download_size < size) {
            if (impl->transient_download_buffer != nil) {
                device.RemoveResidencyAllocation(impl->transient_download_buffer,
                                                 scheduler.CurrentTick());
            }
            impl->transient_download_buffer =
                [device.GetDevice() newBufferWithLength:std::max(size, 4096u)
                                                options:MTLResourceStorageModeShared];
            impl->transient_download_buffer.label = @"MetalTransientDownload";
            device.AddResidencyAllocation(impl->transient_download_buffer);
            impl->transient_download_size = size;
        }
        return VideoCore::StagingData{
            .size = size,
            .offset = 0,
            .mapped =
                std::span<u8>{static_cast<u8*>([impl->transient_download_buffer contents]), size},
        };
    }
}

bool TextureRuntime::SupportsCustomFormat(VideoCore::CustomPixelFormat format) const {
    return device.GetTraits(format).native_supported;
}

bool TextureRuntime::CopyTextureBitsViaBuffer(id<MTLTexture> src_tex, u32 src_slice,
                                              u32 src_level, MTLOrigin src_origin,
                                              id<MTLTexture> dst_tex, u32 dst_slice, u32 dst_level,
                                              MTLOrigin dst_origin, MTLSize size) {
    if (!src_tex || !dst_tex || src_tex.sampleCount != 1 || dst_tex.sampleCount != 1) {
        return false;
    }
    if (size.width == 0 || size.height == 0 || size.depth == 0) {
        return true;
    }
    const u32 src_bpp = MTLPixelFormatBytesPerPixel(src_tex.pixelFormat);
    const u32 dst_bpp = MTLPixelFormatBytesPerPixel(dst_tex.pixelFormat);
    if (src_bpp == 0 || src_bpp != dst_bpp) {
        return false;
    }
    const u64 src_mip_w = std::max<u64>(src_tex.width >> src_level, 1u);
    const u64 src_mip_h = std::max<u64>(src_tex.height >> src_level, 1u);
    const u64 dst_mip_w = std::max<u64>(dst_tex.width >> dst_level, 1u);
    const u64 dst_mip_h = std::max<u64>(dst_tex.height >> dst_level, 1u);
    if (src_origin.x + size.width > src_mip_w || src_origin.y + size.height > src_mip_h ||
        dst_origin.x + size.width > dst_mip_w || dst_origin.y + size.height > dst_mip_h) {
        return false;
    }

    @autoreleasepool {
        const u32 bpr = static_cast<u32>(size.width) * src_bpp;
        const u64 total_bytes = static_cast<u64>(bpr) * size.height;
        if (!impl->reinterpret_scratch_buffer || impl->reinterpret_scratch_size < total_bytes) {
            if (impl->reinterpret_scratch_buffer != nil) {
                device.RemoveResidencyAllocation(impl->reinterpret_scratch_buffer,
                                                 scheduler.CurrentTick());
            }
            impl->reinterpret_scratch_buffer = [device.GetDevice()
                newBufferWithLength:std::max<u64>(total_bytes, 4096ull)
                            options:MTLResourceStorageModePrivate];
            if (!impl->reinterpret_scratch_buffer) {
                return false;
            }
            impl->reinterpret_scratch_buffer.label = @"MetalReinterpretScratch";
            device.AddResidencyAllocation(impl->reinterpret_scratch_buffer);
            impl->reinterpret_scratch_size = impl->reinterpret_scratch_buffer.length;
        }

        id blit = AcquireBlitEncoder(scheduler);
        if (!blit) {
            return false;
        }
        ++impl->metrics.blit_from_reinterpret;
        [blit copyFromTexture:src_tex
                         sourceSlice:src_slice
                         sourceLevel:src_level
                        sourceOrigin:src_origin
                          sourceSize:size
                            toBuffer:impl->reinterpret_scratch_buffer
                   destinationOffset:0
              destinationBytesPerRow:bpr
            destinationBytesPerImage:total_bytes];
        [blit copyFromBuffer:impl->reinterpret_scratch_buffer
                   sourceOffset:0
              sourceBytesPerRow:bpr
            sourceBytesPerImage:total_bytes
                     sourceSize:size
                      toTexture:dst_tex
               destinationSlice:dst_slice
               destinationLevel:dst_level
              destinationOrigin:dst_origin];
        return true;
    }
}

bool TextureRuntime::Reinterpret(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::Reinterpret"};
    if (source.pixel_format == VideoCore::PixelFormat::D24S8 &&
        dest.pixel_format == VideoCore::PixelFormat::RGBA8) {
        if (blit_helper.ConvertD24S8ToRGBA8(source, dest, copy)) {
            ++impl->metrics.reinterpret_hits;
            return true;
        }
        ++impl->metrics.reinterpret_fallbacks;
        return false;
    }
    if (IsColor16Format(source.pixel_format) && IsColor16Format(dest.pixel_format)) {
        if (blit_helper.ReinterpretColor16(source, dest, copy)) {
            ++impl->metrics.reinterpret_hits;
            return true;
        }
        ++impl->metrics.reinterpret_fallbacks;
        return false;
    }
    if (!source.traits.needs_conversion && !dest.traits.needs_conversion &&
        source.type == dest.type) {
        @autoreleasepool {
            id<MTLTexture> src_tex = source.Handle(1);
            id<MTLTexture> dst_tex = dest.Handle(1);
            if (src_tex && dst_tex) {
                if (source.sample_count > 1 || dest.sample_count > 1) {
                    if (source.IsMSAAMemoryless() || dest.IsMSAAMemoryless()) {
                        if (source.sample_count > 1) {
                            ResolveTexture(source, copy.src_level, copy.src_layer);
                        }
                        if (src_tex.pixelFormat == dst_tex.pixelFormat) {
                            id blit = AcquireBlitEncoder(scheduler);
                            if (blit) {
                                ++impl->metrics.blit_from_reinterpret;
                                [blit copyFromTexture:src_tex
                                                 sourceSlice:copy.src_layer
                                                 sourceLevel:copy.src_level
                                                sourceOrigin:MTLOriginMake(copy.src_offset.x,
                                                                           copy.src_offset.y, 0)
                                                  sourceSize:MTLSizeMake(copy.extent.width,
                                                                         copy.extent.height, 1)
                                                   toTexture:dst_tex
                                            destinationSlice:copy.dst_layer
                                            destinationLevel:copy.dst_level
                                           destinationOrigin:MTLOriginMake(copy.dst_offset.x,
                                                                           copy.dst_offset.y, 0)];
                                if (!dest.IsMSAAMemoryless() && dest.sample_count > 1) {
                                    const VideoCore::TextureBlit msaa_blit{
                                        .src_level = copy.dst_level,
                                        .dst_level = copy.dst_level,
                                        .src_layer = copy.dst_layer,
                                        .dst_layer = copy.dst_layer,
                                        .src_rect = {copy.dst_offset.x,
                                                     copy.dst_offset.y + copy.extent.height,
                                                     copy.dst_offset.x + copy.extent.width,
                                                     copy.dst_offset.y},
                                        .dst_rect = {copy.dst_offset.x,
                                                     copy.dst_offset.y + copy.extent.height,
                                                     copy.dst_offset.x + copy.extent.width,
                                                     copy.dst_offset.y},
                                    };
                                    blit_helper.BlitColor(dest, dest, msaa_blit, false, true);
                                    dest.SetMSAANeedsResolve(false);
                                }
                                ++impl->metrics.reinterpret_hits;
                                return true;
                            }
                        }
                    } else if (source.sample_count == dest.sample_count &&
                               src_tex.pixelFormat == dst_tex.pixelFormat) {
                        id<MTLTexture> src_ms = source.Handle(3);
                        id<MTLTexture> dst_ms = dest.Handle(3);
                        if (src_ms && dst_ms && src_ms.pixelFormat == dst_ms.pixelFormat &&
                            src_ms.sampleCount == dst_ms.sampleCount) {
                            id blit = AcquireBlitEncoder(scheduler);
                            if (blit) {
                                ++impl->metrics.blit_from_reinterpret;
                                [blit copyFromTexture:src_ms
                                                 sourceSlice:copy.src_layer
                                                 sourceLevel:copy.src_level
                                                sourceOrigin:MTLOriginMake(copy.src_offset.x,
                                                                           copy.src_offset.y, 0)
                                                  sourceSize:MTLSizeMake(copy.extent.width,
                                                                         copy.extent.height, 1)
                                                   toTexture:dst_ms
                                            destinationSlice:copy.dst_layer
                                            destinationLevel:copy.dst_level
                                           destinationOrigin:MTLOriginMake(copy.dst_offset.x,
                                                                           copy.dst_offset.y, 0)];
                                [blit copyFromTexture:src_tex
                                                 sourceSlice:copy.src_layer
                                                 sourceLevel:copy.src_level
                                                sourceOrigin:MTLOriginMake(copy.src_offset.x,
                                                                           copy.src_offset.y, 0)
                                                  sourceSize:MTLSizeMake(copy.extent.width,
                                                                         copy.extent.height, 1)
                                                   toTexture:dst_tex
                                            destinationSlice:copy.dst_layer
                                            destinationLevel:copy.dst_level
                                           destinationOrigin:MTLOriginMake(copy.dst_offset.x,
                                                                           copy.dst_offset.y, 0)];
                                ++impl->metrics.reinterpret_hits;
                                return true;
                            }
                        }
                    }
                    ++impl->metrics.reinterpret_fallbacks;
                    return false;
                }

                if (src_tex.pixelFormat == dst_tex.pixelFormat) {
                    if (CopyTexturesInternal(source, dest, std::array{copy}, true)) {
                        ++impl->metrics.reinterpret_hits;
                        return true;
                    }
                } else if (!source.traits.is_compressed && !dest.traits.is_compressed &&
                           !source.traits.is_depth && !dest.traits.is_depth) {
                    if (CopyTextureBitsViaBuffer(
                            src_tex, copy.src_layer, copy.src_level,
                            MTLOriginMake(copy.src_offset.x, copy.src_offset.y, 0), dst_tex,
                            copy.dst_layer, copy.dst_level,
                            MTLOriginMake(copy.dst_offset.x, copy.dst_offset.y, 0),
                            MTLSizeMake(copy.extent.width, copy.extent.height, 1))) {
                        ++impl->metrics.reinterpret_hits;
                        return true;
                    }
                }
            }
        }
    }
    ++impl->metrics.reinterpret_fallbacks;
    LOG_DEBUG(Render_Metal, "Unimplemented reinterpret {} -> {}",
              static_cast<u32>(source.pixel_format), static_cast<u32>(dest.pixel_format));
    return false;
}

bool TextureRuntime::ReinterpretRawBytes(Surface& dst, const VideoCore::SurfaceParams& params,
                                         std::span<const RawByteReinterpretSource> sources) {
    const auto is_supported_raw_fmt = [](VideoCore::PixelFormat fmt) noexcept {
        return fmt == VideoCore::PixelFormat::RGBA8 || fmt == VideoCore::PixelFormat::RGB8;
    };

    if (sources.empty() || params.size == 0 || params.width == 0 || params.height == 0 ||
        params.width != params.stride) {
        return false;
    }
    if (dst.type != VideoCore::SurfaceType::Color || !is_supported_raw_fmt(dst.pixel_format) ||
        params.pixel_format != dst.pixel_format || params.is_tiled != dst.is_tiled ||
        dst.IsCustom() || Settings::values.custom_textures.GetValue()) {
        return false;
    }
    if (params.is_tiled &&
        ((params.width % 8u) != 0u || (params.height % 8u) != 0u || (params.stride % 8u) != 0u)) {
        return false;
    }

    const u32 dst_bpp = dst.GetFormatBpp() / 8u;
    if (static_cast<u64>(params.width) * params.height * dst_bpp != params.size) {
        return false;
    }

    const u32 dst_level = dst.LevelOf(params.addr);
    if (dst_level >= dst.levels) {
        return false;
    }
    const u32 dst_level_w = std::max<u32>(dst.width >> dst_level, 1u);
    const u32 dst_level_h = std::max<u32>(dst.height >> dst_level, 1u);
    const auto dst_rect = dst.GetSubRect(params);
    if (dst_rect.left != 0 || dst_rect.GetWidth() != params.width ||
        dst_rect.GetHeight() != params.height || dst_rect.right > dst_level_w ||
        dst_rect.top > dst_level_h) {
        return false;
    }

    const bool use_filter =
        (Settings::values.texture_filter.GetValue() != Settings::TextureFilter::NoFilter) &&
        (dst.res_scale > 1u);
    const u32 dst_tex_idx = (!use_filter && dst.res_scale > 1u) ? 1u : 0u;
    if (!dst.Handle(dst_tex_idx) || (use_filter && !dst.Handle(1)) ||
        (dst.sample_count > 1u && !dst.Handle(3))) {
        return false;
    }

    struct PreparedEncodeSlice {
        Surface* src{nullptr};
        bool is_d24s8{false};
        u32 level{0};
        u32 first_pixel{0};
        u32 pixel_count{0};
        u32 stride_lod{0};
        u32 level_w{0};
        u32 level_h{0};
        u32 dst_byte_offset{0};
    };
    std::vector<PreparedEncodeSlice> prepared;
    prepared.reserve(sources.size());

    bool has_self_source = false;
    u64 covered_bytes = 0;
    for (const auto& s : sources) {
        if (!s.src || s.src_start >= s.src_end) {
            return false;
        }
        const Surface& src = *s.src;
        const bool is_color_src =
            src.type == VideoCore::SurfaceType::Color && is_supported_raw_fmt(src.pixel_format);
        const bool is_d24s8_src = src.type == VideoCore::SurfaceType::DepthStencil &&
                                  src.pixel_format == VideoCore::PixelFormat::D24S8;
        if ((!is_color_src && !is_d24s8_src) || src.IsCustom() || src.width != src.stride) {
            return false;
        }
        if (is_d24s8_src && src.sample_count > 1u) {
            return false;
        }
        if (s.src == &dst) {
            has_self_source = true;
        }
        const u32 src_level = src.LevelOf(s.src_start);
        if (src_level != src.LevelOf(s.src_end - 1u) || src_level >= src.levels) {
            return false;
        }
        const PAddr level_addr = src.mipmap_offsets[src_level];
        if (s.src_start < level_addr || s.src_end > src.end) {
            return false;
        }
        const u32 src_bpp = src.GetFormatBpp() / 8u;
        const PAddr level_byte_offset = s.src_start - level_addr;
        const PAddr byte_len = s.src_end - s.src_start;
        if ((level_byte_offset % src_bpp) != 0u || (byte_len % src_bpp) != 0u) {
            return false;
        }
        const u32 stride_lod = src.stride >> src_level;
        const u32 level_w = std::max<u32>(src.width >> src_level, 1u);
        const u32 level_h = std::max<u32>(src.height >> src_level, 1u);
        if (stride_lod == 0 || level_w == 0 || level_h == 0) {
            return false;
        }
        if (src.is_tiled && ((stride_lod % 8u) != 0u || (level_h % 8u) != 0u)) {
            return false;
        }
        if (static_cast<u64>(s.dst_byte_offset) + byte_len > params.size) {
            return false;
        }
        const u32 src_tex_idx = src.res_scale > 1u ? 1u : 0u;
        if (!src.Handle(src_tex_idx) || (is_d24s8_src && !src.StencilView(src_tex_idx))) {
            return false;
        }

        prepared.push_back(PreparedEncodeSlice{
            .src = s.src,
            .is_d24s8 = is_d24s8_src,
            .level = src_level,
            .first_pixel = static_cast<u32>(level_byte_offset / src_bpp),
            .pixel_count = static_cast<u32>(byte_len / src_bpp),
            .stride_lod = stride_lod,
            .level_w = level_w,
            .level_h = level_h,
            .dst_byte_offset = s.dst_byte_offset,
        });
        covered_bytes += byte_len;
    }

    if (covered_bytes != params.size) {
        return false;
    }

    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::ReinterpretRawBytes ({})",
                           prepared.size()};
    @autoreleasepool {
        // Resolve any MSAA dirty sources before opening the serial compute encoder.
        for (const auto& slice : prepared) {
            if (slice.src->sample_count > 1u) {
                blit_helper.ResolveTexture(*slice.src, slice.level, 0);
            }
        }

        id<MTLBuffer> raw_buffer = blit_helper.EnsureRawBytesScratchBuffer(params.size);
        if (!raw_buffer) {
            return false;
        }

        for (const auto& slice : prepared) {
            const bool encoded =
                slice.is_d24s8
                    ? blit_helper.EncodeD24S8ToRawBytes(
                          *slice.src, slice.level, slice.first_pixel, slice.pixel_count,
                          slice.stride_lod, slice.level_w, slice.level_h, slice.dst_byte_offset,
                          raw_buffer)
                    : blit_helper.EncodeSurfaceToRawBytes(
                          *slice.src, slice.level, slice.first_pixel, slice.pixel_count,
                          slice.stride_lod, slice.level_w, slice.level_h, slice.dst_byte_offset,
                          raw_buffer);
            if (!encoded) {
                return false;
            }
        }

        if (has_self_source) {
            // End the encode compute encoder so Decode writes to dst in a separate encoder
            // without a read/write texture hazard on the same MTLTexture.
            scheduler.EndEncoding();
        }

        const u32 write_scale = use_filter ? 1u : std::max<u32>(dst.res_scale, 1u);
        if (!blit_helper.DecodeRawBytesToSurface(dst, dst_level, dst_tex_idx, dst_rect, params.width,
                                                 params.height, params.stride, write_scale,
                                                 params.is_tiled, raw_buffer)) {
            return false;
        }

        if (use_filter) {
            const VideoCore::TextureBlit blit_info{
                .src_level = dst_level,
                .dst_level = dst_level,
                .src_rect = dst_rect,
                .dst_rect = dst_rect * dst.res_scale,
            };
            if (!blit_helper.Filter(dst, blit_info)) {
                dst.BlitScale(blit_info, true);
            }
        }

        if (dst.sample_count > 1u) {
            const VideoCore::TextureBlit msaa_blit{
                .src_level = dst_level,
                .dst_level = dst_level,
                .src_rect = dst_rect * dst.res_scale,
                .dst_rect = dst_rect * dst.res_scale,
            };
            blit_helper.BlitColor(dst, dst, msaa_blit, false, true);
        }

        ++impl->metrics.reinterpret_raw_bytes_calls;
        impl->metrics.reinterpret_raw_bytes_slices += prepared.size();
        return true;
    }
}

void TextureRuntime::ClearTexture(Surface& surface, const VideoCore::TextureClear& clear) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::ClearTexture"};
    if (surface.sample_count > 1 && surface.IsMSAAMemoryless()) {
        // Clear straight into the memoryless MSAA tile buffer with inline resolve to Handle(1) so
        // subsequent draws coalesce into the cleared pass with zero seed blit.
        blit_helper.ClearSubRect(surface, clear, true);
        return;
    }
    blit_helper.ClearSubRect(surface, clear, false);
    if (surface.sample_count > 1) {
        blit_helper.ClearSubRect(surface, clear, true);
    }
}

bool TextureRuntime::CopyTextures(Surface& source, Surface& dest,
                                  std::span<const VideoCore::TextureCopy> copies) {
    return CopyTexturesInternal(source, dest, copies, false);
}

bool TextureRuntime::CopyTexturesInternal(Surface& source, Surface& dest,
                                          std::span<const VideoCore::TextureCopy> copies,
                                          bool from_reinterpret) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::CopyTextures ({})",
                           copies.size()};
    @autoreleasepool {
        id<MTLTexture> src_tex = source.Handle(1);
        id<MTLTexture> dst_tex = dest.Handle(1);
        if (!src_tex || !dst_tex) {
            return false;
        }

        if (src_tex.pixelFormat != dst_tex.pixelFormat ||
            src_tex.sampleCount != dst_tex.sampleCount) {
            for (const auto& copy : copies) {
                const VideoCore::TextureBlit blit{
                    .src_level = copy.src_level,
                    .dst_level = copy.dst_level,
                    .src_layer = copy.src_layer,
                    .dst_layer = copy.dst_layer,
                    .src_rect = {copy.src_offset.x, copy.src_offset.y + copy.extent.height,
                                 copy.src_offset.x + copy.extent.width, copy.src_offset.y},
                    .dst_rect = {copy.dst_offset.x, copy.dst_offset.y + copy.extent.height,
                                 copy.dst_offset.x + copy.extent.width, copy.dst_offset.y},
                };
                if (!BlitTextures(source, dest, blit)) {
                    return false;
                }
            }
            return true;
        }

        id blit = AcquireBlitEncoder(scheduler);
        if (!blit) {
            return false;
        }
        if (from_reinterpret) {
            ++impl->metrics.blit_from_reinterpret;
        } else {
            ++impl->metrics.blit_from_copy;
        }

        for (const auto& copy : copies) {
            [blit copyFromTexture:src_tex
                             sourceSlice:copy.src_layer
                             sourceLevel:copy.src_level
                            sourceOrigin:MTLOriginMake(copy.src_offset.x, copy.src_offset.y, 0)
                              sourceSize:MTLSizeMake(copy.extent.width, copy.extent.height, 1)
                               toTexture:dst_tex
                        destinationSlice:copy.dst_layer
                        destinationLevel:copy.dst_level
                       destinationOrigin:MTLOriginMake(copy.dst_offset.x, copy.dst_offset.y, 0)];
        }
        return true;
    }
}

bool TextureRuntime::BlitTextures(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::BlitTextures"};
    if (source.type == VideoCore::SurfaceType::Depth ||
        source.type == VideoCore::SurfaceType::DepthStencil) {
        return blit_helper.BlitDepthStencil(source, dest, blit);
    }
    return blit_helper.BlitColor(source, dest, blit);
}

void TextureRuntime::GenerateMipmaps(Surface& surface) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::GenerateMipmaps"};
    @autoreleasepool {
        if (surface.traits.is_depth || surface.traits.is_compressed) {
            return;
        }
        const auto gen = [&](u32 idx) {
            id<MTLTexture> tex = surface.Handle(idx);
            if (!tex || tex.mipmapLevelCount <= 1 || tex.sampleCount > 1) {
                return;
            }
            if (id blit = AcquireBlitEncoder(scheduler)) {
                ++impl->metrics.blit_from_mipmaps;
                [blit generateMipmapsForTexture:tex];
            }
        };
        gen(1);
        if (surface.HasNormalMap()) {
            gen(2);
        }
    }
}

struct Surface::Impl {
    TextureRuntime* runtime = nullptr;
    std::array<id<MTLTexture>, 4> textures{};
    std::array<id<MTLTexture>, 4> stencil_views{};
    id<MTLTexture> copy_texture = nil;
    bool msaa_is_memoryless = false;
    bool msaa_needs_resolve = false;
    bool is_unflipped_etc2 = false;

    ~Impl() {
        if (runtime == nullptr) {
            return;
        }
        for (std::size_t i = 0; i < textures.size(); ++i) {
            if (textures[i] != nil) {
                runtime->RetireTexture(textures[i]);
                textures[i] = nil;
            }
        }
        if (copy_texture != nil) {
            runtime->RetireTexture(copy_texture);
            copy_texture = nil;
        }
    }
};

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits},
      impl{std::make_unique<Impl>()},
      device{&runtime_.GetDevice()},
      runtime{&runtime_},
      traits{device->GetTraits(pixel_format)} {
    impl->runtime = &runtime_;
    if (pixel_format == VideoCore::PixelFormat::Invalid) {
        return;
    }

    sample_count = ClampSampleCount(*device, sample_count);

    @autoreleasepool {
        const MTLPixelFormat mtl_fmt = static_cast<MTLPixelFormat>(traits.mtl_pixel_format);
        const MTLTextureType tex_type = texture_type == VideoCore::TextureType::CubeMap
                                            ? MTLTextureTypeCube
                                            : MTLTextureType2D;

        const bool use_native_etc2 =
            (pixel_format == VideoCore::PixelFormat::ETC1 &&
             texture_type == VideoCore::TextureType::Texture2D && is_tiled && (width % 8u) == 0u &&
             (height % 8u) == 0u && device->SupportsETC2());
        const MTLPixelFormat base_mtl_fmt =
            use_native_etc2 ? MTLPixelFormatETC2_RGB8
                            : static_cast<MTLPixelFormat>(traits.mtl_pixel_format);
        const bool base_is_compressed = use_native_etc2 || traits.is_compressed;
        impl->is_unflipped_etc2 = use_native_etc2;

        impl->textures[0] = AllocateTexture(*runtime, base_mtl_fmt, tex_type, width, height, levels,
                                            1, traits.is_depth, traits.is_stencil,
                                            base_is_compressed, false,
                                            use_native_etc2 ? @"SurfaceETC2" : @"SurfaceUnscaled");
        impl->stencil_views[0] = CreateStencilViewIfNeeded(impl->textures[0], traits.is_stencil);

        if (res_scale != 1) {
            const MTLPixelFormat scaled_mtl_fmt =
                use_native_etc2 ? MTLPixelFormatRGBA8Unorm
                                : static_cast<MTLPixelFormat>(traits.mtl_pixel_format);
            const bool scaled_is_compressed = use_native_etc2 ? false : traits.is_compressed;
            impl->textures[1] = AllocateTexture(*runtime, scaled_mtl_fmt, tex_type,
                                                GetScaledWidth(), GetScaledHeight(), levels, 1,
                                                traits.is_depth, traits.is_stencil,
                                                scaled_is_compressed, false, @"SurfaceScaled");
            impl->stencil_views[1] =
                CreateStencilViewIfNeeded(impl->textures[1], traits.is_stencil);
        }

        if (sample_count > 1) {
            const bool use_memoryless =
                ShouldUseMemorylessMSAA(*device, sample_count, traits, type);
            impl->textures[3] = AllocateTexture(
                *runtime, mtl_fmt, MTLTextureType2DMultisample, GetScaledWidth(), GetScaledHeight(),
                levels, sample_count, traits.is_depth, traits.is_stencil, traits.is_compressed,
                use_memoryless, use_memoryless ? @"SurfaceMSAAMemoryless" : @"SurfaceMSAA");
            impl->msaa_is_memoryless =
                (impl->textures[3] != nil &&
                 impl->textures[3].storageMode == MTLStorageModeMemoryless);
            impl->stencil_views[3] = impl->msaa_is_memoryless
                                         ? nil
                                         : CreateStencilViewIfNeeded(impl->textures[3],
                                                                     traits.is_stencil);
        }
    }
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceBase& surface,
                 const VideoCore::Material* mat)
    : SurfaceBase{surface},
      impl{std::make_unique<Impl>()},
      device{&runtime_.GetDevice()},
      runtime{&runtime_},
      traits{device->GetTraits(mat ? mat->format : VideoCore::CustomPixelFormat::Invalid)} {
    impl->runtime = &runtime_;
    if (!mat || !runtime->SupportsCustomFormat(mat->format)) {
        return;
    }

    sample_count = ClampSampleCount(*device, sample_count);
    custom_format = mat->format;
    material = mat;

    @autoreleasepool {
        const MTLPixelFormat mtl_fmt = static_cast<MTLPixelFormat>(traits.mtl_pixel_format);
        const MTLTextureType tex_type = texture_type == VideoCore::TextureType::CubeMap
                                            ? MTLTextureTypeCube
                                            : MTLTextureType2D;

        impl->textures[0] =
            AllocateTexture(*runtime, mtl_fmt, tex_type, mat->width, mat->height, levels, 1, false,
                            false, traits.is_compressed, false, @"CustomSurfaceBase");
        if (res_scale != 1) {
            impl->textures[1] =
                AllocateTexture(*runtime, MTLPixelFormatRGBA8Unorm, tex_type, mat->width,
                                mat->height, levels, 1, false, false, false, false,
                                @"CustomSurfaceScaled");
        }
        if (mat->Map(VideoCore::MapType::Normal)) {
            impl->textures[2] =
                AllocateTexture(*runtime, mtl_fmt, tex_type, mat->width, mat->height, levels, 1,
                                false, false, traits.is_compressed, false, @"CustomSurfaceNormal");
        }
        if (sample_count > 1) {
            const FormatTraits msaa_traits = device->GetTraits(VideoCore::PixelFormat::RGBA8);
            const bool use_memoryless =
                ShouldUseMemorylessMSAA(*device, sample_count, msaa_traits, type);
            impl->textures[3] = AllocateTexture(
                *runtime, MTLPixelFormatRGBA8Unorm, MTLTextureType2DMultisample, mat->width,
                mat->height, levels, sample_count, false, false, false, use_memoryless,
                use_memoryless ? @"CustomSurfaceMSAAMemoryless" : @"CustomSurfaceMSAA");
            impl->msaa_is_memoryless =
                (impl->textures[3] != nil &&
                 impl->textures[3].storageMode == MTLStorageModeMemoryless);
        }
    }
}

Surface::~Surface() = default;
Surface::Surface(Surface&&) noexcept = default;
Surface& Surface::operator=(Surface&&) noexcept = default;

bool Surface::HasNormalMap() const noexcept {
    return impl && impl->textures[2] != nil;
}

bool Surface::IsNativeETC2() const noexcept {
    return impl && impl->is_unflipped_etc2;
}

bool Surface::UsesUnflippedETC2() const noexcept {
    return impl && impl->is_unflipped_etc2 && res_scale == 1;
}

bool Surface::IsMSAAMemoryless() const noexcept {
    return impl && impl->msaa_is_memoryless;
}

bool Surface::MSAANeedsResolve() const noexcept {
    return impl && impl->msaa_needs_resolve;
}

void Surface::SetMSAANeedsResolve(bool dirty) noexcept {
    if (impl) {
        impl->msaa_needs_resolve = dirty;
    }
}

id<MTLTexture> Surface::Handle(u32 index) const noexcept {
    if (!impl) {
        return nil;
    }
    if (index < impl->textures.size() && impl->textures[index]) {
        return impl->textures[index];
    }
    return impl->textures[0];
}

id<MTLTexture> Surface::StencilView(u32 index) const noexcept {
    if (!impl) {
        return nil;
    }
    if (index < impl->stencil_views.size() && impl->stencil_views[index]) {
        return impl->stencil_views[index];
    }
    return impl->stencil_views[0];
}

MTLPixelFormat Surface::GetMTLPixelFormat(u32 index) const noexcept {
    id<MTLTexture> tex = Handle(index);
    return tex ? tex.pixelFormat : MTLPixelFormatInvalid;
}

id<MTLTexture> Surface::CopyHandle() noexcept {
    const DebugScope scope{*runtime, Common::Vec4f{}, "Surface::CopyHandle"};
    ++runtime->impl->metrics.surface_copy_handles;
    @autoreleasepool {
        id<MTLTexture> src = Handle(1);
        if (!src) {
            return nil;
        }
        if (!impl->copy_texture || impl->copy_texture.width != src.width ||
            impl->copy_texture.height != src.height ||
            impl->copy_texture.pixelFormat != src.pixelFormat) {
            if (impl->copy_texture != nil) {
                runtime->RetireTexture(impl->copy_texture);
            }
            impl->copy_texture = AllocateTexture(
                *runtime, src.pixelFormat, src.textureType, static_cast<u32>(src.width),
                static_cast<u32>(src.height), levels, 1, traits.is_depth, traits.is_stencil,
                traits.is_compressed, false, @"SurfaceCopy");
        }

        if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
            const NSUInteger slices =
                src.textureType == MTLTextureTypeCube ? 6 : src.arrayLength;
            for (u32 level = 0; level < levels; ++level) {
                const u32 lw = std::max<u32>(static_cast<u32>(src.width) >> level, 1u);
                const u32 lh = std::max<u32>(static_cast<u32>(src.height) >> level, 1u);
                for (NSUInteger slice = 0; slice < slices; ++slice) {
                    [blit copyFromTexture:src
                                     sourceSlice:slice
                                     sourceLevel:level
                                    sourceOrigin:MTLOriginMake(0, 0, 0)
                                      sourceSize:MTLSizeMake(lw, lh, 1)
                                       toTexture:impl->copy_texture
                                destinationSlice:slice
                                destinationLevel:level
                               destinationOrigin:MTLOriginMake(0, 0, 0)];
                }
            }
        }
        return impl->copy_texture;
    }
}

void Surface::Upload(const VideoCore::BufferTextureCopy& upload,
                     const VideoCore::StagingData& staging) {
    const DebugScope scope{*runtime, Common::Vec4f{}, "Surface::Upload"};
    @autoreleasepool {
        id<MTLTexture> dst_tex = Handle(0);
        if (!dst_tex || upload.buffer_size == 0) {
            if (!runtime->impl->pending_upload_transient) {
                runtime->impl->upload_staging->Commit(0);
            }
            return;
        }

        const u32 unscaled_w = upload.texture_rect.GetWidth();
        const u32 unscaled_h = upload.texture_rect.GetHeight();
        const MTLOrigin origin =
            MTLOriginMake(upload.texture_rect.left, upload.texture_rect.bottom, 0);
        const MTLSize size = MTLSizeMake(unscaled_w, unscaled_h, 1);

        if (pixel_format == VideoCore::PixelFormat::D24S8) {
            const u32 pixel_count = unscaled_w * unscaled_h;
            const u64 depth_bytes = Common::AlignUp<u64>(static_cast<u64>(pixel_count) * 4ull, 16ull);
            const u32 stencil_bpr = Common::AlignUp(unscaled_w, 4u);
            const u64 stencil_bytes = static_cast<u64>(stencil_bpr) * unscaled_h;
            const u64 total_bytes = depth_bytes + stencil_bytes;

            id<MTLBuffer> src_buf = runtime->impl->pending_upload_transient
                                        ? runtime->impl->transient_upload_buffer
                                        : runtime->impl->upload_staging->GetBuffer();
            id<MTLBuffer> gpu_scratch =
                runtime->blit_helper.EnsureRawBytesScratchBuffer(total_bytes);
            if (src_buf && gpu_scratch &&
                runtime->blit_helper.UnpackD24S8ToBuffers(
                    src_buf, upload.buffer_offset, gpu_scratch, 0, gpu_scratch, depth_bytes,
                    stencil_bpr, unscaled_w, unscaled_h, false, false)) {
                if (!runtime->impl->pending_upload_transient) {
                    runtime->impl->upload_staging->Commit(upload.buffer_size);
                }
                if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
                    ++runtime->impl->metrics.blit_from_upload;
                    [blit copyFromBuffer:gpu_scratch
                               sourceOffset:0
                          sourceBytesPerRow:unscaled_w * 4
                        sourceBytesPerImage:static_cast<u64>(pixel_count) * 4ull
                                 sourceSize:size
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:upload.texture_level
                          destinationOrigin:origin
                                    options:MTLBlitOptionDepthFromDepthStencil];

                    [blit copyFromBuffer:gpu_scratch
                               sourceOffset:depth_bytes
                          sourceBytesPerRow:stencil_bpr
                        sourceBytesPerImage:stencil_bytes
                                 sourceSize:size
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:upload.texture_level
                          destinationOrigin:origin
                                    options:MTLBlitOptionStencilFromDepthStencil];
                }
                ++runtime->impl->metrics.gpu_d24s8_unpacks;
            } else {
                id<MTLBuffer> unpack_buf = nil;
                u64 unpack_offset = 0;
                u8* unpack_ptr = nullptr;
                bool transient_unpack = false;

                if (total_bytes <= runtime->impl->depth_unpack_buffer->GetSize()) {
                    auto [ptr, offset, _] =
                        runtime->impl->depth_unpack_buffer->Map(total_bytes, 16);
                    unpack_buf = runtime->impl->depth_unpack_buffer->GetBuffer();
                    unpack_offset = offset;
                    unpack_ptr = ptr;
                } else {
                    transient_unpack = true;
                    unpack_buf = runtime->GetTransientUploadBuffer(static_cast<u32>(total_bytes));
                    unpack_ptr = static_cast<u8*>([unpack_buf contents]);
                }

                const u32* src_d24s8 = reinterpret_cast<const u32*>(staging.mapped.data());
                f32* dst_depth = reinterpret_cast<f32*>(unpack_ptr);
                u8* dst_stencil = unpack_ptr + depth_bytes;

                for (u32 y = 0; y < unscaled_h; ++y) {
                    for (u32 x = 0; x < unscaled_w; ++x) {
                        const u32 packed = src_d24s8[static_cast<std::size_t>(y) * unscaled_w + x];
                        dst_depth[static_cast<std::size_t>(y) * unscaled_w + x] =
                            static_cast<f32>(packed >> 8) / 16777215.0f;
                        dst_stencil[static_cast<std::size_t>(y) * stencil_bpr + x] =
                            static_cast<u8>(packed & 0xFFu);
                    }
                }

                if (!transient_unpack) {
                    runtime->impl->depth_unpack_buffer->Commit(total_bytes);
                }
                if (!runtime->impl->pending_upload_transient) {
                    runtime->impl->upload_staging->Commit(0);
                }

                if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
                    ++runtime->impl->metrics.blit_from_upload;
                    [blit copyFromBuffer:unpack_buf
                               sourceOffset:unpack_offset
                          sourceBytesPerRow:unscaled_w * 4
                        sourceBytesPerImage:static_cast<u64>(pixel_count) * 4ull
                                 sourceSize:size
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:upload.texture_level
                          destinationOrigin:origin
                                    options:MTLBlitOptionDepthFromDepthStencil];

                    [blit copyFromBuffer:unpack_buf
                               sourceOffset:unpack_offset + depth_bytes
                          sourceBytesPerRow:stencil_bpr
                        sourceBytesPerImage:stencil_bytes
                                 sourceSize:size
                                  toTexture:dst_tex
                           destinationSlice:0
                           destinationLevel:upload.texture_level
                          destinationOrigin:origin
                                    options:MTLBlitOptionStencilFromDepthStencil];
                }
            }
        } else {
            id<MTLBuffer> src_buf = runtime->impl->pending_upload_transient
                                        ? runtime->impl->transient_upload_buffer
                                        : runtime->impl->upload_staging->GetBuffer();
            if (!runtime->impl->pending_upload_transient) {
                runtime->impl->upload_staging->Commit(upload.buffer_size);
            }

            const u32 bpp = GetInternalBytesPerPixel();
            if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
                ++runtime->impl->metrics.blit_from_upload;
                [blit copyFromBuffer:src_buf
                           sourceOffset:upload.buffer_offset
                      sourceBytesPerRow:unscaled_w * bpp
                    sourceBytesPerImage:upload.buffer_size
                             sourceSize:size
                              toTexture:dst_tex
                       destinationSlice:0
                       destinationLevel:upload.texture_level
                      destinationOrigin:origin
                                options:MTLBlitOptionNone];
            }
        }

        const VideoCore::TextureBlit blit_info = {
            .src_level = upload.texture_level,
            .dst_level = upload.texture_level,
            .src_rect = upload.texture_rect,
            .dst_rect = upload.texture_rect * res_scale,
        };
        if (res_scale != 1 && !runtime->blit_helper.Filter(*this, blit_info)) {
            BlitScale(blit_info, true);
        }

        if (sample_count > 1 && !IsMSAAMemoryless() && type != VideoCore::SurfaceType::Depth &&
            type != VideoCore::SurfaceType::DepthStencil) {
            const VideoCore::TextureBlit msaa_blit = {
                .src_level = upload.texture_level,
                .dst_level = upload.texture_level,
                .src_rect = upload.texture_rect * res_scale,
                .dst_rect = upload.texture_rect * res_scale,
            };
            runtime->blit_helper.BlitColor(*this, *this, msaa_blit, false, true);
        }
    }
}

void Surface::UploadCustom(const VideoCore::Material* mat, u32 level) {
    const DebugScope scope{*runtime, Common::Vec4f{}, "Surface::UploadCustom"};
    @autoreleasepool {
        if (!mat || !mat->textures[0]) {
            return;
        }
        const u32 w = std::max<u32>(mat->width >> level, 1u);
        const u32 h = std::max<u32>(mat->height >> level, 1u);

        const auto upload_map = [&](u32 index, VideoCore::CustomTexture* custom_tex) {
            id<MTLTexture> tex = Handle(index);
            if (!tex || !custom_tex || custom_tex->data.empty()) {
                return;
            }
            const u32 byte_size = static_cast<u32>(custom_tex->data.size());
            const auto staging = runtime->FindStaging(byte_size, true);
            std::memcpy(staging.mapped.data(), custom_tex->data.data(), byte_size);

            id<MTLBuffer> src_buf = runtime->impl->pending_upload_transient
                                        ? runtime->impl->transient_upload_buffer
                                        : runtime->impl->upload_staging->GetBuffer();
            if (!runtime->impl->pending_upload_transient) {
                runtime->impl->upload_staging->Commit(byte_size);
            }

            const auto [bpr, bpi] = ComputeCompressedBytesPerRowAndImage(custom_format, w, h);
            if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
                ++runtime->impl->metrics.blit_from_upload;
                [blit copyFromBuffer:src_buf
                           sourceOffset:staging.offset
                      sourceBytesPerRow:bpr
                    sourceBytesPerImage:std::min(bpi, byte_size)
                             sourceSize:MTLSizeMake(w, h, 1)
                              toTexture:tex
                       destinationSlice:0
                       destinationLevel:level
                      destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
        };

        upload_map(0, mat->textures[0]);

        const Common::Rectangle<u32> filter_rect{0u, h, w, 0u};
        const VideoCore::TextureBlit blit_info{
            .src_level = level,
            .dst_level = level,
            .src_rect = filter_rect,
            .dst_rect = filter_rect,
        };
        if (res_scale != 1 && !runtime->blit_helper.Filter(*this, blit_info)) {
            BlitScale(blit_info, true);
        }

        for (u32 i = 1; i < VideoCore::MAX_MAPS; ++i) {
            if (mat->textures[i]) {
                upload_map(i + 1, mat->textures[i]);
            }
        }
    }
}

void Surface::Download(const VideoCore::BufferTextureCopy& download,
                       const VideoCore::StagingData& staging) {
    const DebugScope scope{*runtime, Common::Vec4f{}, "Surface::Download"};
    auto& m = runtime->impl->metrics;
    const u32 unscaled_w = download.texture_rect.GetWidth();
    const u32 unscaled_h = download.texture_rect.GetHeight();
    ++m.surface_downloads;
    switch (runtime->current_download_caller) {
    case TextureRuntime::DownloadCaller::ExternalFlushRegion:
        ++m.dl_src_ext_flush;
        break;
    case TextureRuntime::DownloadCaller::FlushAndInvalidate:
        ++m.dl_src_flush_inv;
        break;
    case TextureRuntime::DownloadCaller::InvalidateRegion:
        ++m.dl_src_inv_reg;
        break;
    case TextureRuntime::DownloadCaller::UploadVertexArray:
        ++m.dl_src_upload_va;
        break;
    case TextureRuntime::DownloadCaller::ClearAll:
        ++m.dl_src_clear_all;
        break;
    case TextureRuntime::DownloadCaller::InternalCache:
    default:
        ++m.dl_src_internal;
        break;
    }
    if (res_scale != 1) {
        ++m.downloads_upscaled;
    } else {
        ++m.downloads_unscaled;
    }
    if (type == VideoCore::SurfaceType::Color || type == VideoCore::SurfaceType::Fill) {
        ++m.downloads_color;
        switch (pixel_format) {
        case VideoCore::PixelFormat::RGBA8:
            ++m.dl_rgba8;
            break;
        case VideoCore::PixelFormat::RGB8:
            ++m.dl_rgb8;
            break;
        case VideoCore::PixelFormat::RGB565:
        case VideoCore::PixelFormat::RGB5A1:
        case VideoCore::PixelFormat::RGBA4:
            ++m.dl_16bit;
            break;
        default:
            break;
        }
        m.dl_last_w = unscaled_w;
        m.dl_last_h = unscaled_h;
        runtime->impl->RecordColorDownloadSize(pixel_format, unscaled_w, unscaled_h);
    } else if (type == VideoCore::SurfaceType::Texture) {
        ++m.downloads_texture;
    }
    if (unscaled_w <= 64 && unscaled_h <= 64) {
        ++m.downloads_small_le64;
    } else {
        ++m.downloads_large;
    }
    @autoreleasepool {
        id<MTLBuffer> dst_buf = runtime->impl->pending_download_transient
                                    ? runtime->impl->transient_download_buffer
                                    : runtime->impl->download_staging->GetBuffer();
        if (!runtime->impl->pending_download_transient) {
            runtime->impl->download_staging->Commit(download.buffer_size);
        }

        if (res_scale > 1 &&
            (type == VideoCore::SurfaceType::Color || type == VideoCore::SurfaceType::Fill)) {
            if (sample_count > 1) {
                runtime->ResolveTexture(*this, download.texture_level, 0);
            }
            if (runtime->blit_helper.ColorToBuffer(*this, download, dst_buf, download.buffer_offset,
                                                   true)) {
                ++m.downloads_compute;
                runtime->Finish();
                return;
            }
        }

        if (res_scale != 1) {
            if (sample_count > 1) {
                runtime->ResolveTexture(*this, download.texture_level, 0);
            }
            const VideoCore::TextureBlit blit_info = {
                .src_level = download.texture_level,
                .dst_level = download.texture_level,
                .src_rect = download.texture_rect * res_scale,
                .dst_rect = download.texture_rect,
            };
            BlitScale(blit_info, false);
        } else if (sample_count > 1) {
            runtime->ResolveTexture(*this, download.texture_level, 0);
        }

        if (type == VideoCore::SurfaceType::Depth || type == VideoCore::SurfaceType::DepthStencil) {
            runtime->blit_helper.DepthToBuffer(*this, download, dst_buf, download.buffer_offset,
                                               false);
            runtime->Finish();
            return;
        }

        const u32 bpp = GetInternalBytesPerPixel();

        if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
            ++runtime->impl->metrics.blit_from_download;
            [blit copyFromTexture:Handle(0)
                             sourceSlice:0
                             sourceLevel:download.texture_level
                            sourceOrigin:MTLOriginMake(download.texture_rect.left,
                                                       download.texture_rect.bottom, 0)
                              sourceSize:MTLSizeMake(unscaled_w, unscaled_h, 1)
                                toBuffer:dst_buf
                       destinationOffset:download.buffer_offset
                  destinationBytesPerRow:unscaled_w * bpp
                destinationBytesPerImage:download.buffer_size];
        }

        runtime->Finish();
    }
}

#ifdef ENABLE_SURFACE_VIEWER
void Surface::DownloadScaledForDebug(const VideoCore::BufferTextureCopy& download,
                                     const VideoCore::StagingData& staging) {
    const DebugScope scope{*runtime, Common::Vec4f{}, "Surface::DownloadScaledForDebug"};
    @autoreleasepool {
        if (sample_count > 1) {
            runtime->ResolveTexture(*this, download.texture_level, 0);
        }

        id<MTLBuffer> dst_buf = runtime->impl->pending_download_transient
                                    ? runtime->impl->transient_download_buffer
                                    : runtime->impl->download_staging->GetBuffer();
        if (!runtime->impl->pending_download_transient) {
            runtime->impl->download_staging->Commit(download.buffer_size);
        }

        if (type == VideoCore::SurfaceType::Depth || type == VideoCore::SurfaceType::DepthStencil) {
            runtime->blit_helper.DepthToBuffer(*this, download, dst_buf, download.buffer_offset,
                                               true);
            runtime->Finish();
            return;
        }

        const u32 w = download.texture_rect.GetWidth();
        const u32 h = download.texture_rect.GetHeight();
        const u32 bpp = GetInternalBytesPerPixel();

        if (id blit = AcquireBlitEncoder(runtime->scheduler)) {
            [blit copyFromTexture:Handle(1)
                             sourceSlice:0
                             sourceLevel:download.texture_level
                            sourceOrigin:MTLOriginMake(download.texture_rect.left,
                                                       download.texture_rect.bottom, 0)
                              sourceSize:MTLSizeMake(w, h, 1)
                                toBuffer:dst_buf
                       destinationOffset:download.buffer_offset
                  destinationBytesPerRow:w * bpp
                destinationBytesPerImage:download.buffer_size];
        }

        runtime->Finish();
    }
}
#endif

void Surface::ScaleUp(u32 new_scale, u8 new_sample_count) {
    const DebugScope scope{*runtime, Common::Vec4f{}, "Surface::ScaleUp"};
    new_sample_count = ClampSampleCount(*device, new_sample_count);

    @autoreleasepool {
        const MTLPixelFormat mtl_fmt = static_cast<MTLPixelFormat>(traits.mtl_pixel_format);
        const bool res_scale_modified = res_scale != new_scale;
        if (res_scale_modified && new_scale > 1) {
            res_scale = new_scale;
            if (impl->textures[1] != nil) {
                runtime->RetireTexture(impl->textures[1]);
            }
            const MTLPixelFormat scaled_mtl_fmt =
                impl->is_unflipped_etc2 ? MTLPixelFormatRGBA8Unorm : mtl_fmt;
            const bool scaled_is_compressed = impl->is_unflipped_etc2 ? false : traits.is_compressed;
            impl->textures[1] = AllocateTexture(*runtime, scaled_mtl_fmt, MTLTextureType2D,
                                                GetScaledWidth(), GetScaledHeight(), levels, 1,
                                                traits.is_depth, traits.is_stencil,
                                                scaled_is_compressed, false, @"SurfaceScaled");
            impl->stencil_views[1] =
                CreateStencilViewIfNeeded(impl->textures[1], traits.is_stencil);
            for (u32 level = 0; level < levels; ++level) {
                const VideoCore::TextureBlit blit_info = {
                    .src_level = level,
                    .dst_level = level,
                    .src_rect = GetRect(level),
                    .dst_rect = GetScaledRect(level),
                };
                BlitScale(blit_info, true);
            }
        }

        if ((res_scale_modified || sample_count != new_sample_count) && new_sample_count > 1) {
            sample_count = new_sample_count;
            if (impl->textures[3] != nil) {
                runtime->RetireTexture(impl->textures[3]);
            }
            const bool use_memoryless =
                ShouldUseMemorylessMSAA(*device, sample_count, traits, type);
            impl->textures[3] = AllocateTexture(
                *runtime, mtl_fmt, MTLTextureType2DMultisample, GetScaledWidth(), GetScaledHeight(),
                levels, sample_count, traits.is_depth, traits.is_stencil, traits.is_compressed,
                use_memoryless, use_memoryless ? @"SurfaceMSAAMemoryless" : @"SurfaceMSAA");
            impl->msaa_is_memoryless =
                (impl->textures[3] != nil &&
                 impl->textures[3].storageMode == MTLStorageModeMemoryless);
            impl->msaa_needs_resolve = false;
            impl->stencil_views[3] = impl->msaa_is_memoryless
                                         ? nil
                                         : CreateStencilViewIfNeeded(impl->textures[3],
                                                                     traits.is_stencil);
            if (!impl->msaa_is_memoryless && type != VideoCore::SurfaceType::Depth &&
                type != VideoCore::SurfaceType::DepthStencil) {
                for (u32 level = 0; level < levels; ++level) {
                    const VideoCore::TextureBlit msaa_blit = {
                        .src_level = level,
                        .dst_level = level,
                        .src_rect = GetScaledRect(level),
                        .dst_rect = GetScaledRect(level),
                    };
                    runtime->blit_helper.BlitColor(*this, *this, msaa_blit, false, true);
                }
            }
        }
    }
}

u32 Surface::GetInternalBytesPerPixel() const {
    if (custom_format != VideoCore::CustomPixelFormat::Invalid) {
        return traits.bytes_per_pixel;
    }
    if (traits.bytes_per_pixel != 0) {
        return traits.bytes_per_pixel;
    }
    return VideoCore::GetFormatBytesPerPixel(pixel_format);
}

void Surface::BlitScale(const VideoCore::TextureBlit& blit, bool up_scale) {
    @autoreleasepool {
        const u32 src_idx = up_scale ? 0u : 1u;
        const u32 dst_idx = up_scale ? 1u : 0u;
        id<MTLTexture> src_tex = Handle(src_idx);
        id<MTLTexture> dst_tex = Handle(dst_idx);
        if (!src_tex || !dst_tex || src_tex == dst_tex) {
            return;
        }

        if (type == VideoCore::SurfaceType::Depth || type == VideoCore::SurfaceType::DepthStencil) {
            runtime->blit_helper.BlitDepthStencilRaw(
                src_tex, traits.is_stencil ? StencilView(src_idx) : nil, dst_tex, blit.src_level,
                blit.src_layer, blit.dst_level, blit.dst_layer, blit.src_rect, blit.dst_rect,
                traits.is_stencil);
            return;
        }

        auto dst_rect = blit.dst_rect;
        if (up_scale && impl->is_unflipped_etc2) {
            std::swap(dst_rect.bottom, dst_rect.top);
        }
        runtime->blit_helper.BlitTextureRaw(src_tex, dst_tex, blit.src_level, blit.src_layer,
                                            blit.dst_level, blit.dst_layer, blit.src_rect,
                                            dst_rect, dst_tex.pixelFormat, 1, false);
    }
}

struct Framebuffer::Impl {
    id<MTLTexture> color_texture = nil;
    id<MTLTexture> color_resolve_texture = nil;
    id<MTLTexture> depth_texture = nil;
    id<MTLTexture> depth_resolve_texture = nil;
    id<MTLTexture> shadow_texture = nil;
    bool color_msaa_memoryless = false;
    bool depth_msaa_memoryless = false;
};

Framebuffer::Framebuffer(TextureRuntime&, const VideoCore::FramebufferParams& params,
                         const Surface* color, const Surface* depth)
    : VideoCore::FramebufferParams{params},
      impl{std::make_unique<Impl>()},
      res_scale{color ? color->res_scale : (depth ? depth->res_scale : 1u)},
      sample_count{color ? color->sample_count : (depth ? depth->sample_count : 1u)} {
    if (shadow_rendering && !color) {
        return;
    }

    if (color) {
        width = std::max<u32>(color->GetScaledWidth() >> color_level, 1u);
        height = std::max<u32>(color->GetScaledHeight() >> color_level, 1u);
    } else if (depth) {
        width = std::max<u32>(depth->GetScaledWidth() >> depth_level, 1u);
        height = std::max<u32>(depth->GetScaledHeight() >> depth_level, 1u);
    }

    if (shadow_rendering) {
        impl->shadow_texture = color->Handle(1);
        formats[0] = color->pixel_format;
        return;
    }

    if (color) {
        has_color = true;
        formats[0] = color->pixel_format;
        if (sample_count > 1) {
            impl->color_texture = color->Handle(3);
            impl->color_resolve_texture = color->Handle(1);
            impl->color_msaa_memoryless = color->IsMSAAMemoryless();
        } else {
            impl->color_texture = color->Handle(1);
        }
    }

    if (depth) {
        has_depth = true;
        formats[1] = depth->pixel_format;
        if (sample_count > 1) {
            impl->depth_texture = depth->Handle(3);
            impl->depth_resolve_texture = depth->Handle(1);
            impl->depth_msaa_memoryless = depth->IsMSAAMemoryless();
        } else {
            impl->depth_texture = depth->Handle(1);
        }
    }
}

Framebuffer::~Framebuffer() = default;
Framebuffer::Framebuffer(Framebuffer&&) noexcept = default;
Framebuffer& Framebuffer::operator=(Framebuffer&&) noexcept = default;

VideoCore::PixelFormat Framebuffer::Format(VideoCore::SurfaceType type) const noexcept {
    return formats[Index(type)];
}

bool Framebuffer::HasAttachment(VideoCore::SurfaceType type) const noexcept {
    return type == VideoCore::SurfaceType::Color ? has_color : has_depth;
}

bool Framebuffer::IsColorMSAAMemoryless() const noexcept {
    return impl && impl->color_msaa_memoryless;
}

bool Framebuffer::IsDepthMSAAMemoryless() const noexcept {
    return impl && impl->depth_msaa_memoryless;
}

id<MTLTexture> Framebuffer::ColorTexture() const noexcept {
    return impl ? impl->color_texture : nil;
}

id<MTLTexture> Framebuffer::ColorResolveTexture() const noexcept {
    return impl ? impl->color_resolve_texture : nil;
}

id<MTLTexture> Framebuffer::DepthTexture() const noexcept {
    return impl ? impl->depth_texture : nil;
}

id<MTLTexture> Framebuffer::DepthResolveTexture() const noexcept {
    return impl ? impl->depth_resolve_texture : nil;
}

id<MTLTexture> Framebuffer::ShadowTexture() const noexcept {
    return impl ? impl->shadow_texture : nil;
}

struct Sampler::Impl {
    const Device* device = nullptr;
    VideoCore::SamplerParams params{};
    u32 cached_anisotropy = 1;
    id<MTLSamplerState> sampler = nil;

    void RebuildSampler(u32 anisotropy) {
        @autoreleasepool {
            if (!device || !device->IsValid()) {
                return;
            }
            MTLSamplerDescriptor* desc = [[MTLSamplerDescriptor alloc] init];
            desc.magFilter = ToMTLFilter(params.mag_filter);
            desc.minFilter = ToMTLFilter(params.min_filter);
            desc.mipFilter = ToMTLMipFilter(params.mip_filter);
            desc.sAddressMode = ToMTLAddressMode(params.wrap_s);
            desc.tAddressMode = ToMTLAddressMode(params.wrap_t);
            desc.rAddressMode = MTLSamplerAddressModeClampToEdge;
            desc.borderColor = ToMTLBorderColor(params.border_color);
            desc.lodMinClamp = static_cast<float>(params.lod_min);
            desc.lodMaxClamp = static_cast<float>(std::max(params.lod_min, params.lod_max));
            desc.maxAnisotropy = std::max(anisotropy, 1u);
            desc.supportArgumentBuffers = NO;

            sampler = [device->GetDevice() newSamplerStateWithDescriptor:desc];
            cached_anisotropy = anisotropy;
        }
    }
};

Sampler::Sampler(TextureRuntime& runtime, VideoCore::SamplerParams params)
    : impl{std::make_unique<Impl>()} {
    impl->device = &runtime.GetDevice();
    impl->params = params;
    if (impl->device->IsValid()) {
        impl->RebuildSampler(ComputeTargetAnisotropy(*impl->device, params));
    }
}

Sampler::~Sampler() = default;
Sampler::Sampler(Sampler&&) noexcept = default;
Sampler& Sampler::operator=(Sampler&&) noexcept = default;

id<MTLSamplerState> Sampler::Handle() const noexcept {
    if (!impl) {
        return nil;
    }
    if (impl->device && impl->device->IsValid()) {
        const u32 target_aniso = ComputeTargetAnisotropy(*impl->device, impl->params);
        if (target_aniso != impl->cached_anisotropy) {
            impl->RebuildSampler(target_aniso);
        }
    }
    return impl->sampler;
}

DebugScope::DebugScope(TextureRuntime& runtime, Common::Vec4f, std::string_view label)
    : scheduler{&runtime.GetScheduler()} {
    if (scheduler) {
        scheduler->PushDebugGroup(label);
    }
}

DebugScope::~DebugScope() {
    if (scheduler) {
        scheduler->PopDebugGroup();
    }
}

} // namespace Metal
