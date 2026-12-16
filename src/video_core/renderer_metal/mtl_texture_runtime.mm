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

constexpr u64 UPLOAD_STAGING_SIZE = 32ULL * 1024 * 1024;
constexpr u64 DOWNLOAD_STAGING_SIZE = 16ULL * 1024 * 1024;
constexpr u64 DEPTH_UNPACK_SIZE = 8ULL * 1024 * 1024;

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

id<MTLTexture> AllocateTexture(const Device& device, MTLPixelFormat pixel_format,
                                 MTLTextureType tex_type, u32 width, u32 height, u32 levels,
                                 u32 sample_count, bool is_depth, bool is_stencil,
                                 bool is_compressed, NSString* label) {
    if (!device.IsValid() || pixel_format == MTLPixelFormatInvalid) {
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

    id<MTLTexture> tex = [device.GetDevice() newTextureWithDescriptor:desc];
    if (tex && label) {
        tex.label = label;
    }
    return tex;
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

} // namespace

struct TextureRuntime::Impl {
    std::unique_ptr<StreamBuffer> upload_staging;
    std::unique_ptr<StreamBuffer> download_staging;
    std::unique_ptr<StreamBuffer> depth_unpack_buffer;
    id<MTLBuffer> transient_upload_buffer = nil;
    id<MTLBuffer> transient_download_buffer = nil;
    u32 transient_upload_size = 0;
    u32 transient_download_size = 0;
    bool pending_upload_transient = false;
    bool pending_download_transient = false;
    u64 surface_downloads = 0;
    u64 surface_copy_handles = 0;
    u64 staging_overflows = 0;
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
    LOG_INFO(Render_Metal,
             "Metal TextureRuntime runtime metrics: surface_downloads={}, "
             "surface_copy_handles={}, staging_overflows={}",
             impl->surface_downloads, impl->surface_copy_handles, impl->staging_overflows);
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

id<MTLBuffer> TextureRuntime::GetTransientUploadBuffer(u32 size) {
    @autoreleasepool {
        if (!impl->transient_upload_buffer || impl->transient_upload_size < size) {
            impl->transient_upload_buffer =
                [device.GetDevice() newBufferWithLength:std::max(size, 4096u)
                                                options:MTLResourceStorageModeShared |
                                                        MTLResourceCPUCacheModeWriteCombined];
            impl->transient_upload_buffer.label = @"MetalTransientUpload";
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
            ++impl->staging_overflows;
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
        ++impl->staging_overflows;
        scheduler.Finish();
        if (!impl->transient_download_buffer || impl->transient_download_size < size) {
            impl->transient_download_buffer =
                [device.GetDevice() newBufferWithLength:std::max(size, 4096u)
                                                options:MTLResourceStorageModeShared];
            impl->transient_download_buffer.label = @"MetalTransientDownload";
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

bool TextureRuntime::Reinterpret(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::Reinterpret"};
    if (source.pixel_format == VideoCore::PixelFormat::D24S8 &&
        dest.pixel_format == VideoCore::PixelFormat::RGBA8) {
        return blit_helper.ConvertD24S8ToRGBA8(source, dest, copy);
    }
    if (IsColor16Format(source.pixel_format) && IsColor16Format(dest.pixel_format)) {
        return blit_helper.ReinterpretColor16(source, dest, copy);
    }
    LOG_DEBUG(Render_Metal, "Unimplemented reinterpret {} -> {}",
              static_cast<u32>(source.pixel_format), static_cast<u32>(dest.pixel_format));
    return false;
}

void TextureRuntime::ClearTexture(Surface& surface, const VideoCore::TextureClear& clear) {
    const DebugScope scope{*this, Common::Vec4f{}, "TextureRuntime::ClearTexture"};
    blit_helper.ClearSubRect(surface, clear, false);
    if (surface.sample_count > 1) {
        blit_helper.ClearSubRect(surface, clear, true);
    }
}

bool TextureRuntime::CopyTextures(Surface& source, Surface& dest,
                                  std::span<const VideoCore::TextureCopy> copies) {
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

        id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
        if (!blit) {
            return false;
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
            if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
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
    std::array<id<MTLTexture>, 4> textures{};
    std::array<id<MTLTexture>, 4> stencil_views{};
    id<MTLTexture> copy_texture = nil;
};

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits},
      impl{std::make_unique<Impl>()},
      device{&runtime_.GetDevice()},
      runtime{&runtime_},
      traits{device->GetTraits(pixel_format)} {
    if (pixel_format == VideoCore::PixelFormat::Invalid) {
        return;
    }

    sample_count = ClampSampleCount(*device, sample_count);

    @autoreleasepool {
        const MTLPixelFormat mtl_fmt = static_cast<MTLPixelFormat>(traits.mtl_pixel_format);
        const MTLTextureType tex_type = texture_type == VideoCore::TextureType::CubeMap
                                            ? MTLTextureTypeCube
                                            : MTLTextureType2D;

        impl->textures[0] = AllocateTexture(*device, mtl_fmt, tex_type, width, height, levels, 1,
                                            traits.is_depth, traits.is_stencil,
                                            traits.is_compressed, @"SurfaceUnscaled");
        impl->stencil_views[0] = CreateStencilViewIfNeeded(impl->textures[0], traits.is_stencil);

        if (res_scale != 1) {
            impl->textures[1] = AllocateTexture(*device, mtl_fmt, tex_type, GetScaledWidth(),
                                                GetScaledHeight(), levels, 1, traits.is_depth,
                                                traits.is_stencil, traits.is_compressed,
                                                @"SurfaceScaled");
            impl->stencil_views[1] =
                CreateStencilViewIfNeeded(impl->textures[1], traits.is_stencil);
        }

        if (sample_count > 1) {
            impl->textures[3] = AllocateTexture(
                *device, mtl_fmt, MTLTextureType2DMultisample, GetScaledWidth(), GetScaledHeight(),
                levels, sample_count, traits.is_depth, traits.is_stencil, traits.is_compressed,
                @"SurfaceMSAA");
            impl->stencil_views[3] =
                CreateStencilViewIfNeeded(impl->textures[3], traits.is_stencil);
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
            AllocateTexture(*device, mtl_fmt, tex_type, mat->width, mat->height, levels, 1, false,
                            false, traits.is_compressed, @"CustomSurfaceBase");
        if (res_scale != 1) {
            impl->textures[1] =
                AllocateTexture(*device, MTLPixelFormatRGBA8Unorm, tex_type, mat->width,
                                mat->height, levels, 1, false, false, false, @"CustomSurfaceScaled");
        }
        if (mat->Map(VideoCore::MapType::Normal)) {
            impl->textures[2] =
                AllocateTexture(*device, mtl_fmt, tex_type, mat->width, mat->height, levels, 1,
                                false, false, traits.is_compressed, @"CustomSurfaceNormal");
        }
        if (sample_count > 1) {
            impl->textures[3] = AllocateTexture(*device, MTLPixelFormatRGBA8Unorm,
                                                MTLTextureType2DMultisample, mat->width, mat->height,
                                                levels, sample_count, false, false, false,
                                                @"CustomSurfaceMSAA");
        }
    }
}

Surface::~Surface() = default;
Surface::Surface(Surface&&) noexcept = default;
Surface& Surface::operator=(Surface&&) noexcept = default;

bool Surface::HasNormalMap() const noexcept {
    return impl && impl->textures[2] != nil;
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
    ++runtime->impl->surface_copy_handles;
    @autoreleasepool {
        id<MTLTexture> src = Handle(1);
        if (!src) {
            return nil;
        }
        if (!impl->copy_texture || impl->copy_texture.width != src.width ||
            impl->copy_texture.height != src.height ||
            impl->copy_texture.pixelFormat != src.pixelFormat) {
            impl->copy_texture = AllocateTexture(
                *device, src.pixelFormat, src.textureType, static_cast<u32>(src.width),
                static_cast<u32>(src.height), levels, 1, traits.is_depth, traits.is_stencil,
                traits.is_compressed, @"SurfaceCopy");
        }

        if (id<MTLBlitCommandEncoder> blit = runtime->scheduler.GetBlitEncoder()) {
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
            const u64 depth_bytes = static_cast<u64>(pixel_count) * 4;
            const u32 stencil_bpr = Common::AlignUp(unscaled_w, 4u);
            const u64 stencil_bytes = static_cast<u64>(stencil_bpr) * unscaled_h;
            const u64 total_bytes = depth_bytes + stencil_bytes;

            id<MTLBuffer> unpack_buf = nil;
            u64 unpack_offset = 0;
            u8* unpack_ptr = nullptr;
            bool transient_unpack = false;

            if (total_bytes <= runtime->impl->depth_unpack_buffer->GetSize()) {
                auto [ptr, offset, _] = runtime->impl->depth_unpack_buffer->Map(total_bytes, 16);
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

            if (id<MTLBlitCommandEncoder> blit = runtime->scheduler.GetBlitEncoder()) {
                [blit copyFromBuffer:unpack_buf
                           sourceOffset:unpack_offset
                      sourceBytesPerRow:unscaled_w * 4
                    sourceBytesPerImage:depth_bytes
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
        } else {
            id<MTLBuffer> src_buf = runtime->impl->pending_upload_transient
                                        ? runtime->impl->transient_upload_buffer
                                        : runtime->impl->upload_staging->GetBuffer();
            if (!runtime->impl->pending_upload_transient) {
                runtime->impl->upload_staging->Commit(upload.buffer_size);
            }

            const u32 bpp = GetInternalBytesPerPixel();
            if (id<MTLBlitCommandEncoder> blit = runtime->scheduler.GetBlitEncoder()) {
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

        if (sample_count > 1 && type != VideoCore::SurfaceType::Depth &&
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
            if (id<MTLBlitCommandEncoder> blit = runtime->scheduler.GetBlitEncoder()) {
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
    ++runtime->impl->surface_downloads;
    @autoreleasepool {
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

        id<MTLBuffer> dst_buf = runtime->impl->pending_download_transient
                                    ? runtime->impl->transient_download_buffer
                                    : runtime->impl->download_staging->GetBuffer();
        if (!runtime->impl->pending_download_transient) {
            runtime->impl->download_staging->Commit(download.buffer_size);
        }

        if (type == VideoCore::SurfaceType::Depth || type == VideoCore::SurfaceType::DepthStencil) {
            runtime->blit_helper.DepthToBuffer(*this, download, dst_buf, download.buffer_offset,
                                               false);
            runtime->Finish();
            return;
        }

        const u32 unscaled_w = download.texture_rect.GetWidth();
        const u32 unscaled_h = download.texture_rect.GetHeight();
        const u32 bpp = GetInternalBytesPerPixel();

        if (id<MTLBlitCommandEncoder> blit = runtime->scheduler.GetBlitEncoder()) {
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

        if (id<MTLBlitCommandEncoder> blit = runtime->scheduler.GetBlitEncoder()) {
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
            impl->textures[1] = AllocateTexture(*device, mtl_fmt, MTLTextureType2D,
                                                GetScaledWidth(), GetScaledHeight(), levels, 1,
                                                traits.is_depth, traits.is_stencil,
                                                traits.is_compressed, @"SurfaceScaled");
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
            impl->textures[3] = AllocateTexture(*device, mtl_fmt, MTLTextureType2DMultisample,
                                                GetScaledWidth(), GetScaledHeight(), levels,
                                                sample_count, traits.is_depth, traits.is_stencil,
                                                traits.is_compressed, @"SurfaceMSAA");
            impl->stencil_views[3] =
                CreateStencilViewIfNeeded(impl->textures[3], traits.is_stencil);
            if (type != VideoCore::SurfaceType::Depth &&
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

        runtime->blit_helper.BlitTextureRaw(src_tex, dst_tex, blit.src_level, blit.src_layer,
                                            blit.dst_level, blit.dst_layer, blit.src_rect,
                                            blit.dst_rect, dst_tex.pixelFormat, 1, false);
    }
}

struct Framebuffer::Impl {
    id<MTLTexture> color_texture = nil;
    id<MTLTexture> color_resolve_texture = nil;
    id<MTLTexture> depth_texture = nil;
    id<MTLTexture> depth_resolve_texture = nil;
    id<MTLTexture> shadow_texture = nil;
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
