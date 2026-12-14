// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef ENABLE_METALFX
#import <MetalFX/MetalFX.h>
#endif

#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_device.h"

namespace Metal {

struct Device::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> command_queue = nil;
    id<MTLCaptureScope> capture_scope = nil;
};

Device::Device() : impl{std::make_unique<Impl>()} {
    @autoreleasepool {
        impl->device = MTLCreateSystemDefaultDevice();
        if (!impl->device) {
            LOG_CRITICAL(Render_Metal, "Failed to create default Metal device");
            return;
        }

        impl->command_queue = [impl->device newCommandQueue];
        if (!impl->command_queue) {
            LOG_CRITICAL(Render_Metal, "Failed to create Metal command queue");
            return;
        }

        MTLCaptureManager* capture_manager = [MTLCaptureManager sharedCaptureManager];
        impl->capture_scope =
            [capture_manager newCaptureScopeWithCommandQueue:impl->command_queue];
        impl->capture_scope.label = @"AzaharPicaFrame";
        if (capture_manager.defaultCaptureScope == nil) {
            capture_manager.defaultCaptureScope = impl->capture_scope;
        }

        device_name = [[impl->device name] UTF8String];
        is_apple_silicon = [impl->device supportsFamily:MTLGPUFamilyApple1];
        has_unified_memory = [impl->device hasUnifiedMemory];
        supports_raster_order_groups = [impl->device areRasterOrderGroupsSupported];
        supports_barycentric_coords = [impl->device supportsShaderBarycentricCoordinates];
        supports_mesh_shaders = [impl->device supportsFamily:MTLGPUFamilyApple7];
        supports_packed_16bit_formats = [impl->device supportsFamily:MTLGPUFamilyApple1];
        supports_astc = [impl->device supportsFamily:MTLGPUFamilyApple2];
#if TARGET_OS_OSX
        supports_bc = [impl->device supportsBCTextureCompression];
#else
        supports_bc = false;
#endif
#ifdef ENABLE_METALFX
        if (@available(macOS 13.0, iOS 16.0, *)) {
            supports_metalfx_spatial = [MTLFXSpatialScalerDescriptor supportsDevice:impl->device];
        }
#endif
        // Keep constant buffer alignment at 256 bytes so Metal API Validation passes cleanly on all
        // macOS GPUs (Apple Silicon and Intel/AMD).
        uniform_buffer_alignment = 256;

        supported_sample_counts_mask = 0;
        for (u8 samples : {1, 2, 4, 8, 16}) {
            if ([impl->device supportsTextureSampleCount:samples]) {
                supported_sample_counts_mask |= static_cast<u32>(1u << samples);
                max_sample_count = samples;
            }
        }

        BuildFormatTables();
        BuildAttribTable();

        LOG_INFO(Render_Metal, "Metal Device: {}", device_name);
        LOG_INFO(Render_Metal,
                 "Capabilities: AppleSilicon={}, UnifiedMemory={}, ROG={}, Barycentrics={}, "
                 "Mesh={}, Packed16={}, ASTC={}, BC={}, MetalFXSpatial={}, MaxMSAA={}x",
                 is_apple_silicon, has_unified_memory, supports_raster_order_groups,
                 supports_barycentric_coords, supports_mesh_shaders, supports_packed_16bit_formats,
                 supports_astc, supports_bc, supports_metalfx_spatial, max_sample_count);
    }
}

Device::~Device() = default;

bool Device::IsValid() const noexcept {
    return impl->device != nil && impl->command_queue != nil;
}

bool Device::SupportsSampleCount(u8 sample_count) const noexcept {
    if (sample_count == 0 || sample_count > 16) {
        return false;
    }
    return (supported_sample_counts_mask & (1u << sample_count)) != 0;
}

id<MTLDevice> Device::GetDevice() const noexcept {
    return impl->device;
}

id<MTLCommandQueue> Device::GetCommandQueue() const noexcept {
    return impl->command_queue;
}

void Device::BeginFrameCaptureScope() const {
    if (impl->capture_scope != nil) {
        [impl->capture_scope beginScope];
    }
}

void Device::EndFrameCaptureScope() const {
    if (impl->capture_scope != nil) {
        [impl->capture_scope endScope];
    }
}

bool Device::IsCaptureInProgress() const noexcept {
    return [[MTLCaptureManager sharedCaptureManager] isCapturing];
}

id<MTLLibrary> Device::CompileShaderLibrary(std::string_view source,
                                            std::string_view label) const {
    if (!IsValid()) {
        return nil;
    }
    @autoreleasepool {
        NSError* error = nil;
        NSString* ns_source = [[NSString alloc] initWithBytes:source.data()
                                                       length:source.size()
                                                     encoding:NSUTF8StringEncoding];
        id<MTLLibrary> library = [impl->device newLibraryWithSource:ns_source
                                                            options:nil
                                                              error:&error];
        if (!library) {
            LOG_CRITICAL(Render_Metal, "Failed to compile MSL library '{}': {}", label,
                         error ? [[error localizedDescription] UTF8String] : "Unknown error");
            return nil;
        }
        library.label = [[NSString alloc] initWithBytes:label.data()
                                                 length:label.size()
                                               encoding:NSUTF8StringEncoding];
        return library;
    }
}

const FormatTraits& Device::GetTraits(VideoCore::PixelFormat format) const {
    if (format == VideoCore::PixelFormat::Invalid) {
        return null_format_traits;
    }
    const std::size_t index = static_cast<std::size_t>(format);
    ASSERT(index < format_table.size());
    return format_table[index];
}

const FormatTraits& Device::GetTraits(VideoCore::CustomPixelFormat format) const {
    if (format == VideoCore::CustomPixelFormat::Invalid) {
        return null_format_traits;
    }
    const std::size_t index = static_cast<std::size_t>(format);
    ASSERT(index < custom_format_table.size());
    return custom_format_table[index];
}

const AttribTraits& Device::GetAttribTraits(Pica::PipelineRegs::VertexAttributeFormat format,
                                            u32 count) const {
    ASSERT(count >= 1 && count <= 4);
    const std::size_t index = static_cast<std::size_t>(format) * 4 + (count - 1);
    ASSERT(index < attrib_table.size());
    return attrib_table[index];
}

MTLPixelFormat Device::ToMTLPixelFormat(VideoCore::PixelFormat format) const {
    return static_cast<MTLPixelFormat>(GetTraits(format).mtl_pixel_format);
}

MTLPixelFormat Device::ToMTLPixelFormat(VideoCore::CustomPixelFormat format) const {
    return static_cast<MTLPixelFormat>(GetTraits(format).mtl_pixel_format);
}

MTLVertexFormat Device::ToMTLVertexFormat(Pica::PipelineRegs::VertexAttributeFormat format,
                                          u32 count) const {
    return static_cast<MTLVertexFormat>(GetAttribTraits(format, count).mtl_vertex_format);
}

void Device::BuildFormatTables() {
    using VideoCore::CustomPixelFormat;
    using VideoCore::PixelFormat;

    null_format_traits = FormatTraits{
        .native_supported = false,
        .needs_conversion = false,
        .bytes_per_pixel = 0,
        .mtl_pixel_format = static_cast<u32>(MTLPixelFormatInvalid),
    };

    const auto set_format = [&](PixelFormat fmt, FormatTraits traits) {
        format_table[static_cast<std::size_t>(fmt)] = traits;
    };

    // PICA RGBA8 in memory is [A, B, G, R]; convert via TextureCodec to Metal RGBA8Unorm.
    set_format(PixelFormat::RGBA8, FormatTraits{
                                       .native_supported = true,
                                       .needs_conversion = true,
                                       .bytes_per_pixel = 4,
                                       .mtl_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm),
                                   });
    // No 24-bit RGB8 format in Metal.
    set_format(PixelFormat::RGB8, FormatTraits{
                                      .native_supported = false,
                                      .needs_conversion = true,
                                      .bytes_per_pixel = 4,
                                      .mtl_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm),
                                  });

    // Packed 16-bit formats match Apple GPU native LSB->MSB layouts:
    // RGB5A1 (bits 15..0 = R5 G5 B5 A1) -> MTLPixelFormatA1BGR5Unorm
    // RGB565 (bits 15..0 = R5 G6 B5)    -> MTLPixelFormatB5G6R5Unorm
    // RGBA4  (bits 15..0 = R4 G4 B4 A4) -> MTLPixelFormatABGR4Unorm
    if (supports_packed_16bit_formats) {
        set_format(PixelFormat::RGB5A1,
                   FormatTraits{
                       .native_supported = true,
                       .needs_conversion = false,
                       .bytes_per_pixel = 2,
                       .mtl_pixel_format = static_cast<u32>(MTLPixelFormatA1BGR5Unorm),
                   });
        set_format(PixelFormat::RGB565,
                   FormatTraits{
                       .native_supported = true,
                       .needs_conversion = false,
                       .bytes_per_pixel = 2,
                       .mtl_pixel_format = static_cast<u32>(MTLPixelFormatB5G6R5Unorm),
                   });
        set_format(PixelFormat::RGBA4,
                   FormatTraits{
                       .native_supported = true,
                       .needs_conversion = false,
                       .bytes_per_pixel = 2,
                       .mtl_pixel_format = static_cast<u32>(MTLPixelFormatABGR4Unorm),
                   });
    } else {
        const FormatTraits rgba_fallback{
            .native_supported = false,
            .needs_conversion = true,
            .bytes_per_pixel = 4,
            .mtl_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm),
        };
        set_format(PixelFormat::RGB5A1, rgba_fallback);
        set_format(PixelFormat::RGB565, rgba_fallback);
        set_format(PixelFormat::RGBA4, rgba_fallback);
    }

    // Texture-only formats decoded by RasterizerCache / TextureCodec into RGBA8.
    const FormatTraits decoded_rgba_texture{
        .native_supported = false,
        .needs_conversion = false,
        .bytes_per_pixel = 4,
        .mtl_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm),
    };
    set_format(PixelFormat::IA8, decoded_rgba_texture);
    set_format(PixelFormat::RG8, decoded_rgba_texture);
    set_format(PixelFormat::I8, decoded_rgba_texture);
    set_format(PixelFormat::A8, decoded_rgba_texture);
    set_format(PixelFormat::IA4, decoded_rgba_texture);
    set_format(PixelFormat::I4, decoded_rgba_texture);
    set_format(PixelFormat::A4, decoded_rgba_texture);
    set_format(PixelFormat::ETC1, decoded_rgba_texture);
    set_format(PixelFormat::ETC1A4, decoded_rgba_texture);

    // Depth & DepthStencil formats (Apple Silicon lacks Depth24Unorm_Stencil8; use Depth32Float).
    set_format(PixelFormat::D16, FormatTraits{
                                     .native_supported = true,
                                     .needs_conversion = false,
                                     .is_depth = true,
                                     .bytes_per_pixel = 2,
                                     .mtl_pixel_format = static_cast<u32>(MTLPixelFormatDepth16Unorm),
                                 });
    format_table[15] = null_format_traits;
    set_format(PixelFormat::D24, FormatTraits{
                                     .native_supported = false,
                                     .needs_conversion = true,
                                     .is_depth = true,
                                     .bytes_per_pixel = 4,
                                     .mtl_pixel_format = static_cast<u32>(MTLPixelFormatDepth32Float),
                                 });
    set_format(PixelFormat::D24S8,
               FormatTraits{
                   .native_supported = false,
                   .needs_conversion = false,
                   .is_depth = true,
                   .is_stencil = true,
                   .bytes_per_pixel = 4,
                   .mtl_pixel_format = static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8),
               });

    const auto set_custom = [&](CustomPixelFormat fmt, FormatTraits traits) {
        custom_format_table[static_cast<std::size_t>(fmt)] = traits;
    };
    set_custom(CustomPixelFormat::RGBA8, FormatTraits{
                                             .native_supported = true,
                                             .bytes_per_pixel = 4,
                                             .mtl_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm),
                                         });

    const auto set_compressed = [&](CustomPixelFormat fmt, bool supported, MTLPixelFormat mtl_fmt) {
        set_custom(fmt, FormatTraits{
                            .native_supported = supported,
                            .is_compressed = true,
                            .bytes_per_pixel = supported ? 0u : 4u,
                            .mtl_pixel_format =
                                static_cast<u32>(supported ? mtl_fmt : MTLPixelFormatRGBA8Unorm),
                        });
    };
    set_compressed(CustomPixelFormat::BC1, supports_bc, MTLPixelFormatBC1_RGBA);
    set_compressed(CustomPixelFormat::BC3, supports_bc, MTLPixelFormatBC3_RGBA);
    set_compressed(CustomPixelFormat::BC5, supports_bc, MTLPixelFormatBC5_RGUnorm);
    set_compressed(CustomPixelFormat::BC7, supports_bc, MTLPixelFormatBC7_RGBAUnorm);
    set_compressed(CustomPixelFormat::ASTC4, supports_astc, MTLPixelFormatASTC_4x4_LDR);
    set_compressed(CustomPixelFormat::ASTC6, supports_astc, MTLPixelFormatASTC_6x6_LDR);
    set_compressed(CustomPixelFormat::ASTC8, supports_astc, MTLPixelFormatASTC_8x8_LDR);
}

void Device::BuildAttribTable() {
    using Format = Pica::PipelineRegs::VertexAttributeFormat;

    constexpr std::array<std::array<MTLVertexFormat, 4>, 4> table{{
        // Format::BYTE
        {MTLVertexFormatChar, MTLVertexFormatChar2, MTLVertexFormatChar3, MTLVertexFormatChar4},
        // Format::UBYTE
        {MTLVertexFormatUChar, MTLVertexFormatUChar2, MTLVertexFormatUChar3, MTLVertexFormatUChar4},
        // Format::SHORT
        {MTLVertexFormatShort, MTLVertexFormatShort2, MTLVertexFormatShort3, MTLVertexFormatShort4},
        // Format::FLOAT
        {MTLVertexFormatFloat, MTLVertexFormatFloat2, MTLVertexFormatFloat3, MTLVertexFormatFloat4},
    }};
    constexpr std::array<u32, 4> comp_sizes{1, 1, 2, 4};

    for (std::size_t f = 0; f < 4; ++f) {
        const auto fmt = static_cast<Format>(f);
        for (u32 c = 0; c < 4; ++c) {
            attrib_table[f * 4 + c] = AttribTraits{
                .is_signed_int = (fmt == Format::BYTE || fmt == Format::SHORT),
                .is_unsigned_int = (fmt == Format::UBYTE),
                .component_count = c + 1,
                .size_bytes = comp_sizes[f] * (c + 1),
                .mtl_vertex_format = static_cast<u32>(table[f][c]),
            };
        }
    }
}

} // namespace Metal
