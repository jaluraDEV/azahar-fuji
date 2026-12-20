// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef ENABLE_METALFX
#import <MetalFX/MetalFX.h>
#endif

#include <atomic>
#include <cstdlib>
#include <mutex>
#include <string_view>
#include <vector>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_device.h"

namespace Metal {

struct Device::Impl {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> command_queue = nil;
    id<MTLCaptureScope> capture_scope = nil;
    id<MTLResidencySet> residency_set API_AVAILABLE(macos(15.0)) = nil;
    id<MTL4CommandQueue> mtl4_command_queue API_AVAILABLE(macos(26.0)) = nil;
    mutable id<MTL4Compiler> mtl4_fx_compiler API_AVAILABLE(macos(26.0)) = nil;

    struct PendingRemoval {
        id<MTLAllocation> allocation = nil;
        u64 retire_tick = 0;
    };
    mutable std::mutex residency_mutex;
    mutable std::vector<PendingRemoval> pending_removals;
    mutable std::atomic<bool> residency_dirty{false};
    mutable std::atomic<bool> has_pending_removals{false};
    mutable u64 residency_adds = 0;
    mutable u64 residency_removes = 0;
    mutable u64 residency_commits = 0;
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
        supports_etc2 = [impl->device supportsFamily:MTLGPUFamilyApple1];
#if TARGET_OS_OSX
        supports_bc = [impl->device supportsBCTextureCompression];
#else
        supports_bc = false;
#endif
        supports_metalfx_spatial = false;
        supports_metalfx_frame_interp = false;
        supports_metal4fx_spatial = false;
        supports_metal4fx_frame_interp = false;
#ifdef ENABLE_METALFX
        if (@available(macOS 13.0, iOS 16.0, *)) {
            supports_metalfx_spatial = [MTLFXSpatialScalerDescriptor supportsDevice:impl->device];
        }
        if (@available(macOS 26.0, *)) {
            supports_metal4fx_spatial = [MTLFXSpatialScalerDescriptor supportsMetal4FX:impl->device];
            supports_metalfx_frame_interp =
                [MTLFXFrameInterpolatorDescriptor supportsDevice:impl->device];
            supports_metal4fx_frame_interp =
                [MTLFXFrameInterpolatorDescriptor supportsMetal4FX:impl->device];
        }
#endif
        supports_memoryless = is_apple_silicon;
        if (@available(macOS 15.0, *)) {
            MTLResidencySetDescriptor* res_desc = [[MTLResidencySetDescriptor alloc] init];
            res_desc.label = @"AzaharResidencySet";
            res_desc.initialCapacity = 64;
            NSError* res_error = nil;
            id<MTLResidencySet> res_set =
                [impl->device newResidencySetWithDescriptor:res_desc error:&res_error];
            if (res_set != nil) {
                impl->residency_set = res_set;
                [impl->command_queue addResidencySet:res_set];
                [res_set requestResidency];
                [res_set commit];
                supports_residency_sets = true;
            } else {
                LOG_WARNING(Render_Metal, "Failed to create MTLResidencySet: {}",
                            res_error ? [[res_error localizedDescription] UTF8String]
                                      : "Unknown error");
            }
        }
        if (@available(macOS 26.0, *)) {
            const char* disable_mtl4 = std::getenv("AZAHAR_METAL_DISABLE_MTL4");
            const bool mtl4_disabled =
                (disable_mtl4 != nullptr && std::string_view{disable_mtl4} == "1");
            if (!mtl4_disabled) {
                MTL4CommandQueueDescriptor* q4_desc = [[MTL4CommandQueueDescriptor alloc] init];
                q4_desc.label = @"AzaharMTL4CommandQueue";
                NSError* q4_err = nil;
                id<MTL4CommandQueue> q4 =
                    [impl->device newMTL4CommandQueueWithDescriptor:q4_desc error:&q4_err];
                if (q4 != nil) {
                    if (supports_residency_sets && impl->residency_set != nil) {
                        [q4 addResidencySet:impl->residency_set];
                    }
                    impl->mtl4_command_queue = q4;
                    supports_metal4 = true;
                } else {
                    LOG_WARNING(Render_Metal, "Failed to create MTL4CommandQueue: {}",
                                q4_err ? [[q4_err localizedDescription] UTF8String]
                                       : "Unknown error");
                }
            }
        }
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
                 "Mesh={}, Packed16={}, ASTC={}, ETC2={}, BC={}, MetalFXSpatial={}, "
                 "MetalFX4Spatial={}, MetalFXFrameInterp={}, MetalFX4FrameInterp={}, "
                 "Memoryless={}, ResidencySets={}, Metal4={}, MaxMSAA={}x",
                 is_apple_silicon, has_unified_memory, supports_raster_order_groups,
                 supports_barycentric_coords, supports_mesh_shaders, supports_packed_16bit_formats,
                 supports_astc, supports_etc2, supports_bc, supports_metalfx_spatial,
                 supports_metal4fx_spatial, supports_metalfx_frame_interp,
                 supports_metal4fx_frame_interp, supports_memoryless, supports_residency_sets,
                 supports_metal4, max_sample_count);
    }
}

Device::~Device() {
    @autoreleasepool {
        if (@available(macOS 15.0, *)) {
            if (impl->residency_set != nil) {
                const ResidencyMetrics m = GetResidencyMetrics();
                {
                    std::lock_guard lock{impl->residency_mutex};
                    impl->pending_removals.clear();
                    impl->has_pending_removals.store(false, std::memory_order_release);
                    impl->residency_dirty.store(false, std::memory_order_release);
                    [impl->residency_set removeAllAllocations];
                    [impl->residency_set commit];
                    [impl->residency_set endResidency];
                }
                if (@available(macOS 26.0, *)) {
                    if (impl->mtl4_command_queue != nil) {
                        [impl->mtl4_command_queue removeResidencySet:impl->residency_set];
                    }
                }
                if (impl->command_queue != nil) {
                    [impl->command_queue removeResidencySet:impl->residency_set];
                }
                impl->residency_set = nil;
                LOG_INFO(Render_Metal,
                         "Metal ResidencySet summary: adds={}, removes={}, commits={}, "
                         "final_allocs={}, final_bytes={}",
                         m.adds, m.removes, m.commits, m.allocation_count, m.allocated_bytes);
            }
        }
    }
}

Device::ResidencyMetrics Device::GetResidencyMetrics() const noexcept {
    ResidencyMetrics out{};
    if (@available(macOS 15.0, *)) {
        std::lock_guard lock{impl->residency_mutex};
        out.adds = impl->residency_adds;
        out.removes = impl->residency_removes;
        out.commits = impl->residency_commits;
        if (impl->residency_set != nil) {
            out.allocation_count = static_cast<u64>(impl->residency_set.allocationCount);
            out.allocated_bytes = static_cast<u64>(impl->residency_set.allocatedSize);
        }
    }
    return out;
}

void Device::AddResidencyAllocation(id<MTLAllocation> allocation) const {
    if (allocation == nil || !supports_residency_sets) {
        return;
    }
    if ([allocation conformsToProtocol:@protocol(MTLResource)]) {
        id<MTLResource> res = static_cast<id<MTLResource>>(allocation);
        if (res.storageMode == MTLStorageModeMemoryless || res.heap != nil) {
            return;
        }
    }
    if (@available(macOS 15.0, *)) {
        std::lock_guard lock{impl->residency_mutex};
        if (impl->residency_set == nil || [impl->residency_set containsAllocation:allocation]) {
            return;
        }
        [impl->residency_set addAllocation:allocation];
        ++impl->residency_adds;
        impl->residency_dirty.store(true, std::memory_order_release);
    }
}

void Device::RemoveResidencyAllocation(id<MTLAllocation> allocation, u64 retire_tick) const {
    if (allocation == nil || !supports_residency_sets) {
        return;
    }
    if (@available(macOS 15.0, *)) {
        std::lock_guard lock{impl->residency_mutex};
        if (impl->residency_set == nil) {
            return;
        }
        if (retire_tick > 0) {
            impl->pending_removals.push_back(Impl::PendingRemoval{
                .allocation = allocation,
                .retire_tick = retire_tick,
            });
            impl->has_pending_removals.store(true, std::memory_order_release);
            return;
        }
        if ([impl->residency_set containsAllocation:allocation]) {
            [impl->residency_set removeAllocation:allocation];
            ++impl->residency_removes;
            impl->residency_dirty.store(true, std::memory_order_release);
        }
    }
}

void Device::FlushResidencyChanges(u64 completed_tick) const {
    if (!supports_residency_sets) {
        return;
    }
    if (!impl->residency_dirty.load(std::memory_order_acquire) &&
        !impl->has_pending_removals.load(std::memory_order_acquire)) {
        return;
    }
    if (@available(macOS 15.0, *)) {
        @autoreleasepool {
            std::lock_guard lock{impl->residency_mutex};
            if (impl->residency_set == nil) {
                return;
            }
            if (!impl->pending_removals.empty()) {
                std::size_t write_idx = 0;
                for (std::size_t i = 0; i < impl->pending_removals.size(); ++i) {
                    auto& entry = impl->pending_removals[i];
                    if (entry.retire_tick <= completed_tick) {
                        if (entry.allocation != nil &&
                            [impl->residency_set containsAllocation:entry.allocation]) {
                            [impl->residency_set removeAllocation:entry.allocation];
                            ++impl->residency_removes;
                            impl->residency_dirty.store(true, std::memory_order_relaxed);
                        }
                    } else {
                        if (write_idx != i) {
                            impl->pending_removals[write_idx] = std::move(entry);
                        }
                        ++write_idx;
                    }
                }
                impl->pending_removals.resize(write_idx);
                impl->has_pending_removals.store(!impl->pending_removals.empty(),
                                                 std::memory_order_release);
            }
            if (impl->residency_dirty.exchange(false, std::memory_order_acq_rel)) {
                [impl->residency_set commit];
                ++impl->residency_commits;
            }
        }
    }
}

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

id<MTL4CommandQueue> Device::GetMTL4CommandQueue() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_command_queue;
    }
    return nil;
}

id<MTL4Compiler> Device::CreateMTL4Compiler(id<MTL4PipelineDataSetSerializer> serializer) const {
    if (!IsValid() || !supports_metal4) {
        return nil;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            MTL4CompilerDescriptor* desc = [[MTL4CompilerDescriptor alloc] init];
            desc.label = @"AzaharMTL4Compiler";
            desc.pipelineDataSetSerializer = serializer;
            NSError* err = nil;
            id<MTL4Compiler> compiler = [impl->device newCompilerWithDescriptor:desc error:&err];
            if (!compiler) {
                LOG_WARNING(Render_Metal, "Failed to create MTL4Compiler: {}",
                            err ? [[err localizedDescription] UTF8String] : "Unknown error");
            }
            return compiler;
        }
    }
    return nil;
}

id<MTL4Compiler> Device::GetMTL4FXCompiler() const {
    if (!IsValid() || !supports_metal4) {
        return nil;
    }
    if (@available(macOS 26.0, *)) {
        if (!impl->mtl4_fx_compiler) {
            impl->mtl4_fx_compiler = CreateMTL4Compiler(nil);
        }
        return impl->mtl4_fx_compiler;
    }
    return nil;
}

id<MTL4Archive> Device::LoadMTL4Archive(NSURL* url) const {
    if (!IsValid() || !supports_metal4 || url == nil) {
        return nil;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            NSError* err = nil;
            id<MTL4Archive> arch = [impl->device newArchiveWithURL:url error:&err];
            if (!arch) {
                LOG_WARNING(Render_Metal, "Failed to load MTL4Archive {}: {}",
                            url.lastPathComponent ? [url.lastPathComponent UTF8String] : "unknown",
                            err ? [[err localizedDescription] UTF8String] : "Unknown error");
            }
            return arch;
        }
    }
    return nil;
}

id<MTLResidencySet> Device::GetResidencySet() const noexcept {
    if (@available(macOS 15.0, *)) {
        return impl->residency_set;
    }
    return nil;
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

id<MTLLibrary> Device::CompileShaderLibrary(std::string_view source, std::string_view label,
                                            ShaderCompileOptions compile_options) const {
    if (!IsValid()) {
        return nil;
    }
    @autoreleasepool {
        NSError* error = nil;
        NSString* ns_source = [[NSString alloc] initWithBytes:source.data()
                                                       length:source.size()
                                                     encoding:NSUTF8StringEncoding];
        MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
        if (@available(macOS 15.0, iOS 18.0, *)) {
            switch (compile_options.math_mode) {
            case ShaderMathMode::Safe:
                opts.mathMode = MTLMathModeSafe;
                break;
            case ShaderMathMode::Relaxed:
                opts.mathMode = MTLMathModeRelaxed;
                break;
            case ShaderMathMode::Fast:
            default:
                opts.mathMode = MTLMathModeFast;
                break;
            }
            if (compile_options.use_msl_3_2) {
                opts.languageVersion = MTLLanguageVersion3_2;
            }
        } else {
            opts.fastMathEnabled = (compile_options.math_mode != ShaderMathMode::Safe);
        }
        if (@available(macOS 13.0, iOS 16.0, *)) {
            opts.optimizationLevel = compile_options.optimize_for_size
                                         ? MTLLibraryOptimizationLevelSize
                                         : MTLLibraryOptimizationLevelDefault;
        }
        id<MTLLibrary> library = [impl->device newLibraryWithSource:ns_source
                                                            options:opts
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

id<MTLFunction> Device::SpecializeFunction(id<MTLLibrary> library, std::string_view name,
                                           std::span<const FunctionConstant> constants) const {
    if (!library) {
        return nil;
    }
    @autoreleasepool {
        NSString* ns_name = [[NSString alloc] initWithBytes:name.data()
                                                     length:name.size()
                                                   encoding:NSUTF8StringEncoding];
        if (constants.empty()) {
            return [library newFunctionWithName:ns_name];
        }
        MTLFunctionConstantValues* values = [[MTLFunctionConstantValues alloc] init];
        for (const FunctionConstant& c : constants) {
            [values setConstantValue:&c.bool_value type:MTLDataTypeBool atIndex:c.index];
        }
        NSError* error = nil;
        id<MTLFunction> func = [library newFunctionWithName:ns_name
                                             constantValues:values
                                                      error:&error];
        if (!func) {
            LOG_ERROR(Render_Metal, "Failed to specialize MSL function '{}': {}", name,
                      error ? [[error localizedDescription] UTF8String] : "Unknown error");
            return nil;
        }
        return func;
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
