// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include "common/common_types.h"
#include "video_core/custom_textures/custom_format.h"
#include "video_core/pica/regs_pipeline.h"
#include "video_core/rasterizer_cache/pixel_format.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

struct FormatTraits {
    bool native_supported = false;
    bool needs_conversion = false;
    bool is_depth = false;
    bool is_stencil = false;
    bool is_compressed = false;
    u32 bytes_per_pixel = 4;
    u32 mtl_pixel_format = 0;

    bool operator==(const FormatTraits&) const = default;
};

struct AttribTraits {
    bool is_signed_int = false;
    bool is_unsigned_int = false;
    u32 component_count = 4;
    u32 size_bytes = 0;
    u32 mtl_vertex_format = 0;

    bool operator==(const AttribTraits&) const = default;
};

class Device {
public:
    explicit Device();
    ~Device();

    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;

    [[nodiscard]] bool IsValid() const noexcept;
    [[nodiscard]] std::string_view GetDeviceName() const noexcept {
        return device_name;
    }

    [[nodiscard]] bool IsAppleSilicon() const noexcept {
        return is_apple_silicon;
    }
    [[nodiscard]] bool SupportsFramebufferFetch() const noexcept {
        return is_apple_silicon;
    }
    [[nodiscard]] bool HasUnifiedMemory() const noexcept {
        return has_unified_memory;
    }
    [[nodiscard]] bool SupportsRasterOrderGroups() const noexcept {
        return supports_raster_order_groups;
    }
    [[nodiscard]] bool SupportsBarycentricCoords() const noexcept {
        return supports_barycentric_coords;
    }
    [[nodiscard]] bool SupportsMeshShaders() const noexcept {
        return supports_mesh_shaders;
    }
    [[nodiscard]] bool SupportsPacked16BitFormats() const noexcept {
        return supports_packed_16bit_formats;
    }
    [[nodiscard]] bool SupportsASTC() const noexcept {
        return supports_astc;
    }
    [[nodiscard]] bool SupportsETC2() const noexcept {
        return supports_etc2;
    }
    [[nodiscard]] bool SupportsBC() const noexcept {
        return supports_bc;
    }
    [[nodiscard]] bool SupportsMetalFXSpatial() const noexcept {
        return supports_metalfx_spatial;
    }
    [[nodiscard]] bool SupportsMetalFXFrameInterpolator() const noexcept {
        return supports_metalfx_frame_interp;
    }
    [[nodiscard]] bool SupportsMetal4FXSpatial() const noexcept {
        return supports_metal4fx_spatial;
    }
    [[nodiscard]] bool SupportsMetal4FXFrameInterpolator() const noexcept {
        return supports_metal4fx_frame_interp;
    }
    [[nodiscard]] bool SupportsMemoryless() const noexcept {
        return supports_memoryless;
    }
    [[nodiscard]] bool SupportsResidencySets() const noexcept {
        return supports_residency_sets;
    }
    [[nodiscard]] bool SupportsMetal4() const noexcept {
        return supports_metal4;
    }
    struct ResidencyMetrics {
        u64 adds{};
        u64 removes{};
        u64 commits{};
        u64 allocation_count{};
        u64 allocated_bytes{};
    };
    [[nodiscard]] ResidencyMetrics GetResidencyMetrics() const noexcept;
    [[nodiscard]] u8 GetMaxSampleCount() const noexcept {
        return max_sample_count;
    }
    [[nodiscard]] bool SupportsSampleCount(u8 sample_count) const noexcept;
    [[nodiscard]] u32 GetUniformBufferAlignment() const noexcept {
        return uniform_buffer_alignment;
    }
    [[nodiscard]] u32 GetMaxAnisotropy() const noexcept {
        return 16;
    }

    void BeginFrameCaptureScope() const;
    void EndFrameCaptureScope() const;
    [[nodiscard]] bool IsCaptureInProgress() const noexcept;

    [[nodiscard]] const FormatTraits& GetTraits(VideoCore::PixelFormat format) const;
    [[nodiscard]] const FormatTraits& GetTraits(VideoCore::CustomPixelFormat format) const;
    [[nodiscard]] const AttribTraits& GetAttribTraits(
        Pica::PipelineRegs::VertexAttributeFormat format, u32 count) const;

    enum class ShaderMathMode : u8 {
        Fast = 0,
        Relaxed = 1,
        Safe = 2,
    };
    struct ShaderCompileOptions {
        ShaderMathMode math_mode = ShaderMathMode::Fast;
        bool optimize_for_size = false;
        bool use_msl_3_2 = true;
    };
    struct FunctionConstant {
        u32 index = 0;
        bool bool_value = false;
    };

#ifdef __OBJC__
    [[nodiscard]] id<MTLDevice> GetDevice() const noexcept;
    [[nodiscard]] id<MTLCommandQueue> GetCommandQueue() const noexcept;
    [[nodiscard]] id<MTL4CommandQueue> GetMTL4CommandQueue() const noexcept API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4Compiler> CreateMTL4Compiler(
        id<MTL4PipelineDataSetSerializer> serializer) const API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4Compiler> GetMTL4FXCompiler() const API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4Archive> LoadMTL4Archive(NSURL* url) const API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTLResidencySet> GetResidencySet() const noexcept API_AVAILABLE(macos(15.0));
    [[nodiscard]] id<MTLLibrary> CompileShaderLibrary(
        std::string_view source, std::string_view label,
        ShaderCompileOptions options = ShaderCompileOptions{ShaderMathMode::Fast, false,
                                                            true}) const;
    [[nodiscard]] id<MTLFunction> SpecializeFunction(
        id<MTLLibrary> library, std::string_view name,
        std::span<const FunctionConstant> constants) const;
    [[nodiscard]] MTLPixelFormat ToMTLPixelFormat(VideoCore::PixelFormat format) const;
    [[nodiscard]] MTLPixelFormat ToMTLPixelFormat(VideoCore::CustomPixelFormat format) const;
    [[nodiscard]] MTLVertexFormat ToMTLVertexFormat(
        Pica::PipelineRegs::VertexAttributeFormat format, u32 count) const;

    /// Adds a long-lived allocation (heap, buffer, or standalone non-memoryless texture) to the
    /// queue-attached MTLResidencySet. Changes are batched until FlushResidencyChanges() runs.
    void AddResidencyAllocation(id<MTLAllocation> allocation) const;
    /// Schedules removal of `allocation` from the MTLResidencySet. When `retire_tick == 0` it is
    /// removed on the next commit; otherwise it stays resident until `completed_tick >= retire_tick`.
    void RemoveResidencyAllocation(id<MTLAllocation> allocation, u64 retire_tick = 0) const;
#endif
    /// Applies pending residency additions and matured removals on the queue's MTLResidencySet.
    void FlushResidencyChanges(u64 completed_tick = 0) const;

private:
    void BuildFormatTables();
    void BuildAttribTable();

    struct Impl;
    std::unique_ptr<Impl> impl;

    std::string device_name;
    bool is_apple_silicon = false;
    bool has_unified_memory = false;
    bool supports_raster_order_groups = false;
    bool supports_barycentric_coords = false;
    bool supports_mesh_shaders = false;
    bool supports_packed_16bit_formats = false;
    bool supports_astc = false;
    bool supports_etc2 = false;
    bool supports_bc = false;
    bool supports_metalfx_spatial = false;
    bool supports_metalfx_frame_interp = false;
    bool supports_metal4fx_spatial = false;
    bool supports_metal4fx_frame_interp = false;
    bool supports_memoryless = false;
    bool supports_residency_sets = false;
    bool supports_metal4 = false;
    u8 max_sample_count = 1;
    u32 supported_sample_counts_mask = 1;
    u32 uniform_buffer_alignment = 256;

    FormatTraits null_format_traits{};
    std::array<FormatTraits, VideoCore::PIXEL_FORMAT_COUNT> format_table{};
    std::array<FormatTraits, 8> custom_format_table{};
    std::array<AttribTraits, 16> attrib_table{};
};

} // namespace Metal
