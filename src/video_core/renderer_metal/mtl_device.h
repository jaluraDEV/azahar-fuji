// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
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
    [[nodiscard]] bool SupportsBC() const noexcept {
        return supports_bc;
    }
    [[nodiscard]] bool SupportsMetalFXSpatial() const noexcept {
        return supports_metalfx_spatial;
    }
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

#ifdef __OBJC__
    [[nodiscard]] id<MTLDevice> GetDevice() const noexcept;
    [[nodiscard]] id<MTLCommandQueue> GetCommandQueue() const noexcept;
    [[nodiscard]] id<MTLLibrary> CompileShaderLibrary(std::string_view source,
                                                      std::string_view label) const;
    [[nodiscard]] MTLPixelFormat ToMTLPixelFormat(VideoCore::PixelFormat format) const;
    [[nodiscard]] MTLPixelFormat ToMTLPixelFormat(VideoCore::CustomPixelFormat format) const;
    [[nodiscard]] MTLVertexFormat ToMTLVertexFormat(
        Pica::PipelineRegs::VertexAttributeFormat format, u32 count) const;
#endif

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
    bool supports_bc = false;
    bool supports_metalfx_spatial = false;
    u8 max_sample_count = 1;
    u32 supported_sample_counts_mask = 1;
    u32 uniform_buffer_alignment = 256;

    FormatTraits null_format_traits{};
    std::array<FormatTraits, VideoCore::PIXEL_FORMAT_COUNT> format_table{};
    std::array<FormatTraits, 8> custom_format_table{};
    std::array<AttribTraits, 16> attrib_table{};
};

} // namespace Metal
