// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include "common/common_types.h"
#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"
#include "video_core/shader/generator/msl_shader_gen.h"

namespace Pica {
class PicaCore;
}

namespace VideoCore {
class CustomTexManager;
class RendererBase;
} // namespace VideoCore

namespace Metal {

class Device;
class Scheduler;
struct ScreenInfo;

class RasterizerMetal : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             VideoCore::RendererBase& renderer, const Device& device,
                             Scheduler& scheduler, TextureRuntime& runtime);
    ~RasterizerMetal() override;

    void TickFrame();
    void LoadDefaultDiskResources(const std::atomic_bool& stop_loading,
                                  const VideoCore::DiskResourceLoadCallback& callback) override;
    void SwitchDiskResources(u64 title_id) override;

    void DrawTriangles() override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;

    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);

private:
    bool AccelerateDrawBatch(bool is_indexed) override;
    bool Draw(bool accelerate, bool is_indexed);

    void SyncDrawState();
    void SetupVertexArray();
    void SetupFixedAttribs(u8* mapped_base, u64 buffer_base_offset, u64& buffer_offset);
    void SyncAndUploadLUTs();
    void SyncAndUploadLUTsLF();
    void UploadUniforms(
        bool accelerate_draw,
        const Pica::Shader::Generator::MSL::MeshDrawUniforms* mesh_uniforms = nullptr);

private:
    const Device& device;
    Scheduler& scheduler;
    TextureRuntime& runtime;
    RasterizerCache res_cache;
    PipelineCache pipeline_cache;

    StreamBuffer stream_buffer;
    StreamBuffer uniform_buffer;
    StreamBuffer texture_buffer;
    StreamBuffer texture_lf_buffer;

    u32 uniform_buffer_alignment{};
    u32 uniform_size_aligned_vs_pica{};
    u32 uniform_size_aligned_vs{};
    u32 uniform_size_aligned_fs{};
    u32 uniform_size_aligned_mesh{};

    u64 vs_pica_uniform_offset{};
    u64 vs_uniform_offset{};
    u64 fs_uniform_offset{};
    u64 mesh_uniform_offset{};

    VertexArrayInfo vertex_info{};
    PipelineInfo pipeline_info{};
    DynamicState dynamic_info{};
    std::array<bool, 16> enable_attributes{};
    std::array<u64, 13> binding_offsets{};
};

} // namespace Metal
