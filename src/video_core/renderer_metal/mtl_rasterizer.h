// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <unordered_set>
#include <vector>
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

#include "video_core/renderer_metal/mtl_motion_vectors.h"

namespace Metal {

class Device;
class Scheduler;
struct ScreenInfo;

class RasterizerMetal : public VideoCore::RasterizerAccelerated {
public:
    struct PerfMetrics {
        u64 draws_total{};
        u64 draws_hw_vs{};
        u64 draws_mesh{};
        u64 draws_mesh_gs{};
        u64 draws_cpu_fallback{};
        u64 draws_uber{};
        u64 draws_hw_uber_bridge{};
        u64 draws_uber_vs{};
        u64 draws_early_z{};
        u64 draws_frag_depth{};
        u64 draws_no_depth_att{};
        u64 flush_region_calls{};
        u64 flush_invalidate_calls{};
        u64 invalidate_region_calls{};
        u64 invalidate_region_le8{};
        u64 flush_from_upload_va{};
        u64 flush_from_var_prim{};
        u64 flush_from_load_fb{};
        u64 display_transfer_sw_fallbacks{};
        u64 texture_copy_sw_fallbacks{};
    };

    explicit RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             VideoCore::RendererBase& renderer, const Device& device,
                             Scheduler& scheduler, TextureRuntime& runtime);
    ~RasterizerMetal() override;

    void TickFrame();
    [[nodiscard]] u64 GetTotalDraws() const noexcept {
        return perf_metrics.draws_total;
    }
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
    bool SupportsHardwareGeometryShaders() const override;

#ifdef __OBJC__
    /// Records the top screen's active depth buffer so `AccelerateDisplayTransfer` replays
    /// geometry motion vectors right when each rendered frame transfers (matching double- and
    /// triple-buffered displays without hard-coded lag).
    void SetActiveTopDepthTexture(id<MTLTexture> depth_tex) noexcept;

    /// Looks up a previously replayed motion-vector texture by frame ID.
    [[nodiscard]] id<MTLTexture> GetMotionVectorTexture(u64 frame_id) const noexcept;

    /// Replays recorded opaque / alpha-tested draws matching `depth_src` into a private
    /// `RGBA16Float` motion-vector texture. Sets `out_scene_cut` when draw matching drops sharply.
    [[nodiscard]] id<MTLTexture> RenderMotionVectors(id<MTLTexture> depth_src,
                                                     bool& out_scene_cut,
                                                     u64* out_frame_id = nullptr);

    /// Looks up a previously replayed 3D directional shadow map and its light-space parameters.
    [[nodiscard]] id<MTLTexture> GetShadowMapTexture(u64 frame_id,
                                                     ShadowMapParams& out_params) const noexcept;

    /// Replays recorded depth-writing 3D draws into a directional shadow map.
    [[nodiscard]] id<MTLTexture> RenderShadowMap(id<MTLTexture> depth_src,
                                                 const ShadowMapParams& params,
                                                 u64* out_frame_id = nullptr);

    /// Updates the smoothed view-space scene center/extent used to auto-fit the 3D shadow map.
    void SetShadowSceneBounds(float center_z, float half_extent) noexcept;
    [[nodiscard]] bool GetDetectedProjection(float& out_fov_deg, float& out_far_near_ratio,
                                             float& out_near_plane) const noexcept;
    [[nodiscard]] ShadowMapParams BuildDefaultShadowMapParams(u32 out_w, u32 out_h,
                                                              bool is_landscape) const noexcept;
#endif
    /// Drops motion-vector history (e.g., when frame interpolation is disabled).
    void ReleaseMotionVectorResources(u64 retire_tick = 0);

    [[nodiscard]] PipelineCache& GetPipelineCache() noexcept {
        return pipeline_cache;
    }
    [[nodiscard]] const PipelineCache& GetPipelineCache() const noexcept {
        return pipeline_cache;
    }
    [[nodiscard]] bool IsGSGpuB15Seeded() const noexcept {
        return gs_gpu_b15_seeded;
    }
    [[nodiscard]] const PerfMetrics& GetPerfMetrics() const noexcept {
        return perf_metrics;
    }
    void RecordDisplayFlush() noexcept {
        ++perf_metrics.flush_from_load_fb;
    }

private:
    void SetGSGpuB15Seeded(bool seeded, u64 program_hash = 0, u64 uniforms_hash = 0) noexcept {
        if (gs_gpu_b15_seeded != seeded) {
            gs_gpu_b15_uniform_dirty = true;
        }
        gs_gpu_b15_seeded = seeded;
        gs_gpu_b15_program_hash = seeded ? program_hash : 0;
        gs_gpu_b15_uniforms_hash = seeded ? uniforms_hash : 0;
    }
    struct MeshGSDispatchParams {
        bool enabled{};
        bool is_variable_prim{};
        bool uses_object_shader{};
        bool uses_b15_init{};
        u32 invocation_count{};
        u32 max_prims_per_inv{};
        u32 invocations_per_tg{};
        u32 var_min_idx{};
        u32 var_max_idx{};
        u64 b15_program_hash{};
        u64 b15_uniforms_hash{};
        Pica::Shader::Generator::MSL::GSAnalysisResult analysis{};
    };

    bool AccelerateDrawBatch(bool is_indexed) override;
    bool Draw(bool accelerate, bool is_indexed);
    bool Draw(bool accelerate, bool is_indexed, const MeshGSDispatchParams& gs_params,
              bool queue_specialized_if_missing = true);
    VertexArrayInfo ComputeVertexArrayInfoForRange(u32 vertex_min, u32 vertex_max,
                                                 u32 stride_alignment) const;

    void SyncPipelineState();
    void SyncDrawState();
    void BuildVertexLayout();
    void UploadVertexArray();
    void UploadFixedAttribs(u8* mapped_base, u64 buffer_base_offset, u64& buffer_offset);
    void SyncAndUploadLUTs();
    void SyncAndUploadLUTsLF();
    void UploadUniforms(
        bool accelerate_draw, bool use_gs,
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

    struct Impl;
    std::unique_ptr<Impl> impl;
    PerfMetrics perf_metrics{};

    u32 uniform_buffer_alignment{};
    u32 uniform_size_aligned_vs_pica{};
    u32 uniform_size_aligned_vs{};
    u32 uniform_size_aligned_fs{};
    u32 uniform_size_aligned_mesh{};

    u64 vs_pica_uniform_offset{};
    u64 gs_pica_uniform_offset{};
    u64 vs_uniform_offset{};
    u64 fs_uniform_offset{};
    u64 mesh_uniform_offset{};

    std::unordered_set<u64> logged_unsupported_gs;
    std::vector<u16> scratch_var_indices;
    std::vector<Pica::Shader::Generator::MSL::VarPrimDesc> scratch_var_descs;
    bool gs_gpu_b15_seeded{};
    bool gs_gpu_b15_uniform_dirty{};
    u64 gs_gpu_b15_program_hash{};
    u64 gs_gpu_b15_uniforms_hash{};
    bool pending_accelerated_fallback{};

    VertexArrayInfo vertex_info{};
    PipelineInfo pipeline_info{};
    DynamicState dynamic_info{};
    std::array<bool, 16> enable_attributes{};
    std::array<u64, 13> binding_offsets{};
};

} // namespace Metal
