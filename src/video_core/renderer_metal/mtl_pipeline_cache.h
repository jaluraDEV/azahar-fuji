// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <type_traits>
#include <vector>
#include "common/bit_field.h"
#include "common/common_types.h"
#include "common/hash.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/regs_pipeline.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/rasterizer_interface.h"

namespace Pica {
class PicaCore;
namespace Shader::Generator::MSL {
struct GSAnalysisResult;
}
} // namespace Pica

namespace Metal {

class Device;
class Scheduler;
struct RenderEncoderStateCache;

struct PreparedPipeline {
    void* pso{nullptr};
    bool ready{false};
    bool used_uber_bridge{false};
    bool used_uber_vs{false};
    bool used_hw_blend{false}; // Bridge only: opaque fast FS + fixed-function PICA blend.
    u8 uber_fast_mode{0}; // 0=full, 1=fast_fb_blend, 2=fast_opaque, 3=fast_hw_blend
};

struct VertexAttribute {
    union {
        u32 raw{};
        BitField<0, 4, u32> binding;
        BitField<4, 4, u32> location;
        BitField<8, 12, u32> offset;
        BitField<20, 4, Pica::PipelineRegs::VertexAttributeFormat> type;
        BitField<24, 4, u32> size;
    };

    bool operator==(const VertexAttribute& other) const {
        return raw == other.raw;
    }
};
static_assert(std::has_unique_object_representations_v<VertexAttribute>);

struct VertexBinding {
    union {
        u32 raw{};
        BitField<0, 4, u32> binding;
        BitField<4, 1, u32> fixed;
        BitField<5, 16, u32> byte_count;
    };

    bool operator==(const VertexBinding& other) const {
        return raw == other.raw;
    }
};
static_assert(std::has_unique_object_representations_v<VertexBinding>);

struct VertexLayout {
    u32 binding_count{};
    u32 attribute_count{};
    std::array<VertexBinding, 13> bindings{};
    std::array<VertexAttribute, 16> attributes{};

    u64 Hash() const {
        return Common::ComputeStructHash64(*this);
    }

    bool operator==(const VertexLayout& other) const = default;
};
static_assert(std::has_unique_object_representations_v<VertexLayout>);

struct RasterizationState {
    union {
        u32 raw{};
        BitField<0, 2, Pica::RasterizerRegs::CullMode> cull_mode;
        BitField<2, 2, Pica::PipelineRegs::TriangleTopology> topology;
        BitField<4, 1, u32> flip_viewport;
    };

    bool operator==(const RasterizationState& other) const {
        return raw == other.raw;
    }
};
static_assert(std::has_unique_object_representations_v<RasterizationState>);

struct DepthStencilState {
    union {
        u64 raw{};
        BitField<0, 1, u64> depth_test_enable;
        BitField<1, 1, u64> depth_write_enable;
        BitField<2, 4, Pica::FramebufferRegs::CompareFunc> depth_compare_op;
        BitField<6, 1, u64> stencil_test_enable;
        BitField<7, 4, Pica::FramebufferRegs::StencilAction> stencil_fail_op;
        BitField<11, 4, Pica::FramebufferRegs::StencilAction> stencil_pass_op;
        BitField<15, 4, Pica::FramebufferRegs::StencilAction> stencil_depth_fail_op;
        BitField<19, 4, Pica::FramebufferRegs::CompareFunc> stencil_compare_op;
        BitField<24, 8, u64> stencil_compare_mask;
        BitField<32, 8, u64> stencil_write_mask;
    };

    u64 Hash() const {
        return raw;
    }

    bool operator==(const DepthStencilState& other) const {
        return raw == other.raw;
    }
};
static_assert(std::is_trivially_copyable_v<DepthStencilState> &&
              sizeof(DepthStencilState) == sizeof(u64));

struct BlendingState {
    u8 alphablend_enable{};
    u8 shader_blend_or_logic_op{};
    u16 _pad{0};
    Pica::FramebufferRegs::LogicOp logic_op{Pica::FramebufferRegs::LogicOp::Copy};
    Pica::FramebufferRegs::BlendEquation color_blend_eq{Pica::FramebufferRegs::BlendEquation::Add};
    Pica::FramebufferRegs::BlendEquation alpha_blend_eq{Pica::FramebufferRegs::BlendEquation::Add};
    Pica::FramebufferRegs::BlendFactor src_color_blend_factor{
        Pica::FramebufferRegs::BlendFactor::One};
    Pica::FramebufferRegs::BlendFactor dst_color_blend_factor{
        Pica::FramebufferRegs::BlendFactor::Zero};
    Pica::FramebufferRegs::BlendFactor src_alpha_blend_factor{
        Pica::FramebufferRegs::BlendFactor::One};
    Pica::FramebufferRegs::BlendFactor dst_alpha_blend_factor{
        Pica::FramebufferRegs::BlendFactor::Zero};
    u32 color_write_mask{0xF};

    bool operator==(const BlendingState& other) const = default;
};
static_assert(std::has_unique_object_representations_v<BlendingState>);

/// True when PICA's alpha blending is a bit-exact no-op for the channels selected by write_mask
/// (Add/One/Zero for RGB and, when write_mask enables alpha, for alpha as well).
inline bool IsNoOpAlphaBlend(const BlendingState& blending, u8 write_mask) noexcept {
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    if (blending.alphablend_enable == 0 ||
        blending.color_blend_eq != BlendEquation::Add ||
        blending.src_color_blend_factor != BlendFactor::One ||
        blending.dst_color_blend_factor != BlendFactor::Zero) {
        return false;
    }
    if ((write_mask & 0x8u) == 0) {
        return true;
    }
    return blending.alpha_blend_eq == BlendEquation::Add &&
           blending.src_alpha_blend_factor == BlendFactor::One &&
           blending.dst_alpha_blend_factor == BlendFactor::Zero;
}

/// Convenience overload using the BlendingState's own color_write_mask (default 0xF).
inline bool IsNoOpAlphaBlend(const BlendingState& blending) noexcept {
    return IsNoOpAlphaBlend(blending, static_cast<u8>(blending.color_write_mask));
}

struct AttachmentInfo {
    u32 color_pixel_format{}; // MTLPixelFormat underlying value (0 = Invalid)
    u32 depth_pixel_format{}; // MTLPixelFormat underlying value (0 = Invalid)
    u8 sample_count{1};
    u8 shadow_rendering{};
    u16 _pad{0};

    bool operator==(const AttachmentInfo& other) const = default;
};
static_assert(std::has_unique_object_representations_v<AttachmentInfo>);

struct DynamicState {
    u32 blend_color{};
    u32 stencil_reference{};
};

struct CompileMetrics {
    u64 sync_library_compiles{};
    u64 sync_pipeline_compiles{};
    u64 async_library_compiles{};
    u64 async_pipeline_compiles{};
    u64 dedup_shader_hits{};
    u64 mesh_gs_async_cpu_fallbacks{};
    u64 accelerated_async_cpu_fallbacks{};
    u64 uber_fallback_draws{};
    u64 uber_ondemand_pso_compiles{};
    u64 hw_uber_bridge_draws{};
    u64 uber_vs_draws{};
    u64 uber_fast_opaque_draws{};
    u64 uber_fast_blend_draws{};
    u64 uber_fast_hw_blend_draws{};
    u64 uber_full_draws{};
    u64 bg_prewarm_queued{};
    u64 bg_prewarm_completed{};
    double avg_mesh_gs_compile_ms{};
    double avg_spec_compile_ms{};
    u32 max_concurrent_compiles{};
};

/// One entry of the fast-mode (mode 1..3) Uber prewarm task plan. Diagnostic/test view only:
/// querying it never builds PSOs. `kind`: 0 = FS, 1 = UberVS, 2 = UberMeshVS.
struct UberFastPrewarmCoverage {
    u32 color_pixel_format{};
    u32 depth_pixel_format{};
    u8 sample_count{1};
    u8 use_hw_depth{};
    u8 uber_fast_mode{};
    u8 color_write_mask{};
    u8 kind{};
    bool is_core{};
};

struct PipelineInfo {
    VertexLayout vertex_layout;
    RasterizationState rasterization;
    DepthStencilState depth_stencil;
    BlendingState blending;
    AttachmentInfo attachments;
    bool is_hw_vs{};
    bool is_mesh_shader{};
    bool is_mesh_gs{};
    bool mesh_gs_uses_object{};
    u8 mesh_subdiv_level{};
    u32 mesh_gs_payload_bytes{};
};

/// Why ComputeUberFastMode rejected the fast (discard-free) fragment variants for a draw.
enum class UberFastReject : u8 {
    None = 0,
    ShadowOrDepth,
    Tex0,
    ProcTex,
    Alpha,
    Scissor,
    Gas,
    BlendOrMask,
};

/// Returns 0=full, 1=fast_fb_blend, 2=fast_opaque, 3=fast_hw_blend. If `reject` is given it
/// receives the rejection reason when the result is 0.
u8 ComputeUberFastMode(const Pica::RegsInternal& regs, const PipelineInfo& info,
                       UberFastReject* reject = nullptr) noexcept;

class PipelineCache {
public:
    explicit PipelineCache(const Device& device, Scheduler& scheduler);
    ~PipelineCache();

    void SetAccurateMul(bool enable);
    void SetAccurateColorTruncation(bool enable);
    void SetUseFP16Shaders(bool enable) noexcept;
    [[nodiscard]] bool UsesFP16Shaders() const noexcept;

    bool UseProgrammableVertexShader(const Pica::RegsInternal& regs, Pica::ShaderSetup& setup,
                                     const VertexLayout& layout);
    bool UseProgrammableMeshShader(const Pica::RegsInternal& regs, Pica::ShaderSetup& setup,
                                   u32 subdiv_level = 0);
    bool UseProgrammableMeshGeometryShader(
        const Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup, Pica::ShaderSetup& gs_setup);
    bool UseProgrammableMeshGeometryShader(
        const Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup, Pica::ShaderSetup& gs_setup,
        const Pica::Shader::Generator::MSL::GSAnalysisResult& gs_analysis);
    void UseTrivialVertexShader();
    void UseFragmentShader(const Pica::RegsInternal& regs, bool has_color_attachment,
                           bool has_depth_attachment);

    [[nodiscard]] bool SupportsMeshShaders() const noexcept;
    [[nodiscard]] bool CurrentMeshGSUsesObjectShader() const noexcept;
    [[nodiscard]] u32 CurrentMeshGSPayloadLength() const noexcept;
    [[nodiscard]] u64 CurrentFragmentShaderHash() const noexcept;
    [[nodiscard]] u64 CurrentVertexShaderHash() const noexcept;
    [[nodiscard]] bool CanUseUberFragmentShader(const Pica::RegsInternal& regs,
                                                bool has_color_attachment,
                                                bool has_depth_attachment) const noexcept;
    /**
     * Ensures the standard non-shadow 2D `PicaUberFS` pipelines are prewarmed for `sample_count`
     * (clamped downward to the highest device-supported sample count if needed).
     */
    void EnsureUberPipelinesPrewarmed(u8 sample_count);
    [[nodiscard]] void* DummyShadowTexture() const noexcept;
    bool NeedsShaderBlendOrLogicOp(const Pica::RegsInternal& regs) const;
    bool UsesFramebufferFetch() const;

    /**
     * Checks whether the final specialized PSO (HW-VS, Lighting-Mesh, or MeshGS) for `info` is
     * already cached; when async shaders are active and missing (and either `MeshGS` or the
     * precompiled Ubershader can bridge the draw), queues the async build and returns false so
     * the caller can fall back in 0 ms via `LoadVertices()` -> `DrawTriangles()`.
     */
    bool PrepareAcceleratedPipelineOrQueueAsync(const PipelineInfo& info,
                                                const Pica::RegsInternal& regs);

    [[nodiscard]] PreparedPipeline PrepareAcceleratedPipeline(const PipelineInfo& info,
                                                              const Pica::RegsInternal& regs,
                                                              bool can_uber);

    /**
     * Looks up (or compiles) the active MTLRenderPipelineState and MTLDepthStencilState,
     * applying them along with dynamic raster/stencil/blend-color state to `render_encoder`.
     * Pass an `id<MTLRenderCommandEncoder>` bridged as `void*` from ObjC++ callers.
     * Returns false when async shader compilation defers the draw to background workers.
     */
    bool BindPipeline(void* render_encoder, const PipelineInfo& info, const DynamicState& dynamic,
                      bool wait_built = false);

    bool BindPipeline(void* render_encoder, const PipelineInfo& info, const DynamicState& dynamic,
                      const Pica::RegsInternal& regs, bool wait_built,
                      bool queue_specialized_if_missing, bool* out_used_uber);

    bool BindPreparedPipeline(void* render_encoder, void* pre_resolved_pso,
                              const PipelineInfo& info, const DynamicState& dynamic,
                              const Pica::RegsInternal& regs, bool wait_built,
                              bool queue_specialized_if_missing, bool can_uber,
                              bool* out_used_uber, RenderEncoderStateCache* encoder_state);

    bool BindPreparedPipeline(void* render_encoder, const PreparedPipeline& prepared,
                              const PipelineInfo& info, const DynamicState& dynamic,
                              const Pica::RegsInternal& regs, bool wait_built,
                              bool queue_specialized_if_missing, bool can_uber,
                              bool* out_used_uber, RenderEncoderStateCache* encoder_state);

    void LoadCache(u64 title_id, const std::atomic_bool& stop_loading,
                   const VideoCore::DiskResourceLoadCallback& callback);
    void SwitchCache(u64 title_id, const VideoCore::DiskResourceLoadCallback& callback);
    void SaveArchive();
    void TickFrame();
    void WaitForAsyncWorkers();

    [[nodiscard]] CompileMetrics GetCompileMetrics() const noexcept;
    [[nodiscard]] std::vector<UberFastPrewarmCoverage>
    GetUberFastPrewarmCoverage(u8 sample_count) const;
    void ResetCompileMetrics() noexcept;
    [[nodiscard]] u32 GetCompileConcurrencyLimit() const noexcept;
    [[nodiscard]] std::string GetArchiveErrorLog() const;
    [[nodiscard]] u64 GetArchiveSaveSuccessCount() const noexcept;
    [[nodiscard]] u64 GetArchiveSaveFailureCount() const noexcept;
    [[nodiscard]] u64 GetArchiveRecordSuccessCount() const noexcept;
    [[nodiscard]] u64 GetArchiveRecordFailureCount() const noexcept;
    [[nodiscard]] bool WasArchiveLoadedFromDisk() const noexcept;

private:
    bool BindPreparedPipelineInternal(void* render_encoder, void* pre_resolved_pso,
                                      bool pre_resolved_used_uber,
                                      bool pre_resolved_used_uber_vs,
                                      bool pre_resolved_used_hw_blend,
                                      u8 pre_resolved_uber_fast_mode, const PipelineInfo& info,
                                      const DynamicState& dynamic,
                                      const Pica::RegsInternal& regs, bool wait_built,
                                      bool queue_specialized_if_missing, bool has_can_uber,
                                      bool can_uber_val, bool* out_used_uber,
                                      RenderEncoderStateCache* encoder_state);

    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Metal
