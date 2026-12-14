// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <memory>
#include <type_traits>
#include "common/bit_field.h"
#include "common/common_types.h"
#include "common/hash.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/regs_pipeline.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/rasterizer_interface.h"

namespace Metal {

class Device;
class Scheduler;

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

struct PipelineInfo {
    VertexLayout vertex_layout;
    RasterizationState rasterization;
    DepthStencilState depth_stencil;
    BlendingState blending;
    AttachmentInfo attachments;
    bool is_hw_vs{};
    bool is_mesh_shader{};
};

class PipelineCache {
public:
    explicit PipelineCache(const Device& device, Scheduler& scheduler);
    ~PipelineCache();

    void SetAccurateMul(bool enable);
    void SetAccurateColorTruncation(bool enable);

    bool UseProgrammableVertexShader(const Pica::RegsInternal& regs, Pica::ShaderSetup& setup,
                                     const VertexLayout& layout);
    bool UseProgrammableMeshShader(const Pica::RegsInternal& regs, Pica::ShaderSetup& setup);
    void UseTrivialVertexShader();
    void UseFragmentShader(const Pica::RegsInternal& regs, bool has_color_attachment,
                           bool has_depth_attachment);

    [[nodiscard]] bool SupportsMeshShaders() const noexcept;
    bool NeedsShaderBlendOrLogicOp(const Pica::RegsInternal& regs) const;
    bool UsesFramebufferFetch() const;

    /**
     * Looks up (or compiles) the active MTLRenderPipelineState and MTLDepthStencilState,
     * applying them along with dynamic raster/stencil/blend-color state to `render_encoder`.
     * Pass an `id<MTLRenderCommandEncoder>` bridged as `void*` from ObjC++ callers.
     * Returns false when async shader compilation defers the draw to background workers.
     */
    bool BindPipeline(void* render_encoder, const PipelineInfo& info, const DynamicState& dynamic,
                      bool wait_built = false);

    void LoadCache(u64 title_id, const std::atomic_bool& stop_loading,
                   const VideoCore::DiskResourceLoadCallback& callback);
    void SwitchCache(u64 title_id, const VideoCore::DiskResourceLoadCallback& callback);
    void SaveArchive();
    void TickFrame();

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

} // namespace Metal
