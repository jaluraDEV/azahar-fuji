// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string>
#include <type_traits>
#include "common/common_types.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/profile.h"

namespace Pica::Shader::Generator::MSL {

/**
 * Compact per-draw dynamic fragment state bound on Metal fragment buffer slot [[buffer(4)]]
 * via `setFragmentBytes`. Moves PICA200 state multipliers (alpha-test op, scissor mode, fog,
 * color truncation, ProcTex LUT dimensions/offsets, tex border enable bits, non-Copy logic ops)
 * out of MSL compilation while preserving Early-Z and non-FB-fetch opaque fast paths.
 */
struct alignas(16) MetalFSDynamicUniforms {
    u32 alpha_test_func{static_cast<u32>(Pica::FramebufferRegs::CompareFunc::Always)};
    u32 scissor_test_mode{static_cast<u32>(Pica::RasterizerRegs::ScissorMode::Disabled)};
    u32 fog_mode{0};
    u32 fog_flip{0};
    alignas(16) std::array<f32, 4> trunc_divisor{1.0f, 1.0f, 1.0f, 1.0f};
    alignas(16) std::array<f32, 4> trunc_low_divisor{256.0f, 256.0f, 256.0f, 256.0f};
    alignas(16) std::array<f32, 4> trunc_multiplier{1.0f, 1.0f, 1.0f, 1.0f};
    u32 trunc_enable{0};
    u32 tex_border_enable_mask{0};
    u32 logic_op{static_cast<u32>(Pica::FramebufferRegs::LogicOp::Copy)};
    s32 proctex_lut_width{0};
    s32 proctex_lut_offset0{0};
    s32 proctex_lut_offset1{0};
    s32 proctex_lut_offset2{0};
    s32 proctex_lut_offset3{0};
};
static_assert(sizeof(MetalFSDynamicUniforms) <= 96,
              "MetalFSDynamicUniforms size must stay <= 96 bytes");
static_assert(sizeof(MetalFSDynamicUniforms) == 96);
static_assert(alignof(MetalFSDynamicUniforms) == 16);
static_assert(std::is_trivially_copyable_v<MetalFSDynamicUniforms>);
static_assert(std::is_standard_layout_v<MetalFSDynamicUniforms>);

/**
 * Populates MetalFSDynamicUniforms from current PICA registers and framebuffer attachment presence.
 */
MetalFSDynamicUniforms BuildFSDynamicUniforms(const Pica::RegsInternal& regs,
                                              bool has_color_attachment,
                                              bool has_depth_attachment,
                                              bool accurate_color_truncation = true);

struct alignas(16) MetalUberTevStage {
    u32 sources_raw{};
    u32 modifiers_raw{};
    u32 ops_raw{};
    u32 scales_raw{};
};
static_assert(sizeof(MetalUberTevStage) == 16 && alignof(MetalUberTevStage) == 16);

/**
 * Complete per-draw PICA200 fragment pipeline state packed for the precompiled `PicaUberFS`
 * ubershader on fragment buffer slot [[buffer(5)]] via `setFragmentBytes`.
 */
struct alignas(16) MetalUberFSUniforms {
    u32 texture0_type{5};
    u32 texture2_use_coord1{0};
    u32 depth_w_buffering{0};
    u32 shadow_texture_orthographic{0};

    u32 combiner_buffer_input{0};
    u32 lighting_enable{0};
    u32 lighting_src_num{0};
    u32 lighting_config{0};

    u32 lighting_bump_mode{0};
    u32 lighting_bump_selector{0};
    u32 lighting_bump_renorm{0};
    u32 lighting_clamp_highlights{0};

    u32 lighting_alpha_flags{0};
    u32 proctex_enable{0};
    u32 proctex_coord{0};
    u32 proctex_filter{0};

    u32 proctex_u_clamp{0};
    u32 proctex_v_clamp{0};
    u32 proctex_color_combiner{0};
    u32 proctex_alpha_combiner{0};

    u32 proctex_flags{0};
    u32 alphablend_enable{0};
    u32 color_write_mask{0xF};
    u32 has_color_attachment{1};

    u32 color_blend_eq{0};
    u32 alpha_blend_eq{0};
    u32 src_color_factor{1};
    u32 dst_color_factor{0};

    u32 src_alpha_factor{1};
    u32 dst_alpha_factor{0};
    u32 use_hw_depth{0};
    u32 active_tev_stages{0};

    std::array<u32, 8> lighting_luts{};
    std::array<u32, 8> lighting_lights{};
    std::array<MetalUberTevStage, 6> tev_stages{};
};
static_assert(sizeof(MetalUberFSUniforms) == 288,
              "MetalUberFSUniforms must stay compact (< 4KB setFragmentBytes limit)");
static_assert(sizeof(MetalUberFSUniforms) < 4096);
static_assert(alignof(MetalUberFSUniforms) == 16);
static_assert(std::is_trivially_copyable_v<MetalUberFSUniforms>);
static_assert(std::has_unique_object_representations_v<MetalUberFSUniforms>);

MetalUberFSUniforms BuildUberFSUniforms(const Pica::RegsInternal& regs, u32 color_write_mask,
                                        bool has_color_attachment, bool has_depth_attachment);
MetalUberFSUniforms BuildUberFSUniforms(const Pica::RegsInternal& regs, bool has_color_attachment,
                                        bool has_depth_attachment);

/**
 * Returns true when an active TEV stage or a lighting bump/shadow selector actually references
 * texture unit 0. Mirrors the unit-read analysis of MSLFragmentGenerator::ComputeUnitsRead()
 * and FSConfig::Normalize(), but works directly on the raw PICA registers.
 */
[[nodiscard]] bool IsTexture0ReadByTevOrLighting(const Pica::RegsInternal& regs) noexcept;

[[nodiscard]] bool CanUseUberFragmentShader(const Pica::RegsInternal& regs,
                                            bool supports_framebuffer_fetch,
                                            bool has_color_attachment,
                                            bool has_depth_attachment,
                                            bool supports_rog = false) noexcept;

std::string GenerateUberFragmentShader(bool supports_rog = false);

struct HardwareDepthRange {
    bool use_hw_depth{false};
    f32 znear{0.0f};
    f32 zfar{1.0f};
};

[[nodiscard]] HardwareDepthRange ComputeHardwareDepthRange(const Pica::RegsInternal& regs) noexcept;

/**
 * Pipeline blend/logic-op state needed when Apple Silicon Framebuffer Fetch ([[color(0)]])
 * or framebuffer copy emulates PICA blending modes unsupported by Metal fixed-function hardware
 * (bitwise LogicOp when alphablend_enable == false, and Min/Max blend equations with factors).
 */
struct MetalBlendConfig {
    u8 alphablend_enable{};
    u8 has_color_attachment{1};
    u8 has_depth_attachment{1};
    u8 use_hw_depth{0};
    Pica::FramebufferRegs::LogicOp logic_op{Pica::FramebufferRegs::LogicOp::Copy};
    Pica::FramebufferRegs::BlendEquation color_blend_eq{Pica::FramebufferRegs::BlendEquation::Add};
    Pica::FramebufferRegs::BlendEquation alpha_blend_eq{Pica::FramebufferRegs::BlendEquation::Add};
    Pica::FramebufferRegs::BlendFactor src_color_factor{Pica::FramebufferRegs::BlendFactor::One};
    Pica::FramebufferRegs::BlendFactor dst_color_factor{Pica::FramebufferRegs::BlendFactor::Zero};
    Pica::FramebufferRegs::BlendFactor src_alpha_factor{Pica::FramebufferRegs::BlendFactor::One};
    Pica::FramebufferRegs::BlendFactor dst_alpha_factor{Pica::FramebufferRegs::BlendFactor::Zero};

    bool operator==(const MetalBlendConfig& other) const = default;

    bool NeedsLogicOpEmulation() const {
        return has_color_attachment != 0 && alphablend_enable == 0 &&
               logic_op != Pica::FramebufferRegs::LogicOp::Copy;
    }

    bool NeedsLogicOpDstRead() const {
        using LogicOp = Pica::FramebufferRegs::LogicOp;
        if (!NeedsLogicOpEmulation()) {
            return false;
        }
        return logic_op != LogicOp::Clear && logic_op != LogicOp::Set &&
               logic_op != LogicOp::CopyInverted;
    }

    bool NeedsColorBlendEmulation() const {
        if (has_color_attachment == 0 || alphablend_enable == 0) {
            return false;
        }
        return (color_blend_eq == Pica::FramebufferRegs::BlendEquation::Min ||
                color_blend_eq == Pica::FramebufferRegs::BlendEquation::Max) &&
               (src_color_factor != Pica::FramebufferRegs::BlendFactor::One ||
                dst_color_factor != Pica::FramebufferRegs::BlendFactor::One);
    }

    bool NeedsAlphaBlendEmulation() const {
        if (has_color_attachment == 0 || alphablend_enable == 0) {
            return false;
        }
        return (alpha_blend_eq == Pica::FramebufferRegs::BlendEquation::Min ||
                alpha_blend_eq == Pica::FramebufferRegs::BlendEquation::Max) &&
               (src_alpha_factor != Pica::FramebufferRegs::BlendFactor::One ||
                dst_alpha_factor != Pica::FramebufferRegs::BlendFactor::One);
    }

    bool NeedsDstColorFetch() const {
        return NeedsLogicOpDstRead() || NeedsColorBlendEmulation() || NeedsAlphaBlendEmulation();
    }

    bool NeedsShaderBlendOrLogicOp() const {
        return NeedsLogicOpEmulation() || NeedsColorBlendEmulation() || NeedsAlphaBlendEmulation();
    }

    void Normalize() {
        if (has_color_attachment == 0 || !NeedsShaderBlendOrLogicOp()) {
            alphablend_enable = 0;
            logic_op = Pica::FramebufferRegs::LogicOp::Copy;
            color_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
            alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
            src_color_factor = Pica::FramebufferRegs::BlendFactor::One;
            dst_color_factor = Pica::FramebufferRegs::BlendFactor::Zero;
            src_alpha_factor = Pica::FramebufferRegs::BlendFactor::One;
            dst_alpha_factor = Pica::FramebufferRegs::BlendFactor::Zero;
            return;
        }
        if (NeedsLogicOpEmulation()) {
            // Collapse all 15 non-Copy LogicOps into one canonical FB-fetch shader variant;
            // LogicOp::Copy remains separate so standard opaque draws avoid FB fetch / ROG.
            logic_op = Pica::FramebufferRegs::LogicOp::And;
            color_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
            alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
            src_color_factor = Pica::FramebufferRegs::BlendFactor::One;
            dst_color_factor = Pica::FramebufferRegs::BlendFactor::Zero;
            src_alpha_factor = Pica::FramebufferRegs::BlendFactor::One;
            dst_alpha_factor = Pica::FramebufferRegs::BlendFactor::Zero;
            return;
        }
        logic_op = Pica::FramebufferRegs::LogicOp::Copy;
        if (!NeedsColorBlendEmulation()) {
            color_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
            src_color_factor = Pica::FramebufferRegs::BlendFactor::One;
            dst_color_factor = Pica::FramebufferRegs::BlendFactor::Zero;
        }
        if (!NeedsAlphaBlendEmulation()) {
            alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
            src_alpha_factor = Pica::FramebufferRegs::BlendFactor::One;
            dst_alpha_factor = Pica::FramebufferRegs::BlendFactor::Zero;
        }
    }
};
static_assert(std::has_unique_object_representations_v<MetalBlendConfig>);

/**
 * Generates a Metal Shading Language (MSL) fragment shader matching PICA fragment state.
 * Uses native Apple Silicon hardware features when signaled via `profile`:
 *  - `profile.has_gl_ext_framebuffer_fetch` -> Framebuffer Fetch (`[[color(0)]]`) for
 *    arbitrary LogicOp and factor-weighted Min/Max blending in tile memory.
 *  - `profile.has_fragment_shader_interlock` -> Raster Order Groups (`[[raster_order_group(0)]]`)
 *    for lockstep shadow rendering read-modify-write.
 */
std::string GenerateFragmentShader(const FSConfig& config, const MetalBlendConfig& blend,
                                   const Profile& profile, bool use_fp16 = true);

} // namespace Pica::Shader::Generator::MSL
