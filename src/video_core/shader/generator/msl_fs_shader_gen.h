// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <string>
#include <type_traits>
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/profile.h"

namespace Pica::Shader::Generator::MSL {

/**
 * Pipeline blend/logic-op state needed when Apple Silicon Framebuffer Fetch ([[color(0)]])
 * or framebuffer copy emulates PICA blending modes unsupported by Metal fixed-function hardware
 * (bitwise LogicOp when alphablend_enable == false, and Min/Max blend equations with factors).
 */
struct MetalBlendConfig {
    u8 alphablend_enable{};
    u8 has_color_attachment{1};
    u8 has_depth_attachment{1};
    u8 _pad{0};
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
                                   const Profile& profile);

} // namespace Pica::Shader::Generator::MSL
