// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string>
#include "common/common_types.h"
#include "video_core/pica/shader_setup.h"

namespace Pica::Shader::Generator::MSL {

struct DecompileOptions {
    std::string function_prefix;
    std::string state_type{"VSState"};
    u32 max_outputs{7};
    bool is_geometry_shader{false};
    bool emit_helpers{true};
    bool use_gs_input_uniforms{false};
    u32 gs_input_start{0};
    u32 gs_input_count{0};
    bool gs_count_only{false};
    bool gs_slice_mesh{false};
    bool gs_force_b15_false{false};
    bool gs_in_from_payload{false};
};

struct GSAnalysisResult {
    bool eligible{false};
    u32 max_prims_per_inv{0};
    bool uses_b15_init{false};
    const char* reject_reason{nullptr};
    u32 max_used_tmp_reg{15};
};

/**
 * Statically verifies whether a PICA geometry shader is self-contained across invocations
 * (or uses uniform-only one-time `b15` constant initialization) and computes a safe upper bound
 * on primitives emitted per invocation.
 */
GSAnalysisResult AnalyzeGeometryShader(const ProgramCode& program_code,
                                       const SwizzleData& swizzle_data, u32 main_offset,
                                       const std::array<Common::Vec4<u8>, 4>& int_uniforms,
                                       u32 gs_output_mask,
                                       const std::array<u32, 16>& required_out_comp_mask,
                                       u32 valid_input_reg_mask, bool allow_input_regs,
                                       u32 gs_input_start = 0, u32 gs_input_count = 0,
                                       bool check_gs_input_window = false);

/**
 * Decompiles a PICA vertex or geometry shader binary program into Metal Shading Language (MSL)
 * source containing subroutine forward declarations, definitions, and the `exec_shader` helper.
 */
std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const std::array<u32, 16>& output_map,
                             bool sanitize_mul);

std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const std::array<u32, 16>& output_map,
                             bool sanitize_mul, const DecompileOptions& options);

} // namespace Pica::Shader::Generator::MSL
