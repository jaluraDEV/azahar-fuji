// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <span>
#include <string>
#include <vector>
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
    // Object+mesh path: emit one templated GS body (CountOnly/EmitCtx) instead of two full copies.
    bool gs_object_template{false};
    bool gs_force_b15_false{false};
    bool gs_in_from_payload{false};
    // Compile-time constant bool-uniform values (bit i known when const_bool_mask bit i is set).
    // gs_force_b15_false is kept as a compatibility shortcut for "b15 == 0".
    u16 const_bool_mask{0};
    u16 const_bool_values{0};
};

/**
 * One const-bool-specialized shader variant. `mask == 0` means the generic (unspecialized)
 * shader must be used.
 */
struct BoolSpecializationVariant {
    u16 mask{0};
    u16 values{0};
};

/**
 * Implements the per-program bool-specialization variant cap. `observed_values` is the list of
 * masked bool values that were already specialized for the program. Up to 8 distinct values are
 * accepted; a 9th distinct value falls back to the generic shader (mask = 0, values = 0).
 */
BoolSpecializationVariant SelectBoolSpecializationVariant(u16 const_bool_mask, u16 live_bools,
                                                           std::vector<u16>& observed_values);

/**
 * Diagnostic data from AnalyzeSpecializableBoolMask. `jmpu_mask` and `ifcall_mask` are the
 * top-4 masks built from JMPU and IFU/CALLU bool-uniform uses respectively (preset bits
 * included), independent of which scan actually produced the returned mask.
 */
struct BoolMaskAnalysisDiagnostics {
    u32 reachable_pcs{0};
    bool has_unstructured{false};
    u16 jmpu_mask{0};
    u16 ifcall_mask{0};
};

/**
 * Returns the bool-uniform bits worth compile-time specializing for `main_offset` (at most four
 * bits, ordered by the number of reachable JMPU instructions that use them). Returns 0 when the
 * program has no unstructured JMPU with the preset assumption (i.e. when the normal structured
 * compiler already handles it). With `include_structured_if_call`, large structured programs
 * (> 64 reachable PCs, no unstructured jump) instead rank their IFU/CALLU bool-uniform ids.
 * The same IFU/CALLU fallback also applies when an unstructured program has no reachable JMPU
 * (e.g. only a JMPC) and `include_structured_if_call` is set.
 */
u16 AnalyzeSpecializableBoolMask(std::span<const u32> program_code, u32 main_offset,
                                 u16 preset_mask = 0, u16 preset_values = 0,
                                 bool include_structured_if_call = false,
                                 BoolMaskAnalysisDiagnostics* diagnostics = nullptr);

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
