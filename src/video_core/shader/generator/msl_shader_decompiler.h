// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string>
#include "common/common_types.h"
#include "video_core/pica/shader_setup.h"

namespace Pica::Shader::Generator::MSL {

/**
 * Decompiles a PICA vertex shader binary program into Metal Shading Language (MSL) source
 * containing subroutine forward declarations, definitions, and the `exec_shader(thread VSState&)`
 * helper entrypoint.
 */
std::string DecompileProgram(const ProgramCode& program_code, const SwizzleData& swizzle_data,
                             u32 main_offset, const std::array<u32, 16>& output_map,
                             bool sanitize_mul);

} // namespace Pica::Shader::Generator::MSL
