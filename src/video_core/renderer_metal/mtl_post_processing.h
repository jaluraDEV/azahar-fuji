// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string_view>
#include "common/common_types.h"

namespace Metal {

enum class PostProcessingShader : u32 {
    None = 0,
    LcdColor = 1,
    LcdColorCas = 2,
    CasSharpening = 3,
    LcdGrid = 4,
    CrtScanlines = 5,
    Bicubic = 6,
    Count = 7,
};

struct PostProcessingEntry {
    PostProcessingShader id;
    std::string_view display_name;
    std::string_view fragment_name;
};

[[nodiscard]] constexpr std::array<PostProcessingEntry, static_cast<std::size_t>(PostProcessingShader::Count)>
GetPostProcessingShaders() noexcept {
    return {{
        {PostProcessingShader::None, "None (builtin)", "present_fs"},
        {PostProcessingShader::LcdColor, "3DS LCD Color (builtin)", "present_lcd_color_fs"},
        {PostProcessingShader::LcdColorCas, "3DS LCD Color + CAS (builtin)",
         "present_lcd_color_cas_fs"},
        {PostProcessingShader::CasSharpening, "CAS Sharpening (builtin)", "present_cas_fs"},
        {PostProcessingShader::LcdGrid, "3DS LCD Grid (builtin)", "present_lcd_grid_fs"},
        {PostProcessingShader::CrtScanlines, "CRT Scanlines (builtin)", "present_crt_fs"},
        {PostProcessingShader::Bicubic, "Bicubic (builtin)", "present_bicubic_fs"},
    }};
}

[[nodiscard]] constexpr PostProcessingEntry ResolvePostProcessingShader(
    std::string_view name) noexcept {
    const auto entries = GetPostProcessingShaders();
    for (const auto& entry : entries) {
        if (entry.display_name == name) {
            return entry;
        }
    }
    return entries[0];
}

} // namespace Metal
