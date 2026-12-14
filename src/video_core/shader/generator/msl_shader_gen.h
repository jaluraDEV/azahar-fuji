// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string>
#include "common/common_types.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Pica::Shader::Generator::MSL {

/**
 * Uniform metadata passed to `mesh_main` in `buffer(18)` for Apple Silicon per-triangle
 * shortest-path quaternion sign alignment without re-compiling per vertex buffer layout.
 */
struct MeshAttribDesc {
    u32 binding{};
    u32 offset{};
    u32 stride{};
    u32 format{}; // PipelineRegs::VertexAttributeFormat (0=Byte, 1=UByte, 2=Short, 3=Float)
    u32 size{};   // 1..4 elements
    u32 fixed{};  // 1 if constant/default binding (do not advance per vertex), else 0
    u32 _pad0{};
    u32 _pad1{};
};
static_assert(sizeof(MeshAttribDesc) == 32);

struct MeshDrawUniforms {
    u32 triangle_count{};
    u32 topology{};   // 0 = TriangleList, 1 = TriangleStrip, 2 = TriangleFan
    u32 is_indexed{}; // 0 = non-indexed, 1 = u16 index buffer at buffer(19)
    u32 base_vertex{};
    std::array<MeshAttribDesc, 16> attribs{};
};
static_assert(sizeof(MeshDrawUniforms) == 16 + 16 * 32);

/**
 * Generates an MSL vertex shader for programmable PICA hardware vertex shaders.
 * Expects PICA vertex attribute streams in buffers `0..N`, `VSUniformData` in `buffer(16)`,
 * and `VSPicaUniformData` in `buffer(17)`.
 */
std::string GenerateVertexShader(const ShaderSetup& setup, const PicaVSConfig& config,
                                 const ExtraVSConfig& extra);

/**
 * Generates an MSL Apple7+ mesh shader (`mesh_main`) for programmable PICA hardware vertex shaders
 * with per-triangle shortest-path quaternion sign fixup (`!regs.lighting.disable`).
 * Expects PICA vertex attribute streams in `buffer(0..12)`, `VSUniformData` in `buffer(16)`,
 * `VSPicaUniformData` in `buffer(17)`, `MeshDrawUniforms` in `buffer(18)`, and optional `u16`
 * indices in `buffer(19)`.
 */
std::string GenerateMeshShader(const ShaderSetup& setup, const PicaVSConfig& config,
                               bool use_clip_planes, bool sanitize_mul);

/**
 * Generates an MSL passthrough vertex shader for SW-evaluated vertices (`HardwareVertex`).
 * Expects `HardwareVertex` vertices in `buffer(0)` and `VSUniformData` in `buffer(16)`.
 */
std::string GenerateTrivialVertexShader(bool use_clip_planes);

} // namespace Pica::Shader::Generator::MSL
