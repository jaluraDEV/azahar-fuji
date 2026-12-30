// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <string>
#include "common/common_types.h"
#include "common/hash.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/shader/generator/msl_shader_decompiler.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Pica {
struct RegsInternal;
}

namespace Pica::Shader::Generator::MSL {

/**
 * Uniform metadata passed to `mesh_main` in `buffer(18)` for Apple Silicon per-triangle
 * shortest-path quaternion sign alignment and GPU geometry shader execution without re-compiling
 * per vertex buffer layout.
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

struct VarPrimDesc {
    u32 first_vertex_offset{};
    u32 vertex_count{};
};
static_assert(sizeof(VarPrimDesc) == 8);

struct MeshDrawUniforms {
    u32 triangle_count{};        // MeshVS: triangles; MeshGS: GS invocations
    u32 topology{};              // MeshVS: 0 = TriangleList, 1 = TriangleStrip, 2 = TriangleFan
    u32 is_indexed{};            // 0 = non-indexed, 1 = u16 index buffer at buffer(19)
    u32 base_vertex{};
    u32 gs_max_prims_per_inv{};  // MeshGS: max triangles emitted per invocation (1..1024)
    u32 gs_invocations_per_tg{}; // MeshGS: invocations per 32-thread threadgroup (1..32)
    float subdiv_strength{};     // Phong tessellation strength (0.0..1.0)
    u32 subdiv_flags{};          // bit 0 = has valid normquat + view semantics
    std::array<MeshAttribDesc, 16> attribs{};
};
static_assert(sizeof(MeshDrawUniforms) == 32 + 16 * 32);

struct UberVSUniforms {
    u32 main_offset{};
    u32 active_attrib_mask{};
    u32 num_outputs{};
    u32 sanitize_mul{};
    u32 program_size{};
    u32 swizzle_offset{};
    u32 swizzle_size{};
    u32 _pad0{};
    std::array<u32, 8> output_reg_for_slot{};
    std::array<std::array<u32, 4>, 7> vs_output_semantics{};
};
static_assert(sizeof(UberVSUniforms) == 176);
static_assert(std::has_unique_object_representations_v<UberVSUniforms>);

/**
 * Pipeline key & generator configuration for combined VS+GS Apple7+ Metal `[[mesh]]`
 * (and `[[object]]` + Multi-TG `[[mesh]]`) shaders.
 */
struct MetalMeshGSConfig {
    u64 vs_program_hash{};
    u64 vs_swizzle_hash{};
    u64 gs_program_hash{};
    u64 gs_swizzle_hash{};

    u32 vs_main_offset{};
    u32 vs_output_mask{};
    u32 vs_output_num{};

    u32 gs_main_offset{};
    u32 gs_output_mask{};
    u32 gs_mode{};

    u32 gs_max_input_attrib_index{};
    u32 gs_input_attrib_map_low{};
    u32 gs_input_attrib_map_high{};

    u32 gs_fixed_vertex_num_minus_1{};
    u32 gs_start_index{};
    u32 gs_var_main_vertex_num_minus_1{};

    u32 vs_output_total{};
    std::array<u32, 7> vs_output_attributes{};

    u8 lighting_disable{};
    u8 use_clip_planes{};
    u8 sanitize_mul{};
    u8 gs_variable_primitive{};
    u8 uses_object_shader{};
    u8 gs_force_b15_false{};
    u8 gs_max_tmp_reg{15};
    u8 _pad1{};
    u16 vs_const_bool_mask{};
    u16 vs_const_bool_values{};
    u16 gs_const_bool_mask{};
    u16 gs_const_bool_values{};

    void Init(const Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup,
              Pica::ShaderSetup& gs_setup, const GSAnalysisResult& gs_analysis,
              bool use_clip_planes_, bool sanitize_mul_);

    u64 Hash() const {
        return Common::ComputeStructHash64(*this);
    }

    bool operator==(const MetalMeshGSConfig& other) const = default;
};
static_assert(std::has_unique_object_representations_v<MetalMeshGSConfig>);

/**
 * Returns the exact Metal object->mesh `payloadMemoryLength` in bytes required by `config`
 * (`0` for pure single-stage `[[mesh]]` GS pipelines).
 */
u32 MeshGSPayloadLength(const MetalMeshGSConfig& config);

/**
 * Evaluates eligibility and primitive capacity for accelerating a programmable PICA geometry
 * shader via Apple7+ Metal `[[mesh]]` shaders.
 */
GSAnalysisResult AnalyzeMeshGeometryShader(const Pica::RegsInternal& regs,
                                           const Pica::ShaderSetup& gs_setup);

/**
 * Generates an MSL vertex shader for programmable PICA hardware vertex shaders.
 * Expects PICA vertex attribute streams in buffers `0..N`, `VSUniformData` in `buffer(16)`,
 * and `VSPicaUniformData` in `buffer(17)`.
 */
std::string GenerateVertexShader(const ShaderSetup& setup, const PicaVSConfig& config,
                                 const ExtraVSConfig& extra, u16 const_bool_mask = 0,
                                 u16 const_bool_values = 0);

/**
 * Returns the input triangles processed per mesh threadgroup for `subdiv_level`
 * (`0` = off / 32, `1` = 2x2 / 32, `2` = 3x3 / 16, `3` = 4x4 / 8).
 */
constexpr u32 MeshSubdivTrisPerThreadgroup(u32 subdiv_level) noexcept {
    if (subdiv_level >= 3u) {
        return 8u;
    }
    if (subdiv_level == 2u) {
        return 16u;
    }
    return 32u;
}

/**
 * Generates an MSL Apple7+ mesh shader (`mesh_main`) for programmable PICA hardware vertex shaders
 * with per-triangle shortest-path quaternion sign fixup (`!regs.lighting.disable`).
 * When `subdiv_level` is `1..3`, emits crack-free Phong-tessellated micro-triangles
 * (`2x2`, `3x3`, or `4x4` per input triangle).
 * Expects PICA vertex attribute streams in `buffer(0..12)`, `VSUniformData` in `buffer(16)`,
 * `VSPicaUniformData` in `buffer(17)`, `MeshDrawUniforms` in `buffer(18)`, and optional `u16`
 * indices in `buffer(19)`.
 */
std::string GenerateMeshShader(const ShaderSetup& setup, const PicaVSConfig& config,
                               bool use_clip_planes, bool sanitize_mul,
                               u16 const_bool_mask = 0, u16 const_bool_values = 0,
                               u32 subdiv_level = 0);

/**
 * Generates a combined VS+GS Apple7+ MSL mesh shader (`mesh_main`) supporting
 * `GSMode::FixedPrimitive` and `GSMode::Point` (`UseGS::Yes`).
 * Expects PICA vertex attribute streams in `buffer(0..12)`, `VSUniformData` in `buffer(16)`,
 * VS `VSPicaUniformData` in `buffer(17)`, `MeshDrawUniforms` in `buffer(18)`, optional `u16`
 * indices in `buffer(19)`, and GS `VSPicaUniformData` in `buffer(20)`.
 */
std::string GenerateMeshGeometryShader(const ShaderSetup& vs_setup, const ShaderSetup& gs_setup,
                                       const MetalMeshGSConfig& config);

/**
 * Generates an MSL bytecode-interpreter vertex shader (`vertex_main`) used during cold start while
 * the specialized HW-VS pipeline compiles asynchronously.
 * Expects PICA vertex attribute streams in `buffer(0..12)`, `VSUniformData` in `buffer(16)`,
 * `VSPicaUniformData` in `buffer(17)`, `MeshDrawUniforms` in `buffer(18)`, `UberVSUniforms` in
 * `buffer(20)`, and packed `(program_code, swizzle_data)` in `buffer(21)`.
 */
std::string GenerateUberVertexShader(bool use_clip_planes);

/**
 * Generates an MSL Apple7+ bytecode-interpreter mesh shader (`mesh_main`) with per-triangle
 * shortest-path `normquat` sign fixup used while a lit MeshVS compiles asynchronously.
 * When `subdiv_level` is `1..3`, emits crack-free Phong-tessellated micro-triangles.
 * Expects PICA vertex attribute streams in `buffer(0..12)`, `VSUniformData` in `buffer(16)`,
 * `VSPicaUniformData` in `buffer(17)`, `MeshDrawUniforms` in `buffer(18)`, optional `u16` indices in
 * `buffer(19)`, `UberVSUniforms` in `buffer(20)`, and packed bytecode in `buffer(21)`.
 */
std::string GenerateUberMeshShader(bool use_clip_planes, u32 subdiv_level = 0);

/**
 * Generates an MSL passthrough vertex shader for SW-evaluated vertices (`HardwareVertex`).
 * Expects `HardwareVertex` vertices in `buffer(0)` and `VSUniformData` in `buffer(16)`.
 */
std::string GenerateTrivialVertexShader(bool use_clip_planes);

/**
 * Generates an MSL vertex+fragment shader pair (`mv_vertex_main`, `mv_fragment_main`) that
 * re-evaluates PICA vertex positions with current (`buffer(17)`) and previous (`buffer(22)`)
 * `VSPicaUniformData` to produce pixel-exact `RGBA16Float` geometry motion vectors
 * `(mv_u, mv_v, confidence, is_static)`.
 * When `use_frag_depth` is true, `mv_fragment_main` writes `[[depth(any)]]` from `MVFragParams`
 * at fragment `buffer(0)` to match PICA software-mapped depth / W-buffering draws bit-for-bit.
 * Expects vertex streams in `buffer(0..12)`, `VSUniformData` in `buffer(16)`,
 * `MeshDrawUniforms` in `buffer(18)`, `UberVSUniforms` in `buffer(20)`, packed bytecode in
 * `buffer(21)`, previous `VSPicaUniformData` in `buffer(22)`, and `MVDrawParams` in `buffer(23)`.
 */
std::string GenerateMotionVectorShader(bool use_clip_planes, bool use_frag_depth = false);

/**
 * Generates a directional shadow-map shader reusing the recorded UberVS bytecode interpreter.
 * Un-projects each PICA vertex from clip space into camera view space and transforms it into the
 * sun's wider orthographic light space so off-screen submitted geometry casts steady world-locked
 * shadows before entering the viewport. When `alpha_test` is true, emits an alpha-tested fragment
 * cutout shader (`shadow_alpha_vertex_main` / `shadow_alpha_fragment_main`) sampling `tex0`.
 */
std::string GenerateShadowMapShader(bool alpha_test = false);

} // namespace Pica::Shader::Generator::MSL
