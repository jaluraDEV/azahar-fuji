// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <fmt/format.h>
#include "common/common_types.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/shader/generator/msl_shader_decompiler.h"
#include "video_core/shader/generator/msl_shader_gen.h"

namespace Pica::Shader::Generator::MSL {

namespace {

using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

std::string EmitCommonVSDefs(bool use_clip_planes) {
    std::string out = R"(
#include <metal_stdlib>
using namespace metal;

struct VSUniformData {
    uint enable_clip1;
    uint flip_viewport;
    float4 clip_coef;
)";
#ifdef ENABLE_FREECAM
    out += R"(
    float4 freecam_matrix[4];
    uint freecam_skip_2d;
)";
#endif
    out += R"(
};

struct VSPicaUniformData {
    uint b;
    uint4 i[4];
    float4 f[96];
};

struct VSOut {
    float4 position [[position]];
    float4 primary_color [[user(color)]];
    float2 texcoord0 [[user(texcoord0)]];
    float2 texcoord1 [[user(texcoord1)]];
    float2 texcoord2 [[user(texcoord2)]];
    float texcoord0_w [[user(texcoord0_w)]];
    float4 normquat [[user(normquat)]];
    float3 view [[user(view)]];
)";
    if (use_clip_planes) {
        out += "    float clip_distance [[clip_distance]] [2];\n";
    }
    out += R"(};

inline float4 sanitize_vertex(float4 vtx_pos) {
    const float2 epsilon_z = float2(0.000001f, -1.00001f);
    const float ndc_z = vtx_pos.z / vtx_pos.w;
    if (ndc_z > 0.0f && ndc_z < epsilon_z.x) {
        vtx_pos.z = 0.0f;
    }
    if (ndc_z < -1.0f && ndc_z > epsilon_z.y) {
        vtx_pos.z = -vtx_pos.w;
    }
    return vtx_pos;
}

)";
    return out;
}

std::string EmitPositionTransform(bool use_clip_planes, const std::string& pos_expr) {
    std::string out = fmt::format("    float4 vtx_pos = sanitize_vertex({});\n", pos_expr);
    if (use_clip_planes) {
        out += R"(
    const float4 clip_pos = float4(vtx_pos.x, (vs_data.flip_viewport != 0u) ? -vtx_pos.y : vtx_pos.y, vtx_pos.z, vtx_pos.w);
    out.clip_distance[0] = -clip_pos.z;
    out.clip_distance[1] = (vs_data.enable_clip1 != 0u) ? dot(vs_data.clip_coef, clip_pos) : 0.0f;
)";
    }
#ifdef ENABLE_FREECAM
    out += R"(
    if (vs_data.freecam_skip_2d == 0u || abs(vtx_pos.w - 1.0f) >= 0.0001f) {
        const float4x4 fc = float4x4(vs_data.freecam_matrix[0], vs_data.freecam_matrix[1],
                                     vs_data.freecam_matrix[2], vs_data.freecam_matrix[3]);
        vtx_pos = fc * vtx_pos;
    }
)";
#endif
    out += R"(
    const float y_sign = (vs_data.flip_viewport != 0u) ? 1.0f : -1.0f;
    out.position = float4(vtx_pos.x, y_sign * vtx_pos.y, -vtx_pos.z, vtx_pos.w);
)";
    return out;
}

std::string GetVertexTypeName(AttribLoadFlags flag) {
    switch (flag) {
    case AttribLoadFlags::Float:
        return "float4";
    case AttribLoadFlags::Sint:
        return "int4";
    case AttribLoadFlags::Uint:
        return "uint4";
    default:
        return "float4";
    }
}

std::string EmitVSStateAndDecompiledProgram(const ShaderSetup& setup, const PicaVSConfig& config,
                                            bool sanitize_mul) {
    const auto& state = config.state;
    std::string out = R"(
struct VSState {
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[7];
    int3 address_registers;
    bool2 conditional_code;
};
)";
    out += DecompileProgram(setup.GetProgramCode(), setup.GetSwizzleData(), state.main_offset,
                            state.output_map, sanitize_mul);
    return out;
}

std::string EmitPicaOutputPacking(const PicaVSConfig& config, bool use_clip_planes) {
    const auto& state = config.state;
    std::string out;
    out += "    VSOut out;\n";
    out += "    float4 pos = float4(1.0f);\n";
    out += "    out.primary_color = float4(1.0f);\n";
    out += "    out.texcoord0 = float2(1.0f);\n";
    out += "    out.texcoord1 = float2(1.0f);\n";
    out += "    out.texcoord2 = float2(1.0f);\n";
    out += "    out.texcoord0_w = 1.0f;\n";
    out += "    out.normquat = float4(1.0f);\n";
    out += "    out.view = float3(1.0f);\n";

    const u32 num_outputs = std::min<u32>(state.gs_state.vs_output_total,
                                          std::min<u32>(state.num_outputs, 7u));
    for (u32 reg = 0; reg < num_outputs; ++reg) {
        const auto& attr_map = state.gs_state.vs_output_attributes[reg];
        const std::array<Semantic, 4> semantics{
            attr_map.map_x.Value(),
            attr_map.map_y.Value(),
            attr_map.map_z.Value(),
            attr_map.map_w.Value(),
        };
        static constexpr std::array<char, 4> kComp{'x', 'y', 'z', 'w'};
        for (u32 c = 0; c < 4; ++c) {
            const Semantic semantic = semantics[c];
            if (semantic == Semantic::INVALID) {
                continue;
            }
            const std::string src = fmt::format("state.reg_out[{}].{}", reg, kComp[c]);
            switch (semantic) {
            case Semantic::POSITION_X:
                out += fmt::format("    pos.x = {};\n", src);
                break;
            case Semantic::POSITION_Y:
                out += fmt::format("    pos.y = {};\n", src);
                break;
            case Semantic::POSITION_Z:
                out += fmt::format("    pos.z = {};\n", src);
                break;
            case Semantic::POSITION_W:
                out += fmt::format("    pos.w = {};\n", src);
                break;
            case Semantic::COLOR_R:
                out += fmt::format("    out.primary_color.r = {};\n", src);
                break;
            case Semantic::COLOR_G:
                out += fmt::format("    out.primary_color.g = {};\n", src);
                break;
            case Semantic::COLOR_B:
                out += fmt::format("    out.primary_color.b = {};\n", src);
                break;
            case Semantic::COLOR_A:
                out += fmt::format("    out.primary_color.a = {};\n", src);
                break;
            case Semantic::TEXCOORD0_U:
                out += fmt::format("    out.texcoord0.x = {};\n", src);
                break;
            case Semantic::TEXCOORD0_V:
                out += fmt::format("    out.texcoord0.y = {};\n", src);
                break;
            case Semantic::TEXCOORD1_U:
                out += fmt::format("    out.texcoord1.x = {};\n", src);
                break;
            case Semantic::TEXCOORD1_V:
                out += fmt::format("    out.texcoord1.y = {};\n", src);
                break;
            case Semantic::TEXCOORD2_U:
                out += fmt::format("    out.texcoord2.x = {};\n", src);
                break;
            case Semantic::TEXCOORD2_V:
                out += fmt::format("    out.texcoord2.y = {};\n", src);
                break;
            case Semantic::TEXCOORD0_W:
                out += fmt::format("    out.texcoord0_w = {};\n", src);
                break;
            case Semantic::QUATERNION_X:
                out += fmt::format("    out.normquat.x = {};\n", src);
                break;
            case Semantic::QUATERNION_Y:
                out += fmt::format("    out.normquat.y = {};\n", src);
                break;
            case Semantic::QUATERNION_Z:
                out += fmt::format("    out.normquat.z = {};\n", src);
                break;
            case Semantic::QUATERNION_W:
                out += fmt::format("    out.normquat.w = {};\n", src);
                break;
            case Semantic::VIEW_X:
                out += fmt::format("    out.view.x = {};\n", src);
                break;
            case Semantic::VIEW_Y:
                out += fmt::format("    out.view.y = {};\n", src);
                break;
            case Semantic::VIEW_Z:
                out += fmt::format("    out.view.z = {};\n", src);
                break;
            default:
                break;
            }
        }
    }

    // PICA hardware takes abs and saturates primary color before rasterizer interpolation
    out += "    out.primary_color = saturate(abs(out.primary_color));\n";
    out += EmitPositionTransform(use_clip_planes, "pos");
    return out;
}

} // namespace

std::string GenerateVertexShader(const ShaderSetup& setup, const PicaVSConfig& config,
                                 const ExtraVSConfig& extra) {
    std::string out = EmitCommonVSDefs(extra.use_clip_planes);
    out += EmitVSStateAndDecompiledProgram(setup, config, extra.sanitize_mul);

    // Stage-in vertex inputs matching ExtraVSConfig load_flags
    out += "\nstruct VSIn {\n";
    for (u32 i = 0; i < 16; ++i) {
        out += fmt::format("    {} vert_in_{} [[attribute({})]];\n",
                           GetVertexTypeName(extra.load_flags[i]), i, i);
    }
    out += "};\n\n";

    out += R"(
vertex VSOut vertex_main(VSIn in [[stage_in]],
                         constant VSUniformData& vs_data [[buffer(16)]],
                         constant VSPicaUniformData& vs_pica_data [[buffer(17)]]) {
    VSState state;
    state.uniforms = &vs_pica_data;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 7u; ++i) {
        state.reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
)";

    for (u32 i = 0; i < 16; ++i) {
        out += fmt::format("    state.reg_in[{}] = float4(in.vert_in_{});\n", i, i);
    }

    out += "\n    exec_shader(state);\n\n";
    out += EmitPicaOutputPacking(config, extra.use_clip_planes);
    out += "    return out;\n}\n";
    return out;
}

std::string GenerateMeshShader(const ShaderSetup& setup, const PicaVSConfig& config,
                               bool use_clip_planes, bool sanitize_mul) {
    std::string out = EmitCommonVSDefs(use_clip_planes);
    out += EmitVSStateAndDecompiledProgram(setup, config, sanitize_mul);

    out += R"(
struct MeshAttribDesc {
    uint binding;
    uint offset;
    uint stride;
    uint format;
    uint size;
    uint fixed;
    uint _pad0;
    uint _pad1;
};

struct MeshDrawUniforms {
    uint triangle_count;
    uint topology;
    uint is_indexed;
    uint base_vertex;
    MeshAttribDesc attribs[16];
};

inline float4 fetch_mesh_attrib(constant const uchar* buf, uint vtx_idx, MeshAttribDesc desc) {
    const uint byte_off = desc.offset + (desc.fixed != 0u ? 0u : (vtx_idx * desc.stride));
    constant const uchar* ptr = buf + byte_off;
    float4 res = float4(0.0f, 0.0f, 0.0f, 1.0f);
    switch (desc.format) {
    case 0u: { // BYTE
        constant const char* p = reinterpret_cast<constant const char*>(ptr);
        for (uint c = 0u; c < desc.size; ++c) {
            res[c] = float(int(p[c]));
        }
        break;
    }
    case 1u: { // UBYTE
        for (uint c = 0u; c < desc.size; ++c) {
            res[c] = float(uint(ptr[c]));
        }
        break;
    }
    case 2u: { // SHORT (bytewise load tolerates arbitrary PICA attribute offsets)
        for (uint c = 0u; c < desc.size; ++c) {
            const uint o = c * 2u;
            const ushort raw = ushort(ptr[o]) | (ushort(ptr[o + 1u]) << 8u);
            res[c] = float(int(as_type<short>(raw)));
        }
        break;
    }
    case 3u: // FLOAT (bytewise load tolerates arbitrary PICA attribute offsets)
    default: {
        for (uint c = 0u; c < desc.size; ++c) {
            const uint o = c * 4u;
            const uint raw = uint(ptr[o]) | (uint(ptr[o + 1u]) << 8u) |
                             (uint(ptr[o + 2u]) << 16u) | (uint(ptr[o + 3u]) << 24u);
            res[c] = as_type<float>(raw);
        }
        break;
    }
    }
    return res;
}

inline VSOut eval_mesh_vertex(uint vtx_idx,
                              constant const uchar* stream0,
                              constant const uchar* stream1,
                              constant const uchar* stream2,
                              constant const uchar* stream3,
                              constant const uchar* stream4,
                              constant const uchar* stream5,
                              constant const uchar* stream6,
                              constant const uchar* stream7,
                              constant const uchar* stream8,
                              constant const uchar* stream9,
                              constant const uchar* stream10,
                              constant const uchar* stream11,
                              constant const uchar* stream12,
                              constant VSUniformData& vs_data,
                              constant VSPicaUniformData& vs_pica_data,
                              constant MeshDrawUniforms& mesh_data) {
    VSState state;
    state.uniforms = &vs_pica_data;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 7u; ++i) {
        state.reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 16u; ++i) {
        const MeshAttribDesc desc = mesh_data.attribs[i];
        constant const uchar* buf = stream0;
        switch (desc.binding) {
        case 0u: buf = stream0; break;
        case 1u: buf = stream1; break;
        case 2u: buf = stream2; break;
        case 3u: buf = stream3; break;
        case 4u: buf = stream4; break;
        case 5u: buf = stream5; break;
        case 6u: buf = stream6; break;
        case 7u: buf = stream7; break;
        case 8u: buf = stream8; break;
        case 9u: buf = stream9; break;
        case 10u: buf = stream10; break;
        case 11u: buf = stream11; break;
        default: buf = stream12; break;
        }
        state.reg_in[i] = fetch_mesh_attrib(buf, vtx_idx, desc);
    }
    exec_shader(state);
)";
    out += EmitPicaOutputPacking(config, use_clip_planes);
    out += R"(
    return out;
}

using AzaharPicaMesh = metal::mesh<VSOut, void, 96, 32, metal::topology::triangle>;

[[mesh]] void mesh_main(AzaharPicaMesh out_mesh,
                        uint tid [[thread_position_in_threadgroup]],
                        uint tg_id [[threadgroup_position_in_grid]],
                        constant const uchar* stream0 [[buffer(0)]],
                        constant const uchar* stream1 [[buffer(1)]],
                        constant const uchar* stream2 [[buffer(2)]],
                        constant const uchar* stream3 [[buffer(3)]],
                        constant const uchar* stream4 [[buffer(4)]],
                        constant const uchar* stream5 [[buffer(5)]],
                        constant const uchar* stream6 [[buffer(6)]],
                        constant const uchar* stream7 [[buffer(7)]],
                        constant const uchar* stream8 [[buffer(8)]],
                        constant const uchar* stream9 [[buffer(9)]],
                        constant const uchar* stream10 [[buffer(10)]],
                        constant const uchar* stream11 [[buffer(11)]],
                        constant const uchar* stream12 [[buffer(12)]],
                        constant VSUniformData& vs_data [[buffer(16)]],
                        constant VSPicaUniformData& vs_pica_data [[buffer(17)]],
                        constant MeshDrawUniforms& mesh_data [[buffer(18)]],
                        constant const ushort* indices [[buffer(19)]]) {
    const uint base_tri = tg_id * 32u;
    if (base_tri >= mesh_data.triangle_count) {
        if (tid == 0u) {
            out_mesh.set_primitive_count(0u);
        }
        return;
    }
    const uint tris_in_tg = min(32u, mesh_data.triangle_count - base_tri);
    if (tid == 0u) {
        out_mesh.set_primitive_count(tris_in_tg);
    }
    if (tid >= tris_in_tg) {
        return;
    }

    const uint tri_idx = base_tri + tid;
    uint3 idx;
    if (mesh_data.topology == 1u) { // TriangleStrip
        idx = ((tri_idx & 1u) != 0u) ? uint3(tri_idx + 1u, tri_idx, tri_idx + 2u)
                                     : uint3(tri_idx, tri_idx + 1u, tri_idx + 2u);
    } else if (mesh_data.topology == 2u) { // Non-indexed TriangleFan
        idx = uint3(0u, tri_idx + 1u, tri_idx + 2u);
    } else { // TriangleList
        const uint b = tri_idx * 3u;
        idx = uint3(b, b + 1u, b + 2u);
    }

    if (mesh_data.is_indexed != 0u) {
        idx.x = uint(indices[idx.x]) - mesh_data.base_vertex;
        idx.y = uint(indices[idx.y]) - mesh_data.base_vertex;
        idx.z = uint(indices[idx.z]) - mesh_data.base_vertex;
    }

    VSOut v[3];
    for (uint k = 0u; k < 3u; ++k) {
        v[k] = eval_mesh_vertex(idx[k], stream0, stream1, stream2, stream3, stream4, stream5,
                                stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                                vs_data, vs_pica_data, mesh_data);
    }
    // Enforce shortest-path quaternion sign agreement relative to vertex 0 before interpolation
    if (dot(v[0].normquat, v[1].normquat) < 0.0f) {
        v[1].normquat = -v[1].normquat;
    }
    if (dot(v[0].normquat, v[2].normquat) < 0.0f) {
        v[2].normquat = -v[2].normquat;
    }

    const uint base_out = tid * 3u;
    for (uint k = 0u; k < 3u; ++k) {
        out_mesh.set_vertex(base_out + k, v[k]);
        out_mesh.set_index(base_out + k, base_out + k);
    }
}
)";
    return out;
}

std::string GenerateTrivialVertexShader(bool use_clip_planes) {
    std::string out = EmitCommonVSDefs(use_clip_planes);
    out += R"(
struct HardwareVertex {
    packed_float4 position;
    packed_float4 color;
    packed_float2 tex_coord0;
    packed_float2 tex_coord1;
    packed_float2 tex_coord2;
    float tex_coord0_w;
    packed_float4 normquat;
    packed_float3 view;
};

vertex VSOut vertex_main(constant HardwareVertex* vertices [[buffer(0)]],
                         constant VSUniformData& vs_data [[buffer(16)]],
                         uint vertex_id [[vertex_id]]) {
    const constant HardwareVertex& v = vertices[vertex_id];
    VSOut out;
)";
    out += EmitPositionTransform(use_clip_planes, "float4(v.position)");
    out += R"(
    out.primary_color = float4(v.color);
    out.texcoord0 = float2(v.tex_coord0);
    out.texcoord1 = float2(v.tex_coord1);
    out.texcoord2 = float2(v.tex_coord2);
    out.texcoord0_w = v.tex_coord0_w;
    out.normquat = float4(v.normquat);
    out.view = float3(v.view);
    return out;
}
)";
    return out;
}

} // namespace Pica::Shader::Generator::MSL
