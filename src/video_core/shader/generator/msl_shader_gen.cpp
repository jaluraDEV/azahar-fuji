// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <fmt/format.h>
#include "common/bit_set.h"
#include "common/common_types.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/regs_pipeline.h"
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
                                            bool sanitize_mul, u16 const_bool_mask,
                                            u16 const_bool_values) {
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
    DecompileOptions options{};
    options.const_bool_mask = const_bool_mask;
    options.const_bool_values = const_bool_values;
    out += DecompileProgram(setup.GetProgramCode(), setup.GetSwizzleData(), state.main_offset,
                            state.output_map, sanitize_mul, options);
    return out;
}

template <typename SrcExprFn>
std::string EmitPicaOutputPackingFromSource(
    u32 vs_output_total,
    const std::array<Pica::RasterizerRegs::VSOutputAttributes, 7>& vs_output_attributes,
    bool use_clip_planes, SrcExprFn&& src_expr_fn) {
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

    const u32 num_outputs = std::min<u32>(vs_output_total, 7u);
    for (u32 reg = 0; reg < num_outputs; ++reg) {
        const auto& attr_map = vs_output_attributes[reg];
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
            const std::string src = src_expr_fn(reg, kComp[c]);
            if (src.empty()) {
                continue;
            }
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

std::string EmitPicaOutputPacking(const PicaVSConfig& config, bool use_clip_planes) {
    const auto& state = config.state;
    const u32 num_outputs = std::min<u32>(state.gs_state.vs_output_total,
                                          std::min<u32>(state.num_outputs, 7u));
    return EmitPicaOutputPackingFromSource(
        num_outputs, state.gs_state.vs_output_attributes, use_clip_planes,
        [](u32 reg, char comp) { return fmt::format("state.reg_out[{}].{}", reg, comp); });
}

std::string EmitMeshSharedDefs() {
    return R"(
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

struct VarPrimDesc {
    uint first_vertex_offset;
    uint vertex_count;
};

struct MeshDrawUniforms {
    uint triangle_count;
    uint topology;
    uint is_indexed;
    uint base_vertex;
    uint gs_max_prims_per_inv;
    uint gs_invocations_per_tg;
    float subdiv_strength;
    uint subdiv_flags;
    MeshAttribDesc attribs[16];
};

inline float4 fetch_mesh_attrib(constant const uchar* buf, uint vtx_idx, MeshAttribDesc desc) {
    const uint byte_off = desc.offset + (desc.fixed != 0u ? 0u : (vtx_idx * desc.stride));
    constant const uchar* ptr = buf + byte_off;
    const uint count = min(desc.size, 4u);
    float4 res = float4(0.0f, 0.0f, 0.0f, 1.0f);
    switch (desc.format) {
    case 0u: { // BYTE
        constant const char* p = reinterpret_cast<constant const char*>(ptr);
        for (uint c = 0u; c < count; ++c) {
            res[c] = float(int(p[c]));
        }
        break;
    }
    case 1u: { // UBYTE
        for (uint c = 0u; c < count; ++c) {
            res[c] = float(uint(ptr[c]));
        }
        break;
    }
    case 2u: { // SHORT
        if ((byte_off & 1u) == 0u) {
            constant const short* p16 = reinterpret_cast<constant const short*>(ptr);
            for (uint c = 0u; c < count; ++c) {
                res[c] = float(int(p16[c]));
            }
        } else {
            for (uint c = 0u; c < count; ++c) {
                const uint o = c * 2u;
                const ushort raw = ushort(ptr[o]) | (ushort(ptr[o + 1u]) << 8u);
                res[c] = float(int(as_type<short>(raw)));
            }
        }
        break;
    }
    case 3u: // FLOAT
    default: {
        if ((byte_off & 3u) == 0u) {
            constant const uint* p32 = reinterpret_cast<constant const uint*>(ptr);
            for (uint c = 0u; c < count; ++c) {
                res[c] = as_type<float>(p32[c]);
            }
        } else {
            for (uint c = 0u; c < count; ++c) {
                const uint o = c * 4u;
                const uint raw = uint(ptr[o]) | (uint(ptr[o + 1u]) << 8u) |
                                 (uint(ptr[o + 2u]) << 16u) | (uint(ptr[o + 3u]) << 24u);
                res[c] = as_type<float>(raw);
            }
        }
        break;
    }
    }
    return res;
}

inline void load_uber_vertex_inputs(thread float4* reg_in,
                                    uint vtx_idx,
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
                                    constant MeshDrawUniforms& mesh_data,
                                    uint active_attrib_mask) {
    for (uint i = 0u; i < 16u; ++i) {
        if ((active_attrib_mask & (1u << i)) == 0u) {
            reg_in[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            continue;
        }
        const MeshAttribDesc desc = mesh_data.attribs[i];
        if (desc.size == 0u) {
            reg_in[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            continue;
        }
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
        reg_in[i] = fetch_mesh_attrib(buf, vtx_idx, desc);
    }
}

inline void load_mesh_vertex_inputs(thread float4* reg_in,
                                    uint vtx_idx,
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
                                    constant MeshDrawUniforms& mesh_data) {
    load_uber_vertex_inputs(reg_in, vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                            stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                            mesh_data, 0xFFFFu);
}

using AzaharPicaMesh = metal::mesh<VSOut, void, 96, 32, metal::topology::triangle>;
)";
}

std::string EmitSubdivMeshHelpers(bool use_clip_planes, u32 subdiv_level) {
    const u32 level = std::clamp<u32>(subdiv_level, 1u, 3u);
    const u32 n = level + 1u;
    const u32 verts_per_tri = (n + 1u) * (n + 2u) / 2u;
    const u32 prims_per_tri = n * n;
    const u32 tris_per_tg = MeshSubdivTrisPerThreadgroup(level);
    const u32 max_verts = tris_per_tg * verts_per_tri;
    const u32 max_prims = tris_per_tg * prims_per_tri;

    std::string out = fmt::format(R"(
constant constexpr uint SUBDIV_N = {}u;
constant constexpr uint SUBDIV_VERTS_PER_TRI = {}u;
constant constexpr uint SUBDIV_PRIMS_PER_TRI = {}u;
constant constexpr uint SUBDIV_TRIS_PER_TG = {}u;
using AzaharPicaSubdivMesh = metal::mesh<VSOut, void, {}u, {}u, metal::topology::triangle>;

struct SubdivProj {{
    bool valid;
    bool rotated;
    float px;
    float py;
    float cz;
}};

inline float3 subdiv_quat_normal(float4 q_raw) {{
    const float len2 = dot(q_raw, q_raw);
    if (!isfinite(len2) || len2 < 1e-6f) {{
        return float3(0.0f);
    }}
    const float4 q = q_raw * rsqrt(len2);
    const float3 v = float3(0.0f, 0.0f, 1.0f);
    return v + 2.0f * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}}

inline bool subdiv_check_proj_mode(thread const VSOut* v, thread const float3* p, bool rotated,
                                   thread float& out_px, thread float& out_py) {{
    uint bx = 0u, by = 0u;
    float best_ax = 0.0f, best_ay = 0.0f;
    for (uint k = 0u; k < 3u; ++k) {{
        const float ax = abs(rotated ? p[k].y : p[k].x);
        const float ay = abs(rotated ? p[k].x : p[k].y);
        if (ax > best_ax) {{ best_ax = ax; bx = k; }}
        if (ay > best_ay) {{ best_ay = ay; by = k; }}
    }}
    if (best_ax < 0.05f || best_ay < 0.05f) {{
        return false;
    }}
    const float px = v[bx].position.x / (rotated ? p[bx].y : p[bx].x);
    const float py = v[by].position.y / (rotated ? p[by].x : p[by].y);
    if (!isfinite(px) || !isfinite(py) || abs(px) < 0.25f || abs(px) > 20.0f ||
        abs(py) < 0.25f || abs(py) > 20.0f) {{
        return false;
    }}
    for (uint k = 0u; k < 3u; ++k) {{
        const float ax = rotated ? p[k].y : p[k].x;
        const float ay = rotated ? p[k].x : p[k].y;
        const float tx = max(0.05f, 0.008f * max(abs(v[k].position.x), v[k].position.w));
        const float ty = max(0.05f, 0.008f * max(abs(v[k].position.y), v[k].position.w));
        if (abs(v[k].position.x - px * ax) > tx || abs(v[k].position.y - py * ay) > ty) {{
            return false;
        }}
    }}
    out_px = px;
    out_py = py;
    return true;
}}

inline SubdivProj subdiv_detect_proj(thread const VSOut* v, thread const float3* p) {{
    SubdivProj res{{false, true, 0.0f, 0.0f, 1.01f}};
    for (uint k = 0u; k < 3u; ++k) {{
        if (!all(isfinite(v[k].position)) || !all(isfinite(p[k])) ||
            v[k].position.w <= 1.5f || abs(v[k].position.w - 1.0f) < 0.001f) {{
            return res;
        }}
        if (abs(v[k].position.w + p[k].z) > max(0.02f, 0.01f * v[k].position.w)) {{
            return res;
        }}
    }}
    float px = 0.0f, py = 0.0f;
    if (subdiv_check_proj_mode(v, p, true, px, py)) {{
        res.valid = true;
        res.rotated = true;
        res.px = px;
        res.py = py;
    }} else if (subdiv_check_proj_mode(v, p, false, px, py)) {{
        res.valid = true;
        res.rotated = false;
        res.px = px;
        res.py = py;
    }}
    if (!res.valid) {{
        return res;
    }}
    float best_dw = 0.0f;
    float best_dz = 0.0f;
    for (uint i = 0u; i < 3u; ++i) {{
        const uint j = (i + 1u) % 3u;
        const float dw = v[j].position.w - v[i].position.w;
        if (abs(dw) > abs(best_dw)) {{
            best_dw = dw;
            best_dz = v[j].position.z - v[i].position.z;
        }}
    }}
    if (abs(best_dw) > 0.05f) {{
        const float cz = best_dz / best_dw;
        if (isfinite(cz) && cz >= 0.5f && cz <= 1.5f) {{
            res.cz = cz;
        }}
    }}
    return res;
}}

inline float3 subdiv_edge_curvature(uint idx_a, float3 p_a, float3 n_a,
                                    uint idx_b, float3 p_b, float3 n_b) {{
    if (idx_b < idx_a) {{
        const float3 tp = p_a; p_a = p_b; p_b = tp;
        const float3 tn = n_a; n_a = n_b; n_b = tn;
    }}
    const float c = dot(n_a, n_b);
    // Skip near-flat edges (< ~10 deg, e.g. curved ground/rolling-log grids) to prevent layered
    // decal/tile z-fighting, and fade sharp creases to zero to avoid spikes/tears.
    if (c > 0.985f || c < 0.15f) {{
        return float3(0.0f);
    }}
    const float3 e = p_b - p_a;
    const float edge_len = length(e);
    if (!isfinite(edge_len) || edge_len < 1e-5f) {{
        return float3(0.0f);
    }}
    const float inv_el = 1.0f / edge_len;
    const float da = dot(e, n_a) * inv_el;
    const float db = dot(e, n_b) * inv_el;
    // True smooth curved surfaces have opposite-sign, balanced normal projections along the edge.
    // Flat planks/bevels/signs with splayed or one-sided normals (da*db >= 0 or heavily skewed)
    // fade out cleanly so boards never balloon through pinned decals/flyers.
    if (da * db >= 0.0f) {{
        return float3(0.0f);
    }}
    const float abs_a = abs(da);
    const float abs_b = abs(db);
    const float sym_ratio = min(abs_a, abs_b) / max(max(abs_a, abs_b), 1e-5f);
    const float sym_w = smoothstep(0.42f, 0.72f, sym_ratio);
    if (sym_w <= 1e-4f) {{
        return float3(0.0f);
    }}
    // Fade out wide screen-space/angular edges (large low-poly planks/crates/boards with
    // symmetric bevel normals) while keeping small character/prop facets at full strength.
    const float edge_min_w = max(min(-p_a.z, -p_b.z), 1.0f);
    const float ang_w = 1.0f - smoothstep(0.032f, 0.058f, edge_len / edge_min_w);
    if (ang_w <= 1e-4f) {{
        return float3(0.0f);
    }}
    float3 curv = (db * n_b - da * n_a) * edge_len;
    curv *= smoothstep(0.15f, 0.45f, c) * sym_w * ang_w;
    // Cap curvature relative to both edge length and camera distance as an extra guard against
    // layered decals/notices clipping behind curved surfaces.
    const float max_curv = min(edge_len * 0.85f, edge_min_w * 0.022f);
    const float curv_len = length(curv);
    if (!isfinite(curv_len)) {{
        return float3(0.0f);
    }}
    if (curv_len > max_curv) {{
        curv *= (max_curv / curv_len);
    }}
    return curv;
}}

inline uint subdiv_row_start(uint r) {{
    return r * (SUBDIV_N + 1u) - (r * (r - 1u)) / 2u;
}}

inline void emit_subdiv_triangle(AzaharPicaSubdivMesh out_mesh, uint tid,
                                 uint3 idx, thread const VSOut* v,
                                 float strength, uint flags) {{
    float3 e01 = float3(0.0f);
    float3 e12 = float3(0.0f);
    float3 e20 = float3(0.0f);
    SubdivProj proj{{false, true, 0.0f, 0.0f, 1.01f}};
    float min_w = min(v[0].position.w, min(v[1].position.w, v[2].position.w));
    const float eff_strength = clamp(strength, 0.0f, 1.0f) * 0.85f;

    if (eff_strength > 1e-4f && (flags & 1u) != 0u) {{
        const float3 p[3] = {{-v[0].view, -v[1].view, -v[2].view}};
        const float3 n[3] = {{
            subdiv_quat_normal(v[0].normquat),
            subdiv_quat_normal(v[1].normquat),
            subdiv_quat_normal(v[2].normquat),
        }};
        if (dot(n[0], n[0]) > 0.5f && dot(n[1], n[1]) > 0.5f && dot(n[2], n[2]) > 0.5f) {{
            proj = subdiv_detect_proj(v, p);
            if (proj.valid) {{
                e01 = subdiv_edge_curvature(idx.x, p[0], n[0], idx.y, p[1], n[1]);
                e12 = subdiv_edge_curvature(idx.y, p[1], n[1], idx.z, p[2], n[2]);
                e20 = subdiv_edge_curvature(idx.z, p[2], n[2], idx.x, p[0], n[0]);
            }}
        }}
    }}

    const uint base_v = tid * SUBDIV_VERTS_PER_TRI;
    const float inv_n = 1.0f / float(SUBDIV_N);
    uint local_v = 0u;
    for (uint r = 0u; r <= SUBDIV_N; ++r) {{
        const float b2 = float(r) * inv_n;
        const uint cols = SUBDIV_N - r;
        for (uint c = 0u; c <= cols; ++c) {{
            const float b1 = float(c) * inv_n;
            const float b0 = 1.0f - b1 - b2;

            VSOut ov;
            ov.position = b0 * v[0].position + b1 * v[1].position + b2 * v[2].position;
            ov.primary_color = b0 * v[0].primary_color + b1 * v[1].primary_color + b2 * v[2].primary_color;
            ov.texcoord0 = b0 * v[0].texcoord0 + b1 * v[1].texcoord0 + b2 * v[2].texcoord0;
            ov.texcoord1 = b0 * v[0].texcoord1 + b1 * v[1].texcoord1 + b2 * v[2].texcoord1;
            ov.texcoord2 = b0 * v[0].texcoord2 + b1 * v[1].texcoord2 + b2 * v[2].texcoord2;
            ov.texcoord0_w = b0 * v[0].texcoord0_w + b1 * v[1].texcoord0_w + b2 * v[2].texcoord0_w;
            ov.normquat = b0 * v[0].normquat + b1 * v[1].normquat + b2 * v[2].normquat;
            ov.view = b0 * v[0].view + b1 * v[1].view + b2 * v[2].view;
)",
                                  n, verts_per_tri, prims_per_tri, tris_per_tg, max_verts,
                                  max_prims);
    if (use_clip_planes) {
        out += R"(            ov.clip_distance[0] = b0 * v[0].clip_distance[0] + b1 * v[1].clip_distance[0] + b2 * v[2].clip_distance[0];
            ov.clip_distance[1] = b0 * v[0].clip_distance[1] + b1 * v[1].clip_distance[1] + b2 * v[2].clip_distance[1];
)";
    }
    out += R"(
            if (proj.valid) {
                float3 dp = (b0 * b1 * e01 + b1 * b2 * e12 + b2 * b0 * e20) * eff_strength;
                const float max_dp = min_w * 0.35f;
                const float dp_len = length(dp);
                if (dp_len > max_dp && dp_len > 1e-6f) {
                    dp *= (max_dp / dp_len);
                }
                const float orig_z = ov.position.z;
                ov.position.x += proj.px * (proj.rotated ? dp.y : dp.x);
                ov.position.y += proj.py * (proj.rotated ? dp.x : dp.y);
                ov.position.w -= dp.z;
                ov.position.z -= proj.cz * dp.z;
                ov.view -= dp;
)";
    if (use_clip_planes) {
        out += "                ov.clip_distance[0] += (ov.position.z - orig_z);\n";
    }
    out += R"(            }
            out_mesh.set_vertex(base_v + local_v, ov);
            ++local_v;
        }
    }

    uint local_i = tid * SUBDIV_PRIMS_PER_TRI * 3u;
    for (uint r = 0u; r < SUBDIV_N; ++r) {
        const uint r0 = base_v + subdiv_row_start(r);
        const uint r1 = base_v + subdiv_row_start(r + 1u);
        const uint len = SUBDIV_N - r;
        for (uint c = 0u; c < len; ++c) {
            out_mesh.set_index(local_i++, r0 + c);
            out_mesh.set_index(local_i++, r0 + c + 1u);
            out_mesh.set_index(local_i++, r1 + c);
            if (c + 1u < len) {
                out_mesh.set_index(local_i++, r0 + c + 1u);
                out_mesh.set_index(local_i++, r1 + c + 1u);
                out_mesh.set_index(local_i++, r1 + c);
            }
        }
    }
}
)";
    return out;
}

std::string EmitPicaMathHelpers() {
    return R"(
inline float4 read_uniform_indexed(constant VSPicaUniformData* uniforms, uint base_idx, int offset) {
    int clamped_offset = (offset < -128 || offset > 127) ? 0 : offset;
    uint idx = uint(int(base_idx) + clamped_offset) & 0x7Fu;
    return idx < 96u ? uniforms->f[idx] : float4(1.0f);
}

inline float4 sanitize_mul(float4 lhs, float4 rhs) {
    float4 product = lhs * rhs;
    return select(product, float4(0.0f), isnan(product));
}
)";
}

std::array<u32, 16> BuildCompactOutputMap(u32 output_mask, u32& out_count) {
    std::array<u32, 16> map{};
    map.fill(16u);
    out_count = 0;
    for (u32 reg : Common::BitSet<u32>(output_mask & 0xFFFFu)) {
        map[reg] = out_count++;
    }
    return map;
}

u32 ComputeMeshGSPayloadSlots(const MetalMeshGSConfig& config) {
    if (config.gs_variable_primitive != 0) {
        return 96u;
    }
    if (static_cast<Pica::PipelineRegs::GSMode>(config.gs_mode) ==
        Pica::PipelineRegs::GSMode::FixedPrimitive) {
        return std::max<u32>(1u, (config.gs_fixed_vertex_num_minus_1 + 1u) * config.vs_output_num);
    }
    return 16u;
}

std::string EmitNormquatFixupSnippet(bool lighting_enable) {
    if (!lighting_enable) {
        return {};
    }
    return R"(            if (dot(v0.normquat, v1.normquat) < 0.0f) {
                v1.normquat = -v1.normquat;
            }
            if (dot(v0.normquat, v2.normquat) < 0.0f) {
                v2.normquat = -v2.normquat;
            }
)";
}

std::string EmitUberVSInterpreterDefs(bool use_clip_planes) {
    std::string out = EmitCommonVSDefs(use_clip_planes);
    out += EmitPicaMathHelpers();
    out += EmitMeshSharedDefs();
    out += R"(
struct UberVSUniforms {
    uint main_offset;
    uint active_attrib_mask;
    uint num_outputs;
    uint sanitize_mul;
    uint program_size;
    uint swizzle_offset;
    uint swizzle_size;
    uint _pad0;
    uint output_reg_for_slot[8];
    uint4 vs_output_semantics[7];
};

inline float4 uber_lookup_src(uint raw_src, uint addr_idx,
                              thread const float4* reg_in,
                              thread const float4* reg_tmp,
                              int3 addr_reg,
                              constant VSPicaUniformData& uniforms) {
    if (raw_src < 0x10u) {
        return reg_in[raw_src];
    }
    if (raw_src < 0x20u) {
        return reg_tmp[raw_src - 0x10u];
    }
    const uint base_idx = raw_src - 0x20u;
    if (addr_idx == 0u) {
        return (base_idx < 96u) ? uniforms.f[base_idx] : float4(1.0f);
    }
    const int offset = (addr_idx == 1u) ? addr_reg.x : ((addr_idx == 2u) ? addr_reg.y : addr_reg.z);
    return read_uniform_indexed(&uniforms, base_idx, offset);
}

inline float4 uber_swizzle_src(float4 v, uint swiz, uint src_slot) {
    const uint base_bit = 4u + src_slot * 9u;
    const bool neg = ((swiz >> base_bit) & 1u) != 0u;
    const uint sel = (swiz >> (base_bit + 1u)) & 0xFFu;
    const float4 res = float4(v[(sel >> 6u) & 3u],
                              v[(sel >> 4u) & 3u],
                              v[(sel >> 2u) & 3u],
                              v[sel & 3u]);
    return neg ? -res : res;
}

inline float4 uber_pica_mul(float4 lhs, float4 rhs, bool do_sanitize) {
    return do_sanitize ? sanitize_mul(lhs, rhs) : (lhs * rhs);
}

inline bool uber_eval_cond(uint instr, bool2 cond_code) {
    const bool result_x = (((instr >> 25u) & 1u) != 0u) == cond_code.x;
    const bool result_y = (((instr >> 24u) & 1u) != 0u) == cond_code.y;
    switch ((instr >> 22u) & 3u) {
    case 0u: return result_x || result_y;
    case 1u: return result_x && result_y;
    case 2u: return result_x;
    default: return result_y;
    }
}

inline bool uber_cmp_val(float a, float b, uint cmp_op) {
    switch (cmp_op) {
    case 0u: return a == b;
    case 1u: return a != b;
    case 2u: return a < b;
    case 3u: return a <= b;
    case 4u: return a > b;
    case 5u: return a >= b;
    default: return false;
    }
}

inline void uber_write_dest(uint dest_raw, uint swiz, float4 val,
                            thread float4* reg_out, thread float4* reg_tmp) {
    if (dest_raw >= 32u) {
        return;
    }
    thread float4& dst = (dest_raw < 16u) ? reg_out[dest_raw] : reg_tmp[dest_raw - 16u];
    if ((swiz & 0x8u) != 0u) dst.x = val.x;
    if ((swiz & 0x4u) != 0u) dst.y = val.y;
    if ((swiz & 0x2u) != 0u) dst.z = val.z;
    if ((swiz & 0x1u) != 0u) dst.w = val.w;
}

inline VSOut eval_uber_pica_vertex(uint vtx_idx,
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
                                   constant MeshDrawUniforms& mesh_data,
                                   constant UberVSUniforms& uber,
                                   constant const uint* bytecode_buf) {
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[16];
    for (uint i = 0u; i < 16u; ++i) {
        reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    load_uber_vertex_inputs(reg_in, vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                            stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                            mesh_data, uber.active_attrib_mask);

    int3 addr_reg = int3(0);
    bool2 cond_code = bool2(false);

    uint if_else_arr[8];
    uint if_end_arr[8];
    uint if_sp = 0u;

    uint call_end_arr[4];
    uint call_ret_arr[4];
    uint call_sp = 0u;

    uint loop_entry_arr[4];
    uint loop_end_arr[4];
    uint loop_counter_arr[4];
    uint loop_inc_arr[4];
    uint loop_prev_al_arr[4];
    uint loop_sp = 0u;

    uint pc = uber.main_offset;
    const uint prog_limit = min(uber.program_size, 4096u);
    const uint swiz_base = uber.swizzle_offset;
    const uint swiz_limit = uber.swizzle_size;
    const bool do_sanitize = (uber.sanitize_mul != 0u);
    constexpr uint kMaxSteps = 4096u;

    for (uint step = 0u; step < kMaxSteps; ++step) {
        const uint old_pc = pc;
        bool is_break = false;
        bool should_stop = false;
        const uint instr = (pc < prog_limit && pc < 4095u) ? bytecode_buf[pc] : (0x22u << 26u);
        const uint op = (instr >> 26u) & 0x3Fu;
        uint eff_op = op;
        if ((op & ~0x7u) == 0x38u) {
            eff_op = 0x38u; // MAD
        } else if ((op & ~0x7u) == 0x30u) {
            eff_op = 0x30u; // MADI
        } else if ((op & ~0x1u) == 0x2Eu) {
            eff_op = 0x2Eu; // CMP
        }

        if (eff_op < 0x1Cu || eff_op == 0x2Eu) {
            const uint desc_id = instr & 0x7Fu;
            const uint swiz = (desc_id < swiz_limit) ? bytecode_buf[swiz_base + desc_id] : 0u;
            const bool is_inv = (op >= 0x18u && op <= 0x1Bu);
            const uint addr_idx = (instr >> 19u) & 0x3u;
            const uint raw1 = is_inv ? ((instr >> 14u) & 0x1Fu) : ((instr >> 12u) & 0x7Fu);
            const uint raw2 = is_inv ? ((instr >> 7u) & 0x7Fu) : ((instr >> 7u) & 0x1Fu);
            const float4 s1 = uber_swizzle_src(
                uber_lookup_src(raw1, !is_inv ? addr_idx : 0u, reg_in, reg_tmp, addr_reg, vs_pica_data),
                swiz, 0u);
            const float4 s2 = uber_swizzle_src(
                uber_lookup_src(raw2, is_inv ? addr_idx : 0u, reg_in, reg_tmp, addr_reg, vs_pica_data),
                swiz, 1u);
            const uint dest_raw = (instr >> 21u) & 0x1Fu;

            switch (eff_op) {
            case 0x00u: // ADD
                uber_write_dest(dest_raw, swiz, s1 + s2, reg_out, reg_tmp);
                break;
            case 0x01u: // DP3
                uber_write_dest(dest_raw, swiz,
                                float4(dot(uber_pica_mul(s1, s2, do_sanitize).xyz, float3(1.0f))),
                                reg_out, reg_tmp);
                break;
            case 0x02u: // DP4
                uber_write_dest(dest_raw, swiz,
                                float4(dot(uber_pica_mul(s1, s2, do_sanitize), float4(1.0f))),
                                reg_out, reg_tmp);
                break;
            case 0x03u: // DPH
            case 0x18u: // DPHI
                uber_write_dest(dest_raw, swiz,
                                float4(dot(uber_pica_mul(float4(s1.xyz, 1.0f), s2, do_sanitize),
                                           float4(1.0f))),
                                reg_out, reg_tmp);
                break;
            case 0x04u: // DST
            case 0x19u: // DSTI
                uber_write_dest(dest_raw, swiz, float4(1.0f, s1.y * s2.y, s1.z, s2.w),
                                reg_out, reg_tmp);
                break;
            case 0x05u: // EX2
                uber_write_dest(dest_raw, swiz, float4(exp2(s1.x)), reg_out, reg_tmp);
                break;
            case 0x06u: // LG2
                uber_write_dest(dest_raw, swiz, float4(log2(s1.x)), reg_out, reg_tmp);
                break;
            case 0x08u: // MUL
                uber_write_dest(dest_raw, swiz, uber_pica_mul(s1, s2, do_sanitize),
                                reg_out, reg_tmp);
                break;
            case 0x09u: // SGE
            case 0x1Au: // SGEI
                uber_write_dest(dest_raw, swiz, select(float4(0.0f), float4(1.0f), s1 >= s2),
                                reg_out, reg_tmp);
                break;
            case 0x0Au: // SLT
            case 0x1Bu: // SLTI
                uber_write_dest(dest_raw, swiz, select(float4(0.0f), float4(1.0f), s1 < s2),
                                reg_out, reg_tmp);
                break;
            case 0x0Bu: // FLR
                uber_write_dest(dest_raw, swiz, floor(s1), reg_out, reg_tmp);
                break;
            case 0x0Cu: // MAX
                uber_write_dest(dest_raw, swiz, select(s2, s1, s1 > s2), reg_out, reg_tmp);
                break;
            case 0x0Du: // MIN
                uber_write_dest(dest_raw, swiz, select(s2, s1, s1 < s2), reg_out, reg_tmp);
                break;
            case 0x0Eu: // RCP
                uber_write_dest(dest_raw, swiz, float4(1.0f / s1.x), reg_out, reg_tmp);
                break;
            case 0x0Fu: // RSQ
                uber_write_dest(dest_raw, swiz, float4(rsqrt(s1.x)), reg_out, reg_tmp);
                break;
            case 0x12u: // MOVA
                if ((swiz & 0x8u) != 0u) addr_reg.x = int(s1.x);
                if ((swiz & 0x4u) != 0u) addr_reg.y = int(s1.y);
                break;
            case 0x13u: // MOV
                uber_write_dest(dest_raw, swiz, s1, reg_out, reg_tmp);
                break;
            case 0x2Eu: // CMP
                cond_code.x = uber_cmp_val(s1.x, s2.x, (instr >> 24u) & 0x7u);
                cond_code.y = uber_cmp_val(s1.y, s2.y, (instr >> 21u) & 0x7u);
                break;
            default:
                break;
            }
        } else if (eff_op == 0x38u || eff_op == 0x30u) {
            const uint desc_id = instr & 0x1Fu;
            const uint swiz = (desc_id < swiz_limit) ? bytecode_buf[swiz_base + desc_id] : 0u;
            const bool is_inv = (eff_op == 0x30u);
            const uint addr_idx = (instr >> 22u) & 0x3u;
            const uint raw1 = (instr >> 17u) & 0x1Fu;
            const uint raw2 = is_inv ? ((instr >> 12u) & 0x1Fu) : ((instr >> 10u) & 0x7Fu);
            const uint raw3 = is_inv ? ((instr >> 5u) & 0x7Fu) : ((instr >> 5u) & 0x1Fu);
            const float4 s1 = uber_swizzle_src(
                uber_lookup_src(raw1, 0u, reg_in, reg_tmp, addr_reg, vs_pica_data), swiz, 0u);
            const float4 s2 = uber_swizzle_src(
                uber_lookup_src(raw2, !is_inv ? addr_idx : 0u, reg_in, reg_tmp, addr_reg, vs_pica_data),
                swiz, 1u);
            const float4 s3 = uber_swizzle_src(
                uber_lookup_src(raw3, is_inv ? addr_idx : 0u, reg_in, reg_tmp, addr_reg, vs_pica_data),
                swiz, 2u);
            const uint dest_raw = (instr >> 24u) & 0x1Fu;
            const float4 prod = uber_pica_mul(s1, s2, do_sanitize);
            uber_write_dest(dest_raw, swiz, prod + s3, reg_out, reg_tmp);
        } else {
            const uint num_inst = instr & 0xFFu;
            const uint dest_off = (instr >> 10u) & 0xFFFu;
            const uint bool_id = (instr >> 22u) & 0xFu;
            const uint int_id = (instr >> 22u) & 0x3u;
            switch (eff_op) {
            case 0x20u: // BREAK
                is_break = true;
                break;
            case 0x21u: // NOP
            case 0x2Au: // EMIT
            case 0x2Bu: // SETEMIT
                break;
            case 0x22u: // END
                should_stop = true;
                break;
            case 0x23u: // BREAKC
                if (uber_eval_cond(instr, cond_code)) {
                    is_break = true;
                }
                break;
            case 0x24u: // CALL
                if (call_sp < 4u) {
                    call_end_arr[call_sp] = dest_off + num_inst;
                    call_ret_arr[call_sp] = pc + 1u;
                    ++call_sp;
                }
                pc = dest_off - 1u;
                break;
            case 0x25u: // CALLC
                if (uber_eval_cond(instr, cond_code)) {
                    if (call_sp < 4u) {
                        call_end_arr[call_sp] = dest_off + num_inst;
                        call_ret_arr[call_sp] = pc + 1u;
                        ++call_sp;
                    }
                    pc = dest_off - 1u;
                }
                break;
            case 0x26u: // CALLU
                if ((vs_pica_data.b & (1u << bool_id)) != 0u) {
                    if (call_sp < 4u) {
                        call_end_arr[call_sp] = dest_off + num_inst;
                        call_ret_arr[call_sp] = pc + 1u;
                        ++call_sp;
                    }
                    pc = dest_off - 1u;
                }
                break;
            case 0x27u: // IFU
                if ((vs_pica_data.b & (1u << bool_id)) != 0u) {
                    if (if_sp < 8u) {
                        if_else_arr[if_sp] = dest_off;
                        if_end_arr[if_sp] = dest_off + num_inst;
                        ++if_sp;
                    }
                } else {
                    pc = dest_off - 1u;
                }
                break;
            case 0x28u: // IFC
                if (uber_eval_cond(instr, cond_code)) {
                    if (if_sp < 8u) {
                        if_else_arr[if_sp] = dest_off;
                        if_end_arr[if_sp] = dest_off + num_inst;
                        ++if_sp;
                    }
                } else {
                    pc = dest_off - 1u;
                }
                break;
            case 0x29u: { // LOOP
                const uint4 lp = vs_pica_data.i[int_id];
                if (loop_sp < 4u) {
                    loop_entry_arr[loop_sp] = pc + 1u;
                    loop_end_arr[loop_sp] = dest_off + 1u;
                    loop_counter_arr[loop_sp] = lp.x;
                    loop_inc_arr[loop_sp] = lp.z;
                    loop_prev_al_arr[loop_sp] = uint(addr_reg.z) & 0xFFu;
                    ++loop_sp;
                }
                addr_reg.z = int(lp.y);
                break;
            }
            case 0x2Cu: // JMPC
                if (uber_eval_cond(instr, cond_code)) {
                    pc = dest_off - 1u;
                }
                break;
            case 0x2Du: // JMPU
                if (((vs_pica_data.b & (1u << bool_id)) != 0u) == ((num_inst & 1u) == 0u)) {
                    pc = dest_off - 1u;
                }
                break;
            default:
                break;
            }
        }

        if (should_stop) {
            break;
        }

        ++pc;

        uint next_pc = old_pc + 1u;
        for (uint i = 0u; i < 4u; ++i) {
            if (call_sp == 0u || call_end_arr[call_sp - 1u] != next_pc) {
                break;
            }
            if (i < 3u) {
                pc = call_ret_arr[call_sp - 1u];
                next_pc = pc;
            }
            --call_sp;
        }
        if (if_sp > 0u && if_else_arr[if_sp - 1u] == old_pc + 1u) {
            pc = if_end_arr[if_sp - 1u];
            --if_sp;
        }
        if (loop_sp > 0u && (loop_end_arr[loop_sp - 1u] == old_pc + 1u || is_break)) {
            const uint top = loop_sp - 1u;
            addr_reg.z += int(loop_inc_arr[top]);
            if (!is_break && loop_counter_arr[top] != 0u) {
                --loop_counter_arr[top];
                pc = loop_entry_arr[top];
            } else {
                pc = loop_end_arr[top];
                if (loop_sp > 1u) {
                    addr_reg.z = int(loop_prev_al_arr[top]);
                }
                --loop_sp;
            }
        }
    }

    VSOut out;
    float4 pos = float4(1.0f);
    out.primary_color = float4(1.0f);
    out.texcoord0 = float2(1.0f);
    out.texcoord1 = float2(1.0f);
    out.texcoord2 = float2(1.0f);
    out.texcoord0_w = 1.0f;
    out.normquat = float4(1.0f);
    out.view = float3(1.0f);

    const uint num_out = min(uber.num_outputs, 7u);
    for (uint s = 0u; s < num_out; ++s) {
        const uint reg_idx = uber.output_reg_for_slot[s];
        const float4 v = (reg_idx < 16u) ? reg_out[reg_idx] : float4(1.0f);
        const uint4 sem = uber.vs_output_semantics[s];
        for (uint c = 0u; c < 4u; ++c) {
            const uint sm = sem[c];
            if (sm >= 0x18u) {
                continue;
            }
            const float comp_val = v[c];
            switch (sm) {
            case 0x00u: pos.x = comp_val; break;
            case 0x01u: pos.y = comp_val; break;
            case 0x02u: pos.z = comp_val; break;
            case 0x03u: pos.w = comp_val; break;
            case 0x04u: out.normquat.x = comp_val; break;
            case 0x05u: out.normquat.y = comp_val; break;
            case 0x06u: out.normquat.z = comp_val; break;
            case 0x07u: out.normquat.w = comp_val; break;
            case 0x08u: out.primary_color.r = comp_val; break;
            case 0x09u: out.primary_color.g = comp_val; break;
            case 0x0Au: out.primary_color.b = comp_val; break;
            case 0x0Bu: out.primary_color.a = comp_val; break;
            case 0x0Cu: out.texcoord0.x = comp_val; break;
            case 0x0Du: out.texcoord0.y = comp_val; break;
            case 0x0Eu: out.texcoord1.x = comp_val; break;
            case 0x0Fu: out.texcoord1.y = comp_val; break;
            case 0x10u: out.texcoord0_w = comp_val; break;
            case 0x12u: out.view.x = comp_val; break;
            case 0x13u: out.view.y = comp_val; break;
            case 0x14u: out.view.z = comp_val; break;
            case 0x16u: out.texcoord2.x = comp_val; break;
            case 0x17u: out.texcoord2.y = comp_val; break;
            default: break;
            }
        }
    }

    out.primary_color = saturate(abs(out.primary_color));
)";
    out += EmitPositionTransform(use_clip_planes, "pos");
    out += "    return out;\n}\n";
    return out;
}

} // namespace

u32 MeshGSPayloadLength(const MetalMeshGSConfig& config) {
    if (config.uses_object_shader == 0) {
        return 0;
    }
    return (ComputeMeshGSPayloadSlots(config) + 1u) * 16u;
}

void MetalMeshGSConfig::Init(const Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup,
                             Pica::ShaderSetup& gs_setup, const GSAnalysisResult& gs_analysis,
                             bool use_clip_planes_, bool sanitize_mul_) {
    vs_setup.DoProgramCodeFixup();
    gs_setup.DoProgramCodeFixup();

    vs_program_hash = vs_setup.GetProgramCodeHash();
    vs_swizzle_hash = vs_setup.GetSwizzleDataHash();
    vs_main_offset = regs.vs.main_offset;
    vs_output_mask = regs.vs.output_mask;
    vs_output_num = regs.pipeline.vs_outmap_total_minus_1_a + 1u;

    gs_program_hash = gs_setup.GetProgramCodeHash();
    gs_swizzle_hash = gs_setup.GetSwizzleDataHash();
    gs_main_offset = regs.gs.main_offset;
    gs_output_mask = regs.gs.output_mask;
    gs_mode = static_cast<u32>(regs.pipeline.gs_config.mode.Value());

    const bool is_var_prim =
        regs.pipeline.variable_primitive != 0 &&
        regs.pipeline.gs_config.mode == Pica::PipelineRegs::GSMode::VariablePrimitive;
    gs_variable_primitive = is_var_prim ? 1u : 0u;

    if (is_var_prim) {
        gs_max_input_attrib_index = 0;
        gs_input_attrib_map_low = 0;
        gs_input_attrib_map_high = 0;
        gs_fixed_vertex_num_minus_1 = 0;
        gs_start_index = 0;
        gs_var_main_vertex_num_minus_1 = regs.pipeline.variable_vertex_main_num_minus_1;
    } else if (regs.pipeline.gs_config.mode == Pica::PipelineRegs::GSMode::Point) {
        gs_max_input_attrib_index = regs.gs.max_input_attribute_index;
        gs_input_attrib_map_low = regs.gs.input_attribute_to_register_map_low;
        gs_input_attrib_map_high = regs.gs.input_attribute_to_register_map_high;
        gs_fixed_vertex_num_minus_1 = 0;
        gs_start_index = 0;
        gs_var_main_vertex_num_minus_1 = 0;
    } else {
        gs_max_input_attrib_index = 0;
        gs_input_attrib_map_low = 0;
        gs_input_attrib_map_high = 0;
        gs_fixed_vertex_num_minus_1 = regs.pipeline.gs_config.fixed_vertex_num_minus_1;
        gs_start_index = regs.pipeline.gs_config.start_index;
        gs_var_main_vertex_num_minus_1 = 0;
    }

    vs_output_total = regs.rasterizer.vs_output_total & 7u;
    vs_output_attributes.fill(0);
    for (u32 i = 0; i < vs_output_total; ++i) {
        vs_output_attributes[i] = regs.rasterizer.vs_output_attributes[i].raw;
    }

    lighting_disable = static_cast<u8>(regs.lighting.disable != 0 ? 1u : 0u);
    use_clip_planes = static_cast<u8>(use_clip_planes_ ? 1u : 0u);
    sanitize_mul = static_cast<u8>(sanitize_mul_ ? 1u : 0u);
    uses_object_shader = (is_var_prim || gs_analysis.max_prims_per_inv > 32u) ? 1u : 0u;
    gs_force_b15_false = gs_analysis.uses_b15_init ? 1u : 0u;
    gs_max_tmp_reg = static_cast<u8>(std::min<u32>(gs_analysis.max_used_tmp_reg, 15u));
    _pad1 = 0;
}

GSAnalysisResult AnalyzeMeshGeometryShader(const Pica::RegsInternal& regs,
                                           const Pica::ShaderSetup& gs_setup) {
    using GSMode = Pica::PipelineRegs::GSMode;
    using Topology = Pica::PipelineRegs::TriangleTopology;

    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::Yes) {
        return {false, 0, false, "use_gs != Yes"};
    }
    if (regs.pipeline.triangle_topology != Topology::Shader) {
        return {false, 0, false, "triangle_topology != Shader"};
    }
    if (regs.gs.shader_mode != Pica::ShaderRegs::ShaderMode::GS) {
        return {false, 0, false, "gs.shader_mode != GS"};
    }
    if (regs.pipeline.vs_outmap_total_minus_1_a != regs.pipeline.vs_outmap_total_minus_1_b) {
        return {false, 0, false, "vs_outmap_total mismatch"};
    }

    const u32 vs_output_num = regs.pipeline.vs_outmap_total_minus_1_a + 1u;
    const GSMode mode = regs.pipeline.gs_config.mode.Value();
    bool allow_input_regs = false;
    u32 valid_input_reg_mask = 0;
    u32 gs_input_start = 0;
    u32 gs_input_count = 0;
    bool check_gs_input_window = false;

    if (mode == GSMode::FixedPrimitive) {
        if (regs.pipeline.variable_primitive != 0) {
            return {false, 0, false, "FixedPrimitive expects variable_primitive == 0"};
        }
        if (regs.gs.input_to_uniform != 1) {
            return {false, 0, false, "FixedPrimitive expects input_to_uniform == 1"};
        }
        if (regs.pipeline.gs_config.stride_minus_1 + 1u != vs_output_num) {
            return {false, 0, false, "FixedPrimitive stride != vs_output_num"};
        }
        const u32 verts_per_prim = regs.pipeline.gs_config.fixed_vertex_num_minus_1 + 1u;
        const u32 start_index = regs.pipeline.gs_config.start_index;
        if (start_index + verts_per_prim * vs_output_num > 96u) {
            return {false, 0, false, "FixedPrimitive uniform window exceeds f[95]"};
        }
        gs_input_start = start_index;
        gs_input_count = verts_per_prim * vs_output_num;
        check_gs_input_window = true;
    } else if (mode == GSMode::VariablePrimitive) {
        if (regs.pipeline.variable_primitive == 0) {
            return {false, 0, false, "VariablePrimitive expects variable_primitive == 1"};
        }
        if (regs.gs.input_to_uniform != 1) {
            return {false, 0, false, "VariablePrimitive expects input_to_uniform == 1"};
        }
        gs_input_start = 0u;
        gs_input_count = 96u;
        check_gs_input_window = true;
    } else if (mode == GSMode::Point) {
        if (regs.pipeline.variable_primitive != 0) {
            return {false, 0, false, "GSMode::Point expects variable_primitive == 0"};
        }
        if (regs.gs.input_to_uniform != 0) {
            return {false, 0, false, "GSMode::Point expects input_to_uniform == 0"};
        }
        const u32 gs_input_num = regs.gs.max_input_attribute_index + 1u;
        if (gs_input_num > 16u || (gs_input_num % vs_output_num) != 0u) {
            return {false, 0, false, "GSMode::Point gs_input_num invalid"};
        }
        allow_input_regs = true;
        for (u32 attr = 0; attr < gs_input_num; ++attr) {
            valid_input_reg_mask |= (1u << regs.gs.GetRegisterForAttribute(attr));
        }
    } else {
        return {false, 0, false, "Unsupported GSMode"};
    }

    std::array<u32, 16> required_out_comp_mask{};
    const u32 vs_output_total = regs.rasterizer.vs_output_total & 7u;
    u32 packed_idx = 0;
    for (u32 reg : Common::BitSet<u32>(regs.gs.output_mask.Value() & 0xFFFFu)) {
        if (packed_idx < vs_output_total) {
            const auto& attr_map = regs.rasterizer.vs_output_attributes[packed_idx];
            u32 mask = 0;
            if (attr_map.map_x.Value() != Semantic::INVALID) {
                mask |= 0b0001u;
            }
            if (attr_map.map_y.Value() != Semantic::INVALID) {
                mask |= 0b0010u;
            }
            if (attr_map.map_z.Value() != Semantic::INVALID) {
                mask |= 0b0100u;
            }
            if (attr_map.map_w.Value() != Semantic::INVALID) {
                mask |= 0b1000u;
            }
            required_out_comp_mask[reg] = mask;
        }
        ++packed_idx;
    }

    return AnalyzeGeometryShader(gs_setup.GetProgramCode(), gs_setup.GetSwizzleData(),
                                 regs.gs.main_offset, gs_setup.uniforms.i,
                                 regs.gs.output_mask.Value() & 0xFFFFu, required_out_comp_mask,
                                 valid_input_reg_mask, allow_input_regs, gs_input_start,
                                 gs_input_count, check_gs_input_window);
}

std::string GenerateVertexShader(const ShaderSetup& setup, const PicaVSConfig& config,
                                 const ExtraVSConfig& extra, u16 const_bool_mask,
                                 u16 const_bool_values) {
    std::string out = EmitCommonVSDefs(extra.use_clip_planes);
    out += EmitVSStateAndDecompiledProgram(setup, config, extra.sanitize_mul, const_bool_mask,
                                           const_bool_values);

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
                               bool use_clip_planes, bool sanitize_mul, u16 const_bool_mask,
                               u16 const_bool_values, u32 subdiv_level) {
    const bool use_subdiv = (subdiv_level > 0u);
    std::string out = EmitCommonVSDefs(use_clip_planes);
    out += EmitVSStateAndDecompiledProgram(setup, config, sanitize_mul, const_bool_mask,
                                           const_bool_values);
    out += EmitMeshSharedDefs();
    if (use_subdiv) {
        out += EmitSubdivMeshHelpers(use_clip_planes, subdiv_level);
    }

    out += R"(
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
    load_mesh_vertex_inputs(state.reg_in, vtx_idx, stream0, stream1, stream2, stream3, stream4,
                            stream5, stream6, stream7, stream8, stream9, stream10, stream11,
                            stream12, mesh_data);
    exec_shader(state);
)";
    out += EmitPicaOutputPacking(config, use_clip_planes);
    out += "\n    return out;\n}\n";
    if (!use_subdiv) {
        out += R"(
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
    } else {
        out += R"(
[[mesh]] void mesh_main(AzaharPicaSubdivMesh out_mesh,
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
    const uint base_tri = tg_id * SUBDIV_TRIS_PER_TG;
    if (base_tri >= mesh_data.triangle_count) {
        if (tid == 0u) {
            out_mesh.set_primitive_count(0u);
        }
        return;
    }
    const uint tris_in_tg = min(SUBDIV_TRIS_PER_TG, mesh_data.triangle_count - base_tri);
    if (tid == 0u) {
        out_mesh.set_primitive_count(tris_in_tg * SUBDIV_PRIMS_PER_TRI);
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
    if (dot(v[0].normquat, v[1].normquat) < 0.0f) {
        v[1].normquat = -v[1].normquat;
    }
    if (dot(v[0].normquat, v[2].normquat) < 0.0f) {
        v[2].normquat = -v[2].normquat;
    }
    emit_subdiv_triangle(out_mesh, tid, idx, v, mesh_data.subdiv_strength, mesh_data.subdiv_flags);
}
)";
    }
    return out;
}

std::string GenerateMeshGeometryShader(const ShaderSetup& vs_setup, const ShaderSetup& gs_setup,
                                       const MetalMeshGSConfig& config) {
    using GSMode = Pica::PipelineRegs::GSMode;
    const bool use_clip_planes = config.use_clip_planes != 0;
    const bool sanitize_mul = config.sanitize_mul != 0;
    const bool is_var_prim = config.gs_variable_primitive != 0;
    const bool is_fixed_prim =
        !is_var_prim && static_cast<GSMode>(config.gs_mode) == GSMode::FixedPrimitive;
    const bool uses_object = config.uses_object_shader != 0;
    const bool use_gs_uniforms = is_fixed_prim || is_var_prim;
    const bool force_b15_false = config.gs_force_b15_false != 0;

    u32 vs_num_outputs = 0;
    const auto vs_output_map = BuildCompactOutputMap(config.vs_output_mask, vs_num_outputs);
    const u32 vs_reg_out_count = std::max<u32>({1u, vs_num_outputs, config.vs_output_num});

    u32 gs_num_outputs = 0;
    const auto gs_output_map = BuildCompactOutputMap(config.gs_output_mask, gs_num_outputs);
    const u32 gs_reg_out_count = std::max<u32>(1u, gs_num_outputs);

    const u32 verts_per_prim =
        is_fixed_prim
            ? (config.gs_fixed_vertex_num_minus_1 + 1u)
            : (is_var_prim ? 1u : ((config.gs_max_input_attrib_index + 1u) / config.vs_output_num));
    const u32 gs_input_start = is_var_prim ? 0u : config.gs_start_index;
    const u32 gs_input_count =
        is_fixed_prim ? (verts_per_prim * config.vs_output_num) : (is_var_prim ? 96u : 0u);
    const u32 gs_input_slots = uses_object ? ComputeMeshGSPayloadSlots(config)
                                           : std::max<u32>(1u, gs_input_count);
    const u32 var_main_vertex_num = config.gs_var_main_vertex_num_minus_1 + 1u;
    const u32 gs_reg_tmp_count = std::min<u32>(config.gs_max_tmp_reg, 15u) + 1u;

    std::string out = EmitCommonVSDefs(use_clip_planes);
    out += EmitPicaMathHelpers();
    out += EmitMeshSharedDefs();

    out += fmt::format(R"(
constant constexpr uint VS_OUTPUT_NUM = {}u;
constant constexpr uint VS_REG_OUT_COUNT = {}u;
constant constexpr uint GS_NUM_OUTPUTS = {}u;
constant constexpr uint GS_REG_TMP_COUNT = {}u;
constant constexpr uint GS_INPUT_START = {}u;
constant constexpr uint GS_INPUT_COUNT = {}u;
constant constexpr uint GS_INPUT_SLOTS = {}u;
constant constexpr uint VERTS_PER_PRIM = {}u;
constant constexpr uint VAR_MAIN_VERTEX_NUM = {}u;

struct VSState {{
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[VS_REG_OUT_COUNT];
    int3 address_registers;
    bool2 conditional_code;
}};
)",
                       config.vs_output_num, vs_reg_out_count, gs_reg_out_count, gs_reg_tmp_count,
                       gs_input_start, gs_input_count, gs_input_slots, verts_per_prim,
                       var_main_vertex_num);

    if (uses_object) {
        out += fmt::format(R"(
struct MeshGSPayload {{
    float4 gs_in[GS_INPUT_SLOTS];
    uint gs_slot_count;
    uint actual_prims;
    uint _pad0;
    uint _pad1;
}};
static_assert(sizeof(MeshGSPayload) == {}u, "MeshGSPayload size mismatch");

struct GSState {{
    constant VSPicaUniformData* uniforms;
    object_data const MeshGSPayload* payload;
    float4 reg_in[16];
    float4 reg_tmp[GS_REG_TMP_COUNT];
    float4 reg_out[2][GS_NUM_OUTPUTS];
    float4 emit_buffer[3][GS_NUM_OUTPUTS];
    int3 address_registers;
    bool2 conditional_code;
    uint output_bank;
    uint emit_vertex_id;
    bool emit_prim;
    bool emit_winding;
    uint prim_count;
    uint emitted_in_slice;
}};
)",
                           MeshGSPayloadLength(config));

        if (is_var_prim) {
            out += R"(
inline float4 read_gs_uniform(thread const GSState& state, uint idx) {
    if (idx < state.payload->gs_slot_count) {
        return state.payload->gs_in[idx];
    }
    return idx < 96u ? state.uniforms->f[idx] : float4(1.0f);
}

inline float4 read_gs_uniform_indexed(thread const GSState& state, uint base_idx, int offset) {
    int clamped_offset = (offset < -128 || offset > 127) ? 0 : offset;
    uint idx = uint(int(base_idx) + clamped_offset) & 0x7Fu;
    return read_gs_uniform(state, idx);
}
)";
        } else if (is_fixed_prim) {
            out += R"(
inline float4 read_gs_uniform_indexed(thread const GSState& state, uint base_idx, int offset) {
    int clamped_offset = (offset < -128 || offset > 127) ? 0 : offset;
    uint idx = uint(int(base_idx) + clamped_offset) & 0x7Fu;
    if (idx >= GS_INPUT_START && idx < GS_INPUT_START + GS_INPUT_COUNT) {
        return state.payload->gs_in[idx - GS_INPUT_START];
    }
    return idx < 96u ? state.uniforms->f[idx] : float4(1.0f);
}
)";
        }
    } else {
        out += R"(
struct GSState {
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[GS_REG_TMP_COUNT];
    float4 reg_out[2][GS_NUM_OUTPUTS];
    float4 emit_buffer[3][GS_NUM_OUTPUTS];
    float4 gs_in[GS_INPUT_SLOTS];
    int3 address_registers;
    bool2 conditional_code;
    uint output_bank;
    uint emit_vertex_id;
    bool emit_prim;
    bool emit_winding;
    uint prim_count;
};
)";
        if (is_fixed_prim) {
            out += R"(
inline float4 read_gs_uniform_indexed(thread const GSState& state, uint base_idx, int offset) {
    int clamped_offset = (offset < -128 || offset > 127) ? 0 : offset;
    uint idx = uint(int(base_idx) + clamped_offset) & 0x7Fu;
    if (idx >= GS_INPUT_START && idx < GS_INPUT_START + GS_INPUT_COUNT) {
        return state.gs_in[idx - GS_INPUT_START];
    }
    return idx < 96u ? state.uniforms->f[idx] : float4(1.0f);
}
)";
        }
    }

    std::array<Pica::RasterizerRegs::VSOutputAttributes, 7> out_attrs{};
    for (u32 i = 0; i < 7; ++i) {
        out_attrs[i].raw = config.vs_output_attributes[i];
    }
    out += "\ninline VSOut gs_pack_vertex(thread const float4* vtx_regs, "
           "constant VSUniformData& vs_data) {\n";
    out += EmitPicaOutputPackingFromSource(
        config.vs_output_total, out_attrs, use_clip_planes,
        [gs_num_outputs](u32 reg, char comp) {
            return (reg < gs_num_outputs) ? fmt::format("vtx_regs[{}].{}", reg, comp)
                                          : std::string{(comp == 'w') ? "1.0f" : "0.0f"};
        });
    out += "    return out;\n}\n";

    const std::string normquat_fixup = EmitNormquatFixupSnippet(config.lighting_disable == 0);

    if (uses_object) {
        out += R"(
inline void gs_emit_slice(thread GSState& state, AzaharPicaMesh out_mesh,
                          constant VSUniformData& vs_data, uint slice_begin, uint max_prims) {
    if (state.emit_vertex_id < 3u) {
        for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
            state.emit_buffer[state.emit_vertex_id][i] = state.reg_out[state.output_bank][i];
        }
    }
    if (state.emit_prim) {
        if (state.prim_count >= slice_begin && state.prim_count < slice_begin + 32u &&
            state.prim_count < max_prims && state.emitted_in_slice < 32u) {
            const uint i0 = state.emit_winding ? 1u : 0u;
            const uint i1 = state.emit_winding ? 0u : 1u;
            VSOut v0 = gs_pack_vertex(state.emit_buffer[i0], vs_data);
            VSOut v1 = gs_pack_vertex(state.emit_buffer[i1], vs_data);
            VSOut v2 = gs_pack_vertex(state.emit_buffer[2], vs_data);
)";
        out += normquat_fixup;
        out += R"(            const uint dst_v = state.emitted_in_slice * 3u;
            out_mesh.set_vertex(dst_v + 0u, v0);
            out_mesh.set_vertex(dst_v + 1u, v1);
            out_mesh.set_vertex(dst_v + 2u, v2);
            state.emitted_in_slice += 1u;
        }
        state.prim_count += 1u;
    }
    state.output_bank ^= 1u;
}
)";
        out += R"(
struct GSCntEmitCtx {
    uint emitted_prims;
    inline void emit_count(thread GSState& state) {
        if (state.emit_prim) {
            emitted_prims += 1u;
        }
        state.output_bank ^= 1u;
    }
};

struct GSSliceEmitCtx {
    AzaharPicaMesh out_mesh;
    constant VSUniformData* vs_data;
    uint slice_begin;
    uint max_prims;
    inline void emit_slice(thread GSState& state) {
        gs_emit_slice(state, out_mesh, *vs_data, slice_begin, max_prims);
    }
};
)";
    } else {
        out += R"(
inline void gs_emit(thread GSState& state, AzaharPicaMesh out_mesh,
                    constant VSUniformData& vs_data, uint base_out_vertex, uint max_prims) {
    if (state.emit_vertex_id < 3u) {
        for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
            state.emit_buffer[state.emit_vertex_id][i] = state.reg_out[state.output_bank][i];
        }
    }
    if (state.emit_prim) {
        if (state.prim_count < max_prims) {
            const uint i0 = state.emit_winding ? 1u : 0u;
            const uint i1 = state.emit_winding ? 0u : 1u;
            VSOut v0 = gs_pack_vertex(state.emit_buffer[i0], vs_data);
            VSOut v1 = gs_pack_vertex(state.emit_buffer[i1], vs_data);
            VSOut v2 = gs_pack_vertex(state.emit_buffer[2], vs_data);
)";
        out += normquat_fixup;
        out += R"(            const uint dst_v = base_out_vertex + state.prim_count * 3u;
            out_mesh.set_vertex(dst_v + 0u, v0);
            out_mesh.set_vertex(dst_v + 1u, v1);
            out_mesh.set_vertex(dst_v + 2u, v2);
            state.prim_count += 1u;
        }
    }
    state.output_bank ^= 1u;
}
)";
    }

    DecompileOptions vs_opts;
    vs_opts.function_prefix = "vs_";
    vs_opts.state_type = "VSState";
    vs_opts.max_outputs = 16;
    vs_opts.is_geometry_shader = false;
    vs_opts.emit_helpers = false;
    vs_opts.const_bool_mask = config.vs_const_bool_mask;
    vs_opts.const_bool_values = config.vs_const_bool_values;
    out += DecompileProgram(vs_setup.GetProgramCode(), vs_setup.GetSwizzleData(),
                            config.vs_main_offset, vs_output_map, sanitize_mul, vs_opts);

    if (uses_object) {
        DecompileOptions gs_slice_opts;
        gs_slice_opts.function_prefix = "gs_";
        gs_slice_opts.state_type = "GSState";
        gs_slice_opts.max_outputs = 16;
        gs_slice_opts.is_geometry_shader = true;
        gs_slice_opts.emit_helpers = false;
        gs_slice_opts.use_gs_input_uniforms = use_gs_uniforms;
        gs_slice_opts.gs_input_start = gs_input_start;
        gs_slice_opts.gs_input_count = gs_input_count;
        gs_slice_opts.gs_object_template = true;
        gs_slice_opts.gs_force_b15_false = force_b15_false;
        gs_slice_opts.gs_in_from_payload = use_gs_uniforms;
        gs_slice_opts.const_bool_mask = config.gs_const_bool_mask;
        gs_slice_opts.const_bool_values = config.gs_const_bool_values;
        out += DecompileProgram(gs_setup.GetProgramCode(), gs_setup.GetSwizzleData(),
                                config.gs_main_offset, gs_output_map, sanitize_mul, gs_slice_opts);
    } else {
        DecompileOptions gs_opts;
        gs_opts.function_prefix = "gs_";
        gs_opts.state_type = "GSState";
        gs_opts.max_outputs = 16;
        gs_opts.is_geometry_shader = true;
        gs_opts.emit_helpers = false;
        gs_opts.use_gs_input_uniforms = use_gs_uniforms;
        gs_opts.gs_input_start = gs_input_start;
        gs_opts.gs_input_count = gs_input_count;
        gs_opts.gs_force_b15_false = force_b15_false;
        gs_opts.const_bool_mask = config.gs_const_bool_mask;
        gs_opts.const_bool_values = config.gs_const_bool_values;
        out += DecompileProgram(gs_setup.GetProgramCode(), gs_setup.GetSwizzleData(),
                                config.gs_main_offset, gs_output_map, sanitize_mul, gs_opts);
    }

    out += fmt::format(R"(
inline void eval_vs_for_gs(uint vtx_idx,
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
                           constant VSPicaUniformData& vs_pica_data,
                           constant MeshDrawUniforms& mesh_data,
                           thread float4* out_attrs) {{
    VSState state;
    state.uniforms = &vs_pica_data;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {{
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }}
    for (uint i = 0u; i < VS_REG_OUT_COUNT; ++i) {{
        state.reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }}
    load_mesh_vertex_inputs(state.reg_in, vtx_idx, stream0, stream1, stream2, stream3, stream4,
                            stream5, stream6, stream7, stream8, stream9, stream10, stream11,
                            stream12, mesh_data);
    vs_exec_shader(state);
    for (uint i = 0u; i < VS_OUTPUT_NUM; ++i) {{
        out_attrs[i] = (i < {}u) ? state.reg_out[i] : float4(0.0f, 0.0f, 0.0f, 1.0f);
    }}
}}
)",
                       vs_num_outputs);

    auto emit_point_mapping = [&](const char* target_array, bool also_fill_reg_in) {
        std::string s;
        const u64 map64 = (static_cast<u64>(config.gs_input_attrib_map_high) << 32) |
                          static_cast<u64>(config.gs_input_attrib_map_low);
        for (u32 v = 0; v < verts_per_prim; ++v) {
            s += fmt::format(R"(
        {{
            uint src_vtx_idx = inv_idx * VERTS_PER_PRIM + {}u;
            if (mesh_data.is_indexed != 0u) {{
                src_vtx_idx = uint(indices[src_vtx_idx]) - mesh_data.base_vertex;
            }}
            float4 vs_out[VS_OUTPUT_NUM];
            eval_vs_for_gs(src_vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                           stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                           vs_pica_data, mesh_data, vs_out);
)",
                             v);
            for (u32 a = 0; a < config.vs_output_num; ++a) {
                const u32 attr_idx = v * config.vs_output_num + a;
                const u32 reg = static_cast<u32>((map64 >> (attr_idx * 4u)) & 0xFu);
                s += fmt::format("            {}[{}u] = vs_out[{}u];\n", target_array, reg, a);
                if (also_fill_reg_in) {
                    s += fmt::format("            gs_state.reg_in[{}u] = vs_out[{}u];\n", reg, a);
                }
            }
            s += "        }\n";
        }
        return s;
    };

    if (uses_object) {
        out += R"(
[[object, max_total_threadgroups_per_mesh_grid(32)]]
void object_main(object_data MeshGSPayload& payload [[payload]],
                 mesh_grid_properties mesh_grid,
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
                 constant VSPicaUniformData& vs_pica_data [[buffer(17)]],
                 constant MeshDrawUniforms& mesh_data [[buffer(18)]],
                 constant const ushort* indices [[buffer(19)]],
                 constant VSPicaUniformData& gs_pica_data [[buffer(20)]],
                 constant const VarPrimDesc* var_descs [[buffer(21)]]) {
    const uint inv_idx = tg_id;
    if (inv_idx >= mesh_data.triangle_count) {
        mesh_grid.set_threadgroups_per_grid(uint3(0u, 1u, 1u));
        return;
    }

    GSState gs_state;
    gs_state.uniforms = &gs_pica_data;
    gs_state.address_registers = int3(0);
    gs_state.conditional_code = bool2(false);
    gs_state.output_bank = 0u;
    gs_state.emit_vertex_id = 0u;
    gs_state.emit_prim = false;
    gs_state.emit_winding = false;
    gs_state.prim_count = 0u;
    gs_state.emitted_in_slice = 0u;
    for (uint i = 0u; i < 16u; ++i) {
        gs_state.reg_in[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < GS_REG_TMP_COUNT; ++i) {
        gs_state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint b = 0u; b < 2u; ++b) {
        for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
            gs_state.reg_out[b][i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
    }
    for (uint b = 0u; b < 3u; ++b) {
        for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
            gs_state.emit_buffer[b][i] = float4(0.0f);
        }
    }
    for (uint i = 0u; i < GS_INPUT_SLOTS; ++i) {
        payload.gs_in[i] = float4(0.0f);
    }
    payload.gs_slot_count = 0u;
    payload.actual_prims = 0u;
    payload._pad0 = 0u;
    payload._pad1 = 0u;
)";
        if (is_var_prim) {
            out += R"(
    const VarPrimDesc desc = var_descs[inv_idx];
    payload.gs_in[0] = float4(float(desc.vertex_count));
    uint slot = 1u;
    for (uint v = 0u; v < desc.vertex_count; ++v) {
        const uint src_vtx_idx =
            uint(indices[desc.first_vertex_offset + v]) - mesh_data.base_vertex;
        float4 vs_out[VS_OUTPUT_NUM];
        eval_vs_for_gs(src_vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                       stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                       vs_pica_data, mesh_data, vs_out);
        if (v < VAR_MAIN_VERTEX_NUM) {
            for (uint a = 0u; a < VS_OUTPUT_NUM && slot < 96u; ++a) {
                payload.gs_in[slot++] = vs_out[a];
            }
        } else if (slot < 96u) {
            payload.gs_in[slot++] = vs_out[0];
        }
    }
    payload.gs_slot_count = slot;
    (void)inv_idx;
)";
        } else if (is_fixed_prim) {
            out += R"(
    for (uint v = 0u; v < VERTS_PER_PRIM; ++v) {
        uint src_vtx_idx = inv_idx * VERTS_PER_PRIM + v;
        if (mesh_data.is_indexed != 0u) {
            src_vtx_idx = uint(indices[src_vtx_idx]) - mesh_data.base_vertex;
        }
        float4 vs_out[VS_OUTPUT_NUM];
        eval_vs_for_gs(src_vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                       stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                       vs_pica_data, mesh_data, vs_out);
        for (uint a = 0u; a < VS_OUTPUT_NUM; ++a) {
            payload.gs_in[v * VS_OUTPUT_NUM + a] = vs_out[a];
        }
    }
    payload.gs_slot_count = GS_INPUT_COUNT;
    (void)var_descs;
)";
        } else {
            out += "    (void)var_descs;\n";
            out += emit_point_mapping("payload.gs_in", true);
        }

    out += R"(
    gs_state.payload = &payload;
    GSCntEmitCtx cnt_ctx{0u};
    gs_exec_shader<true>(gs_state, cnt_ctx);
    const uint clamped_prims = min(cnt_ctx.emitted_prims, mesh_data.gs_max_prims_per_inv);
    payload.actual_prims = clamped_prims;
    const uint mesh_tgs = min((clamped_prims + 31u) / 32u, 32u);
    mesh_grid.set_threadgroups_per_grid(uint3(mesh_tgs, 1u, 1u));
}

[[mesh]] void mesh_main(AzaharPicaMesh out_mesh,
                        object_data const MeshGSPayload& payload [[payload]],
                        uint tid [[thread_position_in_threadgroup]],
                        uint mesh_tg_id [[threadgroup_position_in_grid]],
                        constant VSUniformData& vs_data [[buffer(16)]],
                        constant MeshDrawUniforms& mesh_data [[buffer(18)]],
                        constant VSPicaUniformData& gs_pica_data [[buffer(20)]]) {
    (void)mesh_data;
    const uint slice_begin = mesh_tg_id * 32u;
    uint local_emitted = 0u;
    if (tid == 0u && slice_begin < payload.actual_prims) {
        GSState gs_state;
        gs_state.uniforms = &gs_pica_data;
        gs_state.payload = &payload;
        gs_state.address_registers = int3(0);
        gs_state.conditional_code = bool2(false);
        gs_state.output_bank = 0u;
        gs_state.emit_vertex_id = 0u;
        gs_state.emit_prim = false;
        gs_state.emit_winding = false;
        gs_state.prim_count = 0u;
        gs_state.emitted_in_slice = 0u;
        for (uint i = 0u; i < 16u; ++i) {
            gs_state.reg_in[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        for (uint i = 0u; i < GS_REG_TMP_COUNT; ++i) {
            gs_state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        for (uint b = 0u; b < 2u; ++b) {
            for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
                gs_state.reg_out[b][i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            }
        }
        for (uint b = 0u; b < 3u; ++b) {
            for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
                gs_state.emit_buffer[b][i] = float4(0.0f);
            }
        }
)";
        if (!is_fixed_prim && !is_var_prim) {
            out += R"(        for (uint i = 0u; i < 16u; ++i) {
            gs_state.reg_in[i] = payload.gs_in[i];
        }
)";
        }
        out += R"(
        GSSliceEmitCtx slice_ctx{out_mesh, &vs_data, slice_begin, payload.actual_prims};
        gs_exec_shader<false>(gs_state, slice_ctx);
        local_emitted = gs_state.emitted_in_slice;
    }
    const uint emitted = simd_broadcast_first(local_emitted);
    if (tid == 0u) {
        out_mesh.set_primitive_count(emitted);
    }
    simdgroup_barrier(mem_flags::mem_none);
    if (tid < emitted) {
        const uint src_v = tid * 3u;
        out_mesh.set_index(src_v + 0u, src_v + 0u);
        out_mesh.set_index(src_v + 1u, src_v + 1u);
        out_mesh.set_index(src_v + 2u, src_v + 2u);
    }
}
)";
        return out;
    }

    out += R"(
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
                        constant const ushort* indices [[buffer(19)]],
                        constant VSPicaUniformData& gs_pica_data [[buffer(20)]]) {
    const uint inv_per_tg = mesh_data.gs_invocations_per_tg;
    const uint max_prims = mesh_data.gs_max_prims_per_inv;
    const uint inv_idx = tg_id * inv_per_tg + tid;
    uint local_prim_count = 0u;
    if (tid < inv_per_tg && inv_idx < mesh_data.triangle_count) {
        GSState gs_state;
        gs_state.uniforms = &gs_pica_data;
        gs_state.address_registers = int3(0);
        gs_state.conditional_code = bool2(false);
        gs_state.output_bank = 0u;
        gs_state.emit_vertex_id = 0u;
        gs_state.emit_prim = false;
        gs_state.emit_winding = false;
        gs_state.prim_count = 0u;
        for (uint i = 0u; i < 16u; ++i) {
            gs_state.reg_in[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        for (uint i = 0u; i < GS_REG_TMP_COUNT; ++i) {
            gs_state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
        }
        for (uint b = 0u; b < 2u; ++b) {
            for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
                gs_state.reg_out[b][i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
            }
        }
        for (uint b = 0u; b < 3u; ++b) {
            for (uint i = 0u; i < GS_NUM_OUTPUTS; ++i) {
                gs_state.emit_buffer[b][i] = float4(0.0f);
            }
        }
)";

    if (is_fixed_prim) {
        out += R"(
        for (uint v = 0u; v < VERTS_PER_PRIM; ++v) {
            uint src_vtx_idx = inv_idx * VERTS_PER_PRIM + v;
            if (mesh_data.is_indexed != 0u) {
                src_vtx_idx = uint(indices[src_vtx_idx]) - mesh_data.base_vertex;
            }
            float4 vs_out[VS_OUTPUT_NUM];
            eval_vs_for_gs(src_vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                           stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                           vs_pica_data, mesh_data, vs_out);
            for (uint a = 0u; a < VS_OUTPUT_NUM; ++a) {
                gs_state.gs_in[v * VS_OUTPUT_NUM + a] = vs_out[a];
            }
        }
)";
    } else {
        out += emit_point_mapping("gs_state.reg_in", false);
    }

    out += R"(
        gs_exec_shader(gs_state, out_mesh, vs_data, tid * max_prims * 3u, max_prims);
        local_prim_count = gs_state.prim_count;
    }
    const uint prim_offset = simd_prefix_exclusive_sum(local_prim_count);
    const uint total_prims = simd_sum(local_prim_count);
    if (tid == 0u) {
        out_mesh.set_primitive_count(total_prims);
    }
    simdgroup_barrier(mem_flags::mem_none);
    for (uint p = 0u; p < local_prim_count; ++p) {
        const uint dst_tri = prim_offset + p;
        const uint src_v = (tid * max_prims + p) * 3u;
        out_mesh.set_index(dst_tri * 3u + 0u, src_v + 0u);
        out_mesh.set_index(dst_tri * 3u + 1u, src_v + 1u);
        out_mesh.set_index(dst_tri * 3u + 2u, src_v + 2u);
    }
}
)";
    return out;
}

std::string GenerateUberVertexShader(bool use_clip_planes) {
    std::string out = EmitUberVSInterpreterDefs(use_clip_planes);
    out += R"(
vertex VSOut vertex_main(uint vid [[vertex_id]],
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
                         constant UberVSUniforms& uber [[buffer(20)]],
                         constant const uint* bytecode_buf [[buffer(21)]]) {
    const uint vtx_idx = (vid >= mesh_data.base_vertex) ? (vid - mesh_data.base_vertex) : 0u;
    return eval_uber_pica_vertex(vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5,
                                 stream6, stream7, stream8, stream9, stream10, stream11, stream12,
                                 vs_data, vs_pica_data, mesh_data, uber, bytecode_buf);
}
)";
    return out;
}

std::string GenerateUberMeshShader(bool use_clip_planes, u32 subdiv_level) {
    const bool use_subdiv = (subdiv_level > 0u);
    std::string out = EmitUberVSInterpreterDefs(use_clip_planes);
    if (use_subdiv) {
        out += EmitSubdivMeshHelpers(use_clip_planes, subdiv_level);
        out += R"(
[[mesh]] void mesh_main(AzaharPicaSubdivMesh out_mesh,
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
                        constant const ushort* indices [[buffer(19)]],
                        constant UberVSUniforms& uber [[buffer(20)]],
                        constant const uint* bytecode_buf [[buffer(21)]]) {
    const uint base_tri = tg_id * SUBDIV_TRIS_PER_TG;
    if (base_tri >= mesh_data.triangle_count) {
        if (tid == 0u) {
            out_mesh.set_primitive_count(0u);
        }
        return;
    }
    const uint tris_in_tg = min(SUBDIV_TRIS_PER_TG, mesh_data.triangle_count - base_tri);
    if (tid == 0u) {
        out_mesh.set_primitive_count(tris_in_tg * SUBDIV_PRIMS_PER_TRI);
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
        v[k] = eval_uber_pica_vertex(idx[k], stream0, stream1, stream2, stream3, stream4, stream5,
                                     stream6, stream7, stream8, stream9, stream10, stream11,
                                     stream12, vs_data, vs_pica_data, mesh_data, uber, bytecode_buf);
    }
    if (dot(v[0].normquat, v[1].normquat) < 0.0f) {
        v[1].normquat = -v[1].normquat;
    }
    if (dot(v[0].normquat, v[2].normquat) < 0.0f) {
        v[2].normquat = -v[2].normquat;
    }
    emit_subdiv_triangle(out_mesh, tid, idx, v, mesh_data.subdiv_strength, mesh_data.subdiv_flags);
}
)";
        return out;
    }
    out += R"(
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
                        constant const ushort* indices [[buffer(19)]],
                        constant UberVSUniforms& uber [[buffer(20)]],
                        constant const uint* bytecode_buf [[buffer(21)]]) {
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
        v[k] = eval_uber_pica_vertex(idx[k], stream0, stream1, stream2, stream3, stream4, stream5,
                                     stream6, stream7, stream8, stream9, stream10, stream11,
                                     stream12, vs_data, vs_pica_data, mesh_data, uber, bytecode_buf);
    }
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

std::string GenerateMotionVectorShader(bool use_clip_planes, bool use_frag_depth) {
    std::string out = EmitUberVSInterpreterDefs(use_clip_planes);
    out += R"(
struct MVDrawParams {
    float2 vp_size;
    float2 rt_size;
    uint has_prev;
    uint is_static;
    uint pad0;
    uint pad1;
};

struct MVFragParams {
    float depth_scale;
    float depth_offset;
    uint depth_w_buffering;
    uint pad0;
};

struct MVVertexOut {
    float4 position [[position]];
    float4 curr_clip [[user(curr_clip)]];
    float4 prev_clip [[user(prev_clip)]];
    float2 uv_scale [[user(uv_scale)]];
    uint has_prev [[user(has_prev)]] [[flat]];
    uint is_static [[user(is_static)]] [[flat]];
)";
    if (use_clip_planes) {
        out += "    float clip_distance [[clip_distance]] [2];\n";
    }
    out += R"(};

struct MVFragIn {
    float4 position [[position]];
    float4 curr_clip [[user(curr_clip)]];
    float4 prev_clip [[user(prev_clip)]];
    float2 uv_scale [[user(uv_scale)]];
    uint has_prev [[user(has_prev)]] [[flat]];
    uint is_static [[user(is_static)]] [[flat]];
};

vertex MVVertexOut mv_vertex_main(uint vid [[vertex_id]],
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
                                  constant UberVSUniforms& uber [[buffer(20)]],
                                  constant const uint* bytecode_buf [[buffer(21)]],
                                  constant VSPicaUniformData& prev_vs_pica_data [[buffer(22)]],
                                  constant MVDrawParams& mv_params [[buffer(23)]]) {
    const uint vtx_idx = (vid >= mesh_data.base_vertex) ? (vid - mesh_data.base_vertex) : 0u;
    const VSOut curr = eval_uber_pica_vertex(
        vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5, stream6, stream7, stream8,
        stream9, stream10, stream11, stream12, vs_data, vs_pica_data, mesh_data, uber,
        bytecode_buf);
    float4 prev_pos = curr.position;
    if (mv_params.has_prev != 0u && mv_params.is_static == 0u) {
        const VSOut prev = eval_uber_pica_vertex(
            vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5, stream6, stream7,
            stream8, stream9, stream10, stream11, stream12, vs_data, prev_vs_pica_data, mesh_data,
            uber, bytecode_buf);
        prev_pos = prev.position;
    }
    MVVertexOut out;
    out.position = curr.position;
    out.curr_clip = curr.position;
    out.prev_clip = prev_pos;
    out.uv_scale = mv_params.vp_size / max(mv_params.rt_size, float2(1.0f));
    out.has_prev = mv_params.has_prev;
    out.is_static = mv_params.is_static;
)";
    if (use_clip_planes) {
        out += R"(    out.clip_distance[0] = curr.clip_distance[0];
    out.clip_distance[1] = curr.clip_distance[1];
)";
    }
    out += "    return out;\n}\n\n";
    if (use_frag_depth) {
        out += R"(struct MVFragOut {
    half4 color [[color(0)]];
    float depth [[depth(any)]];
};

static inline half4 compute_mv_color(MVFragIn in) {
    if (in.has_prev == 0u) {
        return half4(0.0h, 0.0h, 0.0h, 0.0h);
    }
    if (in.is_static != 0u) {
        return half4(0.0h, 0.0h, 1.0h, 1.0h);
    }
    if (in.curr_clip.w <= 1e-5f || in.prev_clip.w <= 1e-5f) {
        return half4(0.0h, 0.0h, 0.0h, 0.0h);
    }
    const float2 c_ndc = in.curr_clip.xy / in.curr_clip.w;
    const float2 p_ndc = in.prev_clip.xy / in.prev_clip.w;
    const float2 mv_uv = (p_ndc - c_ndc) * float2(0.5f, -0.5f) * in.uv_scale;
    if (!all(isfinite(mv_uv)) || length(mv_uv) > 0.25f) {
        return half4(0.0h, 0.0h, 0.0h, 0.0h);
    }
    return half4(half(mv_uv.x), half(mv_uv.y), 1.0h, 0.0h);
}

fragment MVFragOut mv_fragment_main(MVFragIn in [[stage_in]],
                                    constant MVFragParams& mv_fs [[buffer(0)]]) {
    MVFragOut out;
    out.color = compute_mv_color(in);
    const float z_over_w = -in.position.z;
    float depth = fma(z_over_w, mv_fs.depth_scale, mv_fs.depth_offset);
    if (mv_fs.depth_w_buffering != 0u) {
        depth *= (1.0f / in.position.w);
    }
    out.depth = saturate(depth);
    return out;
}
)";
    } else {
        out += R"(fragment half4 mv_fragment_main(MVFragIn in [[stage_in]]) {
    if (in.has_prev == 0u) {
        return half4(0.0h, 0.0h, 0.0h, 0.0h);
    }
    if (in.is_static != 0u) {
        return half4(0.0h, 0.0h, 1.0h, 1.0h);
    }
    if (in.curr_clip.w <= 1e-5f || in.prev_clip.w <= 1e-5f) {
        return half4(0.0h, 0.0h, 0.0h, 0.0h);
    }
    const float2 c_ndc = in.curr_clip.xy / in.curr_clip.w;
    const float2 p_ndc = in.prev_clip.xy / in.prev_clip.w;
    const float2 mv_uv = (p_ndc - c_ndc) * float2(0.5f, -0.5f) * in.uv_scale;
    if (!all(isfinite(mv_uv)) || length(mv_uv) > 0.25f) {
        return half4(0.0h, 0.0h, 0.0h, 0.0h);
    }
    return half4(half(mv_uv.x), half(mv_uv.y), 1.0h, 0.0h);
}
)";
    }
    return out;
}

std::string GenerateShadowMapShader(bool alpha_test) {
    std::string out = EmitUberVSInterpreterDefs(false);
    out += R"(
struct ShadowDrawParams {
    float4 light_right; // .w = texel-snapped light-space center offset X
    float4 light_up;    // .w = texel-snapped light-space center offset Y
    float4 light_fwd;   // .w = light-space center offset Z
    float2 tan_half_fov;
    float far_near_ratio;
    float center_z;
    float inv_half_extent;
    float depth_half;
    float inv_depth_span;
    float depth_scale;
    float depth_offset;
    float sky_threshold;
    uint is_landscape;
    uint use_hw_depth;
    uint depth_w_buffering;
    float inv_near;
    uint has_proj;
    uint probe_enabled;
};

struct ShadowProjSample {
    float4 clip;
    float4 view_d;
};

struct ShadowProjProbe {
    atomic_uint count;
    uint pad0;
    uint pad1;
    uint pad2;
    ShadowProjSample samples[64];
};

struct ShadowAlphaParams {
    uint func;
    int ref;
    uint flags; // bit 0 = projection2d, bit 1 = unflipped_etc2
    uint alpha_scale;
};
)";
    if (!alpha_test) {
        out += R"(
struct ShadowVertOut {
    float4 position [[position]];
};

vertex ShadowVertOut shadow_vertex_main(uint vid [[vertex_id]],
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
                                        constant UberVSUniforms& uber [[buffer(20)]],
                                        constant const uint* bytecode_buf [[buffer(21)]],
                                        constant ShadowDrawParams& sp [[buffer(22)]],
                                        device ShadowProjProbe* proj_probe [[buffer(23)]]) {
    const uint vtx_idx = (vid >= mesh_data.base_vertex) ? (vid - mesh_data.base_vertex) : 0u;
    const VSOut curr = eval_uber_pica_vertex(
        vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5, stream6, stream7, stream8,
        stream9, stream10, stream11, stream12, vs_data, vs_pica_data, mesh_data, uber,
        bytecode_buf);
    ShadowVertOut out;
    out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    if (!all(isfinite(curr.position))) {
        return out;
    }
    const bool w_pos = curr.position.w > 0.1f;
    float pica_d = 0.0f;
    float2 fb_ndc = float2(0.0f);
    if (w_pos) {
        const float inv_w = 1.0f / curr.position.w;
        fb_ndc = curr.position.xy * inv_w;
        if (sp.use_hw_depth != 0u) {
            pica_d = saturate(curr.position.z * inv_w);
        } else {
            const float z_over_w = -curr.position.z * inv_w;
            pica_d = fma(z_over_w, sp.depth_scale, sp.depth_offset);
            if (sp.depth_w_buffering != 0u) {
                pica_d *= inv_w;
            }
            pica_d = saturate(pica_d);
        }
        if (sp.probe_enabled != 0u && sp.depth_w_buffering == 0u && (vid & 15u) == 0u &&
            curr.position.w > 1.5f && pica_d > 0.02f && pica_d < 0.998f &&
            all(isfinite(curr.view))) {
            const uint slot = atomic_fetch_add_explicit(&proj_probe->count, 1u,
                                                        memory_order_relaxed);
            if (slot < 64u) {
                proj_probe->samples[slot].clip = curr.position;
                proj_probe->samples[slot].view_d = float4(curr.view, pica_d);
            }
        }
        // Exclude cleared sky/far-plane domes and near HUD quads from casting scene shadows.
        if ((sp.has_proj == 0u || sp.depth_w_buffering != 0u) &&
            (pica_d >= sp.sky_threshold || pica_d <= 0.002f)) {
            return out;
        }
    }
    float3 p_view;
    if (sp.has_proj != 0u && sp.depth_w_buffering == 0u) {
        const float vx = (sp.is_landscape != 0u ? curr.position.y : curr.position.x) *
                         sp.tan_half_fov.x * sp.inv_near;
        const float vy = (sp.is_landscape != 0u ? curr.position.x : curr.position.y) *
                         sp.tan_half_fov.y * sp.inv_near;
        const float vz = curr.position.w * sp.inv_near;
        p_view = float3(vx, vy, vz);
    } else {
        if (!w_pos) {
            return out;
        }
        const float k = max(sp.far_near_ratio, 1.01f);
        const float z_lin = (sp.depth_w_buffering != 0u)
                                ? pica_d
                                : (pica_d / max(k - pica_d * (k - 1.0f), 1e-5f));
        const float z_eye = 1.0f + z_lin * (k - 1.0f);
        const float2 screen_ndc =
            (sp.is_landscape != 0u) ? float2(fb_ndc.y, fb_ndc.x) : fb_ndc;
        p_view = float3(screen_ndc * sp.tan_half_fov * z_eye, z_eye);
    }
    const float lx = (dot(p_view, sp.light_right.xyz) - sp.light_right.w) * sp.inv_half_extent;
    const float ly = (dot(p_view, sp.light_up.xyz) - sp.light_up.w) * sp.inv_half_extent;
    const float lz = (dot(p_view, sp.light_fwd.xyz) - sp.light_fwd.w + sp.depth_half) * sp.inv_depth_span;
    out.position = float4(lx, ly, lz, 1.0f);
    return out;
}
)";
        return out;
    }
    out += R"(
struct ShadowAlphaVertOut {
    float4 position [[position]];
    float2 texcoord0 [[user(texcoord0)]];
    float texcoord0_w [[user(texcoord0_w)]];
};

vertex ShadowAlphaVertOut shadow_alpha_vertex_main(uint vid [[vertex_id]],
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
                                                   constant UberVSUniforms& uber [[buffer(20)]],
                                                   constant const uint* bytecode_buf [[buffer(21)]],
                                                   constant ShadowDrawParams& sp [[buffer(22)]],
                                                   device ShadowProjProbe* proj_probe [[buffer(23)]]) {
    const uint vtx_idx = (vid >= mesh_data.base_vertex) ? (vid - mesh_data.base_vertex) : 0u;
    const VSOut curr = eval_uber_pica_vertex(
        vtx_idx, stream0, stream1, stream2, stream3, stream4, stream5, stream6, stream7, stream8,
        stream9, stream10, stream11, stream12, vs_data, vs_pica_data, mesh_data, uber,
        bytecode_buf);
    ShadowAlphaVertOut out;
    out.position = float4(2.0f, 2.0f, 2.0f, 1.0f);
    out.texcoord0 = curr.texcoord0;
    out.texcoord0_w = curr.texcoord0_w;
    if (!all(isfinite(curr.position))) {
        return out;
    }
    const bool w_pos = curr.position.w > 0.1f;
    float pica_d = 0.0f;
    float2 fb_ndc = float2(0.0f);
    if (w_pos) {
        const float inv_w = 1.0f / curr.position.w;
        fb_ndc = curr.position.xy * inv_w;
        if (sp.use_hw_depth != 0u) {
            pica_d = saturate(curr.position.z * inv_w);
        } else {
            const float z_over_w = -curr.position.z * inv_w;
            pica_d = fma(z_over_w, sp.depth_scale, sp.depth_offset);
            if (sp.depth_w_buffering != 0u) {
                pica_d *= inv_w;
            }
            pica_d = saturate(pica_d);
        }
        if (sp.probe_enabled != 0u && sp.depth_w_buffering == 0u && (vid & 15u) == 0u &&
            curr.position.w > 1.5f && pica_d > 0.02f && pica_d < 0.998f &&
            all(isfinite(curr.view))) {
            const uint slot = atomic_fetch_add_explicit(&proj_probe->count, 1u,
                                                        memory_order_relaxed);
            if (slot < 64u) {
                proj_probe->samples[slot].clip = curr.position;
                proj_probe->samples[slot].view_d = float4(curr.view, pica_d);
            }
        }
        if ((sp.has_proj == 0u || sp.depth_w_buffering != 0u) &&
            (pica_d >= sp.sky_threshold || pica_d <= 0.002f)) {
            return out;
        }
    }
    float3 p_view;
    if (sp.has_proj != 0u && sp.depth_w_buffering == 0u) {
        const float vx = (sp.is_landscape != 0u ? curr.position.y : curr.position.x) *
                         sp.tan_half_fov.x * sp.inv_near;
        const float vy = (sp.is_landscape != 0u ? curr.position.x : curr.position.y) *
                         sp.tan_half_fov.y * sp.inv_near;
        const float vz = curr.position.w * sp.inv_near;
        p_view = float3(vx, vy, vz);
    } else {
        if (!w_pos) {
            return out;
        }
        const float k = max(sp.far_near_ratio, 1.01f);
        const float z_lin = (sp.depth_w_buffering != 0u)
                                ? pica_d
                                : (pica_d / max(k - pica_d * (k - 1.0f), 1e-5f));
        const float z_eye = 1.0f + z_lin * (k - 1.0f);
        const float2 screen_ndc =
            (sp.is_landscape != 0u) ? float2(fb_ndc.y, fb_ndc.x) : fb_ndc;
        p_view = float3(screen_ndc * sp.tan_half_fov * z_eye, z_eye);
    }
    const float lx = (dot(p_view, sp.light_right.xyz) - sp.light_right.w) * sp.inv_half_extent;
    const float ly = (dot(p_view, sp.light_up.xyz) - sp.light_up.w) * sp.inv_half_extent;
    const float lz = (dot(p_view, sp.light_fwd.xyz) - sp.light_fwd.w + sp.depth_half) * sp.inv_depth_span;
    out.position = float4(lx, ly, lz, 1.0f);
    return out;
}

fragment void shadow_alpha_fragment_main(ShadowAlphaVertOut in [[stage_in]],
                                         texture2d<float, access::sample> tex0 [[texture(0)]],
                                         sampler samp0 [[sampler(0)]],
                                         constant ShadowAlphaParams& ap [[buffer(0)]]) {
    float2 uv = in.texcoord0;
    if ((ap.flags & 1u) != 0u && abs(in.texcoord0_w) > 1e-5f) {
        uv /= in.texcoord0_w;
    }
    if ((ap.flags & 2u) != 0u) {
        uv.y = 1.0f - uv.y;
    }
    const float a = tex0.sample(samp0, uv).a * float(max(ap.alpha_scale, 1u));
    const int alpha_int = int(round(saturate(a) * 255.0f));
    bool pass = true;
    switch (ap.func) {
    case 0u: pass = false; break;
    case 1u: pass = true; break;
    case 2u: pass = (alpha_int == ap.ref); break;
    case 3u: pass = (alpha_int != ap.ref); break;
    case 4u: pass = (alpha_int < ap.ref); break;
    case 5u: pass = (alpha_int <= ap.ref); break;
    case 6u: pass = (alpha_int > ap.ref); break;
    case 7u: pass = (alpha_int >= ap.ref); break;
    default: break;
    }
    if (!pass) {
        discard_fragment();
    }
}
)";
    return out;
}

} // namespace Pica::Shader::Generator::MSL
