// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <string>
#include <fmt/format.h>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_lighting.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/pica/regs_texturing.h"
#include "video_core/shader/generator/msl_fs_shader_gen.h"

namespace Pica::Shader::Generator::MSL {

namespace {

using TevStageConfig = Pica::TexturingRegs::TevStageConfig;

class MSLFragmentGenerator {
public:
    MSLFragmentGenerator(const FSConfig& config_, const MetalBlendConfig& blend_,
                         const Profile& profile_)
        : config(config_), blend(blend_), profile(profile_) {}

    std::string Generate() {
        std::string out;
        EmitHeader(out);
        EmitStructs(out);
        EmitHelpers(out);
        EmitMain(out);
        return out;
    }

private:
    bool NeedsFramebufferFetchInput() const {
        if (config.framebuffer.shadow_rendering || !blend.has_color_attachment) {
            return false;
        }
        return blend.NeedsDstColorFetch();
    }

    bool HasFragmentStructOutput() const {
        if (config.framebuffer.shadow_rendering) {
            return false;
        }
        return blend.has_color_attachment || blend.has_depth_attachment;
    }

    void EmitHeader(std::string& out) const {
        out += "#include <metal_stdlib>\n";
        out += "using namespace metal;\n\n";
    }

    void EmitStructs(std::string& out) const {
        // Exact layout matching shader_uniforms.h (`sizeof(LightSrc) == 112`, `sizeof(FSUniformData) == 0x580`)
        out += R"(
struct LightSrc {
    float3 specular_0;
    float3 specular_1;
    float3 diffuse;
    float3 ambient;
    float3 position;
    packed_float3 spot_direction;
    float dist_atten_bias;
    float dist_atten_scale;
    int spot_atten_enable;
};

struct FSUniformData {
    int framebuffer_scale;
    int alphatest_ref;
    float depth_scale;
    float depth_offset;
    float shadow_bias_constant;
    float shadow_bias_linear;
    int scissor_x1;
    int scissor_y1;
    int scissor_x2;
    int scissor_y2;
    int fog_lut_offset;
    int proctex_noise_lut_offset;
    int proctex_color_map_offset;
    int proctex_alpha_map_offset;
    int proctex_lut_offset;
    int proctex_diff_lut_offset;
    float proctex_bias;
    int shadow_texture_bias;
    int4 lighting_lut_offset[6];
    float3 fog_color;
    float2 proctex_noise_f;
    float2 proctex_noise_a;
    float2 proctex_noise_p;
    float3 lighting_global_ambient;
    LightSrc light_src[8];
    float4 const_color[6];
    float4 tev_combiner_buffer_color;
    float3 tex_lod_bias;
    float4 tex_border_color[3];
    float4 blend_color;
    float4 lighting_lut_scale[2];
    float4 tev_scale[3];
};

struct FSIn {
    float4 position [[position]];
    float4 primary_color [[user(color)]];
    float2 texcoord0 [[user(texcoord0)]];
    float2 texcoord1 [[user(texcoord1)]];
    float2 texcoord2 [[user(texcoord2)]];
    float texcoord0_w [[user(texcoord0_w)]];
    float4 normquat [[user(normquat)]];
    float3 view [[user(view)]];
};

)";
        if (HasFragmentStructOutput()) {
            out += "\nstruct FSOut {\n";
            if (blend.has_color_attachment) {
                out += "    float4 color [[color(0)]];\n";
            }
            if (blend.has_depth_attachment) {
                out += "    float depth [[depth(any)]];\n";
            }
            out += "};\n\n";
        } else {
            out += "\n";
        }
    }

    void EmitHelpers(std::string& out) const {
        out += R"(
inline float3 safe_normalize3(float3 v) {
    const float len2 = dot(v, v);
    return (len2 > 0.0f) ? (v * rsqrt(len2)) : float3(0.0f);
}

inline float4 safe_normalize4(float4 v) {
    const float len2 = dot(v, v);
    return (len2 > 0.0f) ? (v * rsqrt(len2)) : float4(0.0f);
}

inline float3 quaternion_rotate(float4 q, float3 v) {
    return v + 2.0f * cross(q.xyz, cross(q.xyz, v) + q.w * v);
}

inline float byteround_f(float x) {
    return round(x * 255.0f) * (1.0f / 255.0f);
}

inline float3 byteround3(float3 x) {
    return round(x * 255.0f) * (1.0f / 255.0f);
}

inline float lookup_lighting_lut(constant FSUniformData& fs_data,
                                 constant float2* lut_lf,
                                 uint lut_index,
                                 int index,
                                 float delta) {
    const int offset = fs_data.lighting_lut_offset[lut_index >> 2u][lut_index & 3u];
    const float2 entry = lut_lf[offset + index];
    return fma(entry.y, delta, entry.x);
}

inline float lookup_lighting_lut_unsigned(constant FSUniformData& fs_data,
                                          constant float2* lut_lf,
                                          uint lut_index,
                                          float pos) {
    const float pos_scaled = pos * 256.0f;
    const int index = int(clamp(floor(pos_scaled), 0.0f, 255.0f));
    const float delta = fma(pos, 256.0f, -float(index));
    return lookup_lighting_lut(fs_data, lut_lf, lut_index, index, delta);
}

inline float lookup_lighting_lut_signed(constant FSUniformData& fs_data,
                                        constant float2* lut_lf,
                                        uint lut_index,
                                        float pos) {
    const int index = int(clamp(floor(pos * 128.0f), -128.0f, 127.0f));
    const float delta = fma(pos, 128.0f, -float(index));
    const int signed_index = index + ((index < 0) ? 256 : 0);
    return lookup_lighting_lut(fs_data, lut_lf, lut_index, signed_index, delta);
}

inline float compare_shadow(uint pixel, uint z) {
    const uint pixel_d24 = pixel >> 8u;
    const float pixel_s8 = float(pixel & 0xFFu) * (1.0f / 255.0f);
    return (pixel_d24 <= z) ? 0.0f : pixel_s8;
}

inline float sample_shadow_2d(texture2d<uint> tex, float2 uv, uint z) {
    const float2 tex_size = float2(tex.get_width(), tex.get_height());
    if (tex_size.x <= 0.0f || tex_size.y <= 0.0f) {
        return 1.0f;
    }
    const float2 coord = fma(uv, tex_size, -0.5f);
    const float2 f = fract(coord);
    const int2 base = int2(floor(coord));
    const int2 max_coord = int2(tex_size) - 1;
    const int2 c00 = clamp(base, int2(0), max_coord);
    const int2 c10 = clamp(base + int2(1, 0), int2(0), max_coord);
    const int2 c01 = clamp(base + int2(0, 1), int2(0), max_coord);
    const int2 c11 = clamp(base + int2(1, 1), int2(0), max_coord);
    const float s00 = compare_shadow(tex.read(uint2(c00)).x, z);
    const float s10 = compare_shadow(tex.read(uint2(c10)).x, z);
    const float s01 = compare_shadow(tex.read(uint2(c01)).x, z);
    const float s11 = compare_shadow(tex.read(uint2(c11)).x, z);
    return mix(mix(s00, s10, f.x), mix(s01, s11, f.x), f.y);
}
)";

        if (config.proctex.enable) {
            EmitProcTexHelpers(out);
        }
    }

    void EmitProcTexHelpers(std::string& out) const {
        out += R"(
inline float proctex_lookup_lut(constant float2* lut_rg, int offset, float coord) {
    const float scaled = coord * 128.0f;
    const float index_i = clamp(floor(scaled), 0.0f, 127.0f);
    const float index_f = scaled - index_i;
    const int p = int(index_i) + offset;
    const float2 entry = lut_rg[p];
    return clamp(fma(entry.y, index_f, entry.x), 0.0f, 1.0f);
}

inline int proctex_noise_rand1d(int v) {
    constexpr int table[16] = {0, 4, 10, 8, 4, 9, 7, 12, 5, 15, 13, 14, 11, 15, 2, 11};
    const int left = ((v % 9) + 2) * 3 & 0xF;
    return left ^ table[(v / 9) & 0xF];
}

inline float proctex_noise_rand2d(float2 point) {
    constexpr int table[16] = {10, 2, 15, 8, 0, 7, 4, 5, 5, 13, 2, 6, 13, 9, 3, 14};
    const int u2 = proctex_noise_rand1d(int(point.x));
    int v2 = proctex_noise_rand1d(int(point.y));
    v2 += ((u2 & 3) == 1) ? 4 : 0;
    v2 ^= (u2 & 1) * 6;
    v2 += u2 + 10;
    v2 &= 0xF;
    v2 ^= table[u2];
    return fma(float(v2), 2.0f / 15.0f, -1.0f);
}

inline float proctex_noise_coef(constant FSUniformData& fs_data, constant float2* lut_rg, float2 x) {
    const float2 grid = (fs_data.proctex_noise_f * 9.0f) * abs(x + fs_data.proctex_noise_p);
    const float2 point = floor(grid);
    const float2 frac = grid - point;
    const float frac_xy = frac.x + frac.y;
    const float g0 = proctex_noise_rand2d(point) * frac_xy;
    const float g1 = proctex_noise_rand2d(point + float2(1.0f, 0.0f)) * (frac_xy - 1.0f);
    const float g2 = proctex_noise_rand2d(point + float2(0.0f, 1.0f)) * (frac_xy - 1.0f);
    const float g3 = proctex_noise_rand2d(point + float2(1.0f, 1.0f)) * (frac_xy - 2.0f);
    const float x_noise = proctex_lookup_lut(lut_rg, fs_data.proctex_noise_lut_offset, frac.x);
    const float y_noise = proctex_lookup_lut(lut_rg, fs_data.proctex_noise_lut_offset, frac.y);
    return mix(mix(g0, g1, x_noise), mix(g2, g3, x_noise), y_noise);
}
)";
    }

    void EmitMain(std::string& out) const {
        const bool need_fetch = NeedsFramebufferFetchInput();
        const bool is_shadow_write = config.framebuffer.shadow_rendering;
        const bool shadow_rog = profile.has_fragment_shader_interlock;

        const bool has_out_struct = HasFragmentStructOutput();

        out += has_out_struct ? "fragment FSOut fragment_main(\n"
                              : "fragment void fragment_main(\n";
        out += "    FSIn in [[stage_in]],\n";
        if (need_fetch && profile.has_gl_ext_framebuffer_fetch) {
            out += "    float4 dst_color [[color(0)]],\n";
        }
        out += "    constant FSUniformData& fs_data [[buffer(0)]],\n";
        out += "    constant float2* texture_buffer_lut_lf [[buffer(1)]],\n";
        out += "    constant float2* texture_buffer_lut_rg [[buffer(2)]],\n";
        out += "    constant float4* texture_buffer_lut_rgba [[buffer(3)]],\n";

        if (config.texture.texture0_type == Pica::TexturingRegs::TextureConfig::TextureCube) {
            out += "    texturecube<float> tex0 [[texture(0)]],\n";
        } else {
            out += "    texture2d<float> tex0 [[texture(0)]],\n";
        }
        out += "    texture2d<float> tex1 [[texture(1)]],\n";
        out += "    texture2d<float> tex2 [[texture(2)]],\n";

        if (is_shadow_write) {
            out += shadow_rog
                       ? "    texture2d<uint, access::read_write> shadow_texture_px [[texture(3), raster_order_group(0)]],\n"
                       : "    texture2d<uint, access::read_write> shadow_texture_px [[texture(3)]],\n";
        } else {
            out += "    texture2d<uint> shadow_texture_px [[texture(3)]],\n";
        }
        out += "    texture2d<uint> shadow_texture_nx [[texture(4)]],\n";
        out += "    texture2d<uint> shadow_texture_py [[texture(5)]],\n";
        out += "    texture2d<uint> shadow_texture_ny [[texture(6)]],\n";
        out += "    texture2d<uint> shadow_texture_pz [[texture(7)]],\n";
        out += "    texture2d<uint> shadow_texture_nz [[texture(8)]],\n";
        if (need_fetch && !profile.has_gl_ext_framebuffer_fetch) {
            out += "    texture2d<float> color_buffer_copy [[texture(9)]],\n";
        }

        out += "    sampler samp0 [[sampler(0)]],\n";
        out += "    sampler samp1 [[sampler(1)]],\n";
        out += "    sampler samp2 [[sampler(2)]])\n{\n";
        if (has_out_struct) {
            out += "    FSOut out;\n";
        }

        EmitDepthAndScissor(out);

        out += R"(
    const float4 rounded_primary_color = clamp(round(in.primary_color * 255.0f) * (1.0f / 255.0f), 0.0f, 1.0f);
    float4 primary_fragment_color = float4(0.0f);
    float4 secondary_fragment_color = float4(0.0f);
)";

        // Lazy texture sampling caches inside fragment_main (must be declared before lighting for shadow/bump)
        out += "    bool tex_sampled[4] = {false, false, false, false};\n";
        out += "    float4 tex_val[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};\n";
        EmitTextureUnitSamplers(out);

        EmitLighting(out);

        // TEV combiner stages
        out += "    float4 combiner_output = float4(0.0f);\n";
        out += "    float4 combiner_buffer = float4(0.0f);\n";
        out += "    float4 next_combiner_buffer = fs_data.tev_combiner_buffer_color;\n";
        for (int i = 0; i < 6; ++i) {
            EmitTevStage(out, i);
        }

        EmitAlphaTest(out);
        EmitFogAndColorOutput(out, need_fetch);

        if (has_out_struct) {
            out += "    return out;\n";
        }
        out += "}\n";
    }

    void EmitDepthAndScissor(std::string& out) const {
        if (config.framebuffer.scissor_test_mode != Pica::RasterizerRegs::ScissorMode::Disabled) {
            out += "    const int2 fb_coord = int2(in.position.xy);\n";
            const char* cond =
                config.framebuffer.scissor_test_mode == Pica::RasterizerRegs::ScissorMode::Include
                    ? "fb_coord.x < fs_data.scissor_x1 || fb_coord.y < fs_data.scissor_y1 || fb_coord.x >= fs_data.scissor_x2 || fb_coord.y >= fs_data.scissor_y2"
                    : "fb_coord.x >= fs_data.scissor_x1 && fb_coord.y >= fs_data.scissor_y1 && fb_coord.x < fs_data.scissor_x2 && fb_coord.y < fs_data.scissor_y2";
            out += fmt::format("    if ({}) {{ discard_fragment(); }}\n", cond);
        }

        out += R"(
    const float z_over_w = -in.position.z;
    float depth = fma(z_over_w, fs_data.depth_scale, fs_data.depth_offset);
)";
        if (config.framebuffer.depthmap_enable == Pica::RasterizerRegs::DepthBuffering::WBuffering) {
            out += "    depth *= (1.0f / in.position.w);\n";
        }
        out += "    depth = saturate(depth);\n";
        if (!config.framebuffer.shadow_rendering && blend.has_depth_attachment) {
            out += "    out.depth = depth;\n";
        }
    }

    std::string GetTexCoordExpr(u32 coord_idx) const {
        switch (coord_idx) {
        case 0:
            return "in.texcoord0";
        case 1:
            return "in.texcoord1";
        case 2:
            return "in.texcoord2";
        default:
            return "in.texcoord0";
        }
    }

    void EmitTextureUnitSamplers(std::string& out) const {
        const auto emit_unit = [&](u32 unit, const std::string& body) {
            out += fmt::format("    auto sample_tex_{} = [&]() -> float4 {{\n", unit);
            out += fmt::format("        if (tex_sampled[{}]) {{ return tex_val[{}]; }}\n", unit, unit);
            out += fmt::format("        tex_sampled[{}] = true;\n", unit);
            out += body;
            out += fmt::format("        return tex_val[{}];\n    }};\n", unit);
        };

        // Unit 0
        {
            using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
            std::string body;
            switch (config.texture.texture0_type) {
            case TextureType::Disabled:
                body = "        tex_val[0] = float4(0.0f);\n";
                break;
            case TextureType::Shadow2D:
                body = EmitShadow2DBody();
                break;
            case TextureType::ShadowCube:
                body = EmitShadowCubeBody();
                break;
            case TextureType::TextureCube:
                body = fmt::format(
                    "        tex_val[0] = tex0.sample(samp0, float3(in.texcoord0, in.texcoord0_w), bias(fs_data.tex_lod_bias[0]));\n");
                break;
            default: {
                const std::string uv =
                    config.texture.texture0_type == TextureType::Projection2D
                        ? "(in.texcoord0 / in.texcoord0_w)"
                        : "in.texcoord0";
                body = EmitSample2DBody(0, uv);
                break;
            }
            }
            emit_unit(0, body);
        }

        // Units 1 & 2
        {
            emit_unit(1, EmitSample2DBody(1, "in.texcoord1"));
            const std::string uv2 =
                config.texture.texture2_use_coord1 ? "in.texcoord1" : "in.texcoord2";
            emit_unit(2, EmitSample2DBody(2, uv2));
        }

        // Unit 3 (ProcTex)
        if (config.proctex.enable) {
            emit_unit(3, EmitProcTexBody());
        } else {
            emit_unit(3, "        tex_val[3] = float4(0.0f);\n");
        }
    }

    std::string EmitSample2DBody(u32 unit, const std::string& uv_expr) const {
        std::string out;
        out += fmt::format("        const float2 uv = {};\n", uv_expr);
        out += fmt::format(
            "        float4 color = tex{}.sample(samp{}, uv, bias(fs_data.tex_lod_bias[{}]));\n",
            unit, unit, unit);
        if (!profile.has_custom_border_color) {
            const auto& border = config.texture.texture_border_color[unit];
            if (border.enable_s && border.enable_t) {
                out += fmt::format(
                    "        if (uv.x < 0.0f || uv.x > 1.0f || uv.y < 0.0f || uv.y > 1.0f) {{ color = fs_data.tex_border_color[{}]; }}\n",
                    unit);
            } else if (border.enable_s) {
                out += fmt::format(
                    "        if (uv.x < 0.0f || uv.x > 1.0f) {{ color = fs_data.tex_border_color[{}]; }}\n",
                    unit);
            } else if (border.enable_t) {
                out += fmt::format(
                    "        if (uv.y < 0.0f || uv.y > 1.0f) {{ color = fs_data.tex_border_color[{}]; }}\n",
                    unit);
            }
        }
        out += fmt::format("        tex_val[{}] = color;\n", unit);
        return out;
    }

    std::string EmitShadow2DBody() const {
        std::string out;
        out += "        float z_f = in.texcoord0_w;\n";
        if (!config.texture.shadow_texture_orthographic) {
            out += "        const float2 uv = in.texcoord0 / in.texcoord0_w;\n";
        } else {
            out += "        const float2 uv = in.texcoord0;\n";
        }
        out += R"(
        const int z_bias = int(min(abs(z_f), 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias;
        const float s = sample_shadow_2d(shadow_texture_px, uv, uint(max(z_bias, 0)));
        tex_val[0] = float4(s);
)";
        return out;
    }

    std::string EmitShadowCubeBody() const {
        return R"(
        const float3 dir = float3(in.texcoord0, in.texcoord0_w);
        const float3 adir = abs(dir);
        float2 uv;
        float major;
        float s = 1.0f;
        uint z_val = 0u;
        if (adir.x >= adir.y && adir.x >= adir.z) {
            major = adir.x;
            z_val = uint(max(int(min(major, 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias, 0));
            if (dir.x >= 0.0f) {
                uv = float2(-dir.z, -dir.y) / major * 0.5f + 0.5f;
                s = sample_shadow_2d(shadow_texture_px, uv, z_val);
            } else {
                uv = float2(dir.z, -dir.y) / major * 0.5f + 0.5f;
                s = sample_shadow_2d(shadow_texture_nx, uv, z_val);
            }
        } else if (adir.y >= adir.z) {
            major = adir.y;
            z_val = uint(max(int(min(major, 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias, 0));
            if (dir.y >= 0.0f) {
                uv = float2(dir.x, dir.z) / major * 0.5f + 0.5f;
                s = sample_shadow_2d(shadow_texture_py, uv, z_val);
            } else {
                uv = float2(dir.x, -dir.z) / major * 0.5f + 0.5f;
                s = sample_shadow_2d(shadow_texture_ny, uv, z_val);
            }
        } else {
            major = adir.z;
            z_val = uint(max(int(min(major, 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias, 0));
            if (dir.z >= 0.0f) {
                uv = float2(dir.x, -dir.y) / major * 0.5f + 0.5f;
                s = sample_shadow_2d(shadow_texture_pz, uv, z_val);
            } else {
                uv = float2(-dir.x, -dir.y) / major * 0.5f + 0.5f;
                s = sample_shadow_2d(shadow_texture_nz, uv, z_val);
            }
        }
        tex_val[0] = float4(s);
)";
    }

    static std::string EmitProcTexClampAxis(const char* var, Pica::TexturingRegs::ProcTexClamp clamp) {
        using Clamp = Pica::TexturingRegs::ProcTexClamp;
        switch (clamp) {
        case Clamp::ToZero:
            return fmt::format("        {0} = ({0} > 1.0f) ? 0.0f : {0};\n", var);
        case Clamp::ToEdge:
            return fmt::format("        {0} = min({0}, 1.0f);\n", var);
        case Clamp::SymmetricalRepeat:
            return fmt::format("        {0} = fract({0});\n", var);
        case Clamp::MirroredRepeat:
            return fmt::format(
                "        {0} = ((int(floor({0})) & 1) != 0) ? (1.0f - fract({0})) : fract({0});\n",
                var);
        case Clamp::Pulse:
            return fmt::format("        {0} = ({0} > 0.5f) ? 1.0f : 0.0f;\n", var);
        default:
            return {};
        }
    }

    static std::string EmitProcTexCombineExpr(Pica::TexturingRegs::ProcTexCombiner combiner) {
        using Combiner = Pica::TexturingRegs::ProcTexCombiner;
        switch (combiner) {
        case Combiner::U:
            return "u";
        case Combiner::U2:
            return "(u * u)";
        case Combiner::V:
            return "v";
        case Combiner::V2:
            return "(v * v)";
        case Combiner::Add:
            return "(0.5f * (u + v))";
        case Combiner::Add2:
            return "(0.5f * (u * u + v * v))";
        case Combiner::SqrtAdd2:
            return "min(sqrt(u * u + v * v), 1.0f)";
        case Combiner::Min:
            return "min(u, v)";
        case Combiner::Max:
            return "max(u, v)";
        case Combiner::RMax:
            return "min(0.5f * (u + v + sqrt(u * u + v * v)), 1.0f)";
        default:
            return "0.0f";
        }
    }

    std::string EmitProcTexBody() const {
        const auto& pt = config.proctex;
        std::string out;
        out += fmt::format("        float2 pt_uv = {};\n", GetTexCoordExpr(pt.coord));
        if (pt.noise_enable) {
            out += "        pt_uv += proctex_noise_coef(fs_data, texture_buffer_lut_rg, pt_uv) * fs_data.proctex_noise_a;\n";
        }
        out += "        float u = abs(pt_uv.x);\n";
        out += "        float v = abs(pt_uv.y);\n";
        out += EmitProcTexClampAxis("u", pt.u_clamp);
        out += EmitProcTexClampAxis("v", pt.v_clamp);

        using Shift = Pica::TexturingRegs::ProcTexShift;
        if (pt.u_shift == Shift::Odd) {
            out += "        if ((int(floor(v)) & 1) != 0) { u += 0.5f; }\n";
        } else if (pt.u_shift == Shift::Even) {
            out += "        if ((int(floor(v)) & 1) == 0) { u += 0.5f; }\n";
        }
        if (pt.v_shift == Shift::Odd) {
            out += "        if ((int(floor(u)) & 1) != 0) { v += 0.5f; }\n";
        } else if (pt.v_shift == Shift::Even) {
            out += "        if ((int(floor(u)) & 1) == 0) { v += 0.5f; }\n";
        }

        using Filter = Pica::TexturingRegs::ProcTexFilter;
        if (pt.lut_filter != Filter::Linear && pt.lut_filter != Filter::Nearest) {
            out += fmt::format(
                "        const float lod = clamp(log2(max(length(float2(dfdx(pt_uv.x), dfdy(pt_uv.x))), length(float2(dfdx(pt_uv.y), dfdy(pt_uv.y)))) * float({})) + fs_data.proctex_bias, 0.0f, 7.0f);\n",
                pt.lut_width);
        }

        out += fmt::format(
            "        const float pt_c_coord = proctex_lookup_lut(texture_buffer_lut_rg, fs_data.proctex_color_map_offset, {});\n",
            EmitProcTexCombineExpr(pt.color_combiner));

        out += fmt::format(
            "        constexpr int lut_offsets[8] = {{{}, {}, {}, {}, 0xF0, 0xF8, 0xFC, 0xFE}};\n",
            pt.lut_offset0, pt.lut_offset1, pt.lut_offset2, pt.lut_offset3);

        out += "        const auto sample_pt_color = [&](float coord, int level) -> float4 {\n";
        out += fmt::format("            const int lw = {} >> clamp(level, 0, 7);\n", pt.lut_width);
        out += "            const int loff = lut_offsets[clamp(level, 0, 7)];\n";
        out += "            const float lc = coord * float(max(lw - 1, 0));\n";
        if (pt.lut_filter == Filter::Linear || pt.lut_filter == Filter::LinearMipmapLinear ||
            pt.lut_filter == Filter::LinearMipmapNearest) {
            out += R"(
            const int li = int(lc) + loff;
            const float lf = fract(lc);
            const float4 t1 = texture_buffer_lut_rgba[fs_data.proctex_lut_offset + li];
            const float4 t2 = texture_buffer_lut_rgba[fs_data.proctex_diff_lut_offset + li];
            return t1 + t2 * lf;
        };
)";
        } else {
            out += R"(
            const int li = int(round(lc + float(loff)));
            return texture_buffer_lut_rgba[fs_data.proctex_lut_offset + li];
        };
)";
        }

        switch (pt.lut_filter) {
        case Filter::Linear:
        case Filter::Nearest:
            out += "        float4 pt_color = sample_pt_color(pt_c_coord, 0);\n";
            break;
        case Filter::NearestMipmapNearest:
        case Filter::LinearMipmapNearest:
            out += "        float4 pt_color = sample_pt_color(pt_c_coord, int(round(lod)));\n";
            break;
        case Filter::NearestMipmapLinear:
        case Filter::LinearMipmapLinear:
            out += R"(
        const int lod_i = int(floor(lod));
        const float lod_f = fract(lod);
        float4 pt_color = mix(sample_pt_color(pt_c_coord, lod_i), sample_pt_color(pt_c_coord, lod_i + 1), lod_f);
)";
            break;
        }

        if (pt.separate_alpha) {
            out += fmt::format(
                "        pt_color.a = proctex_lookup_lut(texture_buffer_lut_rg, fs_data.proctex_alpha_map_offset, {});\n",
                EmitProcTexCombineExpr(pt.alpha_combiner));
        }
        out += "        tex_val[3] = pt_color;\n";
        return out;
    }

    std::string SampleTextureExpr(u32 unit) const {
        return fmt::format("sample_tex_{}()", unit);
    }

    void EmitLighting(std::string& out) const {
        const auto& lighting = config.lighting;
        if (!lighting.enable) {
            return;
        }

        out += "    {\n";
        out += "        float4 diffuse_sum = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";
        out += "        float4 specular_sum = float4(0.0f, 0.0f, 0.0f, 1.0f);\n";

        using BumpMode = Pica::LightingRegs::LightingBumpMode;
        if (lighting.bump_mode != BumpMode::None) {
            out += fmt::format("        float3 surf_tex = ({}.xyz * 2.0f) - 1.0f;\n",
                               SampleTextureExpr(lighting.bump_selector));
            if (lighting.bump_mode == BumpMode::NormalMap) {
                if (lighting.bump_renorm) {
                    out += "        surf_tex.z = sqrt(max(1.0f - dot(surf_tex.xy, surf_tex.xy), 0.0f));\n";
                }
                out += "        const float3 surface_normal = surf_tex;\n";
                out += "        const float3 surface_tangent = float3(1.0f, 0.0f, 0.0f);\n";
            } else {
                out += "        const float3 surface_normal = float3(0.0f, 0.0f, 1.0f);\n";
                out += "        const float3 surface_tangent = surf_tex;\n";
            }
        } else {
            out += "        const float3 surface_normal = float3(0.0f, 0.0f, 1.0f);\n";
            out += "        const float3 surface_tangent = float3(1.0f, 0.0f, 0.0f);\n";
        }

        out += R"(
        const float4 normalized_normquat = safe_normalize4(in.normquat);
        const float3 normal = quaternion_rotate(normalized_normquat, surface_normal);
        const float3 tangent = quaternion_rotate(normalized_normquat, surface_tangent);
        const float3 view_norm = safe_normalize3(in.view);
)";

        if (lighting.enable_shadow) {
            out += fmt::format("        float4 shadow = {};\n",
                               SampleTextureExpr(lighting.shadow_selector));
            if (lighting.shadow_invert) {
                out += "        shadow = 1.0f - shadow;\n";
            }
        } else {
            out += "        const float4 shadow = float4(1.0f);\n";
        }

        const auto get_lut_expr = [&](Pica::LightingRegs::LightingSampler sampler, u32 light_num,
                                      Pica::LightingRegs::LightingLutInput input,
                                      bool abs_input, bool two_sided_diffuse) -> std::string {
            using LutIn = Pica::LightingRegs::LightingLutInput;
            std::string idx_expr;
            switch (input) {
            case LutIn::NH:
                idx_expr = "dot(normal, safe_normalize3(half_vector))";
                break;
            case LutIn::VH:
                idx_expr = "dot(view_norm, safe_normalize3(half_vector))";
                break;
            case LutIn::NV:
                idx_expr = "dot(normal, view_norm)";
                break;
            case LutIn::LN:
                idx_expr = "dot(light_vector, normal)";
                break;
            case LutIn::SP:
                idx_expr = "dot(light_vector, float3(light.spot_direction))";
                break;
            case LutIn::CP:
                if (lighting.config == Pica::LightingRegs::LightingConfig::Config7) {
                    idx_expr =
                        "dot(safe_normalize3(half_vector) - normal * dot(normal, safe_normalize3(half_vector)), tangent)";
                } else {
                    idx_expr = "0.0f";
                }
                break;
            default:
                idx_expr = "0.0f";
                break;
            }
            const u32 sampler_idx = static_cast<u32>(sampler);
            if (abs_input) {
                const std::string clamped =
                    two_sided_diffuse ? fmt::format("abs({})", idx_expr)
                                      : fmt::format("max({}, 0.0f)", idx_expr);
                return fmt::format(
                    "lookup_lighting_lut_unsigned(fs_data, texture_buffer_lut_lf, {}u, {})",
                    sampler_idx, clamped);
            }
            return fmt::format(
                "lookup_lighting_lut_signed(fs_data, texture_buffer_lut_lf, {}u, {})",
                sampler_idx, idx_expr);
        };

        for (u32 li = 0; li < lighting.src_num; ++li) {
            const auto& lc = lighting.lights[li];
            const u32 num = lc.num.Value();
            out += fmt::format("        {{\n            constant LightSrc& light = fs_data.light_src[{}u];\n", num);
            out += lc.directional
                       ? "            float3 light_vector = light.position;\n"
                       : "            float3 light_vector = light.position + in.view;\n";
            out += "            const float light_distance = length(light_vector);\n";
            out += "            light_vector = safe_normalize3(light_vector);\n";
            out += "            const float3 half_vector = view_norm + light_vector;\n";
            out += lc.two_sided_diffuse
                       ? "            const float dot_product = abs(dot(light_vector, normal));\n"
                       : "            const float dot_product = max(dot(light_vector, normal), 0.0f);\n";
            out += lighting.clamp_highlights
                       ? "            const float clamp_hi = sign(dot_product);\n"
                       : "            const float clamp_hi = 1.0f;\n";

            if (lighting.spot_atten) {
                const std::string spot_lut = get_lut_expr(
                    Pica::LightingRegs::SpotlightAttenuationSampler(num), num,
                    lighting.lut_sp.type, lighting.lut_sp.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float spot_atten = (light.spot_atten_enable != 0) ? (fs_data.lighting_lut_scale[0][2] * {}) : 1.0f;\n",
                    spot_lut);
            } else {
                out += "            const float spot_atten = 1.0f;\n";
            }

            if (lc.dist_atten_enable) {
                const u32 dist_sampler =
                    static_cast<u32>(Pica::LightingRegs::DistanceAttenuationSampler(num));
                out += fmt::format(
                    "            const float dist_atten = lookup_lighting_lut_unsigned(fs_data, texture_buffer_lut_lf, {}u, clamp(fma(light.dist_atten_scale, light_distance, light.dist_atten_bias), 0.0f, 1.0f));\n",
                    dist_sampler);
            } else {
                out += "            const float dist_atten = 1.0f;\n";
            }

            if (lc.geometric_factor_0 || lc.geometric_factor_1) {
                out += R"(
            const float hv_len2 = dot(half_vector, half_vector);
            const float geo_factor = (hv_len2 == 0.0f) ? 0.0f : min(dot_product / hv_len2, 1.0f);
)";
            }

            if (lighting.lut_d0.enable &&
                Pica::LightingRegs::IsLightingSamplerSupported(
                    lighting.config, Pica::LightingRegs::LightingSampler::Distribution0)) {
                const std::string lut_d0 = get_lut_expr(
                    Pica::LightingRegs::LightingSampler::Distribution0, num,
                    lighting.lut_d0.type, lighting.lut_d0.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float d0_val = fs_data.lighting_lut_scale[0][0] * {};\n",
                    lut_d0);
            } else {
                out += "            const float d0_val = 1.0f;\n";
            }
            out += "            float3 specular_0 = light.specular_0 * d0_val;\n";
            if (lc.geometric_factor_0) {
                out += "            specular_0 *= geo_factor;\n";
            }

            if (lighting.lut_rr.enable &&
                Pica::LightingRegs::IsLightingSamplerSupported(
                    lighting.config, Pica::LightingRegs::LightingSampler::ReflectRed)) {
                const std::string lut_rr = get_lut_expr(
                    Pica::LightingRegs::LightingSampler::ReflectRed, num,
                    lighting.lut_rr.type, lighting.lut_rr.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float refl_r = fs_data.lighting_lut_scale[1][0] * {};\n",
                    lut_rr);
            } else {
                out += "            const float refl_r = 1.0f;\n";
            }

            if (lighting.lut_rg.enable &&
                Pica::LightingRegs::IsLightingSamplerSupported(
                    lighting.config, Pica::LightingRegs::LightingSampler::ReflectGreen)) {
                const std::string lut_rg = get_lut_expr(
                    Pica::LightingRegs::LightingSampler::ReflectGreen, num,
                    lighting.lut_rg.type, lighting.lut_rg.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float refl_g = fs_data.lighting_lut_scale[1][1] * {};\n",
                    lut_rg);
            } else {
                out += "            const float refl_g = refl_r;\n";
            }

            if (lighting.lut_rb.enable &&
                Pica::LightingRegs::IsLightingSamplerSupported(
                    lighting.config, Pica::LightingRegs::LightingSampler::ReflectBlue)) {
                const std::string lut_rb = get_lut_expr(
                    Pica::LightingRegs::LightingSampler::ReflectBlue, num,
                    lighting.lut_rb.type, lighting.lut_rb.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float refl_b = fs_data.lighting_lut_scale[1][2] * {};\n",
                    lut_rb);
            } else {
                out += "            const float refl_b = refl_r;\n";
            }

            if (lighting.lut_d1.enable &&
                Pica::LightingRegs::IsLightingSamplerSupported(
                    lighting.config, Pica::LightingRegs::LightingSampler::Distribution1)) {
                const std::string lut_d1 = get_lut_expr(
                    Pica::LightingRegs::LightingSampler::Distribution1, num,
                    lighting.lut_d1.type, lighting.lut_d1.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float d1_val = fs_data.lighting_lut_scale[0][1] * {};\n",
                    lut_d1);
            } else {
                out += "            const float d1_val = 1.0f;\n";
            }
            out += "            float3 specular_1 = (float3(refl_r, refl_g, refl_b) * d1_val) * light.specular_1;\n";
            if (lc.geometric_factor_1) {
                out += "            specular_1 *= geo_factor;\n";
            }

            if (li == lighting.src_num - 1 && lighting.lut_fr.enable &&
                Pica::LightingRegs::IsLightingSamplerSupported(
                    lighting.config, Pica::LightingRegs::LightingSampler::Fresnel)) {
                const std::string lut_fr = get_lut_expr(
                    Pica::LightingRegs::LightingSampler::Fresnel, num,
                    lighting.lut_fr.type, lighting.lut_fr.abs_input, lc.two_sided_diffuse);
                out += fmt::format(
                    "            const float fr_val = fs_data.lighting_lut_scale[0][3] * {};\n",
                    lut_fr);
                if (lighting.enable_primary_alpha) {
                    out += "            diffuse_sum.a = fr_val;\n";
                }
                if (lighting.enable_secondary_alpha) {
                    out += "            specular_sum.a = fr_val;\n";
                }
            }

            const bool shadow_primary = lighting.shadow_primary && lc.shadow_enable;
            const bool shadow_secondary = lighting.shadow_secondary && lc.shadow_enable;
            out += "            float3 diff_mul_dot = light.diffuse * dot_product;\n";
            if (shadow_primary) {
                out += "            diff_mul_dot *= shadow.rgb;\n";
            }
            out += "            diffuse_sum.rgb += (diff_mul_dot + light.ambient) * (dist_atten * spot_atten);\n";
            out += "            float3 spec_rgb = (specular_0 + specular_1) * (clamp_hi * dist_atten * spot_atten);\n";
            if (shadow_secondary) {
                out += "            spec_rgb *= shadow.rgb;\n";
            }
            out += "            specular_sum.rgb += spec_rgb;\n";
            out += "        }\n";
        }

        if (lighting.shadow_alpha) {
            if (lighting.enable_primary_alpha) {
                out += "        diffuse_sum.a *= shadow.a;\n";
            }
            if (lighting.enable_secondary_alpha) {
                out += "        specular_sum.a *= shadow.a;\n";
            }
        }

        out += "        diffuse_sum.rgb += fs_data.lighting_global_ambient;\n";
        out += "        primary_fragment_color = saturate(diffuse_sum);\n";
        out += "        secondary_fragment_color = saturate(specular_sum);\n";
        out += "    }\n";
    }

    std::string GetTevSourceExpr(TevStageConfig::Source source, int index) const {
        using Source = TevStageConfig::Source;
        switch (source) {
        case Source::PrimaryColor:
            return "rounded_primary_color";
        case Source::PrimaryFragmentColor:
            return "primary_fragment_color";
        case Source::SecondaryFragmentColor:
            return "secondary_fragment_color";
        case Source::Texture0:
            return SampleTextureExpr(0);
        case Source::Texture1:
            return SampleTextureExpr(1);
        case Source::Texture2:
            return SampleTextureExpr(2);
        case Source::Texture3:
            return SampleTextureExpr(3);
        case Source::PreviousBuffer:
            return "combiner_buffer";
        case Source::Constant:
            return fmt::format("fs_data.const_color[{}]", index);
        case Source::Previous:
            return "combiner_output";
        default:
            return "float4(0.0f)";
        }
    }

    std::string GetColorModifierExpr(TevStageConfig::ColorModifier modifier,
                                     TevStageConfig::Source source, int index) const {
        using Source = TevStageConfig::Source;
        using ColorModifier = TevStageConfig::ColorModifier;
        const Pica::TexturingRegs::TevStageConfig stage = config.texture.tev_stages[index];
        const bool force_s3 = (index == 0 && source == Source::Previous);
        const std::string s = GetTevSourceExpr(force_s3 ? stage.color_source3.Value() : source, index);
        switch (modifier) {
        case ColorModifier::SourceColor:
            return fmt::format("({}).rgb", s);
        case ColorModifier::OneMinusSourceColor:
            return fmt::format("(1.0f - ({}).rgb)", s);
        case ColorModifier::SourceRed:
            return fmt::format("({}).rrr", s);
        case ColorModifier::OneMinusSourceRed:
            return fmt::format("(1.0f - ({}).rrr)", s);
        case ColorModifier::SourceGreen:
            return fmt::format("({}).ggg", s);
        case ColorModifier::OneMinusSourceGreen:
            return fmt::format("(1.0f - ({}).ggg)", s);
        case ColorModifier::SourceBlue:
            return fmt::format("({}).bbb", s);
        case ColorModifier::OneMinusSourceBlue:
            return fmt::format("(1.0f - ({}).bbb)", s);
        case ColorModifier::SourceAlpha:
            return fmt::format("({}).aaa", s);
        case ColorModifier::OneMinusSourceAlpha:
            return fmt::format("(1.0f - ({}).aaa)", s);
        default:
            return "float3(1.0f)";
        }
    }

    std::string GetAlphaModifierExpr(TevStageConfig::AlphaModifier modifier,
                                     TevStageConfig::Source source, int index) const {
        using Source = TevStageConfig::Source;
        using AlphaModifier = TevStageConfig::AlphaModifier;
        const Pica::TexturingRegs::TevStageConfig stage = config.texture.tev_stages[index];
        const bool force_s3 = (index == 0 && source == Source::Previous);
        const std::string s = GetTevSourceExpr(force_s3 ? stage.alpha_source3.Value() : source, index);
        switch (modifier) {
        case AlphaModifier::SourceAlpha:
            return fmt::format("({}).a", s);
        case AlphaModifier::OneMinusSourceAlpha:
            return fmt::format("(1.0f - ({}).a)", s);
        case AlphaModifier::SourceRed:
            return fmt::format("({}).r", s);
        case AlphaModifier::OneMinusSourceRed:
            return fmt::format("(1.0f - ({}).r)", s);
        case AlphaModifier::SourceGreen:
            return fmt::format("({}).g", s);
        case AlphaModifier::OneMinusSourceGreen:
            return fmt::format("(1.0f - ({}).g)", s);
        case AlphaModifier::SourceBlue:
            return fmt::format("({}).b", s);
        case AlphaModifier::OneMinusSourceBlue:
            return fmt::format("(1.0f - ({}).b)", s);
        default:
            return "1.0f";
        }
    }

    static std::string CombineExpr(TevStageConfig::Operation op, const char* r1, const char* r2,
                                   const char* r3, bool is_color) {
        using Operation = TevStageConfig::Operation;
        const char* half_val = is_color ? "float3(0.5f)" : "0.5f";
        const char* one_val = is_color ? "float3(1.0f)" : "1.0f";
        switch (op) {
        case Operation::Replace:
            return r1;
        case Operation::Modulate:
            return fmt::format("({} * {})", r1, r2);
        case Operation::Add:
            return fmt::format("({} + {})", r1, r2);
        case Operation::AddSigned:
            return fmt::format("(({} + {}) - {})", r1, r2, half_val);
        case Operation::Lerp:
            return fmt::format("mix({}, {}, {})", r2, r1, r3);
        case Operation::Subtract:
            return fmt::format("({} - {})", r1, r2);
        case Operation::MultiplyThenAdd:
            return fmt::format("fma({}, {}, {})", r1, r2, r3);
        case Operation::AddThenMultiply:
            return fmt::format("(min({} + {}, {}) * {})", r1, r2, one_val, r3);
        case Operation::Dot3_RGB:
        case Operation::Dot3_RGBA:
            return is_color ? fmt::format("float3(4.0f * dot({} - 0.5f, {} - 0.5f))", r1, r2)
                            : "0.0f";
        default:
            return is_color ? "float3(0.0f)" : "0.0f";
        }
    }

    static bool OpUsesArg2(TevStageConfig::Operation op) {
        return op != TevStageConfig::Operation::Replace;
    }

    static bool OpUsesArg3(TevStageConfig::Operation op) {
        using Operation = TevStageConfig::Operation;
        return op == Operation::Lerp || op == Operation::MultiplyThenAdd ||
               op == Operation::AddThenMultiply;
    }

    void EmitTevStage(std::string& out, int index) const {
        const Pica::TexturingRegs::TevStageConfig stage = config.texture.tev_stages[index];
        const bool is_passthrough =
            stage.color_op == TevStageConfig::Operation::Replace &&
            stage.alpha_op == TevStageConfig::Operation::Replace &&
            stage.color_source1 == TevStageConfig::Source::Previous &&
            stage.alpha_source1 == TevStageConfig::Source::Previous &&
            stage.color_modifier1 == TevStageConfig::ColorModifier::SourceColor &&
            stage.alpha_modifier1 == TevStageConfig::AlphaModifier::SourceAlpha &&
            stage.GetColorMultiplier() == 1 && stage.GetAlphaMultiplier() == 1;

        if (!is_passthrough) {
            out += "    {\n";
            out += fmt::format("        const float3 c1 = {};\n",
                               GetColorModifierExpr(stage.color_modifier1, stage.color_source1, index));
            if (OpUsesArg2(stage.color_op)) {
                out += fmt::format(
                    "        const float3 c2 = {};\n",
                    GetColorModifierExpr(stage.color_modifier2, stage.color_source2, index));
            }
            if (OpUsesArg3(stage.color_op)) {
                out += fmt::format(
                    "        const float3 c3 = {};\n",
                    GetColorModifierExpr(stage.color_modifier3, stage.color_source3, index));
            }
            out += fmt::format(
                "        float3 color_output = byteround3(saturate({}));\n",
                CombineExpr(stage.color_op, "c1", "c2", "c3", true));
            if (stage.color_op == TevStageConfig::Operation::Dot3_RGBA) {
                out += "        float alpha_output = color_output.x;\n";
            } else {
                out += fmt::format("        const float a1 = {};\n",
                                   GetAlphaModifierExpr(stage.alpha_modifier1, stage.alpha_source1, index));
                if (OpUsesArg2(stage.alpha_op)) {
                    out += fmt::format(
                        "        const float a2 = {};\n",
                        GetAlphaModifierExpr(stage.alpha_modifier2, stage.alpha_source2, index));
                }
                if (OpUsesArg3(stage.alpha_op)) {
                    out += fmt::format(
                        "        const float a3 = {};\n",
                        GetAlphaModifierExpr(stage.alpha_modifier3, stage.alpha_source3, index));
                }
                out += fmt::format(
                    "        float alpha_output = byteround_f(saturate({}));\n",
                    CombineExpr(stage.alpha_op, "a1", "a2", "a3", false));
            }
            const int scale_vec = index / 2;
            const int scale_c_comp = (index % 2) * 2;
            const int scale_a_comp = scale_c_comp + 1;
            out += fmt::format("        color_output = saturate(color_output * fs_data.tev_scale[{}][{}]);\n",
                               scale_vec, scale_c_comp);
            out += fmt::format("        alpha_output = saturate(alpha_output * fs_data.tev_scale[{}][{}]);\n",
                               scale_vec, scale_a_comp);
            out += "        combiner_output = float4(color_output, alpha_output);\n";
            out += "    }\n";
        }

        out += "    combiner_buffer = next_combiner_buffer;\n";
        if (config.TevStageUpdatesCombinerBufferColor(index)) {
            out += "    next_combiner_buffer.rgb = combiner_output.rgb;\n";
        }
        if (config.TevStageUpdatesCombinerBufferAlpha(index)) {
            out += "    next_combiner_buffer.a = combiner_output.a;\n";
        }
    }

    void EmitAlphaTest(std::string& out) const {
        using CompareFunc = Pica::FramebufferRegs::CompareFunc;
        if (config.framebuffer.shadow_rendering) {
            return;
        }
        const auto func = config.framebuffer.alpha_test_func;
        if (func == CompareFunc::Always) {
            return;
        }
        if (func == CompareFunc::Never) {
            out += "    discard_fragment();\n";
            return;
        }
        const char* discard_cond = nullptr;
        switch (func) {
        case CompareFunc::Equal:
            discard_cond = "alpha_int != fs_data.alphatest_ref";
            break;
        case CompareFunc::NotEqual:
            discard_cond = "alpha_int == fs_data.alphatest_ref";
            break;
        case CompareFunc::LessThan:
            discard_cond = "alpha_int >= fs_data.alphatest_ref";
            break;
        case CompareFunc::LessThanOrEqual:
            discard_cond = "alpha_int > fs_data.alphatest_ref";
            break;
        case CompareFunc::GreaterThan:
            discard_cond = "alpha_int <= fs_data.alphatest_ref";
            break;
        case CompareFunc::GreaterThanOrEqual:
            discard_cond = "alpha_int < fs_data.alphatest_ref";
            break;
        default:
            return;
        }
        out += "    {\n";
        out += "        const int alpha_int = int(round(combiner_output.a * 255.0f));\n";
        out += fmt::format("        if ({}) {{ discard_fragment(); }}\n", discard_cond);
        out += "    }\n";
    }

    static std::string BlendFactorExpr(Pica::FramebufferRegs::BlendFactor factor, const char* is_rgb) {
        using BlendFactor = Pica::FramebufferRegs::BlendFactor;
        switch (factor) {
        case BlendFactor::Zero:
            return "float3(0.0f)";
        case BlendFactor::One:
            return "float3(1.0f)";
        case BlendFactor::SourceColor:
            return "src.rgb";
        case BlendFactor::OneMinusSourceColor:
            return "(1.0f - src.rgb)";
        case BlendFactor::DestColor:
            return "dst.rgb";
        case BlendFactor::OneMinusDestColor:
            return "(1.0f - dst.rgb)";
        case BlendFactor::SourceAlpha:
            return "float3(src.a)";
        case BlendFactor::OneMinusSourceAlpha:
            return "float3(1.0f - src.a)";
        case BlendFactor::DestAlpha:
            return "float3(dst.a)";
        case BlendFactor::OneMinusDestAlpha:
            return "float3(1.0f - dst.a)";
        case BlendFactor::ConstantColor:
            return "fs_data.blend_color.rgb";
        case BlendFactor::OneMinusConstantColor:
            return "(1.0f - fs_data.blend_color.rgb)";
        case BlendFactor::ConstantAlpha:
            return "float3(fs_data.blend_color.a)";
        case BlendFactor::OneMinusConstantAlpha:
            return "float3(1.0f - fs_data.blend_color.a)";
        case BlendFactor::SourceAlphaSaturate:
            return "float3(min(src.a, 1.0f - dst.a))";
        default:
            (void)is_rgb;
            return "float3(1.0f)";
        }
    }

    static std::string AlphaBlendFactorExpr(Pica::FramebufferRegs::BlendFactor factor) {
        using BlendFactor = Pica::FramebufferRegs::BlendFactor;
        switch (factor) {
        case BlendFactor::Zero:
            return "0.0f";
        case BlendFactor::One:
        case BlendFactor::SourceAlphaSaturate:
            return "1.0f";
        case BlendFactor::SourceColor:
        case BlendFactor::SourceAlpha:
            return "src.a";
        case BlendFactor::OneMinusSourceColor:
        case BlendFactor::OneMinusSourceAlpha:
            return "(1.0f - src.a)";
        case BlendFactor::DestColor:
        case BlendFactor::DestAlpha:
            return "dst.a";
        case BlendFactor::OneMinusDestColor:
        case BlendFactor::OneMinusDestAlpha:
            return "(1.0f - dst.a)";
        case BlendFactor::ConstantColor:
        case BlendFactor::ConstantAlpha:
            return "fs_data.blend_color.a";
        case BlendFactor::OneMinusConstantColor:
        case BlendFactor::OneMinusConstantAlpha:
            return "(1.0f - fs_data.blend_color.a)";
        default:
            return "1.0f";
        }
    }

    static std::string BlendEqExpr(Pica::FramebufferRegs::BlendEquation eq, const char* s,
                                   const char* sf, const char* d, const char* df) {
        using BlendEquation = Pica::FramebufferRegs::BlendEquation;
        switch (eq) {
        case BlendEquation::Add:
            return fmt::format("saturate(({0} * {1}) + ({2} * {3}))", s, sf, d, df);
        case BlendEquation::Subtract:
            return fmt::format("saturate(({0} * {1}) - ({2} * {3}))", s, sf, d, df);
        case BlendEquation::ReverseSubtract:
            return fmt::format("saturate(({2} * {3}) - ({0} * {1}))", s, sf, d, df);
        case BlendEquation::Min:
            return fmt::format("saturate(min({0} * {1}, {2} * {3}))", s, sf, d, df);
        case BlendEquation::Max:
            return fmt::format("saturate(max({0} * {1}, {2} * {3}))", s, sf, d, df);
        default:
            return s;
        }
    }

    static std::string LogicOpExpr(Pica::FramebufferRegs::LogicOp op) {
        using LogicOp = Pica::FramebufferRegs::LogicOp;
        switch (op) {
        case LogicOp::Clear:
            return "uint4(0u)";
        case LogicOp::And:
            return "(src_u & dst_u)";
        case LogicOp::AndReverse:
            return "(src_u & ~dst_u)";
        case LogicOp::Copy:
            return "src_u";
        case LogicOp::Set:
            return "uint4(255u)";
        case LogicOp::CopyInverted:
            return "(~src_u & 0xFFu)";
        case LogicOp::NoOp:
            return "dst_u";
        case LogicOp::Invert:
            return "(~dst_u & 0xFFu)";
        case LogicOp::Nand:
            return "(~(src_u & dst_u) & 0xFFu)";
        case LogicOp::Or:
            return "(src_u | dst_u)";
        case LogicOp::Nor:
            return "(~(src_u | dst_u) & 0xFFu)";
        case LogicOp::Xor:
            return "(src_u ^ dst_u)";
        case LogicOp::Equiv:
            return "(~(src_u ^ dst_u) & 0xFFu)";
        case LogicOp::AndInverted:
            return "(~src_u & dst_u)";
        case LogicOp::OrReverse:
            return "(src_u | (~dst_u & 0xFFu))";
        case LogicOp::OrInverted:
            return "((~src_u & 0xFFu) | dst_u)";
        default:
            return "src_u";
        }
    }

    void EmitFogAndColorOutput(std::string& out, bool need_fetch) const {
        if (config.framebuffer.shadow_rendering) {
            out += R"(
    {
        const uint2 shadow_coord = uint2(in.position.xy);
        const uint old_pixel = shadow_texture_px.read(shadow_coord).x;
        const uint ref_z = old_pixel >> 8u;
        const uint ref_s = old_pixel & 0xFFu;
        const uint depth_int = uint(clamp(depth, 0.0f, 1.0f) * float(0xFFFFFFu));
        if (depth_int < ref_z) {
            const uint stencil = uint(round(clamp(combiner_output.g, 0.0f, 1.0f) * 255.0f));
            uint new_pixel = old_pixel;
            if (stencil == 0u) {
                new_pixel = (depth_int << 8u) | ref_s;
            } else {
                const float x_ratio = float(depth_int) / max(float(ref_z), 1.0f);
                const float denom = fma(fs_data.shadow_bias_linear, x_ratio, fs_data.shadow_bias_constant);
                const uint stencil_new = uint(clamp(float(stencil) / denom, 0.0f, 255.0f));
                if (stencil_new < ref_s) {
                    new_pixel = (ref_z << 8u) | stencil_new;
                }
            }
            shadow_texture_px.write(uint4(new_pixel), shadow_coord);
        }
    }
)";
            return;
        }

        // Fog combiner
        if (config.texture.fog_mode == Pica::TexturingRegs::FogMode::Fog) {
            out += "    {\n";
            out += config.texture.fog_flip
                       ? "        const float fog_index = (1.0f - depth) * 128.0f;\n"
                       : "        const float fog_index = depth * 128.0f;\n";
            out += R"(
        const float fog_i = clamp(floor(fog_index), 0.0f, 127.0f);
        const float fog_f = fog_index - fog_i;
        const float2 fog_entry = texture_buffer_lut_lf[fs_data.fog_lut_offset + int(fog_i)];
        const float fog_factor = saturate(fma(fog_entry.y, fog_f, fog_entry.x));
        combiner_output.rgb = mix(fs_data.fog_color, combiner_output.rgb, fog_factor);
    }
)";
        }

        if (config.framebuffer.truncate_color) {
            const auto factors = config.framebuffer.GetColorTruncation();
            out += fmt::format(R"(
    {{
        const float4 color_8bit = round(combiner_output * 255.0f);
        const float4 field = floor(color_8bit / float4({}.f, {}.f, {}.f, {}.f));
        const float4 low_bits = floor(field / float4({}.f, {}.f, {}.f, {}.f));
        combiner_output = (field * float4({}.f, {}.f, {}.f, {}.f) + low_bits) * (1.0f / 255.0f);
    }}
)",
                               factors.divisor[0], factors.divisor[1], factors.divisor[2],
                               factors.divisor[3], factors.low_divisor[0], factors.low_divisor[1],
                               factors.low_divisor[2], factors.low_divisor[3],
                               factors.multiplier[0], factors.multiplier[1], factors.multiplier[2],
                               factors.multiplier[3]);
        }

        if (!blend.has_color_attachment) {
            return;
        }

        if (!blend.NeedsShaderBlendOrLogicOp()) {
            out += "    out.color = combiner_output;\n";
            return;
        }

        if (blend.NeedsLogicOpEmulation()) {
            const bool reads_dst = blend.NeedsLogicOpDstRead();
            if (reads_dst && !profile.has_gl_ext_framebuffer_fetch) {
                out += "    const float4 dst_color = color_buffer_copy.read(uint2(in.position.xy));\n";
            }
            const std::string dst_init = reads_dst ? "saturate(dst_color)" : "float4(0.0f)";
            out += "    const float4 src = saturate(combiner_output);\n";
            out += fmt::format("    const float4 dst = {};\n", dst_init);
            out += R"(
    const uint4 src_u = uint4(round(src * 255.0f));
    const uint4 dst_u = uint4(round(dst * 255.0f));
)";
            out += fmt::format("    const uint4 res_u = {};\n", LogicOpExpr(blend.logic_op));
            out += "    out.color = float4(res_u & 0xFFu) * (1.0f / 255.0f);\n";
            return;
        }

        if (!profile.has_gl_ext_framebuffer_fetch) {
            out += "    const float4 dst_color = color_buffer_copy.read(uint2(in.position.xy));\n";
        }
        out += "    const float4 src = saturate(combiner_output);\n";
        out += "    const float4 dst = saturate(dst_color);\n";

        // Factor-weighted blend emulation (Min/Max or mixed shader blending)
        if (blend.NeedsColorBlendEmulation()) {
            out += fmt::format("    const float3 sf_rgb = {};\n",
                               BlendFactorExpr(blend.src_color_factor, "rgb"));
            out += fmt::format("    const float3 df_rgb = {};\n",
                               BlendFactorExpr(blend.dst_color_factor, "rgb"));
            out += fmt::format("    out.color.rgb = {};\n",
                               BlendEqExpr(blend.color_blend_eq, "src.rgb", "sf_rgb", "dst.rgb",
                                           "df_rgb"));
        } else {
            out += "    out.color.rgb = combiner_output.rgb;\n";
        }
        if (blend.NeedsAlphaBlendEmulation()) {
            out += fmt::format("    const float sf_a = {};\n",
                               AlphaBlendFactorExpr(blend.src_alpha_factor));
            out += fmt::format("    const float df_a = {};\n",
                               AlphaBlendFactorExpr(blend.dst_alpha_factor));
            out += fmt::format("    out.color.a = {};\n",
                               BlendEqExpr(blend.alpha_blend_eq, "src.a", "sf_a", "dst.a", "df_a"));
        } else {
            out += "    out.color.a = combiner_output.a;\n";
        }
    }

    const FSConfig& config;
    const MetalBlendConfig& blend;
    const Profile& profile;
};

} // namespace

std::string GenerateFragmentShader(const FSConfig& config, const MetalBlendConfig& blend,
                                   const Profile& profile) {
    return MSLFragmentGenerator(config, blend, profile).Generate();
}

} // namespace Pica::Shader::Generator::MSL
