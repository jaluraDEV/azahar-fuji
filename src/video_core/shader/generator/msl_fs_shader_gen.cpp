// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <bitset>
#include <cmath>
#include <string>
#include <fmt/format.h>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_lighting.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/pica/regs_texturing.h"
#include "video_core/pica_types.h"
#include "video_core/shader/generator/msl_fs_shader_gen.h"

namespace Pica::Shader::Generator::MSL {

namespace {

using TevStageConfig = Pica::TexturingRegs::TevStageConfig;

void AppendCommonFSStructsAndHelpers(std::string& out, bool include_proctex_helpers,
                                     bool include_lighting_helpers = true,
                                     bool include_shadow_helpers = true) {
    // Exact layout matching shader_uniforms.h (`sizeof(LightSrc) == 112`, `sizeof(FSUniformData) == 0x580`)
    // and msl_fs_shader_gen.h (`sizeof(MetalFSDynamicUniforms) == 96`).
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

struct MetalFSDynamicUniforms {
    uint alpha_test_func;
    uint scissor_test_mode;
    uint fog_mode;
    uint fog_flip;
    float4 trunc_divisor;
    float4 trunc_low_divisor;
    float4 trunc_multiplier;
    uint trunc_enable;
    uint tex_border_enable_mask;
    uint logic_op;
    int proctex_lut_width;
    int proctex_lut_offset0;
    int proctex_lut_offset1;
    int proctex_lut_offset2;
    int proctex_lut_offset3;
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

inline half byteround_h(half x) {
    return rint(x * 255.0h) * half(1.0h / 255.0h);
}

inline half3 byteround3_h(half3 x) {
    return rint(x * 255.0h) * half(1.0h / 255.0h);
}

inline float byteround_v(float x) {
    return byteround_f(x);
}

inline half byteround_v(half x) {
    return byteround_h(x);
}

inline float3 byteround3_v(float3 x) {
    return byteround3(x);
}

inline half3 byteround3_v(half3 x) {
    return byteround3_h(x);
}
)";
    if (include_lighting_helpers) {
        out += R"(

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
)";
    }
    if (include_shadow_helpers) {
        out += R"(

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
    }
    if (include_proctex_helpers) {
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
}

class MSLFragmentGenerator {
public:
    MSLFragmentGenerator(const FSConfig& config_, const MetalBlendConfig& blend_,
                         const Profile& profile_, bool use_fp16_)
        : config(config_), blend(blend_), profile(profile_), use_fp16(use_fp16_) {}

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

    bool WritesFragDepth() const {
        return !config.framebuffer.shadow_rendering && blend.has_depth_attachment != 0 &&
               blend.use_hw_depth == 0;
    }

    bool HasFragmentStructOutput() const {
        if (config.framebuffer.shadow_rendering) {
            return false;
        }
        return blend.has_color_attachment != 0 || WritesFragDepth();
    }

    void EmitHeader(std::string& out) const {
        out += "#include <metal_stdlib>\n";
        out += "using namespace metal;\n\n";
    }

    void EmitStructs(std::string& out) const {
        using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
        const bool include_lighting_helpers = config.lighting.enable != 0;
        const bool include_shadow_helpers =
            config.framebuffer.shadow_rendering != 0 || config.lighting.enable_shadow != 0 ||
            config.texture.texture0_type == TextureType::Shadow2D ||
            config.texture.texture0_type == TextureType::ShadowCube;
        AppendCommonFSStructsAndHelpers(out, config.proctex.enable != 0,
                                        include_lighting_helpers, include_shadow_helpers);
        if (HasFragmentStructOutput()) {
            out += "\nstruct FSOut {\n";
            if (blend.has_color_attachment) {
                out += "    float4 color [[color(0)]];\n";
            }
            if (WritesFragDepth()) {
                out += "    float depth [[depth(any)]];\n";
            }
            out += "};\n\n";
        } else {
            out += "\n";
        }
    }

    void EmitHelpers(std::string& out) const {
        EmitLightingHelper(out);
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
        out += "    constant MetalFSDynamicUniforms& fs_dyn [[buffer(4)]],\n";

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

        if (use_fp16) {
            out += R"(
    const half4 rounded_primary_color = half4(clamp(round(in.primary_color * 255.0f) * (1.0f / 255.0f), 0.0f, 1.0f));
    float4 primary_fragment_color = float4(0.0f);
    float4 secondary_fragment_color = float4(0.0f);
)";
        } else {
            out += R"(
    const float4 rounded_primary_color = clamp(round(in.primary_color * 255.0f) * (1.0f / 255.0f), 0.0f, 1.0f);
    float4 primary_fragment_color = float4(0.0f);
    float4 secondary_fragment_color = float4(0.0f);
)";
        }

        // Lazy texture sampling caches inside fragment_main (must be declared before lighting for shadow/bump)
        out += "    bool tex_sampled[4] = {false, false, false, false};\n";
        out += "    float4 tex_val[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};\n";
        EmitTextureUnitSamplers(out);

        EmitLighting(out);

        // TEV combiner stages
        if (use_fp16) {
            out += "    half4 combiner_output = half4(0.0h);\n";
            out += "    half4 combiner_buffer = half4(0.0h);\n";
            out += "    half4 next_combiner_buffer = half4(fs_data.tev_combiner_buffer_color);\n";
        } else {
            out += "    float4 combiner_output = float4(0.0f);\n";
            out += "    float4 combiner_buffer = float4(0.0f);\n";
            out += "    float4 next_combiner_buffer = fs_data.tev_combiner_buffer_color;\n";
        }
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
            out += fmt::format(R"(
    if (fs_dyn.scissor_test_mode != {}u) {{
        const int2 fb_coord = int2(in.position.xy);
        const bool in_scissor = fb_coord.x >= fs_data.scissor_x1 &&
                                fb_coord.y >= fs_data.scissor_y1 &&
                                fb_coord.x < fs_data.scissor_x2 &&
                                fb_coord.y < fs_data.scissor_y2;
        if ((fs_dyn.scissor_test_mode == {}u) ? !in_scissor : in_scissor) {{
            discard_fragment();
        }}
    }}
)",
                               static_cast<u32>(Pica::RasterizerRegs::ScissorMode::Disabled),
                               static_cast<u32>(Pica::RasterizerRegs::ScissorMode::Include));
        }

        if (!config.framebuffer.shadow_rendering && blend.use_hw_depth != 0) {
            out += "    const float depth = saturate(in.position.z);\n";
            out += "    (void)depth;\n";
            return;
        }

        out += R"(
    const float z_over_w = -in.position.z;
    float depth = fma(z_over_w, fs_data.depth_scale, fs_data.depth_offset);
)";
        if (config.framebuffer.depthmap_enable == Pica::RasterizerRegs::DepthBuffering::WBuffering) {
            out += "    depth *= (1.0f / in.position.w);\n";
        }
        out += "    depth = saturate(depth);\n";
        if (WritesFragDepth()) {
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

    std::array<bool, 4> ComputeUnitsRead() const {
        std::bitset<16> sources_read{};
        for (int index = 0; index < 6; ++index) {
            const Pica::TexturingRegs::TevStageConfig stage = config.texture.tev_stages[index];
            const bool is_passthrough =
                stage.color_op == TevStageConfig::Operation::Replace &&
                stage.alpha_op == TevStageConfig::Operation::Replace &&
                stage.color_source1 == TevStageConfig::Source::Previous &&
                stage.alpha_source1 == TevStageConfig::Source::Previous &&
                stage.color_modifier1 == TevStageConfig::ColorModifier::SourceColor &&
                stage.alpha_modifier1 == TevStageConfig::AlphaModifier::SourceAlpha &&
                stage.GetColorMultiplier() == 1 && stage.GetAlphaMultiplier() == 1;
            if (is_passthrough) {
                continue;
            }
            const auto record_color = [&](TevStageConfig::Source src) {
                sources_read.set(static_cast<u32>(
                    (index == 0 && src == TevStageConfig::Source::Previous)
                        ? stage.color_source3.Value()
                        : src));
            };
            const auto record_alpha = [&](TevStageConfig::Source src) {
                sources_read.set(static_cast<u32>(
                    (index == 0 && src == TevStageConfig::Source::Previous)
                        ? stage.alpha_source3.Value()
                        : src));
            };
            record_color(stage.color_source1.Value());
            if (OpUsesArg2(stage.color_op)) {
                record_color(stage.color_source2.Value());
            }
            if (OpUsesArg3(stage.color_op)) {
                record_color(stage.color_source3.Value());
            }
            if (stage.color_op != TevStageConfig::Operation::Dot3_RGBA) {
                record_alpha(stage.alpha_source1.Value());
                if (OpUsesArg2(stage.alpha_op)) {
                    record_alpha(stage.alpha_source2.Value());
                }
                if (OpUsesArg3(stage.alpha_op)) {
                    record_alpha(stage.alpha_source3.Value());
                }
            }
        }
        std::array<bool, 4> units_read{};
        units_read[0] = sources_read[static_cast<u32>(TevStageConfig::Source::Texture0)];
        units_read[1] = sources_read[static_cast<u32>(TevStageConfig::Source::Texture1)];
        units_read[2] = sources_read[static_cast<u32>(TevStageConfig::Source::Texture2)];
        units_read[3] = sources_read[static_cast<u32>(TevStageConfig::Source::Texture3)];
        if (config.lighting.enable) {
            using BumpMode = Pica::LightingRegs::LightingBumpMode;
            if (config.lighting.bump_mode == BumpMode::NormalMap ||
                config.lighting.bump_mode == BumpMode::TangentMap) {
                if (config.lighting.bump_selector < 4) {
                    units_read[config.lighting.bump_selector] = true;
                }
            }
            if (config.lighting.enable_shadow && config.lighting.shadow_selector < 4) {
                units_read[config.lighting.shadow_selector] = true;
            }
        }
        return units_read;
    }

    void EmitTextureUnitSamplers(std::string& out) const {
        const auto units_read = ComputeUnitsRead();
        const auto emit_unit = [&](u32 unit, const std::string& body) {
            out += fmt::format("    auto sample_tex_{} = [&]() -> float4 {{\n", unit);
            out += fmt::format("        if (tex_sampled[{}]) {{ return tex_val[{}]; }}\n", unit, unit);
            out += fmt::format("        tex_sampled[{}] = true;\n", unit);
            out += body;
            out += fmt::format("        return tex_val[{}];\n    }};\n", unit);
        };

        // Unit 0
        if (units_read[0]) {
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
        } else {
            emit_unit(0, "        tex_val[0] = float4(0.0f);\n");
        }

        // Units 1 & 2 (emit texture sampling and border emulation only if actually referenced)
        {
            emit_unit(1, units_read[1] ? EmitSample2DBody(1, "in.texcoord1")
                                       : "        tex_val[1] = float4(0.0f);\n");
            const std::string uv2 =
                config.texture.texture2_use_coord1 ? "in.texcoord1" : "in.texcoord2";
            emit_unit(2, units_read[2] ? EmitSample2DBody(2, uv2)
                                       : "        tex_val[2] = float4(0.0f);\n");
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
        out += fmt::format(
            "        float2 uv = {};\n"
            "        if (((fs_dyn.tex_border_enable_mask >> {}u) & 1u) != 0u) {{\n"
            "            uv.y = 1.0f - uv.y;\n"
            "        }}\n",
            uv_expr, 8u + unit);
        out += fmt::format(
            "        float4 color = tex{}.sample(samp{}, uv, bias(fs_data.tex_lod_bias[{}]));\n",
            unit, unit, unit);
        if (!profile.has_custom_border_color) {
            out += fmt::format(
                "        const uint border_bits_{0} = (fs_dyn.tex_border_enable_mask >> {1}u) & 0x3u;\n"
                "        if (((border_bits_{0} & 1u) != 0u && (uv.x < 0.0f || uv.x > 1.0f)) ||\n"
                "            ((border_bits_{0} & 2u) != 0u && (uv.y < 0.0f || uv.y > 1.0f))) {{\n"
                "            color = fs_data.tex_border_color[{0}];\n"
                "        }}\n",
                unit, unit * 2u);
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
            out +=
                "        const float lod = clamp(log2(max(length(float2(dfdx(pt_uv.x), dfdy(pt_uv.x))), length(float2(dfdx(pt_uv.y), dfdy(pt_uv.y)))) * float(fs_dyn.proctex_lut_width)) + fs_data.proctex_bias, 0.0f, 7.0f);\n";
        }

        out += fmt::format(
            "        const float pt_c_coord = proctex_lookup_lut(texture_buffer_lut_rg, fs_data.proctex_color_map_offset, {});\n",
            EmitProcTexCombineExpr(pt.color_combiner));

        out +=
            "        const int lut_offsets[8] = {fs_dyn.proctex_lut_offset0, fs_dyn.proctex_lut_offset1, fs_dyn.proctex_lut_offset2, fs_dyn.proctex_lut_offset3, 0xF0, 0xF8, 0xFC, 0xFE};\n";

        out += "        const auto sample_pt_color = [&](float coord, int level) -> float4 {\n";
        out += "            const int lw = fs_dyn.proctex_lut_width >> clamp(level, 0, 7);\n";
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

    std::string PicaLightLutExpr(const LutConfig& lut, const std::string& sampler_expr) const {
        using LutIn = Pica::LightingRegs::LightingLutInput;
        std::string idx_expr;
        switch (lut.type.Value()) {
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
            if (config.lighting.config == Pica::LightingRegs::LightingConfig::Config7) {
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
        if (lut.abs_input != 0) {
            const std::string clamped =
                fmt::format("(TwoSided ? abs({0}) : max({0}, 0.0f))", idx_expr);
            return fmt::format(
                "lookup_lighting_lut_unsigned(fs_data, texture_buffer_lut_lf, {}, {})",
                sampler_expr, clamped);
        }
        return fmt::format("lookup_lighting_lut_signed(fs_data, texture_buffer_lut_lf, {}, {})",
                           sampler_expr, idx_expr);
    }

    void EmitLightingHelper(std::string& out) const {
        const auto& lighting = config.lighting;
        if (!lighting.enable || lighting.src_num == 0) {
            return;
        }

        using LS = Pica::LightingRegs::LightingSampler;
        const auto lut_enabled = [&](const LutConfig& lut, LS sampler) {
            return lut.enable != 0 &&
                   Pica::LightingRegs::IsLightingSamplerSupported(lighting.config, sampler);
        };
        const bool use_d0 = lut_enabled(lighting.lut_d0, LS::Distribution0);
        const bool use_d1 = lut_enabled(lighting.lut_d1, LS::Distribution1);
        const bool use_rr = lut_enabled(lighting.lut_rr, LS::ReflectRed);
        const bool use_rg = lut_enabled(lighting.lut_rg, LS::ReflectGreen);
        const bool use_rb = lut_enabled(lighting.lut_rb, LS::ReflectBlue);
        const bool use_fr = lut_enabled(lighting.lut_fr, LS::Fresnel);
        bool any_dist_atten = false;
        bool any_geo_factor = false;
        for (u32 li = 0; li < lighting.src_num; ++li) {
            const auto& lc = lighting.lights[li];
            any_dist_atten = any_dist_atten || lc.dist_atten_enable;
            any_geo_factor = any_geo_factor || lc.geometric_factor_0 ||
                             lc.geometric_factor_1;
        }

        out += "\ntemplate <uint Flags>\n";
        out += "static inline void eval_pica_light(\n";
        out += "    constant FSUniformData& fs_data,\n";
        out += "    constant float2* texture_buffer_lut_lf,\n";
        out += "    float3 normal, float3 tangent, float3 view_norm, float3 view, float4 shadow,\n";
        out += "    constant LightSrc& light,\n";
        out += "    uint spot_sampler, uint dist_sampler,\n";
        out += "    thread float4& diffuse_sum, thread float4& specular_sum) {\n";
        out += "    constexpr bool Directional = (Flags & 1u) != 0u;\n";
        out += "    constexpr bool TwoSided = (Flags & 2u) != 0u;\n";
        if (any_geo_factor) {
            out += "    constexpr bool Geo0 = (Flags & 4u) != 0u;\n";
            out += "    constexpr bool Geo1 = (Flags & 8u) != 0u;\n";
        }
        if (any_dist_atten) {
            out += "    constexpr bool DistAtten = (Flags & 16u) != 0u;\n";
        }
        if (lighting.shadow_primary || lighting.shadow_secondary) {
            out += "    constexpr bool ShadowEnable = (Flags & 32u) != 0u;\n";
        }
        if (use_fr) {
            out += "    constexpr bool LastLightFresnel = (Flags & 64u) != 0u;\n";
        }
        if (lighting.spot_atten) {
            out += "    constexpr bool SpotEnable = (Flags & 128u) != 0u;\n";
        }
        out += "    float3 light_vector;\n";
        out += "    if constexpr (Directional) {\n";
        out += "        light_vector = light.position;\n";
        out += "    } else {\n";
        out += "        light_vector = light.position + view;\n";
        out += "    }\n";
        out += "    const float light_distance = length(light_vector);\n";
        out += "    light_vector = safe_normalize3(light_vector);\n";
        out += "    const float3 half_vector = view_norm + light_vector;\n";
        out += "    const float dot_product = TwoSided ? abs(dot(light_vector, normal)) : "
               "max(dot(light_vector, normal), 0.0f);\n";
        if (lighting.clamp_highlights) {
            out += "    const float clamp_hi = sign(dot_product);\n";
        }
        if (lighting.spot_atten) {
            out += "    float spot_atten = 1.0f;\n";
            out += "    if constexpr (SpotEnable) {\n";
            out += "        if (light.spot_atten_enable != 0) {\n";
            out += fmt::format("            spot_atten = fs_data.lighting_lut_scale[0][2] * {};\n",
                               PicaLightLutExpr(lighting.lut_sp, "spot_sampler"));
            out += "        }\n";
            out += "    }\n";
        } else {
            out += "    const float spot_atten = 1.0f;\n";
        }
        if (any_dist_atten) {
            out += "    float dist_atten = 1.0f;\n";
            out += "    if constexpr (DistAtten) {\n";
            out += "        dist_atten = lookup_lighting_lut_unsigned(fs_data, "
                   "texture_buffer_lut_lf, "
                   "dist_sampler, clamp(fma(light.dist_atten_scale, light_distance, "
                   "light.dist_atten_bias), 0.0f, 1.0f));\n";
            out += "    }\n";
        } else {
            out += "    const float dist_atten = 1.0f;\n";
        }
        if (any_geo_factor) {
            out += "    float geo_factor = 1.0f;\n";
            out += "    if constexpr (Geo0 || Geo1) {\n";
            out += "        const float hv_len2 = dot(half_vector, half_vector);\n";
            out += "        geo_factor = (hv_len2 == 0.0f) ? 0.0f : min(dot_product / hv_len2, 1.0f);\n";
            out += "    }\n";
        }
        if (use_d0) {
            out += fmt::format("    const float d0_val = fs_data.lighting_lut_scale[0][0] * {};\n",
                               PicaLightLutExpr(lighting.lut_d0, "0u"));
        } else {
            out += "    const float d0_val = 1.0f;\n";
        }
        out += "    float3 specular_0 = light.specular_0 * d0_val;\n";
        if (any_geo_factor) {
            out += "    if constexpr (Geo0) {\n        specular_0 *= geo_factor;\n    }\n";
        }
        if (use_rr) {
            out += fmt::format("    const float refl_r = fs_data.lighting_lut_scale[1][0] * {};\n",
                               PicaLightLutExpr(lighting.lut_rr, "6u"));
        } else {
            out += "    const float refl_r = 1.0f;\n";
        }
        if (use_rg) {
            out += fmt::format("    const float refl_g = fs_data.lighting_lut_scale[1][1] * {};\n",
                               PicaLightLutExpr(lighting.lut_rg, "5u"));
        } else {
            out += "    const float refl_g = refl_r;\n";
        }
        if (use_rb) {
            out += fmt::format("    const float refl_b = fs_data.lighting_lut_scale[1][2] * {};\n",
                               PicaLightLutExpr(lighting.lut_rb, "4u"));
        } else {
            out += "    const float refl_b = refl_r;\n";
        }
        if (use_d1) {
            out += fmt::format("    const float d1_val = fs_data.lighting_lut_scale[0][1] * {};\n",
                               PicaLightLutExpr(lighting.lut_d1, "1u"));
        } else {
            out += "    const float d1_val = 1.0f;\n";
        }
        out += "    float3 specular_1 = (float3(refl_r, refl_g, refl_b) * d1_val) * "
               "light.specular_1;\n";
        if (any_geo_factor) {
            out += "    if constexpr (Geo1) {\n        specular_1 *= geo_factor;\n    }\n";
        }
        if (use_fr) {
            out += "    if constexpr (LastLightFresnel) {\n";
            out += fmt::format("        const float fr_val = fs_data.lighting_lut_scale[0][3] * {};\n",
                               PicaLightLutExpr(lighting.lut_fr, "3u"));
            if (lighting.enable_primary_alpha) {
                out += "        diffuse_sum.a = fr_val;\n";
            }
            if (lighting.enable_secondary_alpha) {
                out += "        specular_sum.a = fr_val;\n";
            }
            out += "    }\n";
        }
        out += "    float3 diff_mul_dot = light.diffuse * dot_product;\n";
        if (lighting.shadow_primary) {
            out += "    if constexpr (ShadowEnable) {\n        diff_mul_dot *= shadow.rgb;\n    }\n";
        }
        out += "    diffuse_sum.rgb += (diff_mul_dot + light.ambient) * (dist_atten * spot_atten);\n";
        if (lighting.clamp_highlights) {
            out += "    float3 spec_rgb = (specular_0 + specular_1) * "
                   "(clamp_hi * dist_atten * spot_atten);\n";
        } else {
            out += "    float3 spec_rgb = (specular_0 + specular_1) * "
                   "(dist_atten * spot_atten);\n";
        }
        if (lighting.shadow_secondary) {
            out += "    if constexpr (ShadowEnable) {\n        spec_rgb *= shadow.rgb;\n    }\n";
        }
        out += "    specular_sum.rgb += spec_rgb;\n";
        out += "}\n";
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

        out += "\n#define EVAL_PICA_LIGHT(Flags, Num) eval_pica_light<Flags>(fs_data, "
               "texture_buffer_lut_lf, normal, tangent, view_norm, in.view, shadow, "
               "fs_data.light_src[Num], (8u + (Num)), (16u + (Num)), diffuse_sum, specular_sum)\n";
        for (u32 li = 0; li < lighting.src_num; ++li) {
            const auto& lc = lighting.lights[li];
            const u32 num = lc.num.Value();
            const u32 flags =
                (lc.directional ? 1u : 0u) | (lc.two_sided_diffuse ? 2u : 0u) |
                (lc.geometric_factor_0 ? 4u : 0u) | (lc.geometric_factor_1 ? 8u : 0u) |
                (lc.dist_atten_enable ? 16u : 0u) | (lc.shadow_enable ? 32u : 0u) |
                ((li == lighting.src_num - 1u) ? 64u : 0u) | (lighting.spot_atten ? 128u : 0u);
            out += fmt::format("        EVAL_PICA_LIGHT({}u, {}u);\n", flags, num);
        }
        out += "#undef EVAL_PICA_LIGHT\n";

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
        auto wrap_fp32 = [this](std::string expr) -> std::string {
            return use_fp16 ? fmt::format("half4({})", expr) : expr;
        };
        switch (source) {
        case Source::PrimaryColor:
            return "rounded_primary_color";
        case Source::PrimaryFragmentColor:
            return wrap_fp32("primary_fragment_color");
        case Source::SecondaryFragmentColor:
            return wrap_fp32("secondary_fragment_color");
        case Source::Texture0:
            return wrap_fp32(SampleTextureExpr(0));
        case Source::Texture1:
            return wrap_fp32(SampleTextureExpr(1));
        case Source::Texture2:
            return wrap_fp32(SampleTextureExpr(2));
        case Source::Texture3:
            return wrap_fp32(SampleTextureExpr(3));
        case Source::PreviousBuffer:
            return "combiner_buffer";
        case Source::Constant:
            return wrap_fp32(fmt::format("fs_data.const_color[{}]", index));
        case Source::Previous:
            return "combiner_output";
        default:
            return use_fp16 ? "half4(0.0h)" : "float4(0.0f)";
        }
    }

    std::string GetColorModifierExpr(TevStageConfig::ColorModifier modifier,
                                     TevStageConfig::Source source, int index) const {
        using Source = TevStageConfig::Source;
        using ColorModifier = TevStageConfig::ColorModifier;
        const Pica::TexturingRegs::TevStageConfig stage = config.texture.tev_stages[index];
        const bool force_s3 = (index == 0 && source == Source::Previous);
        const std::string s = GetTevSourceExpr(force_s3 ? stage.color_source3.Value() : source, index);
        const char* one = use_fp16 ? "1.0h" : "1.0f";
        switch (modifier) {
        case ColorModifier::SourceColor:
            return fmt::format("({}).rgb", s);
        case ColorModifier::OneMinusSourceColor:
            return fmt::format("({} - ({}).rgb)", one, s);
        case ColorModifier::SourceRed:
            return fmt::format("({}).rrr", s);
        case ColorModifier::OneMinusSourceRed:
            return fmt::format("({} - ({}).rrr)", one, s);
        case ColorModifier::SourceGreen:
            return fmt::format("({}).ggg", s);
        case ColorModifier::OneMinusSourceGreen:
            return fmt::format("({} - ({}).ggg)", one, s);
        case ColorModifier::SourceBlue:
            return fmt::format("({}).bbb", s);
        case ColorModifier::OneMinusSourceBlue:
            return fmt::format("({} - ({}).bbb)", one, s);
        case ColorModifier::SourceAlpha:
            return fmt::format("({}).aaa", s);
        case ColorModifier::OneMinusSourceAlpha:
            return fmt::format("({} - ({}).aaa)", one, s);
        default:
            return use_fp16 ? "half3(1.0h)" : "float3(1.0f)";
        }
    }

    std::string GetAlphaModifierExpr(TevStageConfig::AlphaModifier modifier,
                                     TevStageConfig::Source source, int index) const {
        using Source = TevStageConfig::Source;
        using AlphaModifier = TevStageConfig::AlphaModifier;
        const Pica::TexturingRegs::TevStageConfig stage = config.texture.tev_stages[index];
        const bool force_s3 = (index == 0 && source == Source::Previous);
        const std::string s = GetTevSourceExpr(force_s3 ? stage.alpha_source3.Value() : source, index);
        const char* one = use_fp16 ? "1.0h" : "1.0f";
        switch (modifier) {
        case AlphaModifier::SourceAlpha:
            return fmt::format("({}).a", s);
        case AlphaModifier::OneMinusSourceAlpha:
            return fmt::format("({} - ({}).a)", one, s);
        case AlphaModifier::SourceRed:
            return fmt::format("({}).r", s);
        case AlphaModifier::OneMinusSourceRed:
            return fmt::format("({} - ({}).r)", one, s);
        case AlphaModifier::SourceGreen:
            return fmt::format("({}).g", s);
        case AlphaModifier::OneMinusSourceGreen:
            return fmt::format("({} - ({}).g)", one, s);
        case AlphaModifier::SourceBlue:
            return fmt::format("({}).b", s);
        case AlphaModifier::OneMinusSourceBlue:
            return fmt::format("({} - ({}).b)", one, s);
        default:
            return one;
        }
    }

    std::string CombineExpr(TevStageConfig::Operation op, const char* r1, const char* r2,
                            const char* r3, bool is_color) const {
        using Operation = TevStageConfig::Operation;
        const char* half_lit = use_fp16 ? "0.5h" : "0.5f";
        const char* half_val = is_color ? (use_fp16 ? "half3(0.5h)" : "float3(0.5f)") : half_lit;
        const char* one_val = is_color ? (use_fp16 ? "half3(1.0h)" : "float3(1.0f)")
                                       : (use_fp16 ? "1.0h" : "1.0f");
        const char* zero_val = is_color ? (use_fp16 ? "half3(0.0h)" : "float3(0.0f)")
                                        : (use_fp16 ? "0.0h" : "0.0f");
        const char* dot_vec = use_fp16 ? "half3" : "float3";
        const char* four_lit = use_fp16 ? "4.0h" : "4.0f";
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
            return is_color ? fmt::format("{}({} * dot({} - {}, {} - {}))", dot_vec, four_lit, r1,
                                          half_lit, r2, half_lit)
                            : (use_fp16 ? "0.0h" : "0.0f");
        default:
            return zero_val;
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
            const char* scalar_t = use_fp16 ? "half" : "float";
            const char* vec3_t = use_fp16 ? "half3" : "float3";
            const char* vec4_t = use_fp16 ? "half4" : "float4";
            const char* round_fn = use_fp16 ? "byteround_h" : "byteround_f";
            const char* round3_fn = use_fp16 ? "byteround3_h" : "byteround3";
            out += "    {\n";
            out += fmt::format("        const {} c1 = {};\n", vec3_t,
                               GetColorModifierExpr(stage.color_modifier1, stage.color_source1, index));
            if (OpUsesArg2(stage.color_op)) {
                out += fmt::format(
                    "        const {} c2 = {};\n", vec3_t,
                    GetColorModifierExpr(stage.color_modifier2, stage.color_source2, index));
            }
            if (OpUsesArg3(stage.color_op)) {
                out += fmt::format(
                    "        const {} c3 = {};\n", vec3_t,
                    GetColorModifierExpr(stage.color_modifier3, stage.color_source3, index));
            }
            out += fmt::format(
                "        {} color_output = {}(saturate({}));\n", vec3_t, round3_fn,
                CombineExpr(stage.color_op, "c1", "c2", "c3", true));
            if (stage.color_op == TevStageConfig::Operation::Dot3_RGBA) {
                out += fmt::format("        {} alpha_output = color_output.x;\n", scalar_t);
            } else {
                out += fmt::format("        const {} a1 = {};\n", scalar_t,
                                   GetAlphaModifierExpr(stage.alpha_modifier1, stage.alpha_source1, index));
                if (OpUsesArg2(stage.alpha_op)) {
                    out += fmt::format(
                        "        const {} a2 = {};\n", scalar_t,
                        GetAlphaModifierExpr(stage.alpha_modifier2, stage.alpha_source2, index));
                }
                if (OpUsesArg3(stage.alpha_op)) {
                    out += fmt::format(
                        "        const {} a3 = {};\n", scalar_t,
                        GetAlphaModifierExpr(stage.alpha_modifier3, stage.alpha_source3, index));
                }
                out += fmt::format(
                    "        {} alpha_output = {}(saturate({}));\n", scalar_t, round_fn,
                    CombineExpr(stage.alpha_op, "a1", "a2", "a3", false));
            }
            const int scale_vec = index / 2;
            const int scale_c_comp = (index % 2) * 2;
            const int scale_a_comp = scale_c_comp + 1;
            const std::string c_scale =
                use_fp16 ? fmt::format("half(fs_data.tev_scale[{}][{}])", scale_vec, scale_c_comp)
                         : fmt::format("fs_data.tev_scale[{}][{}]", scale_vec, scale_c_comp);
            const std::string a_scale =
                use_fp16 ? fmt::format("half(fs_data.tev_scale[{}][{}])", scale_vec, scale_a_comp)
                         : fmt::format("fs_data.tev_scale[{}][{}]", scale_vec, scale_a_comp);
            out += fmt::format("        color_output = saturate(color_output * {});\n", c_scale);
            out += fmt::format("        alpha_output = saturate(alpha_output * {});\n", a_scale);
            out += fmt::format("        combiner_output = {}(color_output, alpha_output);\n",
                               vec4_t);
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
        if (config.framebuffer.shadow_rendering ||
            config.framebuffer.alpha_test_func == CompareFunc::Always) {
            return;
        }
        out += fmt::format(R"(
    if (fs_dyn.alpha_test_func != {}u) {{
        if (fs_dyn.alpha_test_func == {}u) {{
            discard_fragment();
        }} else {{
            const int alpha_int = int(round(float(combiner_output.a) * 255.0f));
            bool alpha_pass = true;
            switch (fs_dyn.alpha_test_func) {{
            case {}u: alpha_pass = (alpha_int == fs_data.alphatest_ref); break;
            case {}u: alpha_pass = (alpha_int != fs_data.alphatest_ref); break;
            case {}u: alpha_pass = (alpha_int < fs_data.alphatest_ref); break;
            case {}u: alpha_pass = (alpha_int <= fs_data.alphatest_ref); break;
            case {}u: alpha_pass = (alpha_int > fs_data.alphatest_ref); break;
            case {}u: alpha_pass = (alpha_int >= fs_data.alphatest_ref); break;
            default: break;
            }}
            if (!alpha_pass) {{
                discard_fragment();
            }}
        }}
    }}
)",
                           static_cast<u32>(CompareFunc::Always),
                           static_cast<u32>(CompareFunc::Never),
                           static_cast<u32>(CompareFunc::Equal),
                           static_cast<u32>(CompareFunc::NotEqual),
                           static_cast<u32>(CompareFunc::LessThan),
                           static_cast<u32>(CompareFunc::LessThanOrEqual),
                           static_cast<u32>(CompareFunc::GreaterThan),
                           static_cast<u32>(CompareFunc::GreaterThanOrEqual));
    }

    static std::string BlendFactorExpr(Pica::FramebufferRegs::BlendFactor factor, const char* is_rgb,
                                       bool fp16) {
        using BlendFactor = Pica::FramebufferRegs::BlendFactor;
        const char* vec3_t = fp16 ? "half3" : "float3";
        const char* zero_lit = fp16 ? "0.0h" : "0.0f";
        const char* one_lit = fp16 ? "1.0h" : "1.0f";
        switch (factor) {
        case BlendFactor::Zero:
            return fmt::format("{}({})", vec3_t, zero_lit);
        case BlendFactor::One:
            return fmt::format("{}({})", vec3_t, one_lit);
        case BlendFactor::SourceColor:
            return "src.rgb";
        case BlendFactor::OneMinusSourceColor:
            return fmt::format("({} - src.rgb)", one_lit);
        case BlendFactor::DestColor:
            return "dst.rgb";
        case BlendFactor::OneMinusDestColor:
            return fmt::format("({} - dst.rgb)", one_lit);
        case BlendFactor::SourceAlpha:
            return fmt::format("{}(src.a)", vec3_t);
        case BlendFactor::OneMinusSourceAlpha:
            return fmt::format("{}({} - src.a)", vec3_t, one_lit);
        case BlendFactor::DestAlpha:
            return fmt::format("{}(dst.a)", vec3_t);
        case BlendFactor::OneMinusDestAlpha:
            return fmt::format("{}({} - dst.a)", vec3_t, one_lit);
        case BlendFactor::ConstantColor:
            return fp16 ? "half3(fs_data.blend_color.rgb)" : "fs_data.blend_color.rgb";
        case BlendFactor::OneMinusConstantColor:
            return fp16 ? "(1.0h - half3(fs_data.blend_color.rgb))"
                        : "(1.0f - fs_data.blend_color.rgb)";
        case BlendFactor::ConstantAlpha:
            return fp16 ? "half3(half(fs_data.blend_color.a))" : "float3(fs_data.blend_color.a)";
        case BlendFactor::OneMinusConstantAlpha:
            return fp16 ? "half3(1.0h - half(fs_data.blend_color.a))"
                        : "float3(1.0f - fs_data.blend_color.a)";
        case BlendFactor::SourceAlphaSaturate:
            return fmt::format("{}(min(src.a, {} - dst.a))", vec3_t, one_lit);
        default:
            (void)is_rgb;
            return fmt::format("{}({})", vec3_t, one_lit);
        }
    }

    static std::string AlphaBlendFactorExpr(Pica::FramebufferRegs::BlendFactor factor, bool fp16) {
        using BlendFactor = Pica::FramebufferRegs::BlendFactor;
        const char* zero_lit = fp16 ? "0.0h" : "0.0f";
        const char* one_lit = fp16 ? "1.0h" : "1.0f";
        switch (factor) {
        case BlendFactor::Zero:
            return zero_lit;
        case BlendFactor::One:
        case BlendFactor::SourceAlphaSaturate:
            return one_lit;
        case BlendFactor::SourceColor:
        case BlendFactor::SourceAlpha:
            return "src.a";
        case BlendFactor::OneMinusSourceColor:
        case BlendFactor::OneMinusSourceAlpha:
            return fmt::format("({} - src.a)", one_lit);
        case BlendFactor::DestColor:
        case BlendFactor::DestAlpha:
            return "dst.a";
        case BlendFactor::OneMinusDestColor:
        case BlendFactor::OneMinusDestAlpha:
            return fmt::format("({} - dst.a)", one_lit);
        case BlendFactor::ConstantColor:
        case BlendFactor::ConstantAlpha:
            return fp16 ? "half(fs_data.blend_color.a)" : "fs_data.blend_color.a";
        case BlendFactor::OneMinusConstantColor:
        case BlendFactor::OneMinusConstantAlpha:
            return fp16 ? "(1.0h - half(fs_data.blend_color.a))" : "(1.0f - fs_data.blend_color.a)";
        default:
            return one_lit;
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
            const uint stencil = uint(round(clamp(float(combiner_output.g), 0.0f, 1.0f) * 255.0f));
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
            out += fmt::format(R"(
    if (fs_dyn.fog_mode == {}u) {{
        const float fog_index = ((fs_dyn.fog_flip != 0u) ? (1.0f - depth) : depth) * 128.0f;
        const float fog_i = clamp(floor(fog_index), 0.0f, 127.0f);
        const float fog_f = fog_index - fog_i;
        const float2 fog_entry = texture_buffer_lut_lf[fs_data.fog_lut_offset + int(fog_i)];
        const float fog_factor = saturate(fma(fog_entry.y, fog_f, fog_entry.x));
        combiner_output.rgb = {};
    }}
)",
                               static_cast<u32>(Pica::TexturingRegs::FogMode::Fog),
                               use_fp16 ? "mix(half3(fs_data.fog_color), combiner_output.rgb, half(fog_factor))"
                                        : "mix(fs_data.fog_color, combiner_output.rgb, fog_factor)");
        }

        out += use_fp16 ? R"(
    if (fs_dyn.trunc_enable != 0u) {
        const float4 color_8bit = round(float4(combiner_output) * 255.0f);
        const float4 field = floor(color_8bit / fs_dyn.trunc_divisor);
        const float4 low_bits = floor(field / fs_dyn.trunc_low_divisor);
        combiner_output = half4((field * fs_dyn.trunc_multiplier + low_bits) * (1.0f / 255.0f));
    }
)"
                        : R"(
    if (fs_dyn.trunc_enable != 0u) {
        const float4 color_8bit = round(combiner_output * 255.0f);
        const float4 field = floor(color_8bit / fs_dyn.trunc_divisor);
        const float4 low_bits = floor(field / fs_dyn.trunc_low_divisor);
        combiner_output = (field * fs_dyn.trunc_multiplier + low_bits) * (1.0f / 255.0f);
    }
)";

        if (!blend.has_color_attachment) {
            return;
        }

        if (!blend.NeedsShaderBlendOrLogicOp()) {
            out += use_fp16 ? "    out.color = float4(combiner_output);\n"
                            : "    out.color = combiner_output;\n";
            return;
        }

        if (blend.NeedsLogicOpEmulation()) {
            const bool reads_dst = blend.NeedsLogicOpDstRead();
            if (reads_dst && !profile.has_gl_ext_framebuffer_fetch) {
                out += "    const float4 dst_color = color_buffer_copy.read(uint2(in.position.xy));\n";
            }
            const std::string dst_init = reads_dst ? "saturate(dst_color)" : "float4(0.0f)";
            out += use_fp16 ? "    const float4 src = saturate(float4(combiner_output));\n"
                            : "    const float4 src = saturate(combiner_output);\n";
            out += fmt::format("    const float4 dst = {};\n", dst_init);
            out += R"(
    const uint4 src_u = uint4(round(src * 255.0f));
    const uint4 dst_u = uint4(round(dst * 255.0f));
    uint4 res_u = src_u;
    switch (fs_dyn.logic_op) {
    case 0u:  res_u = uint4(0u); break;
    case 1u:  res_u = (src_u & dst_u); break;
    case 2u:  res_u = (src_u & ~dst_u); break;
    case 3u:  res_u = src_u; break;
    case 4u:  res_u = uint4(255u); break;
    case 5u:  res_u = (~src_u & 0xFFu); break;
    case 6u:  res_u = dst_u; break;
    case 7u:  res_u = (~dst_u & 0xFFu); break;
    case 8u:  res_u = (~(src_u & dst_u) & 0xFFu); break;
    case 9u:  res_u = (src_u | dst_u); break;
    case 10u: res_u = (~(src_u | dst_u) & 0xFFu); break;
    case 11u: res_u = (src_u ^ dst_u); break;
    case 12u: res_u = (~(src_u ^ dst_u) & 0xFFu); break;
    case 13u: res_u = (~src_u & dst_u); break;
    case 14u: res_u = (src_u | (~dst_u & 0xFFu)); break;
    case 15u: res_u = ((~src_u & 0xFFu) | dst_u); break;
    default:  res_u = src_u; break;
    }
    out.color = float4(res_u & 0xFFu) * (1.0f / 255.0f);
)";
            return;
        }

        if (!profile.has_gl_ext_framebuffer_fetch) {
            out += "    const float4 dst_color = color_buffer_copy.read(uint2(in.position.xy));\n";
        }
        out += use_fp16 ? "    const float4 src = saturate(float4(combiner_output));\n"
                        : "    const float4 src = saturate(combiner_output);\n";
        out += "    const float4 dst = saturate(dst_color);\n";

        // Factor-weighted blend emulation (Min/Max or mixed shader blending) stays FP32 for
        // exact 0-LSB parity with Metal fixed-function hardware blending.
        if (blend.NeedsColorBlendEmulation()) {
            out += fmt::format("    const float3 sf_rgb = {};\n",
                               BlendFactorExpr(blend.src_color_factor, "rgb", false));
            out += fmt::format("    const float3 df_rgb = {};\n",
                               BlendFactorExpr(blend.dst_color_factor, "rgb", false));
            out += fmt::format("    out.color.rgb = {};\n",
                               BlendEqExpr(blend.color_blend_eq, "src.rgb", "sf_rgb", "dst.rgb",
                                           "df_rgb"));
        } else {
            out += use_fp16 ? "    out.color.rgb = float3(combiner_output.rgb);\n"
                            : "    out.color.rgb = combiner_output.rgb;\n";
        }
        if (blend.NeedsAlphaBlendEmulation()) {
            out += fmt::format("    const float sf_a = {};\n",
                               AlphaBlendFactorExpr(blend.src_alpha_factor, false));
            out += fmt::format("    const float df_a = {};\n",
                               AlphaBlendFactorExpr(blend.dst_alpha_factor, false));
            out += fmt::format("    out.color.a = {};\n",
                               BlendEqExpr(blend.alpha_blend_eq, "src.a", "sf_a", "dst.a", "df_a"));
        } else {
            out += use_fp16 ? "    out.color.a = float(combiner_output.a);\n"
                            : "    out.color.a = combiner_output.a;\n";
        }
    }

    const FSConfig& config;
    const MetalBlendConfig& blend;
    const Profile& profile;
    bool use_fp16 = true;
};

} // namespace

MetalFSDynamicUniforms BuildFSDynamicUniforms(const Pica::RegsInternal& regs,
                                              bool has_color_attachment,
                                              bool has_depth_attachment,
                                              bool accurate_color_truncation) {
    (void)has_depth_attachment;
    MetalFSDynamicUniforms out{};
    const bool is_shadow = regs.framebuffer.IsShadowRendering();
    const auto& om = regs.framebuffer.output_merger;

    out.alpha_test_func = static_cast<u32>(
        (!is_shadow && om.alpha_test.enable != 0)
            ? om.alpha_test.func.Value()
            : Pica::FramebufferRegs::CompareFunc::Always);
    // ScissorTestMode::Include is enforced by the hardware scissor rect in the rasterizer; only
    // Exclude still needs the shader-side (dynamic) discard check.
    const auto scissor_mode = regs.rasterizer.scissor_test.mode.Value();
    out.scissor_test_mode =
        scissor_mode == Pica::RasterizerRegs::ScissorMode::Include
            ? static_cast<u32>(Pica::RasterizerRegs::ScissorMode::Disabled)
            : static_cast<u32>(scissor_mode);
    out.fog_mode = is_shadow ? 0u : static_cast<u32>(regs.texturing.fog_mode.Value());
    out.fog_flip =
        (regs.texturing.fog_mode == Pica::TexturingRegs::FogMode::Fog &&
         regs.texturing.fog_flip != 0)
            ? 1u
            : 0u;

    if (!is_shadow && has_color_attachment && accurate_color_truncation) {
        const Pica::Shader::FramebufferConfig fb_cfg{regs, true};
        const auto color_format = fb_cfg.color_format.Value();
        if (color_format == Pica::FramebufferRegs::ColorFormat::RGB565 ||
            color_format == Pica::FramebufferRegs::ColorFormat::RGB5A1 ||
            color_format == Pica::FramebufferRegs::ColorFormat::RGBA4) {
            const auto factors = fb_cfg.GetColorTruncation();
            out.trunc_enable = 1u;
            for (std::size_t i = 0; i < 4; ++i) {
                out.trunc_divisor[i] = static_cast<f32>(factors.divisor[i]);
                out.trunc_low_divisor[i] = static_cast<f32>(factors.low_divisor[i]);
                out.trunc_multiplier[i] = static_cast<f32>(factors.multiplier[i]);
            }
        }
    }

    using WrapMode = Pica::TexturingRegs::TextureConfig::WrapMode;
    const auto pica_textures = regs.texturing.GetTextures();
    u32 border_mask = 0;
    for (u32 i = 0; i < 3; ++i) {
        if (pica_textures[i].config.wrap_s == WrapMode::ClampToBorder) {
            border_mask |= 1u << (i * 2u);
        }
        if (pica_textures[i].config.wrap_t == WrapMode::ClampToBorder) {
            border_mask |= 1u << (i * 2u + 1u);
        }
    }
    out.tex_border_enable_mask = border_mask;

    out.logic_op = static_cast<u32>(
        (!is_shadow && has_color_attachment && om.alphablend_enable == 0)
            ? om.logic_op.Value()
            : Pica::FramebufferRegs::LogicOp::Copy);

    if (regs.texturing.main_config.texture3_enable != 0) {
        out.proctex_lut_width = static_cast<s32>(regs.texturing.proctex_lut.width.Value());
        out.proctex_lut_offset0 = static_cast<s32>(regs.texturing.proctex_lut_offset.level0.Value());
        out.proctex_lut_offset1 = static_cast<s32>(regs.texturing.proctex_lut_offset.level1.Value());
        out.proctex_lut_offset2 = static_cast<s32>(regs.texturing.proctex_lut_offset.level2.Value());
        out.proctex_lut_offset3 = static_cast<s32>(regs.texturing.proctex_lut_offset.level3.Value());
    }

    return out;
}

bool IsTexture0ReadByTevOrLighting(const Pica::RegsInternal& regs) noexcept {
    using TevStageConfig = Pica::TexturingRegs::TevStageConfig;
    using Operation = TevStageConfig::Operation;
    using Source = TevStageConfig::Source;
    using ColorModifier = TevStageConfig::ColorModifier;
    using AlphaModifier = TevStageConfig::AlphaModifier;

    const auto op_uses_arg2 = [](Operation op) { return op != Operation::Replace; };
    const auto op_uses_arg3 = [](Operation op) {
        return op == Operation::Lerp || op == Operation::MultiplyThenAdd ||
               op == Operation::AddThenMultiply;
    };

    std::bitset<16> sources_read{};
    const auto stages = regs.texturing.GetTevStages();
    for (int index = 0; index < 6; ++index) {
        const TevStageConfig& stage = stages[index];
        const bool is_passthrough =
            stage.color_op == Operation::Replace && stage.alpha_op == Operation::Replace &&
            stage.color_source1 == Source::Previous &&
            stage.alpha_source1 == Source::Previous &&
            stage.color_modifier1 == ColorModifier::SourceColor &&
            stage.alpha_modifier1 == AlphaModifier::SourceAlpha &&
            stage.GetColorMultiplier() == 1 && stage.GetAlphaMultiplier() == 1;
        if (is_passthrough) {
            continue;
        }
        const auto record_color = [&](Source src) {
            sources_read.set(static_cast<u32>(
                (index == 0 && src == Source::Previous) ? stage.color_source3.Value() : src));
        };
        const auto record_alpha = [&](Source src) {
            sources_read.set(static_cast<u32>(
                (index == 0 && src == Source::Previous) ? stage.alpha_source3.Value() : src));
        };
        record_color(stage.color_source1.Value());
        if (op_uses_arg2(stage.color_op)) {
            record_color(stage.color_source2.Value());
        }
        if (op_uses_arg3(stage.color_op)) {
            record_color(stage.color_source3.Value());
        }
        if (stage.color_op != Operation::Dot3_RGBA) {
            record_alpha(stage.alpha_source1.Value());
            if (op_uses_arg2(stage.alpha_op)) {
                record_alpha(stage.alpha_source2.Value());
            }
            if (op_uses_arg3(stage.alpha_op)) {
                record_alpha(stage.alpha_source3.Value());
            }
        }
    }
    if (sources_read[static_cast<u32>(Source::Texture0)]) {
        return true;
    }

    if (regs.lighting.disable == 0) {
        using BumpMode = Pica::LightingRegs::LightingBumpMode;
        const auto bump_mode = regs.lighting.config0.bump_mode.Value();
        if (bump_mode == BumpMode::NormalMap || bump_mode == BumpMode::TangentMap) {
            if (regs.lighting.config0.bump_selector == 0) {
                return true;
            }
        }
        if (regs.lighting.config0.enable_shadow != 0 &&
            regs.lighting.config0.shadow_selector == 0) {
            return true;
        }
    }
    return false;
}

MetalUberFSUniforms BuildUberFSUniforms(const Pica::RegsInternal& regs, u32 color_write_mask,
                                        bool has_color_attachment, bool has_depth_attachment) {
    (void)has_depth_attachment;
    MetalUberFSUniforms out{};
    const auto& tx = regs.texturing;
    const auto& om = regs.framebuffer.output_merger;
    const auto& ab = om.alpha_blending;

    // Never let a stale cube/shadow type leak into the uber shader. Unit 0 is only meaningful
    // when it is enabled and an active TEV stage or lighting selector actually reads it;
    // otherwise advertise the canonical Disabled value (fast and generic uber FS both read it).
    out.texture0_type = (tx.main_config.texture0_enable != 0 &&
                         IsTexture0ReadByTevOrLighting(regs))
                            ? static_cast<u32>(tx.texture0.type.Value())
                            : static_cast<u32>(Pica::TexturingRegs::TextureConfig::TextureType::Disabled);
    out.texture2_use_coord1 = tx.main_config.texture2_use_coord1 != 0 ? 1u : 0u;
    out.depth_w_buffering =
        regs.rasterizer.depthmap_enable == Pica::RasterizerRegs::DepthBuffering::WBuffering ? 1u
                                                                                            : 0u;
    out.use_hw_depth =
        (!regs.framebuffer.IsShadowRendering() && ComputeHardwareDepthRange(regs).use_hw_depth)
            ? 1u
            : 0u;
    out.shadow_texture_orthographic = tx.shadow.orthographic != 0 ? 1u : 0u;
    out.combiner_buffer_input =
        tx.tev_combiner_buffer_input.update_mask_rgb.Value() |
        (tx.tev_combiner_buffer_input.update_mask_a.Value() << 4u);

    Pica::Shader::LightConfig lc{regs.lighting};
    lc.Normalize();
    out.lighting_enable = lc.enable ? 1u : 0u;
    out.lighting_src_num = lc.enable ? lc.src_num.Value() : 0u;
    out.lighting_config = static_cast<u32>(lc.config.Value());
    out.lighting_bump_mode = static_cast<u32>(lc.bump_mode.Value());
    out.lighting_bump_selector = lc.bump_selector.Value();
    out.lighting_bump_renorm = lc.bump_renorm ? 1u : 0u;
    out.lighting_clamp_highlights = lc.clamp_highlights ? 1u : 0u;

    out.lighting_alpha_flags =
        (lc.enable_primary_alpha ? (1u << 0) : 0u) |
        (lc.enable_secondary_alpha ? (1u << 1) : 0u) |
        (lc.enable_shadow ? (1u << 2) : 0u) |
        (lc.shadow_primary ? (1u << 3) : 0u) |
        (lc.shadow_secondary ? (1u << 4) : 0u) |
        (lc.shadow_invert ? (1u << 5) : 0u) |
        (lc.shadow_alpha ? (1u << 6) : 0u) |
        ((lc.shadow_selector.Value() & 0x3u) << 8) |
        (lc.spot_atten ? (1u << 10) : 0u);

    using Sampler = Pica::LightingRegs::LightingSampler;
    const auto pack_lut = [&](const Pica::Shader::LutConfig& lut, Sampler sampler) -> u32 {
        const bool active =
            lut.enable != 0 &&
            Pica::LightingRegs::IsLightingSamplerSupported(lc.config, sampler);
        return (active ? 1u : 0u) |
               ((lut.abs_input != 0) ? (1u << 1) : 0u) |
               ((static_cast<u32>(lut.type.Value()) & 0xFu) << 4);
    };
    out.lighting_luts[0] = pack_lut(lc.lut_d0, Sampler::Distribution0);
    out.lighting_luts[1] = pack_lut(lc.lut_d1, Sampler::Distribution1);
    out.lighting_luts[2] = pack_lut(lc.lut_sp, Sampler::SpotlightAttenuation);
    out.lighting_luts[3] = pack_lut(lc.lut_fr, Sampler::Fresnel);
    out.lighting_luts[4] = pack_lut(lc.lut_rr, Sampler::ReflectRed);
    out.lighting_luts[5] = pack_lut(lc.lut_rg, Sampler::ReflectGreen);
    out.lighting_luts[6] = pack_lut(lc.lut_rb, Sampler::ReflectBlue);

    for (std::size_t i = 0; i < 8; ++i) {
        const auto& l = lc.lights[i];
        out.lighting_lights[i] =
            (l.num.Value() & 0x7u) |
            (l.directional ? (1u << 3) : 0u) |
            (l.two_sided_diffuse ? (1u << 4) : 0u) |
            (l.dist_atten_enable ? (1u << 5) : 0u) |
            (l.geometric_factor_0 ? (1u << 6) : 0u) |
            (l.geometric_factor_1 ? (1u << 7) : 0u) |
            (l.shadow_enable ? (1u << 8) : 0u);
    }

    const Pica::Shader::ProcTexConfig pt{tx};
    out.proctex_enable = pt.enable ? 1u : 0u;
    out.proctex_coord = pt.coord.Value();
    out.proctex_filter = static_cast<u32>(pt.lut_filter.Value());
    out.proctex_u_clamp = static_cast<u32>(pt.u_clamp.Value());
    out.proctex_v_clamp = static_cast<u32>(pt.v_clamp.Value());
    out.proctex_color_combiner = static_cast<u32>(pt.color_combiner.Value());
    out.proctex_alpha_combiner = static_cast<u32>(pt.alpha_combiner.Value());
    out.proctex_flags =
        (pt.separate_alpha ? (1u << 0) : 0u) |
        (pt.noise_enable ? (1u << 1) : 0u) |
        ((static_cast<u32>(pt.u_shift.Value()) & 0x3u) << 4) |
        ((static_cast<u32>(pt.v_shift.Value()) & 0x3u) << 8);

    const auto stages = tx.GetTevStages();
    out.active_tev_stages = 0;
    for (std::size_t i = 0; i < 6; ++i) {
        out.tev_stages[i] = MetalUberTevStage{
            .sources_raw = stages[i].sources_raw,
            .modifiers_raw = stages[i].modifiers_raw,
            .ops_raw = stages[i].ops_raw,
            .scales_raw = stages[i].scales_raw,
        };
        const bool is_passthrough =
            stages[i].color_op == Pica::TexturingRegs::TevStageConfig::Operation::Replace &&
            stages[i].alpha_op == Pica::TexturingRegs::TevStageConfig::Operation::Replace &&
            stages[i].color_source1 == Pica::TexturingRegs::TevStageConfig::Source::Previous &&
            stages[i].alpha_source1 == Pica::TexturingRegs::TevStageConfig::Source::Previous &&
            stages[i].color_modifier1 ==
                Pica::TexturingRegs::TevStageConfig::ColorModifier::SourceColor &&
            stages[i].alpha_modifier1 ==
                Pica::TexturingRegs::TevStageConfig::AlphaModifier::SourceAlpha &&
            stages[i].GetColorMultiplier() == 1 && stages[i].GetAlphaMultiplier() == 1;
        if (!is_passthrough) {
            out.active_tev_stages = static_cast<u32>(i + 1);
        }
    }

    out.has_color_attachment = has_color_attachment ? 1u : 0u;
    out.alphablend_enable = om.alphablend_enable != 0 ? 1u : 0u;
    out.color_write_mask = has_color_attachment ? (color_write_mask & 0xFu) : 0u;
    out.color_blend_eq = static_cast<u32>(ab.blend_equation_rgb.Value());
    out.alpha_blend_eq = static_cast<u32>(ab.blend_equation_a.Value());
    out.src_color_factor = static_cast<u32>(ab.factor_source_rgb.Value());
    out.dst_color_factor = static_cast<u32>(ab.factor_dest_rgb.Value());
    out.src_alpha_factor = static_cast<u32>(ab.factor_source_a.Value());
    out.dst_alpha_factor = static_cast<u32>(ab.factor_dest_a.Value());

    return out;
}

MetalUberFSUniforms BuildUberFSUniforms(const Pica::RegsInternal& regs, bool has_color_attachment,
                                        bool has_depth_attachment) {
    const auto& om = regs.framebuffer.output_merger;
    u32 write_mask = 0u;
    if (has_color_attachment &&
        (om.alphablend_enable != 0 || om.logic_op != Pica::FramebufferRegs::LogicOp::NoOp) &&
        regs.framebuffer.framebuffer.allow_color_write != 0) {
        write_mask = (om.depth_color_mask >> 8) & 0xFu;
    }
    return BuildUberFSUniforms(regs, write_mask, has_color_attachment, has_depth_attachment);
}

bool CanUseUberFragmentShader(const Pica::RegsInternal& regs, bool supports_framebuffer_fetch,
                                bool has_color_attachment, bool has_depth_attachment,
                                bool supports_rog) noexcept {
    if (!supports_framebuffer_fetch) {
        return false;
    }
    if (regs.framebuffer.IsShadowRendering()) {
        return supports_rog;
    }
    if (!has_color_attachment && !has_depth_attachment) {
        return false;
    }
    return true;
}

std::string GenerateUberFragmentShader(bool supports_rog) {
    std::string out = "#include <metal_stdlib>\nusing namespace metal;\n\n";
    AppendCommonFSStructsAndHelpers(out, true);

    out += R"(
constant bool fc_use_fp16_raw [[function_constant(0)]];
constant bool fc_use_fp16 = is_function_constant_defined(fc_use_fp16_raw) ? fc_use_fp16_raw : true;

struct MetalUberFSUniforms {
    uint texture0_type;
    uint texture2_use_coord1;
    uint depth_w_buffering;
    uint shadow_texture_orthographic;

    uint combiner_buffer_input;
    uint lighting_enable;
    uint lighting_src_num;
    uint lighting_config;

    uint lighting_bump_mode;
    uint lighting_bump_selector;
    uint lighting_bump_renorm;
    uint lighting_clamp_highlights;

    uint lighting_alpha_flags;
    uint proctex_enable;
    uint proctex_coord;
    uint proctex_filter;

    uint proctex_u_clamp;
    uint proctex_v_clamp;
    uint proctex_color_combiner;
    uint proctex_alpha_combiner;

    uint proctex_flags;
    uint alphablend_enable;
    uint color_write_mask;
    uint has_color_attachment;

    uint color_blend_eq;
    uint alpha_blend_eq;
    uint src_color_factor;
    uint dst_color_factor;

    uint src_alpha_factor;
    uint dst_alpha_factor;
    uint use_hw_depth;
    uint active_tev_stages;

    uint lighting_luts[8];
    uint lighting_lights[8];
    uint4 tev_stages[6];
};

struct FSOutColorDepth {
    float4 color [[color(0)]];
    float depth [[depth(any)]];
};

struct FSOutColor {
    float4 color [[color(0)]];
};

struct FSOutDepth {
    float depth [[depth(any)]];
};

inline float4 uber_apply_border2d(float4 color, float2 uv, uint unit,
                                  constant FSUniformData& fs_data,
                                  constant MetalFSDynamicUniforms& fs_dyn) {
    const uint bits = (fs_dyn.tex_border_enable_mask >> (unit * 2u)) & 0x3u;
    if (((bits & 1u) != 0u && (uv.x < 0.0f || uv.x > 1.0f)) ||
        ((bits & 2u) != 0u && (uv.y < 0.0f || uv.y > 1.0f))) {
        return fs_data.tex_border_color[unit];
    }
    return color;
}

inline float2 uber_maybe_flip_uv(float2 uv, uint unit,
                                 constant MetalFSDynamicUniforms& fs_dyn) {
    if (((fs_dyn.tex_border_enable_mask >> (8u + unit)) & 1u) != 0u) {
        uv.y = 1.0f - uv.y;
    }
    return uv;
}

inline float4 uber_sample_tex0_typed(texture2d<float> tex0, sampler samp0, float2 uv, float w,
                                     constant FSUniformData& fs_data,
                                     constant MetalFSDynamicUniforms& fs_dyn, uint tex0_type) {
    const float2 coord = uber_maybe_flip_uv((tex0_type == 3u) ? (uv / w) : uv, 0u, fs_dyn);
    const float4 c = tex0.sample(samp0, coord, bias(fs_data.tex_lod_bias[0]));
    return uber_apply_border2d(c, coord, 0u, fs_data, fs_dyn);
}

inline float4 uber_sample_tex0_typed(texturecube<float> tex0, sampler samp0, float2 uv, float w,
                                     constant FSUniformData& fs_data,
                                     constant MetalFSDynamicUniforms&, uint) {
    return tex0.sample(samp0, float3(uv, w), bias(fs_data.tex_lod_bias[0]));
}

inline float4 uber_sample_shadow_cube(float2 uv_xy, float z_w,
                                      constant FSUniformData& fs_data,
                                      texture2d<uint> shadow_px, texture2d<uint> shadow_nx,
                                      texture2d<uint> shadow_py, texture2d<uint> shadow_ny,
                                      texture2d<uint> shadow_pz, texture2d<uint> shadow_nz) {
    const float3 dir = float3(uv_xy, z_w);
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
            s = sample_shadow_2d(shadow_px, uv, z_val);
        } else {
            uv = float2(dir.z, -dir.y) / major * 0.5f + 0.5f;
            s = sample_shadow_2d(shadow_nx, uv, z_val);
        }
    } else if (adir.y >= adir.z) {
        major = adir.y;
        z_val = uint(max(int(min(major, 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias, 0));
        if (dir.y >= 0.0f) {
            uv = float2(dir.x, dir.z) / major * 0.5f + 0.5f;
            s = sample_shadow_2d(shadow_py, uv, z_val);
        } else {
            uv = float2(dir.x, -dir.z) / major * 0.5f + 0.5f;
            s = sample_shadow_2d(shadow_ny, uv, z_val);
        }
    } else {
        major = adir.z;
        z_val = uint(max(int(min(major, 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias, 0));
        if (dir.z >= 0.0f) {
            uv = float2(dir.x, -dir.y) / major * 0.5f + 0.5f;
            s = sample_shadow_2d(shadow_pz, uv, z_val);
        } else {
            uv = float2(-dir.x, -dir.y) / major * 0.5f + 0.5f;
            s = sample_shadow_2d(shadow_nz, uv, z_val);
        }
    }
    return float4(s);
}

inline float uber_proctex_clamp(float val, uint mode) {
    switch (mode) {
    case 0u: return (val > 1.0f) ? 0.0f : val;
    case 1u: return min(val, 1.0f);
    case 2u: return fract(val);
    case 3u: return ((int(floor(val)) & 1) != 0) ? (1.0f - fract(val)) : fract(val);
    case 4u: return (val > 0.5f) ? 1.0f : 0.0f;
    default: return val;
    }
}

inline float uber_proctex_combine(float u, float v, uint mode) {
    switch (mode) {
    case 0u: return u;
    case 1u: return u * u;
    case 2u: return v;
    case 3u: return v * v;
    case 4u: return 0.5f * (u + v);
    case 5u: return 0.5f * (u * u + v * v);
    case 6u: return min(sqrt(u * u + v * v), 1.0f);
    case 7u: return min(u, v);
    case 8u: return max(u, v);
    case 9u: return min(0.5f * (u + v + sqrt(u * u + v * v)), 1.0f);
    default: return 0.0f;
    }
}

inline float4 uber_eval_proctex(FSIn in, constant FSUniformData& fs_data,
                                constant float2* lut_rg, constant float4* lut_rgba,
                                constant MetalFSDynamicUniforms& fs_dyn,
                                constant MetalUberFSUniforms& fs_uber) {
    if (fs_uber.proctex_enable == 0u) {
        return float4(0.0f);
    }
    float2 pt_uv = in.texcoord0;
    if (fs_uber.proctex_coord == 1u) {
        pt_uv = in.texcoord1;
    } else if (fs_uber.proctex_coord == 2u) {
        pt_uv = in.texcoord2;
    }
    if ((fs_uber.proctex_flags & 2u) != 0u) {
        pt_uv += proctex_noise_coef(fs_data, lut_rg, pt_uv) * fs_data.proctex_noise_a;
    }
    float u = uber_proctex_clamp(abs(pt_uv.x), fs_uber.proctex_u_clamp);
    float v = uber_proctex_clamp(abs(pt_uv.y), fs_uber.proctex_v_clamp);

    const uint u_shift = (fs_uber.proctex_flags >> 4u) & 3u;
    if (u_shift == 1u) {
        if ((int(floor(v)) & 1) != 0) { u += 0.5f; }
    } else if (u_shift == 2u) {
        if ((int(floor(v)) & 1) == 0) { u += 0.5f; }
    }
    const uint v_shift = (fs_uber.proctex_flags >> 8u) & 3u;
    if (v_shift == 1u) {
        if ((int(floor(u)) & 1) != 0) { v += 0.5f; }
    } else if (v_shift == 2u) {
        if ((int(floor(u)) & 1) == 0) { v += 0.5f; }
    }

    float lod = 0.0f;
    if (fs_uber.proctex_filter > 1u) {
        lod = clamp(log2(max(length(float2(dfdx(pt_uv.x), dfdy(pt_uv.x))),
                             length(float2(dfdx(pt_uv.y), dfdy(pt_uv.y)))) *
                         float(fs_dyn.proctex_lut_width)) + fs_data.proctex_bias,
                    0.0f, 7.0f);
    }

    const float pt_c_coord = proctex_lookup_lut(
        lut_rg, fs_data.proctex_color_map_offset,
        uber_proctex_combine(u, v, fs_uber.proctex_color_combiner));

    const int lut_offsets[8] = {fs_dyn.proctex_lut_offset0, fs_dyn.proctex_lut_offset1,
                                fs_dyn.proctex_lut_offset2, fs_dyn.proctex_lut_offset3,
                                0xF0, 0xF8, 0xFC, 0xFE};
    const bool linear_lut = (fs_uber.proctex_filter == 1u || fs_uber.proctex_filter == 3u ||
                             fs_uber.proctex_filter == 5u);

    const auto sample_pt = [&](float coord, int level) -> float4 {
        const int cl = clamp(level, 0, 7);
        const int lw = fs_dyn.proctex_lut_width >> cl;
        const int loff = lut_offsets[cl];
        const float lc = coord * float(max(lw - 1, 0));
        if (linear_lut) {
            const int li = int(lc) + loff;
            const float lf = fract(lc);
            return lut_rgba[fs_data.proctex_lut_offset + li] +
                   lut_rgba[fs_data.proctex_diff_lut_offset + li] * lf;
        }
        const int li = int(round(lc + float(loff)));
        return lut_rgba[fs_data.proctex_lut_offset + li];
    };

    float4 pt_color;
    if (fs_uber.proctex_filter <= 1u) {
        pt_color = sample_pt(pt_c_coord, 0);
    } else if (fs_uber.proctex_filter == 2u || fs_uber.proctex_filter == 3u) {
        pt_color = sample_pt(pt_c_coord, int(round(lod)));
    } else {
        const int lod_i = int(floor(lod));
        const float lod_f = fract(lod);
        pt_color = mix(sample_pt(pt_c_coord, lod_i), sample_pt(pt_c_coord, lod_i + 1), lod_f);
    }

    if ((fs_uber.proctex_flags & 1u) != 0u) {
        pt_color.a = proctex_lookup_lut(
            lut_rg, fs_data.proctex_alpha_map_offset,
            uber_proctex_combine(u, v, fs_uber.proctex_alpha_combiner));
    }
    return pt_color;
}

template <bool AllowShadowTex0, typename Tex0T>
inline float4 uber_sample_tex(uint unit, thread bool* tex_sampled, thread float4* tex_val,
                              FSIn in, Tex0T tex0, texture2d<float> tex1, texture2d<float> tex2,
                              texture2d<uint> shadow_px, texture2d<uint> shadow_nx,
                              texture2d<uint> shadow_py, texture2d<uint> shadow_ny,
                              texture2d<uint> shadow_pz, texture2d<uint> shadow_nz,
                              sampler samp0, sampler samp1, sampler samp2,
                              constant FSUniformData& fs_data, constant float2* lut_rg,
                              constant float4* lut_rgba,
                              constant MetalFSDynamicUniforms& fs_dyn,
                              constant MetalUberFSUniforms& fs_uber) {
    if (tex_sampled[unit]) {
        return tex_val[unit];
    }
    tex_sampled[unit] = true;
    float4 result = float4(0.0f);
    if (unit == 0u) {
        if (fs_uber.texture0_type == 5u) {
            result = float4(0.0f);
        } else if (fs_uber.texture0_type == 2u) {
            if (AllowShadowTex0) {
                const float2 uv = (fs_uber.shadow_texture_orthographic != 0u)
                                      ? in.texcoord0
                                      : (in.texcoord0 / in.texcoord0_w);
                const int z_bias =
                    int(min(abs(in.texcoord0_w), 1.0f) * float(0xFFFFFFu)) -
                    fs_data.shadow_texture_bias;
                result = float4(sample_shadow_2d(shadow_px, uv, uint(max(z_bias, 0))));
            }
        } else if (fs_uber.texture0_type == 4u) {
            if (AllowShadowTex0) {
                result = uber_sample_shadow_cube(in.texcoord0, in.texcoord0_w, fs_data, shadow_px,
                                                 shadow_nx, shadow_py, shadow_ny, shadow_pz,
                                                 shadow_nz);
            }
        } else {
            result = uber_sample_tex0_typed(tex0, samp0, in.texcoord0, in.texcoord0_w, fs_data,
                                            fs_dyn, fs_uber.texture0_type);
        }
    } else if (unit == 1u) {
        const float2 uv1 = uber_maybe_flip_uv(in.texcoord1, 1u, fs_dyn);
        const float4 c = tex1.sample(samp1, uv1, bias(fs_data.tex_lod_bias[1]));
        result = uber_apply_border2d(c, uv1, 1u, fs_data, fs_dyn);
    } else if (unit == 2u) {
        const float2 uv2 = uber_maybe_flip_uv(
            (fs_uber.texture2_use_coord1 != 0u) ? in.texcoord1 : in.texcoord2, 2u, fs_dyn);
        const float4 c = tex2.sample(samp2, uv2, bias(fs_data.tex_lod_bias[2]));
        result = uber_apply_border2d(c, uv2, 2u, fs_data, fs_dyn);
    } else {
        result = uber_eval_proctex(in, fs_data, lut_rg, lut_rgba, fs_dyn, fs_uber);
    }
    tex_val[unit] = result;
    return result;
}

inline float uber_eval_lighting_lut(constant FSUniformData& fs_data, constant float2* lut_lf,
                                    uint lut_packed, uint sampler_idx, uint lighting_config,
                                    float3 normal, float3 tangent, float3 view_norm,
                                    float3 light_vector, float3 half_vector, float3 spot_dir,
                                    bool two_sided) {
    const uint input_type = (lut_packed >> 4u) & 0xFu;
    float idx_val = 0.0f;
    switch (input_type) {
    case 0u: idx_val = dot(normal, safe_normalize3(half_vector)); break;
    case 1u: idx_val = dot(view_norm, safe_normalize3(half_vector)); break;
    case 2u: idx_val = dot(normal, view_norm); break;
    case 3u: idx_val = dot(light_vector, normal); break;
    case 4u: idx_val = dot(light_vector, spot_dir); break;
    case 5u:
        if (lighting_config == 8u) {
            const float3 nh = safe_normalize3(half_vector);
            idx_val = dot(nh - normal * dot(normal, nh), tangent);
        }
        break;
    default:
        break;
    }
    if ((lut_packed & 2u) != 0u) {
        const float clamped = two_sided ? abs(idx_val) : max(idx_val, 0.0f);
        return lookup_lighting_lut_unsigned(fs_data, lut_lf, sampler_idx, clamped);
    }
    return lookup_lighting_lut_signed(fs_data, lut_lf, sampler_idx, idx_val);
}

template <typename T>
inline vec<T, 3> uber_apply_color_mod(vec<T, 4> s, uint mod) {
    switch (mod) {
    case 0u:  return s.rgb;
    case 1u:  return T(1.0) - s.rgb;
    case 2u:  return s.aaa;
    case 3u:  return T(1.0) - s.aaa;
    case 4u:  return s.rrr;
    case 5u:  return T(1.0) - s.rrr;
    case 8u:  return s.ggg;
    case 9u:  return T(1.0) - s.ggg;
    case 12u: return s.bbb;
    case 13u: return T(1.0) - s.bbb;
    default:  return vec<T, 3>(T(1.0));
    }
}

template <typename T>
inline T uber_apply_alpha_mod(vec<T, 4> s, uint mod) {
    switch (mod) {
    case 0u: return s.a;
    case 1u: return T(1.0) - s.a;
    case 2u: return s.r;
    case 3u: return T(1.0) - s.r;
    case 4u: return s.g;
    case 5u: return T(1.0) - s.g;
    case 6u: return s.b;
    case 7u: return T(1.0) - s.b;
    default: return T(1.0);
    }
}

template <typename T>
inline vec<T, 3> uber_combine_rgb(uint op, vec<T, 3> c1, vec<T, 3> c2, vec<T, 3> c3) {
    switch (op) {
    case 0u: return c1;
    case 1u: return c1 * c2;
    case 2u: return c1 + c2;
    case 3u: return (c1 + c2) - vec<T, 3>(T(0.5));
    case 4u: return mix(c2, c1, c3);
    case 5u: return c1 - c2;
    case 6u:
    case 7u: return vec<T, 3>(T(4.0) * dot(c1 - T(0.5), c2 - T(0.5)));
    case 8u: return fma(c1, c2, c3);
    case 9u: return min(c1 + c2, vec<T, 3>(T(1.0))) * c3;
    default: return vec<T, 3>(T(0.0));
    }
}

template <typename T>
inline T uber_combine_alpha(uint op, T a1, T a2, T a3) {
    switch (op) {
    case 0u: return a1;
    case 1u: return a1 * a2;
    case 2u: return a1 + a2;
    case 3u: return (a1 + a2) - T(0.5);
    case 4u: return mix(a2, a1, a3);
    case 5u: return a1 - a2;
    case 8u: return fma(a1, a2, a3);
    case 9u: return min(a1 + a2, T(1.0)) * a3;
    default: return T(0.0);
    }
}

template <typename T>
inline vec<T, 3> uber_blend_factor_rgb(uint factor, vec<T, 4> src, vec<T, 4> dst,
                                       constant FSUniformData& fs_data) {
    switch (factor) {
    case 0u:  return vec<T, 3>(T(0.0));
    case 1u:  return vec<T, 3>(T(1.0));
    case 2u:  return src.rgb;
    case 3u:  return T(1.0) - src.rgb;
    case 4u:  return dst.rgb;
    case 5u:  return T(1.0) - dst.rgb;
    case 6u:  return vec<T, 3>(src.a);
    case 7u:  return vec<T, 3>(T(1.0) - src.a);
    case 8u:  return vec<T, 3>(dst.a);
    case 9u:  return vec<T, 3>(T(1.0) - dst.a);
    case 10u: return vec<T, 3>(fs_data.blend_color.rgb);
    case 11u: return T(1.0) - vec<T, 3>(fs_data.blend_color.rgb);
    case 12u: return vec<T, 3>(T(fs_data.blend_color.a));
    case 13u: return vec<T, 3>(T(1.0) - T(fs_data.blend_color.a));
    case 14u: return vec<T, 3>(min(src.a, T(1.0) - dst.a));
    default:  return vec<T, 3>(T(1.0));
    }
}

template <typename T>
inline T uber_blend_factor_a(uint factor, vec<T, 4> src, vec<T, 4> dst,
                             constant FSUniformData& fs_data) {
    switch (factor) {
    case 0u:  return T(0.0);
    case 1u:
    case 14u: return T(1.0);
    case 2u:
    case 6u:  return src.a;
    case 3u:
    case 7u:  return T(1.0) - src.a;
    case 4u:
    case 8u:  return dst.a;
    case 5u:
    case 9u:  return T(1.0) - dst.a;
    case 10u:
    case 12u: return T(fs_data.blend_color.a);
    case 11u:
    case 13u: return T(1.0) - T(fs_data.blend_color.a);
    default:  return T(1.0);
    }
}

template <typename T>
inline vec<T, 3> uber_blend_eq3(uint eq, vec<T, 3> s, vec<T, 3> sf, vec<T, 3> d, vec<T, 3> df) {
    switch (eq) {
    case 0u: return saturate((s * sf) + (d * df));
    case 1u: return saturate((s * sf) - (d * df));
    case 2u: return saturate((d * df) - (s * sf));
    case 3u: return saturate(min(s * sf, d * df));
    case 4u: return saturate(max(s * sf, d * df));
    default: return s;
    }
}

template <typename T>
inline T uber_blend_eq1(uint eq, T s, T sf, T d, T df) {
    switch (eq) {
    case 0u: return saturate((s * sf) + (d * df));
    case 1u: return saturate((s * sf) - (d * df));
    case 2u: return saturate((d * df) - (s * sf));
    case 3u: return saturate(min(s * sf, d * df));
    case 4u: return saturate(max(s * sf, d * df));
    default: return s;
    }
}

template <typename T>
inline float4 uber_eval_blend(constant MetalUberFSUniforms& fs_uber,
                              constant FSUniformData& fs_data,
                              float4 src_f, float4 dst_f) {
    const vec<T, 4> src = vec<T, 4>(src_f);
    const vec<T, 4> dst = vec<T, 4>(dst_f);
    const vec<T, 3> sf_rgb = uber_blend_factor_rgb<T>(fs_uber.src_color_factor, src, dst, fs_data);
    const vec<T, 3> df_rgb = uber_blend_factor_rgb<T>(fs_uber.dst_color_factor, src, dst, fs_data);
    const T sf_a = uber_blend_factor_a<T>(fs_uber.src_alpha_factor, src, dst, fs_data);
    const T df_a = uber_blend_factor_a<T>(fs_uber.dst_alpha_factor, src, dst, fs_data);
    vec<T, 4> blended;
    blended.rgb = uber_blend_eq3<T>(fs_uber.color_blend_eq, src.rgb, sf_rgb, dst.rgb, df_rgb);
    blended.a = uber_blend_eq1<T>(fs_uber.alpha_blend_eq, src.a, sf_a, dst.a, df_a);
    return float4(blended);
}

inline float3 uber_mix_fog(float3 fog_color, float3 rgb, float fog_factor) {
    if (fc_use_fp16) {
        return float3(mix(half3(fog_color), half3(rgb), half(fog_factor)));
    }
    return mix(fog_color, rgb, fog_factor);
}

template <bool AllowShadowTex0, typename Tex0T>
inline void eval_uber_tev(FSIn in,
                          constant FSUniformData& fs_data,
                          constant float2* lut_lf,
                          constant float2* lut_rg,
                          constant float4* lut_rgba,
                          constant MetalFSDynamicUniforms& fs_dyn,
                          constant MetalUberFSUniforms& fs_uber,
                          Tex0T tex0, texture2d<float> tex1, texture2d<float> tex2,
                          texture2d<uint> shadow_px, texture2d<uint> shadow_nx,
                          texture2d<uint> shadow_py, texture2d<uint> shadow_ny,
                          texture2d<uint> shadow_pz, texture2d<uint> shadow_nz,
                          sampler samp0, sampler samp1, sampler samp2,
                          thread float4& out_combiner_output, thread float& out_depth) {
    if (fs_dyn.scissor_test_mode != 0u) {
        const int2 fb_coord = int2(in.position.xy);
        const bool in_scissor = fb_coord.x >= fs_data.scissor_x1 &&
                                fb_coord.y >= fs_data.scissor_y1 &&
                                fb_coord.x < fs_data.scissor_x2 &&
                                fb_coord.y < fs_data.scissor_y2;
        if ((fs_dyn.scissor_test_mode == 3u) ? !in_scissor : in_scissor) {
            discard_fragment();
        }
    }

    float depth;
    if (fs_uber.use_hw_depth != 0u) {
        depth = saturate(in.position.z);
    } else {
        const float z_over_w = -in.position.z;
        depth = fma(z_over_w, fs_data.depth_scale, fs_data.depth_offset);
        if (fs_uber.depth_w_buffering != 0u) {
            depth *= (1.0f / in.position.w);
        }
        depth = saturate(depth);
    }
    out_depth = depth;

    const float4 rounded_primary_color =
        clamp(round(in.primary_color * 255.0f) * (1.0f / 255.0f), 0.0f, 1.0f);
    float4 primary_fragment_color = float4(0.0f);
    float4 secondary_fragment_color = float4(0.0f);

    bool tex_sampled[4] = {false, false, false, false};
    float4 tex_val[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    const auto fetch_tex = [&](uint u) -> float4 {
        return uber_sample_tex<AllowShadowTex0>(u, tex_sampled, tex_val, in, tex0, tex1, tex2,
                                                shadow_px, shadow_nx, shadow_py, shadow_ny,
                                                shadow_pz, shadow_nz, samp0, samp1, samp2, fs_data,
                                                lut_rg, lut_rgba, fs_dyn, fs_uber);
    };

    if (fs_uber.lighting_enable != 0u) {
        float4 diffuse_sum = float4(0.0f, 0.0f, 0.0f, 1.0f);
        float4 specular_sum = float4(0.0f, 0.0f, 0.0f, 1.0f);
        float3 surface_normal = float3(0.0f, 0.0f, 1.0f);
        float3 surface_tangent = float3(1.0f, 0.0f, 0.0f);
        if (fs_uber.lighting_bump_mode != 0u) {
            float3 surf_tex = (fetch_tex(fs_uber.lighting_bump_selector).xyz * 2.0f) - 1.0f;
            if (fs_uber.lighting_bump_mode == 1u) {
                if (fs_uber.lighting_bump_renorm != 0u) {
                    surf_tex.z = sqrt(max(1.0f - dot(surf_tex.xy, surf_tex.xy), 0.0f));
                }
                surface_normal = surf_tex;
            } else {
                surface_tangent = surf_tex;
            }
        }
        const float4 normalized_normquat = safe_normalize4(in.normquat);
        const float3 normal = quaternion_rotate(normalized_normquat, surface_normal);
        const float3 tangent = quaternion_rotate(normalized_normquat, surface_tangent);
        const float3 view_norm = safe_normalize3(in.view);

        float4 shadow = float4(1.0f);
        if ((fs_uber.lighting_alpha_flags & 4u) != 0u) {
            shadow = fetch_tex((fs_uber.lighting_alpha_flags >> 8u) & 3u);
            if ((fs_uber.lighting_alpha_flags & 32u) != 0u) {
                shadow = 1.0f - shadow;
            }
        }

        const bool en_prim_a = (fs_uber.lighting_alpha_flags & 1u) != 0u;
        const bool en_sec_a = (fs_uber.lighting_alpha_flags & 2u) != 0u;
        const bool shad_prim = (fs_uber.lighting_alpha_flags & 8u) != 0u;
        const bool shad_sec = (fs_uber.lighting_alpha_flags & 16u) != 0u;
        const bool shad_alpha = (fs_uber.lighting_alpha_flags & 64u) != 0u;
        const bool spot_atten_supported = (fs_uber.lighting_alpha_flags & 1024u) != 0u;
        const uint src_num = min(fs_uber.lighting_src_num, 8u);

        for (uint li = 0u; li < src_num; ++li) {
            const uint lp = fs_uber.lighting_lights[li];
            const uint num = lp & 7u;
            const bool directional = (lp & 8u) != 0u;
            const bool two_sided = (lp & 16u) != 0u;
            const bool dist_en = (lp & 32u) != 0u;
            const bool geo0 = (lp & 64u) != 0u;
            const bool geo1 = (lp & 128u) != 0u;
            const bool shad_en = (lp & 256u) != 0u;

            constant LightSrc& light = fs_data.light_src[num];
            float3 light_vector = directional ? light.position : (light.position + in.view);
            const float light_distance = length(light_vector);
            light_vector = safe_normalize3(light_vector);
            const float3 half_vector = view_norm + light_vector;
            const float raw_dot = dot(light_vector, normal);
            const float dot_product = two_sided ? abs(raw_dot) : max(raw_dot, 0.0f);
            const float clamp_hi = (fs_uber.lighting_clamp_highlights != 0u) ? sign(dot_product) : 1.0f;
            const float3 spot_dir = float3(light.spot_direction);

            float spot_atten = 1.0f;
            if (spot_atten_supported && light.spot_atten_enable != 0) {
                spot_atten = fs_data.lighting_lut_scale[0][2] *
                             uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[2],
                                                    8u + num, fs_uber.lighting_config, normal,
                                                    tangent, view_norm, light_vector, half_vector,
                                                    spot_dir, two_sided);
            }

            const float dist_atten =
                dist_en ? lookup_lighting_lut_unsigned(
                              fs_data, lut_lf, 16u + num,
                              clamp(fma(light.dist_atten_scale, light_distance, light.dist_atten_bias),
                                    0.0f, 1.0f))
                        : 1.0f;

            float geo_factor = 1.0f;
            if (geo0 || geo1) {
                const float hv_len2 = dot(half_vector, half_vector);
                geo_factor = (hv_len2 == 0.0f) ? 0.0f : min(dot_product / hv_len2, 1.0f);
            }

            const float d0_val =
                ((fs_uber.lighting_luts[0] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[0][0] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[0], 0u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : 1.0f;
            float3 specular_0 = light.specular_0 * d0_val;
            if (geo0) {
                specular_0 *= geo_factor;
            }

            const float refl_r =
                ((fs_uber.lighting_luts[4] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[1][0] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[4], 6u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : 1.0f;
            const float refl_g =
                ((fs_uber.lighting_luts[5] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[1][1] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[5], 5u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : refl_r;
            const float refl_b =
                ((fs_uber.lighting_luts[6] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[1][2] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[6], 4u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : refl_r;
            const float d1_val =
                ((fs_uber.lighting_luts[1] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[0][1] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[1], 1u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : 1.0f;
            float3 specular_1 = (float3(refl_r, refl_g, refl_b) * d1_val) * light.specular_1;
            if (geo1) {
                specular_1 *= geo_factor;
            }

            if (li == (src_num - 1u) && ((fs_uber.lighting_luts[3] & 1u) != 0u)) {
                const float fr_val =
                    fs_data.lighting_lut_scale[0][3] *
                    uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[3], 3u,
                                           fs_uber.lighting_config, normal, tangent, view_norm,
                                           light_vector, half_vector, spot_dir, two_sided);
                if (en_prim_a) {
                    diffuse_sum.a = fr_val;
                }
                if (en_sec_a) {
                    specular_sum.a = fr_val;
                }
            }

            float3 diff_mul_dot = light.diffuse * dot_product;
            if (shad_prim && shad_en) {
                diff_mul_dot *= shadow.rgb;
            }
            diffuse_sum.rgb += (diff_mul_dot + light.ambient) * (dist_atten * spot_atten);
            float3 spec_rgb = (specular_0 + specular_1) * (clamp_hi * dist_atten * spot_atten);
            if (shad_sec && shad_en) {
                spec_rgb *= shadow.rgb;
            }
            specular_sum.rgb += spec_rgb;
        }

        if (shad_alpha) {
            if (en_prim_a) {
                diffuse_sum.a *= shadow.a;
            }
            if (en_sec_a) {
                specular_sum.a *= shadow.a;
            }
        }
        diffuse_sum.rgb += fs_data.lighting_global_ambient;
        primary_fragment_color = saturate(diffuse_sum);
        secondary_fragment_color = saturate(specular_sum);
    }

    const auto run_tev_loop = [&](auto tag) {
        using TevT = decltype(tag);
        const vec<TevT, 4> rounded_primary_t = vec<TevT, 4>(rounded_primary_color);
        vec<TevT, 4> combiner_output = vec<TevT, 4>(TevT(0.0));
        vec<TevT, 4> combiner_buffer = vec<TevT, 4>(TevT(0.0));
        vec<TevT, 4> next_combiner_buffer = vec<TevT, 4>(fs_data.tev_combiner_buffer_color);

        const auto fetch_tev_source = [&](uint src, uint stage_idx, uint src3_fallback) -> vec<TevT, 4> {
            const uint eff = (stage_idx == 0u && src == 15u) ? src3_fallback : src;
            switch (eff) {
            case 0u:  return rounded_primary_t;
            case 1u:  return vec<TevT, 4>(primary_fragment_color);
            case 2u:  return vec<TevT, 4>(secondary_fragment_color);
            case 3u:  return vec<TevT, 4>(fetch_tex(0u));
            case 4u:  return vec<TevT, 4>(fetch_tex(1u));
            case 5u:  return vec<TevT, 4>(fetch_tex(2u));
            case 6u:  return vec<TevT, 4>(fetch_tex(3u));
            case 13u: return combiner_buffer;
            case 14u: return vec<TevT, 4>(fs_data.const_color[stage_idx]);
            case 15u: return combiner_output;
            default:  return vec<TevT, 4>(TevT(0.0));
            }
        };

        for (uint i = 0u; i < 6u; ++i) {
            const uint4 st = fs_uber.tev_stages[i];
            const uint sources = st.x;
            const uint modifiers = st.y;
            const uint ops = st.z;
            const uint scales = st.w;

            const uint csrc1 = sources & 0xFu;
            const uint csrc2 = (sources >> 4u) & 0xFu;
            const uint csrc3 = (sources >> 8u) & 0xFu;
            const uint asrc1 = (sources >> 16u) & 0xFu;
            const uint asrc2 = (sources >> 20u) & 0xFu;
            const uint asrc3 = (sources >> 24u) & 0xFu;

            const uint cmod1 = modifiers & 0xFu;
            const uint cmod2 = (modifiers >> 4u) & 0xFu;
            const uint cmod3 = (modifiers >> 8u) & 0xFu;
            const uint amod1 = (modifiers >> 12u) & 0x7u;
            const uint amod2 = (modifiers >> 16u) & 0x7u;
            const uint amod3 = (modifiers >> 20u) & 0x7u;

            const uint cop = ops & 0xFu;
            const uint aop = (ops >> 16u) & 0xFu;
            const uint cs = scales & 3u;
            const uint as = (scales >> 16u) & 3u;

            const bool is_passthrough =
                (cop == 0u && aop == 0u && csrc1 == 15u && asrc1 == 15u &&
                 cmod1 == 0u && amod1 == 0u &&
                 (cs == 0u || cs == 3u) && (as == 0u || as == 3u));

            if (!is_passthrough) {
                const vec<TevT, 3> c1 =
                    uber_apply_color_mod<TevT>(fetch_tev_source(csrc1, i, csrc3), cmod1);
                const vec<TevT, 3> c2 =
                    (cop != 0u) ? uber_apply_color_mod<TevT>(fetch_tev_source(csrc2, i, csrc3), cmod2)
                                : vec<TevT, 3>(TevT(0.0));
                const bool uses_c3 = (cop == 4u || cop == 8u || cop == 9u);
                const vec<TevT, 3> c3 =
                    uses_c3 ? uber_apply_color_mod<TevT>(fetch_tev_source(csrc3, i, csrc3), cmod3)
                            : vec<TevT, 3>(TevT(0.0));
                vec<TevT, 3> color_output =
                    byteround3_v(saturate(uber_combine_rgb<TevT>(cop, c1, c2, c3)));

                TevT alpha_output;
                if (cop == 7u) {
                    alpha_output = color_output.x;
                } else {
                    const TevT a1 =
                        uber_apply_alpha_mod<TevT>(fetch_tev_source(asrc1, i, asrc3), amod1);
                    const TevT a2 =
                        (aop != 0u) ? uber_apply_alpha_mod<TevT>(fetch_tev_source(asrc2, i, asrc3), amod2)
                                    : TevT(0.0);
                    const bool uses_a3 = (aop == 4u || aop == 8u || aop == 9u);
                    const TevT a3 =
                        uses_a3 ? uber_apply_alpha_mod<TevT>(fetch_tev_source(asrc3, i, asrc3), amod3)
                                : TevT(0.0);
                    alpha_output =
                        byteround_v(saturate(uber_combine_alpha<TevT>(aop, a1, a2, a3)));
                }

                const uint scale_vec = i / 2u;
                const uint scale_c = (i % 2u) * 2u;
                color_output =
                    saturate(color_output * TevT(fs_data.tev_scale[scale_vec][scale_c]));
                alpha_output =
                    saturate(alpha_output * TevT(fs_data.tev_scale[scale_vec][scale_c + 1u]));
                combiner_output = vec<TevT, 4>(color_output, alpha_output);
            }

            combiner_buffer = next_combiner_buffer;
            if (i < 4u) {
                if ((fs_uber.combiner_buffer_input & (1u << i)) != 0u) {
                    next_combiner_buffer.rgb = combiner_output.rgb;
                }
                if ((fs_uber.combiner_buffer_input & (1u << (i + 4u))) != 0u) {
                    next_combiner_buffer.a = combiner_output.a;
                }
            }
        }

        out_combiner_output = float4(combiner_output);
    };

    if (fc_use_fp16) {
        run_tev_loop(half(0.0h));
    } else {
        run_tev_loop(float(0.0f));
    }
}

template <typename Tex0T>
inline void run_uber_fs(FSIn in, float4 dst_color,
                        constant FSUniformData& fs_data,
                        constant float2* lut_lf,
                        constant float2* lut_rg,
                        constant float4* lut_rgba,
                        constant MetalFSDynamicUniforms& fs_dyn,
                        constant MetalUberFSUniforms& fs_uber,
                        Tex0T tex0, texture2d<float> tex1, texture2d<float> tex2,
                        texture2d<uint> shadow_px, texture2d<uint> shadow_nx,
                        texture2d<uint> shadow_py, texture2d<uint> shadow_ny,
                        texture2d<uint> shadow_pz, texture2d<uint> shadow_nz,
                        sampler samp0, sampler samp1, sampler samp2,
                        thread float4& out_color, thread float& out_depth) {
    float4 combiner_output = float4(0.0f);
    float depth = 0.0f;
    eval_uber_tev<true>(in, fs_data, lut_lf, lut_rg, lut_rgba, fs_dyn, fs_uber, tex0, tex1, tex2,
                        shadow_px, shadow_nx, shadow_py, shadow_ny, shadow_pz, shadow_nz, samp0,
                        samp1, samp2, combiner_output, depth);
    out_depth = depth;

    if (fs_dyn.alpha_test_func != 1u) {
        if (fs_dyn.alpha_test_func == 0u) {
            discard_fragment();
        } else {
            const int alpha_int = int(round(float(combiner_output.a) * 255.0f));
            bool alpha_pass = true;
            switch (fs_dyn.alpha_test_func) {
            case 2u: alpha_pass = (alpha_int == fs_data.alphatest_ref); break;
            case 3u: alpha_pass = (alpha_int != fs_data.alphatest_ref); break;
            case 4u: alpha_pass = (alpha_int < fs_data.alphatest_ref); break;
            case 5u: alpha_pass = (alpha_int <= fs_data.alphatest_ref); break;
            case 6u: alpha_pass = (alpha_int > fs_data.alphatest_ref); break;
            case 7u: alpha_pass = (alpha_int >= fs_data.alphatest_ref); break;
            default: break;
            }
            if (!alpha_pass) {
                discard_fragment();
            }
        }
    }

    if (fs_dyn.fog_mode == 5u) {
        const float fog_index = ((fs_dyn.fog_flip != 0u) ? (1.0f - depth) : depth) * 128.0f;
        const float fog_i = clamp(floor(fog_index), 0.0f, 127.0f);
        const float fog_f = fog_index - fog_i;
        const float2 fog_entry = lut_lf[fs_data.fog_lut_offset + int(fog_i)];
        const float fog_factor = saturate(fma(fog_entry.y, fog_f, fog_entry.x));
        combiner_output.rgb = uber_mix_fog(fs_data.fog_color, combiner_output.rgb, fog_factor);
    }

    if (fs_dyn.trunc_enable != 0u) {
        const float4 color_8bit = round(combiner_output * 255.0f);
        const float4 field = floor(color_8bit / fs_dyn.trunc_divisor);
        const float4 low_bits = floor(field / fs_dyn.trunc_low_divisor);
        combiner_output = (field * fs_dyn.trunc_multiplier + low_bits) * (1.0f / 255.0f);
    }

    if (fs_uber.has_color_attachment == 0u) {
        out_color = float4(0.0f);
        return;
    }

    const float4 src = saturate(combiner_output);
    const float4 dst = saturate(dst_color);
    float4 blended;
    if (fs_uber.alphablend_enable == 0u) {
        if (fs_dyn.logic_op == 3u) {
            blended = combiner_output;
        } else {
            const uint4 src_u = uint4(round(src * 255.0f));
            const uint4 dst_u = uint4(round(dst * 255.0f));
            uint4 res_u = src_u;
            switch (fs_dyn.logic_op) {
            case 0u:  res_u = uint4(0u); break;
            case 1u:  res_u = (src_u & dst_u); break;
            case 2u:  res_u = (src_u & ~dst_u); break;
            case 3u:  res_u = src_u; break;
            case 4u:  res_u = uint4(255u); break;
            case 5u:  res_u = (~src_u & 0xFFu); break;
            case 6u:  res_u = dst_u; break;
            case 7u:  res_u = (~dst_u & 0xFFu); break;
            case 8u:  res_u = (~(src_u & dst_u) & 0xFFu); break;
            case 9u:  res_u = (src_u | dst_u); break;
            case 10u: res_u = (~(src_u | dst_u) & 0xFFu); break;
            case 11u: res_u = (src_u ^ dst_u); break;
            case 12u: res_u = (~(src_u ^ dst_u) & 0xFFu); break;
            case 13u: res_u = (~src_u & dst_u); break;
            case 14u: res_u = (src_u | (~dst_u & 0xFFu)); break;
            case 15u: res_u = ((~src_u & 0xFFu) | dst_u); break;
            default:  res_u = src_u; break;
            }
            blended = float4(res_u & 0xFFu) * (1.0f / 255.0f);
        }
    } else {
        // Keep output-stage framebuffer-fetch blending in FP32 for exact 0-LSB parity with
        // Metal's fixed-function hardware blender.
        blended = uber_eval_blend<float>(fs_uber, fs_data, src, dst);
    }

    if (fs_uber.color_write_mask == 0xFu) {
        out_color = blended;
    } else {
        float4 masked = dst_color;
        if ((fs_uber.color_write_mask & 1u) != 0u) { masked.r = blended.r; }
        if ((fs_uber.color_write_mask & 2u) != 0u) { masked.g = blended.g; }
        if ((fs_uber.color_write_mask & 4u) != 0u) { masked.b = blended.b; }
        if ((fs_uber.color_write_mask & 8u) != 0u) { masked.a = blended.a; }
        out_color = masked;
    }
}

inline float4 uber_sample_tex0_fast(texture2d<float> tex0, sampler samp0, float2 uv, float w,
                                    constant FSUniformData& fs_data,
                                    constant MetalFSDynamicUniforms& fs_dyn,
                                    constant MetalUberFSUniforms& fs_uber,
                                    texture2d<uint> shadow_px) {
    const uint tex0_type = fs_uber.texture0_type;
    if (tex0_type == 5u) {
        return float4(0.0f);
    }
    if (tex0_type == 2u) {
        const float2 shadow_uv = (fs_uber.shadow_texture_orthographic != 0u) ? uv : (uv / w);
        const int z_bias =
            int(min(abs(w), 1.0f) * float(0xFFFFFFu)) - fs_data.shadow_texture_bias;
        return float4(sample_shadow_2d(shadow_px, shadow_uv, uint(max(z_bias, 0))));
    }
    return uber_sample_tex0_typed(tex0, samp0, uv, w, fs_data, fs_dyn, tex0_type);
}

// Discard-free, procedural-texture-free and logic-op-free fragment evaluation for eligible 2D
// draws that are known ahead of time to never alpha-test or shader-scissor (Include is handled
// by the Metal hardware scissor rectangle). It still supports 2D/projective texturing, lighting,
// the full 6-stage TEV loop, fog and color truncation.
inline void eval_uber_fs_fast(FSIn in,
                              constant FSUniformData& fs_data,
                              constant float2* lut_lf,
                              constant float2* lut_rg,
                              constant float4* lut_rgba,
                              constant MetalFSDynamicUniforms& fs_dyn,
                              constant MetalUberFSUniforms& fs_uber,
                              texture2d<float> tex0, texture2d<float> tex1, texture2d<float> tex2,
                              texture2d<uint> shadow_px,
                              sampler samp0, sampler samp1, sampler samp2,
                              thread float4& out_combiner_output, thread float& out_depth) {
    float depth;
    if (fs_uber.use_hw_depth != 0u) {
        depth = saturate(in.position.z);
    } else {
        const float z_over_w = -in.position.z;
        depth = fma(z_over_w, fs_data.depth_scale, fs_data.depth_offset);
        if (fs_uber.depth_w_buffering != 0u) {
            depth *= (1.0f / in.position.w);
        }
        depth = saturate(depth);
    }
    out_depth = depth;

    const float4 rounded_primary_color =
        clamp(round(in.primary_color * 255.0f) * (1.0f / 255.0f), 0.0f, 1.0f);
    float4 primary_fragment_color = float4(0.0f);
    float4 secondary_fragment_color = float4(0.0f);

    bool tex_sampled[4] = {false, false, false, false};
    float4 tex_val[4] = {float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    const auto fetch_tex = [&](uint u) -> float4 {
        if (u > 3u) {
            return float4(0.0f);
        }
        if (tex_sampled[u]) {
            return tex_val[u];
        }
        tex_sampled[u] = true;
        float4 result = float4(0.0f);
        if (u == 0u) {
            result = uber_sample_tex0_fast(tex0, samp0, in.texcoord0, in.texcoord0_w, fs_data,
                                           fs_dyn, fs_uber, shadow_px);
        } else if (u == 1u) {
            const float2 uv1 = uber_maybe_flip_uv(in.texcoord1, 1u, fs_dyn);
            const float4 c = tex1.sample(samp1, uv1, bias(fs_data.tex_lod_bias[1]));
            result = uber_apply_border2d(c, uv1, 1u, fs_data, fs_dyn);
        } else if (u == 2u) {
            const float2 uv2 = uber_maybe_flip_uv(
                (fs_uber.texture2_use_coord1 != 0u) ? in.texcoord1 : in.texcoord2, 2u, fs_dyn);
            const float4 c = tex2.sample(samp2, uv2, bias(fs_data.tex_lod_bias[2]));
            result = uber_apply_border2d(c, uv2, 2u, fs_data, fs_dyn);
        }
        tex_val[u] = result;
        return result;
    };

    if (fs_uber.lighting_enable != 0u) {
        float4 diffuse_sum = float4(0.0f, 0.0f, 0.0f, 1.0f);
        float4 specular_sum = float4(0.0f, 0.0f, 0.0f, 1.0f);
        float3 surface_normal = float3(0.0f, 0.0f, 1.0f);
        float3 surface_tangent = float3(1.0f, 0.0f, 0.0f);
        if (fs_uber.lighting_bump_mode != 0u) {
            float3 surf_tex = (fetch_tex(fs_uber.lighting_bump_selector).xyz * 2.0f) - 1.0f;
            if (fs_uber.lighting_bump_mode == 1u) {
                if (fs_uber.lighting_bump_renorm != 0u) {
                    surf_tex.z = sqrt(max(1.0f - dot(surf_tex.xy, surf_tex.xy), 0.0f));
                }
                surface_normal = surf_tex;
            } else {
                surface_tangent = surf_tex;
            }
        }
        const float4 normalized_normquat = safe_normalize4(in.normquat);
        const float3 normal = quaternion_rotate(normalized_normquat, surface_normal);
        const float3 tangent = quaternion_rotate(normalized_normquat, surface_tangent);
        const float3 view_norm = safe_normalize3(in.view);

        float4 shadow = float4(1.0f);
        if ((fs_uber.lighting_alpha_flags & 4u) != 0u) {
            shadow = fetch_tex((fs_uber.lighting_alpha_flags >> 8u) & 3u);
            if ((fs_uber.lighting_alpha_flags & 32u) != 0u) {
                shadow = 1.0f - shadow;
            }
        }

        const bool en_prim_a = (fs_uber.lighting_alpha_flags & 1u) != 0u;
        const bool en_sec_a = (fs_uber.lighting_alpha_flags & 2u) != 0u;
        const bool shad_prim = (fs_uber.lighting_alpha_flags & 8u) != 0u;
        const bool shad_sec = (fs_uber.lighting_alpha_flags & 16u) != 0u;
        const bool shad_alpha = (fs_uber.lighting_alpha_flags & 64u) != 0u;
        const bool spot_atten_supported = (fs_uber.lighting_alpha_flags & 1024u) != 0u;
        const uint src_num = min(fs_uber.lighting_src_num, 8u);

        for (uint li = 0u; li < src_num; ++li) {
            const uint lp = fs_uber.lighting_lights[li];
            const uint num = lp & 7u;
            const bool directional = (lp & 8u) != 0u;
            const bool two_sided = (lp & 16u) != 0u;
            const bool dist_en = (lp & 32u) != 0u;
            const bool geo0 = (lp & 64u) != 0u;
            const bool geo1 = (lp & 128u) != 0u;
            const bool shad_en = (lp & 256u) != 0u;

            constant LightSrc& light = fs_data.light_src[num];
            float3 light_vector = directional ? light.position : (light.position + in.view);
            const float light_distance = length(light_vector);
            light_vector = safe_normalize3(light_vector);
            const float3 half_vector = view_norm + light_vector;
            const float raw_dot = dot(light_vector, normal);
            const float dot_product = two_sided ? abs(raw_dot) : max(raw_dot, 0.0f);
            const float clamp_hi = (fs_uber.lighting_clamp_highlights != 0u) ? sign(dot_product) : 1.0f;
            const float3 spot_dir = float3(light.spot_direction);

            float spot_atten = 1.0f;
            if (spot_atten_supported && light.spot_atten_enable != 0) {
                spot_atten = fs_data.lighting_lut_scale[0][2] *
                             uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[2],
                                                    8u + num, fs_uber.lighting_config, normal,
                                                    tangent, view_norm, light_vector, half_vector,
                                                    spot_dir, two_sided);
            }

            const float dist_atten =
                dist_en ? lookup_lighting_lut_unsigned(
                              fs_data, lut_lf, 16u + num,
                              clamp(fma(light.dist_atten_scale, light_distance, light.dist_atten_bias),
                                    0.0f, 1.0f))
                        : 1.0f;

            float geo_factor = 1.0f;
            if (geo0 || geo1) {
                const float hv_len2 = dot(half_vector, half_vector);
                geo_factor = (hv_len2 == 0.0f) ? 0.0f : min(dot_product / hv_len2, 1.0f);
            }

            const float d0_val =
                ((fs_uber.lighting_luts[0] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[0][0] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[0], 0u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : 1.0f;
            float3 specular_0 = light.specular_0 * d0_val;
            if (geo0) {
                specular_0 *= geo_factor;
            }

            const float refl_r =
                ((fs_uber.lighting_luts[4] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[1][0] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[4], 6u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : 1.0f;
            const float refl_g =
                ((fs_uber.lighting_luts[5] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[1][1] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[5], 5u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : refl_r;
            const float refl_b =
                ((fs_uber.lighting_luts[6] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[1][2] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[6], 4u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : refl_r;
            const float d1_val =
                ((fs_uber.lighting_luts[1] & 1u) != 0u)
                    ? (fs_data.lighting_lut_scale[0][1] *
                       uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[1], 1u,
                                              fs_uber.lighting_config, normal, tangent, view_norm,
                                              light_vector, half_vector, spot_dir, two_sided))
                    : 1.0f;
            float3 specular_1 = (float3(refl_r, refl_g, refl_b) * d1_val) * light.specular_1;
            if (geo1) {
                specular_1 *= geo_factor;
            }

            if (li == (src_num - 1u) && ((fs_uber.lighting_luts[3] & 1u) != 0u)) {
                const float fr_val =
                    fs_data.lighting_lut_scale[0][3] *
                    uber_eval_lighting_lut(fs_data, lut_lf, fs_uber.lighting_luts[3], 3u,
                                           fs_uber.lighting_config, normal, tangent, view_norm,
                                           light_vector, half_vector, spot_dir, two_sided);
                if (en_prim_a) {
                    diffuse_sum.a = fr_val;
                }
                if (en_sec_a) {
                    specular_sum.a = fr_val;
                }
            }

            float3 diff_mul_dot = light.diffuse * dot_product;
            if (shad_prim && shad_en) {
                diff_mul_dot *= shadow.rgb;
            }
            diffuse_sum.rgb += (diff_mul_dot + light.ambient) * (dist_atten * spot_atten);
            float3 spec_rgb = (specular_0 + specular_1) * (clamp_hi * dist_atten * spot_atten);
            if (shad_sec && shad_en) {
                spec_rgb *= shadow.rgb;
            }
            specular_sum.rgb += spec_rgb;
        }

        if (shad_alpha) {
            if (en_prim_a) {
                diffuse_sum.a *= shadow.a;
            }
            if (en_sec_a) {
                specular_sum.a *= shadow.a;
            }
        }
        diffuse_sum.rgb += fs_data.lighting_global_ambient;
        primary_fragment_color = saturate(diffuse_sum);
        secondary_fragment_color = saturate(specular_sum);
    }

    const auto run_tev_loop = [&](auto tag) {
        using TevT = decltype(tag);
        const vec<TevT, 4> rounded_primary_t = vec<TevT, 4>(rounded_primary_color);
        vec<TevT, 4> combiner_output = vec<TevT, 4>(TevT(0.0));
        vec<TevT, 4> combiner_buffer = vec<TevT, 4>(TevT(0.0));
        vec<TevT, 4> next_combiner_buffer = vec<TevT, 4>(fs_data.tev_combiner_buffer_color);

        const auto fetch_tev_source = [&](uint src, uint stage_idx, uint src3_fallback) -> vec<TevT, 4> {
            const uint eff = (stage_idx == 0u && src == 15u) ? src3_fallback : src;
            switch (eff) {
            case 0u:  return rounded_primary_t;
            case 1u:  return vec<TevT, 4>(primary_fragment_color);
            case 2u:  return vec<TevT, 4>(secondary_fragment_color);
            case 3u:  return vec<TevT, 4>(fetch_tex(0u));
            case 4u:  return vec<TevT, 4>(fetch_tex(1u));
            case 5u:  return vec<TevT, 4>(fetch_tex(2u));
            case 6u:  return vec<TevT, 4>(fetch_tex(3u));
            case 13u: return combiner_buffer;
            case 14u: return vec<TevT, 4>(fs_data.const_color[stage_idx]);
            case 15u: return combiner_output;
            default:  return vec<TevT, 4>(TevT(0.0));
            }
        };

        for (uint i = 0u; i < fs_uber.active_tev_stages; ++i) {
            const uint4 st = fs_uber.tev_stages[i];
            const uint sources = st.x;
            const uint modifiers = st.y;
            const uint ops = st.z;
            const uint scales = st.w;

            const uint csrc1 = sources & 0xFu;
            const uint csrc2 = (sources >> 4u) & 0xFu;
            const uint csrc3 = (sources >> 8u) & 0xFu;
            const uint asrc1 = (sources >> 16u) & 0xFu;
            const uint asrc2 = (sources >> 20u) & 0xFu;
            const uint asrc3 = (sources >> 24u) & 0xFu;

            const uint cmod1 = modifiers & 0xFu;
            const uint cmod2 = (modifiers >> 4u) & 0xFu;
            const uint cmod3 = (modifiers >> 8u) & 0xFu;
            const uint amod1 = (modifiers >> 12u) & 0x7u;
            const uint amod2 = (modifiers >> 16u) & 0x7u;
            const uint amod3 = (modifiers >> 20u) & 0x7u;

            const uint cop = ops & 0xFu;
            const uint aop = (ops >> 16u) & 0xFu;
            const uint cs = scales & 3u;
            const uint as = (scales >> 16u) & 3u;

            const bool is_passthrough =
                (cop == 0u && aop == 0u && csrc1 == 15u && asrc1 == 15u &&
                 cmod1 == 0u && amod1 == 0u &&
                 (cs == 0u || cs == 3u) && (as == 0u || as == 3u));

            if (!is_passthrough) {
                const vec<TevT, 3> c1 =
                    uber_apply_color_mod<TevT>(fetch_tev_source(csrc1, i, csrc3), cmod1);
                const vec<TevT, 3> c2 =
                    (cop != 0u) ? uber_apply_color_mod<TevT>(fetch_tev_source(csrc2, i, csrc3), cmod2)
                                : vec<TevT, 3>(TevT(0.0));
                const bool uses_c3 = (cop == 4u || cop == 8u || cop == 9u);
                const vec<TevT, 3> c3 =
                    uses_c3 ? uber_apply_color_mod<TevT>(fetch_tev_source(csrc3, i, csrc3), cmod3)
                            : vec<TevT, 3>(TevT(0.0));
                vec<TevT, 3> color_output =
                    byteround3_v(saturate(uber_combine_rgb<TevT>(cop, c1, c2, c3)));

                TevT alpha_output;
                if (cop == 7u) {
                    alpha_output = color_output.x;
                } else {
                    const TevT a1 =
                        uber_apply_alpha_mod<TevT>(fetch_tev_source(asrc1, i, asrc3), amod1);
                    const TevT a2 =
                        (aop != 0u) ? uber_apply_alpha_mod<TevT>(fetch_tev_source(asrc2, i, asrc3), amod2)
                                    : TevT(0.0);
                    const bool uses_a3 = (aop == 4u || aop == 8u || aop == 9u);
                    const TevT a3 =
                        uses_a3 ? uber_apply_alpha_mod<TevT>(fetch_tev_source(asrc3, i, asrc3), amod3)
                                : TevT(0.0);
                    alpha_output =
                        byteround_v(saturate(uber_combine_alpha<TevT>(aop, a1, a2, a3)));
                }

                const uint scale_vec = i / 2u;
                const uint scale_c = (i % 2u) * 2u;
                color_output =
                    saturate(color_output * TevT(fs_data.tev_scale[scale_vec][scale_c]));
                alpha_output =
                    saturate(alpha_output * TevT(fs_data.tev_scale[scale_vec][scale_c + 1u]));
                combiner_output = vec<TevT, 4>(color_output, alpha_output);
            }

            combiner_buffer = next_combiner_buffer;
            if (i < 4u) {
                if ((fs_uber.combiner_buffer_input & (1u << i)) != 0u) {
                    next_combiner_buffer.rgb = combiner_output.rgb;
                }
                if ((fs_uber.combiner_buffer_input & (1u << (i + 4u))) != 0u) {
                    next_combiner_buffer.a = combiner_output.a;
                }
            }
        }

        out_combiner_output = float4(combiner_output);
    };

    if (fc_use_fp16) {
        run_tev_loop(half(0.0h));
    } else {
        run_tev_loop(float(0.0f));
    }
}
)";

    const auto emit_entry = [&](const char* name, const char* tex0_type, bool has_color,
                                bool has_depth, bool is_shadow) {
        const char* ret_type =
            (is_shadow || (!has_color && !has_depth))
                ? "void"
                : ((has_color && has_depth) ? "FSOutColorDepth"
                                            : (has_color ? "FSOutColor" : "FSOutDepth"));
        out += fmt::format("\nfragment {} {}(\n    FSIn in [[stage_in]],\n", ret_type, name);
        if (!is_shadow && has_color) {
            out += "    float4 dst_color [[color(0)]],\n";
        }
        out += "    constant FSUniformData& fs_data [[buffer(0)]],\n";
        out += "    constant float2* texture_buffer_lut_lf [[buffer(1)]],\n";
        out += "    constant float2* texture_buffer_lut_rg [[buffer(2)]],\n";
        out += "    constant float4* texture_buffer_lut_rgba [[buffer(3)]],\n";
        out += "    constant MetalFSDynamicUniforms& fs_dyn [[buffer(4)]],\n";
        out += "    constant MetalUberFSUniforms& fs_uber [[buffer(5)]],\n";
        out += fmt::format("    {} tex0 [[texture(0)]],\n", tex0_type);
        out += "    texture2d<float> tex1 [[texture(1)]],\n";
        out += "    texture2d<float> tex2 [[texture(2)]],\n";
        out += is_shadow
                   ? "    texture2d<uint, access::read_write> shadow_texture_px [[texture(3), "
                     "raster_order_group(0)]],\n"
                   : "    texture2d<uint> shadow_texture_px [[texture(3)]],\n";
        out += R"(    texture2d<uint> shadow_texture_nx [[texture(4)]],
    texture2d<uint> shadow_texture_py [[texture(5)]],
    texture2d<uint> shadow_texture_ny [[texture(6)]],
    texture2d<uint> shadow_texture_pz [[texture(7)]],
    texture2d<uint> shadow_texture_nz [[texture(8)]],
    sampler samp0 [[sampler(0)]],
    sampler samp1 [[sampler(1)]],
    sampler samp2 [[sampler(2)]]) {
)";
        if (is_shadow) {
            out += R"(    float4 combiner_output = float4(0.0f);
    float depth = 0.0f;
    eval_uber_tev<false>(in, fs_data, texture_buffer_lut_lf, texture_buffer_lut_rg,
                         texture_buffer_lut_rgba, fs_dyn, fs_uber, tex0, tex1, tex2,
                         shadow_texture_nx, shadow_texture_nx, shadow_texture_py, shadow_texture_ny,
                         shadow_texture_pz, shadow_texture_nz, samp0, samp1, samp2,
                         combiner_output, depth);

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
            const float denom =
                fma(fs_data.shadow_bias_linear, x_ratio, fs_data.shadow_bias_constant);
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
        if (!has_color && !has_depth) {
            out += "    float4 eval_color = float4(0.0f);\n";
            out += "    float eval_depth = 0.0f;\n";
            out += "    run_uber_fs(in, float4(0.0f), fs_data, texture_buffer_lut_lf,\n"
                   "                texture_buffer_lut_rg, texture_buffer_lut_rgba, fs_dyn,\n"
                   "                fs_uber, tex0, tex1, tex2, shadow_texture_px,\n"
                   "                shadow_texture_nx, shadow_texture_py, shadow_texture_ny,\n"
                   "                shadow_texture_pz, shadow_texture_nz, samp0, samp1, samp2,\n"
                   "                eval_color, eval_depth);\n}\n";
            return;
        }
        out += fmt::format("    {} out;\n", ret_type);
        out += "    float4 eval_color = float4(0.0f);\n";
        out += "    float eval_depth = 0.0f;\n";
        out += fmt::format(
            "    run_uber_fs(in, {}, fs_data, texture_buffer_lut_lf, texture_buffer_lut_rg,\n"
            "                texture_buffer_lut_rgba, fs_dyn, fs_uber, tex0, tex1, tex2,\n"
            "                shadow_texture_px, shadow_texture_nx, shadow_texture_py,\n"
            "                shadow_texture_ny, shadow_texture_pz, shadow_texture_nz, samp0,\n"
            "                samp1, samp2, eval_color, eval_depth);\n",
            has_color ? "dst_color" : "float4(0.0f)");
        if (has_color) {
            out += "    out.color = eval_color;\n";
        }
        if (has_depth) {
            out += "    out.depth = eval_depth;\n";
        }
        out += "    return out;\n}\n";
    };

    const auto emit_fast_entry = [&](const char* name, bool with_dst_color, bool writes_depth) {
        const char* ret_type = writes_depth ? "FSOutColorDepth" : "float4";
        out += fmt::format("\nfragment {} {}(\n    FSIn in [[stage_in]],\n", ret_type, name);
        if (with_dst_color) {
            out += "    float4 dst_color [[color(0)]],\n";
        }
        out += "    constant FSUniformData& fs_data [[buffer(0)]],\n";
        out += "    constant float2* texture_buffer_lut_lf [[buffer(1)]],\n";
        out += "    constant float2* texture_buffer_lut_rg [[buffer(2)]],\n";
        out += "    constant float4* texture_buffer_lut_rgba [[buffer(3)]],\n";
        out += "    constant MetalFSDynamicUniforms& fs_dyn [[buffer(4)]],\n";
        out += "    constant MetalUberFSUniforms& fs_uber [[buffer(5)]],\n";
        out += "    texture2d<float> tex0 [[texture(0)]],\n";
        out += "    texture2d<float> tex1 [[texture(1)]],\n";
        out += "    texture2d<float> tex2 [[texture(2)]],\n";
        out += "    texture2d<uint> shadow_texture_px [[texture(3)]],\n";
        out += "    sampler samp0 [[sampler(0)]],\n";
        out += "    sampler samp1 [[sampler(1)]],\n";
        out += "    sampler samp2 [[sampler(2)]]) {\n";
        out += "    float4 combiner_output = float4(0.0f);\n";
        out += "    float eval_depth = 0.0f;\n";
        out += "    eval_uber_fs_fast(in, fs_data, texture_buffer_lut_lf, texture_buffer_lut_rg,\n";
        out += "                       texture_buffer_lut_rgba, fs_dyn, fs_uber, tex0, tex1, tex2,\n";
        out += "                       shadow_texture_px, samp0, samp1, samp2, combiner_output, "
               "eval_depth);\n";
        out += R"(    if (fs_dyn.fog_mode == 5u) {
        const float fog_index =
            ((fs_dyn.fog_flip != 0u) ? (1.0f - eval_depth) : eval_depth) * 128.0f;
        const float fog_i = clamp(floor(fog_index), 0.0f, 127.0f);
        const float fog_f = fog_index - fog_i;
        const float2 fog_entry = texture_buffer_lut_lf[fs_data.fog_lut_offset + int(fog_i)];
        const float fog_factor = saturate(fma(fog_entry.y, fog_f, fog_entry.x));
        combiner_output.rgb = uber_mix_fog(fs_data.fog_color, combiner_output.rgb, fog_factor);
    }

    if (fs_dyn.trunc_enable != 0u) {
        const float4 color_8bit = round(combiner_output * 255.0f);
        const float4 field = floor(color_8bit / fs_dyn.trunc_divisor);
        const float4 low_bits = floor(field / fs_dyn.trunc_low_divisor);
        combiner_output = (field * fs_dyn.trunc_multiplier + low_bits) * (1.0f / 255.0f);
    }
)";
        if (with_dst_color) {
            out += R"(    float4 combined_out;
    const float4 src = saturate(combiner_output);
    const float4 dst = saturate(dst_color);
    const float4 blended = uber_eval_blend<float>(fs_uber, fs_data, src, dst);
    if (fs_uber.color_write_mask == 0xFu) {
        combined_out = blended;
    } else {
        float4 masked = dst_color;
        if ((fs_uber.color_write_mask & 1u) != 0u) { masked.r = blended.r; }
        if ((fs_uber.color_write_mask & 2u) != 0u) { masked.g = blended.g; }
        if ((fs_uber.color_write_mask & 4u) != 0u) { masked.b = blended.b; }
        if ((fs_uber.color_write_mask & 8u) != 0u) { masked.a = blended.a; }
        combined_out = masked;
    }
)";
        } else {
            out += R"(    float4 combined_out;
    if (fs_uber.alphablend_enable != 0u) {
        combined_out = saturate(combiner_output);
    } else {
        combined_out = combiner_output;
    }
)";
        }
        if (writes_depth) {
            out += "    FSOutColorDepth out;\n";
            out += "    out.color = combined_out;\n";
            out += "    out.depth = eval_depth;\n";
            out += "    return out;\n}\n";
        } else {
            out += "    return combined_out;\n}\n";
        }
    };

    emit_fast_entry("uber_fs_2d_fast_opaque_color", false, false);
    emit_fast_entry("uber_fs_2d_fast_opaque_hwdepth", false, false);
    emit_fast_entry("uber_fs_2d_fast_opaque_color_depth", false, true);
    emit_fast_entry("uber_fs_2d_fast_blend_color", true, false);
    emit_fast_entry("uber_fs_2d_fast_blend_hwdepth", true, false);
    emit_fast_entry("uber_fs_2d_fast_blend_color_depth", true, true);

    emit_entry("uber_fs_2d_color_depth", "texture2d<float>", true, true, false);
    emit_entry("uber_fs_2d_color", "texture2d<float>", true, false, false);
    emit_entry("uber_fs_2d_depth", "texture2d<float>", false, true, false);
    emit_entry("uber_fs_2d_hwdepth", "texture2d<float>", false, false, false);
    emit_entry("uber_fs_cube_color_depth", "texturecube<float>", true, true, false);
    emit_entry("uber_fs_cube_color", "texturecube<float>", true, false, false);
    emit_entry("uber_fs_cube_depth", "texturecube<float>", false, true, false);
    emit_entry("uber_fs_cube_hwdepth", "texturecube<float>", false, false, false);
    if (supports_rog) {
        emit_entry("uber_fs_2d_shadow", "texture2d<float>", false, false, true);
        emit_entry("uber_fs_cube_shadow", "texturecube<float>", false, false, true);
    }
    return out;
}

HardwareDepthRange ComputeHardwareDepthRange(const Pica::RegsInternal& regs) noexcept {
    if (regs.framebuffer.IsShadowRendering() ||
        regs.rasterizer.depthmap_enable != Pica::RasterizerRegs::DepthBuffering::ZBuffering) {
        return {};
    }
    const f32 depth_scale = Pica::f24::FromRaw(regs.rasterizer.viewport_depth_range).ToFloat32();
    const f32 depth_offset =
        Pica::f24::FromRaw(regs.rasterizer.viewport_depth_near_plane).ToFloat32();
    const f32 znear = depth_offset;
    const f32 zfar = depth_offset - depth_scale;
    if (std::isfinite(znear) && std::isfinite(zfar) && znear >= 0.0f && znear <= 1.0f &&
        zfar >= 0.0f && zfar <= 1.0f) {
        return HardwareDepthRange{
            .use_hw_depth = true,
            .znear = znear,
            .zfar = zfar,
        };
    }
    return {};
}

std::string GenerateFragmentShader(const FSConfig& config, const MetalBlendConfig& blend,
                                   const Profile& profile, bool use_fp16) {
    return MSLFragmentGenerator(config, blend, profile, use_fp16).Generate();
}

} // namespace Pica::Shader::Generator::MSL
