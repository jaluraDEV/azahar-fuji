// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef ENABLE_METAL

#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>
#include "video_core/renderer_metal/mtl_frame_interpolator.h"
#ifdef ENABLE_METALFX
#import <MetalFX/MetalFX.h>
#endif
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <vector>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <nihstro/inline_assembly.h>
#include "common/file_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/memory.h"
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/host_shaders/metal_blit_metal.h"
#include "video_core/host_shaders/metal_filter_metal.h"
#include "video_core/host_shaders/metal_present_metal.h"
#include "video_core/host_shaders/metal_sw_raster_metal.h"
#include "video_core/pica/geometry_pipeline.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/primitive_assembly.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/pica/shader_unit.h"
#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_post_processing.h"
#include "video_core/renderer_metal/mtl_present_window.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_shader_disk_cache.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"
#include "video_core/renderer_metal/pica_to_mtl.h"
#include "video_core/rasterizer_cache/surface_params.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/msl_fs_shader_gen.h"
#include "video_core/shader/generator/msl_shader_decompiler.h"
#include "video_core/shader/generator/msl_shader_gen.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/profile.h"
#include "video_core/shader/generator/shader_gen.h"
#include "video_core/shader/generator/shader_uniforms.h"

namespace {

std::string ExtractFSUniformCheckShader(const std::string& generated_fs) {
    return generated_fs + fmt::format(R"(
static_assert(sizeof(LightSrc) == 112, "LightSrc size mismatch vs C++");
static_assert(__builtin_offsetof(LightSrc, spot_direction) == 80, "spot_direction");
static_assert(__builtin_offsetof(LightSrc, dist_atten_bias) == 92, "dist_atten_bias");
static_assert(__builtin_offsetof(LightSrc, dist_atten_scale) == 96, "dist_atten_scale");
static_assert(__builtin_offsetof(LightSrc, spot_atten_enable) == 100, "spot_atten_enable");
static_assert(sizeof(FSUniformData) == 0x580, "FSUniformData size mismatch vs C++");
static_assert(__builtin_offsetof(FSUniformData, lighting_lut_offset) == {}, "lighting_lut_offset");
static_assert(__builtin_offsetof(FSUniformData, fog_color) == {}, "fog_color");
static_assert(__builtin_offsetof(FSUniformData, proctex_noise_f) == {}, "proctex_noise_f");
static_assert(__builtin_offsetof(FSUniformData, lighting_global_ambient) == {}, "lighting_global_ambient");
static_assert(__builtin_offsetof(FSUniformData, light_src) == {}, "light_src");
static_assert(__builtin_offsetof(FSUniformData, const_color) == {}, "const_color");
static_assert(__builtin_offsetof(FSUniformData, tev_combiner_buffer_color) == {}, "tev_combiner_buffer_color");
static_assert(__builtin_offsetof(FSUniformData, tex_lod_bias) == {}, "tex_lod_bias");
static_assert(__builtin_offsetof(FSUniformData, tex_border_color) == {}, "tex_border_color");
static_assert(__builtin_offsetof(FSUniformData, blend_color) == {}, "blend_color");
static_assert(__builtin_offsetof(FSUniformData, lighting_lut_scale) == {}, "lighting_lut_scale");
static_assert(__builtin_offsetof(FSUniformData, tev_scale) == {}, "tev_scale");
static_assert(sizeof(MetalFSDynamicUniforms) == {}, "MetalFSDynamicUniforms size mismatch vs C++");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, alpha_test_func) == {}, "alpha_test_func");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, scissor_test_mode) == {}, "scissor_test_mode");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, fog_mode) == {}, "fog_mode");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, fog_flip) == {}, "fog_flip");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, trunc_divisor) == {}, "trunc_divisor");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, trunc_low_divisor) == {}, "trunc_low_divisor");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, trunc_multiplier) == {}, "trunc_multiplier");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, trunc_enable) == {}, "trunc_enable");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, tex_border_enable_mask) == {}, "tex_border_enable_mask");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, logic_op) == {}, "logic_op");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, proctex_lut_width) == {}, "proctex_lut_width");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, proctex_lut_offset0) == {}, "proctex_lut_offset0");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, proctex_lut_offset1) == {}, "proctex_lut_offset1");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, proctex_lut_offset2) == {}, "proctex_lut_offset2");
static_assert(__builtin_offsetof(MetalFSDynamicUniforms, proctex_lut_offset3) == {}, "proctex_lut_offset3");
)",
                                      offsetof(Pica::Shader::Generator::FSUniformData, lighting_lut_offset),
                                      offsetof(Pica::Shader::Generator::FSUniformData, fog_color),
                                      offsetof(Pica::Shader::Generator::FSUniformData, proctex_noise_f),
                                      offsetof(Pica::Shader::Generator::FSUniformData, lighting_global_ambient),
                                      offsetof(Pica::Shader::Generator::FSUniformData, light_src),
                                      offsetof(Pica::Shader::Generator::FSUniformData, const_color),
                                      offsetof(Pica::Shader::Generator::FSUniformData, tev_combiner_buffer_color),
                                      offsetof(Pica::Shader::Generator::FSUniformData, tex_lod_bias),
                                      offsetof(Pica::Shader::Generator::FSUniformData, tex_border_color),
                                      offsetof(Pica::Shader::Generator::FSUniformData, blend_color),
                                      offsetof(Pica::Shader::Generator::FSUniformData, lighting_lut_scale),
                                      offsetof(Pica::Shader::Generator::FSUniformData, tev_scale),
                                      sizeof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, alpha_test_func),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, scissor_test_mode),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, fog_mode),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, fog_flip),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, trunc_divisor),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, trunc_low_divisor),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, trunc_multiplier),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, trunc_enable),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, tex_border_enable_mask),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, logic_op),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, proctex_lut_width),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, proctex_lut_offset0),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, proctex_lut_offset1),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, proctex_lut_offset2),
                                      offsetof(Pica::Shader::Generator::MSL::MetalFSDynamicUniforms, proctex_lut_offset3));
}

std::string ExtractVSUniformCheckShader(const std::string& generated_vs) {
    return generated_vs + fmt::format(R"(
static_assert(sizeof(VSUniformData) == {}, "VSUniformData size mismatch vs C++");
static_assert(sizeof(VSPicaUniformData) == {}, "VSPicaUniformData size mismatch vs C++");
)",
                                      sizeof(Pica::Shader::Generator::VSUniformData),
                                      sizeof(Pica::Shader::Generator::VSPicaUniformData));
}

} // namespace

TEST_CASE("Metal host shaders compile cleanly", "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    CHECK(device.CompileShaderLibrary(HostShaders::METAL_PRESENT_METAL, "metal_present") != nil);
    CHECK(device.CompileShaderLibrary(HostShaders::METAL_SW_RASTER_METAL, "metal_sw_raster") !=
          nil);
    CHECK(device.CompileShaderLibrary(HostShaders::METAL_BLIT_METAL, "metal_blit") != nil);
    CHECK(device.CompileShaderLibrary(HostShaders::METAL_FILTER_METAL, "metal_filter") != nil);
}

TEST_CASE("Generated MSL vertex and fragment shaders compile on Metal", "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;

    // 1. Trivial VS (SW-VS path)
    const std::string trivial_vs = GenerateTrivialVertexShader(true);
    CHECK(device.CompileShaderLibrary(trivial_vs, "trivial_vs") != nil);

    // 2. Programmable HW-VS with subroutines, loops, relative addressing, CMP/IF/MOVA/MAD
    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0),
         nihstro::SourceRegister::MakeInput(0)},
        {nihstro::OpCode::Id::ADD, nihstro::DestRegister::MakeTemporary(0),
         nihstro::SourceRegister::MakeInput(1), nihstro::SourceRegister::MakeFloat(0)},
        {nihstro::OpCode::Id::MUL, nihstro::DestRegister::MakeOutput(2),
         nihstro::SourceRegister::MakeTemporary(0), nihstro::SourceRegister::MakeFloat(1)},
        {nihstro::OpCode::Id::END},
    });
    Pica::ProgramCode program_code{};
    Pica::SwizzleData swizzle_data{};
    std::transform(shbin.program.begin(), shbin.program.end(), program_code.begin(),
                   [](const auto& x) { return x.hex; });
    std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swizzle_data.begin(),
                   [](const auto& x) { return x.hex; });

    Pica::ShaderSetup setup;
    setup.UpdateProgramCode(program_code);
    setup.UpdateSwizzleData(swizzle_data);

    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0b101); // o0 and o2!
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(
        Pica::RasterizerRegs::VSOutputAttributes::COLOR_A);

    PicaVSConfig vs_config{regs, setup};
    ExtraVSConfig extra{};
    extra.use_clip_planes = true;
    extra.sanitize_mul = true;
    extra.load_flags.fill(AttribLoadFlags::Sint);
    extra.load_flags[0] = AttribLoadFlags::Float;

    INFO("PicaVSConfig num_outputs=" << vs_config.state.num_outputs << " output_map=["
                                     << fmt::format("{:#x}, {:#x}, {:#x}, {:#x}",
                                                    vs_config.state.output_map[0],
                                                    vs_config.state.output_map[1],
                                                    vs_config.state.output_map[2],
                                                    vs_config.state.output_map[3])
                                     << "]");
    INFO("GLSL VS reference:\n" << GLSL::GenerateVertexShader(setup, vs_config, extra));

    const std::string vs_src = GenerateVertexShader(setup, vs_config, extra);
    CHECK(device.CompileShaderLibrary(ExtractVSUniformCheckShader(vs_src), "hw_vs") != nil);

    // 3. Fragment shaders (Standard + Lighting + ProcTex, Shadow ROG, Framebuffer Fetch LogicOp/MinMax)
    Pica::Shader::Profile profile{};
    profile.has_clip_planes = true;
    profile.has_fragment_shader_interlock = device.SupportsRasterOrderGroups();
    profile.has_fragment_shader_barycentric = device.SupportsBarycentricCoords();
    profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();

    // Standard FS + Lighting
    regs.lighting.disable.Assign(0);
    regs.lighting.max_light_index.Assign(0);
    regs.lighting.config0.enable_shadow.Assign(1);
    regs.texturing.main_config.texture3_enable.Assign(1);
    regs.texturing.fog_mode.Assign(Pica::TexturingRegs::FogMode::Fog);
    Pica::Shader::FSConfig fs_cfg{regs, false, true};
    MetalBlendConfig blend_cfg{};

    const std::string fs_std = GenerateFragmentShader(fs_cfg, blend_cfg, profile);
    CHECK(device.CompileShaderLibrary(ExtractFSUniformCheckShader(fs_std), "fs_std") != nil);

    // Apple Silicon Framebuffer Fetch LogicOp + Min/Max blend
    blend_cfg.alphablend_enable = false;
    blend_cfg.logic_op = Pica::FramebufferRegs::LogicOp::Xor;
    const std::string fs_logic = GenerateFragmentShader(fs_cfg, blend_cfg, profile);
    CHECK(device.CompileShaderLibrary(ExtractFSUniformCheckShader(fs_logic), "fs_logicop") !=
          nil);

    blend_cfg.alphablend_enable = true;
    blend_cfg.color_blend_eq = Pica::FramebufferRegs::BlendEquation::Min;
    blend_cfg.src_color_factor = Pica::FramebufferRegs::BlendFactor::SourceAlpha;
    blend_cfg.dst_color_factor = Pica::FramebufferRegs::BlendFactor::OneMinusSourceAlpha;
    const std::string fs_minmax = GenerateFragmentShader(fs_cfg, blend_cfg, profile);
    CHECK(device.CompileShaderLibrary(ExtractFSUniformCheckShader(fs_minmax), "fs_minmax") != nil);

    // Depth-only pre-pass (no color attachment even when logic_op == NoOp) & Color-only UI pass (no depth attachment)
    MetalBlendConfig depth_only_cfg{};
    depth_only_cfg.has_color_attachment = false;
    depth_only_cfg.has_depth_attachment = true;
    depth_only_cfg.logic_op = Pica::FramebufferRegs::LogicOp::NoOp;
    const std::string fs_depth_only = GenerateFragmentShader(fs_cfg, depth_only_cfg, profile);
    id<MTLLibrary> fs_depth_only_lib =
        device.CompileShaderLibrary(ExtractFSUniformCheckShader(fs_depth_only), "fs_depth_only");
    CHECK(fs_depth_only_lib != nil);

    MetalBlendConfig color_only_cfg{};
    color_only_cfg.has_color_attachment = true;
    color_only_cfg.has_depth_attachment = false;
    const std::string fs_color_only = GenerateFragmentShader(fs_cfg, color_only_cfg, profile);
    id<MTLLibrary> fs_color_only_lib =
        device.CompileShaderLibrary(ExtractFSUniformCheckShader(fs_color_only), "fs_color_only");
    CHECK(fs_color_only_lib != nil);

    // Apple Silicon Raster Order Group shadow rendering
    regs.framebuffer.output_merger.fragment_operation_mode.Assign(
        Pica::FramebufferRegs::FragmentOperationMode::Shadow);
    Pica::Shader::FSConfig fs_shadow_cfg{regs, false, false};
    const std::string fs_shadow = GenerateFragmentShader(fs_shadow_cfg, MetalBlendConfig{}, profile);
    CHECK(device.CompileShaderLibrary(ExtractFSUniformCheckShader(fs_shadow), "fs_shadow_rog") !=
          nil);

    // Apple Silicon Mesh Shader + Sign-Aligned Quaternion Interpolation check
    if (device.SupportsMeshShaders() && device.SupportsBarycentricCoords()) {
        const std::string mesh_test = R"(
#include <metal_stdlib>
using namespace metal;

struct VertOut {
    float4 position [[position]];
    float4 primary_color [[user(color)]];
    float2 texcoord0 [[user(texcoord0)]];
    float2 texcoord1 [[user(texcoord1)]];
    float2 texcoord2 [[user(texcoord2)]];
    float texcoord0_w [[user(texcoord0_w)]];
    float4 normquat [[user(normquat)]];
    float3 view [[user(view)]];
    float clip_distance [[clip_distance]] [2];
};

using AzaharMesh = metal::mesh<VertOut, void, 96, 32, metal::topology::triangle>;

[[mesh]] void mesh_main(AzaharMesh out_mesh,
                        uint tid [[thread_position_in_threadgroup]]) {
    if (tid == 0) {
        out_mesh.set_primitive_count(1);
    }
    if (tid == 0) {
        VertOut v[3];
        for (uint k = 0; k < 3; ++k) {
            v[k].position = float4(0.0f, 0.0f, 0.5f, 1.0f);
            v[k].primary_color = float4(1.0f);
            v[k].texcoord0 = float2(0.0f);
            v[k].texcoord1 = float2(0.0f);
            v[k].texcoord2 = float2(0.0f);
            v[k].texcoord0_w = 1.0f;
            v[k].normquat = float4(0.0f, 0.0f, 0.0f, (k == 1) ? -1.0f : 1.0f);
            v[k].view = float3(0.0f);
            v[k].clip_distance[0] = 0.0f;
            v[k].clip_distance[1] = 0.0f;
        }
        if (dot(v[0].normquat, v[1].normquat) < 0.0f) { v[1].normquat = -v[1].normquat; }
        if (dot(v[0].normquat, v[2].normquat) < 0.0f) { v[2].normquat = -v[2].normquat; }
        for (uint k = 0; k < 3; ++k) {
            out_mesh.set_vertex(tid * 3 + k, v[k]);
            out_mesh.set_index(tid * 3 + k, tid * 3 + k);
        }
    }
}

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

fragment float4 frag_mesh_test(FSIn in [[stage_in]],
                               float4 dst_color [[color(0)]]) {
    return normalize(in.normquat) + dst_color * 0.5f;
}
)";
        id<MTLLibrary> mesh_lib = device.CompileShaderLibrary(mesh_test, "mesh_bary_test");
        REQUIRE(mesh_lib != nil);

        MTLMeshRenderPipelineDescriptor* mdesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        mdesc.meshFunction = [mesh_lib newFunctionWithName:@"mesh_main"];
        mdesc.fragmentFunction = [mesh_lib newFunctionWithName:@"frag_mesh_test"];
        mdesc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        mdesc.payloadMemoryLength = 0;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso = [device.GetDevice()
            newRenderPipelineStateWithMeshDescriptor:mdesc
                                             options:MTLPipelineOptionNone
                                          reflection:nil
                                               error:&err];
        INFO("Mesh PSO error: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        CHECK(pso != nil);

        // Generated PICA Mesh Shader paired with generated FS (standard and Framebuffer Fetch Min/Max)
        const std::string gen_mesh_src = GenerateMeshShader(setup, vs_config, true, true);
        const std::string checked_mesh_src =
            ExtractVSUniformCheckShader(gen_mesh_src) +
            fmt::format(
                "\nstatic_assert(sizeof(MeshAttribDesc) == {}, \"MeshAttribDesc size mismatch\");\n"
                "static_assert(sizeof(MeshDrawUniforms) == {}, \"MeshDrawUniforms size mismatch\");\n",
                sizeof(MeshAttribDesc), sizeof(MeshDrawUniforms));
        id<MTLLibrary> gen_mesh_lib =
            device.CompileShaderLibrary(checked_mesh_src, "gen_pica_mesh");
        REQUIRE(gen_mesh_lib != nil);

        id<MTLLibrary> fs_std_lib = device.CompileShaderLibrary(fs_std, "fs_std_for_mesh");
        id<MTLLibrary> fs_minmax_lib =
            device.CompileShaderLibrary(fs_minmax, "fs_minmax_for_mesh");
        REQUIRE(fs_std_lib != nil);
        REQUIRE(fs_minmax_lib != nil);

        auto build_mesh_pso = [&](id<MTLLibrary> flib, bool has_color,
                                  bool has_depth) -> id<MTLRenderPipelineState> {
            MTLMeshRenderPipelineDescriptor* desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
            desc.meshFunction = [gen_mesh_lib newFunctionWithName:@"mesh_main"];
            desc.fragmentFunction = [flib newFunctionWithName:@"fragment_main"];
            desc.colorAttachments[0].pixelFormat =
                has_color ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatInvalid;
            desc.depthAttachmentPixelFormat =
                has_depth ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatInvalid;
            desc.stencilAttachmentPixelFormat =
                has_depth ? MTLPixelFormatDepth32Float_Stencil8 : MTLPixelFormatInvalid;
            desc.payloadMemoryLength = 0;
            NSError* pso_err = nil;
            id<MTLRenderPipelineState> out_pso = [device.GetDevice()
                newRenderPipelineStateWithMeshDescriptor:desc
                                                 options:MTLPipelineOptionNone
                                              reflection:nil
                                                   error:&pso_err];
            INFO("Generated Mesh PSO error: "
                 << (pso_err ? [[pso_err localizedDescription] UTF8String] : "none"));
            return out_pso;
        };

        CHECK(build_mesh_pso(fs_std_lib, true, true) != nil);
        CHECK(build_mesh_pso(fs_minmax_lib, true, true) != nil);
        CHECK(build_mesh_pso(fs_depth_only_lib, false, true) != nil);
        CHECK(build_mesh_pso(fs_color_only_lib, true, false) != nil);

        // Execute live drawMeshThreadgroups + capture scope + debug group on GPU
        Metal::Scheduler scheduler{device};
        device.BeginFrameCaptureScope();
        scheduler.PushDebugGroup("MetalMeshE2E");

        id<MTLBuffer> dummy_buf =
            [device.GetDevice() newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        REQUIRE(dummy_buf != nil);
        std::memset([dummy_buf contents], 0, 4096);

        // Provide one degenerate-safe clip-space triangle in stream0 (attrib0 = float4 pos)
        struct SimpleVert {
            float pos[4];
            float color[4];
        };
        auto* verts = reinterpret_cast<SimpleVert*>([dummy_buf contents]);
        verts[0] = {{-0.5f, -0.5f, 0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}};
        verts[1] = {{0.5f, -0.5f, 0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}};
        verts[2] = {{0.0f, 0.5f, 0.5f, 1.0f}, {0.0f, 0.0f, 1.0f, 1.0f}};

        MeshDrawUniforms mesh_u{};
        mesh_u.triangle_count = 1;
        mesh_u.topology = 0;
        mesh_u.is_indexed = 0;
        mesh_u.base_vertex = 0;
        for (u32 i = 0; i < 16; ++i) {
            mesh_u.attribs[i] = MeshAttribDesc{
                .binding = 0,
                .offset = (i == 1) ? 16u : 0u,
                .stride = sizeof(SimpleVert),
                .format = 3,
                .size = 4,
                .fixed = (i > 1) ? 1u : 0u,
            };
        }
        id<MTLBuffer> mesh_u_buf =
            [device.GetDevice() newBufferWithBytes:&mesh_u
                                            length:sizeof(mesh_u)
                                           options:MTLResourceStorageModeShared];

        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:16
                                                              height:16
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        rt_desc.pixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        rt_desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> depth_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = depth_rt;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.stencilAttachment.texture = depth_rt;
        rp.stencilAttachment.loadAction = MTLLoadActionClear;
        rp.stencilAttachment.storeAction = MTLStoreActionDontCare;

        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;
        rp_key.depth.texture = (__bridge void*)depth_rt;
        rp_key.stencil.texture = (__bridge void*)depth_rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc pushDebugGroup:@"MeshDrawPass"];
        [enc setRenderPipelineState:build_mesh_pso(fs_minmax_lib, true, true)];
        for (u32 b = 0; b < 13; ++b) {
            [enc setMeshBuffer:dummy_buf offset:0 atIndex:b];
        }
        [enc setMeshBuffer:dummy_buf offset:256 atIndex:16];
        [enc setMeshBuffer:dummy_buf offset:512 atIndex:17];
        [enc setMeshBuffer:mesh_u_buf offset:0 atIndex:18];
        [enc setMeshBuffer:dummy_buf offset:1024 atIndex:19];
        [enc setFragmentBuffer:dummy_buf offset:0 atIndex:0];
        [enc setFragmentBuffer:dummy_buf offset:0 atIndex:1];
        [enc setFragmentBuffer:dummy_buf offset:0 atIndex:2];
        [enc setFragmentBuffer:dummy_buf offset:0 atIndex:3];
        const MetalFSDynamicUniforms default_fs_dyn{};
        [enc setFragmentBytes:&default_fs_dyn length:sizeof(default_fs_dyn) atIndex:4];
        [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc popDebugGroup];
        scheduler.EndEncoding();
        scheduler.PopDebugGroup();
        scheduler.Finish();
        device.EndFrameCaptureScope();
        CHECK(scheduler.CompletedTick() >= 1);
    }
}

TEST_CASE("Metal mesh shader multi-threadgroup and topologies", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("No Apple7+ Mesh Shader Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};

    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0x7); // o0 (pos), o1 (color), o2 (unused/extra!)
    regs.lighting.disable.Assign(0);
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);

    // Deliberately fill unused attributes [2..6] with 0 (Semantic::POSITION_X) and compile with
    // o0=v0, o1=v1, and o2=v2; EmitPicaOutputPacking must still stop at vs_output_total (2)!
    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0),
         nihstro::SourceRegister::MakeInput(0)},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(1),
         nihstro::SourceRegister::MakeInput(1)},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(2),
         nihstro::SourceRegister::MakeInput(2)},
        {nihstro::OpCode::Id::END},
    });
    Pica::ShaderSetup setup;
    for (size_t i = 0; i < shbin.program.size(); ++i) {
        setup.UpdateProgramCode(i, shbin.program[i].hex);
    }
    for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
    }

    const PicaVSConfig vs_cfg{regs, setup};
    REQUIRE(vs_cfg.state.gs_state.vs_output_total == 2);
    REQUIRE(vs_cfg.state.num_outputs == 3);

    const std::string mesh_src = MSL::GenerateMeshShader(setup, vs_cfg, true, false);
    id<MTLLibrary> mesh_lib = device.CompileShaderLibrary(mesh_src, "multi_tg_mesh_vs");
    REQUIRE(mesh_lib != nil);

    regs.framebuffer.output_merger.depth_test_enable.Assign(0);
    regs.framebuffer.output_merger.depth_write_enable.Assign(0);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

    Pica::Shader::FSConfig fs_cfg{regs, true, false};
    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = 1;
    fs_cfg.ApplyProfile(profile);
    MSL::MetalBlendConfig blend_cfg{};
    blend_cfg.has_color_attachment = true;
    blend_cfg.has_depth_attachment = false;
    blend_cfg.has_depth_attachment = false;
    const std::string fs_src = MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile);
    id<MTLLibrary> fs_lib = device.CompileShaderLibrary(fs_src, "multi_tg_fs");
    REQUIRE(fs_lib != nil);

    MTLMeshRenderPipelineDescriptor* pso_desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
    pso_desc.meshFunction = [mesh_lib newFunctionWithName:@"mesh_main"];
    pso_desc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
    pso_desc.payloadMemoryLength = 0;
    pso_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pso_desc.rasterSampleCount = 1;
    NSError* pso_err = nil;
    id<MTLRenderPipelineState> pso =
        [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:pso_desc
                                                             options:MTLPipelineOptionNone
                                                          reflection:nil
                                                               error:&pso_err];
    REQUIRE(pso != nil);

    constexpr u32 kWidth = 100;
    constexpr u32 kHeight = 100;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kWidth
                                                          height:kHeight
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    struct SimpleVert {
        float pos[4];
        float col[4];
    };

    VSUniformData vs_u{};
    vs_u.enable_clip1 = 0;
    vs_u.flip_viewport = 1;
    VSPicaUniformData pica_u{};
    pica_u.SetFromRegs(setup);

    auto run_mesh_draw = [&](const std::vector<SimpleVert>& verts, const std::vector<u16>& indices,
                             u32 tri_count, u32 topology, u32 base_vertex) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;

        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;

        id<MTLBuffer> vbuf =
            [device.GetDevice() newBufferWithBytes:verts.data()
                                            length:verts.size() * sizeof(SimpleVert)
                                           options:MTLResourceStorageModeShared];
        const NSUInteger vbuf_offset = static_cast<NSUInteger>(base_vertex) * sizeof(SimpleVert);
        id<MTLBuffer> ibuf = nil;
        if (!indices.empty()) {
            ibuf = [device.GetDevice() newBufferWithBytes:indices.data()
                                                   length:indices.size() * sizeof(u16)
                                                  options:MTLResourceStorageModeShared];
        } else {
            const u32 zero = 0;
            ibuf = [device.GetDevice() newBufferWithBytes:&zero
                                                   length:sizeof(u32)
                                                  options:MTLResourceStorageModeShared];
        }
        const SimpleVert bad_default{{-9.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};
        id<MTLBuffer> dummy_buf =
            [device.GetDevice() newBufferWithBytes:&bad_default
                                            length:sizeof(bad_default)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsu_buf =
            [device.GetDevice() newBufferWithBytes:&vs_u
                                            length:sizeof(vs_u)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> picau_buf =
            [device.GetDevice() newBufferWithBytes:&pica_u
                                            length:sizeof(pica_u)
                                           options:MTLResourceStorageModeShared];
        MSL::MeshDrawUniforms mesh_u{};
        mesh_u.triangle_count = tri_count;
        mesh_u.topology = topology;
        mesh_u.is_indexed = indices.empty() ? 0u : 1u;
        mesh_u.base_vertex = base_vertex;
        for (u32 i = 0; i < 16; ++i) {
            mesh_u.attribs[i] = MSL::MeshAttribDesc{
                .binding = (i <= 1) ? 0u : 1u,
                .offset = (i == 1) ? static_cast<u32>(offsetof(SimpleVert, col)) : 0u,
                .stride = static_cast<u32>(sizeof(SimpleVert)),
                .format = 3,
                .size = 4,
                .fixed = (i > 1) ? 1u : 0u,
            };
        }
        id<MTLBuffer> meshu_buf =
            [device.GetDevice() newBufferWithBytes:&mesh_u
                                            length:sizeof(mesh_u)
                                           options:MTLResourceStorageModeShared];
        FSUniformData fs_u{};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        id<MTLBuffer> fs_u_buf =
            [device.GetDevice() newBufferWithBytes:&fs_u
                                            length:sizeof(fs_u)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> fs_dummy =
            [device.GetDevice() newBufferWithLength:4096
                                            options:MTLResourceStorageModeShared];

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setMeshBuffer:vbuf offset:vbuf_offset atIndex:0];
        for (u32 b = 1; b < 13; ++b) {
            [enc setMeshBuffer:dummy_buf offset:0 atIndex:b];
        }
        [enc setMeshBuffer:vsu_buf offset:0 atIndex:16];
        [enc setMeshBuffer:picau_buf offset:0 atIndex:17];
        [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
        [enc setMeshBuffer:ibuf offset:0 atIndex:19];
        [enc setFragmentBuffer:fs_u_buf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fs_dummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        const u32 threadgroups = (tri_count + 31u) / 32u;
        [enc drawMeshThreadgroups:MTLSizeMake(threadgroups, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kWidth * kHeight * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kWidth * 4
                fromRegion:MTLRegionMake2D(0, 0, kWidth, kHeight)
               mipmapLevel:0];
        return pixels;
    };

    SECTION("100 triangles (4 threadgroups) TriangleList + vs_output_total guard") {
        std::vector<SimpleVert> verts;
        verts.reserve(300);
        for (u32 t = 0; t < 100; ++t) {
            const u32 col = t % 10;
            const u32 row = t / 10;
            const float x0 = -1.0f + (col + 0.1f) * 0.2f;
            const float x1 = -1.0f + (col + 0.9f) * 0.2f;
            const float y0 = 1.0f - (row + 0.1f) * 0.2f;
            const float y1 = 1.0f - (row + 0.9f) * 0.2f;
            verts.push_back({{x0, y0, -0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}});
            verts.push_back({{x1, y0, -0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}});
            verts.push_back({{x0, y1, -0.5f, 1.0f}, {1.0f, 0.0f, 0.0f, 1.0f}});
        }
        const auto pixels = run_mesh_draw(verts, {}, 100, 0, 0);
        for (u32 t = 0; t < 100; ++t) {
            const u32 px = (t % 10) * 10 + 3;
            const u32 py = (t / 10) * 10 + 3;
            const u8 r = pixels[(py * kWidth + px) * 4 + 0];
            INFO("Cell t=" << t << " px=" << px << " py=" << py);
            CHECK(r > 200);
        }
    }

    SECTION("36 triangles (2 threadgroups) TriangleStrip") {
        std::vector<SimpleVert> verts;
        // Strip spanning x in [-0.9, 0.9], y in [-0.4, 0.4]
        for (u32 i = 0; i < 38; ++i) {
            const float t = static_cast<float>(i / 2) / 18.0f;
            const float x = -0.9f + t * 1.8f;
            const float y = (i % 2 == 0) ? 0.4f : -0.4f;
            verts.push_back({{x, y, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}});
        }
        const auto pixels = run_mesh_draw(verts, {}, 36, 1, 0);
        CHECK(pixels[(50 * kWidth + 10) * 4 + 1] > 200);
        CHECK(pixels[(50 * kWidth + 50) * 4 + 1] > 200);
        CHECK(pixels[(50 * kWidth + 90) * 4 + 1] > 200);
    }

    SECTION("36 triangles (2 threadgroups) Indexed TriangleFan with base_vertex") {
        std::vector<SimpleVert> verts(4, SimpleVert{{0, 0, 0, 1}, {0, 0, 0, 1}});
        verts.push_back({{0.0f, 0.0f, -0.5f, 1.0f}, {0.0f, 0.0f, 1.0f, 1.0f}});
        for (u32 i = 0; i <= 36; ++i) {
            const float ang = static_cast<float>(i) / 36.0f * 6.2831853f;
            verts.push_back({{0.8f * std::cos(ang), 0.8f * std::sin(ang), -0.5f, 1.0f},
                             {0.0f, 0.0f, 1.0f, 1.0f}});
        }
        std::vector<u16> indices;
        for (u32 i = 0; i < 38; ++i) {
            indices.push_back(static_cast<u16>(4 + i));
        }
        const auto pixels = run_mesh_draw(verts, indices, 36, 2, 4);
        CHECK(pixels[(50 * kWidth + 50) * 4 + 2] > 200);
        CHECK(pixels[(30 * kWidth + 50) * 4 + 2] > 200);
        CHECK(pixels[(70 * kWidth + 50) * 4 + 2] > 200);
    }

    SECTION("fetch_mesh_attrib Byte, UByte, Short, Fixed formats") {
        // Test signed Byte (format 0), unsigned UByte (1), signed Short (2), and fixed (binding 1)
        struct PackedVert {
            s16 pos[4]; // scale by 1/32768 via VS uniforms or direct: (-1..+1) -> (-1, -1) / (+1, +1)
            s8 signed_c[4];
            u8 unsigned_c[4];
        };
        const PackedVert v0{{-1, -1, -1, 1}, {-128, 0, 0, 0}, {0, 255, 0, 255}};
        const PackedVert v1{{1, -1, -1, 1}, {-128, 0, 0, 0}, {0, 255, 0, 255}};
        const PackedVert v2{{0, 1, -1, 1}, {-128, 0, 0, 0}, {0, 255, 0, 255}};
        const std::array<PackedVert, 3> pverts = {v0, v1, v2};
        const std::array<float, 4> fixed_col = {0.0f, 0.0f, 1.0f, 1.0f};

        // VS: o0 = v0 (Short), o1 = fixed(v3) + signed_c (wait: check sign of s8 & s16!)
        // Simpler: compile audit_fetch compute kernel using fetch_mesh_attrib directly!
        std::string probe_src = mesh_src + R"(
kernel void test_fetch_mesh_attrib(constant uchar* s0 [[buffer(0)]],
                                   constant uchar* s1 [[buffer(1)]],
                                   constant MeshDrawUniforms& md [[buffer(2)]],
                                   device float4* results [[buffer(3)]],
                                   uint tid [[thread_position_in_grid]]) {
    if (tid > 0u) return;
    results[0] = fetch_mesh_attrib(s0, 0u, md.attribs[0]); // Short (4 elements)
    results[1] = fetch_mesh_attrib(s0, 0u, md.attribs[1]); // Signed Byte (4 elements)
    results[2] = fetch_mesh_attrib(s0, 0u, md.attribs[2]); // Unsigned UByte (4 elements)
    results[3] = fetch_mesh_attrib(s1, 99u, md.attribs[3]); // Fixed Float (ignores vtx_idx=99)
    results[4] = fetch_mesh_attrib(s0, 1u, md.attribs[4]); // Short (2 elements -> zw = 0,1!)
}
)";
        id<MTLLibrary> probe_lib = device.CompileShaderLibrary(probe_src, "mesh_attrib_probe");
        REQUIRE(probe_lib != nil);
        id<MTLFunction> fn = [probe_lib newFunctionWithName:@"test_fetch_mesh_attrib"];
        NSError* err = nil;
        id<MTLComputePipelineState> cps =
            [device.GetDevice() newComputePipelineStateWithFunction:fn error:&err];
        REQUIRE(cps != nil);

        MSL::MeshDrawUniforms md{};
        md.attribs[0] = {0, 0, sizeof(PackedVert), 2, 4, 0, 0, 0}; // Short x4
        md.attribs[1] = {0, offsetof(PackedVert, signed_c), sizeof(PackedVert), 0, 4, 0, 0, 0}; // Byte x4
        md.attribs[2] = {0, offsetof(PackedVert, unsigned_c), sizeof(PackedVert), 1, 4, 0, 0, 0}; // UByte x4
        md.attribs[3] = {1, 0, 16, 3, 4, 1, 0, 0}; // Fixed Float x4
        md.attribs[4] = {0, 0, sizeof(PackedVert), 2, 2, 0, 0, 0}; // Short x2

        id<MTLBuffer> b0 = [device.GetDevice() newBufferWithBytes:pverts.data()
                                                           length:sizeof(pverts)
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> b1 = [device.GetDevice() newBufferWithBytes:fixed_col.data()
                                                           length:sizeof(fixed_col)
                                                          options:MTLResourceStorageModeShared];
        id<MTLBuffer> bmd = [device.GetDevice() newBufferWithBytes:&md
                                                            length:sizeof(md)
                                                           options:MTLResourceStorageModeShared];
        std::array<std::array<float, 4>, 5> res{};
        id<MTLBuffer> bout = [device.GetDevice() newBufferWithLength:sizeof(res)
                                                             options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [device.GetCommandQueue() commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps];
        [ce setBuffer:b0 offset:0 atIndex:0];
        [ce setBuffer:b1 offset:0 atIndex:1];
        [ce setBuffer:bmd offset:0 atIndex:2];
        [ce setBuffer:bout offset:0 atIndex:3];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::memcpy(res.data(), [bout contents], sizeof(res));

        CHECK(res[0] == std::array<float, 4>{-1.0f, -1.0f, -1.0f, 1.0f});
        CHECK(res[1] == std::array<float, 4>{-128.0f, 0.0f, 0.0f, 0.0f});
        CHECK(res[2] == std::array<float, 4>{0.0f, 255.0f, 0.0f, 255.0f});
        CHECK(res[3] == std::array<float, 4>{0.0f, 0.0f, 1.0f, 1.0f});
        CHECK(res[4] == std::array<float, 4>{1.0f, -1.0f, 0.0f, 1.0f});
    }
}

TEST_CASE("Metal HardwareVertex trivial VS and HW VS vertex descriptor draws", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    struct RasterizerAccessor : VideoCore::RasterizerAccelerated {
        using VideoCore::RasterizerAccelerated::HardwareVertex;
    };
    using HWVert = RasterizerAccessor::HardwareVertex;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    // 1. Verify HardwareVertex exact byte layout and draw 2 triangles via GenerateTrivialVertexShader
    {
        const std::string trivial_src = MSL::GenerateTrivialVertexShader(true);
        const std::string check_src = trivial_src + fmt::format(R"(
static_assert(sizeof(HardwareVertex) == {}, "HardwareVertex size mismatch");
static_assert(__builtin_offsetof(HardwareVertex, normquat) == {}, "normquat offset");
static_assert(__builtin_offsetof(HardwareVertex, view) == {}, "view offset");
)",
                                                                sizeof(HWVert),
                                                                offsetof(HWVert, normquat),
                                                                offsetof(HWVert, view));
        id<MTLLibrary> vs_lib = device.CompileShaderLibrary(check_src, "trivial_hwvert_vs");
        REQUIRE(vs_lib != nil);

        Pica::RegsInternal regs{};
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.depth_write_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        Pica::Shader::FSConfig fs_cfg{regs, true, false};
        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = 1;
        fs_cfg.ApplyProfile(profile);
        MSL::MetalBlendConfig blend_cfg{};
        blend_cfg.has_color_attachment = true;
        blend_cfg.has_depth_attachment = false;
        id<MTLLibrary> fs_lib = device.CompileShaderLibrary(
            MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "trivial_hwvert_fs");
        REQUIRE(fs_lib != nil);

        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = [vs_lib newFunctionWithName:@"vertex_main"];
        desc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&err];
        REQUIRE(pso != nil);

        // 2 triangles: left red (vertices 0..2), right green (vertices 3..5)
        std::array<HWVert, 6> verts{};
        auto make_v = [](float x, float y, float r, float g) {
            HWVert v{};
            v.position = {x, y, -0.5f, 1.0f};
            v.color = {r, g, 0.0f, 1.0f};
            v.normquat = {0.0f, 0.0f, 0.0f, 1.0f};
            return v;
        };
        verts[0] = make_v(-1.0f, -1.0f, 1.0f, 0.0f);
        verts[1] = make_v(0.0f, -1.0f, 1.0f, 0.0f);
        verts[2] = make_v(-0.5f, 1.0f, 1.0f, 0.0f);
        verts[3] = make_v(0.0f, -1.0f, 0.0f, 1.0f);
        verts[4] = make_v(1.0f, -1.0f, 0.0f, 1.0f);
        verts[5] = make_v(0.5f, 1.0f, 0.0f, 1.0f);

        constexpr u32 kDim = 32;
        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
        FSUniformData fs_u{};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }

        id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                             length:sizeof(verts)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                               length:sizeof(vs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsubuf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                               length:sizeof(fs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsdummy = [device.GetDevice() newBufferWithLength:4096
                                                                options:MTLResourceStorageModeShared];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setVertexBuffer:vbuf offset:0 atIndex:0];
        [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        // Left triangle center (~x=8, y=16) -> Red; Right triangle center (~x=24, y=16) -> Green
        CHECK(pixels[(16 * kDim + 8) * 4 + 0] > 200);
        CHECK(pixels[(16 * kDim + 8) * 4 + 1] < 20);
        CHECK(pixels[(16 * kDim + 24) * 4 + 1] > 200);
        CHECK(pixels[(16 * kDim + 24) * 4 + 0] < 20);
    }

    // 2. Verify FS lighting with zero normquat (safe_normalize4), Dot3_RGB, and AlphaTest
    {
        Pica::RegsInternal regs{};
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.depth_write_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
        regs.framebuffer.output_merger.alpha_test.func.Assign(
            Pica::FramebufferRegs::CompareFunc::GreaterThan);
        regs.framebuffer.output_merger.alpha_test.ref.Assign(100);
        regs.lighting.disable.Assign(0);
        regs.lighting.max_light_index.Assign(0);
        regs.lighting.light[0].config.directional.Assign(1);
        regs.texturing.fog_mode.Assign(Pica::TexturingRegs::FogMode::Fog);
        regs.texturing.tev_stage0.color_op.Assign(
            Pica::TexturingRegs::TevStageConfig::Operation::MultiplyThenAdd);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryFragmentColor);
        regs.texturing.tev_stage0.color_source2.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::Constant);
        regs.texturing.tev_stage0.color_source3.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::Constant);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        Pica::Shader::FSConfig fs_cfg{regs, true, false};
        Pica::Shader::Profile profile{};
        profile.enable_accurate_mul = 1;
        profile.has_clip_planes = 1;
        profile.has_gl_ext_framebuffer_fetch = 1;
        fs_cfg.ApplyProfile(profile);
        MSL::MetalBlendConfig blend_cfg{};
        blend_cfg.has_color_attachment = true;
        blend_cfg.has_depth_attachment = false;
        const std::string fs_src = MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile);
        id<MTLLibrary> fs_lib = device.CompileShaderLibrary(fs_src, "sm3dl_feature_fs");
        id<MTLLibrary> vs_lib =
            device.CompileShaderLibrary(MSL::GenerateTrivialVertexShader(true), "sm3dl_feature_vs");
        REQUIRE(fs_lib != nil);
        REQUIRE(vs_lib != nil);

        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = [vs_lib newFunctionWithName:@"vertex_main"];
        desc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&err];
        REQUIRE(pso != nil);

        // Draw 2 triangles with zero normquat and view (previously NaN black!):
        // Left passes AlphaTest (alpha=1.0), Right fails AlphaTest (alpha=0.2 < 100/255)
        std::array<HWVert, 6> verts{};
        auto make_v = [](float x, float y, float a) {
            HWVert v{};
            v.position = {x, y, -0.5f, 1.0f};
            v.color = {1.0f, 1.0f, 1.0f, a};
            v.normquat = {0.0f, 0.0f, 0.0f, 0.0f}; // degenerate!
            v.view = {0.0f, 0.0f, 0.0f};           // degenerate!
            return v;
        };
        verts[0] = make_v(-1.0f, -1.0f, 1.0f);
        verts[1] = make_v(0.0f, -1.0f, 1.0f);
        verts[2] = make_v(-0.5f, 1.0f, 1.0f);
        verts[3] = make_v(0.0f, -1.0f, 0.2f);
        verts[4] = make_v(1.0f, -1.0f, 0.2f);
        verts[5] = make_v(0.5f, 1.0f, 0.2f);

        constexpr u32 kDim = 32;
        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
        FSUniformData fs_u{};
        fs_u.alphatest_ref = 100;
        fs_u.depth_scale = -1.0f;
        fs_u.depth_offset = 0.0f;
        fs_u.lighting_global_ambient = {0.2f, 0.4f, 0.1f};
        fs_u.const_color[0] = {0.5f, 0.5f, 0.5f, 1.0f};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        std::array<Common::Vec2f, 256> lut_data{};
        lut_data.fill(Common::Vec2f{1.0f, 0.0f});

        id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                             length:sizeof(verts)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                               length:sizeof(vs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsubuf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                               length:sizeof(fs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> lutbuf = [device.GetDevice() newBufferWithBytes:lut_data.data()
                                                               length:sizeof(lut_data)
                                                              options:MTLResourceStorageModeShared];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setVertexBuffer:vbuf offset:0 atIndex:0];
        [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        [enc setFragmentBuffer:lutbuf offset:0 atIndex:1];
        [enc setFragmentBuffer:lutbuf offset:0 atIndex:2];
        [enc setFragmentBuffer:lutbuf offset:0 atIndex:3];
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        // Left: lit + const color (non-zero finite!)
        CHECK(pixels[(16 * kDim + 8) * 4 + 1] > 120);
        // Right: discarded by alpha test -> remains clear black
        CHECK(pixels[(16 * kDim + 24) * 4 + 1] == 0);
    }
}

TEST_CASE("Metal culling and winding match PICA/OpenGL convention", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using CullMode = Pica::RasterizerRegs::CullMode;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    struct RasterizerAccessor : VideoCore::RasterizerAccelerated {
        using VideoCore::RasterizerAccelerated::HardwareVertex;
    };
    using HWVert = RasterizerAccessor::HardwareVertex;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0x3);
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    regs.framebuffer.output_merger.depth_test_enable.Assign(0);
    regs.framebuffer.output_merger.depth_write_enable.Assign(0);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0),
         nihstro::SourceRegister::MakeInput(0)},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(1),
         nihstro::SourceRegister::MakeInput(1)},
        {nihstro::OpCode::Id::END},
    });
    Pica::ShaderSetup setup;
    for (size_t i = 0; i < shbin.program.size(); ++i) {
        setup.UpdateProgramCode(i, shbin.program[i].hex);
    }
    for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
    }

    Pica::Shader::FSConfig fs_cfg{regs, true, false};
    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = 1;
    fs_cfg.ApplyProfile(profile);
    MSL::MetalBlendConfig blend_cfg{};
    blend_cfg.has_color_attachment = true;
    blend_cfg.has_depth_attachment = false;
    blend_cfg.has_depth_attachment = false;
    id<MTLLibrary> fs_lib =
        device.CompileShaderLibrary(MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "cull_fs");
    id<MTLLibrary> trivial_lib =
        device.CompileShaderLibrary(MSL::GenerateTrivialVertexShader(true), "cull_trivial_vs");
    REQUIRE(fs_lib != nil);
    REQUIRE(trivial_lib != nil);

    MTLRenderPipelineDescriptor* vs_desc = [[MTLRenderPipelineDescriptor alloc] init];
    vs_desc.vertexFunction = [trivial_lib newFunctionWithName:@"vertex_main"];
    vs_desc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
    vs_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    vs_desc.rasterSampleCount = 1;
    NSError* err = nil;
    id<MTLRenderPipelineState> vs_pso =
        [device.GetDevice() newRenderPipelineStateWithDescriptor:vs_desc error:&err];
    REQUIRE(vs_pso != nil);

    id<MTLRenderPipelineState> mesh_pso = nil;
    if (device.SupportsMeshShaders() && device.SupportsBarycentricCoords()) {
        PicaVSConfig vs_cfg{regs, setup};
        id<MTLLibrary> mesh_lib =
            device.CompileShaderLibrary(MSL::GenerateMeshShader(setup, vs_cfg, true, false), "cull_mesh");
        REQUIRE(mesh_lib != nil);
        MTLMeshRenderPipelineDescriptor* mdesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        mdesc.meshFunction = [mesh_lib newFunctionWithName:@"mesh_main"];
        mdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        mdesc.payloadMemoryLength = 0;
        mdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        mdesc.rasterSampleCount = 1;
        mesh_pso = [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:mdesc
                                                                         options:MTLPipelineOptionNone
                                                                      reflection:nil
                                                                           error:&err];
        REQUIRE(mesh_pso != nil);
    }

    constexpr u32 kDim = 32;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    // Left tri (CCW in GL NDC): (0,0) -> (0.8,0) -> (0,0.8)  [x in [-0.9,-0.1], y in [-0.4,0.6]]
    // Right tri (CW in GL NDC): (0,0) -> (0,0.8) -> (0.8,0)   [x in [0.1,0.9], y in [-0.4,0.6]]
    std::array<HWVert, 6> hw_verts{};
    struct SimpleVert {
        float pos[4];
        float col[4];
    };
    std::array<SimpleVert, 6> simple_verts{};
    auto set_v = [&](u32 idx, float x, float y, float r, float g) {
        hw_verts[idx].position = {x, y, -0.5f, 1.0f};
        hw_verts[idx].color = {r, g, 0.0f, 1.0f};
        hw_verts[idx].normquat = {0, 0, 0, 1};
        simple_verts[idx] = {{x, y, -0.5f, 1.0f}, {r, g, 0.0f, 1.0f}};
    };
    // CCW in GL bottom-up coords: (-0.9,-0.4) -> (-0.1,-0.4) -> (-0.9,0.6)
    set_v(0, -0.9f, -0.4f, 1.0f, 0.0f);
    set_v(1, -0.1f, -0.4f, 1.0f, 0.0f);
    set_v(2, -0.9f, 0.6f, 1.0f, 0.0f);
    // CW in GL bottom-up coords: (0.1,-0.4) -> (0.1,0.6) -> (0.9,-0.4)
    set_v(3, 0.1f, -0.4f, 0.0f, 1.0f);
    set_v(4, 0.1f, 0.6f, 0.0f, 1.0f);
    set_v(5, 0.9f, -0.4f, 0.0f, 1.0f);

    id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:hw_verts.data()
                                                         length:sizeof(hw_verts)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> svbuf = [device.GetDevice() newBufferWithBytes:simple_verts.data()
                                                          length:sizeof(simple_verts)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> dummy_buf = [device.GetDevice() newBufferWithLength:4096
                                                              options:MTLResourceStorageModeShared];
    VSPicaUniformData pica_u{};
    pica_u.SetFromRegs(setup);
    id<MTLBuffer> picau_buf = [device.GetDevice() newBufferWithBytes:&pica_u
                                                              length:sizeof(pica_u)
                                                             options:MTLResourceStorageModeShared];
    FSUniformData fs_u{};
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    id<MTLBuffer> fsu_buf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                            length:sizeof(fs_u)
                                                           options:MTLResourceStorageModeShared];
    MSL::MeshDrawUniforms mesh_u{};
    mesh_u.triangle_count = 2;
    mesh_u.topology = 0;
    for (u32 i = 0; i < 16; ++i) {
        mesh_u.attribs[i] = MSL::MeshAttribDesc{
            .binding = (i <= 1) ? 0u : 1u,
            .offset = (i == 1) ? static_cast<u32>(offsetof(SimpleVert, col)) : 0u,
            .stride = static_cast<u32>(sizeof(SimpleVert)),
            .format = 3,
            .size = 4,
            .fixed = (i > 1) ? 1u : 0u,
        };
    }
    id<MTLBuffer> meshu_buf = [device.GetDevice() newBufferWithBytes:&mesh_u
                                                              length:sizeof(mesh_u)
                                                             options:MTLResourceStorageModeShared];

    auto test_cull = [&](bool use_mesh, CullMode mode, bool is_flipped, bool expect_ccw_kept,
                         bool expect_cw_kept) {
        VSUniformData vs_u{};
        vs_u.flip_viewport = is_flipped ? 1 : 0;
        id<MTLBuffer> vsu_buf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                                length:sizeof(vs_u)
                                                               options:MTLResourceStorageModeShared];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setFrontFacingWinding:Metal::PicaToMTL::FrontFacingWinding(mode)];
        [enc setCullMode:Metal::PicaToMTL::CullMode(mode, is_flipped)];
        if (use_mesh) {
            [enc setRenderPipelineState:mesh_pso];
            [enc setMeshBuffer:svbuf offset:0 atIndex:0];
            for (u32 b = 1; b < 13; ++b) {
                [enc setMeshBuffer:dummy_buf offset:0 atIndex:b];
            }
            [enc setMeshBuffer:vsu_buf offset:0 atIndex:16];
            [enc setMeshBuffer:picau_buf offset:0 atIndex:17];
            [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
            [enc setMeshBuffer:dummy_buf offset:0 atIndex:19];
        } else {
            [enc setRenderPipelineState:vs_pso];
            [enc setVertexBuffer:vbuf offset:0 atIndex:0];
            [enc setVertexBuffer:vsu_buf offset:0 atIndex:16];
        }
        [enc setFragmentBuffer:fsu_buf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:dummy_buf offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        if (use_mesh) {
            [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                  threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        // Sample inside both left (x=5) and right (x=21) triangles across y=15 (flipped=true -> y~16, flipped=false -> y~16)
        u32 left_red = 0;
        u32 right_green = 0;
        for (u32 y = 0; y < kDim; ++y) {
            for (u32 x = 0; x < kDim; ++x) {
                left_red += pixels[(y * kDim + x) * 4 + 0] > 200 ? 1 : 0;
                right_green += pixels[(y * kDim + x) * 4 + 1] > 200 ? 1 : 0;
            }
        }
        INFO("use_mesh=" << use_mesh << " mode=" << static_cast<int>(mode)
                         << " is_flipped=" << is_flipped << " left_red=" << left_red
                         << " right_green=" << right_green);
        CHECK((left_red > 0) == expect_ccw_kept);
        CHECK((right_green > 0) == expect_cw_kept);
    };

    for (bool use_mesh : {false, true}) {
        if (use_mesh && mesh_pso == nil) {
            continue;
        }
        // Matches gl_rasterizer.cpp + pica_to_vk.h:
        // When flipped=false: KeepCCW keeps CCW tri; KeepCW keeps CW tri.
        // When flipped=true:  Y negation in clip space reverses triangle winding BEFORE culling,
        //                     AND gl_rasterizer/pica_to_vk sets CullMode Front so the SAME logical tri
        //                     is culled? Wait: let's check both flipped=false and flipped=true!
        test_cull(use_mesh, CullMode::KeepAll, false, true, true);
        test_cull(use_mesh, CullMode::KeepCounterClockWise, false, true, false);
        test_cull(use_mesh, CullMode::KeepClockWise, false, false, true);
        test_cull(use_mesh, CullMode::KeepAll, true, true, true);
        test_cull(use_mesh, CullMode::KeepCounterClockWise, true, true, false);
        test_cull(use_mesh, CullMode::KeepClockWise, true, false, true);
    }
}

TEST_CASE("Metal HW VS vertex descriptor, MOVA skinning, and large 16k tri mesh draw",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    // Programmable PICA VS:
    // v0: Float4 pos
    // v1: Short4 (v1.x = bone base offset)
    // v2: Byte3 color scale
    // v3: UByte2 (color boost)
    // MOVA a0.x, v1.x
    // o0 = v0 + c[10 + a0.x] (relative uniform translation!)
    // o1 = (v2 * c1) + (v3 * c2)
    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0x3);
    regs.vs.max_input_attribute_index.Assign(3);
    regs.vs.input_attribute_to_register_map_low = 0x3210u;
    regs.lighting.disable.Assign(0);
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    regs.framebuffer.output_merger.depth_test_enable.Assign(0);
    regs.framebuffer.output_merger.depth_write_enable.Assign(0);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {nihstro::OpCode::Id::MOVA, nihstro::DestRegister{}, "x",
         nihstro::SourceRegister::MakeInput(1), "x", nihstro::SourceRegister{}, "",
         nihstro::InlineAsm::RelativeAddress::A1},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeTemporary(1), "xyzw",
         nihstro::SourceRegister::MakeFloat(10), "xyzw", nihstro::SourceRegister{}, "",
         nihstro::InlineAsm::RelativeAddress::A1},
        {nihstro::OpCode::Id::ADD, nihstro::DestRegister::MakeOutput(0), "xyzw",
         nihstro::SourceRegister::MakeInput(0), "xyzw",
         nihstro::SourceRegister::MakeTemporary(1), "xyzw"},
        {nihstro::OpCode::Id::MUL, nihstro::DestRegister::MakeTemporary(0), "xyzw",
         nihstro::SourceRegister::MakeInput(2), "xyzw", nihstro::SourceRegister::MakeFloat(1),
         "xyzw"},
        {nihstro::OpCode::Id::MUL, nihstro::DestRegister::MakeTemporary(1), "xyzw",
         nihstro::SourceRegister::MakeInput(3), "xyzw", nihstro::SourceRegister::MakeFloat(2),
         "xyzw"},
        {nihstro::OpCode::Id::ADD, nihstro::DestRegister::MakeOutput(1), "xyzw",
         nihstro::SourceRegister::MakeTemporary(0), "xyzw",
         nihstro::SourceRegister::MakeTemporary(1), "xyzw"},
        {nihstro::OpCode::Id::END},
    });
    Pica::ShaderSetup setup;
    for (size_t i = 0; i < shbin.program.size(); ++i) {
        setup.UpdateProgramCode(i, shbin.program[i].hex);
    }
    for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
    }
    // c1 = 1/127, c2 = {0, 1/255, 0, 1}, c10 = {0,0,0,0}, c13 = {1.0, 0, 0, 0} (shifts tri from left [-1,0] to right [0,1]!)
    auto set_c = [&](u32 idx, float x, float y, float z, float w) {
        setup.uniforms.f[idx] = {Pica::f24::FromFloat32(x), Pica::f24::FromFloat32(y),
                                 Pica::f24::FromFloat32(z), Pica::f24::FromFloat32(w)};
    };
    set_c(1, 1.0f / 127.0f, 1.0f / 127.0f, 1.0f / 127.0f, 1.0f / 127.0f);
    set_c(2, 0.0f, 1.0f / 255.0f, 0.0f, 1.0f);
    set_c(13, 1.0f, 0.0f, 0.0f, 0.0f);

    PicaVSConfig vs_cfg{regs, setup};
    ExtraVSConfig extra{};
    extra.use_clip_planes = true;
    extra.sanitize_mul = true;
    extra.load_flags.fill(AttribLoadFlags::Float);
    extra.load_flags[0] = Metal::PicaToMTL::GetAttribLoadFlags(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
    extra.load_flags[1] = Metal::PicaToMTL::GetAttribLoadFlags(Pica::PipelineRegs::VertexAttributeFormat::SHORT);
    extra.load_flags[2] = Metal::PicaToMTL::GetAttribLoadFlags(Pica::PipelineRegs::VertexAttributeFormat::BYTE);
    extra.load_flags[3] = Metal::PicaToMTL::GetAttribLoadFlags(Pica::PipelineRegs::VertexAttributeFormat::UBYTE);

    Pica::Shader::FSConfig fs_cfg{regs, true, false};
    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = 1;
    fs_cfg.ApplyProfile(profile);
    MSL::MetalBlendConfig blend_cfg{};
    blend_cfg.has_color_attachment = true;
    blend_cfg.has_depth_attachment = false;
    id<MTLLibrary> fs_lib =
        device.CompileShaderLibrary(MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "mova_fs");
    id<MTLLibrary> vs_lib =
        device.CompileShaderLibrary(MSL::GenerateVertexShader(setup, vs_cfg, extra), "mova_vs");
    REQUIRE(fs_lib != nil);
    REQUIRE(vs_lib != nil);

    struct PackedInput {
        float pos[4];
        s8 byte_rgb[3]; // offset 16 (4-aligned)
        u8 ubyte_ga[2]; // offset 19 (% 4 == 3!)
        u8 pad0;
        s16 bone_idx[2]; // offset 22 (% 4 == 2!)
        u16 pad1;
    };
    static_assert(sizeof(PackedInput) == 28);
    static_assert(offsetof(PackedInput, ubyte_ga) == 19);
    static_assert(offsetof(PackedInput, bone_idx) == 22);
    const std::array<PackedInput, 3> verts{{
        {{-0.9f, -0.8f, -0.5f, 1.0f}, {127, 0, 0}, {0, 200}, 0, {3, 0}, 0},
        {{0.0f, -0.8f, -0.5f, 1.0f}, {127, 0, 0}, {0, 200}, 0, {3, 0}, 0},
        {{-0.5f, 0.8f, -0.5f, 1.0f}, {127, 0, 0}, {0, 200}, 0, {3, 0}, 0},
    }};
    const std::array<float, 4> fixed_default = {0.0f, 0.0f, 0.0f, 1.0f};

    MTLVertexDescriptor* vdesc = [MTLVertexDescriptor vertexDescriptor];
    vdesc.attributes[0].format =
        device.ToMTLVertexFormat(Pica::PipelineRegs::VertexAttributeFormat::FLOAT, 4);
    vdesc.attributes[0].offset = offsetof(PackedInput, pos);
    vdesc.attributes[0].bufferIndex = 0;
    vdesc.attributes[1].format =
        device.ToMTLVertexFormat(Pica::PipelineRegs::VertexAttributeFormat::SHORT, 2);
    vdesc.attributes[1].offset = offsetof(PackedInput, bone_idx);
    vdesc.attributes[1].bufferIndex = 0;
    vdesc.attributes[2].format =
        device.ToMTLVertexFormat(Pica::PipelineRegs::VertexAttributeFormat::BYTE, 3);
    vdesc.attributes[2].offset = offsetof(PackedInput, byte_rgb);
    vdesc.attributes[2].bufferIndex = 0;
    vdesc.attributes[3].format =
        device.ToMTLVertexFormat(Pica::PipelineRegs::VertexAttributeFormat::UBYTE, 2);
    vdesc.attributes[3].offset = offsetof(PackedInput, ubyte_ga);
    vdesc.attributes[3].bufferIndex = 0;
    for (u32 i = 4; i < 16; ++i) {
        vdesc.attributes[i].format = MTLVertexFormatFloat4;
        vdesc.attributes[i].offset = 0;
        vdesc.attributes[i].bufferIndex = 1;
    }
    vdesc.layouts[0].stride = sizeof(PackedInput);
    vdesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
    vdesc.layouts[1].stride = 16;
    vdesc.layouts[1].stepFunction = MTLVertexStepFunctionConstant;
    vdesc.layouts[1].stepRate = 0;

    MTLRenderPipelineDescriptor* pso_desc = [[MTLRenderPipelineDescriptor alloc] init];
    pso_desc.vertexFunction = [vs_lib newFunctionWithName:@"vertex_main"];
    pso_desc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
    pso_desc.vertexDescriptor = vdesc;
    pso_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    pso_desc.rasterSampleCount = 1;
    NSError* err = nil;
    id<MTLRenderPipelineState> vs_pso =
        [device.GetDevice() newRenderPipelineStateWithDescriptor:pso_desc error:&err];
    if (vs_pso == nil) {
        UNSCOPED_INFO("vs_pso error: " << (err ? [[err localizedDescription] UTF8String] : "nil"));
    }
    REQUIRE(vs_pso != nil);

    constexpr u32 kDim = 64;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    VSUniformData vs_u{};
    vs_u.flip_viewport = 1;
    VSPicaUniformData pica_u{};
    pica_u.SetFromRegs(setup);
    FSUniformData fs_u{};
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }

    id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                         length:sizeof(verts)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> fbuf = [device.GetDevice() newBufferWithBytes:fixed_default.data()
                                                         length:sizeof(fixed_default)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                           length:sizeof(vs_u)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> picau_buf = [device.GetDevice() newBufferWithBytes:&pica_u
                                                              length:sizeof(pica_u)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> fsubuf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                           length:sizeof(fs_u)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> fsdummy = [device.GetDevice() newBufferWithLength:4096
                                                            options:MTLResourceStorageModeShared];

    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:vs_pso];
        [enc setVertexBuffer:vbuf offset:0 atIndex:0];
        [enc setVertexBuffer:fbuf offset:0 atIndex:1];
        [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
        [enc setVertexBuffer:picau_buf offset:0 atIndex:17];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        // MOVA +1.0 shifted x from [-0.9,0] to [0.1,1.0] (right half x~48, y~32) and Byte3 red=255
        CHECK(pixels[(32 * kDim + 48) * 4 + 0] > 200);
        CHECK(pixels[(32 * kDim + 16) * 4 + 0] == 0);
    }

    // Check negative baseVertex in drawIndexedPrimitives (as used when vs_input_index_min > 0!)
    {
        const std::array<u16, 3> idx_min400 = {400, 401, 402};
        id<MTLBuffer> ibuf = [device.GetDevice() newBufferWithBytes:idx_min400.data()
                                                             length:sizeof(idx_min400)
                                                            options:MTLResourceStorageModeShared];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:vs_pso];
        [enc setVertexBuffer:vbuf offset:0 atIndex:0];
        [enc setVertexBuffer:fbuf offset:0 atIndex:1];
        [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
        [enc setVertexBuffer:picau_buf offset:0 atIndex:17];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                        indexCount:3
                         indexType:MTLIndexTypeUInt16
                       indexBuffer:ibuf
                 indexBufferOffset:0
                     instanceCount:1
                        baseVertex:-400
                      baseInstance:0];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        CHECK(pixels[(32 * kDim + 48) * 4 + 0] > 200);
    }

    // Large 16384-triangle (512-threadgroup) Mesh Shader draw check
    if (device.SupportsMeshShaders() && device.SupportsBarycentricCoords()) {
        id<MTLLibrary> mesh_lib = device.CompileShaderLibrary(
            MSL::GenerateMeshShader(setup, vs_cfg, true, false), "large_mesh_vs");
        REQUIRE(mesh_lib != nil);
        MTLMeshRenderPipelineDescriptor* mdesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        mdesc.meshFunction = [mesh_lib newFunctionWithName:@"mesh_main"];
        mdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        mdesc.payloadMemoryLength = 0;
        mdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        mdesc.rasterSampleCount = 1;
        id<MTLRenderPipelineState> mesh_pso =
            [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:mdesc
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&err];
        REQUIRE(mesh_pso != nil);

        constexpr u32 kTriCount = 16384;
        std::vector<PackedInput> large_verts(kTriCount * 3);
        for (u32 t = 0; t + 1 < kTriCount; ++t) {
            for (u32 k = 0; k < 3; ++k) {
                large_verts[t * 3 + k] = {{-2.0f, -2.0f, -0.5f, 1.0f}, {0, 0, 0}, {0, 200}, 0, {0, 0}, 0};
            }
        }
        // Put the very last triangle (TG 511, thread 31) in center right via MOVA bone c[13]
        large_verts[(kTriCount - 1) * 3 + 0] = {{-0.9f, -0.8f, -0.5f, 1.0f}, {0, 127, 0}, {0, 200}, 0, {3, 0}, 0};
        large_verts[(kTriCount - 1) * 3 + 1] = {{0.0f, -0.8f, -0.5f, 1.0f}, {0, 127, 0}, {0, 200}, 0, {3, 0}, 0};
        large_verts[(kTriCount - 1) * 3 + 2] = {{-0.5f, 0.8f, -0.5f, 1.0f}, {0, 127, 0}, {0, 200}, 0, {3, 0}, 0};

        id<MTLBuffer> lvbuf = [device.GetDevice() newBufferWithBytes:large_verts.data()
                                                              length:large_verts.size() * sizeof(PackedInput)
                                                             options:MTLResourceStorageModeShared];
        MSL::MeshDrawUniforms mesh_u{};
        mesh_u.triangle_count = kTriCount;
        mesh_u.topology = 0;
        for (u32 i = 0; i < 16; ++i) {
            mesh_u.attribs[i] = MSL::MeshAttribDesc{
                .binding = (i <= 3) ? 0u : 1u,
                .offset = i == 0   ? static_cast<u32>(offsetof(PackedInput, pos))
                          : i == 1 ? static_cast<u32>(offsetof(PackedInput, bone_idx))
                          : i == 2 ? static_cast<u32>(offsetof(PackedInput, byte_rgb))
                          : i == 3 ? static_cast<u32>(offsetof(PackedInput, ubyte_ga))
                                   : 0u,
                .stride = static_cast<u32>(sizeof(PackedInput)),
                .format = i == 0 ? 3u : i == 1 ? 2u : i == 2 ? 0u : i == 3 ? 1u : 3u,
                .size = i == 0 ? 4u : i == 1 ? 2u : i == 2 ? 3u : i == 3 ? 2u : 4u,
                .fixed = (i > 3) ? 1u : 0u,
            };
        }
        id<MTLBuffer> meshu_buf = [device.GetDevice() newBufferWithBytes:&mesh_u
                                                                  length:sizeof(mesh_u)
                                                                 options:MTLResourceStorageModeShared];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:mesh_pso];
        [enc setMeshBuffer:lvbuf offset:0 atIndex:0];
        for (u32 b = 1; b < 13; ++b) {
            [enc setMeshBuffer:fbuf offset:0 atIndex:b];
        }
        [enc setMeshBuffer:vsubuf offset:0 atIndex:16];
        [enc setMeshBuffer:picau_buf offset:0 atIndex:17];
        [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
        [enc setMeshBuffer:fsdummy offset:0 atIndex:19];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawMeshThreadgroups:MTLSizeMake(kTriCount / 32u, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        CHECK(pixels[(32 * kDim + 48) * 4 + 1] > 200);
        CHECK(pixels[(32 * kDim + 16) * 4 + 1] == 0);
    }
}

TEST_CASE("Metal clip_distance in vertex and mesh shaders", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal GPU available");
    }
    Metal::Scheduler scheduler(device);

    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0), "xyzw",
         nihstro::SourceRegister::MakeInput(0), "xyzw"},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(1), "xyzw",
         nihstro::SourceRegister::MakeInput(1), "xyzw"},
        {nihstro::OpCode::Id::END},
    });
    Pica::ShaderSetup setup;
    for (size_t i = 0; i < shbin.program.size(); ++i) {
        setup.UpdateProgramCode(i, shbin.program[i].hex);
    }
    for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
    }

    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0x3);
    regs.rasterizer.vs_output_total.Assign(2);
    for (u32 i = 0; i < 2; ++i) {
        auto& attr = regs.rasterizer.vs_output_attributes[i];
        attr.map_x.Assign(i == 0 ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_X
                                 : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_R);
        attr.map_y.Assign(i == 0 ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_Y
                                 : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_G);
        attr.map_z.Assign(i == 0 ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_Z
                                 : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_B);
        attr.map_w.Assign(i == 0 ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_W
                                 : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_A);
    }
    regs.framebuffer.output_merger.depth_test_enable.Assign(0);
    regs.framebuffer.output_merger.depth_write_enable.Assign(0);
    regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

    PicaVSConfig vs_cfg{regs, setup};
    ExtraVSConfig extra{};
    extra.use_clip_planes = true;
    extra.load_flags.fill(AttribLoadFlags::Float);

    Pica::Shader::Profile profile{};
    profile.has_separable_shaders = true;
    profile.has_clip_planes = true;
    profile.has_fragment_shader_interlock = device.SupportsRasterOrderGroups();
    profile.has_fragment_shader_barycentric = device.SupportsBarycentricCoords();
    profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
    MSL::MetalBlendConfig blend{};
    blend.has_color_attachment = true;
    blend.has_depth_attachment = false;
    Pica::Shader::FSConfig fs_cfg{regs, false, false};
    fs_cfg.ApplyProfile(profile);
    id<MTLLibrary> fs_lib =
        device.CompileShaderLibrary(MSL::GenerateFragmentShader(fs_cfg, blend, profile), "clip_fs");
    REQUIRE(fs_lib != nil);

    struct Vertex {
        std::array<float, 4> pos;
        std::array<float, 4> color;
    };
    const std::array<Vertex, 6> quad_verts{{
        {{-1.0f, -1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{1.0f, -1.0f, 0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{1.0f, 1.0f, 0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f, -1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{1.0f, 1.0f, 0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f, 1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
    }};
    const std::array<Vertex, 6> clip1_quad_verts{{
        {{-1.0f, -1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{1.0f, -1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{1.0f, 1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f, -1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{1.0f, 1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
        {{-1.0f, 1.0f, -0.5f, 1.0f}, {0.0f, 1.0f, 0.0f, 1.0f}},
    }};

    constexpr u32 kDim = 64;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    VSPicaUniformData pica_u{};
    pica_u.SetFromRegs(setup);
    FSUniformData fs_u{};
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    id<MTLBuffer> picau_buf = [device.GetDevice() newBufferWithBytes:&pica_u
                                                              length:sizeof(pica_u)
                                                             options:MTLResourceStorageModeShared];
    id<MTLBuffer> fsubuf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                           length:sizeof(fs_u)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> fsdummy = [device.GetDevice() newBufferWithLength:4096
                                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> fbuf = [device.GetDevice() newBufferWithLength:16
                                                         options:MTLResourceStorageModeShared];

    auto run_clip_check = [&](bool use_mesh, bool test_clip1) {
        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
        if (test_clip1) {
            vs_u.enable_clip1 = 1;
            vs_u.clip_coef = {0.0f, 1.0f, 0.0f, 0.0f};
        }
        id<MTLBuffer> vbuf = [device.GetDevice()
            newBufferWithBytes:test_clip1 ? clip1_quad_verts.data() : quad_verts.data()
                        length:sizeof(quad_verts)
                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                               length:sizeof(vs_u)
                                                              options:MTLResourceStorageModeShared];

        NSError* err = nil;
        id<MTLRenderPipelineState> pso = nil;
        if (use_mesh) {
            id<MTLLibrary> mesh_lib = device.CompileShaderLibrary(
                MSL::GenerateMeshShader(setup, vs_cfg, true, false), "clip_mesh_vs");
            REQUIRE(mesh_lib != nil);
            MTLMeshRenderPipelineDescriptor* mdesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
            mdesc.meshFunction = [mesh_lib newFunctionWithName:@"mesh_main"];
            mdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
            mdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            mdesc.rasterSampleCount = 1;
            pso = [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:mdesc
                                                                       options:MTLPipelineOptionNone
                                                                    reflection:nil
                                                                         error:&err];
        } else {
            id<MTLLibrary> vs_lib = device.CompileShaderLibrary(
                MSL::GenerateVertexShader(setup, vs_cfg, extra), "clip_vs");
            REQUIRE(vs_lib != nil);
            MTLVertexDescriptor* vdesc = [MTLVertexDescriptor vertexDescriptor];
            for (u32 i = 0; i < 2; ++i) {
                vdesc.attributes[i].format = MTLVertexFormatFloat4;
                vdesc.attributes[i].offset = i * 16;
                vdesc.attributes[i].bufferIndex = 0;
            }
            for (u32 i = 2; i < 16; ++i) {
                vdesc.attributes[i].format = MTLVertexFormatFloat4;
                vdesc.attributes[i].offset = 0;
                vdesc.attributes[i].bufferIndex = 1;
            }
            vdesc.layouts[0].stride = sizeof(Vertex);
            vdesc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;
            vdesc.layouts[1].stride = 16;
            vdesc.layouts[1].stepFunction = MTLVertexStepFunctionConstant;
            vdesc.layouts[1].stepRate = 0;
            MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
            pdesc.vertexFunction = [vs_lib newFunctionWithName:@"vertex_main"];
            pdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
            pdesc.vertexDescriptor = vdesc;
            pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            pdesc.rasterSampleCount = 1;
            pso = [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc error:&err];
        }
        if (pso == nil) {
            UNSCOPED_INFO("clip pso err: " << (err ? [[err localizedDescription] UTF8String] : "nil"));
        }
        REQUIRE(pso != nil);

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)color_rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        if (use_mesh) {
            MSL::MeshDrawUniforms mesh_u{};
            mesh_u.triangle_count = 2;
            mesh_u.topology = 0;
            for (u32 i = 0; i < 16; ++i) {
                mesh_u.attribs[i] = MSL::MeshAttribDesc{
                    .binding = (i < 2) ? 0u : 1u,
                    .offset = (i < 2) ? (i * 16u) : 0u,
                    .stride = static_cast<u32>(sizeof(Vertex)),
                    .format = 3u,
                    .size = 4u,
                    .fixed = (i >= 2) ? 1u : 0u,
                };
            }
            id<MTLBuffer> meshu_buf =
                [device.GetDevice() newBufferWithBytes:&mesh_u
                                                length:sizeof(mesh_u)
                                               options:MTLResourceStorageModeShared];
            [enc setMeshBuffer:vbuf offset:0 atIndex:0];
            for (u32 b = 1; b < 13; ++b) {
                [enc setMeshBuffer:fbuf offset:0 atIndex:b];
            }
            [enc setMeshBuffer:vsubuf offset:0 atIndex:16];
            [enc setMeshBuffer:picau_buf offset:0 atIndex:17];
            [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
            [enc setMeshBuffer:fsdummy offset:0 atIndex:19];
            [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                  threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        } else {
            [enc setVertexBuffer:vbuf offset:0 atIndex:0];
            [enc setVertexBuffer:fbuf offset:0 atIndex:1];
            [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
            [enc setVertexBuffer:picau_buf offset:0 atIndex:17];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        }
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [color_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        if (!test_clip1) {
            // clip_distance[0] = -z >= 0 -> left half (z=-0.5, col=16) kept, right half (z=+0.5, col=48) clipped
            CHECK(pixels[(32 * kDim + 16) * 4 + 1] > 200);
            CHECK(pixels[(32 * kDim + 48) * 4 + 1] == 0);
        } else {
            // enable_clip1=1, clip_coef=(0,1,0,0), flip_viewport=1 -> clip_pos.y = -vtx_pos.y >= 0 -> bottom (row=48) kept, top (row=16) clipped
            CHECK(pixels[(48 * kDim + 32) * 4 + 1] > 200);
            CHECK(pixels[(16 * kDim + 32) * 4 + 1] == 0);
        }
    };

    SECTION("vertex_shader clip0") { run_clip_check(false, false); }
    SECTION("vertex_shader clip1") { run_clip_check(false, true); }
    if (device.SupportsMeshShaders() && device.SupportsBarycentricCoords()) {
        SECTION("mesh_shader clip0") { run_clip_check(true, false); }
        SECTION("mesh_shader clip1") { run_clip_check(true, true); }
    }
}

namespace {

struct PipelineCacheTestFixture {
    Pica::ShaderSetup setup{};
    Pica::RegsInternal regs{};
    Metal::VertexLayout layout{};
    id<MTLTexture> color_rt = nil;
    MTLRenderPassDescriptor* rp = nil;
    Metal::RenderPassKey rp_key{};

    explicit PipelineCacheTestFixture(const Metal::Device& device) {
        const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
            {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0), "xyzw",
             nihstro::SourceRegister::MakeInput(0), "xyzw"},
            {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(1), "xyzw",
             nihstro::SourceRegister::MakeInput(1), "xyzw"},
            {nihstro::OpCode::Id::END},
        });
        for (size_t i = 0; i < shbin.program.size(); ++i) {
            setup.UpdateProgramCode(i, shbin.program[i].hex);
        }
        for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
            setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
        }

        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0x3);
        regs.rasterizer.vs_output_total.Assign(2);
        for (u32 i = 0; i < 2; ++i) {
            auto& attr = regs.rasterizer.vs_output_attributes[i];
            attr.map_x.Assign(i == 0
                                  ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_X
                                  : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_R);
            attr.map_y.Assign(i == 0
                                  ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_Y
                                  : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_G);
            attr.map_z.Assign(i == 0
                                  ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_Z
                                  : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_B);
            attr.map_w.Assign(i == 0
                                  ? Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_W
                                  : Pica::RasterizerRegs::VSOutputAttributes::Semantic::COLOR_A);
        }
        regs.lighting.disable.Assign(0);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.depth_write_enable.Assign(0);
        regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(1);
        regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        layout.binding_count = 2;
        layout.attribute_count = 16;
        layout.bindings[0].binding.Assign(0);
        layout.bindings[0].fixed.Assign(0);
        layout.bindings[0].byte_count.Assign(32);
        layout.bindings[1].binding.Assign(1);
        layout.bindings[1].fixed.Assign(1);
        layout.bindings[1].byte_count.Assign(16);
        for (u32 i = 0; i < 16; ++i) {
            layout.attributes[i].binding.Assign(i < 2 ? 0u : 1u);
            layout.attributes[i].location.Assign(i);
            layout.attributes[i].offset.Assign(i < 2 ? i * 16u : 0u);
            layout.attributes[i].type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
            layout.attributes[i].size.Assign(4);
        }

        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:16
                                                              height:16
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget;
        rt_desc.storageMode = MTLStorageModePrivate;
        color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp_key.color.texture = (__bridge void*)color_rt;
    }

    Metal::PipelineInfo MakePipelineInfo(bool use_mesh) const {
        Metal::PipelineInfo info{};
        info.vertex_layout = layout;
        info.rasterization.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        info.rasterization.topology.Assign(Pica::PipelineRegs::TriangleTopology::List);
        info.rasterization.flip_viewport.Assign(1);
        info.blending.alphablend_enable = 1;
        info.blending.color_write_mask = 0xF;
        info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        info.attachments.sample_count = 1;
        info.is_hw_vs = true;
        info.is_mesh_shader = use_mesh;
        return info;
    }
};

__attribute__((noinline)) void ScribbleStack(u8 pattern) {
    volatile u8 scratch[512];
    for (size_t i = 0; i < sizeof(scratch); ++i) {
        scratch[i] = static_cast<u8>(pattern ^ static_cast<u8>(i * 17u));
    }
}
} // namespace

TEST_CASE("Metal PipelineCache async hashing is padding-free and converges",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal GPU available");
    }

    const bool old_async = Settings::values.metal_async_shader_compilation.GetValue();
    struct AsyncSettingGuard {
        bool restore;
        ~AsyncSettingGuard() {
            Settings::values.metal_async_shader_compilation.SetValue(restore);
        }
    } guard{old_async};
    Settings::values.metal_async_shader_compilation.SetValue(true);

    Metal::Scheduler scheduler(device);
    Metal::PipelineCache cache(device, scheduler);
    PipelineCacheTestFixture fixture(device);

    id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp, false);
    REQUIRE(enc != nil);

    auto test_async_mode = [&](bool use_mesh) {
        const Metal::PipelineInfo info = fixture.MakePipelineInfo(use_mesh);
        Metal::DynamicState dyn{};

        bool built = false;
        for (int attempt = 0; attempt < 200; ++attempt) {
            ScribbleStack(static_cast<u8>((attempt * 73) ^ 0xA5));
            const bool vs_ok =
                use_mesh ? cache.UseProgrammableMeshShader(fixture.regs, fixture.setup)
                         : cache.UseProgrammableVertexShader(fixture.regs, fixture.setup,
                                                             fixture.layout);
            REQUIRE(vs_ok);
            cache.UseFragmentShader(fixture.regs, true, false);
            if (cache.BindPipeline((__bridge void*)enc, info, dyn, false)) {
                built = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(built);

        for (u8 pat : {u8{0x00}, u8{0xFF}, u8{0x55}, u8{0xAA}, u8{0x3C}, u8{0xDE}}) {
            ScribbleStack(pat);
            const bool vs_ok =
                use_mesh ? cache.UseProgrammableMeshShader(fixture.regs, fixture.setup)
                         : cache.UseProgrammableVertexShader(fixture.regs, fixture.setup,
                                                             fixture.layout);
            REQUIRE(vs_ok);
            cache.UseFragmentShader(fixture.regs, true, false);
            CHECK(cache.BindPipeline((__bridge void*)enc, info, dyn, false));
        }
    };

    test_async_mode(false);
    if (device.SupportsMeshShaders()) {
        test_async_mode(true);
    }

    scheduler.EndEncoding();
    scheduler.Finish();
}

TEST_CASE("Metal PipelineCache persists render and mesh pipelines in MTLBinaryArchive",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal GPU available");
    }

    namespace fs = std::filesystem;
    const fs::path temp_shader_dir =
        fs::temp_directory_path() / "azahar_fuji_metal_archive_test";
    std::error_code ec;
    fs::remove_all(temp_shader_dir, ec);
    fs::create_directories(temp_shader_dir, ec);
    REQUIRE(fs::is_directory(temp_shader_dir));

    struct TestEnvGuard {
        std::string old_shader_dir;
        bool old_hw_shader;
        bool old_disk_cache;
        bool old_async;
        fs::path temp_dir;
        ~TestEnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_shader_dir);
            Settings::values.use_hw_shader.SetValue(old_hw_shader);
            Settings::values.use_disk_shader_cache.SetValue(old_disk_cache);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(temp_dir, rm_ec);
        }
    } guard{
        FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
        Settings::values.use_hw_shader.GetValue(),
        Settings::values.use_disk_shader_cache.GetValue(),
        Settings::values.metal_async_shader_compilation.GetValue(),
        temp_shader_dir,
    };

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_shader_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(false);

    PipelineCacheTestFixture fixture(device);
    constexpr u64 kTestTitleId = 0x0004000000DEAD01ULL;

    MTLTextureDescriptor* depth_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                           width:16
                                                          height:16
                                                       mipmapped:NO];
    depth_desc.usage = MTLTextureUsageRenderTarget;
    depth_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> depth_rt = [device.GetDevice() newTextureWithDescriptor:depth_desc];
    REQUIRE(depth_rt != nil);

    MTLRenderPassDescriptor* depth_rp = [MTLRenderPassDescriptor renderPassDescriptor];
    depth_rp.colorAttachments[0].texture = fixture.color_rt;
    depth_rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    depth_rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
    depth_rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    depth_rp.depthAttachment.texture = depth_rt;
    depth_rp.depthAttachment.loadAction = MTLLoadActionClear;
    depth_rp.depthAttachment.clearDepth = 1.0;
    depth_rp.depthAttachment.storeAction = MTLStoreActionDontCare;
    depth_rp.stencilAttachment.texture = depth_rt;
    depth_rp.stencilAttachment.loadAction = MTLLoadActionClear;
    depth_rp.stencilAttachment.clearStencil = 0;
    depth_rp.stencilAttachment.storeAction = MTLStoreActionDontCare;

    Metal::RenderPassKey depth_rp_key = fixture.rp_key;
    depth_rp_key.depth.texture = (__bridge void*)depth_rt;
    depth_rp_key.stencil.texture = (__bridge void*)depth_rt;

    Metal::VertexLayout byte_layout = fixture.layout;
    byte_layout.attributes[1].type.Assign(Pica::PipelineRegs::VertexAttributeFormat::BYTE);

    auto make_depth_info = [&](bool use_mesh) {
        Metal::PipelineInfo info = fixture.MakePipelineInfo(use_mesh);
        info.attachments.depth_pixel_format = static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8);
        return info;
    };
    Metal::PipelineInfo byte_info = fixture.MakePipelineInfo(false);
    byte_info.vertex_layout = byte_layout;

    Metal::Scheduler scheduler(device);
    std::atomic_bool stop{false};

    auto verify_pipelines = [&](Metal::PipelineCache& cache, bool wait_built) {
        Metal::DynamicState dyn{};

        id<MTLRenderCommandEncoder> depth_enc =
            scheduler.BeginRenderPass(depth_rp_key, depth_rp, false);
        REQUIRE(depth_enc != nil);
        REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
        cache.UseFragmentShader(fixture.regs, true, true);
        CHECK(cache.BindPipeline((__bridge void*)depth_enc, make_depth_info(false), dyn, wait_built));

        if (device.SupportsMeshShaders()) {
            REQUIRE(cache.UseProgrammableMeshShader(fixture.regs, fixture.setup));
            cache.UseFragmentShader(fixture.regs, true, true);
            CHECK(cache.BindPipeline((__bridge void*)depth_enc, make_depth_info(true), dyn,
                                     wait_built));
        }

        id<MTLRenderCommandEncoder> color_enc =
            scheduler.BeginRenderPass(fixture.rp_key, fixture.rp, false);
        REQUIRE(color_enc != nil);
        REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, byte_layout));
        cache.UseFragmentShader(fixture.regs, true, false);
        CHECK(cache.BindPipeline((__bridge void*)color_enc, byte_info, dyn, wait_built));

        scheduler.EndEncoding();
        scheduler.Finish();
    };

    const fs::path cache_dir = temp_shader_dir / "metal" / "pipeline";
    const fs::path mtlc_path = cache_dir / "0004000000DEAD01.mtlc";
    const fs::path metallib_path =
        cache_dir /
        (device.SupportsMetal4() ? "0004000000DEAD01.mtl4archive" : "0004000000DEAD01.metallib");

    {
        Metal::PipelineCache cache(device, scheduler);
        cache.LoadCache(kTestTitleId, stop, {});
        verify_pipelines(cache, true);

        // Verify TickFrame() triggers a non-blocking background archive flush after quiet frames.
        for (int i = 0; i < 125; ++i) {
            cache.TickFrame();
        }
        bool flushed = false;
        for (int attempt = 0; attempt < 1000; ++attempt) {
            std::error_code size_ec;
            if (fs::exists(metallib_path, size_ec) && fs::file_size(metallib_path, size_ec) > 0) {
                flushed = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        REQUIRE(flushed);
    }

    REQUIRE(fs::exists(mtlc_path));
    REQUIRE(fs::file_size(mtlc_path) > 0);
    REQUIRE(fs::exists(metallib_path));
    REQUIRE(fs::file_size(metallib_path) > 0);

    {
        Settings::values.metal_async_shader_compilation.SetValue(true);

        std::size_t decompile_done = 0;
        std::size_t decompile_total = 0;
        std::size_t build_done = 0;
        std::size_t build_total = 0;
        const auto callback = [&](VideoCore::LoadCallbackStage stage, std::size_t current,
                                  std::size_t total, const std::string&) {
            if (stage == VideoCore::LoadCallbackStage::Decompile) {
                decompile_done = std::max(decompile_done, current);
                decompile_total = std::max(decompile_total, total);
            } else if (stage == VideoCore::LoadCallbackStage::Build) {
                build_done = std::max(build_done, current);
                build_total = std::max(build_total, total);
            }
        };

        Metal::PipelineCache reloaded_cache(device, scheduler);
        reloaded_cache.LoadCache(kTestTitleId, stop, callback);
        CHECK(decompile_total > 0);
        CHECK(decompile_done == decompile_total);
        CHECK(build_total > 0);
        CHECK(build_done == build_total);

        // Prewarmed shaders and PSOs must bind immediately with wait_built=false.
        verify_pipelines(reloaded_cache, false);
    }

    // Deleting .metallib while retaining .mtlc v2 must rebuild the binary archive during LoadCache.
    REQUIRE(fs::remove(metallib_path, ec));
    REQUIRE_FALSE(fs::exists(metallib_path));

    {
        Settings::values.metal_async_shader_compilation.SetValue(true);
        Metal::PipelineCache rebuilt_cache(device, scheduler);
        rebuilt_cache.LoadCache(kTestTitleId, stop, {});
        REQUIRE(fs::exists(metallib_path));
        REQUIRE(fs::file_size(metallib_path) > 0);
        verify_pipelines(rebuilt_cache, false);
    }
}

TEST_CASE("Metal PipelineCache offloads shader compiles and deduplicates dynamic state",
          "[video_core][metal]") {
    using BlendEq = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using LogicOp = Pica::FramebufferRegs::LogicOp;

    // 1. MetalBlendConfig::Normalize deduplicates hardware-blended and unblended configurations
    Pica::Shader::Generator::MSL::MetalBlendConfig hw_blend{
        .alphablend_enable = 1,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Xor,
        .color_blend_eq = BlendEq::Add,
        .alpha_blend_eq = BlendEq::Subtract,
        .src_color_factor = BlendFactor::SourceAlpha,
        .dst_color_factor = BlendFactor::OneMinusSourceAlpha,
        .src_alpha_factor = BlendFactor::One,
        .dst_alpha_factor = BlendFactor::Zero,
    };
    Pica::Shader::Generator::MSL::MetalBlendConfig no_blend{
        .alphablend_enable = 0,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Copy,
        .color_blend_eq = BlendEq::Min,
        .alpha_blend_eq = BlendEq::Max,
        .src_color_factor = BlendFactor::DestColor,
        .dst_color_factor = BlendFactor::ConstantAlpha,
        .src_alpha_factor = BlendFactor::SourceAlpha,
        .dst_alpha_factor = BlendFactor::OneMinusDestAlpha,
    };
    hw_blend.Normalize();
    no_blend.Normalize();
    CHECK(hw_blend == no_blend);

    Pica::Shader::Generator::MSL::MetalBlendConfig logic_op_a{
        .alphablend_enable = 0,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Xor,
        .color_blend_eq = BlendEq::Min,
        .src_color_factor = BlendFactor::SourceAlpha,
    };
    Pica::Shader::Generator::MSL::MetalBlendConfig logic_op_b{
        .alphablend_enable = 0,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Xor,
        .color_blend_eq = BlendEq::Add,
        .src_color_factor = BlendFactor::Zero,
    };
    logic_op_a.Normalize();
    logic_op_b.Normalize();
    CHECK(logic_op_a == logic_op_b);
    CHECK(logic_op_a.logic_op == LogicOp::And);

    Pica::Shader::Generator::MSL::MetalBlendConfig logic_op_clear{
        .alphablend_enable = 0,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Clear,
    };
    Pica::Shader::Generator::MSL::MetalBlendConfig logic_op_copy{
        .alphablend_enable = 0,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Copy,
    };
    logic_op_clear.Normalize();
    logic_op_copy.Normalize();
    CHECK(logic_op_clear == logic_op_a);
    CHECK_FALSE(logic_op_copy == logic_op_a);

    Pica::Shader::Generator::MSL::MetalBlendConfig weighted_min_a{
        .alphablend_enable = 1,
        .has_color_attachment = 1,
        .has_depth_attachment = 1,
        .logic_op = LogicOp::Clear,
        .color_blend_eq = BlendEq::Min,
        .alpha_blend_eq = BlendEq::Add,
        .src_color_factor = BlendFactor::SourceAlpha,
        .dst_color_factor = BlendFactor::One,
        .src_alpha_factor = BlendFactor::ConstantAlpha,
        .dst_alpha_factor = BlendFactor::DestAlpha,
    };
    Pica::Shader::Generator::MSL::MetalBlendConfig weighted_min_b = weighted_min_a;
    weighted_min_b.logic_op = LogicOp::Set;
    weighted_min_b.src_alpha_factor = BlendFactor::Zero;
    weighted_min_b.dst_alpha_factor = BlendFactor::One;
    weighted_min_a.Normalize();
    weighted_min_b.Normalize();
    CHECK(weighted_min_a == weighted_min_b);

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal GPU available");
    }

    const bool old_async = Settings::values.metal_async_shader_compilation.GetValue();
    struct AsyncSettingGuard {
        bool restore;
        ~AsyncSettingGuard() {
            Settings::values.metal_async_shader_compilation.SetValue(restore);
        }
    } guard{old_async};
    Settings::values.metal_async_shader_compilation.SetValue(true);

    Metal::Scheduler scheduler(device);
    Metal::PipelineCache cache(device, scheduler);
    PipelineCacheTestFixture fixture(device);

    id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp, false);
    REQUIRE(enc != nil);

    Metal::PipelineInfo info = fixture.MakePipelineInfo(false);
    info.blending.alphablend_enable = 0;
    info.blending.logic_op = LogicOp::Copy;
    info.blending.color_write_mask = 0xF;
    Metal::DynamicState dyn{};

    // 2. First draw with uncompiled VS + FS returns false immediately while workers compile
    REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
    cache.UseFragmentShader(fixture.regs, true, false);
    CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, info, dyn, false));

    bool built = false;
    for (int attempt = 0; attempt < 200; ++attempt) {
        REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
        cache.UseFragmentShader(fixture.regs, true, false);
        if (cache.BindPipeline((__bridge void*)enc, info, dyn, false)) {
            built = true;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    REQUIRE(built);

    // 3. Changing dynamic raster/depth/stencil or inactive blend fields hits the same PSO immediately
    Metal::PipelineInfo varied = info;
    varied.rasterization.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepClockWise);
    varied.rasterization.topology.Assign(Pica::PipelineRegs::TriangleTopology::Strip);
    varied.rasterization.flip_viewport.Assign(0);
    varied.depth_stencil.depth_test_enable.Assign(1);
    varied.depth_stencil.depth_write_enable.Assign(1);
    varied.depth_stencil.depth_compare_op.Assign(
        Pica::FramebufferRegs::CompareFunc::LessThanOrEqual);
    varied.depth_stencil.stencil_test_enable.Assign(0);
    varied.depth_stencil.stencil_compare_mask.Assign(0xAA);
    varied.depth_stencil.stencil_write_mask.Assign(0x55);
    varied.blending.logic_op = LogicOp::Or;
    varied.blending.color_blend_eq = BlendEq::ReverseSubtract;
    varied.blending.src_color_blend_factor = BlendFactor::ConstantColor;
    varied.blending.dst_color_blend_factor = BlendFactor::OneMinusConstantAlpha;

    // Also vary unused alpha_blending registers on regs while alphablend_enable == 0
    fixture.regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    fixture.regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
    fixture.regs.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(BlendEq::Min);
    fixture.regs.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
        BlendFactor::SourceAlpha);
    fixture.regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
        BlendFactor::OneMinusSourceAlpha);

    REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
    cache.UseFragmentShader(fixture.regs, true, false);
    CHECK(cache.BindPipeline((__bridge void*)enc, varied, dyn, false));

    // Enabling hardware blending still reuses the exact same normalized fragment shader (FS hit)
    // and only builds the hardware-blended PSO variant once.
    fixture.regs.framebuffer.output_merger.alphablend_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(BlendEq::Add);
    fixture.regs.framebuffer.output_merger.alpha_blending.blend_equation_a.Assign(BlendEq::Add);
    fixture.regs.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
        BlendFactor::SourceAlpha);
    fixture.regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
        BlendFactor::OneMinusSourceAlpha);
    fixture.regs.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::One);
    fixture.regs.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);

    // Next wait_built=true binds immediately using the already-cached FS without recompiling MSL
    varied.blending.alphablend_enable = 1;
    varied.blending.color_blend_eq = BlendEq::Add;
    varied.blending.alpha_blend_eq = BlendEq::Add;
    varied.blending.src_color_blend_factor = BlendFactor::SourceAlpha;
    varied.blending.dst_color_blend_factor = BlendFactor::OneMinusSourceAlpha;
    varied.blending.src_alpha_blend_factor = BlendFactor::One;
    varied.blending.dst_alpha_blend_factor = BlendFactor::Zero;
    REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
    cache.UseFragmentShader(fixture.regs, true, false);
    CHECK(cache.BindPipeline((__bridge void*)enc, varied, dyn, true));

    scheduler.EndEncoding();
    scheduler.Finish();
}

#ifdef ENABLE_METALFX
TEST_CASE("MetalFX Spatial upscaling normalizes rotated sub-rect and upscales cleanly",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    if (!device.SupportsMetalFXSpatial()) {
        SKIP("MetalFX Spatial scaler not supported on this Metal device");
    }

    if (@available(macOS 13.0, iOS 16.0, *)) {
        id<MTLDevice> mtl_device = device.GetDevice();
        id<MTLLibrary> library =
            device.CompileShaderLibrary(HostShaders::METAL_PRESENT_METAL, "metal_present");
        REQUIRE(library != nil);

        struct Vertex {
            float x, y, u, v;
        };
        struct Uniforms {
            std::array<float, 16> modelview;
            std::array<float, 4> i_res;
            std::array<float, 4> o_res;
            std::array<float, 4> tex_res;
            std::array<float, 4> uv_bounds;
            int screen_id_l;
            int screen_id_r;
            int layer;
            int reverse_interlaced;
            int pre_oriented;
            int interlaced_horizontal;
            int is_portrait;
            int pad0;
        };
        static_assert(sizeof(Uniforms) == 160);

        MTLVertexDescriptor* vtx_desc = [MTLVertexDescriptor vertexDescriptor];
        vtx_desc.attributes[0].format = MTLVertexFormatFloat2;
        vtx_desc.attributes[0].offset = 0;
        vtx_desc.attributes[0].bufferIndex = 0;
        vtx_desc.attributes[1].format = MTLVertexFormatFloat2;
        vtx_desc.attributes[1].offset = 8;
        vtx_desc.attributes[1].bufferIndex = 0;
        vtx_desc.layouts[0].stride = sizeof(Vertex);
        vtx_desc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

        MTLRenderPipelineDescriptor* norm_desc = [[MTLRenderPipelineDescriptor alloc] init];
        norm_desc.vertexFunction = [library newFunctionWithName:@"present_vs"];
        norm_desc.fragmentFunction = [library newFunctionWithName:@"present_normalize_fs"];
        norm_desc.vertexDescriptor = vtx_desc;
        norm_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        norm_desc.colorAttachments[0].blendingEnabled = NO;

        NSError* error = nil;
        id<MTLRenderPipelineState> norm_pipeline =
            [mtl_device newRenderPipelineStateWithDescriptor:norm_desc error:&error];
        REQUIRE(norm_pipeline != nil);

        MTLSamplerDescriptor* s_desc = [[MTLSamplerDescriptor alloc] init];
        s_desc.minFilter = MTLSamplerMinMagFilterNearest;
        s_desc.magFilter = MTLSamplerMinMagFilterNearest;
        s_desc.mipFilter = MTLSamplerMipFilterNearest;
        s_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
        s_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
        id<MTLSamplerState> sampler_nearest = [mtl_device newSamplerStateWithDescriptor:s_desc];
        REQUIRE(sampler_nearest != nil);

        // Padded 256x512 PICA-oriented source texture holding a 240x400 sub-rect.
        // In Landscape display orientation: y=[0..200) maps to left half (Red),
        // y=[200..400) maps to right half (Blue); padding outside 240x400 is Green.
        constexpr u32 src_tex_w = 256;
        constexpr u32 src_tex_h = 512;
        constexpr u32 sub_w = 240;
        constexpr u32 sub_h = 400;
        std::vector<u8> src_pixels(src_tex_w * src_tex_h * 4);
        for (u32 y = 0; y < src_tex_h; ++y) {
            for (u32 x = 0; x < src_tex_w; ++x) {
                const std::size_t idx = (static_cast<std::size_t>(y) * src_tex_w + x) * 4;
                if (x >= sub_w || y >= sub_h) {
                    src_pixels[idx + 0] = 0;
                    src_pixels[idx + 1] = 255;
                    src_pixels[idx + 2] = 0;
                    src_pixels[idx + 3] = 0;
                } else if (y < sub_h / 2) {
                    src_pixels[idx + 0] = 255;
                    src_pixels[idx + 1] = 0;
                    src_pixels[idx + 2] = 0;
                    src_pixels[idx + 3] = 128;
                } else {
                    src_pixels[idx + 0] = 0;
                    src_pixels[idx + 1] = 0;
                    src_pixels[idx + 2] = 255;
                    src_pixels[idx + 3] = 64;
                }
            }
        }

        MTLTextureDescriptor* src_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:src_tex_w
                                                              height:src_tex_h
                                                           mipmapped:NO];
        src_desc.storageMode = MTLStorageModeShared;
        src_desc.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> src_tex = [mtl_device newTextureWithDescriptor:src_desc];
        REQUIRE(src_tex != nil);
        [src_tex replaceRegion:MTLRegionMake2D(0, 0, src_tex_w, src_tex_h)
                   mipmapLevel:0
                     withBytes:src_pixels.data()
                   bytesPerRow:src_tex_w * 4];

        constexpr u32 norm_w = sub_h; // 400
        constexpr u32 norm_h = sub_w; // 240
        constexpr u32 out_w = 800;
        constexpr u32 out_h = 480;

        MTLFXSpatialScalerDescriptor* fx_desc = [[MTLFXSpatialScalerDescriptor alloc] init];
        fx_desc.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
        fx_desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
        fx_desc.inputWidth = norm_w;
        fx_desc.inputHeight = norm_h;
        fx_desc.outputWidth = out_w;
        fx_desc.outputHeight = out_h;
        fx_desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

        id<MTLFXSpatialScaler> scaler = [fx_desc newSpatialScalerWithDevice:mtl_device];
        REQUIRE(scaler != nil);

        MTLTextureDescriptor* in_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:norm_w
                                                              height:norm_h
                                                           mipmapped:NO];
        in_desc.storageMode = MTLStorageModePrivate;
        in_desc.usage =
            MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | scaler.colorTextureUsage;
        id<MTLTexture> input_tex = [mtl_device newTextureWithDescriptor:in_desc];
        REQUIRE(input_tex != nil);

        MTLTextureDescriptor* out_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:out_w
                                                              height:out_h
                                                           mipmapped:NO];
        out_desc.storageMode = MTLStorageModePrivate;
        out_desc.usage = MTLTextureUsageShaderRead | scaler.outputTextureUsage;
        id<MTLTexture> output_tex = [mtl_device newTextureWithDescriptor:out_desc];
        REQUIRE(output_tex != nil);

        const u64 readback_size = static_cast<u64>(out_w) * out_h * 4;
        id<MTLBuffer> readback = [mtl_device newBufferWithLength:readback_size
                                                         options:MTLResourceStorageModeShared];
        REQUIRE(readback != nil);

        Metal::Scheduler scheduler{device};
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = input_tex;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        const Metal::RenderPassKey key{
            .color = {.texture = (__bridge void*)input_tex},
        };
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(key, pass, false);
        REQUIRE(enc != nil);

        [enc setViewport:MTLViewport{0.0, 0.0, norm_w, norm_h, 0.0, 1.0}];
        [enc setScissorRect:MTLScissorRect{0, 0, norm_w, norm_h}];

        const float u_left = 0.0f;
        const float u_right = static_cast<float>(sub_w) / static_cast<float>(src_tex_w);
        const float v_bottom = 0.0f;
        const float v_top = static_cast<float>(sub_h) / static_cast<float>(src_tex_h);
        // Matches AccelerateDisplay + BuildScreenVertices(..., Landscape):
        const std::array<Vertex, 4> verts{{
            {0.0f, 0.0f, u_right, v_bottom},
            {static_cast<float>(norm_w), 0.0f, u_right, v_top},
            {0.0f, static_cast<float>(norm_h), u_left, v_bottom},
            {static_cast<float>(norm_w), static_cast<float>(norm_h), u_left, v_top},
        }};
        Uniforms uniforms{};
        uniforms.modelview = {
            2.0f / norm_w, 0.0f,           0.0f, 0.0f,
            0.0f,          -2.0f / norm_h, 0.0f, 0.0f,
            0.0f,          0.0f,           1.0f, 0.0f,
            -1.0f,         1.0f,           0.0f, 1.0f,
        };

        [enc setRenderPipelineState:norm_pipeline];
        [enc setVertexBytes:verts.data() length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [enc setFragmentTexture:src_tex atIndex:0];
        [enc setFragmentSamplerState:sampler_nearest atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        scheduler.EndEncoding();

        id<MTLCommandBuffer> cmdbuf = scheduler.GetCommandBuffer();
        REQUIRE(cmdbuf != nil);
        scaler.colorTexture = input_tex;
        scaler.inputContentWidth = norm_w;
        scaler.inputContentHeight = norm_h;
        scaler.outputTexture = output_tex;
        [scaler encodeToCommandBuffer:cmdbuf];

        id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
        REQUIRE(blit != nil);
        [blit copyFromTexture:output_tex
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(out_w, out_h, 1)
                            toBuffer:readback
                   destinationOffset:0
              destinationBytesPerRow:out_w * 4
            destinationBytesPerImage:readback_size];

        scheduler.Finish();

        const u8* out_bgra = static_cast<const u8*>([readback contents]);
        const auto check_pixel = [&](u32 x, u32 y) {
            const std::size_t idx = (static_cast<std::size_t>(y) * out_w + x) * 4;
            return std::array<u8, 4>{out_bgra[idx + 2], out_bgra[idx + 1], out_bgra[idx + 0],
                                     out_bgra[idx + 3]};
        };

        const auto left_px = check_pixel(200, 240);
        CHECK(left_px[0] > 220);
        CHECK(left_px[1] < 25);
        CHECK(left_px[2] < 25);
        CHECK(left_px[3] == 255);

        const auto right_px = check_pixel(600, 240);
        CHECK(right_px[0] < 25);
        CHECK(right_px[1] < 25);
        CHECK(right_px[2] > 220);
        CHECK(right_px[3] == 255);

        const auto corner_tl = check_pixel(0, 0);
        const auto corner_br = check_pixel(out_w - 1, out_h - 1);
        CHECK(corner_tl[1] < 25);
        CHECK(corner_br[1] < 25);
    }
}
#endif // ENABLE_METALFX

TEST_CASE("Metal post-processing shaders compile and render cleanly", "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    CHECK(Metal::ResolvePostProcessingShader("UnknownShader").id ==
          Metal::PostProcessingShader::None);
    CHECK(Metal::ResolvePostProcessingShader("3DS LCD Color + CAS (builtin)").id ==
          Metal::PostProcessingShader::LcdColorCas);

    id<MTLDevice> mtl_device = device.GetDevice();
    id<MTLLibrary> library =
        device.CompileShaderLibrary(HostShaders::METAL_PRESENT_METAL, "metal_present");
    REQUIRE(library != nil);

    struct Vertex {
        float x, y, u, v;
    };
    struct Uniforms {
        std::array<float, 16> modelview;
        std::array<float, 4> i_res;
        std::array<float, 4> o_res;
        std::array<float, 4> tex_res;
        std::array<float, 4> uv_bounds;
        int screen_id_l;
        int screen_id_r;
        int layer;
        int reverse_interlaced;
        int pre_oriented;
        int interlaced_horizontal;
        int is_portrait;
        int pad0;
    };
    static_assert(sizeof(Uniforms) == 160);

    MTLVertexDescriptor* vtx_desc = [MTLVertexDescriptor vertexDescriptor];
    vtx_desc.attributes[0].format = MTLVertexFormatFloat2;
    vtx_desc.attributes[0].offset = 0;
    vtx_desc.attributes[0].bufferIndex = 0;
    vtx_desc.attributes[1].format = MTLVertexFormatFloat2;
    vtx_desc.attributes[1].offset = 8;
    vtx_desc.attributes[1].bufferIndex = 0;
    vtx_desc.layouts[0].stride = sizeof(Vertex);
    vtx_desc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

    id<MTLFunction> vs = [library newFunctionWithName:@"present_vs"];
    REQUIRE(vs != nil);

    std::vector<id<MTLRenderPipelineState>> pipelines;
    for (const auto& entry : Metal::GetPostProcessingShaders()) {
        NSString* frag_name = [[NSString alloc] initWithBytes:entry.fragment_name.data()
                                                       length:entry.fragment_name.size()
                                                     encoding:NSUTF8StringEncoding];
        id<MTLFunction> fs = [library newFunctionWithName:frag_name];
        REQUIRE(fs != nil);

        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs;
        desc.fragmentFunction = fs;
        desc.vertexDescriptor = vtx_desc;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        desc.colorAttachments[0].blendingEnabled = NO;

        NSError* error = nil;
        id<MTLRenderPipelineState> pso =
            [mtl_device newRenderPipelineStateWithDescriptor:desc error:&error];
        REQUIRE(pso != nil);
        pipelines.push_back(pso);
    }

    constexpr u32 src_w = 64;
    constexpr u32 src_h = 64;
    constexpr u32 out_w = 192;
    constexpr u32 out_h = 192;

    std::vector<u8> src_pixels(src_w * src_h * 4);
    for (u32 y = 0; y < src_h; ++y) {
        for (u32 x = 0; x < src_w; ++x) {
            const std::size_t idx = (static_cast<std::size_t>(y) * src_w + x) * 4;
            src_pixels[idx + 0] = 200;
            src_pixels[idx + 1] = 100;
            src_pixels[idx + 2] = 60;
            src_pixels[idx + 3] = 255;
        }
    }

    MTLTextureDescriptor* src_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:src_w
                                                          height:src_h
                                                       mipmapped:NO];
    src_desc.storageMode = MTLStorageModeShared;
    src_desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> src_tex = [mtl_device newTextureWithDescriptor:src_desc];
    REQUIRE(src_tex != nil);
    [src_tex replaceRegion:MTLRegionMake2D(0, 0, src_w, src_h)
               mipmapLevel:0
                 withBytes:src_pixels.data()
               bytesPerRow:src_w * 4];

    MTLTextureDescriptor* out_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:out_w
                                                          height:out_h
                                                       mipmapped:NO];
    out_desc.storageMode = MTLStorageModePrivate;
    out_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    id<MTLTexture> out_tex = [mtl_device newTextureWithDescriptor:out_desc];
    REQUIRE(out_tex != nil);

    MTLSamplerDescriptor* s_desc = [[MTLSamplerDescriptor alloc] init];
    s_desc.minFilter = MTLSamplerMinMagFilterLinear;
    s_desc.magFilter = MTLSamplerMinMagFilterLinear;
    s_desc.mipFilter = MTLSamplerMipFilterNearest;
    s_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    s_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    id<MTLSamplerState> sampler_linear = [mtl_device newSamplerStateWithDescriptor:s_desc];
    REQUIRE(sampler_linear != nil);

    const u64 readback_size = static_cast<u64>(out_w) * out_h * 4;
    id<MTLBuffer> readback = [mtl_device newBufferWithLength:readback_size
                                                     options:MTLResourceStorageModeShared];
    REQUIRE(readback != nil);

    Metal::Scheduler scheduler{device};
    for (id<MTLRenderPipelineState> pso : pipelines) {
        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = out_tex;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        const Metal::RenderPassKey key{.color = {.texture = (__bridge void*)out_tex}};
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(key, pass, false);
        REQUIRE(enc != nil);

        [enc setViewport:MTLViewport{0.0, 0.0, out_w, out_h, 0.0, 1.0}];
        [enc setScissorRect:MTLScissorRect{0, 0, out_w, out_h}];

        const std::array<Vertex, 4> verts{{
            {0.0f, 0.0f, 0.0f, 0.0f},
            {static_cast<float>(out_w), 0.0f, 1.0f, 0.0f},
            {0.0f, static_cast<float>(out_h), 0.0f, 1.0f},
            {static_cast<float>(out_w), static_cast<float>(out_h), 1.0f, 1.0f},
        }};
        Uniforms uniforms{};
        uniforms.modelview = {
            2.0f / out_w, 0.0f,          0.0f, 0.0f,
            0.0f,         -2.0f / out_h, 0.0f, 0.0f,
            0.0f,         0.0f,          1.0f, 0.0f,
            -1.0f,        1.0f,          0.0f, 1.0f,
        };
        uniforms.i_res = {src_w, src_h, 1.0f / src_w, 1.0f / src_h};
        uniforms.o_res = {out_w, out_h, 1.0f / out_w, 1.0f / out_h};
        uniforms.tex_res = {src_w, src_h, 1.0f / src_w, 1.0f / src_h};
        uniforms.uv_bounds = {0.0f, 0.0f, 1.0f, 1.0f};
        uniforms.pre_oriented = 1;

        [enc setRenderPipelineState:pso];
        [enc setVertexBytes:verts.data() length:sizeof(verts) atIndex:0];
        [enc setVertexBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [enc setFragmentBytes:&uniforms length:sizeof(uniforms) atIndex:1];
        [enc setFragmentTexture:src_tex atIndex:0];
        [enc setFragmentSamplerState:sampler_linear atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        scheduler.EndEncoding();

        id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
        REQUIRE(blit != nil);
        [blit copyFromTexture:out_tex
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(out_w, out_h, 1)
                            toBuffer:readback
                   destinationOffset:0
              destinationBytesPerRow:out_w * 4
            destinationBytesPerImage:readback_size];
        scheduler.Finish();

        const u8* px = static_cast<const u8*>([readback contents]);
        const std::size_t center_idx =
            (static_cast<std::size_t>(out_h / 2) * out_w + (out_w / 2)) * 4;
        const u8 b = px[center_idx + 0];
        const u8 g = px[center_idx + 1];
        const u8 r = px[center_idx + 2];
        const u8 a = px[center_idx + 3];
        CHECK(r > g);
        CHECK(g > b);
        CHECK(a == 255);
    }
}

TEST_CASE("Metal Sampler handles anisotropic filtering dynamically", "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    const auto prev_af = Settings::values.metal_anisotropic_filtering.GetValue();
    Settings::values.metal_anisotropic_filtering.SetValue(Settings::AnisotropicFiltering::X16);

    VideoCore::SamplerParams linear_params{};
    linear_params.mag_filter = Pica::TexturingRegs::TextureConfig::TextureFilter::Linear;
    linear_params.min_filter = Pica::TexturingRegs::TextureConfig::TextureFilter::Linear;
    linear_params.mip_filter = Pica::TexturingRegs::TextureConfig::TextureFilter::Linear;

    Metal::Sampler linear_sampler{runtime, linear_params};
    id<MTLSamplerState> s16 = linear_sampler.Handle();
    REQUIRE(s16 != nil);

    Settings::values.metal_anisotropic_filtering.SetValue(Settings::AnisotropicFiltering::Off);
    id<MTLSamplerState> s1 = linear_sampler.Handle();
    REQUIRE(s1 != nil);
    CHECK(s1 != s16);

    Settings::values.metal_anisotropic_filtering.SetValue(Settings::AnisotropicFiltering::X8);
    id<MTLSamplerState> s8 = linear_sampler.Handle();
    REQUIRE(s8 != nil);
    CHECK(s8 != s1);

    VideoCore::SamplerParams nearest_params{};
    nearest_params.mag_filter = Pica::TexturingRegs::TextureConfig::TextureFilter::Nearest;
    nearest_params.min_filter = Pica::TexturingRegs::TextureConfig::TextureFilter::Nearest;
    nearest_params.mip_filter = Pica::TexturingRegs::TextureConfig::TextureFilter::Nearest;

    Metal::Sampler nearest_sampler{runtime, nearest_params};
    id<MTLSamplerState> n_handle = nearest_sampler.Handle();
    REQUIRE(n_handle != nil);

    Settings::values.metal_anisotropic_filtering.SetValue(prev_af);
}

namespace {

nihstro::Instruction MakeSetEmit(u32 vertex_id, bool prim_emit, bool winding) {
    nihstro::Instruction instr{};
    instr.opcode = nihstro::OpCode(nihstro::OpCode::Id::SETEMIT);
    instr.setemit.vertex_id.Assign(vertex_id);
    instr.setemit.prim_emit.Assign(prim_emit ? 1u : 0u);
    instr.setemit.winding.Assign(winding ? 1u : 0u);
    return instr;
}

nihstro::Instruction MakeEmit() {
    nihstro::Instruction instr{};
    instr.opcode = nihstro::OpCode(nihstro::OpCode::Id::EMIT);
    return instr;
}

nihstro::Instruction MakeFlowInstr(nihstro::OpCode::Id id, u32 dest_offset, u32 num_instructions,
                                   u32 bool_or_int_id = 0,
                                   nihstro::Instruction::FlowControlType::Op op =
                                       nihstro::Instruction::FlowControlType::Op::JustX,
                                   bool refx = true, bool refy = true) {
    nihstro::Instruction instr{};
    instr.opcode = nihstro::OpCode(id);
    instr.flow_control.dest_offset.Assign(dest_offset);
    instr.flow_control.num_instructions.Assign(num_instructions);
    if (id == nihstro::OpCode::Id::IFU || id == nihstro::OpCode::Id::CALLU ||
        id == nihstro::OpCode::Id::JMPU) {
        instr.flow_control.bool_uniform_id.Assign(bool_or_int_id);
    } else if (id == nihstro::OpCode::Id::LOOP) {
        instr.flow_control.int_uniform_id.Assign(bool_or_int_id);
    } else {
        instr.flow_control.op.Assign(op);
        instr.flow_control.refx.Assign(refx ? 1u : 0u);
        instr.flow_control.refy.Assign(refy ? 1u : 0u);
    }
    return instr;
}

void LoadAsmIntoSetup(Pica::ShaderSetup& setup, std::initializer_list<nihstro::InlineAsm> code) {
    const auto shbin = nihstro::InlineAsm::CompileToRawBinary(code);
    Pica::ProgramCode prog{};
    Pica::SwizzleData swiz{};
    for (std::size_t i = 0; i < shbin.program.size(); ++i) {
        prog[i] = shbin.program[i].hex;
    }
    for (std::size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        swiz[i] = shbin.swizzle_table[i].hex;
    }
    setup.UpdateProgramCode(prog, static_cast<u32>(shbin.program.size()));
    setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
}

struct CPUGSTriangle {
    Pica::OutputVertex v[3];
};

std::vector<CPUGSTriangle> RunCPUGeometryPipeline(
    Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup, Pica::ShaderSetup& gs_setup,
    const std::vector<Pica::AttributeBuffer>& vs_inputs,
    const std::vector<u16>& raw_var_stream = {}) {
    Pica::Shader::InterpreterEngine interpreter;
    Pica::GeometryShaderUnit gs_unit;
    Pica::PrimitiveAssembler assembler(regs.pipeline.triangle_topology.Value());
    std::vector<CPUGSTriangle> out_tris;

    const auto submit_vertex = [&](const Pica::AttributeBuffer& buffer) {
        const Pica::OutputVertex vtx(regs.rasterizer, buffer);
        assembler.SubmitVertex(vtx, [&](const Pica::OutputVertex& v0,
                                        const Pica::OutputVertex& v1,
                                        const Pica::OutputVertex& v2) {
            out_tris.push_back(CPUGSTriangle{{v0, v1, v2}});
        });
    };
    gs_unit.SetVertexHandlers(submit_vertex, [&]() { assembler.SetWinding(); });

    Pica::GeometryPipeline pipeline(regs, gs_unit, gs_setup);
    pipeline.SetVertexHandler(submit_vertex);
    pipeline.Reconfigure();
    pipeline.Setup(&interpreter);

    interpreter.SetupBatch(vs_setup, regs.vs.main_offset);
    Pica::ShaderUnit vs_unit;
    Pica::AttributeBuffer vs_out{};
    if (raw_var_stream.empty()) {
        for (const auto& in_attr : vs_inputs) {
            vs_unit.LoadInput(regs.vs, in_attr);
            interpreter.Run(vs_setup, vs_unit);
            vs_unit.WriteOutput(regs.vs, vs_out);
            pipeline.SubmitVertex(vs_out);
        }
    } else {
        for (u16 raw_val : raw_var_stream) {
            if (pipeline.NeedIndexInput()) {
                pipeline.SubmitIndex(raw_val);
                continue;
            }
            vs_unit.LoadInput(regs.vs, vs_inputs.at(raw_val));
            interpreter.Run(vs_setup, vs_unit);
            vs_unit.WriteOutput(regs.vs, vs_out);
            pipeline.SubmitVertex(vs_out);
        }
    }
    delete gs_unit.emitter.handlers;
    gs_unit.emitter.handlers = nullptr;
    return out_tris;
}

} // namespace

TEST_CASE("Metal MeshGS static analyzer enforces purity and bounds", "[video_core][metal]") {
    using namespace Pica::Shader::Generator::MSL;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    auto make_base_regs = []() {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.variable_primitive.Assign(0);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(0);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(0);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(0);
        regs.pipeline.gs_config.start_index.Assign(0);
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::TEXCOORD0_U);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::TEXCOORD0_V);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::INVALID);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::INVALID);
        return regs;
    };

    // 1. Valid stateless 1-tri emitter where o1.zw is unwritten (not mapped by vs_output_attributes)
    {
        auto regs = make_base_regs();
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), "xy", SourceRegister::MakeFloat(1), ""},
            {OpCode::Id::NOP}, // setemit 0, 0, 0
            {OpCode::Id::NOP}, // emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), "xy", SourceRegister::MakeFloat(1), ""},
            {OpCode::Id::NOP}, // setemit 1, 0, 0
            {OpCode::Id::NOP}, // emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), "xy", SourceRegister::MakeFloat(1), ""},
            {OpCode::Id::NOP}, // setemit 2, 1, 0
            {OpCode::Id::NOP}, // emit
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(2, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(3, MakeEmit().hex);
        gs_setup.UpdateProgramCode(6, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(7, MakeEmit().hex);
        gs_setup.UpdateProgramCode(10, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(11, MakeEmit().hex);

        const auto res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK(res.eligible);
        CHECK(res.max_prims_per_inv == 1);
    }

    // 2. Reject uninitialized temporary register read
    {
        auto regs = make_base_regs();
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(3)},
            {OpCode::Id::END},
        });
        const auto res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK_FALSE(res.eligible);
        CHECK(res.reject_reason != nullptr);
    }

    // 3. Reject cross-invocation b15 branch
    {
        auto regs = make_base_regs();
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::NOP}, // ifu b15
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(0, MakeFlowInstr(OpCode::Id::IFU, 2, 0, 15).hex);
        const auto res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK_FALSE(res.eligible);
    }

    // 4. Reject EMIT before SETEMIT and primitive EMIT with partial emit_buffer
    {
        auto regs = make_base_regs();
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), "xy", SourceRegister::MakeFloat(1), ""},
            {OpCode::Id::NOP}, // emit before setemit
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        CHECK_FALSE(AnalyzeMeshGeometryShader(regs, gs_setup).eligible);

        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), "xy", SourceRegister::MakeFloat(1), ""},
            {OpCode::Id::NOP}, // setemit 2, 1, 0 (only slot 2 written, 0 and 1 missing!)
            {OpCode::Id::NOP}, // emit
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(2, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(3, MakeEmit().hex);
        CHECK_FALSE(AnalyzeMeshGeometryShader(regs, gs_setup).eligible);
    }

    // 5. LOOP bound: <= 32 stays pure mesh, 33..1024 accepted with Object+Mesh, > 1024 rejected
    {
        auto regs = make_base_regs();
        regs.rasterizer.vs_output_total.Assign(1);
        regs.gs.output_mask.Assign(0b1);
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP}, // setemit 0, 0, 0
            {OpCode::Id::NOP}, // emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP}, // setemit 1, 0, 0
            {OpCode::Id::NOP}, // emit
            {OpCode::Id::LOOP, 0},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP}, // setemit 2, 1, 0
            {OpCode::Id::NOP}, // emit
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);
        gs_setup.uniforms.i[0] = {1, 0, 0, 0};
        const auto ok_res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK(ok_res.eligible);
        CHECK(ok_res.max_prims_per_inv == 2);

        // 33 primitives -> accepted (Phase 2 Object+Mesh!)
        gs_setup.uniforms.i[0] = {32, 0, 0, 0};
        const auto obj_res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK(obj_res.eligible);
        CHECK(obj_res.max_prims_per_inv == 33);

        // Nested LOOP: 4 * 257 = 1028 > 1024 -> rejected!
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::LOOP, 0},
            {OpCode::Id::LOOP, 1},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {nihstro::InlineAsm::EndLoop},
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(9, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(10, MakeEmit().hex);
        gs_setup.uniforms.i[0] = {3, 0, 0, 0};
        gs_setup.uniforms.i[1] = {255, 0, 0, 0};
        CHECK(AnalyzeMeshGeometryShader(regs, gs_setup).eligible); // 4 * 256 = 1024!
        gs_setup.uniforms.i[0] = {4, 0, 0, 0};                    // 5 * 256 = 1280 > 1024!
        CHECK_FALSE(AnalyzeMeshGeometryShader(regs, gs_setup).eligible);
    }

    // 6. Accept > 7 VS outputs (10 vec4s) feeding FixedPrimitive GS
    {
        auto regs = make_base_regs();
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(9);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(9);
        regs.pipeline.gs_config.stride_minus_1.Assign(9);
        regs.pipeline.gs_config.start_index.Assign(16);
        regs.vs.output_mask.Assign(0x3FFu);
        regs.gs.output_mask.Assign(0b1);
        regs.rasterizer.vs_output_total.Assign(1);

        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(25)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(25)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(25)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);

        const auto res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK(res.eligible);
        CHECK(res.max_prims_per_inv == 1);
    }

    // 7. Pure one-time b15 uniform-only init accepted (IFU & forward JMPU); mutations/inputs rejected
    {
        auto regs = make_base_regs();
        regs.pipeline.gs_config.start_index.Assign(10); // gs_in = c10
        regs.rasterizer.vs_output_total.Assign(1);
        regs.gs.output_mask.Assign(0b1);

        // Valid IFU b15 {} else { r0 = c0; r8 = r0 + c1; }; main overwrites scratch r0, keeps r8 const
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::NOP}, // 0: IFU b15, else=1, end=3
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::ADD, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(10)},
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::NOP}, // 5: setemit 0
            {OpCode::Id::NOP}, // 6: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 8: setemit 1
            {OpCode::Id::NOP}, // 9: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 11: setemit 2, prim
            {OpCode::Id::NOP}, // 12: emit
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(0, MakeFlowInstr(OpCode::Id::IFU, 1, 2, 15).hex);
        gs_setup.UpdateProgramCode(5, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(6, MakeEmit().hex);
        gs_setup.UpdateProgramCode(8, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(9, MakeEmit().hex);
        gs_setup.UpdateProgramCode(11, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(12, MakeEmit().hex);

        const auto ok_ifu = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK(ok_ifu.eligible);
        CHECK(ok_ifu.uses_b15_init);

        // Mutating b15-seeded r8 later in main -> rejected!
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::NOP}, // 0: JMPU b15 -> dest=2
            {OpCode::Id::MOV, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(0)},
            {OpCode::Id::ADD, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(8)}, // mutates b15-seeded r8!
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 4: setemit 0
            {OpCode::Id::NOP}, // 5: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 7: setemit 1
            {OpCode::Id::NOP}, // 8: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 10: setemit 2, prim
            {OpCode::Id::NOP}, // 11: emit
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(0, MakeFlowInstr(OpCode::Id::JMPU, 2, 0, 15).hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);
        gs_setup.UpdateProgramCode(10, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(11, MakeEmit().hex);
        CHECK_FALSE(AnalyzeMeshGeometryShader(regs, gs_setup).eligible);

        // Reading gs_in window (c10) inside !b15 -> rejected!
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::NOP}, // 0: JMPU b15 -> dest=2
            {OpCode::Id::MOV, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(10)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 3: setemit 0
            {OpCode::Id::NOP}, // 4: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 6: setemit 1
            {OpCode::Id::NOP}, // 7: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8)},
            {OpCode::Id::NOP}, // 9: setemit 2, prim
            {OpCode::Id::NOP}, // 10: emit
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(0, MakeFlowInstr(OpCode::Id::JMPU, 2, 0, 15).hex);
        gs_setup.UpdateProgramCode(3, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(4, MakeEmit().hex);
        gs_setup.UpdateProgramCode(6, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(7, MakeEmit().hex);
        gs_setup.UpdateProgramCode(9, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(10, MakeEmit().hex);
        CHECK_FALSE(AnalyzeMeshGeometryShader(regs, gs_setup).eligible);
    }

    // 8. Accept GSMode::VariablePrimitive
    {
        auto regs = make_base_regs();
        regs.pipeline.variable_primitive.Assign(1);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::VariablePrimitive);
        regs.rasterizer.vs_output_total.Assign(1);
        regs.gs.output_mask.Assign(0b1);
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);
        const auto var_res = AnalyzeMeshGeometryShader(regs, gs_setup);
        CHECK(var_res.eligible);
        CHECK(var_res.max_prims_per_inv == 1);
    }
}

TEST_CASE("Metal MeshGS differential tests vs PICA CPU interpreter", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("No Apple7+ Mesh Shader Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};

    // Helper: create RGBA8Unorm shared color RT and render both GPU MeshGS and CPU Interpreter triangles
    constexpr u32 kDim = 64;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> gpu_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];
    id<MTLTexture> cpu_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];
    REQUIRE(gpu_rt != nil);
    REQUIRE(cpu_rt != nil);

    struct SimpleVert {
        float pos[4];
        float col[4];
        float quat[4];
    };

    auto render_cpu_reference = [&](Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup,
                                    Pica::ShaderSetup& gs_setup,
                                    const std::vector<Pica::AttributeBuffer>& vs_inputs,
                                    const std::vector<u16>& raw_var_stream = {}) {
        const auto cpu_tris =
            RunCPUGeometryPipeline(regs, vs_setup, gs_setup, vs_inputs, raw_var_stream);
        struct RasterizerAccessor : VideoCore::RasterizerAccelerated {
            using VideoCore::RasterizerAccelerated::HardwareVertex;
        };
        using HWVert = RasterizerAccessor::HardwareVertex;
        std::vector<HWVert> hw_verts;
        hw_verts.reserve(cpu_tris.size() * 3);
        for (const auto& tri : cpu_tris) {
            auto opp = [](Common::Vec4<Pica::f24> qa, Common::Vec4<Pica::f24> qb) {
                const float d = qa.x.ToFloat32() * qb.x.ToFloat32() +
                                qa.y.ToFloat32() * qb.y.ToFloat32() +
                                qa.z.ToFloat32() * qb.z.ToFloat32() +
                                qa.w.ToFloat32() * qb.w.ToFloat32();
                return d < 0.0f;
            };
            hw_verts.emplace_back(tri.v[0], false);
            hw_verts.emplace_back(tri.v[1], opp(tri.v[0].quat, tri.v[1].quat));
            hw_verts.emplace_back(tri.v[2], opp(tri.v[0].quat, tri.v[2].quat));
        }

        Pica::Shader::FSConfig fs_cfg{regs, true, false};
        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = 1;
        fs_cfg.ApplyProfile(profile);
        MSL::MetalBlendConfig blend_cfg{};
        blend_cfg.has_color_attachment = true;
        blend_cfg.has_depth_attachment = false;
        id<MTLLibrary> vs_lib = device.CompileShaderLibrary(
            MSL::GenerateTrivialVertexShader(true), "gs_diff_cpu_vs");
        id<MTLLibrary> fs_lib = device.CompileShaderLibrary(
            MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "gs_diff_cpu_fs");
        REQUIRE(vs_lib != nil);
        REQUIRE(fs_lib != nil);

        MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc.vertexFunction = [vs_lib newFunctionWithName:@"vertex_main"];
        pdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pdesc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc error:&err];
        REQUIRE(pso != nil);

        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
        FSUniformData fs_u{};
        fs_u.lighting_global_ambient = {0.1f, 0.1f, 0.1f};
        fs_u.light_src[0].diffuse = {0.8f, 0.6f, 0.4f};
        fs_u.light_src[0].position = {0.0f, 0.0f, 1.0f};
        fs_u.lighting_lut_scale[0] = {1.0f, 1.0f, 1.0f, 1.0f};
        fs_u.lighting_lut_scale[1] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        std::array<Common::Vec2f, 256> lut_data{};
        lut_data.fill(Common::Vec2f{1.0f, 0.0f});
        id<MTLBuffer> vbuf = [device.GetDevice()
            newBufferWithBytes:hw_verts.empty() ? static_cast<const void*>(&vs_u)
                                                : static_cast<const void*>(hw_verts.data())
                        length:std::max<std::size_t>(hw_verts.size() * sizeof(HWVert), 16)
                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                               length:sizeof(vs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsubuf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                               length:sizeof(fs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsdummy = [device.GetDevice() newBufferWithBytes:lut_data.data()
                                                                length:sizeof(lut_data)
                                                               options:MTLResourceStorageModeShared];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = cpu_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)cpu_rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setFrontFacingWinding:Metal::PicaToMTL::FrontFacingWinding(regs.rasterizer.cull_mode)];
        [enc setCullMode:Metal::PicaToMTL::CullMode(regs.rasterizer.cull_mode, true)];
        [enc setVertexBuffer:vbuf offset:0 atIndex:0];
        [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        if (!hw_verts.empty()) {
            [enc drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:static_cast<NSUInteger>(hw_verts.size())];
        }
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [cpu_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        return pixels;
    };

    auto render_gpu_mesh_gs = [&](const Pica::RegsInternal& regs, Pica::ShaderSetup& vs_setup,
                                  Pica::ShaderSetup& gs_setup,
                                  const std::vector<SimpleVert>& verts,
                                  const std::vector<u16>& indices, u32 invocation_count,
                                  const std::vector<MSL::VarPrimDesc>& var_descs = {}) {
        const auto analysis = MSL::AnalyzeMeshGeometryShader(regs, gs_setup);
        REQUIRE(analysis.eligible);

        MSL::MetalMeshGSConfig cfg{};
        cfg.Init(regs, vs_setup, gs_setup, analysis, true, false);
        const std::string mesh_src = MSL::GenerateMeshGeometryShader(vs_setup, gs_setup, cfg);
        const std::string checked_src =
            ExtractVSUniformCheckShader(mesh_src) +
            fmt::format("\nstatic_assert(sizeof(MeshDrawUniforms) == {}, "
                        "\"MeshDrawUniforms size mismatch\");\n",
                        sizeof(MSL::MeshDrawUniforms));
        id<MTLLibrary> mesh_lib = device.CompileShaderLibrary(checked_src, "diff_mesh_gs");
        REQUIRE(mesh_lib != nil);

        Pica::Shader::FSConfig fs_cfg{regs, true, false};
        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = 1;
        fs_cfg.ApplyProfile(profile);
        MSL::MetalBlendConfig blend_cfg{};
        blend_cfg.has_color_attachment = true;
        blend_cfg.has_depth_attachment = false;
        id<MTLLibrary> fs_lib = device.CompileShaderLibrary(
            MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "diff_mesh_gs_fs");
        REQUIRE(fs_lib != nil);

        MTLMeshRenderPipelineDescriptor* pdesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        pdesc.meshFunction = [mesh_lib newFunctionWithName:@"mesh_main"];
        if (cfg.uses_object_shader != 0) {
            pdesc.objectFunction = [mesh_lib newFunctionWithName:@"object_main"];
            pdesc.maxTotalThreadgroupsPerMeshGrid = 32;
        }
        pdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        pdesc.payloadMemoryLength = MSL::MeshGSPayloadLength(cfg);
        pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pdesc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:pdesc
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&err];
        INFO("MeshGS PSO error: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);

        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
        VSPicaUniformData vs_pica_u{};
        vs_pica_u.SetFromRegs(vs_setup);
        VSPicaUniformData gs_pica_u{};
        gs_pica_u.SetFromRegs(gs_setup);
        FSUniformData fs_u{};
        fs_u.lighting_global_ambient = {0.1f, 0.1f, 0.1f};
        fs_u.light_src[0].diffuse = {0.8f, 0.6f, 0.4f};
        fs_u.light_src[0].position = {0.0f, 0.0f, 1.0f};
        fs_u.lighting_lut_scale[0] = {1.0f, 1.0f, 1.0f, 1.0f};
        fs_u.lighting_lut_scale[1] = {1.0f, 1.0f, 1.0f, 1.0f};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }

        const u32 inv_per_tg =
            cfg.uses_object_shader != 0
                ? 1u
                : std::clamp<u32>(32u / analysis.max_prims_per_inv, 1u, 32u);
        MSL::MeshDrawUniforms mesh_u{};
        mesh_u.triangle_count = invocation_count;
        mesh_u.is_indexed = indices.empty() ? 0u : 1u;
        mesh_u.base_vertex = 0u;
        mesh_u.gs_max_prims_per_inv = analysis.max_prims_per_inv;
        mesh_u.gs_invocations_per_tg = inv_per_tg;
        for (u32 i = 0; i < 16; ++i) {
            u32 off = 0;
            if (i == 1) {
                off = static_cast<u32>(offsetof(SimpleVert, col));
            } else if (i == 2) {
                off = static_cast<u32>(offsetof(SimpleVert, quat));
            }
            mesh_u.attribs[i] = MSL::MeshAttribDesc{
                .binding = (i <= 2) ? 0u : 1u,
                .offset = off,
                .stride = static_cast<u32>(sizeof(SimpleVert)),
                .format = 3,
                .size = 4,
                .fixed = (i > 2) ? 1u : 0u,
            };
        }

        const SimpleVert default_v{{0, 0, 0, 1}, {0, 0, 0, 1}, {0, 0, 0, 1}};
        id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                             length:verts.size() * sizeof(SimpleVert)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> dummy = [device.GetDevice() newBufferWithBytes:&default_v
                                                              length:sizeof(default_v)
                                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ibuf = [device.GetDevice()
            newBufferWithBytes:indices.empty() ? static_cast<const void*>(&default_v)
                                               : static_cast<const void*>(indices.data())
                        length:indices.empty() ? 16 : indices.size() * sizeof(u16)
                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> vardesc_buf = [device.GetDevice()
            newBufferWithBytes:var_descs.empty() ? static_cast<const void*>(&default_v)
                                                 : static_cast<const void*>(var_descs.data())
                        length:var_descs.empty() ? 16
                                                 : var_descs.size() * sizeof(MSL::VarPrimDesc)
                       options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsu_buf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                                length:sizeof(vs_u)
                                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> vspica_buf =
            [device.GetDevice() newBufferWithBytes:&vs_pica_u
                                            length:sizeof(vs_pica_u)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> gspica_buf =
            [device.GetDevice() newBufferWithBytes:&gs_pica_u
                                            length:sizeof(gs_pica_u)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> meshu_buf = [device.GetDevice() newBufferWithBytes:&mesh_u
                                                                  length:sizeof(mesh_u)
                                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsu_buf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                                length:sizeof(fs_u)
                                                               options:MTLResourceStorageModeShared];
        std::array<Common::Vec2f, 256> lut_data{};
        lut_data.fill(Common::Vec2f{1.0f, 0.0f});
        id<MTLBuffer> fs_dummy = [device.GetDevice() newBufferWithBytes:lut_data.data()
                                                                 length:sizeof(lut_data)
                                                                options:MTLResourceStorageModeShared];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = gpu_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)gpu_rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setFrontFacingWinding:Metal::PicaToMTL::FrontFacingWinding(regs.rasterizer.cull_mode)];
        [enc setCullMode:Metal::PicaToMTL::CullMode(regs.rasterizer.cull_mode, true)];
        if (cfg.uses_object_shader != 0) {
            [enc setObjectBuffer:vbuf offset:0 atIndex:0];
            for (u32 b = 1; b < 13; ++b) {
                [enc setObjectBuffer:dummy offset:0 atIndex:b];
            }
            [enc setObjectBuffer:vspica_buf offset:0 atIndex:17];
            [enc setObjectBuffer:meshu_buf offset:0 atIndex:18];
            [enc setObjectBuffer:ibuf offset:0 atIndex:19];
            [enc setObjectBuffer:gspica_buf offset:0 atIndex:20];
            [enc setObjectBuffer:vardesc_buf offset:0 atIndex:21];
            [enc setMeshBuffer:vsu_buf offset:0 atIndex:16];
            [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
            [enc setMeshBuffer:gspica_buf offset:0 atIndex:20];
        } else {
            [enc setMeshBuffer:vbuf offset:0 atIndex:0];
            for (u32 b = 1; b < 13; ++b) {
                [enc setMeshBuffer:dummy offset:0 atIndex:b];
            }
            [enc setMeshBuffer:vsu_buf offset:0 atIndex:16];
            [enc setMeshBuffer:vspica_buf offset:0 atIndex:17];
            [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
            [enc setMeshBuffer:ibuf offset:0 atIndex:19];
            [enc setMeshBuffer:gspica_buf offset:0 atIndex:20];
        }
        [enc setFragmentBuffer:fsu_buf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fs_dummy offset:0 atIndex:b];
        }
        const MSL::MetalFSDynamicUniforms fs_dyn =
            MSL::BuildFSDynamicUniforms(regs, true, false, false);
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        const u32 tg_count = cfg.uses_object_shader != 0
                                 ? invocation_count
                                 : ((invocation_count + inv_per_tg - 1u) / inv_per_tg);
        [enc drawMeshThreadgroups:MTLSizeMake(tg_count, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [gpu_rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        return pixels;
    };

    auto assert_pixels_match = [&](const std::vector<u8>& gpu_px, const std::vector<u8>& cpu_px) {
        REQUIRE(gpu_px.size() == cpu_px.size());
        std::size_t mismatch_idx = gpu_px.size();
        for (std::size_t i = 0; i < gpu_px.size(); ++i) {
            if (gpu_px[i] != cpu_px[i]) {
                mismatch_idx = i;
                break;
            }
        }
        if (mismatch_idx != gpu_px.size()) {
            const std::size_t px = mismatch_idx / 4u;
            const std::size_t x = px % kDim;
            const std::size_t y = px / kDim;
            const std::size_t b = px * 4u;
            INFO("First pixel mismatch at (" << x << ", " << y << "): gpu=("
                 << static_cast<int>(gpu_px[b + 0]) << "," << static_cast<int>(gpu_px[b + 1]) << ","
                 << static_cast<int>(gpu_px[b + 2]) << "," << static_cast<int>(gpu_px[b + 3])
                 << ") cpu=(" << static_cast<int>(cpu_px[b + 0]) << ","
                 << static_cast<int>(cpu_px[b + 1]) << "," << static_cast<int>(cpu_px[b + 2])
                 << "," << static_cast<int>(cpu_px[b + 3]) << ")");
            CHECK(false);
        }
    };

    // SECTION 1: FixedPrimitive Point-to-Quad Particle System (winding flip + backface culling + multi-TG)
    SECTION("FixedPrimitive Point-to-Quad particles with winding & backface cull") {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(1);
        regs.pipeline.gs_config.start_index.Assign(10);
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepCounterClockWise);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        // GS expands 1 particle center c10 -> quad of 2 CCW triangles using strip + winding=1 on 2nd tri:
        // Corner 0: BL (-h,-h), Corner 1: BR (+h,-h), Corner 2: TL (-h,+h) -> tri (BL, BR, TL) [CCW!]
        // Corner 3: TR (+h,+h) emitted into slot 0 with winding=1 -> tri (emit[1], emit[0], emit[2]) = (BR, TR, TL) [CCW!]
        // Also tests dual output_bank: sets o1 on bank 0 (BL) and bank 1 (BR), then leaves o1 untouched on bank 0 (TL) and bank 1 (TR)!
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            // 0: r0 = c10 (particle center from gs_in[0]; src2 cannot encode FloatUniform!)
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(10)},
            // 1: BL = c0 + r0
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0),
             SourceRegister::MakeTemporary(0)},
            // 2: o1 (bank 0) = c11 (color)
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            // 3: setemit 0, 0, 0
            {OpCode::Id::NOP},
            // 4: emit (reads bank 0 -> flips to bank 1)
            {OpCode::Id::NOP},
            // 5: BR = c1 + r0
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},
            // 6: o1 (bank 1) = c11 (color)
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            // 7: setemit 1, 0, 0
            {OpCode::Id::NOP},
            // 8: emit (reads bank 1 -> flips to bank 0)
            {OpCode::Id::NOP},
            // 9: TL = c2 + r0; o1 intentionally NOT written here (tests bank 0 retention from step 2!)
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(2),
             SourceRegister::MakeTemporary(0)},
            // 10: setemit 2, 1, 0
            {OpCode::Id::NOP},
            // 11: emit (reads bank 0 -> flips to bank 1, emits tri 0)
            {OpCode::Id::NOP},
            // 12: TR = c3 + r0; o1 intentionally NOT written here (tests bank 1 retention from step 6!)
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(3),
             SourceRegister::MakeTemporary(0)},
            // 13: setemit 0, 1, 1 (winding = true!)
            {OpCode::Id::NOP},
            // 14: emit (overwrites slot 0, emits tri 1 with swapped v0/v1!)
            {OpCode::Id::NOP},
            // 15: end
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(3, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(4, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);
        gs_setup.UpdateProgramCode(10, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(11, MakeEmit().hex);
        gs_setup.UpdateProgramCode(13, MakeSetEmit(0, true, true).hex);
        gs_setup.UpdateProgramCode(14, MakeEmit().hex);

        const float h = 0.08f;
        auto set_f = [&](u32 idx, float x, float y, float z, float w) {
            gs_setup.uniforms.f[idx] = {Pica::f24::FromFloat32(x), Pica::f24::FromFloat32(y),
                                        Pica::f24::FromFloat32(z), Pica::f24::FromFloat32(w)};
        };
        set_f(0, -h, -h, 0.0f, 0.0f);
        set_f(1, h, -h, 0.0f, 0.0f);
        set_f(2, -h, h, 0.0f, 0.0f);
        set_f(3, h, h, 0.0f, 0.0f);

        // 25 particles across a 5x5 grid -> 50 triangles spanning 2 mesh threadgroups (16 invs/TG)
        std::vector<SimpleVert> verts;
        std::vector<Pica::AttributeBuffer> cpu_inputs;
        for (u32 gy = 0; gy < 5; ++gy) {
            for (u32 gx = 0; gx < 5; ++gx) {
                const float cx = -0.8f + static_cast<float>(gx) * 0.4f;
                const float cy = -0.8f + static_cast<float>(gy) * 0.4f;
                const float r = 0.2f + 0.16f * static_cast<float>(gx);
                const float g = 0.2f + 0.16f * static_cast<float>(gy);
                verts.push_back({{cx, cy, -0.5f, 1.0f}, {r, g, 0.9f, 1.0f}, {0, 0, 0, 1}});
                Pica::AttributeBuffer ab{};
                ab[0] = {Pica::f24::FromFloat32(cx), Pica::f24::FromFloat32(cy),
                         Pica::f24::FromFloat32(-0.5f), Pica::f24::FromFloat32(1.0f)};
                ab[1] = {Pica::f24::FromFloat32(r), Pica::f24::FromFloat32(g),
                         Pica::f24::FromFloat32(0.9f), Pica::f24::FromFloat32(1.0f)};
                cpu_inputs.push_back(ab);
            }
        }

        const auto gpu_px = render_gpu_mesh_gs(regs, vs_setup, gs_setup, verts, {}, 25);
        const auto cpu_px = render_cpu_reference(regs, vs_setup, gs_setup, cpu_inputs);
        assert_pixels_match(gpu_px, cpu_px);

        // Also check that both triangles of a particle quad actually rendered (not backface-culled!)
        const std::size_t center_idx = (32u * kDim + 32u) * 4u;
        CHECK(gpu_px[center_idx + 2] > 200);
    }

    // SECTION 2: Conditional early-END cull inside CALL + LOOP + GSMode::Point (UseGS::Yes) + normquat fixup
    SECTION("GSMode::Point UseGS::Yes + CALL early END cull + LOOP + normquat alignment") {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(2);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(2);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::Point);
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b111); // pos, color, quat
        regs.vs.max_input_attribute_index.Assign(2);
        regs.vs.input_attribute_to_register_map_low = 0x210u;

        // 2 vertices per GS invocation -> 6 GS input attributes mapped to v5,v4,v3,v2,v1,v0
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(0);
        regs.gs.max_input_attribute_index.Assign(5);
        regs.gs.input_attribute_to_register_map_low = 0x012345u; // attr0->v5, 1->v4, 2->v3, 3->v2, 4->v1, 5->v0
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b111);
        regs.rasterizer.vs_output_total.Assign(3);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.rasterizer.vs_output_attributes[2].map_x.Assign(Semantic::QUATERNION_X);
        regs.rasterizer.vs_output_attributes[2].map_y.Assign(Semantic::QUATERNION_Y);
        regs.rasterizer.vs_output_attributes[2].map_z.Assign(Semantic::QUATERNION_Z);
        regs.rasterizer.vs_output_attributes[2].map_w.Assign(Semantic::QUATERNION_W);
        // Output normquat via TEV? Even simpler: keep lighting disabled for exact color match,
        // OR enable lighting & check both! Wait: let's keep lighting disabled OR check lighting too!
        // Here we test normquat alignment by verifying GPU and CPU match with lighting enabled!
        regs.lighting.disable.Assign(0);
        regs.lighting.max_light_index.Assign(0);
        regs.lighting.light[0].config.directional.Assign(1);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryFragmentColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        auto pass_prev = [](auto& stage) {
            stage.color_source1.Assign(Pica::TexturingRegs::TevStageConfig::Source::Previous);
            stage.alpha_source1.Assign(Pica::TexturingRegs::TevStageConfig::Source::Previous);
        };
        pass_prev(regs.texturing.tev_stage1);
        pass_prev(regs.texturing.tev_stage2);
        pass_prev(regs.texturing.tev_stage3);
        pass_prev(regs.texturing.tev_stage4);
        pass_prev(regs.texturing.tev_stage5);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(2), SourceRegister::MakeInput(2)},
            {OpCode::Id::END},
        });

        // GS:
        // v5 = vtx0.pos, v4 = vtx0.col, v3 = vtx0.quat
        // v2 = vtx1.pos, v1 = vtx1.col, v0 = vtx1.quat
        // 0: CALL sub_check_cull (at PC=12, len=3): if (v5.w < 0) END! (tests END inside CALL!)
        // 1..9: emits 1 triangle connecting v5, v2, and (v5 + c0) with opposite quaternion on v0!
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::NOP}, // 0: CALL 12..15
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(5)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(4)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(2), SourceRegister::MakeInput(3)},
            {OpCode::Id::NOP}, // 4: setemit 0, 0, 0
            {OpCode::Id::NOP}, // 5: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(2)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(2), SourceRegister::MakeInput(0)},
            {OpCode::Id::NOP}, // 9: setemit 1, 0, 0
            {OpCode::Id::NOP}, // 10: emit
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0),
             SourceRegister::MakeInput(5)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(4)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(2), SourceRegister::MakeInput(3)},
            {OpCode::Id::NOP}, // 14: setemit 2, 1, 0
            {OpCode::Id::NOP}, // 15: emit
            {OpCode::Id::END}, // 16
            // sub at 17..21 (CALL length 4: 17, 18, 19, 20):
            {OpCode::Id::CMP, DestRegister{}, SourceRegister::MakeFloat(1), "w",
             SourceRegister::MakeInput(5), "w"}, // 17: cmp c1.w > v5.w (i.e. v5.w < 0)
            {OpCode::Id::NOP}, // 18: ifc just_x -> 19..20 (false jumps to 20 NOP)
            {OpCode::Id::END}, // 19
            {OpCode::Id::NOP}, // 20: clean return target inside CALL range
        });
        // Fix CMP compare op (GreaterThan: 0 > v5.w) and flow control:
        nihstro::Instruction cmp_instr{};
        cmp_instr.hex = gs_setup.GetProgramCode()[17];
        cmp_instr.common.compare_op.x.Assign(
            nihstro::Instruction::Common::CompareOpType::GreaterThan);
        cmp_instr.common.compare_op.y.Assign(
            nihstro::Instruction::Common::CompareOpType::GreaterThan);
        gs_setup.UpdateProgramCode(17, cmp_instr.hex);
        gs_setup.UpdateProgramCode(0, MakeFlowInstr(OpCode::Id::CALL, 17, 4).hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(9, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(10, MakeEmit().hex);
        gs_setup.UpdateProgramCode(14, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(15, MakeEmit().hex);
        gs_setup.UpdateProgramCode(
            18, MakeFlowInstr(OpCode::Id::IFC, 20, 0, 0,
                              nihstro::Instruction::FlowControlType::Op::JustX, true, true)
                    .hex);

        gs_setup.uniforms.f[0] = {Pica::f24::Zero(), Pica::f24::FromFloat32(0.4f),
                                  Pica::f24::Zero(), Pica::f24::Zero()};
        gs_setup.uniforms.f[1] = {Pica::f24::Zero(), Pica::f24::Zero(), Pica::f24::Zero(),
                                  Pica::f24::Zero()};

        // 2 invocations (4 indexed vertices): invocation 0 culled (w=-1), invocation 1 visible with opposite quats!
        std::vector<SimpleVert> verts{
            {{-0.8f, -0.8f, -0.5f, -1.0f}, {1, 0, 0, 1}, {0, 0, 0, 1}}, // v0 (culled!)
            {{-0.2f, -0.8f, -0.5f, 1.0f}, {1, 0, 0, 1}, {0, 0, 0, 1}},
            {{-0.5f, -0.2f, -0.5f, 1.0f}, {0, 1, 0, 1}, {0, 0, 0, 1}},
            {{0.5f, -0.2f, -0.5f, 1.0f}, {0, 1, 0, 1}, {0, 0, 0, -1}},  // opposite quat!
        };
        std::vector<u16> indices{0, 1, 2, 3};

        std::vector<Pica::AttributeBuffer> cpu_inputs;
        for (u16 idx : indices) {
            Pica::AttributeBuffer ab{};
            for (u32 k = 0; k < 4; ++k) {
                ab[0][k] = Pica::f24::FromFloat32(verts[idx].pos[k]);
                ab[1][k] = Pica::f24::FromFloat32(verts[idx].col[k]);
                ab[2][k] = Pica::f24::FromFloat32(verts[idx].quat[k]);
            }
            cpu_inputs.push_back(ab);
        }

        const auto gpu_px = render_gpu_mesh_gs(regs, vs_setup, gs_setup, verts, indices, 2);
        const auto cpu_px = render_cpu_reference(regs, vs_setup, gs_setup, cpu_inputs);
        assert_pixels_match(gpu_px, cpu_px);

        // Verify visible triangle rendered non-black with lighting and culled triangle stayed black
        const std::size_t vis_idx = (36u * kDim + 32u) * 4u;
        const std::size_t culled_idx = (56u * kDim + 10u) * 4u;
        CHECK(gpu_px[vis_idx + 0] > 100);
        CHECK(gpu_px[culled_idx + 0] == 0);
        CHECK(gpu_px[culled_idx + 1] == 0);
    }

    // SECTION 3: FixedPrimitive with LOOP + aL relative uniform lookup across >7 VS outputs
    SECTION("FixedPrimitive LOOP with aL indexed gs_in and >7 VS outputs") {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(8); // 9 vec4s (> 7!)
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(8);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(1); // 2 input vertices!
        regs.pipeline.gs_config.stride_minus_1.Assign(8);
        regs.pipeline.gs_config.start_index.Assign(16); // c16..c33 = gs_in[0..17]
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0x1FFu); // o0..o8
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;

        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        // VS writes position to o0 and color to o8 (slot 8 -> vtx0 at c24, vtx1 at c33!)
        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(8), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        // GS runs LOOP i0 (2 iterations: aL=0 then aL=9), reading c16[aL] (vtx0.pos -> vtx1.pos)
        // and c24[aL] (vtx0.col -> vtx1.col), offset by c0..c5!
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::LOOP, 0},
            // r0 = c16[aL] (inside gs_in!), r1 = c24[aL] (o8!)
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), "xyzw", SourceRegister::MakeFloat(16),
             "xyzw", SourceRegister{}, "", nihstro::InlineAsm::RelativeAddress::AL},
            {OpCode::Id::MOV, DestRegister::MakeTemporary(1), "xyzw", SourceRegister::MakeFloat(24),
             "xyzw", SourceRegister{}, "", nihstro::InlineAsm::RelativeAddress::AL},
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeTemporary(1)},
            {OpCode::Id::NOP}, // 5: setemit 0, 0, 0
            {OpCode::Id::NOP}, // 6: emit
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeTemporary(1)},
            {OpCode::Id::NOP}, // 9: setemit 1, 0, 0
            {OpCode::Id::NOP}, // 10: emit
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(2),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeTemporary(1)},
            {OpCode::Id::NOP}, // 13: setemit 2, 1, 0
            {OpCode::Id::NOP}, // 14: emit
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(5, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(6, MakeEmit().hex);
        gs_setup.UpdateProgramCode(9, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(10, MakeEmit().hex);
        gs_setup.UpdateProgramCode(13, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(14, MakeEmit().hex);

        gs_setup.uniforms.i[0] = {1, 0, 9, 0}; // 2 iterations: aL=0 (vtx0), aL=9 (vtx1)
        auto set_f = [&](u32 idx, float x, float y) {
            gs_setup.uniforms.f[idx] = {Pica::f24::FromFloat32(x), Pica::f24::FromFloat32(y),
                                        Pica::f24::Zero(), Pica::f24::Zero()};
        };
        set_f(0, -0.3f, -0.2f);
        set_f(1, 0.3f, -0.2f);
        set_f(2, 0.0f, 0.3f);

        std::vector<SimpleVert> verts{
            {{-0.4f, 0.3f, -0.5f, 1.0f}, {0.9f, 0.2f, 0.1f, 1.0f}, {0, 0, 0, 1}},
            {{0.4f, -0.3f, -0.5f, 1.0f}, {0.1f, 0.9f, 0.2f, 1.0f}, {0, 0, 0, 1}},
        };
        std::vector<Pica::AttributeBuffer> cpu_inputs;
        for (const auto& sv : verts) {
            Pica::AttributeBuffer ab{};
            for (u32 k = 0; k < 4; ++k) {
                ab[0][k] = Pica::f24::FromFloat32(sv.pos[k]);
                ab[1][k] = Pica::f24::FromFloat32(sv.col[k]);
            }
            cpu_inputs.push_back(ab);
        }

        const auto gpu_px = render_gpu_mesh_gs(regs, vs_setup, gs_setup, verts, {}, 1);
        const auto cpu_px = render_cpu_reference(regs, vs_setup, gs_setup, cpu_inputs);
        assert_pixels_match(gpu_px, cpu_px);
    }

    // SECTION 4: PipelineCache + DiskCache v3 persistence for Type::MeshGS
    SECTION("PipelineCache persists MeshGS shaders and pipelines in .mtlc v3 and .metallib") {
        namespace fs = std::filesystem;
        const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_meshgs_cache_test";
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);

        struct Guard {
            std::string old_dir;
            bool old_hw;
            bool old_disk;
            bool old_async;
            fs::path dir;
            ~Guard() {
                FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
                Settings::values.use_hw_shader.SetValue(old_hw);
                Settings::values.use_disk_shader_cache.SetValue(old_disk);
                Settings::values.metal_async_shader_compilation.SetValue(old_async);
                std::error_code rm_ec;
                fs::remove_all(dir, rm_ec);
            }
        } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
                Settings::values.use_hw_shader.GetValue(),
                Settings::values.use_disk_shader_cache.GetValue(),
                Settings::values.metal_async_shader_compilation.GetValue(),
                temp_dir};

        FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
        Settings::values.use_hw_shader.SetValue(true);
        Settings::values.use_disk_shader_cache.SetValue(true);
        Settings::values.metal_async_shader_compilation.SetValue(false);

        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(0);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(0);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(0);
        regs.vs.output_mask.Assign(0b1);
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.output_mask.Assign(0b1);
        regs.rasterizer.vs_output_total.Assign(1);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::END},
        });
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);

        constexpr u64 kTitleId = 0x0004000000CAFE01ULL;
        std::atomic_bool stop{false};

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = gpu_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)gpu_rt;

        Metal::PipelineInfo pinfo{};
        pinfo.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        pinfo.attachments.sample_count = 1;
        pinfo.is_hw_vs = true;
        pinfo.is_mesh_shader = true;
        pinfo.is_mesh_gs = true;
        Metal::DynamicState dyn{};

        {
            Metal::PipelineCache cache(device, scheduler);
            cache.LoadCache(kTitleId, stop, {});
            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            REQUIRE(cache.UseProgrammableMeshGeometryShader(regs, vs_setup, gs_setup));
            cache.UseFragmentShader(regs, true, false);
            CHECK(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, true));
            scheduler.EndEncoding();
            scheduler.Finish();
        }

        // Reload in fresh cache with async compilation ON: prewarmed MeshGS PSO must bind immediately!
        Settings::values.metal_async_shader_compilation.SetValue(true);
        {
            Metal::PipelineCache reloaded(device, scheduler);
            reloaded.LoadCache(kTitleId, stop, {});
            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            REQUIRE(reloaded.UseProgrammableMeshGeometryShader(regs, vs_setup, gs_setup));
            reloaded.UseFragmentShader(regs, true, false);
            CHECK(reloaded.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
            scheduler.EndEncoding();
            scheduler.Finish();
        }
    }

    // SECTION 5: [[object]] + Multi-TG [[mesh]] emitting >32 triangles per invocation (40-tri strip x 2 invs)
    SECTION("Object+Mesh Multi-TG emits 40-tri strip per invocation across slice boundary") {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(1);
        regs.pipeline.gs_config.start_index.Assign(10); // c10 = pos, c11 = col
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        // Real zig-zag strip advancing all 3 ring slots (0 -> 1 -> 2 -> 0 -> 1 -> 2):
        // Initial 2 verts (slot 0, slot 1) + 14 loop iterations x 3 tris = 42 triangles/invocation (>32!)
        // dx = 0.03 per step -> 42 tris span x in [-0.85, +0.41], slice 1 (tris 32..41) covers [+0.11, +0.41]!
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(10)}, // 0: r0 = base
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)},     // 1: v0 bot
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},      // 2
            {OpCode::Id::NOP},                                                                   // 3: setemit 0,0,0
            {OpCode::Id::NOP},                                                                   // 4: emit
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0),
             SourceRegister::MakeTemporary(0)},                                                  // 5: v1 = r0 + dy
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},      // 6
            {OpCode::Id::NOP},                                                                   // 7: setemit 1,0,0
            {OpCode::Id::NOP},                                                                   // 8: emit
            {OpCode::Id::LOOP, 0},                                                               // 9
            // tri A: next top into slot 2 (winding=0 -> (0,1,2))
            {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},                                                  // 10: r0 += dx
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(2),
             SourceRegister::MakeTemporary(0)},                                                  // 11: top
            {OpCode::Id::NOP},                                                                   // 12: setemit 2, 1, 0
            {OpCode::Id::NOP},                                                                   // 13: emit
            // tri B: next bottom into slot 0 (winding=1 -> (1,0,2))
            {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},                                                  // 14: r0 += dx
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)},     // 15: bottom
            {OpCode::Id::NOP},                                                                   // 16: setemit 0, 1, 1
            {OpCode::Id::NOP},                                                                   // 17: emit
            // tri C: next top into slot 1 (winding=0 -> (0,1,2))
            {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},                                                  // 18: r0 += dx
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(2),
             SourceRegister::MakeTemporary(0)},                                                  // 19: top
            {OpCode::Id::NOP},                                                                   // 20: setemit 1, 1, 0
            {OpCode::Id::NOP},                                                                   // 21: emit
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},                                                                   // 22
        });
        gs_setup.UpdateProgramCode(3, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(4, MakeEmit().hex);
        gs_setup.UpdateProgramCode(7, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(8, MakeEmit().hex);
        gs_setup.UpdateProgramCode(12, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(13, MakeEmit().hex);
        gs_setup.UpdateProgramCode(16, MakeSetEmit(0, true, true).hex);
        gs_setup.UpdateProgramCode(17, MakeEmit().hex);
        gs_setup.UpdateProgramCode(20, MakeSetEmit(1, true, false).hex);
        gs_setup.UpdateProgramCode(21, MakeEmit().hex);

        gs_setup.uniforms.i[0] = {13, 0, 1, 0}; // 14 iters x 3 prims = 42 prims/inv (> 32!)
        auto set_f = [&](u32 idx, float x, float y) {
            gs_setup.uniforms.f[idx] = {Pica::f24::FromFloat32(x), Pica::f24::FromFloat32(y),
                                        Pica::f24::Zero(), Pica::f24::Zero()};
        };
        set_f(0, 0.0f, 0.35f);
        set_f(1, 0.03f, 0.0f);
        set_f(2, 0.0f, 0.35f);

        std::vector<SimpleVert> verts{
            {{-0.85f, 0.25f, -0.5f, 1.0f}, {0.95f, 0.3f, 0.1f, 1.0f}, {0, 0, 0, 1}},
            {{-0.85f, -0.65f, -0.5f, 1.0f}, {0.1f, 0.5f, 0.95f, 1.0f}, {0, 0, 0, 1}},
        };
        std::vector<Pica::AttributeBuffer> cpu_inputs;
        for (const auto& sv : verts) {
            Pica::AttributeBuffer ab{};
            for (u32 k = 0; k < 4; ++k) {
                ab[0][k] = Pica::f24::FromFloat32(sv.pos[k]);
                ab[1][k] = Pica::f24::FromFloat32(sv.col[k]);
            }
            cpu_inputs.push_back(ab);
        }

        const auto gpu_px = render_gpu_mesh_gs(regs, vs_setup, gs_setup, verts, {}, 2);
        const auto cpu_px = render_cpu_reference(regs, vs_setup, gs_setup, cpu_inputs);
        assert_pixels_match(gpu_px, cpu_px);

        // Verify slice-1 triangles (32..41 -> x in [+0.11, +0.41], px 38..44) actually rendered!
        const std::size_t tail_px = (18u * kDim + 40u) * 4u;
        CHECK(gpu_px[tail_px + 0] > 200);
    }

    // SECTION 6: GSMode::VariablePrimitive with mixed chunk sizes & LOOP+BREAKC on c0.x
    SECTION("GSMode::VariablePrimitive mixed chunks with LOOP+BREAKC on c0.x") {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.variable_primitive.Assign(1);
        regs.pipeline.variable_vertex_main_num_minus_1 = 0;
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::VariablePrimitive);
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;

        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1)}, // 0
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)}, // 1
            {OpCode::Id::NOP},                                                             // 2: setemit 0,0,0
            {OpCode::Id::NOP},                                                             // 3: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(3)}, // 4
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)}, // 5
            {OpCode::Id::NOP},                                                             // 6: setemit 1,0,0
            {OpCode::Id::NOP},                                                             // 7: emit
            {OpCode::Id::MOV, DestRegister::MakeTemporary(1), SourceRegister::MakeFloat(91)}, // 8
            {OpCode::Id::LOOP, 0},                                                         // 9
            {OpCode::Id::CMP, DestRegister{}, SourceRegister::MakeFloat(0), "x",
             SourceRegister::MakeTemporary(1), "x"},                                       // 10
            {OpCode::Id::NOP},                                                             // 11: BREAKC JustX
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), "xyzw",
             SourceRegister::MakeFloat(0), "xyzw", SourceRegister{}, "",
             nihstro::InlineAsm::RelativeAddress::AL},                                     // 12
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)}, // 13
            {OpCode::Id::NOP},                                                             // 14: setemit 2, 1, 0
            {OpCode::Id::NOP},                                                             // 15: emit tri
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), "xyzw",
             SourceRegister::MakeFloat(0), "xyzw", SourceRegister{}, "",
             nihstro::InlineAsm::RelativeAddress::AL},                                     // 16
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)}, // 17
            {OpCode::Id::NOP},                                                             // 18: setemit 1, 0, 0
            {OpCode::Id::NOP},                                                             // 19: emit
            {OpCode::Id::ADD, DestRegister::MakeTemporary(1), SourceRegister::MakeFloat(90),
             SourceRegister::MakeTemporary(1)},                                            // 20
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},                                                             // 21
        });
        gs_setup.UpdateProgramCode(2, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(3, MakeEmit().hex);
        gs_setup.UpdateProgramCode(6, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(7, MakeEmit().hex);
        nihstro::Instruction cmp_var{};
        cmp_var.hex = gs_setup.GetProgramCode()[10];
        cmp_var.common.compare_op.x.Assign(nihstro::Instruction::Common::CompareOpType::LessEqual);
        cmp_var.common.compare_op.y.Assign(nihstro::Instruction::Common::CompareOpType::LessEqual);
        gs_setup.UpdateProgramCode(10, cmp_var.hex);
        gs_setup.UpdateProgramCode(
            11, MakeFlowInstr(OpCode::Id::BREAKC, 0, 0, 0,
                              nihstro::Instruction::FlowControlType::Op::JustX, true, true)
                    .hex);
        gs_setup.UpdateProgramCode(14, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(15, MakeEmit().hex);
        gs_setup.UpdateProgramCode(18, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(19, MakeEmit().hex);

        gs_setup.uniforms.i[0] = {3, 4, 1, 0};
        gs_setup.uniforms.f[90] = {Pica::f24::FromFloat32(1.0f), Pica::f24::Zero(), Pica::f24::Zero(),
                                   Pica::f24::Zero()};
        gs_setup.uniforms.f[91] = {Pica::f24::FromFloat32(2.0f), Pica::f24::Zero(), Pica::f24::Zero(),
                                   Pica::f24::Zero()};

        std::vector<SimpleVert> verts{
            {{-0.8f, -0.6f, -0.5f, 1.0f}, {0.95f, 0.4f, 0.1f, 1.0f}, {0, 0, 0, 1}},
            {{-0.1f, -0.6f, -0.5f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {0, 0, 0, 1}},
            {{-0.1f, 0.6f, -0.5f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {0, 0, 0, 1}},
            {{-0.8f, 0.6f, -0.5f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {0, 0, 0, 1}},
            {{0.1f, -0.5f, -0.5f, 1.0f}, {0.1f, 0.9f, 0.9f, 1.0f}, {0, 0, 0, 1}},
            {{0.9f, -0.5f, -0.5f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {0, 0, 0, 1}},
            {{0.5f, 0.5f, -0.5f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}, {0, 0, 0, 1}},
        };
        std::vector<u16> raw_stream{4, 0, 1, 2, 3, 3, 4, 5, 6};
        std::vector<u16> flat_indices{0, 1, 2, 3, 4, 5, 6};
        std::vector<MSL::VarPrimDesc> var_descs{{0, 4}, {4, 3}};

        std::vector<Pica::AttributeBuffer> cpu_inputs;
        for (const auto& sv : verts) {
            Pica::AttributeBuffer ab{};
            for (u32 k = 0; k < 4; ++k) {
                ab[0][k] = Pica::f24::FromFloat32(sv.pos[k]);
                ab[1][k] = Pica::f24::FromFloat32(sv.col[k]);
            }
            cpu_inputs.push_back(ab);
        }

        const auto gpu_px =
            render_gpu_mesh_gs(regs, vs_setup, gs_setup, verts, flat_indices, 2, var_descs);
        const auto cpu_px = render_cpu_reference(regs, vs_setup, gs_setup, cpu_inputs, raw_stream);
        assert_pixels_match(gpu_px, cpu_px);

        // Verify both chunk 0 (orange quad) and chunk 1 (cyan tri) rendered!
        const std::size_t chunk0_px = (32u * kDim + 16u) * 4u;
        const std::size_t chunk1_px = (32u * kDim + 48u) * 4u;
        CHECK(gpu_px[chunk0_px + 0] > 200);
        CHECK(gpu_px[chunk1_px + 1] > 200);
    }

    // SECTION 7: One-time !b15 constant init (IFU b15) across 3 invocations
    SECTION("One-time b15 uniform init with scratch reuse") {
        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(1);
        regs.pipeline.gs_config.start_index.Assign(10); // c10 = center, c11 = color
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::NOP},                                                                   // 0: IFU b15 else=1..3
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(0)},      // 1
            {OpCode::Id::ADD, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},                                                  // 2
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(10)},     // 3
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)},      // 4
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            {OpCode::Id::NOP},                                                                   // 6
            {OpCode::Id::NOP},                                                                   // 7
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(2),
             SourceRegister::MakeTemporary(0)},                                                  // 8
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            {OpCode::Id::NOP},                                                                   // 10
            {OpCode::Id::NOP},                                                                   // 11
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8),
             SourceRegister::MakeTemporary(0)},                                                  // 12
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            {OpCode::Id::NOP},                                                                   // 14
            {OpCode::Id::NOP},                                                                   // 15
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(0, MakeFlowInstr(OpCode::Id::IFU, 1, 2, 15).hex);
        gs_setup.UpdateProgramCode(6, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(7, MakeEmit().hex);
        gs_setup.UpdateProgramCode(10, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(11, MakeEmit().hex);
        gs_setup.UpdateProgramCode(14, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(15, MakeEmit().hex);
        gs_setup.uniforms.b[15] = false;
        gs_setup.uniforms.f[0] = {Pica::f24::FromFloat32(0.05f), Pica::f24::FromFloat32(0.2f),
                                  Pica::f24::Zero(), Pica::f24::Zero()};
        gs_setup.uniforms.f[1] = {Pica::f24::FromFloat32(0.05f), Pica::f24::FromFloat32(0.2f),
                                  Pica::f24::Zero(), Pica::f24::Zero()};
        gs_setup.uniforms.f[2] = {Pica::f24::FromFloat32(0.3f), Pica::f24::Zero(),
                                  Pica::f24::Zero(), Pica::f24::Zero()};

        std::vector<SimpleVert> verts{
            {{-0.7f, -0.4f, -0.5f, 1.0f}, {1, 0, 0, 1}, {0, 0, 0, 1}},
            {{-0.1f, -0.2f, -0.5f, 1.0f}, {0, 1, 0, 1}, {0, 0, 0, 1}},
            {{0.4f, 0.0f, -0.5f, 1.0f}, {0, 0, 1, 1}, {0, 0, 0, 1}},
        };
        std::vector<Pica::AttributeBuffer> cpu_inputs;
        for (const auto& sv : verts) {
            Pica::AttributeBuffer ab{};
            for (u32 k = 0; k < 4; ++k) {
                ab[0][k] = Pica::f24::FromFloat32(sv.pos[k]);
                ab[1][k] = Pica::f24::FromFloat32(sv.col[k]);
            }
            cpu_inputs.push_back(ab);
        }

        const auto gpu_px = render_gpu_mesh_gs(regs, vs_setup, gs_setup, verts, {}, 3);
        const auto cpu_px = render_cpu_reference(regs, vs_setup, gs_setup, cpu_inputs);
        assert_pixels_match(gpu_px, cpu_px);
    }

    // SECTION 8: DiskCache v4 + PipelineCache persistence for Object+Mesh (MeshGS with >32 prims)
    SECTION("PipelineCache persists Object+Mesh MeshGS shaders and pipelines in .mtlc v4") {
        namespace fs = std::filesystem;
        const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_meshgs_v4_obj_test";
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);

        struct Guard {
            std::string old_dir;
            bool old_hw;
            bool old_disk;
            bool old_async;
            fs::path dir;
            ~Guard() {
                FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
                Settings::values.use_hw_shader.SetValue(old_hw);
                Settings::values.use_disk_shader_cache.SetValue(old_disk);
                Settings::values.metal_async_shader_compilation.SetValue(old_async);
                std::error_code rm_ec;
                fs::remove_all(dir, rm_ec);
            }
        } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
                Settings::values.use_hw_shader.GetValue(),
                Settings::values.use_disk_shader_cache.GetValue(),
                Settings::values.metal_async_shader_compilation.GetValue(),
                temp_dir};

        FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
        Settings::values.use_hw_shader.SetValue(true);
        Settings::values.use_disk_shader_cache.SetValue(true);
        Settings::values.metal_async_shader_compilation.SetValue(false);

        Pica::RegsInternal regs{};
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(0);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(0);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(0);
        regs.vs.output_mask.Assign(0b1);
        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.output_mask.Assign(0b1);
        regs.rasterizer.vs_output_total.Assign(1);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);

        Pica::ShaderSetup vs_setup;
        LoadAsmIntoSetup(vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::END},
        });
        Pica::ShaderSetup gs_setup;
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {OpCode::Id::LOOP, 0},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::NOP},
            {OpCode::Id::NOP},
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},
        });
        gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, MakeEmit().hex);
        gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, MakeEmit().hex);
        gs_setup.UpdateProgramCode(8, MakeSetEmit(2, true, false).hex);
        gs_setup.UpdateProgramCode(9, MakeEmit().hex);
        gs_setup.uniforms.i[0] = {39, 0, 0, 0};

        const auto gs_analysis = MSL::AnalyzeMeshGeometryShader(regs, gs_setup);
        REQUIRE(gs_analysis.eligible);
        REQUIRE(gs_analysis.max_prims_per_inv == 40);

        MSL::MetalMeshGSConfig cfg{};
        cfg.Init(regs, vs_setup, gs_setup, gs_analysis, true, false);
        REQUIRE(cfg.uses_object_shader == 1);

        constexpr u64 kTitleId = 0x0004000000CAFE02ULL;
        std::atomic_bool stop{false};

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = gpu_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)gpu_rt;

        Metal::PipelineInfo pinfo{};
        pinfo.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        pinfo.attachments.sample_count = 1;
        pinfo.is_hw_vs = true;
        pinfo.is_mesh_shader = true;
        pinfo.is_mesh_gs = true;
        pinfo.mesh_gs_uses_object = true;
        pinfo.mesh_gs_payload_bytes = MSL::MeshGSPayloadLength(cfg);
        Metal::DynamicState dyn{};

        {
            Metal::PipelineCache cache(device, scheduler);
            cache.LoadCache(kTitleId, stop, {});
            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            REQUIRE(cache.UseProgrammableMeshGeometryShader(regs, vs_setup, gs_setup, gs_analysis));
            CHECK(cache.CurrentMeshGSUsesObjectShader());
            CHECK(cache.CurrentMeshGSPayloadLength() == pinfo.mesh_gs_payload_bytes);
            cache.UseFragmentShader(regs, true, false);
            CHECK(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, true));
            scheduler.EndEncoding();
            scheduler.Finish();
        }

        Settings::values.metal_async_shader_compilation.SetValue(true);
        {
            Metal::PipelineCache reloaded(device, scheduler);
            reloaded.LoadCache(kTitleId, stop, {});
            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            REQUIRE(reloaded.UseProgrammableMeshGeometryShader(regs, vs_setup, gs_setup, gs_analysis));
            reloaded.UseFragmentShader(regs, true, false);
            CHECK(reloaded.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
            scheduler.EndEncoding();
            scheduler.Finish();
        }
    }
}

TEST_CASE("PipelineCache in-flight shader deduplication and compile cap", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    struct SettingsGuard {
        bool old_hw;
        bool old_disk;
        bool old_async;
        ~SettingsGuard() {
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
        }
    } guard{
        Settings::values.use_hw_shader.GetValue(),
        Settings::values.use_disk_shader_cache.GetValue(),
        Settings::values.metal_async_shader_compilation.GetValue(),
    };

    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(true);

    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0b11);
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    regs.lighting.disable.Assign(1);
    regs.framebuffer.output_merger.depth_test_enable.Assign(0);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

    auto make_vs_setup = [](u32 extra_nops) {
        const auto compile_for = [](u32 n) {
            switch (n) {
            case 0:
                return nihstro::InlineAsm::CompileToRawBinary({
                    {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
                    {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
                    {OpCode::Id::END},
                });
            case 1:
                return nihstro::InlineAsm::CompileToRawBinary({
                    {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
                    {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
                    {OpCode::Id::END},
                    {OpCode::Id::NOP},
                });
            case 2:
                return nihstro::InlineAsm::CompileToRawBinary({
                    {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
                    {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
                    {OpCode::Id::END},
                    {OpCode::Id::NOP},
                    {OpCode::Id::NOP},
                });
            default:
                return nihstro::InlineAsm::CompileToRawBinary({
                    {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
                    {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
                    {OpCode::Id::END},
                    {OpCode::Id::NOP},
                    {OpCode::Id::NOP},
                    {OpCode::Id::NOP},
                });
            }
        };

        const auto shbin = compile_for(extra_nops);
        Pica::ProgramCode code{};
        Pica::SwizzleData swiz{};
        std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        Pica::ShaderSetup setup;
        setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
        setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
        return setup;
    };

    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:16
                                                          height:16
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget;
    rt_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    Metal::RenderPassKey rp_key{};
    rp_key.color.texture = (__bridge void*)rt;

    Metal::VertexLayout layout{};
    layout.binding_count = 1;
    layout.attribute_count = 16;
    layout.bindings[0].binding.Assign(0);
    layout.bindings[0].byte_count.Assign(32);
    for (u32 i = 0; i < 16; ++i) {
        layout.attributes[i].binding.Assign(0);
        layout.attributes[i].location.Assign(i);
        layout.attributes[i].offset.Assign((i == 1) ? 16u : 0u);
        layout.attributes[i].type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        layout.attributes[i].size.Assign(4);
    }

    SECTION("Shared VS and FS across distinct async PSOs deduplicate in-flight without deadlock") {
        Metal::PipelineCache cache(device, scheduler);
        const u32 concurrency_limit = cache.GetCompileConcurrencyLimit();
        CHECK(concurrency_limit >= 4);
        CHECK(concurrency_limit <= 6);

        Pica::ShaderSetup vs_setup = make_vs_setup(0);

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);

        Metal::PipelineInfo pinfo{};
        pinfo.vertex_layout = layout;
        pinfo.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        pinfo.attachments.sample_count = 1;
        pinfo.is_hw_vs = true;
        Metal::DynamicState dyn{};

        // Queue 8 distinct PSOs (different color_write_mask) sharing the same missing VS and FS.
        for (u32 mask = 1; mask <= 8; ++mask) {
            pinfo.blending.color_write_mask = mask;
            REQUIRE(cache.UseProgrammableVertexShader(regs, vs_setup, layout));
            cache.UseFragmentShader(regs, true, false);
            CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
        }

        cache.WaitForAsyncWorkers();

        const Metal::CompileMetrics m = cache.GetCompileMetrics();
        CHECK(m.sync_library_compiles == 0);
        CHECK(m.sync_pipeline_compiles == 0);
        CHECK(m.async_library_compiles == 2); // Exactly 1 VS + 1 FS compiled!
        CHECK(m.async_pipeline_compiles == 8);
        CHECK(m.dedup_shader_hits >= 1);
        CHECK(m.max_concurrent_compiles <= concurrency_limit);

        // Subsequent binds hit cached PSOs with zero additional compiles.
        for (u32 mask = 1; mask <= 8; ++mask) {
            pinfo.blending.color_write_mask = mask;
            REQUIRE(cache.UseProgrammableVertexShader(regs, vs_setup, layout));
            cache.UseFragmentShader(regs, true, false);
            CHECK(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
        }

        const Metal::CompileMetrics m_after = cache.GetCompileMetrics();
        CHECK(m_after.sync_library_compiles == 0);
        CHECK(m_after.sync_pipeline_compiles == 0);

        scheduler.EndEncoding();
        scheduler.Finish();
    }

    SECTION("Identical MSL from distinct PICA VS setups deduplicates under dynamic concurrency cap") {
        Metal::PipelineCache cache(device, scheduler);

        // 4 distinct PICA VS setups that differ only in dead NOPs after END (unique
        // PicaVSConfig hashes, identical decompiled MSL source -> identical src_hash!), plus 1
        // distinct VS + 1 shared FS.
        std::array<Pica::ShaderSetup, 4> dup_setups{
            make_vs_setup(0),
            make_vs_setup(1),
            make_vs_setup(2),
            make_vs_setup(3),
        };
        Pica::ShaderSetup unique_setup = make_vs_setup(0);
        // Make a genuinely distinct MSL program by adding a temp ADD instruction.
        {
            const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
                {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0),
                 nihstro::SourceRegister::MakeInput(0)},
                {nihstro::OpCode::Id::ADD, nihstro::DestRegister::MakeOutput(1),
                 nihstro::SourceRegister::MakeInput(1), nihstro::SourceRegister::MakeFloat(0)},
                {nihstro::OpCode::Id::END},
            });
            Pica::ProgramCode code{};
            Pica::SwizzleData swiz{};
            std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                           [](const auto& x) { return x.hex; });
            std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                           [](const auto& x) { return x.hex; });
            unique_setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
            unique_setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
        }

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);

        Metal::PipelineInfo pinfo{};
        pinfo.vertex_layout = layout;
        pinfo.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        pinfo.attachments.sample_count = 1;
        pinfo.is_hw_vs = true;
        Metal::DynamicState dyn{};

        for (u32 i = 0; i < 4; ++i) {
            pinfo.blending.color_write_mask = 0xFu;
            REQUIRE(cache.UseProgrammableVertexShader(regs, dup_setups[i], layout));
            cache.UseFragmentShader(regs, true, false);
            CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
        }
        pinfo.blending.color_write_mask = 0x7u;
        REQUIRE(cache.UseProgrammableVertexShader(regs, unique_setup, layout));
        cache.UseFragmentShader(regs, true, false);
        CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, false));

        cache.WaitForAsyncWorkers();

        const Metal::CompileMetrics m = cache.GetCompileMetrics();
        CHECK(m.async_library_compiles == 3); // 1 deduped VS + 1 unique VS + 1 FS!
        CHECK(m.dedup_shader_hits >= 3);
        CHECK(m.max_concurrent_compiles <= cache.GetCompileConcurrencyLimit());

        scheduler.EndEncoding();
        scheduler.Finish();
    }
}

TEST_CASE("RasterizerMetal non-blocking MeshGS async CPU fallback and b15 safety",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("No Apple7+ Mesh Shader Metal device available in test environment");
    }

    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_meshgs_async_fallback_test";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);

    struct EnvGuard {
        std::string old_dir;
        bool old_hw;
        bool old_disk;
        bool old_async;
        fs::path dir;
        ~EnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(),
            temp_dir};

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(true);

    struct DummyEmuWindow : Frontend::EmuWindow {
        void PollEvents() override {}
    };
    struct DummyRenderer : VideoCore::RendererBase {
        using VideoCore::RendererBase::RendererBase;
        VideoCore::RasterizerInterface* Rasterizer() override {
            return nullptr;
        }
        void SwapBuffers() override {}
        void TryPresent(int, bool) override {}
    };

    Core::System system;
    Memory::MemorySystem memory{system};
    Pica::PicaCore pica{memory, {}};
    VideoCore::CustomTexManager custom_tex_manager{system};
    DummyEmuWindow dummy_window;
    DummyRenderer dummy_renderer{system, dummy_window, nullptr};
    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};
    Metal::RasterizerMetal rasterizer{memory,   pica,   custom_tex_manager, dummy_renderer,
                                      device,   scheduler, runtime};
    pica.BindRasterizer(&rasterizer);
    rasterizer.SwitchDiskResources(0x0004000000CAFE03ULL);

    const u32 concurrency_limit = rasterizer.GetPipelineCache().GetCompileConcurrencyLimit();
    CHECK(concurrency_limit >= 4);
    CHECK(concurrency_limit <= 6);

    auto load_asm = [](Pica::ShaderSetup& setup, std::initializer_list<nihstro::InlineAsm> ops) {
        const auto shbin = nihstro::InlineAsm::CompileToRawBinary(ops);
        Pica::ProgramCode code{};
        Pica::SwizzleData swiz{};
        std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
        setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
    };
    auto make_setemit = [](u8 vtx_id, bool prim_emit, bool winding) {
        nihstro::Instruction instr{};
        instr.opcode.Assign(OpCode::Id::SETEMIT);
        instr.setemit.vertex_id.Assign(vtx_id);
        instr.setemit.prim_emit.Assign(prim_emit ? 1 : 0);
        instr.setemit.winding.Assign(winding ? 1 : 0);
        return instr;
    };
    auto make_emit = []() {
        nihstro::Instruction instr{};
        instr.opcode.Assign(OpCode::Id::EMIT);
        return instr;
    };
    auto make_flow = [](OpCode::Id op, u32 dest, u32 num, u32 bool_id = 0) {
        nihstro::Instruction instr{};
        instr.opcode.Assign(op);
        instr.flow_control.dest_offset.Assign(dest);
        instr.flow_control.num_instructions.Assign(num);
        instr.flow_control.bool_uniform_id.Assign(bool_id);
        return instr;
    };

    struct SimpleVert {
        float pos[4];
        float col[4];
    };

    const PAddr fb_addr = Memory::VRAM_PADDR;
    const PAddr vtx_addr = Memory::VRAM_PADDR + 0x40000;
    const PAddr idx_addr = Memory::VRAM_PADDR + 0x50000;

    auto init_common_regs = [&](Pica::RegsInternal& regs) {
        regs = Pica::RegsInternal{};
        regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
        regs.framebuffer.framebuffer.color_buffer_address.Assign(fb_addr / 8u);
        regs.framebuffer.framebuffer.allow_color_write.Assign(1);
        regs.framebuffer.framebuffer.width.Assign(64);
        regs.framebuffer.framebuffer.height.Assign(63);
        regs.framebuffer.output_merger.red_enable.Assign(1);
        regs.framebuffer.output_merger.green_enable.Assign(1);
        regs.framebuffer.output_merger.blue_enable.Assign(1);
        regs.framebuffer.output_merger.alpha_enable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        constexpr u32 kViewportHalf32Raw = 0x440000u; // f24(32.0f)
        regs.rasterizer.viewport_size_x.Assign(kViewportHalf32Raw);
        regs.rasterizer.viewport_size_y.Assign(kViewportHalf32Raw);
        regs.rasterizer.viewport_corner.x.Assign(0);
        regs.rasterizer.viewport_corner.y.Assign(0);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.vertex_attributes.base_address.Assign(vtx_addr / 16u);
        regs.pipeline.vertex_attributes.format0.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size0.Assign(3);
        regs.pipeline.vertex_attributes.format1.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size1.Assign(3);
        regs.pipeline.vertex_attributes.attribute_mask.Assign(0xFFCu);
        regs.pipeline.vertex_attributes.max_attribute_index.Assign(1);
        regs.pipeline.max_input_attrib_index.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(2);
        regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(sizeof(SimpleVert));
        regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp1.Assign(1);

        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;

        regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
        regs.gs.input_to_uniform.Assign(1);
        regs.gs.main_offset.Assign(0);
        regs.gs.output_mask.Assign(0b11);
    };

    SECTION("Pure MeshGS (num_vertices == 1 <= 6) with b15 init falls back non-blocking and preserves b15") {
        auto& regs = pica.regs.internal;
        init_common_regs(regs);
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
        regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
        regs.pipeline.gs_config.stride_minus_1.Assign(1);
        regs.pipeline.gs_config.start_index.Assign(10);
        regs.pipeline.num_vertices = 1; // Triggers <= 6 edge case!
        regs.pipeline.vertex_offset = 0;

        load_asm(pica.vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });
        load_asm(pica.gs_setup, {
            {OpCode::Id::NOP}, // 0: IFU b15 else=1..2
            {OpCode::Id::MOV, DestRegister::MakeTemporary(8), SourceRegister::MakeFloat(0)}, // 1
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(10)}, // 2
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            {OpCode::Id::NOP}, // 5: setemit 0
            {OpCode::Id::NOP}, // 6: emit
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            {OpCode::Id::NOP}, // 9: setemit 1
            {OpCode::Id::NOP}, // 10: emit
            {OpCode::Id::ADD, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(8),
             SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(11)},
            {OpCode::Id::NOP}, // 13: setemit 2, prim
            {OpCode::Id::NOP}, // 14: emit
            {OpCode::Id::END},
        });
        pica.gs_setup.UpdateProgramCode(0, make_flow(OpCode::Id::IFU, 1, 1, 15).hex);
        pica.gs_setup.UpdateProgramCode(5, make_setemit(0, false, false).hex);
        pica.gs_setup.UpdateProgramCode(6, make_emit().hex);
        pica.gs_setup.UpdateProgramCode(9, make_setemit(1, false, false).hex);
        pica.gs_setup.UpdateProgramCode(10, make_emit().hex);
        pica.gs_setup.UpdateProgramCode(13, make_setemit(2, true, false).hex);
        pica.gs_setup.UpdateProgramCode(14, make_emit().hex);

        pica.gs_setup.uniforms.b[15] = false;
        pica.gs_setup.uniforms.f[0] = {Pica::f24::Zero(), Pica::f24::FromFloat32(0.4f),
                                       Pica::f24::Zero(), Pica::f24::Zero()};
        pica.gs_setup.uniforms.f[1] = {Pica::f24::FromFloat32(0.4f), Pica::f24::Zero(),
                                       Pica::f24::Zero(), Pica::f24::Zero()};

        const SimpleVert v0{{0.0f, 0.0f, -0.5f, 1.0f}, {0.2f, 0.9f, 0.3f, 1.0f}};
        std::memcpy(memory.GetPhysicalPointer(vtx_addr), &v0, sizeof(v0));

        // 1. Cache miss: must return false (non-blocking CPU fallback) without corrupting b[15].
        CHECK_FALSE(static_cast<VideoCore::RasterizerInterface&>(rasterizer).AccelerateDrawBatch(false));
        CHECK_FALSE(pica.gs_setup.uniforms.b[15]);
        {
            const auto m1 = rasterizer.GetPipelineCache().GetCompileMetrics();
            CHECK(m1.mesh_gs_async_cpu_fallbacks == 1);
            CHECK(m1.sync_library_compiles == 0);
            CHECK(m1.sync_pipeline_compiles == 0);
        }

        // Wait for async worker to build MeshGS + FS + Mesh PSO in background.
        rasterizer.GetPipelineCache().WaitForAsyncWorkers();
        {
            const auto m2 = rasterizer.GetPipelineCache().GetCompileMetrics();
            CHECK(m2.async_library_compiles >= 1);
            CHECK(m2.async_pipeline_compiles == 1);
            CHECK(m2.max_concurrent_compiles <= concurrency_limit);
        }

        // 2. Cache hit: executes on GPU with 0 sync compiles and keeps CPU b[15] unpoisoned.
        CHECK(static_cast<VideoCore::RasterizerInterface&>(rasterizer).AccelerateDrawBatch(false));
        CHECK_FALSE(pica.gs_setup.uniforms.b[15]);
        CHECK(rasterizer.IsGSGpuB15Seeded());
        // 3. Subsequent draw in same batch continues on GPU and still preserves clean CPU b[15].
        CHECK(static_cast<VideoCore::RasterizerInterface&>(rasterizer).AccelerateDrawBatch(false));
        CHECK_FALSE(pica.gs_setup.uniforms.b[15]);
        // ClearAll resets GPU-side b[15] seed tracking.
        rasterizer.ClearAll(false);
        CHECK_FALSE(rasterizer.IsGSGpuB15Seeded());
        CHECK_FALSE(pica.gs_setup.uniforms.b[15]);

        const auto m3 = rasterizer.GetPipelineCache().GetCompileMetrics();
        CHECK(m3.sync_library_compiles == 0);
        CHECK(m3.sync_pipeline_compiles == 0);

        scheduler.Finish();
    }

    SECTION("Phase-2 Object+Mesh VariablePrimitive falls back via PicaCore::DrawArrays then hits GPU") {
        auto& regs = pica.regs.internal;
        init_common_regs(regs);
        regs.pipeline.variable_primitive.Assign(1);
        regs.pipeline.variable_vertex_main_num_minus_1 = 0;
        regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::VariablePrimitive);
        regs.pipeline.index_array.format.Assign(decltype(regs.pipeline.index_array)::SHORT);
        regs.pipeline.index_array.offset.Assign(idx_addr - vtx_addr);
        regs.pipeline.num_vertices = 4; // [count=3, v0, v1, v2]

        load_asm(pica.vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });
        load_asm(pica.gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)},
            {OpCode::Id::NOP}, // 2: setemit 0
            {OpCode::Id::NOP}, // 3: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(3)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)},
            {OpCode::Id::NOP}, // 6: setemit 1
            {OpCode::Id::NOP}, // 7: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(4)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)},
            {OpCode::Id::NOP}, // 10: setemit 2, prim
            {OpCode::Id::NOP}, // 11: emit
            {OpCode::Id::END},
        });
        pica.gs_setup.UpdateProgramCode(2, make_setemit(0, false, false).hex);
        pica.gs_setup.UpdateProgramCode(3, make_emit().hex);
        pica.gs_setup.UpdateProgramCode(6, make_setemit(1, false, false).hex);
        pica.gs_setup.UpdateProgramCode(7, make_emit().hex);
        pica.gs_setup.UpdateProgramCode(10, make_setemit(2, true, false).hex);
        pica.gs_setup.UpdateProgramCode(11, make_emit().hex);

        const std::array<SimpleVert, 3> verts{{
            {{-0.5f, -0.5f, -0.5f, 1.0f}, {1.0f, 0.2f, 0.2f, 1.0f}},
            {{0.5f, -0.5f, -0.5f, 1.0f}, {0.2f, 1.0f, 0.2f, 1.0f}},
            {{0.0f, 0.5f, -0.5f, 1.0f}, {0.2f, 0.2f, 1.0f, 1.0f}},
        }};
        std::memcpy(memory.GetPhysicalPointer(vtx_addr), verts.data(), sizeof(verts));
        const std::array<u16, 4> var_indices{3, 0, 1, 2};
        std::memcpy(memory.GetPhysicalPointer(idx_addr), var_indices.data(), sizeof(var_indices));

        pica.gs_setup.uniforms.f[1] = {Pica::f24::FromFloat32(-0.5f), Pica::f24::FromFloat32(-0.5f),
                                       Pica::f24::Zero(), Pica::f24::One()};
        pica.gs_setup.uniforms.f[2] = {Pica::f24::Zero(), Pica::f24::One(), Pica::f24::Zero(),
                                       Pica::f24::One()};
        pica.gs_setup.uniforms.f[3] = {Pica::f24::FromFloat32(0.5f), Pica::f24::FromFloat32(-0.5f),
                                       Pica::f24::Zero(), Pica::f24::One()};
        pica.gs_setup.uniforms.f[4] = {Pica::f24::Zero(), Pica::f24::FromFloat32(0.5f),
                                       Pica::f24::Zero(), Pica::f24::One()};

        const PAddr cmd_addr = Memory::VRAM_PADDR + 0x60000;
        const std::array<u32, 2> cmd_words{
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.trigger_draw_indexed)) | (0xFu << 16),
        };
        std::memcpy(memory.GetPhysicalPointer(cmd_addr), cmd_words.data(), sizeof(cmd_words));

        // 1. Full PicaCore::ProcessCmdList -> DrawArrays(true) on cold cache: triggers async
        // Object+Mesh build & falls back via LoadVertices() + DrawTriangles() cleanly.
        pica.ProcessCmdList(cmd_addr, static_cast<u32>(sizeof(cmd_words)));
        {
            const auto m1 = rasterizer.GetPipelineCache().GetCompileMetrics();
            CHECK(m1.mesh_gs_async_cpu_fallbacks == 1);
            CHECK(m1.sync_library_compiles <= 1);   // Only trivial/FS for SW-VS fallback draw if needed
            CHECK(m1.sync_pipeline_compiles <= 1);  // No MeshGS sync PSO compile!
        }

        rasterizer.GetPipelineCache().WaitForAsyncWorkers();
        const auto m2 = rasterizer.GetPipelineCache().GetCompileMetrics();
        CHECK(m2.async_pipeline_compiles == 1);
        CHECK(m2.max_concurrent_compiles <= concurrency_limit);

        // 2. Next draw hits cached Object+Mesh PSO on GPU with zero sync compiles.
        const u64 prev_sync_lib = m2.sync_library_compiles;
        const u64 prev_sync_pso = m2.sync_pipeline_compiles;
        CHECK(static_cast<VideoCore::RasterizerInterface&>(rasterizer).AccelerateDrawBatch(true));
        const auto m3 = rasterizer.GetPipelineCache().GetCompileMetrics();
        CHECK(m3.sync_library_compiles == prev_sync_lib);
        CHECK(m3.sync_pipeline_compiles == prev_sync_pso);

        scheduler.Finish();
    }
}

TEST_CASE("WP-B Metal FS uniformization hash collapse and guardrails", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using ColorFormat = Pica::FramebufferRegs::ColorFormat;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using FogMode = Pica::TexturingRegs::FogMode;
    using WrapMode = Pica::TexturingRegs::TextureConfig::WrapMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    struct SettingsGuard {
        bool old_hw;
        bool old_disk;
        bool old_async;
        ~SettingsGuard() {
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
        }
    } guard{
        Settings::values.use_hw_shader.GetValue(),
        Settings::values.use_disk_shader_cache.GetValue(),
        Settings::values.metal_async_shader_compilation.GetValue(),
    };
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(false);

    Metal::PipelineCache cache(device, scheduler);
    cache.SetAccurateColorTruncation(true);

    auto make_base_regs = []() {
        Pica::RegsInternal regs{};
        regs.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA8);
        regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
        regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Always);
        regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
        regs.lighting.disable.Assign(1);
        regs.texturing.fog_mode.Assign(FogMode::None);
        regs.texturing.fog_flip.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
        for (auto* st : {&regs.texturing.tev_stage1, &regs.texturing.tev_stage2,
                         &regs.texturing.tev_stage3, &regs.texturing.tev_stage4,
                         &regs.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }
        return regs;
    };

    SECTION("Alpha-test and Scissor collapse 24 -> 2 while preserving Early-Z when inactive") {
        Pica::RegsInternal regs = make_base_regs();
        cache.UseFragmentShader(regs, true, false);
        const u64 no_discard_hash = cache.CurrentFragmentShaderHash();

        // Guardrail: canonical no-discard config must emit zero discard_fragment() calls.
        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
        Pica::Shader::FSConfig raw_no_discard{regs, false, true};
        raw_no_discard.framebuffer.alpha_test_func.Assign(CompareFunc::Always);
        raw_no_discard.framebuffer.scissor_test_mode.Assign(ScissorMode::Disabled);
        const std::string src_no_discard =
            GenerateFragmentShader(raw_no_discard, MetalBlendConfig{}, profile);
        CHECK(src_no_discard.find("discard_fragment()") == std::string::npos);

        // ScissorTestMode::Include is enforced by the hardware scissor rectangle: with alpha test
        // disabled it must collapse into the canonical no-discard variant.
        regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Include);
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.CurrentFragmentShaderHash() == no_discard_hash);

        // ScissorTestMode::Exclude still needs the shader-side discard.
        regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Exclude);
        cache.UseFragmentShader(regs, true, false);
        const u64 discard_hash = cache.CurrentFragmentShaderHash();
        CHECK(discard_hash != no_discard_hash);

        // Alpha test (non-Always) shares the single discarding variant with Scissor Exclude.
        regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
        regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
        regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::GreaterThan);
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.CurrentFragmentShaderHash() == discard_hash);

        const u64 compiles_before = cache.GetCompileMetrics().sync_library_compiles;

        // Remaining 24 combinations: alpha Always with Scissor Disabled/Include maps to the
        // no-discard variant; everything that actually discards maps to `discard_hash` — with 0
        // additional compilations.
        for (const auto sc : {ScissorMode::Disabled, ScissorMode::Exclude, ScissorMode::Include}) {
            regs.rasterizer.scissor_test.mode.Assign(sc);
            regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
            regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Always);
            cache.UseFragmentShader(regs, true, false);
            CHECK(cache.CurrentFragmentShaderHash() ==
                  (sc == ScissorMode::Exclude ? discard_hash : no_discard_hash));

            regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
            for (const auto fn :
                 {CompareFunc::Never, CompareFunc::Equal, CompareFunc::NotEqual,
                  CompareFunc::LessThan, CompareFunc::LessThanOrEqual, CompareFunc::GreaterThan,
                  CompareFunc::GreaterThanOrEqual}) {
                regs.framebuffer.output_merger.alpha_test.func.Assign(fn);
                cache.UseFragmentShader(regs, true, false);
                CHECK(cache.CurrentFragmentShaderHash() == discard_hash);
            }
        }
        CHECK(cache.GetCompileMetrics().sync_library_compiles == compiles_before);
    }

    SECTION("Color truncation, ProcTex literals, Fog None/Fog/flip, and Border enable collapse") {
        Pica::RegsInternal regs = make_base_regs();
        regs.texturing.main_config.texture0_enable.Assign(1);
        regs.texturing.main_config.texture3_enable.Assign(1);
        regs.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
        regs.texturing.tev_stage0.color_source2.Assign(TevSource::Texture3);
        regs.texturing.tev_stage0.color_op.Assign(Pica::TexturingRegs::TevStageConfig::Operation::Add);

        cache.UseFragmentShader(regs, true, false);
        const u64 base_hash = cache.CurrentFragmentShaderHash();
        const u64 compiles_before = cache.GetCompileMetrics().sync_library_compiles;

        // Color format & truncation
        for (const auto fmt :
             {ColorFormat::RGB565, ColorFormat::RGB5A1, ColorFormat::RGBA4, ColorFormat::RGBA8}) {
            regs.framebuffer.framebuffer.color_format.Assign(fmt);
            cache.UseFragmentShader(regs, true, false);
            CHECK(cache.CurrentFragmentShaderHash() == base_hash);
        }

        // ProcTex width, mip offsets, lod_min/max
        regs.texturing.proctex_lut.width.Assign(64);
        regs.texturing.proctex_lut_offset.level0.Assign(4);
        regs.texturing.proctex_lut_offset.level1.Assign(8);
        regs.texturing.proctex_lut_offset.level2.Assign(12);
        regs.texturing.proctex_lut_offset.level3.Assign(16);
        regs.texturing.proctex_lut.lod_min.Assign(1);
        regs.texturing.proctex_lut.lod_max.Assign(5);
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.CurrentFragmentShaderHash() == base_hash);

        // Fog None vs Fog (both flips) collapse; Gas stays distinct
        regs.texturing.fog_mode.Assign(FogMode::Fog);
        regs.texturing.fog_flip.Assign(1);
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.CurrentFragmentShaderHash() == base_hash);

        // Border color enable flags for all 3 units
        regs.texturing.texture0.wrap_s.Assign(WrapMode::ClampToBorder);
        regs.texturing.texture0.wrap_t.Assign(WrapMode::ClampToBorder);
        regs.texturing.texture1.wrap_s.Assign(WrapMode::ClampToBorder);
        regs.texturing.texture2.wrap_t.Assign(WrapMode::ClampToBorder);
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.CurrentFragmentShaderHash() == base_hash);
        CHECK(cache.GetCompileMetrics().sync_library_compiles == compiles_before);

        // Gas remains structurally separate from None/Fog
        regs.texturing.fog_mode.Assign(FogMode::Gas);
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.CurrentFragmentShaderHash() != base_hash);

        // Border check is emitted ONLY for actually referenced textures (unit 0 here, not 1 or 2)
        Pica::RegsInternal tex0_only = make_base_regs();
        tex0_only.texturing.main_config.texture0_enable.Assign(1);
        tex0_only.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
        Pica::Shader::FSConfig tex0_cfg{tex0_only, true, true};
        Pica::Shader::Profile profile{};
        profile.has_custom_border_color = false;
        const std::string tex0_src = GenerateFragmentShader(tex0_cfg, MetalBlendConfig{}, profile);
        CHECK(tex0_src.find("tex_border_color[0]") != std::string::npos);
        CHECK(tex0_src.find("tex_border_color[1]") == std::string::npos);
        CHECK(tex0_src.find("tex_border_color[2]") == std::string::npos);
    }

    SECTION("Non-Copy LogicOps collapse 15 -> 1 while LogicOp::Copy stays separate without FB fetch") {
        Pica::RegsInternal regs = make_base_regs();
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
        cache.UseFragmentShader(regs, true, false);
        const u64 copy_hash = cache.CurrentFragmentShaderHash();

        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
        Pica::Shader::FSConfig fs_cfg{regs, true, true};
        MetalBlendConfig copy_blend{};
        copy_blend.alphablend_enable = 0;
        copy_blend.logic_op = LogicOp::Copy;
        copy_blend.Normalize();
        CHECK(GenerateFragmentShader(fs_cfg, copy_blend, profile).find("dst_color [[color(0)]]") ==
              std::string::npos);
        if (device.IsAppleSilicon()) {
            MetalBlendConfig non_copy_blend{};
            non_copy_blend.alphablend_enable = 0;
            non_copy_blend.logic_op = LogicOp::Xor;
            non_copy_blend.Normalize();
            CHECK(GenerateFragmentShader(fs_cfg, non_copy_blend, profile)
                      .find("dst_color [[color(0)]]") != std::string::npos);
        }

        regs.framebuffer.output_merger.logic_op.Assign(LogicOp::And);
        cache.UseFragmentShader(regs, true, false);
        const u64 non_copy_hash = cache.CurrentFragmentShaderHash();
        CHECK(non_copy_hash != copy_hash);
        const u64 compiles_before = cache.GetCompileMetrics().sync_library_compiles;

        for (const auto op : {LogicOp::Clear, LogicOp::And, LogicOp::AndReverse, LogicOp::Set,
                              LogicOp::CopyInverted, LogicOp::NoOp, LogicOp::Invert, LogicOp::Nand,
                              LogicOp::Or, LogicOp::Nor, LogicOp::Xor, LogicOp::Equiv,
                              LogicOp::AndInverted, LogicOp::OrReverse, LogicOp::OrInverted}) {
            regs.framebuffer.output_merger.logic_op.Assign(op);
            cache.UseFragmentShader(regs, true, false);
            CHECK(cache.CurrentFragmentShaderHash() == non_copy_hash);
        }
        CHECK(cache.GetCompileMetrics().sync_library_compiles == compiles_before);
    }
}

TEST_CASE("WP-B Metal FS dynamic uniforms pixel accuracy with single PSO",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using ColorFormat = Pica::FramebufferRegs::ColorFormat;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using FogMode = Pica::TexturingRegs::FogMode;
    using WrapMode = Pica::TexturingRegs::TextureConfig::WrapMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    constexpr u32 kDim = 32;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    NSString* vs_src = @R"(
#include <metal_stdlib>
using namespace metal;
struct VIn {
    float4 pos [[attribute(0)]];
    float4 color [[attribute(1)]];
    float4 uv [[attribute(2)]];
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
};
vertex VSOut vtx_main(VIn in [[stage_in]]) {
    VSOut out;
    out.position = in.pos;
    out.primary_color = in.color;
    out.texcoord0 = in.uv.xy;
    out.texcoord1 = in.uv.zw;
    out.texcoord2 = float2(0.0f);
    out.texcoord0_w = 1.0f;
    out.normquat = float4(0.0f, 0.0f, 0.0f, 1.0f);
    out.view = float3(0.0f, 0.0f, 1.0f);
    return out;
}
)";
    id<MTLLibrary> vs_lib = device.CompileShaderLibrary([vs_src UTF8String], "wpb_quad_vs");
    REQUIRE(vs_lib != nil);
    id<MTLFunction> vs_func = [vs_lib newFunctionWithName:@"vtx_main"];
    REQUIRE(vs_func != nil);

    struct QuadVert {
        float pos[4];
        float color[4];
        float uv[4];
    };
    MTLVertexDescriptor* vdesc = [MTLVertexDescriptor vertexDescriptor];
    vdesc.attributes[0].format = MTLVertexFormatFloat4;
    vdesc.attributes[0].offset = offsetof(QuadVert, pos);
    vdesc.attributes[0].bufferIndex = 0;
    vdesc.attributes[1].format = MTLVertexFormatFloat4;
    vdesc.attributes[1].offset = offsetof(QuadVert, color);
    vdesc.attributes[1].bufferIndex = 0;
    vdesc.attributes[2].format = MTLVertexFormatFloat4;
    vdesc.attributes[2].offset = offsetof(QuadVert, uv);
    vdesc.attributes[2].bufferIndex = 0;
    vdesc.layouts[0].stride = sizeof(QuadVert);

    auto make_quad = [](float z, const std::array<float, 4>& col, const std::array<float, 4>& uv_l,
                        const std::array<float, 4>& uv_r) {
        return std::array<QuadVert, 6>{{
            {{-1.0f, -1.0f, z, 1.0f}, {col[0], col[1], col[2], col[3]}, {uv_l[0], uv_l[1], uv_l[2], uv_l[3]}},
            {{1.0f, -1.0f, z, 1.0f}, {col[0], col[1], col[2], col[3]}, {uv_r[0], uv_r[1], uv_r[2], uv_r[3]}},
            {{-1.0f, 1.0f, z, 1.0f}, {col[0], col[1], col[2], col[3]}, {uv_l[0], uv_l[1], uv_l[2], uv_l[3]}},
            {{-1.0f, 1.0f, z, 1.0f}, {col[0], col[1], col[2], col[3]}, {uv_l[0], uv_l[1], uv_l[2], uv_l[3]}},
            {{1.0f, -1.0f, z, 1.0f}, {col[0], col[1], col[2], col[3]}, {uv_r[0], uv_r[1], uv_r[2], uv_r[3]}},
            {{1.0f, 1.0f, z, 1.0f}, {col[0], col[1], col[2], col[3]}, {uv_r[0], uv_r[1], uv_r[2], uv_r[3]}},
        }};
    };

    auto build_fs_pso = [&](const Pica::Shader::FSConfig& cfg, MetalBlendConfig blend) {
        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
        const std::string src = GenerateFragmentShader(cfg, blend, profile);
        id<MTLLibrary> lib =
            device.CompileShaderLibrary(ExtractFSUniformCheckShader(src), "wpb_pix_fs");
        REQUIRE(lib != nil);
        id<MTLFunction> fs_func = [lib newFunctionWithName:@"fragment_main"];
        REQUIRE(fs_func != nil);

        MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc.vertexFunction = vs_func;
        pdesc.fragmentFunction = fs_func;
        pdesc.vertexDescriptor = vdesc;
        pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pdesc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso = [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc
                                                                                            error:&err];
        INFO("PSO err: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);
        return pso;
    };

    auto read_px = [&](u32 x, u32 y) {
        std::array<u8, 4> px{};
        [rt getBytes:px.data() bytesPerRow:kDim * 4 fromRegion:MTLRegionMake2D(x, y, 1, 1) mipmapLevel:0];
        return px;
    };

    // 1x1 red texture for border-color verification
    MTLTextureDescriptor* t0_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    t0_desc.usage = MTLTextureUsageShaderRead;
    t0_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex0_red = [device.GetDevice() newTextureWithDescriptor:t0_desc];
    const std::array<u8, 4> red_texel{255, 0, 0, 255};
    [tex0_red replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:red_texel.data() bytesPerRow:4];

    MTLSamplerDescriptor* sdesc = [[MTLSamplerDescriptor alloc] init];
    sdesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.minFilter = MTLSamplerMinMagFilterNearest;
    sdesc.magFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> samp0 = [device.GetDevice() newSamplerStateWithDescriptor:sdesc];

    std::array<Common::Vec2f, 256> lut_lf{};
    lut_lf.fill(Common::Vec2f{1.0f, 0.0f});
    lut_lf[32] = Common::Vec2f{0.25f, 0.0f}; // Fog at depth 0.25 (flip=0)
    lut_lf[96] = Common::Vec2f{0.75f, 0.0f}; // Fog at depth 0.25 (flip=1)
    id<MTLBuffer> lf_buf = [device.GetDevice() newBufferWithBytes:lut_lf.data()
                                                           length:lut_lf.size() * sizeof(Common::Vec2f)
                                                          options:MTLResourceStorageModeShared];

    std::array<Common::Vec4f, 256> lut_rgba{};
    lut_rgba[1] = Common::Vec4f{0.0f, 1.0f, 0.0f, 1.0f};  // Green at width=3, offset0=0, u=0.5 -> li=1
    lut_rgba[12] = Common::Vec4f{0.0f, 0.0f, 1.0f, 1.0f}; // Blue at width=5, offset0=10, u=0.5 -> li=12
    std::array<Common::Vec2f, 256> lut_rg{};
    lut_rg.fill(Common::Vec2f{0.5f, 0.0f});
    id<MTLBuffer> rg_buf = [device.GetDevice() newBufferWithBytes:lut_rg.data()
                                                           length:lut_rg.size() * sizeof(Common::Vec2f)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> rgba_buf = [device.GetDevice() newBufferWithBytes:lut_rgba.data()
                                                             length:lut_rgba.size() * sizeof(Common::Vec4f)
                                                            options:MTLResourceStorageModeShared];

    auto run_single_draw = [&](id<MTLRenderPipelineState> pso, const std::array<QuadVert, 6>& quad,
                               const FSUniformData& fs_u, const MetalFSDynamicUniforms& fs_dyn,
                               MTLClearColor clear_col = MTLClearColorMake(0, 0, 0, 0)) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = clear_col;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)rt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
        [enc setFragmentBytes:&fs_u length:sizeof(fs_u) atIndex:0];
        [enc setFragmentBuffer:lf_buf offset:0 atIndex:1];
        [enc setFragmentBuffer:rg_buf offset:0 atIndex:2];
        [enc setFragmentBuffer:rgba_buf offset:0 atIndex:3];
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        for (u32 i = 0; i < 3; ++i) {
            [enc setFragmentTexture:tex0_red atIndex:i];
            [enc setFragmentSamplerState:samp0 atIndex:i];
        }
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();
    };

    SECTION("Single PSO handles Alpha-Test, Scissor, Color Truncation, Fog, Border Mask") {
        // One canonical discarding normalized FS with Fog enabled & Primary+Border+Fog path
        Pica::RegsInternal pso_regs{};
        pso_regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
        pso_regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::GreaterThan);
        pso_regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Include);
        pso_regs.lighting.disable.Assign(1);
        pso_regs.texturing.fog_mode.Assign(FogMode::Fog);
        pso_regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        pso_regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
        Pica::Shader::FSConfig canonical_cfg{pso_regs, false, true};
        MetalBlendConfig std_blend{};
        std_blend.has_color_attachment = 1;
        std_blend.has_depth_attachment = 0;
        id<MTLRenderPipelineState> single_pso = build_fs_pso(canonical_cfg, std_blend);

        FSUniformData fs_u{};
        fs_u.depth_scale = -1.0f;
        fs_u.depth_offset = 0.0f;
        fs_u.scissor_x1 = 8;
        fs_u.scissor_y1 = 8;
        fs_u.scissor_x2 = 24;
        fs_u.scissor_y2 = 24;
        fs_u.alphatest_ref = 128;
        fs_u.fog_lut_offset = 0;
        fs_u.fog_color = {0.0f, 0.0f, 1.0f};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }

        const auto base_quad =
            make_quad(0.25f, {1.0f, 0.0f, 0.0f, 128.0f / 255.0f}, {0.f, 0.f, 0.f, 0.f}, {1.f, 1.f, 0.f, 0.f});

        // 1. Alpha-test functions with alpha == 128 and ref == 128
        struct AlphaExpect {
            CompareFunc fn;
            bool pass;
        };
        const std::array<AlphaExpect, 8> alpha_cases{{
            {CompareFunc::Never, false},
            {CompareFunc::Always, true},
            {CompareFunc::Equal, true},
            {CompareFunc::NotEqual, false},
            {CompareFunc::LessThan, false},
            {CompareFunc::LessThanOrEqual, true},
            {CompareFunc::GreaterThan, false},
            {CompareFunc::GreaterThanOrEqual, true},
        }};
        for (const auto& tc : alpha_cases) {
            Pica::RegsInternal r{};
            r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA8);
            r.framebuffer.output_merger.alpha_test.enable.Assign(1);
            r.framebuffer.output_merger.alpha_test.func.Assign(tc.fn);
            r.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
            const auto fs_dyn = BuildFSDynamicUniforms(r, true, false, true);
            run_single_draw(single_pso, base_quad, fs_u, fs_dyn);
            const auto px = read_px(16, 16);
            CHECK(px[0] == (tc.pass ? 255 : 0));
        }

        // 2. Scissor Exclude stays shader-side; Include is handled by the hardware scissor rect,
        //    so the dynamic uniform must force the shader check off for Include.
        {
            Pica::RegsInternal r{};
            r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA8);
            r.framebuffer.output_merger.alpha_test.enable.Assign(0);
            r.rasterizer.scissor_test.mode.Assign(ScissorMode::Include);
            const auto dyn_include = BuildFSDynamicUniforms(r, true, false, true);
            CHECK(dyn_include.scissor_test_mode ==
                  static_cast<u32>(ScissorMode::Disabled));
            run_single_draw(single_pso, base_quad, fs_u, dyn_include);
            CHECK(read_px(16, 16)[0] == 255); // Inside kept
            CHECK(read_px(2, 2)[0] == 255);   // No shader discard (hardware scissor handles it)

            r.rasterizer.scissor_test.mode.Assign(ScissorMode::Exclude);
            run_single_draw(single_pso, base_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            CHECK(read_px(16, 16)[0] == 0);   // Inside discarded
            CHECK(read_px(2, 2)[0] == 255);   // Outside kept

            r.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
            run_single_draw(single_pso, base_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            CHECK(read_px(16, 16)[0] == 255);
            CHECK(read_px(2, 2)[0] == 255);
        }

        // 3. Color Truncation (RGBA8 vs RGB565 vs RGBA4) using the same single PSO
        {
            const auto trunc_quad = make_quad(
                0.25f, {42.0f / 255.0f, 126.0f / 255.0f, 195.0f / 255.0f, 149.0f / 255.0f},
                {0.f, 0.f, 0.f, 0.f}, {1.f, 1.f, 0.f, 0.f});
            Pica::RegsInternal r{};
            r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA8);
            run_single_draw(single_pso, trunc_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            CHECK(read_px(16, 16) == std::array<u8, 4>{42, 126, 195, 149});

            r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGB565);
            run_single_draw(single_pso, trunc_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            CHECK(read_px(16, 16) == std::array<u8, 4>{41, 125, 198, 149});

            r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA4);
            r.framebuffer.output_merger.alphablend_enable.Assign(0);
            run_single_draw(single_pso, trunc_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            CHECK(read_px(16, 16) == std::array<u8, 4>{34, 119, 204, 153});
        }

        // 4. Fog None vs Fog (flip=0 vs flip=1) using the same single PSO
        {
            Pica::RegsInternal r{};
            r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA8);
            r.texturing.fog_mode.Assign(FogMode::None);
            run_single_draw(single_pso, base_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            CHECK(read_px(16, 16) == std::array<u8, 4>{255, 0, 0, 128});

            r.texturing.fog_mode.Assign(FogMode::Fog);
            r.texturing.fog_flip.Assign(0);
            run_single_draw(single_pso, base_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            auto p_fog0 = read_px(16, 16);
            CHECK(p_fog0[0] == 64);
            CHECK(p_fog0[2] == 191);

            r.texturing.fog_flip.Assign(1);
            run_single_draw(single_pso, base_quad, fs_u, BuildFSDynamicUniforms(r, true, false, true));
            auto p_fog1 = read_px(16, 16);
            CHECK(p_fog1[0] == 191);
            CHECK(p_fog1[2] == 64);
        }

        // 5. Texture border enable mask (wrap_s / wrap_t) + ProcTex lut_width / lut_offset0
        {
            Pica::RegsInternal tex_pso_regs{};
            tex_pso_regs.lighting.disable.Assign(1);
            tex_pso_regs.texturing.main_config.texture0_enable.Assign(1);
            tex_pso_regs.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
            tex_pso_regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture0);
            for (auto* st : {&tex_pso_regs.texturing.tev_stage1, &tex_pso_regs.texturing.tev_stage2,
                             &tex_pso_regs.texturing.tev_stage3, &tex_pso_regs.texturing.tev_stage4,
                             &tex_pso_regs.texturing.tev_stage5}) {
                st->color_source1.Assign(TevSource::Previous);
                st->alpha_source1.Assign(TevSource::Previous);
            }
            id<MTLRenderPipelineState> tex_pso =
                build_fs_pso(Pica::Shader::FSConfig{tex_pso_regs, false, true}, std_blend);

            fs_u.tex_border_color[0] = {0.0f, 1.0f, 0.0f, 1.0f}; // Border color = green
            const auto uv_s_oob =
                make_quad(0.f, {1, 1, 1, 1}, {1.5f, 0.5f, 0.f, 0.f}, {1.5f, 0.5f, 0.f, 0.f});
            const auto uv_t_oob =
                make_quad(0.f, {1, 1, 1, 1}, {0.5f, 1.5f, 0.f, 0.f}, {0.5f, 1.5f, 0.f, 0.f});

            Pica::RegsInternal r{};
            r.texturing.texture0.wrap_s.Assign(WrapMode::ClampToEdge);
            r.texturing.texture0.wrap_t.Assign(WrapMode::ClampToEdge);
            run_single_draw(tex_pso, uv_s_oob, fs_u, BuildFSDynamicUniforms(r, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{255, 0, 0, 255}); // ClampToEdge S
            run_single_draw(tex_pso, uv_t_oob, fs_u, BuildFSDynamicUniforms(r, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{255, 0, 0, 255}); // ClampToEdge T

            r.texturing.texture0.wrap_s.Assign(WrapMode::ClampToBorder);
            run_single_draw(tex_pso, uv_s_oob, fs_u, BuildFSDynamicUniforms(r, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{0, 255, 0, 255}); // u=1.5 -> border green
            run_single_draw(tex_pso, uv_t_oob, fs_u, BuildFSDynamicUniforms(r, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{255, 0, 0, 255}); // v=1.5 -> still red

            r.texturing.texture0.wrap_s.Assign(WrapMode::ClampToEdge);
            r.texturing.texture0.wrap_t.Assign(WrapMode::ClampToBorder);
            run_single_draw(tex_pso, uv_s_oob, fs_u, BuildFSDynamicUniforms(r, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{255, 0, 0, 255}); // u=1.5 -> red
            run_single_draw(tex_pso, uv_t_oob, fs_u, BuildFSDynamicUniforms(r, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{0, 255, 0, 255}); // v=1.5 -> border green

            // ProcTex lut_width + lut_offset0 dynamic change with ONE PSO
            Pica::RegsInternal pt_pso_regs{};
            pt_pso_regs.lighting.disable.Assign(1);
            pt_pso_regs.texturing.main_config.texture3_enable.Assign(1);
            pt_pso_regs.texturing.proctex.color_combiner.Assign(
                Pica::TexturingRegs::ProcTexCombiner::U);
            pt_pso_regs.texturing.proctex_lut.filter.Assign(
                Pica::TexturingRegs::ProcTexFilter::Nearest);
            pt_pso_regs.texturing.tev_stage0.color_source1.Assign(TevSource::Texture3);
            pt_pso_regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture3);
            for (auto* st : {&pt_pso_regs.texturing.tev_stage1, &pt_pso_regs.texturing.tev_stage2,
                             &pt_pso_regs.texturing.tev_stage3, &pt_pso_regs.texturing.tev_stage4,
                             &pt_pso_regs.texturing.tev_stage5}) {
                st->color_source1.Assign(TevSource::Previous);
                st->alpha_source1.Assign(TevSource::Previous);
            }
            id<MTLRenderPipelineState> pt_pso =
                build_fs_pso(Pica::Shader::FSConfig{pt_pso_regs, false, false}, std_blend);

            const auto pt_quad = make_quad(0.f, {1, 1, 1, 1}, {0.5f, 0.5f, 0.f, 0.f}, {0.5f, 0.5f, 0.f, 0.f});
            pt_pso_regs.texturing.proctex_lut.width.Assign(3);
            pt_pso_regs.texturing.proctex_lut_offset.level0.Assign(0);
            run_single_draw(pt_pso, pt_quad, fs_u,
                            BuildFSDynamicUniforms(pt_pso_regs, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{0, 255, 0, 255});

            pt_pso_regs.texturing.proctex_lut.width.Assign(5);
            pt_pso_regs.texturing.proctex_lut_offset.level0.Assign(10);
            run_single_draw(pt_pso, pt_quad, fs_u,
                            BuildFSDynamicUniforms(pt_pso_regs, true, false, false));
            CHECK(read_px(16, 16) == std::array<u8, 4>{0, 0, 255, 255});
        }
    }

    SECTION("Single normalized non-Copy LogicOp PSO handles Xor, And, Or, Invert via FB fetch") {
        if (!device.IsAppleSilicon()) {
            SKIP("Apple Silicon Framebuffer Fetch required for single-pass LogicOp verification");
        }
        Pica::RegsInternal logic_regs{};
        logic_regs.lighting.disable.Assign(1);
        logic_regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        logic_regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Xor);
        logic_regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        logic_regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);

        MetalBlendConfig logic_blend{};
        logic_blend.alphablend_enable = 0;
        logic_blend.has_color_attachment = 1;
        logic_blend.has_depth_attachment = 0;
        logic_blend.logic_op = LogicOp::Xor;
        logic_blend.Normalize();
        CHECK(logic_blend.logic_op == LogicOp::And);

        id<MTLRenderPipelineState> logic_pso =
            build_fs_pso(Pica::Shader::FSConfig{logic_regs, false, false}, logic_blend);

        FSUniformData fs_u{};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        // Clear dst = (0xC0, 0xAA, 0x55, 0xFF), draw src = (0x30, 0x55, 0xFF, 0xFF)
        const MTLClearColor dst_clear =
            MTLClearColorMake(0xC0 / 255.0, 0xAA / 255.0, 0x55 / 255.0, 1.0);
        const auto src_quad =
            make_quad(0.0f, {0x30 / 255.0f, 0x55 / 255.0f, 1.0f, 1.0f}, {0, 0, 0, 0}, {1, 1, 0, 0});

        logic_regs.framebuffer.output_merger.logic_op.Assign(LogicOp::And);
        run_single_draw(logic_pso, src_quad, fs_u, BuildFSDynamicUniforms(logic_regs, true, false, false),
                        dst_clear);
        CHECK(read_px(16, 16) == std::array<u8, 4>{0x00, 0x00, 0x55, 0xFF});

        logic_regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Or);
        run_single_draw(logic_pso, src_quad, fs_u, BuildFSDynamicUniforms(logic_regs, true, false, false),
                        dst_clear);
        CHECK(read_px(16, 16) == std::array<u8, 4>{0xF0, 0xFF, 0xFF, 0xFF});

        logic_regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Xor);
        run_single_draw(logic_pso, src_quad, fs_u, BuildFSDynamicUniforms(logic_regs, true, false, false),
                        dst_clear);
        CHECK(read_px(16, 16) == std::array<u8, 4>{0xF0, 0xFF, 0xAA, 0x00});

        logic_regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Invert);
        run_single_draw(logic_pso, src_quad, fs_u, BuildFSDynamicUniforms(logic_regs, true, false, false),
                        dst_clear);
        CHECK(read_px(16, 16) == std::array<u8, 4>{0x3F, 0x55, 0xAA, 0x00});
    }
}

TEST_CASE("Metal PipelineCache .mtlc v5 reload and stale version invalidation",
          "[video_core][metal]") {
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_mtlc_v5_test";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);

    struct EnvGuard {
        std::string old_dir;
        bool old_hw;
        bool old_disk;
        bool old_async;
        fs::path dir;
        ~EnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(),
            temp_dir};

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);

    constexpr u64 kTitleId = 0x0004000000BEEF05ULL;
    const fs::path pipe_dir = temp_dir / "metal/pipeline";
    const fs::path mtlc_path = pipe_dir / "0004000000BEEF05.mtlc";
    const fs::path metallib_path = pipe_dir / "0004000000BEEF05.metallib";

    // 1. Seed a stale v5 header + all binary archive shard variants -> LoadCache must remove all 6 files.
    {
        fs::create_directories(pipe_dir, ec);
        FileUtil::IOFile f{mtlc_path.string(), "wb"};
        REQUIRE(f.IsOpen());
        const u32 stale_header[18] = {0x4C544D41u, 5u, 0};
        f.WriteBytes(stale_header, sizeof(stale_header));
        f.Close();

        const std::array<fs::path, 5> shard_paths{
            metallib_path,
            pipe_dir / "0004000000BEEF05.part1.metallib",
            pipe_dir / "0004000000BEEF05.mesh.metallib",
            pipe_dir / "0004000000BEEF05.mesh.part1.metallib",
            pipe_dir / "0004000000BEEF05.tmp.metallib",
        };
        for (const auto& sp : shard_paths) {
            FileUtil::CreateEmptyFile(sp.string());
            REQUIRE(fs::exists(sp));
        }

        Metal::PipelineCache cache(device, scheduler);
        std::atomic_bool stop{false};
        cache.LoadCache(kTitleId, stop, {});
        CHECK_FALSE(cache.WasArchiveLoadedFromDisk());
        CHECK_FALSE(fs::exists(mtlc_path));
        for (const auto& sp : shard_paths) {
            CHECK_FALSE(fs::exists(sp));
        }
    }

    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:16
                                                          height:16
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget;
    rt_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    Metal::RenderPassKey rp_key{};
    rp_key.color.texture = (__bridge void*)rt;

    Pica::RegsInternal regs_save{};
    regs_save.lighting.disable.Assign(1);
    regs_save.framebuffer.output_merger.alpha_test.enable.Assign(1);
    regs_save.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Equal);
    regs_save.rasterizer.scissor_test.mode.Assign(ScissorMode::Exclude);
    regs_save.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs_save.framebuffer.output_merger.logic_op.Assign(LogicOp::Xor);
    regs_save.texturing.fog_mode.Assign(FogMode::None);
    regs_save.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
    regs_save.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
    for (auto* st : {&regs_save.texturing.tev_stage1, &regs_save.texturing.tev_stage2,
                     &regs_save.texturing.tev_stage3, &regs_save.texturing.tev_stage4,
                     &regs_save.texturing.tev_stage5}) {
        st->color_source1.Assign(TevSource::Previous);
        st->alpha_source1.Assign(TevSource::Previous);
    }

    Metal::PipelineInfo pinfo{};
    pinfo.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    pinfo.attachments.sample_count = 1;
    pinfo.is_hw_vs = false;
    pinfo.blending.alphablend_enable = false;
    pinfo.blending.logic_op = LogicOp::Xor;
    pinfo.blending.shader_blend_or_logic_op = true;
    Metal::DynamicState dyn{};

    // 2. Save v8 entry to disk.
    Settings::values.metal_async_shader_compilation.SetValue(false);
    {
        Metal::PipelineCache cache(device, scheduler);
        std::atomic_bool stop{false};
        cache.LoadCache(kTitleId, stop, {});
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        cache.UseTrivialVertexShader();
        cache.UseFragmentShader(regs_save, true, false);
        CHECK(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, true));
        scheduler.EndEncoding();
        scheduler.Finish();
    }

    REQUIRE(fs::exists(mtlc_path));
    {
        FileUtil::IOFile verify_f{mtlc_path.string(), "rb"};
        REQUIRE(verify_f.IsOpen());
        u32 magic = 0;
        u32 version = 0;
        verify_f.ReadBytes(&magic, sizeof(magic));
        verify_f.ReadBytes(&version, sizeof(version));
        CHECK(magic == 0x4C544D41u);
        CHECK(version == 10u);
    }

    // 3. Reload .mtlc v8 with distinct raw dynamic state -> must prewarm & bind with 0 compiles.
    Pica::RegsInternal regs_reload = regs_save;
    regs_reload.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::NotEqual);
    regs_reload.rasterizer.scissor_test.mode.Assign(ScissorMode::Include);
    regs_reload.framebuffer.output_merger.logic_op.Assign(LogicOp::Or);
    regs_reload.texturing.fog_mode.Assign(FogMode::Fog);
    regs_reload.texturing.fog_flip.Assign(1);
    pinfo.blending.logic_op = LogicOp::Or;

    Settings::values.metal_async_shader_compilation.SetValue(true);
    {
        Metal::PipelineCache reloaded(device, scheduler);
        std::atomic_bool stop{false};
        reloaded.LoadCache(kTitleId, stop, {});
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        reloaded.UseTrivialVertexShader();
        reloaded.UseFragmentShader(regs_reload, true, false);
        CHECK(reloaded.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
        const auto m = reloaded.GetCompileMetrics();
        CHECK(m.sync_library_compiles == 0);
        CHECK(m.sync_pipeline_compiles == 0);
        CHECK(m.async_library_compiles == 0);
        CHECK(m.async_pipeline_compiles == 0);
        scheduler.EndEncoding();
        scheduler.Finish();
    }
}

TEST_CASE("Metal PipelineCache orphan shards, corrupt body, and SwitchCache hygiene",
          "[video_core][metal]") {
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    Metal::Scheduler scheduler{device};

    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_cache_hygiene_test";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);

    struct EnvGuard {
        std::string old_dir;
        bool old_hw;
        bool old_disk;
        bool old_async;
        fs::path dir;
        ~EnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(),
            temp_dir};

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(false);

    const fs::path pipe_dir = temp_dir / "metal/pipeline";

    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:16
                                                          height:16
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget;
    rt_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = rt;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    Metal::RenderPassKey rp_key{};
    rp_key.color.texture = (__bridge void*)rt;

    Pica::RegsInternal regs{};
    regs.lighting.disable.Assign(1);
    regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
    regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Equal);
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Exclude);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Xor);
    regs.texturing.fog_mode.Assign(FogMode::None);
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
    for (auto* st : {&regs.texturing.tev_stage1, &regs.texturing.tev_stage2,
                     &regs.texturing.tev_stage3, &regs.texturing.tev_stage4,
                     &regs.texturing.tev_stage5}) {
        st->color_source1.Assign(TevSource::Previous);
        st->alpha_source1.Assign(TevSource::Previous);
    }

    Metal::PipelineInfo pinfo{};
    pinfo.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    pinfo.attachments.sample_count = 1;
    pinfo.is_hw_vs = false;
    pinfo.blending.alphablend_enable = false;
    pinfo.blending.logic_op = LogicOp::Xor;
    pinfo.blending.shader_blend_or_logic_op = true;
    Metal::DynamicState dyn{};

    auto bind_and_save = [&](Metal::PipelineCache& cache) {
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        cache.UseTrivialVertexShader();
        cache.UseFragmentShader(regs, true, false);
        CHECK(cache.BindPipeline((__bridge void*)enc, pinfo, dyn, true));
        scheduler.EndEncoding();
        scheduler.Finish();
        cache.SaveArchive();
    };

    auto seed_valid_cache = [&](u64 title_id) {
        Metal::PipelineCache cache(device, scheduler);
        std::atomic_bool stop{false};
        cache.LoadCache(title_id, stop, {});
        bind_and_save(cache);
    };

    // Case 2: Orphaned shards without .mtlc must be deleted and never loaded.
    {
        constexpr u64 kOrphanTitle = 0x0004000000BEEF11ULL;
        const fs::path mtlc = pipe_dir / "0004000000BEEF11.mtlc";
        const fs::path metallib =
            pipe_dir / (device.SupportsMetal4() ? "0004000000BEEF11.mtl4archive"
                                                : "0004000000BEEF11.metallib");
        const fs::path mesh_part1 = pipe_dir / "0004000000BEEF11.mesh.part1.metallib";

        seed_valid_cache(kOrphanTitle);
        REQUIRE(fs::exists(mtlc));
        REQUIRE(fs::exists(metallib));
        FileUtil::CreateEmptyFile(mesh_part1.string());
        REQUIRE(fs::exists(mesh_part1));

        // Leave a genuinely valid .metallib + .mesh.part1.metallib orphaned without .mtlc.
        REQUIRE(fs::remove(mtlc, ec));

        Metal::PipelineCache cache(device, scheduler);
        std::atomic_bool stop{false};
        cache.LoadCache(kOrphanTitle, stop, {});
        CHECK_FALSE(cache.WasArchiveLoadedFromDisk());
        CHECK_FALSE(fs::exists(metallib));
        CHECK_FALSE(fs::exists(mesh_part1));
    }

    // Case 3: Corrupt/truncated .mtlc body after valid v5 header must invalidate, clean shards,
    // and recover cleanly when subsequent SaveEntry() writes fresh v5 entries.
    {
        constexpr u64 kCorruptTitle = 0x0004000000BEEF12ULL;
        const fs::path mtlc = pipe_dir / "0004000000BEEF12.mtlc";
        const fs::path metallib =
            pipe_dir / (device.SupportsMetal4() ? "0004000000BEEF12.mtl4archive"
                                                : "0004000000BEEF12.metallib");

        seed_valid_cache(kCorruptTitle);
        REQUIRE(fs::exists(mtlc));
        REQUIRE(fs::exists(metallib));

        // Append a truncated FS entry tail (type_raw = 2, partial 2 bytes of reg_count).
        {
            FileUtil::IOFile f{mtlc.string(), "ab"};
            REQUIRE(f.IsOpen());
            const u32 trunc_type = 2u;
            const u16 trunc_bytes = 0x1234u;
            f.WriteBytes(&trunc_type, sizeof(trunc_type));
            f.WriteBytes(&trunc_bytes, sizeof(trunc_bytes));
            f.Close();
        }

        Metal::PipelineCache cache(device, scheduler);
        std::atomic_bool stop{false};
        cache.LoadCache(kCorruptTitle, stop, {});
        CHECK_FALSE(cache.WasArchiveLoadedFromDisk());
        CHECK_FALSE(fs::exists(mtlc));
        CHECK_FALSE(fs::exists(metallib));

        // Trigger fresh SaveEntry() writes on the invalidated cache, then verify clean v5 reload.
        bind_and_save(cache);
        REQUIRE(fs::exists(mtlc));
        REQUIRE(fs::exists(metallib));

        Metal::PipelineCache reloaded(device, scheduler);
        reloaded.LoadCache(kCorruptTitle, stop, {});
        CHECK(reloaded.WasArchiveLoadedFromDisk());
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        reloaded.UseTrivialVertexShader();
        reloaded.UseFragmentShader(regs, true, false);
        CHECK(reloaded.BindPipeline((__bridge void*)enc, pinfo, dyn, false));
        const auto m = reloaded.GetCompileMetrics();
        CHECK(m.sync_library_compiles == 0);
        CHECK(m.sync_pipeline_compiles == 0);
        scheduler.EndEncoding();
        scheduler.Finish();
    }

    // Case 4: SwitchCache(0) hits LoadCache early-return -> must clear loaded binary archive state.
    {
        constexpr u64 kSwitchTitle = 0x0004000000BEEF13ULL;
        seed_valid_cache(kSwitchTitle);

        Metal::PipelineCache cache(device, scheduler);
        std::atomic_bool stop{false};
        cache.LoadCache(kSwitchTitle, stop, {});
        REQUIRE(cache.WasArchiveLoadedFromDisk());

        cache.SwitchCache(0, {});
        CHECK_FALSE(cache.WasArchiveLoadedFromDisk());
    }
}

TEST_CASE("WP-C Metal PicaUberFS pixel-accurate differential test", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using ColorFormat = Pica::FramebufferRegs::ColorFormat;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using FogMode = Pica::TexturingRegs::FogMode;
    using WrapMode = Pica::TexturingRegs::TextureConfig::WrapMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;
    using TevColorModifier = Pica::TexturingRegs::TevStageConfig::ColorModifier;
    using TevAlphaModifier = Pica::TexturingRegs::TevStageConfig::AlphaModifier;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using ProcTexCombiner = Pica::TexturingRegs::ProcTexCombiner;
    using ProcTexFilter = Pica::TexturingRegs::ProcTexFilter;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for WP-C UberFS test");
    }
    Metal::Scheduler scheduler{device};

    // Compile PicaUberFS once and verify MetalUberFSUniforms MSL layout + all 6 entry points.
    const std::string uber_src = GenerateUberFragmentShader() +
                                 R"(
static_assert(sizeof(MetalUberFSUniforms) == 288, "MetalUberFSUniforms MSL size mismatch");
static_assert(sizeof(MetalFSDynamicUniforms) == 96, "MetalFSDynamicUniforms MSL size mismatch");
)";
    id<MTLLibrary> uber_lib = device.CompileShaderLibrary(uber_src.c_str(), "wpc_uber_fs");
    REQUIRE(uber_lib != nil);

    std::array<id<MTLFunction>, 6> uber_funcs{};
    const std::array<NSString*, 6> kUberEntryNames{
        @"uber_fs_2d_color_depth",
        @"uber_fs_2d_color",
        @"uber_fs_2d_depth",
        @"uber_fs_cube_color_depth",
        @"uber_fs_cube_color",
        @"uber_fs_cube_depth",
    };
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    for (std::size_t i = 0; i < kUberEntryNames.size(); ++i) {
        uber_funcs[i] =
            device.SpecializeFunction(uber_lib, [kUberEntryNames[i] UTF8String], fc_fp16);
        REQUIRE(uber_funcs[i] != nil);
    }

    NSString* vs_src = @R"(
#include <metal_stdlib>
using namespace metal;
struct VIn {
    float4 pos [[attribute(0)]];
    float4 color [[attribute(1)]];
    float4 uv01 [[attribute(2)]];
    float4 uv2w [[attribute(3)]];
    float4 normquat [[attribute(4)]];
    float4 view [[attribute(5)]];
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
};
vertex VSOut vtx_main(VIn in [[stage_in]]) {
    VSOut out;
    out.position = in.pos;
    out.primary_color = in.color;
    out.texcoord0 = in.uv01.xy;
    out.texcoord1 = in.uv01.zw;
    out.texcoord2 = in.uv2w.xy;
    out.texcoord0_w = in.uv2w.z;
    out.normquat = in.normquat;
    out.view = in.view.xyz;
    return out;
}
struct ProbeIn {
    float4 pos [[attribute(0)]];
};
vertex VSOut probe_vtx(ProbeIn in [[stage_in]]) {
    VSOut out;
    out.position = in.pos;
    out.primary_color = float4(0.0f, 1.0f, 0.0f, 1.0f);
    out.texcoord0 = float2(0.0f);
    out.texcoord1 = float2(0.0f);
    out.texcoord2 = float2(0.0f);
    out.texcoord0_w = 1.0f;
    out.normquat = float4(0.0f, 0.0f, 0.0f, 1.0f);
    out.view = float3(0.0f, 0.0f, 1.0f);
    return out;
}
fragment float4 probe_frag(VSOut in [[stage_in]]) {
    return float4(0.0f, 1.0f, 0.0f, 1.0f);
}
)";
    id<MTLLibrary> aux_lib = device.CompileShaderLibrary([vs_src UTF8String], "wpc_aux");
    REQUIRE(aux_lib != nil);
    id<MTLFunction> vs_func = [aux_lib newFunctionWithName:@"vtx_main"];
    id<MTLFunction> probe_vs_func = [aux_lib newFunctionWithName:@"probe_vtx"];
    id<MTLFunction> probe_fs_func = [aux_lib newFunctionWithName:@"probe_frag"];
    REQUIRE(vs_func != nil);
    REQUIRE(probe_vs_func != nil);
    REQUIRE(probe_fs_func != nil);

    struct QuadVert {
        float pos[4];
        float col[4];
        float uv01[4];
        float uv2w[4];
        float normquat[4];
        float view[4];
    };
    MTLVertexDescriptor* vdesc = [MTLVertexDescriptor vertexDescriptor];
    const std::array<std::size_t, 6> offsets{
        offsetof(QuadVert, pos),  offsetof(QuadVert, col),      offsetof(QuadVert, uv01),
        offsetof(QuadVert, uv2w), offsetof(QuadVert, normquat), offsetof(QuadVert, view),
    };
    for (u32 i = 0; i < 6; ++i) {
        vdesc.attributes[i].format = MTLVertexFormatFloat4;
        vdesc.attributes[i].offset = offsets[i];
        vdesc.attributes[i].bufferIndex = 0;
    }
    vdesc.layouts[0].stride = sizeof(QuadVert);

    constexpr u32 kDim = 32;
    auto make_rt = [&](MTLPixelFormat fmt, MTLStorageMode storage) {
        MTLTextureDescriptor* d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        d.storageMode = storage;
        return [device.GetDevice() newTextureWithDescriptor:d];
    };
    id<MTLTexture> rt_spec = make_rt(MTLPixelFormatRGBA8Unorm, MTLStorageModeShared);
    id<MTLTexture> rt_uber = make_rt(MTLPixelFormatRGBA8Unorm, MTLStorageModeShared);
    id<MTLTexture> depth_spec = make_rt(MTLPixelFormatDepth32Float, MTLStorageModePrivate);
    id<MTLTexture> depth_uber = make_rt(MTLPixelFormatDepth32Float, MTLStorageModePrivate);

    // 2D Textures (tex0, tex1, tex2) + Cube Texture (tex0_cube) + R32Uint dummy shadow textures
    auto make_2d_tex = [&](const std::array<u8, 16>& rgba_2x2) {
        MTLTextureDescriptor* d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:2
                                                              height:2
                                                           mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;
        id<MTLTexture> t = [device.GetDevice() newTextureWithDescriptor:d];
        [t replaceRegion:MTLRegionMake2D(0, 0, 2, 2)
             mipmapLevel:0
               withBytes:rgba_2x2.data()
             bytesPerRow:8];
        return t;
    };
    id<MTLTexture> tex0 = make_2d_tex({220, 40, 20, 255, 60, 190, 90, 200, 30, 80, 240, 180, 240, 210, 50, 220});
    id<MTLTexture> tex1 = make_2d_tex({128, 255, 64, 240, 255, 100, 50, 160, 40, 200, 255, 210, 200, 40, 180, 255});
    id<MTLTexture> tex2 = make_2d_tex({90, 180, 240, 255, 250, 140, 30, 128, 160, 50, 210, 255, 60, 220, 100, 200});

    MTLTextureDescriptor* cube_desc =
        [MTLTextureDescriptor textureCubeDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                              size:1
                                                         mipmapped:NO];
    cube_desc.usage = MTLTextureUsageShaderRead;
    cube_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex0_cube = [device.GetDevice() newTextureWithDescriptor:cube_desc];
    const std::array<std::array<u8, 4>, 6> cube_faces{{
        {240, 20, 20, 255},   // +X
        {20, 240, 20, 255},   // -X
        {20, 20, 240, 255},   // +Y
        {240, 240, 20, 255},  // -Y
        {20, 240, 240, 255},  // +Z
        {240, 20, 240, 255},  // -Z
    }};
    for (u32 face = 0; face < 6; ++face) {
        [tex0_cube replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                     mipmapLevel:0
                           slice:face
                       withBytes:cube_faces[face].data()
                     bytesPerRow:4
                   bytesPerImage:4];
    }

    MTLTextureDescriptor* sh_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    sh_desc.usage = MTLTextureUsageShaderRead;
    sh_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> dummy_shadow = [device.GetDevice() newTextureWithDescriptor:sh_desc];
    const u32 zero_u32 = 0;
    [dummy_shadow replaceRegion:MTLRegionMake2D(0, 0, 1, 1) mipmapLevel:0 withBytes:&zero_u32 bytesPerRow:4];

    MTLSamplerDescriptor* sdesc = [[MTLSamplerDescriptor alloc] init];
    sdesc.sAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.tAddressMode = MTLSamplerAddressModeClampToEdge;
    sdesc.minFilter = MTLSamplerMinMagFilterNearest;
    sdesc.magFilter = MTLSamplerMinMagFilterNearest;
    id<MTLSamplerState> samp = [device.GetDevice() newSamplerStateWithDescriptor:sdesc];

    // Non-trivial LUTs covering Fog (index 0..127), Lighting D0..FR (0..255), ProcTex
    std::array<Common::Vec2f, 256> lut_lf{};
    for (u32 i = 0; i < 256; ++i) {
        const float v = static_cast<float>(i) / 255.0f;
        lut_lf[i] = Common::Vec2f{0.15f + 0.7f * v, 0.002f};
    }
    std::array<Common::Vec2f, 256> lut_rg{};
    for (u32 i = 0; i < 256; ++i) {
        const float v = static_cast<float>((i * 17) & 0xFF) / 255.0f;
        lut_rg[i] = Common::Vec2f{v, 0.0f};
    }
    std::array<Common::Vec4f, 256> lut_rgba{};
    for (u32 i = 0; i < 256; ++i) {
        const float t = static_cast<float>(i) / 255.0f;
        lut_rgba[i] = Common::Vec4f{t, 1.0f - 0.5f * t, 0.25f + 0.5f * t, 0.6f + 0.4f * t};
    }
    id<MTLBuffer> lf_buf = [device.GetDevice() newBufferWithBytes:lut_lf.data()
                                                           length:lut_lf.size() * sizeof(Common::Vec2f)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> rg_buf = [device.GetDevice() newBufferWithBytes:lut_rg.data()
                                                           length:lut_rg.size() * sizeof(Common::Vec2f)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> rgba_buf = [device.GetDevice() newBufferWithBytes:lut_rgba.data()
                                                             length:lut_rgba.size() * sizeof(Common::Vec4f)
                                                            options:MTLResourceStorageModeShared];

    auto make_quad = [](float z, const std::array<float, 4>& col_l, const std::array<float, 4>& col_r,
                        const std::array<float, 4>& uv01_l, const std::array<float, 4>& uv01_r,
                        const std::array<float, 4>& uv2w = {0.25f, 0.75f, 1.0f, 0.0f},
                        const std::array<float, 4>& nq = {0.1f, 0.2f, 0.3f, 0.92736f},
                        const std::array<float, 4>& view = {0.2f, -0.3f, 0.9327f, 0.0f}) {
        return std::array<QuadVert, 6>{{
            {{-1.0f, -1.0f, z, 1.0f},
             {col_l[0], col_l[1], col_l[2], col_l[3]},
             {uv01_l[0], uv01_l[1], uv01_l[2], uv01_l[3]},
             {uv2w[0], uv2w[1], uv2w[2], uv2w[3]},
             {nq[0], nq[1], nq[2], nq[3]},
             {view[0], view[1], view[2], view[3]}},
            {{1.0f, -1.0f, z, 1.0f},
             {col_r[0], col_r[1], col_r[2], col_r[3]},
             {uv01_r[0], uv01_r[1], uv01_l[2], uv01_l[3]},
             {uv2w[0], uv2w[1], uv2w[2], uv2w[3]},
             {nq[0], nq[1], nq[2], nq[3]},
             {view[0], view[1], view[2], view[3]}},
            {{-1.0f, 1.0f, z, 1.0f},
             {col_l[0], col_l[1], col_l[2], col_l[3]},
             {uv01_l[0], uv01_r[1], uv01_r[2], uv01_r[3]},
             {uv2w[0], uv2w[1], uv2w[2], uv2w[3]},
             {nq[0], nq[1], nq[2], nq[3]},
             {view[0], view[1], view[2], view[3]}},
            {{-1.0f, 1.0f, z, 1.0f},
             {col_l[0], col_l[1], col_l[2], col_l[3]},
             {uv01_l[0], uv01_r[1], uv01_r[2], uv01_r[3]},
             {uv2w[0], uv2w[1], uv2w[2], uv2w[3]},
             {nq[0], nq[1], nq[2], nq[3]},
             {view[0], view[1], view[2], view[3]}},
            {{1.0f, -1.0f, z, 1.0f},
             {col_r[0], col_r[1], col_r[2], col_r[3]},
             {uv01_r[0], uv01_l[1], uv01_l[2], uv01_l[3]},
             {uv2w[0], uv2w[1], uv2w[2], uv2w[3]},
             {nq[0], nq[1], nq[2], nq[3]},
             {view[0], view[1], view[2], view[3]}},
            {{1.0f, 1.0f, z, 1.0f},
             {col_r[0], col_r[1], col_r[2], col_r[3]},
             {uv01_r[0], uv01_r[1], uv01_r[2], uv01_r[3]},
             {uv2w[0], uv2w[1], uv2w[2], uv2w[3]},
             {nq[0], nq[1], nq[2], nq[3]},
             {view[0], view[1], view[2], view[3]}},
        }};
    };

    auto make_blend_cfg = [](const Pica::RegsInternal& regs, bool has_color, bool has_depth) {
        MetalBlendConfig cfg{};
        cfg.has_color_attachment = has_color ? 1 : 0;
        cfg.has_depth_attachment = has_depth ? 1 : 0;
        const auto& om = regs.framebuffer.output_merger;
        cfg.alphablend_enable = om.alphablend_enable.Value() ? 1 : 0;
        cfg.logic_op = om.logic_op;
        cfg.color_blend_eq = om.alpha_blending.blend_equation_rgb;
        cfg.alpha_blend_eq = om.alpha_blending.blend_equation_a;
        cfg.src_color_factor = om.alpha_blending.factor_source_rgb;
        cfg.dst_color_factor = om.alpha_blending.factor_dest_rgb;
        cfg.src_alpha_factor = om.alpha_blending.factor_source_a;
        cfg.dst_alpha_factor = om.alpha_blending.factor_dest_a;
        cfg.Normalize();
        return cfg;
    };

    auto read_all_px = [&](id<MTLTexture> tex) {
        std::vector<u8> buf(kDim * kDim * 4);
        [tex getBytes:buf.data()
            bytesPerRow:kDim * 4
             fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
            mipmapLevel:0];
        return buf;
    };

    auto diff_draw = [&](const Pica::RegsInternal& regs, const FSUniformData& fs_u,
                         const std::array<QuadVert, 6>& quad,
                         MTLClearColor clear_col = MTLClearColorMake(0.25, 0.5, 0.75, 0.8),
                         bool has_depth = false, bool draw_depth_probe = false,
                         float probe_z = 0.4f, u8 fast_mode = 0) {
        REQUIRE(CanUseUberFragmentShader(regs, device.SupportsFramebufferFetch(), true, has_depth));
        INFO("diff_draw fast_mode=" << int(fast_mode) << " has_depth=" << has_depth
                                    << " alpha_blend="
                                    << regs.framebuffer.output_merger.alphablend_enable.Value()
                                    << " mask="
                                    << int(regs.framebuffer.output_merger.depth_color_mask >> 8));
        const bool is_cube = regs.texturing.main_config.texture0_enable.Value() != 0 &&
                             regs.texturing.texture0.type == TextureType::TextureCube;

        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = true;
        MetalBlendConfig spec_blend = make_blend_cfg(regs, true, has_depth);
        Pica::Shader::FSConfig spec_cfg{regs, false, true};
        const std::string spec_src = GenerateFragmentShader(spec_cfg, spec_blend, profile);
        id<MTLLibrary> spec_lib =
            device.CompileShaderLibrary(ExtractFSUniformCheckShader(spec_src), "wpc_spec_fs");
        REQUIRE(spec_lib != nil);
        id<MTLFunction> spec_func = [spec_lib newFunctionWithName:@"fragment_main"];
        REQUIRE(spec_func != nil);

        const auto& om = regs.framebuffer.output_merger;
        MTLColorWriteMask write_mask = MTLColorWriteMaskNone;
        if (om.red_enable)
            write_mask |= MTLColorWriteMaskRed;
        if (om.green_enable)
            write_mask |= MTLColorWriteMaskGreen;
        if (om.blue_enable)
            write_mask |= MTLColorWriteMaskBlue;
        if (om.alpha_enable)
            write_mask |= MTLColorWriteMaskAlpha;

        auto build_pso = [&](id<MTLFunction> fn, bool is_uber) {
            MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
            pdesc.vertexFunction = vs_func;
            pdesc.fragmentFunction = fn;
            pdesc.vertexDescriptor = vdesc;
            pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            if (has_depth) {
                pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            }
            pdesc.rasterSampleCount = 1;
            if (is_uber) {
                pdesc.colorAttachments[0].writeMask = write_mask;
                if (fast_mode == 3) {
                    pdesc.colorAttachments[0].blendingEnabled = YES;
                    pdesc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
                    pdesc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
                    pdesc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
                    pdesc.colorAttachments[0].destinationRGBBlendFactor =
                        MTLBlendFactorOneMinusSourceAlpha;
                    pdesc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorSourceAlpha;
                    pdesc.colorAttachments[0].destinationAlphaBlendFactor =
                        MTLBlendFactorOneMinusSourceAlpha;
                } else {
                    pdesc.colorAttachments[0].blendingEnabled = NO;
                }
            } else {
                pdesc.colorAttachments[0].writeMask = write_mask;
                if (om.alphablend_enable.Value() && !spec_blend.NeedsShaderBlendOrLogicOp()) {
                    pdesc.colorAttachments[0].blendingEnabled = YES;
                    pdesc.colorAttachments[0].rgbBlendOperation =
                        Metal::PicaToMTL::BlendEquation(om.alpha_blending.blend_equation_rgb);
                    pdesc.colorAttachments[0].alphaBlendOperation =
                        Metal::PicaToMTL::BlendEquation(om.alpha_blending.blend_equation_a);
                    pdesc.colorAttachments[0].sourceRGBBlendFactor =
                        Metal::PicaToMTL::BlendFactor(om.alpha_blending.factor_source_rgb);
                    pdesc.colorAttachments[0].destinationRGBBlendFactor =
                        Metal::PicaToMTL::BlendFactor(om.alpha_blending.factor_dest_rgb);
                    pdesc.colorAttachments[0].sourceAlphaBlendFactor =
                        Metal::PicaToMTL::BlendFactor(om.alpha_blending.factor_source_a);
                    pdesc.colorAttachments[0].destinationAlphaBlendFactor =
                        Metal::PicaToMTL::BlendFactor(om.alpha_blending.factor_dest_a);
                } else {
                    pdesc.colorAttachments[0].blendingEnabled = NO;
                }
            }
            NSError* err = nil;
            id<MTLRenderPipelineState> pso = [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc
                                                                                                error:&err];
            INFO("PSO err: " << (err ? [[err localizedDescription] UTF8String] : "none"));
            REQUIRE(pso != nil);
            return pso;
        };

        const std::size_t fn_idx = (is_cube ? 3 : 0) + (has_depth ? 0 : 1);
        id<MTLFunction> uber_fn = uber_funcs[fn_idx];
        if (fast_mode != 0) {
            const bool blend = fast_mode == 1;
            const bool write_frag_depth =
                has_depth && !MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
            const char* fast_name = nullptr;
            if (write_frag_depth) {
                fast_name = blend ? "uber_fs_2d_fast_blend_color_depth"
                                  : "uber_fs_2d_fast_opaque_color_depth";
            } else if (has_depth) {
                fast_name = blend ? "uber_fs_2d_fast_blend_hwdepth"
                                  : "uber_fs_2d_fast_opaque_hwdepth";
            } else {
                fast_name = blend ? "uber_fs_2d_fast_blend_color"
                                  : "uber_fs_2d_fast_opaque_color";
            }
            const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
                Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
            };
            uber_fn = device.SpecializeFunction(uber_lib, fast_name, fc_fp16);
            REQUIRE(uber_fn != nil);
        }
        id<MTLRenderPipelineState> spec_pso = build_pso(spec_func, false);
        id<MTLRenderPipelineState> uber_pso = build_pso(uber_fn, true);

        id<MTLDepthStencilState> ds_write = nil;
        id<MTLDepthStencilState> ds_probe = nil;
        id<MTLRenderPipelineState> probe_pso = nil;
        if (has_depth) {
            MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
            dsd.depthCompareFunction = MTLCompareFunctionAlways;
            dsd.depthWriteEnabled = YES;
            ds_write = [device.GetDevice() newDepthStencilStateWithDescriptor:dsd];

            MTLDepthStencilDescriptor* pdsd = [[MTLDepthStencilDescriptor alloc] init];
            pdsd.depthCompareFunction = MTLCompareFunctionLess;
            pdsd.depthWriteEnabled = NO;
            ds_probe = [device.GetDevice() newDepthStencilStateWithDescriptor:pdsd];

            MTLRenderPipelineDescriptor* ppdesc = [[MTLRenderPipelineDescriptor alloc] init];
            ppdesc.vertexFunction = probe_vs_func;
            ppdesc.fragmentFunction = probe_fs_func;
            MTLVertexDescriptor* pv = [MTLVertexDescriptor vertexDescriptor];
            pv.attributes[0].format = MTLVertexFormatFloat4;
            pv.attributes[0].offset = 0;
            pv.attributes[0].bufferIndex = 0;
            pv.layouts[0].stride = sizeof(float) * 4;
            ppdesc.vertexDescriptor = pv;
            ppdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
            ppdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            NSError* perr = nil;
            probe_pso = [device.GetDevice() newRenderPipelineStateWithDescriptor:ppdesc error:&perr];
            REQUIRE(probe_pso != nil);
        }

        const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(regs, true, has_depth, true);
        const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(regs, true, has_depth);

        auto exec_one = [&](id<MTLTexture> rt, id<MTLTexture> dt, id<MTLRenderPipelineState> pso,
                            bool bind_uber) {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = clear_col;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            if (has_depth) {
                rp.depthAttachment.texture = dt;
                rp.depthAttachment.loadAction = MTLLoadActionClear;
                rp.depthAttachment.clearDepth = 1.0;
                rp.depthAttachment.storeAction = MTLStoreActionDontCare;
            }
            Metal::RenderPassKey rp_key{};
            rp_key.color.texture = (__bridge void*)rt;
            rp_key.depth.texture = has_depth ? (__bridge void*)dt : nullptr;

            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            if (has_depth) {
                [enc setDepthStencilState:ds_write];
            }
            [enc setRenderPipelineState:pso];
            if (!bind_uber) {
                [enc setBlendColorRed:fs_u.blend_color.x
                                green:fs_u.blend_color.y
                                 blue:fs_u.blend_color.z
                                alpha:fs_u.blend_color.w];
            }
            [enc setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
            [enc setFragmentBytes:&fs_u length:sizeof(fs_u) atIndex:0];
            [enc setFragmentBuffer:lf_buf offset:0 atIndex:1];
            [enc setFragmentBuffer:rg_buf offset:0 atIndex:2];
            [enc setFragmentBuffer:rgba_buf offset:0 atIndex:3];
            [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
            if (bind_uber) {
                [enc setFragmentBytes:&uber_uni length:sizeof(uber_uni) atIndex:5];
            }
            [enc setFragmentTexture:(is_cube ? tex0_cube : tex0) atIndex:0];
            [enc setFragmentTexture:tex1 atIndex:1];
            [enc setFragmentTexture:tex2 atIndex:2];
            for (u32 s = 0; s < 3; ++s) {
                [enc setFragmentSamplerState:samp atIndex:s];
            }
            for (u32 s = 3; s <= 8; ++s) {
                [enc setFragmentTexture:dummy_shadow atIndex:s];
            }
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

            if (has_depth && draw_depth_probe) {
                const std::array<std::array<float, 4>, 6> probe_verts{{
                    {-1.0f, -1.0f, probe_z, 1.0f},
                    {1.0f, -1.0f, probe_z, 1.0f},
                    {-1.0f, 1.0f, probe_z, 1.0f},
                    {-1.0f, 1.0f, probe_z, 1.0f},
                    {1.0f, -1.0f, probe_z, 1.0f},
                    {1.0f, 1.0f, probe_z, 1.0f},
                }};
                [enc setDepthStencilState:ds_probe];
                [enc setRenderPipelineState:probe_pso];
                [enc setVertexBytes:probe_verts.data() length:sizeof(probe_verts) atIndex:0];
                [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            }
            scheduler.EndEncoding();
            scheduler.Finish();
        };

        exec_one(rt_spec, depth_spec, spec_pso, false);
        exec_one(rt_uber, depth_uber, uber_pso, true);

        const auto px_spec = read_all_px(rt_spec);
        const auto px_uber = read_all_px(rt_uber);
        std::size_t mismatches = 0;
        std::size_t first_idx = 0;
        for (std::size_t i = 0; i < px_spec.size(); i += 4) {
            if (px_spec[i] != px_uber[i] || px_spec[i + 1] != px_uber[i + 1] ||
                px_spec[i + 2] != px_uber[i + 2] || px_spec[i + 3] != px_uber[i + 3]) {
                if (mismatches == 0) {
                    first_idx = i;
                }
                ++mismatches;
            }
        }
        INFO("mismatches=" << mismatches << " first_px=(" << (first_idx / 4) % kDim << ","
                           << (first_idx / 4) / kDim << ") uber=[" << int(px_uber[first_idx]) << ","
                           << int(px_uber[first_idx + 1]) << "," << int(px_uber[first_idx + 2])
                           << "," << int(px_uber[first_idx + 3]) << "] spec=["
                           << int(px_spec[first_idx]) << "," << int(px_spec[first_idx + 1]) << ","
                           << int(px_spec[first_idx + 2]) << "," << int(px_spec[first_idx + 3])
                           << "]");
        CHECK(mismatches == 0);
        return std::pair{px_spec, px_uber};
    };

    auto init_fs_u = []() {
        FSUniformData u{};
        u.depth_scale = -1.0f;
        u.depth_offset = 0.0f;
        u.lighting_lut_scale[0] = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        u.lighting_lut_scale[1] = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        for (auto& s : u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        return u;
    };
    auto init_regs = []() {
        Pica::RegsInternal r{};
        r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA8);
        r.framebuffer.framebuffer.allow_color_write.Assign(1);
        r.framebuffer.output_merger.red_enable.Assign(1);
        r.framebuffer.output_merger.green_enable.Assign(1);
        r.framebuffer.output_merger.blue_enable.Assign(1);
        r.framebuffer.output_merger.alpha_enable.Assign(1);
        r.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
        r.lighting.disable.Assign(1);
        return r;
    };

    SECTION("Multi-stage TEV (combiner_buffer, const_color, tex0..2, border_color, modifiers, ops)") {
        auto r = init_regs();
        r.texturing.main_config.texture0_enable.Assign(1);
        r.texturing.main_config.texture1_enable.Assign(1);
        r.texturing.main_config.texture2_enable.Assign(1);
        r.texturing.texture0.wrap_s.Assign(WrapMode::ClampToBorder);
        r.texturing.texture1.wrap_t.Assign(WrapMode::ClampToBorder);

        // Stage 0: Texture0 * Const, writes combiner_buffer RGB+A
        r.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
        r.texturing.tev_stage0.color_source2.Assign(TevSource::Constant);
        r.texturing.tev_stage0.color_op.Assign(TevOp::Modulate);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture0);
        r.texturing.tev_stage0.alpha_op.Assign(TevOp::Replace);
        r.texturing.tev_combiner_buffer_input.update_mask_rgb.Assign(1 << 0);
        r.texturing.tev_combiner_buffer_input.update_mask_a.Assign(1 << 0);

        // Stage 1: Texture1 (OneMinusColor) Add Texture2, writes combiner_buffer? No, feeds Stage 2!
        r.texturing.tev_stage1.color_source1.Assign(TevSource::Texture1);
        r.texturing.tev_stage1.color_modifier1.Assign(TevColorModifier::OneMinusSourceColor);
        r.texturing.tev_stage1.color_source2.Assign(TevSource::Texture2);
        r.texturing.tev_stage1.color_op.Assign(TevOp::Add);
        r.texturing.tev_stage1.alpha_source1.Assign(TevSource::Texture1);
        r.texturing.tev_stage1.alpha_modifier1.Assign(TevAlphaModifier::SourceAlpha);
        r.texturing.tev_stage1.alpha_op.Assign(TevOp::Replace);

        // Stage 2: Lerp(Previous, PrimaryColor, PreviousBuffer)
        r.texturing.tev_stage2.color_source1.Assign(TevSource::Previous);
        r.texturing.tev_stage2.color_source2.Assign(TevSource::PrimaryColor);
        r.texturing.tev_stage2.color_source3.Assign(TevSource::PreviousBuffer);
        r.texturing.tev_stage2.color_op.Assign(TevOp::Lerp);
        r.texturing.tev_stage2.alpha_source1.Assign(TevSource::PreviousBuffer);
        r.texturing.tev_stage2.alpha_source2.Assign(TevSource::Texture2);
        r.texturing.tev_stage2.alpha_op.Assign(TevOp::Modulate);

        for (auto* st : {&r.texturing.tev_stage3, &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }

        FSUniformData fs_u = init_fs_u();
        fs_u.const_color[0] = {0.8f, 0.6f, 0.9f, 1.0f};
        fs_u.tex_border_color[0] = {0.1f, 0.9f, 0.2f, 1.0f};
        fs_u.tex_border_color[1] = {0.9f, 0.1f, 0.8f, 0.9f};
        fs_u.tev_scale[0] = {1.0f, 1.0f, 1.0f, 1.0f};
        fs_u.tev_scale[1] = {0.5f, 0.5f, 0.5f, 1.0f};

        // Include OOB coords on tex0 (s=1.2) and tex1 (t=1.2) to exercise dynamic border checks
        const auto quad = make_quad(0.0f, {0.9f, 0.2f, 0.1f, 0.9f}, {0.1f, 0.8f, 0.7f, 0.8f},
                                    {0.1f, 0.1f, 0.2f, 0.2f}, {1.2f, 0.9f, 0.8f, 1.2f},
                                    {0.3f, 0.7f, 1.0f, 0.0f});
        const auto [px_spec, px_uber] = diff_draw(r, fs_u, quad);
        CHECK(px_uber == px_spec);
    }

    SECTION("Alpha-test, Scissor Include/Exclude, Fog On/Off/Flip, Color Truncation") {
        auto r = init_regs();
        r.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
        for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2, &r.texturing.tev_stage3,
                         &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }

        FSUniformData fs_u = init_fs_u();
        fs_u.scissor_x1 = 6;
        fs_u.scissor_y1 = 6;
        fs_u.scissor_x2 = 26;
        fs_u.scissor_y2 = 26;
        fs_u.alphatest_ref = 100;
        fs_u.fog_lut_offset = 0;
        fs_u.fog_color = {0.1f, 0.4f, 0.9f};

        const auto quad = make_quad(0.35f, {42.f / 255.f, 126.f / 255.f, 195.f / 255.f, 0.6f},
                                    {0.8f, 0.3f, 0.1f, 0.2f}, {0.f, 0.f, 0.f, 0.f}, {1.f, 1.f, 1.f, 1.f});

        // Case 1: Alpha GreaterThan + Scissor Include + Fog flip=0 + RGB565
        r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGB565);
        r.framebuffer.output_merger.alpha_test.enable.Assign(1);
        r.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::GreaterThan);
        r.rasterizer.scissor_test.mode.Assign(ScissorMode::Include);
        r.texturing.fog_mode.Assign(FogMode::Fog);
        r.texturing.fog_flip.Assign(0);
        diff_draw(r, fs_u, quad);

        // Case 2: Scissor Exclude + Fog flip=1 + RGBA4
        r.framebuffer.framebuffer.color_format.Assign(ColorFormat::RGBA4);
        r.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Always);
        r.rasterizer.scissor_test.mode.Assign(ScissorMode::Exclude);
        r.texturing.fog_flip.Assign(1);
        diff_draw(r, fs_u, quad);
    }

    SECTION("PICA200 Lighting (2 lights, LUTs D0/D1/SP/FR, Bump) and ProcTex") {
        // Lighting test
        {
            auto r = init_regs();
            r.lighting.disable.Assign(0);
            r.lighting.max_light_index.Assign(1);
            r.lighting.light_enable.slot_0.Assign(0);
            r.lighting.light_enable.slot_1.Assign(1);
            r.lighting.config0.enable_primary_alpha.Assign(1);
            r.lighting.config0.enable_secondary_alpha.Assign(1);
            r.lighting.config0.bump_mode.Assign(Pica::LightingRegs::LightingBumpMode::NormalMap);
            r.lighting.config0.bump_selector.Assign(0);
            r.lighting.config1.disable_lut_d0.Assign(0);
            r.lighting.config1.disable_lut_d1.Assign(0);
            r.lighting.config1.disable_lut_fr.Assign(0);
            r.lighting.config1.disable_spot_atten.Assign(0xFFu);
            r.lighting.config1.disable_dist_atten.Assign(0xFFu);
            r.lighting.light[0].config.directional.Assign(1);
            r.lighting.light[1].config.two_sided_diffuse.Assign(1);
            r.lighting.light[1].config.geometric_factor_0.Assign(1);
            r.texturing.main_config.texture0_enable.Assign(1);
            r.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryFragmentColor);
            r.texturing.tev_stage0.color_source2.Assign(TevSource::SecondaryFragmentColor);
            r.texturing.tev_stage0.color_op.Assign(TevOp::Add);
            r.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryFragmentColor);
            for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2, &r.texturing.tev_stage3,
                             &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
                st->color_source1.Assign(TevSource::Previous);
                st->alpha_source1.Assign(TevSource::Previous);
            }

            FSUniformData fs_u = init_fs_u();
            fs_u.lighting_global_ambient = {0.1f, 0.12f, 0.15f};
            fs_u.lighting_lut_offset[0] = Common::Vec4i{0, 0, 0, 0};
            fs_u.lighting_lut_offset[1] = Common::Vec4i{0, 0, 0, 0};
            fs_u.light_src[0].specular_0 = {0.4f, 0.4f, 0.4f};
            fs_u.light_src[0].specular_1 = {0.2f, 0.2f, 0.2f};
            fs_u.light_src[0].diffuse = {0.7f, 0.5f, 0.3f};
            fs_u.light_src[0].ambient = {0.05f, 0.05f, 0.05f};
            fs_u.light_src[0].position = {0.3f, 0.4f, 0.866f};
            fs_u.light_src[1].diffuse = {0.2f, 0.6f, 0.8f};
            fs_u.light_src[1].position = {-0.5f, 0.2f, 0.84f};

            const auto quad = make_quad(0.0f, {0.5f, 0.6f, 0.7f, 1.0f}, {0.8f, 0.4f, 0.3f, 0.9f},
                                        {0.1f, 0.1f, 0.f, 0.f}, {0.9f, 0.9f, 0.f, 0.f});
            diff_draw(r, fs_u, quad);
        }

        // ProcTex + LUT offsets + Noise test
        {
            auto r = init_regs();
            r.texturing.main_config.texture3_enable.Assign(1);
            r.texturing.proctex.noise_enable.Assign(1);
            r.texturing.proctex.u_clamp.Assign(Pica::TexturingRegs::ProcTexClamp::MirroredRepeat);
            r.texturing.proctex.v_clamp.Assign(Pica::TexturingRegs::ProcTexClamp::ToEdge);
            r.texturing.proctex.color_combiner.Assign(ProcTexCombiner::Add2);
            r.texturing.proctex.alpha_combiner.Assign(ProcTexCombiner::U);
            r.texturing.proctex_lut.filter.Assign(ProcTexFilter::LinearMipmapLinear);
            r.texturing.proctex_lut.width.Assign(8);
            r.texturing.proctex_lut_offset.level0.Assign(2);
            r.texturing.proctex_lut_offset.level1.Assign(4);
            r.texturing.tev_stage0.color_source1.Assign(TevSource::Texture3);
            r.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture3);
            for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2, &r.texturing.tev_stage3,
                             &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
                st->color_source1.Assign(TevSource::Previous);
                st->alpha_source1.Assign(TevSource::Previous);
            }
            FSUniformData fs_u = init_fs_u();
            fs_u.proctex_noise_f = {1.2f, 0.8f};
            fs_u.proctex_noise_p = {0.5f, 0.5f};
            fs_u.proctex_noise_a = {0.2f, 0.2f};
            const auto quad = make_quad(0.0f, {1, 1, 1, 1}, {1, 1, 1, 1}, {0.0f, 0.0f, 0.f, 0.f},
                                        {1.5f, 1.5f, 0.f, 0.f});
            diff_draw(r, fs_u, quad);
        }
    }

    SECTION("In-shader Blending (Add, Subtract, Min, Max, blend_color), LogicOp, Partial WriteMask") {
        auto r = init_regs();
        r.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
        for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2, &r.texturing.tev_stage3,
                         &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }
        FSUniformData fs_u = init_fs_u();
        fs_u.blend_color = {0.2f, 0.6f, 0.8f, 0.5f};
        const auto quad = make_quad(0.0f, {0.8f, 0.3f, 0.4f, 0.7f}, {0.4f, 0.9f, 0.2f, 0.5f},
                                    {0, 0, 0, 0}, {1, 1, 0, 0});
        const MTLClearColor dst = MTLClearColorMake(0.4, 0.7, 0.25, 0.85);

        // Blending Add with constant color
        r.framebuffer.output_merger.alphablend_enable.Assign(1);
        r.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(BlendEquation::Add);
        r.framebuffer.output_merger.alpha_blending.blend_equation_a.Assign(BlendEquation::Subtract);
        r.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(BlendFactor::ConstantColor);
        r.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(BlendFactor::OneMinusSourceAlpha);
        r.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::One);
        r.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(BlendFactor::SourceAlpha);
        diff_draw(r, fs_u, quad, dst);

        // Min/Max + partial color_write_mask (R+A only!)
        r.framebuffer.output_merger.green_enable.Assign(0);
        r.framebuffer.output_merger.blue_enable.Assign(0);
        r.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(BlendEquation::Min);
        r.framebuffer.output_merger.alpha_blending.blend_equation_a.Assign(BlendEquation::Max);
        diff_draw(r, fs_u, quad, dst);

        // LogicOp: Xor, And, Invert (with partial write mask restored & then partial)
        r.framebuffer.output_merger.green_enable.Assign(1);
        r.framebuffer.output_merger.blue_enable.Assign(1);
        r.framebuffer.output_merger.alphablend_enable.Assign(0);
        for (const auto op : {LogicOp::Xor, LogicOp::And, LogicOp::Invert}) {
            r.framebuffer.output_merger.logic_op.Assign(op);
            diff_draw(r, fs_u, quad, dst);
        }
    }

    SECTION("TextureCube tex0 + depthmap_enable == 1") {
        auto r = init_regs();
        r.texturing.main_config.texture0_enable.Assign(1);
        r.texturing.texture0.type.Assign(TextureType::TextureCube);
        r.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture0);
        r.rasterizer.depthmap_enable.Assign(Pica::RasterizerRegs::DepthBuffering::ZBuffering);
        for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2, &r.texturing.tev_stage3,
                         &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }

        FSUniformData fs_u = init_fs_u();
        // z_over_w = -0.25 -> fma(-0.25, -1.0, 0.0) = 0.25 written to depth attachment
        fs_u.depth_scale = -1.0f;
        fs_u.depth_offset = 0.0f;
        const auto quad = make_quad(0.25f, {1, 1, 1, 1}, {1, 1, 1, 1}, {-1.0f, 0.2f, 0.f, 0.f},
                                    {1.0f, -0.2f, 0.f, 0.f}, {0.f, 0.f, 0.5f, 0.f});
        // Probe at z = 0.20 (< 0.25): passes Everywhere (writes green); at z = 0.40 (> 0.25): fails (keeps cube color)
        diff_draw(r, fs_u, quad, MTLClearColorMake(0, 0, 0, 0), true, true, 0.20f);
        diff_draw(r, fs_u, quad, MTLClearColorMake(0, 0, 0, 0), true, true, 0.40f);
    }

    SECTION("7-light PICA Lighting eval_pica_light source size and parity") {
        auto r = init_regs();
        r.lighting.disable.Assign(0);
        r.lighting.max_light_index.Assign(6);
        r.lighting.light_enable.slot_0.Assign(0);
        r.lighting.light_enable.slot_1.Assign(1);
        r.lighting.light_enable.slot_2.Assign(2);
        r.lighting.light_enable.slot_3.Assign(3);
        r.lighting.light_enable.slot_4.Assign(4);
        r.lighting.light_enable.slot_5.Assign(5);
        r.lighting.light_enable.slot_6.Assign(6);
        r.lighting.config0.enable_primary_alpha.Assign(1);
        r.lighting.config0.enable_secondary_alpha.Assign(1);
        r.lighting.light[0].config.directional.Assign(1);
        r.lighting.light[1].config.two_sided_diffuse.Assign(1);
        r.lighting.light[2].config.geometric_factor_0.Assign(1);
        r.lighting.light[3].config.geometric_factor_1.Assign(1);
        r.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryFragmentColor);
        r.texturing.tev_stage0.color_source2.Assign(TevSource::SecondaryFragmentColor);
        r.texturing.tev_stage0.color_op.Assign(TevOp::Add);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryFragmentColor);
        for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2,
                         &r.texturing.tev_stage3, &r.texturing.tev_stage4,
                         &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }

        FSUniformData fs_u = init_fs_u();
        fs_u.lighting_global_ambient = {0.1f, 0.12f, 0.15f};
        for (u32 i = 0; i < 7; ++i) {
            const f32 t = static_cast<f32>(i) / 7.0f;
            fs_u.light_src[i].specular_0 = {0.4f - 0.03f * t, 0.35f, 0.3f};
            fs_u.light_src[i].specular_1 = {0.2f, 0.2f + 0.1f * t, 0.2f};
            fs_u.light_src[i].diffuse = {0.7f - 0.2f * t, 0.5f, 0.3f + 0.2f * t};
            fs_u.light_src[i].ambient = {0.05f, 0.05f, 0.05f};
            fs_u.light_src[i].position = {0.3f - 0.1f * t, 0.4f, 0.866f};
            fs_u.light_src[i].spot_atten_enable = 1;
        }

        const auto quad = make_quad(0.0f, {0.5f, 0.6f, 0.7f, 1.0f},
                                    {0.8f, 0.4f, 0.3f, 0.9f}, {0.1f, 0.1f, 0.f, 0.f},
                                    {0.9f, 0.9f, 0.f, 0.f});
        diff_draw(r, fs_u, quad);

        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = true;
        MetalBlendConfig size_blend = make_blend_cfg(r, true, false);
        Pica::Shader::FSConfig size_cfg{r, false, true};
        const std::string spec_src = GenerateFragmentShader(size_cfg, size_blend, profile);
        INFO("7-light FS source bytes=" << spec_src.size());
        CHECK(spec_src.size() < 18000);
        CHECK(spec_src.find("template <uint Flags>") != std::string::npos);
        CHECK(spec_src.find("eval_pica_light<") != std::string::npos);
    }

    SECTION("fast_opaque and fast_blend entrypoints: discard-free and bit-identical") {
        // Static source guardrails: the whole fast helper/entrypoint region must be free of
        // discard, ProcTex, derivative, shadow-cube, logic-op and scissor/alpha-test code.
        const std::size_t fast_begin = uber_src.find("inline void eval_uber_fs_fast(");
        const std::size_t fast_end = uber_src.find("uber_fs_2d_color_depth(", fast_begin);
        REQUIRE(fast_begin != std::string::npos);
        REQUIRE(fast_end != std::string::npos);
        REQUIRE(fast_end > fast_begin);
        const std::string fast_section = uber_src.substr(fast_begin, fast_end - fast_begin);
        CHECK(fast_section.find("discard_fragment(") == std::string::npos);
        CHECK(fast_section.find("uber_eval_proctex") == std::string::npos);
        CHECK(fast_section.find("dfdx(") == std::string::npos);
        CHECK(fast_section.find("dfdy(") == std::string::npos);
        CHECK(fast_section.find("uber_sample_shadow_cube") == std::string::npos);
        CHECK(fast_section.find("switch (fs_dyn.logic_op)") == std::string::npos);
        CHECK(fast_section.find("fs_dyn.scissor_test_mode") == std::string::npos);
        CHECK(fast_section.find("fs_dyn.alpha_test_func") == std::string::npos);

        const std::array<const char*, 6> fast_entry_names{{
            "uber_fs_2d_fast_opaque_color",
            "uber_fs_2d_fast_opaque_color_depth",
            "uber_fs_2d_fast_opaque_hwdepth",
            "uber_fs_2d_fast_blend_color",
            "uber_fs_2d_fast_blend_color_depth",
            "uber_fs_2d_fast_blend_hwdepth",
        }};
        const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
            Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
        };
        for (const char* name : fast_entry_names) {
            id<MTLFunction> fn = device.SpecializeFunction(uber_lib, name, fc_fp16);
            CHECK(fn != nil);
        }

        // The opaque fast entrypoints must not declare a framebuffer-fetch input at all.
        const std::size_t opaque_begin = uber_src.find("uber_fs_2d_fast_opaque_color(");
        const std::size_t blend_begin = uber_src.find("uber_fs_2d_fast_blend_color(");
        REQUIRE(opaque_begin != std::string::npos);
        REQUIRE(blend_begin != std::string::npos);
        REQUIRE(blend_begin > opaque_begin);
        const std::string opaque_section =
            uber_src.substr(opaque_begin, blend_begin - opaque_begin);
        CHECK(opaque_section.find("[[color(0)]]") == std::string::npos);
        CHECK(opaque_section.find("dst_color") == std::string::npos);
        CHECK(uber_src.find("uber_fs_2d_fast_blend_color(\n    FSIn in [[stage_in]],\n"
                            "    float4 dst_color [[color(0)]],") != std::string::npos);

        // Lighting + TEV + Fog scene.
        auto r = init_regs();
        auto fast_info_for = [](const Pica::RegsInternal& regs) {
            Metal::PipelineInfo info{};
            info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
            info.attachments.sample_count = 1;
            info.blending.color_write_mask =
                (regs.framebuffer.framebuffer.allow_color_write != 0)
                    ? ((regs.framebuffer.output_merger.depth_color_mask >> 8) & 0xFu)
                    : 0u;
            return info;
        };
        r.lighting.disable.Assign(0);
        r.lighting.max_light_index.Assign(1);
        r.lighting.light_enable.slot_0.Assign(0);
        r.lighting.light_enable.slot_1.Assign(1);
        r.lighting.config0.enable_primary_alpha.Assign(1);
        r.lighting.config0.enable_secondary_alpha.Assign(1);
        r.lighting.config0.bump_mode.Assign(Pica::LightingRegs::LightingBumpMode::NormalMap);
        r.lighting.config0.bump_selector.Assign(0);
        r.lighting.config1.disable_lut_d0.Assign(0);
        r.lighting.config1.disable_lut_d1.Assign(0);
        r.lighting.config1.disable_lut_fr.Assign(0);
        r.lighting.config1.disable_spot_atten.Assign(0xFFu);
        r.lighting.config1.disable_dist_atten.Assign(0xFFu);
        r.lighting.light[0].config.directional.Assign(1);
        r.lighting.light[1].config.two_sided_diffuse.Assign(1);
        r.lighting.light[1].config.geometric_factor_0.Assign(1);
        r.texturing.main_config.texture0_enable.Assign(1);
        r.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
        r.texturing.tev_stage0.color_source2.Assign(TevSource::PrimaryFragmentColor);
        r.texturing.tev_stage0.color_op.Assign(TevOp::Modulate);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture0);
        r.texturing.tev_stage0.alpha_source2.Assign(TevSource::PrimaryFragmentColor);
        r.texturing.tev_stage0.alpha_op.Assign(TevOp::Modulate);
        r.texturing.tev_stage1.color_source1.Assign(TevSource::Previous);
        r.texturing.tev_stage1.color_source2.Assign(TevSource::SecondaryFragmentColor);
        r.texturing.tev_stage1.color_op.Assign(TevOp::Add);
        r.texturing.tev_stage1.alpha_source1.Assign(TevSource::Previous);
        for (auto* st : {&r.texturing.tev_stage2, &r.texturing.tev_stage3,
                         &r.texturing.tev_stage4, &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }
        r.texturing.fog_mode.Assign(FogMode::Fog);
        r.texturing.fog_flip.Assign(0);

        FSUniformData fs_u = init_fs_u();
        fs_u.lighting_global_ambient = {0.1f, 0.12f, 0.15f};
        fs_u.lighting_lut_offset[0] = Common::Vec4i{0, 0, 0, 0};
        fs_u.lighting_lut_offset[1] = Common::Vec4i{0, 0, 0, 0};
        fs_u.light_src[0].specular_0 = {0.4f, 0.4f, 0.4f};
        fs_u.light_src[0].specular_1 = {0.2f, 0.2f, 0.2f};
        fs_u.light_src[0].diffuse = {0.7f, 0.5f, 0.3f};
        fs_u.light_src[0].ambient = {0.05f, 0.05f, 0.05f};
        fs_u.light_src[0].position = {0.3f, 0.4f, 0.866f};
        fs_u.light_src[1].diffuse = {0.2f, 0.6f, 0.8f};
        fs_u.light_src[1].position = {-0.5f, 0.2f, 0.84f};
        fs_u.fog_lut_offset = 0;
        fs_u.fog_color = {0.1f, 0.4f, 0.9f};
        const auto quad = make_quad(0.25f, {0.5f, 0.6f, 0.7f, 1.0f},
                                    {0.8f, 0.4f, 0.3f, 0.9f}, {0.1f, 0.1f, 0.f, 0.f},
                                    {0.9f, 0.9f, 0.f, 0.f});
        const MTLClearColor clear = MTLClearColorMake(0.4, 0.7, 0.25, 0.5);

        // Full PicaUberFS as the shared reference for all fast variants.
        diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 0);

        // fast_opaque 0xF: plain Copy (no blending state).
        diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 2);

        // fast_opaque 0xF with effective no-op blend Add/One/Zero.
        r.framebuffer.output_merger.alphablend_enable.Assign(1);
        r.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(BlendEquation::Add);
        r.framebuffer.output_merger.alpha_blending.blend_equation_a.Assign(BlendEquation::Add);
        r.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(BlendFactor::One);
        r.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(BlendFactor::Zero);
        r.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::One);
        r.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);
        diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 2);

        // fast_opaque 0x7: RGB write mask, destination alpha must survive exactly.
        r.framebuffer.output_merger.alpha_enable.Assign(0);
        CHECK(Metal::ComputeUberFastMode(r, fast_info_for(r)) == 2);
        const auto [px_spec_7, px_uber_7] = diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 2);
        for (std::size_t i = 3; i < px_uber_7.size(); i += 4) {
            CHECK(px_uber_7[i] == 128);
            CHECK(px_spec_7[i] == 128);
        }
        CHECK(px_uber_7[0] != 102); // RGB was updated (clear red was 0.4 -> 102)
        CHECK(px_uber_7[0] == px_spec_7[0]);
        r.framebuffer.output_merger.alpha_enable.Assign(1);

        // SrcAlpha / OneMinusSrcAlpha: hardware-blend fast path, compared against the
        // FB-fetch fast_blend entry.
        r.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(BlendFactor::SourceAlpha);
        r.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
            BlendFactor::OneMinusSourceAlpha);
        r.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::SourceAlpha);
        r.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(
            BlendFactor::OneMinusSourceAlpha);
        CHECK(Metal::ComputeUberFastMode(r, fast_info_for(r)) == 3);
        const auto [px_spec_hw, px_uber_hw] =
            diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 3);
        const auto [px_spec_fb, px_uber_fb] =
            diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 1);
        CHECK(px_spec_hw == px_spec_fb);
        CHECK(px_uber_hw == px_uber_fb);

        // fast_blend with a partial write mask (red+blue only, alpha preserved).
        r.framebuffer.output_merger.green_enable.Assign(0);
        r.framebuffer.output_merger.alpha_enable.Assign(0);
        diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 1);
        r.framebuffer.output_merger.green_enable.Assign(1);
        r.framebuffer.output_merger.alpha_enable.Assign(1);

        // Fragment-depth variants: WBuffering uses the color_depth fast entrypoint.
        r.framebuffer.output_merger.alphablend_enable.Assign(0);
        r.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(BlendFactor::One);
        r.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(BlendFactor::Zero);
        r.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::One);
        r.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);
        r.rasterizer.depthmap_enable.Assign(Pica::RasterizerRegs::DepthBuffering::WBuffering);
        diff_draw(r, fs_u, quad, clear, true, false, 0.4f, 2);
    }

    SECTION("active_tev_stages skips trailing pass-through TEV stages") {
        Pica::RegsInternal r = init_regs();
        r.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
        for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2,
                         &r.texturing.tev_stage3, &r.texturing.tev_stage4,
                         &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }
        const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(r, true, false);
        CHECK(uber_uni.active_tev_stages == 1);

        FSUniformData fs_u = init_fs_u();
        const auto quad = make_quad(0.25f, {0.5f, 0.6f, 0.7f, 1.0f},
                                    {0.8f, 0.4f, 0.3f, 0.9f}, {0.1f, 0.1f, 0.f, 0.f},
                                    {0.9f, 0.9f, 0.f, 0.f});
        const MTLClearColor clear = MTLClearColorMake(0.4, 0.7, 0.25, 0.5);
        const auto [px_spec_full, px_full] =
            diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 0);
        const auto [px_spec_fast, px_fast] =
            diff_draw(r, fs_u, quad, clear, false, false, 0.4f, 2);
        CHECK(px_full == px_fast);
        CHECK(px_spec_full == px_spec_fast);

        r.texturing.tev_stage0.color_source1.Assign(TevSource::Previous);
        r.texturing.tev_stage0.alpha_source1.Assign(TevSource::Previous);
        CHECK(BuildUberFSUniforms(r, true, false).active_tev_stages == 0);
    }
}

TEST_CASE("Metal hardware scissor Include clipping and no-op blend normalization",
          "[video_core][metal]") {
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_hw_scissor_test";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);

    struct EnvGuard {
        std::string old_dir;
        bool old_hw;
        bool old_disk;
        bool old_async;
        fs::path dir;
        ~EnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(), temp_dir};

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(false);

    struct DummyEmuWindow : Frontend::EmuWindow {
        void PollEvents() override {}
    };
    struct DummyRenderer : VideoCore::RendererBase {
        using VideoCore::RendererBase::RendererBase;
        VideoCore::RasterizerInterface* Rasterizer() override {
            return nullptr;
        }
        void SwapBuffers() override {}
        void TryPresent(int, bool) override {}
    };

    Core::System system;
    Memory::MemorySystem mem{system};
    Pica::PicaCore pica{mem, {}};
    VideoCore::CustomTexManager custom_tex{system};
    DummyEmuWindow wnd;
    DummyRenderer rnd{system, wnd, nullptr};
    Metal::Scheduler sched{device};
    Metal::TextureRuntime rt{device, sched};
    Metal::RasterizerMetal rast{mem, pica, custom_tex, rnd, device, sched, rt};
    pica.BindRasterizer(&rast);
    rast.SwitchDiskResources(0x0004000000D00F01ULL);

    constexpr u32 kDim = 64;
    constexpr u32 kFbSize = kDim * kDim * 4u;
    const PAddr fb_addr = Memory::VRAM_PADDR;
    const PAddr vtx_addr = Memory::VRAM_PADDR + 0x40000;
    const PAddr cmd_addr = Memory::VRAM_PADDR + 0x60000;
    std::memset(mem.GetPhysicalPointer(fb_addr), 0, kFbSize);

    auto& regs = pica.regs.internal;
    regs = Pica::RegsInternal{};
    regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
    regs.framebuffer.framebuffer.color_buffer_address.Assign(fb_addr / 8u);
    regs.framebuffer.framebuffer.allow_color_write.Assign(1);
    regs.framebuffer.framebuffer.width.Assign(kDim);
    regs.framebuffer.framebuffer.height.Assign(kDim - 1);
    regs.framebuffer.output_merger.red_enable.Assign(1);
    regs.framebuffer.output_merger.green_enable.Assign(1);
    regs.framebuffer.output_merger.blue_enable.Assign(1);
    regs.framebuffer.output_merger.alpha_enable.Assign(1);
    regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
    constexpr u32 kViewportHalf32Raw = 0x440000u; // f24(32.0f) -> 64x64 viewport
    regs.rasterizer.viewport_size_x.Assign(kViewportHalf32Raw);
    regs.rasterizer.viewport_size_y.Assign(kViewportHalf32Raw);
    regs.rasterizer.viewport_corner.x.Assign(0);
    regs.rasterizer.viewport_corner.y.Assign(0);
    regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    regs.lighting.disable.Assign(1);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
    regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Strip);
    regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
    regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
    regs.pipeline.vertex_attributes.base_address.Assign(vtx_addr / 16u);
    regs.pipeline.vertex_attributes.format0.Assign(
        Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
    regs.pipeline.vertex_attributes.size0.Assign(3);
    regs.pipeline.vertex_attributes.format1.Assign(
        Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
    regs.pipeline.vertex_attributes.size1.Assign(3);
    regs.pipeline.vertex_attributes.attribute_mask.Assign(0xFFCu);
    regs.pipeline.vertex_attributes.max_attribute_index.Assign(1);
    regs.pipeline.max_input_attrib_index.Assign(1);
    regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(2);
    regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(sizeof(float) * 8);
    regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(0);
    regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
    regs.pipeline.vertex_attributes.attribute_loaders[0].comp1.Assign(1);
    regs.pipeline.num_vertices = 4;
    regs.pipeline.vertex_offset = 0;
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0b11);
    regs.vs.max_input_attribute_index.Assign(1);
    regs.vs.input_attribute_to_register_map_low = 0x10u;

    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
        {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
        {OpCode::Id::END},
    });
    Pica::ProgramCode code{};
    Pica::SwizzleData swiz{};
    std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                   [](const auto& x) { return x.hex; });
    std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                   [](const auto& x) { return x.hex; });
    pica.vs_setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
    pica.vs_setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));

    // The vertex layout is [pos4, color4] per vertex, 4 vertices. 8-bit-exact source color so
    // the TEV primary color path maps to exact bytes.
    const std::array<float, 32> quad_layout{
        -1.0f, -1.0f, 0.0f, 1.0f, 64.f / 255.f, 128.f / 255.f, 192.f / 255.f, 1.0f,
        1.0f,  -1.0f, 0.0f, 1.0f, 64.f / 255.f, 128.f / 255.f, 192.f / 255.f, 1.0f,
        -1.0f, 1.0f,  0.0f, 1.0f, 64.f / 255.f, 128.f / 255.f, 192.f / 255.f, 1.0f,
        1.0f,  1.0f,  0.0f, 1.0f, 64.f / 255.f, 128.f / 255.f, 192.f / 255.f, 1.0f,
    };
    std::memcpy(mem.GetPhysicalPointer(vtx_addr), quad_layout.data(), sizeof(quad_layout));

    const u32 tri_topo_raw = regs.reg_array[PICA_REG_INDEX(pipeline.triangle_topology)];
    const std::array<u32, 6> cmd_words{
        tri_topo_raw,
        static_cast<u32>(PICA_REG_INDEX(pipeline.triangle_topology)) | (0xFu << 16),
        1u,
        static_cast<u32>(PICA_REG_INDEX(pipeline.restart_primitive)) | (0xFu << 16),
        1u,
        static_cast<u32>(PICA_REG_INDEX(pipeline.trigger_draw)) | (0xFu << 16),
    };
    std::memcpy(mem.GetPhysicalPointer(cmd_addr), cmd_words.data(), sizeof(cmd_words));

    auto draw = [&]() {
        pica.ProcessCmdList(cmd_addr, static_cast<u32>(sizeof(u32) * cmd_words.size()));
        rast.FlushAll();
        sched.Finish();
    };

    // The PICA framebuffer is stored tiled (8x8 Morton) in ABGR byte order. Use the regular
    // surface encode/decode helpers to convert between host RGBA and framebuffer memory.
    VideoCore::SurfaceParams fb_params{};
    fb_params.addr = fb_addr;
    fb_params.width = kDim;
    fb_params.height = kDim;
    fb_params.stride = kDim;
    fb_params.pixel_format = VideoCore::PixelFormat::RGBA8;
    fb_params.is_tiled = true;
    fb_params.res_scale = 1;
    fb_params.UpdateParams();

    auto linear_from_fb = [&]() {
        std::vector<u8> linear(kFbSize);
        VideoCore::DecodeTexture(fb_params, fb_addr, fb_addr + kFbSize,
                                 std::span<u8>(mem.GetPhysicalPointer(fb_addr), kFbSize),
                                 std::span<u8>(linear.data(), linear.size()), true);
        return linear;
    };

    auto fill_fb = [&](std::array<u8, 4> color) {
        std::vector<u8> linear(kFbSize);
        for (u32 i = 0; i < kDim * kDim; ++i) {
            std::memcpy(linear.data() + i * 4, color.data(), 4);
        }
        VideoCore::EncodeTexture(fb_params, fb_addr, fb_addr + kFbSize,
                                 std::span<u8>(linear.data(), linear.size()),
                                 std::span<u8>(mem.GetPhysicalPointer(fb_addr), kFbSize), true);
        rast.InvalidateRegion(fb_addr, kFbSize);
    };

    // The 3DS framebuffer is flipped by default: scissor y=20..43 mirrors to top-down row
    // range [20,44) which happens to be symmetric here. x=8..23 covers columns [8,24).
    constexpr u32 kXLo = 8;
    constexpr u32 kXHi = 24;
    constexpr u32 kYLo = 20;
    constexpr u32 kYHi = 44;
    regs.rasterizer.scissor_test.x1.Assign(kXLo);
    regs.rasterizer.scissor_test.y1.Assign(kYLo);
    regs.rasterizer.scissor_test.x2.Assign(kXHi - 1);
    regs.rasterizer.scissor_test.y2.Assign(kYHi - 1);

    auto check_pixels = [&](const std::array<u8, 4>& inside, const std::array<u8, 4>& outside) {
        const std::vector<u8> linear = linear_from_fb();
        const u8* p = linear.data();
        std::size_t mismatches = 0;
        u32 first_x = 0;
        u32 first_y = 0;
        std::array<u8, 4> first_actual{};
        for (u32 y = 0; y < kDim; ++y) {
            for (u32 x = 0; x < kDim; ++x) {
                const bool in = x >= kXLo && x < kXHi && y >= kYLo && y < kYHi;
                const auto& exp = in ? inside : outside;
                const u8* px = p + (y * kDim + x) * 4;
                if (px[0] != exp[0] || px[1] != exp[1] || px[2] != exp[2] || px[3] != exp[3]) {
                    if (mismatches == 0) {
                        first_x = x;
                        first_y = y;
                        first_actual = {px[0], px[1], px[2], px[3]};
                    }
                    ++mismatches;
                }
            }
        }
        INFO("mismatches=" << mismatches << " first=(" << first_x << "," << first_y << ") actual=["
                           << int(first_actual[0]) << "," << int(first_actual[1]) << ","
                           << int(first_actual[2]) << "," << int(first_actual[3]) << "] inside=["
                           << int(inside[0]) << "," << int(inside[1]) << "," << int(inside[2])
                           << "," << int(inside[3]) << "] outside=[" << int(outside[0]) << ","
                           << int(outside[1]) << "," << int(outside[2]) << ","
                           << int(outside[3]) << "]");
        CHECK(mismatches == 0);
    };

    const std::array<u8, 4> clear_px{0, 0, 0, 0};
    const std::array<u8, 4> src_px{64, 128, 192, 255};

    // 1. ScissorTestMode::Include is handled by the hardware scissor rectangle.
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Include);
    fill_fb(clear_px);
    draw();
    check_pixels(src_px, clear_px);

    // The PipelineCache normalization must have produced a discard-free shader for Include +
    // !alpha_test. (Equivalent canonical normalized config: alpha Always, scissor Disabled.)
    {
        Pica::Shader::FSConfig no_discard_cfg{regs, false, true};
        no_discard_cfg.framebuffer.alpha_test_func.Assign(CompareFunc::Always);
        no_discard_cfg.framebuffer.scissor_test_mode.Assign(ScissorMode::Disabled);
        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
        const std::string src =
            Pica::Shader::Generator::MSL::GenerateFragmentShader(
                no_discard_cfg, Pica::Shader::Generator::MSL::MetalBlendConfig{}, profile);
        CHECK(src.find("discard_fragment(") == std::string::npos);
    }

    // 2. Empty intersection: the placement draw is skipped entirely (no 0x0 scissor rect, all
    //    pixels untouched and no draw counted).
    regs.rasterizer.scissor_test.x1.Assign(100);
    regs.rasterizer.scissor_test.y1.Assign(100);
    regs.rasterizer.scissor_test.x2.Assign(150);
    regs.rasterizer.scissor_test.y2.Assign(150);
    fill_fb(clear_px);
    {
        const u64 draws_before = rast.GetPerfMetrics().draws_total;
        draw();
        CHECK(rast.GetPerfMetrics().draws_total == draws_before);
    }
    {
        const u8* p = mem.GetPhysicalPointer(fb_addr);
        std::size_t nonzero = 0;
        for (u32 i = 0; i < kFbSize; ++i) {
            if (p[i] != 0) {
                ++nonzero;
            }
        }
        CHECK(nonzero == 0);
    }

    // 3. ScissorTestMode::Exclude stays shader-side: inside is discarded, outside is drawn.
    regs.rasterizer.scissor_test.x1.Assign(kXLo);
    regs.rasterizer.scissor_test.y1.Assign(kYLo);
    regs.rasterizer.scissor_test.x2.Assign(kXHi - 1);
    regs.rasterizer.scissor_test.y2.Assign(kYHi - 1);
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Exclude);
    fill_fb(clear_px);
    draw();
    check_pixels(clear_px, src_px);

    // 4. No-op blending (Add, One, Zero for RGB + alpha) with write mask 0xF and 0x7.
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
    auto& om = regs.framebuffer.output_merger;
    om.alphablend_enable.Assign(1);
    om.alpha_blending.blend_equation_rgb.Assign(BlendEquation::Add);
    om.alpha_blending.blend_equation_a.Assign(BlendEquation::Add);
    om.alpha_blending.factor_source_rgb.Assign(BlendFactor::One);
    om.alpha_blending.factor_dest_rgb.Assign(BlendFactor::Zero);
    om.alpha_blending.factor_source_a.Assign(BlendFactor::One);
    om.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);
    const std::array<u8, 4> dst_px{40, 80, 120, 200};

    fill_fb(dst_px);
    draw();
    check_pixels(src_px, src_px); // alpha replaced with the source alpha (255)

    om.alpha_enable.Assign(0); // 0x7: RGB only
    fill_fb(dst_px);
    draw();
    check_pixels(std::array<u8, 4>{64, 128, 192, 200}, std::array<u8, 4>{64, 128, 192, 200});
    om.alpha_enable.Assign(1);
}

TEST_CASE("Metal IsNoOpAlphaBlend helper guardrails", "[video_core][metal]") {
    Metal::BlendingState blending{};
    CHECK_FALSE(Metal::IsNoOpAlphaBlend(blending));
    blending.alphablend_enable = 1;
    CHECK(Metal::IsNoOpAlphaBlend(blending)); // default Add, One, Zero for RGB and alpha

    auto check_changed = [&](auto&& mutate) {
        Metal::BlendingState b = blending;
        mutate(b);
        CHECK_FALSE(Metal::IsNoOpAlphaBlend(b));
    };
    check_changed([](Metal::BlendingState& b) { b.color_blend_eq = Pica::FramebufferRegs::BlendEquation::Subtract; });
    check_changed([](Metal::BlendingState& b) { b.alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Min; });
    check_changed([](Metal::BlendingState& b) {
        b.src_color_blend_factor = Pica::FramebufferRegs::BlendFactor::SourceAlpha;
    });
    check_changed([](Metal::BlendingState& b) {
        b.dst_color_blend_factor = Pica::FramebufferRegs::BlendFactor::One;
    });
    check_changed([](Metal::BlendingState& b) {
        b.src_alpha_blend_factor = Pica::FramebufferRegs::BlendFactor::Zero;
    });
    check_changed([](Metal::BlendingState& b) {
        b.dst_alpha_blend_factor = Pica::FramebufferRegs::BlendFactor::One;
    });
    check_changed([](Metal::BlendingState& b) { b.alphablend_enable = 0; });
}

TEST_CASE("WP-C Metal 0-ms async fallback and Uber prewarm end-to-end", "[video_core][metal]") {
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for WP-C E2E test");
    }

    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_wpc_e2e_test";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);

    struct EnvGuard {
        std::string old_dir;
        bool old_hw;
        bool old_disk;
        bool old_async;
        fs::path dir;
        ~EnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(),
            temp_dir};

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_disk_shader_cache.SetValue(false);

    struct DummyEmuWindow : Frontend::EmuWindow {
        void PollEvents() override {}
    };
    struct DummyRenderer : VideoCore::RendererBase {
        using VideoCore::RendererBase::RendererBase;
        VideoCore::RasterizerInterface* Rasterizer() override {
            return nullptr;
        }
        void SwapBuffers() override {}
        void TryPresent(int, bool) override {}
    };

    auto load_asm = [](Pica::ShaderSetup& setup, std::initializer_list<nihstro::InlineAsm> ops) {
        const auto shbin = nihstro::InlineAsm::CompileToRawBinary(ops);
        Pica::ProgramCode code{};
        Pica::SwizzleData swiz{};
        std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
        setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
    };

    struct SimpleVert {
        float pos[4];
        float col[4];
        float nq[4];
        float view[4];
    };
    const PAddr fb_addr = Memory::VRAM_PADDR;
    const PAddr vtx_addr = Memory::VRAM_PADDR + 0x40000;
    const PAddr cmd_addr = Memory::VRAM_PADDR + 0x60000;
    constexpr u32 kFbSize = 64 * 64 * 4;

    auto setup_scene = [&](Memory::MemorySystem& mem, Pica::PicaCore& pica, bool enable_lighting) {
        std::memset(mem.GetPhysicalPointer(fb_addr), 0, kFbSize);
        auto& regs = pica.regs.internal;
        regs = Pica::RegsInternal{};
        regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
        regs.framebuffer.framebuffer.color_buffer_address.Assign(fb_addr / 8u);
        regs.framebuffer.framebuffer.allow_color_write.Assign(1);
        regs.framebuffer.framebuffer.width.Assign(64);
        regs.framebuffer.framebuffer.height.Assign(63);
        regs.framebuffer.output_merger.red_enable.Assign(1);
        regs.framebuffer.output_merger.green_enable.Assign(1);
        regs.framebuffer.output_merger.blue_enable.Assign(1);
        regs.framebuffer.output_merger.alpha_enable.Assign(1);
        regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
        constexpr u32 kViewportHalf32Raw = 0x440000u; // f24(32.0f)
        regs.rasterizer.viewport_size_x.Assign(kViewportHalf32Raw);
        regs.rasterizer.viewport_size_y.Assign(kViewportHalf32Raw);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);

        if (enable_lighting) {
            regs.rasterizer.vs_output_total.Assign(4);
            regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
            regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
            regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
            regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
            regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
            regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
            regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
            regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
            regs.rasterizer.vs_output_attributes[2].map_x.Assign(Semantic::QUATERNION_X);
            regs.rasterizer.vs_output_attributes[2].map_y.Assign(Semantic::QUATERNION_Y);
            regs.rasterizer.vs_output_attributes[2].map_z.Assign(Semantic::QUATERNION_Z);
            regs.rasterizer.vs_output_attributes[2].map_w.Assign(Semantic::QUATERNION_W);
            regs.rasterizer.vs_output_attributes[3].map_x.Assign(Semantic::VIEW_X);
            regs.rasterizer.vs_output_attributes[3].map_y.Assign(Semantic::VIEW_Y);
            regs.rasterizer.vs_output_attributes[3].map_z.Assign(Semantic::VIEW_Z);
            regs.rasterizer.vs_output_attributes[3].map_w.Assign(Semantic::INVALID);
            regs.lighting.disable.Assign(0);
            regs.lighting.max_light_index.Assign(0);
            regs.lighting.light_enable.slot_0.Assign(0);
            regs.lighting.config1.disable_lut_d0.Assign(1);
            regs.lighting.config1.disable_lut_d1.Assign(1);
            regs.lighting.config1.disable_lut_fr.Assign(1);
            regs.lighting.config1.disable_lut_rr.Assign(1);
            regs.lighting.config1.disable_lut_rg.Assign(1);
            regs.lighting.config1.disable_lut_rb.Assign(1);
            regs.lighting.config1.disable_spot_atten.Assign(0xFFu);
            regs.lighting.config1.disable_dist_atten.Assign(0xFFu);
            regs.lighting.light[0].config.directional.Assign(1);
            regs.lighting.light[0].diffuse.r.Assign(255);
            regs.lighting.light[0].diffuse.g.Assign(200);
            regs.lighting.light[0].diffuse.b.Assign(100);
            regs.lighting.light[0].x.Assign(0);
            regs.lighting.light[0].y.Assign(0);
            regs.lighting.light[0].z.Assign(0x3C00u); // PICA f16(1.0f)
            regs.lighting.global_ambient.r.Assign(32);
            regs.lighting.global_ambient.g.Assign(64);
            regs.lighting.global_ambient.b.Assign(96);
            regs.texturing.tev_stage0.color_source1.Assign(
                Pica::TexturingRegs::TevStageConfig::Source::PrimaryFragmentColor);
            regs.texturing.tev_stage0.alpha_source1.Assign(
                Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        } else {
            regs.rasterizer.vs_output_total.Assign(2);
            regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
            regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
            regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
            regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
            regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
            regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
            regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
            regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
            regs.lighting.disable.Assign(1);
            regs.texturing.tev_stage0.color_source1.Assign(
                Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
            regs.texturing.tev_stage0.alpha_source1.Assign(
                Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        }

        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Strip);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(enable_lighting ? 3 : 1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(enable_lighting ? 3 : 1);
        regs.pipeline.vertex_attributes.base_address.Assign(vtx_addr / 16u);
        regs.pipeline.vertex_attributes.format0.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size0.Assign(3);
        regs.pipeline.vertex_attributes.format1.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size1.Assign(3);
        regs.pipeline.vertex_attributes.format2.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size2.Assign(3);
        regs.pipeline.vertex_attributes.format3.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size3.Assign(3);
        regs.pipeline.vertex_attributes.attribute_mask.Assign(enable_lighting ? 0xFF0u : 0xFFCu);
        regs.pipeline.vertex_attributes.max_attribute_index.Assign(enable_lighting ? 3 : 1);
        regs.pipeline.max_input_attrib_index.Assign(enable_lighting ? 3 : 1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(enable_lighting ? 4 : 2);
        regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(sizeof(SimpleVert));
        regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp1.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp2.Assign(2);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp3.Assign(3);
        regs.pipeline.num_vertices = 4; // UI-Quad (<= 6 edge case!)
        regs.pipeline.vertex_offset = 0;

        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(enable_lighting ? 0b1111 : 0b11);
        regs.vs.max_input_attribute_index.Assign(enable_lighting ? 3 : 1);
        regs.vs.input_attribute_to_register_map_low = 0x3210u;

        if (enable_lighting) {
            load_asm(pica.vs_setup, {
                {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
                {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
                {OpCode::Id::MOV, DestRegister::MakeOutput(2), SourceRegister::MakeInput(2)},
                {OpCode::Id::MOV, DestRegister::MakeOutput(3), SourceRegister::MakeInput(3)},
                {OpCode::Id::END},
            });
        } else {
            load_asm(pica.vs_setup, {
                {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
                {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
                {OpCode::Id::END},
            });
        }

        const std::array<SimpleVert, 4> quad{{
            {{-0.5f, -0.5f, -0.5f, 1.0f}, {0.25f, 0.75f, 0.5f, 1.0f}, {0, 0, 0, 1}, {0, 0, 1, 0}},
            {{0.5f, -0.5f, -0.5f, 1.0f}, {0.25f, 0.75f, 0.5f, 1.0f}, {0, 0, 0, 1}, {0, 0, 1, 0}},
            {{-0.5f, 0.5f, -0.5f, 1.0f}, {0.25f, 0.75f, 0.5f, 1.0f}, {0, 0, 0, 1}, {0, 0, 1, 0}},
            {{0.5f, 0.5f, -0.5f, 1.0f}, {0.25f, 0.75f, 0.5f, 1.0f}, {0, 0, 0, 1}, {0, 0, 1, 0}},
        }};
        std::memcpy(mem.GetPhysicalPointer(vtx_addr), quad.data(), sizeof(quad));

        const u32 tri_topo_raw =
            regs.reg_array[PICA_REG_INDEX(pipeline.triangle_topology)];
        const std::array<u32, 6> cmd_words{
            tri_topo_raw,
            static_cast<u32>(PICA_REG_INDEX(pipeline.triangle_topology)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.restart_primitive)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.trigger_draw)) | (0xFu << 16),
        };
        std::memcpy(mem.GetPhysicalPointer(cmd_addr), cmd_words.data(), sizeof(cmd_words));
    };

    auto run_scenario = [&](u64 title_id, bool use_hw_shader, bool enable_lighting) {
        // 1. Reference framebuffer rendered synchronously with specialized pipeline
        std::vector<u8> ref_fb(kFbSize);
        {
            Settings::values.use_hw_shader.SetValue(use_hw_shader);
            Settings::values.metal_async_shader_compilation.SetValue(false);
            Core::System system;
            Memory::MemorySystem mem{system};
            Pica::PicaCore pica{mem, {}};
            VideoCore::CustomTexManager custom_tex{system};
            DummyEmuWindow wnd;
            DummyRenderer rnd{system, wnd, nullptr};
            Metal::Scheduler sched{device};
            Metal::TextureRuntime rt{device, sched};
            Metal::RasterizerMetal rast{mem, pica, custom_tex, rnd, device, sched, rt};
            pica.BindRasterizer(&rast);
            rast.SwitchDiskResources(title_id);
            setup_scene(mem, pica, enable_lighting);
            pica.ProcessCmdList(cmd_addr, sizeof(u32) * 6);
            rast.FlushAll();
            sched.Finish();
            std::memcpy(ref_fb.data(), mem.GetPhysicalPointer(fb_addr), kFbSize);
            CHECK(std::any_of(ref_fb.begin(), ref_fb.end(), [](u8 b) { return b != 0; }));
        }

        // 2. Cold cache with async_shader_compilation: MUST render exact pixels in 0 ms via PicaUberFS
        {
            Settings::values.use_hw_shader.SetValue(use_hw_shader);
            Settings::values.metal_async_shader_compilation.SetValue(true);
            Core::System system;
            Memory::MemorySystem mem{system};
            Pica::PicaCore pica{mem, {}};
            VideoCore::CustomTexManager custom_tex{system};
            DummyEmuWindow wnd;
            DummyRenderer rnd{system, wnd, nullptr};
            Metal::Scheduler sched{device};
            Metal::TextureRuntime rt{device, sched};
            Metal::RasterizerMetal rast{mem, pica, custom_tex, rnd, device, sched, rt};
            pica.BindRasterizer(&rast);
            rast.SwitchDiskResources(title_id + 0x100u);
            setup_scene(mem, pica, enable_lighting);

            pica.ProcessCmdList(cmd_addr, sizeof(u32) * 6);
            const auto m1 = rast.GetPipelineCache().GetCompileMetrics();
            CHECK(m1.sync_library_compiles == 0);
            CHECK(m1.sync_pipeline_compiles == 0);
            CHECK(m1.uber_ondemand_pso_compiles == 0);
            CHECK(m1.uber_fallback_draws == 1);
            CHECK(m1.accelerated_async_cpu_fallbacks == 0);
            if (use_hw_shader) {
                CHECK(m1.uber_vs_draws == 1);
            }

            rast.FlushAll();
            sched.Finish();
            std::vector<u8> async_fb(kFbSize);
            std::memcpy(async_fb.data(), mem.GetPhysicalPointer(fb_addr), kFbSize);
            CHECK(async_fb == ref_fb);

            rast.GetPipelineCache().WaitForAsyncWorkers();
            const auto m2 = rast.GetPipelineCache().GetCompileMetrics();
            CHECK(m2.async_pipeline_compiles == 1);
            CHECK(m2.sync_library_compiles == 0);
            CHECK(m2.sync_pipeline_compiles == 0);

            // Second draw hits finished specialized PSO (no new fallback, no new compile)
            std::memset(mem.GetPhysicalPointer(fb_addr), 0, kFbSize);
            rast.InvalidateRegion(fb_addr, kFbSize);
            CHECK(rast.GetPerfMetrics().invalidate_region_calls == 1);
            CHECK(rast.GetPerfMetrics().invalidate_region_le8 == 0);
            pica.ProcessCmdList(cmd_addr, sizeof(u32) * 6);
            const auto m3 = rast.GetPipelineCache().GetCompileMetrics();
            CHECK(m3.sync_library_compiles == 0);
            CHECK(m3.sync_pipeline_compiles == 0);
            CHECK(m3.uber_fallback_draws == 1);
            CHECK(m3.accelerated_async_cpu_fallbacks == 0);
            rast.FlushAll();
            sched.Finish();
            std::vector<u8> hit_fb(kFbSize);
            std::memcpy(hit_fb.data(), mem.GetPhysicalPointer(fb_addr), kFbSize);
            CHECK(hit_fb == ref_fb);
        }
    };

    SECTION("Standard HW-VS UI quad (num_vertices == 4 <= 6) renders in 0 ms via PicaUberFS") {
        run_scenario(0x0004000000D00100ULL, true, false);
    }

    SECTION("DrawTriangles / SW-VS path (use_hw_shader = false) renders in 0 ms via PicaUberFS") {
        run_scenario(0x0004000000D00200ULL, false, false);
    }

    SECTION("Lighting-Mesh draw falls back non-blocking via PicaUberFS then hits Mesh PSO") {
        if (!device.SupportsMeshShaders() || !device.SupportsBarycentricCoords()) {
            SKIP("Apple7+ Mesh Shader + Barycentric support required for Lighting-Mesh E2E test");
        }
        run_scenario(0x0004000000D00300ULL, true, true);
    }
}

TEST_CASE("WP-D Metal PresentWindow drawable headroom, Uber depth modes, and fallback reset",
          "[video_core][metal]") {
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    using DepthBuffering = Pica::RasterizerRegs::DepthBuffering;
    using DepthFormat = Pica::FramebufferRegs::DepthFormat;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    struct EnvGuard {
        std::string old_dir;
        bool old_vsync;
        bool old_async_present;
        bool old_hw;
        bool old_disk;
        bool old_async_shader;
        std::filesystem::path dir;
        ~EnvGuard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_vsync.SetValue(old_vsync);
            Settings::values.async_presentation.SetValue(old_async_present);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async_shader);
            std::error_code rm_ec;
            std::filesystem::remove_all(dir, rm_ec);
        }
    };

    const std::filesystem::path temp_dir =
        std::filesystem::temp_directory_path() / "azahar_fuji_wpd_audit_test";
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    std::filesystem::create_directories(temp_dir, ec);

    EnvGuard guard{
        FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
        Settings::values.use_vsync.GetValue(),
        Settings::values.async_presentation.GetValue(),
        Settings::values.use_hw_shader.GetValue(),
        Settings::values.use_disk_shader_cache.GetValue(),
        Settings::values.metal_async_shader_compilation.GetValue(),
        temp_dir,
    };

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_disk_shader_cache.SetValue(false);

    SECTION("PresentWindow keeps maximumDrawableCount == 3 under VSync even when !async_present") {
        struct LayerEmuWindow : Frontend::EmuWindow {
            void PollEvents() override {}
            void AttachLayer(CAMetalLayer* layer) {
                window_info.type = Frontend::WindowSystemType::MacOS;
                window_info.render_surface = (__bridge void*)layer;
                window_info.render_surface_scale = 2.0f;
            }
            void DetachLayer() {
                window_info.render_surface = nullptr;
            }
        };

        CAMetalLayer* layer = [CAMetalLayer layer];
        LayerEmuWindow wnd;
        wnd.AttachLayer(layer);
        Metal::Scheduler scheduler{device};

        Settings::values.use_vsync.SetValue(true);
        Settings::values.async_presentation.SetValue(false);
        Metal::PresentWindow present_win{device, wnd, scheduler};
        CHECK(layer.displaySyncEnabled == YES);
        CHECK(layer.maximumDrawableCount == 3);
        CHECK(layer.allowsNextDrawableTimeout == YES);
        CHECK(layer.contentsScale == Catch::Approx(2.0));

        Settings::values.async_presentation.SetValue(true);
        present_win.NotifySurfaceChanged();
        CHECK(layer.displaySyncEnabled == YES);
        CHECK(layer.maximumDrawableCount == 3);

        Settings::values.use_vsync.SetValue(false);
        Settings::values.async_presentation.SetValue(true);
        present_win.NotifySurfaceChanged();
        CHECK(layer.displaySyncEnabled == NO);
        CHECK(layer.maximumDrawableCount == 3);

        Settings::values.async_presentation.SetValue(false);
        present_win.NotifySurfaceChanged();
        CHECK(layer.displaySyncEnabled == NO);
        CHECK(layer.maximumDrawableCount == 2);

        // Detach layer and ensure GetRenderFrame/Present/WaitPresent cycle drains cleanly
        wnd.DetachLayer();
        present_win.NotifySurfaceChanged();
        Metal::PresentFrame* f = present_win.GetRenderFrame(64, 64);
        REQUIRE(f != nullptr);
        present_win.Present(f);
        present_win.WaitPresent();
    }

    SECTION("Uber prewarm hits 0 on-demand compiles for both WBuffering(0) and ZBuffering(1), and "
            "empty DrawTriangles resets pending_accelerated_fallback") {
        if (!device.SupportsFramebufferFetch()) {
            SKIP("Apple Silicon Framebuffer Fetch required for Uber fallback check");
        }

        struct DummyEmuWindow : Frontend::EmuWindow {
            void PollEvents() override {}
        };
        struct DummyRenderer : VideoCore::RendererBase {
            using VideoCore::RendererBase::RendererBase;
            VideoCore::RasterizerInterface* Rasterizer() override {
                return nullptr;
            }
            void SwapBuffers() override {}
            void TryPresent(int, bool) override {}
        };

        Core::System system;
        Memory::MemorySystem mem{system};
        Pica::PicaCore pica{mem, {}};
        VideoCore::CustomTexManager custom_tex{system};
        DummyEmuWindow wnd;
        DummyRenderer rnd{system, wnd, nullptr};
        Metal::Scheduler sched{device};
        Metal::TextureRuntime rt{device, sched};
        Settings::values.use_hw_shader.SetValue(true);
        Settings::values.metal_async_shader_compilation.SetValue(true);

        Metal::RasterizerMetal rast{mem, pica, custom_tex, rnd, device, sched, rt};
        pica.BindRasterizer(&rast);
        rast.SwitchDiskResources(0x0004000000D00400ULL);
        // Background-prewarmed fast-mode PSOs must be ready before measuring on-demand compiles.
        rast.GetPipelineCache().WaitForAsyncWorkers();

        const PAddr fb_addr = Memory::VRAM_PADDR;
        const PAddr db_addr = Memory::VRAM_PADDR + 0x10000;
        const PAddr vtx_addr = Memory::VRAM_PADDR + 0x40000;
        const PAddr cmd_addr = Memory::VRAM_PADDR + 0x60000;
        std::memset(mem.GetPhysicalPointer(fb_addr), 0, 64 * 64 * 4);
        std::memset(mem.GetPhysicalPointer(db_addr), 0, 64 * 64 * 4);

        auto& regs = pica.regs.internal;
        regs = Pica::RegsInternal{};
        regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
        regs.framebuffer.framebuffer.color_buffer_address.Assign(fb_addr / 8u);
        regs.framebuffer.framebuffer.allow_color_write.Assign(1);
        regs.framebuffer.framebuffer.depth_format.Assign(DepthFormat::D24S8);
        regs.framebuffer.framebuffer.depth_buffer_address.Assign(db_addr / 8u);
        regs.framebuffer.framebuffer.allow_depth_stencil_write.Assign(1);
        regs.framebuffer.framebuffer.width.Assign(64);
        regs.framebuffer.framebuffer.height.Assign(63);
        regs.framebuffer.output_merger.red_enable.Assign(1);
        regs.framebuffer.output_merger.green_enable.Assign(1);
        regs.framebuffer.output_merger.blue_enable.Assign(1);
        regs.framebuffer.output_merger.alpha_enable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(1);
        regs.framebuffer.output_merger.depth_write_enable.Assign(1);
        regs.framebuffer.output_merger.depth_test_func.Assign(
            Pica::FramebufferRegs::CompareFunc::Always);
        regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
        constexpr u32 kViewportHalf32Raw = 0x440000u;
        regs.rasterizer.viewport_size_x.Assign(kViewportHalf32Raw);
        regs.rasterizer.viewport_size_y.Assign(kViewportHalf32Raw);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Strip);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.vertex_attributes.base_address.Assign(vtx_addr / 16u);
        regs.pipeline.vertex_attributes.format0.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size0.Assign(3);
        regs.pipeline.vertex_attributes.format1.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size1.Assign(3);
        regs.pipeline.vertex_attributes.attribute_mask.Assign(0xFFCu);
        regs.pipeline.vertex_attributes.max_attribute_index.Assign(1);
        regs.pipeline.max_input_attrib_index.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(2);
        regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(sizeof(float) * 8);
        regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp1.Assign(1);
        regs.pipeline.num_vertices = 4;
        regs.pipeline.vertex_offset = 0;
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;

        const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });
        Pica::ProgramCode code{};
        Pica::SwizzleData swiz{};
        std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        pica.vs_setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
        pica.vs_setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));

        const std::array<float, 32> quad_verts{
            -0.5f, -0.5f, -0.5f, 1.0f, 0.2f, 0.8f, 0.4f, 1.0f,
            0.5f,  -0.5f, -0.5f, 1.0f, 0.2f, 0.8f, 0.4f, 1.0f,
            -0.5f, 0.5f,  -0.5f, 1.0f, 0.2f, 0.8f, 0.4f, 1.0f,
            0.5f,  0.5f,  -0.5f, 1.0f, 0.2f, 0.8f, 0.4f, 1.0f,
        };
        std::memcpy(mem.GetPhysicalPointer(vtx_addr), quad_verts.data(), sizeof(quad_verts));

        const u32 tri_topo_raw = regs.reg_array[PICA_REG_INDEX(pipeline.triangle_topology)];
        const std::array<u32, 6> cmd_words{
            tri_topo_raw,
            static_cast<u32>(PICA_REG_INDEX(pipeline.triangle_topology)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.restart_primitive)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.trigger_draw)) | (0xFu << 16),
        };
        std::memcpy(mem.GetPhysicalPointer(cmd_addr), cmd_words.data(), sizeof(cmd_words));

        // 1. Draw with depth != Invalid and depthmap_enable == WBuffering (0) -> hits prewarmed Uber PSO #1
        regs.rasterizer.depthmap_enable.Assign(DepthBuffering::WBuffering);
        pica.ProcessCmdList(cmd_addr, sizeof(u32) * cmd_words.size());

        // 2. Draw with depth != Invalid and depthmap_enable == ZBuffering (1) -> also prewarmed, 0 on-demand!
        regs.rasterizer.depthmap_enable.Assign(DepthBuffering::ZBuffering);
        pica.ProcessCmdList(cmd_addr, sizeof(u32) * cmd_words.size());
        {
            const auto m = rast.GetPipelineCache().GetCompileMetrics();
            CHECK(m.sync_library_compiles == 0);
            CHECK(m.sync_pipeline_compiles == 0);
            CHECK(m.uber_ondemand_pso_compiles == 0);
            CHECK(m.uber_fallback_draws == 2);
            CHECK(m.uber_vs_draws + m.accelerated_async_cpu_fallbacks >= 1);
        }

        // 3. Wait for initial async HW compiles, then trigger an async miss via AccelerateDrawBatch
        //    followed by a 0-triangle DrawTriangles() call, then a distinct SW-VS draw.
        rast.GetPipelineCache().WaitForAsyncWorkers();
        const u64 pso_before = rast.GetPipelineCache().GetCompileMetrics().async_pipeline_compiles;

        // Compile an unseen VS variant so cached_vs == nil (no bridge PSO yet) and
        // AccelerateDrawBatch(false) deterministically returns false + sets pending_accelerated_fallback.
        const auto shbin_miss = nihstro::InlineAsm::CompileToRawBinary({
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::NOP},
            {OpCode::Id::END},
        });
        Pica::ProgramCode code_miss{};
        Pica::SwizzleData swiz_miss{};
        std::transform(shbin_miss.program.begin(), shbin_miss.program.end(), code_miss.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin_miss.swizzle_table.begin(), shbin_miss.swizzle_table.end(),
                       swiz_miss.begin(), [](const auto& x) { return x.hex; });
        pica.vs_setup.UpdateProgramCode(code_miss, static_cast<u32>(shbin_miss.program.size()));
        pica.vs_setup.UpdateSwizzleData(swiz_miss,
                                        static_cast<u32>(shbin_miss.swizzle_table.size()));

        regs.texturing.tev_stage5.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::Texture0);
        regs.texturing.main_config.texture0_enable.Assign(1);
        CHECK(static_cast<VideoCore::RasterizerInterface&>(rast).AccelerateDrawBatch(false));
        static_cast<VideoCore::RasterizerInterface&>(rast).DrawTriangles(); // 0 triangles!

        // Now run a genuine SW-VS draw with yet another TEV config: must NOT stay marked as transient fallback!
        Settings::values.use_hw_shader.SetValue(false);
        regs.texturing.main_config.texture0_enable.Assign(0);
        regs.texturing.tev_stage5.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::Constant);
        regs.texturing.tev_stage5.const_r.Assign(200);
        pica.ProcessCmdList(cmd_addr, sizeof(u32) * cmd_words.size());

        rast.GetPipelineCache().WaitForAsyncWorkers();
        const u64 pso_after = rast.GetPipelineCache().GetCompileMetrics().async_pipeline_compiles;
        CHECK(pso_after == pso_before + 2);
        CHECK(rast.GetPipelineCache().GetCompileMetrics().sync_library_compiles == 0);
        CHECK(rast.GetPipelineCache().GetCompileMetrics().sync_pipeline_compiles == 0);
        CHECK(rast.GetPipelineCache().GetCompileMetrics().uber_ondemand_pso_compiles == 0);
        sched.Finish();
    }
}

TEST_CASE("Metal PipelineCache sharded MTLBinaryArchive handles incremental mixed Render, Depth-only, Lighting-Mesh, and MeshGS serialization and reload",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal GPU available");
    }

    namespace fs = std::filesystem;
    const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_sharded_archive_test";
    std::error_code ec;
    fs::remove_all(temp_dir, ec);
    fs::create_directories(temp_dir, ec);

    struct Guard {
        std::string old_dir;
        bool old_hw;
        bool old_disk;
        bool old_async;
        fs::path dir;
        ~Guard() {
            FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
            Settings::values.use_hw_shader.SetValue(old_hw);
            Settings::values.use_disk_shader_cache.SetValue(old_disk);
            Settings::values.metal_async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(dir, rm_ec);
        }
    } guard{FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(),
            temp_dir};

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(true);

    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    using TevSrc = Pica::TexturingRegs::TevStageConfig::Source;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;

    constexpr u64 kTitleId = 0x0004000000A1C4E5ULL;

    Pica::ShaderSetup vs_setup;
    LoadAsmIntoSetup(vs_setup, {
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
        {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
        {OpCode::Id::END},
    });
    Pica::ShaderSetup gs_setup;
    LoadAsmIntoSetup(gs_setup, {
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::END},
    });
    gs_setup.UpdateProgramCode(1, MakeSetEmit(0, false, false).hex);
    gs_setup.UpdateProgramCode(2, MakeEmit().hex);
    gs_setup.UpdateProgramCode(4, MakeSetEmit(1, false, false).hex);
    gs_setup.UpdateProgramCode(5, MakeEmit().hex);
    gs_setup.UpdateProgramCode(7, MakeSetEmit(2, true, false).hex);
    gs_setup.UpdateProgramCode(8, MakeEmit().hex);

    Pica::RegsInternal base_regs{};
    base_regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
    base_regs.vs.output_mask.Assign(0b11);
    base_regs.vs.max_input_attribute_index.Assign(1);
    base_regs.vs.input_attribute_to_register_map_low = 0x10u;
    base_regs.rasterizer.vs_output_total.Assign(2);
    base_regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    base_regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    base_regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    base_regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    base_regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    base_regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    base_regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    base_regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    base_regs.lighting.disable.Assign(1);
    base_regs.texturing.tev_stage0.color_source1.Assign(TevSrc::PrimaryColor);
    base_regs.texturing.tev_stage0.alpha_source1.Assign(TevSrc::PrimaryColor);

    Metal::PipelineInfo base_hw_pi{};
    base_hw_pi.is_hw_vs = true;
    base_hw_pi.vertex_layout.binding_count = 1;
    base_hw_pi.vertex_layout.bindings[0].binding.Assign(0);
    base_hw_pi.vertex_layout.bindings[0].byte_count.Assign(32);
    base_hw_pi.vertex_layout.attribute_count = 2;
    base_hw_pi.vertex_layout.attributes[0].binding.Assign(0);
    base_hw_pi.vertex_layout.attributes[0].location.Assign(0);
    base_hw_pi.vertex_layout.attributes[0].offset.Assign(0);
    base_hw_pi.vertex_layout.attributes[0].type.Assign(
        Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
    base_hw_pi.vertex_layout.attributes[0].size.Assign(4);
    base_hw_pi.vertex_layout.attributes[1].binding.Assign(0);
    base_hw_pi.vertex_layout.attributes[1].location.Assign(1);
    base_hw_pi.vertex_layout.attributes[1].offset.Assign(16);
    base_hw_pi.vertex_layout.attributes[1].type.Assign(
        Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
    base_hw_pi.vertex_layout.attributes[1].size.Assign(4);
    base_hw_pi.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    base_hw_pi.attachments.depth_pixel_format = static_cast<u32>(MTLPixelFormatDepth32Float);
    base_hw_pi.attachments.sample_count = 1;

    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:16
                                                          height:16
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget;
    rt_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> color_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];
    MTLTextureDescriptor* depth_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:16
                                                          height:16
                                                       mipmapped:NO];
    depth_desc.usage = MTLTextureUsageRenderTarget;
    depth_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> depth_rt = [device.GetDevice() newTextureWithDescriptor:depth_desc];
    REQUIRE(color_rt != nil);
    REQUIRE(depth_rt != nil);

    auto make_rp = [&](bool with_color, bool with_depth) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        if (with_color) {
            rp.colorAttachments[0].texture = color_rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        }
        if (with_depth) {
            rp.depthAttachment.texture = depth_rt;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
        }
        Metal::RenderPassKey key{};
        key.color.texture = with_color ? (__bridge void*)color_rt : nullptr;
        key.depth.texture = with_depth ? (__bridge void*)depth_rt : nullptr;
        return std::make_pair(key, rp);
    };

    const std::array<BlendFactor, 8> blend_factors{
        BlendFactor::Zero,
        BlendFactor::One,
        BlendFactor::SourceColor,
        BlendFactor::OneMinusSourceColor,
        BlendFactor::SourceAlpha,
        BlendFactor::OneMinusSourceAlpha,
        BlendFactor::DestAlpha,
        BlendFactor::OneMinusDestAlpha,
    };
    const std::array<TevSrc, 5> tev_srcs{
        TevSrc::PrimaryColor, TevSrc::Constant, TevSrc::Texture0, TevSrc::Previous, TevSrc::Texture1,
    };

    // Track 4 representative states to verify zero-miss reload binding under MTL_DEBUG_LAYER=1
    struct SavedSample {
        Pica::RegsInternal regs;
        Metal::PipelineInfo pi;
        bool is_mesh{};
        bool is_mesh_gs{};
    };
    std::vector<SavedSample> samples;

    // Session 1: Incremental mixed Render + Depth-only + Lighting-Mesh + MeshGS across >64 Render pipelines
    {
        Metal::Scheduler scheduler{device};
        Metal::PipelineCache cache{device, scheduler};
        std::atomic_bool stop{false};
        cache.LoadCache(kTitleId, stop, {});

        int total_queued = 0;
        for (int s = 0; s < 7; ++s) {
            for (int b = 0; b < 15; ++b) {
                const int idx = s * 15 + b;
                Pica::RegsInternal r = base_regs;
                r.texturing.main_config.texture0_enable.Assign(1);
                r.texturing.main_config.texture1_enable.Assign(1);
                r.texturing.tev_stage4.color_source1.Assign(tev_srcs[s % tev_srcs.size()]);
                r.texturing.tev_stage4.color_source2.Assign(TevSrc::Constant);
                r.texturing.tev_stage4.const_r.Assign(static_cast<u32>((idx * 7) & 0xFF));
                r.texturing.tev_stage5.color_source1.Assign(TevSrc::Previous);
                r.texturing.tev_stage5.color_source2.Assign(
                    tev_srcs[(s + 1) % tev_srcs.size()]);
                r.framebuffer.output_merger.alphablend_enable.Assign(1);
                r.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
                    blend_factors[b % blend_factors.size()]);
                r.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
                    blend_factors[(b / 2) % blend_factors.size()]);
                r.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(
                    blend_factors[(s + b) % blend_factors.size()]);

                const bool depth_only = (idx % 12) == 0 && idx > 0;
                const bool shadow_mode = (idx % 23) == 0 && idx > 0;
                r.framebuffer.output_merger.fragment_operation_mode.Assign(
                    shadow_mode ? Pica::FramebufferRegs::FragmentOperationMode::Shadow
                                : Pica::FramebufferRegs::FragmentOperationMode::Default);

                Metal::PipelineInfo pi = base_hw_pi;
                pi.attachments.color_pixel_format =
                    (depth_only || shadow_mode) ? 0u : static_cast<u32>(MTLPixelFormatRGBA8Unorm);
                pi.attachments.depth_pixel_format =
                    (depth_only || shadow_mode || (idx % 2 == 0))
                        ? static_cast<u32>(MTLPixelFormatDepth32Float)
                        : 0u;
                pi.attachments.shadow_rendering = shadow_mode ? 1 : 0;
                pi.blending.alphablend_enable = 1;
                pi.blending.src_color_blend_factor = blend_factors[b % blend_factors.size()];
                pi.blending.dst_color_blend_factor = blend_factors[(b / 2) % blend_factors.size()];
                pi.blending.src_alpha_blend_factor = blend_factors[(s + b) % blend_factors.size()];

                cache.UseProgrammableVertexShader(r, vs_setup, pi.vertex_layout);
                cache.UseFragmentShader(r, pi.attachments.color_pixel_format != 0,
                                        pi.attachments.depth_pixel_format != 0);
                cache.PrepareAcceleratedPipelineOrQueueAsync(pi, r);

                if (idx == 1 || (depth_only && !shadow_mode && samples.size() < 2)) {
                    samples.push_back({r, pi, false, false});
                }

                // Periodically flush archive while workers compile; ensure shard rotation at 80
                ++total_queued;
                if (total_queued == 80) {
                    cache.WaitForAsyncWorkers();
                    cache.SaveArchive();
                } else if ((total_queued % 15) == 0) {
                    cache.SaveArchive();
                }
            }

            if (device.SupportsMeshShaders()) {
                // Mix in Lighting-Mesh + FS pipelines
                for (int m = 0; m < 2; ++m) {
                    Pica::RegsInternal rm = base_regs;
                    rm.lighting.disable.Assign(0);
                    rm.texturing.tev_stage4.color_source1.Assign(tev_srcs[s % tev_srcs.size()]);
                    rm.framebuffer.output_merger.alphablend_enable.Assign(1);
                    rm.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
                        blend_factors[m]);
                    Metal::PipelineInfo pi_m = base_hw_pi;
                    pi_m.is_mesh_shader = true;
                    pi_m.blending.alphablend_enable = 1;
                    pi_m.blending.src_color_blend_factor = blend_factors[m];
                    cache.UseProgrammableMeshShader(rm, vs_setup);
                    cache.UseFragmentShader(rm, true, true);
                    cache.PrepareAcceleratedPipelineOrQueueAsync(pi_m, rm);
                    if (s == 0 && m == 0) {
                        samples.push_back({rm, pi_m, true, false});
                    }
                }
                if (s == 0) {
                    Pica::RegsInternal rgs = base_regs;
                    rgs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
                    rgs.pipeline.triangle_topology.Assign(
                        Pica::PipelineRegs::TriangleTopology::Shader);
                    rgs.pipeline.vs_outmap_total_minus_1_a.Assign(0);
                    rgs.pipeline.vs_outmap_total_minus_1_b.Assign(0);
                    rgs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
                    rgs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
                    rgs.pipeline.gs_config.stride_minus_1.Assign(0);
                    rgs.vs.output_mask.Assign(0b1);
                    rgs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
                    rgs.gs.input_to_uniform.Assign(1);
                    rgs.gs.output_mask.Assign(0b1);
                    rgs.rasterizer.vs_output_total.Assign(1);
                    const auto ga =
                        Pica::Shader::Generator::MSL::AnalyzeMeshGeometryShader(rgs, gs_setup);
                    REQUIRE(ga.eligible);
                    REQUIRE(cache.UseProgrammableMeshGeometryShader(rgs, vs_setup, gs_setup, ga));
                    cache.UseFragmentShader(rgs, true, false);
                    Metal::PipelineInfo pi_gs = base_hw_pi;
                    pi_gs.is_mesh_shader = true;
                    pi_gs.is_mesh_gs = true;
                    pi_gs.mesh_gs_uses_object = cache.CurrentMeshGSUsesObjectShader();
                    pi_gs.mesh_gs_payload_bytes = cache.CurrentMeshGSPayloadLength();
                    pi_gs.attachments.depth_pixel_format = 0;
                    cache.PrepareAcceleratedPipelineOrQueueAsync(pi_gs, rgs);
                    samples.push_back({rgs, pi_gs, true, true});
                }
            }
        }

        cache.WaitForAsyncWorkers();
        cache.SaveArchive();
        CHECK(cache.GetArchiveSaveFailureCount() == 0);
        CHECK(cache.GetArchiveRecordFailureCount() == 0);
        CHECK(cache.GetArchiveErrorLog().empty());
        CHECK(cache.GetArchiveSaveSuccessCount() > 0);
    }

    // Verify all written shards open cleanly via LoadMTL4Archive (Metal 4) or
    // newBinaryArchiveWithDescriptor: (Metal 3).
    Metal::ShaderDiskCache verify_dc;
    verify_dc.SetTitleID(kTitleId);
    const bool use_mtl4 = device.SupportsMetal4();
    const auto s1_shards = use_mtl4 ? verify_dc.DiscoverMTL4ArchiveShards()
                                    : verify_dc.DiscoverBinaryArchiveShards();
    INFO("s1_shards count=" << s1_shards.files.size()
                            << " next_r=" << s1_shards.next_render_shard
                            << " next_m=" << s1_shards.next_mesh_shard);
    if (use_mtl4) {
        REQUIRE(s1_shards.files.size() >= 1u);
        CHECK(s1_shards.next_render_shard >= 1u);
    } else {
        REQUIRE(s1_shards.files.size() >= (device.SupportsMeshShaders() ? 3u : 2u));
        CHECK(s1_shards.next_render_shard >= 2u);
    }
    for (const auto& shard_path : s1_shards.files) {
        REQUIRE(fs::exists(shard_path));
        REQUIRE(fs::file_size(shard_path) > 0);
        NSURL* shard_url =
            [NSURL fileURLWithPath:[NSString stringWithUTF8String:shard_path.c_str()]];
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                id<MTL4Archive> loaded = device.LoadMTL4Archive(shard_url);
                CHECK(loaded != nil);
            }
        } else {
            MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
            bdesc.url = shard_url;
            NSError* err = nil;
            id<MTLBinaryArchive> loaded =
                [device.GetDevice() newBinaryArchiveWithDescriptor:bdesc error:&err];
            INFO("Shard: " << shard_path.filename().string()
                           << " err=" << (err ? [[err localizedDescription] UTF8String] : "none"));
            CHECK(err == nil);
            CHECK(loaded != nil);
        }
    }

    // Session 2: Reload all shards, bind cached PSOs with 0 misses, and append new shards
    std::size_t s2_shard_count = 0;
    {
        Metal::Scheduler scheduler{device};
        Metal::PipelineCache reloaded{device, scheduler};
        std::atomic_bool stop{false};
        reloaded.LoadCache(kTitleId, stop, {});

        CHECK(reloaded.WasArchiveLoadedFromDisk());
        CHECK(reloaded.GetArchiveRecordSuccessCount() == 0);
        CHECK(reloaded.GetArchiveSaveSuccessCount() == 0);
        CHECK(reloaded.GetArchiveSaveFailureCount() == 0);
        CHECK(reloaded.GetArchiveRecordFailureCount() == 0);

        for (const auto& sample : samples) {
            const bool has_c = !sample.pi.attachments.shadow_rendering &&
                               sample.pi.attachments.color_pixel_format != 0;
            const bool has_d = sample.pi.attachments.depth_pixel_format != 0;
            auto [rp_key, rp] = make_rp(has_c, has_d);
            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            if (sample.is_mesh_gs) {
                REQUIRE(reloaded.UseProgrammableMeshGeometryShader(sample.regs, vs_setup, gs_setup));
            } else if (sample.is_mesh) {
                REQUIRE(reloaded.UseProgrammableMeshShader(sample.regs, vs_setup));
            } else if (!sample.pi.is_hw_vs) {
                reloaded.UseTrivialVertexShader();
            } else {
                REQUIRE(reloaded.UseProgrammableVertexShader(sample.regs, vs_setup,
                                                             sample.pi.vertex_layout));
            }
            reloaded.UseFragmentShader(sample.regs, has_c, has_d);
            CHECK(reloaded.BindPipeline((__bridge void*)enc, sample.pi, {}, false));
            scheduler.EndEncoding();
        }
        scheduler.Finish();
        CHECK(reloaded.GetCompileMetrics().sync_pipeline_compiles == 0);

        // Append unseen Render + Lighting-Mesh pipelines into new shards of Session 2
        Pica::RegsInternal r_new = base_regs;
        r_new.texturing.tev_stage5.color_source1.Assign(TevSrc::Constant);
        r_new.texturing.tev_stage5.const_r.Assign(222);
        reloaded.UseProgrammableVertexShader(r_new, vs_setup, base_hw_pi.vertex_layout);
        reloaded.UseFragmentShader(r_new, true, true);
        reloaded.PrepareAcceleratedPipelineOrQueueAsync(base_hw_pi, r_new);

        if (device.SupportsMeshShaders()) {
            r_new.lighting.disable.Assign(0);
            Metal::PipelineInfo pi_nm = base_hw_pi;
            pi_nm.is_mesh_shader = true;
            reloaded.UseProgrammableMeshShader(r_new, vs_setup);
            reloaded.UseFragmentShader(r_new, true, true);
            reloaded.PrepareAcceleratedPipelineOrQueueAsync(pi_nm, r_new);
        }

        reloaded.WaitForAsyncWorkers();
        reloaded.SaveArchive();
        CHECK(reloaded.GetArchiveSaveFailureCount() == 0);
        CHECK(reloaded.GetArchiveRecordFailureCount() == 0);
        CHECK(reloaded.GetArchiveErrorLog().empty());
        CHECK(reloaded.GetArchiveSaveSuccessCount() > 0);
        s2_shard_count = use_mtl4 ? verify_dc.DiscoverMTL4ArchiveShards().files.size()
                                  : verify_dc.DiscoverBinaryArchiveShards().files.size();
        CHECK(s2_shard_count > s1_shards.files.size());
    }

    // Session 3: Reload all Session 1 + Session 2 shards -> 0 misses, then verify RemoveBinaryArchives()
    {
        Metal::Scheduler scheduler{device};
        Metal::PipelineCache reloaded2{device, scheduler};
        std::atomic_bool stop{false};
        reloaded2.LoadCache(kTitleId, stop, {});
        CHECK(reloaded2.WasArchiveLoadedFromDisk());
        CHECK(reloaded2.GetArchiveRecordSuccessCount() == 0);
        CHECK(reloaded2.GetArchiveSaveSuccessCount() == 0);
        CHECK(reloaded2.GetArchiveSaveFailureCount() == 0);
        CHECK(reloaded2.GetArchiveRecordFailureCount() == 0);
    }

    verify_dc.RemoveBinaryArchives();
    CHECK(verify_dc.DiscoverBinaryArchiveShards().files.empty());
    CHECK(verify_dc.DiscoverMTL4ArchiveShards().files.empty());
}

TEST_CASE("Metal default settings select Metal API and enable Metal async shaders only",
          "[video_core][metal]") {
#ifdef __APPLE__
    CHECK(Settings::values.graphics_api.GetDefault() == Settings::GraphicsAPI::Metal);
    CHECK(Settings::values.graphics_api.GetValue() == Settings::GraphicsAPI::Metal);
#endif
    CHECK(Settings::values.metal_async_shader_compilation.GetDefault() == true);
    CHECK(Settings::values.metal_async_shader_compilation.GetValue() == true);
    CHECK(Settings::values.async_shader_compilation.GetDefault() == false);
    CHECK(Settings::values.async_shader_compilation.GetValue() == false);
}

namespace {

struct EdgeCaseSettingsGuard {
    std::string shader_dir;
    bool disk_cache;
    bool async_shaders;
    bool hw_shader;
    Settings::AntiAliasingMethod antialiasing;
    Settings::TextureFilter texture_filter;

    EdgeCaseSettingsGuard()
        : shader_dir(FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir)),
          disk_cache(Settings::values.use_disk_shader_cache.GetValue()),
          async_shaders(Settings::values.metal_async_shader_compilation.GetValue()),
          hw_shader(Settings::values.use_hw_shader.GetValue()),
          antialiasing(Settings::values.antialiasing.GetValue()),
          texture_filter(Settings::values.texture_filter.GetValue()) {}

    ~EdgeCaseSettingsGuard() {
        FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, shader_dir);
        Settings::values.use_disk_shader_cache.SetValue(disk_cache);
        Settings::values.metal_async_shader_compilation.SetValue(async_shaders);
        Settings::values.use_hw_shader.SetValue(hw_shader);
        Settings::values.antialiasing.SetValue(antialiasing);
        Settings::values.texture_filter.SetValue(texture_filter);
    }
};

struct EdgeQuadVert {
    float pos[4];
    float col[4];
};

MTLVertexDescriptor* MakeEdgeQuadVertexDescriptor() {
    MTLVertexDescriptor* vdesc = [MTLVertexDescriptor vertexDescriptor];
    vdesc.attributes[0].format = MTLVertexFormatFloat4;
    vdesc.attributes[0].offset = offsetof(EdgeQuadVert, pos);
    vdesc.attributes[0].bufferIndex = 0;
    vdesc.attributes[1].format = MTLVertexFormatFloat4;
    vdesc.attributes[1].offset = offsetof(EdgeQuadVert, col);
    vdesc.attributes[1].bufferIndex = 0;
    vdesc.layouts[0].stride = sizeof(EdgeQuadVert);
    return vdesc;
}

id<MTLFunction> CompileEdgeQuadVertexFunction(Metal::Device& device) {
    NSString* src = @R"(
#include <metal_stdlib>
using namespace metal;
struct VIn {
    float4 pos [[attribute(0)]];
    float4 col [[attribute(1)]];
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
};
vertex VSOut edge_vtx(VIn in [[stage_in]]) {
    VSOut out;
    out.position = in.pos;
    out.primary_color = in.col;
    out.texcoord0 = float2(0.0f);
    out.texcoord1 = float2(0.0f);
    out.texcoord2 = float2(0.0f);
    out.texcoord0_w = 1.0f;
    out.normquat = float4(0.0f, 0.0f, 0.0f, 1.0f);
    out.view = float3(0.0f, 0.0f, 1.0f);
    return out;
}
)";
    id<MTLLibrary> lib = device.CompileShaderLibrary([src UTF8String], "edge_quad_vs");
    return lib != nil ? [lib newFunctionWithName:@"edge_vtx"] : nil;
}

std::array<EdgeQuadVert, 6> MakeEdgeQuadVerts(float x0, float y0, float x1, float y1, float z,
                                              Common::Vec4f color) {
    return {{
        {{x0, y0, z, 1.0f}, {color.r(), color.g(), color.b(), color.a()}},
        {{x1, y0, z, 1.0f}, {color.r(), color.g(), color.b(), color.a()}},
        {{x0, y1, z, 1.0f}, {color.r(), color.g(), color.b(), color.a()}},
        {{x0, y1, z, 1.0f}, {color.r(), color.g(), color.b(), color.a()}},
        {{x1, y0, z, 1.0f}, {color.r(), color.g(), color.b(), color.a()}},
        {{x1, y1, z, 1.0f}, {color.r(), color.g(), color.b(), color.a()}},
    }};
}

struct EdgeDummyResources {
    id<MTLBuffer> lut_buf = nil;
    id<MTLTexture> dummy_2d = nil;
    id<MTLTexture> dummy_shadow = nil;
    id<MTLSamplerState> samp = nil;
};

EdgeDummyResources CreateEdgeDummyResources(Metal::Device& device) {
    EdgeDummyResources r{};
    id<MTLDevice> dev = device.GetDevice();
    r.lut_buf = [dev newBufferWithLength:2048 options:MTLResourceStorageModeShared];
    std::memset([r.lut_buf contents], 0, 2048);

    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:2
                                                          height:2
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    r.dummy_2d = [dev newTextureWithDescriptor:td];
    const std::array<u32, 4> white{0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu};
    [r.dummy_2d replaceRegion:MTLRegionMake2D(0, 0, 2, 2)
                  mipmapLevel:0
                    withBytes:white.data()
                  bytesPerRow:8];

    MTLTextureDescriptor* sd =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead;
    sd.storageMode = MTLStorageModeShared;
    r.dummy_shadow = [dev newTextureWithDescriptor:sd];
    const u32 zero = 0u;
    [r.dummy_shadow replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                      mipmapLevel:0
                        withBytes:&zero
                      bytesPerRow:4];

    MTLSamplerDescriptor* sdesc = [[MTLSamplerDescriptor alloc] init];
    sdesc.minFilter = MTLSamplerMinMagFilterNearest;
    sdesc.magFilter = MTLSamplerMinMagFilterNearest;
    r.samp = [dev newSamplerStateWithDescriptor:sdesc];
    return r;
}

void BindEdgeCommonFragmentResources(id<MTLRenderCommandEncoder> enc,
                                     const Pica::Shader::Generator::FSUniformData& fs_u,
                                     const Pica::Shader::Generator::MSL::MetalFSDynamicUniforms& fs_dyn,
                                     const Pica::Shader::Generator::MSL::MetalUberFSUniforms* uber_uni,
                                     const EdgeDummyResources& dummy,
                                     id<MTLTexture> shadow_px) {
    [enc setFragmentBytes:&fs_u length:sizeof(fs_u) atIndex:0];
    [enc setFragmentBuffer:dummy.lut_buf offset:0 atIndex:1];
    [enc setFragmentBuffer:dummy.lut_buf offset:0 atIndex:2];
    [enc setFragmentBuffer:dummy.lut_buf offset:0 atIndex:3];
    [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
    if (uber_uni != nullptr) {
        [enc setFragmentBytes:uber_uni length:sizeof(*uber_uni) atIndex:5];
    }
    for (u32 i = 0; i < 3; ++i) {
        [enc setFragmentTexture:dummy.dummy_2d atIndex:i];
        [enc setFragmentSamplerState:dummy.samp atIndex:i];
    }
    [enc setFragmentTexture:(shadow_px != nil ? shadow_px : dummy.dummy_shadow) atIndex:3];
    for (u32 i = 4; i <= 8; ++i) {
        [enc setFragmentTexture:dummy.dummy_shadow atIndex:i];
    }
}

Pica::RegsInternal MakeBasicTevPrimaryRegs() {
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;
    Pica::RegsInternal regs{};
    regs.framebuffer.framebuffer.color_format.Assign(
        Pica::FramebufferRegs::ColorFormat::RGBA8);
    regs.framebuffer.framebuffer.allow_color_write.Assign(1);
    regs.framebuffer.output_merger.red_enable.Assign(1);
    regs.framebuffer.output_merger.green_enable.Assign(1);
    regs.framebuffer.output_merger.blue_enable.Assign(1);
    regs.framebuffer.output_merger.alpha_enable.Assign(1);
    regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
    for (auto* st : {&regs.texturing.tev_stage1, &regs.texturing.tev_stage2,
                     &regs.texturing.tev_stage3, &regs.texturing.tev_stage4,
                     &regs.texturing.tev_stage5}) {
        st->color_source1.Assign(TevSource::Previous);
        st->alpha_source1.Assign(TevSource::Previous);
    }
    return regs;
}

} // namespace

TEST_CASE("Metal PicaUberFS shadow rendering eligibility, prewarm, and ROG differential output",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for Shadow UberFS test");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_hw_shader.SetValue(false);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    Pica::RegsInternal shadow_regs = MakeBasicTevPrimaryRegs();
    shadow_regs.framebuffer.output_merger.fragment_operation_mode.Assign(
        Pica::FramebufferRegs::FragmentOperationMode::Shadow);
    // Intentional non-zero fog_mode to verify BuildFSDynamicUniforms clears it for shadow mode.
    shadow_regs.texturing.fog_mode.Assign(Pica::TexturingRegs::FogMode::Fog);

    CHECK_FALSE(CanUseUberFragmentShader(shadow_regs, true, false, false, false));
    CHECK(CanUseUberFragmentShader(shadow_regs, true, false, false, true));

    const std::string non_rog_uber_src = GenerateUberFragmentShader(false);
    CHECK(non_rog_uber_src.find("uber_fs_2d_shadow") == std::string::npos);

    Metal::Scheduler scheduler{device};
    Metal::PipelineCache cache{device, scheduler};
    cache.WaitForAsyncWorkers();
    CHECK(cache.CanUseUberFragmentShader(shadow_regs, false, false) ==
          device.SupportsRasterOrderGroups());

    if (!device.SupportsRasterOrderGroups()) {
        SKIP("Metal Raster Order Groups required for Shadow UberFS GPU execution");
    }

    const std::string rog_uber_src = GenerateUberFragmentShader(true);
    id<MTLLibrary> rog_uber_lib = device.CompileShaderLibrary(rog_uber_src, "shadow_uber_test");
    REQUIRE(rog_uber_lib != nil);
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    id<MTLFunction> uber_shadow_fn =
        device.SpecializeFunction(rog_uber_lib, "uber_fs_2d_shadow", fc_fp16);
    id<MTLFunction> uber_cube_shadow_fn =
        device.SpecializeFunction(rog_uber_lib, "uber_fs_cube_shadow", fc_fp16);
    REQUIRE(uber_shadow_fn != nil);
    REQUIRE(uber_cube_shadow_fn != nil);

    // 1. Verify PipelineCache prewarmed the 2D shadow Uber PSO (0 on-demand compiles).
    {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetWidth = 16;
        rp.renderTargetHeight = 16;
        rp.defaultRasterSampleCount = 1;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = cache.DummyShadowTexture();

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        cache.UseTrivialVertexShader();
        cache.UseFragmentShader(shadow_regs, false, false);

        Metal::PipelineInfo pi{};
        pi.is_hw_vs = false;
        pi.attachments.shadow_rendering = 1;
        pi.attachments.sample_count = 1;

        bool used_uber = false;
        REQUIRE(cache.BindPipeline((__bridge void*)enc, pi, {}, shadow_regs, false, false,
                                   &used_uber));
        CHECK(used_uber);
        const auto m = cache.GetCompileMetrics();
        CHECK(m.uber_ondemand_pso_compiles == 0);
        CHECK(m.uber_fallback_draws == 1);
        scheduler.EndEncoding();
        scheduler.Finish();
        cache.WaitForAsyncWorkers();
    }

    // 2. Differential GPU verification against specialized ROG shadow fragment shader.
    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = true;
    profile.has_fragment_shader_interlock = true;
    Pica::Shader::FSConfig spec_cfg{shadow_regs, false, true};
    const std::string spec_src = GenerateFragmentShader(spec_cfg, MetalBlendConfig{}, profile);
    id<MTLLibrary> spec_lib =
        device.CompileShaderLibrary(ExtractFSUniformCheckShader(spec_src), "shadow_spec_test");
    REQUIRE(spec_lib != nil);
    id<MTLFunction> spec_fn = [spec_lib newFunctionWithName:@"fragment_main"];
    REQUIRE(spec_fn != nil);

    id<MTLFunction> vs_fn = CompileEdgeQuadVertexFunction(device);
    REQUIRE(vs_fn != nil);
    MTLVertexDescriptor* vdesc = MakeEdgeQuadVertexDescriptor();

    auto build_shadow_pso = [&](id<MTLFunction> fn) {
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs_fn;
        desc.fragmentFunction = fn;
        desc.vertexDescriptor = vdesc;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatInvalid;
        desc.depthAttachmentPixelFormat = MTLPixelFormatInvalid;
        desc.stencilAttachmentPixelFormat = MTLPixelFormatInvalid;
        desc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&err];
        INFO("Shadow PSO err: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);
        return pso;
    };

    id<MTLRenderPipelineState> spec_pso = build_shadow_pso(spec_fn);
    id<MTLRenderPipelineState> uber_pso = build_shadow_pso(uber_shadow_fn);

    constexpr u32 kDim = 16;
    auto make_shadow_tex = [&]() {
        MTLTextureDescriptor* d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        d.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        d.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [device.GetDevice() newTextureWithDescriptor:d];
        // Initialize ref_z = 0x800000, ref_s = 0xD0 across the whole texture.
        std::vector<u32> init(kDim * kDim, (0x800000u << 8u) | 0xD0u);
        [tex replaceRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0
                 withBytes:init.data()
               bytesPerRow:kDim * sizeof(u32)];
        return tex;
    };

    id<MTLTexture> tex_spec = make_shadow_tex();
    id<MTLTexture> tex_uber = make_shadow_tex();
    const EdgeDummyResources dummy = CreateEdgeDummyResources(device);

    FSUniformData fs_u{};
    fs_u.depth_scale = -1.0f;
    fs_u.depth_offset = 0.0f;
    fs_u.shadow_bias_constant = 1.0f;
    fs_u.shadow_bias_linear = 0.5f;
    fs_u.fog_color = {0.9f, 0.1f, 0.2f};
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }

    const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(shadow_regs, false, false, true);
    CHECK(fs_dyn.fog_mode == 0u);
    const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(shadow_regs, false, false);

    // Left half writes stencil=0 (depth update path), right half writes stencil>0 (biased attenuation).
    const auto quad_depth_update =
        MakeEdgeQuadVerts(-1.0f, -1.0f, 0.0f, 1.0f, 0.25f, Common::Vec4f{0.0f, 0.0f, 0.0f, 1.0f});
    const auto quad_stencil_atten =
        MakeEdgeQuadVerts(0.0f, -1.0f, 1.0f, 1.0f, 0.25f, Common::Vec4f{0.0f, 0.4f, 0.0f, 1.0f});

    auto exec_shadow = [&](id<MTLTexture> target, id<MTLRenderPipelineState> pso, bool bind_uber) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.renderTargetWidth = kDim;
        rp.renderTargetHeight = kDim;
        rp.defaultRasterSampleCount = 1;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge const void*)target;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        BindEdgeCommonFragmentResources(enc, fs_u, fs_dyn, bind_uber ? &uber_uni : nullptr, dummy,
                                        target);
        [enc setVertexBytes:quad_depth_update.data()
                     length:sizeof(quad_depth_update)
                    atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        [enc setVertexBytes:quad_stencil_atten.data()
                     length:sizeof(quad_stencil_atten)
                    atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();
    };

    exec_shadow(tex_spec, spec_pso, false);
    exec_shadow(tex_uber, uber_pso, true);

    std::vector<u32> out_spec(kDim * kDim);
    std::vector<u32> out_uber(kDim * kDim);
    [tex_spec getBytes:out_spec.data()
           bytesPerRow:kDim * sizeof(u32)
            fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
           mipmapLevel:0];
    [tex_uber getBytes:out_uber.data()
           bytesPerRow:kDim * sizeof(u32)
            fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
           mipmapLevel:0];

    CHECK(out_uber == out_spec);
    // Verify both shadow paths actually modified the R32Uint target cleanly.
    const u32 left_px = out_uber[8 * kDim + 2];
    const u32 right_px = out_uber[8 * kDim + 12];
    CHECK((left_px & 0xFFu) == 0xD0u);
    CHECK((left_px >> 8u) < 0x800000u);
    CHECK((right_px >> 8u) == 0x800000u);
    CHECK((right_px & 0xFFu) < 0xD0u);
}

TEST_CASE("Metal PicaUberFS FogMode::Gas eligibility, hash separation, and pixel parity",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using FogMode = Pica::TexturingRegs::FogMode;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for Gas Fog UberFS test");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_disk_shader_cache.SetValue(false);

    Pica::RegsInternal gas_regs = MakeBasicTevPrimaryRegs();
    gas_regs.texturing.fog_mode.Assign(FogMode::Gas);
    gas_regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
    gas_regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::GreaterThan);
    gas_regs.framebuffer.output_merger.alpha_test.ref.Assign(64);
    gas_regs.framebuffer.output_merger.alphablend_enable.Assign(1);
    gas_regs.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(BlendEquation::Add);
    gas_regs.framebuffer.output_merger.alpha_blending.blend_equation_a.Assign(BlendEquation::Add);
    gas_regs.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
        BlendFactor::SourceAlpha);
    gas_regs.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
        BlendFactor::OneMinusSourceAlpha);
    gas_regs.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::One);
    gas_regs.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);

    CHECK(CanUseUberFragmentShader(gas_regs, true, true, false, false));

    Metal::Scheduler scheduler{device};
    Metal::PipelineCache cache{device, scheduler};
    CHECK(cache.CanUseUberFragmentShader(gas_regs, true, false));

    Pica::RegsInternal none_regs = gas_regs;
    none_regs.texturing.fog_mode.Assign(FogMode::None);
    cache.UseFragmentShader(none_regs, true, false);
    const u64 none_hash = cache.CurrentFragmentShaderHash();
    cache.UseFragmentShader(gas_regs, true, false);
    CHECK(cache.CurrentFragmentShaderHash() != none_hash);

    // Compile specialized MSL FS and PicaUberFS and compare RGBA8 pixel output.
    const std::string uber_src = GenerateUberFragmentShader(false);
    id<MTLLibrary> uber_lib = device.CompileShaderLibrary(uber_src, "gas_uber_test");
    REQUIRE(uber_lib != nil);
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    id<MTLFunction> uber_fn =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color", fc_fp16);
    REQUIRE(uber_fn != nil);

    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = true;
    Pica::Shader::FSConfig spec_cfg{gas_regs, true, true};
    MetalBlendConfig spec_blend{};
    spec_blend.alphablend_enable = 1;
    spec_blend.has_color_attachment = 1;
    spec_blend.has_depth_attachment = 0;
    spec_blend.color_blend_eq = BlendEquation::Add;
    spec_blend.alpha_blend_eq = BlendEquation::Add;
    spec_blend.src_color_factor = BlendFactor::SourceAlpha;
    spec_blend.dst_color_factor = BlendFactor::OneMinusSourceAlpha;
    spec_blend.src_alpha_factor = BlendFactor::One;
    spec_blend.dst_alpha_factor = BlendFactor::Zero;
    const std::string spec_src = GenerateFragmentShader(spec_cfg, spec_blend, profile);
    id<MTLLibrary> spec_lib =
        device.CompileShaderLibrary(ExtractFSUniformCheckShader(spec_src), "gas_spec_test");
    REQUIRE(spec_lib != nil);
    id<MTLFunction> spec_fn = [spec_lib newFunctionWithName:@"fragment_main"];
    REQUIRE(spec_fn != nil);

    id<MTLFunction> vs_fn = CompileEdgeQuadVertexFunction(device);
    REQUIRE(vs_fn != nil);
    MTLVertexDescriptor* vdesc = MakeEdgeQuadVertexDescriptor();

    auto build_color_pso = [&](id<MTLFunction> fn, bool is_uber) {
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs_fn;
        desc.fragmentFunction = fn;
        desc.vertexDescriptor = vdesc;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
        if (is_uber) {
            desc.colorAttachments[0].blendingEnabled = NO;
        } else {
            desc.colorAttachments[0].blendingEnabled = YES;
            desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
            desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
            desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
            desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceAlpha;
            desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
            desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
        }
        desc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&err];
        REQUIRE(pso != nil);
        return pso;
    };

    id<MTLRenderPipelineState> spec_pso = build_color_pso(spec_fn, false);
    id<MTLRenderPipelineState> uber_pso = build_color_pso(uber_fn, true);

    constexpr u32 kDim = 16;
    auto make_rt = [&]() {
        MTLTextureDescriptor* d =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        d.storageMode = MTLStorageModeShared;
        return [device.GetDevice() newTextureWithDescriptor:d];
    };
    id<MTLTexture> rt_spec = make_rt();
    id<MTLTexture> rt_uber = make_rt();
    const EdgeDummyResources dummy = CreateEdgeDummyResources(device);

    FSUniformData fs_u{};
    fs_u.alphatest_ref = 64;
    fs_u.fog_color = {0.0f, 1.0f, 1.0f};
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(gas_regs, true, false, true);
    const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(gas_regs, 0xFu, true, false);
    const auto quad =
        MakeEdgeQuadVerts(-1.0f, -1.0f, 1.0f, 1.0f, 0.5f, Common::Vec4f{0.8f, 0.2f, 0.4f, 0.5f});

    auto exec_color = [&](id<MTLTexture> rt, id<MTLRenderPipelineState> pso, bool bind_uber) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.6, 0.8, 1.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge const void*)rt;
        rp_key.color.has_clear = true;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        BindEdgeCommonFragmentResources(enc, fs_u, fs_dyn, bind_uber ? &uber_uni : nullptr, dummy,
                                        nil);
        [enc setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();
    };

    exec_color(rt_spec, spec_pso, false);
    exec_color(rt_uber, uber_pso, true);

    std::vector<u8> px_spec(kDim * kDim * 4);
    std::vector<u8> px_uber(kDim * kDim * 4);
    [rt_spec getBytes:px_spec.data()
          bytesPerRow:kDim * 4
           fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
          mipmapLevel:0];
    [rt_uber getBytes:px_uber.data()
          bytesPerRow:kDim * 4
           fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
          mipmapLevel:0];

    CHECK(px_uber == px_spec);
    CHECK(px_uber[0] > 100);
}

TEST_CASE("Metal PicaUberFS MSAA prewarming, FB-Fetch draw, and resolve parity",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator::MSL;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch() || !device.SupportsSampleCount(4)) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch and 4x MSAA required");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_hw_shader.SetValue(false);

    Pica::RegsInternal regs_opaque = MakeBasicTevPrimaryRegs();
    Pica::RegsInternal regs_blend = regs_opaque;
    regs_blend.framebuffer.output_merger.alphablend_enable.Assign(1);
    regs_blend.framebuffer.output_merger.alpha_blending.blend_equation_rgb.Assign(
        BlendEquation::Add);
    regs_blend.framebuffer.output_merger.alpha_blending.blend_equation_a.Assign(BlendEquation::Add);
    regs_blend.framebuffer.output_merger.alpha_blending.factor_source_rgb.Assign(
        BlendFactor::SourceAlpha);
    regs_blend.framebuffer.output_merger.alpha_blending.factor_dest_rgb.Assign(
        BlendFactor::OneMinusSourceAlpha);
    regs_blend.framebuffer.output_merger.alpha_blending.factor_source_a.Assign(BlendFactor::One);
    regs_blend.framebuffer.output_merger.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);

    // 1. Verify PipelineCache constructor prewarms configured MSAA sample count via Stage 2.
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::MSAAx4);
    {
        Metal::Scheduler sched{device};
        Metal::PipelineCache auto_cache{device, sched};
        auto_cache.WaitForAsyncWorkers();

        MTLTextureDescriptor* md =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:8
                                                              height:8
                                                           mipmapped:NO];
        md.textureType = MTLTextureType2DMultisample;
        md.sampleCount = 4;
        md.usage = MTLTextureUsageRenderTarget;
        md.storageMode = MTLStorageModePrivate;
        id<MTLTexture> msaa_rt = [device.GetDevice() newTextureWithDescriptor:md];

        MTLTextureDescriptor* rd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:8
                                                              height:8
                                                           mipmapped:NO];
        rd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rd.storageMode = MTLStorageModeShared;
        id<MTLTexture> res_rt = [device.GetDevice() newTextureWithDescriptor:rd];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = msaa_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        rp.colorAttachments[0].resolveTexture = res_rt;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge const void*)msaa_rt;
        rp_key.color.has_clear = true;

        id<MTLRenderCommandEncoder> enc = sched.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        auto_cache.UseTrivialVertexShader();
        auto_cache.UseFragmentShader(regs_opaque, true, false);
        Metal::PipelineInfo pi{};
        pi.is_hw_vs = false;
        pi.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        pi.attachments.sample_count = 4;
        bool used_uber = false;
        REQUIRE(auto_cache.BindPipeline((__bridge void*)enc, pi, {}, regs_opaque, false, false,
                                        &used_uber));
        CHECK(used_uber);
        CHECK(auto_cache.GetCompileMetrics().uber_ondemand_pso_compiles == 0);
        sched.EndEncoding();
        sched.Finish();
        auto_cache.WaitForAsyncWorkers();
    }

    // 2. Verify EnsureUberPipelinesPrewarmed(4) and real MSAA FB-Fetch draw + resolve under MTL_DEBUG_LAYER.
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);
    Metal::Scheduler sched{device};
    Metal::PipelineCache msaa_cache{device, sched};
    msaa_cache.EnsureUberPipelinesPrewarmed(4);

    constexpr u32 kDim = 16;
    MTLTextureDescriptor* msaa_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    msaa_desc.textureType = MTLTextureType2DMultisample;
    msaa_desc.sampleCount = 4;
    msaa_desc.usage = MTLTextureUsageRenderTarget;
    msaa_desc.storageMode = MTLStorageModePrivate;
    id<MTLTexture> msaa_color = [device.GetDevice() newTextureWithDescriptor:msaa_desc];

    MTLTextureDescriptor* resolve_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    resolve_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    resolve_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> resolved_color = [device.GetDevice() newTextureWithDescriptor:resolve_desc];

    struct TrivialHWVert {
        float position[4];
        float color[4];
        float tex_coord0[2];
        float tex_coord1[2];
        float tex_coord2[2];
        float tex_coord0_w;
        float normquat[4];
        float view[3];
    };
    auto make_trivial_quad = [](float x0, float y0, float x1, float y1, Common::Vec4f c) {
        auto v = [&](float x, float y) {
            return TrivialHWVert{
                .position = {x, y, -0.5f, 1.0f},
                .color = {c.r(), c.g(), c.b(), c.a()},
                .tex_coord0 = {0.0f, 0.0f},
                .tex_coord1 = {0.0f, 0.0f},
                .tex_coord2 = {0.0f, 0.0f},
                .tex_coord0_w = 1.0f,
                .normquat = {0.0f, 0.0f, 0.0f, 1.0f},
                .view = {0.0f, 0.0f, 1.0f},
            };
        };
        return std::array<TrivialHWVert, 6>{
            v(x0, y0), v(x1, y0), v(x0, y1), v(x0, y1), v(x1, y0), v(x1, y1),
        };
    };

    Pica::Shader::Generator::VSUniformData vs_u{};
    vs_u.enable_clip1 = 0;
    vs_u.flip_viewport = 1;
    Pica::Shader::Generator::FSUniformData fs_u{};
    fs_u.depth_scale = -1.0f;
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    const EdgeDummyResources dummy = CreateEdgeDummyResources(device);

    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = msaa_color;
    rp.colorAttachments[0].loadAction = MTLLoadActionClear;
    rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
    rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
    rp.colorAttachments[0].resolveTexture = resolved_color;
    Metal::RenderPassKey rp_key{};
    rp_key.color.texture = (__bridge const void*)msaa_color;
    rp_key.color.has_clear = true;

    id<MTLRenderCommandEncoder> enc = sched.BeginRenderPass(rp_key, rp, false);
    REQUIRE(enc != nil);

    Metal::PipelineInfo pi{};
    pi.is_hw_vs = false;
    pi.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    pi.attachments.sample_count = 4;
    pi.blending.color_write_mask = 0xFu;

    msaa_cache.UseTrivialVertexShader();

    // Draw 1: full-screen opaque quad [0.2, 0.8, 0.4, 1.0].
    msaa_cache.UseFragmentShader(regs_opaque, true, false);
    bool used_uber1 = false;
    REQUIRE(msaa_cache.BindPipeline((__bridge void*)enc, pi, {}, regs_opaque, false, false,
                                    &used_uber1));
    CHECK(used_uber1);
    const auto q1 =
        make_trivial_quad(-1.0f, -1.0f, 1.0f, 1.0f, Common::Vec4f{0.2f, 0.8f, 0.4f, 1.0f});
    const auto dyn1 = BuildFSDynamicUniforms(regs_opaque, true, false, true);
    const auto uber1 = BuildUberFSUniforms(regs_opaque, 0xFu, true, false);
    [enc setVertexBytes:q1.data() length:sizeof(q1) atIndex:0];
    [enc setVertexBytes:&vs_u length:sizeof(vs_u) atIndex:16];
    BindEdgeCommonFragmentResources(enc, fs_u, dyn1, &uber1, dummy, nil);
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

    // Draw 2: right-half alpha-blended quad [1.0, 0.0, 0.0, 0.5] reading MSAA dst_color via [[color(0)]].
    msaa_cache.UseFragmentShader(regs_blend, true, false);
    pi.blending.alphablend_enable = 1;
    pi.blending.shader_blend_or_logic_op = 1;
    bool used_uber2 = false;
    REQUIRE(msaa_cache.BindPipeline((__bridge void*)enc, pi, {}, regs_blend, false, false,
                                    &used_uber2));
    CHECK(used_uber2);
    const auto q2 =
        make_trivial_quad(0.0f, -1.0f, 1.0f, 1.0f, Common::Vec4f{1.0f, 0.0f, 0.0f, 0.5f});
    const auto dyn2 = BuildFSDynamicUniforms(regs_blend, true, false, true);
    const auto uber2 = BuildUberFSUniforms(regs_blend, 0xFu, true, false);
    [enc setVertexBytes:q2.data() length:sizeof(q2) atIndex:0];
    [enc setVertexBytes:&vs_u length:sizeof(vs_u) atIndex:16];
    BindEdgeCommonFragmentResources(enc, fs_u, dyn2, &uber2, dummy, nil);
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

    CHECK(msaa_cache.GetCompileMetrics().uber_ondemand_pso_compiles == 0);
    sched.EndEncoding();
    sched.Finish();
    msaa_cache.WaitForAsyncWorkers();

    std::vector<u8> resolved_px(kDim * kDim * 4);
    [resolved_color getBytes:resolved_px.data()
                 bytesPerRow:kDim * 4
                  fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                 mipmapLevel:0];

    const std::size_t left_off = (8 * kDim + 2) * 4;
    const std::size_t right_off = (8 * kDim + 12) * 4;
    CHECK(std::abs(int(resolved_px[left_off + 0]) - 51) <= 1);
    CHECK(std::abs(int(resolved_px[left_off + 1]) - 204) <= 1);
    CHECK(std::abs(int(resolved_px[left_off + 2]) - 102) <= 1);
    CHECK(resolved_px[left_off + 3] == 255);

    // Right half: src(1.0, 0.0, 0.0, 0.5) over dst(0.2, 0.8, 0.4, 1.0) -> [0.6, 0.4, 0.2, 0.5] -> [153, 102, 51, 128].
    CHECK(std::abs(int(resolved_px[right_off + 0]) - 153) <= 2);
    CHECK(std::abs(int(resolved_px[right_off + 1]) - 102) <= 2);
    CHECK(std::abs(int(resolved_px[right_off + 2]) - 51) <= 2);
    CHECK(std::abs(int(resolved_px[right_off + 3]) - 128) <= 2);
}

TEST_CASE("Metal BlitHelper prewarms base pipelines and avoids hot on-demand compiles",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.texture_filter.SetValue(Settings::TextureFilter::NoFilter);

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};
    Metal::BlitHelper& blit_helper = runtime.GetBlitHelper();

    const std::size_t expected_min = device.SupportsPacked16BitFormats() ? 14u : 8u;
    REQUIRE(blit_helper.GetCachedRenderPipelineCount() >= expected_min);
    const std::size_t prewarmed_count = blit_helper.GetCachedRenderPipelineCount();

    VideoCore::SurfaceParams params{};
    params.addr = Memory::VRAM_PADDR;
    params.width = 16;
    params.height = 16;
    params.stride = 16;
    params.levels = 1;
    params.res_scale = 1;
    params.sample_count = 1;
    params.is_tiled = false;
    params.texture_type = VideoCore::TextureType::Texture2D;
    params.pixel_format = VideoCore::PixelFormat::RGBA8;
    params.type = VideoCore::SurfaceType::Color;
    params.UpdateParams();

    Metal::Surface src{runtime, params};
    Metal::Surface dst{runtime, params};

    const u32 byte_size = 16 * 16 * 4;
    const VideoCore::StagingData up = runtime.FindStaging(byte_size, true);
    for (u32 i = 0; i < 16 * 16; ++i) {
        up.mapped[i * 4 + 0] = 0x11;
        up.mapped[i * 4 + 1] = 0x22;
        up.mapped[i * 4 + 2] = 0x33;
        up.mapped[i * 4 + 3] = 0xFF;
    }
    const VideoCore::BufferTextureCopy copy_info{
        .buffer_offset = up.offset,
        .buffer_size = byte_size,
        .texture_rect = params.GetRect(),
        .texture_level = 0,
    };
    src.Upload(copy_info, up);

    const VideoCore::TextureBlit full_blit{
        .src_level = 0,
        .dst_level = 0,
        .src_layer = 0,
        .dst_layer = 0,
        .src_rect = params.GetRect(),
        .dst_rect = params.GetRect(),
    };
    REQUIRE(blit_helper.BlitColor(src, dst, full_blit));

    // Strictly sub-rect clear so ClearSubRect executes the clear_vs / clear_color_fs pipeline.
    VideoCore::TextureClear sub_clear{};
    sub_clear.texture_level = 0;
    sub_clear.texture_layer = 0;
    sub_clear.texture_rect = Common::Rectangle<u32>{4, 12, 12, 4};
    sub_clear.value.color = Common::Vec4f{1.0f, 0.0f, 0.5f, 1.0f};
    blit_helper.ClearSubRect(dst, sub_clear, false);

    CHECK(blit_helper.GetCachedRenderPipelineCount() == prewarmed_count);

    const VideoCore::StagingData down = runtime.FindStaging(byte_size, false);
    const VideoCore::BufferTextureCopy dl_info{
        .buffer_offset = down.offset,
        .buffer_size = byte_size,
        .texture_rect = params.GetRect(),
        .texture_level = 0,
    };
    dst.Download(dl_info, down);

    const std::size_t corner_off = (0 * 16 + 0) * 4;
    CHECK(down.mapped[corner_off + 0] == 0x11);
    CHECK(down.mapped[corner_off + 1] == 0x22);
    CHECK(down.mapped[corner_off + 2] == 0x33);
    CHECK(down.mapped[corner_off + 3] == 0xFF);

    const std::size_t center_off = (6 * 16 + 6) * 4;
    CHECK(down.mapped[center_off + 0] == 255);
    CHECK(down.mapped[center_off + 1] == 0);
    CHECK(std::abs(int(down.mapped[center_off + 2]) - 128) <= 1);
    CHECK(down.mapped[center_off + 3] == 255);

    // Also verify active texture filter PSOs are prewarmed when enabled in settings.
    Settings::values.texture_filter.SetValue(Settings::TextureFilter::Bicubic);
    {
        Metal::TextureRuntime bicubic_rt{device, scheduler};
        CHECK(bicubic_rt.GetBlitHelper().GetCachedRenderPipelineCount() >= prewarmed_count + 1);
    }
    Settings::values.texture_filter.SetValue(Settings::TextureFilter::Anime4K);
    {
        Metal::TextureRuntime a4k_rt{device, scheduler};
        CHECK(a4k_rt.GetBlitHelper().GetCachedRenderPipelineCount() >= prewarmed_count + 3);
    }
}

TEST_CASE("MSL Decompiler CompileStateMachine IF+LOOP and external END parity",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    auto patch_src1_al = [](Pica::ShaderSetup& setup, u32 pc) {
        nihstro::Instruction instr{};
        instr.hex = setup.GetProgramCode()[pc];
        instr.common.address_register_index.Assign(3); // 3 -> aL
        setup.UpdateProgramCode(pc, instr.hex);
    };

    auto eval_gpu_and_cpu = [&](Pica::ShaderSetup& setup,
                                const std::array<u32, 16>& output_map,
                                std::array<std::array<float, 4>, 7>& out_gpu,
                                std::array<std::array<float, 4>, 7>& out_cpu,
                                int& out_gpu_al, int& out_cpu_al, std::string& out_msl) {
        out_msl = MSL::DecompileProgram(setup.GetProgramCode(), setup.GetSwizzleData(), 0,
                                        output_map, false);
        const std::string src = R"(
#include <metal_stdlib>
using namespace metal;
struct VSPicaUniformData {
    uint b;
    uint4 i[4];
    float4 f[96];
};
struct VSState {
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[7];
    int3 address_registers;
    bool2 conditional_code;
};
)" + out_msl + R"(
kernel void eval_test(constant VSPicaUniformData& u [[buffer(0)]],
                      device float4* out_regs [[buffer(1)]],
                      device int4* out_addr [[buffer(2)]]) {
    VSState state;
    state.uniforms = &u;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {
        state.reg_in[i] = float4(0.0f);
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 7u; ++i) {
        state.reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    exec_shader(state);
    for (uint i = 0u; i < 7u; ++i) {
        out_regs[i] = state.reg_out[i];
    }
    out_addr[0] = int4(state.address_registers, 0);
}
)";
        id<MTLLibrary> lib = device.CompileShaderLibrary(src, "decompiler_sm_test");
        REQUIRE(lib != nil);
        id<MTLFunction> fn = [lib newFunctionWithName:@"eval_test"];
        REQUIRE(fn != nil);
        NSError* err = nil;
        id<MTLComputePipelineState> cps =
            [device.GetDevice() newComputePipelineStateWithFunction:fn error:&err];
        REQUIRE(cps != nil);

        VSPicaUniformData u{};
        u.SetFromRegs(setup);
        id<MTLBuffer> ubuf = [device.GetDevice() newBufferWithBytes:&u
                                                             length:sizeof(u)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> rbuf =
            [device.GetDevice() newBufferWithLength:7 * sizeof(float) * 4
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> abuf = [device.GetDevice() newBufferWithLength:sizeof(int) * 4
                                                             options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> q = [device.GetDevice() newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps];
        [ce setBuffer:ubuf offset:0 atIndex:0];
        [ce setBuffer:rbuf offset:0 atIndex:1];
        [ce setBuffer:abuf offset:0 atIndex:2];
        [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::memcpy(out_gpu.data(), [rbuf contents], sizeof(out_gpu));
        struct {
            int x, y, z, w;
        } addr_val{};
        std::memcpy(&addr_val, [abuf contents], sizeof(addr_val));
        out_gpu_al = addr_val.z;

        Pica::Shader::InterpreterEngine interpreter;
        Pica::ShaderUnit cpu_unit{};
        const Common::Vec4<Pica::f24> init_vec{Pica::f24::Zero(), Pica::f24::Zero(),
                                               Pica::f24::Zero(), Pica::f24::One()};
        cpu_unit.temporary.fill(init_vec);
        cpu_unit.output[0].fill(init_vec);
        interpreter.SetupBatch(setup, 0);
        interpreter.Run(setup, cpu_unit);
        out_cpu_al = cpu_unit.address_registers[2];
        for (u32 o = 0; o < 7; ++o) {
            for (u32 r = 0; r < 16; ++r) {
                if (output_map[r] == o) {
                    const auto& v = cpu_unit.output[0][r];
                    out_cpu[o] = {v.x.ToFloat32(), v.y.ToFloat32(), v.z.ToFloat32(),
                                  v.w.ToFloat32()};
                }
            }
        }
    };

    SECTION("LOOP at end of IF then-branch (loop_end == else_addr) runs all iterations and updates aL") {
        Pica::ShaderSetup setup;
        LoadAsmIntoSetup(setup, {
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(10)}, // 0: acc = 0
            {OpCode::Id::NOP},                                                                // 1: JMPU b1 -> 7
            {OpCode::Id::NOP},                                                                // 2: IFU b0 else=5 end=5
            {OpCode::Id::NOP},                                                                // 3: LOOP i0 -> dest=4 (loop_end=5 == else_addr)
            {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(0),
             SourceRegister::MakeTemporary(0)},                                               // 4: r0 += c[0 + aL]
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)}, // 5: o0 = sum
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(0)},     // 6: o1 = c[0 + post_loop_aL]
            {OpCode::Id::NOP},                                                                // 7
            {OpCode::Id::END},                                                                // 8
        });
        setup.UpdateProgramCode(1, MakeFlowInstr(OpCode::Id::JMPU, 7, 0, 1).hex);
        setup.UpdateProgramCode(2, MakeFlowInstr(OpCode::Id::IFU, 5, 0, 0).hex);
        setup.UpdateProgramCode(3, MakeFlowInstr(OpCode::Id::LOOP, 4, 0, 0).hex);
        patch_src1_al(setup, 4);
        patch_src1_al(setup, 6);

        setup.uniforms.b[0] = true;
        setup.uniforms.b[1] = false;
        setup.uniforms.i[0] = {2, 1, 2, 0}; // 3 iterations: aL = 1, 3, 5 -> exits with aL = 7
        setup.uniforms.f[1] = {Pica::f24::FromFloat32(1.0f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::Zero()};
        setup.uniforms.f[3] = {Pica::f24::FromFloat32(10.0f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::Zero()};
        setup.uniforms.f[5] = {Pica::f24::FromFloat32(100.0f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::Zero()};
        setup.uniforms.f[7] = {Pica::f24::FromFloat32(77.0f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::Zero()};
        setup.uniforms.f[10] = {Pica::f24::Zero(), Pica::f24::Zero(), Pica::f24::Zero(),
                                Pica::f24::Zero()};

        std::array<u32, 16> omap{};
        omap.fill(0xFFFFFFFFu);
        omap[0] = 0;
        omap[1] = 1;

        std::array<std::array<float, 4>, 7> gpu_out{}, cpu_out{};
        int gpu_al = -1, cpu_al = -1;
        std::string msl;
        eval_gpu_and_cpu(setup, omap, gpu_out, cpu_out, gpu_al, cpu_al, msl);

        CHECK(msl.find("const uint next_pc = block_end_pc + 1u;") != std::string::npos);
        CHECK(msl.find("if_stack[if_sp - 1u].x == next_pc") != std::string::npos);
        CHECK(msl.find("loop_stack[loop_sp - 1u].y == next_pc") != std::string::npos);
        CHECK(gpu_al == 7);
        CHECK(gpu_al == cpu_al);
        CHECK(gpu_out[0][0] == Catch::Approx(111.0f));
        CHECK(gpu_out[0][0] == Catch::Approx(cpu_out[0][0]));
        CHECK(gpu_out[1][0] == Catch::Approx(77.0f));
        CHECK(gpu_out[1][0] == Catch::Approx(cpu_out[1][0]));
    }

    SECTION("JMPC/JMPU from CALL subroutine to external END returns true and halts shader") {
        Pica::ShaderSetup setup;
        LoadAsmIntoSetup(setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)}, // 0: o0 = c0
            {OpCode::Id::NOP},                                                            // 1: CALL 5..10
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(1)}, // 2: caller fallback (c1)
            {OpCode::Id::NOP},                                                            // 3
            {OpCode::Id::END},                                                            // 4: external END (< sub.begin)
            {OpCode::Id::NOP},                                                            // 5: JMPU b0 -> 8 (internal unstructured jump)
            {OpCode::Id::NOP},                                                            // 6: JMPU b1 -> 4 (external END < sub.begin)
            {OpCode::Id::NOP},                                                            // 7: JMPU b2 -> 10 (external END == sub.end)
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeFloat(2)}, // 8
            {OpCode::Id::NOP},                                                            // 9: normal sub return
            {OpCode::Id::END},                                                            // 10: external END (== sub.end)
        });
        setup.UpdateProgramCode(1, MakeFlowInstr(OpCode::Id::CALL, 5, 5).hex);
        setup.UpdateProgramCode(5, MakeFlowInstr(OpCode::Id::JMPU, 8, 0, 0).hex);
        setup.UpdateProgramCode(6, MakeFlowInstr(OpCode::Id::JMPU, 4, 0, 1).hex);
        setup.UpdateProgramCode(7, MakeFlowInstr(OpCode::Id::JMPU, 10, 0, 2).hex);

        setup.uniforms.f[0] = {Pica::f24::FromFloat32(0.25f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::One()};
        setup.uniforms.f[1] = {Pica::f24::FromFloat32(0.90f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::One()};
        setup.uniforms.f[2] = {Pica::f24::FromFloat32(0.50f), Pica::f24::Zero(), Pica::f24::Zero(),
                               Pica::f24::One()};

        std::array<u32, 16> omap{};
        omap.fill(0xFFFFFFFFu);
        omap[0] = 0;
        omap[1] = 1;

        for (int mode = 0; mode < 3; ++mode) {
            setup.uniforms.b.fill(false);
            if (mode == 1) {
                setup.uniforms.b[1] = true; // sub jumps to pc=4 (external END < sub.begin)
            } else if (mode == 2) {
                setup.uniforms.b[2] = true; // sub jumps to pc=10 (external END == sub.end)
            }

            std::array<std::array<float, 4>, 7> gpu_out{}, cpu_out{};
            int gpu_al = -1, cpu_al = -1;
            std::string msl;
            eval_gpu_and_cpu(setup, omap, gpu_out, cpu_out, gpu_al, cpu_al, msl);

            CHECK(msl.find("case 4097u: return true;") != std::string::npos);
            CHECK(msl.find("pc = 4096u;") != std::string::npos);
            if (mode == 0) {
                CHECK(gpu_out[0][0] == Catch::Approx(0.90f));
            } else {
                CHECK(gpu_out[0][0] == Catch::Approx(0.25f));
            }
            CHECK(gpu_out[0][0] == Catch::Approx(cpu_out[0][0]));
        }
    }
}

TEST_CASE("MSL Decompiler reachability and basic-block grouping", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    constexpr u32 kMainB = 0x100;
    constexpr u32 kProgramWords = 512;

    // Shader A at 0x00: JMPU at 0x10 with two straight-line ALU runs on either side of the jump.
    Pica::ShaderSetup setup;
    LoadAsmIntoSetup(setup, {
        {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(0)}, // 0x00
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x01
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x02
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x03
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x04
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x05
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x06
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x07
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x08
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x09
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x0a
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x0b
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x0c
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x0d
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x0e
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1),
         SourceRegister::MakeTemporary(0)}, // 0x0f
        {OpCode::Id::NOP},                  // 0x10: patched to JMPU below
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x11
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x12
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x13
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x14
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x15
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x16
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x17
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x18
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x19
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x1a
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x1b
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x1c
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x1d
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x1e
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)}, // 0x1f
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x20
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x21
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x22
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x23
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x24
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x25
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x26
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x27
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x28
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x29
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x2a
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x2b
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x2c
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x2d
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x2e
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3),
         SourceRegister::MakeTemporary(0)}, // 0x2f
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)}, // 0x30
        {OpCode::Id::END},                                                                // 0x31
    });
    setup.UpdateProgramCode(0x10, MakeFlowInstr(OpCode::Id::JMPU, 0x20, 0, 0).hex);

    // Shader B at 0x100: straight-line code with no control flow at all.
    Pica::ShaderSetup shader_b_setup;
    LoadAsmIntoSetup(shader_b_setup, {
        {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(4)}, // 0x100
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x101
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x102
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x103
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x104
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x105
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x106
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x107
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x108
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x109
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x10a
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x10b
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x10c
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x10d
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x10e
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)}, // 0x10f
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)}, // 0x110
        {OpCode::Id::END},                                                                // 0x111
    });

    REQUIRE(setup.GetSwizzleData() == shader_b_setup.GetSwizzleData());
    Pica::ProgramCode full_program{};
    full_program.fill(static_cast<u32>(OpCode::Id::END) << 26);
    const u32 a_words = setup.GetBiggestProgramSize();
    const u32 b_words = shader_b_setup.GetBiggestProgramSize();
    REQUIRE(a_words <= 0x32);
    REQUIRE(kMainB + b_words <= kProgramWords);
    for (u32 i = 0; i < a_words; ++i) {
        full_program[i] = setup.GetProgramCode()[i];
    }
    for (u32 i = 0; i < b_words; ++i) {
        full_program[kMainB + i] = shader_b_setup.GetProgramCode()[i];
    }
    setup.UpdateProgramCode(full_program, kProgramWords);
    setup.uniforms.b[0] = true;
    const auto set_f = [&](u32 index, f32 value) {
        const Pica::f24 v = Pica::f24::FromFloat32(value);
        setup.uniforms.f[index] = {v, v, v, v};
    };
    set_f(0, 1.0f);
    set_f(1, 2.0f);
    set_f(2, 100.0f);
    set_f(3, 3.0f);
    set_f(4, 5.0f);
    set_f(5, 7.0f);

    std::array<u32, 16> output_map{};
    output_map.fill(16u);
    output_map[0] = 0u;

    const auto count_occurrences = [](const std::string& text, const std::string& needle) {
        std::size_t count = 0;
        for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos;
             pos += needle.size()) {
            ++count;
        }
        return count;
    };

    const std::string msl_a = MSL::DecompileProgram(
        setup.GetProgramCode(), setup.GetSwizzleData(), 0, output_map, false);
    REQUIRE(msl_a.find("switch (pc)") != std::string::npos);
    const std::size_t case_count = count_occurrences(msl_a, "case ");
    INFO("basic-block case count = " << case_count);
    CHECK(case_count >= 3);
    CHECK(case_count < 10);
    CHECK(msl_a.find("block_end_pc = ") != std::string::npos);
    CHECK(msl_a.find("case 1u:") == std::string::npos);
    CHECK(msl_a.find("case 17u:") != std::string::npos);
    CHECK(msl_a.find("case 32u:") != std::string::npos);

    const std::string msl_b = MSL::DecompileProgram(
        setup.GetProgramCode(), setup.GetSwizzleData(), kMainB, output_map, false);
    CHECK(msl_b.find("switch (pc)") == std::string::npos);
    CHECK(msl_b.find("case ") == std::string::npos);
    CHECK(msl_b.find("state.uniforms->f[2]") == std::string::npos);
    CHECK(msl_b.find("state.uniforms->f[4]") != std::string::npos);

    const std::string src = R"(
#include <metal_stdlib>
using namespace metal;
struct VSPicaUniformData {
    uint b;
    uint4 i[4];
    float4 f[96];
};
struct VSState {
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[7];
    int3 address_registers;
    bool2 conditional_code;
};
)" + msl_a + R"(
kernel void eval_test(constant VSPicaUniformData& u [[buffer(0)]],
                      device float4* out_regs [[buffer(1)]]) {
    VSState state;
    state.uniforms = &u;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {
        state.reg_in[i] = float4(0.0f);
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 7u; ++i) {
        state.reg_out[i] = float4(0.0f);
    }
    exec_shader(state);
    out_regs[0] = state.reg_out[0];
}
)";
    id<MTLLibrary> lib = device.CompileShaderLibrary(src, "msl_basic_block_reach_test");
    REQUIRE(lib != nil);
    id<MTLFunction> fn = [lib newFunctionWithName:@"eval_test"];
    REQUIRE(fn != nil);
    NSError* err = nil;
    id<MTLComputePipelineState> cps =
        [device.GetDevice() newComputePipelineStateWithFunction:fn error:&err];
    REQUIRE(cps != nil);

    VSPicaUniformData u{};
    u.SetFromRegs(setup);
    id<MTLBuffer> ubuf =
        [device.GetDevice() newBufferWithBytes:&u
                                        length:sizeof(u)
                                       options:MTLResourceStorageModeShared];
    id<MTLBuffer> rbuf =
        [device.GetDevice() newBufferWithLength:4 * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> q = [device.GetDevice() newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
    [ce setComputePipelineState:cps];
    [ce setBuffer:ubuf offset:0 atIndex:0];
    [ce setBuffer:rbuf offset:0 atIndex:1];
    [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    [ce endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    float got[4]{};
    std::memcpy(got, [rbuf contents], sizeof(got));
    // 1.0 + 15 * 2.0 + (JMPU taken, skips 15 * 100.0) + 16 * 3.0 = 79.0
    CHECK(got[0] == Catch::Approx(79.0f));
}

TEST_CASE("Metal ComputeUberFastMode accepts alpha test enabled with Always",
          "[video_core][metal]") {
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using FogMode = Pica::TexturingRegs::FogMode;

    Pica::RegsInternal regs{};
    regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
    regs.texturing.fog_mode.Assign(FogMode::None);

    Metal::PipelineInfo info{};
    info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    info.attachments.sample_count = 1;
    info.blending.color_write_mask = 0xFu;

    Metal::UberFastReject reject = Metal::UberFastReject::None;
    regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
    regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Always);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    // enable=1 + Always is the canonical no-op: it must not block fast_opaque_rgba.
    regs.framebuffer.output_merger.alpha_test.enable.Assign(1);
    regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Always);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    // A real compare must still reject the discard-free fast variants.
    regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::GreaterThan);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 0);
    CHECK(reject == Metal::UberFastReject::Alpha);

    regs.framebuffer.output_merger.alpha_test.func.Assign(CompareFunc::Never);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 0);
    CHECK(reject == Metal::UberFastReject::Alpha);
}

TEST_CASE("Metal ComputeUberFastMode ignores stale tex0 types when unit is not read",
          "[video_core][metal]") {
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Pica::RegsInternal regs{};
    regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
    regs.texturing.fog_mode.Assign(FogMode::None);
    regs.lighting.disable.Assign(1);
    regs.texturing.texture0.type.Assign(TextureType::TextureCube);

    Metal::PipelineInfo info{};
    info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    info.attachments.sample_count = 1;
    info.blending.color_write_mask = 0xFu;
    Metal::UberFastReject reject = Metal::UberFastReject::None;

    // texture0_enable == 0 with a stale Cube type must not reject the fast path.
    regs.texturing.main_config.texture0_enable.Assign(0);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    // Enabled but no active TEV stage reads Texture0: the stale Cube type is still irrelevant.
    regs.texturing.main_config.texture0_enable.Assign(1);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    // Once a TEV stage actually reads Texture0, Cube is rejected (and reported as Tex0).
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 0);
    CHECK(reject == Metal::UberFastReject::Tex0);

    // Projection2D and Disabled are already supported by the 2D fast sampler.
    regs.texturing.texture0.type.Assign(TextureType::Projection2D);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);
    regs.texturing.texture0.type.Assign(TextureType::Disabled);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);
    regs.texturing.texture0.type.Assign(TextureType::Texture2D);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);
}

TEST_CASE("Metal ComputeUberFastMode accepts Shadow2D and rejects cube tex0 types",
          "[video_core][metal]") {
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Pica::RegsInternal regs{};
    regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
    regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
    regs.texturing.fog_mode.Assign(FogMode::None);
    regs.lighting.disable.Assign(1);
    regs.texturing.main_config.texture0_enable.Assign(1);
    regs.texturing.texture0.type.Assign(TextureType::Shadow2D);
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);

    Metal::PipelineInfo info{};
    info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    info.attachments.sample_count = 1;
    info.blending.color_write_mask = 0xFu;
    Metal::UberFastReject reject = Metal::UberFastReject::None;

    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    regs.texturing.texture0.type.Assign(TextureType::TextureCube);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 0);
    CHECK(reject == Metal::UberFastReject::Tex0);

    regs.texturing.texture0.type.Assign(TextureType::ShadowCube);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 0);
    CHECK(reject == Metal::UberFastReject::Tex0);
}

TEST_CASE("Metal ComputeUberFastMode write-mask no-op and hardware alpha blend classification",
          "[video_core][metal]") {
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using FogMode = Pica::TexturingRegs::FogMode;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Pica::RegsInternal regs{};
    regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
    regs.framebuffer.output_merger.alphablend_enable.Assign(1);
    regs.rasterizer.scissor_test.mode.Assign(ScissorMode::Disabled);
    regs.texturing.fog_mode.Assign(FogMode::None);
    regs.lighting.disable.Assign(1);
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
    auto& ab = regs.framebuffer.output_merger.alpha_blending;
    ab.blend_equation_rgb.Assign(BlendEquation::Add);
    ab.factor_source_rgb.Assign(BlendFactor::One);
    ab.factor_dest_rgb.Assign(BlendFactor::Zero);
    ab.blend_equation_a.Assign(BlendEquation::Subtract);
    ab.factor_source_a.Assign(BlendFactor::SourceAlpha);
    ab.factor_dest_a.Assign(BlendFactor::OneMinusSourceAlpha);

    Metal::PipelineInfo info{};
    info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    info.attachments.sample_count = 1;
    info.blending.color_write_mask = 0x7u;
    Metal::UberFastReject reject = Metal::UberFastReject::None;

    // write_mask 0x7: RGB is a no-op, so the arbitrary alpha blend state must be ignored.
    Metal::BlendingState blending{};
    blending.alphablend_enable = 1;
    blending.color_blend_eq = BlendEquation::Add;
    blending.src_color_blend_factor = BlendFactor::One;
    blending.dst_color_blend_factor = BlendFactor::Zero;
    blending.alpha_blend_eq = BlendEquation::Subtract;
    blending.src_alpha_blend_factor = BlendFactor::SourceAlpha;
    blending.dst_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
    CHECK(Metal::IsNoOpAlphaBlend(blending, 0x7));
    CHECK_FALSE(Metal::IsNoOpAlphaBlend(blending, 0xF));
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    // SrcAlpha / OneMinusSrcAlpha (Add) for RGB and alpha: hardware-blend fast mode.
    ab.blend_equation_a.Assign(BlendEquation::Add);
    ab.factor_source_a.Assign(BlendFactor::SourceAlpha);
    ab.factor_dest_a.Assign(BlendFactor::OneMinusSourceAlpha);
    ab.factor_source_rgb.Assign(BlendFactor::SourceAlpha);
    ab.factor_dest_rgb.Assign(BlendFactor::OneMinusSourceAlpha);
    info.blending.color_write_mask = 0xFu;
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 3);
    CHECK(reject == Metal::UberFastReject::None);

    // write_mask 0x7 makes the alpha blend state irrelevant for the hardware-blend fast path.
    info.blending.color_write_mask = 0x7u;
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 3);
    ab.factor_dest_a.Assign(BlendFactor::One);
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 3);

    // With alpha writes enabled a mismatching alpha blend state falls back to FB blending.
    info.blending.color_write_mask = 0xFu;
    CHECK(Metal::ComputeUberFastMode(regs, info, &reject) == 1);
}

TEST_CASE("Metal UberFS 2D fast path samples Shadow2D through texture(3)",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for Shadow2D fast path");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_hw_shader.SetValue(false);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    Pica::RegsInternal regs = MakeBasicTevPrimaryRegs();
    regs.lighting.disable.Assign(1);
    regs.texturing.main_config.texture0_enable.Assign(1);
    regs.texturing.texture0.type.Assign(TextureType::Shadow2D);
    regs.texturing.shadow.orthographic.Assign(0);
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::Texture0);
    regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::Texture0);
    regs.texturing.tev_stage0.color_op.Assign(TevOp::Replace);
    regs.texturing.tev_stage0.alpha_op.Assign(TevOp::Replace);

    Metal::PipelineInfo info{};
    info.attachments.color_pixel_format = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    info.attachments.sample_count = 1;
    info.blending.color_write_mask = 0xFu;
    Metal::UberFastReject reject = Metal::UberFastReject::None;
    REQUIRE(Metal::ComputeUberFastMode(regs, info, &reject) == 2);
    CHECK(reject == Metal::UberFastReject::None);

    const std::string uber_src = GenerateUberFragmentShader(false);
    const std::size_t fast_entries_begin = uber_src.find("uber_fs_2d_fast_opaque_color(");
    const std::size_t fast_entries_end = uber_src.find("uber_fs_2d_color_depth(", fast_entries_begin);
    REQUIRE(fast_entries_begin != std::string::npos);
    REQUIRE(fast_entries_end != std::string::npos);
    REQUIRE(fast_entries_end > fast_entries_begin);
    const std::string fast_entries =
        uber_src.substr(fast_entries_begin, fast_entries_end - fast_entries_begin);
    std::size_t shadow_arg_count = 0;
    for (std::size_t pos = 0;
         (pos = fast_entries.find("texture2d<uint> shadow_texture_px [[texture(3)]]", pos)) !=
         std::string::npos;
         pos += 1) {
        ++shadow_arg_count;
    }
    CHECK(shadow_arg_count == 6);
    CHECK(fast_entries.find("access::read_write") == std::string::npos);
    CHECK(fast_entries.find("raster_order_group") == std::string::npos);
    CHECK(fast_entries.find("discard_fragment") == std::string::npos);

    id<MTLLibrary> uber_lib = device.CompileShaderLibrary(uber_src, "shadow2d_fast_uber_test");
    REQUIRE(uber_lib != nil);

    const std::array<const char*, 6> fast_names{{
        "uber_fs_2d_fast_opaque_color",
        "uber_fs_2d_fast_opaque_color_depth",
        "uber_fs_2d_fast_opaque_hwdepth",
        "uber_fs_2d_fast_blend_color",
        "uber_fs_2d_fast_blend_color_depth",
        "uber_fs_2d_fast_blend_hwdepth",
    }};
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    id<MTLFunction> fast_opaque = nil;
    for (const char* name : fast_names) {
        id<MTLFunction> fn = device.SpecializeFunction(uber_lib, name, fc_fp16);
        REQUIRE(fn != nil);
        if (std::strcmp(name, "uber_fs_2d_fast_opaque_color") == 0) {
            fast_opaque = fn;
        }
    }
    REQUIRE(fast_opaque != nil);

    id<MTLFunction> generic_fn =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color", fc_fp16);
    REQUIRE(generic_fn != nil);
    id<MTLFunction> vs_fn = CompileEdgeQuadVertexFunction(device);
    REQUIRE(vs_fn != nil);
    MTLVertexDescriptor* vdesc = MakeEdgeQuadVertexDescriptor();

    auto build_pso = [&](id<MTLFunction> fn) {
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.vertexFunction = vs_fn;
        desc.fragmentFunction = fn;
        desc.vertexDescriptor = vdesc;
        desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        desc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&err];
        INFO("Shadow2D fast PSO err: "
             << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);
        return pso;
    };
    id<MTLRenderPipelineState> fast_pso = build_pso(fast_opaque);
    id<MTLRenderPipelineState> generic_pso = build_pso(generic_fn);

    constexpr u32 kDim = 16;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> rt_fast = [device.GetDevice() newTextureWithDescriptor:rt_desc];
    id<MTLTexture> rt_generic = [device.GetDevice() newTextureWithDescriptor:rt_desc];

    MTLTextureDescriptor* shadow_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                           width:4
                                                          height:4
                                                       mipmapped:NO];
    shadow_desc.usage = MTLTextureUsageShaderRead;
    shadow_desc.storageMode = MTLStorageModeShared;
    id<MTLTexture> shadow_tex = [device.GetDevice() newTextureWithDescriptor:shadow_desc];
    const std::vector<u32> shadow_init(16, (0x800000u << 8u) | 0xD0u);
    [shadow_tex replaceRegion:MTLRegionMake2D(0, 0, 4, 4)
                 mipmapLevel:0
                   withBytes:shadow_init.data()
                 bytesPerRow:4 * sizeof(u32)];

    const EdgeDummyResources dummy = CreateEdgeDummyResources(device);
    FSUniformData fs_u{};
    fs_u.depth_scale = -1.0f;
    fs_u.shadow_texture_bias = 0x800000;
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(regs, true, false, true);
    const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(regs, 0xFu, true, false);
    CHECK(uber_uni.texture0_type == static_cast<u32>(TextureType::Shadow2D));
    CHECK(uber_uni.shadow_texture_orthographic == 0u);
    CHECK(uber_uni.has_color_attachment == 1u);
    CHECK(fs_dyn.alpha_test_func == 1u);

    Metal::Scheduler scheduler{device};
    auto draw = [&](id<MTLTexture> rt, id<MTLRenderPipelineState> pso) {
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge const void*)rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        const auto quad = MakeEdgeQuadVerts(-1.0f, -1.0f, 1.0f, 1.0f, 0.0f,
                                            Common::Vec4f{0.0f, 0.0f, 0.0f, 1.0f});
        [enc setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
        BindEdgeCommonFragmentResources(enc, fs_u, fs_dyn, &uber_uni, dummy, shadow_tex);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();
    };
    draw(rt_fast, fast_pso);
    draw(rt_generic, generic_pso);

    auto readback = [&](id<MTLTexture> rt) {
        std::vector<u8> out(kDim * kDim * 4);
        [rt getBytes:out.data()
              bytesPerRow:kDim * 4
               fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
              mipmapLevel:0];
        return out;
    };
    const std::vector<u8> fast_px = readback(rt_fast);
    const std::vector<u8> generic_px = readback(rt_generic);
    REQUIRE(fast_px.size() == kDim * kDim * 4);
    REQUIRE(generic_px.size() == fast_px.size());
    CHECK(fast_px == generic_px);
    CHECK(fast_px[0] == 0xD0u);
    CHECK(fast_px[1] == 0xD0u);
    CHECK(fast_px[2] == 0xD0u);
    CHECK(fast_px[3] == 0xD0u);
}

TEST_CASE("MSL bool mask scans IFU/CALLU when an unstructured JMPC has no JMPU",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;

    Pica::ShaderSetup setup;
    Pica::ProgramCode code{};
    nihstro::Instruction nop{};
    nop.opcode = OpCode(OpCode::Id::NOP);
    code.fill(nop.hex);

    // 0x00: JMPC -> 0x02 (unstructured, no JMPU anywhere).
    // 0x02: IFU b14 (else 0x04). 0x04: CALLU b7 -> subroutine 0x50..0x54.
    // 0x05..0x4f: NOPs keep the reachable PC union above 64. 0x4f: END.
    // 0x50..0x53: subroutine body, END at 0x53.
    code[0x00] = MakeFlowInstr(OpCode::Id::JMPC, 0x02, 0, 0).hex;
    code[0x02] = MakeFlowInstr(OpCode::Id::IFU, 0x04, 0, 14).hex;
    code[0x04] = MakeFlowInstr(OpCode::Id::CALLU, 0x50, 4, 7).hex;
    code[0x4f] = MakeFlowInstr(OpCode::Id::END, 0, 0).hex;
    code[0x53] = MakeFlowInstr(OpCode::Id::END, 0, 0).hex;
    setup.UpdateProgramCode(code, static_cast<u32>(code.size()));

    MSL::BoolMaskAnalysisDiagnostics diag{};
    const u16 mask = MSL::AnalyzeSpecializableBoolMask(
        setup.GetProgramCode(), 0, 0, 0, /*include_structured_if_call=*/true, &diag);
    CHECK(diag.has_unstructured);
    CHECK(diag.reachable_pcs > 64u);
    CHECK(diag.jmpu_mask == 0u);
    CHECK(diag.ifcall_mask == 0x4080u); // b7 (CALLU) and b14 (IFU), one use each
    CHECK(mask == 0x4080u);
}

TEST_CASE("MSL bool mask includes clean JMPU in structured program", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;

    Pica::ShaderSetup setup;
    Pica::ProgramCode code{};
    nihstro::Instruction nop{};
    nop.opcode = OpCode(OpCode::Id::NOP);
    code.fill(nop.hex);

    // 0x00: JMPU b14 -> 0x4f (END), no IFU/CALLU. The destination is a clean END target, so
    // HasUnstructuredJump is false and the structured branch is used. 0x01..0x4e NOPs keep the
    // reachable PC count at 80 (> 64).
    code[0x00] = MakeFlowInstr(OpCode::Id::JMPU, 0x4f, 0, 14).hex;
    code[0x4f] = MakeFlowInstr(OpCode::Id::END, 0, 0).hex;
    setup.UpdateProgramCode(code, static_cast<u32>(code.size()));

    MSL::BoolMaskAnalysisDiagnostics diag{};
    const u16 mask = MSL::AnalyzeSpecializableBoolMask(
        setup.GetProgramCode(), 0, 0, 0, /*include_structured_if_call=*/true, &diag);
    CHECK_FALSE(diag.has_unstructured);
    CHECK(diag.reachable_pcs > 64u);
    CHECK(diag.ifcall_mask == 0u);
    CHECK(diag.jmpu_mask == 0x4000u);
    CHECK(mask == 0x4000u);
}

TEST_CASE("MSL Decompiler JMPU bool uniform specialization", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    // 0x00: JMPU b14 -> 0x08 (b14 == 1 takes the shortcut path)
    // 0x01..0x03: false path, 0x04: END
    // 0x08..0x09: true path, 0x0a: JMPU b14 -> 0x0c, 0x0b: generic-only NOP,
    // 0x0c..0x0d: join, 0x0e: END
    Pica::ShaderSetup setup;
    LoadAsmIntoSetup(setup, {
        {OpCode::Id::NOP}, // 0x00 patched to JMPU below
        {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(1)},   // 0x01
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(2),
         SourceRegister::MakeTemporary(0)},                                                // 0x02
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)}, // 0x03
        {OpCode::Id::END},                                                                 // 0x04
        {OpCode::Id::NOP},                                                                 // 0x05
        {OpCode::Id::NOP},                                                                 // 0x06
        {OpCode::Id::NOP},                                                                 // 0x07
        {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(3)},   // 0x08
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(4),
         SourceRegister::MakeTemporary(0)},                                                // 0x09
        {OpCode::Id::NOP},                                                                 // 0x0a patched to JMPU
        {OpCode::Id::NOP},                                                                 // 0x0b
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(5),
         SourceRegister::MakeTemporary(0)},                                                // 0x0c
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeTemporary(0)}, // 0x0d
        {OpCode::Id::END},                                                                 // 0x0e
    });
    setup.uniforms.b.fill(false);
    setup.UpdateProgramCode(0x00, MakeFlowInstr(OpCode::Id::JMPU, 0x08, 0, 14).hex);
    setup.UpdateProgramCode(0x0a, MakeFlowInstr(OpCode::Id::JMPU, 0x0c, 0, 14).hex);

    const auto set_f = [&](u32 index, f32 value) {
        const Pica::f24 v = Pica::f24::FromFloat32(value);
        setup.uniforms.f[index] = {v, v, v, v};
    };
    set_f(1, 1.0f);
    set_f(2, 2.0f);
    set_f(3, 3.0f);
    set_f(4, 4.0f);
    set_f(5, 5.0f);

    std::array<u32, 16> output_map{};
    output_map.fill(16u);
    output_map[0] = 0u;

    constexpr u16 kBool14 = static_cast<u16>(1u << 14);
    const u16 analyzed = MSL::AnalyzeSpecializableBoolMask(setup.GetProgramCode(), 0);
    INFO("analyzed bool mask = " << analyzed);
    CHECK(analyzed == kBool14);
    // A structured shader (no unstructural JMPU) must not ask for any specialization.
    CHECK(MSL::AnalyzeSpecializableBoolMask(setup.GetProgramCode(), 0x0c) == 0);

    MSL::DecompileOptions spec_opts{};
    spec_opts.const_bool_mask = kBool14;
    spec_opts.const_bool_values = kBool14;
    const std::string msl_spec_one = MSL::DecompileProgram(
        setup.GetProgramCode(), setup.GetSwizzleData(), 0, output_map, false, spec_opts);
    spec_opts.const_bool_values = 0;
    const std::string msl_spec_zero = MSL::DecompileProgram(
        setup.GetProgramCode(), setup.GetSwizzleData(), 0, output_map, false, spec_opts);
    const std::string msl_generic = MSL::DecompileProgram(
        setup.GetProgramCode(), setup.GetSwizzleData(), 0, output_map, false);

    const auto count_occurrences = [](const std::string& text, const std::string& needle) {
        std::size_t count = 0;
        for (std::size_t pos = 0; (pos = text.find(needle, pos)) != std::string::npos;
             pos += needle.size()) {
            ++count;
        }
        return count;
    };

    CHECK(msl_generic.find("switch (pc)") != std::string::npos);
    CHECK(msl_spec_zero.find("switch (pc)") == std::string::npos);
    CHECK(count_occurrences(msl_spec_zero, "case ") == 0);
    if (msl_spec_one.find("switch (pc)") != std::string::npos) {
        CHECK(count_occurrences(msl_spec_one, "case ") <
              count_occurrences(msl_generic, "case "));
    }
    // Only the active path's uniform reads may be present in the specialized sources.
    CHECK(msl_spec_one.find("state.uniforms->f[2]") == std::string::npos);
    CHECK(msl_spec_one.find("state.uniforms->f[4]") != std::string::npos);
    CHECK(msl_spec_zero.find("state.uniforms->f[2]") != std::string::npos);
    CHECK(msl_spec_zero.find("state.uniforms->f[4]") == std::string::npos);
    CHECK(msl_spec_zero != msl_spec_one);

    // The 8-variant explosion cap: up to 8 distinct masked values are accepted, the 9th falls
    // back to the generic shader without dropping any already accepted value.
    std::vector<u16> observed;
    for (u16 value = 0; value < 8; ++value) {
        const auto variant = MSL::SelectBoolSpecializationVariant(0x000Fu, value, observed);
        CHECK(variant.mask == 0x000Fu);
        CHECK(variant.values == value);
        CHECK(observed.size() == value + 1);
    }
    const auto ninth = MSL::SelectBoolSpecializationVariant(0x000Fu, 8, observed);
    CHECK(ninth.mask == 0);
    CHECK(ninth.values == 0);
    CHECK(observed.size() == 8);
    const auto again = MSL::SelectBoolSpecializationVariant(0x000Fu, 3, observed);
    CHECK(again.mask == 0x000Fu);
    CHECK(again.values == 3);
    CHECK(observed.size() == 8);
    CHECK(MSL::SelectBoolSpecializationVariant(0, 0xFFFF, observed).mask == 0);

    const auto build_source = [](const std::string& decompiled) {
        return std::string(R"(
#include <metal_stdlib>
using namespace metal;
struct VSPicaUniformData {
    uint b;
    uint4 i[4];
    float4 f[96];
};
struct VSState {
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[7];
    int3 address_registers;
    bool2 conditional_code;
};
)") + decompiled + R"(
kernel void eval_test(constant VSPicaUniformData& u [[buffer(0)]],
                      device float4* out_regs [[buffer(1)]]) {
    VSState state;
    state.uniforms = &u;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {
        state.reg_in[i] = float4(0.0f);
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 7u; ++i) {
        state.reg_out[i] = float4(0.0f);
    }
    exec_shader(state);
    out_regs[0] = state.reg_out[0];
}
)";
    };

    const auto run_on_gpu = [&](const std::string& decompiled, bool b14) -> float {
        const std::string src = build_source(decompiled);
        id<MTLLibrary> lib = device.CompileShaderLibrary(src, "msl_bool_spec_test");
        REQUIRE(lib != nil);
        id<MTLFunction> fn = [lib newFunctionWithName:@"eval_test"];
        REQUIRE(fn != nil);
        NSError* err = nil;
        id<MTLComputePipelineState> cps =
            [device.GetDevice() newComputePipelineStateWithFunction:fn error:&err];
        REQUIRE(cps != nil);

        setup.uniforms.b[14] = b14;
        VSPicaUniformData u{};
        u.SetFromRegs(setup);
        id<MTLBuffer> ubuf =
            [device.GetDevice() newBufferWithBytes:&u
                                            length:sizeof(u)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> rbuf =
            [device.GetDevice() newBufferWithLength:4 * sizeof(float)
                                            options:MTLResourceStorageModeShared];
        id<MTLCommandQueue> q = [device.GetDevice() newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps];
        [ce setBuffer:ubuf offset:0 atIndex:0];
        [ce setBuffer:rbuf offset:0 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        float got[4]{};
        std::memcpy(got, [rbuf contents], sizeof(got));
        return got[0];
    };

    // b14 = 0: 1 + 2 = 3.0; b14 = 1: 3 + 4 + 5 = 12.0 (both paths are exact in float).
    CHECK(run_on_gpu(msl_generic, false) == 3.0f);
    CHECK(run_on_gpu(msl_generic, true) == 12.0f);
    CHECK(run_on_gpu(msl_spec_zero, false) == 3.0f);
    CHECK(run_on_gpu(msl_spec_one, true) == 12.0f);

    // The in-memory shader key must distinguish b14=0 from b14=1 (no cache aliasing).
    {
        const bool old_async = Settings::values.metal_async_shader_compilation.GetValue();
        struct AsyncSettingGuard {
            bool restore;
            ~AsyncSettingGuard() {
                Settings::values.metal_async_shader_compilation.SetValue(restore);
            }
        } guard{old_async};
        Settings::values.metal_async_shader_compilation.SetValue(false);

        Metal::Scheduler scheduler(device);
        Metal::PipelineCache cache(device, scheduler);
        Pica::RegsInternal regs{};
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0x1u);
        regs.rasterizer.vs_output_total.Assign(1);
        auto& attr = regs.rasterizer.vs_output_attributes[0];
        attr.map_x.Assign(Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_X);
        attr.map_y.Assign(Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_Y);
        attr.map_z.Assign(Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_Z);
        attr.map_w.Assign(Pica::RasterizerRegs::VSOutputAttributes::Semantic::POSITION_W);
        Metal::VertexLayout layout{};

        regs.vs.bool_uniforms.Assign(kBool14);
        REQUIRE(cache.UseProgrammableVertexShader(regs, setup, layout));
        const u64 hash_b14_one = cache.CurrentVertexShaderHash();
        regs.vs.bool_uniforms.Assign(0);
        REQUIRE(cache.UseProgrammableVertexShader(regs, setup, layout));
        const u64 hash_b14_zero = cache.CurrentVertexShaderHash();
        CHECK(hash_b14_one != hash_b14_zero);
        regs.vs.bool_uniforms.Assign(kBool14);
        REQUIRE(cache.UseProgrammableVertexShader(regs, setup, layout));
        CHECK(cache.CurrentVertexShaderHash() == hash_b14_one);
    }
}

TEST_CASE("MeshGS default float4(0,0,0,1) registers and gs_pack_vertex .w fallback",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("No Apple7+ Mesh Shader Metal device available in test environment");
    }

    auto make_setemit = [](u8 vtx_id, bool prim_emit, bool winding) {
        nihstro::Instruction instr{};
        instr.opcode.Assign(OpCode::Id::SETEMIT);
        instr.setemit.vertex_id.Assign(vtx_id);
        instr.setemit.prim_emit.Assign(prim_emit ? 1 : 0);
        instr.setemit.winding.Assign(winding ? 1 : 0);
        return instr;
    };
    auto make_emit = []() {
        nihstro::Instruction instr{};
        instr.opcode.Assign(OpCode::Id::EMIT);
        return instr;
    };

    Pica::RegsInternal regs{};
    regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
    regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
    regs.pipeline.vs_outmap_total_minus_1_a.Assign(0);
    regs.pipeline.vs_outmap_total_minus_1_b.Assign(0);
    regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
    regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
    regs.pipeline.gs_config.stride_minus_1.Assign(0);
    regs.pipeline.gs_config.start_index.Assign(0);
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0b1);
    regs.vs.max_input_attribute_index.Assign(0);
    regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
    regs.gs.input_to_uniform.Assign(1);
    regs.gs.main_offset.Assign(0);
    regs.gs.output_mask.Assign(0b1); // gs_num_outputs == 1, while vs_output_total == 2!
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);

    Pica::ShaderSetup vs_setup;
    LoadAsmIntoSetup(vs_setup, {
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
        {OpCode::Id::END},
    });

    auto build_gs_with_prims = [&](u32 prim_count, Pica::ShaderSetup& gs_setup) {
        LoadAsmIntoSetup(gs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)}, // 0
            {OpCode::Id::NOP},                                                            // 1: setemit 0
            {OpCode::Id::NOP},                                                            // 2: emit
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)}, // 3
            {OpCode::Id::NOP},                                                            // 4: setemit 1
            {OpCode::Id::NOP},                                                            // 5: emit
            {OpCode::Id::LOOP, 0},                                                        // 6: loop i0
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(0)}, // 7
            {OpCode::Id::NOP},                                                            // 8: setemit 2, prim
            {OpCode::Id::NOP},                                                            // 9: emit
            {nihstro::InlineAsm::EndLoop},
            {OpCode::Id::END},                                                            // 10
        });
        gs_setup.UpdateProgramCode(1, make_setemit(0, false, false).hex);
        gs_setup.UpdateProgramCode(2, make_emit().hex);
        gs_setup.UpdateProgramCode(4, make_setemit(1, false, false).hex);
        gs_setup.UpdateProgramCode(5, make_emit().hex);
        gs_setup.UpdateProgramCode(8, make_setemit(2, true, false).hex);
        gs_setup.UpdateProgramCode(9, make_emit().hex);
        gs_setup.uniforms.i[0] = {static_cast<u8>(prim_count - 1u), 0, 0, 0};
    };

    for (u32 prim_count : {1u, 33u}) {
        Pica::ShaderSetup gs_setup;
        build_gs_with_prims(prim_count, gs_setup);
        const auto analysis = MSL::AnalyzeMeshGeometryShader(regs, gs_setup);
        INFO("reject_reason=" << (analysis.reject_reason ? analysis.reject_reason : "none"));
        REQUIRE(analysis.eligible);
        CHECK(analysis.max_prims_per_inv == prim_count);

        MSL::MetalMeshGSConfig cfg{};
        cfg.Init(regs, vs_setup, gs_setup, analysis, true, false);
        CHECK((cfg.uses_object_shader != 0) == (prim_count > 32u));

        const std::string src = MSL::GenerateMeshGeometryShader(vs_setup, gs_setup, cfg);
        if (cfg.uses_object_shader != 0) {
            CHECK(src.find("gs_cnt_exec_shader") == std::string::npos);
            CHECK(src.find("gs_cnt_sub_") == std::string::npos);
            CHECK(src.find("template <bool CountOnly, typename EmitCtx>") != std::string::npos);
            CHECK(src.find("GSCntEmitCtx") != std::string::npos);
            CHECK(src.find("GSSliceEmitCtx") != std::string::npos);
            CHECK(src.find("if constexpr (CountOnly)") != std::string::npos);
            CHECK(src.find("ctx.emit_count(state)") != std::string::npos);
            CHECK(src.find("ctx.emit_slice(state)") != std::string::npos);
        } else {
            CHECK(src.find("gs_cnt_exec_shader") == std::string::npos);
        }
        CHECK(src.find("state.reg_tmp[i] = float4(0.0f);") == std::string::npos);
        CHECK(src.find("state.reg_out[i] = float4(0.0f);") == std::string::npos);
        CHECK(src.find("gs_state.reg_in[i] = float4(0.0f);") == std::string::npos);
        CHECK(src.find("gs_state.reg_tmp[i] = float4(0.0f);") == std::string::npos);
        CHECK(src.find("gs_state.reg_out[b][i] = float4(0.0f);") == std::string::npos);
        CHECK(src.find(": float4(0.0f);") == std::string::npos);

        CHECK(src.find("state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);") != std::string::npos);
        CHECK(src.find("state.reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);") != std::string::npos);
        CHECK(src.find("gs_state.reg_in[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);") != std::string::npos);
        CHECK(src.find("gs_state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);") != std::string::npos);
        CHECK(src.find("gs_state.reg_out[b][i] = float4(0.0f, 0.0f, 0.0f, 1.0f);") !=
              std::string::npos);
        CHECK(src.find(": float4(0.0f, 0.0f, 0.0f, 1.0f);") != std::string::npos);

        CHECK(src.find("out.primary_color.r = 0.0f;") != std::string::npos);
        CHECK(src.find("out.primary_color.g = 0.0f;") != std::string::npos);
        CHECK(src.find("out.primary_color.b = 0.0f;") != std::string::npos);
        CHECK(src.find("out.primary_color.a = 1.0f;") != std::string::npos);

        id<MTLLibrary> lib = device.CompileShaderLibrary(src, "meshgs_defaults_check");
        CHECK(lib != nil);
    }
}

TEST_CASE("MSL Decompiler backward JMP into external CALL compiles on Metal and matches CPU",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        // 0x00..0x01
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        // 0x02: CALL sub_0010_0016 (patched below)
        {OpCode::Id::NOP},
        // 0x03: r0 = c1 + r0
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), "xyzw",
         SourceRegister::MakeFloat(1), "xyzw", SourceRegister::MakeTemporary(0), "xyzw"},
        // 0x04: o0 = r0
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), "xyzw", SourceRegister::MakeTemporary(0),
         "xyzw"},
        // 0x05: END
        {OpCode::Id::END},
        // 0x06..0x0f (10 NOPs)
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        // 0x10..0x15: sub_0010_0016 (r0 = c0 + c0)
        {OpCode::Id::MOV, DestRegister::MakeTemporary(0), "xyzw", SourceRegister::MakeFloat(0),
         "xyzw"},
        {OpCode::Id::ADD, DestRegister::MakeTemporary(0), "xyzw",
         SourceRegister::MakeFloat(0), "xyzw", SourceRegister::MakeTemporary(0), "xyzw"},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        // 0x16..0x1f (10 NOPs)
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        {OpCode::Id::NOP},
        // 0x20: main_offset
        {OpCode::Id::MOV, DestRegister::MakeTemporary(0), "xyzw", SourceRegister::MakeFloat(3),
         "xyzw"},
        // 0x21: JMPU b0 -> 0x02 (backward jump outside [main_offset, main_end), patched below)
        {OpCode::Id::NOP},
        // 0x22: fallthrough when b0 == false: o0 = c2
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), "xyzw", SourceRegister::MakeFloat(2),
         "xyzw"},
        // 0x23: END
        {OpCode::Id::END},
    });
    REQUIRE(shbin.program.size() == 0x24);

    Pica::ShaderSetup setup;
    for (size_t i = 0; i < shbin.program.size(); ++i) {
        setup.UpdateProgramCode(i, shbin.program[i].hex);
    }
    for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
    }
    setup.UpdateProgramCode(0x02, MakeFlowInstr(OpCode::Id::CALL, 0x10, 6).hex);
    setup.UpdateProgramCode(0x21, MakeFlowInstr(OpCode::Id::JMPU, 0x02, 0, 0).hex);

    setup.uniforms.f[0] = {Pica::f24::FromFloat32(1.0f), Pica::f24::FromFloat32(2.0f),
                           Pica::f24::FromFloat32(3.0f), Pica::f24::FromFloat32(4.0f)};
    setup.uniforms.f[1] = {Pica::f24::FromFloat32(0.5f), Pica::f24::FromFloat32(1.5f),
                           Pica::f24::FromFloat32(2.5f), Pica::f24::FromFloat32(3.5f)};
    setup.uniforms.f[2] = {Pica::f24::FromFloat32(9.0f), Pica::f24::FromFloat32(8.0f),
                           Pica::f24::FromFloat32(7.0f), Pica::f24::FromFloat32(6.0f)};
    setup.uniforms.f[3] = {Pica::f24::FromFloat32(10.0f), Pica::f24::FromFloat32(20.0f),
                           Pica::f24::FromFloat32(30.0f), Pica::f24::FromFloat32(40.0f)};

    constexpr u32 main_offset = 0x20;
    std::array<u32, 16> output_map{};
    for (u32 i = 0; i < 16; ++i) {
        output_map[i] = i < 7 ? i : 0;
    }

    const std::string out_msl = MSL::DecompileProgram(
        setup.GetProgramCode(), setup.GetSwizzleData(), main_offset, output_map, false);
    CHECK(out_msl.find("bool sub_0010_0016(") != std::string::npos);

    const std::string src = R"(
#include <metal_stdlib>
using namespace metal;
struct VSPicaUniformData {
    uint b;
    uint4 i[4];
    float4 f[96];
};
struct VSState {
    constant VSPicaUniformData* uniforms;
    float4 reg_in[16];
    float4 reg_tmp[16];
    float4 reg_out[7];
    int3 address_registers;
    bool2 conditional_code;
};
)" + out_msl + R"(
kernel void eval_test(constant VSPicaUniformData& u [[buffer(0)]],
                      device float4* out_regs [[buffer(1)]]) {
    VSState state;
    state.uniforms = &u;
    state.address_registers = int3(0);
    state.conditional_code = bool2(false);
    for (uint i = 0u; i < 16u; ++i) {
        state.reg_in[i] = float4(0.0f);
        state.reg_tmp[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    for (uint i = 0u; i < 7u; ++i) {
        state.reg_out[i] = float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
    exec_shader(state);
    out_regs[0] = state.reg_out[0];
}
)";
    id<MTLLibrary> lib = device.CompileShaderLibrary(src, "backward_jmp_ext_call_test");
    REQUIRE(lib != nil);
    id<MTLFunction> fn = [lib newFunctionWithName:@"eval_test"];
    REQUIRE(fn != nil);
    NSError* err = nil;
    id<MTLComputePipelineState> cps =
        [device.GetDevice() newComputePipelineStateWithFunction:fn error:&err];
    INFO("PSO err: " << (err ? [[err localizedDescription] UTF8String] : "none"));
    REQUIRE(cps != nil);

    for (bool b0 : {true, false}) {
        setup.uniforms.b[0] = b0;

        VSPicaUniformData u{};
        u.SetFromRegs(setup);
        id<MTLBuffer> ubuf = [device.GetDevice() newBufferWithBytes:&u
                                                             length:sizeof(u)
                                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> rbuf =
            [device.GetDevice() newBufferWithLength:sizeof(float) * 4
                                            options:MTLResourceStorageModeShared];

        id<MTLCommandQueue> q = [device.GetDevice() newCommandQueue];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:cps];
        [ce setBuffer:ubuf offset:0 atIndex:0];
        [ce setBuffer:rbuf offset:0 atIndex:1];
        [ce dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::array<float, 4> gpu_o0{};
        std::memcpy(gpu_o0.data(), [rbuf contents], sizeof(gpu_o0));

        Pica::Shader::InterpreterEngine interpreter;
        Pica::ShaderUnit cpu_unit{};
        const Common::Vec4<Pica::f24> init_vec{Pica::f24::Zero(), Pica::f24::Zero(),
                                               Pica::f24::Zero(), Pica::f24::One()};
        cpu_unit.temporary.fill(init_vec);
        cpu_unit.output[0].fill(init_vec);
        interpreter.SetupBatch(setup, main_offset);
        interpreter.Run(setup, cpu_unit);

        for (u32 c = 0; c < 4; ++c) {
            CHECK(gpu_o0[c] == Catch::Approx(cpu_unit.output[0][0][c].ToFloat32()).margin(1e-4f));
        }
        if (b0) {
            CHECK(gpu_o0[0] == Catch::Approx(2.5f).margin(1e-4f));
            CHECK(gpu_o0[1] == Catch::Approx(5.5f).margin(1e-4f));
            CHECK(gpu_o0[2] == Catch::Approx(8.5f).margin(1e-4f));
            CHECK(gpu_o0[3] == Catch::Approx(11.5f).margin(1e-4f));
        } else {
            CHECK(gpu_o0[0] == Catch::Approx(9.0f).margin(1e-4f));
            CHECK(gpu_o0[1] == Catch::Approx(8.0f).margin(1e-4f));
            CHECK(gpu_o0[2] == Catch::Approx(7.0f).margin(1e-4f));
            CHECK(gpu_o0[3] == Catch::Approx(6.0f).margin(1e-4f));
        }
    }
}

TEST_CASE("Metal PipelineCache negative-caches failed pipelines against infinite retries",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    const bool old_async = Settings::values.metal_async_shader_compilation.GetValue();
    struct AsyncSettingGuard {
        bool restore;
        ~AsyncSettingGuard() {
            Settings::values.metal_async_shader_compilation.SetValue(restore);
        }
    } async_guard{old_async};

    Metal::Scheduler scheduler(device);
    Metal::PipelineCache cache(device, scheduler);
    PipelineCacheTestFixture fixture(device);

    Settings::values.metal_async_shader_compilation.SetValue(true);
    cache.ResetCompileMetrics();

    Metal::PipelineInfo failing_info = fixture.MakePipelineInfo(true);
    // MeshGS with object flag enabled while binding a non-object mesh shader deterministically
    // yields a nil pipeline cleanly without triggering Metal API validation aborts.
    failing_info.is_mesh_gs = true;
    failing_info.mesh_gs_uses_object = true;

    REQUIRE(cache.UseProgrammableMeshShader(fixture.regs, fixture.setup));
    cache.UseFragmentShader(fixture.regs, true, false);
    CHECK_FALSE(cache.PrepareAcceleratedPipelineOrQueueAsync(failing_info, fixture.regs));
    cache.WaitForAsyncWorkers();

    const auto after_first = cache.GetCompileMetrics();
    CHECK(after_first.async_library_compiles == 2);
    CHECK(after_first.async_pipeline_compiles == 0);

    // Subsequent draw attempts with the same failed key must immediately return false without
    // re-queueing or recompiling shaders/pipelines.
    id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp);
    REQUIRE(enc != nil);
    for (int i = 0; i < 20; ++i) {
        REQUIRE(cache.UseProgrammableMeshShader(fixture.regs, fixture.setup));
        cache.UseFragmentShader(fixture.regs, true, false);
        CHECK_FALSE(cache.PrepareAcceleratedPipelineOrQueueAsync(failing_info, fixture.regs));
        CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, failing_info, {}, true));
        CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, failing_info, {}, false));
    }
    scheduler.EndEncoding();
    scheduler.Finish();
    cache.WaitForAsyncWorkers();

    const auto after_retries = cache.GetCompileMetrics();
    CHECK(after_retries.async_library_compiles == after_first.async_library_compiles);
    CHECK(after_retries.async_pipeline_compiles == after_first.async_pipeline_compiles);
    CHECK(after_retries.sync_library_compiles == 0);
    CHECK(after_retries.sync_pipeline_compiles == 0);

    // Reset negative cache, then verify synchronous mode also caches failure after first attempt.
    std::atomic_bool stop{false};
    cache.LoadCache(0, stop, {});
    Settings::values.metal_async_shader_compilation.SetValue(false);
    REQUIRE(cache.UseProgrammableMeshShader(fixture.regs, fixture.setup));
    cache.UseFragmentShader(fixture.regs, true, false);
    REQUIRE(cache.PrepareAcceleratedPipelineOrQueueAsync(failing_info, fixture.regs));

    enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp);
    REQUIRE(enc != nil);
    CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, failing_info, {}, true));
    for (int i = 0; i < 10; ++i) {
        CHECK_FALSE(cache.PrepareAcceleratedPipelineOrQueueAsync(failing_info, fixture.regs));
        CHECK_FALSE(cache.BindPipeline((__bridge void*)enc, failing_info, {}, true));
    }
    scheduler.EndEncoding();
    scheduler.Finish();

    // Reset again, then verify non-HW-VS draws with Uber fallback stop re-queueing failed
    // specialized keys once cached in failed_pipelines while still rendering cleanly via UberFS.
    cache.LoadCache(0, stop, {});
    Settings::values.metal_async_shader_compilation.SetValue(true);
    cache.UseTrivialVertexShader();
    cache.UseFragmentShader(fixture.regs, true, false);
    Metal::PipelineInfo non_hw_fail = fixture.MakePipelineInfo(false);
    non_hw_fail.is_hw_vs = false;
    non_hw_fail.is_mesh_gs = true;
    non_hw_fail.mesh_gs_uses_object = true;

    enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp);
    REQUIRE(enc != nil);
    bool used_uber = false;
    REQUIRE(cache.BindPipeline((__bridge void*)enc, non_hw_fail, {}, fixture.regs, false, true,
                               &used_uber));
    CHECK(used_uber);
    scheduler.EndEncoding();
    scheduler.Finish();
    cache.WaitForAsyncWorkers();

    const auto after_non_hw_first = cache.GetCompileMetrics();
    enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp);
    REQUIRE(enc != nil);
    for (int i = 0; i < 10; ++i) {
        used_uber = false;
        REQUIRE(cache.BindPipeline((__bridge void*)enc, non_hw_fail, {}, fixture.regs, false, true,
                                   &used_uber));
        CHECK(used_uber);
    }
    scheduler.EndEncoding();
    scheduler.Finish();
    cache.WaitForAsyncWorkers();

    const auto after_non_hw_retries = cache.GetCompileMetrics();
    CHECK(after_non_hw_retries.async_library_compiles == after_non_hw_first.async_library_compiles);
    CHECK(after_non_hw_retries.async_pipeline_compiles ==
          after_non_hw_first.async_pipeline_compiles);
    CHECK(after_non_hw_retries.uber_fallback_draws ==
          after_non_hw_first.uber_fallback_draws + 10);
}

TEST_CASE("Metal HW-Depth Early-Z codegen and rendering parity", "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using DepthBuffering = Pica::RasterizerRegs::DepthBuffering;
    using FogMode = Pica::TexturingRegs::FogMode;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.metal_async_shader_compilation.SetValue(false);
    Settings::values.use_hw_shader.SetValue(false);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    auto encode_f24 = [](f32 v) -> u32 {
        if (v == 0.0f) {
            return 0u;
        }
        const u32 bits = std::bit_cast<u32>(v);
        const u32 sign = (bits >> 31) & 1u;
        const s32 exp32 = static_cast<s32>((bits >> 23) & 0xFFu);
        const u32 mant = (bits >> 7) & 0xFFFFu;
        const u32 exp24 = static_cast<u32>(exp32 - 64) & 0x7Fu;
        return (sign << 23) | (exp24 << 16) | mant;
    };

    auto make_depth_regs = [&](f32 depth_scale, f32 depth_offset, DepthBuffering mode) {
        Pica::RegsInternal r = MakeBasicTevPrimaryRegs();
        r.rasterizer.depthmap_enable.Assign(mode);
        r.rasterizer.viewport_depth_range.Assign(encode_f24(depth_scale));
        r.rasterizer.viewport_depth_near_plane.Assign(encode_f24(depth_offset));
        r.framebuffer.framebuffer.allow_depth_stencil_write.Assign(1);
        r.framebuffer.output_merger.depth_test_enable.Assign(1);
        r.framebuffer.output_merger.depth_write_enable.Assign(1);
        r.framebuffer.output_merger.depth_test_func.Assign(CompareFunc::Always);
        r.texturing.fog_mode.Assign(FogMode::Fog);
        r.texturing.fog_flip.Assign(0);
        return r;
    };

    // 1. Range classification & codegen checks (PicaFS & PicaUberFS)
    {
        const auto std_regs = make_depth_regs(-1.0f, 0.0f, DepthBuffering::ZBuffering);
        const auto std_hw = ComputeHardwareDepthRange(std_regs);
        CHECK(std_hw.use_hw_depth);
        CHECK(std_hw.znear == Catch::Approx(0.0f).margin(1e-5f));
        CHECK(std_hw.zfar == Catch::Approx(1.0f).margin(1e-5f));

        const auto scaled_regs = make_depth_regs(-0.5f, 0.25f, DepthBuffering::ZBuffering);
        const auto scaled_hw = ComputeHardwareDepthRange(scaled_regs);
        CHECK(scaled_hw.use_hw_depth);
        CHECK(scaled_hw.znear == Catch::Approx(0.25f).margin(1e-5f));
        CHECK(scaled_hw.zfar == Catch::Approx(0.75f).margin(1e-5f));

        const auto rev_regs = make_depth_regs(1.0f, 1.0f, DepthBuffering::ZBuffering);
        const auto rev_hw = ComputeHardwareDepthRange(rev_regs);
        CHECK(rev_hw.use_hw_depth);
        CHECK(rev_hw.znear == Catch::Approx(1.0f).margin(1e-5f));
        CHECK(rev_hw.zfar == Catch::Approx(0.0f).margin(1e-5f));

        const auto oob_near_regs = make_depth_regs(-1.0f, -0.1f, DepthBuffering::ZBuffering);
        CHECK_FALSE(ComputeHardwareDepthRange(oob_near_regs).use_hw_depth);

        const auto oob_far_regs = make_depth_regs(-1.0f, 0.25f, DepthBuffering::ZBuffering);
        CHECK_FALSE(ComputeHardwareDepthRange(oob_far_regs).use_hw_depth);

        const auto wbuf_regs = make_depth_regs(-1.0f, 0.0f, DepthBuffering::WBuffering);
        CHECK_FALSE(ComputeHardwareDepthRange(wbuf_regs).use_hw_depth);

        auto shadow_regs = std_regs;
        shadow_regs.framebuffer.output_merger.fragment_operation_mode.Assign(
            Pica::FramebufferRegs::FragmentOperationMode::Shadow);
        CHECK_FALSE(ComputeHardwareDepthRange(shadow_regs).use_hw_depth);

        Pica::Shader::Profile profile{};
        profile.has_gl_ext_framebuffer_fetch = device.SupportsFramebufferFetch();
        const Pica::Shader::FSConfig fs_cfg{std_regs, false, true};

        MetalBlendConfig hw_blend{};
        hw_blend.has_color_attachment = 1;
        hw_blend.has_depth_attachment = 1;
        hw_blend.use_hw_depth = 1;
        hw_blend.Normalize();
        const std::string hw_fs_src = GenerateFragmentShader(fs_cfg, hw_blend, profile);
        CHECK(hw_fs_src.find("[[depth(any)]]") == std::string::npos);
        CHECK(hw_fs_src.find("[[early_fragment_tests]]") == std::string::npos);
        CHECK(hw_fs_src.find("const float depth = saturate(in.position.z);") != std::string::npos);
        CHECK(hw_fs_src.find("fma(-in.position.z, fs_data.depth_scale, fs_data.depth_offset)") ==
              std::string::npos);

        MetalBlendConfig sw_blend{};
        sw_blend.has_color_attachment = 1;
        sw_blend.has_depth_attachment = 1;
        sw_blend.use_hw_depth = 0;
        sw_blend.Normalize();
        const std::string sw_fs_src = GenerateFragmentShader(fs_cfg, sw_blend, profile);
        CHECK(sw_fs_src.find("[[depth(any)]]") != std::string::npos);
        CHECK(sw_fs_src.find("[[early_fragment_tests]]") == std::string::npos);

        const std::string uber_src = GenerateUberFragmentShader(false);
        CHECK(uber_src.find("[[early_fragment_tests]]") == std::string::npos);
        CHECK(uber_src.find("if (fs_uber.use_hw_depth != 0u)") != std::string::npos);
        CHECK(uber_src.find("depth = saturate(in.position.z);") != std::string::npos);
        CHECK(uber_src.find("uber_fs_2d_hwdepth") != std::string::npos);
        CHECK(uber_src.find("uber_fs_cube_hwdepth") != std::string::npos);

        CHECK(BuildUberFSUniforms(std_regs, 0xFu, true, true).use_hw_depth == 1u);
        CHECK(BuildUberFSUniforms(oob_near_regs, 0xFu, true, true).use_hw_depth == 0u);
        CHECK(BuildUberFSUniforms(wbuf_regs, 0xFu, true, true).use_hw_depth == 0u);
    }

    // 2. Verify PipelineCache prewarmed HW-depth 2D Uber PSOs (both color+depth & depth-only)
    {
        Settings::values.metal_async_shader_compilation.SetValue(true);
        Metal::Scheduler scheduler{device};
        Metal::PipelineCache cache{device, scheduler};
        const auto std_regs = make_depth_regs(-1.0f, 0.0f, DepthBuffering::ZBuffering);
        cache.WaitForAsyncWorkers(); // let the background fast-mode prewarm finish first
        cache.ResetCompileMetrics();

        constexpr u32 kDim = 16;
        MTLTextureDescriptor* cd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        cd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> col_tex = [device.GetDevice() newTextureWithDescriptor:cd];

        MTLTextureDescriptor* dd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        dd.usage = MTLTextureUsageRenderTarget;
        dd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> dep_tex = [device.GetDevice() newTextureWithDescriptor:dd];

        for (bool with_color : {true, false}) {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            Metal::RenderPassKey rp_key{};
            if (with_color) {
                rp.colorAttachments[0].texture = col_tex;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp_key.color.texture = (__bridge const void*)col_tex;
            }
            rp.depthAttachment.texture = dep_tex;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.clearDepth = 1.0;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp_key.depth.texture = (__bridge const void*)dep_tex;

            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
            REQUIRE(enc != nil);
            cache.UseTrivialVertexShader();
            cache.UseFragmentShader(std_regs, with_color, true);

            Metal::PipelineInfo pi{};
            pi.is_hw_vs = false;
            pi.attachments.color_pixel_format =
                with_color ? static_cast<u32>(MTLPixelFormatRGBA8Unorm) : 0u;
            pi.attachments.depth_pixel_format = static_cast<u32>(MTLPixelFormatDepth32Float);
            pi.attachments.sample_count = 1;
            pi.depth_stencil.depth_test_enable.Assign(1);
            pi.depth_stencil.depth_write_enable.Assign(1);
            pi.depth_stencil.depth_compare_op.Assign(CompareFunc::Always);
            pi.blending.color_write_mask = with_color ? 0xFu : 0u;

            bool used_uber = false;
            REQUIRE(cache.BindPreparedPipeline((__bridge void*)enc, nullptr, pi, {}, std_regs,
                                               false, false, true, &used_uber,
                                               &scheduler.GetRenderEncoderState()));
            CHECK(used_uber);
            scheduler.EndEncoding();
            scheduler.Finish();
        }
        cache.WaitForAsyncWorkers();
        const auto m = cache.GetCompileMetrics();
        CHECK(m.uber_ondemand_pso_compiles == 0);
        CHECK(m.uber_fallback_draws == 2);
        Settings::values.metal_async_shader_compilation.SetValue(false);
    }

    // 3. GPU rendering parity under MTL_DEBUG_LAYER=1:
    //    Standard-Z, Scaled/shifted Z, Reverse-Z (znear > zfar), and out-of-range / WBuffering.
    Metal::Scheduler scheduler{device};
    id<MTLFunction> vs_fn = CompileEdgeQuadVertexFunction(device);
    REQUIRE(vs_fn != nil);
    MTLVertexDescriptor* vdesc = MakeEdgeQuadVertexDescriptor();

    const std::string probe_src = R"(
#include <metal_stdlib>
using namespace metal;
struct ProbeIn {
    float4 pos [[attribute(0)]];
    float4 col [[attribute(1)]];
};
struct ProbeOut {
    float4 position [[position]];
    float4 color;
};
vertex ProbeOut probe_vtx(ProbeIn in [[stage_in]]) {
    ProbeOut out;
    out.position = in.pos;
    out.color = in.col;
    return out;
}
fragment float4 probe_frag(ProbeOut in [[stage_in]]) {
    return in.color;
}
)";
    id<MTLLibrary> probe_lib = device.CompileShaderLibrary(probe_src, "hw_depth_probe_test");
    REQUIRE(probe_lib != nil);
    id<MTLFunction> probe_vs_fn = [probe_lib newFunctionWithName:@"probe_vtx"];
    id<MTLFunction> probe_fs_fn = [probe_lib newFunctionWithName:@"probe_frag"];
    REQUIRE(probe_vs_fn != nil);
    REQUIRE(probe_fs_fn != nil);

    const std::string uber_src = GenerateUberFragmentShader(false);
    id<MTLLibrary> uber_lib = device.CompileShaderLibrary(uber_src, "hw_depth_uber_test");
    REQUIRE(uber_lib != nil);
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    id<MTLFunction> uber_col_fn =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color", fc_fp16);
    id<MTLFunction> uber_col_dep_fn =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color_depth", fc_fp16);
    id<MTLFunction> uber_hwdepth_only_fn =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_hwdepth", fc_fp16);
    REQUIRE(uber_col_fn != nil);
    REQUIRE(uber_col_dep_fn != nil);
    REQUIRE(uber_hwdepth_only_fn != nil);

    auto build_pso = [&](id<MTLFunction> fs_fn, bool has_color, bool is_uber) {
        MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc.vertexFunction = vs_fn;
        pdesc.fragmentFunction = fs_fn;
        pdesc.vertexDescriptor = vdesc;
        pdesc.colorAttachments[0].pixelFormat =
            has_color ? MTLPixelFormatRGBA8Unorm : MTLPixelFormatInvalid;
        if (has_color) {
            pdesc.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
            pdesc.colorAttachments[0].blendingEnabled = NO;
        }
        (void)is_uber;
        pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        pdesc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc error:&err];
        INFO("PSO err: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);
        return pso;
    };

    MTLRenderPipelineDescriptor* probe_pdesc = [[MTLRenderPipelineDescriptor alloc] init];
    probe_pdesc.vertexFunction = probe_vs_fn;
    probe_pdesc.fragmentFunction = probe_fs_fn;
    probe_pdesc.vertexDescriptor = vdesc;
    probe_pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    probe_pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    probe_pdesc.rasterSampleCount = 1;
    NSError* probe_err = nil;
    id<MTLRenderPipelineState> probe_pso =
        [device.GetDevice() newRenderPipelineStateWithDescriptor:probe_pdesc error:&probe_err];
    REQUIRE(probe_pso != nil);

    MTLDepthStencilDescriptor* ds_write_desc = [[MTLDepthStencilDescriptor alloc] init];
    ds_write_desc.depthCompareFunction = MTLCompareFunctionAlways;
    ds_write_desc.depthWriteEnabled = YES;
    id<MTLDepthStencilState> ds_write =
        [device.GetDevice() newDepthStencilStateWithDescriptor:ds_write_desc];

    MTLDepthStencilDescriptor* ds_probe_desc = [[MTLDepthStencilDescriptor alloc] init];
    ds_probe_desc.depthCompareFunction = MTLCompareFunctionLess;
    ds_probe_desc.depthWriteEnabled = NO;
    id<MTLDepthStencilState> ds_probe =
        [device.GetDevice() newDepthStencilStateWithDescriptor:ds_probe_desc];

    constexpr u32 kDim = 16;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;

    MTLTextureDescriptor* dt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    dt_desc.usage = MTLTextureUsageRenderTarget;
    dt_desc.storageMode = MTLStorageModePrivate;

    EdgeDummyResources dummy = CreateEdgeDummyResources(device);
    // Linear Fog LUT ramp: index i -> factor = 1.0 - i / 128.0 (strong Fog dependency on depth!)
    {
        auto* lut_lf = static_cast<Common::Vec2f*>([dummy.lut_buf contents]);
        for (u32 i = 0; i < 128; ++i) {
            const float f0 = 1.0f - static_cast<float>(i) / 128.0f;
            const float diff = -1.0f / 128.0f;
            lut_lf[i] = Common::Vec2f{f0, diff};
        }
    }

    auto render_and_readback = [&](id<MTLRenderPipelineState> pso, bool bind_uber,
                                   const Pica::RegsInternal& regs, const FSUniformData& fs_u,
                                   const std::array<EdgeQuadVert, 6>& quad, f32 znear, f32 zfar,
                                   f32 probe_pass_z, f32 probe_fail_z, bool color_target = true) {
        id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];
        id<MTLTexture> dt = [device.GetDevice() newTextureWithDescriptor:dt_desc];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.1, 0.1, 0.1, 1.0);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.depthAttachment.texture = dt;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 1.0;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;

        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge const void*)rt;
        rp_key.depth.texture = (__bridge const void*)dt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);

        const MetalFSDynamicUniforms fs_dyn =
            BuildFSDynamicUniforms(regs, color_target, true, false);
        const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(regs, 0xFu, color_target, true);

        const MTLViewport vp{0.0, 0.0, static_cast<double>(kDim), static_cast<double>(kDim),
                           static_cast<double>(znear), static_cast<double>(zfar)};
        [enc setViewport:vp];
        [enc setRenderPipelineState:pso];
        [enc setDepthStencilState:ds_write];
        [enc setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
        BindEdgeCommonFragmentResources(enc, fs_u, fs_dyn, bind_uber ? &uber_uni : nullptr, dummy,
                                        nil);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

        // Depth probe pass using standard [0, 1] viewport to verify exact stored depth value:
        // left half passes (< stored depth), right half fails (> stored depth).
        const MTLViewport probe_vp{0.0, 0.0, static_cast<double>(kDim), static_cast<double>(kDim),
                                     0.0, 1.0};
        [enc setViewport:probe_vp];
        [enc setDepthStencilState:ds_probe];
        [enc setRenderPipelineState:probe_pso];
        const auto left_probe = MakeEdgeQuadVerts(-1.0f, -1.0f, 0.0f, 1.0f, probe_pass_z,
                                                  Common::Vec4f{0.0f, 1.0f, 0.0f, 1.0f});
        [enc setVertexBytes:left_probe.data() length:sizeof(left_probe) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

        const auto right_probe = MakeEdgeQuadVerts(0.0f, -1.0f, 1.0f, 1.0f, probe_fail_z,
                                                   Common::Vec4f{1.0f, 0.0f, 0.0f, 1.0f});
        [enc setVertexBytes:right_probe.data() length:sizeof(right_probe) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];

        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> px(kDim * kDim * 4);
        [rt getBytes:px.data()
            bytesPerRow:kDim * 4
             fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
            mipmapLevel:0];
        return px;
    };

    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = device.SupportsFramebufferFetch();

    auto compile_spec_pso = [&](const Pica::RegsInternal& regs, bool use_hw_depth) {
        MetalBlendConfig blend{};
        blend.has_color_attachment = 1;
        blend.has_depth_attachment = 1;
        blend.use_hw_depth = use_hw_depth ? 1u : 0u;
        blend.Normalize();
        const Pica::Shader::FSConfig cfg{regs, false, true};
        const std::string src = GenerateFragmentShader(cfg, blend, profile);
        id<MTLLibrary> lib =
            device.CompileShaderLibrary(ExtractFSUniformCheckShader(src), "hw_depth_spec");
        REQUIRE(lib != nil);
        id<MTLFunction> fn = [lib newFunctionWithName:@"fragment_main"];
        REQUIRE(fn != nil);
        return build_pso(fn, true, false);
    };

    struct DepthTestCase {
        const char* name;
        f32 scale;
        f32 offset;
        DepthBuffering mode;
        f32 ndc_z;
        f32 clip_w;
        f32 probe_pass_z;
        f32 probe_fail_z;
        bool expect_hw;
    };

    const std::array<DepthTestCase, 5> cases{{
        {"Standard-Z", -1.0f, 0.0f, DepthBuffering::ZBuffering, 0.4f, 1.0f, 0.35f, 0.45f, true},
        {"Scaled/shifted-Z", -0.5f, 0.25f, DepthBuffering::ZBuffering, 0.4f, 1.0f, 0.42f, 0.48f,
         true},
        {"Reverse-Z (znear > zfar)", 1.0f, 1.0f, DepthBuffering::ZBuffering, 0.3f, 1.0f, 0.65f,
         0.75f, true},
        {"Out-of-range fallback", -1.0f, -0.1f, DepthBuffering::ZBuffering, 0.4f, 1.0f, 0.25f, 0.35f,
         false},
        {"WBuffering fallback", -1.0f, 0.0f, DepthBuffering::WBuffering, 0.6f, 0.5f, 0.25f, 0.35f,
         false},
    }};

    for (const auto& tc : cases) {
        INFO("Depth case: " << tc.name);
        const auto regs = make_depth_regs(tc.scale, tc.offset, tc.mode);
            const auto hw_range = ComputeHardwareDepthRange(regs);
            CHECK(hw_range.use_hw_depth == tc.expect_hw);

            FSUniformData fs_u{};
            fs_u.depth_scale = Pica::f24::FromRaw(regs.rasterizer.viewport_depth_range).ToFloat32();
            fs_u.depth_offset =
                Pica::f24::FromRaw(regs.rasterizer.viewport_depth_near_plane).ToFloat32();
            fs_u.fog_color = {0.9f, 0.3f, 0.1f};
            for (auto& s : fs_u.tev_scale) {
                s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
            }

            auto quad =
                MakeEdgeQuadVerts(-1.0f, -1.0f, 1.0f, 1.0f, tc.ndc_z, {0.2f, 0.5f, 0.9f, 1.0f});
            for (auto& v : quad) {
                v.pos[0] *= tc.clip_w;
                v.pos[1] *= tc.clip_w;
                v.pos[2] = tc.ndc_z * tc.clip_w;
                v.pos[3] = tc.clip_w;
            }

            id<MTLRenderPipelineState> ref_pso = compile_spec_pso(regs, false);
            const auto px_ref = render_and_readback(ref_pso, false, regs, fs_u, quad, 0.0f, 1.0f,
                                                    tc.probe_pass_z, tc.probe_fail_z);

            id<MTLRenderPipelineState> test_pso =
                compile_spec_pso(regs, hw_range.use_hw_depth);
            const f32 vp_near = hw_range.use_hw_depth ? hw_range.znear : 0.0f;
            const f32 vp_far = hw_range.use_hw_depth ? hw_range.zfar : 1.0f;
            const auto px_spec = render_and_readback(test_pso, false, regs, fs_u, quad, vp_near,
                                                     vp_far, tc.probe_pass_z, tc.probe_fail_z);

            id<MTLRenderPipelineState> uber_pso =
                build_pso(hw_range.use_hw_depth ? uber_col_fn : uber_col_dep_fn, true, true);
            const auto px_uber = render_and_readback(uber_pso, true, regs, fs_u, quad, vp_near,
                                                     vp_far, tc.probe_pass_z, tc.probe_fail_z);

            CHECK(px_spec == px_ref);
            CHECK(px_uber == px_ref);

            // Verify left half passed probe (bright green [0, 255, 0, 255]) and right half kept
            // fogged quad color (not green [0,255,0] and not red [255,0,0]).
            const std::size_t left_off = (4 * kDim + 2) * 4;
            CHECK(px_spec[left_off + 0] == 0);
            CHECK(px_spec[left_off + 1] == 255);
            CHECK(px_spec[left_off + 2] == 0);

            const std::size_t right_off = (4 * kDim + (kDim - 3)) * 4;
            CHECK(px_spec[right_off + 0] > 50);
            CHECK(px_spec[right_off + 2] > 50);
            CHECK(px_spec[right_off + 1] < 200);
    }

    // 4. Depth-only HW-depth (`uber_fs_2d_hwdepth` `void`) writes hardware depth accurately
    {
        const auto std_regs = make_depth_regs(-0.5f, 0.25f, DepthBuffering::ZBuffering);
        id<MTLRenderPipelineState> dep_only_pso = build_pso(uber_hwdepth_only_fn, false, true);
        id<MTLTexture> dt = [device.GetDevice() newTextureWithDescriptor:dt_desc];
        id<MTLTexture> probe_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = dt;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.clearDepth = 1.0;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.depth.texture = (__bridge const void*)dt;

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);

        FSUniformData fs_u{};
        fs_u.depth_scale = -0.5f;
        fs_u.depth_offset = 0.25f;
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(std_regs, false, true, false);
        const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(std_regs, 0u, false, true);
        const MTLViewport vp{0.0, 0.0, static_cast<double>(kDim), static_cast<double>(kDim), 0.25,
                           0.75};
        [enc setViewport:vp];
        [enc setRenderPipelineState:dep_only_pso];
        [enc setDepthStencilState:ds_write];
        const auto quad =
            MakeEdgeQuadVerts(-1.0f, -1.0f, 1.0f, 1.0f, 0.4f, {1.0f, 1.0f, 1.0f, 1.0f});
        [enc setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
        BindEdgeCommonFragmentResources(enc, fs_u, fs_dyn, &uber_uni, dummy, nil);
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();

        MTLRenderPassDescriptor* prp = [MTLRenderPassDescriptor renderPassDescriptor];
        prp.colorAttachments[0].texture = probe_rt;
        prp.colorAttachments[0].loadAction = MTLLoadActionClear;
        prp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
        prp.colorAttachments[0].storeAction = MTLStoreActionStore;
        prp.depthAttachment.texture = dt;
        prp.depthAttachment.loadAction = MTLLoadActionLoad;
        prp.depthAttachment.storeAction = MTLStoreActionDontCare;
        Metal::RenderPassKey prp_key{};
        prp_key.color.texture = (__bridge const void*)probe_rt;
        prp_key.depth.texture = (__bridge const void*)dt;

        id<MTLRenderCommandEncoder> penc = scheduler.BeginRenderPass(prp_key, prp, false);
        REQUIRE(penc != nil);
        [penc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kDim),
                                      static_cast<double>(kDim), 0.0, 1.0}];
        [penc setDepthStencilState:ds_probe];
        [penc setRenderPipelineState:probe_pso];
        const auto pass_q = MakeEdgeQuadVerts(-1.0f, -1.0f, 0.0f, 1.0f, 0.42f,
                                              Common::Vec4f{0.0f, 1.0f, 0.0f, 1.0f});
        [penc setVertexBytes:pass_q.data() length:sizeof(pass_q) atIndex:0];
        [penc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        const auto fail_q = MakeEdgeQuadVerts(0.0f, -1.0f, 1.0f, 1.0f, 0.48f,
                                              Common::Vec4f{1.0f, 0.0f, 0.0f, 1.0f});
        [penc setVertexBytes:fail_q.data() length:sizeof(fail_q) atIndex:0];
        [penc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> px(kDim * kDim * 4);
        [probe_rt getBytes:px.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        const std::size_t left_off = (4 * kDim + 2) * 4;
        const std::size_t right_off = (4 * kDim + (kDim - 3)) * 4;
        CHECK(px[left_off + 1] == 255);
        CHECK(px[right_off + 0] == 0);
        CHECK(px[right_off + 1] == 0);
    }
}

TEST_CASE("Metal RenderEncoderStateCache invalidation across ClearSubRect",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_hw_shader.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(false);
    Settings::values.texture_filter.SetValue(Settings::TextureFilter::NoFilter);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};
    Metal::BlitHelper& blit_helper = runtime.GetBlitHelper();
    Metal::PipelineCache cache{device, scheduler};

    constexpr u32 kDim = 32;
    VideoCore::SurfaceParams surf_params{};
    surf_params.addr = Memory::VRAM_PADDR;
    surf_params.width = kDim;
    surf_params.height = kDim;
    surf_params.stride = kDim;
    surf_params.levels = 1;
    surf_params.res_scale = 1;
    surf_params.sample_count = 1;
    surf_params.is_tiled = false;
    surf_params.texture_type = VideoCore::TextureType::Texture2D;
    surf_params.pixel_format = VideoCore::PixelFormat::RGBA8;
    surf_params.type = VideoCore::SurfaceType::Color;
    surf_params.UpdateParams();

    Metal::Surface color_surf{runtime, surf_params};
    // Initial full clear so background starts black
    VideoCore::TextureClear init_clear{};
    init_clear.texture_level = 0;
    init_clear.texture_layer = 0;
    init_clear.texture_rect = surf_params.GetRect();
    init_clear.value.color = Common::Vec4f{0.0f, 0.0f, 0.0f, 1.0f};
    blit_helper.ClearSubRect(color_surf, init_clear, false);

    struct TestHardwareVertex {
        float position[4];
        float color[4];
        float tex_coord0[2];
        float tex_coord1[2];
        float tex_coord2[2];
        float tex_coord0_w;
        float normquat[4];
        float view[3];
    };
    static_assert(sizeof(TestHardwareVertex) == 88);

    auto make_trivial_quad = [](const std::array<float, 4>& col) {
        auto v = [&](float x, float y) -> TestHardwareVertex {
            return TestHardwareVertex{
                .position = {x, y, -0.5f, 1.0f},
                .color = {col[0], col[1], col[2], col[3]},
                .tex_coord0 = {0.0f, 0.0f},
                .tex_coord1 = {0.0f, 0.0f},
                .tex_coord2 = {0.0f, 0.0f},
                .tex_coord0_w = 1.0f,
                .normquat = {0.0f, 0.0f, 0.0f, 1.0f},
                .view = {0.0f, 0.0f, 1.0f},
            };
        };
        return std::array<TestHardwareVertex, 6>{
            v(-1.0f, -1.0f), v(1.0f, -1.0f), v(-1.0f, 1.0f),
            v(-1.0f, 1.0f),  v(1.0f, -1.0f), v(1.0f, 1.0f),
        };
    };

    const EdgeDummyResources dummy = CreateEdgeDummyResources(device);
    const Pica::RegsInternal regs = MakeBasicTevPrimaryRegs();
    VSUniformData vs_u{};
    vs_u.enable_clip1 = 0;
    vs_u.flip_viewport = 1;
#ifdef ENABLE_FREECAM
    vs_u.freecam_skip_2d = 1;
#endif
    FSUniformData fs_u{};
    fs_u.depth_scale = -1.0f;
    fs_u.depth_offset = 0.0f;
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(regs, true, false, false);
    const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(regs, 0xFu, true, false);

    Metal::PipelineInfo pi{};
    pi.is_hw_vs = false;
    pi.attachments.color_pixel_format = static_cast<u32>(color_surf.Handle().pixelFormat);
    pi.attachments.sample_count = 1;
    pi.blending.color_write_mask = 0xFu;
    pi.rasterization.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
    pi.rasterization.flip_viewport.Assign(1);

    Metal::RenderPassKey rp_key{};
    rp_key.color.texture = (__bridge const void*)color_surf.Handle();

    const bool use_mtl4 = scheduler.SupportsMetal4();
    if (use_mtl4) {
        device.AddResidencyAllocation(dummy.lut_buf);
        device.AddResidencyAllocation(dummy.dummy_2d);
        device.AddResidencyAllocation(dummy.dummy_shadow);
    }

    auto acquire_encoder = [&]() -> id {
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                if (id<MTL4RenderCommandEncoder> enc4 =
                        scheduler.TryReuseMetal4RenderPass(rp_key, true)) {
                    return enc4;
                }
                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = color_surf.Handle();
                rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                return scheduler.BeginMetal4RenderPass(rp_key, rp, true);
            }
        }
        id<MTLRenderCommandEncoder> enc = scheduler.TryReuseRenderPass(rp_key, true);
        if (enc != nil) {
            return enc;
        }
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = color_surf.Handle();
        rp.colorAttachments[0].loadAction = MTLLoadActionLoad;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        return scheduler.BeginRenderPass(rp_key, rp, true);
    };

    auto reuse_encoder = [&]() -> id {
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                return scheduler.TryReuseMetal4RenderPass(rp_key, true);
            }
        }
        return scheduler.TryReuseRenderPass(rp_key, true);
    };

    auto encode_pica_draw = [&](id enc, const std::array<TestHardwareVertex, 6>& quad,
                                const MTLScissorRect& sc) {
        cache.UseTrivialVertexShader();
        cache.UseFragmentShader(regs, true, false);
        Metal::RenderEncoderStateCache& enc_state = scheduler.GetRenderEncoderState();
        bool used_uber = false;
        const bool can_uber = cache.CanUseUberFragmentShader(regs, true, false);
        REQUIRE(cache.BindPreparedPipeline((__bridge void*)enc, nullptr, pi, {}, regs, true, false,
                                           can_uber, &used_uber, &enc_state));

        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                id<MTL4RenderCommandEncoder> enc4 = static_cast<id<MTL4RenderCommandEncoder>>(enc);
                if (!enc_state.has_viewport || enc_state.vp_w != static_cast<double>(kDim)) {
                    [enc4 setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kDim),
                                                  static_cast<double>(kDim), 0.0, 1.0}];
                    enc_state.vp_w = static_cast<double>(kDim);
                    enc_state.vp_h = static_cast<double>(kDim);
                    enc_state.has_viewport = true;
                }
                if (!enc_state.has_scissor || enc_state.sc_x != sc.x || enc_state.sc_y != sc.y ||
                    enc_state.sc_w != sc.width || enc_state.sc_h != sc.height) {
                    [enc4 setScissorRect:sc];
                    enc_state.sc_x = static_cast<u32>(sc.x);
                    enc_state.sc_y = static_cast<u32>(sc.y);
                    enc_state.sc_w = static_cast<u32>(sc.width);
                    enc_state.sc_h = static_cast<u32>(sc.height);
                    enc_state.has_scissor = true;
                }
                id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                [vt setAddress:scheduler.WriteMetal4InlineBytes(quad.data(), sizeof(quad))
                       atIndex:0];
                [vt setAddress:scheduler.WriteMetal4InlineBytes(&vs_u, sizeof(vs_u)) atIndex:16];
                [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                [ft setAddress:scheduler.WriteMetal4InlineBytes(&fs_u, sizeof(fs_u)) atIndex:0];
                [ft setAddress:dummy.lut_buf.gpuAddress atIndex:1];
                [ft setAddress:dummy.lut_buf.gpuAddress atIndex:2];
                [ft setAddress:dummy.lut_buf.gpuAddress atIndex:3];
                [ft setAddress:scheduler.WriteMetal4InlineBytes(&fs_dyn, sizeof(fs_dyn)) atIndex:4];
                if (used_uber) {
                    [ft setAddress:scheduler.WriteMetal4InlineBytes(&uber_uni, sizeof(uber_uni))
                           atIndex:5];
                }
                for (u32 i = 0; i < 3; ++i) {
                    [ft setTexture:dummy.dummy_2d.gpuResourceID atIndex:i];
                    [ft setSamplerState:dummy.samp.gpuResourceID atIndex:i];
                }
                for (u32 i = 3; i <= 8; ++i) {
                    [ft setTexture:dummy.dummy_shadow.gpuResourceID atIndex:i];
                }
                [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                enc_state.has_frag_bytes4 = true;
                enc_state.has_frag_bytes5 = used_uber;
                [enc4 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                return;
            }
        }

        id<MTLRenderCommandEncoder> enc3 = static_cast<id<MTLRenderCommandEncoder>>(enc);
        if (!enc_state.has_viewport || enc_state.vp_w != static_cast<double>(kDim)) {
            [enc3 setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kDim),
                                          static_cast<double>(kDim), 0.0, 1.0}];
            enc_state.vp_w = static_cast<double>(kDim);
            enc_state.vp_h = static_cast<double>(kDim);
            enc_state.has_viewport = true;
        }
        if (!enc_state.has_scissor || enc_state.sc_x != sc.x || enc_state.sc_y != sc.y ||
            enc_state.sc_w != sc.width || enc_state.sc_h != sc.height) {
            [enc3 setScissorRect:sc];
            enc_state.sc_x = static_cast<u32>(sc.x);
            enc_state.sc_y = static_cast<u32>(sc.y);
            enc_state.sc_w = static_cast<u32>(sc.width);
            enc_state.sc_h = static_cast<u32>(sc.height);
            enc_state.has_scissor = true;
        }

        [enc3 setVertexBytes:quad.data() length:sizeof(quad) atIndex:0];
        [enc3 setVertexBytes:&vs_u length:sizeof(vs_u) atIndex:16];
        BindEdgeCommonFragmentResources(enc3, fs_u, fs_dyn, used_uber ? &uber_uni : nullptr, dummy,
                                        nil);
        enc_state.has_frag_bytes4 = true;
        enc_state.has_frag_bytes5 = used_uber;
        [enc3 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
    };

    // Draw 1: Fullscreen green [0, 32) x [0, 32)
    id enc1 = acquire_encoder();
    REQUIRE(enc1 != nil);
    encode_pica_draw(enc1, make_trivial_quad({0.0f, 1.0f, 0.0f, 1.0f}), MTLScissorRect{0, 0, kDim, kDim});
    CHECK(scheduler.GetRenderEncoderState().pipeline_state != nullptr);
    CHECK(scheduler.GetRenderEncoderState().has_viewport);
    CHECK(scheduler.GetRenderEncoderState().has_scissor);

    // Mid-coalesced-pass ClearSubRect: clears center [4, 28) x [4, 28) to blue and MUST invalidate
    // the active RenderEncoderStateCache because it shares rp_key and coalesces on the same encoder!
    VideoCore::TextureClear sub_clear{};
    sub_clear.texture_level = 0;
    sub_clear.texture_layer = 0;
    sub_clear.texture_rect = Common::Rectangle<u32>{4, 28, 28, 4};
    sub_clear.value.color = Common::Vec4f{0.0f, 0.0f, 1.0f, 1.0f};
    blit_helper.ClearSubRect(color_surf, sub_clear, false);

    {
        const auto& invalidated = scheduler.GetRenderEncoderState();
        CHECK(invalidated.pipeline_state == nullptr);
        CHECK(invalidated.depth_stencil_state == nullptr);
        CHECK_FALSE(invalidated.has_viewport);
        CHECK_FALSE(invalidated.has_scissor);
        CHECK_FALSE(invalidated.has_frag_bytes4);
        CHECK_FALSE(invalidated.has_frag_bytes5);
    }

    // Subsequent draw MUST still reuse the same coalesced encoder and restore PSO/viewport/scissor
    id enc2 = reuse_encoder();
    REQUIRE(enc2 != nil);
    encode_pica_draw(enc2, make_trivial_quad({1.0f, 0.0f, 0.0f, 1.0f}),
                     MTLScissorRect{10, 10, 12, 12});

    // Second back-to-back draw within the same pass with cached PSO/viewport -> updates scissor &
    // vertex color cleanly to yellow in [14, 18) x [14, 18).
    id enc3 = reuse_encoder();
    REQUIRE(enc3 == enc2);
    encode_pica_draw(enc3, make_trivial_quad({1.0f, 1.0f, 0.0f, 1.0f}),
                     MTLScissorRect{14, 14, 4, 4});

    scheduler.EndEncoding();

    const u32 byte_size = kDim * kDim * 4;
    const VideoCore::StagingData down = runtime.FindStaging(byte_size, false);
    const VideoCore::BufferTextureCopy dl_info{
        .buffer_offset = down.offset,
        .buffer_size = byte_size,
        .texture_rect = surf_params.GetRect(),
        .texture_level = 0,
    };
    color_surf.Download(dl_info, down);

    if (use_mtl4) {
        CHECK(scheduler.GetMetal4Metrics().queue_handoffs == 0u);
        device.RemoveResidencyAllocation(dummy.lut_buf, 0);
        device.RemoveResidencyAllocation(dummy.dummy_2d, 0);
        device.RemoveResidencyAllocation(dummy.dummy_shadow, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }

    auto check_px = [&](u32 x, u32 y, u8 r, u8 g, u8 b, u8 a) {
        const std::size_t off = (static_cast<std::size_t>(y) * kDim + x) * 4;
        INFO("pixel(" << x << "," << y << ") = [" << int(down.mapped[off + 0]) << ","
                      << int(down.mapped[off + 1]) << "," << int(down.mapped[off + 2]) << ","
                      << int(down.mapped[off + 3]) << "]");
        CHECK(down.mapped[off + 0] == r);
        CHECK(down.mapped[off + 1] == g);
        CHECK(down.mapped[off + 2] == b);
        CHECK(down.mapped[off + 3] == a);
    };
    // Outer ring -> Draw 1 (green)
    check_px(2, 2, 0, 255, 0, 255);
    // Cleared subrect ring -> ClearSubRect (blue)
    check_px(6, 6, 0, 0, 255, 255);
    // Restored Draw 2 -> red
    check_px(11, 11, 255, 0, 0, 255);
    // Coalesced Draw 3 -> yellow
    check_px(15, 15, 255, 255, 0, 255);
}

TEST_CASE("Metal HW-VS and HW-Mesh PicaUberFS bridge PSO avoids CPU fallback with parity",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using DepthBuffering = Pica::RasterizerRegs::DepthBuffering;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    auto encode_f24 = [](f32 v) -> u32 {
        if (v == 0.0f) {
            return 0u;
        }
        const u32 bits = std::bit_cast<u32>(v);
        const u32 sign = (bits >> 31) & 1u;
        const s32 exp32 = static_cast<s32>((bits >> 23) & 0xFFu);
        const u32 mant = (bits >> 7) & 0xFFFFu;
        const u32 exp24 = static_cast<u32>(exp32 - 64) & 0x7Fu;
        return (sign << 23) | (exp24 << 16) | mant;
    };

    PipelineCacheTestFixture fixture(device);
    // PrimaryColor * ConstColor (stage 0) + optional Add in stage 1 (to create a fresh FS key)
    fixture.regs.lighting.disable.Assign(1);
    fixture.regs.framebuffer.framebuffer.color_format.Assign(
        Pica::FramebufferRegs::ColorFormat::RGBA8);
    fixture.regs.framebuffer.framebuffer.allow_color_write.Assign(1);
    fixture.regs.framebuffer.framebuffer.allow_depth_stencil_write.Assign(1);
    fixture.regs.framebuffer.output_merger.red_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.green_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.blue_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.alpha_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.depth_test_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.depth_write_enable.Assign(1);
    fixture.regs.framebuffer.output_merger.depth_test_func.Assign(CompareFunc::Always);
    fixture.regs.framebuffer.output_merger.alphablend_enable.Assign(0);
    fixture.regs.texturing.fog_mode.Assign(FogMode::Fog);
    fixture.regs.texturing.fog_flip.Assign(0);
    fixture.regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
    fixture.regs.texturing.tev_stage0.color_source2.Assign(TevSource::Constant);
    fixture.regs.texturing.tev_stage0.color_op.Assign(TevOp::Modulate);
    fixture.regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
    fixture.regs.texturing.tev_stage0.alpha_op.Assign(TevOp::Replace);
    for (auto* st :
         {&fixture.regs.texturing.tev_stage1, &fixture.regs.texturing.tev_stage2,
          &fixture.regs.texturing.tev_stage3, &fixture.regs.texturing.tev_stage4,
          &fixture.regs.texturing.tev_stage5}) {
        st->color_source1.Assign(TevSource::Previous);
        st->alpha_source1.Assign(TevSource::Previous);
    }

    constexpr u32 kDim = 16;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;

    MTLTextureDescriptor* dt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    dt_desc.usage = MTLTextureUsageRenderTarget;
    dt_desc.storageMode = MTLStorageModePrivate;

    id<MTLTexture> dt = [device.GetDevice() newTextureWithDescriptor:dt_desc];

    struct BridgeVert {
        float pos[4];
        float col[4];
    };
    const std::array<BridgeVert, 6> verts{{
        {{-1.0f, -1.0f, -0.4f, 1.0f}, {0.8f, 0.4f, 0.2f, 1.0f}},
        {{1.0f, -1.0f, -0.4f, 1.0f}, {0.2f, 0.9f, 0.3f, 1.0f}},
        {{-1.0f, 1.0f, -0.4f, 1.0f}, {0.3f, 0.4f, 0.9f, 1.0f}},
        {{-1.0f, 1.0f, -0.4f, 1.0f}, {0.3f, 0.4f, 0.9f, 1.0f}},
        {{1.0f, -1.0f, -0.4f, 1.0f}, {0.2f, 0.9f, 0.3f, 1.0f}},
        {{1.0f, 1.0f, -0.4f, 1.0f}, {0.9f, 0.8f, 0.2f, 1.0f}},
    }};
    id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                         length:sizeof(verts)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> fixed_buf = [device.GetDevice() newBufferWithLength:4096
                                                              options:MTLResourceStorageModeShared];
    std::memset([fixed_buf contents], 0, 4096);
    {
        const std::array<float, 4> def_attr{0.0f, 0.0f, 0.0f, 1.0f};
        std::memcpy([fixed_buf contents], def_attr.data(), sizeof(def_attr));
    }

    EdgeDummyResources dummy = CreateEdgeDummyResources(device);
    {
        auto* lut_lf = static_cast<Common::Vec2f*>([dummy.lut_buf contents]);
        for (u32 i = 0; i < 128; ++i) {
            const float f0 = 1.0f - static_cast<float>(i) / 128.0f;
            lut_lf[i] = Common::Vec2f{f0, -1.0f / 128.0f};
        }
    }

    VSUniformData vs_u{};
    vs_u.enable_clip1 = 0;
    vs_u.flip_viewport = 1;
#ifdef ENABLE_FREECAM
    vs_u.freecam_skip_2d = 1;
#endif
    id<MTLBuffer> vsu_buf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                           length:sizeof(vs_u)
                                                          options:MTLResourceStorageModeShared];

    VSPicaUniformData pica_u{};
    pica_u.SetFromRegs(fixture.setup);
    id<MTLBuffer> picau_buf = [device.GetDevice() newBufferWithBytes:&pica_u
                                                             length:sizeof(pica_u)
                                                            options:MTLResourceStorageModeShared];

    MSL::MeshDrawUniforms mesh_u{};
    mesh_u.triangle_count = 2;
    mesh_u.topology = 0;
    for (u32 i = 0; i < 16; ++i) {
        mesh_u.attribs[i] = MSL::MeshAttribDesc{
            .binding = (i < 2u) ? 0u : 1u,
            .offset = (i == 1u) ? static_cast<u32>(offsetof(BridgeVert, col)) : 0u,
            .stride = static_cast<u32>(sizeof(BridgeVert)),
            .format = 3,
            .size = 4,
            .fixed = (i >= 2u) ? 1u : 0u,
        };
    }
    id<MTLBuffer> meshu_buf = [device.GetDevice() newBufferWithBytes:&mesh_u
                                                             length:sizeof(mesh_u)
                                                            options:MTLResourceStorageModeShared];

    for (const bool use_mesh : {false, true}) {
        if (use_mesh && !device.SupportsMeshShaders()) {
            continue;
        }
        for (const bool use_hw_depth : {true, false}) {
            INFO("use_mesh=" << use_mesh << ", use_hw_depth=" << use_hw_depth);
            Metal::Scheduler scheduler{device};
            Metal::PipelineCache cache{device, scheduler};
            cache.WaitForAsyncWorkers(); // let the background fast-mode prewarm finish first

            auto make_regs = [&](f32 scale, f32 offset, bool distinct_fs) {
                Pica::RegsInternal r = fixture.regs;
                r.rasterizer.depthmap_enable.Assign(DepthBuffering::ZBuffering);
                r.rasterizer.viewport_depth_range.Assign(encode_f24(scale));
                r.rasterizer.viewport_depth_near_plane.Assign(encode_f24(offset));
                if (distinct_fs) {
                    r.texturing.tev_stage1.color_source1.Assign(TevSource::Previous);
                    r.texturing.tev_stage1.color_source2.Assign(TevSource::Constant);
                    r.texturing.tev_stage1.color_op.Assign(TevOp::Add);
                }
                return r;
            };

            const f32 dscale = use_hw_depth ? -0.5f : -1.0f;
            const f32 doffset = use_hw_depth ? 0.25f : -0.1f;

            Metal::PipelineInfo pi = fixture.MakePipelineInfo(use_mesh);
            pi.blending.alphablend_enable = 0;
            pi.attachments.depth_pixel_format = static_cast<u32>(MTLPixelFormatDepth32Float);
            pi.depth_stencil.depth_test_enable.Assign(1);
            pi.depth_stencil.depth_write_enable.Assign(1);
            pi.depth_stencil.depth_compare_op.Assign(CompareFunc::Always);

            id<MTLTexture> bridge_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];
            id<MTLTexture> ref_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

            auto bind_vs_or_mesh = [&](const Pica::RegsInternal& r) {
                if (use_mesh) {
                    REQUIRE(cache.UseProgrammableMeshShader(r, fixture.setup));
                } else {
                    REQUIRE(cache.UseProgrammableVertexShader(r, fixture.setup, fixture.layout));
                }
            };

            // 1. Pre-compile VS/Mesh synchronously via async worker wait on base FS, then trigger
            //    async build of the Bridge PSO for (VS/Mesh, layout, depth_mode) on an unseen FS1.
            const Pica::RegsInternal regs_base = make_regs(dscale, doffset, false);
            bind_vs_or_mesh(regs_base);
            cache.UseFragmentShader(regs_base, true, true);
            const auto prep_uber_base = cache.PrepareAcceleratedPipeline(pi, regs_base, true);
            CHECK(prep_uber_base.ready);
            CHECK(prep_uber_base.used_uber_vs);
            cache.WaitForAsyncWorkers();

            // Now VS/Mesh function is cached (`current_vs_func != nil`), trigger bridge async build
            // using a distinct FS (flip_viewport/scissor discard bit or TEV op) so bridge builds.
            Pica::RegsInternal regs_bridge_seed = make_regs(dscale, doffset, true);
            // Keep alpha test disabled so this seed stays in the same (fast) uber_fast_mode as
            // regs_unseen; the additional TEV stage 2 Add keeps the FS distinct from both the
            // base FS and regs_unseen.
            regs_bridge_seed.texturing.tev_stage2.color_source1.Assign(TevSource::Previous);
            regs_bridge_seed.texturing.tev_stage2.color_source2.Assign(TevSource::Constant);
            regs_bridge_seed.texturing.tev_stage2.color_op.Assign(TevOp::Add);
            regs_bridge_seed.texturing.tev_stage2.alpha_source1.Assign(TevSource::Previous);
            bind_vs_or_mesh(regs_bridge_seed);
            cache.UseFragmentShader(regs_bridge_seed, true, true);
            const auto prep_bridge_seed = cache.PrepareAcceleratedPipeline(pi, regs_bridge_seed, true);
            CHECK(prep_bridge_seed.ready);
            CHECK(prep_bridge_seed.used_uber_vs);
            cache.WaitForAsyncWorkers();

            // 2. Now draw a BRAND NEW unseen FS (`regs_unseen`) WITHOUT WaitForAsyncWorkers():
            //    specialized (VS/Mesh, FS_unseen) is missing, so Bridge PSO must fire on GPU
            //    with 0 CPU fallback!
            const Pica::RegsInternal regs_unseen = make_regs(dscale, doffset, true);
            const auto metrics_before = cache.GetCompileMetrics();
            bind_vs_or_mesh(regs_unseen);
            cache.UseFragmentShader(regs_unseen, true, true);
            const Metal::PreparedPipeline prepared_bridge =
                cache.PrepareAcceleratedPipeline(pi, regs_unseen, true);
            CHECK(prepared_bridge.ready);
            CHECK(prepared_bridge.used_uber_bridge);
            CHECK(prepared_bridge.pso != nullptr);
            const auto metrics_after_prep = cache.GetCompileMetrics();
            CHECK(metrics_after_prep.accelerated_async_cpu_fallbacks ==
                  metrics_before.accelerated_async_cpu_fallbacks);

            auto exec_draw = [&](id<MTLTexture> target_rt, const Metal::PreparedPipeline& prep,
                                 const Pica::RegsInternal& r, bool wait_spec) {
                MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
                rp.colorAttachments[0].texture = target_rt;
                rp.colorAttachments[0].loadAction = MTLLoadActionClear;
                rp.colorAttachments[0].clearColor = MTLClearColorMake(0.05, 0.05, 0.05, 1.0);
                rp.colorAttachments[0].storeAction = MTLStoreActionStore;
                rp.depthAttachment.texture = dt;
                rp.depthAttachment.loadAction = MTLLoadActionClear;
                rp.depthAttachment.clearDepth = 1.0;
                rp.depthAttachment.storeAction = MTLStoreActionStore;
                Metal::RenderPassKey rpk{};
                rpk.color.texture = (__bridge const void*)target_rt;
                rpk.depth.texture = (__bridge const void*)dt;

                id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rpk, rp, false);
                REQUIRE(enc != nil);
                bool used_uber = false;
                REQUIRE(cache.BindPreparedPipeline((__bridge void*)enc, prep, pi, {}, r, wait_spec,
                                                   false, true, &used_uber,
                                                   &scheduler.GetRenderEncoderState()));
                CHECK(used_uber == prep.used_uber_bridge);

                const auto hw_depth = ComputeHardwareDepthRange(r);
                CHECK(hw_depth.use_hw_depth == use_hw_depth);
                [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kDim),
                                             static_cast<double>(kDim),
                                             hw_depth.use_hw_depth ? hw_depth.znear : 0.0,
                                             hw_depth.use_hw_depth ? hw_depth.zfar : 1.0}];
                [enc setScissorRect:MTLScissorRect{0, 0, kDim, kDim}];

                FSUniformData fs_u{};
                fs_u.depth_scale =
                    Pica::f24::FromRaw(r.rasterizer.viewport_depth_range).ToFloat32();
                fs_u.depth_offset =
                    Pica::f24::FromRaw(r.rasterizer.viewport_depth_near_plane).ToFloat32();
                fs_u.const_color[0] = {0.75f, 0.85f, 0.95f, 1.0f};
                fs_u.const_color[1] = {0.1f, 0.05f, 0.15f, 0.0f};
                fs_u.fog_color = {0.2f, 0.6f, 0.9f};
                for (auto& s : fs_u.tev_scale) {
                    s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
                }
                const MetalFSDynamicUniforms fs_dyn =
                    BuildFSDynamicUniforms(r, true, true, false);
                const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(r, 0xFu, true, true);
                BindEdgeCommonFragmentResources(
                    enc, fs_u, fs_dyn, used_uber ? &uber_uni : nullptr, dummy, nil);

                if (use_mesh) {
                    [enc setMeshBuffer:vbuf offset:0 atIndex:0];
                    for (u32 b = 1; b < 13; ++b) {
                        [enc setMeshBuffer:fixed_buf offset:0 atIndex:b];
                    }
                    [enc setMeshBuffer:vsu_buf offset:0 atIndex:16];
                    [enc setMeshBuffer:picau_buf offset:0 atIndex:17];
                    [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
                    [enc setMeshBuffer:fixed_buf offset:0 atIndex:19];
                    [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                        threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                          threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
                } else {
                    [enc setVertexBuffer:vbuf offset:0 atIndex:0];
                    [enc setVertexBuffer:fixed_buf offset:0 atIndex:1];
                    [enc setVertexBuffer:vsu_buf offset:0 atIndex:16];
                    [enc setVertexBuffer:picau_buf offset:0 atIndex:17];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                }
                scheduler.EndEncoding();
                scheduler.Finish();
            };

            exec_draw(bridge_rt, prepared_bridge, regs_unseen, false);
            const auto metrics_after_bridge = cache.GetCompileMetrics();
            CHECK(metrics_after_bridge.hw_uber_bridge_draws ==
                  metrics_after_prep.hw_uber_bridge_draws + 1);
            CHECK(metrics_after_bridge.uber_fallback_draws ==
                  metrics_after_prep.uber_fallback_draws + 1);

            // 3. Wait for the async specialized PSO (`regs_unseen`) to finish, then verify
            //    specialized draw (`used_uber == false`) produces bit-identical pixels!
            cache.WaitForAsyncWorkers();
            bind_vs_or_mesh(regs_unseen);
            cache.UseFragmentShader(regs_unseen, true, true);
            const Metal::PreparedPipeline prepared_spec =
                cache.PrepareAcceleratedPipeline(pi, regs_unseen, true);
            REQUIRE(prepared_spec.ready);
            CHECK_FALSE(prepared_spec.used_uber_bridge);
            exec_draw(ref_rt, prepared_spec, regs_unseen, false);

            std::vector<u8> px_bridge(kDim * kDim * 4);
            std::vector<u8> px_ref(kDim * kDim * 4);
            [bridge_rt getBytes:px_bridge.data()
                    bytesPerRow:kDim * 4
                     fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                    mipmapLevel:0];
            [ref_rt getBytes:px_ref.data()
                 bytesPerRow:kDim * 4
                  fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                 mipmapLevel:0];
            CHECK(px_bridge == px_ref);
            // Sanity check pixel isn't clear color (actually shaded)
            const std::size_t mid_off = (8 * kDim + 8) * 4;
            CHECK(px_bridge[mid_off + 2] > 60);
        }
    }
}

TEST_CASE("Metal TextureRuntime Reinterpret handles equal-BPP formats without CPU fallback",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    constexpr u32 kDim = 16;
    auto make_tex_params = [&](VideoCore::PixelFormat fmt, u8 samples = 1) {
        VideoCore::SurfaceParams p{};
        p.addr = Memory::VRAM_PADDR;
        p.width = kDim;
        p.height = kDim;
        p.stride = kDim;
        p.levels = 1;
        p.res_scale = 1;
        p.sample_count = samples;
        p.is_tiled = false;
        p.texture_type = VideoCore::TextureType::Texture2D;
        p.pixel_format = fmt;
        p.type = VideoCore::GetFormatType(fmt);
        p.UpdateParams();
        return p;
    };

    const VideoCore::TextureCopy full_copy{
        .src_level = 0,
        .dst_level = 0,
        .src_layer = 0,
        .dst_layer = 0,
        .src_offset = {0, 0},
        .dst_offset = {0, 0},
        .extent = {kDim, kDim},
    };

    // Case A1 & A2: IA8 <-> RG8 and I8 <-> A8 via TextureRuntime::Reinterpret (0 Finish inside!)
    for (const auto& [src_fmt, dst_fmt] :
         std::array<std::pair<VideoCore::PixelFormat, VideoCore::PixelFormat>, 2>{{
             {VideoCore::PixelFormat::IA8, VideoCore::PixelFormat::RG8},
             {VideoCore::PixelFormat::I8, VideoCore::PixelFormat::A8},
         }}) {
        const auto m_before = runtime.GetRuntimeMetrics();
        const auto src_params = make_tex_params(src_fmt);
        const auto dst_params = make_tex_params(dst_fmt);
        Metal::Surface src{runtime, src_params};
        Metal::Surface dst{runtime, dst_params};

        const u32 byte_size = kDim * kDim * 4;
        const VideoCore::StagingData up = runtime.FindStaging(byte_size, true);
        std::vector<u8> expected(byte_size);
        for (u32 i = 0; i < byte_size; ++i) {
            const u8 val = static_cast<u8>((i * 37u + 13u) & 0xFFu);
            up.mapped[i] = val;
            expected[i] = val;
        }
        src.Upload(
            VideoCore::BufferTextureCopy{
                .buffer_offset = up.offset,
                .buffer_size = byte_size,
                .texture_rect = src_params.GetRect(),
                .texture_level = 0,
            },
            up);

        REQUIRE(runtime.Reinterpret(src, dst, full_copy));
        const auto m_after_reint = runtime.GetRuntimeMetrics();
        CHECK(m_after_reint.reinterpret_hits == m_before.reinterpret_hits + 1);
        CHECK(m_after_reint.reinterpret_fallbacks == m_before.reinterpret_fallbacks);
        CHECK(m_after_reint.surface_downloads == m_before.surface_downloads);
        CHECK(m_after_reint.blit_from_reinterpret == m_before.blit_from_reinterpret + 1);

        const VideoCore::StagingData down = runtime.FindStaging(byte_size, false);
        dst.Download(
            VideoCore::BufferTextureCopy{
                .buffer_offset = down.offset,
                .buffer_size = byte_size,
                .texture_rect = dst_params.GetRect(),
                .texture_level = 0,
            },
            down);
        CHECK(std::memcmp(down.mapped.data(), expected.data(), byte_size) == 0);
    }

    // Case B: Distinct 1-byte MTLPixelFormats (R8Unorm <-> A8Unorm) via CopyTextureBitsViaBuffer
    {
        MTLTextureDescriptor* r8_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        r8_desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
        r8_desc.storageMode = MTLStorageModeShared;

        MTLTextureDescriptor* a8_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        a8_desc.usage = MTLTextureUsageShaderRead;
        a8_desc.storageMode = MTLStorageModeShared;

        id<MTLTexture> r8_src = [device.GetDevice() newTextureWithDescriptor:r8_desc];
        id<MTLTexture> a8_mid = [device.GetDevice() newTextureWithDescriptor:a8_desc];
        id<MTLTexture> r8_dst = [device.GetDevice() newTextureWithDescriptor:r8_desc];

        std::vector<u8> pattern(kDim * kDim);
        for (u32 i = 0; i < pattern.size(); ++i) {
            pattern[i] = static_cast<u8>((i ^ (i >> 3) ^ 0xA5u) & 0xFFu);
        }
        [r8_src replaceRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                  mipmapLevel:0
                    withBytes:pattern.data()
                  bytesPerRow:kDim];

        // Roundtrip R8Unorm -> A8Unorm -> R8Unorm asynchronously before single Finish()
        REQUIRE(runtime.CopyTextureBitsViaBuffer(r8_src, 0, 0, MTLOriginMake(0, 0, 0), a8_mid, 0, 0,
                                                 MTLOriginMake(0, 0, 0),
                                                 MTLSizeMake(kDim, kDim, 1)));
        REQUIRE(runtime.CopyTextureBitsViaBuffer(a8_mid, 0, 0, MTLOriginMake(0, 0, 0), r8_dst, 0, 0,
                                                 MTLOriginMake(0, 0, 0),
                                                 MTLSizeMake(kDim, kDim, 1)));
        scheduler.Finish();

        std::vector<u8> out_a8(kDim * kDim, 0);
        std::vector<u8> out_r8(kDim * kDim, 0);
        [a8_mid getBytes:out_a8.data()
             bytesPerRow:kDim
              fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
             mipmapLevel:0];
        [r8_dst getBytes:out_r8.data()
             bytesPerRow:kDim
              fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
             mipmapLevel:0];
        CHECK(out_a8 == pattern);
        CHECK(out_r8 == pattern);
    }

    // Mismatched sample count must cleanly return false and count reinterpret_fallbacks
    if (device.SupportsSampleCount(2)) {
        const auto m_before = runtime.GetRuntimeMetrics();
        Metal::Surface src_ms{runtime, make_tex_params(VideoCore::PixelFormat::IA8, 2)};
        Metal::Surface dst_1x{runtime, make_tex_params(VideoCore::PixelFormat::RG8, 1)};
        CHECK_FALSE(runtime.Reinterpret(src_ms, dst_1x, full_copy));
        const auto m_after = runtime.GetRuntimeMetrics();
        CHECK(m_after.reinterpret_fallbacks == m_before.reinterpret_fallbacks + 1);
    }
}

TEST_CASE("Metal BlitHelper ColorToBuffer compute downscale matches BlitScale + copyFromTexture across all color formats",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    constexpr u32 kWidth = 32;
    constexpr u32 kHeight = 24;
    constexpr u32 kScale = 4;
    const Common::Rectangle<u32> sub_rect{5, 19, 23, 3}; // left=5, top=19, right=23, bottom=3 -> 18x16
    const u32 sub_w = sub_rect.GetWidth();
    const u32 sub_h = sub_rect.GetHeight();

    const std::array<VideoCore::PixelFormat, 5> formats{
        VideoCore::PixelFormat::RGBA8,
        VideoCore::PixelFormat::RGB8,
        VideoCore::PixelFormat::RGB565,
        VideoCore::PixelFormat::RGB5A1,
        VideoCore::PixelFormat::RGBA4,
    };

    for (const VideoCore::PixelFormat fmt : formats) {
        if (!device.SupportsPacked16BitFormats() &&
            (fmt == VideoCore::PixelFormat::RGB565 || fmt == VideoCore::PixelFormat::RGB5A1 ||
             fmt == VideoCore::PixelFormat::RGBA4)) {
            continue;
        }
        INFO("pixel_format=" << static_cast<u32>(fmt));

        VideoCore::SurfaceParams params{};
        params.addr = Memory::VRAM_PADDR;
        params.width = kWidth;
        params.height = kHeight;
        params.stride = kWidth;
        params.levels = 1;
        params.res_scale = kScale;
        params.sample_count = 1;
        params.is_tiled = false;
        params.texture_type = VideoCore::TextureType::Texture2D;
        params.pixel_format = fmt;
        params.type = VideoCore::SurfaceType::Color;
        params.UpdateParams();

        Metal::Surface surface{runtime, params};
        const u32 bpp = surface.GetInternalBytesPerPixel();
        id<MTLTexture> scaled_tex = surface.Handle(1);
        id<MTLTexture> unscaled_tex = surface.Handle(0);
        REQUIRE(scaled_tex != nil);
        REQUIRE(unscaled_tex != nil);
        const u32 sw = kWidth * kScale;
        const u32 sh = kHeight * kScale;

        // Populate a shared staging texture where each 4x4 block holds a unique full-range pixel
        // pattern (avoiding sub-texel tie-break ambiguity on even boundaries at 4x -> 1x).
        MTLTextureDescriptor* seed_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:scaled_tex.pixelFormat
                                                               width:sw
                                                              height:sh
                                                           mipmapped:NO];
        seed_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> seed_tex = [device.GetDevice() newTextureWithDescriptor:seed_desc];
        std::vector<u8> seed_bytes(static_cast<std::size_t>(sw) * sh * bpp);
        if (bpp == 4) {
            for (u32 y = 0; y < sh; ++y) {
                const u32 by = y / kScale;
                for (u32 x = 0; x < sw; ++x) {
                    const u32 bx = x / kScale;
                    const std::size_t idx = (static_cast<std::size_t>(y) * sw + x) * 4u;
                    seed_bytes[idx + 0] = static_cast<u8>((bx * 7u + by * 3u) & 0xFFu);
                    seed_bytes[idx + 1] = static_cast<u8>((bx * 11u + by * 5u + 17u) & 0xFFu);
                    seed_bytes[idx + 2] = static_cast<u8>((bx * 13u ^ by * 19u) & 0xFFu);
                    seed_bytes[idx + 3] = static_cast<u8>((bx + by * 29u + 0xA5u) & 0xFFu);
                }
            }
        } else {
            auto* ptr16 = reinterpret_cast<u16*>(seed_bytes.data());
            for (u32 y = 0; y < sh; ++y) {
                const u32 by = y / kScale;
                for (u32 x = 0; x < sw; ++x) {
                    const u32 bx = x / kScale;
                    ptr16[y * sw + x] =
                        static_cast<u16>((bx * 521u + by * 1031u + 0x1234u) & 0xFFFFu);
                }
            }
        }
        [seed_tex replaceRegion:MTLRegionMake2D(0, 0, sw, sh)
                    mipmapLevel:0
                      withBytes:seed_bytes.data()
                    bytesPerRow:sw * bpp];

        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:seed_tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(sw, sh, 1)
                               toTexture:scaled_tex
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        scheduler.Finish();

        const u32 copy_bytes = sub_w * sub_h * bpp;
        id<MTLBuffer> ref_buf =
            [device.GetDevice() newBufferWithLength:copy_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> compute_buf =
            [device.GetDevice() newBufferWithLength:copy_bytes options:MTLResourceStorageModeShared];
        std::memset([ref_buf contents], 0xAA, copy_bytes);
        std::memset([compute_buf contents], 0x55, copy_bytes);

        // 1. Reference path: BlitTextures (BlitTextureRaw point downscale 4x -> 1x) + copyFromTexture
        VideoCore::SurfaceParams ref_params = params;
        ref_params.res_scale = 1;
        ref_params.UpdateParams();
        Metal::Surface ref_surface{runtime, ref_params};
        id<MTLTexture> ref_tex = ref_surface.Handle(0);
        REQUIRE(ref_tex != nil);

        const VideoCore::TextureBlit blit_info{
            .src_level = 0,
            .dst_level = 0,
            .src_rect = sub_rect * kScale,
            .dst_rect = sub_rect,
        };
        REQUIRE(runtime.BlitTextures(surface, ref_surface, blit_info));
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:ref_tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(sub_rect.left, sub_rect.bottom, 0)
                              sourceSize:MTLSizeMake(sub_w, sub_h, 1)
                                toBuffer:ref_buf
                       destinationOffset:0
                  destinationBytesPerRow:sub_w * bpp
                destinationBytesPerImage:copy_bytes];
        }
        scheduler.Finish();

        // 2. Direct Compute ColorToBuffer path
        const VideoCore::BufferTextureCopy dl_copy{
            .buffer_offset = 0,
            .buffer_size = copy_bytes,
            .texture_rect = sub_rect,
            .texture_level = 0,
        };
        REQUIRE(runtime.GetBlitHelper().ColorToBuffer(surface, dl_copy, compute_buf, 0, true));
        scheduler.Finish();

        {
            const auto* cb = static_cast<const u8*>([compute_buf contents]);
            const auto* rb = static_cast<const u8*>([ref_buf contents]);
            std::size_t mismatch_i = copy_bytes;
            for (std::size_t i = 0; i < copy_bytes; ++i) {
                if (cb[i] != rb[i]) {
                    mismatch_i = i;
                    break;
                }
            }
            INFO("first_mismatch_byte=" << mismatch_i << " c=" << (mismatch_i < copy_bytes ? int(cb[mismatch_i]) : -1)
                 << " r=" << (mismatch_i < copy_bytes ? int(rb[mismatch_i]) : -1));
            CHECK(std::memcmp([compute_buf contents], [ref_buf contents], copy_bytes) == 0);
        }

        // 3. End-to-end Surface::Download path uses ColorToBuffer and increments metrics
        const auto m_before = runtime.GetRuntimeMetrics();
        const VideoCore::StagingData staging = runtime.FindStaging(copy_bytes, false);
        const VideoCore::BufferTextureCopy staged_copy{
            .buffer_offset = staging.offset,
            .buffer_size = staging.size,
            .texture_rect = sub_rect,
            .texture_level = 0,
        };
        surface.Download(staged_copy, staging);
        CHECK(std::memcmp(staging.mapped.data(), [ref_buf contents], copy_bytes) == 0);
        const auto m_after = runtime.GetRuntimeMetrics();
        CHECK(m_after.downloads_compute == m_before.downloads_compute + 1);
        CHECK(m_after.blit_from_download == m_before.blit_from_download);
        CHECK(m_after.dl_src_internal == m_before.dl_src_internal + 1);
        CHECK(m_after.dl_last_w == sub_w);
        CHECK(m_after.dl_last_h == sub_h);
        if (fmt == VideoCore::PixelFormat::RGBA8) {
            const auto run_tagged_download = [&](Metal::TextureRuntime::DownloadCaller caller) {
                const VideoCore::StagingData tagged_staging = runtime.FindStaging(copy_bytes, false);
                const VideoCore::BufferTextureCopy tagged_copy{
                    .buffer_offset = tagged_staging.offset,
                    .buffer_size = tagged_staging.size,
                    .texture_rect = sub_rect,
                    .texture_level = 0,
                };
                Metal::TextureRuntime::DownloadCallerScope scope{runtime, caller};
                surface.Download(tagged_copy, tagged_staging);
            };

            run_tagged_download(Metal::TextureRuntime::DownloadCaller::ExternalFlushRegion);
            const auto m_ext = runtime.GetRuntimeMetrics();
            CHECK(m_ext.dl_src_ext_flush == m_after.dl_src_ext_flush + 1);
            CHECK(m_ext.dl_src_internal == m_after.dl_src_internal);

            run_tagged_download(Metal::TextureRuntime::DownloadCaller::InvalidateRegion);
            run_tagged_download(Metal::TextureRuntime::DownloadCaller::ClearAll);
            const auto m_tagged = runtime.GetRuntimeMetrics();
            CHECK(m_tagged.dl_src_inv_reg == m_ext.dl_src_inv_reg + 1);
            CHECK(m_tagged.dl_src_clear_all == m_ext.dl_src_clear_all + 1);
            CHECK(m_tagged.dl_src_internal == m_ext.dl_src_internal);
        }

        // 4. Verify exact floor((gid + 0.5) * res_scale) center-of-block sampling for RGBA8
        if (fmt == VideoCore::PixelFormat::RGBA8) {
            std::fill(seed_bytes.begin(), seed_bytes.end(), 0);
            for (u32 y = 0; y < sh; ++y) {
                for (u32 x = 0; x < sw; ++x) {
                    if ((x % kScale) == 2u && (y % kScale) == 2u) {
                        const u32 bx = x / kScale;
                        const u32 by = y / kScale;
                        const std::size_t idx = (static_cast<std::size_t>(y) * sw + x) * 4u;
                        seed_bytes[idx + 0] = static_cast<u8>(bx + 10u);
                        seed_bytes[idx + 1] = static_cast<u8>(by + 20u);
                        seed_bytes[idx + 2] = 0x5Au;
                        seed_bytes[idx + 3] = 0xFFu;
                    }
                }
            }
            [seed_tex replaceRegion:MTLRegionMake2D(0, 0, sw, sh)
                        mipmapLevel:0
                          withBytes:seed_bytes.data()
                        bytesPerRow:sw * 4];
            if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
                [blit copyFromTexture:seed_tex
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(sw, sh, 1)
                                   toTexture:scaled_tex
                            destinationSlice:0
                            destinationLevel:0
                           destinationOrigin:MTLOriginMake(0, 0, 0)];
            }
            std::memset([compute_buf contents], 0, copy_bytes);
            REQUIRE(runtime.GetBlitHelper().ColorToBuffer(surface, dl_copy, compute_buf, 0, true));
            scheduler.Finish();
            const auto* out_px = static_cast<const u8*>([compute_buf contents]);
            for (u32 y = 0; y < sub_h; ++y) {
                for (u32 x = 0; x < sub_w; ++x) {
                    const std::size_t off = (static_cast<std::size_t>(y) * sub_w + x) * 4u;
                    REQUIRE(out_px[off + 0] == static_cast<u8>(sub_rect.left + x + 10u));
                    REQUIRE(out_px[off + 1] == static_cast<u8>(sub_rect.bottom + y + 20u));
                    REQUIRE(out_px[off + 2] == 0x5Au);
                    REQUIRE(out_px[off + 3] == 0xFFu);
                }
            }
        }
    }
}

TEST_CASE("TextureRuntime::ReinterpretRawBytes matches CPU EncodeTexture/DecodeTexture bit-for-bit",
          "[metal]") {
    const Metal::Device device;
    if (!device.IsValid()) {
        SUCCEED("No Metal device available");
        return;
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};
    const auto prev_filter = Settings::values.texture_filter.GetValue();
    const auto prev_custom = Settings::values.custom_textures.GetValue();
    Settings::values.texture_filter.SetValue(Settings::TextureFilter::NoFilter);
    Settings::values.custom_textures.SetValue(false);
    SCOPE_EXIT({
        Settings::values.texture_filter.SetValue(prev_filter);
        Settings::values.custom_textures.SetValue(prev_custom);
    });

    constexpr u32 kScale = 4u;
    constexpr PAddr kVramBase = 0x18000000u;

    const auto make_surface = [&](PAddr addr, u32 w, u32 h, VideoCore::PixelFormat fmt, bool tiled,
                                  u32 scale, u8 samples = 1) {
        VideoCore::SurfaceParams p{};
        p.addr = addr;
        p.width = w;
        p.height = h;
        p.stride = w;
        p.levels = 1;
        p.res_scale = scale;
        p.sample_count = samples;
        p.is_tiled = tiled;
        p.texture_type = VideoCore::TextureType::Texture2D;
        p.pixel_format = fmt;
        p.UpdateParams();
        return std::make_pair(p, Metal::Surface{runtime, p});
    };

    const auto seed_non_symmetric = [&](Metal::Surface& surf, u32 salt) {
        const u32 sw = surf.GetScaledWidth();
        const u32 sh = surf.GetScaledHeight();
        id<MTLTexture> dst_tex = surf.Handle(surf.res_scale > 1u ? 1u : 0u);
        REQUIRE(dst_tex != nil);

        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:sw
                                                              height:sh
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> seed_tex = [device.GetDevice() newTextureWithDescriptor:desc];
        REQUIRE(seed_tex != nil);

        std::vector<u8> pixels(static_cast<std::size_t>(sw) * sh * 4u);
        for (u32 y = 0; y < sh; ++y) {
            const u32 by = (surf.res_scale > 1u) ? (y / surf.res_scale) : y;
            for (u32 x = 0; x < sw; ++x) {
                const u32 rx = (surf.res_scale > 1u) ? (x / surf.res_scale) : x;
                const std::size_t off = (static_cast<std::size_t>(y) * sw + x) * 4u;
                pixels[off + 0] = static_cast<u8>((rx * 13u + by * 29u + salt * 7u + 11u) & 0xFFu);
                pixels[off + 1] = static_cast<u8>((rx * 41u ^ by * 19u ^ (salt * 17u + 3u)) & 0xFFu);
                pixels[off + 2] = static_cast<u8>((rx * 3u + by * 53u + salt * 23u + 97u) & 0xFFu);
                pixels[off + 3] =
                    (surf.pixel_format == VideoCore::PixelFormat::RGB8)
                        ? 0xFFu
                        : static_cast<u8>(((rx * 7u + by * 11u + salt * 31u + 5u) & 0xFEu) | 1u);
            }
        }
        [seed_tex replaceRegion:MTLRegionMake2D(0, 0, sw, sh)
                    mipmapLevel:0
                      withBytes:pixels.data()
                    bytesPerRow:sw * 4u];
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:seed_tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(sw, sh, 1)
                               toTexture:dst_tex
                        destinationSlice:0
                        destinationLevel:0
                       destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        scheduler.Finish();
    };

    const auto read_scaled_texture = [&](Metal::Surface& surf) -> std::vector<u8> {
        const u32 sw = surf.GetScaledWidth();
        const u32 sh = surf.GetScaledHeight();
        id<MTLTexture> gpu_tex = surf.Handle(surf.res_scale > 1u ? 1u : 0u);
        REQUIRE(gpu_tex != nil);

        const u32 bytes = sw * sh * 4u;
        id<MTLBuffer> read_buf =
            [device.GetDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        REQUIRE(read_buf != nil);
        std::memset([read_buf contents], 0, bytes);
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:gpu_tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(sw, sh, 1)
                                toBuffer:read_buf
                       destinationOffset:0
                  destinationBytesPerRow:sw * 4u
                destinationBytesPerImage:bytes];
        }
        scheduler.Finish();
        std::vector<u8> out(bytes);
        std::memcpy(out.data(), [read_buf contents], bytes);
        return out;
    };

    const auto verify_vs_cpu_reference =
        [&](Metal::Surface& dst_surf, const VideoCore::SurfaceParams& dst_params,
            std::span<const Metal::TextureRuntime::RawByteReinterpretSource> sources) {
            // 1. CPU Reference: Download each slice using production Surface::Download + EncodeTexture
            std::vector<u8> raw_ram(dst_params.size, 0u);
            for (const auto& s : sources) {
                const VideoCore::SurfaceParams flush_info =
                    s.src->FromInterval({s.src_start, s.src_end});
                const u32 dl_bytes =
                    flush_info.width * flush_info.height * s.src->GetInternalBytesPerPixel();
                const auto staging = runtime.FindStaging(dl_bytes, false);
                const VideoCore::BufferTextureCopy dl_copy{
                    .buffer_offset = staging.offset,
                    .buffer_size = staging.size,
                    .texture_rect = s.src->GetSubRect(flush_info),
                    .texture_level = s.src->LevelOf(s.src_start),
                };
                s.src->Download(dl_copy, staging);
                const std::size_t slice_len = static_cast<std::size_t>(s.src_end - s.src_start);
                VideoCore::EncodeTexture(
                    flush_info, s.src_start, s.src_end, staging.mapped,
                    std::span<u8>{raw_ram.data() + s.dst_byte_offset, slice_len},
                    runtime.NeedsConversion(*s.src));
            }

            std::vector<u8> ref_1x(static_cast<std::size_t>(dst_params.width) * dst_params.height * 4u,
                                   0u);
            VideoCore::DecodeTexture(dst_params, dst_params.addr, dst_params.end, raw_ram, ref_1x,
                                     runtime.NeedsConversion(dst_surf));

            // 2. GPU Path: zero Finish(), direct compute-to-compute in Handle(1)
            const auto metrics_before = runtime.GetRuntimeMetrics();
            REQUIRE(runtime.ReinterpretRawBytes(dst_surf, dst_params, sources));
            const auto metrics_after = runtime.GetRuntimeMetrics();
            CHECK(metrics_after.reinterpret_raw_bytes_calls ==
                  metrics_before.reinterpret_raw_bytes_calls + 1u);
            CHECK(metrics_after.reinterpret_raw_bytes_slices ==
                  metrics_before.reinterpret_raw_bytes_slices + sources.size());
            CHECK(metrics_after.surface_downloads == metrics_before.surface_downloads);

            // 3. Bit-identical check across every texel of 4x Handle(1) in target sub-rect
            const std::vector<u8> gpu_scaled = read_scaled_texture(dst_surf);
            const u32 sw = dst_surf.GetScaledWidth();
            const u32 scale = std::max(dst_surf.res_scale, 1u);
            const auto dst_rect = dst_surf.GetSubRect(dst_params);
            const u32 x_begin = dst_rect.left * scale;
            const u32 x_end = dst_rect.right * scale;
            const u32 y_begin = dst_rect.bottom * scale;
            const u32 y_end = dst_rect.top * scale;
            std::size_t mismatch_count = 0;
            for (u32 y = y_begin; y < y_end; ++y) {
                const u32 ly = (y - y_begin) / scale;
                for (u32 x = x_begin; x < x_end; ++x) {
                    const u32 lx = (x - x_begin) / scale;
                    const std::size_t gpu_off = (static_cast<std::size_t>(y) * sw + x) * 4u;
                    const std::size_t ref_off =
                        (static_cast<std::size_t>(ly) * dst_params.width + lx) * 4u;
                    if (std::memcmp(&gpu_scaled[gpu_off], &ref_1x[ref_off], 4u) != 0) {
                        if (mismatch_count == 0) {
                            INFO("First mismatch at scaled=(" << x << "," << y << ") gpu=("
                                 << int(gpu_scaled[gpu_off + 0]) << ","
                                 << int(gpu_scaled[gpu_off + 1]) << ","
                                 << int(gpu_scaled[gpu_off + 2]) << ","
                                 << int(gpu_scaled[gpu_off + 3]) << ") ref=("
                                 << int(ref_1x[ref_off + 0]) << ","
                                 << int(ref_1x[ref_off + 1]) << ","
                                 << int(ref_1x[ref_off + 2]) << ","
                                 << int(ref_1x[ref_off + 3]) << ")");
                        }
                        ++mismatch_count;
                    }
                }
            }
            REQUIRE(mismatch_count == 0);
        };

    SECTION("Pattern A (4x): dirty 256x416 RGBA8 tiled -> dst 128x384 RGBA8 linear (off=16384)") {
        auto [src_params, src_surf] =
            make_surface(kVramBase, 256u, 416u, VideoCore::PixelFormat::RGBA8, true, kScale);
        auto [dst_params, dst_surf] = make_surface(
            kVramBase + 16384u, 128u, 384u, VideoCore::PixelFormat::RGBA8, false, kScale);
        seed_non_symmetric(src_surf, 1u);
        const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> sources{{
            {
                .src = &src_surf,
                .src_start = kVramBase + 16384u,
                .src_end = kVramBase + 16384u + 196608u,
                .dst_byte_offset = 0u,
            },
        }};
        verify_vs_cpu_reference(dst_surf, dst_params, sources);
    }

    SECTION("Pattern B (4x, 3 stacked slices): dst 240x320 RGBA8 tiled <- RGB8 linear + RGBA8 linear + RGBA8 tiled") {
        auto [s_rgb8_params, s_rgb8] =
            make_surface(kVramBase, 128u, 416u, VideoCore::PixelFormat::RGB8, false, kScale);
        auto [s_lin_params, s_lin] =
            make_surface(kVramBase, 128u, 416u, VideoCore::PixelFormat::RGBA8, false, kScale);
        auto [s_tile_params, s_tile] =
            make_surface(kVramBase, 256u, 416u, VideoCore::PixelFormat::RGBA8, true, kScale);
        auto [dst_params, dst_surf] =
            make_surface(kVramBase, 240u, 320u, VideoCore::PixelFormat::RGBA8, true, kScale);
        (void)s_rgb8_params;
        (void)s_lin_params;
        (void)s_tile_params;

        seed_non_symmetric(s_rgb8, 2u);
        seed_non_symmetric(s_lin, 3u);
        seed_non_symmetric(s_tile, 4u);

        const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 3> sources{{
            {
                .src = &s_rgb8,
                .src_start = kVramBase,
                .src_end = kVramBase + 159744u,
                .dst_byte_offset = 0u,
            },
            {
                .src = &s_lin,
                .src_start = kVramBase + 159744u,
                .src_end = kVramBase + 212992u,
                .dst_byte_offset = 159744u,
            },
            {
                .src = &s_tile,
                .src_start = kVramBase + 212992u,
                .src_end = kVramBase + 307200u,
                .dst_byte_offset = 212992u,
            },
        }};
        verify_vs_cpu_reference(dst_surf, dst_params, sources);
    }

    SECTION("Pattern #5 (sub-tile-row off=15360) + incomplete coverage negative guard") {
        auto [src_params, src_surf] =
            make_surface(kVramBase, 256u, 416u, VideoCore::PixelFormat::RGBA8, true, kScale);
        auto [dst_params, dst_surf] = make_surface(
            kVramBase + 15360u, 240u, 304u, VideoCore::PixelFormat::RGBA8, true, kScale);
        (void)src_params;

        seed_non_symmetric(src_surf, 5u);

        const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> partial_sources{{
            {
                .src = &src_surf,
                .src_start = kVramBase + 15360u,
                .src_end = kVramBase + 15360u + dst_params.size - 1024u,
                .dst_byte_offset = 0u,
            },
        }};
        const auto m_before = runtime.GetRuntimeMetrics();
        CHECK_FALSE(runtime.ReinterpretRawBytes(dst_surf, dst_params, partial_sources));
        const auto m_after_fail = runtime.GetRuntimeMetrics();
        CHECK(m_after_fail.reinterpret_raw_bytes_calls == m_before.reinterpret_raw_bytes_calls);

        const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> full_sources{{
            {
                .src = &src_surf,
                .src_start = kVramBase + 15360u,
                .src_end = kVramBase + 15360u + 291840u,
                .dst_byte_offset = 0u,
            },
        }};
        verify_vs_cpu_reference(dst_surf, dst_params, full_sources);
    }

    SECTION("self_overlap (Kid Icarus #1, 4x): 256x512 RGBA8 at rect=(0,208) <- 240x320 (192512B) + self (4096B)") {
        auto [src_params, src_surf] =
            make_surface(kVramBase, 240u, 320u, VideoCore::PixelFormat::RGBA8, true, kScale);
        auto [dst_full_params, dst_surf] =
            make_surface(kVramBase, 256u, 512u, VideoCore::PixelFormat::RGBA8, true, kScale);
        (void)src_params;

        seed_non_symmetric(src_surf, 6u);
        seed_non_symmetric(dst_surf, 7u);
        const std::vector<u8> dst_before = read_scaled_texture(dst_surf);

        constexpr u32 kOffset = 0x1c000u;
        constexpr u32 kSrcBytes = 192512u;
        constexpr u32 kSelfBytes = 4096u;
        const VideoCore::SurfaceParams dst_sub_params =
            dst_full_params.FromInterval({kVramBase + kOffset, kVramBase + kOffset + kSrcBytes + kSelfBytes});
        REQUIRE(dst_sub_params.width == 256u);
        REQUIRE(dst_sub_params.height == 192u);
        const auto dst_rect = dst_surf.GetSubRect(dst_sub_params);
        REQUIRE(dst_rect.left == 0u);
        REQUIRE(dst_rect.bottom == 208u);

        const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 2> sources{{
            {
                .src = &src_surf,
                .src_start = kVramBase + kOffset,
                .src_end = kVramBase + kOffset + kSrcBytes,
                .dst_byte_offset = 0u,
            },
            {
                .src = &dst_surf,
                .src_start = kVramBase + kOffset + kSrcBytes,
                .src_end = kVramBase + kOffset + kSrcBytes + kSelfBytes,
                .dst_byte_offset = kSrcBytes,
            },
        }};
        verify_vs_cpu_reference(dst_surf, dst_sub_params, sources);

        // Also confirm texels outside [208*4 .. 400*4) remained untouched on Handle(1).
        const std::vector<u8> dst_after = read_scaled_texture(dst_surf);
        const u32 sw = dst_surf.GetScaledWidth();
        const u32 sh = dst_surf.GetScaledHeight();
        const u32 y_begin = dst_rect.bottom * kScale;
        const u32 y_end = dst_rect.top * kScale;
        std::size_t outside_mismatches = 0;
        for (u32 y = 0; y < sh; ++y) {
            if (y >= y_begin && y < y_end) {
                continue;
            }
            const std::size_t row_off = static_cast<std::size_t>(y) * sw * 4u;
            if (std::memcmp(&dst_after[row_off], &dst_before[row_off], sw * 4u) != 0) {
                ++outside_mismatches;
            }
        }
        REQUIRE(outside_mismatches == 0);
    }

    SECTION("D24S8 -> RGBA8 (Kid Icarus #3 & #8, 4x): 256x512 DepthStencil -> 128x256 & 32x64 RGBA8") {
        auto [d24s8_params, d24s8_surf] = make_surface(
            kVramBase, 256u, 512u, VideoCore::PixelFormat::D24S8, true, kScale);
        (void)d24s8_params;

        const u32 sw = d24s8_surf.GetScaledWidth();
        const u32 sh = d24s8_surf.GetScaledHeight();
        id<MTLTexture> scaled_depth_tex = d24s8_surf.Handle(1);
        REQUIRE(scaled_depth_tex != nil);
        REQUIRE(d24s8_surf.StencilView(1) != nil);

        const u64 depth_bytes = static_cast<u64>(sw) * sh * 4u;
        const u32 stencil_bpr = Common::AlignUp(sw, 4u);
        const u64 stencil_bytes = static_cast<u64>(stencil_bpr) * sh;
        id<MTLBuffer> seed_buf =
            [device.GetDevice() newBufferWithLength:(depth_bytes + stencil_bytes)
                                            options:MTLResourceStorageModeShared];
        REQUIRE(seed_buf != nil);
        auto* depth_ptr = static_cast<f32*>([seed_buf contents]);
        auto* stencil_ptr = static_cast<u8*>([seed_buf contents]) + depth_bytes;

        for (u32 y = 0; y < sh; ++y) {
            const u32 by = y / kScale;
            const u32 sy = y % kScale;
            for (u32 x = 0; x < sw; ++x) {
                const u32 bx = x / kScale;
                const u32 sx = x % kScale;
                const bool is_center = (sx == 2u && sy == 2u);
                const u32 raw24 = ((bx * 65537u + by * 131071u + (is_center ? 0u : 7919u)) &
                                   0xFFFFFFu);
                f32 d_val = 0.0f;
                if (bx == 0u && by == 0u && is_center) {
                    d_val = 0.0f;
                } else if (bx == 1u && by == 0u && is_center) {
                    d_val = 1.0f;
                } else {
                    // Add a sub-0.5 fractional ULP offset to exercise round(depth * 16777215.0f).
                    d_val = std::min(
                        1.0f, (static_cast<f32>(raw24) + (((bx ^ by) & 1u) ? 0.35f : -0.35f)) /
                                  16777215.0f);
                    d_val = std::max(0.0f, d_val);
                }
                depth_ptr[static_cast<std::size_t>(y) * sw + x] = d_val;
                stencil_ptr[static_cast<std::size_t>(y) * stencil_bpr + x] =
                    static_cast<u8>((bx * 17u + by * 31u + (is_center ? 0u : 55u)) & 0xFFu);
            }
        }

        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromBuffer:seed_buf
                       sourceOffset:0
                  sourceBytesPerRow:sw * 4u
                sourceBytesPerImage:depth_bytes
                         sourceSize:MTLSizeMake(sw, sh, 1)
                          toTexture:scaled_depth_tex
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)
                            options:MTLBlitOptionDepthFromDepthStencil];
            [blit copyFromBuffer:seed_buf
                       sourceOffset:depth_bytes
                  sourceBytesPerRow:stencil_bpr
                sourceBytesPerImage:stencil_bytes
                         sourceSize:MTLSizeMake(sw, sh, 1)
                          toTexture:scaled_depth_tex
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)
                            options:MTLBlitOptionStencilFromDepthStencil];
        }
        scheduler.Finish();

        // Kid Icarus #3: 128x256 RGBA8 tiled at offset 0x2c000 (131072 B)
        {
            constexpr PAddr kOff3 = 0x2c000u;
            auto [dst_params3, dst_surf3] = make_surface(
                kVramBase + kOff3, 128u, 256u, VideoCore::PixelFormat::RGBA8, true, kScale);
            const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> sources3{{
                {
                    .src = &d24s8_surf,
                    .src_start = kVramBase + kOff3,
                    .src_end = kVramBase + kOff3 + dst_params3.size,
                    .dst_byte_offset = 0u,
                },
            }};
            verify_vs_cpu_reference(dst_surf3, dst_params3, sources3);
        }

        // Kid Icarus #8: 32x64 RGBA8 tiled at offset 0x56000 (8192 B)
        {
            constexpr PAddr kOff8 = 0x56000u;
            auto [dst_params8, dst_surf8] = make_surface(
                kVramBase + kOff8, 32u, 64u, VideoCore::PixelFormat::RGBA8, true, kScale);
            const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> sources8{{
                {
                    .src = &d24s8_surf,
                    .src_start = kVramBase + kOff8,
                    .src_end = kVramBase + kOff8 + dst_params8.size,
                    .dst_byte_offset = 0u,
                },
            }};
            verify_vs_cpu_reference(dst_surf8, dst_params8, sources8);
        }
    }

    SECTION("Negative guards: D24S8 as dst and MSAA D24S8 as src both return false") {
        auto [color_params, color_surf] =
            make_surface(kVramBase, 64u, 64u, VideoCore::PixelFormat::RGBA8, true, kScale);
        auto [d24s8_dst_params, d24s8_dst_surf] =
            make_surface(kVramBase, 64u, 64u, VideoCore::PixelFormat::D24S8, true, kScale);
        (void)color_params;

        const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> to_d24s8_sources{{
            {
                .src = &color_surf,
                .src_start = kVramBase,
                .src_end = kVramBase + d24s8_dst_params.size,
                .dst_byte_offset = 0u,
            },
        }};
        const auto m_before = runtime.GetRuntimeMetrics();
        CHECK_FALSE(runtime.ReinterpretRawBytes(d24s8_dst_surf, d24s8_dst_params, to_d24s8_sources));
        CHECK(runtime.GetRuntimeMetrics().reinterpret_raw_bytes_calls ==
              m_before.reinterpret_raw_bytes_calls);

        if (device.SupportsSampleCount(4)) {
            auto [d24s8_ms_params, d24s8_ms_surf] = make_surface(
                kVramBase, 64u, 64u, VideoCore::PixelFormat::D24S8, true, kScale, 4u);
            auto [rgba_dst_params, rgba_dst_surf] =
                make_surface(kVramBase, 64u, 64u, VideoCore::PixelFormat::RGBA8, true, kScale);
            (void)d24s8_ms_params;

            const std::array<Metal::TextureRuntime::RawByteReinterpretSource, 1> ms_sources{{
                {
                    .src = &d24s8_ms_surf,
                    .src_start = kVramBase,
                    .src_end = kVramBase + rgba_dst_params.size,
                    .dst_byte_offset = 0u,
                },
            }};
            CHECK_FALSE(runtime.ReinterpretRawBytes(rgba_dst_surf, rgba_dst_params, ms_sources));
            CHECK(runtime.GetRuntimeMetrics().reinterpret_raw_bytes_calls ==
                  m_before.reinterpret_raw_bytes_calls);
        }
    }
}

TEST_CASE("PicaCore LoadVertices default semantics, non-indexed guard, and Metal fallback flush",
          "[video_core][metal]") {
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    auto load_asm = [](Pica::ShaderSetup& setup, std::initializer_list<nihstro::InlineAsm> ops) {
        const auto shbin = nihstro::InlineAsm::CompileToRawBinary(ops);
        Pica::ProgramCode code{};
        Pica::SwizzleData swiz{};
        std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
        setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
    };

    SECTION("LoadVertices zeroes unbound input and unused vs_output to (0,0,0,1) and allows "
            "non-indexed draws with unmapped index_info.offset") {
        struct EnvGuard {
            bool old_hw;
            bool old_jit;
            ~EnvGuard() {
                Settings::values.use_hw_shader.SetValue(old_hw);
                Settings::values.use_shader_jit.SetValue(old_jit);
            }
        } env_guard{
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_shader_jit.GetValue(),
        };
        Settings::values.use_hw_shader.SetValue(false);
        Settings::values.use_shader_jit.SetValue(false);

        struct CaptureRasterizer final : VideoCore::RasterizerInterface {
            std::vector<std::array<Pica::OutputVertex, 3>> triangles;

            void AddTriangle(const Pica::OutputVertex& v0, const Pica::OutputVertex& v1,
                             const Pica::OutputVertex& v2) override {
                triangles.push_back({v0, v1, v2});
            }
            void DrawTriangles() override {}
            void FlushAll() override {}
            void FlushRegion(PAddr, u32) override {}
            void InvalidateRegion(PAddr, u32) override {}
            void FlushAndInvalidateRegion(PAddr, u32) override {}
            void ClearAll(bool) override {}
            bool AccelerateDrawBatch(bool) override {
                return false;
            }
        };

        Core::System system;
        Memory::MemorySystem memory{system};
        Pica::PicaCore pica{memory, {}};
        CaptureRasterizer capture;
        pica.BindRasterizer(&capture);

        struct PosVert {
            float pos[4];
        };

        const PAddr vtx_addr = Memory::VRAM_PADDR + 0x40000;
        const PAddr cmd_addr = Memory::VRAM_PADDR + 0x60000;

        auto& regs = pica.regs.internal;
        regs = Pica::RegsInternal{};
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_total.Assign(4);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        // Output 1 comes from input attribute 1, whose loader element count is 0.
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        // Outputs 2 and 3 are NOT in vs.output_mask, so WriteOutput never writes them.
        regs.rasterizer.vs_output_attributes[2].map_x.Assign(Semantic::QUATERNION_X);
        regs.rasterizer.vs_output_attributes[2].map_y.Assign(Semantic::QUATERNION_Y);
        regs.rasterizer.vs_output_attributes[2].map_z.Assign(Semantic::QUATERNION_Z);
        regs.rasterizer.vs_output_attributes[2].map_w.Assign(Semantic::QUATERNION_W);
        regs.rasterizer.vs_output_attributes[3].map_x.Assign(Semantic::VIEW_X);
        regs.rasterizer.vs_output_attributes[3].map_y.Assign(Semantic::VIEW_Y);
        regs.rasterizer.vs_output_attributes[3].map_z.Assign(Semantic::VIEW_Z);
        regs.rasterizer.vs_output_attributes[3].map_w.Assign(Semantic::INVALID);

        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::List);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(3);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(3);
        regs.pipeline.vertex_attributes.base_address.Assign(vtx_addr / 16u);
        regs.pipeline.vertex_attributes.format0.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size0.Assign(3);
        // Both attrib 0 and attrib 1 are non-fixed, but only attrib 0 has an active loader.
        regs.pipeline.vertex_attributes.attribute_mask.Assign(0xFFCu);
        regs.pipeline.vertex_attributes.max_attribute_index.Assign(1);
        regs.pipeline.max_input_attrib_index.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(sizeof(PosVert));
        regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
        regs.pipeline.num_vertices = 3;
        regs.pipeline.vertex_offset = 0;

        // Deliberately point index_array.offset to an unmapped physical address for a non-indexed
        // draw. Calling GetPhysicalPointer() on it without an initialized CPU core crashes in
        // MemorySystem::GetPhysMemRegionInfo, so succeeding in ProcessCmdList also proves
        // LoadVertices(false) never queries index_address_8.
        regs.pipeline.index_array.offset.Assign(0x04000000u);

        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;

        // Fill default attributes with recognizable non-(0,0,0,1) values to prove elements==0 does
        // NOT use uninitialized stack memory or default_attributes and relies on (0,0,0,1).
        pica.input_default_attributes[1] = {
            Pica::f24::FromFloat32(0.25f),
            Pica::f24::FromFloat32(0.5f),
            Pica::f24::FromFloat32(0.75f),
            Pica::f24::FromFloat32(0.5f),
        };

        load_asm(pica.vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        const std::array<PosVert, 3> verts{{
            {{-0.5f, -0.5f, -0.5f, 1.0f}},
            {{0.5f, -0.5f, -0.5f, 1.0f}},
            {{0.0f, 0.5f, -0.5f, 1.0f}},
        }};
        std::memcpy(memory.GetPhysicalPointer(vtx_addr), verts.data(), sizeof(verts));

        const u32 tri_topo_raw = regs.reg_array[PICA_REG_INDEX(pipeline.triangle_topology)];
        const std::array<u32, 6> cmd_words{
            tri_topo_raw,
            static_cast<u32>(PICA_REG_INDEX(pipeline.triangle_topology)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.restart_primitive)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.trigger_draw)) | (0xFu << 16),
        };
        std::memcpy(memory.GetPhysicalPointer(cmd_addr), cmd_words.data(), sizeof(cmd_words));

        pica.ProcessCmdList(cmd_addr, static_cast<u32>(sizeof(cmd_words)));

        REQUIRE(capture.triangles.size() == 1);
        for (const Pica::OutputVertex& vtx : capture.triangles[0]) {
            for (int c = 0; c < 4; ++c) {
                CHECK(std::isfinite(vtx.pos[c].ToFloat32()));
                CHECK(std::isfinite(vtx.color[c].ToFloat32()));
                CHECK(std::isfinite(vtx.quat[c].ToFloat32()));
            }
            for (int c = 0; c < 3; ++c) {
                CHECK(std::isfinite(vtx.view[c].ToFloat32()));
            }
            CHECK(vtx.color[0].ToFloat32() == 0.0f);
            CHECK(vtx.color[1].ToFloat32() == 0.0f);
            CHECK(vtx.color[2].ToFloat32() == 0.0f);
            CHECK(vtx.color[3].ToFloat32() == 1.0f);
            CHECK(vtx.quat[0].ToFloat32() == 0.0f);
            CHECK(vtx.quat[1].ToFloat32() == 0.0f);
            CHECK(vtx.quat[2].ToFloat32() == 0.0f);
            CHECK(vtx.quat[3].ToFloat32() == 1.0f);
            CHECK(vtx.view[0].ToFloat32() == 0.0f);
            CHECK(vtx.view[1].ToFloat32() == 0.0f);
            CHECK(vtx.view[2].ToFloat32() == 0.0f);
        }
    }

    SECTION("RasterizerMetal flushes GPU-dirty vertex region before cpu_fallback") {
        Metal::Device device;
        if (!device.IsValid()) {
            SKIP("No valid Metal device available in test environment");
        }

        namespace fs = std::filesystem;
        const fs::path temp_dir = fs::temp_directory_path() / "azahar_fuji_fallback_vtx_flush_test";
        std::error_code ec;
        fs::remove_all(temp_dir, ec);
        fs::create_directories(temp_dir, ec);

        struct EnvGuard {
            std::string old_dir;
            bool old_hw;
            bool old_disk;
            bool old_async;
            bool old_jit;
            fs::path dir;
            ~EnvGuard() {
                FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, old_dir);
                Settings::values.use_hw_shader.SetValue(old_hw);
                Settings::values.use_disk_shader_cache.SetValue(old_disk);
                Settings::values.metal_async_shader_compilation.SetValue(old_async);
                Settings::values.use_shader_jit.SetValue(old_jit);
                std::error_code rm_ec;
                fs::remove_all(dir, rm_ec);
            }
        } env_guard{
            FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
            Settings::values.use_hw_shader.GetValue(),
            Settings::values.use_disk_shader_cache.GetValue(),
            Settings::values.metal_async_shader_compilation.GetValue(),
            Settings::values.use_shader_jit.GetValue(),
            temp_dir,
        };

        FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_dir.string());
        Settings::values.use_disk_shader_cache.SetValue(false);
        Settings::values.use_shader_jit.SetValue(false);

        struct DummyEmuWindow : Frontend::EmuWindow {
            void PollEvents() override {}
        };
        struct DummyRenderer : VideoCore::RendererBase {
            using VideoCore::RendererBase::RendererBase;
            VideoCore::RasterizerInterface* Rasterizer() override {
                return nullptr;
            }
            void SwapBuffers() override {}
            void TryPresent(int, bool) override {}
        };

        Core::System system;
        Memory::MemorySystem mem{system};
        Pica::PicaCore pica{mem, {}};
        VideoCore::CustomTexManager custom_tex{system};
        DummyEmuWindow wnd;
        DummyRenderer rnd{system, wnd, nullptr};
        Metal::Scheduler sched{device};
        Metal::TextureRuntime rt{device, sched};
        Metal::RasterizerMetal rast{mem, pica, custom_tex, rnd, device, sched, rt};
        pica.BindRasterizer(&rast);

        constexpr u32 kWidth = 64;
        constexpr u32 kHeight = 64;
        constexpr u32 kFbSize = kWidth * kHeight * 4u;
        const PAddr fb_addr = Memory::VRAM_PADDR;
        const PAddr gpu_vtx_addr = Memory::VRAM_PADDR + 0x20000;
        const PAddr cpu_pos_addr = Memory::VRAM_PADDR + 0x40000;
        const PAddr cmd_addr = Memory::VRAM_PADDR + 0x60000;

        struct PosColorVert {
            float pos[4];
            float col[4];
        };

        // 1. Render a uniform (0x3F, 0x3F, 0x3F, 0x3F) RGBA8 fullscreen quad onto gpu_vtx_addr
        //    with SW-VS on GPU, leaving CPU RAM at gpu_vtx_addr all-zero. Every byte being 0x3F
        //    gives float32 0x3F3F3F3F (~0.747f) regardless of channel byte order.
        std::memset(mem.GetPhysicalPointer(gpu_vtx_addr), 0, kFbSize);
        std::memset(mem.GetPhysicalPointer(fb_addr), 0, kFbSize);

        const float c_fill = 63.0f / 255.0f;
        const std::array<PosColorVert, 4> fill_quad{{
            {{-1.0f, -1.0f, -0.5f, 1.0f}, {c_fill, c_fill, c_fill, c_fill}},
            {{1.0f, -1.0f, -0.5f, 1.0f}, {c_fill, c_fill, c_fill, c_fill}},
            {{-1.0f, 1.0f, -0.5f, 1.0f}, {c_fill, c_fill, c_fill, c_fill}},
            {{1.0f, 1.0f, -0.5f, 1.0f}, {c_fill, c_fill, c_fill, c_fill}},
        }};
        std::memcpy(mem.GetPhysicalPointer(cpu_pos_addr), fill_quad.data(), sizeof(fill_quad));

        auto& regs = pica.regs.internal;
        regs = Pica::RegsInternal{};
        regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
        regs.framebuffer.framebuffer.color_buffer_address.Assign(gpu_vtx_addr / 8u);
        regs.framebuffer.framebuffer.allow_color_write.Assign(1);
        regs.framebuffer.framebuffer.width.Assign(kWidth);
        regs.framebuffer.framebuffer.height.Assign(kHeight - 1);
        regs.framebuffer.output_merger.red_enable.Assign(1);
        regs.framebuffer.output_merger.green_enable.Assign(1);
        regs.framebuffer.output_merger.blue_enable.Assign(1);
        regs.framebuffer.output_merger.alpha_enable.Assign(1);
        regs.framebuffer.output_merger.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        constexpr u32 kViewportHalf32Raw = 0x440000u; // f24(32.0f)
        regs.rasterizer.viewport_size_x.Assign(kViewportHalf32Raw);
        regs.rasterizer.viewport_size_y.Assign(kViewportHalf32Raw);
        regs.rasterizer.viewport_corner.x.Assign(0);
        regs.rasterizer.viewport_corner.y.Assign(0);
        regs.rasterizer.cull_mode.Assign(Pica::RasterizerRegs::CullMode::KeepAll);
        regs.rasterizer.vs_output_total.Assign(2);
        regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        regs.lighting.disable.Assign(1);
        regs.texturing.tev_stage0.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.texturing.tev_stage0.alpha_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::No);
        regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Strip);
        regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
        regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
        regs.pipeline.vertex_attributes.base_address.Assign(cpu_pos_addr / 16u);
        regs.pipeline.vertex_attributes.format0.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size0.Assign(3);
        regs.pipeline.vertex_attributes.format1.Assign(
            Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        regs.pipeline.vertex_attributes.size1.Assign(3);
        regs.pipeline.vertex_attributes.attribute_mask.Assign(0xFFCu);
        regs.pipeline.vertex_attributes.max_attribute_index.Assign(1);
        regs.pipeline.max_input_attrib_index.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(2);
        regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(sizeof(PosColorVert));
        regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp1.Assign(1);
        regs.pipeline.num_vertices = 4;
        regs.pipeline.vertex_offset = 0;
        regs.vs.main_offset.Assign(0);
        regs.vs.output_mask.Assign(0b11);
        regs.vs.max_input_attribute_index.Assign(1);
        regs.vs.input_attribute_to_register_map_low = 0x10u;

        load_asm(pica.vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
            {OpCode::Id::END},
        });

        const u32 tri_topo_raw = regs.reg_array[PICA_REG_INDEX(pipeline.triangle_topology)];
        const std::array<u32, 6> cmd_words{
            tri_topo_raw,
            static_cast<u32>(PICA_REG_INDEX(pipeline.triangle_topology)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.restart_primitive)) | (0xFu << 16),
            1u,
            static_cast<u32>(PICA_REG_INDEX(pipeline.trigger_draw)) | (0xFu << 16),
        };
        std::memcpy(mem.GetPhysicalPointer(cmd_addr), cmd_words.data(), sizeof(cmd_words));

        Settings::values.use_hw_shader.SetValue(false);
        Settings::values.metal_async_shader_compilation.SetValue(false);
        pica.ProcessCmdList(cmd_addr, static_cast<u32>(sizeof(cmd_words)));
        sched.Finish();

        // Backing RAM at gpu_vtx_addr must still be all zeros (dirty copy lives on GPU only).
        const u8* gpu_vtx_ram = mem.GetPhysicalPointer(gpu_vtx_addr);
        REQUIRE(std::all_of(gpu_vtx_ram, gpu_vtx_ram + 64, [](u8 b) { return b == 0; }));

        // 2. Trigger cold HW-VS draw referencing gpu_vtx_addr (loader 0 -> v0 color) and
        //    cpu_pos_addr (loader 1 -> v1 pos). Async pipeline miss triggers cpu_fallback, which
        //    MUST flush gpu_vtx_addr before PicaCore::LoadVertices() reads it.
        Settings::values.use_hw_shader.SetValue(true);
        Settings::values.metal_async_shader_compilation.SetValue(true);
        regs.framebuffer.framebuffer.color_buffer_address.Assign(fb_addr / 8u);
        rast.InvalidateRegion(fb_addr, kFbSize);

        regs.pipeline.vertex_attributes.base_address.Assign(Memory::VRAM_PADDR / 16u);
        regs.pipeline.vertex_attributes.attribute_loaders[0].component_count.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[0].byte_count.Assign(16);
        regs.pipeline.vertex_attributes.attribute_loaders[0].data_offset.Assign(
            gpu_vtx_addr - Memory::VRAM_PADDR);
        regs.pipeline.vertex_attributes.attribute_loaders[0].comp0.Assign(0);
        regs.pipeline.vertex_attributes.attribute_loaders[1].component_count.Assign(1);
        regs.pipeline.vertex_attributes.attribute_loaders[1].byte_count.Assign(sizeof(PosColorVert));
        regs.pipeline.vertex_attributes.attribute_loaders[1].data_offset.Assign(
            cpu_pos_addr - Memory::VRAM_PADDR);
        regs.pipeline.vertex_attributes.attribute_loaders[1].comp0.Assign(1);

        load_asm(pica.vs_setup, {
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(1)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(0)},
            {OpCode::Id::END},
        });

        const u64 prev_va_flush = rast.GetPerfMetrics().flush_from_upload_va;
        const u64 prev_va_dl = rt.GetRuntimeMetrics().dl_src_upload_va;
        const u64 prev_async_fb = rast.GetPipelineCache().GetCompileMetrics().accelerated_async_cpu_fallbacks;
        const u64 prev_uber_vs = rast.GetPipelineCache().GetCompileMetrics().uber_vs_draws;

        pica.ProcessCmdList(cmd_addr, static_cast<u32>(sizeof(cmd_words)));

        CHECK(rast.GetPipelineCache().GetCompileMetrics().accelerated_async_cpu_fallbacks ==
              prev_async_fb);
        CHECK(rast.GetPipelineCache().GetCompileMetrics().uber_vs_draws == prev_uber_vs + 1);
        CHECK(rast.GetPerfMetrics().flush_from_upload_va > prev_va_flush);
        CHECK(rt.GetRuntimeMetrics().dl_src_upload_va >= prev_va_dl + 1);
        CHECK(std::all_of(gpu_vtx_ram, gpu_vtx_ram + 64, [](u8 b) { return b == 0x3Fu; }));

        rast.FlushAll();
        sched.Finish();
        rast.GetPipelineCache().WaitForAsyncWorkers();

        const u8* fb_ram = mem.GetPhysicalPointer(fb_addr);
        REQUIRE(fb_ram != nullptr);
        CHECK(std::any_of(fb_ram, fb_ram + kFbSize, [](u8 b) { return b >= 0xB0u; }));
    }
}

TEST_CASE("Metal MeshGS temporary register trimming compiles under MSL 3.2 and matches output",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using OpCode = nihstro::OpCode;
    using DestRegister = nihstro::DestRegister;
    using SourceRegister = nihstro::SourceRegister;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("No Apple7+ Metal device available in test environment");
    }

    auto compile_to_setup = [](std::initializer_list<nihstro::InlineAsm> asm_ops) {
        const auto shbin = nihstro::InlineAsm::CompileToRawBinary(asm_ops);
        Pica::ProgramCode code{};
        Pica::SwizzleData swiz{};
        std::transform(shbin.program.begin(), shbin.program.end(), code.begin(),
                       [](const auto& x) { return x.hex; });
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        Pica::ShaderSetup setup;
        setup.UpdateProgramCode(code, static_cast<u32>(shbin.program.size()));
        setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
        return setup;
    };

    // Pass-through VS (2 outputs: pos, color)
    Pica::ShaderSetup vs_setup = compile_to_setup({
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
        {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
        {OpCode::Id::END},
    });

    // GS using only r0 and r2 (max_used_tmp_reg == 2 -> GS_REG_TMP_COUNT = 3)
    Pica::ShaderSetup gs_setup = [&]() {
        const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
            {OpCode::Id::MOV, DestRegister::MakeTemporary(0), SourceRegister::MakeFloat(0)},
            {OpCode::Id::MOV, DestRegister::MakeTemporary(2), SourceRegister::MakeFloat(1)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(2)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(3)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeTemporary(0)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeFloat(4)},
            {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeTemporary(2)},
            {OpCode::Id::END},
        });
        const std::array<u32, 15> raw_prog{
            shbin.program[0].hex,
            shbin.program[1].hex,
            MakeSetEmit(0u, false, false).hex,
            shbin.program[2].hex,
            shbin.program[3].hex,
            MakeEmit().hex,
            MakeSetEmit(1u, false, false).hex,
            shbin.program[4].hex,
            shbin.program[5].hex,
            MakeEmit().hex,
            MakeSetEmit(2u, true, false).hex,
            shbin.program[6].hex,
            shbin.program[7].hex,
            MakeEmit().hex,
            shbin.program[8].hex,
        };
        Pica::ProgramCode code{};
        std::copy(raw_prog.begin(), raw_prog.end(), code.begin());
        Pica::SwizzleData swiz{};
        std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swiz.begin(),
                       [](const auto& x) { return x.hex; });
        Pica::ShaderSetup setup;
        setup.UpdateProgramCode(code, static_cast<u32>(raw_prog.size()));
        setup.UpdateSwizzleData(swiz, static_cast<u32>(shbin.swizzle_table.size()));
        return setup;
    }();

    Pica::RegsInternal regs{};
    regs.pipeline.use_gs.Assign(Pica::PipelineRegs::UseGS::Yes);
    regs.pipeline.triangle_topology.Assign(Pica::PipelineRegs::TriangleTopology::Shader);
    regs.pipeline.vs_outmap_total_minus_1_a.Assign(1);
    regs.pipeline.vs_outmap_total_minus_1_b.Assign(1);
    regs.pipeline.gs_config.mode.Assign(Pica::PipelineRegs::GSMode::FixedPrimitive);
    regs.pipeline.gs_config.fixed_vertex_num_minus_1.Assign(0);
    regs.pipeline.gs_config.stride_minus_1.Assign(1);
    regs.pipeline.gs_config.start_index.Assign(10);
    regs.vs.output_mask.Assign(0b11);
    regs.gs.shader_mode.Assign(Pica::ShaderRegs::ShaderMode::GS);
    regs.gs.input_to_uniform.Assign(1);
    regs.gs.output_mask.Assign(0b11);
    regs.rasterizer.vs_output_total.Assign(2);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    regs.lighting.disable.Assign(1);
    regs.texturing.tev_stage0.color_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
    regs.texturing.tev_stage0.alpha_source1.Assign(
        Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);

    const auto ga = MSL::AnalyzeMeshGeometryShader(regs, gs_setup);
    REQUIRE(ga.eligible);
    CHECK(ga.max_used_tmp_reg == 2u);

    MSL::MetalMeshGSConfig cfg_trimmed{};
    cfg_trimmed.Init(regs, vs_setup, gs_setup, ga, true, false);
    CHECK(cfg_trimmed.gs_max_tmp_reg == 2u);

    const std::string trimmed_src = MSL::GenerateMeshGeometryShader(vs_setup, gs_setup, cfg_trimmed);
    CHECK(trimmed_src.find("GS_REG_TMP_COUNT = 3u") != std::string::npos);
    CHECK(trimmed_src.find("float4 reg_tmp[GS_REG_TMP_COUNT];") != std::string::npos);

    MSL::MetalMeshGSConfig cfg_full = cfg_trimmed;
    cfg_full.gs_max_tmp_reg = 15u;
    const std::string full_src = MSL::GenerateMeshGeometryShader(vs_setup, gs_setup, cfg_full);
    CHECK(full_src.find("GS_REG_TMP_COUNT = 16u") != std::string::npos);

    Pica::Shader::Profile profile{};
    profile.has_separable_shaders = true;
    profile.has_clip_planes = true;
    profile.has_fragment_shader_interlock = device.SupportsRasterOrderGroups();
    profile.has_fragment_shader_barycentric = device.SupportsBarycentricCoords();
    profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
    Pica::Shader::FSConfig fs_cfg{regs, false, false};
    fs_cfg.ApplyProfile(profile);
    MSL::MetalBlendConfig blend_cfg{};
    blend_cfg.has_color_attachment = true;
    blend_cfg.has_depth_attachment = false;
    id<MTLLibrary> fs_lib =
        device.CompileShaderLibrary(MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "gs_trim_fs");
    REQUIRE(fs_lib != nil);

    auto render_gs = [&](const std::string& msl_src, const char* lbl) -> std::vector<u8> {
        id<MTLLibrary> gs_lib = device.CompileShaderLibrary(msl_src, lbl);
        REQUIRE(gs_lib != nil);

        MTLMeshRenderPipelineDescriptor* mdesc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        mdesc.meshFunction = [gs_lib newFunctionWithName:@"mesh_main"];
        mdesc.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        mdesc.payloadMemoryLength = 0;
        mdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        mdesc.rasterSampleCount = 1;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:mdesc
                                                                   options:MTLPipelineOptionNone
                                                                reflection:nil
                                                                     error:&err];
        if (pso == nil) {
            UNSCOPED_INFO("gs_trim pso error: "
                          << (err ? [[err localizedDescription] UTF8String] : "nil"));
        }
        REQUIRE(pso != nil);

        constexpr u32 kDim = 32;
        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
        VSPicaUniformData vs_pica_u{};
        vs_pica_u.SetFromRegs(vs_setup);

        auto set_gs_f = [&](u32 idx, float x, float y, float z, float w) {
            gs_setup.uniforms.f[idx].x = Pica::f24::FromFloat32(x);
            gs_setup.uniforms.f[idx].y = Pica::f24::FromFloat32(y);
            gs_setup.uniforms.f[idx].z = Pica::f24::FromFloat32(z);
            gs_setup.uniforms.f[idx].w = Pica::f24::FromFloat32(w);
        };
        set_gs_f(0, 0.25f, 0.75f, 0.5f, 1.0f);
        set_gs_f(1, 0.25f, 0.75f, 0.5f, 1.0f);
        set_gs_f(2, -1.0f, -1.0f, -0.5f, 1.0f);
        set_gs_f(3, 1.0f, -1.0f, -0.5f, 1.0f);
        set_gs_f(4, 0.0f, 1.0f, -0.5f, 1.0f);
        VSPicaUniformData gs_pica_u{};
        gs_pica_u.SetFromRegs(gs_setup);

        MSL::MeshDrawUniforms mesh_u{};
        mesh_u.triangle_count = 1;
        mesh_u.gs_max_prims_per_inv = 1;
        mesh_u.gs_invocations_per_tg = 1;
        for (u32 i = 0; i < 16; ++i) {
            mesh_u.attribs[i] = MSL::MeshAttribDesc{
                .binding = 0u,
                .offset = 0u,
                .stride = 16u,
                .format = 3u,
                .size = 4u,
                .fixed = 1u,
            };
        }

        FSUniformData fs_u{};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false);

        id<MTLBuffer> dummy_v = [device.GetDevice() newBufferWithLength:64
                                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                               length:sizeof(vs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> vspica = [device.GetDevice() newBufferWithBytes:&vs_pica_u
                                                               length:sizeof(vs_pica_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> gspica = [device.GetDevice() newBufferWithBytes:&gs_pica_u
                                                               length:sizeof(gs_pica_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> meshu_buf = [device.GetDevice() newBufferWithBytes:&mesh_u
                                                                  length:sizeof(mesh_u)
                                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsubuf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                               length:sizeof(fs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsdummy = [device.GetDevice() newBufferWithLength:4096
                                                                options:MTLResourceStorageModeShared];

        Metal::Scheduler scheduler(device);
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rp_key{};
        rp_key.color.texture = (__bridge void*)rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rp_key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        for (u32 b = 0; b < 13; ++b) {
            [enc setMeshBuffer:dummy_v offset:0 atIndex:b];
        }
        [enc setMeshBuffer:vsubuf offset:0 atIndex:16];
        [enc setMeshBuffer:vspica offset:0 atIndex:17];
        [enc setMeshBuffer:meshu_buf offset:0 atIndex:18];
        [enc setMeshBuffer:fsdummy offset:0 atIndex:19];
        [enc setMeshBuffer:gspica offset:0 atIndex:20];
        [enc setFragmentBuffer:fsubuf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:fsdummy offset:0 atIndex:b];
        }
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        return pixels;
    };

    const auto px_trimmed = render_gs(trimmed_src, "gs_trimmed");
    const auto px_full = render_gs(full_src, "gs_full");
    CHECK(px_trimmed == px_full);
    const std::size_t center = (16u * 32u + 16u) * 4u;
    CHECK(px_trimmed[center + 0] == 64);
    CHECK(px_trimmed[center + 1] == 191);
    CHECK(px_trimmed[center + 2] == 128);
    CHECK(px_trimmed[center + 3] == 255);
}

TEST_CASE("Metal PicaUberVS bytecode interpreter parity with specialized HW-VS",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    auto make_arith = [](nihstro::OpCode::Id op, u32 dest, u32 src1, u32 src2, u32 desc_id,
                         u32 addr_idx = 0) -> u32 {
        nihstro::Instruction instr{};
        instr.opcode.Assign(op);
        instr.common.dest.Assign(nihstro::DestRegister{dest});
        const bool is_inv = (op == nihstro::OpCode::Id::DPHI || op == nihstro::OpCode::Id::DSTI ||
                             op == nihstro::OpCode::Id::SGEI || op == nihstro::OpCode::Id::SLTI);
        if (is_inv) {
            instr.common.src1i.Assign(nihstro::SourceRegister{src1});
            instr.common.src2i.Assign(nihstro::SourceRegister{src2});
        } else {
            instr.common.src1.Assign(nihstro::SourceRegister{src1});
            instr.common.src2.Assign(nihstro::SourceRegister{src2});
        }
        instr.common.operand_desc_id.Assign(desc_id);
        instr.common.address_register_index.Assign(addr_idx);
        return instr.hex;
    };

    auto make_mad = [](bool inverted, u32 dest, u32 src1, u32 src2, u32 src3, u32 desc_id,
                       u32 addr_idx = 0) -> u32 {
        nihstro::Instruction instr{};
        instr.opcode.Assign(inverted ? nihstro::OpCode::Id::MADI : nihstro::OpCode::Id::MAD);
        instr.mad.dest.Assign(nihstro::DestRegister{dest});
        instr.mad.src1.Assign(nihstro::SourceRegister{src1});
        if (inverted) {
            instr.mad.src2i.Assign(nihstro::SourceRegister{src2});
            instr.mad.src3i.Assign(nihstro::SourceRegister{src3});
        } else {
            instr.mad.src2.Assign(nihstro::SourceRegister{src2});
            instr.mad.src3.Assign(nihstro::SourceRegister{src3});
        }
        instr.mad.operand_desc_id.Assign(desc_id);
        instr.mad.address_register_index.Assign(addr_idx);
        return instr.hex;
    };

    auto make_swiz = [](u32 mask, bool n1, std::array<u32, 4> s1, bool n2, std::array<u32, 4> s2,
                        bool n3 = false, std::array<u32, 4> s3 = {0, 1, 2, 3}) -> u32 {
        nihstro::SwizzlePattern sw{};
        sw.dest_mask = mask;
        sw.negate_src1 = n1 ? 1u : 0u;
        sw.negate_src2 = n2 ? 1u : 0u;
        sw.negate_src3 = n3 ? 1u : 0u;
        for (int c = 0; c < 4; ++c) {
            sw.SetSelectorSrc1(c, static_cast<nihstro::SwizzlePattern::Selector>(s1[c]));
            sw.SetSelectorSrc2(c, static_cast<nihstro::SwizzlePattern::Selector>(s2[c]));
            sw.SetSelectorSrc3(c, static_cast<nihstro::SwizzlePattern::Selector>(s3[c]));
        }
        return sw.hex;
    };

    auto set_c = [](Pica::ShaderSetup& setup, u32 idx, float x, float y, float z, float w) {
        setup.uniforms.f[idx].x = Pica::f24::FromFloat32(x);
        setup.uniforms.f[idx].y = Pica::f24::FromFloat32(y);
        setup.uniforms.f[idx].z = Pica::f24::FromFloat32(z);
        setup.uniforms.f[idx].w = Pica::f24::FromFloat32(w);
    };

    auto build_uber_uniforms = [](const Pica::RegsInternal& regs, const Pica::ShaderSetup& setup,
                                  u32 active_mask, bool sanitize_mul) {
        MSL::UberVSUniforms u{};
        u.main_offset = regs.vs.main_offset;
        u.active_attrib_mask = active_mask;
        u.sanitize_mul = sanitize_mul ? 1u : 0u;
        u.program_size = setup.GetBiggestProgramSize();
        u.swizzle_offset = u.program_size;
        u.swizzle_size = setup.GetBiggestSwizzleSize();
        const u32 vs_out_total = std::min<u32>(regs.rasterizer.vs_output_total & 7u, 7u);
        u32 slot = 0;
        for (u32 reg = 0; reg < 16u; ++reg) {
            if ((regs.vs.output_mask.Value() & (1u << reg)) != 0u && slot < 7u) {
                u.output_reg_for_slot[slot++] = reg;
            }
        }
        u.num_outputs = std::min<u32>(slot, vs_out_total);
        for (u32 s = 0; s < u.num_outputs; ++s) {
            const auto& attr = regs.rasterizer.vs_output_attributes[s];
            u.vs_output_semantics[s] = {
                static_cast<u32>(attr.map_x.Value()),
                static_cast<u32>(attr.map_y.Value()),
                static_cast<u32>(attr.map_z.Value()),
                static_cast<u32>(attr.map_w.Value()),
            };
        }
        return u;
    };

    auto make_primary_fs = [&](Pica::RegsInternal& regs) -> id<MTLLibrary> {
        regs.lighting.disable.Assign(1);
        regs.framebuffer.output_merger.depth_test_enable.Assign(0);
        regs.framebuffer.output_merger.depth_write_enable.Assign(0);
        regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryColor);
        regs.texturing.tev_stage0.color_op.Assign(TevOp::Replace);
        regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
        regs.texturing.tev_stage0.alpha_op.Assign(TevOp::Replace);
        Pica::Shader::Profile profile{};
        profile.has_fragment_shader_interlock = device.SupportsRasterOrderGroups();
        profile.has_fragment_shader_barycentric = device.SupportsBarycentricCoords();
        profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
        Pica::Shader::FSConfig fs_cfg{regs, true, false};
        fs_cfg.ApplyProfile(profile);
        MSL::MetalBlendConfig blend_cfg{};
        blend_cfg.has_color_attachment = true;
        blend_cfg.has_depth_attachment = false;
        return device.CompileShaderLibrary(
            MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "uber_vs_parity_fs");
    };

    id<MTLLibrary> uber_vs_lib =
        device.CompileShaderLibrary(MSL::GenerateUberVertexShader(true), "uber_vs_test_lib");
    REQUIRE(uber_vs_lib != nil);
    id<MTLFunction> uber_vs_func = [uber_vs_lib newFunctionWithName:@"vertex_main"];
    REQUIRE(uber_vs_func != nil);

    struct ParityRunInput {
        Pica::ShaderSetup setup;
        Pica::RegsInternal regs;
        std::array<std::vector<u8>, 4> stream_bytes{};
        u32 num_streams{1};
        std::array<u32, 16> strides{};
        MSL::MeshDrawUniforms mesh_u{};
        std::array<AttribLoadFlags, 16> load_flags{};
        std::vector<u16> indices{};
        u32 vertex_count{3};
        u32 active_mask{0x3u};
        bool sanitize_mul{true};
    };

    auto run_parity = [&](ParityRunInput& in) -> std::pair<std::vector<u8>, std::vector<u8>> {
        id<MTLLibrary> fs_lib = make_primary_fs(in.regs);
        REQUIRE(fs_lib != nil);
        id<MTLFunction> fs_func = [fs_lib newFunctionWithName:@"fragment_main"];
        REQUIRE(fs_func != nil);

        PicaVSConfig vs_cfg{in.regs, in.setup};
        ExtraVSConfig extra{};
        extra.load_flags = in.load_flags;
        extra.use_clip_planes = true;
        extra.sanitize_mul = in.sanitize_mul;
        id<MTLLibrary> spec_vs_lib = device.CompileShaderLibrary(
            MSL::GenerateVertexShader(in.setup, vs_cfg, extra), "spec_vs_parity");
        REQUIRE(spec_vs_lib != nil);
        id<MTLFunction> spec_vs_func = [spec_vs_lib newFunctionWithName:@"vertex_main"];
        REQUIRE(spec_vs_func != nil);

        MTLVertexDescriptor* vdesc = [MTLVertexDescriptor vertexDescriptor];
        std::array<bool, 13> used_binding{};
        for (u32 i = 0; i < 16; ++i) {
            const auto& d = in.mesh_u.attribs[i];
            const u32 bind_slot = std::min(d.binding, 12u);
            used_binding[bind_slot] = true;
            MTLVertexFormat fmt = MTLVertexFormatFloat4;
            if (d.format == 0u) { // BYTE
                static constexpr std::array<MTLVertexFormat, 4> kChar{
                    MTLVertexFormatChar, MTLVertexFormatChar2, MTLVertexFormatChar3,
                    MTLVertexFormatChar4};
                fmt = kChar[std::clamp(d.size, 1u, 4u) - 1u];
            } else if (d.format == 1u) { // UBYTE
                static constexpr std::array<MTLVertexFormat, 4> kUChar{
                    MTLVertexFormatUChar, MTLVertexFormatUChar2, MTLVertexFormatUChar3,
                    MTLVertexFormatUChar4};
                fmt = kUChar[std::clamp(d.size, 1u, 4u) - 1u];
            } else if (d.format == 2u) { // SHORT
                static constexpr std::array<MTLVertexFormat, 4> kShort{
                    MTLVertexFormatShort, MTLVertexFormatShort2, MTLVertexFormatShort3,
                    MTLVertexFormatShort4};
                fmt = kShort[std::clamp(d.size, 1u, 4u) - 1u];
            } else {
                static constexpr std::array<MTLVertexFormat, 4> kFloat{
                    MTLVertexFormatFloat, MTLVertexFormatFloat2, MTLVertexFormatFloat3,
                    MTLVertexFormatFloat4};
                fmt = kFloat[std::clamp(d.size, 1u, 4u) - 1u];
            }
            vdesc.attributes[i].format = fmt;
            vdesc.attributes[i].offset = d.offset;
            vdesc.attributes[i].bufferIndex = bind_slot;
        }
        for (u32 b = 0; b < 13; ++b) {
            if (!used_binding[b]) {
                continue;
            }
            bool is_fixed_b = false;
            for (u32 i = 0; i < 16; ++i) {
                if (in.mesh_u.attribs[i].binding == b && in.mesh_u.attribs[i].fixed != 0u) {
                    is_fixed_b = true;
                }
            }
            vdesc.layouts[b].stride = is_fixed_b ? 16u : std::max(in.strides[b], 4u);
            vdesc.layouts[b].stepFunction =
                is_fixed_b ? MTLVertexStepFunctionConstant : MTLVertexStepFunctionPerVertex;
            vdesc.layouts[b].stepRate = is_fixed_b ? 0u : 1u;
        }

        NSError* err = nil;
        MTLRenderPipelineDescriptor* pdesc_spec = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc_spec.vertexFunction = spec_vs_func;
        pdesc_spec.fragmentFunction = fs_func;
        pdesc_spec.vertexDescriptor = vdesc;
        pdesc_spec.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> spec_pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc_spec error:&err];
        REQUIRE(spec_pso != nil);

        MTLRenderPipelineDescriptor* pdesc_uber = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc_uber.vertexFunction = uber_vs_func;
        pdesc_uber.fragmentFunction = fs_func;
        pdesc_uber.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        id<MTLRenderPipelineState> uber_pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc_uber error:&err];
        REQUIRE(uber_pso != nil);

        VSUniformData vs_u{};
        vs_u.flip_viewport = 1;
#ifdef ENABLE_FREECAM
        vs_u.freecam_skip_2d = 1;
#endif
        VSPicaUniformData vs_pica_u{};
        vs_pica_u.SetFromRegs(in.setup);

        const MSL::UberVSUniforms uber_u =
            build_uber_uniforms(in.regs, in.setup, in.active_mask, in.sanitize_mul);
        std::vector<u32> bytecode(uber_u.program_size + uber_u.swizzle_size, 0u);
        if (uber_u.program_size > 0) {
            std::memcpy(bytecode.data(), in.setup.GetProgramCode().data(),
                        uber_u.program_size * sizeof(u32));
        }
        if (uber_u.swizzle_size > 0) {
            std::memcpy(bytecode.data() + uber_u.swizzle_offset, in.setup.GetSwizzleData().data(),
                        uber_u.swizzle_size * sizeof(u32));
        }
        if (bytecode.empty()) {
            bytecode.resize(4u, 0u);
        }

        FSUniformData fs_u{};
        for (auto& s : fs_u.tev_scale) {
            s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
        }
        const MSL::MetalFSDynamicUniforms fs_dyn =
            MSL::BuildFSDynamicUniforms(in.regs, true, false, false);

        std::array<id<MTLBuffer>, 13> stream_bufs{};
        id<MTLBuffer> dummy_buf = [device.GetDevice() newBufferWithLength:4096
                                                                  options:MTLResourceStorageModeShared];
        for (u32 b = 0; b < 13; ++b) {
            if (b < in.num_streams && !in.stream_bytes[b].empty()) {
                stream_bufs[b] =
                    [device.GetDevice() newBufferWithBytes:in.stream_bytes[b].data()
                                                    length:in.stream_bytes[b].size()
                                                   options:MTLResourceStorageModeShared];
            } else {
                stream_bufs[b] = dummy_buf;
            }
        }
        id<MTLBuffer> vsu_buf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                               length:sizeof(vs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> picau_buf = [device.GetDevice() newBufferWithBytes:&vs_pica_u
                                                                 length:sizeof(vs_pica_u)
                                                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc_buf = [device.GetDevice() newBufferWithBytes:bytecode.data()
                                                              length:bytecode.size() * sizeof(u32)
                                                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> fsu_buf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                               length:sizeof(fs_u)
                                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> idx_buf =
            !in.indices.empty()
                ? [device.GetDevice() newBufferWithBytes:in.indices.data()
                                                  length:in.indices.size() * sizeof(u16)
                                                 options:MTLResourceStorageModeShared]
                : nil;

        constexpr u32 kDim = 32;
        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> spec_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];
        id<MTLTexture> uber_rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        auto render_one = [&](id<MTLRenderPipelineState> pso, id<MTLTexture> rt,
                              bool is_uber) -> std::vector<u8> {
            Metal::Scheduler scheduler{device};
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            Metal::RenderPassKey rpk{};
            rpk.color.texture = (__bridge void*)rt;
            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rpk, rp, false);
            REQUIRE(enc != nil);
            [enc setRenderPipelineState:pso];
            for (u32 b = 0; b < 13; ++b) {
                [enc setVertexBuffer:stream_bufs[b] offset:0 atIndex:b];
            }
            [enc setVertexBuffer:vsu_buf offset:0 atIndex:16];
            [enc setVertexBuffer:picau_buf offset:0 atIndex:17];
            if (is_uber) {
                [enc setVertexBytes:&in.mesh_u length:sizeof(in.mesh_u) atIndex:18];
                [enc setVertexBytes:&uber_u length:sizeof(uber_u) atIndex:20];
                [enc setVertexBuffer:bc_buf offset:0 atIndex:21];
            }
            [enc setFragmentBuffer:fsu_buf offset:0 atIndex:0];
            for (u32 b = 1; b < 4; ++b) {
                [enc setFragmentBuffer:dummy_buf offset:0 atIndex:b];
            }
            [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
            if (idx_buf != nil) {
                const s32 spec_base = -static_cast<s32>(in.mesh_u.base_vertex);
                [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                                indexCount:static_cast<NSUInteger>(in.indices.size())
                                 indexType:MTLIndexTypeUInt16
                               indexBuffer:idx_buf
                         indexBufferOffset:0
                             instanceCount:1
                                baseVertex:(is_uber ? 0 : spec_base)
                              baseInstance:0];
            } else {
                [enc drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:in.vertex_count];
            }
            scheduler.EndEncoding();
            scheduler.Finish();

            std::vector<u8> pixels(kDim * kDim * 4, 0);
            [rt getBytes:pixels.data()
                   bytesPerRow:kDim * 4
                    fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                   mipmapLevel:0];
            return pixels;
        };

        return {render_one(spec_pso, spec_rt, false), render_one(uber_pso, uber_rt, true)};
    };

    auto make_pos_col_regs = []() {
        Pica::RegsInternal r{};
        r.vs.main_offset.Assign(0);
        r.vs.output_mask.Assign(0x3);
        r.rasterizer.vs_output_total.Assign(2);
        r.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        r.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        r.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        r.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        r.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        r.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        r.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        r.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        return r;
    };

    auto fill_fullscreen_pos_streams = [](ParityRunInput& in) {
        struct PosColVert {
            float pos[4];
            float aux[4];
        };
        const std::array<PosColVert, 3> verts{{
            {{-1.0f, -1.0f, -0.5f, 1.0f}, {1.0f, 95.0f, 0.5f, 2.0f}},
            {{3.0f, -1.0f, -0.5f, 1.0f}, {1.0f, 95.0f, 0.5f, 2.0f}},
            {{-1.0f, 3.0f, -0.5f, 1.0f}, {1.0f, 95.0f, 0.5f, 2.0f}},
        }};
        in.num_streams = 2;
        in.stream_bytes[0].resize(sizeof(verts));
        std::memcpy(in.stream_bytes[0].data(), verts.data(), sizeof(verts));
        in.strides[0] = sizeof(PosColVert);
        in.stream_bytes[1].assign(64, 0u);
        in.strides[1] = 16u;
        for (u32 i = 0; i < 16; ++i) {
            in.load_flags[i] = AttribLoadFlags::Float;
            in.mesh_u.attribs[i] = MSL::MeshAttribDesc{
                .binding = (i < 2u) ? 0u : 1u,
                .offset = (i == 1u) ? static_cast<u32>(offsetof(PosColVert, aux)) : 0u,
                .stride = sizeof(PosColVert),
                .format = 3u,
                .size = 4u,
                .fixed = (i >= 2u) ? 1u : 0u,
            };
        }
    };

    SECTION("Arithmetic suite including sanitize_mul 0 * inf = 0") {
        ParityRunInput in;
        in.regs = make_pos_col_regs();
        fill_fullscreen_pos_streams(in);
        in.sanitize_mul = true;

        // c0 = (0.0, +inf, 0.25, 0.5), c1 = (+inf, 0.0, 2.0, 0.25), c2 = (0.1, 0.2, 0.3, 1.0)
        // c3 = (4.0, 0.25, 2.0, 4.0)
        set_c(in.setup, 0, 0.0f, std::numeric_limits<float>::infinity(), 0.25f, 0.5f);
        set_c(in.setup, 1, std::numeric_limits<float>::infinity(), 0.0f, 2.0f, 0.25f);
        set_c(in.setup, 2, 0.1f, 0.2f, 0.3f, 1.0f);
        set_c(in.setup, 3, 4.0f, 0.25f, 2.0f, 4.0f);
        set_c(in.setup, 4, 1.25f, -0.5f, 0.4f, 0.8f);

        const u32 sw_xyzw = make_swiz(0xF, false, {0, 1, 2, 3}, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        const u32 sw_x = make_swiz(0x8, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        const u32 sw_y = make_swiz(0x4, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        const u32 sw_w = make_swiz(0x1, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        in.setup.UpdateSwizzleData(0, sw_xyzw);
        in.setup.UpdateSwizzleData(1, sw_x);
        in.setup.UpdateSwizzleData(2, sw_y);
        in.setup.UpdateSwizzleData(4, sw_w);

        using Op = nihstro::OpCode::Id;
        // Note: in non-inverted Format1 ops only src1 is 7-bit (can read c[0..95]); src2 is 5-bit (v/r).
        const std::vector<u32> prog{
            make_arith(Op::MOV, 0x00, 0x00, 0x00, 0),            // o0 = v0
            make_arith(Op::MOV, 0x1F, 0x21, 0x00, 0),            // r15 = c1
            make_arith(Op::MUL, 0x10, 0x20, 0x1F, 0),            // r0 = sanitize(c0 * r15) -> (0, 0, 0.5, 0.125)
            make_arith(Op::ADD, 0x10, 0x22, 0x10, 1),            // r0.x = c2.x + r0.x -> 0.1
            make_arith(Op::RCP, 0x11, 0x23, 0x00, 0),            // r1 = 1/4 = 0.25
            make_arith(Op::RSQ, 0x12, 0x23, 0x00, 0),            // r2 = 1/sqrt(4) = 0.5
            make_arith(Op::EX2, 0x13, 0x20, 0x00, 0),            // r3 = 2^0 = 1.0
            make_arith(Op::LG2, 0x14, 0x23, 0x00, 0),            // r4 = log2(4) = 2.0
            make_arith(Op::MOV, 0x1E, 0x22, 0x00, 0),            // r14 = c2
            make_arith(Op::MOV, 0x1D, 0x24, 0x00, 0),            // r13 = c4
            make_arith(Op::DP3, 0x15, 0x22, 0x1E, 0),            // r5 = 0.01+0.04+0.09 = 0.14
            make_arith(Op::DP4, 0x16, 0x22, 0x1D, 0),            // r6 = 0.1*1.25 - 0.1 + 0.12 + 0.8 = 0.945
            make_arith(Op::DPH, 0x17, 0x22, 0x1E, 0),            // r7 = 0.14 + 1.0 = 1.14
            make_arith(Op::FLR, 0x18, 0x24, 0x00, 0),            // r8 = (1,-1,0,0)
            make_arith(Op::MAX, 0x19, 0x11, 0x12, 0),            // r9 = 0.5
            make_arith(Op::MIN, 0x1A, 0x11, 0x12, 0),            // r10 = 0.25
            make_arith(Op::SGE, 0x1B, 0x12, 0x11, 0),            // r11 = 1.0
            make_arith(Op::SLT, 0x1C, 0x11, 0x12, 0),            // r12 = 1.0
            make_mad(false, 0x01, 0x19, 0x1A, 0x10, 0),          // o1 = 0.5*0.25 + r0
            make_mad(true, 0x01, 0x15, 0x1B, 0x16, 2),           // o1.y = 0.14*1 + 0.945 (>1)
            make_arith(Op::MOV, 0x01, 0x13, 0x00, 4),            // o1.w = exp2(0) = 1.0
            make_arith(Op::MUL, 0x01, 0x22, 0x14, 1),            // o1.x = c2.x * lg2(4) = 0.2
            static_cast<u32>(Op::END) << 26u,
        };
        for (size_t i = 0; i < prog.size(); ++i) {
            in.setup.UpdateProgramCode(i, prog[i]);
        }

        const auto [px_spec, px_uber] = run_parity(in);
        const std::size_t c = (16u * 32u + 16u) * 4u;
        CHECK(px_spec == px_uber);
        CHECK(px_uber[c + 0] > 40);
        CHECK(px_uber[c + 1] == 255);
        CHECK(px_uber[c + 2] > 140);
        CHECK(px_uber[c + 3] == 255);
    }

    SECTION("MOVA relative indexing into c[0..95] and OOB >= 96 returns 1.0") {
        ParityRunInput in;
        in.regs = make_pos_col_regs();
        fill_fullscreen_pos_streams(in);

        // v1 = (1.0, 95.0, ...) -> a0.x = 1, a0.y = 95
        set_c(in.setup, 5, 0.2f, 0.6f, 0.4f, 1.0f); // c[4 + a0.x] = c[5]
        const u32 sw_xyzw = make_swiz(0xF, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        in.setup.UpdateSwizzleData(0, sw_xyzw);

        using Op = nihstro::OpCode::Id;
        const std::vector<u32> prog{
            make_arith(Op::MOV, 0x00, 0x00, 0x00, 0),    // o0 = v0
            make_arith(Op::MOVA, 0x00, 0x01, 0x00, 0),   // a0.x = int(v1.x)=1, a0.y = int(v1.y)=95
            make_arith(Op::MOV, 0x10, 0x20 + 4, 0x00, 0, 1), // r0 = c[4 + a0.x] -> c[5]
            make_arith(Op::MOV, 0x11, 0x20 + 5, 0x00, 0, 2), // r1 = c[5 + a0.y] -> c[100] = (1,1,1,1)
            make_arith(Op::MUL, 0x01, 0x10, 0x11, 0),    // o1 = c[5] * (1,1,1,1)
            static_cast<u32>(Op::END) << 26u,
        };
        for (size_t i = 0; i < prog.size(); ++i) {
            in.setup.UpdateProgramCode(i, prog[i]);
        }

        const auto [px_spec, px_uber] = run_parity(in);
        const std::size_t c = (16u * 32u + 16u) * 4u;
        CHECK(px_spec == px_uber);
        CHECK(px_uber[c + 0] == 51);
        CHECK(px_uber[c + 1] == 153);
        CHECK(px_uber[c + 2] == 102);
        CHECK(px_uber[c + 3] == 255);
    }

    SECTION("Control flow: nested CALL/CALLC/CALLU, IFU/IFC with else, LOOP + BREAKC, JMPU") {
        ParityRunInput in;
        in.regs = make_pos_col_regs();
        fill_fullscreen_pos_streams(in);
        in.setup.uniforms.b[0] = false;
        in.setup.uniforms.b[1] = true;
        in.setup.uniforms.i[0] = {4u, 0u, 1u, 0u}; // count=4 (up to 5 iters), start=0, inc=1

        set_c(in.setup, 0, 0.0f, 0.0f, 0.0f, 1.0f);
        set_c(in.setup, 1, 0.1f, 0.2f, 0.3f, 0.0f);
        set_c(in.setup, 2, 1.0f, 2.0f, 0.0f, 0.0f);
        set_c(in.setup, 4, 0.20f, 0.0f, 0.0f, 0.0f);
        set_c(in.setup, 5, 0.25f, 0.1f, 0.0f, 0.0f);
        set_c(in.setup, 6, 0.30f, 0.2f, 0.5f, 0.0f); // cumulative sum at aL==2 -> (0.75, 0.3, 0.5)
        set_c(in.setup, 7, 0.45f, 0.0f, 0.0f, 0.0f); // break threshold on x: after aL==1 sum=0.45 >= 0.45

        const u32 sw_xyzw = make_swiz(0xF, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        in.setup.UpdateSwizzleData(0, sw_xyzw);

        using Op = nihstro::OpCode::Id;
        using FlowOp = nihstro::Instruction::FlowControlType::Op;
        nihstro::Instruction cmp_eq{};
        cmp_eq.opcode.Assign(Op::CMP);
        cmp_eq.common.src1.Assign(nihstro::SourceRegister{0x01});
        cmp_eq.common.src2.Assign(nihstro::SourceRegister{0x22});
        cmp_eq.common.operand_desc_id.Assign(0);
        cmp_eq.common.compare_op.x.Assign(nihstro::Instruction::Common::CompareOpType::Equal);
        cmp_eq.common.compare_op.y.Assign(nihstro::Instruction::Common::CompareOpType::Equal);

        // Program layout:
        // 0: MOV o0, v0
        // 1: MOV r0, c0 (0,0,0,1)
        // 2: CMP eq v1, c2 -> cond.x = (1==1)=true, cond.y = (95==2)=false
        // 3: CALL pc=13 (subA, len=3: 13..15)
        // 4: IFU b0 (false -> jump to else=6, num=2 -> end=8)
        // 5:   MOV r0, c1 (skipped)
        // 6:   ADD r0, r0, c1 -> (0.1, 0.2, 0.3, 1.0)
        // 7:   NOP (end of IFU @ 8)
        // 8: LOOP i0 (end_instr=11, so 9..11 body)
        // 9:   ADD r0, r0, c[4 + aL]
        // 10:  CMP ge? No, SGE/BREAKC using cond.x: reuse JMPU b1,!inv -> 19 after loop
        // Let's keep BREAKC checking cond.x (wait: cmp inside loop breaks on 2nd iter when r0.x >= 0.45):
        // Re-plan cleanly:
        // 0: MOV o0, v0
        // 1: MOV r0, c0
        // 2: CALL 15 len=2 (subA: 15..16)
        // 3: IFU b0 -> else=5, end=7
        // 4:   MOV r0, c1 (skipped)
        // 5:   ADD r0, r0, c1
        // 6:   NOP
        // 7: LOOP i0 (dest=11)
        // 8:   ADD r0, r0, c[4 + aL] (iter0: 0.1+0.2=0.3; iter1: 0.3+0.25=0.55)
        // 9:   CMP gt r0.xy, c7.xy (0.3>0.45 false, 0.55>0.45 true)
        // 10:  BREAKC JustX=true
        // 11:  NOP (loop last instr -> pc=11, old_pc+1=12 == dest+1)
        // 12: JMPU b1, invert=false -> 14 (skip pc 13 poison)
        // 13: MOV r0, c0
        // 14: MOV o1, r0 -> END (wait put END at 15? no, jump to 14, put END at 15)
        // Put subA @ 16 (len=2: 16..17), subB @ 18 (len=1: 18):
        nihstro::Instruction cmp_loop{};
        cmp_loop.opcode.Assign(Op::CMP);
        cmp_loop.common.src1.Assign(nihstro::SourceRegister{0x27}); // c7 (7-bit)
        cmp_loop.common.src2.Assign(nihstro::SourceRegister{0x10}); // r0 (5-bit)
        cmp_loop.common.operand_desc_id.Assign(0);
        cmp_loop.common.compare_op.x.Assign(nihstro::Instruction::Common::CompareOpType::LessThan); // c7.x < r0.x
        cmp_loop.common.compare_op.y.Assign(nihstro::Instruction::Common::CompareOpType::Equal);

        auto flow_cond = [](Op id, u32 dest, u32 num, FlowOp fop, bool rx, bool ry) -> u32 {
            nihstro::Instruction i{};
            i.opcode.Assign(id);
            i.flow_control.dest_offset.Assign(dest);
            i.flow_control.num_instructions.Assign(num);
            i.flow_control.op.Assign(fop);
            i.flow_control.refx.Assign(rx);
            i.flow_control.refy.Assign(ry);
            return i.hex;
        };
        auto flow_bool = [](Op id, u32 dest, u32 num, u32 b_or_i) -> u32 {
            nihstro::Instruction i{};
            i.opcode.Assign(id);
            i.flow_control.dest_offset.Assign(dest);
            i.flow_control.num_instructions.Assign(num);
            i.flow_control.bool_uniform_id.Assign(b_or_i);
            return i.hex;
        };

        const std::vector<u32> prog{
            make_arith(Op::MOV, 0x00, 0x00, 0x00, 0),                    // 0
            make_arith(Op::MOV, 0x10, 0x20, 0x00, 0),                    // 1: r0 = c0
            flow_bool(Op::CALL, 16, 2, 0),                               // 2 -> 16..17
            flow_bool(Op::IFU, 5, 2, 0),                                 // 3: b0=false -> 5
            make_arith(Op::MOV, 0x10, 0x22, 0x00, 0),                    // 4 (skipped)
            make_arith(Op::ADD, 0x10, 0x21, 0x10, 0),                    // 5: else r0 = c1 + r0
            static_cast<u32>(Op::NOP) << 26u,                            // 6
            flow_bool(Op::LOOP, 11, 0, 0),                               // 7: i0 -> end 11
            make_arith(Op::ADD, 0x10, 0x20 + 4, 0x10, 0, 3),             // 8: +c[4+aL]
            cmp_loop.hex,                                                // 9
            flow_cond(Op::BREAKC, 0, 0, FlowOp::JustX, true, false),     // 10
            static_cast<u32>(Op::NOP) << 26u,                            // 11
            flow_bool(Op::JMPU, 14, 0, 1),                               // 12: b1=true -> 14
            make_arith(Op::MOV, 0x10, 0x20, 0x00, 0),                    // 13 (skipped)
            make_arith(Op::MOV, 0x01, 0x10, 0x00, 0),                    // 14
            static_cast<u32>(Op::END) << 26u,                            // 15
            flow_bool(Op::CALLU, 18, 1, 1),                              // 16: subA -> subB
            static_cast<u32>(Op::NOP) << 26u,                            // 17
            make_arith(Op::ADD, 0x10, 0x21, 0x10, 0),                    // 18: subB r0 = c1 + r0
        };
        for (size_t i = 0; i < prog.size(); ++i) {
            in.setup.UpdateProgramCode(i, prog[i]);
        }

        const auto [px_spec, px_uber] = run_parity(in);
        const std::size_t c = (16u * 32u + 16u) * 4u;
        CHECK(px_spec == px_uber);
        // r0 accumulated: c1(subB) + c1(else) + c4(iter0) + c5(iter1) = (0.65, 0.5, 0.6, 1.0)
        CHECK(px_uber[c + 0] > 155);
        CHECK(px_uber[c + 1] > 120);
        CHECK(px_uber[c + 2] > 145);
        CHECK(px_uber[c + 3] == 255);
    }

    SECTION("Compacted output_mask (o0, o3, o7) + base_vertex=4 indexed + BYTE/SHORT/FLOAT/fixed") {
        ParityRunInput in;
        Pica::RegsInternal& r = in.regs;
        r.vs.main_offset.Assign(0);
        r.vs.output_mask.Assign((1u << 0) | (1u << 3) | (1u << 7));
        r.rasterizer.vs_output_total.Assign(3);
        r.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
        r.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
        r.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
        r.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
        r.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
        r.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
        r.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
        r.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
        r.rasterizer.vs_output_attributes[2].map_x.Assign(Semantic::TEXCOORD0_U);
        r.rasterizer.vs_output_attributes[2].map_y.Assign(Semantic::TEXCOORD0_V);
        r.rasterizer.vs_output_attributes[2].map_z.Assign(Semantic::INVALID);
        r.rasterizer.vs_output_attributes[2].map_w.Assign(Semantic::INVALID);

        struct MixedVert {
            float pos[4]; // stream 0, float4
            s8 col_b[4];  // stream 0, byte4 (offset 16)
            s16 col_s[2]; // stream 0, short2 (offset 20)
        };
        const std::array<MixedVert, 3> verts{{
            {{-1.0f, -1.0f, -0.5f, 1.0f}, {100, 50, 0, 127}, {20, 40}},
            {{3.0f, -1.0f, -0.5f, 1.0f}, {100, 50, 0, 127}, {20, 40}},
            {{-1.0f, 3.0f, -0.5f, 1.0f}, {100, 50, 0, 127}, {20, 40}},
        }};
        in.num_streams = 2;
        in.stream_bytes[0].resize(sizeof(verts));
        std::memcpy(in.stream_bytes[0].data(), verts.data(), sizeof(verts));
        in.strides[0] = sizeof(MixedVert);

        const std::array<float, 4> fixed_val{0.0f, 0.25f, 0.8f, 1.0f};
        in.stream_bytes[1].resize(sizeof(fixed_val));
        std::memcpy(in.stream_bytes[1].data(), fixed_val.data(), sizeof(fixed_val));
        in.strides[1] = 16u;

        in.indices = {4u, 5u, 6u};
        in.mesh_u.is_indexed = 1u;
        in.mesh_u.base_vertex = 4u;
        in.active_mask = 0xFu;

        for (u32 i = 0; i < 16; ++i) {
            in.load_flags[i] = AttribLoadFlags::Float;
            in.mesh_u.attribs[i] = MSL::MeshAttribDesc{
                .binding = 1u, .offset = 0u, .stride = 16u, .format = 3u, .size = 4u, .fixed = 1u};
        }
        in.mesh_u.attribs[0] = {0u, 0u, sizeof(MixedVert), 3u, 4u, 0u};
        in.mesh_u.attribs[1] = {0u, offsetof(MixedVert, col_b), sizeof(MixedVert), 0u, 4u, 0u};
        in.mesh_u.attribs[2] = {0u, offsetof(MixedVert, col_s), sizeof(MixedVert), 2u, 2u, 0u};
        in.mesh_u.attribs[3] = {1u, 0u, 16u, 3u, 4u, 1u};
        in.load_flags[1] = AttribLoadFlags::Sint;
        in.load_flags[2] = AttribLoadFlags::Sint;

        set_c(in.setup, 0, 1.0f / 200.0f, 1.0f / 100.0f, 1.0f / 80.0f, 1.0f);
        const u32 sw_xyzw = make_swiz(0xF, false, {0, 1, 2, 3}, false, {0, 1, 2, 3});
        in.setup.UpdateSwizzleData(0, sw_xyzw);
        using Op = nihstro::OpCode::Id;
        const std::vector<u32> prog{
            make_arith(Op::MOV, 0x00, 0x00, 0x00, 0), // o[0] = pos
            make_arith(Op::MUL, 0x10, 0x20, 0x01, 0), // r0 = c0 * col_b -> (0.5, 0.5, 0, 127)
            make_arith(Op::MUL, 0x11, 0x20, 0x02, 0), // r1 = c0 * col_s -> (0.1, 0.4, 0, 1)
            make_arith(Op::ADD, 0x10, 0x10, 0x11, 0), // (0.6, 0.9, 0, 128)
            make_arith(Op::ADD, 0x03, 0x10, 0x03, 0), // o[3] = r0 + fixed_val (z += 0.8)
            make_arith(Op::MOV, 0x07, 0x00, 0x00, 0), // o[7] = pos
            static_cast<u32>(Op::END) << 26u,
        };
        for (size_t i = 0; i < prog.size(); ++i) {
            in.setup.UpdateProgramCode(i, prog[i]);
        }

        const auto [px_spec, px_uber] = run_parity(in);
        const std::size_t c = (16u * 32u + 16u) * 4u;
        CHECK(px_spec == px_uber);
        CHECK(px_uber[c + 0] > 140);
        CHECK(px_uber[c + 1] == 255);
        CHECK(px_uber[c + 2] > 190);
        CHECK(px_uber[c + 3] == 255);
    }
}

TEST_CASE("Metal PicaUberMeshVS normquat sign flip parity with specialized MeshVS",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("Metal device or mesh shaders unavailable");
    }

    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(0), "xyzw",
         nihstro::SourceRegister::MakeInput(0), "xyzw"},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(1), "xyzw",
         nihstro::SourceRegister::MakeInput(1), "xyzw"},
        {nihstro::OpCode::Id::MOV, nihstro::DestRegister::MakeOutput(2), "xyzw",
         nihstro::SourceRegister::MakeInput(2), "xyzw"},
        {nihstro::OpCode::Id::END},
    });
    Pica::ShaderSetup setup{};
    for (size_t i = 0; i < shbin.program.size(); ++i) {
        setup.UpdateProgramCode(i, shbin.program[i].hex);
    }
    for (size_t i = 0; i < shbin.swizzle_table.size(); ++i) {
        setup.UpdateSwizzleData(i, shbin.swizzle_table[i].hex);
    }

    Pica::RegsInternal regs{};
    regs.vs.main_offset.Assign(0);
    regs.vs.output_mask.Assign(0x7);
    regs.rasterizer.vs_output_total.Assign(3);
    regs.rasterizer.vs_output_attributes[0].map_x.Assign(Semantic::POSITION_X);
    regs.rasterizer.vs_output_attributes[0].map_y.Assign(Semantic::POSITION_Y);
    regs.rasterizer.vs_output_attributes[0].map_z.Assign(Semantic::POSITION_Z);
    regs.rasterizer.vs_output_attributes[0].map_w.Assign(Semantic::POSITION_W);
    regs.rasterizer.vs_output_attributes[1].map_x.Assign(Semantic::COLOR_R);
    regs.rasterizer.vs_output_attributes[1].map_y.Assign(Semantic::COLOR_G);
    regs.rasterizer.vs_output_attributes[1].map_z.Assign(Semantic::COLOR_B);
    regs.rasterizer.vs_output_attributes[1].map_w.Assign(Semantic::COLOR_A);
    regs.rasterizer.vs_output_attributes[2].map_x.Assign(Semantic::QUATERNION_X);
    regs.rasterizer.vs_output_attributes[2].map_y.Assign(Semantic::QUATERNION_Y);
    regs.rasterizer.vs_output_attributes[2].map_z.Assign(Semantic::QUATERNION_Z);
    regs.rasterizer.vs_output_attributes[2].map_w.Assign(Semantic::QUATERNION_W);

    // Enable lighting with PrimaryFragmentColor sourced from Light 0 diffuse (lightdir = +Z)
    regs.lighting.disable.Assign(0);
    regs.lighting.max_light_index.Assign(0);
    regs.lighting.light[0].config.directional.Assign(1);
    regs.lighting.config0.enable_primary_alpha.Assign(1);
    regs.texturing.tev_stage0.color_source1.Assign(TevSource::PrimaryFragmentColor);
    regs.texturing.tev_stage0.color_op.Assign(TevOp::Replace);
    regs.texturing.tev_stage0.alpha_source1.Assign(TevSource::PrimaryColor);
    regs.texturing.tev_stage0.alpha_op.Assign(TevOp::Replace);

    Pica::Shader::Profile profile{};
    profile.has_fragment_shader_interlock = device.SupportsRasterOrderGroups();
    profile.has_fragment_shader_barycentric = device.SupportsBarycentricCoords();
    profile.has_gl_ext_framebuffer_fetch = device.IsAppleSilicon();
    Pica::Shader::FSConfig fs_cfg{regs, true, false};
    fs_cfg.ApplyProfile(profile);
    MSL::MetalBlendConfig blend_cfg{};
    blend_cfg.has_color_attachment = true;
    blend_cfg.has_depth_attachment = false;
    id<MTLLibrary> fs_lib =
        device.CompileShaderLibrary(MSL::GenerateFragmentShader(fs_cfg, blend_cfg, profile), "mesh_nq_fs");
    REQUIRE(fs_lib != nil);

    const PicaVSConfig vs_cfg{regs, setup};
    id<MTLLibrary> spec_mesh_lib = device.CompileShaderLibrary(
        MSL::GenerateMeshShader(setup, vs_cfg, true, true), "spec_mesh_nq");
    REQUIRE(spec_mesh_lib != nil);
    id<MTLLibrary> uber_mesh_lib =
        device.CompileShaderLibrary(MSL::GenerateUberMeshShader(true), "uber_mesh_nq");
    REQUIRE(uber_mesh_lib != nil);

    struct QuatVert {
        float pos[4];
        float col[4];
        float quat[4];
    };
    // Opposite hemisphere quaternions representing the SAME identity rotation (normal = +Z)
    const std::array<QuatVert, 3> verts{{
        {{-1.0f, -1.0f, -0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, 1.0f}},
        {{3.0f, -1.0f, -0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, -1.0f}},
        {{-1.0f, 3.0f, -0.5f, 1.0f}, {1.0f, 1.0f, 1.0f, 1.0f}, {0.0f, 0.0f, 0.0f, -1.0f}},
    }};

    MSL::MeshDrawUniforms mesh_u{};
    mesh_u.triangle_count = 1;
    mesh_u.topology = 0;
    for (u32 i = 0; i < 16; ++i) {
        mesh_u.attribs[i] = {1u, 0u, 16u, 3u, 4u, 1u};
    }
    mesh_u.attribs[0] = {0u, offsetof(QuatVert, pos), sizeof(QuatVert), 3u, 4u, 0u};
    mesh_u.attribs[1] = {0u, offsetof(QuatVert, col), sizeof(QuatVert), 3u, 4u, 0u};
    mesh_u.attribs[2] = {0u, offsetof(QuatVert, quat), sizeof(QuatVert), 3u, 4u, 0u};

    MSL::UberVSUniforms uber_u{};
    uber_u.main_offset = 0;
    uber_u.active_attrib_mask = 0x7u;
    uber_u.num_outputs = 3;
    uber_u.sanitize_mul = 1;
    uber_u.program_size = setup.GetBiggestProgramSize();
    uber_u.swizzle_offset = uber_u.program_size;
    uber_u.swizzle_size = setup.GetBiggestSwizzleSize();
    uber_u.output_reg_for_slot = {0, 1, 2, 0, 0, 0, 0, 0};
    for (u32 s = 0; s < 3; ++s) {
        const auto& a = regs.rasterizer.vs_output_attributes[s];
        uber_u.vs_output_semantics[s] = {static_cast<u32>(a.map_x.Value()),
                                         static_cast<u32>(a.map_y.Value()),
                                         static_cast<u32>(a.map_z.Value()),
                                         static_cast<u32>(a.map_w.Value())};
    }
    std::vector<u32> bytecode(uber_u.program_size + uber_u.swizzle_size, 0u);
    std::memcpy(bytecode.data(), setup.GetProgramCode().data(), uber_u.program_size * sizeof(u32));
    std::memcpy(bytecode.data() + uber_u.swizzle_offset, setup.GetSwizzleData().data(),
                uber_u.swizzle_size * sizeof(u32));

    VSUniformData vs_u{};
    vs_u.flip_viewport = 1;
#ifdef ENABLE_FREECAM
    vs_u.freecam_skip_2d = 1;
#endif
    VSPicaUniformData vs_pica_u{};
    vs_pica_u.SetFromRegs(setup);
    FSUniformData fs_u{};
    for (auto& s : fs_u.tev_scale) {
        s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
    }
    fs_u.lighting_global_ambient = {0.1f, 0.1f, 0.1f};
    fs_u.light_src[0].diffuse = {0.9f, 0.5f, 0.25f};
    fs_u.light_src[0].position = {0.0f, 0.0f, 1.0f};
    fs_u.lighting_lut_scale[0] = {1.0f, 1.0f, 1.0f, 1.0f};
    fs_u.lighting_lut_scale[1] = {1.0f, 1.0f, 1.0f, 1.0f};
    const MSL::MetalFSDynamicUniforms fs_dyn = MSL::BuildFSDynamicUniforms(regs, true, false, false);

    id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                         length:sizeof(verts)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> dummy_buf = [device.GetDevice() newBufferWithLength:4096
                                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> vsu_buf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                           length:sizeof(vs_u)
                                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> picau_buf = [device.GetDevice() newBufferWithBytes:&vs_pica_u
                                                             length:sizeof(vs_pica_u)
                                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc_buf = [device.GetDevice() newBufferWithBytes:bytecode.data()
                                                          length:bytecode.size() * sizeof(u32)
                                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> fsu_buf = [device.GetDevice() newBufferWithBytes:&fs_u
                                                           length:sizeof(fs_u)
                                                          options:MTLResourceStorageModeShared];

    auto render_mesh = [&](id<MTLLibrary> mlib, bool is_uber) -> std::vector<u8> {
        MTLMeshRenderPipelineDescriptor* md = [[MTLMeshRenderPipelineDescriptor alloc] init];
        md.meshFunction = [mlib newFunctionWithName:@"mesh_main"];
        md.fragmentFunction = [fs_lib newFunctionWithName:@"fragment_main"];
        md.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:md
                                                                   options:MTLPipelineOptionNone
                                                                reflection:nil
                                                                     error:&err];
        REQUIRE(pso != nil);

        constexpr u32 kDim = 32;
        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rt_desc];

        Metal::Scheduler scheduler{device};
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0, 0, 0, 1);
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey rpk{};
        rpk.color.texture = (__bridge void*)rt;
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rpk, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setMeshBuffer:vbuf offset:0 atIndex:0];
        for (u32 b = 1; b < 13; ++b) {
            [enc setMeshBuffer:dummy_buf offset:0 atIndex:b];
        }
        [enc setMeshBuffer:vsu_buf offset:0 atIndex:16];
        [enc setMeshBuffer:picau_buf offset:0 atIndex:17];
        [enc setMeshBytes:&mesh_u length:sizeof(mesh_u) atIndex:18];
        [enc setMeshBuffer:dummy_buf offset:0 atIndex:19];
        if (is_uber) {
            [enc setMeshBytes:&uber_u length:sizeof(uber_u) atIndex:20];
            [enc setMeshBuffer:bc_buf offset:0 atIndex:21];
        }
        [enc setFragmentBuffer:fsu_buf offset:0 atIndex:0];
        for (u32 b = 1; b < 4; ++b) {
            [enc setFragmentBuffer:dummy_buf offset:0 atIndex:b];
        }
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        [enc drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        scheduler.EndEncoding();
        scheduler.Finish();

        std::vector<u8> pixels(kDim * kDim * 4, 0);
        [rt getBytes:pixels.data()
               bytesPerRow:kDim * 4
                fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
               mipmapLevel:0];
        return pixels;
    };

    const auto px_spec = render_mesh(spec_mesh_lib, false);
    const auto px_uber = render_mesh(uber_mesh_lib, true);
    CHECK(px_spec == px_uber);
    // Without normquat flip, center interpolated quat = (0,0,0,0) -> normal 0 -> dark.
    // With shortest-path flip, normal = +Z -> lit color visible across whole triangle.
    const std::size_t c = (16u * 32u + 16u) * 4u;
    CHECK(px_uber[c + 0] > 200);
}

TEST_CASE("Metal PipelineCache UberVS and UberMeshVS bridge cold start before async completion",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    PipelineCacheTestFixture fixture(device);
    for (const bool use_mesh : {false, true}) {
        if (use_mesh && !device.SupportsMeshShaders()) {
            continue;
        }
        Metal::Scheduler scheduler{device};
        Metal::PipelineCache cache{device, scheduler};
        const Metal::PipelineInfo pi = fixture.MakePipelineInfo(use_mesh);

        if (use_mesh) {
            REQUIRE(cache.UseProgrammableMeshShader(fixture.regs, fixture.setup));
        } else {
            REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
        }
        cache.UseFragmentShader(fixture.regs, true, false);

        const auto m0 = cache.GetCompileMetrics();
        const Metal::PreparedPipeline prep_cold =
            cache.PrepareAcceleratedPipeline(pi, fixture.regs, true);
        REQUIRE(prep_cold.ready);
        CHECK(prep_cold.used_uber_vs);
        CHECK_FALSE(prep_cold.used_uber_bridge);
        CHECK(prep_cold.pso != nullptr);

        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(fixture.rp_key, fixture.rp, false);
        REQUIRE(enc != nil);
        bool used_uber = false;
        CHECK(cache.BindPreparedPipeline((__bridge void*)enc, prep_cold, pi, {}, fixture.regs, false,
                                         true, true, &used_uber, &scheduler.GetRenderEncoderState()));
        CHECK(used_uber);
        scheduler.EndEncoding();

        const auto m1 = cache.GetCompileMetrics();
        CHECK(m1.uber_vs_draws == m0.uber_vs_draws + 1);
        CHECK(m1.uber_fallback_draws == m0.uber_fallback_draws + 1);
        CHECK(m1.hw_uber_bridge_draws == m0.hw_uber_bridge_draws);
        CHECK(m1.accelerated_async_cpu_fallbacks == m0.accelerated_async_cpu_fallbacks);

        cache.WaitForAsyncWorkers();
        if (use_mesh) {
            REQUIRE(cache.UseProgrammableMeshShader(fixture.regs, fixture.setup));
        } else {
            REQUIRE(cache.UseProgrammableVertexShader(fixture.regs, fixture.setup, fixture.layout));
        }
        cache.UseFragmentShader(fixture.regs, true, false);
        const Metal::PreparedPipeline prep_warm =
            cache.PrepareAcceleratedPipeline(pi, fixture.regs, true);
        REQUIRE(prep_warm.ready);
        CHECK_FALSE(prep_warm.used_uber_vs);
        CHECK_FALSE(prep_warm.used_uber_bridge);

        // Etappe 2b: cached_vs != nil with an unseen FS and pending bridge PSO must still
        // render via PicaUberVS/PicaUberMeshVS with zero CPU fallbacks, then switch to Bridge.
        Pica::RegsInternal regs_bridge_miss = fixture.regs;
        regs_bridge_miss.texturing.tev_stage5.color_source1.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::PrimaryColor);
        regs_bridge_miss.texturing.tev_stage5.color_source2.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::Constant);
        regs_bridge_miss.texturing.tev_stage5.color_op.Assign(
            Pica::TexturingRegs::TevStageConfig::Operation::Add);
        if (use_mesh) {
            REQUIRE(cache.UseProgrammableMeshShader(regs_bridge_miss, fixture.setup));
        } else {
            REQUIRE(cache.UseProgrammableVertexShader(regs_bridge_miss, fixture.setup,
                                                      fixture.layout));
        }
        cache.UseFragmentShader(regs_bridge_miss, true, false);
        const auto m_before_bp = cache.GetCompileMetrics();
        const Metal::PreparedPipeline prep_bp =
            cache.PrepareAcceleratedPipeline(pi, regs_bridge_miss, true);
        REQUIRE(prep_bp.ready);
        CHECK(prep_bp.used_uber_vs);
        CHECK_FALSE(prep_bp.used_uber_bridge);
        CHECK(cache.GetCompileMetrics().accelerated_async_cpu_fallbacks ==
              m_before_bp.accelerated_async_cpu_fallbacks);

        cache.WaitForAsyncWorkers();
        Pica::RegsInternal regs_bridge_hit = regs_bridge_miss;
        regs_bridge_hit.texturing.tev_stage5.color_op.Assign(
            Pica::TexturingRegs::TevStageConfig::Operation::MultiplyThenAdd);
        regs_bridge_hit.texturing.tev_stage5.color_source3.Assign(
            Pica::TexturingRegs::TevStageConfig::Source::Constant);
        if (use_mesh) {
            REQUIRE(cache.UseProgrammableMeshShader(regs_bridge_hit, fixture.setup));
        } else {
            REQUIRE(cache.UseProgrammableVertexShader(regs_bridge_hit, fixture.setup,
                                                      fixture.layout));
        }
        cache.UseFragmentShader(regs_bridge_hit, true, false);
        const Metal::PreparedPipeline prep_bh =
            cache.PrepareAcceleratedPipeline(pi, regs_bridge_hit, true);
        REQUIRE(prep_bh.ready);
        CHECK(prep_bh.used_uber_bridge);
        CHECK_FALSE(prep_bh.used_uber_vs);
    }
}

TEST_CASE("Metal Bridge HW blend uses opaque fast FS with GPU parity (separate alpha, additive)",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for Bridge HW blend");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    PipelineCacheTestFixture fixture(device);

    auto make_blend_regs = [&](bool additive) {
        Pica::RegsInternal r = fixture.regs;
        r.lighting.disable.Assign(1);
        r.framebuffer.framebuffer.color_format.Assign(
            Pica::FramebufferRegs::ColorFormat::RGBA8);
        r.framebuffer.framebuffer.allow_color_write.Assign(1);
        r.framebuffer.output_merger.red_enable.Assign(1);
        r.framebuffer.output_merger.green_enable.Assign(1);
        r.framebuffer.output_merger.blue_enable.Assign(1);
        r.framebuffer.output_merger.alpha_enable.Assign(1);
        r.framebuffer.output_merger.depth_test_enable.Assign(0);
        r.framebuffer.output_merger.depth_write_enable.Assign(0);
        r.framebuffer.output_merger.alpha_test.enable.Assign(0);
        r.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
        r.framebuffer.output_merger.alphablend_enable.Assign(1);
        r.texturing.fog_mode.Assign(FogMode::None);
        for (auto* st : {&r.texturing.tev_stage1, &r.texturing.tev_stage2,
                         &r.texturing.tev_stage3, &r.texturing.tev_stage4,
                         &r.texturing.tev_stage5}) {
            st->color_source1.Assign(TevSource::Previous);
            st->alpha_source1.Assign(TevSource::Previous);
        }
        auto& ab = r.framebuffer.output_merger.alpha_blending;
        ab.blend_equation_rgb.Assign(BlendEquation::Add);
        ab.blend_equation_a.Assign(BlendEquation::Add);
        ab.factor_source_rgb.Assign(BlendFactor::SourceAlpha);
        if (additive) {
            // Additive RGB with RGB-only writes: mode 1 (not the exact mode-3 pattern).
            ab.factor_dest_rgb.Assign(BlendFactor::One);
            ab.factor_source_a.Assign(BlendFactor::SourceAlpha);
            ab.factor_dest_a.Assign(BlendFactor::One);
            r.framebuffer.output_merger.alpha_enable.Assign(0);
        } else {
            // Separate alpha: RGB SrcAlpha/OneMinusSrcAlpha, alpha One/Zero.
            ab.factor_dest_rgb.Assign(BlendFactor::OneMinusSourceAlpha);
            ab.factor_source_a.Assign(BlendFactor::One);
            ab.factor_dest_a.Assign(BlendFactor::Zero);
        }
        return r;
    };

    auto make_distinct_fs = [&](Pica::RegsInternal r, int level) {
        r.texturing.tev_stage1.color_source1.Assign(TevSource::Previous);
        r.texturing.tev_stage1.color_source2.Assign(TevSource::Constant);
        r.texturing.tev_stage1.color_op.Assign(TevOp::Add);
        r.texturing.tev_stage1.alpha_source1.Assign(TevSource::Previous);
        if (level >= 2) {
            r.texturing.tev_stage2.color_source1.Assign(TevSource::Previous);
            r.texturing.tev_stage2.color_source2.Assign(TevSource::Constant);
            r.texturing.tev_stage2.color_op.Assign(TevOp::Add);
            r.texturing.tev_stage2.alpha_source1.Assign(TevSource::Previous);
        }
        return r;
    };

    auto pipeline_info_for = [&](const Pica::RegsInternal& r) {
        Metal::PipelineInfo pi = fixture.MakePipelineInfo(false);
        const auto& om = r.framebuffer.output_merger;
        const auto& ab = om.alpha_blending;
        pi.blending.alphablend_enable = om.alphablend_enable != 0 ? 1u : 0u;
        pi.blending.logic_op = om.logic_op.Value();
        pi.blending.color_blend_eq = ab.blend_equation_rgb.Value();
        pi.blending.alpha_blend_eq = ab.blend_equation_a.Value();
        pi.blending.src_color_blend_factor = ab.factor_source_rgb.Value();
        pi.blending.dst_color_blend_factor = ab.factor_dest_rgb.Value();
        pi.blending.src_alpha_blend_factor = ab.factor_source_a.Value();
        pi.blending.dst_alpha_blend_factor = ab.factor_dest_a.Value();
        pi.blending.color_write_mask = (om.depth_color_mask >> 8) & 0xFu;
        return pi;
    };

    struct BlendVert {
        float pos[4];
        float col[4];
    };
    const std::array<BlendVert, 6> verts{{
        {{-1.0f, -1.0f, 0.0f, 1.0f}, {128.f / 255.f, 64.f / 255.f, 192.f / 255.f, 153.f / 255.f}},
        {{1.0f, -1.0f, 0.0f, 1.0f}, {128.f / 255.f, 64.f / 255.f, 192.f / 255.f, 153.f / 255.f}},
        {{-1.0f, 1.0f, 0.0f, 1.0f}, {128.f / 255.f, 64.f / 255.f, 192.f / 255.f, 153.f / 255.f}},
        {{-1.0f, 1.0f, 0.0f, 1.0f}, {128.f / 255.f, 64.f / 255.f, 192.f / 255.f, 153.f / 255.f}},
        {{1.0f, -1.0f, 0.0f, 1.0f}, {128.f / 255.f, 64.f / 255.f, 192.f / 255.f, 153.f / 255.f}},
        {{1.0f, 1.0f, 0.0f, 1.0f}, {128.f / 255.f, 64.f / 255.f, 192.f / 255.f, 153.f / 255.f}},
    }};
    id<MTLBuffer> vbuf = [device.GetDevice() newBufferWithBytes:verts.data()
                                                         length:sizeof(verts)
                                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> fixed_buf = [device.GetDevice() newBufferWithLength:4096
                                                              options:MTLResourceStorageModeShared];
    std::memset([fixed_buf contents], 0, 4096);
    {
        const std::array<float, 4> def_attr{0.0f, 0.0f, 0.0f, 1.0f};
        std::memcpy([fixed_buf contents], def_attr.data(), sizeof(def_attr));
    }

    VSUniformData vs_u{};
    vs_u.enable_clip1 = 0;
    vs_u.flip_viewport = 1;
#ifdef ENABLE_FREECAM
    vs_u.freecam_skip_2d = 1;
#endif
    id<MTLBuffer> vsubuf = [device.GetDevice() newBufferWithBytes:&vs_u
                                                          length:sizeof(vs_u)
                                                         options:MTLResourceStorageModeShared];
    VSPicaUniformData pica_u{};
    pica_u.SetFromRegs(fixture.setup);
    id<MTLBuffer> pica_u_buf = [device.GetDevice() newBufferWithBytes:&pica_u
                                                               length:sizeof(pica_u)
                                                              options:MTLResourceStorageModeShared];

    constexpr u32 kDim = 16;
    MTLTextureDescriptor* rt_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    rt_desc.storageMode = MTLStorageModeShared;

    EdgeDummyResources dummy = CreateEdgeDummyResources(device);
    const std::string ref_uber_src = GenerateUberFragmentShader(false);
    id<MTLLibrary> ref_uber_lib =
        device.CompileShaderLibrary(ref_uber_src, "bridge_hw_blend_ref_uber");
    REQUIRE(ref_uber_lib != nil);
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    id<MTLFunction> ref_fast_blend_fn =
        device.SpecializeFunction(ref_uber_lib, "uber_fs_2d_fast_blend_color", fc_fp16);
    REQUIRE(ref_fast_blend_fn != nil);
    id<MTLFunction> ref_vs_fn = CompileEdgeQuadVertexFunction(device);
    REQUIRE(ref_vs_fn != nil);
    MTLVertexDescriptor* ref_vdesc = MakeEdgeQuadVertexDescriptor();

    for (const bool additive : {false, true}) {
        INFO("additive=" << additive);
        Metal::Scheduler scheduler{device};
        Metal::PipelineCache cache{device, scheduler};
        cache.WaitForAsyncWorkers(); // let the background prewarm finish first

        const Pica::RegsInternal regs_x = make_blend_regs(additive);
        Metal::PipelineInfo pi = pipeline_info_for(regs_x);
        pi.blending.shader_blend_or_logic_op =
            cache.NeedsShaderBlendOrLogicOp(regs_x) ? u8{1} : u8{0};
        CHECK_FALSE(pi.blending.shader_blend_or_logic_op);
        CHECK(Metal::ComputeUberFastMode(regs_x, pi) == 1);

        cache.UseProgrammableVertexShader(regs_x, fixture.setup, fixture.layout);
        cache.UseFragmentShader(regs_x, true, false);
        const Metal::PreparedPipeline prep_fb =
            cache.PrepareAcceleratedPipeline(pi, regs_x, true);
        REQUIRE(prep_fb.ready);
        CHECK(prep_fb.used_uber_vs);
        CHECK_FALSE(prep_fb.used_uber_bridge);
        CHECK_FALSE(prep_fb.used_hw_blend);
        CHECK(prep_fb.uber_fast_mode == 1);

        cache.WaitForAsyncWorkers();

        // First distinct FS queues the bridge (still returning the UberVS fallback for this
        // draw); the second one then hits the finished bridge PSO.
        const Pica::RegsInternal regs_seed = make_distinct_fs(regs_x, 1);
        REQUIRE(cache.CanUseUberFragmentShader(regs_seed, true, false));
        REQUIRE(cache.UseProgrammableVertexShader(regs_seed, fixture.setup, fixture.layout));
        cache.UseFragmentShader(regs_seed, true, false);
        const Metal::PreparedPipeline prep_seed =
            cache.PrepareAcceleratedPipeline(pi, regs_seed, true);
        REQUIRE(prep_seed.ready);
        CHECK(prep_seed.used_uber_vs);
        CHECK_FALSE(prep_seed.used_uber_bridge);
        CHECK_FALSE(prep_seed.used_hw_blend);
        cache.WaitForAsyncWorkers();

        const Pica::RegsInternal regs_y = make_distinct_fs(regs_x, 2);
        REQUIRE(cache.CanUseUberFragmentShader(regs_y, true, false));
        REQUIRE(cache.UseProgrammableVertexShader(regs_y, fixture.setup, fixture.layout));
        cache.UseFragmentShader(regs_y, true, false);
        const Metal::PreparedPipeline prep_hw =
            cache.PrepareAcceleratedPipeline(pi, regs_y, true);
        REQUIRE(prep_hw.ready);
        CHECK(prep_hw.used_uber_bridge);
        CHECK(prep_hw.used_hw_blend);
        CHECK_FALSE(prep_hw.used_uber_vs);
        CHECK(prep_hw.uber_fast_mode == 1);

        const u32 state_mask =
            (regs_x.framebuffer.output_merger.depth_color_mask >> 8) & 0xFu;
        MTLColorWriteMask ref_write_mask = MTLColorWriteMaskNone;
        if ((state_mask & 0x1u) != 0) ref_write_mask |= MTLColorWriteMaskRed;
        if ((state_mask & 0x2u) != 0) ref_write_mask |= MTLColorWriteMaskGreen;
        if ((state_mask & 0x4u) != 0) ref_write_mask |= MTLColorWriteMaskBlue;
        if ((state_mask & 0x8u) != 0) ref_write_mask |= MTLColorWriteMaskAlpha;
        MTLRenderPipelineDescriptor* ref_desc = [[MTLRenderPipelineDescriptor alloc] init];
        ref_desc.vertexFunction = ref_vs_fn;
        ref_desc.fragmentFunction = ref_fast_blend_fn;
        ref_desc.vertexDescriptor = ref_vdesc;
        ref_desc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        ref_desc.colorAttachments[0].writeMask = ref_write_mask;
        ref_desc.colorAttachments[0].blendingEnabled = NO;
        ref_desc.rasterSampleCount = 1;
        NSError* ref_error = nil;
        id<MTLRenderPipelineState> ref_blend_pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:ref_desc error:&ref_error];
        INFO("ref fast_blend PSO err: "
             << (ref_error ? [[ref_error localizedDescription] UTF8String] : "none"));
        REQUIRE(ref_blend_pso != nil);

        auto bind_fragment_uniforms = [&](id<MTLRenderCommandEncoder> enc,
                                          const Pica::RegsInternal& r) {
            FSUniformData fs_u{};
            fs_u.depth_scale = -1.0f;
            fs_u.depth_offset = 0.0f;
            fs_u.const_color[0] = {0.75f, 0.85f, 0.95f, 1.0f};
            fs_u.const_color[1] = {0.1f, 0.05f, 0.15f, 0.0f};
            for (auto& s : fs_u.tev_scale) {
                s = Common::Vec4f{1.0f, 1.0f, 1.0f, 1.0f};
            }
            const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(r, true, false, false);
            const u32 mask = (r.framebuffer.output_merger.depth_color_mask >> 8) & 0xFu;
            const MetalUberFSUniforms uber_uni = BuildUberFSUniforms(r, mask, true, false);
            BindEdgeCommonFragmentResources(enc, fs_u, fs_dyn, &uber_uni, dummy, nil);
        };

        auto draw_and_read = [&](const Metal::PreparedPipeline& prep, id<MTLTexture> target,
                                 const Pica::RegsInternal& r) {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = target;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 0.5);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            Metal::RenderPassKey rpk{};
            rpk.color.texture = (__bridge const void*)target;

            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rpk, rp, false);
            REQUIRE(enc != nil);
            Metal::DynamicState dyn{};
            dyn.blend_color = r.framebuffer.output_merger.blend_const.raw;
            bool used_uber = false;
            REQUIRE(cache.BindPreparedPipeline((__bridge void*)enc, prep, pi, dyn, r, false,
                                               false, true, &used_uber,
                                               &scheduler.GetRenderEncoderState()));
            CHECK(used_uber);
            [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kDim),
                                         static_cast<double>(kDim), 0.0, 1.0}];
            [enc setScissorRect:MTLScissorRect{0, 0, kDim, kDim}];
            [enc setVertexBuffer:vbuf offset:0 atIndex:0];
            [enc setVertexBuffer:fixed_buf offset:0 atIndex:1];
            [enc setVertexBuffer:vsubuf offset:0 atIndex:16];
            [enc setVertexBuffer:pica_u_buf offset:0 atIndex:17];
            bind_fragment_uniforms(enc, r);
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            scheduler.EndEncoding();
            scheduler.Finish();

            std::vector<u8> px(kDim * kDim * 4);
            [target getBytes:px.data()
                 bytesPerRow:kDim * 4
                  fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                 mipmapLevel:0];
            return px;
        };

        auto draw_fast_blend_ref = [&](id<MTLTexture> target, const Pica::RegsInternal& r) {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = target;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.2, 0.4, 0.6, 0.5);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            Metal::RenderPassKey rpk{};
            rpk.color.texture = (__bridge const void*)target;

            id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(rpk, rp, false);
            REQUIRE(enc != nil);
            [enc setRenderPipelineState:ref_blend_pso];
            [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kDim),
                                         static_cast<double>(kDim), 0.0, 1.0}];
            [enc setScissorRect:MTLScissorRect{0, 0, kDim, kDim}];
            [enc setVertexBytes:verts.data() length:sizeof(verts) atIndex:0];
            bind_fragment_uniforms(enc, r);
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
            scheduler.EndEncoding();
            scheduler.Finish();

            std::vector<u8> px(kDim * kDim * 4);
            [target getBytes:px.data()
                 bytesPerRow:kDim * 4
                  fromRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                 mipmapLevel:0];
            return px;
        };

        id<MTLTexture> rt_fb = [device.GetDevice() newTextureWithDescriptor:rt_desc];
        id<MTLTexture> rt_hw = [device.GetDevice() newTextureWithDescriptor:rt_desc];
        const auto m_before = cache.GetCompileMetrics();
        const auto px_fb = draw_fast_blend_ref(rt_fb, regs_x);
        const auto px_hw = draw_and_read(prep_hw, rt_hw, regs_x);
        const auto m_after_hw = cache.GetCompileMetrics();

        CHECK(m_after_hw.uber_fast_hw_blend_draws == m_before.uber_fast_hw_blend_draws + 1);
        CHECK(m_after_hw.uber_fast_blend_draws == m_before.uber_fast_blend_draws);
        CHECK(m_after_hw.hw_uber_bridge_draws == m_before.hw_uber_bridge_draws + 1);

        std::size_t mismatches = 0;
        std::size_t first_mismatch = 0;
        for (std::size_t i = 0; i < px_fb.size(); i += 4) {
            if (px_fb[i] != px_hw[i] || px_fb[i + 1] != px_hw[i + 1] ||
                px_fb[i + 2] != px_hw[i + 2] || px_fb[i + 3] != px_hw[i + 3]) {
                if (mismatches == 0) {
                    first_mismatch = i;
                }
                ++mismatches;
            }
        }
        INFO("mismatches=" << mismatches << " first_px=" << first_mismatch / 4
                           << " fb=[" << int(px_fb[first_mismatch]) << ","
                           << int(px_fb[first_mismatch + 1]) << ","
                           << int(px_fb[first_mismatch + 2]) << ","
                           << int(px_fb[first_mismatch + 3]) << "] hw=["
                           << int(px_hw[first_mismatch]) << ","
                           << int(px_hw[first_mismatch + 1]) << ","
                           << int(px_hw[first_mismatch + 2]) << ","
                           << int(px_hw[first_mismatch + 3]) << "]");
        CHECK(mismatches == 0);
        const std::size_t mid_off = (kDim / 2 * kDim + kDim / 2) * 4;
        CHECK(px_hw[mid_off + 3] == (additive ? 128 : 153));
        CHECK(px_hw[mid_off] != 51);
    }
}

TEST_CASE("Metal Bridge Min/Max with non-One factors stays on FB-fetch fast_blend",
          "[video_core][metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using FogMode = Pica::TexturingRegs::FogMode;
    using TevSource = Pica::TexturingRegs::TevStageConfig::Source;
    using TevOp = Pica::TexturingRegs::TevStageConfig::Operation;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SKIP("Apple Silicon Metal device with Framebuffer Fetch required for Bridge blend test");
    }

    EdgeCaseSettingsGuard guard;
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.metal_async_shader_compilation.SetValue(true);
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.antialiasing.SetValue(Settings::AntiAliasingMethod::None);

    PipelineCacheTestFixture fixture(device);
    Pica::RegsInternal regs = fixture.regs;
    regs.lighting.disable.Assign(1);
    regs.framebuffer.framebuffer.color_format.Assign(Pica::FramebufferRegs::ColorFormat::RGBA8);
    regs.framebuffer.framebuffer.allow_color_write.Assign(1);
    regs.framebuffer.output_merger.red_enable.Assign(1);
    regs.framebuffer.output_merger.green_enable.Assign(1);
    regs.framebuffer.output_merger.blue_enable.Assign(1);
    regs.framebuffer.output_merger.alpha_enable.Assign(1);
    regs.framebuffer.output_merger.depth_test_enable.Assign(0);
    regs.framebuffer.output_merger.depth_write_enable.Assign(0);
    regs.framebuffer.output_merger.alpha_test.enable.Assign(0);
    regs.framebuffer.output_merger.logic_op.Assign(LogicOp::Copy);
    regs.framebuffer.output_merger.alphablend_enable.Assign(1);
    regs.texturing.fog_mode.Assign(FogMode::None);
    for (auto* st : {&regs.texturing.tev_stage1, &regs.texturing.tev_stage2,
                     &regs.texturing.tev_stage3, &regs.texturing.tev_stage4,
                     &regs.texturing.tev_stage5}) {
        st->color_source1.Assign(TevSource::Previous);
        st->alpha_source1.Assign(TevSource::Previous);
    }
    auto& ab = regs.framebuffer.output_merger.alpha_blending;
    ab.blend_equation_rgb.Assign(BlendEquation::Min);
    ab.factor_source_rgb.Assign(BlendFactor::SourceAlpha);
    ab.factor_dest_rgb.Assign(BlendFactor::One);
    ab.blend_equation_a.Assign(BlendEquation::Add);
    ab.factor_source_a.Assign(BlendFactor::SourceAlpha);
    ab.factor_dest_a.Assign(BlendFactor::OneMinusSourceAlpha);

    Metal::Scheduler scheduler{device};
    Metal::PipelineCache cache{device, scheduler};
    cache.WaitForAsyncWorkers();

    Metal::PipelineInfo pi = fixture.MakePipelineInfo(false);
    pi.blending.alphablend_enable = 1;
    pi.blending.logic_op = LogicOp::Copy;
    pi.blending.color_blend_eq = BlendEquation::Min;
    pi.blending.src_color_blend_factor = BlendFactor::SourceAlpha;
    pi.blending.dst_color_blend_factor = BlendFactor::One;
    pi.blending.alpha_blend_eq = BlendEquation::Add;
    pi.blending.src_alpha_blend_factor = BlendFactor::SourceAlpha;
    pi.blending.dst_alpha_blend_factor = BlendFactor::OneMinusSourceAlpha;
    pi.blending.color_write_mask = 0xFu;
    pi.blending.shader_blend_or_logic_op = cache.NeedsShaderBlendOrLogicOp(regs) ? u8{1} : u8{0};
    CHECK(pi.blending.shader_blend_or_logic_op);
    CHECK(Metal::ComputeUberFastMode(regs, pi) == 1);

    cache.UseProgrammableVertexShader(regs, fixture.setup, fixture.layout);
    cache.UseFragmentShader(regs, true, false);
    const Metal::PreparedPipeline prep_fb = cache.PrepareAcceleratedPipeline(pi, regs, true);
    REQUIRE(prep_fb.ready);
    CHECK(prep_fb.used_uber_vs);
    CHECK_FALSE(prep_fb.used_hw_blend);

    cache.WaitForAsyncWorkers();

    Pica::RegsInternal regs_seed = regs;
    regs_seed.texturing.tev_stage1.color_source1.Assign(TevSource::Previous);
    regs_seed.texturing.tev_stage1.color_source2.Assign(TevSource::Constant);
    regs_seed.texturing.tev_stage1.color_op.Assign(TevOp::Add);
    regs_seed.texturing.tev_stage1.alpha_source1.Assign(TevSource::Previous);
    REQUIRE(cache.CanUseUberFragmentShader(regs_seed, true, false));
    REQUIRE(cache.UseProgrammableVertexShader(regs_seed, fixture.setup, fixture.layout));
    cache.UseFragmentShader(regs_seed, true, false);
    const Metal::PreparedPipeline prep_seed =
        cache.PrepareAcceleratedPipeline(pi, regs_seed, true);
    REQUIRE(prep_seed.ready);
    CHECK(prep_seed.used_uber_vs);
    CHECK_FALSE(prep_seed.used_hw_blend);
    cache.WaitForAsyncWorkers();

    Pica::RegsInternal regs_distinct = regs_seed;
    regs_distinct.texturing.tev_stage2.color_source1.Assign(TevSource::Previous);
    regs_distinct.texturing.tev_stage2.color_source2.Assign(TevSource::Constant);
    regs_distinct.texturing.tev_stage2.color_op.Assign(TevOp::Add);
    regs_distinct.texturing.tev_stage2.alpha_source1.Assign(TevSource::Previous);
    REQUIRE(cache.CanUseUberFragmentShader(regs_distinct, true, false));
    REQUIRE(cache.UseProgrammableVertexShader(regs_distinct, fixture.setup, fixture.layout));
    cache.UseFragmentShader(regs_distinct, true, false);
    const Metal::PreparedPipeline prep_fb_bridge =
        cache.PrepareAcceleratedPipeline(pi, regs_distinct, true);
    REQUIRE(prep_fb_bridge.ready);
    CHECK(prep_fb_bridge.used_uber_bridge);
    CHECK_FALSE(prep_fb_bridge.used_hw_blend);
    CHECK_FALSE(prep_fb_bridge.used_uber_vs);
    CHECK(prep_fb_bridge.uber_fast_mode == 1);
}

TEST_CASE("Metal fast prewarm covers mode 2 and 3 for both write masks without duplicates",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};
    Metal::PipelineCache cache{device, scheduler};
    const auto coverage = cache.GetUberFastPrewarmCoverage(1);
    REQUIRE_FALSE(coverage.empty());

    constexpr u32 kRgba8 = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
    constexpr u32 kD32S8 = static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8);
    auto is_core_target = [&](const Metal::UberFastPrewarmCoverage& c) {
        return c.is_core && c.color_pixel_format == kRgba8 &&
               c.depth_pixel_format == kD32S8 && c.use_hw_depth == 1 && c.sample_count == 1;
    };

    std::array<std::array<bool, 4>, 3> core_hits{};
    std::array<bool, 3> kind_present{};
    for (const auto& c : coverage) {
        if (c.kind < kind_present.size()) {
            kind_present[c.kind] = true;
        }
        if (!is_core_target(c)) {
            continue;
        }
        const int mode_idx = c.uber_fast_mode == 2 ? 0 : (c.uber_fast_mode == 3 ? 1 : -1);
        const int mask_idx = c.color_write_mask == 0xFu ? 0
                              : c.color_write_mask == 0x7u ? 1
                                                            : -1;
        if (mode_idx < 0 || mask_idx < 0 || c.kind >= core_hits.size()) {
            continue;
        }
        core_hits[c.kind][static_cast<std::size_t>(mode_idx * 2 + mask_idx)] = true;
    }
    CHECK(kind_present[0]);
    for (std::size_t kind = 0; kind < core_hits.size(); ++kind) {
        if (!kind_present[kind]) {
            continue;
        }
        for (const bool hit : core_hits[kind]) {
            CHECK(hit);
        }
    }

    // Every task (including all kinds) must be unique, with no core/background overlap.
    for (std::size_t i = 0; i < coverage.size(); ++i) {
        for (std::size_t j = i + 1; j < coverage.size(); ++j) {
            const auto& a = coverage[i];
            const auto& b = coverage[j];
            const bool same = a.color_pixel_format == b.color_pixel_format &&
                              a.depth_pixel_format == b.depth_pixel_format &&
                              a.sample_count == b.sample_count &&
                              a.use_hw_depth == b.use_hw_depth &&
                              a.uber_fast_mode == b.uber_fast_mode &&
                              a.color_write_mask == b.color_write_mask && a.kind == b.kind;
            CHECK_FALSE(same);
        }
    }

    std::size_t core_count = 0;
    std::size_t bg_count = 0;
    for (const auto& c : coverage) {
        (c.is_core ? core_count : bg_count)++;
    }
    // 5 add() slots in core, 15 in background; each adds FS + available VS variants.
    CHECK(core_count % 5 == 0);
    CHECK(bg_count % 15 == 0);
}

TEST_CASE("Metal Phase 1 MTLResidencySet tracks buffers and defers removals safely",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    if (!device.SupportsResidencySets()) {
        SKIP("MTLResidencySet not supported on this OS/device");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};
    // Trigger one command buffer commit so batched residency additions are committed before check.
    REQUIRE(scheduler.GetBlitEncoder() != nil);
    scheduler.Flush(true);

    const auto m_init = device.GetResidencyMetrics();
    CHECK(m_init.adds >= 3);
    CHECK(m_init.commits >= 1);
    CHECK(m_init.allocation_count >= 3);

    @autoreleasepool {
        id<MTLBuffer> buf =
            [device.GetDevice() newBufferWithLength:64 * 1024
                                            options:MTLResourceStorageModeShared];
        REQUIRE(buf != nil);
        device.AddResidencyAllocation(buf);
        // Duplicate add must be deduplicated cleanly.
        device.AddResidencyAllocation(buf);
        scheduler.Flush(false);
        const auto m_added = device.GetResidencyMetrics();
        CHECK(m_added.adds == m_init.adds + 1);
        CHECK(m_added.allocation_count == m_init.allocation_count + 1);

        // Deferred removal must keep allocation resident until completed_tick catches up.
        const u64 retire_tick = scheduler.CurrentTick() + 1;
        device.RemoveResidencyAllocation(buf, retire_tick);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        CHECK(device.GetResidencyMetrics().removes == m_added.removes);

        // Submit two ticks to push completed_tick past retire_tick cleanly.
        id<MTLBlitCommandEncoder> enc1 = scheduler.GetBlitEncoder();
        REQUIRE(enc1 != nil);
        [enc1 fillBuffer:buf range:NSMakeRange(0, 64) value:0x5A];
        scheduler.Flush(true);
        id<MTLBlitCommandEncoder> enc2 = scheduler.GetBlitEncoder();
        REQUIRE(enc2 != nil);
        [enc2 fillBuffer:buf range:NSMakeRange(0, 64) value:0xA5];
        scheduler.Flush(true);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        const auto m_removed = device.GetResidencyMetrics();
        CHECK(m_removed.removes == m_added.removes + 1);
        CHECK(m_removed.allocation_count == m_init.allocation_count);

        // Memoryless textures must never be added to the residency set.
        if (device.SupportsMemoryless()) {
            MTLTextureDescriptor* ml_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:32
                                                                  height:32
                                                               mipmapped:NO];
            ml_desc.storageMode = MTLStorageModeMemoryless;
            ml_desc.usage = MTLTextureUsageRenderTarget;
            id<MTLTexture> ml_tex = [device.GetDevice() newTextureWithDescriptor:ml_desc];
            REQUIRE(ml_tex != nil);
            device.AddResidencyAllocation(ml_tex);
            CHECK(device.GetResidencyMetrics().adds == m_removed.adds);
        }
    }
}

TEST_CASE("Metal Phase 1 MTLHeap texture pool handles RT, D24S8 views, oversized fallback, and retirement",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    auto make_params = [](VideoCore::PixelFormat fmt, u32 w, u32 h, u32 scale = 1, u8 samples = 1) {
        VideoCore::SurfaceParams p{};
        p.addr = Memory::VRAM_PADDR;
        p.width = w;
        p.height = h;
        p.stride = w;
        p.levels = 1;
        p.res_scale = scale;
        p.sample_count = samples;
        p.is_tiled = false;
        p.texture_type = VideoCore::TextureType::Texture2D;
        p.pixel_format = fmt;
        p.type = VideoCore::GetFormatType(fmt);
        p.UpdateParams();
        return p;
    };

    const auto m0 = runtime.GetRuntimeMetrics();
    {
        Metal::Surface c1{runtime, make_params(VideoCore::PixelFormat::RGBA8, 256, 256)};
        Metal::Surface c2{runtime, make_params(VideoCore::PixelFormat::RGB565, 256, 256)};
        Metal::Surface ds{runtime, make_params(VideoCore::PixelFormat::D24S8, 256, 256)};
        REQUIRE(c1.Handle(0) != nil);
        REQUIRE(c2.Handle(0) != nil);
        REQUIRE(ds.Handle(0) != nil);
        CHECK(c1.Handle(0).heap != nil);
        CHECK(c2.Handle(0).heap != nil);
        CHECK(ds.Handle(0).heap != nil);
        CHECK(ds.StencilView(0) != nil);

        const auto m1 = runtime.GetRuntimeMetrics();
        CHECK(m1.heap_texture_allocs >= m0.heap_texture_allocs + 3);
        CHECK(m1.heap_count >= 1);
        CHECK(m1.heap_allocated_bytes >= m1.heap_used_bytes);
        CHECK(m1.heap_used_bytes > 0);

        // Oversized (> 8 MiB) texture must fall back cleanly to standalone + residency set.
        const auto m_pre_big = runtime.GetRuntimeMetrics();
        Metal::Surface big{runtime, make_params(VideoCore::PixelFormat::RGBA8, 2048, 2048)};
        REQUIRE(big.Handle(0) != nil);
        CHECK(big.Handle(0).heap == nil);
        CHECK(runtime.GetRuntimeMetrics().standalone_texture_allocs ==
              m_pre_big.standalone_texture_allocs + 1);
    }

    // Exercise multi-heap growth and surplus empty heap retirement cleanly.
    {
        std::vector<Metal::Surface> batch;
        batch.reserve(10);
        for (int i = 0; i < 10; ++i) {
            // 1024x1024 RGBA8 = 4 MiB each -> spills across multiple heaps.
            batch.emplace_back(runtime, make_params(VideoCore::PixelFormat::RGBA8, 1024, 1024));
        }
        CHECK(runtime.GetRuntimeMetrics().heap_count >= 2);
        batch.clear();
        scheduler.Flush(true);

        // Next allocation should retire surplus empty heaps (leaving at most 1 spare chunk).
        Metal::Surface after{runtime, make_params(VideoCore::PixelFormat::RGBA8, 64, 64)};
        REQUIRE(after.Handle(0) != nil);
        CHECK(runtime.GetRuntimeMetrics().heap_count <= 2);
    }
}

TEST_CASE("Metal Phase 1 memoryless MSAA color/depth inline resolve, seeding, and D24S8 parity",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    if (!device.SupportsMemoryless() || !device.SupportsSampleCount(4)) {
        SKIP("Memoryless 4x MSAA not supported on this device");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    auto make_params = [](VideoCore::PixelFormat fmt, u32 w, u32 h, u32 scale = 1, u8 samples = 4) {
        VideoCore::SurfaceParams p{};
        p.addr = Memory::VRAM_PADDR;
        p.width = w;
        p.height = h;
        p.stride = w;
        p.levels = 1;
        p.res_scale = scale;
        p.sample_count = samples;
        p.is_tiled = false;
        p.texture_type = VideoCore::TextureType::Texture2D;
        p.pixel_format = fmt;
        p.type = VideoCore::GetFormatType(fmt);
        p.UpdateParams();
        return p;
    };

    constexpr u32 kW = 64;
    constexpr u32 kH = 64;
    constexpr u32 kScale = 2;
    const u32 kSW = kW * kScale;
    const u32 kSH = kH * kScale;

    auto read_rgba8_scaled = [&](Metal::Surface& surf) {
        const u32 byte_size = kSW * kSH * 4;
        id<MTLBuffer> buf =
            [device.GetDevice() newBufferWithLength:byte_size options:MTLResourceStorageModeShared];
        runtime.ResolveTexture(surf, 0, 0);
        id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
        REQUIRE(blit != nil);
        [blit copyFromTexture:surf.Handle(1)
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(kSW, kSH, 1)
                            toBuffer:buf
                   destinationOffset:0
              destinationBytesPerRow:kSW * 4
            destinationBytesPerImage:byte_size];
        scheduler.Finish();
        std::vector<u8> out(byte_size);
        std::memcpy(out.data(), [buf contents], byte_size);
        return out;
    };

    // 1. Color MSAA must be memoryless with 0 DRAM bytes.
    Metal::Surface color{runtime, make_params(VideoCore::PixelFormat::RGBA8, kW, kH, kScale, 4)};
    REQUIRE(color.IsMSAAMemoryless());
    REQUIRE(color.Handle(3) != nil);
    CHECK(color.Handle(3).storageMode == MTLStorageModeMemoryless);
    CHECK(color.Handle(3).allocatedSize == 0);
    CHECK(color.Handle(3).heap == nil);
    CHECK(color.Handle(3).usage == MTLTextureUsageRenderTarget);

    // Full clear into memoryless MSAA requires zero seed passes and zero legacy resolves.
    const auto m_before_clear = runtime.GetRuntimeMetrics();
    runtime.ClearTexture(color, VideoCore::TextureClear{
                                    .texture_level = 0,
                                    .texture_layer = 0,
                                    .texture_rect = {0, kSH, kSW, 0},
                                    .value = {.color = {1.0f, 0.0f, 0.0f, 1.0f}},
                                });
    const auto red_pixels = read_rgba8_scaled(color);
    const auto m_after_full = runtime.GetRuntimeMetrics();
    CHECK(m_after_full.msaa_seed_passes == m_before_clear.msaa_seed_passes);
    CHECK(m_after_full.msaa_inline_resolves >= m_before_clear.msaa_inline_resolves + 1);
    CHECK(m_after_full.msaa_legacy_resolves == 0);
    CHECK(red_pixels[0] == 255);
    CHECK(red_pixels[1] == 0);
    CHECK(red_pixels[2] == 0);
    CHECK(red_pixels[3] == 255);

    // Partial clear on a new pass must seed previous red contents and preserve them outside rect.
    runtime.ClearTexture(color, VideoCore::TextureClear{
                                    .texture_level = 0,
                                    .texture_layer = 0,
                                    .texture_rect = {0, kSH / 2, kSW / 2, 0},
                                    .value = {.color = {0.0f, 0.0f, 1.0f, 1.0f}},
                                });
    const auto split_pixels = read_rgba8_scaled(color);
    CHECK(runtime.GetRuntimeMetrics().msaa_seed_passes == m_after_full.msaa_seed_passes + 1);
    const std::size_t inside_idx = (10u * kSW + 10u) * 4u;
    const std::size_t outside_idx = ((kSH - 10u) * kSW + (kSW - 10u)) * 4u;
    CHECK(split_pixels[inside_idx + 0] == 0);
    CHECK(split_pixels[inside_idx + 1] == 0);
    CHECK(split_pixels[inside_idx + 2] == 255);
    CHECK(split_pixels[outside_idx + 0] == 255);
    CHECK(split_pixels[outside_idx + 1] == 0);
    CHECK(split_pixels[outside_idx + 2] == 0);

    // Memoryless MSAA Reinterpret copy must succeed without touching Handle(3) (uses a non-converting
    // packed 16-bit format matching TextureRuntime::Reinterpret's fast path).
    Metal::Surface ms_src16{runtime,
                            make_params(VideoCore::PixelFormat::RGB565, kW, kH, kScale, 4)};
    Metal::Surface ms_dst16{runtime,
                            make_params(VideoCore::PixelFormat::RGB565, kW, kH, kScale, 4)};
    REQUIRE(ms_src16.IsMSAAMemoryless());
    REQUIRE(ms_dst16.IsMSAAMemoryless());
    runtime.ClearTexture(ms_src16, VideoCore::TextureClear{
                                       .texture_level = 0,
                                       .texture_layer = 0,
                                       .texture_rect = {0, kSH, kSW, 0},
                                       .value = {.color = {1.0f, 0.5f, 0.0f, 1.0f}},
                                   });
    const bool reinterpreted = runtime.Reinterpret(ms_src16, ms_dst16,
                                                   VideoCore::TextureCopy{
                                                       .src_level = 0,
                                                       .dst_level = 0,
                                                       .src_layer = 0,
                                                       .dst_layer = 0,
                                                       .src_offset = {0, 0},
                                                       .dst_offset = {0, 0},
                                                       .extent = {kSW, kSH},
                                                   });
    CHECK(reinterpreted);
    const u32 rgb565_bytes = kSW * kSH * sizeof(u16);
    id<MTLBuffer> src16_buf =
        [device.GetDevice() newBufferWithLength:rgb565_bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> dst16_buf =
        [device.GetDevice() newBufferWithLength:rgb565_bytes options:MTLResourceStorageModeShared];
    runtime.ResolveTexture(ms_src16, 0, 0);
    runtime.ResolveTexture(ms_dst16, 0, 0);
    if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
        [blit copyFromTexture:ms_src16.Handle(1)
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(kSW, kSH, 1)
                            toBuffer:src16_buf
                   destinationOffset:0
              destinationBytesPerRow:kSW * sizeof(u16)
            destinationBytesPerImage:rgb565_bytes];
        [blit copyFromTexture:ms_dst16.Handle(1)
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(kSW, kSH, 1)
                            toBuffer:dst16_buf
                   destinationOffset:0
              destinationBytesPerRow:kSW * sizeof(u16)
            destinationBytesPerImage:rgb565_bytes];
    }
    scheduler.Finish();
    CHECK(std::memcmp([src16_buf contents], [dst16_buf contents], rgb565_bytes) == 0);

    // 2. Depth-only MSAA must also be memoryless and preserve outside rect across split passes.
    Metal::Surface depth{runtime, make_params(VideoCore::PixelFormat::D24, kW, kH, 1, 4)};
    REQUIRE(depth.IsMSAAMemoryless());
    CHECK(depth.Handle(3).storageMode == MTLStorageModeMemoryless);
    CHECK(depth.Handle(3).allocatedSize == 0);
    runtime.ClearTexture(depth, VideoCore::TextureClear{
                                    .texture_level = 0,
                                    .texture_layer = 0,
                                    .texture_rect = {0, kH, kW, 0},
                                    .value = {.depth = 0.25f},
                                });
    runtime.ResolveTexture(depth, 0, 0);
    runtime.ClearTexture(depth, VideoCore::TextureClear{
                                    .texture_level = 0,
                                    .texture_layer = 0,
                                    .texture_rect = {0, kH / 2, kW / 2, 0},
                                    .value = {.depth = 0.75f},
                                });
    runtime.ResolveTexture(depth, 0, 0);
    const u32 depth_bytes = kW * kH * sizeof(f32);
    id<MTLBuffer> depth_buf =
        [device.GetDevice() newBufferWithLength:depth_bytes options:MTLResourceStorageModeShared];
    if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
        [blit copyFromTexture:depth.Handle(1)
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(kW, kH, 1)
                            toBuffer:depth_buf
                   destinationOffset:0
              destinationBytesPerRow:kW * sizeof(f32)
            destinationBytesPerImage:depth_bytes];
    }
    scheduler.Finish();
    const auto* depth_vals = static_cast<const f32*>([depth_buf contents]);
    CHECK(std::abs(depth_vals[10u * kW + 10u] - 0.75f) < 0.01f);
    CHECK(std::abs(depth_vals[(kH - 10u) * kW + (kW - 10u)] - 0.25f) < 0.01f);

    // 3. Combined color + depth memoryless seed pass (exercises disable_color_write + depth_noop).
    @autoreleasepool {
        Metal::Surface c1x{runtime, make_params(VideoCore::PixelFormat::RGBA8, kW, kH, 1, 4)};
        runtime.ClearTexture(c1x, VideoCore::TextureClear{
                                      .texture_level = 0,
                                      .texture_layer = 0,
                                      .texture_rect = {0, kH, kW, 0},
                                      .value = {.color = {0.0f, 1.0f, 0.0f, 1.0f}},
                                  });
        scheduler.EndEncoding();

        MTLRenderPassDescriptor* crp = [MTLRenderPassDescriptor renderPassDescriptor];
        crp.colorAttachments[0].texture = c1x.Handle(3);
        crp.colorAttachments[0].resolveTexture = c1x.Handle(1);
        crp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        crp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
        crp.depthAttachment.texture = depth.Handle(3);
        crp.depthAttachment.resolveTexture = depth.Handle(1);
        crp.depthAttachment.depthResolveFilter = MTLMultisampleDepthResolveFilterSample0;
        crp.depthAttachment.loadAction = MTLLoadActionDontCare;
        crp.depthAttachment.storeAction = MTLStoreActionMultisampleResolve;
        Metal::RenderPassKey crp_key{};
        crp_key.color = {.texture = (__bridge const void*)c1x.Handle(3),
                         .resolve_texture = (__bridge const void*)c1x.Handle(1)};
        crp_key.depth = {.texture = (__bridge const void*)depth.Handle(3),
                         .resolve_texture = (__bridge const void*)depth.Handle(1)};
        id<MTLRenderCommandEncoder> cenc = scheduler.BeginRenderPass(crp_key, crp, false);
        REQUIRE(cenc != nil);
        CHECK(runtime.GetBlitHelper().SeedAttachmentFromResolved(
            cenc, c1x.Handle(1), 0, false, c1x.Handle(3).pixelFormat, depth.Handle(3).pixelFormat,
            MTLPixelFormatInvalid, 4, kW, kH));
        CHECK(runtime.GetBlitHelper().SeedAttachmentFromResolved(
            cenc, depth.Handle(1), 0, true, c1x.Handle(3).pixelFormat, depth.Handle(3).pixelFormat,
            MTLPixelFormatInvalid, 4, kW, kH));
        scheduler.EndEncoding();

        const u32 c1x_bytes = kW * kH * 4;
        id<MTLBuffer> c1x_buf =
            [device.GetDevice() newBufferWithLength:c1x_bytes options:MTLResourceStorageModeShared];
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:c1x.Handle(1)
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kW, kH, 1)
                                toBuffer:c1x_buf
                       destinationOffset:0
                  destinationBytesPerRow:kW * 4
                destinationBytesPerImage:c1x_bytes];
            [blit copyFromTexture:depth.Handle(1)
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kW, kH, 1)
                                toBuffer:depth_buf
                       destinationOffset:0
                  destinationBytesPerRow:kW * sizeof(f32)
                destinationBytesPerImage:depth_bytes];
        }
        scheduler.Finish();
        const auto* c1x_px = static_cast<const u8*>([c1x_buf contents]);
        CHECK(c1x_px[0] == 0);
        CHECK(c1x_px[1] == 255);
        CHECK(c1x_px[2] == 0);
        CHECK(std::abs(depth_vals[10u * kW + 10u] - 0.75f) < 0.01f);
        CHECK(std::abs(depth_vals[(kH - 10u) * kW + (kW - 10u)] - 0.25f) < 0.01f);
    }

    // 4. D24S8 MSAA must remain heap-backed private so StencilView(3) keeps working.
    Metal::Surface d24s8{runtime, make_params(VideoCore::PixelFormat::D24S8, kW, kH, 1, 4)};
    CHECK_FALSE(d24s8.IsMSAAMemoryless());
    REQUIRE(d24s8.Handle(3) != nil);
    CHECK(d24s8.Handle(3).storageMode == MTLStorageModePrivate);
    CHECK(d24s8.Handle(3).heap != nil);
    CHECK(d24s8.StencilView(3) != nil);
    runtime.ClearTexture(d24s8, VideoCore::TextureClear{
                                    .texture_level = 0,
                                    .texture_layer = 0,
                                    .texture_rect = {0, kH, kW, 0},
                                    .value = {.depth = 0.5f, .stencil = 0x3C},
                                });
    runtime.ResolveTexture(d24s8, 0, 0);
    scheduler.Finish();
}

TEST_CASE("Metal Phase 2 GPU texture decode matches CPU DecodeTexture bit-for-bit",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    constexpr u32 kW = 32;
    constexpr u32 kH = 16;

    auto make_params = [](VideoCore::PixelFormat fmt, u32 w, u32 h, bool tiled, u32 levels = 1,
                          u32 scale = 1,
                          VideoCore::TextureType tex_type = VideoCore::TextureType::Texture2D) {
        VideoCore::SurfaceParams p{};
        p.addr = Memory::VRAM_PADDR;
        p.width = w;
        p.height = h;
        p.stride = w;
        p.levels = levels;
        p.res_scale = scale;
        p.sample_count = 1;
        p.is_tiled = tiled;
        p.texture_type = tex_type;
        p.pixel_format = fmt;
        p.type = VideoCore::GetFormatType(fmt);
        p.UpdateParams();
        return p;
    };

    auto fill_pseudo_random = [](std::vector<u8>& buf, u32 seed) {
        u32 state = seed;
        for (u8& b : buf) {
            state = state * 1664525u + 1013904223u;
            b = static_cast<u8>((state >> 24) & 0xFFu);
        }
    };

    auto read_tex_bytes = [&](id<MTLTexture> tex, u32 w, u32 h, u32 bpp, u32 level = 0) {
        const u32 bytes = w * h * bpp;
        id<MTLBuffer> buf =
            [device.GetDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:tex
                             sourceSlice:0
                             sourceLevel:level
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(w, h, 1)
                                toBuffer:buf
                       destinationOffset:0
                  destinationBytesPerRow:w * bpp
                destinationBytesPerImage:bytes];
        }
        scheduler.Finish();
        std::vector<u8> out(bytes);
        std::memcpy(out.data(), [buf contents], bytes);
        return out;
    };

    // 1. All 9 RGBA8-backed formats (tiled) + linear RGBA8/RGB8 must match bit-for-bit.
    const std::array<std::pair<VideoCore::PixelFormat, bool>, 11> rgba_cases{{
        {VideoCore::PixelFormat::RGBA8, true},
        {VideoCore::PixelFormat::RGBA8, false},
        {VideoCore::PixelFormat::RGB8, true},
        {VideoCore::PixelFormat::RGB8, false},
        {VideoCore::PixelFormat::IA8, true},
        {VideoCore::PixelFormat::RG8, true},
        {VideoCore::PixelFormat::I8, true},
        {VideoCore::PixelFormat::A8, true},
        {VideoCore::PixelFormat::IA4, true},
        {VideoCore::PixelFormat::I4, true},
        {VideoCore::PixelFormat::A4, true},
    }};
    for (std::size_t idx = 0; idx < rgba_cases.size(); ++idx) {
        const auto [fmt, tiled] = rgba_cases[idx];
        const auto params = make_params(fmt, kW, kH, tiled);
        const u32 raw_bytes = static_cast<u32>((u64{kW} * kH * VideoCore::GetFormatBpp(fmt)) / 8);
        std::vector<u8> raw(raw_bytes);
        fill_pseudo_random(raw, 0x1000u + static_cast<u32>(idx) * 97u);

        std::vector<u8> expected(kW * kH * 4);
        VideoCore::DecodeTexture(params, params.addr, params.addr + raw_bytes, raw, expected,
                                 runtime.NeedsConversion(Metal::Surface{runtime, params}));

        Metal::Surface surf{runtime, params};
        const auto m_before = runtime.GetRuntimeMetrics();
        REQUIRE(runtime.TryUploadRawSurface(surf, params, raw, {0, kH, kW, 0}, 0));
        CHECK(runtime.GetRuntimeMetrics().gpu_tex_decodes == m_before.gpu_tex_decodes + 1);
        const auto actual = read_tex_bytes(surf.Handle(0), kW, kH, 4);
        if (std::memcmp(actual.data(), expected.data(), expected.size()) != 0) {
            for (std::size_t i = 0; i < expected.size(); ++i) {
                if (actual[i] != expected[i]) {
                    const u32 px = static_cast<u32>(i / 4u);
                    INFO("first diff at byte " << i << " (x=" << (px % kW) << ", y=" << (px / kW)
                                               << ", ch=" << (i % 4u) << "): actual="
                                               << int(actual[i]) << " expected="
                                               << int(expected[i]));
                    break;
                }
            }
        }
        CHECK(std::memcmp(actual.data(), expected.data(), expected.size()) == 0);
    }

    // 2. Native packed 16-bit color + D16 unswizzle must match bit-for-bit.
    for (const auto fmt : {VideoCore::PixelFormat::RGB565, VideoCore::PixelFormat::RGB5A1,
                           VideoCore::PixelFormat::RGBA4, VideoCore::PixelFormat::D16}) {
        const auto params = make_params(fmt, kW, kH, true);
        const u32 raw_bytes = kW * kH * 2;
        std::vector<u8> raw(raw_bytes);
        fill_pseudo_random(raw, 0x2000u + static_cast<u32>(fmt) * 53u);

        std::vector<u8> expected(raw_bytes);
        VideoCore::DecodeTexture(params, params.addr, params.addr + raw_bytes, raw, expected,
                                 false);

        Metal::Surface surf{runtime, params};
        REQUIRE(runtime.TryUploadRawSurface(surf, params, raw, {0, kH, kW, 0}, 0));
        const auto actual = read_tex_bytes(surf.Handle(0), kW, kH, 2);
        CHECK(std::memcmp(actual.data(), expected.data(), expected.size()) == 0);
    }

    // 3. D24 tiled & D24S8 tiled + legacy decoded GPU unpack must match depth + stencil exactly.
    {
        const auto d24_params = make_params(VideoCore::PixelFormat::D24, kW, kH, true);
        const u32 raw_bytes = kW * kH * 3;
        std::vector<u8> raw(raw_bytes);
        fill_pseudo_random(raw, 0x3001u);
        std::vector<u8> expected(kW * kH * 4);
        VideoCore::DecodeTexture(d24_params, d24_params.addr, d24_params.addr + raw_bytes, raw,
                                 expected, true);
        Metal::Surface d24_surf{runtime, d24_params};
        REQUIRE(runtime.TryUploadRawSurface(d24_surf, d24_params, raw, {0, kH, kW, 0}, 0));
        const auto actual = read_tex_bytes(d24_surf.Handle(0), kW, kH, 4);
        CHECK(std::memcmp(actual.data(), expected.data(), expected.size()) == 0);
    }
    {
        const auto ds_params = make_params(VideoCore::PixelFormat::D24S8, kW, kH, true);
        const u32 raw_bytes = kW * kH * 4;
        std::vector<u8> raw(raw_bytes);
        fill_pseudo_random(raw, 0x3002u);
        std::vector<u8> decoded(raw_bytes);
        VideoCore::DecodeTexture(ds_params, ds_params.addr, ds_params.addr + raw_bytes, raw,
                                 decoded, false);

        auto verify_d24s8 = [&](Metal::Surface& ds_surf) {
            const u32 d_bytes = kW * kH * 4;
            const u32 s_bpr = Common::AlignUp(kW, 4u);
            const u32 s_bytes = s_bpr * kH;
            id<MTLBuffer> dbuf = [device.GetDevice() newBufferWithLength:d_bytes
                                                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> sbuf = [device.GetDevice() newBufferWithLength:s_bytes
                                                                 options:MTLResourceStorageModeShared];
            if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
                [blit copyFromTexture:ds_surf.Handle(0)
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(kW, kH, 1)
                                    toBuffer:dbuf
                           destinationOffset:0
                      destinationBytesPerRow:kW * 4
                    destinationBytesPerImage:d_bytes
                                     options:MTLBlitOptionDepthFromDepthStencil];
                [blit copyFromTexture:ds_surf.Handle(0)
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(kW, kH, 1)
                                    toBuffer:sbuf
                           destinationOffset:0
                      destinationBytesPerRow:s_bpr
                    destinationBytesPerImage:s_bytes
                                     options:MTLBlitOptionStencilFromDepthStencil];
            }
            scheduler.Finish();
            const auto* dec_u32 = reinterpret_cast<const u32*>(decoded.data());
            const auto* gpu_d = static_cast<const f32*>([dbuf contents]);
            const auto* gpu_s = static_cast<const u8*>([sbuf contents]);
            for (u32 y = 0; y < kH; ++y) {
                for (u32 x = 0; x < kW; ++x) {
                    const u32 packed = dec_u32[y * kW + x];
                    const f32 exp_d = static_cast<f32>(packed >> 8) / 16777215.0f;
                    const u8 exp_s = static_cast<u8>(packed & 0xFFu);
                    REQUIRE(gpu_d[y * kW + x] == exp_d);
                    REQUIRE(gpu_s[y * s_bpr + x] == exp_s);
                }
            }
        };

        // Raw tiled GPU unpack path.
        Metal::Surface ds_raw{runtime, ds_params};
        const auto m_before = runtime.GetRuntimeMetrics();
        REQUIRE(runtime.TryUploadRawSurface(ds_raw, ds_params, raw, {0, kH, kW, 0}, 0));
        CHECK(runtime.GetRuntimeMetrics().gpu_d24s8_unpacks == m_before.gpu_d24s8_unpacks + 1);
        verify_d24s8(ds_raw);

        // Legacy Surface::Upload GPU unpack path (raw_pica_order = false).
        Metal::Surface ds_leg{runtime, ds_params};
        const auto staging = runtime.FindStaging(raw_bytes, true);
        std::memcpy(staging.mapped.data(), decoded.data(), raw_bytes);
        ds_leg.Upload(VideoCore::BufferTextureCopy{.buffer_offset = staging.offset,
                                                   .buffer_size = raw_bytes,
                                                   .texture_rect = {0, kH, kW, 0},
                                                   .texture_level = 0},
                      staging);
        verify_d24s8(ds_leg);
    }

    // 4. ETC1A4 GPU decode must match CPU DecodeTexture bit-for-bit across all modes.
    {
        const auto params = make_params(VideoCore::PixelFormat::ETC1A4, kW, kH, true);
        const u32 raw_bytes = kW * kH; // 8 bpp (16 bytes per 4x4 subtile)
        std::vector<u8> raw(raw_bytes);
        fill_pseudo_random(raw, 0x4001u);
        std::vector<u8> expected(kW * kH * 4);
        VideoCore::DecodeTexture(params, params.addr, params.addr + raw_bytes, raw, expected,
                                 false);
        Metal::Surface surf{runtime, params};
        const auto m_before = runtime.GetRuntimeMetrics();
        REQUIRE(runtime.TryUploadRawSurface(surf, params, raw, {0, kH, kW, 0}, 0));
        CHECK(runtime.GetRuntimeMetrics().gpu_etc1a4_decodes == m_before.gpu_etc1a4_decodes + 1);
        const auto actual = read_tex_bytes(surf.Handle(0), kW, kH, 4);
        if (std::memcmp(actual.data(), expected.data(), expected.size()) != 0) {
            for (std::size_t i = 0; i < expected.size(); ++i) {
                if (actual[i] != expected[i]) {
                    const u32 px = static_cast<u32>(i / 4u);
                    INFO("first diff at byte " << i << " (x=" << (px % kW) << ", y=" << (px / kW)
                                               << ", ch=" << (i % 4u) << "): actual="
                                               << int(actual[i]) << " expected="
                                               << int(expected[i]));
                    break;
                }
            }
        }
        CHECK(std::memcmp(actual.data(), expected.data(), expected.size()) == 0);
    }

    // 5. Mip-level 1 upload via TryUploadRawSurface (exercises CreateSliceView).
    {
        const auto base_params = make_params(VideoCore::PixelFormat::RGBA8, 32, 32, true, 2);
        auto mip_params = base_params;
        mip_params.width = 16;
        mip_params.height = 16;
        mip_params.stride = 16;
        mip_params.UpdateParams();
        const u32 raw_bytes = 16 * 16 * 4;
        std::vector<u8> raw(raw_bytes);
        fill_pseudo_random(raw, 0x5001u);
        std::vector<u8> expected(raw_bytes);
        VideoCore::DecodeTexture(mip_params, mip_params.addr, mip_params.addr + raw_bytes, raw,
                                 expected, true);
        Metal::Surface surf{runtime, base_params};
        REQUIRE(runtime.TryUploadRawSurface(surf, mip_params, raw, {0, 16, 16, 0}, 1));
        const auto actual = read_tex_bytes(surf.Handle(0), 16, 16, 4, 1);
        CHECK(std::memcmp(actual.data(), expected.data(), expected.size()) == 0);
    }
}

TEST_CASE("Metal Phase 2 native hardware ETC2_RGB8 VRAM savings and UV-flip sampling parity",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    if (!device.SupportsETC2()) {
        SKIP("Hardware ETC2 not supported on this device");
    }

    Metal::Scheduler scheduler{device};
    Metal::TextureRuntime runtime{device, scheduler};

    auto make_etc1_params = [](u32 w, u32 h, u32 scale = 1,
                               VideoCore::TextureType tex_type = VideoCore::TextureType::Texture2D) {
        VideoCore::SurfaceParams p{};
        p.addr = Memory::VRAM_PADDR;
        p.width = w;
        p.height = h;
        p.stride = w;
        p.levels = 1;
        p.res_scale = scale;
        p.sample_count = 1;
        p.is_tiled = true;
        p.texture_type = tex_type;
        p.pixel_format = VideoCore::PixelFormat::ETC1;
        p.type = VideoCore::GetFormatType(VideoCore::PixelFormat::ETC1);
        p.UpdateParams();
        return p;
    };

    // Build deterministic valid ETC1 blocks covering flip=0/1, diff=0/1, AND flip=1 with dc=-4!
    auto pack_diff = [](u32 r, int dr, u32 g, int dg, u32 b, int db, u32 t1, u32 t2, bool flip,
                        u32 msb, u32 lsb) -> u64 {
        const u64 hi = ((u64{r} & 0x1Fu) << 27) | ((u64(dr) & 0x7u) << 24) |
                       ((u64{g} & 0x1Fu) << 19) | ((u64(dg) & 0x7u) << 16) |
                       ((u64{b} & 0x1Fu) << 11) | ((u64(db) & 0x7u) << 8) |
                       ((u64{t1} & 0x7u) << 5) | ((u64{t2} & 0x7u) << 2) | (1ull << 1) |
                       (flip ? 1ull : 0ull);
        const u64 lo = ((u64{msb} & 0xFFFFu) << 16) | (u64{lsb} & 0xFFFFu);
        return (hi << 32) | lo;
    };
    auto pack_sep = [](u32 r1, u32 r2, u32 g1, u32 g2, u32 b1, u32 b2, u32 t1, u32 t2, bool flip,
                       u32 msb, u32 lsb) -> u64 {
        const u64 hi = ((u64{r1} & 0xFu) << 28) | ((u64{r2} & 0xFu) << 24) |
                       ((u64{g1} & 0xFu) << 20) | ((u64{g2} & 0xFu) << 16) |
                       ((u64{b1} & 0xFu) << 12) | ((u64{b2} & 0xFu) << 8) |
                       ((u64{t1} & 0x7u) << 5) | ((u64{t2} & 0x7u) << 2) | (flip ? 1ull : 0ull);
        const u64 lo = ((u64{msb} & 0xFFFFu) << 16) | (u64{lsb} & 0xFFFFu);
        return (hi << 32) | lo;
    };

    constexpr u32 kW = 16;
    constexpr u32 kH = 16;
    const std::array<u64, 16> blocks{{
        pack_diff(20, -4, 18, -4, 12, -4, 1, 3, true, 0x0F0F, 0x55AA), // flip=1, dc=-4 stress case
        pack_diff(10, 3, 22, -2, 8, 2, 0, 4, false, 0x33CC, 0x1234),
        pack_sep(15, 2, 4, 12, 8, 1, 2, 5, true, 0xAAAA, 0x00FF),
        pack_sep(3, 14, 11, 1, 15, 4, 6, 1, false, 0xF0F0, 0x6996),
        pack_diff(16, -4, 8, 3, 28, -4, 3, 7, true, 0x1357, 0x2468),
        pack_diff(5, 2, 15, -3, 20, 1, 5, 2, false, 0x8844, 0x2211),
        pack_sep(0, 15, 15, 0, 7, 9, 4, 0, true, 0x0000, 0xFFFF),
        pack_sep(12, 5, 6, 13, 2, 11, 7, 3, false, 0x5A5A, 0xA5A5),
        pack_diff(24, -4, 12, -4, 20, -4, 2, 6, true, 0x1122, 0x3344),
        pack_diff(8, 3, 4, 2, 16, -1, 1, 0, false, 0x5566, 0x7788),
        pack_sep(9, 6, 13, 2, 4, 12, 0, 7, true, 0x99AA, 0xBBCC),
        pack_sep(14, 1, 3, 14, 10, 5, 3, 4, false, 0xDDEE, 0xF001),
        pack_diff(18, -3, 26, -4, 6, 3, 6, 2, true, 0x4321, 0x8765),
        pack_diff(12, 2, 10, -2, 14, 1, 4, 5, false, 0x0F55, 0xF0AA),
        pack_sep(7, 8, 2, 13, 12, 3, 5, 1, true, 0x3C3C, 0xC3C3),
        pack_sep(11, 4, 9, 6, 1, 14, 2, 6, false, 0x6789, 0xABCD),
    }};
    std::vector<u8> raw(blocks.size() * 8);
    std::memcpy(raw.data(), blocks.data(), raw.size());

    // 1. Hardware ETC2 surface uses MTLPixelFormatETC2_RGB8 and saves VRAM vs RGBA8.
    const auto etc1_params = make_etc1_params(kW, kH, 1);
    Metal::Surface etc2_surf{runtime, etc1_params};
    REQUIRE(etc2_surf.IsNativeETC2());
    REQUIRE(etc2_surf.UsesUnflippedETC2());
    CHECK(etc2_surf.Handle(0).pixelFormat == MTLPixelFormatETC2_RGB8);
    const auto m_before = runtime.GetRuntimeMetrics();
    REQUIRE(runtime.TryUploadRawSurface(etc2_surf, etc1_params, raw, {0, kH, kW, 0}, 0));
    CHECK(runtime.GetRuntimeMetrics().gpu_etc2_uploads == m_before.gpu_etc2_uploads + 1);

    // 256x256 VRAM check: ETC2_RGB8 (32 KiB) must be significantly smaller than RGBA8 (256 KiB).
    Metal::Surface big_etc2{runtime, make_etc1_params(256, 256, 1)};
    VideoCore::SurfaceParams big_rgba_p{};
    big_rgba_p.addr = Memory::VRAM_PADDR;
    big_rgba_p.width = 256;
    big_rgba_p.height = 256;
    big_rgba_p.stride = 256;
    big_rgba_p.levels = 1;
    big_rgba_p.res_scale = 1;
    big_rgba_p.sample_count = 1;
    big_rgba_p.is_tiled = true;
    big_rgba_p.pixel_format = VideoCore::PixelFormat::RGBA8;
    big_rgba_p.type = VideoCore::SurfaceType::Color;
    big_rgba_p.UpdateParams();
    Metal::Surface big_rgba{runtime, big_rgba_p};
    CHECK(big_etc2.Handle(0).allocatedSize < big_rgba.Handle(0).allocatedSize);

    // 2. Sample ETC2 (with unflipped_tex_mask bit) vs CPU-decoded RGBA8 and assert pixel parity.
    std::vector<u8> cpu_rgba(kW * kH * 4);
    VideoCore::DecodeTexture(etc1_params, etc1_params.addr, etc1_params.addr + raw.size(), raw,
                             cpu_rgba, false);
    MTLTextureDescriptor* ref_desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kW
                                                          height:kH
                                                       mipmapped:NO];
    ref_desc.storageMode = MTLStorageModeShared;
    ref_desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> ref_tex = [device.GetDevice() newTextureWithDescriptor:ref_desc];
    [ref_tex replaceRegion:MTLRegionMake2D(0, 0, kW, kH)
               mipmapLevel:0
                 withBytes:cpu_rgba.data()
               bytesPerRow:kW * 4];

    const std::string test_msl = R"(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; float2 uv; };
vertex VOut vs_main(uint vid [[vertex_id]]) {
    VOut o;
    float2 uv = float2((vid << 1) & 2, vid & 2);
    o.uv = uv;
    o.pos = float4(uv * float2(2.0, 2.0) - float2(1.0, 1.0), 0.0, 1.0);
    return o;
}
fragment float4 fs_main(VOut in [[stage_in]],
                        texture2d<float> tex0 [[texture(0)]],
                        constant uint& flip_mask [[buffer(0)]]) {
    constexpr sampler s(mag_filter::nearest, min_filter::nearest,
                        s_address::clamp_to_edge, t_address::clamp_to_edge);
    float2 uv = in.uv;
    if (((flip_mask >> 8u) & 1u) != 0u) {
        uv.y = 1.0f - uv.y;
    }
    return tex0.sample(s, uv);
}
)";
    id<MTLLibrary> lib = device.CompileShaderLibrary(test_msl, "etc2_parity_test");
    REQUIRE(lib != nil);
    MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
    pdesc.vertexFunction = [lib newFunctionWithName:@"vs_main"];
    pdesc.fragmentFunction = [lib newFunctionWithName:@"fs_main"];
    pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
    NSError* err = nil;
    id<MTLRenderPipelineState> pso =
        [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc error:&err];
    REQUIRE(pso != nil);

    auto render_sampled = [&](id<MTLTexture> tex, u32 flip_mask) {
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kW
                                                              height:kH
                                                           mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget;
        id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:td];
        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        Metal::RenderPassKey key{.color = {.texture = (__bridge const void*)rt, .has_clear = true}};
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setFragmentTexture:tex atIndex:0];
        [enc setFragmentBytes:&flip_mask length:sizeof(flip_mask) atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.EndEncoding();

        const u32 bytes = kW * kH * 4;
        id<MTLBuffer> buf =
            [device.GetDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:rt
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kW, kH, 1)
                                toBuffer:buf
                       destinationOffset:0
                  destinationBytesPerRow:kW * 4
                destinationBytesPerImage:bytes];
        }
        scheduler.Finish();
        std::vector<u8> out(bytes);
        std::memcpy(out.data(), [buf contents], bytes);
        return out;
    };

    const auto img_etc2 = render_sampled(etc2_surf.Handle(0), 1u << 8u);
    const auto img_ref = render_sampled(ref_tex, 0u);
    u32 max_diff = 0;
    for (std::size_t i = 0; i < img_ref.size(); ++i) {
        const u32 d = static_cast<u32>(
            std::abs(static_cast<int>(img_etc2[i]) - static_cast<int>(img_ref[i])));
        max_diff = std::max(max_diff, d);
    }
    CHECK(max_diff == 0);

    // 3. Scaled ETC2 (res_scale=2) must expose RGBA8Unorm Handle(1) and flip vertically on upload.
    const auto etc1_2x = make_etc1_params(kW, kH, 2);
    Metal::Surface etc2_scaled{runtime, etc1_2x};
    REQUIRE(etc2_scaled.IsNativeETC2());
    CHECK_FALSE(etc2_scaled.UsesUnflippedETC2());
    CHECK(etc2_scaled.Handle(0).pixelFormat == MTLPixelFormatETC2_RGB8);
    CHECK(etc2_scaled.Handle(1).pixelFormat == MTLPixelFormatRGBA8Unorm);
    REQUIRE(runtime.TryUploadRawSurface(etc2_scaled, etc1_2x, raw, {0, kH, kW, 0}, 0));
    const u32 s_bytes = (kW * 2) * (kH * 2) * 4;
    id<MTLBuffer> sbuf =
        [device.GetDevice() newBufferWithLength:s_bytes options:MTLResourceStorageModeShared];
    if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
        [blit copyFromTexture:etc2_scaled.Handle(1)
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(kW * 2, kH * 2, 1)
                            toBuffer:sbuf
                   destinationOffset:0
              destinationBytesPerRow:kW * 2 * 4
            destinationBytesPerImage:s_bytes];
    }
    scheduler.Finish();
    const auto* spx = static_cast<const u8*>([sbuf contents]);
    // Center of texel (0,0) in 2x scaled RGBA8Unorm must match CPU-decoded texel (0,0).
    for (u32 y = 0; y < kH; ++y) {
        for (u32 x = 0; x < kW; ++x) {
            const std::size_t ref_idx = (y * kW + x) * 4u;
            const std::size_t s_idx = ((y * 2u) * (kW * 2u) + (x * 2u)) * 4u;
            REQUIRE(std::abs(int(spx[s_idx + 0]) - int(cpu_rgba[ref_idx + 0])) <= 1);
            REQUIRE(std::abs(int(spx[s_idx + 1]) - int(cpu_rgba[ref_idx + 1])) <= 1);
            REQUIRE(std::abs(int(spx[s_idx + 2]) - int(cpu_rgba[ref_idx + 2])) <= 1);
        }
    }

    // 4. CubeMap ETC1 must stay on RGBA8Unorm (not unflipped ETC2).
    const auto cube_p = make_etc1_params(kW, kH, 1, VideoCore::TextureType::CubeMap);
    Metal::Surface cube_surf{runtime, cube_p};
    CHECK_FALSE(cube_surf.IsNativeETC2());
    CHECK(cube_surf.Handle(0).pixelFormat == MTLPixelFormatRGBA8Unorm);
}

TEST_CASE("Metal compile options math modes and function constant specialization", "[metal]") {
    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SUCCEED("No valid Apple Silicon Metal device available");
        return;
    }

    const char* probe_msl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void math_probe_cs(device float* out [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    const float x = float(id) * 0.125f;
    out[id] = fma(x, 1.5f, 0.25f);
}
)";
    using Mode = Metal::Device::ShaderMathMode;
    REQUIRE(device.CompileShaderLibrary(probe_msl, "opt_fast",
                                        {.math_mode = Mode::Fast, .optimize_for_size = false}) !=
            nil);
    REQUIRE(device.CompileShaderLibrary(probe_msl, "opt_relaxed",
                                        {.math_mode = Mode::Relaxed, .optimize_for_size = false}) !=
            nil);
    REQUIRE(device.CompileShaderLibrary(probe_msl, "opt_safe",
                                        {.math_mode = Mode::Safe, .optimize_for_size = true}) !=
            nil);

    const std::string uber_src =
        Pica::Shader::Generator::MSL::GenerateUberFragmentShader(device.SupportsRasterOrderGroups());
    id<MTLLibrary> uber_lib = device.CompileShaderLibrary(
        uber_src, "spec_uber_test", {.math_mode = Mode::Fast});
    REQUIRE(uber_lib != nil);

    const std::array<Metal::Device::FunctionConstant, 1> fc_fp16{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    const std::array<Metal::Device::FunctionConstant, 1> fc_fp32{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = false},
    };
    id<MTLFunction> fn_default = [uber_lib newFunctionWithName:@"uber_fs_2d_color_depth"];
    id<MTLFunction> fn_fp16 =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color_depth", fc_fp16);
    id<MTLFunction> fn_fp32 =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color_depth", fc_fp32);
    CHECK(fn_default != nil);
    CHECK(fn_fp16 != nil);
    CHECK(fn_fp32 != nil);

    Metal::Scheduler scheduler{device};
    Metal::PipelineCache pcache{device, scheduler};
    const char* env = std::getenv("AZAHAR_METAL_DISABLE_FP16");
    const bool env_disabled = (env != nullptr && std::string_view{env} == "1");
    CHECK(pcache.UsesFP16Shaders() == !env_disabled);
    pcache.SetUseFP16Shaders(false);
    CHECK_FALSE(pcache.UsesFP16Shaders());
    pcache.SetUseFP16Shaders(true);
    CHECK(pcache.UsesFP16Shaders());
}

TEST_CASE("Metal mixed-precision FP16 fragment codegen and M6 parity", "[metal]") {
    using namespace Pica::Shader::Generator;
    using namespace Pica::Shader::Generator::MSL;
    using TevStage = Pica::TexturingRegs::TevStageConfig;

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsFramebufferFetch()) {
        SUCCEED("No valid Apple Silicon Metal device available");
        return;
    }
    Metal::Scheduler scheduler{device};

    // 1. Verify all 256 8-bit UNORM values round-trip bit-exactly through byteround_h on M6.
    const char* round_msl = R"(
#include <metal_stdlib>
using namespace metal;
kernel void byteround_h_cs(device uint* out_u8 [[buffer(0)]], uint id [[thread_position_in_grid]]) {
    const half x = half(float(id) * (1.0f / 255.0f));
    const half r = rint(x * 255.0h) * half(1.0h / 255.0h);
    out_u8[id] = uint(round(float(r) * 255.0f));
}
)";
    id<MTLLibrary> round_lib = device.CompileShaderLibrary(
        round_msl, "byteround_h_test",
        {.math_mode = Metal::Device::ShaderMathMode::Fast});
    REQUIRE(round_lib != nil);
    id<MTLFunction> round_fn = [round_lib newFunctionWithName:@"byteround_h_cs"];
    REQUIRE(round_fn != nil);
    NSError* c_err = nil;
    id<MTLComputePipelineState> round_pso =
        [device.GetDevice() newComputePipelineStateWithFunction:round_fn error:&c_err];
    REQUIRE(round_pso != nil);
    id<MTLBuffer> round_buf = [device.GetDevice() newBufferWithLength:256 * sizeof(u32)
                                                              options:MTLResourceStorageModeShared];
    if (id<MTLComputeCommandEncoder> cenc = scheduler.GetComputeEncoder()) {
        [cenc setComputePipelineState:round_pso];
        [cenc setBuffer:round_buf offset:0 atIndex:0];
        [cenc dispatchThreads:MTLSizeMake(256, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }
    scheduler.Finish();
    const u32* round_out = static_cast<const u32*>([round_buf contents]);
    for (u32 k = 0; k < 256; ++k) {
        INFO("k=" << k << " got=" << round_out[k]);
        CHECK(round_out[k] == k);
    }

    // 2. Build multi-stage TEV + fog + alpha test + Min/Max FB-fetch blend config.
    Pica::RegsInternal regs{};
    auto& tx = regs.texturing;
    tx.main_config.texture0_enable.Assign(1);
    auto& s0 = tx.tev_stage0;
    s0.color_source1.Assign(TevStage::Source::Texture0);
    s0.color_source2.Assign(TevStage::Source::PrimaryColor);
    s0.color_modifier1.Assign(TevStage::ColorModifier::SourceColor);
    s0.color_modifier2.Assign(TevStage::ColorModifier::SourceColor);
    s0.color_op.Assign(TevStage::Operation::Modulate);
    s0.alpha_source1.Assign(TevStage::Source::Texture0);
    s0.alpha_source2.Assign(TevStage::Source::Constant);
    s0.alpha_modifier1.Assign(TevStage::AlphaModifier::SourceAlpha);
    s0.alpha_modifier2.Assign(TevStage::AlphaModifier::SourceAlpha);
    s0.alpha_op.Assign(TevStage::Operation::Modulate);

    auto& s1 = tx.tev_stage1;
    s1.color_source1.Assign(TevStage::Source::Previous);
    s1.color_source2.Assign(TevStage::Source::Constant);
    s1.color_source3.Assign(TevStage::Source::PrimaryColor);
    s1.color_modifier1.Assign(TevStage::ColorModifier::SourceColor);
    s1.color_modifier2.Assign(TevStage::ColorModifier::SourceColor);
    s1.color_modifier3.Assign(TevStage::ColorModifier::SourceColor);
    s1.color_op.Assign(TevStage::Operation::MultiplyThenAdd);
    s1.alpha_source1.Assign(TevStage::Source::Previous);
    s1.alpha_source2.Assign(TevStage::Source::Constant);
    s1.alpha_modifier1.Assign(TevStage::AlphaModifier::SourceAlpha);
    s1.alpha_modifier2.Assign(TevStage::AlphaModifier::SourceAlpha);
    s1.alpha_op.Assign(TevStage::Operation::AddSigned);

    auto& s2 = tx.tev_stage2;
    s2.color_source1.Assign(TevStage::Source::Previous);
    s2.color_source2.Assign(TevStage::Source::PreviousBuffer);
    s2.color_source3.Assign(TevStage::Source::Constant);
    s2.color_modifier1.Assign(TevStage::ColorModifier::SourceColor);
    s2.color_modifier2.Assign(TevStage::ColorModifier::OneMinusSourceColor);
    s2.color_modifier3.Assign(TevStage::ColorModifier::SourceAlpha);
    s2.color_op.Assign(TevStage::Operation::Lerp);
    s2.alpha_source1.Assign(TevStage::Source::Previous);
    s2.alpha_op.Assign(TevStage::Operation::Replace);

    tx.tev_combiner_buffer_input.update_mask_rgb.Assign(0x1u);
    tx.tev_combiner_buffer_input.update_mask_a.Assign(0x1u);
    tx.fog_mode.Assign(Pica::TexturingRegs::FogMode::Fog);
    auto& om = regs.framebuffer.output_merger;
    om.alpha_test.enable.Assign(1);
    om.alpha_test.func.Assign(Pica::FramebufferRegs::CompareFunc::GreaterThan);
    om.alphablend_enable.Assign(1);
    om.alpha_blending.blend_equation_rgb.Assign(Pica::FramebufferRegs::BlendEquation::Min);
    om.alpha_blending.blend_equation_a.Assign(Pica::FramebufferRegs::BlendEquation::Max);
    om.alpha_blending.factor_source_rgb.Assign(Pica::FramebufferRegs::BlendFactor::ConstantColor);
    om.alpha_blending.factor_dest_rgb.Assign(Pica::FramebufferRegs::BlendFactor::One);
    om.alpha_blending.factor_source_a.Assign(Pica::FramebufferRegs::BlendFactor::SourceAlpha);
    om.alpha_blending.factor_dest_a.Assign(Pica::FramebufferRegs::BlendFactor::One);
    regs.framebuffer.framebuffer.allow_color_write.Assign(1);
    regs.framebuffer.framebuffer.allow_depth_stencil_write.Assign(1);
    om.depth_color_mask = 0xFF00u;

    Pica::Shader::FSConfig fs_cfg{regs, false, false};
    MetalBlendConfig blend_cfg{};
    blend_cfg.has_color_attachment = 1;
    blend_cfg.has_depth_attachment = 1;
    blend_cfg.use_hw_depth = 0;
    blend_cfg.alphablend_enable = 1;
    blend_cfg.color_blend_eq = Pica::FramebufferRegs::BlendEquation::Min;
    blend_cfg.alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Max;
    blend_cfg.src_color_factor = Pica::FramebufferRegs::BlendFactor::ConstantColor;
    blend_cfg.dst_color_factor = Pica::FramebufferRegs::BlendFactor::One;
    blend_cfg.src_alpha_factor = Pica::FramebufferRegs::BlendFactor::SourceAlpha;
    blend_cfg.dst_alpha_factor = Pica::FramebufferRegs::BlendFactor::One;

    Pica::Shader::Profile profile{};
    profile.has_gl_ext_framebuffer_fetch = true;
    profile.has_fragment_shader_interlock = device.SupportsRasterOrderGroups();

    const std::string src_fp16 = GenerateFragmentShader(fs_cfg, blend_cfg, profile, true);
    const std::string src_fp32 = GenerateFragmentShader(fs_cfg, blend_cfg, profile, false);
    CHECK(src_fp16.find("half4 combiner_output") != std::string::npos);
    CHECK(src_fp16.find("byteround3_h") != std::string::npos);
    CHECK(src_fp16.find("byteround_h") != std::string::npos);
    CHECK(src_fp16.find("float(combiner_output.a) * 255.0f") != std::string::npos);
    CHECK(src_fp16.find("float depth = fma(") != std::string::npos);
    const std::size_t fp32_main_pos = src_fp32.find("fragment_main(");
    REQUIRE(fp32_main_pos != std::string::npos);
    const std::string fp32_body = src_fp32.substr(fp32_main_pos);
    CHECK(fp32_body.find("float4 combiner_output") != std::string::npos);
    CHECK(fp32_body.find("byteround3_h") == std::string::npos);
    CHECK(fp32_body.find("half4 combiner_output") == std::string::npos);

    // 3. Render parity test on Apple M6: specialized PicaFS FP16 vs FP32 AND UberFS fc_use_fp16.
    const char* vs_msl = R"(
#include <metal_stdlib>
using namespace metal;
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
vertex FSIn vtx_quad(uint vid [[vertex_id]]) {
    const float2 pos[3] = {float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)};
    const float2 uv[3]  = {float2(0.0f, 0.0f),   float2(2.0f, 0.0f),  float2(0.0f, 2.0f)};
    FSIn o{};
    o.position = float4(pos[vid], 0.35f, 1.0f);
    o.primary_color = float4(clamp(uv[vid].x * 0.5f, 0.0f, 1.0f),
                             clamp(uv[vid].y * 0.5f, 0.0f, 1.0f),
                             0.73f, 0.88f);
    o.texcoord0 = uv[vid] * 0.5f;
    o.texcoord1 = o.texcoord0;
    o.texcoord2 = o.texcoord0;
    o.texcoord0_w = 1.0f;
    o.normquat = float4(0.0f, 0.0f, 0.0f, 1.0f);
    o.view = float3(0.0f, 0.0f, -1.0f);
    return o;
}
)";
    id<MTLLibrary> vs_lib = device.CompileShaderLibrary(
        vs_msl, "fp16_parity_vs", {.math_mode = Metal::Device::ShaderMathMode::Relaxed});
    REQUIRE(vs_lib != nil);
    id<MTLFunction> vs_fn = [vs_lib newFunctionWithName:@"vtx_quad"];
    REQUIRE(vs_fn != nil);

    id<MTLLibrary> fs_lib_16 = device.CompileShaderLibrary(
        src_fp16, "fp16_parity_fs16", {.math_mode = Metal::Device::ShaderMathMode::Fast});
    id<MTLLibrary> fs_lib_32 = device.CompileShaderLibrary(
        src_fp32, "fp16_parity_fs32", {.math_mode = Metal::Device::ShaderMathMode::Fast});
    REQUIRE(fs_lib_16 != nil);
    REQUIRE(fs_lib_32 != nil);
    id<MTLFunction> fs_fn_16 = [fs_lib_16 newFunctionWithName:@"fragment_main"];
    id<MTLFunction> fs_fn_32 = [fs_lib_32 newFunctionWithName:@"fragment_main"];
    REQUIRE(fs_fn_16 != nil);
    REQUIRE(fs_fn_32 != nil);

    const std::string uber_src = GenerateUberFragmentShader(device.SupportsRasterOrderGroups());
    id<MTLLibrary> uber_lib = device.CompileShaderLibrary(
        uber_src, "fp16_parity_uber", {.math_mode = Metal::Device::ShaderMathMode::Fast});
    REQUIRE(uber_lib != nil);
    const std::array<Metal::Device::FunctionConstant, 1> fc_true{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = true},
    };
    const std::array<Metal::Device::FunctionConstant, 1> fc_false{
        Metal::Device::FunctionConstant{.index = 0u, .bool_value = false},
    };
    id<MTLFunction> uber_fn_16 =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color_depth", fc_true);
    id<MTLFunction> uber_fn_32 =
        device.SpecializeFunction(uber_lib, "uber_fs_2d_color_depth", fc_false);
    REQUIRE(uber_fn_16 != nil);
    REQUIRE(uber_fn_32 != nil);

    constexpr u32 kDim = 32;
    MTLTextureDescriptor* td =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                           width:kDim
                                                          height:kDim
                                                       mipmapped:NO];
    td.usage = MTLTextureUsageShaderRead;
    td.storageMode = MTLStorageModeShared;
    id<MTLTexture> grad_tex = [device.GetDevice() newTextureWithDescriptor:td];
    std::vector<u8> grad_px(kDim * kDim * 4);
    for (u32 y = 0; y < kDim; ++y) {
        for (u32 x = 0; x < kDim; ++x) {
            const std::size_t idx = (y * kDim + x) * 4;
            grad_px[idx + 0] = static_cast<u8>((x * 255u) / (kDim - 1u));
            grad_px[idx + 1] = static_cast<u8>((y * 255u) / (kDim - 1u));
            grad_px[idx + 2] = static_cast<u8>(((x + y) * 127u) / (kDim - 1u));
            grad_px[idx + 3] = static_cast<u8>(128u + ((x * 127u) / (kDim - 1u)));
        }
    }
    [grad_tex replaceRegion:MTLRegionMake2D(0, 0, kDim, kDim)
                mipmapLevel:0
                  withBytes:grad_px.data()
                bytesPerRow:kDim * 4];

    MTLTextureDescriptor* sd =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                           width:1
                                                          height:1
                                                       mipmapped:NO];
    sd.usage = MTLTextureUsageShaderRead;
    sd.storageMode = MTLStorageModeShared;
    id<MTLTexture> dummy_shadow = [device.GetDevice() newTextureWithDescriptor:sd];

    MTLSamplerDescriptor* smpd = [[MTLSamplerDescriptor alloc] init];
    smpd.minFilter = MTLSamplerMinMagFilterLinear;
    smpd.magFilter = MTLSamplerMinMagFilterLinear;
    id<MTLSamplerState> samp = [device.GetDevice() newSamplerStateWithDescriptor:smpd];

    FSUniformData fs_data{};
    fs_data.fog_color = {0.2f, 0.4f, 0.8f};
    fs_data.fog_lut_offset = 0;
    fs_data.alphatest_ref = 10;
    fs_data.depth_scale = -1.0f;
    fs_data.depth_offset = 1.0f;
    fs_data.tev_combiner_buffer_color = {0.25f, 0.5f, 0.75f, 1.0f};
    fs_data.const_color[1] = {0.3f, 0.4f, 0.2f, 0.6f};
    fs_data.const_color[2] = {0.5f, 0.5f, 0.5f, 0.45f};
    fs_data.blend_color = {0.85f, 0.7f, 0.9f, 0.8f};
    for (auto& sc : fs_data.tev_scale) {
        sc = {1.0f, 1.0f, 1.0f, 1.0f};
    }

    std::vector<std::array<float, 2>> fog_lut(128, {0.65f, 0.0f});
    std::vector<std::array<float, 2>> dummy_rg(128, {0.0f, 0.0f});
    std::vector<std::array<float, 4>> dummy_rgba(128, {0.0f, 0.0f, 0.0f, 0.0f});
    const MetalFSDynamicUniforms fs_dyn = BuildFSDynamicUniforms(regs, true, true, false);
    const MetalUberFSUniforms fs_uber = BuildUberFSUniforms(regs, 0xFu, true, true);

    auto render_with = [&](id<MTLFunction> fs_fn, bool is_uber) -> std::vector<u8> {
        MTLRenderPipelineDescriptor* pdesc = [[MTLRenderPipelineDescriptor alloc] init];
        pdesc.vertexFunction = vs_fn;
        pdesc.fragmentFunction = fs_fn;
        pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pdesc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
        NSError* err = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:pdesc error:&err];
        INFO("PSO error: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);

        MTLTextureDescriptor* rtd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rtd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rtd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> rt = [device.GetDevice() newTextureWithDescriptor:rtd];

        MTLTextureDescriptor* dtd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        dtd.usage = MTLTextureUsageRenderTarget;
        dtd.storageMode = MTLStorageModePrivate;
        id<MTLTexture> dt = [device.GetDevice() newTextureWithDescriptor:dtd];

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.37, 0.62, 0.21, 0.55);
        rp.depthAttachment.texture = dt;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionDontCare;
        rp.depthAttachment.clearDepth = 1.0;

        Metal::RenderPassKey key{
            .color = {.texture = (__bridge const void*)rt, .has_clear = true},
            .depth = {.texture = (__bridge const void*)dt, .has_clear = true},
        };
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(key, rp, false);
        REQUIRE(enc != nil);
        [enc setRenderPipelineState:pso];
        [enc setFragmentBytes:&fs_data length:sizeof(fs_data) atIndex:0];
        [enc setFragmentBytes:fog_lut.data()
                       length:fog_lut.size() * sizeof(fog_lut[0])
                      atIndex:1];
        [enc setFragmentBytes:dummy_rg.data()
                       length:dummy_rg.size() * sizeof(dummy_rg[0])
                      atIndex:2];
        [enc setFragmentBytes:dummy_rgba.data()
                       length:dummy_rgba.size() * sizeof(dummy_rgba[0])
                      atIndex:3];
        [enc setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
        if (is_uber) {
            [enc setFragmentBytes:&fs_uber length:sizeof(fs_uber) atIndex:5];
        }
        [enc setFragmentTexture:grad_tex atIndex:0];
        [enc setFragmentTexture:grad_tex atIndex:1];
        [enc setFragmentTexture:grad_tex atIndex:2];
        for (NSUInteger slot = 3; slot <= 8; ++slot) {
            [enc setFragmentTexture:dummy_shadow atIndex:slot];
        }
        [enc setFragmentSamplerState:samp atIndex:0];
        [enc setFragmentSamplerState:samp atIndex:1];
        [enc setFragmentSamplerState:samp atIndex:2];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.EndEncoding();

        const u32 bytes = kDim * kDim * 4;
        id<MTLBuffer> buf =
            [device.GetDevice() newBufferWithLength:bytes options:MTLResourceStorageModeShared];
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:rt
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kDim, kDim, 1)
                                toBuffer:buf
                       destinationOffset:0
                  destinationBytesPerRow:kDim * 4
                destinationBytesPerImage:bytes];
        }
        scheduler.Finish();
        std::vector<u8> out(bytes);
        std::memcpy(out.data(), [buf contents], bytes);
        return out;
    };

    const auto img_spec_16 = render_with(fs_fn_16, false);
    const auto img_spec_32 = render_with(fs_fn_32, false);
    const auto img_uber_16 = render_with(uber_fn_16, true);
    const auto img_uber_32 = render_with(uber_fn_32, true);

    auto max_channel_diff = [](const std::vector<u8>& a, const std::vector<u8>& b) -> u32 {
        REQUIRE(a.size() == b.size());
        u32 max_d = 0;
        for (std::size_t i = 0; i < a.size(); ++i) {
            const u32 d = static_cast<u32>(std::abs(int(a[i]) - int(b[i])));
            max_d = std::max(max_d, d);
        }
        return max_d;
    };

    const u32 diff_spec = max_channel_diff(img_spec_16, img_spec_32);
    const u32 diff_uber = max_channel_diff(img_uber_16, img_uber_32);
    const u32 diff_cross = max_channel_diff(img_spec_16, img_uber_16);
    INFO("diff_spec=" << diff_spec << " diff_uber=" << diff_uber << " diff_cross=" << diff_cross);
    CHECK(diff_spec <= 1u);
    CHECK(diff_uber <= 1u);
    CHECK(diff_cross <= 1u);
}

TEST_CASE("Metal 4 queue, allocator ring, argument tables, and compiler archive", "[metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SUCCEED("No valid Metal device available");
        return;
    }
    const char* disable_mtl4 = std::getenv("AZAHAR_METAL_DISABLE_MTL4");
    const bool mtl4_disabled = (disable_mtl4 != nullptr && std::string_view{disable_mtl4} == "1");
    if (@available(macOS 26.0, *)) {
        CHECK(device.SupportsMetal4() == !mtl4_disabled);
    } else {
        CHECK_FALSE(device.SupportsMetal4());
    }
    if (!device.SupportsMetal4()) {
        SUCCEED("Metal 4 disabled or unavailable on this macOS version");
        return;
    }

    if (@available(macOS 26.0, *)) {
        Metal::Scheduler scheduler{device};
        REQUIRE(scheduler.SupportsMetal4());
        Metal::TextureRuntime runtime{device, scheduler};

        const char* shader_src = R"(
#include <metal_stdlib>
using namespace metal;
struct VOut {
    float4 position [[position]];
    float2 uv;
};
vertex VOut mtl4_vs(uint vid [[vertex_id]]) {
    const float2 pos[3] = {float2(-1.0f, -1.0f), float2(3.0f, -1.0f), float2(-1.0f, 3.0f)};
    const float2 uv[3]  = {float2(0.0f, 0.0f),   float2(2.0f, 0.0f),  float2(0.0f, 2.0f)};
    VOut o;
    o.position = float4(pos[vid], 0.0f, 1.0f);
    o.uv = uv[vid];
    return o;
}
fragment float4 mtl4_fs(VOut in [[stage_in]],
                        constant float4& tint [[buffer(0)]],
                        texture2d<float> tex [[texture(0)]],
                        sampler samp [[sampler(0)]]) {
    const float4 c = tex.sample(samp, clamp(in.uv, 0.0f, 1.0f));
    return saturate(c * tint);
}
)";
        id<MTLLibrary> lib = device.CompileShaderLibrary(shader_src, "mtl4_test_lib");
        REQUIRE(lib != nil);

        // 1. MTL4Compiler + MTL4PipelineDataSetSerializer -> .mtl4archive round-trip.
        MTL4PipelineDataSetSerializerDescriptor* sdesc =
            [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> serializer =
            [device.GetDevice() newPipelineDataSetSerializerWithDescriptor:sdesc];
        REQUIRE(serializer != nil);
        id<MTL4Compiler> compiler = device.CreateMTL4Compiler(serializer);
        REQUIRE(compiler != nil);

        MTL4LibraryFunctionDescriptor* vs_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
        vs_desc.library = lib;
        vs_desc.name = @"mtl4_vs";
        MTL4LibraryFunctionDescriptor* fs_desc = [[MTL4LibraryFunctionDescriptor alloc] init];
        fs_desc.library = lib;
        fs_desc.name = @"mtl4_fs";
        MTL4RenderPipelineDescriptor* pdesc = [[MTL4RenderPipelineDescriptor alloc] init];
        pdesc.label = @"AzaharMTL4TestPSO";
        pdesc.vertexFunctionDescriptor = vs_desc;
        pdesc.fragmentFunctionDescriptor = fs_desc;
        pdesc.rasterSampleCount = 1;
        pdesc.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA8Unorm;
        pdesc.colorAttachments[0].blendingState = MTL4BlendStateDisabled;
        pdesc.colorAttachments[0].writeMask = MTLColorWriteMaskAll;

        NSError* err = nil;
        id<MTLRenderPipelineState> pso = [compiler newRenderPipelineStateWithDescriptor:pdesc
                                                                    compilerTaskOptions:nil
                                                                                  error:&err];
        INFO("MTL4Compiler error: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(pso != nil);

        const std::filesystem::path temp_arch =
            std::filesystem::temp_directory_path() / "azahar_mtl4_roundtrip.mtl4archive";
        std::error_code ec;
        std::filesystem::remove(temp_arch, ec);
        NSURL* arch_url =
            [NSURL fileURLWithPath:[NSString stringWithUTF8String:temp_arch.c_str()]];
        const BOOL saved = [serializer serializeAsArchiveAndFlushToURL:arch_url error:&err];
        INFO("MTL4 serialize error: " << (err ? [[err localizedDescription] UTF8String] : "none"));
        REQUIRE(saved);
        REQUIRE(std::filesystem::exists(temp_arch, ec));
        REQUIRE(std::filesystem::file_size(temp_arch, ec) > 0);

        id<MTL4Archive> loaded_arch = device.LoadMTL4Archive(arch_url);
        REQUIRE(loaded_arch != nil);
        id<MTLRenderPipelineState> hit_pso =
            [loaded_arch newRenderPipelineStateWithDescriptor:pdesc error:&err];
        CHECK(hit_pso != nil);
        std::filesystem::remove(temp_arch, ec);

        // 2. Render 6 command buffers (wrapping the 4-slot MTL4CommandAllocator ring) using
        //    MTL4ArgumentTable + WriteMetal4InlineBytes, then hand off to Metal 3 blit readback.
        constexpr u32 kDim = 16;
        MTLTextureDescriptor* src_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        src_desc.usage = MTLTextureUsageShaderRead;
        src_desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> src_tex = [device.GetDevice() newTextureWithDescriptor:src_desc];
        device.AddResidencyAllocation(src_tex);

        id<MTLBuffer> upload_buf = [device.GetDevice()
            newBufferWithLength:kDim * kDim * 4
                        options:MTLResourceStorageModeShared];
        auto* up_px = static_cast<u8*>([upload_buf contents]);
        for (u32 i = 0; i < kDim * kDim; ++i) {
            up_px[i * 4 + 0] = 200u;
            up_px[i * 4 + 1] = 100u;
            up_px[i * 4 + 2] = 50u;
            up_px[i * 4 + 3] = 255u;
        }
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromBuffer:upload_buf
                    sourceOffset:0
               sourceBytesPerRow:kDim * 4
             sourceBytesPerImage:kDim * kDim * 4
                      sourceSize:MTLSizeMake(kDim, kDim, 1)
                       toTexture:src_tex
                destinationSlice:0
                destinationLevel:0
               destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
        scheduler.Flush(false, false);

        MTLTextureDescriptor* rt_desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:kDim
                                                              height:kDim
                                                           mipmapped:NO];
        rt_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        rt_desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> rt_tex = [device.GetDevice() newTextureWithDescriptor:rt_desc];
        device.AddResidencyAllocation(rt_tex);

        MTLSamplerDescriptor* smpd = [[MTLSamplerDescriptor alloc] init];
        smpd.minFilter = MTLSamplerMinMagFilterNearest;
        smpd.magFilter = MTLSamplerMinMagFilterNearest;
        id<MTLSamplerState> samp = [device.GetDevice() newSamplerStateWithDescriptor:smpd];

        for (u32 iter = 0; iter < 6; ++iter) {
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = rt_tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 1.0);
            Metal::RenderPassKey key{
                .color = {.texture = (__bridge const void*)rt_tex, .has_clear = true},
            };
            id<MTL4RenderCommandEncoder> enc4 = scheduler.BeginMetal4RenderPass(key, rp, false);
            REQUIRE(enc4 != nil);
            REQUIRE(scheduler.IsActiveRenderEncoderMetal4());
            const std::array<float, 4> tint{0.5f, 1.0f, 1.0f, 1.0f};
            const MTLGPUAddress tint_addr =
                scheduler.WriteMetal4InlineBytes(tint.data(), sizeof(tint));
            REQUIRE(tint_addr != 0);
            id<MTL4ArgumentTable> frag_tbl = scheduler.GetMetal4FragArgTable();
            REQUIRE(frag_tbl != nil);
            [frag_tbl setAddress:tint_addr atIndex:0];
            [frag_tbl setTexture:src_tex.gpuResourceID atIndex:0];
            [frag_tbl setSamplerState:samp.gpuResourceID atIndex:0];
            [enc4 setRenderPipelineState:pso];
            [enc4 setViewport:MTLViewport{0, 0, kDim, kDim, 0, 1}];
            [enc4 setScissorRect:MTLScissorRect{0, 0, kDim, kDim}];
            [enc4 setArgumentTable:frag_tbl atStages:MTLRenderStageFragment];
            [enc4 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            scheduler.Flush(false, false);
        }

        id<MTLBuffer> read_buf = [device.GetDevice()
            newBufferWithLength:kDim * kDim * 4
                        options:MTLResourceStorageModeShared];
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
            [blit copyFromTexture:rt_tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kDim, kDim, 1)
                                toBuffer:read_buf
                       destinationOffset:0
                  destinationBytesPerRow:kDim * 4
                destinationBytesPerImage:kDim * kDim * 4];
        }
        scheduler.Finish();
        const auto* out_px = static_cast<const u8*>([read_buf contents]);
        CHECK(std::abs(int(out_px[0]) - 100) <= 1);
        CHECK(std::abs(int(out_px[1]) - 100) <= 1);
        CHECK(std::abs(int(out_px[2]) - 50) <= 1);
        CHECK(out_px[3] == 255u);

        // 3. Verify memoryless MSAA + SeedAttachmentFromResolvedMTL4 on a Metal 4 encoder.
        if (device.SupportsMemoryless()) {
            MTLTextureDescriptor* msaa_d =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:kDim
                                                                  height:kDim
                                                               mipmapped:NO];
            msaa_d.textureType = MTLTextureType2DMultisample;
            msaa_d.sampleCount = 4;
            msaa_d.usage = MTLTextureUsageRenderTarget;
            msaa_d.storageMode = MTLStorageModeMemoryless;
            id<MTLTexture> msaa_tex = [device.GetDevice() newTextureWithDescriptor:msaa_d];
            REQUIRE(msaa_tex != nil);

            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = msaa_tex;
            rp.colorAttachments[0].resolveTexture = rt_tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            rp.colorAttachments[0].storeAction = MTLStoreActionMultisampleResolve;
            Metal::RenderPassKey key{
                .color = {.texture = (__bridge const void*)msaa_tex,
                          .resolve_texture = (__bridge const void*)rt_tex},
            };
            id<MTL4RenderCommandEncoder> enc4 = scheduler.BeginMetal4RenderPass(key, rp, false);
            REQUIRE(enc4 != nil);
            CHECK(runtime.GetBlitHelper().SeedAttachmentFromResolvedMTL4(
                enc4, rt_tex, 0, false, MTLPixelFormatRGBA8Unorm, MTLPixelFormatInvalid,
                MTLPixelFormatInvalid, 4, kDim, kDim));
            scheduler.Flush(false, false);

            if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
                [blit copyFromTexture:rt_tex
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(kDim, kDim, 1)
                                    toBuffer:read_buf
                           destinationOffset:0
                      destinationBytesPerRow:kDim * 4
                    destinationBytesPerImage:kDim * kDim * 4];
            }
            scheduler.Finish();
            CHECK(std::abs(int(out_px[0]) - 100) <= 1);
            CHECK(std::abs(int(out_px[1]) - 100) <= 1);
            CHECK(std::abs(int(out_px[2]) - 50) <= 1);
        }

        const auto m4 = scheduler.GetMetal4Metrics();
        CHECK(m4.render_passes >= 6u);
        CHECK(m4.cmdbufs >= 6u);
        CHECK(m4.queue_handoffs >= 1u);
        CHECK(m4.inline_bytes > 0u);

        device.RemoveResidencyAllocation(src_tex, 0);
        device.RemoveResidencyAllocation(rt_tex, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}

TEST_CASE("Metal 4 unified queue avoids handoffs across render blit and compute",
          "[video_core][metal]") {
    Metal::Device device;
    if (!device.IsValid()) {
        SKIP("No Metal device available in test environment");
    }
    if (!device.SupportsMetal4()) {
        SKIP("Metal 4 disabled or unavailable");
    }
    if (@available(macOS 26.0, *)) {
        Metal::Scheduler scheduler{device};
        REQUIRE(scheduler.SupportsMetal4());
        Metal::TextureRuntime runtime{device, scheduler};
        Metal::BlitHelper& blit_helper = runtime.GetBlitHelper();

        constexpr u32 kDim = 16;
        VideoCore::SurfaceParams surf_params{};
        surf_params.addr = Memory::VRAM_PADDR;
        surf_params.width = kDim;
        surf_params.height = kDim;
        surf_params.stride = kDim;
        surf_params.levels = 1;
        surf_params.res_scale = 1;
        surf_params.sample_count = 1;
        surf_params.is_tiled = false;
        surf_params.texture_type = VideoCore::TextureType::Texture2D;
        surf_params.pixel_format = VideoCore::PixelFormat::RGBA8;
        surf_params.type = VideoCore::SurfaceType::Color;
        surf_params.UpdateParams();

        Metal::Surface surf{runtime, surf_params};
        VideoCore::TextureClear clear{};
        clear.texture_rect = surf_params.GetRect();
        clear.value.color = Common::Vec4f{0.25f, 0.5f, 0.75f, 1.0f};
        // Render pass (ClearSubRect)
        blit_helper.ClearSubRect(surf, clear, false);

        // Compute pass (Unswizzle16BitToBuffer) interleaved with Blit pass (CopyBuffer)
        const u64 scratch_bytes = kDim * kDim * 2;
        id<MTLBuffer> src_buf =
            [device.GetDevice() newBufferWithLength:scratch_bytes
                                            options:MTLResourceStorageModeShared];
        std::memset([src_buf contents], 0x3C, scratch_bytes);
        device.AddResidencyAllocation(src_buf);

        id<MTLBuffer> dst_buf = blit_helper.EnsureRawBytesScratchBuffer(scratch_bytes);
        REQUIRE(dst_buf != nil);
        REQUIRE(blit_helper.Unswizzle16BitToBuffer(src_buf, 0, dst_buf, 0, kDim, kDim, false));

        // Blit pass (fillBuffer + copyFromTexture)
        id<MTL4ComputeCommandEncoder> blit4 = scheduler.GetMetal4BlitEncoder();
        REQUIRE(blit4 != nil);
        [blit4 fillBuffer:dst_buf range:NSMakeRange(0, 4) value:0xAB];

        // Another render pass (sub-rect clear) followed by Download blit
        clear.texture_rect = Common::Rectangle<u32>{4, 12, 12, 4};
        clear.value.color = Common::Vec4f{1.0f, 0.0f, 0.5f, 1.0f};
        blit_helper.ClearSubRect(surf, clear, false);

        const u32 byte_size = kDim * kDim * 4;
        const VideoCore::StagingData down = runtime.FindStaging(byte_size, false);
        const VideoCore::BufferTextureCopy dl_info{
            .buffer_offset = down.offset,
            .buffer_size = byte_size,
            .texture_rect = surf_params.GetRect(),
            .texture_level = 0,
        };
        surf.Download(dl_info, down);

        const auto m4 = scheduler.GetMetal4Metrics();
        CHECK(m4.queue_handoffs == 0u);
        CHECK(m4.render_passes >= 2u);
        CHECK(m4.compute_passes >= 1u);
        CHECK(m4.blit_passes >= 2u);
        CHECK(m4.cmdbufs == 1u);

        const u8* outer = down.mapped.data() + (2 * kDim + 2) * 4;
        const u8* inner = down.mapped.data() + (6 * kDim + 6) * 4;
        CHECK(std::abs(int(outer[0]) - 64) <= 1);
        CHECK(std::abs(int(outer[1]) - 128) <= 1);
        CHECK(std::abs(int(outer[2]) - 191) <= 1);
        CHECK(inner[0] == 255u);
        CHECK(inner[1] == 0u);
        CHECK(std::abs(int(inner[2]) - 128) <= 1);

        device.RemoveResidencyAllocation(src_buf, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}

#ifdef ENABLE_METALFX

TEST_CASE("MetalFX 4 frame interpolator prototype runs cleanly on Apple Silicon",
          "[metal][metalfx]") {
    if (@available(macOS 26.0, *)) {
        Metal::Device device;
        REQUIRE(device.IsValid());
        if (!device.SupportsMetal4() || !device.SupportsMetal4FXFrameInterpolator()) {
            SKIP("MetalFX 4 frame interpolation not supported or disabled.");
        }

        @autoreleasepool {
            Metal::Scheduler scheduler{device};
            id<MTLDevice> mtl_dev = device.GetDevice();
            id<MTL4Compiler> compiler = device.GetMTL4FXCompiler();
            REQUIRE(compiler != nil);

            constexpr NSUInteger kW = 1600;
            constexpr NSUInteger kH = 960;

            MTLFXFrameInterpolatorDescriptor* desc =
                [[MTLFXFrameInterpolatorDescriptor alloc] init];
            desc.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
            desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
            desc.depthTextureFormat = MTLPixelFormatDepth32Float;
            desc.motionTextureFormat = MTLPixelFormatRG16Float;
            desc.inputWidth = kW;
            desc.inputHeight = kH;
            desc.outputWidth = kW;
            desc.outputHeight = kH;

            id<MTL4FXFrameInterpolator> interp =
                [desc newFrameInterpolatorWithDevice:mtl_dev compiler:compiler];
            REQUIRE(interp != nil);

            auto make_tex = [&](MTLPixelFormat fmt, MTLTextureUsage usage, NSString* label) {
                MTLTextureDescriptor* td =
                    [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                       width:kW
                                                                      height:kH
                                                                   mipmapped:NO];
                td.storageMode = MTLStorageModePrivate;
                td.usage = usage;
                id<MTLTexture> tex = [mtl_dev newTextureWithDescriptor:td];
                REQUIRE(tex != nil);
                tex.label = label;
                device.AddResidencyAllocation(tex);
                return tex;
            };

            const MTLTextureUsage color_usage =
                interp.colorTextureUsage | MTLTextureUsageShaderRead | MTLTextureUsageRenderTarget;
            const MTLTextureUsage out_usage =
                interp.outputTextureUsage | MTLTextureUsageShaderRead;
            const MTLTextureUsage depth_usage =
                interp.depthTextureUsage | MTLTextureUsageRenderTarget;
            const MTLTextureUsage motion_usage =
                interp.motionTextureUsage | MTLTextureUsageShaderWrite;

            id<MTLTexture> out_tex = make_tex(MTLPixelFormatBGRA8Unorm, out_usage, @"FIFOut");
            id<MTLTexture> depth_tex = make_tex(MTLPixelFormatDepth32Float, depth_usage, @"FIFDepth");
            id<MTLTexture> motion_tex = make_tex(MTLPixelFormatRG16Float, motion_usage, @"FIFMotion");

            NSString* src = @R"(
                #include <metal_stdlib>
                using namespace metal;
                kernel void paint_frame(texture2d<half, access::write> out [[texture(0)]],
                                        constant uint& box_x [[buffer(0)]],
                                        uint2 gid [[thread_position_in_grid]]) {
                    if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
                    bool in_box = (gid.x >= box_x && gid.x < box_x + 160u &&
                                   gid.y >= 400u && gid.y < 560u);
                    half checker = ((gid.x / 32u + gid.y / 32u) & 1u) ? 0.12h : 0.18h;
                    out.write(in_box ? half4(1.0h, 1.0h, 1.0h, 1.0h)
                                     : half4(checker, checker, checker + 0.04h, 1.0h), gid);
                }
                kernel void paint_motion_box(texture2d<half, access::write> out [[texture(0)]],
                                             constant uint& box_x [[buffer(0)]],
                                             constant float2& mv [[buffer(1)]],
                                             uint2 gid [[thread_position_in_grid]]) {
                    if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
                    bool in_box = (gid.x >= box_x && gid.x < box_x + 160u &&
                                   gid.y >= 400u && gid.y < 560u);
                    out.write(in_box ? half4(half(mv.x), half(mv.y), 0.0h, 0.0h)
                                     : half4(0.0h, 0.0h, 0.0h, 0.0h), gid);
                }
            )";
            id<MTLLibrary> lib = device.CompileShaderLibrary(src.UTF8String, "FIFProto");
            REQUIRE(lib != nil);
            NSError* err = nil;
            id<MTLComputePipelineState> pso_frame =
                [mtl_dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"paint_frame"]
                                                       error:&err];
            id<MTLComputePipelineState> pso_motion = [mtl_dev
                newComputePipelineStateWithFunction:[lib newFunctionWithName:@"paint_motion_box"]
                                              error:&err];
            REQUIRE(pso_frame != nil);
            REQUIRE(pso_motion != nil);

            id<MTLTexture> prev_rw = make_tex(
                MTLPixelFormatBGRA8Unorm, color_usage | MTLTextureUsageShaderWrite, @"FIFPrevRW");
            id<MTLTexture> curr_rw = make_tex(
                MTLPixelFormatBGRA8Unorm, color_usage | MTLTextureUsageShaderWrite, @"FIFCurrRW");

            // Test real depth contrast vs flat depth using a fullscreen clear + scissor box clear.
            auto clear_depth_scene = [&](uint32_t box_x) {
                MTLRenderPassDescriptor* dp = [MTLRenderPassDescriptor renderPassDescriptor];
                dp.depthAttachment.texture = depth_tex;
                dp.depthAttachment.loadAction = MTLLoadActionClear;
                dp.depthAttachment.storeAction = MTLStoreActionStore;
                dp.depthAttachment.clearDepth = 0.8;
                Metal::RenderPassKey dkey{};
                dkey.depth.texture = (__bridge void*)depth_tex;
                dkey.depth.has_clear = true;
                REQUIRE(scheduler.BeginMetal4RenderPass(dkey, dp, false) != nil);
                scheduler.EndEncoding();

                // Write nearer depth=0.2 inside the box via a simple depth-only render pass.
                NSString* dsrc = @R"(
                    #include <metal_stdlib>
                    using namespace metal;
                    vertex float4 d_vs(uint vid [[vertex_id]], constant float4& rect [[buffer(0)]]) {
                        float2 uv = float2(vid & 1, (vid >> 1) & 1);
                        float2 p = mix(rect.xy, rect.zw, uv);
                        return float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.2, 1.0);
                    }
                )";
                id<MTLLibrary> dlib = device.CompileShaderLibrary(dsrc.UTF8String, "FIFDepth");
                MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
                rpd.vertexFunction = [dlib newFunctionWithName:@"d_vs"];
                rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                NSError* derr = nil;
                id<MTLRenderPipelineState> dpso =
                    [mtl_dev newRenderPipelineStateWithDescriptor:rpd error:&derr];
                MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
                dsd.depthCompareFunction = MTLCompareFunctionAlways;
                dsd.depthWriteEnabled = YES;
                id<MTLDepthStencilState> dss = [mtl_dev newDepthStencilStateWithDescriptor:dsd];
                if (dpso && dss) {
                    MTLRenderPassDescriptor* dp2 = [MTLRenderPassDescriptor renderPassDescriptor];
                    dp2.depthAttachment.texture = depth_tex;
                    dp2.depthAttachment.loadAction = MTLLoadActionLoad;
                    dp2.depthAttachment.storeAction = MTLStoreActionStore;
                    id<MTLRenderCommandEncoder> enc =
                        [scheduler.GetCommandBuffer() renderCommandEncoderWithDescriptor:dp2];
                    [enc setRenderPipelineState:dpso];
                    [enc setDepthStencilState:dss];
                    const float rect[4] = {float(box_x) / float(kW), 400.0f / float(kH),
                                           float(box_x + 160) / float(kW), 560.0f / float(kH)};
                    [enc setVertexBytes:rect length:sizeof(rect) atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                    [enc endEncoding];
                    scheduler.Finish();
                }
            };

            auto dispatch_frame = [&](id<MTLTexture> tex, uint32_t box_x) {
                id<MTL4ComputeCommandEncoder> ce = scheduler.GetMetal4ComputeEncoder(true);
                REQUIRE(ce != nil);
                [ce setComputePipelineState:pso_frame];
                id<MTL4ArgumentTable> ct = scheduler.GetMetal4ComputeArgTable();
                [ct setTexture:tex.gpuResourceID atIndex:0];
                [ct setAddress:scheduler.WriteMetal4InlineBytes(&box_x, sizeof(box_x)) atIndex:0];
                [ce setArgumentTable:ct];
                [ce dispatchThreadgroups:MTLSizeMake((kW + 15) / 16, (kH + 15) / 16, 1)
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                scheduler.EndEncoding();
            };

            auto dispatch_motion = [&](uint32_t box_x, float mvx, float mvy) {
                id<MTL4ComputeCommandEncoder> ce = scheduler.GetMetal4ComputeEncoder(true);
                REQUIRE(ce != nil);
                [ce setComputePipelineState:pso_motion];
                id<MTL4ArgumentTable> ct = scheduler.GetMetal4ComputeArgTable();
                [ct setTexture:motion_tex.gpuResourceID atIndex:0];
                [ct setAddress:scheduler.WriteMetal4InlineBytes(&box_x, sizeof(box_x)) atIndex:0];
                const float mv[2] = {mvx, mvy};
                [ct setAddress:scheduler.WriteMetal4InlineBytes(mv, sizeof(mv)) atIndex:1];
                [ce setArgumentTable:ct];
                [ce dispatchThreadgroups:MTLSizeMake((kW + 15) / 16, (kH + 15) / 16, 1)
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                scheduler.EndEncoding();
            };

            device.FlushResidencyChanges(scheduler.CompletedTick());

            const NSUInteger row_bytes = kW * 4;
            id<MTLBuffer> rb =
                [mtl_dev newBufferWithLength:row_bytes options:MTLResourceStorageModeShared];
            device.AddResidencyAllocation(rb);
            device.FlushResidencyChanges(scheduler.CompletedTick());

            auto read_span = [&](id<MTLTexture> tex) -> std::pair<int, int> {
                id<MTL4ComputeCommandEncoder> blit = scheduler.GetMetal4BlitEncoder();
                REQUIRE(blit != nil);
                [blit copyFromTexture:tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 480, 0)
                              sourceSize:MTLSizeMake(kW, 1, 1)
                                toBuffer:rb
                       destinationOffset:0
                  destinationBytesPerRow:row_bytes
                destinationBytesPerImage:row_bytes];
                scheduler.Finish();
                const auto* px = static_cast<const uint8_t*>([rb contents]);
                int lo = -1;
                int hi = -1;
                for (NSUInteger x = 0; x < kW; ++x) {
                    if (px[x * 4 + 2] > 180) {
                        if (lo < 0) lo = static_cast<int>(x);
                        hi = static_cast<int>(x);
                    }
                }
                return {lo, hi};
            };

            auto run_m4_seq = [&](uint32_t step_px, float mv_sign, bool real_depth,
                                  float mv_scale) -> std::pair<int, int> {
                for (int f = 0; f < 5; ++f) {
                    const uint32_t bx_prev = 300 + static_cast<uint32_t>(f) * step_px;
                    const uint32_t bx_curr = bx_prev + step_px;
                    if (real_depth) {
                        clear_depth_scene(bx_curr);
                    } else {
                        MTLRenderPassDescriptor* dp = [MTLRenderPassDescriptor renderPassDescriptor];
                        dp.depthAttachment.texture = depth_tex;
                        dp.depthAttachment.loadAction = MTLLoadActionClear;
                        dp.depthAttachment.storeAction = MTLStoreActionStore;
                        dp.depthAttachment.clearDepth = 0.5;
                        Metal::RenderPassKey dkey{};
                        dkey.depth.texture = (__bridge void*)depth_tex;
                        dkey.depth.has_clear = true;
                        (void)scheduler.BeginMetal4RenderPass(dkey, dp, false);
                        scheduler.EndEncoding();
                    }
                    dispatch_frame(prev_rw, bx_prev);
                    dispatch_frame(curr_rw, bx_curr);
                    dispatch_motion(bx_curr, mv_sign * float(step_px), 0.0f);
                    interp.prevColorTexture = prev_rw;
                    interp.colorTexture = curr_rw;
                    interp.depthTexture = depth_tex;
                    interp.motionTexture = motion_tex;
                    interp.outputTexture = out_tex;
                    interp.motionVectorScaleX = mv_scale;
                    interp.motionVectorScaleY = 1.0f;
                    interp.deltaTime = 1.0f / 30.0f;
                    interp.nearPlane = 0.1f;
                    interp.farPlane = 100.0f;
                    interp.fieldOfView = 60.0f;
                    interp.aspectRatio = static_cast<float>(kW) / static_cast<float>(kH);
                    interp.depthReversed = NO;
                    interp.shouldResetHistory = (f == 0) ? YES : NO;
                    if (@available(macOS 27.0, *)) {
                        interp.worldToViewMatrix = matrix_identity_float4x4;
                        interp.viewToClipMatrix = matrix_identity_float4x4;
                    }
                    [interp encodeToCommandBuffer:scheduler.GetMetal4CommandBuffer()];
                    scheduler.Finish();
                }
                return read_span(out_tex);
            };

            const auto [m4_flat_neg_lo, m4_flat_neg_hi] = run_m4_seq(12, -1.0f, false, 1.0f);
            const auto [m4_flat_pos_lo, m4_flat_pos_hi] = run_m4_seq(12, +1.0f, false, 1.0f);
            const auto [m4_dep_neg_lo, m4_dep_neg_hi] = run_m4_seq(12, -1.0f, true, 1.0f);
            const auto [m4_dep_pos_lo, m4_dep_pos_hi] = run_m4_seq(12, +1.0f, true, 1.0f);
            const auto [m4_dep_neg_norm_lo, m4_dep_neg_norm_hi] =
                run_m4_seq(40, -1.0f, true, 1.0f);

            // Also test Metal 3 MTLFXFrameInterpolator (f=4: prev=348, curr=360, mid=354).
            id<MTLFXFrameInterpolator> interp3 = [desc newFrameInterpolatorWithDevice:mtl_dev];
            std::pair<int, int> m3_span{-1, -1};
            if (interp3) {
                for (int f = 0; f < 5; ++f) {
                    const uint32_t bx_prev = 300 + static_cast<uint32_t>(f) * 12;
                    const uint32_t bx_curr = bx_prev + 12;
                    clear_depth_scene(bx_curr);
                    dispatch_frame(prev_rw, bx_prev);
                    dispatch_frame(curr_rw, bx_curr);
                    dispatch_motion(bx_curr, -12.0f, 0.0f);
                    scheduler.Finish();
                    interp3.prevColorTexture = prev_rw;
                    interp3.colorTexture = curr_rw;
                    interp3.depthTexture = depth_tex;
                    interp3.motionTexture = motion_tex;
                    interp3.outputTexture = out_tex;
                    interp3.motionVectorScaleX = 1.0f;
                    interp3.motionVectorScaleY = 1.0f;
                    interp3.deltaTime = 1.0f / 30.0f;
                    interp3.nearPlane = 0.1f;
                    interp3.farPlane = 100.0f;
                    interp3.fieldOfView = 60.0f;
                    interp3.aspectRatio = static_cast<float>(kW) / static_cast<float>(kH);
                    interp3.depthReversed = NO;
                    interp3.shouldResetHistory = (f == 0) ? YES : NO;
                    [interp3 encodeToCommandBuffer:scheduler.GetCommandBuffer()];
                    scheduler.Finish();
                }
                m3_span = read_span(out_tex);
            }

            // f=4 with step=12: prev=348, curr=360 -> expected midpoint=354..513!
            // f=4 with step=40: prev=460, curr=500 -> expected midpoint=480..639!
            UNSCOPED_INFO("M4 flat(-12)=[" << m4_flat_neg_lo << "," << m4_flat_neg_hi
                          << "] flat(+12)=[" << m4_flat_pos_lo << "," << m4_flat_pos_hi
                          << "] depth(-12)=[" << m4_dep_neg_lo << "," << m4_dep_neg_hi
                          << "] depth(+12)=[" << m4_dep_pos_lo << "," << m4_dep_pos_hi
                          << "] depth(-40)=[" << m4_dep_neg_norm_lo << "," << m4_dep_neg_norm_hi
                          << "] M3 depth(-12)=[" << m3_span.first << "," << m3_span.second << "]");
            CHECK(m4_flat_neg_lo >= 340);
            CHECK(m4_dep_neg_lo >= 340);

            device.RemoveResidencyAllocation(prev_rw, 0);
            device.RemoveResidencyAllocation(curr_rw, 0);
            device.RemoveResidencyAllocation(out_tex, 0);
            device.RemoveResidencyAllocation(depth_tex, 0);
            device.RemoveResidencyAllocation(motion_tex, 0);
            device.RemoveResidencyAllocation(rb, 0);
            device.FlushResidencyChanges(scheduler.CompletedTick());
        }
    } else {
        SKIP("MetalFX 4 requires macOS 26.0+.");
    }
}

TEST_CASE("FrameInterpolator GPU optical flow generates accurate midpoint frames",
          "[metal][metalfx]") {
    Metal::Device device;
    REQUIRE(device.IsValid());
    Metal::FrameInterpolator fi{device};
    if (!fi.IsSupported()) {
        SKIP("MetalFX frame interpolation not supported or disabled.");
    }

    @autoreleasepool {
        Metal::Scheduler scheduler{device};
        constexpr u32 kW = 1600;
        constexpr u32 kH = 960;

        NSString* src = @R"(
            #include <metal_stdlib>
            using namespace metal;
            kernel void paint_scene(texture2d<half, access::write> out [[texture(0)]],
                                    constant uint2& box_pos [[buffer(0)]],
                                    uint2 gid [[thread_position_in_grid]]) {
                if (gid.x >= out.get_width() || gid.y >= out.get_height()) return;
                bool in_box = (gid.x >= box_pos.x && gid.x < box_pos.x + 160u &&
                               gid.y >= box_pos.y && gid.y < box_pos.y + 160u);
                half checker = ((gid.x / 32u + gid.y / 32u) & 1u) ? 0.12h : 0.18h;
                out.write(in_box ? half4(1.0h, 1.0h, 1.0h, 1.0h)
                                 : half4(checker, checker, checker + 0.04h, 1.0h), gid);
            }
        )";
        id<MTLLibrary> lib = device.CompileShaderLibrary(src.UTF8String, "FIEndToEnd");
        REQUIRE(lib != nil);
        NSError* err = nil;
        id<MTLComputePipelineState> pso = [device.GetDevice()
            newComputePipelineStateWithFunction:[lib newFunctionWithName:@"paint_scene"]
                                          error:&err];
        REQUIRE(pso != nil);

        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:kW
                                                              height:kH
                                                           mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite |
                   MTLTextureUsageRenderTarget;
        id<MTLTexture> stage = [device.GetDevice() newTextureWithDescriptor:td];
        REQUIRE(stage != nil);
        device.AddResidencyAllocation(stage);

        id<MTLBuffer> rb = [device.GetDevice() newBufferWithLength:kW * 4
                                                           options:MTLResourceStorageModeShared];
        device.AddResidencyAllocation(rb);
        device.FlushResidencyChanges(scheduler.CompletedTick());

        auto paint_and_process = [&](uint32_t bx, uint32_t by) -> id<MTLTexture> {
            const uint32_t pos[2] = {bx, by};
            if (scheduler.SupportsMetal4()) {
                if (@available(macOS 26.0, *)) {
                    id<MTL4ComputeCommandEncoder> ce = scheduler.GetMetal4ComputeEncoder(true);
                    [ce setComputePipelineState:pso];
                    id<MTL4ArgumentTable> ct = scheduler.GetMetal4ComputeArgTable();
                    [ct setTexture:stage.gpuResourceID atIndex:0];
                    [ct setAddress:scheduler.WriteMetal4InlineBytes(pos, sizeof(pos)) atIndex:0];
                    [ce setArgumentTable:ct];
                    [ce dispatchThreadgroups:MTLSizeMake((kW + 15) / 16, (kH + 15) / 16, 1)
                       threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                    scheduler.EndEncoding();
                }
            } else {
                id<MTLComputeCommandEncoder> ce = scheduler.GetComputeEncoder();
                [ce setComputePipelineState:pso];
                [ce setTexture:stage atIndex:0];
                [ce setBytes:pos length:sizeof(pos) atIndex:0];
                [ce dispatchThreadgroups:MTLSizeMake((kW + 15) / 16, (kH + 15) / 16, 1)
                   threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                scheduler.EndEncoding();
            }

            id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kW, kH);
            REQUIRE(target != nil);
            if (scheduler.SupportsMetal4()) {
                if (@available(macOS 26.0, *)) {
                    id<MTL4ComputeCommandEncoder> blit = scheduler.GetMetal4BlitEncoder();
                    [blit copyFromTexture:stage toTexture:target];
                    scheduler.EndEncoding();
                }
            } else {
                id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
                [blit copyFromTexture:stage toTexture:target];
                scheduler.EndEncoding();
            }
            return fi.ProcessNormalizedFrame(scheduler, target, kW, kH, 1.0f / 30.0f);
        };

        // Feed frames 0..4 moving +16 px/frame (f=4: prev=348, curr=364 -> expected mid=356..515).
        id<MTLTexture> last_mid = nil;
        double total_ms = 0.0;
        int timed = 0;
        for (int f = 0; f <= 4; ++f) {
            const auto t0 = std::chrono::steady_clock::now();
            last_mid = paint_and_process(300 + static_cast<uint32_t>(f) * 16, 400);
            scheduler.Finish();
            if (f >= 2) {
                total_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                        .count();
                ++timed;
            }
        }
        REQUIRE(last_mid != nil);

        if (scheduler.SupportsMetal4()) {
            if (@available(macOS 26.0, *)) {
                id<MTL4ComputeCommandEncoder> blit = scheduler.GetMetal4BlitEncoder();
                [blit copyFromTexture:last_mid
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 480, 0)
                              sourceSize:MTLSizeMake(kW, 1, 1)
                                toBuffer:rb
                       destinationOffset:0
                  destinationBytesPerRow:kW * 4
                destinationBytesPerImage:kW * 4];
                scheduler.Finish();
            }
        } else {
            id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
            [blit copyFromTexture:last_mid
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 480, 0)
                          sourceSize:MTLSizeMake(kW, 1, 1)
                            toBuffer:rb
                   destinationOffset:0
              destinationBytesPerRow:kW * 4
            destinationBytesPerImage:kW * 4];
            scheduler.Finish();
        }

        const auto* px = static_cast<const uint8_t*>([rb contents]);
        int lo = -1;
        int hi = -1;
        for (u32 x = 0; x < kW; ++x) {
            if (px[x * 4 + 2] > 180) {
                if (lo < 0) lo = static_cast<int>(x);
                hi = static_cast<int>(x);
            }
        }
        const auto m4 = scheduler.GetMetal4Metrics();
        UNSCOPED_INFO("FrameInterpolator end-to-end 1600x960 avg_ms="
                      << (timed > 0 ? total_ms / timed : 0.0)
                      << " mid_span=[" << lo << ", " << hi << "]"
                      << " expected=[356, 515] handoffs=" << m4.queue_handoffs);
        CHECK(lo >= 350);
        CHECK(lo <= 366);
        CHECK(hi >= 509);
        CHECK(hi <= 525);
        const char* mtl4_fi_env = std::getenv("AZAHAR_METAL_FI_MTL4");
        if (mtl4_fi_env != nullptr && mtl4_fi_env[0] == '1') {
            CHECK(m4.queue_handoffs == 0u);
        }

        fi.ReleaseResources(0);
        device.RemoveResidencyAllocation(stage, 0);
        device.RemoveResidencyAllocation(rb, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}

TEST_CASE("FrameInterpolator detects duplicate 30-FPS cadence cleanly", "[metal][metalfx]") {
    if (@available(macOS 26.0, *)) {
        Metal::Device device;
        REQUIRE(device.IsValid());
        if (!device.SupportsMetalFXFrameInterpolator() &&
            !(device.SupportsMetal4() && device.SupportsMetal4FXFrameInterpolator())) {
            SKIP("MetalFX FrameInterpolator unavailable on this host");
        }

        Metal::Scheduler scheduler{device};
        Metal::FrameInterpolator fi{device};
        REQUIRE(fi.IsSupported());

        constexpr u32 kW = 400;
        constexpr u32 kH = 240;
        MTLTextureDescriptor* sd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:kW
                                                              height:kH
                                                           mipmapped:NO];
        sd.storageMode = MTLStorageModeShared;
        sd.usage = MTLTextureUsageShaderRead;
        id<MTLTexture> stage = [device.GetDevice() newTextureWithDescriptor:sd];
        REQUIRE(stage != nil);
        device.AddResidencyAllocation(stage);

        auto push_frame = [&](u32 rect_x) {
            std::vector<u8> pixels(static_cast<std::size_t>(kW) * kH * 4u, 0);
            for (u32 y = 60; y < 180; ++y) {
                for (u32 x = rect_x; x < std::min(rect_x + 80u, kW); ++x) {
                    const std::size_t i = (static_cast<std::size_t>(y) * kW + x) * 4u;
                    pixels[i + 0] = 240;
                    pixels[i + 1] = 240;
                    pixels[i + 2] = 240;
                    pixels[i + 3] = 255;
                }
            }
            [stage replaceRegion:MTLRegionMake2D(0, 0, kW, kH)
                     mipmapLevel:0
                       withBytes:pixels.data()
                     bytesPerRow:kW * 4u];
            id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kW, kH);
            REQUIRE(target != nil);
            if (scheduler.SupportsMetal4()) {
                if (@available(macOS 26.0, *)) {
                    id<MTL4ComputeCommandEncoder> blit = scheduler.GetMetal4BlitEncoder();
                    [blit copyFromTexture:stage toTexture:target];
                    scheduler.EndEncoding();
                }
            } else {
                id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder();
                [blit copyFromTexture:stage toTexture:target];
                scheduler.EndEncoding();
            }
            (void)fi.ProcessNormalizedFrame(scheduler, target, kW, kH, 1.0f / 60.0f);
            scheduler.Finish();
        };

        // Feed paired duplicate frames simulating a 30-FPS game presented at 60 Hz.
        const u32 xs[] = {40, 40, 80, 80, 120, 120, 160, 160, 200, 200, 240, 240};
        for (u32 x : xs) {
            push_frame(x);
        }
        // Drain the 4-slot cut-state ring by pushing two extra pairs.
        push_frame(280);
        push_frame(280);
        push_frame(300);
        push_frame(300);

        CHECK(fi.GetDetectedDupCount() >= 4u);
        fi.ReleaseResources(0);
        device.RemoveResidencyAllocation(stage, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}

TEST_CASE("FrameInterpolator accepts real Depth32Float_Stencil8 depth source", "[metal][metalfx]") {
    if (@available(macOS 26.0, *)) {
        Metal::Device device;
        REQUIRE(device.IsValid());
        if (!device.SupportsMetalFXFrameInterpolator() &&
            !(device.SupportsMetal4() && device.SupportsMetal4FXFrameInterpolator())) {
            SKIP("MetalFX FrameInterpolator unavailable on this host");
        }

        Metal::Scheduler scheduler{device};
        Metal::FrameInterpolator fi{device};
        REQUIRE(fi.IsSupported());
        fi.SetRealDepthMode(Metal::FrameInterpolator::RealDepthMode::Enabled);

        constexpr u32 kW = 1600;
        constexpr u32 kH = 960;
        MTLTextureDescriptor* dd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                                               width:1024
                                                              height:1664
                                                           mipmapped:NO];
        dd.storageMode = MTLStorageModePrivate;
        dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> depth_src = [device.GetDevice() newTextureWithDescriptor:dd];
        REQUIRE(depth_src != nil);
        device.AddResidencyAllocation(depth_src);
        device.FlushResidencyChanges(scheduler.CompletedTick());

        // Clear depth_src via render pass.
        MTLRenderPassDescriptor* cp = [MTLRenderPassDescriptor renderPassDescriptor];
        cp.depthAttachment.texture = depth_src;
        cp.depthAttachment.loadAction = MTLLoadActionClear;
        cp.depthAttachment.storeAction = MTLStoreActionStore;
        cp.depthAttachment.clearDepth = 0.25;
        cp.stencilAttachment.texture = depth_src;
        cp.stencilAttachment.loadAction = MTLLoadActionClear;
        cp.stencilAttachment.storeAction = MTLStoreActionDontCare;
        cp.stencilAttachment.clearStencil = 0;
        Metal::RenderPassKey ck{};
        ck.depth.texture = (__bridge void*)depth_src;
        ck.depth.has_clear = true;
        ck.stencil.texture = (__bridge void*)depth_src;
        ck.stencil.has_clear = true;
        if (scheduler.SupportsMetal4()) {
            REQUIRE(scheduler.BeginMetal4RenderPass(ck, cp, false) != nil);
        } else {
            REQUIRE(scheduler.BeginRenderPass(ck, cp, false) != nil);
        }
        scheduler.EndEncoding();

        Common::Rectangle<f32> tc{0.0f, 0.0f, 1600.0f / 1664.0f, 960.0f / 1024.0f};
        for (int f = 0; f < 4; ++f) {
            id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kW, kH);
            REQUIRE(target != nil);
            id<MTLTexture> mid = fi.ProcessNormalizedFrame(scheduler, target, kW, kH, 1.0f / 30.0f,
                                                           depth_src, tc, true);
            scheduler.Finish();
            if (f >= 2) {
                CHECK(mid != nil);
            }
        }
        CHECK(fi.GetRealDepthFrameCount() >= 3u);
        fi.ReleaseResources(0);
        device.RemoveResidencyAllocation(depth_src, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}
#endif

#endif // ENABLE_METAL
