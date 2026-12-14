// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#ifdef ENABLE_METAL

#import <Metal/Metal.h>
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
#include <thread>
#include <vector>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <nihstro/inline_assembly.h>
#include "common/file_util.h"
#include "common/settings.h"
#include "video_core/host_shaders/metal_blit_metal.h"
#include "video_core/host_shaders/metal_filter_metal.h"
#include "video_core/host_shaders/metal_present_metal.h"
#include "video_core/host_shaders/metal_sw_raster_metal.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/pica/shader_unit.h"
#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_post_processing.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"
#include "video_core/renderer_metal/pica_to_mtl.h"
#include "video_core/shader/shader_interpreter.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/msl_fs_shader_gen.h"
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
                                      offsetof(Pica::Shader::Generator::FSUniformData, tev_scale));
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

    const bool old_async = Settings::values.async_shader_compilation.GetValue();
    struct AsyncSettingGuard {
        bool restore;
        ~AsyncSettingGuard() {
            Settings::values.async_shader_compilation.SetValue(restore);
        }
    } guard{old_async};
    Settings::values.async_shader_compilation.SetValue(true);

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
            Settings::values.async_shader_compilation.SetValue(old_async);
            std::error_code rm_ec;
            fs::remove_all(temp_dir, rm_ec);
        }
    } guard{
        FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir),
        Settings::values.use_hw_shader.GetValue(),
        Settings::values.use_disk_shader_cache.GetValue(),
        Settings::values.async_shader_compilation.GetValue(),
        temp_shader_dir,
    };

    FileUtil::UpdateUserPath(FileUtil::UserPath::ShaderDir, temp_shader_dir.string());
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_disk_shader_cache.SetValue(true);
    Settings::values.async_shader_compilation.SetValue(false);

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
    const fs::path metallib_path = cache_dir / "0004000000DEAD01.metallib";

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
        Settings::values.async_shader_compilation.SetValue(true);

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
        Settings::values.async_shader_compilation.SetValue(true);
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
    CHECK(logic_op_a.logic_op == LogicOp::Xor);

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

    const bool old_async = Settings::values.async_shader_compilation.GetValue();
    struct AsyncSettingGuard {
        bool restore;
        ~AsyncSettingGuard() {
            Settings::values.async_shader_compilation.SetValue(restore);
        }
    } guard{old_async};
    Settings::values.async_shader_compilation.SetValue(true);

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

#endif // ENABLE_METAL
