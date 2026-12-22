// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#if defined(ENABLE_METAL) && defined(ENABLE_METALFX)

#import <Metal/Metal.h>
#import <MetalFX/MetalFX.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstring>
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_frame_interpolator.h"
#include "video_core/renderer_metal/mtl_motion_vectors.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/shader/generator/msl_shader_gen.h"

namespace {

constexpr const char* kTestFillMSL = R"(
#include <metal_stdlib>
using namespace metal;

struct FillParams {
    float4 bg;
    float4 box_col;
    float box_x0;
    float box_y0;
    float box_x1;
    float box_y1;
};

struct FillVertOut {
    float4 pos [[position]];
    float2 uv;
};

vertex FillVertOut fill_vs(uint vid [[vertex_id]]) {
    FillVertOut out;
    const float2 uv = float2((vid << 1) & 2, vid & 2);
    out.uv = uv;
    out.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return out;
}

fragment half4 fill_fs(FillVertOut in [[stage_in]], constant FillParams& p [[buffer(0)]]) {
    const bool in_box = in.uv.x >= p.box_x0 && in.uv.x < p.box_x1 &&
                        in.uv.y >= p.box_y0 && in.uv.y < p.box_y1;
    return half4(in_box ? p.box_col : p.bg);
}

struct DepthOut {
    float4 pos [[position]];
    float2 uv;
};

vertex DepthOut depth_vs(uint vid [[vertex_id]]) {
    DepthOut out;
    const float2 uv = float2((vid << 1) & 2, vid & 2);
    out.uv = uv;
    out.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return out;
}

fragment float depth_fs(DepthOut in [[stage_in]], constant float& box_x_uv [[buffer(0)]]) {
    // Non-uniform 3DS-like depth gradient (0.85..0.99) + near foreground rectangle (~0.25).
    const bool in_box = in.uv.x >= box_x_uv && in.uv.x <= box_x_uv + 0.12f &&
                        in.uv.y >= 0.30f && in.uv.y <= 0.70f;
    return in_box ? 0.25f : (0.85f + 0.14f * in.uv.y);
}
)";

struct FillParams {
    float bg[4]{};
    float box_col[4]{};
    float box_x0{};
    float box_y0{};
    float box_x1{};
    float box_y1{};
};

void DispatchFill(Metal::Scheduler& scheduler, id<MTLRenderPipelineState> pso,
                  id<MTLTexture> tex, const FillParams& p) {
    MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
    rp.colorAttachments[0].texture = tex;
    rp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    rp.colorAttachments[0].storeAction = MTLStoreActionStore;
    Metal::RenderPassKey key{};
    key.color.texture = (__bridge void*)tex;
    if (@available(macOS 26.0, *)) {
        if (scheduler.SupportsMetal4()) {
            id<MTL4RenderCommandEncoder> enc = scheduler.BeginMetal4RenderPass(key, rp, false);
            REQUIRE(enc != nil);
            [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(tex.width),
                                         static_cast<double>(tex.height), 0.0, 1.0}];
            [enc setScissorRect:MTLScissorRect{0, 0, tex.width, tex.height}];
            [enc setRenderPipelineState:pso];
            id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
            [ft setAddress:scheduler.WriteMetal4InlineBytes(&p, sizeof(p)) atIndex:0];
            [enc setArgumentTable:ft atStages:MTLRenderStageFragment];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            scheduler.EndEncoding();
            return;
        }
    }
    id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(key, rp, false);
    REQUIRE(enc != nil);
    [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(tex.width),
                                 static_cast<double>(tex.height), 0.0, 1.0}];
    [enc setScissorRect:MTLScissorRect{0, 0, tex.width, tex.height}];
    [enc setRenderPipelineState:pso];
    [enc setFragmentBytes:&p length:sizeof(p) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    scheduler.EndEncoding();
}

void EncodeNonUniformDepth(Metal::Scheduler& scheduler, id<MTLRenderPipelineState> rpso,
                           id<MTLDepthStencilState> dss, id<MTLTexture> depth_src,
                           float box_x_uv) {
    MTLRenderPassDescriptor* cp = [MTLRenderPassDescriptor renderPassDescriptor];
    cp.depthAttachment.texture = depth_src;
    cp.depthAttachment.loadAction = MTLLoadActionClear;
    cp.depthAttachment.storeAction = MTLStoreActionStore;
    cp.depthAttachment.clearDepth = 1.0;
    cp.stencilAttachment.texture = depth_src;
    cp.stencilAttachment.loadAction = MTLLoadActionClear;
    cp.stencilAttachment.storeAction = MTLStoreActionStore;
    cp.stencilAttachment.clearStencil = 1;
    Metal::RenderPassKey ck{};
    ck.depth.texture = (__bridge void*)depth_src;
    ck.depth.has_clear = true;
    ck.stencil.texture = (__bridge void*)depth_src;
    ck.stencil.has_clear = true;
    if (@available(macOS 26.0, *)) {
        if (scheduler.SupportsMetal4()) {
            id<MTL4RenderCommandEncoder> enc = scheduler.BeginMetal4RenderPass(ck, cp, false);
            REQUIRE(enc != nil);
            [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(depth_src.width),
                                         static_cast<double>(depth_src.height), 0.0, 1.0}];
            [enc setScissorRect:MTLScissorRect{0, 0, depth_src.width, depth_src.height}];
            [enc setRenderPipelineState:rpso];
            [enc setDepthStencilState:dss];
            id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
            [ft setAddress:scheduler.WriteMetal4InlineBytes(&box_x_uv, sizeof(box_x_uv)) atIndex:0];
            [enc setArgumentTable:ft atStages:MTLRenderStageFragment];
            [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
            scheduler.EndEncoding();
            return;
        }
    }
    id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(ck, cp, false);
    REQUIRE(enc != nil);
    [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(depth_src.width),
                                 static_cast<double>(depth_src.height), 0.0, 1.0}];
    [enc setScissorRect:MTLScissorRect{0, 0, depth_src.width, depth_src.height}];
    [enc setRenderPipelineState:rpso];
    [enc setDepthStencilState:dss];
    [enc setFragmentBytes:&box_x_uv length:sizeof(box_x_uv) atIndex:0];
    [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
    scheduler.EndEncoding();
}

} // namespace

TEST_CASE("FrameInterpolator real Depth32Float_Stencil8 modes and viz overlays",
          "[metal][metalfx]") {
    if (@available(macOS 26.0, *)) {
        Metal::Device device;
        REQUIRE(device.IsValid());
        if (!device.SupportsMetalFXFrameInterpolator() &&
            !(device.SupportsMetal4() && device.SupportsMetal4FXFrameInterpolator())) {
            SKIP("MetalFX FrameInterpolator unavailable on this host");
        }

        Metal::Scheduler scheduler{device};
        id<MTLLibrary> lib = device.CompileShaderLibrary(kTestFillMSL, "fi_test_fill");
        REQUIRE(lib != nil);
        NSError* err = nil;
        MTLRenderPipelineDescriptor* fpd = [[MTLRenderPipelineDescriptor alloc] init];
        fpd.vertexFunction = [lib newFunctionWithName:@"fill_vs"];
        fpd.fragmentFunction = [lib newFunctionWithName:@"fill_fs"];
        fpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> fill_pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:fpd error:&err];
        REQUIRE(fill_pso != nil);

        MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
        rpd.vertexFunction = [lib newFunctionWithName:@"depth_vs"];
        rpd.fragmentFunction = [lib newFunctionWithName:@"depth_fs"];
        rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        rpd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        id<MTLRenderPipelineState> depth_rpso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:rpd error:&err];
        REQUIRE(depth_rpso != nil);

        MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> depth_dss =
            [device.GetDevice() newDepthStencilStateWithDescriptor:dsd];
        REQUIRE(depth_dss != nil);

        // Mirror TextureRuntime's real D32S8 descriptor (incl. PixelFormatView + live stencil view).
        constexpr u32 kW = 400;
        constexpr u32 kH = 240;
        MTLTextureDescriptor* dd = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                         width:256
                                        height:512
                                     mipmapped:NO];
        dd.storageMode = MTLStorageModePrivate;
        dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead |
                   MTLTextureUsagePixelFormatView;
        id<MTLTexture> depth_src = [device.GetDevice() newTextureWithDescriptor:dd];
        REQUIRE(depth_src != nil);
        id<MTLTexture> stencil_view =
            [depth_src newTextureViewWithPixelFormat:MTLPixelFormatX32_Stencil8];
        REQUIRE(stencil_view != nil);
        device.AddResidencyAllocation(depth_src);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        const Common::Rectangle<f32> tc{0.0f, 0.0f, 400.0f / 512.0f, 240.0f / 256.0f};

        auto run_mode = [&](Metal::FrameInterpolator::RealDepthMode dmode,
                            Metal::FrameInterpolator::VizMode vmode, bool flush_each) {
            Metal::FrameInterpolator fi{device};
            REQUIRE(fi.IsSupported());
            fi.SetRealDepthMode(dmode);
            fi.SetVizMode(vmode);
            for (int f = 0; f < 5; ++f) {
                const float box_uv = 0.20f + 0.05f * static_cast<float>(f);
                EncodeNonUniformDepth(scheduler, depth_rpso, depth_dss, depth_src, box_uv);
                id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kW, kH);
                REQUIRE(target != nil);
                FillParams fp{
                    .bg = {0.1f, 0.15f, 0.2f, 1.0f},
                    .box_col = {0.95f, 0.4f, 0.1f, 1.0f},
                    .box_x0 = box_uv,
                    .box_y0 = 0.30f,
                    .box_x1 = box_uv + 0.12f,
                    .box_y1 = 0.70f,
                };
                DispatchFill(scheduler, fill_pso, target, fp);
                id<MTLTexture> mid = fi.ProcessNormalizedFrame(
                    scheduler, target, kW, kH, 1.0f / 30.0f, depth_src, tc, true);
                if (flush_each) {
                    scheduler.Finish();
                } else {
                    scheduler.Flush(false, false);
                }
                if (f >= 2) {
                    CHECK(mid != nil);
                }
            }
            scheduler.Finish();
            if (dmode != Metal::FrameInterpolator::RealDepthMode::Off) {
                CHECK(fi.GetRealDepthFrameCount() >= 4);
            } else {
                CHECK(fi.GetRealDepthFrameCount() == 0);
            }
            fi.ReleaseResources(0);
        };

        run_mode(Metal::FrameInterpolator::RealDepthMode::NormOnly,
                 Metal::FrameInterpolator::VizMode::Depth, false);
        run_mode(Metal::FrameInterpolator::RealDepthMode::Enabled,
                 Metal::FrameInterpolator::VizMode::None, false);
        run_mode(Metal::FrameInterpolator::RealDepthMode::Enabled,
                 Metal::FrameInterpolator::VizMode::MotionVectors, true);
        run_mode(Metal::FrameInterpolator::RealDepthMode::Enabled,
                 Metal::FrameInterpolator::VizMode::CutDup, true);
        run_mode(Metal::FrameInterpolator::RealDepthMode::Enabled,
                 Metal::FrameInterpolator::VizMode::Diff, true);
        run_mode(Metal::FrameInterpolator::RealDepthMode::Enabled,
                 Metal::FrameInterpolator::VizMode::Split, true);

        device.RemoveResidencyAllocation(depth_src, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        (void)stencil_view;
    }
}

TEST_CASE("Geometry motion vector shader compiles and composes cleanly", "[metal][metalfx]") {
    if (@available(macOS 26.0, *)) {
        Metal::Device device;
        REQUIRE(device.IsValid());
        if (@available(macOS 26.0, *)) {
            for (bool clip : {false, true}) {
                for (bool frag_depth : {false, true}) {
                    const std::string src =
                        Pica::Shader::Generator::MSL::GenerateMotionVectorShader(clip, frag_depth);
                    id<MTLLibrary> lib = device.CompileShaderLibrary(
                        src, clip ? (frag_depth ? "t_mv_clip_fd" : "t_mv_clip")
                                  : (frag_depth ? "t_mv_fd" : "t_mv"),
                        Metal::Device::ShaderCompileOptions{
                            .math_mode = Metal::Device::ShaderMathMode::Relaxed});
                    REQUIRE(lib != nil);
                    id<MTLFunction> vf = [lib newFunctionWithName:@"mv_vertex_main"];
                    id<MTLFunction> ff = [lib newFunctionWithName:@"mv_fragment_main"];
                    REQUIRE(vf != nil);
                    REQUIRE(ff != nil);
                    MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
                    rpd.vertexFunction = vf;
                    rpd.fragmentFunction = ff;
                    rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                    rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
                    rpd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
                    NSError* err = nil;
                    id<MTLRenderPipelineState> pso =
                        [device.GetDevice() newRenderPipelineStateWithDescriptor:rpd error:&err];
                    REQUIRE(pso != nil);
                }
            }
        }

        if (!device.SupportsMetalFXFrameInterpolator()) {
            SKIP("MetalFX FrameInterpolator unavailable on this host");
        }
        Metal::Scheduler scheduler{device};
        Metal::FrameInterpolator fi{device};
        fi.SetVizMode(Metal::FrameInterpolator::VizMode::MotionSource);
        constexpr u32 kW = 400;
        constexpr u32 kH = 240;
        MTLTextureDescriptor* md = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                         width:256
                                        height:512
                                     mipmapped:NO];
        md.storageMode = MTLStorageModePrivate;
        md.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> mv_src = [device.GetDevice() newTextureWithDescriptor:md];
        REQUIRE(mv_src != nil);
        device.AddResidencyAllocation(mv_src);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        const Common::Rectangle<f32> tc{400.0f / 512.0f, 0.0f, 0.0f, 240.0f / 256.0f};
        for (int f = 0; f < 4; ++f) {
            id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kW, kH);
            REQUIRE(target != nil);
            id<MTLTexture> mid = fi.ProcessNormalizedFrame(
                scheduler, target, kW, kH, 1.0f / 30.0f, nil, tc, true, mv_src);
            scheduler.Finish();
            if (f >= 2) {
                CHECK(mid != nil);
            }
        }
        CHECK(fi.GetGeoMVFrameCount() >= 3u);
        fi.ReleaseResources(0);
        device.RemoveResidencyAllocation(mv_src, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}

namespace {

float HalfToFloat(u16 h) noexcept {
    const u32 sign = (static_cast<u32>(h) & 0x8000u) << 16;
    const u32 exp = (static_cast<u32>(h) >> 10) & 0x1Fu;
    const u32 mant = static_cast<u32>(h) & 0x3FFu;
    u32 f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            u32 e = 113;
            u32 m = mant;
            while ((m & 0x400u) == 0) {
                m <<= 1;
                --e;
            }
            m &= 0x3FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &f, sizeof(out));
    return out;
}

} // namespace

TEST_CASE("MotionVectorPass replay matches exact polarity, frag_depth, static, and midpoint",
          "[metal][metalfx]") {
    if (@available(macOS 26.0, *)) {
        Metal::Device device;
        REQUIRE(device.IsValid());
        if (!device.SupportsMetalFXFrameInterpolator()) {
            SKIP("MetalFX FrameInterpolator unavailable on this host");
        }
        Metal::Scheduler scheduler{device};

        // Tiny PICA VS bytecode: ADD o0.xyzw, c0.xyzw, v0.xyzw ; END
        const u32 swiz_id = 0xFu | (0x1Bu << 5) | (0x1Bu << 14);
        const u32 add_instr = (0x00u << 26) | (0x00u << 21) | (0x20u << 12) | (0x00u << 7) | 0u;
        const u32 end_instr = (0x22u << 26);
        const std::array<u32, 3> bytecode_words{add_instr, end_instr, swiz_id};

        constexpr u32 kRTW = 240; // landscape rotated: screen H=240
        constexpr u32 kRTH = 400; // landscape rotated: screen W=400
        constexpr u32 kScrW = 400;
        constexpr u32 kScrH = 240;

        // Quad covering [-0.2, 0.2] x [-0.15, 0.15] in NDC (before c0 shift), z = -0.4 -> hw z = 0.4.
        const std::array<float, 6 * 4> verts{{
            -0.2f, -0.15f, -0.4f, 1.0f,
             0.2f, -0.15f, -0.4f, 1.0f,
             0.2f,  0.15f, -0.4f, 1.0f,
            -0.2f, -0.15f, -0.4f, 1.0f,
             0.2f,  0.15f, -0.4f, 1.0f,
            -0.2f,  0.15f, -0.4f, 1.0f,
        }};

        id<MTLBuffer> bytecode_buf =
            [device.GetDevice() newBufferWithBytes:bytecode_words.data()
                                            length:sizeof(bytecode_words)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> vbo_buf =
            [device.GetDevice() newBufferWithBytes:verts.data()
                                            length:sizeof(verts)
                                           options:MTLResourceStorageModeShared];
        id<MTLBuffer> uni_buf =
            [device.GetDevice() newBufferWithLength:4096 options:MTLResourceStorageModeShared];
        id<MTLBuffer> read_mv_buf =
            [device.GetDevice() newBufferWithLength:kRTW * kRTH * 8
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> read_col_buf =
            [device.GetDevice() newBufferWithLength:kScrW * kScrH * 4
                                            options:MTLResourceStorageModeShared];
        REQUIRE(bytecode_buf != nil);
        REQUIRE(vbo_buf != nil);
        REQUIRE(uni_buf != nil);
        REQUIRE(read_mv_buf != nil);
        REQUIRE(read_col_buf != nil);

        MTLTextureDescriptor* dd = [MTLTextureDescriptor
            texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float_Stencil8
                                         width:kRTW
                                        height:kRTH
                                     mipmapped:NO];
        dd.storageMode = MTLStorageModePrivate;
        dd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> depth_src = [device.GetDevice() newTextureWithDescriptor:dd];
        REQUIRE(depth_src != nil);

        device.AddResidencyAllocation(bytecode_buf);
        device.AddResidencyAllocation(vbo_buf);
        device.AddResidencyAllocation(uni_buf);
        device.AddResidencyAllocation(read_mv_buf);
        device.AddResidencyAllocation(read_col_buf);
        device.AddResidencyAllocation(depth_src);
        device.FlushResidencyChanges(scheduler.CompletedTick());

        // Simple constant-depth writer matching either hw_depth (0.4) or frag_depth (0.55).
        constexpr const char* kConstDepthMSL = R"(
#include <metal_stdlib>
using namespace metal;
struct VOut { float4 pos [[position]]; };
vertex VOut dv(constant float4* v [[buffer(0)]], constant float4& shift [[buffer(1)]],
               uint vid [[vertex_id]]) {
    VOut o;
    float4 p = v[vid] + shift;
    o.pos = float4(p.x, p.y, -p.z, p.w);
    return o;
}
struct DFragOut { float depth [[depth(any)]]; };
fragment DFragOut df(VOut in [[stage_in]], constant float2& dso [[buffer(0)]]) {
    return DFragOut{saturate(fma(-in.pos.z, dso.x, dso.y))};
}
)";
        id<MTLLibrary> dlib = device.CompileShaderLibrary(
            kConstDepthMSL, "mv_test_depth",
            Metal::Device::ShaderCompileOptions{.math_mode = Metal::Device::ShaderMathMode::Relaxed});
        REQUIRE(dlib != nil);
        MTLRenderPipelineDescriptor* dpd = [[MTLRenderPipelineDescriptor alloc] init];
        dpd.vertexFunction = [dlib newFunctionWithName:@"dv"];
        dpd.fragmentFunction = [dlib newFunctionWithName:@"df"];
        dpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        dpd.stencilAttachmentPixelFormat = MTLPixelFormatDepth32Float_Stencil8;
        NSError* err = nil;
        id<MTLRenderPipelineState> dpso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:dpd error:&err];
        REQUIRE(dpso != nil);
        MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
        dsd.depthCompareFunction = MTLCompareFunctionAlways;
        dsd.depthWriteEnabled = YES;
        id<MTLDepthStencilState> ddss =
            [device.GetDevice() newDepthStencilStateWithDescriptor:dsd];

        id<MTLLibrary> flib = device.CompileShaderLibrary(kTestFillMSL, "mv_test_fill");
        REQUIRE(flib != nil);
        MTLRenderPipelineDescriptor* fpd = [[MTLRenderPipelineDescriptor alloc] init];
        fpd.vertexFunction = [flib newFunctionWithName:@"fill_vs"];
        fpd.fragmentFunction = [flib newFunctionWithName:@"fill_fs"];
        fpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        id<MTLRenderPipelineState> fill_pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:fpd error:&err];
        REQUIRE(fill_pso != nil);

        Pica::Shader::Generator::VSUniformData vs_data{};
        vs_data.enable_clip1 = 0;
        vs_data.flip_viewport = 1;
        std::memcpy(static_cast<u8*>([uni_buf contents]), &vs_data, sizeof(vs_data));

        auto encode_depth = [&](float shift_y, float depth_scale, float depth_offset) {
            const float shift[4]{0.0f, shift_y, 0.0f, 0.0f};
            const float dso[2]{depth_scale, depth_offset};
            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.depthAttachment.texture = depth_src;
            rp.depthAttachment.loadAction = MTLLoadActionClear;
            rp.depthAttachment.storeAction = MTLStoreActionStore;
            rp.depthAttachment.clearDepth = 1.0;
            rp.stencilAttachment.texture = depth_src;
            rp.stencilAttachment.loadAction = MTLLoadActionClear;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
            rp.stencilAttachment.clearStencil = 0;
            Metal::RenderPassKey rk{};
            rk.depth.texture = (__bridge void*)depth_src;
            rk.depth.has_clear = true;
            rk.stencil.texture = (__bridge void*)depth_src;
            rk.stencil.has_clear = true;
            if (scheduler.SupportsMetal4()) {
                id<MTL4RenderCommandEncoder> e4 = scheduler.BeginMetal4RenderPass(rk, rp, false);
                REQUIRE(e4 != nil);
                [e4 setViewport:MTLViewport{0, 0, kRTW, kRTH, 0, 1}];
                [e4 setScissorRect:MTLScissorRect{0, 0, kRTW, kRTH}];
                [e4 setRenderPipelineState:dpso];
                [e4 setDepthStencilState:ddss];
                id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                [vt setAddress:vbo_buf.gpuAddress atIndex:0];
                [vt setAddress:scheduler.WriteMetal4InlineBytes(shift, sizeof(shift)) atIndex:1];
                [ft setAddress:scheduler.WriteMetal4InlineBytes(dso, sizeof(dso)) atIndex:0];
                [e4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                [e4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                [e4 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                scheduler.EndEncoding();
            } else {
                id<MTLRenderCommandEncoder> e3 = scheduler.BeginRenderPass(rk, rp, false);
                REQUIRE(e3 != nil);
                [e3 setViewport:MTLViewport{0, 0, kRTW, kRTH, 0, 1}];
                [e3 setScissorRect:MTLScissorRect{0, 0, kRTW, kRTH}];
                [e3 setRenderPipelineState:dpso];
                [e3 setDepthStencilState:ddss];
                [e3 setVertexBuffer:vbo_buf offset:0 atIndex:0];
                [e3 setVertexBytes:shift length:sizeof(shift) atIndex:1];
                [e3 setFragmentBytes:dso length:sizeof(dso) atIndex:0];
                [e3 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:6];
                scheduler.EndEncoding();
            }
        };

        auto make_draw = [&](bool use_frag_depth, float depth_scale, float depth_offset,
                             bool uses_alpha_test) {
            Metal::MotionVectorPass::RecordedDraw rec{};
            rec.prog_hash = 0x1234;
            rec.geom_hash = 0x5678;
            rec.vs_uniform_offset = 0;
            rec.vs_pica_uniform_offset = 256;
            rec.index_count = 6;
            rec.binding_count = 1;
            rec.binding_offsets[0] = 0;
            rec.mesh_uniforms.base_vertex = 0;
            rec.mesh_uniforms.attribs[0] = Pica::Shader::Generator::MSL::MeshAttribDesc{
                .binding = 0,
                .offset = 0,
                .stride = 16,
                .format = 3, // FLOAT
                .size = 4,
                .fixed = 0,
            };
            rec.uber_vs_uni.main_offset = 0;
            rec.uber_vs_uni.active_attrib_mask = 1u;
            rec.uber_vs_uni.num_outputs = 1u;
            rec.uber_vs_uni.sanitize_mul = 0u;
            rec.uber_vs_uni.program_size = 2u;
            rec.uber_vs_uni.swizzle_offset = 2u;
            rec.uber_vs_uni.swizzle_size = 1u;
            rec.uber_vs_uni.output_reg_for_slot[0] = 0u;
            rec.uber_vs_uni.vs_output_semantics[0] = {0x00u, 0x01u, 0x02u, 0x03u};
            rec.vp_w = kRTW;
            rec.vp_h = kRTH;
            rec.vp_znear = 0.0;
            rec.vp_zfar = 1.0;
            rec.sc_w = kRTW;
            rec.sc_h = kRTH;
            rec.rt_width = kRTW;
            rec.rt_height = kRTH;
            rec.cull_mode = static_cast<u32>(MTLCullModeNone);
            rec.winding = static_cast<u32>(MTLWindingClockwise);
            rec.primitive_type = static_cast<u32>(MTLPrimitiveTypeTriangle);
            rec.is_indexed = false;
            rec.use_clip_planes = true;
            rec.uses_alpha_test = uses_alpha_test;
            rec.use_frag_depth = use_frag_depth;
            rec.depth_w_buffering = false;
            rec.depth_scale = depth_scale;
            rec.depth_offset = depth_offset;
            rec.stream_cursor = 0;
            rec.uni_cursor = 0;
            rec.stream_buf_size = 4096;
            rec.uni_buf_size = 4096;
            rec.depth_tex = depth_src;
            rec.bytecode_buf = bytecode_buf;
            rec.stream_buf = vbo_buf;
            rec.uni_buf = uni_buf;
            return rec;
        };

        auto read_mv_center = [&](id<MTLTexture> mv_tex) -> std::array<float, 4> {
            id<MTLCommandBuffer> cb = [device.GetCommandQueue() commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:mv_tex
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kRTW, kRTH, 1)
                                toBuffer:read_mv_buf
                       destinationOffset:0
                  destinationBytesPerRow:kRTW * 8
                destinationBytesPerImage:kRTW * kRTH * 8];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const u16* px = static_cast<const u16*>([read_mv_buf contents]);
            u32 nz = 0;
            u32 first_x = 0, first_y = 0;
            for (u32 y = 0; y < kRTH; ++y) {
                for (u32 x = 0; x < kRTW; ++x) {
                    const std::size_t k = (static_cast<std::size_t>(y) * kRTW + x) * 4;
                    if (HalfToFloat(px[k + 2]) > 0.5f) {
                        if (nz == 0) {
                            first_x = x;
                            first_y = y;
                        }
                        ++nz;
                    }
                }
            }
            const std::size_t idx = (static_cast<std::size_t>(kRTH / 2) * kRTW + (kRTW / 2)) * 4;
            const std::array<float, 4> c{HalfToFloat(px[idx + 0]), HalfToFloat(px[idx + 1]),
                                         HalfToFloat(px[idx + 2]), HalfToFloat(px[idx + 3])};
            UNSCOPED_INFO("mv_tex nonzero=" << nz << " first=(" << first_x << "," << first_y
                          << ") center=(" << c[0] << "," << c[1] << "," << c[2] << "," << c[3]
                          << ")");
            return c;
        };

        Metal::MotionVectorPass mv_pass{device};
        Metal::FrameInterpolator fi{device};
        // Rectangle fields are {left, top, right, bottom}; for landscape dv (v=0->x=0, u=0->y=H):
        const Common::Rectangle<f32> full_tc{0.0f, 0.0f, 1.0f, 1.0f};
        bool cut = false;

        // Sanity check: does non-alpha-tested (dss_le) frag_depth write pixels on frame 1 (has_prev=1)?
        {
            Pica::Shader::Generator::VSPicaUniformData ut0{};
            ut0.f[0] = {0.0f, 0.10f, 0.0f, 0.0f};
            std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &ut0, sizeof(ut0));
            encode_depth(0.10f, 0.5f, 0.75f);
            mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, false), ut0);
            (void)mv_pass.Replay(scheduler, depth_src, cut);
            scheduler.Finish();

            Pica::Shader::Generator::VSPicaUniformData ut1{};
            ut1.f[0] = {0.0f, -0.10f, 0.0f, 0.0f};
            std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &ut1, sizeof(ut1));
            encode_depth(-0.10f, 0.5f, 0.75f);
            mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, false), ut1);
            id<MTLTexture> mvt = mv_pass.Replay(scheduler, depth_src, cut);
            scheduler.Finish();
            REQUIRE(mvt != nil);
            const auto mt = read_mv_center(mvt);
            CHECK(mt[0] == Catch::Approx(0.0f).margin(0.002f));
            CHECK(mt[1] == Catch::Approx(-0.10f).margin(0.002f));
            CHECK(mt[2] == Catch::Approx(1.0f).margin(0.01f));
            CHECK(mt[3] == Catch::Approx(0.0f).margin(0.01f));
            mv_pass.Reset();
        }
        // Sanity check: does dss_eq WITHOUT frag_depth (raw hw z = 0.4) write pixels on frame 1?
        {
            Pica::Shader::Generator::VSPicaUniformData ut0{};
            ut0.f[0] = {0.0f, 0.10f, 0.0f, 0.0f};
            std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &ut0, sizeof(ut0));
            encode_depth(0.10f, -1.0f, 0.0f);
            mv_pass.RecordDraw(make_draw(false, -1.0f, 0.0f, true), ut0);
            (void)mv_pass.Replay(scheduler, depth_src, cut);
            scheduler.Finish();

            Pica::Shader::Generator::VSPicaUniformData ut1{};
            ut1.f[0] = {0.0f, -0.10f, 0.0f, 0.0f};
            std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &ut1, sizeof(ut1));
            encode_depth(-0.10f, -1.0f, 0.0f);
            mv_pass.RecordDraw(make_draw(false, -1.0f, 0.0f, true), ut1);
            id<MTLTexture> mvt = mv_pass.Replay(scheduler, depth_src, cut);
            scheduler.Finish();
            REQUIRE(mvt != nil);
            const auto mt = read_mv_center(mvt);
            CHECK(mt[0] == Catch::Approx(0.0f).margin(0.002f));
            CHECK(mt[1] == Catch::Approx(-0.10f).margin(0.002f));
            CHECK(mt[2] == Catch::Approx(1.0f).margin(0.01f));
            CHECK(mt[3] == Catch::Approx(0.0f).margin(0.01f));
            mv_pass.Reset();
        }

        // Frame 0: quad centered at ndc_y = +0.10 (screen x = 0.45 * 400 = 180px).
        // Frag-depth mode maps z_over_w = -0.4 -> depth = fma(-0.4, 0.5, 0.75) = 0.55 (!= hw 0.4).
        Pica::Shader::Generator::VSPicaUniformData u0{};
        u0.f[0] = {0.0f, 0.10f, 0.0f, 0.0f};
        std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &u0, sizeof(u0));
        encode_depth(0.10f, 0.5f, 0.75f);
        mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, true), u0);
        id<MTLTexture> mv0 = mv_pass.Replay(scheduler, depth_src, cut);
        scheduler.Finish();
        REQUIRE(mv0 != nil);
        CHECK(!cut);

        // Frame 1: shift quad to ndc_y = -0.10 (screen x = 0.55 * 400 = 220px, +40px screen-right).
        // Expected depth_src MV: (p_ndc.y - c_ndc.y) * -0.5 = (+0.20) * -0.5 = -0.10, conf=1, static=0.
        Pica::Shader::Generator::VSPicaUniformData u1{};
        u1.f[0] = {0.0f, -0.10f, 0.0f, 0.0f};
        std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &u1, sizeof(u1));
        encode_depth(-0.10f, 0.5f, 0.75f);
        mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, true), u1);
        id<MTLTexture> mv1 = mv_pass.Replay(scheduler, depth_src, cut);
        scheduler.Finish();
        REQUIRE(mv1 != nil);
        const auto m1 = read_mv_center(mv1);
        CHECK(m1[0] == Catch::Approx(0.0f).margin(0.002f));
        CHECK(m1[1] == Catch::Approx(-0.10f).margin(0.002f));
        CHECK(m1[2] == Catch::Approx(1.0f).margin(0.01f)); // proves frag_depth matched dss_eq!
        CHECK(m1[3] == Catch::Approx(0.0f).margin(0.01f));

        // Frame 2: repeat u1 -> must report static (conf=1, is_static=1, mv=0).
        encode_depth(-0.10f, 0.5f, 0.75f);
        mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, true), u1);
        id<MTLTexture> mv2 = mv_pass.Replay(scheduler, depth_src, cut);
        scheduler.Finish();
        REQUIRE(mv2 != nil);
        const auto m2 = read_mv_center(mv2);
        CHECK(m2[0] == Catch::Approx(0.0f).margin(0.002f));
        CHECK(m2[1] == Catch::Approx(0.0f).margin(0.002f));
        CHECK(m2[2] == Catch::Approx(1.0f).margin(0.01f));
        CHECK(m2[3] == Catch::Approx(1.0f).margin(0.01f));

        // End-to-end FI midpoint polarity check: box moves from x=[150,210] (center 180)
        // to x=[190,250] (center 220) -> midpoint orange pixels must center near x=200.
        fi.SetRealDepthMode(Metal::FrameInterpolator::RealDepthMode::Enabled);
        id<MTLTexture> mid = nil;
        const std::array<float, 3> shift_seq{0.10f, -0.10f, -0.10f};
        const std::array<float, 3> box_x0_seq{0.375f, 0.475f, 0.475f};
        for (std::size_t f = 0; f < 3; ++f) {
            Pica::Shader::Generator::VSPicaUniformData u{};
            u.f[0] = {0.0f, shift_seq[f], 0.0f, 0.0f};
            std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &u, sizeof(u));
            encode_depth(shift_seq[f], 0.5f, 0.75f);
            // Only shift on f=0->1; f=2 verifies frame generation after warmup.
            if (f == 0) {
                mv_pass.Reset();
            }
            mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, true), u);
            id<MTLTexture> mv = mv_pass.Replay(scheduler, depth_src, cut);
            id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kScrW, kScrH);
            REQUIRE(target != nil);
            FillParams fp{
                .bg = {0.05f, 0.05f, 0.08f, 1.0f},
                .box_col = {1.0f, 0.5f, 0.0f, 1.0f},
                .box_x0 = box_x0_seq[f],
                .box_y0 = 0.425f,
                .box_x1 = box_x0_seq[f] + 0.15f,
                .box_y1 = 0.575f,
            };
            DispatchFill(scheduler, fill_pso, target, fp);
            mid = fi.ProcessNormalizedFrame(scheduler, target, kScrW, kScrH, 1.0f / 30.0f,
                                            depth_src, full_tc, true, mv);
            scheduler.Finish();
        }
        REQUIRE(mid != nil);
        // Quick centroid check on the stationary final frame (x=[190,250], center ~220).
        {
            id<MTLCommandBuffer> cb = [device.GetCommandQueue() commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:mid
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kScrW, kScrH, 1)
                                toBuffer:read_col_buf
                       destinationOffset:0
                  destinationBytesPerRow:kScrW * 4
                destinationBytesPerImage:kScrW * kScrH * 4];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const u8* bgra = static_cast<const u8*>([read_col_buf contents]);
            double sum_x = 0.0;
            double count = 0.0;
            for (u32 y = 90; y < 150; ++y) {
                for (u32 x = 0; x < kScrW; ++x) {
                    const u8 r = bgra[(y * kScrW + x) * 4 + 2];
                    if (r > 180) {
                        sum_x += static_cast<double>(x);
                        count += 1.0;
                    }
                }
            }
            REQUIRE(count > 100.0);
            const double cx = sum_x / count;
            CHECK(cx > 210.0);
            CHECK(cx < 230.0);
        }

        // Test a live moving frame after warmup: f=3 shifts back left to x=[150,210] (center 180),
        // so midpoint center must land near ~200px (between 180 and 220), NOT >230 or <170.
        {
            Pica::Shader::Generator::VSPicaUniformData u3{};
            u3.f[0] = {0.0f, 0.10f, 0.0f, 0.0f};
            std::memcpy(static_cast<u8*>([uni_buf contents]) + 256, &u3, sizeof(u3));
            encode_depth(0.10f, 0.5f, 0.75f);
            mv_pass.RecordDraw(make_draw(true, 0.5f, 0.75f, true), u3);
            id<MTLTexture> mv3 = mv_pass.Replay(scheduler, depth_src, cut);
            scheduler.Finish();
            const auto m3 = read_mv_center(mv3);
            id<MTLTexture> target = fi.AcquireCurrentColorTarget(scheduler, kScrW, kScrH);
            FillParams fp{
                .bg = {0.05f, 0.05f, 0.08f, 1.0f},
                .box_col = {1.0f, 0.5f, 0.0f, 1.0f},
                .box_x0 = 0.375f,
                .box_y0 = 0.425f,
                .box_x1 = 0.525f,
                .box_y1 = 0.575f,
            };
            DispatchFill(scheduler, fill_pso, target, fp);
            id<MTLTexture> mid_move = fi.ProcessNormalizedFrame(
                scheduler, target, kScrW, kScrH, 1.0f / 30.0f, depth_src, full_tc, true, mv3);
            scheduler.Finish();
            REQUIRE(mid_move != nil);
            id<MTLCommandBuffer> cb = [device.GetCommandQueue() commandBuffer];
            id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
            [blit copyFromTexture:mid_move
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(kScrW, kScrH, 1)
                                toBuffer:read_col_buf
                       destinationOffset:0
                  destinationBytesPerRow:kScrW * 4
                destinationBytesPerImage:kScrW * kScrH * 4];
            [blit endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            const u8* bgra = static_cast<const u8*>([read_col_buf contents]);
            double sum_x = 0.0;
            double count = 0.0;
            u32 min_x = kScrW, max_x = 0;
            std::string row_vis;
            for (u32 x = 140; x <= 260; x += 4) {
                const u8 r = bgra[(120 * kScrW + x) * 4 + 2];
                row_vis += (r > 180) ? '#' : ((r > 60) ? '+' : '.');
            }
            for (u32 y = 90; y < 150; ++y) {
                for (u32 x = 0; x < kScrW; ++x) {
                    const u8 r = bgra[(y * kScrW + x) * 4 + 2];
                    if (r > 180) {
                        sum_x += static_cast<double>(x);
                        count += 1.0;
                        min_x = std::min(min_x, x);
                        max_x = std::max(max_x, x);
                    }
                }
            }
            REQUIRE(count > 100.0);
            const double cx = sum_x / count;
            INFO("Moving box (+1.0) mv3=(" << m3[0] << "," << m3[1] << "," << m3[2] << "," << m3[3]
                 << ") count=" << count << " x=[" << min_x << "," << max_x
                 << "] cx=" << cx << " row140..260=[" << row_vis << "]");
            CHECK(cx > 194.0);
            CHECK(cx < 206.0);
        }

        fi.ReleaseResources(0);
        mv_pass.ReleaseResources(0);
        device.RemoveResidencyAllocation(depth_src, 0);
        device.RemoveResidencyAllocation(read_col_buf, 0);
        device.RemoveResidencyAllocation(read_mv_buf, 0);
        device.RemoveResidencyAllocation(uni_buf, 0);
        device.RemoveResidencyAllocation(vbo_buf, 0);
        device.RemoveResidencyAllocation(bytecode_buf, 0);
        device.FlushResidencyChanges(scheduler.CompletedTick());
    }
}

#endif // ENABLE_METAL && ENABLE_METALFX
