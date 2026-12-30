// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#if defined(ENABLE_METAL)

#import <Metal/Metal.h>
#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <cmath>
#include <cstdint>
#include <vector>
#include "common/math_util.h"
#include "video_core/renderer_metal/mtl_depth_enhancer.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/shader/generator/msl_shader_gen.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"

namespace {

constexpr const char* kTestEnhanceSceneMSL = R"(
#include <metal_stdlib>
using namespace metal;

struct SceneOut {
    float4 pos [[position]];
    float2 uv;
};

vertex SceneOut scene_vs(uint vid [[vertex_id]]) {
    SceneOut out;
    const float2 uv = float2((vid << 1) & 2, vid & 2);
    out.uv = uv;
    out.pos = float4(uv * float2(2.0f, -2.0f) + float2(-1.0f, 1.0f), 0.0f, 1.0f);
    return out;
}

fragment float4 color_fs(SceneOut in [[stage_in]]) {
    // Uniform mid-gray scene so effect deltas are easy to assert directly.
    return float4(0.55f, 0.55f, 0.55f, 1.0f);
}

// Synthetic hyperbolic depth (k = 100): d = k*(z-1)/(z*(k-1)) for z in [1, 100].
static float eye_to_d(float z) {
    const float k = 100.0f;
    return clamp((k * (z - 1.0f)) / max(z * (k - 1.0f), 1e-4f), 0.0f, 1.0f);
}

struct DepthFragOut {
    float depth [[depth(any)]];
};

fragment DepthFragOut depth_fs(SceneOut in [[stage_in]]) {
    // Match 3DS landscape depth-texcoord convention: p00=(0,0), du_x=(0,1), du_y=(1,0).
    const float x = in.uv.y;
    const float y = in.uv.x;
    DepthFragOut out;

    // Top-right band: sky (cleared to 1.0)
    if (y < 0.20f && x > 0.55f) {
        out.depth = 1.0f;
        return out;
    }
    // Bottom-right corner: very near UI quad (z_lin < 0.002)
    if (y > 0.80f && x > 0.78f) {
        out.depth = eye_to_d(1.05f);
        return out;
    }
    // Detached foreground sphere-ish dome on left (centered at 0.28, 0.55, radius 0.14)
    const float2 sp = (float2(x, y) - float2(0.28f, 0.55f)) * float2(1.0f, 0.6f);
    const float r2 = dot(sp, sp);
    if (r2 < 0.12f * 0.12f) {
        const float h = sqrt(max(0.0f, 0.12f * 0.12f - r2));
        out.depth = eye_to_d(6.0f - h * 18.0f);
        return out;
    }
    // Right half: flat back wall at z = 18 with a perpendicular side wall curving forward
    // creating a 90-degree concave corner along x = 0.68.
    if (x > 0.50f && x < 0.68f && y >= 0.25f && y <= 0.75f) {
        const float t = (0.68f - x) / 0.18f;
        out.depth = eye_to_d(18.0f - t * 6.0f);
        return out;
    }
    // Default flat back wall facing camera at z = 18.
    out.depth = eye_to_d(18.0f);
    return out;
}
)";

struct PixelRGBA {
    uint8_t b, g, r, a;
    float luma() const noexcept {
        return (0.2126f * r + 0.7152f * g + 0.0722f * b) / 255.0f;
    }
};

id<MTLTexture> MakeColorTex(id<MTLDevice> dev, uint32_t w, uint32_t h) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:desc];
}

id<MTLTexture> MakeDepthTex(id<MTLDevice> dev, uint32_t w, uint32_t h) {
    MTLTextureDescriptor* desc =
        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                           width:w
                                                          height:h
                                                       mipmapped:NO];
    desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
    desc.storageMode = MTLStorageModePrivate;
    return [dev newTextureWithDescriptor:desc];
}

void RenderSyntheticScene(Metal::Device& device, Metal::Scheduler& scheduler,
                          id<MTLTexture> color_tex, id<MTLTexture> depth_tex) {
    id<MTLLibrary> lib = device.CompileShaderLibrary(kTestEnhanceSceneMSL, "test_enhance_scene");
    REQUIRE(lib != nil);
    id<MTLFunction> vs = [lib newFunctionWithName:@"scene_vs"];
    id<MTLFunction> cfs = [lib newFunctionWithName:@"color_fs"];
    id<MTLFunction> dfs = [lib newFunctionWithName:@"depth_fs"];

    MTLRenderPipelineDescriptor* cpd = [[MTLRenderPipelineDescriptor alloc] init];
    cpd.vertexFunction = vs;
    cpd.fragmentFunction = cfs;
    cpd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
    NSError* err = nil;
    id<MTLRenderPipelineState> cpso =
        [device.GetDevice() newRenderPipelineStateWithDescriptor:cpd error:&err];
    REQUIRE(cpso != nil);

    MTLRenderPipelineDescriptor* dpd = [[MTLRenderPipelineDescriptor alloc] init];
    dpd.vertexFunction = vs;
    dpd.fragmentFunction = dfs;
    dpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
    id<MTLRenderPipelineState> dpso =
        [device.GetDevice() newRenderPipelineStateWithDescriptor:dpd error:&err];
    REQUIRE(dpso != nil);

    MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
    dsd.depthCompareFunction = MTLCompareFunctionAlways;
    dsd.depthWriteEnabled = YES;
    id<MTLDepthStencilState> dss = [device.GetDevice() newDepthStencilStateWithDescriptor:dsd];

    MTLRenderPassDescriptor* cp = [MTLRenderPassDescriptor renderPassDescriptor];
    cp.colorAttachments[0].texture = color_tex;
    cp.colorAttachments[0].loadAction = MTLLoadActionDontCare;
    cp.colorAttachments[0].storeAction = MTLStoreActionStore;
    Metal::RenderPassKey ckey{};
    ckey.color.texture = (__bridge void*)color_tex;
    if (id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(ckey, cp, false)) {
        [enc setRenderPipelineState:cpso];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.EndEncoding();
    }

    MTLRenderPassDescriptor* dp = [MTLRenderPassDescriptor renderPassDescriptor];
    dp.depthAttachment.texture = depth_tex;
    dp.depthAttachment.loadAction = MTLLoadActionDontCare;
    dp.depthAttachment.storeAction = MTLStoreActionStore;
    Metal::RenderPassKey dkey{};
    dkey.depth.texture = (__bridge void*)depth_tex;
    if (id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(dkey, dp, false)) {
        [enc setRenderPipelineState:dpso];
        [enc setDepthStencilState:dss];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        scheduler.EndEncoding();
    }
}

std::vector<PixelRGBA> ReadbackBGRA(Metal::Device& device, Metal::Scheduler& scheduler,
                                    id<MTLTexture> tex) {
    const uint32_t w = static_cast<uint32_t>(tex.width);
    const uint32_t h = static_cast<uint32_t>(tex.height);
    const NSUInteger bpr = static_cast<NSUInteger>(w) * 4u;
    const NSUInteger bytes = bpr * h;
    id<MTLBuffer> buf = [device.GetDevice() newBufferWithLength:bytes
                                                        options:MTLResourceStorageModeShared];
    REQUIRE(buf != nil);
    device.AddResidencyAllocation(buf);
    device.FlushResidencyChanges(scheduler.CompletedTick());
    if (id<MTLBlitCommandEncoder> be = scheduler.GetBlitEncoder()) {
        [be copyFromTexture:tex
                         sourceSlice:0
                         sourceLevel:0
                        sourceOrigin:MTLOriginMake(0, 0, 0)
                          sourceSize:MTLSizeMake(w, h, 1)
                            toBuffer:buf
                   destinationOffset:0
              destinationBytesPerRow:bpr
            destinationBytesPerImage:bytes];
        scheduler.EndEncoding();
    }
    scheduler.Finish();
    std::vector<PixelRGBA> out(static_cast<std::size_t>(w) * h);
    std::memcpy(out.data(), [buf contents], bytes);
    device.RemoveResidencyAllocation(buf, 0);
    return out;
}

PixelRGBA SamplePx(const std::vector<PixelRGBA>& img, uint32_t w, uint32_t h, float u, float v) {
    const uint32_t x = std::min<uint32_t>(w - 1, static_cast<uint32_t>(std::lround(u * (w - 1))));
    const uint32_t y = std::min<uint32_t>(h - 1, static_cast<uint32_t>(std::lround(v * (h - 1))));
    return img[static_cast<std::size_t>(y) * w + x];
}

} // namespace

TEST_CASE("DepthEnhancer reconstructs normals, GTAO, rim, fog, and outlines cleanly",
          "[enhanced][metal]") {
    Metal::Device device{};
    REQUIRE(device.IsValid());
    Metal::Scheduler scheduler{device};
    Metal::DepthEnhancer enhancer{device};
    REQUIRE(enhancer.IsSupported());

    constexpr uint32_t W = 256;
    constexpr uint32_t H = 160;
    id<MTLTexture> color_tex = MakeColorTex(device.GetDevice(), W, H);
    id<MTLTexture> depth_tex = MakeDepthTex(device.GetDevice(), W, H);
    REQUIRE(color_tex != nil);
    REQUIRE(depth_tex != nil);
    device.AddResidencyAllocation(color_tex);
    device.AddResidencyAllocation(depth_tex);
    device.FlushResidencyChanges(scheduler.CompletedTick());

    RenderSyntheticScene(device, scheduler, color_tex, depth_tex);
    // Unflipped full-frame texcoords (left=0, top=1, right=1, bottom=0) in landscape orientation.
    const Common::Rectangle<f32> tc{0.0f, 1.0f, 1.0f, 0.0f};

    SECTION("Disabled enhancer passes input texture straight through") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = false;
        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        REQUIRE(out == color_tex);
    }

    SECTION("Normal reconstruction faces camera on flat wall and masks sky/near UI") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.ssao_enabled = false;
        cfg.rim_enabled = false;
        cfg.fog_enabled = false;
        cfg.outline_enabled = false;
        cfg.sun_shadows_enabled = false;
        cfg.relight_enabled = false;
        cfg.bloom_enabled = false;
        cfg.dof_enabled = false;
        cfg.kuwahara_enabled = false;
        cfg.grade_strength = 0.0f;
        cfg.viz_mode = Metal::DepthEnhancerConfig::VizMode::Normals;

        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        REQUIRE(out != nil);
        REQUIRE(out != color_tex);
        const auto px = ReadbackBGRA(device, scheduler, out);

        // Flat back wall normal = (0, 0, -1) -> viz rgb = (0.5, 0.5, 1.0).
        const auto wall = SamplePx(px, W, H, 0.85f, 0.50f);
        CHECK(static_cast<int>(wall.r) == Catch::Approx(128).margin(6));
        CHECK(static_cast<int>(wall.g) == Catch::Approx(128).margin(6));
        CHECK(static_cast<int>(wall.b) > 235);

        // Sky pixel is explicitly masked dark blue (0.05, 0.05, 0.10).
        const auto sky = SamplePx(px, W, H, 0.80f, 0.10f);
        CHECK(static_cast<int>(sky.r) < 30);
        CHECK(static_cast<int>(sky.g) < 30);
        CHECK(static_cast<int>(sky.b) < 45);

        // Near UI pixel is masked out (alpha=0 -> (0.5, 0.5, 1.0) * 0.25 = luma 0.13455).
        const auto ui = SamplePx(px, W, H, 0.90f, 0.90f);
        CHECK(ui.luma() == Catch::Approx(0.1345f).margin(0.02f));
    }

    SECTION("GTAO darkens concave corner while preserving open wall, sky, and UI") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.ssao_enabled = true;
        cfg.ssao_strength = 1.4f;
        cfg.ssao_radius = 1.5f;
        cfg.sun_shadows_enabled = false;
        cfg.relight_enabled = false;
        cfg.bloom_enabled = false;
        cfg.dof_enabled = false;
        cfg.kuwahara_enabled = false;
        cfg.grade_strength = 0.0f;
        cfg.rim_enabled = false;
        cfg.fog_enabled = false;
        cfg.outline_enabled = false;

        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        const auto px = ReadbackBGRA(device, scheduler, out);

        const auto open_wall = SamplePx(px, W, H, 0.88f, 0.50f);
        const auto corner = SamplePx(px, W, H, 0.675f, 0.50f);
        const auto sky = SamplePx(px, W, H, 0.80f, 0.10f);
        const auto ui = SamplePx(px, W, H, 0.90f, 0.90f);

        CHECK(corner.luma() < open_wall.luma() - 0.015f);
        CHECK(open_wall.luma() == Catch::Approx(0.55f).margin(0.03f));
        CHECK(sky.luma() == Catch::Approx(0.55f).margin(0.02f));
        CHECK(ui.luma() == Catch::Approx(0.55f).margin(0.02f));
    }

    SECTION("Rim light brightens grazing sphere edge and masks sky and UI") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.ssao_enabled = false;
        cfg.rim_enabled = true;
        cfg.rim_strength = 1.2f;
        cfg.rim_angle_deg = 135.0f;
        cfg.rim_color[0] = 1.0f;
        cfg.rim_color[1] = 0.85f;
        cfg.rim_color[2] = 0.5f;
        cfg.sun_shadows_enabled = false;
        cfg.relight_enabled = false;
        cfg.bloom_enabled = false;
        cfg.dof_enabled = false;
        cfg.kuwahara_enabled = false;
        cfg.grade_strength = 0.0f;
        cfg.fog_enabled = false;
        cfg.outline_enabled = false;

        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        const auto px = ReadbackBGRA(device, scheduler, out);

        const auto open_wall = SamplePx(px, W, H, 0.88f, 0.50f);
        const auto sky = SamplePx(px, W, H, 0.80f, 0.10f);
        const auto ui = SamplePx(px, W, H, 0.90f, 0.90f);

        // Scan upper-left quadrant of the dome for rim boost.
        float max_dome_luma = 0.0f;
        for (uint32_t y = static_cast<uint32_t>(0.36f * H); y <= static_cast<uint32_t>(0.56f * H);
             ++y) {
            for (uint32_t x = static_cast<uint32_t>(0.15f * W); x <= static_cast<uint32_t>(0.30f * W);
                 ++x) {
                max_dome_luma = std::max(max_dome_luma, px[static_cast<std::size_t>(y) * W + x].luma());
            }
        }
        CHECK(max_dome_luma > open_wall.luma() + 0.06f);
        CHECK(sky.luma() == Catch::Approx(0.55f).margin(0.02f));
        CHECK(ui.luma() == Catch::Approx(0.55f).margin(0.02f));
    }

    SECTION("Depth fog tints distant wall more than foreground dome") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.ssao_enabled = false;
        cfg.rim_enabled = false;
        cfg.fog_enabled = true;
        cfg.fog_start = 0.05f;
        cfg.fog_end = 0.30f;
        cfg.fog_strength = 0.85f;
        cfg.fog_color[0] = 0.2f;
        cfg.fog_color[1] = 0.5f;
        cfg.fog_color[2] = 1.0f;
        cfg.sun_shadows_enabled = false;
        cfg.relight_enabled = false;
        cfg.bloom_enabled = false;
        cfg.dof_enabled = false;
        cfg.kuwahara_enabled = false;
        cfg.grade_strength = 0.0f;
        cfg.outline_enabled = false;

        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        const auto px = ReadbackBGRA(device, scheduler, out);

        const auto fg = SamplePx(px, W, H, 0.28f, 0.55f);
        const auto bg = SamplePx(px, W, H, 0.85f, 0.50f);
        const auto sky = SamplePx(px, W, H, 0.80f, 0.10f);

        CHECK(static_cast<int>(bg.b) - static_cast<int>(bg.r) > 60);
        CHECK(fg.b == Catch::Approx(fg.r).margin(10));
        CHECK(sky.b == Catch::Approx(sky.r).margin(5));
    }

    SECTION("Depth outline darkens foreground silhouette without haloing background") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.ssao_enabled = false;
        cfg.rim_enabled = false;
        cfg.fog_enabled = false;
        cfg.outline_enabled = true;
        cfg.outline_strength = 0.9f;
        cfg.outline_threshold = 0.08f;
        cfg.sun_shadows_enabled = false;
        cfg.relight_enabled = false;
        cfg.bloom_enabled = false;
        cfg.dof_enabled = false;
        cfg.kuwahara_enabled = false;
        cfg.grade_strength = 0.0f;

        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        const auto px = ReadbackBGRA(device, scheduler, out);

        // Scan horizontal line across right edge of the foreground sphere.
        const uint32_t row = static_cast<uint32_t>(0.55f * H);
        float min_edge_luma = 1.0f;
        for (uint32_t x = static_cast<uint32_t>(0.36f * W); x <= static_cast<uint32_t>(0.44f * W);
             ++x) {
            min_edge_luma = std::min(min_edge_luma, px[static_cast<std::size_t>(row) * W + x].luma());
        }
        const auto sky = SamplePx(px, W, H, 0.80f, 0.10f);
        // Foreground outline mixes linear 0.55 toward 0.12x at 0.9 strength -> ~0.26 sRGB.
        CHECK(min_edge_luma < 0.30f);
        // Background wall just outside the dome right edge stays completely halo-free.
        const auto bg_outside = SamplePx(px, W, H, 0.48f, 0.55f);
        CHECK(bg_outside.luma() == Catch::Approx(0.55f).margin(0.02f));
        CHECK(sky.luma() == Catch::Approx(0.55f).margin(0.02f));
    }

    SECTION("Full Remake stack (sun shadows, relight, bloom, DoF, Kuwahara, split) runs cleanly") {
        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.sun_shadows_enabled = true;
        cfg.sun_shadow_strength = 0.80f;
        cfg.sun_shadow_length = 1.6f;
        cfg.sun_azimuth_deg = 215.0f;
        cfg.sun_elevation_deg = 32.0f;
        cfg.relight_enabled = true;
        cfg.relight_strength = 0.65f;
        cfg.bloom_enabled = true;
        cfg.bloom_strength = 0.25f;
        cfg.dof_enabled = true;
        cfg.dof_strength = 0.45f;
        cfg.kuwahara_enabled = true;
        cfg.kuwahara_radius = 2.0f;
        cfg.split_enabled = true;
        cfg.split_pos = 0.5f;

        id<MTLTexture> out = enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg);
        REQUIRE(out != nil);
        REQUIRE(out != color_tex);
        const auto px = ReadbackBGRA(device, scheduler, out);

        // Left half of split-screen stays original mid-gray (0.55).
        const auto left_orig = SamplePx(px, W, H, 0.10f, 0.50f);
        CHECK(left_orig.luma() == Catch::Approx(0.55f).margin(0.02f));
        // Divider line is yellow (R high, G high, B low).
        const auto divider = px[static_cast<std::size_t>(H / 2) * W + (W / 2)];
        CHECK(static_cast<int>(divider.r) > 220);
        CHECK(static_cast<int>(divider.g) > 200);
        CHECK(static_cast<int>(divider.b) < 90);
        // Near UI on right half stays cleanly masked.
        const auto ui_right = SamplePx(px, W, H, 0.90f, 0.90f);
        CHECK(ui_right.luma() == Catch::Approx(0.55f).margin(0.04f));
    }

    SECTION("3D shadow map shader compiles and composite samples shadow_map accurately") {
        // 1. Verify GenerateShadowMapShader() compiles cleanly and uses aligned landscape NDC.
        const std::string sm_src = Pica::Shader::Generator::MSL::GenerateShadowMapShader();
        CHECK(sm_src.find("float2(fb_ndc.y, fb_ndc.x)") != std::string::npos);
        id<MTLLibrary> sm_lib = device.CompileShaderLibrary(
            sm_src, "test_pica_shadow_map",
            Metal::Device::ShaderCompileOptions{.math_mode = Metal::Device::ShaderMathMode::Relaxed});
        REQUIRE(sm_lib != nil);
        id<MTLFunction> sm_vs = [sm_lib newFunctionWithName:@"shadow_vertex_main"];
        REQUIRE(sm_vs != nil);

        const std::string sm_alpha_src =
            Pica::Shader::Generator::MSL::GenerateShadowMapShader(true);
        id<MTLLibrary> sm_alpha_lib = device.CompileShaderLibrary(
            sm_alpha_src, "test_pica_shadow_map_alpha",
            Metal::Device::ShaderCompileOptions{.math_mode = Metal::Device::ShaderMathMode::Relaxed});
        REQUIRE(sm_alpha_lib != nil);
        REQUIRE([sm_alpha_lib newFunctionWithName:@"shadow_alpha_vertex_main"] != nil);
        REQUIRE([sm_alpha_lib newFunctionWithName:@"shadow_alpha_fragment_main"] != nil);

        // 2. Verify ShadowMapParams::Build constructs an orthonormal light basis.
        const Metal::ShadowMapParams sp = Metal::ShadowMapParams::Build(
            W, H, true, 50.0f, 100.0f, 215.0f, 36.0f, 18.0f, 40.0f, 0.9990f);
        auto dot3 = [](const float* a, const float* b) {
            return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
        };
        CHECK(dot3(sp.light_right, sp.light_right) == Catch::Approx(1.0f).margin(1e-4f));
        CHECK(dot3(sp.light_up, sp.light_up) == Catch::Approx(1.0f).margin(1e-4f));
        CHECK(dot3(sp.light_fwd, sp.light_fwd) == Catch::Approx(1.0f).margin(1e-4f));
        CHECK(dot3(sp.light_right, sp.light_up) == Catch::Approx(0.0f).margin(1e-4f));
        CHECK(dot3(sp.light_right, sp.light_fwd) == Catch::Approx(0.0f).margin(1e-4f));
        CHECK(dot3(sp.light_up, sp.light_fwd) == Catch::Approx(0.0f).margin(1e-4f));
        CHECK(sp.inv_half_extent > 0.0f);
        CHECK(sp.inv_depth_span > 0.0f);
        const float texel_sz = (2.0f * (1.0f / sp.inv_half_extent)) / 1536.0f;
        CHECK(std::abs(std::remainder(sp.light_right[3], texel_sz)) < 1e-4f);
        CHECK(std::abs(std::remainder(sp.light_up[3], texel_sz)) < 1e-4f);

        // 3. Synthetic shadow map: left half occluded (0.05), right half unoccluded (0.98).
        constexpr uint32_t SM = 64;
        MTLTextureDescriptor* smd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:SM
                                                              height:SM
                                                           mipmapped:NO];
        smd.usage = MTLTextureUsageShaderRead;
        smd.storageMode = MTLStorageModeShared;
        id<MTLTexture> sm_tex = [device.GetDevice() newTextureWithDescriptor:smd];
        REQUIRE(sm_tex != nil);
        std::vector<float> sm_data(SM * SM);
        for (uint32_t y = 0; y < SM; ++y) {
            for (uint32_t x = 0; x < SM; ++x) {
                sm_data[y * SM + x] = (x < SM / 2) ? 0.05f : 0.98f;
            }
        }
        [sm_tex replaceRegion:MTLRegionMake2D(0, 0, SM, SM)
                  mipmapLevel:0
                    withBytes:sm_data.data()
                  bytesPerRow:SM * sizeof(float)];
        device.AddResidencyAllocation(sm_tex);
        device.FlushResidencyChanges(scheduler.CompletedTick());

        // Head-on ortho basis so screen X maps directly to shadow-map U.
        Metal::ShadowMapParams ortho{};
        ortho.light_right[0] = 1.0f;
        ortho.light_up[1] = 1.0f;
        ortho.light_fwd[2] = 1.0f;
        ortho.light_fwd[3] = 18.0f;
        ortho.tan_half_fov[0] = sp.tan_half_fov[0];
        ortho.tan_half_fov[1] = sp.tan_half_fov[1];
        ortho.far_near_ratio = 100.0f;
        ortho.center_z = 18.0f;
        ortho.inv_half_extent = 1.0f / 20.0f;
        ortho.depth_half = 30.0f;
        ortho.inv_depth_span = 1.0f / 60.0f;
        ortho.sky_threshold = 0.9990f;
        ortho.is_landscape = 1u;

        Metal::DepthEnhancerConfig cfg{};
        cfg.enabled = true;
        cfg.shadow_mode = 1u;
        cfg.sun_shadows_enabled = true;
        cfg.sun_shadow_strength = 1.0f;
        cfg.sun_azimuth_deg = 270.0f;
        cfg.sun_elevation_deg = 8.0f;
        cfg.ssao_enabled = false;
        cfg.relight_enabled = false;
        cfg.rim_enabled = false;
        cfg.fog_enabled = false;
        cfg.outline_enabled = false;
        cfg.bloom_enabled = false;
        cfg.dof_enabled = false;
        cfg.kuwahara_enabled = false;
        cfg.grade_strength = 0.0f;
        cfg.viz_mode = Metal::DepthEnhancerConfig::VizMode::SunShadow;

        id<MTLTexture> out =
            enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg, sm_tex, &ortho);
        REQUIRE(out != nil);
        const auto px = ReadbackBGRA(device, scheduler, out);
        // Flat back wall at x=0.10 sits inside left occluded half; x=0.88 inside right lit half.
        const auto shadowed = SamplePx(px, W, H, 0.10f, 0.20f);
        const auto lit = SamplePx(px, W, H, 0.88f, 0.50f);
        const auto sky = SamplePx(px, W, H, 0.80f, 0.10f);
        CHECK(shadowed.luma() < 0.10f);
        CHECK(lit.luma() > 0.90f);
        CHECK(sky.luma() > 0.95f);

        // Passing nil shadow_map_tex gracefully bypasses 3D sampling without crashing.
        id<MTLTexture> out_nil =
            enhancer.Process(scheduler, color_tex, W, H, depth_tex, tc, true, cfg, nil, nullptr);
        REQUIRE(out_nil != nil);

        scheduler.Finish();
        device.RemoveResidencyAllocation(sm_tex, 0);
    }

    scheduler.Finish();
    enhancer.ReleaseResources(0);
    device.RemoveResidencyAllocation(color_tex, 0);
    device.RemoveResidencyAllocation(depth_tex, 0);
}

TEST_CASE("Metal mesh subdivision compiles, preserves flat/UI, and curves smooth geometry",
          "[enhanced][subdiv]") {
    using namespace Pica::Shader::Generator::MSL;

    static_assert(sizeof(MeshDrawUniforms) == 32 + 16 * 32);
    CHECK(MeshSubdivTrisPerThreadgroup(0) == 32u);
    CHECK(MeshSubdivTrisPerThreadgroup(1) == 32u);
    CHECK(MeshSubdivTrisPerThreadgroup(2) == 16u);
    CHECK(MeshSubdivTrisPerThreadgroup(3) == 8u);

    Metal::Device device;
    if (!device.IsValid() || !device.SupportsMeshShaders()) {
        SKIP("Metal mesh shaders unavailable on this device");
    }
    Metal::Scheduler scheduler{device};

    // 1. All 3 subdivision levels of GenerateUberMeshShader and GenerateMeshShader must compile
    //    cleanly under Metal (verifying max_verts, max_prims, and <=32KB output memory limits).
    for (u32 level = 1; level <= 3; ++level) {
        const std::string uber_src = GenerateUberMeshShader(true, level);
        CHECK(uber_src.find("emit_subdiv_triangle") != std::string::npos);
        id<MTLLibrary> lib =
            device.CompileShaderLibrary(uber_src, "test_uber_subdiv_l" + std::to_string(level));
        REQUIRE(lib != nil);
        CHECK([lib newFunctionWithName:@"mesh_main"] != nil);
    }

    // 2. Specialized GenerateMeshShader compiles across all 3 levels (and level 0 stays clean).
    {
        Pica::RegsInternal regs{};
        Pica::ShaderSetup setup{};
        // Minimal END instruction (opcode 0x22 << 26)
        setup.UpdateProgramCode(0, 0x22u << 26u);
        regs.lighting.disable.Assign(0);
        regs.rasterizer.vs_output_total.Assign(3);
        regs.vs.output_mask.Assign(0b111);
        Pica::Shader::Generator::PicaVSConfig cfg{regs, setup};
        const std::string base_src = GenerateMeshShader(setup, cfg, true, false, 0, 0, 0);
        CHECK(base_src.find("emit_subdiv_triangle") == std::string::npos);
        for (u32 level = 1; level <= 3; ++level) {
            const std::string spec_src = GenerateMeshShader(setup, cfg, true, false, 0, 0, level);
            id<MTLLibrary> lib = device.CompileShaderLibrary(
                spec_src, "test_spec_subdiv_l" + std::to_string(level));
            REQUIRE(lib != nil);
            CHECK([lib newFunctionWithName:@"mesh_main"] != nil);
        }
    }

    // 3. GPU check of subdiv_edge_curvature symmetry, flat preservation, crease fade, and UI guard.
    {
        std::string sym_src = GenerateUberMeshShader(true, 1);
        sym_src += R"(
struct SubdivTestOut {
    float4 c_ab;
    float4 c_ba;
    float4 c_flat;
    float4 c_crease;
    float4 c_onesided;
    float4 c_scurve;
    float4 c_wide_plank;
    uint proj_rot_valid;
    uint proj_ui_valid;
    uint pad0;
    uint pad1;
};
kernel void subdiv_sym_test(device SubdivTestOut* out_buf [[buffer(0)]]) {
    const float3 p0 = float3(-2.5f, 0.0f, -200.0f);
    const float3 p1 = float3( 2.5f, 0.0f, -200.0f);
    const float3 n0 = normalize(float3(-0.5f, 0.0f, 0.8660254f));
    const float3 n1 = normalize(float3( 0.5f, 0.0f, 0.8660254f));
    out_buf->c_ab = float4(subdiv_edge_curvature(10u, p0, n0, 25u, p1, n1), 0.0f);
    out_buf->c_ba = float4(subdiv_edge_curvature(25u, p1, n1, 10u, p0, n0), 0.0f);
    const float3 nf = float3(0.0f, 0.0f, 1.0f);
    out_buf->c_flat = float4(subdiv_edge_curvature(1u, p0, nf, 2u, p1, nf), 0.0f);
    const float3 nc = float3(0.0f, 0.0f, -1.0f);
    out_buf->c_crease = float4(subdiv_edge_curvature(1u, p0, nf, 2u, p1, nc), 0.0f);
    // One-sided bevel (da == 0, db != 0) and S-curve (da*db > 0) must return zero.
    const float3 nb = normalize(float3(0.707f, 0.0f, 0.707f));
    out_buf->c_onesided = float4(subdiv_edge_curvature(1u, p0, nf, 2u, p1, nb), 0.0f);
    const float3 ns0 = normalize(float3(0.3f, 0.0f, 0.954f));
    const float3 ns1 = normalize(float3(0.7f, 0.0f, 0.714f));
    out_buf->c_scurve = float4(subdiv_edge_curvature(1u, p0, ns0, 2u, p1, ns1), 0.0f);
    // Wide low-poly board/plank edge (edge_len/w = 0.08) with symmetric normals must return zero.
    const float3 pw0 = float3(-8.0f, 0.0f, -200.0f);
    const float3 pw1 = float3( 8.0f, 0.0f, -200.0f);
    out_buf->c_wide_plank = float4(subdiv_edge_curvature(1u, pw0, n0, 2u, pw1, n1), 0.0f);

    // 3DS portrait rotated projection check (ORAS-like px=3.732, py=2.239).
    VSOut vr[3];
    float3 pr[3] = {float3(-40.0f, -20.0f, -300.0f), float3(40.0f, -20.0f, -300.0f),
                    float3(0.0f, 30.0f, -320.0f)};
    for (uint k = 0; k < 3; ++k) {
        const float w = -pr[k].z;
        vr[k].position = float4(3.732f * pr[k].y, 2.239f * pr[k].x, 1.01f * w - 20.0f, w);
        vr[k].view = -pr[k];
    }
    out_buf->proj_rot_valid = subdiv_detect_proj(vr, pr).valid ? 1u : 0u;

    // 2D UI quad (w == 1.0) must be rejected.
    VSOut vu[3];
    float3 pu[3] = {float3(-0.5f, -0.5f, -1.0f), float3(0.5f, -0.5f, -1.0f),
                    float3(0.0f, 0.5f, -1.0f)};
    for (uint k = 0; k < 3; ++k) {
        vu[k].position = float4(pu[k].x, pu[k].y, 0.5f, 1.0f);
        vu[k].view = -pu[k];
    }
    out_buf->proj_ui_valid = subdiv_detect_proj(vu, pu).valid ? 1u : 0u;
}
)";
        id<MTLLibrary> lib = device.CompileShaderLibrary(sym_src, "subdiv_sym_test");
        REQUIRE(lib != nil);
        id<MTLFunction> fn = [lib newFunctionWithName:@"subdiv_sym_test"];
        REQUIRE(fn != nil);
        NSError* err = nil;
        id<MTLComputePipelineState> pso =
            [device.GetDevice() newComputePipelineStateWithFunction:fn error:&err];
        REQUIRE(pso != nil);
        struct SubdivTestOut {
            float c_ab[4], c_ba[4], c_flat[4], c_crease[4], c_onesided[4], c_scurve[4],
                c_wide_plank[4];
            uint32_t proj_rot_valid, proj_ui_valid, pad0, pad1;
        };
        id<MTLBuffer> buf = [device.GetDevice() newBufferWithLength:sizeof(SubdivTestOut)
                                                            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [device.GetCommandQueue() commandBuffer];
        id<MTLComputeCommandEncoder> ce = [cb computeCommandEncoder];
        [ce setComputePipelineState:pso];
        [ce setBuffer:buf offset:0 atIndex:0];
        [ce dispatchThreadgroups:MTLSizeMake(1, 1, 1)
           threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
        [ce endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        const auto* res = static_cast<const SubdivTestOut*>(buf.contents);
        CHECK(res->c_ab[2] > 3.5f); // Bulges outward along +Z toward camera.
        CHECK(res->c_ab[0] == res->c_ba[0]);
        CHECK(res->c_ab[1] == res->c_ba[1]);
        CHECK(res->c_ab[2] == res->c_ba[2]);
        CHECK(res->c_flat[0] == 0.0f);
        CHECK(res->c_flat[1] == 0.0f);
        CHECK(res->c_flat[2] == 0.0f);
        CHECK(res->c_crease[0] == 0.0f);
        CHECK(res->c_crease[1] == 0.0f);
        CHECK(res->c_crease[2] == 0.0f);
        CHECK(res->c_onesided[0] == 0.0f);
        CHECK(res->c_onesided[1] == 0.0f);
        CHECK(res->c_onesided[2] == 0.0f);
        CHECK(res->c_scurve[0] == 0.0f);
        CHECK(res->c_scurve[1] == 0.0f);
        CHECK(res->c_scurve[2] == 0.0f);
        CHECK(res->c_wide_plank[0] == 0.0f);
        CHECK(res->c_wide_plank[1] == 0.0f);
        CHECK(res->c_wide_plank[2] == 0.0f);
        CHECK(res->proj_rot_valid == 1u);
        CHECK(res->proj_ui_valid == 0u);
    }

    // 4. End-to-end mesh render check: curved triangle bulges closer to camera when strength > 0,
    //    stays flat at strength == 0, and runs cleanly under MTL_DEBUG_LAYER=1 for levels 1..3.
    {
        struct Vtx {
            float pos[4];
            float nq[4];
            float view[4];
        };
        // Character-scale facet in rotated portrait camera view space at z_v = -200 (w = 200),
        // edge_len <= 6.4 -> ang_el <= 0.032 (full curvature weight).
        // Normals tilt outward (+/-30 deg around Y) so the edge/center bulges toward +Z.
        const float px = 18.0f, py = 18.0f;
        auto make_v = [&](float xv, float yv, float zv, float ang_y) -> Vtx {
            const float w = -zv;
            const float s = std::sin(ang_y * 0.5f);
            const float c = std::cos(ang_y * 0.5f);
            return Vtx{
                .pos = {px * yv, py * xv, 1.01f * w - 20.0f, w},
                .nq = {0.0f, s, 0.0f, c}, // rotates (0,0,1) -> (sin(ang_y), 0, cos(ang_y))
                .view = {-xv, -yv, -zv, 1.0f},
            };
        };
        const Vtx curved_verts[3] = {
            make_v(-2.8f, -2.0f, -200.0f, -0.55f),
            make_v(2.8f, -2.0f, -200.0f, 0.55f),
            make_v(0.0f, 2.5f, -200.0f, 0.0f),
        };
        const Vtx flat_verts[3] = {
            make_v(-2.8f, -2.0f, -200.0f, 0.0f),
            make_v(2.8f, -2.0f, -200.0f, 0.0f),
            make_v(0.0f, 2.5f, -200.0f, 0.0f),
        };

        auto encode_mov = [](u32 dst_reg, u32 src_reg) -> u32 {
            // MOV dst, src (opcode 0x13, swiz desc 0)
            return (0x13u << 26u) | (dst_reg << 21u) | (src_reg << 12u) | 0u;
        };
        const u32 bytecode[5] = {
            encode_mov(0u, 0u), // o0 = in0 (pos)
            encode_mov(1u, 1u), // o1 = in1 (normquat)
            encode_mov(2u, 2u), // o2 = in2 (view)
            (0x22u << 26u),     // END
            0x0F'00'0000u | (0b00'01'10'11u << 5u), // Wait: we set exact swizzle word below
        };
        // Exact PICA swizzle encoding: bits [0..3] = dest mask (xyzw=0xF), bits [5..12] = xyzw sel
        // (0<<6 | 1<<4 | 2<<2 | 3) = 0x1B.
        const u32 swiz_word = 0xFu | (0x1Bu << 5u);
        const u32 prog_and_swiz[5] = {bytecode[0], bytecode[1], bytecode[2], bytecode[3],
                                      swiz_word};
        (void)bytecode;

        constexpr u32 W = 64, H = 64;
        MTLTextureDescriptor* cd =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:W
                                                              height:H
                                                           mipmapped:NO];
        cd.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        cd.storageMode = MTLStorageModeShared;
        id<MTLTexture> color_tex = [device.GetDevice() newTextureWithDescriptor:cd];
        REQUIRE(color_tex != nil);

        const std::string frag_src = R"(
#include <metal_stdlib>
using namespace metal;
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
fragment float4 depth_fs(VSOut in [[stage_in]]) {
    // Encode view-space distance (in.view.z) in [199..201] -> [0..1]
    const float d = saturate((in.view.z - 199.0f) / 2.0f);
    return float4(d, d, d, 1.0f);
}
)";
        id<MTLLibrary> frag_lib = device.CompileShaderLibrary(frag_src, "subdiv_depth_fs");
        REQUIRE(frag_lib != nil);
        id<MTLFunction> frag_fn = [frag_lib newFunctionWithName:@"depth_fs"];
        REQUIRE(frag_fn != nil);

        struct VSUniformData {
            u32 enable_clip1;
            u32 flip_viewport;
            u32 _pad0[2];
            float clip_coef[4];
            float freecam_matrix[16];
            uint32_t freecam_skip_2d;
            uint32_t pad[3];
        };
        static_assert(sizeof(VSUniformData) == 112);
        VSUniformData vs_uni{};
        vs_uni.flip_viewport = 1u;
        vs_uni.freecam_skip_2d = 1u;
        vs_uni.freecam_matrix[0] = 1.0f;
        vs_uni.freecam_matrix[5] = 1.0f;
        vs_uni.freecam_matrix[10] = 1.0f;
        vs_uni.freecam_matrix[15] = 1.0f;

        Pica::Shader::Generator::VSPicaUniformData pica_uni{};
        UberVSUniforms uber{};
        uber.main_offset = 0u;
        uber.active_attrib_mask = 0b111u;
        uber.num_outputs = 3u;
        uber.program_size = 4u;
        uber.swizzle_offset = 4u;
        uber.swizzle_size = 1u;
        uber.output_reg_for_slot = {0u, 1u, 2u};
        uber.vs_output_semantics[0] = {0x00u, 0x01u, 0x02u, 0x03u}; // POS
        uber.vs_output_semantics[1] = {0x04u, 0x05u, 0x06u, 0x07u}; // QUAT
        uber.vs_output_semantics[2] = {0x12u, 0x13u, 0x14u, 0x18u}; // VIEW

        // Note: eval_uber_pica_vertex negates pos.z in EmitPositionTransform, so store -pos.z.
        auto make_pica_verts = [](const Vtx (&src)[3]) {
            std::array<Vtx, 3> out{};
            for (int i = 0; i < 3; ++i) {
                out[i] = src[i];
                out[i].pos[2] = -out[i].pos[2];
            }
            return out;
        };
        const auto curved_in = make_pica_verts(curved_verts);
        const auto flat_in = make_pica_verts(flat_verts);

        auto render_center_luma = [&](u32 level, const std::array<Vtx, 3>& verts,
                                      float strength) -> float {
            id<MTLLibrary> mlib = device.CompileShaderLibrary(
                GenerateUberMeshShader(true, level), "render_subdiv_l" + std::to_string(level));
            REQUIRE(mlib != nil);
            MTLMeshRenderPipelineDescriptor* pd = [[MTLMeshRenderPipelineDescriptor alloc] init];
            pd.meshFunction = [mlib newFunctionWithName:@"mesh_main"];
            pd.fragmentFunction = frag_fn;
            pd.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            NSError* err = nil;
            id<MTLRenderPipelineState> pso =
                [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:pd
                                                                     options:MTLPipelineOptionNone
                                                                  reflection:nil
                                                                       error:&err];
            REQUIRE(pso != nil);

            id<MTLBuffer> vbuf =
                [device.GetDevice() newBufferWithBytes:verts.data()
                                                length:sizeof(verts)
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> bc_buf =
                [device.GetDevice() newBufferWithBytes:prog_and_swiz
                                                length:sizeof(prog_and_swiz)
                                               options:MTLResourceStorageModeShared];
            id<MTLBuffer> dummy_buf =
                [device.GetDevice() newBufferWithLength:256 options:MTLResourceStorageModeShared];
            MeshDrawUniforms mu{};
            mu.triangle_count = 1u;
            mu.subdiv_strength = strength;
            mu.subdiv_flags = 1u;
            for (u32 a = 0; a < 3; ++a) {
                mu.attribs[a] = MeshAttribDesc{
                    .binding = 0u,
                    .offset = a * 16u,
                    .stride = sizeof(Vtx),
                    .format = 3u,
                    .size = 4u,
                    .fixed = 0u,
                };
            }

            MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
            rp.colorAttachments[0].texture = color_tex;
            rp.colorAttachments[0].loadAction = MTLLoadActionClear;
            rp.colorAttachments[0].clearColor = MTLClearColorMake(1.0, 1.0, 1.0, 1.0);
            rp.colorAttachments[0].storeAction = MTLStoreActionStore;

            id<MTLCommandBuffer> cb = [device.GetCommandQueue() commandBuffer];
            id<MTLRenderCommandEncoder> re = [cb renderCommandEncoderWithDescriptor:rp];
            [re setRenderPipelineState:pso];
            [re setMeshBuffer:vbuf offset:0 atIndex:0];
            for (u32 b = 1; b < 13; ++b) {
                [re setMeshBuffer:dummy_buf offset:0 atIndex:b];
            }
            [re setMeshBytes:&vs_uni length:sizeof(vs_uni) atIndex:16];
            [re setMeshBytes:&pica_uni length:sizeof(pica_uni) atIndex:17];
            [re setMeshBytes:&mu length:sizeof(mu) atIndex:18];
            [re setMeshBuffer:dummy_buf offset:0 atIndex:19];
            [re setMeshBytes:&uber length:sizeof(uber) atIndex:20];
            [re setMeshBuffer:bc_buf offset:0 atIndex:21];
            [re drawMeshThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                  threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
            [re endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            std::vector<uint8_t> rgba(W * H * 4);
            [color_tex getBytes:rgba.data()
                    bytesPerRow:W * 4
                     fromRegion:MTLRegionMake2D(0, 0, W, H)
                    mipmapLevel:0];
            const size_t idx = ((H / 2) * W + (W / 2)) * 4;
            return rgba[idx] / 255.0f;
        };

        const float d_curved_off = render_center_luma(2u, curved_in, 0.0f);
        const float d_curved_on_l1 = render_center_luma(1u, curved_in, 0.80f);
        const float d_curved_on_l2 = render_center_luma(2u, curved_in, 0.80f);
        const float d_curved_on_l3 = render_center_luma(3u, curved_in, 0.80f);
        const float d_flat_off = render_center_luma(2u, flat_in, 0.0f);
        const float d_flat_on = render_center_luma(2u, flat_in, 1.0f);

        // At z_v = -200, (200 - 199)/2 = 0.50. Bulging toward camera decreases view.z!
        // On L1 (2x2), center (0,0) lies on the chord of the midpoint vertex (weight ~0.111),
        // so its shift is smaller than L2/L3 which sample closer to the curved surface.
        CHECK(d_curved_off == Catch::Approx(0.50f).margin(0.03f));
        CHECK(d_curved_on_l1 < d_curved_off - 0.012f);
        CHECK(d_curved_on_l2 < d_curved_off - 0.03f);
        CHECK(d_curved_on_l3 < d_curved_off - 0.03f);
        CHECK(d_flat_on == Catch::Approx(d_flat_off).margin(0.005f));
    }

    scheduler.Finish();
}

#endif // defined(ENABLE_METAL)
