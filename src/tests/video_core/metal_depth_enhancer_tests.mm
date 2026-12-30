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

#endif // defined(ENABLE_METAL)
