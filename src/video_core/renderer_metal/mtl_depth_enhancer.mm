// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string_view>
#include "common/logging/log.h"
#include "common/settings.h"
#include "video_core/host_shaders/metal_depth_enhance_metal.h"
#include "video_core/renderer_metal/mtl_depth_enhancer.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {
namespace {

constexpr u32 kFlagInvertDepth = 1u << 0;
constexpr u32 kFlagWBuffering = 1u << 1;
constexpr u32 kFlagSSAO = 1u << 2;
constexpr u32 kFlagRim = 1u << 3;
constexpr u32 kFlagFog = 1u << 4;
constexpr u32 kFlagOutline = 1u << 5;
constexpr u32 kFlagFogAffectSky = 1u << 6;
constexpr u32 kFlagSunShadows = 1u << 7;
constexpr u32 kFlagRelight = 1u << 8;
constexpr u32 kFlagBloom = 1u << 9;
constexpr u32 kFlagDoF = 1u << 10;
constexpr u32 kFlagKuwahara = 1u << 11;
constexpr u32 kFlagSplit = 1u << 12;
constexpr u32 kFlagShadowMap3D = 1u << 13;

constexpr float kPi = 3.14159265359f;

struct DepthEnhanceParams {
    u32 full_w = 0;
    u32 full_h = 0;
    u32 half_w = 0;
    u32 half_h = 0;

    u32 qtr_w = 0;
    u32 qtr_h = 0;
    u32 flags = 0;
    u32 viz_mode = 0;

    float p00[2]{};
    float du_x[2]{};

    float du_y[2]{};
    float tan_half_fov[2]{};

    float far_near_ratio = 100.0f;
    float sky_threshold = 0.9990f;
    float ui_near_cutoff = 0.002f;
    float ao_strength = 1.15f;

    float ao_radius = 1.35f;
    float ao_depth_sigma = 0.06f;
    float sun_shadow_strength = 0.65f;
    float sun_shadow_length = 1.25f;

    float sun_azimuth_deg = 215.0f;
    float sun_elevation_deg = 36.0f;
    float relight_strength = 0.55f;
    float grade_strength = 0.40f;

    float bloom_threshold = 0.84f;
    float bloom_strength = 0.22f;
    float dof_strength = 0.35f;
    float dof_focus = 0.08f;

    float dof_range = 0.14f;
    float kuwahara_radius = 2.0f;
    float split_pos = 0.50f;
    float rim_angle_deg = 130.0f;

    float rim_color_strength[4]{1.0f, 0.94f, 0.80f, 0.65f};
    float fog_color_strength[4]{0.76f, 0.85f, 0.96f, 0.16f};

    float fog_start = 0.14f;
    float fog_end = 0.82f;
    float outline_strength = 0.35f;
    float outline_threshold = 0.09f;

    float shadow_light_right[4]{1.0f, 0.0f, 0.0f, 0.0f};
    float shadow_light_up[4]{0.0f, 1.0f, 0.0f, 0.0f};
    float shadow_light_fwd[4]{0.0f, 0.0f, 1.0f, 0.0f};
    float shadow_box_params[4]{11.0f, 1.0f / 18.0f, 32.0f, 1.0f / 64.0f};
};
static_assert(sizeof(DepthEnhanceParams) == 256);

struct DepthEnhanceProbe {
    float z_min = 1.0f;
    float z_max = 0.0f;
    float d_min = 1.0f;
    float d_max = 0.0f;
    u32 sky_count = 0;
    u32 valid_count = 0;
    u32 near_ui_count = 0;
    u32 ao_sum_fixed = 0;
    u32 edge_total = 0;
    u32 edge_matched = 0;
    u32 edge_flat = 0;
    u32 luma_sum_fixed = 0;
};

bool IsDebugEnabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("AZAHAR_METAL_ENHANCE_DEBUG");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

bool ParseEnvBool(const char* name, bool fallback) noexcept {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') {
        return fallback;
    }
    return env[0] != '0' && std::string_view{env} != "false" && std::string_view{env} != "off";
}

float ParseEnvFloat(const char* name, float fallback, float lo, float hi) noexcept {
    const char* env = std::getenv(name);
    if (!env || env[0] == '\0') {
        return fallback;
    }
    char* end = nullptr;
    const float v = std::strtof(env, &end);
    if (end == env || !std::isfinite(v)) {
        return fallback;
    }
    return std::clamp(v, lo, hi);
}

DepthEnhancerConfig::VizMode ParseVizEnv() noexcept {
    const char* env = std::getenv("AZAHAR_METAL_ENHANCE_VIZ");
    if (!env || env[0] == '\0' || env[0] == '0') {
        return DepthEnhancerConfig::VizMode::None;
    }
    const std::string_view sv{env};
    if (sv == "normals" || sv == "normal") {
        return DepthEnhancerConfig::VizMode::Normals;
    }
    if (sv == "ao") {
        return DepthEnhancerConfig::VizMode::AO;
    }
    if (sv == "ao_raw") {
        return DepthEnhancerConfig::VizMode::AORaw;
    }
    if (sv == "depth") {
        return DepthEnhancerConfig::VizMode::Depth;
    }
    if (sv == "outline") {
        return DepthEnhancerConfig::VizMode::Outline;
    }
    if (sv == "rim") {
        return DepthEnhancerConfig::VizMode::Rim;
    }
    if (sv == "fog") {
        return DepthEnhancerConfig::VizMode::Fog;
    }
    if (sv == "split") {
        return DepthEnhancerConfig::VizMode::Split;
    }
    if (sv == "sun" || sv == "shadow" || sv == "shadows") {
        return DepthEnhancerConfig::VizMode::SunShadow;
    }
    if (sv == "bloom") {
        return DepthEnhancerConfig::VizMode::Bloom;
    }
    if (sv == "dof" || sv == "coc") {
        return DepthEnhancerConfig::VizMode::DoF;
    }
    return DepthEnhancerConfig::VizMode::None;
}

bool IsSupportedDepthSource(id<MTLTexture> tex) noexcept {
    if (!tex || tex.textureType != MTLTextureType2D || tex.sampleCount != 1 ||
        tex.storageMode == MTLStorageModeMemoryless ||
        (tex.usage & MTLTextureUsageShaderRead) == 0) {
        return false;
    }
    const MTLPixelFormat fmt = tex.pixelFormat;
    return fmt == MTLPixelFormatDepth32Float || fmt == MTLPixelFormatDepth32Float_Stencil8 ||
           fmt == MTLPixelFormatDepth16Unorm;
}

MTLSize ComputeGrid2D(u32 w, u32 h) noexcept {
    return MTLSizeMake((w + 7u) / 8u, (h + 7u) / 8u, 1u);
}

DepthEnhanceParams BuildParams(u32 width, u32 height, u32 half_w, u32 half_h, u32 qtr_w,
                               u32 qtr_h, const Common::Rectangle<f32>& tc, bool landscape,
                               const DepthEnhancerConfig& cfg,
                               const ShadowMapParams* sm_params) noexcept {
    DepthEnhanceParams p{};
    p.full_w = width;
    p.full_h = height;
    p.half_w = half_w;
    p.half_h = half_h;
    p.qtr_w = qtr_w;
    p.qtr_h = qtr_h;

    float p10[2]{};
    float p01[2]{};
    if (landscape) {
        p.p00[0] = tc.bottom;
        p.p00[1] = tc.left;
        p10[0] = tc.bottom;
        p10[1] = tc.right;
        p01[0] = tc.top;
        p01[1] = tc.left;
    } else {
        p.p00[0] = tc.bottom;
        p.p00[1] = tc.right;
        p10[0] = tc.top;
        p10[1] = tc.right;
        p01[0] = tc.bottom;
        p01[1] = tc.left;
    }
    p.du_x[0] = p10[0] - p.p00[0];
    p.du_x[1] = p10[1] - p.p00[1];
    p.du_y[0] = p01[0] - p.p00[0];
    p.du_y[1] = p01[1] - p.p00[1];

    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
    const float half_fov_rad = std::clamp(cfg.fov_deg, 15.0f, 110.0f) * (kPi / 360.0f);
    const float tan_y = std::tan(half_fov_rad);
    p.tan_half_fov[0] = tan_y * aspect;
    p.tan_half_fov[1] = tan_y;

    p.far_near_ratio = std::clamp(cfg.far_near_ratio, 1.5f, 50000.0f);
    p.sky_threshold = std::clamp(cfg.sky_threshold, 0.5f, 0.99999f);
    p.ui_near_cutoff = std::clamp(cfg.ui_near_cutoff, 0.0f, 0.2f);
    p.ao_strength = std::clamp(cfg.ssao_strength, 0.0f, 2.5f);
    p.ao_radius = std::clamp(cfg.ssao_radius, 0.1f, 4.0f);
    p.ao_depth_sigma = std::clamp(cfg.ao_depth_sigma, 0.005f, 0.5f);

    p.sun_shadow_strength = std::clamp(cfg.sun_shadow_strength, 0.0f, 1.0f);
    p.sun_shadow_length = std::clamp(cfg.sun_shadow_length, 0.2f, 3.0f);
    p.sun_azimuth_deg = std::fmod(std::fmod(cfg.sun_azimuth_deg, 360.0f) + 360.0f, 360.0f);
    p.sun_elevation_deg = std::clamp(cfg.sun_elevation_deg, 8.0f, 82.0f);
    p.relight_strength = std::clamp(cfg.relight_strength, 0.0f, 1.5f);
    p.grade_strength = std::clamp(cfg.grade_strength, 0.0f, 1.0f);

    p.bloom_threshold = std::clamp(cfg.bloom_threshold, 0.3f, 0.98f);
    p.bloom_strength = std::clamp(cfg.bloom_strength, 0.0f, 1.5f);
    p.dof_strength = std::clamp(cfg.dof_strength, 0.0f, 1.0f);
    p.dof_focus = std::clamp(cfg.dof_focus, 0.0f, 1.0f);
    p.dof_range = std::clamp(cfg.dof_range, 0.02f, 1.0f);
    p.kuwahara_radius = std::clamp(cfg.kuwahara_radius, 1.0f, 4.0f);
    p.split_pos = std::clamp(cfg.split_pos, 0.0f, 1.0f);
    p.rim_angle_deg = std::fmod(std::fmod(cfg.rim_angle_deg, 360.0f) + 360.0f, 360.0f);

    p.rim_color_strength[0] = std::clamp(cfg.rim_color[0], 0.0f, 1.0f);
    p.rim_color_strength[1] = std::clamp(cfg.rim_color[1], 0.0f, 1.0f);
    p.rim_color_strength[2] = std::clamp(cfg.rim_color[2], 0.0f, 1.0f);
    p.rim_color_strength[3] = std::clamp(cfg.rim_strength, 0.0f, 2.0f);

    p.fog_color_strength[0] = std::clamp(cfg.fog_color[0], 0.0f, 1.0f);
    p.fog_color_strength[1] = std::clamp(cfg.fog_color[1], 0.0f, 1.0f);
    p.fog_color_strength[2] = std::clamp(cfg.fog_color[2], 0.0f, 1.0f);
    p.fog_color_strength[3] = std::clamp(cfg.fog_strength, 0.0f, 1.0f);

    p.fog_start = std::clamp(cfg.fog_start, 0.0f, 1.0f);
    p.fog_end = std::clamp(cfg.fog_end, 0.0f, 1.0f);
    p.outline_strength = std::clamp(cfg.outline_strength, 0.0f, 1.0f);
    p.outline_threshold = std::clamp(cfg.outline_threshold, 0.01f, 1.0f);

    u32 flags = 0;
    if (cfg.invert_depth) flags |= kFlagInvertDepth;
    if (cfg.w_buffering) flags |= kFlagWBuffering;
    if (cfg.ssao_enabled) flags |= kFlagSSAO;
    if (cfg.rim_enabled) flags |= kFlagRim;
    if (cfg.fog_enabled) flags |= kFlagFog;
    if (cfg.outline_enabled) flags |= kFlagOutline;
    if (cfg.fog_affect_sky) flags |= kFlagFogAffectSky;
    if (cfg.sun_shadows_enabled) flags |= kFlagSunShadows;
    if (cfg.relight_enabled) flags |= kFlagRelight;
    if (cfg.bloom_enabled) flags |= kFlagBloom;
    if (cfg.dof_enabled) flags |= kFlagDoF;
    if (cfg.kuwahara_enabled) flags |= kFlagKuwahara;
    if (cfg.split_enabled) flags |= kFlagSplit;
    if (sm_params != nullptr) {
        flags |= kFlagShadowMap3D;
        std::memcpy(p.shadow_light_right, sm_params->light_right, sizeof(p.shadow_light_right));
        std::memcpy(p.shadow_light_up, sm_params->light_up, sizeof(p.shadow_light_up));
        std::memcpy(p.shadow_light_fwd, sm_params->light_fwd, sizeof(p.shadow_light_fwd));
        p.shadow_box_params[0] = sm_params->center_z;
        p.shadow_box_params[1] = sm_params->inv_half_extent;
        p.shadow_box_params[2] = sm_params->depth_half;
        p.shadow_box_params[3] = sm_params->inv_depth_span;
    }
    p.flags = flags;
    p.viz_mode = static_cast<u32>(cfg.viz_mode);
    return p;
}

} // namespace

DepthEnhancerConfig DepthEnhancerConfig::FromSettings() noexcept {
    DepthEnhancerConfig cfg{};
    cfg.enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE",
                               Settings::values.enable_metal_enhanced.GetValue());
    cfg.ssao_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_SSAO",
                                    Settings::values.enhanced_ssao_enabled.GetValue());
    cfg.ssao_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SSAO_STRENGTH",
                                      Settings::values.enhanced_ssao_strength.GetValue(), 0.0f,
                                      2.0f);
    cfg.ssao_radius = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SSAO_RADIUS",
                                    Settings::values.enhanced_ssao_radius.GetValue(), 0.2f, 3.0f);
    cfg.sun_shadows_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_SUN_SHADOWS",
                                           Settings::values.enhanced_sun_shadows_enabled.GetValue());
    cfg.shadow_mode = static_cast<u32>(std::clamp(
        std::lround(ParseEnvFloat("AZAHAR_METAL_ENHANCE_SHADOW_MODE",
                                  static_cast<float>(Settings::values.enhanced_shadow_mode.GetValue()),
                                  0.0f, 1.0f)),
        0l, 1l));
    cfg.sun_shadow_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SUN_SHADOW_STRENGTH",
                                            Settings::values.enhanced_sun_shadow_strength.GetValue(),
                                            0.0f, 1.0f);
    cfg.sun_shadow_length = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SUN_SHADOW_LENGTH",
                                          Settings::values.enhanced_sun_shadow_length.GetValue(),
                                          0.2f, 3.0f);
    cfg.sun_azimuth_deg = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SUN_AZIMUTH",
                                        Settings::values.enhanced_sun_azimuth.GetValue(),
                                        0.0f, 360.0f);
    cfg.sun_elevation_deg = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SUN_ELEVATION",
                                          Settings::values.enhanced_sun_elevation.GetValue(),
                                          8.0f, 82.0f);
    cfg.relight_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_RELIGHT",
                                       Settings::values.enhanced_relight_enabled.GetValue());
    cfg.relight_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_RELIGHT_STRENGTH",
                                         Settings::values.enhanced_relight_strength.GetValue(),
                                         0.0f, 1.5f);
    cfg.rim_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_RIM",
                                   Settings::values.enhanced_rim_enabled.GetValue());
    cfg.rim_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_RIM_STRENGTH",
                                     Settings::values.enhanced_rim_strength.GetValue(), 0.0f, 2.0f);
    cfg.rim_angle_deg = ParseEnvFloat("AZAHAR_METAL_ENHANCE_RIM_ANGLE",
                                      Settings::values.enhanced_rim_angle.GetValue(), 0.0f, 360.0f);
    cfg.rim_color[0] = Settings::values.enhanced_rim_color_r.GetValue();
    cfg.rim_color[1] = Settings::values.enhanced_rim_color_g.GetValue();
    cfg.rim_color[2] = Settings::values.enhanced_rim_color_b.GetValue();
    cfg.fog_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_FOG",
                                   Settings::values.enhanced_fog_enabled.GetValue());
    cfg.fog_start = ParseEnvFloat("AZAHAR_METAL_ENHANCE_FOG_START",
                                  Settings::values.enhanced_fog_start.GetValue(), 0.0f, 1.0f);
    cfg.fog_end = ParseEnvFloat("AZAHAR_METAL_ENHANCE_FOG_END",
                                Settings::values.enhanced_fog_end.GetValue(), 0.0f, 1.0f);
    cfg.fog_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_FOG_STRENGTH",
                                     Settings::values.enhanced_fog_strength.GetValue(), 0.0f, 1.0f);
    cfg.fog_color[0] = Settings::values.enhanced_fog_color_r.GetValue();
    cfg.fog_color[1] = Settings::values.enhanced_fog_color_g.GetValue();
    cfg.fog_color[2] = Settings::values.enhanced_fog_color_b.GetValue();
    cfg.fog_affect_sky = ParseEnvBool("AZAHAR_METAL_ENHANCE_FOG_SKY", false);
    cfg.outline_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_OUTLINE",
                                       Settings::values.enhanced_outline_enabled.GetValue());
    cfg.outline_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_OUTLINE_STRENGTH",
                                         Settings::values.enhanced_outline_strength.GetValue(),
                                         0.0f, 1.0f);
    cfg.outline_threshold = ParseEnvFloat("AZAHAR_METAL_ENHANCE_OUTLINE_THRESHOLD",
                                          cfg.outline_threshold, 0.01f, 0.5f);
    cfg.bloom_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_BLOOM",
                                     Settings::values.enhanced_bloom_enabled.GetValue());
    cfg.bloom_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_BLOOM_STRENGTH",
                                       Settings::values.enhanced_bloom_strength.GetValue(),
                                       0.0f, 1.5f);
    cfg.bloom_threshold = ParseEnvFloat("AZAHAR_METAL_ENHANCE_BLOOM_THRESHOLD",
                                        Settings::values.enhanced_bloom_threshold.GetValue(),
                                        0.3f, 0.98f);
    cfg.dof_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_DOF",
                                   Settings::values.enhanced_dof_enabled.GetValue());
    cfg.dof_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_DOF_STRENGTH",
                                     Settings::values.enhanced_dof_strength.GetValue(),
                                     0.0f, 1.0f);
    cfg.dof_focus = ParseEnvFloat("AZAHAR_METAL_ENHANCE_DOF_FOCUS",
                                  Settings::values.enhanced_dof_focus.GetValue(),
                                  0.0f, 1.0f);
    cfg.dof_range = ParseEnvFloat("AZAHAR_METAL_ENHANCE_DOF_RANGE",
                                  Settings::values.enhanced_dof_range.GetValue(),
                                  0.02f, 1.0f);
    cfg.kuwahara_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_KUWAHARA",
                                        Settings::values.enhanced_kuwahara_enabled.GetValue());
    cfg.kuwahara_radius = ParseEnvFloat("AZAHAR_METAL_ENHANCE_KUWAHARA_RADIUS",
                                        Settings::values.enhanced_kuwahara_radius.GetValue(),
                                        1.0f, 4.0f);
    cfg.grade_strength = ParseEnvFloat("AZAHAR_METAL_ENHANCE_GRADE",
                                       Settings::values.enhanced_grade_strength.GetValue(),
                                       0.0f, 1.0f);
    cfg.split_enabled = ParseEnvBool("AZAHAR_METAL_ENHANCE_SPLIT",
                                     Settings::values.enhanced_split_enabled.GetValue());
    cfg.split_pos = ParseEnvFloat("AZAHAR_METAL_ENHANCE_SPLIT_POS",
                                  Settings::values.enhanced_split_pos.GetValue(),
                                  0.0f, 1.0f);
    cfg.far_near_ratio = ParseEnvFloat("AZAHAR_METAL_ENHANCE_FAR_NEAR", cfg.far_near_ratio, 2.0f,
                                       50000.0f);
    cfg.fov_deg = ParseEnvFloat("AZAHAR_METAL_ENHANCE_FOV",
                                Settings::values.enhanced_fov.GetValue(), 20.0f, 85.0f);
    cfg.invert_depth = ParseEnvBool("AZAHAR_METAL_ENHANCE_INVERT_DEPTH", false);
    cfg.viz_mode = ParseVizEnv();
    return cfg;
}

struct DepthEnhancer::Impl {
    bool pipelines_ready = false;
    bool failed = false;

    id<MTLComputePipelineState> pso_kuwahara = nil;
    id<MTLComputePipelineState> pso_linearize = nil;
    id<MTLComputePipelineState> pso_normals = nil;
    id<MTLComputePipelineState> pso_smooth_normals = nil;
    id<MTLComputePipelineState> pso_ao_sun = nil;
    id<MTLComputePipelineState> pso_blur_rg = nil;
    id<MTLComputePipelineState> pso_bloom_extract = nil;
    id<MTLComputePipelineState> pso_bloom_blur = nil;
    id<MTLComputePipelineState> pso_composite = nil;
    id<MTLComputePipelineState> pso_dof = nil;
    id<MTLComputePipelineState> pso_probe = nil;

    u32 width = 0;
    u32 height = 0;
    u32 half_w = 0;
    u32 half_h = 0;
    u32 qtr_w = 0;
    u32 qtr_h = 0;

    id<MTLTexture> color_input_tex = nil;
    id<MTLTexture> kuwahara_tex = nil;
    id<MTLTexture> comp_tex = nil;
    id<MTLTexture> output_tex = nil;
    id<MTLTexture> zlin_tex = nil;
    id<MTLTexture> normal_tex = nil;
    id<MTLTexture> normal_tmp_tex = nil;
    id<MTLTexture> ao_sun_raw_tex = nil;
    id<MTLTexture> ao_sun_tmp_tex = nil;
    id<MTLTexture> ao_sun_blur_tex = nil;
    id<MTLTexture> bloom_a_tex = nil;
    id<MTLTexture> bloom_b_tex = nil;
    id<MTLTexture> dummy_shadow_tex = nil;
    id<MTLBuffer> probe_buf = nil;
    float smoothed_center_z = 11.0f;
    float smoothed_half_extent = 19.0f;
    bool has_smoothed_bounds = false;
    bool stale_depth_suppressed = false;
    u32 stale_depth_bad_streak = 0;
    u32 stale_depth_good_streak = 0;
    u64 frames_processed = 0;

    bool EnsurePipelines(const Device& device) {
        if (pipelines_ready) {
            return true;
        }
        if (failed || !device.IsValid()) {
            return false;
        }
        @autoreleasepool {
            id<MTLDevice> mtl_dev = device.GetDevice();
            id<MTLLibrary> lib =
                device.CompileShaderLibrary(std::string{HostShaders::METAL_DEPTH_ENHANCE_METAL},
                                            "metal_depth_enhance");
            if (!lib) {
                LOG_ERROR(Render_Metal, "Failed to compile metal_depth_enhance.metal");
                failed = true;
                return false;
            }
            auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (!fn) {
                    LOG_ERROR(Render_Metal, "Missing DepthEnhancer kernel '{}'", [name UTF8String]);
                    return nil;
                }
                NSError* err = nil;
                id<MTLComputePipelineState> pso =
                    [mtl_dev newComputePipelineStateWithFunction:fn error:&err];
                if (!pso) {
                    LOG_ERROR(Render_Metal, "Failed to build DepthEnhancer pipeline '{}': {}",
                              [name UTF8String],
                              err ? [[err localizedDescription] UTF8String] : "unknown");
                }
                return pso;
            };

            pso_kuwahara = make_pso(@"de_kuwahara");
            pso_linearize = make_pso(@"de_linearize_depth");
            pso_normals = make_pso(@"de_reconstruct_normals");
            pso_smooth_normals = make_pso(@"de_smooth_normals");
            pso_ao_sun = make_pso(@"de_ao_sun_half");
            pso_blur_rg = make_pso(@"de_bilateral_blur_rg");
            pso_bloom_extract = make_pso(@"de_bloom_extract");
            pso_bloom_blur = make_pso(@"de_bloom_blur");
            pso_composite = make_pso(@"de_composite");
            pso_dof = make_pso(@"de_dof");
            pso_probe = make_pso(@"de_probe_depth");

            if (!pso_kuwahara || !pso_linearize || !pso_normals || !pso_smooth_normals ||
                !pso_ao_sun || !pso_blur_rg || !pso_bloom_extract || !pso_bloom_blur ||
                !pso_composite || !pso_dof) {
                failed = true;
                return false;
            }
            pipelines_ready = true;
            return true;
        }
    }

    void ReleaseTextures(const Device& device, u64 retire_tick) {
        auto drop = [&](__strong id<MTLTexture>& tex) {
            if (tex != nil) {
                device.RemoveResidencyAllocation(tex, retire_tick);
                tex = nil;
            }
        };
        drop(color_input_tex);
        drop(kuwahara_tex);
        drop(comp_tex);
        drop(output_tex);
        drop(zlin_tex);
        drop(normal_tex);
        drop(normal_tmp_tex);
        drop(ao_sun_raw_tex);
        drop(ao_sun_tmp_tex);
        drop(ao_sun_blur_tex);
        drop(bloom_a_tex);
        drop(bloom_b_tex);
        drop(dummy_shadow_tex);
        if (probe_buf != nil) {
            device.RemoveResidencyAllocation(probe_buf, retire_tick);
            probe_buf = nil;
        }
        width = 0;
        height = 0;
        half_w = 0;
        half_h = 0;
        qtr_w = 0;
        qtr_h = 0;
    }

    id<MTLTexture> MakePrivateTex(const Device& device, u32 w, u32 h, MTLPixelFormat fmt,
                                  MTLTextureUsage usage, NSString* label) {
        MTLTextureDescriptor* desc = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                                        width:w
                                                                                       height:h
                                                                                    mipmapped:NO];
        desc.usage = usage;
        desc.storageMode = MTLStorageModePrivate;
        id<MTLTexture> tex = [device.GetDevice() newTextureWithDescriptor:desc];
        if (tex != nil) {
            tex.label = label;
            device.AddResidencyAllocation(tex);
        }
        return tex;
    }

    bool EnsureTargets(const Device& device, Scheduler& scheduler, u32 w, u32 h) {
        if (w == 0 || h == 0) {
            return false;
        }
        if (width == w && height == h && output_tex && comp_tex && zlin_tex && normal_tex &&
            normal_tmp_tex && ao_sun_raw_tex && ao_sun_tmp_tex && ao_sun_blur_tex && bloom_a_tex &&
            bloom_b_tex) {
            return true;
        }
        ReleaseTextures(device, scheduler.CurrentTick());
        const u32 hw = std::max(1u, (w + 1u) / 2u);
        const u32 hh = std::max(1u, (h + 1u) / 2u);
        const u32 qw = std::max(1u, (w + 3u) / 4u);
        const u32 qh = std::max(1u, (h + 3u) / 4u);
        const MTLTextureUsage rw_usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;

        color_input_tex = MakePrivateTex(
            device, w, h, MTLPixelFormatBGRA8Unorm,
            MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead, @"DepthEnhanceColorIn");
        kuwahara_tex = MakePrivateTex(device, w, h, MTLPixelFormatBGRA8Unorm, rw_usage,
                                      @"DepthEnhanceKuwahara");
        comp_tex = MakePrivateTex(device, w, h, MTLPixelFormatBGRA8Unorm,
                                  rw_usage | MTLTextureUsageRenderTarget, @"DepthEnhanceComp");
        output_tex = MakePrivateTex(device, w, h, MTLPixelFormatBGRA8Unorm,
                                    rw_usage | MTLTextureUsageRenderTarget, @"DepthEnhanceOut");
        zlin_tex = MakePrivateTex(device, w, h, MTLPixelFormatR32Float, rw_usage,
                                  @"DepthEnhanceZLin");
        normal_tex = MakePrivateTex(device, w, h, MTLPixelFormatRGBA16Float, rw_usage,
                                    @"DepthEnhanceNormals");
        normal_tmp_tex = MakePrivateTex(device, w, h, MTLPixelFormatRGBA16Float, rw_usage,
                                        @"DepthEnhanceNormalsTmp");
        ao_sun_raw_tex = MakePrivateTex(device, hw, hh, MTLPixelFormatRG16Float, rw_usage,
                                        @"DepthEnhanceAOSunRaw");
        ao_sun_tmp_tex = MakePrivateTex(device, hw, hh, MTLPixelFormatRG16Float, rw_usage,
                                        @"DepthEnhanceAOSunTmp");
        ao_sun_blur_tex = MakePrivateTex(device, hw, hh, MTLPixelFormatRG16Float, rw_usage,
                                         @"DepthEnhanceAOSunBlur");
        bloom_a_tex = MakePrivateTex(device, qw, qh, MTLPixelFormatRGBA16Float, rw_usage,
                                     @"DepthEnhanceBloomA");
        bloom_b_tex = MakePrivateTex(device, qw, qh, MTLPixelFormatRGBA16Float, rw_usage,
                                     @"DepthEnhanceBloomB");
        dummy_shadow_tex = MakePrivateTex(device, 1, 1, MTLPixelFormatDepth32Float,
                                          MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead,
                                          @"DepthEnhanceDummyShadow");
        if (!probe_buf) {
            probe_buf = [device.GetDevice() newBufferWithLength:sizeof(DepthEnhanceProbe)
                                                        options:MTLResourceStorageModeShared];
            if (probe_buf != nil) {
                probe_buf.label = @"DepthEnhanceProbe";
                device.AddResidencyAllocation(probe_buf);
                std::memset([probe_buf contents], 0, sizeof(DepthEnhanceProbe));
            }
        }
        if (!color_input_tex || !kuwahara_tex || !comp_tex || !output_tex || !zlin_tex ||
            !normal_tex || !normal_tmp_tex || !ao_sun_raw_tex || !ao_sun_tmp_tex ||
            !ao_sun_blur_tex || !bloom_a_tex || !bloom_b_tex || !dummy_shadow_tex) {
            ReleaseTextures(device, scheduler.CurrentTick());
            return false;
        }
        width = w;
        height = h;
        half_w = hw;
        half_h = hh;
        qtr_w = qw;
        qtr_h = qh;
        device.FlushResidencyChanges(scheduler.CompletedTick());
        return true;
    }

    void DispatchCompute(Scheduler& scheduler, id<MTLComputePipelineState> pso,
                         std::initializer_list<id<MTLTexture>> textures,
                         const void* buf0, std::size_t buf0_size,
                         const void* buf1, std::size_t buf1_size,
                         id<MTLBuffer> gpu_buf1,
                         MTLSize grid, MTLSize tg) {
        if (@available(macOS 26.0, *)) {
            if (scheduler.SupportsMetal4()) {
                id<MTL4ComputeCommandEncoder> ce = scheduler.GetMetal4ComputeEncoder(true);
                if (!ce) {
                    return;
                }
                [ce setComputePipelineState:pso];
                id<MTL4ArgumentTable> ct = scheduler.GetMetal4ComputeArgTable();
                NSUInteger idx = 0;
                for (id<MTLTexture> tex : textures) {
                    [ct setTexture:tex.gpuResourceID atIndex:idx++];
                }
                if (buf0 && buf0_size > 0) {
                    [ct setAddress:scheduler.WriteMetal4InlineBytes(buf0, buf0_size) atIndex:0];
                }
                if (buf1 && buf1_size > 0) {
                    [ct setAddress:scheduler.WriteMetal4InlineBytes(buf1, buf1_size) atIndex:1];
                } else if (gpu_buf1 != nil) {
                    [ct setAddress:gpu_buf1.gpuAddress atIndex:1];
                }
                [ce setArgumentTable:ct];
                [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                scheduler.EndEncoding();
                return;
            }
        }
        id<MTLComputeCommandEncoder> ce = scheduler.GetComputeEncoder();
        if (!ce) {
            return;
        }
        [ce setComputePipelineState:pso];
        NSUInteger idx = 0;
        for (id<MTLTexture> tex : textures) {
            [ce setTexture:tex atIndex:idx++];
        }
        if (buf0 && buf0_size > 0) {
            [ce setBytes:buf0 length:buf0_size atIndex:0];
        }
        if (buf1 && buf1_size > 0) {
            [ce setBytes:buf1 length:buf1_size atIndex:1];
        } else if (gpu_buf1 != nil) {
            [ce setBuffer:gpu_buf1 offset:0 atIndex:1];
        }
        [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        scheduler.EndEncoding();
    }
};

DepthEnhancer::DepthEnhancer(const Device& device_)
    : impl{std::make_unique<Impl>()}, device{device_} {}

DepthEnhancer::~DepthEnhancer() {
    if (impl && impl->frames_processed > 0) {
        LOG_INFO(Render_Metal, "DepthEnhancer summary: frames={}", impl->frames_processed);
    }
    ReleaseResources(0);
}

bool DepthEnhancer::IsSupported() const noexcept {
    return impl && !impl->failed && device.IsValid();
}

void DepthEnhancer::ReleaseResources(u64 retire_tick) {
    if (!impl) {
        return;
    }
    impl->ReleaseTextures(device, retire_tick);
    impl->pso_kuwahara = nil;
    impl->pso_linearize = nil;
    impl->pso_normals = nil;
    impl->pso_smooth_normals = nil;
    impl->pso_ao_sun = nil;
    impl->pso_blur_rg = nil;
    impl->pso_bloom_extract = nil;
    impl->pso_bloom_blur = nil;
    impl->pso_composite = nil;
    impl->pso_dof = nil;
    impl->pso_probe = nil;
    impl->pipelines_ready = false;
}

id<MTLTexture> DepthEnhancer::AcquireColorTarget(Scheduler& scheduler, u32 width, u32 height) {
    if (!impl || !impl->EnsurePipelines(device) ||
        !impl->EnsureTargets(device, scheduler, width, height)) {
        return nil;
    }
    return impl->color_input_tex;
}

void DepthEnhancer::GetSmoothedSceneBounds(float& out_center_z,
                                           float& out_half_extent) const noexcept {
    out_center_z = impl ? impl->smoothed_center_z : 11.0f;
    out_half_extent = impl ? impl->smoothed_half_extent : 19.0f;
}

id<MTLTexture> DepthEnhancer::Process(Scheduler& scheduler, id<MTLTexture> input_color,
                                      u32 width, u32 height, id<MTLTexture> depth_src,
                                      const Common::Rectangle<f32>& depth_texcoords,
                                      bool landscape, const DepthEnhancerConfig& config,
                                      id<MTLTexture> shadow_map_tex,
                                      const ShadowMapParams* shadow_map_params) {
    if (!impl || !config.HasAnyActiveEffect() || !input_color ||
        !IsSupportedDepthSource(depth_src)) {
        return input_color;
    }
    if (!impl->EnsurePipelines(device) || !impl->EnsureTargets(device, scheduler, width, height)) {
        return input_color;
    }

    const bool use_3d_sm =
        config.sun_shadows_enabled && config.shadow_mode == 1u &&
        shadow_map_tex != nil && shadow_map_params != nullptr;
    DepthEnhancerConfig effective_cfg = config;
    if (use_3d_sm && shadow_map_params->has_proj != 0u) {
        effective_cfg.far_near_ratio = std::clamp(shadow_map_params->far_near_ratio, 2.0f, 50000.0f);
        if (shadow_map_params->tan_half_fov[1] > 0.05f) {
            effective_cfg.fov_deg = std::clamp(
                2.0f * std::atan(shadow_map_params->tan_half_fov[1]) * (180.0f / kPi), 15.0f,
                100.0f);
        }
    }
    const DepthEnhanceParams params = BuildParams(
        width, height, impl->half_w, impl->half_h, impl->qtr_w, impl->qtr_h,
        depth_texcoords, landscape, effective_cfg, use_3d_sm ? shadow_map_params : nullptr);
    const MTLSize full_grid = ComputeGrid2D(width, height);
    const MTLSize half_grid = ComputeGrid2D(impl->half_w, impl->half_h);
    const MTLSize qtr_grid = ComputeGrid2D(impl->qtr_w, impl->qtr_h);
    const MTLSize tg = MTLSizeMake(8u, 8u, 1u);

    if (impl->probe_buf != nil && impl->frames_processed > 0) {
        const auto* pr = static_cast<const DepthEnhanceProbe*>([impl->probe_buf contents]);
        const float edge_match =
            pr->edge_total > 0
                ? (static_cast<float>(pr->edge_matched) / static_cast<float>(pr->edge_total))
                : 1.0f;
        const float edge_flat =
            pr->edge_total > 0
                ? (static_cast<float>(pr->edge_flat) / static_cast<float>(pr->edge_total))
                : 0.0f;
        const float mean_luma = static_cast<float>(pr->luma_sum_fixed) / (1024.0f * 256.0f);
        if (pr->edge_total >= 24u && mean_luma >= 0.03f && edge_match < 0.30f &&
            edge_flat > 0.55f) {
            ++impl->stale_depth_bad_streak;
            impl->stale_depth_good_streak = 0;
            if (impl->stale_depth_bad_streak >= 2u ||
                (impl->frames_processed <= 2u && impl->stale_depth_bad_streak >= 1u)) {
                if (!impl->stale_depth_suppressed) {
                    impl->stale_depth_suppressed = true;
                    LOG_DEBUG(Render_Metal,
                              "DepthEnhancer suppressing stale depth overlay "
                              "(edges={}/{} match={:.3f} flat={:.3f} luma={:.3f})",
                              pr->edge_matched, pr->edge_total, edge_match, edge_flat, mean_luma);
                }
            }
        } else if (pr->edge_total < 16u || mean_luma < 0.03f || edge_match > 0.45f ||
                   edge_flat < 0.40f) {
            ++impl->stale_depth_good_streak;
            impl->stale_depth_bad_streak = 0;
            if (impl->stale_depth_good_streak >= 2u && impl->stale_depth_suppressed) {
                impl->stale_depth_suppressed = false;
                LOG_DEBUG(Render_Metal,
                          "DepthEnhancer resuming after stale depth overlay cleared "
                          "(edges={}/{} match={:.3f} flat={:.3f} luma={:.3f})",
                          pr->edge_matched, pr->edge_total, edge_match, edge_flat, mean_luma);
            }
        }

        if (!impl->stale_depth_suppressed && pr->valid_count >= 16u && pr->z_max > pr->z_min) {
            const float k = std::max(effective_cfg.far_near_ratio, 1.01f);
            const float zE_min = 1.0f + std::clamp(pr->z_min, 0.0f, 0.999f) * (k - 1.0f);
            const float zE_max = 1.0f + std::clamp(pr->z_max, 0.0f, 0.999f) * (k - 1.0f);
            // Cap far backdrops so distant forest/sky cards never dilute foreground shadow resolution.
            const float zE_max_fit = std::min(zE_max, zE_min + 26.0f);
            const float target_cz = std::clamp(0.5f * (zE_min + zE_max_fit), 4.0f, 45.0f);
            const float span = std::max(zE_max_fit - zE_min, 4.0f);
            const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
            const float tan_x = std::tan(std::clamp(effective_cfg.fov_deg, 15.0f, 110.0f) * (kPi / 360.0f)) * aspect;
            // Generous 1.90x ortho extent covers off-screen submitted casters before they enter view.
            const float target_he = std::clamp(
                std::max(span * 1.0f, target_cz * tan_x * 1.90f), 10.0f, 48.0f);
            if (!impl->has_smoothed_bounds) {
                impl->smoothed_center_z = target_cz;
                impl->smoothed_half_extent = target_he;
                impl->has_smoothed_bounds = true;
            } else {
                // Wide deadband + asymmetric hysteresis stops the shadow frustum from pumping
                // when foreground trees/props cross the viewport border.
                const float cz_delta = std::abs(target_cz - impl->smoothed_center_z);
                if (cz_delta > std::max(1.25f, impl->smoothed_center_z * 0.12f)) {
                    impl->smoothed_center_z = impl->smoothed_center_z * 0.95f + target_cz * 0.05f;
                }
                if (target_he > impl->smoothed_half_extent * 1.15f) {
                    impl->smoothed_half_extent =
                        impl->smoothed_half_extent * 0.90f + target_he * 0.10f;
                } else if (target_he < impl->smoothed_half_extent * 0.72f) {
                    impl->smoothed_half_extent =
                        impl->smoothed_half_extent * 0.985f + target_he * 0.015f;
                }
            }
        }
        if (IsDebugEnabled() && (impl->frames_processed == 2 || (impl->frames_processed % 30) == 0)) {
            const float avg_ao =
                pr->valid_count > 0
                    ? (static_cast<float>(pr->ao_sum_fixed) / (1024.0f * static_cast<float>(pr->valid_count)))
                    : 1.0f;
            LOG_INFO(Render_Metal,
                     "DepthEnhancer probe #{}: d=[{:.5f},{:.5f}] zlin=[{:.4f},{:.4f}] "
                     "sky={} valid={} near_ui={} avg_ao={:.3f} sm3d={} cz={:.2f} he={:.2f} "
                     "edges={}/{} match={:.3f} flat={:.3f} luma={:.3f} stale={}",
                     impl->frames_processed, pr->d_min, pr->d_max, pr->z_min, pr->z_max,
                     pr->sky_count, pr->valid_count, pr->near_ui_count, avg_ao,
                     use_3d_sm, impl->smoothed_center_z, impl->smoothed_half_extent,
                     pr->edge_matched, pr->edge_total, edge_match, edge_flat, mean_luma,
                     impl->stale_depth_suppressed);
        }
    }

    device.FlushResidencyChanges(scheduler.CompletedTick());

    // 1. Linearize depth
    impl->DispatchCompute(scheduler, impl->pso_linearize, {depth_src, impl->zlin_tex},
                          &params, sizeof(params), nullptr, 0, nil, full_grid, tg);

    // When a 2D fullscreen menu/video covers a stale 3D depth buffer, return raw color untouched
    // while keeping the zero-stall probe alive so Enhanced Mode resumes immediately on exit.
    if (impl->stale_depth_suppressed && config.viz_mode == DepthEnhancerConfig::VizMode::None) {
        if (impl->pso_probe != nil && impl->probe_buf != nil) {
            impl->DispatchCompute(scheduler, impl->pso_probe,
                                  {depth_src, impl->zlin_tex, impl->ao_sun_blur_tex, input_color},
                                  &params, sizeof(params), nullptr, 0, impl->probe_buf,
                                  MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
        }
        ++impl->frames_processed;
        return input_color;
    }

    // 2. Optional painterly Kuwahara pass (before lighting so edges/shadows stay crisp)
    id<MTLTexture> base_color_tex = input_color;
    if (config.kuwahara_enabled) {
        impl->DispatchCompute(scheduler, impl->pso_kuwahara,
                              {input_color, impl->zlin_tex, impl->kuwahara_tex},
                              &params, sizeof(params), nullptr, 0, nil, full_grid, tg);
        base_color_tex = impl->kuwahara_tex;
    }

    // 3. Shared edge-aware normal reconstruction + bilateral facet smoothing
    impl->DispatchCompute(scheduler, impl->pso_normals, {impl->zlin_tex, impl->normal_tex},
                          &params, sizeof(params), nullptr, 0, nil, full_grid, tg);
    {
        const s32 stride = std::clamp<s32>(static_cast<s32>((height + 240u) / 480u), 1, 3);
        const s32 n_axis_h[2]{stride, 0};
        const s32 n_axis_v[2]{0, stride};
        impl->DispatchCompute(scheduler, impl->pso_smooth_normals,
                              {impl->normal_tex, impl->zlin_tex, impl->normal_tmp_tex},
                              &params, sizeof(params), n_axis_h, sizeof(n_axis_h), nil, full_grid,
                              tg);
        impl->DispatchCompute(scheduler, impl->pso_smooth_normals,
                              {impl->normal_tmp_tex, impl->zlin_tex, impl->normal_tex},
                              &params, sizeof(params), n_axis_v, sizeof(n_axis_v), nil, full_grid,
                              tg);
        const s32 n_fine_h[2]{1, 0};
        const s32 n_fine_v[2]{0, 1};
        impl->DispatchCompute(scheduler, impl->pso_smooth_normals,
                              {impl->normal_tex, impl->zlin_tex, impl->normal_tmp_tex},
                              &params, sizeof(params), n_fine_h, sizeof(n_fine_h), nil, full_grid,
                              tg);
        impl->DispatchCompute(scheduler, impl->pso_smooth_normals,
                              {impl->normal_tmp_tex, impl->zlin_tex, impl->normal_tex},
                              &params, sizeof(params), n_fine_v, sizeof(n_fine_v), nil, full_grid,
                              tg);
    }

    // 4. Half-res multi-scale GTAO + screen-space directional sun shadows + bilateral blur
    const bool need_ao_sun =
        (config.ssao_enabled && config.ssao_strength > 0.001f) ||
        (!use_3d_sm && config.sun_shadows_enabled && config.sun_shadow_strength > 0.001f) ||
        config.viz_mode == DepthEnhancerConfig::VizMode::AO ||
        config.viz_mode == DepthEnhancerConfig::VizMode::AORaw ||
        (!use_3d_sm && config.viz_mode == DepthEnhancerConfig::VizMode::SunShadow) ||
        IsDebugEnabled();
    if (need_ao_sun) {
        impl->DispatchCompute(scheduler, impl->pso_ao_sun,
                              {impl->zlin_tex, impl->normal_tex, impl->ao_sun_raw_tex},
                              &params, sizeof(params), nullptr, 0, nil, half_grid, tg);
        const s32 axis_h[2]{1, 0};
        const s32 axis_v[2]{0, 1};
        impl->DispatchCompute(
            scheduler, impl->pso_blur_rg,
            {impl->ao_sun_raw_tex, impl->zlin_tex, impl->normal_tex, impl->ao_sun_tmp_tex},
            &params, sizeof(params), axis_h, sizeof(axis_h), nil, half_grid, tg);
        impl->DispatchCompute(
            scheduler, impl->pso_blur_rg,
            {impl->ao_sun_tmp_tex, impl->zlin_tex, impl->normal_tex, impl->ao_sun_blur_tex},
            &params, sizeof(params), axis_v, sizeof(axis_v), nil, half_grid, tg);
    }

    // 5. Quarter-res soft bloom extract + separable blur
    const bool need_bloom =
        (config.bloom_enabled && config.bloom_strength > 0.001f) ||
        config.viz_mode == DepthEnhancerConfig::VizMode::Bloom;
    if (need_bloom) {
        impl->DispatchCompute(scheduler, impl->pso_bloom_extract,
                              {base_color_tex, impl->bloom_a_tex},
                              &params, sizeof(params), nullptr, 0, nil, qtr_grid, tg);
        const s32 axis_h[2]{1, 0};
        const s32 axis_v[2]{0, 1};
        impl->DispatchCompute(scheduler, impl->pso_bloom_blur,
                              {impl->bloom_a_tex, impl->bloom_b_tex},
                              &params, sizeof(params), axis_h, sizeof(axis_h), nil, qtr_grid, tg);
        impl->DispatchCompute(scheduler, impl->pso_bloom_blur,
                              {impl->bloom_b_tex, impl->bloom_a_tex},
                              &params, sizeof(params), axis_v, sizeof(axis_v), nil, qtr_grid, tg);
    }

    // 6. Composite (writes comp_tex when DoF follows, or straight to output_tex otherwise)
    const bool need_dof =
        (config.dof_enabled && config.dof_strength > 0.001f &&
         (config.viz_mode == DepthEnhancerConfig::VizMode::None ||
          config.viz_mode == DepthEnhancerConfig::VizMode::Split)) ||
        config.viz_mode == DepthEnhancerConfig::VizMode::DoF;
    id<MTLTexture> comp_dst = need_dof ? impl->comp_tex : impl->output_tex;

    id<MTLTexture> bound_sm = use_3d_sm ? shadow_map_tex : impl->dummy_shadow_tex;
    impl->DispatchCompute(scheduler, impl->pso_composite,
                          {base_color_tex, impl->zlin_tex, impl->normal_tex, impl->ao_sun_blur_tex,
                           impl->ao_sun_raw_tex, impl->bloom_a_tex, comp_dst, input_color,
                           bound_sm},
                          &params, sizeof(params), nullptr, 0, nil, full_grid, tg);

    // 7. Optional Diorama Tilt-Shift + Depth-of-Field gather
    if (need_dof) {
        impl->DispatchCompute(scheduler, impl->pso_dof,
                              {impl->comp_tex, impl->zlin_tex, input_color, impl->output_tex},
                              &params, sizeof(params), nullptr, 0, nil, full_grid, tg);
    }

    // 8. Zero-stall scene bounds & depth-vs-color silhouette consistency probe
    if (impl->pso_probe != nil && impl->probe_buf != nil) {
        impl->DispatchCompute(scheduler, impl->pso_probe,
                              {depth_src, impl->zlin_tex, impl->ao_sun_blur_tex, input_color},
                              &params, sizeof(params), nullptr, 0, impl->probe_buf,
                              MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
    }

    ++impl->frames_processed;
    return impl->output_tex;
}

} // namespace Metal
