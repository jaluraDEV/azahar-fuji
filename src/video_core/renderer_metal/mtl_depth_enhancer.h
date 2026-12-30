// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <memory>
#include "common/common_types.h"
#include "common/math_util.h"
#include "video_core/renderer_metal/mtl_motion_vectors.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

class Device;
class Scheduler;

struct DepthEnhancerConfig {
    bool enabled = false;

    // Multi-scale GTAO (MXAO-style)
    bool ssao_enabled = true;
    float ssao_strength = 1.15f;
    float ssao_radius = 1.35f;
    float ao_depth_sigma = 0.06f;

    // Screen-space directional sun shadows & warm/cool relighting
    bool sun_shadows_enabled = true;
    /// 0 = Screen-Space raymarch, 1 = 3D Directional Shadow Map (Beta).
    u32 shadow_mode = 1u;
    float sun_shadow_strength = 0.65f;
    float sun_shadow_length = 1.25f;
    float sun_azimuth_deg = 215.0f;
    float sun_elevation_deg = 48.0f;
    bool relight_enabled = true;
    float relight_strength = 0.55f;

    // Rim light
    bool rim_enabled = true;
    float rim_strength = 0.65f;
    float rim_angle_deg = 130.0f;
    float rim_color[3]{1.0f, 0.94f, 0.80f};

    // Depth fog
    bool fog_enabled = true;
    float fog_start = 0.14f;
    float fog_end = 0.82f;
    float fog_strength = 0.16f;
    float fog_color[3]{0.76f, 0.85f, 0.96f};
    bool fog_affect_sky = false;

    // Optional foreground-only depth outlines
    bool outline_enabled = false;
    float outline_strength = 0.35f;
    float outline_threshold = 0.09f;

    // Soft bloom
    bool bloom_enabled = true;
    float bloom_strength = 0.22f;
    float bloom_threshold = 0.84f;

    // Tilt-shift / Depth-of-Field diorama blur
    bool dof_enabled = true;
    float dof_strength = 0.35f;
    float dof_focus = 0.08f;
    float dof_range = 0.14f;

    // Painterly Kuwahara filter (reDS-style)
    bool kuwahara_enabled = false;
    float kuwahara_radius = 2.0f;

    // Subtle filmic contrast + vibrance grade
    float grade_strength = 0.40f;

    // Live A/B split-screen comparison
    bool split_enabled = false;
    float split_pos = 0.50f;

    float far_near_ratio = 100.0f;
    float fov_deg = 45.0f;
    float sky_threshold = 0.9990f;
    float ui_near_cutoff = 0.002f;
    bool invert_depth = false;
    bool w_buffering = false;

    enum class VizMode : u32 {
        None = 0,
        Normals = 1,
        AO = 2,
        AORaw = 3,
        Depth = 4,
        Outline = 5,
        Rim = 6,
        Fog = 7,
        Split = 8,
        SunShadow = 9,
        Bloom = 10,
        DoF = 11,
    };
    VizMode viz_mode = VizMode::None;

    [[nodiscard]] bool HasAnyActiveEffect() const noexcept {
        if (!enabled) {
            return false;
        }
        if (viz_mode != VizMode::None || split_enabled) {
            return true;
        }
        return (ssao_enabled && ssao_strength > 0.001f) ||
               (sun_shadows_enabled && sun_shadow_strength > 0.001f) ||
               (relight_enabled && relight_strength > 0.001f) ||
               (rim_enabled && rim_strength > 0.001f) ||
               (fog_enabled && fog_strength > 0.001f) ||
               (outline_enabled && outline_strength > 0.001f) ||
               (bloom_enabled && bloom_strength > 0.001f) ||
               (dof_enabled && dof_strength > 0.001f) ||
               kuwahara_enabled ||
               grade_strength > 0.001f;
    }

    /// Reads user settings and applies optional `AZAHAR_METAL_ENHANCE_*` overrides.
    [[nodiscard]] static DepthEnhancerConfig FromSettings() noexcept;
};

/// Multi-pass compute "Remastered" post-processor using the real 3DS depth buffer to provide
/// shared edge-aware normals, multi-scale GTAO, screen-space directional sun shadows, warm/cool
/// relighting, rim light, depth fog, outlines, soft bloom, tilt-shift/DoF, and optional Kuwahara.
class DepthEnhancer {
public:
    explicit DepthEnhancer(const Device& device);
    ~DepthEnhancer();

    DepthEnhancer(const DepthEnhancer&) = delete;
    DepthEnhancer& operator=(const DepthEnhancer&) = delete;

    [[nodiscard]] bool IsSupported() const noexcept;
    void ReleaseResources(u64 retire_tick = 0);

#ifdef __OBJC__
    [[nodiscard]] id<MTLTexture> AcquireColorTarget(Scheduler& scheduler, u32 width, u32 height);

    [[nodiscard]] id<MTLTexture> Process(Scheduler& scheduler, id<MTLTexture> input_color,
                                         u32 width, u32 height, id<MTLTexture> depth_src,
                                         const Common::Rectangle<f32>& depth_texcoords,
                                         bool landscape, const DepthEnhancerConfig& config,
                                         id<MTLTexture> shadow_map_tex = nil,
                                         const ShadowMapParams* shadow_map_params = nullptr);

    /// Returns the smoothed view-space scene center/extent estimated from the zero-stall depth
    /// probe so `RasterizerMetal` can auto-fit the 3D directional shadow map without GPU stalls.
    void GetSmoothedSceneBounds(float& out_center_z, float& out_half_extent) const noexcept;
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    const Device& device;
};

} // namespace Metal
