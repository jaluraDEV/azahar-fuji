// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <memory>
#include "common/common_types.h"
#include "common/math_util.h"
#include "core/frontend/framebuffer_layout.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

class Device;
class Scheduler;

/// Generates midpoint (t = 0.5) interpolated frames for the 3DS Top Screen using a GPU-resident
/// hierarchical optical-flow pyramid feeding `MTL4FXFrameInterpolator` (macOS 26+ unified queue)
/// or `MTLFXFrameInterpolator` (Metal 3 fallback).
class FrameInterpolator {
public:
    explicit FrameInterpolator(const Device& device);
    ~FrameInterpolator();

    FrameInterpolator(const FrameInterpolator&) = delete;
    FrameInterpolator& operator=(const FrameInterpolator&) = delete;

    /// Controls real 3DS depth normalization (defaults from `AZAHAR_METAL_FI_REAL_DEPTH`:
    /// `0`/`off`, `norm_only` for timeout bisection, or `1`/`on`).
    enum class RealDepthMode : u8 {
        Off = 0,
        NormOnly = 1,
        Enabled = 2,
    };

    /// Diagnostic visualization overlay (defaults from `AZAHAR_METAL_FI_VIZ`:
    /// `mv`, `depth`, `cut`, `diff`, `split`, `depth_blend`, `mv_src`).
    enum class VizMode : u8 {
        None = 0,
        MotionVectors = 1,
        Depth = 2,
        CutDup = 3,
        Diff = 4,
        Split = 5,
        DepthBlend = 6,
        MotionSource = 7,
    };

    /// Returns whether MetalFX frame interpolation is supported on this device & OS.
    [[nodiscard]] bool IsSupported() const noexcept;

    /// Overrides the real-depth mode (useful for deterministic tests and runtime toggling).
    void SetRealDepthMode(RealDepthMode mode) noexcept;

    /// Overrides the diagnostic visualization overlay mode.
    void SetVizMode(VizMode mode) noexcept;

    /// Overrides whether the normalized depth buffer should be inverted (`depthReversed`).
    void SetDepthReversed(bool reversed) noexcept;

    /// Drops temporal history (e.g., when disabled, paused, or changing screen layout).
    void Reset();

    /// Signals a scene cut detected by geometry matching so MetalFX resets history immediately.
    void NotifySceneCut() noexcept;

    /// Releases all GPU textures, buffers, and MetalFX interpolator objects.
    void ReleaseResources(u64 retire_tick = 0);

    /// Returns cumulative GPU-detected duplicate top-screen frames (zero CPU stall).
    [[nodiscard]] u64 GetDetectedDupCount() const noexcept;

    /// Returns how many frames normalized a real source depth texture.
    [[nodiscard]] u64 GetRealDepthFrameCount() const noexcept;

    /// Returns how many frames composed geometry motion vectors.
    [[nodiscard]] u64 GetGeoMVFrameCount() const noexcept;

    /// Returns whether a diagnostic visualization overlay is active (disables frame alternation).
    [[nodiscard]] bool IsVizActive() const noexcept;

#ifdef __OBJC__
    /// Accepts a normalized BGRA8Unorm top-screen color texture (`curr_normalized`, private GPU
    /// storage, matching `width x height`) from a **new** distinct game frame (`dt_seconds`).
    /// Returns the interpolated midpoint texture (`t = 0.5`) when history is warmed up, or `nil`
    /// during the initial warm-up frames / on error / when unsupported.
    [[nodiscard]] id<MTLTexture> ProcessNormalizedFrame(
        Scheduler& scheduler, id<MTLTexture> curr_normalized, u32 width, u32 height,
        float dt_seconds, id<MTLTexture> depth_src = nil,
        const Common::Rectangle<f32>& depth_texcoords = {0.f, 0.f, 1.f, 1.f},
        bool depth_landscape = true, id<MTLTexture> mv_src = nil);

    /// Returns the active normalized target texture for the next frame slot so callers can
    /// render/normalize the rotated 3DS framebuffer straight into it without an extra copy.
    [[nodiscard]] id<MTLTexture> AcquireCurrentColorTarget(Scheduler& scheduler,
                                                           u32 width, u32 height);
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    const Device& device;
};

} // namespace Metal
