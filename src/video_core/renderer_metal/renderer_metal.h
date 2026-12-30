// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <functional>
#include <memory>
#include "common/math_util.h"
#include "common/vector_math.h"
#include "video_core/pica/regs_external.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_post_processing.h"
#include "video_core/renderer_metal/mtl_present_window.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"

namespace Core {
class System;
}

namespace Frontend {
class EmuWindow;
}

namespace Layout {
enum class DisplayOrientation;
struct FramebufferLayout;
} // namespace Layout

namespace Pica {
class PicaCore;
}

namespace Metal {

struct ScreenInfo {
    u32 width = 0;
    u32 height = 0;
    Pica::PixelFormat format = Pica::PixelFormat::RGBA8;
    Common::Rectangle<f32> texcoords{0.f, 0.f, 1.f, 1.f};
    Common::Rectangle<f32> depth_texcoords{0.f, 0.f, 1.f, 1.f};
    u64 mv_frame_id = 0;
    u64 shadow_frame_id = 0;
    bool mv_scene_cut = false;

    struct Impl;
    std::shared_ptr<Impl> impl;

    ScreenInfo();
    ~ScreenInfo();

#ifdef __OBJC__
    void SetDisplayTexture(id<MTLTexture> tex);
    void SetDepthTexture(id<MTLTexture> tex, const Common::Rectangle<f32>& depth_tc);
#endif
};

class RendererMetal : public VideoCore::RendererBase {
public:
    explicit RendererMetal(Core::System& system, Pica::PicaCore& pica, Frontend::EmuWindow& window,
                           Frontend::EmuWindow* secondary_window);
    ~RendererMetal() override;

    VideoCore::RasterizerInterface* Rasterizer() override {
        return &rasterizer;
    }

    void SwapBuffers() override;
    void TryPresent(int timeout_ms, bool is_secondary) override {}
    void NotifySurfaceChanged(bool second) override;

protected:
    void LimitFramesAheadOfGpu() override;

private:
    struct PresentDrawInfo {
        std::array<f32, 16> modelview{};
        Common::Vec4f i_resolution{};
        Common::Vec4f o_resolution{};
        Common::Vec4f tex_res{};
        Common::Vec4f uv_bounds{};
        s32 screen_id_l = 0;
        s32 screen_id_r = 0;
        s32 layer = 0;
        s32 reverse_interlaced = 0;
        s32 pre_oriented = 0;
        s32 interlaced_horizontal = 0;
        s32 is_portrait = 0;
        s32 pad0 = 0;
    };
    static_assert(sizeof(PresentDrawInfo) == 160);

    void InitPresentationObjects();
    void ReloadPipeline(Settings::StereoRenderOption render_3d);
    void PrepareRenderTarget();
    void FillScreen(Common::Vec3<u8> color, ScreenInfo& screen_info);
    void LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer, ScreenInfo& screen_info,
                            bool right_eye);
    void ConfigureScreenTexture(ScreenInfo& screen_info, u32 width, u32 height,
                                Pica::PixelFormat format);

    void DrawScreens(PresentFrame* frame, const Layout::FramebufferLayout& layout, bool flipped,
                     u32 target_tag);
    void RenderScreensToTexture(void* mtl_texture, const Layout::FramebufferLayout& layout,
                                bool flipped, bool draw_cursor, u32 target_tag);
    void PrepareUpscaledScreens(const Layout::FramebufferLayout& layout, u32 target_tag);
    void ReleaseMetalFXSlots(u32 target_tag = ~0u);
    void DrawTopScreen(const Layout::FramebufferLayout& layout,
                       const Common::Rectangle<u32>& top_screen);
    void DrawBottomScreen(const Layout::FramebufferLayout& layout,
                          const Common::Rectangle<u32>& bottom_screen);
    void DrawSingleScreen(u32 screen_id, float x, float y, float w, float h,
                          Layout::DisplayOrientation orientation);
    void DrawSingleScreenStereo(u32 screen_id_l, u32 screen_id_r, float x, float y, float w,
                                float h, Layout::DisplayOrientation orientation);
    void ApplySecondLayerOpacity(float alpha);
    void DrawCursor(const Layout::FramebufferLayout& layout);
    void RenderToWindow(PresentWindow& present_window, const Layout::FramebufferLayout& layout,
                        bool flipped, u32 target_tag, double min_duration_override = -1.0);
    void RenderScreenshot();

    struct Impl;
    std::unique_ptr<Impl> impl;

    Pica::PicaCore& pica;
    Device device;
    Scheduler scheduler;
    TextureRuntime runtime;
    PresentWindow main_present_window;
    std::unique_ptr<PresentWindow> secondary_present_window;
    StreamBuffer vertex_buffer;
    StreamBuffer staging_buffer;
    RasterizerMetal rasterizer;

    std::array<ScreenInfo, 3> screen_infos{};
    PresentDrawInfo draw_info{};
    u32 current_pipeline_index = 0;
    bool first_frame = true;
    u64 last_frame_tick = 0;
};

using TopFrameCaptureCallback = std::function<void(const u8* bgra, u32 width, u32 height)>;
void RequestTopFrameCapture(bool capture_mid, bool capture_curr, TopFrameCaptureCallback mid_cb,
                            TopFrameCaptureCallback curr_cb);
[[nodiscard]] bool IsTopFrameCapturePending() noexcept;

} // namespace Metal
