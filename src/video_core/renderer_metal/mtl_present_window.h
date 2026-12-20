// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <memory>
#include "common/common_types.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Frontend {
class EmuWindow;
}

namespace Metal {

class Device;
class Scheduler;

struct PresentFrame {
    u32 width = 0;
    u32 height = 0;
    u64 ready_event_value = 0;
    double min_present_duration = 0.0;
    /// Time in ms spent waiting for a free frame in the GetRenderFrame() call for this frame.
    double get_render_frame_wait_ms = 0.0;
    struct Impl;
    std::unique_ptr<Impl> impl;

    explicit PresentFrame();
    ~PresentFrame();

#ifdef __OBJC__
    [[nodiscard]] id<MTLTexture> GetTexture() const noexcept;
#endif
};

class PresentWindow {
public:
    explicit PresentWindow(const Device& device, Frontend::EmuWindow& emu_window,
                           Scheduler& scheduler);
    ~PresentWindow();

    PresentWindow(const PresentWindow&) = delete;
    PresentWindow& operator=(const PresentWindow&) = delete;

    /// Returns an available offscreen frame sized to at least `width` x `height`.
    [[nodiscard]] PresentFrame* GetRenderFrame(u32 width, u32 height);

    /// Returns the most recently submitted offscreen frame (if still retained), or nullptr.
    [[nodiscard]] PresentFrame* GetLastPresentFrame() const noexcept;

    /// Queues `frame` for presentation on the CAMetalLayer. When `min_duration_override >= 0.0`,
    /// overrides the compositor pacing duration (used by MetalFX frame interpolation).
    void Present(PresentFrame* frame, double min_duration_override = -1.0);

    /// Returns the last sampled display refresh rate in Hz.
    [[nodiscard]] float GetRefreshRateHz() const noexcept;

    /// Updates layer bindings when the window surface or scale changes.
    void NotifySurfaceChanged();

    /// Blocks until all queued frames have finished presenting.
    void WaitPresent();

private:
    void RecreateFrame(PresentFrame* frame, u32 width, u32 height);
    void CopyToDrawable(PresentFrame* frame);
    void PresentThread(std::stop_token token);

    struct Impl;
    std::unique_ptr<Impl> impl;

    const Device& device;
    Frontend::EmuWindow& emu_window;
    Scheduler& scheduler;
};

} // namespace Metal
