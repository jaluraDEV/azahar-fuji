// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#import <QuartzCore/CAMetalLayer.h>
#include <memory>
#include "core/frontend/emu_window.h"

namespace Core {
class System;
}

class FujiEmuWindow final : public Frontend::EmuWindow {
public:
    FujiEmuWindow();
    ~FujiEmuWindow() override;

    void PollEvents() override;
    std::unique_ptr<Frontend::GraphicsContext> CreateSharedContext() const override;

    void AttachSurface(CAMetalLayer* metal_layer, u32 pixel_width, u32 pixel_height,
                       float backing_scale, Core::System* system);

    void UpdateDrawableSize(u32 pixel_width, u32 pixel_height, float backing_scale,
                            Core::System* system);

    void RefreshLayout();

    void DetachSurface(Core::System* system);

private:
    CAMetalLayer* attached_layer = nil;
    float current_scale = 1.0f;
    u32 last_pixel_width = 800;
    u32 last_pixel_height = 960;
};
