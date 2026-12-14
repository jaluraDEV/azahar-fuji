// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string_view>
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_device.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

struct RenderPassAttachmentKey {
    const void* texture = nullptr;
    const void* resolve_texture = nullptr;
    u32 level = 0;
    u32 slice = 0;
    bool has_clear = false;

    bool operator==(const RenderPassAttachmentKey&) const = default;
};

struct RenderPassKey {
    RenderPassAttachmentKey color{};
    RenderPassAttachmentKey depth{};
    RenderPassAttachmentKey stencil{};

    bool operator==(const RenderPassKey&) const = default;
};

class Scheduler {
public:
    explicit Scheduler(const Device& device);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    [[nodiscard]] u64 CurrentTick() const noexcept;
    [[nodiscard]] u64 CompletedTick() const noexcept;
    [[nodiscard]] bool IsFree(u64 tick) const noexcept;

    /// Waits on the CPU until the GPU reaches at least `tick`.
    void Wait(u64 tick);

    /// Submits currently recorded commands cleanly and optionally waits until completion.
    void Flush(bool wait = false, bool signal_present_event = false);

    /// Submits and blocks until the GPU is completely idle.
    void Finish();

    /// Ends any active render, compute, or blit encoder.
    void EndEncoding();

    void PushDebugGroup(std::string_view label);
    void PopDebugGroup();

    /// Dispatches a deferred command buffer operation in the current command buffer.
    void Record(const std::function<void()>& func);

    [[nodiscard]] u64 LatestSignalEventValue() const noexcept;

#ifdef __OBJC__
    [[nodiscard]] id<MTLCommandBuffer> GetCommandBuffer();
    [[nodiscard]] id<MTLSharedEvent> GetPresentEvent() const noexcept;

    /// Returns a render command encoder compatible with `key` and `descriptor`, reusing the active
    /// encoder when attachments match and load actions preserve tile state.
    [[nodiscard]] id<MTLRenderCommandEncoder> BeginRenderPass(const RenderPassKey& key,
                                                              MTLRenderPassDescriptor* descriptor,
                                                              bool allow_coalesce = true);

    [[nodiscard]] id<MTLComputeCommandEncoder> GetComputeEncoder();
    [[nodiscard]] id<MTLBlitCommandEncoder> GetBlitEncoder();
#endif

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    const Device& device;
};

} // namespace Metal
