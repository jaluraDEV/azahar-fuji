// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <vector>
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

enum class DebugGroupTarget {
    CommandBuffer,
    Render,
    Compute,
    Blit,
};

struct Scheduler::Impl {
    id<MTLCommandBuffer> command_buffer = nil;
    id<MTLRenderCommandEncoder> render_encoder = nil;
    id<MTLComputeCommandEncoder> compute_encoder = nil;
    id<MTLBlitCommandEncoder> blit_encoder = nil;
    id<MTLSharedEvent> present_event = nil;

    RenderPassKey current_pass_key{};
    bool has_active_pass = false;
    std::vector<DebugGroupTarget> debug_group_stack;

    u64 current_tick = 1;
    u64 latest_event_value = 0;
    std::atomic<u64> completed_tick{0};
    std::mutex wait_mutex;
    std::condition_variable wait_cv;
};

Scheduler::Scheduler(const Device& device_) : impl{std::make_unique<Impl>()}, device{device_} {
    @autoreleasepool {
        if (device.IsValid()) {
            impl->present_event = [device.GetDevice() newSharedEvent];
        }
    }
}

Scheduler::~Scheduler() {
    Finish();
}

u64 Scheduler::CurrentTick() const noexcept {
    return impl->current_tick;
}

u64 Scheduler::CompletedTick() const noexcept {
    return impl->completed_tick.load(std::memory_order_acquire);
}

bool Scheduler::IsFree(u64 tick) const noexcept {
    return CompletedTick() >= tick;
}

u64 Scheduler::LatestSignalEventValue() const noexcept {
    return impl->latest_event_value;
}

id<MTLSharedEvent> Scheduler::GetPresentEvent() const noexcept {
    return impl->present_event;
}

id<MTLCommandBuffer> Scheduler::GetCommandBuffer() {
    if (!impl->command_buffer && device.IsValid()) {
        @autoreleasepool {
            impl->command_buffer = [device.GetCommandQueue() commandBuffer];
        }
    }
    return impl->command_buffer;
}

void Scheduler::EndEncoding() {
    @autoreleasepool {
        auto pop_encoder_groups = [this](DebugGroupTarget target, id<MTLCommandEncoder> encoder) {
            while (!impl->debug_group_stack.empty() && impl->debug_group_stack.back() == target) {
                if (encoder != nil) {
                    [encoder popDebugGroup];
                }
                impl->debug_group_stack.pop_back();
            }
        };

        if (impl->render_encoder) {
            pop_encoder_groups(DebugGroupTarget::Render, impl->render_encoder);
            [impl->render_encoder endEncoding];
            impl->render_encoder = nil;
            impl->has_active_pass = false;
            impl->current_pass_key = {};
        }
        if (impl->compute_encoder) {
            pop_encoder_groups(DebugGroupTarget::Compute, impl->compute_encoder);
            [impl->compute_encoder endEncoding];
            impl->compute_encoder = nil;
        }
        if (impl->blit_encoder) {
            pop_encoder_groups(DebugGroupTarget::Blit, impl->blit_encoder);
            [impl->blit_encoder endEncoding];
            impl->blit_encoder = nil;
        }
    }
}

id<MTLRenderCommandEncoder> Scheduler::BeginRenderPass(const RenderPassKey& key,
                                                       MTLRenderPassDescriptor* descriptor,
                                                       bool allow_coalesce) {
    if (allow_coalesce && impl->render_encoder && impl->has_active_pass &&
        !key.color.has_clear && !key.depth.has_clear && !key.stencil.has_clear &&
        impl->current_pass_key == key) {
        return impl->render_encoder;
    }

    EndEncoding();
    id<MTLCommandBuffer> cmdbuf = GetCommandBuffer();
    if (!cmdbuf || !descriptor) {
        return nil;
    }

    impl->render_encoder = [cmdbuf renderCommandEncoderWithDescriptor:descriptor];
    impl->current_pass_key = key;
    impl->current_pass_key.color.has_clear = false;
    impl->current_pass_key.depth.has_clear = false;
    impl->current_pass_key.stencil.has_clear = false;
    impl->has_active_pass = (impl->render_encoder != nil);
    return impl->render_encoder;
}

id<MTLComputeCommandEncoder> Scheduler::GetComputeEncoder() {
    if (impl->compute_encoder) {
        return impl->compute_encoder;
    }
    EndEncoding();
    id<MTLCommandBuffer> cmdbuf = GetCommandBuffer();
    if (!cmdbuf) {
        return nil;
    }
    impl->compute_encoder = [cmdbuf computeCommandEncoder];
    return impl->compute_encoder;
}

id<MTLBlitCommandEncoder> Scheduler::GetBlitEncoder() {
    if (impl->blit_encoder) {
        return impl->blit_encoder;
    }
    EndEncoding();
    id<MTLCommandBuffer> cmdbuf = GetCommandBuffer();
    if (!cmdbuf) {
        return nil;
    }
    impl->blit_encoder = [cmdbuf blitCommandEncoder];
    return impl->blit_encoder;
}

void Scheduler::PushDebugGroup(std::string_view label) {
    @autoreleasepool {
        NSString* ns_label = [[NSString alloc] initWithBytes:label.data()
                                                      length:label.size()
                                                    encoding:NSUTF8StringEncoding];
        if (impl->render_encoder) {
            [impl->render_encoder pushDebugGroup:ns_label];
            impl->debug_group_stack.push_back(DebugGroupTarget::Render);
        } else if (impl->compute_encoder) {
            [impl->compute_encoder pushDebugGroup:ns_label];
            impl->debug_group_stack.push_back(DebugGroupTarget::Compute);
        } else if (impl->blit_encoder) {
            [impl->blit_encoder pushDebugGroup:ns_label];
            impl->debug_group_stack.push_back(DebugGroupTarget::Blit);
        } else if (id<MTLCommandBuffer> cmdbuf = GetCommandBuffer()) {
            [cmdbuf pushDebugGroup:ns_label];
            impl->debug_group_stack.push_back(DebugGroupTarget::CommandBuffer);
        }
    }
}

void Scheduler::PopDebugGroup() {
    @autoreleasepool {
        if (impl->debug_group_stack.empty()) {
            return;
        }
        const DebugGroupTarget target = impl->debug_group_stack.back();
        impl->debug_group_stack.pop_back();
        switch (target) {
        case DebugGroupTarget::Render:
            if (impl->render_encoder) {
                [impl->render_encoder popDebugGroup];
            }
            break;
        case DebugGroupTarget::Compute:
            if (impl->compute_encoder) {
                [impl->compute_encoder popDebugGroup];
            }
            break;
        case DebugGroupTarget::Blit:
            if (impl->blit_encoder) {
                [impl->blit_encoder popDebugGroup];
            }
            break;
        case DebugGroupTarget::CommandBuffer:
            if (impl->command_buffer) {
                [impl->command_buffer popDebugGroup];
            }
            break;
        }
    }
}

void Scheduler::Record(const std::function<void()>& func) {
    func();
}

void Scheduler::Flush(bool wait, bool signal_present_event) {
    @autoreleasepool {
        EndEncoding();

        if (!impl->command_buffer) {
            if (wait && impl->current_tick > 1) {
                Wait(impl->current_tick - 1);
            }
            return;
        }

        const u64 signal_tick = impl->current_tick++;
        while (!impl->debug_group_stack.empty() &&
               impl->debug_group_stack.back() == DebugGroupTarget::CommandBuffer) {
            [impl->command_buffer popDebugGroup];
            impl->debug_group_stack.pop_back();
        }
        impl->debug_group_stack.clear();
        id<MTLCommandBuffer> cmdbuf = impl->command_buffer;
        impl->command_buffer = nil;

        if (signal_present_event && impl->present_event) {
            impl->latest_event_value = signal_tick;
            [cmdbuf encodeSignalEvent:impl->present_event value:signal_tick];
        }

        Impl* impl_ptr = impl.get();
        [cmdbuf addCompletedHandler:^(id<MTLCommandBuffer> completed) {
            if (completed.status == MTLCommandBufferStatusError) {
                LOG_ERROR(Render_Metal, "Metal command buffer failed (tick {}): {}", signal_tick,
                          completed.error ? [[completed.error localizedDescription] UTF8String]
                                          : "Unknown error");
            }
            std::lock_guard lock{impl_ptr->wait_mutex};
            u64 prev = impl_ptr->completed_tick.load(std::memory_order_relaxed);
            while (prev < signal_tick &&
                   !impl_ptr->completed_tick.compare_exchange_weak(
                       prev, signal_tick, std::memory_order_release, std::memory_order_relaxed)) {
            }
            impl_ptr->wait_cv.notify_all();
        }];

        [cmdbuf commit];

        if (wait) {
            Wait(signal_tick);
        }
    }
}

void Scheduler::Finish() {
    Flush(true, false);
}

void Scheduler::Wait(u64 tick) {
    if (IsFree(tick)) {
        return;
    }

    if (tick >= impl->current_tick && impl->command_buffer) {
        Flush(false, false);
    }

    const u64 target_tick = std::min(tick, impl->current_tick - 1);
    if (target_tick == 0 || IsFree(target_tick)) {
        return;
    }

    std::unique_lock lock{impl->wait_mutex};
    impl->wait_cv.wait(lock, [this, target_tick] {
        return impl->completed_tick.load(std::memory_order_acquire) >= target_tick;
    });
}

} // namespace Metal
