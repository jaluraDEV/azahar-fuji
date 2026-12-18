// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <string>
#include <vector>
#include <fmt/format.h>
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
    RenderEncoderStateCache render_encoder_state{};
    std::vector<DebugGroupTarget> debug_group_stack;

    u64 current_tick = 1;
    u64 latest_event_value = 0;
    std::atomic<u64> completed_tick{0};
    std::mutex wait_mutex;
    std::condition_variable wait_cv;

    u64 render_passes_started = 0;
    u64 render_passes_coalesced = 0;
    u64 blit_passes_started = 0;
    u64 compute_passes_started = 0;
    u64 cmdbufs_committed = 0;
    u64 finish_calls = 0;
    u64 wait_stalls = 0;
    u64 wait_ns = 0;
    double gpu_time_sec = 0.0;
    u64 gpu_timed_cmdbufs = 0;
    u64 gpu_spikes_gt16ms = 0;
    u64 gpu_spikes_gt33ms = 0;
    u64 gpu_spikes_gt50ms = 0;
    double gpu_spike_max_ms = 0.0;

    struct CommandBufferStats {
        u64 draws = 0;
        u64 uber_draws = 0;
        u64 render_passes = 0;
        u64 compute_passes = 0;
    };
    struct GpuSpike {
        double gpu_ms = 0.0;
        u64 draws = 0;
        u64 uber_draws = 0;
        u64 render_passes = 0;
        u64 compute_passes = 0;
    };
    static constexpr std::size_t kTopGpuSpikeCount = 5;
    CommandBufferStats current_command_buffer_stats{};
    std::array<GpuSpike, kTopGpuSpikeCount> top_gpu_spikes{};
    std::size_t top_gpu_spike_count = 0;

    // Caller must hold wait_mutex.
    void RecordGpuSpikeLocked(double gpu_ms, const CommandBufferStats& stats) {
        GpuSpike sample{};
        sample.gpu_ms = gpu_ms;
        sample.draws = stats.draws;
        sample.uber_draws = stats.uber_draws;
        sample.render_passes = stats.render_passes;
        sample.compute_passes = stats.compute_passes;

        std::size_t index;
        if (top_gpu_spike_count < top_gpu_spikes.size()) {
            index = top_gpu_spike_count++;
        } else if (gpu_ms > top_gpu_spikes.back().gpu_ms) {
            index = top_gpu_spikes.size() - 1;
        } else {
            return;
        }
        top_gpu_spikes[index] = sample;
        while (index > 0 && top_gpu_spikes[index].gpu_ms > top_gpu_spikes[index - 1].gpu_ms) {
            std::swap(top_gpu_spikes[index], top_gpu_spikes[index - 1]);
            --index;
        }
    }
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
    double total_gpu_ms = 0.0;
    u64 timed_cbs = 0;
    u64 spikes_gt16ms = 0;
    u64 spikes_gt33ms = 0;
    u64 spikes_gt50ms = 0;
    double spike_max_ms = 0.0;
    decltype(impl->top_gpu_spikes) top_gpu_spikes{};
    std::size_t top_gpu_spike_count = 0;
    {
        std::lock_guard lock{impl->wait_mutex};
        total_gpu_ms = impl->gpu_time_sec * 1000.0;
        timed_cbs = impl->gpu_timed_cmdbufs;
        spikes_gt16ms = impl->gpu_spikes_gt16ms;
        spikes_gt33ms = impl->gpu_spikes_gt33ms;
        spikes_gt50ms = impl->gpu_spikes_gt50ms;
        spike_max_ms = impl->gpu_spike_max_ms;
        top_gpu_spikes = impl->top_gpu_spikes;
        top_gpu_spike_count = impl->top_gpu_spike_count;
    }
    const double avg_gpu_ms =
        timed_cbs > 0 ? (total_gpu_ms / static_cast<double>(timed_cbs)) : 0.0;
    std::string top_gpu_spikes_text;
    for (std::size_t i = 0; i < top_gpu_spike_count; ++i) {
        if (i != 0) {
            top_gpu_spikes_text += ", ";
        }
        const auto& spike = top_gpu_spikes[i];
        top_gpu_spikes_text +=
            fmt::format("gpu={:.2f}ms draws={} uber={} rp={} cp={}", spike.gpu_ms, spike.draws,
                        spike.uber_draws, spike.render_passes, spike.compute_passes);
    }
    LOG_INFO(Render_Metal,
             "Metal Scheduler runtime metrics: render_passes={} (coalesced={}), blit_passes={}, "
             "compute_passes={}, cmdbufs={}, finish_calls={}, wait_stalls={} ({:.2f}ms), "
             "gpu_time={:.2f}ms (avg={:.3f}ms over {} cmdbufs), "
             "gpu_spikes=(gt16ms={}, gt33ms={}, gt50ms={}, max_ms={:.2f}), "
             "top_gpu_spikes=[{}]",
             impl->render_passes_started, impl->render_passes_coalesced,
             impl->blit_passes_started, impl->compute_passes_started, impl->cmdbufs_committed,
             impl->finish_calls, impl->wait_stalls,
             static_cast<double>(impl->wait_ns) / 1'000'000.0, total_gpu_ms, avg_gpu_ms,
             timed_cbs, spikes_gt16ms, spikes_gt33ms, spikes_gt50ms, spike_max_ms,
             top_gpu_spikes_text);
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

void Scheduler::NoteDraw(bool uber_draw) noexcept {
    ++impl->current_command_buffer_stats.draws;
    if (uber_draw) {
        ++impl->current_command_buffer_stats.uber_draws;
    }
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
            impl->render_encoder_state.Reset();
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

RenderEncoderStateCache& Scheduler::GetRenderEncoderState() noexcept {
    return impl->render_encoder_state;
}

void Scheduler::InvalidateRenderEncoderState() noexcept {
    impl->render_encoder_state.Reset();
}

id<MTLRenderCommandEncoder> Scheduler::TryReuseRenderPass(const RenderPassKey& key,
                                                            bool allow_coalesce) noexcept {
    if (allow_coalesce && impl->render_encoder && impl->has_active_pass &&
        !key.color.has_clear && !key.depth.has_clear && !key.stencil.has_clear &&
        impl->current_pass_key == key) {
        ++impl->render_passes_coalesced;
        return impl->render_encoder;
    }
    return nil;
}

id<MTLRenderCommandEncoder> Scheduler::BeginRenderPass(const RenderPassKey& key,
                                                       MTLRenderPassDescriptor* descriptor,
                                                       bool allow_coalesce) {
    if (id<MTLRenderCommandEncoder> reused = TryReuseRenderPass(key, allow_coalesce)) {
        return reused;
    }

    EndEncoding();
    @autoreleasepool {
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
        impl->render_encoder_state.Reset();
        if (impl->has_active_pass) {
            ++impl->render_passes_started;
            ++impl->current_command_buffer_stats.render_passes;
        }
    }
    return impl->render_encoder;
}

id<MTLComputeCommandEncoder> Scheduler::GetComputeEncoder() {
    if (impl->compute_encoder) {
        return impl->compute_encoder;
    }
    EndEncoding();
    @autoreleasepool {
        id<MTLCommandBuffer> cmdbuf = GetCommandBuffer();
        if (!cmdbuf) {
            return nil;
        }
        impl->compute_encoder = [cmdbuf computeCommandEncoder];
        if (impl->compute_encoder != nil) {
            ++impl->compute_passes_started;
            ++impl->current_command_buffer_stats.compute_passes;
        }
    }
    return impl->compute_encoder;
}

id<MTLBlitCommandEncoder> Scheduler::GetBlitEncoder() {
    if (impl->blit_encoder) {
        return impl->blit_encoder;
    }
    EndEncoding();
    @autoreleasepool {
        id<MTLCommandBuffer> cmdbuf = GetCommandBuffer();
        if (!cmdbuf) {
            return nil;
        }
        impl->blit_encoder = [cmdbuf blitCommandEncoder];
        if (impl->blit_encoder != nil) {
            ++impl->blit_passes_started;
        }
    }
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
        const auto command_buffer_stats = impl->current_command_buffer_stats;
        impl->current_command_buffer_stats = {};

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
            if (completed.status == MTLCommandBufferStatusCompleted) {
                const CFTimeInterval start = completed.GPUStartTime;
                const CFTimeInterval end = completed.GPUEndTime;
                if (start > 0.0 && end > start) {
                    impl_ptr->gpu_time_sec += (end - start);
                    ++impl_ptr->gpu_timed_cmdbufs;
                    const double gpu_ms = (end - start) * 1000.0;
                    if (gpu_ms > 16.0) {
                        ++impl_ptr->gpu_spikes_gt16ms;
                    }
                    if (gpu_ms > 33.0) {
                        ++impl_ptr->gpu_spikes_gt33ms;
                    }
                    if (gpu_ms > 50.0) {
                        ++impl_ptr->gpu_spikes_gt50ms;
                    }
                    impl_ptr->gpu_spike_max_ms =
                        std::max(impl_ptr->gpu_spike_max_ms, gpu_ms);
                    impl_ptr->RecordGpuSpikeLocked(gpu_ms, command_buffer_stats);
                }
            }
            u64 prev = impl_ptr->completed_tick.load(std::memory_order_relaxed);
            while (prev < signal_tick &&
                   !impl_ptr->completed_tick.compare_exchange_weak(
                       prev, signal_tick, std::memory_order_release, std::memory_order_relaxed)) {
            }
            impl_ptr->wait_cv.notify_all();
        }];

        ++impl->cmdbufs_committed;
        [cmdbuf commit];

        if (wait) {
            Wait(signal_tick);
        }
    }
}

void Scheduler::Finish() {
    ++impl->finish_calls;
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

    const auto wait_start = std::chrono::steady_clock::now();
    {
        std::unique_lock lock{impl->wait_mutex};
        impl->wait_cv.wait(lock, [this, target_tick] {
            return impl->completed_tick.load(std::memory_order_acquire) >= target_tick;
        });
    }
    const auto wait_end = std::chrono::steady_clock::now();
    ++impl->wait_stalls;
    impl->wait_ns += static_cast<u64>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(wait_end - wait_start).count());
}

} // namespace Metal
