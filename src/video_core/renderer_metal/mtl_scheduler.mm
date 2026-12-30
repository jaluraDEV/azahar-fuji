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
#include <cstring>
#include <mutex>
#include <string>
#include <vector>
#include <fmt/format.h>
#include "common/alignment.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

enum class DebugGroupTarget {
    CommandBuffer,
    Render,
    Render4,
    Compute,
    Compute4,
    Blit,
};

enum class ActiveQueue : u8 {
    None,
    Metal3,
    Metal4,
};

struct Scheduler::Impl {
    static constexpr std::size_t kMTL4AllocatorCount = 4;
    static constexpr std::size_t kMTL4InlineBufferBytes = 4u * 1024u * 1024u;

    id<MTLCommandBuffer> command_buffer = nil;
    id<MTLRenderCommandEncoder> render_encoder = nil;
    id<MTLComputeCommandEncoder> compute_encoder = nil;
    id<MTLBlitCommandEncoder> blit_encoder = nil;
    id<MTLSharedEvent> present_event = nil;
    id<MTLSharedEvent> timeline_event = nil;
    u64 timeline_value = 0;
    u64 pending_wait_for_mtl3 = 0;
    u64 pending_wait_for_mtl4 = 0;
    ActiveQueue active_queue = ActiveQueue::None;

    struct MTL4Slot {
        id<MTL4CommandAllocator> allocator API_AVAILABLE(macos(26.0)) = nil;
        id<MTL4CommandBuffer> command_buffer API_AVAILABLE(macos(26.0)) = nil;
        id<MTLBuffer> inline_buffer = nil;
        std::size_t inline_offset = 0;
        std::vector<id<MTLBuffer>> overflow_buffers;
        std::size_t overflow_offset = 0;
        u64 last_tick = 0;
    };
    bool mtl4_initialized = false;
    std::array<MTL4Slot, kMTL4AllocatorCount> mtl4_slots{};
    std::size_t mtl4_next_slot = 0;
    int mtl4_active_slot = -1;
    id<MTL4RenderCommandEncoder> mtl4_render_encoder API_AVAILABLE(macos(26.0)) = nil;
    id<MTL4ComputeCommandEncoder> mtl4_compute_encoder API_AVAILABLE(macos(26.0)) = nil;
    MTLStages mtl4_compute_prior_stages = 0;
    id<MTL4ArgumentTable> mtl4_vertex_table API_AVAILABLE(macos(26.0)) = nil;
    id<MTL4ArgumentTable> mtl4_mesh_table API_AVAILABLE(macos(26.0)) = nil;
    id<MTL4ArgumentTable> mtl4_object_table API_AVAILABLE(macos(26.0)) = nil;
    id<MTL4ArgumentTable> mtl4_frag_table API_AVAILABLE(macos(26.0)) = nil;
    id<MTL4ArgumentTable> mtl4_compute_table API_AVAILABLE(macos(26.0)) = nil;

    u64 mtl4_render_passes = 0;
    u64 mtl4_render_passes_coalesced = 0;
    u64 mtl4_compute_passes = 0;
    u64 mtl4_blit_passes = 0;
    u64 mtl4_cmdbufs_committed = 0;
    u64 mtl4_queue_handoffs = 0;
    u64 mtl4_inline_bytes = 0;
    u64 mtl4_inline_overflows = 0;

    int EnsureMetal4CommandBufferLocked(Scheduler& sched, const Device& device)
        API_AVAILABLE(macos(26.0)) {
        if (mtl4_active_slot >= 0) {
            return mtl4_active_slot;
        }
        const std::size_t idx = mtl4_next_slot;
        mtl4_next_slot = (mtl4_next_slot + 1) % kMTL4AllocatorCount;
        auto& slot = mtl4_slots[idx];
        if (slot.last_tick != 0 && !sched.IsFree(slot.last_tick)) {
            sched.Wait(slot.last_tick);
        }
        for (id<MTLBuffer> ov : slot.overflow_buffers) {
            device.RemoveResidencyAllocation(ov, 0);
        }
        slot.overflow_buffers.clear();
        slot.overflow_offset = 0;
        slot.inline_offset = 0;
        [slot.allocator reset];
        [slot.command_buffer beginCommandBufferWithAllocator:slot.allocator];
        if (id<MTLResidencySet> res = device.GetResidencySet()) {
            [slot.command_buffer useResidencySet:res];
        }
        mtl4_active_slot = static_cast<int>(idx);
        active_queue = ActiveQueue::Metal4;
        return mtl4_active_slot;
    }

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
            impl->timeline_event = [device.GetDevice() newSharedEvent];
            if (@available(macOS 26.0, *)) {
                if (device.SupportsMetal4() && device.GetMTL4CommandQueue() != nil) {
                    bool ok = true;
                    auto make_arg_table = [&](NSString* label, NSUInteger buffers, NSUInteger texs,
                                              NSUInteger samps) -> id<MTL4ArgumentTable> {
                        MTL4ArgumentTableDescriptor* tdesc =
                            [[MTL4ArgumentTableDescriptor alloc] init];
                        tdesc.label = label;
                        tdesc.maxBufferBindCount = buffers;
                        tdesc.maxTextureBindCount = texs;
                        tdesc.maxSamplerStateBindCount = samps;
                        tdesc.initializeBindings = YES;
                        NSError* err = nil;
                        id<MTL4ArgumentTable> tbl =
                            [device.GetDevice() newArgumentTableWithDescriptor:tdesc error:&err];
                        if (!tbl) {
                            LOG_WARNING(Render_Metal, "Failed to create MTL4ArgumentTable {}: {}",
                                        [label UTF8String],
                                        err ? [[err localizedDescription] UTF8String] : "unknown");
                            ok = false;
                        }
                        return tbl;
                    };

                    impl->mtl4_vertex_table =
                        make_arg_table(@"AzaharMTL4VertexArgs", 24, 0, 0);
                    impl->mtl4_mesh_table = make_arg_table(@"AzaharMTL4MeshArgs", 24, 0, 0);
                    impl->mtl4_object_table =
                        make_arg_table(@"AzaharMTL4ObjectArgs", 24, 0, 0);
                    impl->mtl4_frag_table = make_arg_table(@"AzaharMTL4FragArgs", 8, 10, 3);
                    impl->mtl4_compute_table = make_arg_table(@"AzaharMTL4ComputeArgs", 8, 12, 2);

                    for (std::size_t i = 0; i < Impl::kMTL4AllocatorCount && ok; ++i) {
                        MTL4CommandAllocatorDescriptor* adesc =
                            [[MTL4CommandAllocatorDescriptor alloc] init];
                        adesc.label =
                            [NSString stringWithFormat:@"AzaharMTL4Allocator_%zu", i];
                        NSError* aerr = nil;
                        id<MTL4CommandAllocator> alloc =
                            [device.GetDevice() newCommandAllocatorWithDescriptor:adesc
                                                                            error:&aerr];
                        id<MTL4CommandBuffer> cb = [device.GetDevice() newCommandBuffer];
                        id<MTLBuffer> inline_buf =
                            [device.GetDevice() newBufferWithLength:Impl::kMTL4InlineBufferBytes
                                                            options:MTLResourceStorageModeShared];
                        if (!alloc || !cb || !inline_buf) {
                            ok = false;
                            break;
                        }
                        cb.label = [NSString stringWithFormat:@"AzaharMTL4CmdBuf_%zu", i];
                        inline_buf.label =
                            [NSString stringWithFormat:@"AzaharMTL4InlineArgs_%zu", i];
                        device.AddResidencyAllocation(inline_buf);
                        impl->mtl4_slots[i].allocator = alloc;
                        impl->mtl4_slots[i].command_buffer = cb;
                        impl->mtl4_slots[i].inline_buffer = inline_buf;
                    }
                    if (ok) {
                        impl->mtl4_initialized = true;
                        LOG_INFO(Render_Metal,
                                 "Metal 4 scheduler fast-path active (allocators={}, "
                                 "inline_arg_bytes_per_slot={})",
                                 Impl::kMTL4AllocatorCount, Impl::kMTL4InlineBufferBytes);
                    } else {
                        for (auto& slot : impl->mtl4_slots) {
                            if (slot.inline_buffer != nil) {
                                device.RemoveResidencyAllocation(slot.inline_buffer, 0);
                                slot.inline_buffer = nil;
                            }
                            slot.allocator = nil;
                            slot.command_buffer = nil;
                        }
                        impl->mtl4_vertex_table = nil;
                        impl->mtl4_mesh_table = nil;
                        impl->mtl4_object_table = nil;
                        impl->mtl4_frag_table = nil;
        impl->mtl4_compute_table = nil;
                    }
                }
            }
        }
    }
}

Scheduler::~Scheduler() {
    Finish();
    if (@available(macOS 26.0, *)) {
        for (auto& slot : impl->mtl4_slots) {
            for (id<MTLBuffer> ov : slot.overflow_buffers) {
                device.RemoveResidencyAllocation(ov, 0);
            }
            slot.overflow_buffers.clear();
            if (slot.inline_buffer != nil) {
                device.RemoveResidencyAllocation(slot.inline_buffer, 0);
                slot.inline_buffer = nil;
            }
            slot.allocator = nil;
            slot.command_buffer = nil;
        }
        impl->mtl4_vertex_table = nil;
        impl->mtl4_mesh_table = nil;
        impl->mtl4_object_table = nil;
        impl->mtl4_frag_table = nil;
        impl->mtl4_compute_table = nil;
    }
    device.FlushResidencyChanges(CompletedTick());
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
             "mtl4=(passes={}, coalesced={}, compute={}, blit={}, cmdbufs={}, handoffs={}, "
             "inline_bytes={}, overflows={}), top_gpu_spikes=[{}]",
             impl->render_passes_started, impl->render_passes_coalesced,
             impl->blit_passes_started, impl->compute_passes_started, impl->cmdbufs_committed,
             impl->finish_calls, impl->wait_stalls,
             static_cast<double>(impl->wait_ns) / 1'000'000.0, total_gpu_ms, avg_gpu_ms,
             timed_cbs, spikes_gt16ms, spikes_gt33ms, spikes_gt50ms, spike_max_ms,
             impl->mtl4_render_passes, impl->mtl4_render_passes_coalesced,
             impl->mtl4_compute_passes, impl->mtl4_blit_passes,
             impl->mtl4_cmdbufs_committed, impl->mtl4_queue_handoffs, impl->mtl4_inline_bytes,
             impl->mtl4_inline_overflows, top_gpu_spikes_text);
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

bool Scheduler::SupportsMetal4() const noexcept {
    return impl->mtl4_initialized;
}

bool Scheduler::IsActiveRenderEncoderMetal4() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_render_encoder != nil;
    }
    return false;
}

Scheduler::Metal4Metrics Scheduler::GetMetal4Metrics() const noexcept {
    return Metal4Metrics{
        .render_passes = impl->mtl4_render_passes,
        .render_passes_coalesced = impl->mtl4_render_passes_coalesced,
        .compute_passes = impl->mtl4_compute_passes,
        .blit_passes = impl->mtl4_blit_passes,
        .cmdbufs = impl->mtl4_cmdbufs_committed,
        .queue_handoffs = impl->mtl4_queue_handoffs,
        .inline_bytes = impl->mtl4_inline_bytes,
    };
}

id<MTLCommandBuffer> Scheduler::GetCommandBuffer() {
    if (impl->active_queue == ActiveQueue::Metal4) {
        Flush(false, false);
    }
    if (!impl->command_buffer && device.IsValid()) {
        @autoreleasepool {
            impl->command_buffer = [device.GetCommandQueue() commandBuffer];
            impl->active_queue = ActiveQueue::Metal3;
            if (impl->pending_wait_for_mtl4 > 0 && impl->timeline_event != nil) {
                [impl->command_buffer encodeWaitForEvent:impl->timeline_event
                                                   value:impl->pending_wait_for_mtl4];
                impl->pending_wait_for_mtl4 = 0;
            }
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
        if (@available(macOS 26.0, *)) {
            if (impl->mtl4_render_encoder) {
                while (!impl->debug_group_stack.empty() &&
                       impl->debug_group_stack.back() == DebugGroupTarget::Render4) {
                    [impl->mtl4_render_encoder popDebugGroup];
                    impl->debug_group_stack.pop_back();
                }
                [impl->mtl4_render_encoder endEncoding];
                impl->mtl4_render_encoder = nil;
                impl->has_active_pass = false;
                impl->current_pass_key = {};
                impl->render_encoder_state.Reset();
            }
            if (impl->mtl4_compute_encoder) {
                while (!impl->debug_group_stack.empty() &&
                       impl->debug_group_stack.back() == DebugGroupTarget::Compute4) {
                    [impl->mtl4_compute_encoder popDebugGroup];
                    impl->debug_group_stack.pop_back();
                }
                [impl->mtl4_compute_encoder endEncoding];
                impl->mtl4_compute_encoder = nil;
                impl->mtl4_compute_prior_stages = 0;
            }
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

bool Scheduler::HasActiveResolveForTexture(const void* resolve_tex) const noexcept {
    if (resolve_tex == nullptr || !impl->has_active_pass) {
        return false;
    }
    if (!impl->render_encoder && !IsActiveRenderEncoderMetal4()) {
        return false;
    }
    return impl->current_pass_key.color.resolve_texture == resolve_tex ||
           impl->current_pass_key.depth.resolve_texture == resolve_tex ||
           impl->current_pass_key.stencil.resolve_texture == resolve_tex;
}

bool Scheduler::EndEncodingIfResolving(const void* resolve_tex) {
    if (!HasActiveResolveForTexture(resolve_tex)) {
        return false;
    }
    EndEncoding();
    return true;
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

id<MTL4RenderCommandEncoder> Scheduler::TryReuseMetal4RenderPass(const RenderPassKey& key,
                                                                 bool allow_coalesce) noexcept {
    if (@available(macOS 26.0, *)) {
        if (allow_coalesce && impl->mtl4_render_encoder && impl->has_active_pass &&
            !key.color.has_clear && !key.depth.has_clear && !key.stencil.has_clear &&
            impl->current_pass_key == key) {
            ++impl->render_passes_coalesced;
            ++impl->mtl4_render_passes_coalesced;
            return impl->mtl4_render_encoder;
        }
    }
    return nil;
}

id<MTL4RenderCommandEncoder> Scheduler::BeginMetal4RenderPass(const RenderPassKey& key,
                                                              MTLRenderPassDescriptor* descriptor,
                                                              bool allow_coalesce) {
    if (@available(macOS 26.0, *)) {
        if (!impl->mtl4_initialized || !descriptor) {
            return nil;
        }
        if (id<MTL4RenderCommandEncoder> reused = TryReuseMetal4RenderPass(key, allow_coalesce)) {
            return reused;
        }

        EndEncoding();
        if (impl->active_queue == ActiveQueue::Metal3) {
            Flush(false, false);
        }

        @autoreleasepool {
            const int slot_idx = impl->EnsureMetal4CommandBufferLocked(*this, device);
            auto& slot = impl->mtl4_slots[static_cast<std::size_t>(slot_idx)];
            MTL4RenderPassDescriptor* desc4 = [[MTL4RenderPassDescriptor alloc] init];
            if (descriptor.colorAttachments[0].texture != nil) {
                desc4.colorAttachments[0] = descriptor.colorAttachments[0];
            }
            if (descriptor.depthAttachment.texture != nil) {
                desc4.depthAttachment = descriptor.depthAttachment;
            }
            if (descriptor.stencilAttachment.texture != nil) {
                desc4.stencilAttachment = descriptor.stencilAttachment;
            }
            desc4.renderTargetWidth = descriptor.renderTargetWidth;
            desc4.renderTargetHeight = descriptor.renderTargetHeight;
            desc4.defaultRasterSampleCount = descriptor.defaultRasterSampleCount;

            id<MTL4RenderCommandEncoder> enc =
                [slot.command_buffer renderCommandEncoderWithDescriptor:desc4];
            if (enc != nil) {
                // Metal 4 disables automatic hazard tracking across encoders; ensure prior render
                // writes/blits on the queue are visible before this pass executes.
                [enc barrierAfterQueueStages:MTLStageAll
                                beforeStages:MTLStageAll
                           visibilityOptions:MTL4VisibilityOptionDevice];
                impl->mtl4_render_encoder = enc;
                impl->current_pass_key = key;
                impl->current_pass_key.color.has_clear = false;
                impl->current_pass_key.depth.has_clear = false;
                impl->current_pass_key.stencil.has_clear = false;
                impl->has_active_pass = true;
                impl->render_encoder_state.Reset();
                ++impl->render_passes_started;
                ++impl->mtl4_render_passes;
                ++impl->current_command_buffer_stats.render_passes;
            }
            return enc;
        }
    }
    return nil;
}

id<MTL4ArgumentTable> Scheduler::GetMetal4VertexArgTable() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_vertex_table;
    }
    return nil;
}

id<MTL4ArgumentTable> Scheduler::GetMetal4MeshArgTable() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_mesh_table;
    }
    return nil;
}

id<MTL4ArgumentTable> Scheduler::GetMetal4ObjectArgTable() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_object_table;
    }
    return nil;
}

id<MTL4ArgumentTable> Scheduler::GetMetal4FragArgTable() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_frag_table;
    }
    return nil;
}

id<MTL4ArgumentTable> Scheduler::GetMetal4ComputeArgTable() const noexcept {
    if (@available(macOS 26.0, *)) {
        return impl->mtl4_compute_table;
    }
    return nil;
}

id<MTL4ComputeCommandEncoder> Scheduler::GetMetal4ComputeEncoder(bool is_dispatch) {
    if (@available(macOS 26.0, *)) {
        if (!impl->mtl4_initialized) {
            return nil;
        }
        const MTLStages stage = is_dispatch ? MTLStageDispatch : MTLStageBlit;
        if (impl->mtl4_compute_encoder != nil) {
            if (impl->mtl4_compute_prior_stages != 0) {
                [impl->mtl4_compute_encoder barrierAfterEncoderStages:impl->mtl4_compute_prior_stages
                                                  beforeEncoderStages:stage
                                                    visibilityOptions:MTL4VisibilityOptionDevice];
            }
            impl->mtl4_compute_prior_stages |= stage;
            if (is_dispatch) {
                ++impl->compute_passes_started;
                ++impl->mtl4_compute_passes;
                ++impl->current_command_buffer_stats.compute_passes;
            } else {
                ++impl->blit_passes_started;
                ++impl->mtl4_blit_passes;
            }
            return impl->mtl4_compute_encoder;
        }

        EndEncoding();
        if (impl->active_queue == ActiveQueue::Metal3) {
            Flush(false, false);
        }
        @autoreleasepool {
            const int slot_idx = impl->EnsureMetal4CommandBufferLocked(*this, device);
            auto& slot = impl->mtl4_slots[static_cast<std::size_t>(slot_idx)];
            id<MTL4ComputeCommandEncoder> enc = [slot.command_buffer computeCommandEncoder];
            if (enc != nil) {
                [enc barrierAfterQueueStages:MTLStageAll
                                beforeStages:(MTLStageDispatch | MTLStageBlit)
                           visibilityOptions:MTL4VisibilityOptionDevice];
                impl->mtl4_compute_encoder = enc;
                impl->mtl4_compute_prior_stages = stage;
                if (is_dispatch) {
                    ++impl->compute_passes_started;
                    ++impl->mtl4_compute_passes;
                    ++impl->current_command_buffer_stats.compute_passes;
                } else {
                    ++impl->blit_passes_started;
                    ++impl->mtl4_blit_passes;
                }
            }
            return enc;
        }
    }
    return nil;
}

id<MTL4ComputeCommandEncoder> Scheduler::GetMetal4BlitEncoder() {
    if (@available(macOS 26.0, *)) {
        return GetMetal4ComputeEncoder(false);
    }
    return nil;
}

id<MTL4CommandBuffer> Scheduler::GetMetal4CommandBuffer() {
    if (@available(macOS 26.0, *)) {
        if (!SupportsMetal4()) {
            return nil;
        }
        EndEncoding();
        const int slot_idx = impl->EnsureMetal4CommandBufferLocked(*this, device);
        return impl->mtl4_slots[static_cast<std::size_t>(slot_idx)].command_buffer;
    }
    return nil;
}

MTLGPUAddress Scheduler::WriteMetal4InlineBytes(const void* data, std::size_t size) {
    if (@available(macOS 26.0, *)) {
        if (!data || size == 0 || impl->mtl4_active_slot < 0) {
            return 0;
        }
        auto& slot = impl->mtl4_slots[static_cast<std::size_t>(impl->mtl4_active_slot)];
        const std::size_t align = device.IsAppleSilicon() ? 16u : 256u;
        const std::size_t aligned = Common::AlignUp<std::size_t>(size, align);
        if (slot.inline_offset + aligned <= slot.inline_buffer.length) {
            auto* dst =
                static_cast<u8*>([slot.inline_buffer contents]) + slot.inline_offset;
            std::memcpy(dst, data, size);
            const MTLGPUAddress addr = slot.inline_buffer.gpuAddress + slot.inline_offset;
            slot.inline_offset += aligned;
            impl->mtl4_inline_bytes += size;
            return addr;
        }
        if (!slot.overflow_buffers.empty()) {
            id<MTLBuffer> tail = slot.overflow_buffers.back();
            if (slot.overflow_offset + aligned <= tail.length) {
                auto* dst = static_cast<u8*>([tail contents]) + slot.overflow_offset;
                std::memcpy(dst, data, size);
                const MTLGPUAddress addr = tail.gpuAddress + slot.overflow_offset;
                slot.overflow_offset += aligned;
                impl->mtl4_inline_bytes += size;
                return addr;
            }
        }
        const std::size_t alloc_len = std::max<std::size_t>(aligned, 1024u * 1024u);
        id<MTLBuffer> ov = [device.GetDevice() newBufferWithLength:alloc_len
                                                           options:MTLResourceStorageModeShared];
        if (!ov) {
            return 0;
        }
        ov.label = @"AzaharMTL4InlineOverflow";
        std::memcpy([ov contents], data, size);
        device.AddResidencyAllocation(ov);
        slot.overflow_buffers.push_back(ov);
        slot.overflow_offset = aligned;
        ++impl->mtl4_inline_overflows;
        impl->mtl4_inline_bytes += size;
        return ov.gpuAddress;
    }
    return 0;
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
        } else if (IsActiveRenderEncoderMetal4()) {
            if (@available(macOS 26.0, *)) {
                [impl->mtl4_render_encoder pushDebugGroup:ns_label];
                impl->debug_group_stack.push_back(DebugGroupTarget::Render4);
            }
        } else if (impl->compute_encoder) {
            [impl->compute_encoder pushDebugGroup:ns_label];
            impl->debug_group_stack.push_back(DebugGroupTarget::Compute);
        } else if (impl->mtl4_initialized) {
            if (@available(macOS 26.0, *)) {
                if (impl->mtl4_compute_encoder) {
                    [impl->mtl4_compute_encoder pushDebugGroup:ns_label];
                    impl->debug_group_stack.push_back(DebugGroupTarget::Compute4);
                } else if (impl->blit_encoder) {
                    [impl->blit_encoder pushDebugGroup:ns_label];
                    impl->debug_group_stack.push_back(DebugGroupTarget::Blit);
                } else if (impl->mtl4_active_slot >= 0) {
                    [impl->mtl4_slots[static_cast<std::size_t>(impl->mtl4_active_slot)]
                            .command_buffer pushDebugGroup:ns_label];
                    impl->debug_group_stack.push_back(DebugGroupTarget::CommandBuffer);
                }
            }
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
        case DebugGroupTarget::Render4:
            if (@available(macOS 26.0, *)) {
                if (impl->mtl4_render_encoder) {
                    [impl->mtl4_render_encoder popDebugGroup];
                }
            }
            break;
        case DebugGroupTarget::Compute:
            if (impl->compute_encoder) {
                [impl->compute_encoder popDebugGroup];
            }
            break;
        case DebugGroupTarget::Compute4:
            if (@available(macOS 26.0, *)) {
                if (impl->mtl4_compute_encoder) {
                    [impl->mtl4_compute_encoder popDebugGroup];
                }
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

        if (@available(macOS 26.0, *)) {
            if (impl->mtl4_active_slot >= 0) {
                const u64 signal_tick = impl->current_tick++;
                auto& slot = impl->mtl4_slots[static_cast<std::size_t>(impl->mtl4_active_slot)];
                impl->mtl4_active_slot = -1;
                impl->active_queue = ActiveQueue::None;
                slot.last_tick = signal_tick;
                impl->debug_group_stack.clear();
                const auto command_buffer_stats = impl->current_command_buffer_stats;
                impl->current_command_buffer_stats = {};

                id<MTL4CommandBuffer> cb4 = slot.command_buffer;
                [cb4 endCommandBuffer];

                id<MTL4CommandQueue> q4 = device.GetMTL4CommandQueue();
                device.FlushResidencyChanges(CompletedTick());
                if (impl->pending_wait_for_mtl3 > 0 && impl->timeline_event != nil) {
                    [q4 waitForEvent:impl->timeline_event value:impl->pending_wait_for_mtl3];
                    impl->pending_wait_for_mtl3 = 0;
                    ++impl->mtl4_queue_handoffs;
                }

                MTL4CommitOptions* opts = [[MTL4CommitOptions alloc] init];
                Impl* impl_ptr = impl.get();
                [opts addFeedbackHandler:^(id<MTL4CommitFeedback> feedback) {
                    if (feedback.error != nil) {
                        LOG_ERROR(Render_Metal, "Metal 4 command buffer failed (tick {}): {}",
                                  signal_tick,
                                  [[feedback.error localizedDescription] UTF8String]);
                    }
                    std::lock_guard lock{impl_ptr->wait_mutex};
                    const CFTimeInterval start = feedback.GPUStartTime;
                    const CFTimeInterval end = feedback.GPUEndTime;
                    if (feedback.error == nil && start > 0.0 && end > start) {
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
                    u64 prev = impl_ptr->completed_tick.load(std::memory_order_relaxed);
                    while (prev < signal_tick &&
                           !impl_ptr->completed_tick.compare_exchange_weak(
                               prev, signal_tick, std::memory_order_release,
                               std::memory_order_relaxed)) {
                    }
                    impl_ptr->wait_cv.notify_all();
                }];

                id<MTL4CommandBuffer> cbs[1] = {cb4};
                ++impl->cmdbufs_committed;
                ++impl->mtl4_cmdbufs_committed;
                [q4 commit:cbs count:1 options:opts];
                if (impl->timeline_event != nil) {
                    const u64 tv = ++impl->timeline_value;
                    [q4 signalEvent:impl->timeline_event value:tv];
                    impl->pending_wait_for_mtl4 = tv;
                }
                if (signal_present_event && impl->present_event != nil) {
                    impl->latest_event_value = signal_tick;
                    [q4 signalEvent:impl->present_event value:signal_tick];
                }
                if (wait) {
                    Wait(signal_tick);
                }
                return;
            }
        }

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
        impl->active_queue = ActiveQueue::None;
        const auto command_buffer_stats = impl->current_command_buffer_stats;
        impl->current_command_buffer_stats = {};

        if (impl->timeline_event != nil && impl->mtl4_initialized) {
            const u64 tv = ++impl->timeline_value;
            [cmdbuf encodeSignalEvent:impl->timeline_event value:tv];
            impl->pending_wait_for_mtl3 = tv;
        }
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

        device.FlushResidencyChanges(CompletedTick());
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

    if (tick >= impl->current_tick && (impl->command_buffer || impl->mtl4_active_slot >= 0)) {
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
