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

struct RenderEncoderStateCache {
    struct BufferSlot {
        const void* buffer = nullptr;
        u64 offset = 0;
        bool valid = false;
    };

    const void* pipeline_state = nullptr;
    const void* depth_stencil_state = nullptr;
    bool has_stencil_ref = false;
    u32 stencil_ref = 0;
    bool has_cull_winding = false;
    u32 front_facing = 0;
    u32 cull_mode = 0;
    bool has_blend_color = false;
    u32 blend_color_raw = 0;
    bool has_viewport = false;
    double vp_x = 0.0;
    double vp_y = 0.0;
    double vp_w = 0.0;
    double vp_h = 0.0;
    double vp_znear = 0.0;
    double vp_zfar = 1.0;
    bool has_scissor = false;
    u32 sc_x = 0;
    u32 sc_y = 0;
    u32 sc_w = 0;
    u32 sc_h = 0;

    std::array<BufferSlot, 4> frag_buffers{};
    std::array<BufferSlot, 18> vertex_buffers{};
    std::array<BufferSlot, 22> mesh_buffers{};
    std::array<BufferSlot, 22> object_buffers{};

    bool has_frag_bytes4 = false;
    std::array<u8, 96> frag_bytes4{};
    bool has_frag_bytes5 = false;
    std::array<u8, 288> frag_bytes5{};

    std::array<const void*, 10> frag_textures{};
    std::array<const void*, 3> frag_samplers{};

    void Reset() noexcept {
        pipeline_state = nullptr;
        depth_stencil_state = nullptr;
        has_stencil_ref = false;
        has_cull_winding = false;
        has_blend_color = false;
        has_viewport = false;
        has_scissor = false;
        frag_buffers.fill({});
        vertex_buffers.fill({});
        mesh_buffers.fill({});
        object_buffers.fill({});
        has_frag_bytes4 = false;
        has_frag_bytes5 = false;
        frag_textures.fill(nullptr);
        frag_samplers.fill(nullptr);
    }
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
    /// Records one encoded draw call in the current command buffer for GPU spike attribution.
    void NoteDraw(bool uber_draw) noexcept;

    /// Waits on the CPU until the GPU reaches at least `tick`.
    void Wait(u64 tick);

    /// Submits currently recorded commands cleanly and optionally waits until completion.
    void Flush(bool wait = false, bool signal_present_event = false);

    /// Submits and blocks until the GPU is completely idle.
    void Finish();

    /// Ends any active render, compute, or blit encoder.
    void EndEncoding();

    /// Returns true if the active render pass resolves into `resolve_tex`.
    [[nodiscard]] bool HasActiveResolveForTexture(const void* resolve_tex) const noexcept;

    /// Ends the active render pass if it resolves into `resolve_tex`, returning true when ended.
    bool EndEncodingIfResolving(const void* resolve_tex);

    void PushDebugGroup(std::string_view label);
    void PopDebugGroup();

    /// Dispatches a deferred command buffer operation in the current command buffer.
    void Record(const std::function<void()>& func);

    [[nodiscard]] u64 LatestSignalEventValue() const noexcept;
    [[nodiscard]] bool SupportsMetal4() const noexcept;
    [[nodiscard]] bool IsActiveRenderEncoderMetal4() const noexcept;

    struct Metal4Metrics {
        u64 render_passes{};
        u64 render_passes_coalesced{};
        u64 compute_passes{};
        u64 blit_passes{};
        u64 cmdbufs{};
        u64 queue_handoffs{};
        u64 inline_bytes{};
    };
    [[nodiscard]] Metal4Metrics GetMetal4Metrics() const noexcept;

#ifdef __OBJC__
    [[nodiscard]] id<MTLCommandBuffer> GetCommandBuffer();
    [[nodiscard]] id<MTLSharedEvent> GetPresentEvent() const noexcept;

    /// Returns an active coalesced render command encoder matching `key`, or `nil` when a new
    /// render pass must be started (allowing callers to skip building MTLRenderPassDescriptor).
    [[nodiscard]] id<MTLRenderCommandEncoder> TryReuseRenderPass(const RenderPassKey& key,
                                                                   bool allow_coalesce = true) noexcept;

    /// Returns a render command encoder compatible with `key` and `descriptor`, reusing the active
    /// encoder when attachments match and load actions preserve tile state.
    [[nodiscard]] id<MTLRenderCommandEncoder> BeginRenderPass(const RenderPassKey& key,
                                                              MTLRenderPassDescriptor* descriptor,
                                                              bool allow_coalesce = true);

    [[nodiscard]] id<MTL4RenderCommandEncoder> TryReuseMetal4RenderPass(
        const RenderPassKey& key, bool allow_coalesce = true) noexcept API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4RenderCommandEncoder> BeginMetal4RenderPass(
        const RenderPassKey& key, MTLRenderPassDescriptor* descriptor,
        bool allow_coalesce = true) API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ArgumentTable> GetMetal4VertexArgTable() const noexcept
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ArgumentTable> GetMetal4MeshArgTable() const noexcept
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ArgumentTable> GetMetal4ObjectArgTable() const noexcept
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ArgumentTable> GetMetal4FragArgTable() const noexcept
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ArgumentTable> GetMetal4ComputeArgTable() const noexcept
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ComputeCommandEncoder> GetMetal4ComputeEncoder(bool is_dispatch = true)
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4ComputeCommandEncoder> GetMetal4BlitEncoder()
        API_AVAILABLE(macos(26.0));
    [[nodiscard]] id<MTL4CommandBuffer> GetMetal4CommandBuffer() API_AVAILABLE(macos(26.0));
    [[nodiscard]] MTLGPUAddress WriteMetal4InlineBytes(const void* data, std::size_t size)
        API_AVAILABLE(macos(26.0));

    [[nodiscard]] id<MTLComputeCommandEncoder> GetComputeEncoder();
    [[nodiscard]] id<MTLBlitCommandEncoder> GetBlitEncoder();
#endif

    [[nodiscard]] RenderEncoderStateCache& GetRenderEncoderState() noexcept;
    void InvalidateRenderEncoderState() noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
    const Device& device;
};

} // namespace Metal
