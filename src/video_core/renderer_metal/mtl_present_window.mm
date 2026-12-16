// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <QuartzCore/CAMetalLayer.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <stop_token>
#include <thread>
#if TARGET_OS_OSX
#include "common/apple_utils.h"
#endif
#include "common/logging/log.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core_timing.h"
#include "core/frontend/emu_window.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_present_window.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

namespace {

constexpr std::size_t PRESENT_FRAME_COUNT = 3;

NSUInteger ComputeTargetDrawableCount(bool use_vsync, bool async_presentation) noexcept {
    // Keep 3 drawables whenever VSync is enabled (60 Hz and 120 Hz ProMotion) or async presentation
    // is active so a single frame spike never exhausts the compositor + in-flight pool; allow 2
    // only on unlocked synchronous presentation for minimal latency.
    return (use_vsync || async_presentation) ? 3u : 2u;
}

constexpr const char* BLIT_PRESENT_MSL = R"(
#include <metal_stdlib>
using namespace metal;

struct BlitVertexOut {
    float4 position [[position]];
    float2 texcoord;
};

vertex BlitVertexOut blit_present_vs(uint vid [[vertex_id]]) {
    BlitVertexOut out;
    const float2 uv = float2((vid << 1) & 2, vid & 2);
    out.texcoord = uv;
    out.position = float4(uv * float2(2.0, -2.0) + float2(-1.0, 1.0), 0.0, 1.0);
    return out;
}

fragment half4 blit_present_fs(BlitVertexOut in [[stage_in]],
                               texture2d<half> src_tex [[texture(0)]]) {
    constexpr sampler s(mag_filter::linear, min_filter::linear,
                        s_address::clamp_to_edge, t_address::clamp_to_edge);
    return src_tex.sample(s, in.texcoord);
}
)";

} // namespace

struct PresentFrame::Impl {
    id<MTLTexture> texture = nil;
};

PresentFrame::PresentFrame() : impl{std::make_unique<Impl>()} {}

PresentFrame::~PresentFrame() = default;

id<MTLTexture> PresentFrame::GetTexture() const noexcept {
    return impl->texture;
}

struct PresentWindow::Impl {
    CAMetalLayer* layer = nil;
    id<MTLRenderPipelineState> blit_pipeline = nil;

    std::array<std::unique_ptr<PresentFrame>, PRESENT_FRAME_COUNT> frames;
    std::queue<PresentFrame*> free_queue;
    std::queue<PresentFrame*> present_queue;
    PresentFrame* last_present_frame = nullptr;

    std::mutex queue_mutex;
    std::condition_variable free_cv;
    std::condition_variable present_cv;
    std::atomic<u32> in_flight_presents{0};
    std::atomic<float> refresh_rate_hz{60.0f};
    bool presenting_active = false;
    std::jthread present_thread;
    u64 frames_presented = 0;
    u64 present_wait_stalls = 0;
    u64 present_wait_ns = 0;
};

PresentWindow::PresentWindow(const Device& device_, Frontend::EmuWindow& emu_window_,
                             Scheduler& scheduler_)
    : impl{std::make_unique<Impl>()}, device{device_}, emu_window{emu_window_},
      scheduler{scheduler_} {
    @autoreleasepool {
        if (device.IsValid()) {
            NSError* error = nil;
            NSString* src = [NSString stringWithUTF8String:BLIT_PRESENT_MSL];
            id<MTLLibrary> lib = [device.GetDevice() newLibraryWithSource:src
                                                                 options:nil
                                                                   error:&error];
            if (!lib) {
                LOG_CRITICAL(Render_Metal, "Failed to compile present blit shader: {}",
                             error ? [[error localizedDescription] UTF8String] : "Unknown error");
            } else {
                MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
                desc.label = @"MetalPresentBlit";
                desc.vertexFunction = [lib newFunctionWithName:@"blit_present_vs"];
                desc.fragmentFunction = [lib newFunctionWithName:@"blit_present_fs"];
                desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
                impl->blit_pipeline =
                    [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&error];
                if (!impl->blit_pipeline) {
                    LOG_CRITICAL(Render_Metal, "Failed to create present blit pipeline: {}",
                                 error ? [[error localizedDescription] UTF8String]
                                       : "Unknown error");
                }
            }
        }

        for (std::size_t i = 0; i < PRESENT_FRAME_COUNT; ++i) {
            impl->frames[i] = std::make_unique<PresentFrame>();
            impl->free_queue.push(impl->frames[i].get());
        }

        NotifySurfaceChanged();

        impl->present_thread =
            std::jthread([this](std::stop_token token) { PresentThread(std::move(token)); });
    }
}

PresentWindow::~PresentWindow() {
    if (impl->present_thread.joinable()) {
        impl->present_thread.request_stop();
        impl->present_cv.notify_all();
        impl->free_cv.notify_all();
        impl->present_thread.join();
    }

    std::unique_lock lock{impl->queue_mutex};
    impl->free_cv.wait(lock, [this] {
        return impl->in_flight_presents.load(std::memory_order_acquire) == 0;
    });

    LOG_INFO(Render_Metal,
             "Metal PresentWindow runtime metrics: frames_presented={}, present_wait_stalls={} "
             "({:.2f}ms)",
             impl->frames_presented, impl->present_wait_stalls,
             static_cast<double>(impl->present_wait_ns) / 1'000'000.0);
}

void PresentWindow::NotifySurfaceChanged() {
    WaitPresent();

    @autoreleasepool {
        const auto& window_info = emu_window.GetWindowInfo();
        std::lock_guard lock{impl->queue_mutex};
        if (window_info.render_surface) {
            impl->layer = (__bridge CAMetalLayer*)window_info.render_surface;
            if (device.IsValid()) {
                impl->layer.device = device.GetDevice();
            }
            impl->layer.pixelFormat = MTLPixelFormatBGRA8Unorm;
            impl->layer.framebufferOnly = YES;
            impl->layer.allowsNextDrawableTimeout = YES;
#if TARGET_OS_OSX
            const bool use_vsync = Settings::values.use_vsync.GetValue();
            impl->layer.displaySyncEnabled = use_vsync;
            impl->refresh_rate_hz.store(AppleUtils::GetRefreshRate(), std::memory_order_relaxed);
#else
            const bool use_vsync = false;
#endif
            impl->layer.maximumDrawableCount = ComputeTargetDrawableCount(
                use_vsync, Settings::values.async_presentation.GetValue());
            if (window_info.render_surface_scale > 0.0f) {
                impl->layer.contentsScale = static_cast<CGFloat>(window_info.render_surface_scale);
            }
        } else {
            impl->layer = nil;
        }
    }
}

void PresentWindow::RecreateFrame(PresentFrame* frame, u32 width, u32 height) {
    @autoreleasepool {
        if (!device.IsValid()) {
            frame->width = width;
            frame->height = height;
            return;
        }
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:std::max(width, 1u)
                                                              height:std::max(height, 1u)
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        frame->impl->texture = [device.GetDevice() newTextureWithDescriptor:desc];
        frame->impl->texture.label = @"MetalPresentFrame";
        frame->width = std::max(width, 1u);
        frame->height = std::max(height, 1u);
    }
}

PresentFrame* PresentWindow::GetRenderFrame(u32 width, u32 height) {
    PresentFrame* frame = nullptr;
    {
        std::unique_lock lock{impl->queue_mutex};
        if (impl->free_queue.empty()) {
            const auto wait_start = std::chrono::steady_clock::now();
            impl->free_cv.wait(lock, [this] { return !impl->free_queue.empty(); });
            const auto wait_end = std::chrono::steady_clock::now();
            ++impl->present_wait_stalls;
            impl->present_wait_ns += static_cast<u64>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(wait_end - wait_start)
                    .count());
        }
        frame = impl->free_queue.front();
        impl->free_queue.pop();
    }

    const u32 target_w = std::max(width, 1u);
    const u32 target_h = std::max(height, 1u);
    if (!frame->impl->texture || frame->width != target_w || frame->height != target_h) {
        RecreateFrame(frame, target_w, target_h);
    }
    return frame;
}

PresentFrame* PresentWindow::GetLastPresentFrame() const noexcept {
    std::lock_guard lock{impl->queue_mutex};
    return impl->last_present_frame;
}

void PresentWindow::Present(PresentFrame* frame) {
    if (!frame) {
        return;
    }

    ++impl->frames_presented;

    frame->min_present_duration = 0.0;
#if TARGET_OS_OSX
    const double frame_limit = Settings::GetFrameLimit();
    const float display_hz = impl->refresh_rate_hz.load(std::memory_order_relaxed);
    if (Settings::values.use_vsync.GetValue() &&
        Settings::values.use_display_refresh_rate_detection.GetValue() && display_hz >= 100.0f &&
        frame_limit > 0.0 && frame_limit <= 105.0 && !AppleUtils::IsLowPowerModeEnabled()) {
        const double target_fps = SCREEN_REFRESH_RATE * (frame_limit / 100.0);
        frame->min_present_duration =
            std::max(0.0, (1.0 / std::max(target_fps, 1.0)) - 0.002);
    }
#endif

    {
        std::lock_guard lock{impl->queue_mutex};
        impl->last_present_frame = frame;
        impl->present_queue.push(frame);
    }
    impl->present_cv.notify_one();

    if (!Settings::values.async_presentation.GetValue()) {
        WaitPresent();
    }
}

void PresentWindow::WaitPresent() {
    std::unique_lock lock{impl->queue_mutex};
    impl->free_cv.wait(lock, [this] {
        return impl->present_queue.empty() && !impl->presenting_active &&
               impl->in_flight_presents.load(std::memory_order_acquire) == 0;
    });
}

void PresentWindow::CopyToDrawable(PresentFrame* frame) {
    @autoreleasepool {
        CAMetalLayer* layer = nil;
        {
            std::lock_guard lock{impl->queue_mutex};
            layer = impl->layer;
        }

        if (!layer || !device.IsValid() || !impl->blit_pipeline || !frame->impl->texture) {
            std::lock_guard lock{impl->queue_mutex};
            impl->free_queue.push(frame);
            impl->free_cv.notify_all();
            return;
        }

        const auto& layout = emu_window.GetFramebufferLayout();
        const CGFloat width = static_cast<CGFloat>(std::max(layout.width, 1u));
        const CGFloat height = static_cast<CGFloat>(std::max(layout.height, 1u));
        if (layer.drawableSize.width != width || layer.drawableSize.height != height) {
            layer.drawableSize = CGSizeMake(width, height);
        }
#if TARGET_OS_OSX
        const bool vsync = Settings::values.use_vsync.GetValue();
        if (layer.displaySyncEnabled != vsync) {
            layer.displaySyncEnabled = vsync;
        }
#else
        const bool vsync = false;
#endif
        const NSUInteger target_drawables =
            ComputeTargetDrawableCount(vsync, Settings::values.async_presentation.GetValue());
        if (layer.maximumDrawableCount != target_drawables &&
            impl->in_flight_presents.load(std::memory_order_acquire) == 0) {
            layer.maximumDrawableCount = target_drawables;
        }

        id<CAMetalDrawable> drawable = [layer nextDrawable];
        if (!drawable) {
            std::lock_guard lock{impl->queue_mutex};
            impl->free_queue.push(frame);
            impl->free_cv.notify_all();
            return;
        }

        id<MTLCommandBuffer> cmdbuf = [device.GetCommandQueue() commandBuffer];
        if (!cmdbuf) {
            std::lock_guard lock{impl->queue_mutex};
            impl->free_queue.push(frame);
            impl->free_cv.notify_all();
            return;
        }

        if (frame->ready_event_value > 0 && scheduler.GetPresentEvent()) {
            [cmdbuf encodeWaitForEvent:scheduler.GetPresentEvent() value:frame->ready_event_value];
        }

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = drawable.texture;
        pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> encoder = [cmdbuf renderCommandEncoderWithDescriptor:pass];
        [encoder setRenderPipelineState:impl->blit_pipeline];
        [encoder setFragmentTexture:frame->impl->texture atIndex:0];
        [encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [encoder endEncoding];

        if (frame->min_present_duration > 0.0) {
            [cmdbuf presentDrawable:drawable afterMinimumDuration:frame->min_present_duration];
        } else {
            [cmdbuf presentDrawable:drawable];
        }

        impl->in_flight_presents.fetch_add(1, std::memory_order_acq_rel);
        Impl* impl_ptr = impl.get();
        [cmdbuf addCompletedHandler:^(id<MTLCommandBuffer>) {
            {
                std::lock_guard lock{impl_ptr->queue_mutex};
                impl_ptr->free_queue.push(frame);
            }
            impl_ptr->in_flight_presents.fetch_sub(1, std::memory_order_acq_rel);
            impl_ptr->free_cv.notify_all();
        }];

        [cmdbuf commit];
    }
}

void PresentWindow::PresentThread(std::stop_token token) {
    Common::SetCurrentThreadName("MetalPresent");

    while (!token.stop_requested()) {
        PresentFrame* frame = nullptr;
        {
            std::unique_lock lock{impl->queue_mutex};
            impl->present_cv.wait(lock, [this, &token] {
                return token.stop_requested() || !impl->present_queue.empty();
            });
            if (token.stop_requested()) {
                break;
            }
            frame = impl->present_queue.front();
            impl->present_queue.pop();
            impl->presenting_active = true;
        }

        CopyToDrawable(frame);

        {
            std::lock_guard lock{impl->queue_mutex};
            impl->presenting_active = false;
        }
        impl->free_cv.notify_all();
    }

    // Drain any remaining queued frames cleanly back to free_queue on stop.
    {
        std::lock_guard lock{impl->queue_mutex};
        while (!impl->present_queue.empty()) {
            impl->free_queue.push(impl->present_queue.front());
            impl->present_queue.pop();
        }
        impl->presenting_active = false;
    }
    impl->free_cv.notify_all();
}

} // namespace Metal
