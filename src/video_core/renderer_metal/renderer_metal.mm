// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef ENABLE_METALFX
#import <MetalFX/MetalFX.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/color.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/memory.h"
#include "core/perf_stats.h"
#include "video_core/host_shaders/metal_present_metal.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_metal/mtl_depth_enhancer.h"
#include "video_core/renderer_metal/mtl_frame_interpolator.h"
#include "video_core/renderer_metal/renderer_metal.h"

namespace Metal {

namespace {

struct PendingTopFrameCapture {
    bool active = false;
    bool capture_mid = false;
    bool capture_curr = false;
    TopFrameCaptureCallback mid_cb;
    TopFrameCaptureCallback curr_cb;
};

std::mutex g_top_capture_mutex;
PendingTopFrameCapture g_top_capture{};

} // namespace

void RequestTopFrameCapture(bool capture_mid, bool capture_curr, TopFrameCaptureCallback mid_cb,
                            TopFrameCaptureCallback curr_cb) {
    std::lock_guard lock{g_top_capture_mutex};
    g_top_capture = PendingTopFrameCapture{
        .active = (capture_mid || capture_curr),
        .capture_mid = capture_mid,
        .capture_curr = capture_curr,
        .mid_cb = std::move(mid_cb),
        .curr_cb = std::move(curr_cb),
    };
}

bool IsTopFrameCapturePending() noexcept {
    std::lock_guard lock{g_top_capture_mutex};
    return g_top_capture.active;
}

namespace {

id AcquireBlitEncoder(Scheduler& scheduler) {
    if (@available(macOS 26.0, *)) {
        if (scheduler.SupportsMetal4()) {
            return scheduler.GetMetal4BlitEncoder();
        }
    }
    return scheduler.GetBlitEncoder();
}

constexpr u64 PRESENT_VERTEX_BUFFER_SIZE = 1024 * 1024;
constexpr u64 PRESENT_STAGING_BUFFER_SIZE = 8 * 1024 * 1024;

struct ScreenRectVertex {
    ScreenRectVertex() = default;
    constexpr ScreenRectVertex(f32 x, f32 y, f32 u, f32 v)
        : position{x, y}, tex_coord{u, v} {}

    std::array<f32, 2> position{};
    std::array<f32, 2> tex_coord{};
};
static_assert(sizeof(ScreenRectVertex) == 16);

std::array<ScreenRectVertex, 4> BuildScreenVertices(const Common::Rectangle<f32>& texcoords,
                                                    float x, float y, float w, float h,
                                                    Layout::DisplayOrientation orientation) {
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        return {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
    case Layout::DisplayOrientation::Portrait: {
        auto verts = std::array<ScreenRectVertex, 4>{{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        return verts;
    }
    case Layout::DisplayOrientation::LandscapeFlipped:
        return {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
    case Layout::DisplayOrientation::PortraitFlipped:
        return {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
    default:
        LOG_ERROR(Render_Metal, "Unknown DisplayOrientation: {}", orientation);
        return {};
    }
}

constexpr std::array<f32, 16> MakeOrthographicMatrix(u32 width, u32 height, bool flipped) {
    const f32 w = static_cast<f32>(std::max(width, 1u));
    const f32 h = static_cast<f32>(std::max(height, 1u));
    const f32 sy = flipped ? (2.f / h) : (-2.f / h);
    const f32 ty = flipped ? -1.f : 1.f;
    // Column-major matrix matching `uniforms.modelview_matrix * float4(pos, 0.0, 1.0)`.
    return {
        2.f / w, 0.f, 0.f, 0.f,
        0.f,     sy,  0.f, 0.f,
        0.f,     0.f, 1.f, 0.f,
        -1.f,    ty,  0.f, 1.f,
    };
}

std::array<ScreenRectVertex, 4> BuildPreOrientedVertices(float x, float y, float w, float h) {
    return {{
        ScreenRectVertex(x, y, 0.0f, 0.0f),
        ScreenRectVertex(x + w, y, 1.0f, 0.0f),
        ScreenRectVertex(x, y + h, 0.0f, 1.0f),
        ScreenRectVertex(x + w, y + h, 1.0f, 1.0f),
    }};
}

std::pair<u32, u32> ComputeNormalizedScreenSize(id<MTLTexture> display_tex,
                                                const Common::Rectangle<f32>& texcoords,
                                                Layout::DisplayOrientation orientation) {
    const u32 tex_w = static_cast<u32>([display_tex width]);
    const u32 tex_h = static_cast<u32>([display_tex height]);
    const f32 u_span = std::abs(texcoords.bottom - texcoords.top);
    const f32 v_span = std::abs(texcoords.right - texcoords.left);
    const u32 u_span_px =
        static_cast<u32>(std::max<long>(1, std::lround(u_span * static_cast<f32>(tex_w))));
    const u32 v_span_px =
        static_cast<u32>(std::max<long>(1, std::lround(v_span * static_cast<f32>(tex_h))));
    const bool is_landscape = (orientation == Layout::DisplayOrientation::Landscape ||
                               orientation == Layout::DisplayOrientation::LandscapeFlipped);
    return is_landscape ? std::make_pair(v_span_px, u_span_px)
                        : std::make_pair(u_span_px, v_span_px);
}

u32 RoundScreenDimension(float value) {
    return static_cast<u32>(std::max<long>(1, std::lround(value)));
}

template <typename DecodeFn>
void DecodeFramebufferRows(const u8* framebuffer_data, u8* dest_ptr, u32 width, u32 height,
                           u32 stride, u32 bpp, DecodeFn&& decode) {
    for (u32 y = 0; y < height; ++y) {
        const u8* src_row = framebuffer_data + static_cast<std::size_t>(y) * stride;
        u8* dst_row = dest_ptr + static_cast<std::size_t>(y) * width * 4;
        for (u32 x = 0; x < width; ++x) {
            const Common::Vec4<u8> rgba = decode(src_row + static_cast<std::size_t>(x) * bpp);
            std::memcpy(dst_row + static_cast<std::size_t>(x) * 4, rgba.AsArray(), 4);
        }
    }
}

template <typename Callback>
void VisitScreenRegionDraws(const Layout::FramebufferLayout& layout,
                            const Common::Rectangle<u32>& rect, bool is_bottom,
                            Callback&& callback) {
    const float left = static_cast<float>(rect.left);
    const float top = static_cast<float>(rect.top);
    const float width = static_cast<float>(rect.GetWidth());
    const float height = static_cast<float>(rect.GetHeight());
    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;

    const u32 leftside =
        is_bottom ? 2u : (Settings::values.swap_eyes_3d.GetValue() ? 1u : 0u);
    const u32 rightside =
        is_bottom ? 2u : (Settings::values.swap_eyes_3d.GetValue() ? 0u : 1u);
    const u32 cardboard_right =
        is_bottom ? layout.cardboard.bottom_screen_right_eye : layout.cardboard.top_screen_right_eye;

    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        const u32 screen_id =
            is_bottom ? 2u : static_cast<u32>(Settings::values.mono_render_option.GetValue());
        callback(screen_id, std::nullopt, left, top, width, height, orientation, 0);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        callback(leftside, std::nullopt, left / 2.f, top, width / 2.f, height, orientation, 0);
        callback(rightside, std::nullopt,
                 static_cast<float>((left / 2.f) + (layout.width / 2.f)), top, width / 2.f, height,
                 orientation, 1);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        callback(leftside, std::nullopt, left, top, width, height, orientation, 0);
        callback(rightside, std::nullopt, left + static_cast<float>(layout.width) / 2.f, top,
                 width, height, orientation, 1);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        callback(leftside, std::nullopt, left, top, width, height, orientation, 0);
        callback(rightside, std::nullopt,
                 static_cast<float>(cardboard_right + (layout.width / 2)), top, width, height,
                 orientation, 1);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        callback(leftside, rightside, left, top, width, height, orientation, 0);
        break;
    }
    }
}

struct MetalFXSlot {
    u32 target_tag = 0;
    u32 screen_id = 0;
    bool is_additional = false;
    u32 src_w = 0;
    u32 src_h = 0;
    u32 dst_w = 0;
    u32 dst_h = 0;
    bool failed = false;
    bool is_mtl4 = false;
    id scaler = nil;
    id<MTLTexture> input_texture = nil;
    id<MTLTexture> output_texture = nil;
};

struct ResolvedUpscale {
    u32 screen_id = 0;
    u32 dst_w = 0;
    u32 dst_h = 0;
    Layout::DisplayOrientation orientation = Layout::DisplayOrientation::Landscape;
    id<MTLTexture> texture = nil;
};

} // namespace

struct ScreenInfo::Impl {
    id<MTLTexture> permanent_texture = nil;
    id<MTLTexture> fill_texture = nil;
    id<MTLTexture> display_texture = nil;
    id<MTLTexture> depth_texture = nil;
};

ScreenInfo::ScreenInfo() : impl{std::make_shared<Impl>()} {}

ScreenInfo::~ScreenInfo() = default;

void ScreenInfo::SetDisplayTexture(id<MTLTexture> tex) {
    if (impl) {
        impl->display_texture = tex;
    }
}

void ScreenInfo::SetDepthTexture(id<MTLTexture> tex, const Common::Rectangle<f32>& depth_tc) {
    if (impl) {
        impl->depth_texture = tex;
    }
    depth_texcoords = depth_tc;
}

struct RendererMetal::Impl {
    std::array<id<MTLRenderPipelineState>, 3> present_pipelines{};
    std::array<id<MTLRenderPipelineState>, static_cast<std::size_t>(PostProcessingShader::Count)>
        pp_pipelines{};
    PostProcessingShader active_pp_shader = PostProcessingShader::None;
    id<MTLRenderPipelineState> normalize_pipeline = nil;
    id<MTLRenderPipelineState> cursor_pipeline = nil;
    id<MTLSamplerState> sampler_nearest = nil;
    id<MTLSamplerState> sampler_linear = nil;
    id active_encoder = nil;
    bool active_encoder_is_mtl4 = false;
    id<MTLBuffer> screenshot_readback_buffer = nil;
    u64 screenshot_readback_size = 0;
    float current_blend_alpha = 1.0f;
    std::vector<MetalFXSlot> metalfx_slots;
    std::vector<ResolvedUpscale> current_upscales;
    std::unique_ptr<FrameInterpolator> frame_interpolator;
    std::unique_ptr<DepthEnhancer> depth_enhancer;
    std::chrono::steady_clock::time_point last_game_frame_time{};
    bool has_last_game_frame_time = false;
    float smoothed_fi_dt_s = 1.0f / 30.0f;
    bool has_smoothed_fi_dt = false;
    id<MTLTexture> override_top_texture = nil;
    u32 override_top_screen_id = ~0u;
    u64 last_swap_draws = 0;
    u64 total_swaps = 0;
    u64 unique_draw_swaps = 0;
    u64 zero_draw_swaps = 0;
    u64 fi_zero_draw_skips = 0;
    u64 min_nonzero_draws = ~0ull;
    u64 max_draws_per_swap = 0;
    u64 fps_window_unique_frames = 0;
    u64 fps_window_presented_frames = 0;
    u64 fps_window_mid_frames = 0;
    u64 last_fi_dup_count = 0;
    u64 last_fi_mv_frame_id = 0;
    std::chrono::steady_clock::time_point fps_window_start{};
    bool has_fps_window_start = false;

    id<MTLTexture> FindUpscaledTexture(u32 screen_id, u32 dst_w, u32 dst_h,
                                       Layout::DisplayOrientation orientation) const {
        for (const auto& entry : current_upscales) {
            if (entry.screen_id == screen_id && entry.dst_w == dst_w && entry.dst_h == dst_h &&
                entry.orientation == orientation) {
                return entry.texture;
            }
        }
        return nil;
    }
};

RendererMetal::RendererMetal(Core::System& system_, Pica::PicaCore& pica_,
                             Frontend::EmuWindow& window_, Frontend::EmuWindow* secondary_window_)
    : RendererBase{system_, window_, secondary_window_},
      impl{std::make_unique<Impl>()},
      pica{pica_},
      device{},
      scheduler{device},
      runtime{device, scheduler},
      main_present_window{device, render_window, scheduler},
      secondary_present_window{
          secondary_window ? std::make_unique<PresentWindow>(device, *secondary_window, scheduler)
                           : nullptr},
      vertex_buffer{device, scheduler, PRESENT_VERTEX_BUFFER_SIZE, "MetalPresentVertexBuffer"},
      staging_buffer{device, scheduler, PRESENT_STAGING_BUFFER_SIZE, "MetalPresentStagingBuffer"},
      rasterizer{system_.Memory(), pica_, system_.CustomTexManager(), *this, device, scheduler,
                 runtime} {
    InitPresentationObjects();
    device.BeginFrameCaptureScope();
}

RendererMetal::~RendererMetal() {
    device.EndFrameCaptureScope();
    scheduler.Finish();
    main_present_window.WaitPresent();
    if (secondary_present_window) {
        secondary_present_window->WaitPresent();
    }
    if (impl->frame_interpolator) {
        impl->frame_interpolator->ReleaseResources(0);
        impl->frame_interpolator.reset();
    }
    if (impl->depth_enhancer) {
        impl->depth_enhancer->ReleaseResources(0);
        impl->depth_enhancer.reset();
    }
    Core::PerfStats::real_game_fps.store(0.0, std::memory_order_relaxed);
    Core::PerfStats::displayed_fps.store(0.0, std::memory_order_relaxed);
    Core::PerfStats::frame_interpolation_active.store(false, std::memory_order_relaxed);
    LOG_INFO(Render_Metal,
             "Metal Swap cadence summary: total_swaps={}, unique_draw_swaps={}, "
             "zero_draw_swaps={}, fi_zero_draw_skips={}, draws_per_swap=(min_nz={}, max={})",
             impl->total_swaps, impl->unique_draw_swaps, impl->zero_draw_swaps,
             impl->fi_zero_draw_skips,
             impl->min_nonzero_draws == ~0ull ? 0 : impl->min_nonzero_draws,
             impl->max_draws_per_swap);
    for (const auto& slot : impl->metalfx_slots) {
        if (slot.input_texture != nil) {
            device.RemoveResidencyAllocation(slot.input_texture, 0);
        }
        if (slot.output_texture != nil) {
            device.RemoveResidencyAllocation(slot.output_texture, 0);
        }
    }
    impl->metalfx_slots.clear();
    if (impl->screenshot_readback_buffer != nil) {
        device.RemoveResidencyAllocation(impl->screenshot_readback_buffer, 0);
        impl->screenshot_readback_buffer = nil;
    }
    for (auto& info : screen_infos) {
        if (info.impl) {
            if (info.impl->fill_texture != nil) {
                device.RemoveResidencyAllocation(info.impl->fill_texture, 0);
            }
            if (info.impl->permanent_texture != nil) {
                device.RemoveResidencyAllocation(info.impl->permanent_texture, 0);
            }
        }
    }
}

void RendererMetal::InitPresentationObjects() {
    @autoreleasepool {
        if (!device.IsValid()) {
            return;
        }

        id<MTLDevice> mtl_device = device.GetDevice();
        id<MTLLibrary> library =
            device.CompileShaderLibrary(HostShaders::METAL_PRESENT_METAL, "metal_present");
        if (!library) {
            return;
        }

        MTLVertexDescriptor* present_vtx_desc = [MTLVertexDescriptor vertexDescriptor];
        present_vtx_desc.attributes[0].format = MTLVertexFormatFloat2;
        present_vtx_desc.attributes[0].offset = 0;
        present_vtx_desc.attributes[0].bufferIndex = 0;
        present_vtx_desc.attributes[1].format = MTLVertexFormatFloat2;
        present_vtx_desc.attributes[1].offset = 8;
        present_vtx_desc.attributes[1].bufferIndex = 0;
        present_vtx_desc.layouts[0].stride = sizeof(ScreenRectVertex);
        present_vtx_desc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

        id<MTLFunction> present_vs = [library newFunctionWithName:@"present_vs"];
        constexpr std::array<const char*, 3> frag_names{
            "present_fs",
            "present_anaglyph_fs",
            "present_interlaced_fs",
        };

        for (std::size_t i = 0; i < 3; ++i) {
            MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
            desc.label = [NSString stringWithFormat:@"MetalPresentPipeline_%zu", i];
            desc.vertexFunction = present_vs;
            desc.fragmentFunction =
                [library newFunctionWithName:[NSString stringWithUTF8String:frag_names[i]]];
            desc.vertexDescriptor = present_vtx_desc;
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            desc.colorAttachments[0].blendingEnabled = YES;
            desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorBlendAlpha;
            desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusBlendAlpha;
            desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
            desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorBlendAlpha;
            desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorOneMinusBlendAlpha;
            desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;

            NSError* error = nil;
            impl->present_pipelines[i] =
                [mtl_device newRenderPipelineStateWithDescriptor:desc error:&error];
            if (!impl->present_pipelines[i]) {
                LOG_CRITICAL(Render_Metal, "Failed to create present pipeline {}: {}", i,
                             error ? [[error localizedDescription] UTF8String] : "Unknown error");
            }
        }

        for (const auto& entry : GetPostProcessingShaders()) {
            const std::size_t idx = static_cast<std::size_t>(entry.id);
            if (entry.id == PostProcessingShader::None) {
                impl->pp_pipelines[idx] = impl->present_pipelines[0];
                continue;
            }
            NSString* frag_name = [[NSString alloc] initWithBytes:entry.fragment_name.data()
                                                           length:entry.fragment_name.size()
                                                         encoding:NSUTF8StringEncoding];
            id<MTLFunction> frag_fn = [library newFunctionWithName:frag_name];
            if (!frag_fn) {
                LOG_ERROR(Render_Metal, "Missing Metal post-processing shader '{}'",
                          entry.fragment_name);
                impl->pp_pipelines[idx] = impl->present_pipelines[0];
                continue;
            }
            MTLRenderPipelineDescriptor* pp_desc = [[MTLRenderPipelineDescriptor alloc] init];
            pp_desc.label = [NSString stringWithFormat:@"MetalPresentPP_%@", frag_name];
            pp_desc.vertexFunction = present_vs;
            pp_desc.fragmentFunction = frag_fn;
            pp_desc.vertexDescriptor = present_vtx_desc;
            pp_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
            pp_desc.colorAttachments[0].blendingEnabled = YES;
            pp_desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorBlendAlpha;
            pp_desc.colorAttachments[0].destinationRGBBlendFactor =
                MTLBlendFactorOneMinusBlendAlpha;
            pp_desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
            pp_desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorBlendAlpha;
            pp_desc.colorAttachments[0].destinationAlphaBlendFactor =
                MTLBlendFactorOneMinusBlendAlpha;
            pp_desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;

            NSError* pp_error = nil;
            impl->pp_pipelines[idx] =
                [mtl_device newRenderPipelineStateWithDescriptor:pp_desc error:&pp_error];
            if (!impl->pp_pipelines[idx]) {
                LOG_ERROR(Render_Metal, "Failed to create Metal post-processing pipeline '{}': {}",
                          entry.fragment_name,
                          pp_error ? [[pp_error localizedDescription] UTF8String]
                                   : "Unknown error");
                impl->pp_pipelines[idx] = impl->present_pipelines[0];
            }
        }

        MTLRenderPipelineDescriptor* norm_desc = [[MTLRenderPipelineDescriptor alloc] init];
        norm_desc.label = @"MetalPresentNormalizePipeline";
        norm_desc.vertexFunction = present_vs;
        norm_desc.fragmentFunction = [library newFunctionWithName:@"present_normalize_fs"];
        norm_desc.vertexDescriptor = present_vtx_desc;
        norm_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        norm_desc.colorAttachments[0].blendingEnabled = NO;

        NSError* norm_error = nil;
        impl->normalize_pipeline =
            [mtl_device newRenderPipelineStateWithDescriptor:norm_desc error:&norm_error];
        if (!impl->normalize_pipeline) {
            LOG_CRITICAL(Render_Metal, "Failed to create present normalize pipeline: {}",
                         norm_error ? [[norm_error localizedDescription] UTF8String]
                                    : "Unknown error");
        }

        MTLVertexDescriptor* cursor_vtx_desc = [MTLVertexDescriptor vertexDescriptor];
        cursor_vtx_desc.attributes[0].format = MTLVertexFormatFloat2;
        cursor_vtx_desc.attributes[0].offset = 0;
        cursor_vtx_desc.attributes[0].bufferIndex = 0;
        cursor_vtx_desc.layouts[0].stride = sizeof(f32) * 2;
        cursor_vtx_desc.layouts[0].stepFunction = MTLVertexStepFunctionPerVertex;

        MTLRenderPipelineDescriptor* cursor_desc = [[MTLRenderPipelineDescriptor alloc] init];
        cursor_desc.label = @"MetalCursorPipeline";
        cursor_desc.vertexFunction = [library newFunctionWithName:@"cursor_vs"];
        cursor_desc.fragmentFunction = [library newFunctionWithName:@"cursor_fs"];
        cursor_desc.vertexDescriptor = cursor_vtx_desc;
        cursor_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
        cursor_desc.colorAttachments[0].blendingEnabled = YES;
        cursor_desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorOneMinusDestinationColor;
        cursor_desc.colorAttachments[0].destinationRGBBlendFactor = MTLBlendFactorOneMinusSourceColor;
        cursor_desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
        cursor_desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
        cursor_desc.colorAttachments[0].destinationAlphaBlendFactor = MTLBlendFactorZero;
        cursor_desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;

        NSError* cursor_error = nil;
        impl->cursor_pipeline =
            [mtl_device newRenderPipelineStateWithDescriptor:cursor_desc error:&cursor_error];
        if (!impl->cursor_pipeline) {
            LOG_CRITICAL(Render_Metal, "Failed to create cursor pipeline: {}",
                         cursor_error ? [[cursor_error localizedDescription] UTF8String]
                                      : "Unknown error");
        }

        const auto create_sampler = [&](MTLSamplerMinMagFilter filter) {
            MTLSamplerDescriptor* s_desc = [[MTLSamplerDescriptor alloc] init];
            s_desc.minFilter = filter;
            s_desc.magFilter = filter;
            s_desc.mipFilter = MTLSamplerMipFilterNearest;
            s_desc.sAddressMode = MTLSamplerAddressModeClampToEdge;
            s_desc.tAddressMode = MTLSamplerAddressModeClampToEdge;
            return [mtl_device newSamplerStateWithDescriptor:s_desc];
        };
        impl->sampler_nearest = create_sampler(MTLSamplerMinMagFilterNearest);
        impl->sampler_linear = create_sampler(MTLSamplerMinMagFilterLinear);

        for (auto& info : screen_infos) {
            ConfigureScreenTexture(info, 1, 1, Pica::PixelFormat::RGBA8);

            MTLTextureDescriptor* fill_desc =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                                   width:1
                                                                  height:1
                                                               mipmapped:NO];
            fill_desc.storageMode = MTLStorageModePrivate;
            fill_desc.usage = MTLTextureUsageShaderRead;
            info.impl->fill_texture = [mtl_device newTextureWithDescriptor:fill_desc];
            info.impl->fill_texture.label = @"MetalScreenFill";
            device.AddResidencyAllocation(info.impl->fill_texture);

            FillScreen(Common::MakeVec<u8>(0, 0, 0), info);
        }

        ReloadPipeline(render_window.GetFramebufferLayout().render_3d_mode);
    }
}

void RendererMetal::ConfigureScreenTexture(ScreenInfo& screen_info, u32 width, u32 height,
                                           Pica::PixelFormat format) {
    @autoreleasepool {
        if (!device.IsValid()) {
            return;
        }
        const u32 safe_w = std::max(width, 1u);
        const u32 safe_h = std::max(height, 1u);
        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                                               width:safe_w
                                                              height:safe_h
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageShaderRead;

        if (screen_info.impl->permanent_texture != nil) {
            device.RemoveResidencyAllocation(screen_info.impl->permanent_texture,
                                             scheduler.CurrentTick());
        }
        screen_info.impl->permanent_texture = [device.GetDevice() newTextureWithDescriptor:desc];
        screen_info.impl->permanent_texture.label = @"MetalScreenTexture";
        device.AddResidencyAllocation(screen_info.impl->permanent_texture);
        screen_info.impl->display_texture = screen_info.impl->permanent_texture;
        screen_info.width = safe_w;
        screen_info.height = safe_h;
        screen_info.format = format;
    }
}

void RendererMetal::ReloadPipeline(Settings::StereoRenderOption render_3d) {
    impl->active_pp_shader =
        ResolvePostProcessingShader(Settings::values.pp_shader_name.GetValue()).id;
    switch (render_3d) {
    case Settings::StereoRenderOption::Anaglyph:
        current_pipeline_index = 1;
        break;
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced:
        current_pipeline_index = 2;
        draw_info.reverse_interlaced =
            (render_3d == Settings::StereoRenderOption::ReverseInterlaced) ? 1 : 0;
        break;
    default:
        current_pipeline_index = 0;
        break;
    }
}

void RendererMetal::NotifySurfaceChanged(bool second) {
    if (second) {
        if (secondary_present_window) {
            secondary_present_window->NotifySurfaceChanged();
        }
    } else {
        main_present_window.NotifySurfaceChanged();
    }
}

void RendererMetal::LimitFramesAheadOfGpu() {
    if (last_frame_tick > 0) {
        scheduler.Wait(last_frame_tick);
    }
    last_frame_tick = scheduler.CurrentTick() > 1 ? scheduler.CurrentTick() - 1 : 0;
}

void RendererMetal::FillScreen(Common::Vec3<u8> color, ScreenInfo& screen_info) {
    @autoreleasepool {
        if (!device.IsValid() || !screen_info.impl->fill_texture) {
            return;
        }

        const std::array<u8, 4> pixel{color.r(), color.g(), color.b(), 255};
        auto [data, offset, _] = staging_buffer.Map(4, 16);
        std::memcpy(data, pixel.data(), 4);
        staging_buffer.Commit(4);

        if (id blit = AcquireBlitEncoder(scheduler)) {
            runtime.RecordFillBlit();
            [blit copyFromBuffer:staging_buffer.GetBuffer()
                       sourceOffset:offset
                  sourceBytesPerRow:4
                sourceBytesPerImage:4
                         sourceSize:MTLSizeMake(1, 1, 1)
                          toTexture:screen_info.impl->fill_texture
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }

        screen_info.impl->display_texture = screen_info.impl->fill_texture;
        screen_info.texcoords = Common::Rectangle<f32>(0.f, 0.f, 1.f, 1.f);
    }
}

void RendererMetal::LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer,
                                         ScreenInfo& screen_info, bool right_eye) {
    if (framebuffer.address_right1 == 0 || framebuffer.address_right2 == 0) {
        right_eye = false;
    }

    const PAddr framebuffer_addr =
        framebuffer.active_fb == 0
            ? (right_eye ? framebuffer.address_right1 : framebuffer.address_left1)
            : (right_eye ? framebuffer.address_right2 : framebuffer.address_left2);

    const u32 bpp = Pica::BytesPerPixel(framebuffer.color_format);
    const std::size_t pixel_stride = framebuffer.stride / bpp;
    ASSERT(pixel_stride * bpp == framebuffer.stride);

    if (rasterizer.AccelerateDisplay(framebuffer, framebuffer_addr,
                                     static_cast<u32>(pixel_stride), screen_info)) {
        return;
    }

    screen_info.impl->display_texture = screen_info.impl->permanent_texture;
    screen_info.texcoords = Common::Rectangle<f32>(0.f, 0.f, 1.f, 1.f);

    if (framebuffer_addr == 0 || framebuffer.width == 0 || framebuffer.height == 0) {
        return;
    }

    const u32 width = std::min(framebuffer.width.Value(), static_cast<u32>(pixel_stride));
    const u32 height = framebuffer.height.Value();
    if (width == 0 || height == 0) {
        return;
    }

    rasterizer.RecordDisplayFlush();
    rasterizer.FlushRegion(framebuffer_addr, framebuffer.stride * height);
    const u8* framebuffer_data = system.Memory().GetPhysicalPointer(framebuffer_addr);
    if (!framebuffer_data) {
        return;
    }

    const u64 upload_size = static_cast<u64>(width) * height * 4;
    if (upload_size > staging_buffer.GetSize()) {
        return;
    }

    auto [dest_ptr, offset, _] = staging_buffer.Map(upload_size, 16);
    switch (framebuffer.color_format) {
    case Pica::PixelFormat::RGBA8:
        DecodeFramebufferRows(framebuffer_data, dest_ptr, width, height, framebuffer.stride, bpp,
                              Common::Color::DecodeRGBA8);
        break;
    case Pica::PixelFormat::RGB8:
        DecodeFramebufferRows(framebuffer_data, dest_ptr, width, height, framebuffer.stride, bpp,
                              Common::Color::DecodeRGB8);
        break;
    case Pica::PixelFormat::RGB565:
        DecodeFramebufferRows(framebuffer_data, dest_ptr, width, height, framebuffer.stride, bpp,
                              Common::Color::DecodeRGB565);
        break;
    case Pica::PixelFormat::RGB5A1:
        DecodeFramebufferRows(framebuffer_data, dest_ptr, width, height, framebuffer.stride, bpp,
                              Common::Color::DecodeRGB5A1);
        break;
    case Pica::PixelFormat::RGBA4:
        DecodeFramebufferRows(framebuffer_data, dest_ptr, width, height, framebuffer.stride, bpp,
                              Common::Color::DecodeRGBA4);
        break;
    default:
        DecodeFramebufferRows(framebuffer_data, dest_ptr, width, height, framebuffer.stride, bpp,
                              [](const u8*) { return Common::Vec4<u8>{0, 0, 0, 255}; });
        break;
    }
    staging_buffer.Commit(upload_size);

    @autoreleasepool {
        if (id blit = AcquireBlitEncoder(scheduler)) {
            runtime.RecordFBBlitFallback();
            [blit copyFromBuffer:staging_buffer.GetBuffer()
                       sourceOffset:offset
                  sourceBytesPerRow:width * 4
                sourceBytesPerImage:upload_size
                         sourceSize:MTLSizeMake(width, height, 1)
                          toTexture:screen_info.impl->permanent_texture
                   destinationSlice:0
                   destinationLevel:0
                  destinationOrigin:MTLOriginMake(0, 0, 0)];
        }
    }
}

void RendererMetal::PrepareRenderTarget() {
    const auto& framebuffer_config = pica.regs.framebuffer_config;
    const auto& regs_lcd = pica.regs_lcd;

    for (u32 i = 0; i < 3; ++i) {
        const u32 fb_id = i == 2 ? 1 : 0;
        const auto& framebuffer = framebuffer_config[fb_id];
        auto& info = screen_infos[i];

        const u32 target_w = std::max<u32>(framebuffer.width, 1u);
        const u32 target_h = std::max<u32>(framebuffer.height, 1u);
        if (info.width != target_w || info.height != target_h ||
            info.format != framebuffer.color_format) {
            ConfigureScreenTexture(info, target_w, target_h, framebuffer.color_format);
        }

        const auto color_fill = fb_id == 0 ? regs_lcd.color_fill_top : regs_lcd.color_fill_bottom;
        if (color_fill.is_enabled) {
            FillScreen(color_fill.AsVector(), info);
            continue;
        }

        LoadFBToScreenInfo(framebuffer, info, i == 1);
    }
}

void RendererMetal::ApplySecondLayerOpacity(float alpha) {
    impl->current_blend_alpha = alpha;
    if (impl->active_encoder) {
        [impl->active_encoder setBlendColorRed:0.0f green:0.0f blue:0.0f alpha:alpha];
    }
}

void RendererMetal::DrawSingleScreen(u32 screen_id, float x, float y, float w, float h,
                                     Layout::DisplayOrientation orientation) {
    id<MTLRenderPipelineState> pipeline =
        current_pipeline_index == 0
            ? impl->pp_pipelines[static_cast<std::size_t>(impl->active_pp_shader)]
            : impl->present_pipelines[current_pipeline_index];
    if (!pipeline) {
        pipeline = impl->present_pipelines[current_pipeline_index];
    }
    if (!impl->active_encoder || !pipeline) {
        return;
    }

    const ScreenInfo& screen_info = screen_infos[screen_id];
    const u32 dst_w = RoundScreenDimension(w);
    const u32 dst_h = RoundScreenDimension(h);
    id<MTLTexture> override_tex =
        (impl->override_top_texture != nil && screen_id == impl->override_top_screen_id)
            ? impl->override_top_texture
            : nil;
    id<MTLTexture> upscaled_tex = impl->FindUpscaledTexture(screen_id, dst_w, dst_h, orientation);
    if (!upscaled_tex) {
        upscaled_tex = override_tex;
    }
    const auto vertices =
        upscaled_tex ? BuildPreOrientedVertices(x, y, w, h)
                     : BuildScreenVertices(screen_info.texcoords, x, y, w, h, orientation);

    const bool is_portrait = (orientation == Layout::DisplayOrientation::Portrait ||
                              orientation == Layout::DisplayOrientation::PortraitFlipped);
    const f32 out_w = std::max(w, 1.0f);
    const f32 out_h = std::max(h, 1.0f);

    const u64 size = sizeof(ScreenRectVertex) * vertices.size();
    auto [data, offset, _] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices.data(), size);
    vertex_buffer.Commit(size);

    id<MTLTexture> texture = upscaled_tex ? upscaled_tex : screen_info.impl->display_texture;
    const auto [logical_w, logical_h] =
        screen_info.impl->display_texture
            ? ComputeNormalizedScreenSize(screen_info.impl->display_texture, screen_info.texcoords,
                                          orientation)
            : std::make_pair(std::max(screen_info.width, 1u), std::max(screen_info.height, 1u));
    const f32 in_w = static_cast<f32>(std::max(logical_w, 1u));
    const f32 in_h = static_cast<f32>(std::max(logical_h, 1u));
    const f32 tex_w = texture ? static_cast<f32>(std::max<NSUInteger>([texture width], 1)) : 1.0f;
    const f32 tex_h = texture ? static_cast<f32>(std::max<NSUInteger>([texture height], 1)) : 1.0f;

    draw_info.i_resolution = Common::MakeVec(in_w, in_h, 1.0f / in_w, 1.0f / in_h);
    draw_info.o_resolution = Common::MakeVec(out_w, out_h, 1.0f / out_w, 1.0f / out_h);
    draw_info.tex_res = Common::MakeVec(tex_w, tex_h, 1.0f / tex_w, 1.0f / tex_h);
    if (upscaled_tex) {
        draw_info.uv_bounds = Common::MakeVec(0.0f, 0.0f, 1.0f, 1.0f);
    } else {
        draw_info.uv_bounds = Common::MakeVec(
            std::min(screen_info.texcoords.top, screen_info.texcoords.bottom),
            std::min(screen_info.texcoords.left, screen_info.texcoords.right),
            std::max(screen_info.texcoords.top, screen_info.texcoords.bottom),
            std::max(screen_info.texcoords.left, screen_info.texcoords.right));
    }
    draw_info.screen_id_l = static_cast<s32>(screen_id);
    draw_info.pre_oriented = upscaled_tex ? 1 : 0;
    draw_info.interlaced_horizontal = is_portrait ? 1 : 0;
    draw_info.is_portrait = is_portrait ? 1 : 0;

    id<MTLSamplerState> sampler =
        (upscaled_tex || Settings::values.filter_mode.GetValue()) ? impl->sampler_linear
                                                                  : impl->sampler_nearest;

    if (impl->active_encoder_is_mtl4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4RenderCommandEncoder> enc4 =
                static_cast<id<MTL4RenderCommandEncoder>>(impl->active_encoder);
            const u64 ubo_addr = scheduler.WriteMetal4InlineBytes(&draw_info, sizeof(draw_info));
            id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
            id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
            [enc4 setRenderPipelineState:pipeline];
            [enc4 setBlendColorRed:0.0f
                             green:0.0f
                              blue:0.0f
                             alpha:impl->current_blend_alpha];
            [vt setAddress:(vertex_buffer.GetBuffer().gpuAddress + offset) atIndex:0];
            [vt setAddress:ubo_addr atIndex:1];
            [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
            [ft setAddress:ubo_addr atIndex:1];
            if (texture != nil) {
                [ft setTexture:texture.gpuResourceID atIndex:0];
            }
            if (sampler != nil) {
                [ft setSamplerState:sampler.gpuResourceID atIndex:0];
            }
            [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
            [enc4 drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
    } else {
        id<MTLRenderCommandEncoder> enc =
            static_cast<id<MTLRenderCommandEncoder>>(impl->active_encoder);
        [enc setRenderPipelineState:pipeline];
        [enc setBlendColorRed:0.0f
                        green:0.0f
                         blue:0.0f
                        alpha:impl->current_blend_alpha];
        [enc setVertexBuffer:vertex_buffer.GetBuffer() offset:offset atIndex:0];
        [enc setVertexBytes:&draw_info length:sizeof(draw_info) atIndex:1];
        [enc setFragmentBytes:&draw_info length:sizeof(draw_info) atIndex:1];
        [enc setFragmentTexture:texture atIndex:0];
        [enc setFragmentSamplerState:sampler atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    }
}

void RendererMetal::DrawSingleScreenStereo(u32 screen_id_l, u32 screen_id_r, float x, float y,
                                           float w, float h,
                                           Layout::DisplayOrientation orientation) {
    if (!impl->active_encoder || !impl->present_pipelines[current_pipeline_index]) {
        return;
    }

    const ScreenInfo& screen_info_l = screen_infos[screen_id_l];
    const ScreenInfo& screen_info_r = screen_infos[screen_id_r];
    const u32 dst_w = RoundScreenDimension(w);
    const u32 dst_h = RoundScreenDimension(h);
    id<MTLTexture> upscaled_l = impl->FindUpscaledTexture(screen_id_l, dst_w, dst_h, orientation);
    id<MTLTexture> upscaled_r = impl->FindUpscaledTexture(screen_id_r, dst_w, dst_h, orientation);
    const bool use_upscaled = (upscaled_l != nil && upscaled_r != nil);

    const auto vertices =
        use_upscaled ? BuildPreOrientedVertices(x, y, w, h)
                     : BuildScreenVertices(screen_info_l.texcoords, x, y, w, h, orientation);

    const bool is_portrait = (orientation == Layout::DisplayOrientation::Portrait ||
                              orientation == Layout::DisplayOrientation::PortraitFlipped);
    if (is_portrait) {
        std::swap(h, w);
    }

    const u64 size = sizeof(ScreenRectVertex) * vertices.size();
    auto [data, offset, _] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices.data(), size);
    vertex_buffer.Commit(size);

    const u32 scale_factor = GetResolutionScaleFactor();
    const f32 in_w = use_upscaled ? static_cast<f32>([upscaled_l width])
                                  : static_cast<f32>(screen_info_l.width * scale_factor);
    const f32 in_h = use_upscaled ? static_cast<f32>([upscaled_l height])
                                  : static_cast<f32>(screen_info_l.height * scale_factor);
    draw_info.i_resolution =
        Common::MakeVec(in_w, in_h, 1.0f / std::max(in_w, 1.0f), 1.0f / std::max(in_h, 1.0f));
    draw_info.o_resolution = Common::MakeVec(h, w, 1.0f / h, 1.0f / w);
    draw_info.screen_id_l = static_cast<s32>(screen_id_l);
    draw_info.screen_id_r = static_cast<s32>(screen_id_r);
    draw_info.pre_oriented = use_upscaled ? 1 : 0;
    draw_info.interlaced_horizontal = is_portrait ? 1 : 0;

    id<MTLSamplerState> sampler =
        (use_upscaled || Settings::values.filter_mode.GetValue()) ? impl->sampler_linear
                                                                  : impl->sampler_nearest;
    id<MTLTexture> tex_l = use_upscaled ? upscaled_l : screen_info_l.impl->display_texture;
    id<MTLTexture> tex_r = use_upscaled ? upscaled_r : screen_info_r.impl->display_texture;
    const f32 tex_w = tex_l ? static_cast<f32>(std::max<NSUInteger>([tex_l width], 1)) : 1.0f;
    const f32 tex_h = tex_l ? static_cast<f32>(std::max<NSUInteger>([tex_l height], 1)) : 1.0f;
    draw_info.tex_res = Common::MakeVec(tex_w, tex_h, 1.0f / tex_w, 1.0f / tex_h);
    draw_info.uv_bounds = Common::MakeVec(0.0f, 0.0f, 1.0f, 1.0f);
    draw_info.is_portrait = is_portrait ? 1 : 0;

    if (impl->active_encoder_is_mtl4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4RenderCommandEncoder> enc4 =
                static_cast<id<MTL4RenderCommandEncoder>>(impl->active_encoder);
            const u64 ubo_addr = scheduler.WriteMetal4InlineBytes(&draw_info, sizeof(draw_info));
            id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
            id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
            [enc4 setRenderPipelineState:impl->present_pipelines[current_pipeline_index]];
            [enc4 setBlendColorRed:0.0f
                             green:0.0f
                              blue:0.0f
                             alpha:impl->current_blend_alpha];
            [vt setAddress:(vertex_buffer.GetBuffer().gpuAddress + offset) atIndex:0];
            [vt setAddress:ubo_addr atIndex:1];
            [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
            [ft setAddress:ubo_addr atIndex:1];
            if (tex_l != nil) {
                [ft setTexture:tex_l.gpuResourceID atIndex:0];
            }
            if (tex_r != nil) {
                [ft setTexture:tex_r.gpuResourceID atIndex:1];
            }
            if (sampler != nil) {
                [ft setSamplerState:sampler.gpuResourceID atIndex:0];
            }
            [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
            [enc4 drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
        }
    } else {
        id<MTLRenderCommandEncoder> enc =
            static_cast<id<MTLRenderCommandEncoder>>(impl->active_encoder);
        [enc setRenderPipelineState:impl->present_pipelines[current_pipeline_index]];
        [enc setBlendColorRed:0.0f
                        green:0.0f
                         blue:0.0f
                        alpha:impl->current_blend_alpha];
        [enc setVertexBuffer:vertex_buffer.GetBuffer() offset:offset atIndex:0];
        [enc setVertexBytes:&draw_info length:sizeof(draw_info) atIndex:1];
        [enc setFragmentBytes:&draw_info length:sizeof(draw_info) atIndex:1];
        [enc setFragmentTexture:tex_l atIndex:0];
        [enc setFragmentTexture:tex_r atIndex:1];
        [enc setFragmentSamplerState:sampler atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
    }
}

void RendererMetal::DrawTopScreen(const Layout::FramebufferLayout& layout,
                                  const Common::Rectangle<u32>& top_screen) {
    if (!layout.top_screen_enabled) {
        return;
    }
    VisitScreenRegionDraws(
        layout, top_screen, false,
        [this](u32 screen_id_l, std::optional<u32> screen_id_r, float x, float y, float w, float h,
               Layout::DisplayOrientation orientation, s32 layer) {
            if (layer != 0) {
                draw_info.layer = layer;
            }
            if (screen_id_r.has_value()) {
                DrawSingleScreenStereo(screen_id_l, *screen_id_r, x, y, w, h, orientation);
            } else {
                DrawSingleScreen(screen_id_l, x, y, w, h, orientation);
            }
        });
}

void RendererMetal::DrawBottomScreen(const Layout::FramebufferLayout& layout,
                                     const Common::Rectangle<u32>& bottom_screen) {
    if (!layout.bottom_screen_enabled) {
        return;
    }
    VisitScreenRegionDraws(
        layout, bottom_screen, true,
        [this](u32 screen_id_l, std::optional<u32> screen_id_r, float x, float y, float w, float h,
               Layout::DisplayOrientation orientation, s32 layer) {
            if (layer != 0) {
                draw_info.layer = layer;
            }
            if (screen_id_r.has_value()) {
                DrawSingleScreenStereo(screen_id_l, *screen_id_r, x, y, w, h, orientation);
            } else {
                DrawSingleScreen(screen_id_l, x, y, w, h, orientation);
            }
        });
}

void RendererMetal::DrawCursor(const Layout::FramebufferLayout& layout) {
    const auto cursor = render_window.GetCursorInfo();
    if (!cursor.visible || !impl->active_encoder || !impl->cursor_pipeline) {
        return;
    }

    const float buf_w = static_cast<float>(std::max(layout.width, 1u));
    const float buf_h = static_cast<float>(std::max(layout.height, 1u));

    const float abs_x = layout.bottom_screen.left + cursor.projected_x;
    const float abs_y = layout.bottom_screen.top + cursor.projected_y;
    const float cx = (abs_x / buf_w) * 2.0f - 1.0f;
    const float cy = 1.0f - (abs_y / buf_h) * 2.0f;
    const float ratio = static_cast<float>(layout.bottom_screen.GetHeight()) / 30.0f;
    const float rw = ratio / buf_w;
    const float rh = ratio / buf_h;

    const float bl = (layout.bottom_screen.left / buf_w) * 2.0f - 1.0f;
    const float br = (layout.bottom_screen.right / buf_w) * 2.0f - 1.0f;
    const float bt = 1.0f - (layout.bottom_screen.top / buf_h) * 2.0f;
    const float bb = 1.0f - (layout.bottom_screen.bottom / buf_h) * 2.0f;

    const float vl = std::fmax(cx - rw / 5.0f, bl);
    const float vr = std::fmin(cx + rw / 5.0f, br);
    const float vb = std::fmax(cy - rh, bb);
    const float vt = std::fmin(cy + rh, bt);

    const float hl = std::fmax(cx - rw, bl);
    const float hr = std::fmin(cx + rw, br);
    const float hb = std::fmax(cy - rh / 5.0f, bb);
    const float ht = std::fmin(cy + rh / 5.0f, bt);

    // clang-format off
    const float vertices[] = {
        vl, vt,  vr, vt,  vr, vb,
        vl, vt,  vr, vb,  vl, vb,
        hl, ht,  hr, ht,  hr, hb,
        hl, ht,  hr, hb,  hl, hb,
    };
    // clang-format on

    const u64 size = sizeof(vertices);
    auto [data, offset, _] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices, size);
    vertex_buffer.Commit(size);

    if (impl->active_encoder_is_mtl4) {
        if (@available(macOS 26.0, *)) {
            id<MTL4RenderCommandEncoder> enc4 =
                static_cast<id<MTL4RenderCommandEncoder>>(impl->active_encoder);
            id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
            [enc4 setRenderPipelineState:impl->cursor_pipeline];
            [vt setAddress:(vertex_buffer.GetBuffer().gpuAddress + offset) atIndex:0];
            [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
            [enc4 drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:12];
        }
    } else {
        id<MTLRenderCommandEncoder> enc =
            static_cast<id<MTLRenderCommandEncoder>>(impl->active_encoder);
        [enc setRenderPipelineState:impl->cursor_pipeline];
        [enc setVertexBuffer:vertex_buffer.GetBuffer() offset:offset atIndex:0];
        [enc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:12];
    }
}

void RendererMetal::ReleaseMetalFXSlots(u32 target_tag) {
    if (impl->metalfx_slots.empty()) {
        return;
    }
    if (target_tag == ~0u) {
        for (const auto& slot : impl->metalfx_slots) {
            if (slot.input_texture != nil) {
                device.RemoveResidencyAllocation(slot.input_texture);
            }
            if (slot.output_texture != nil) {
                device.RemoveResidencyAllocation(slot.output_texture);
            }
        }
        impl->metalfx_slots.clear();
        return;
    }
    std::erase_if(impl->metalfx_slots, [this, target_tag](const MetalFXSlot& slot) {
        if (slot.target_tag == target_tag) {
            if (slot.input_texture != nil) {
                device.RemoveResidencyAllocation(slot.input_texture);
            }
            if (slot.output_texture != nil) {
                device.RemoveResidencyAllocation(slot.output_texture);
            }
            return true;
        }
        return false;
    });
}

void RendererMetal::PrepareUpscaledScreens(const Layout::FramebufferLayout& layout, u32 target_tag) {
    impl->current_upscales.clear();

    const bool metalfx_enabled = Settings::values.enable_metalfx_upscaling.GetValue() &&
                                 device.SupportsMetalFXSpatial() && impl->normalize_pipeline;
    if (!metalfx_enabled) {
        ReleaseMetalFXSlots();
        return;
    }

#ifdef ENABLE_METALFX
    if (@available(macOS 13.0, iOS 16.0, *)) {
        const auto upscale_screen = [&](u32 screen_id, float w, float h,
                                        Layout::DisplayOrientation orientation,
                                        bool is_additional) {
            const u32 dst_w = RoundScreenDimension(w);
            const u32 dst_h = RoundScreenDimension(h);
            if (impl->FindUpscaledTexture(screen_id, dst_w, dst_h, orientation) != nil) {
                return;
            }

            const ScreenInfo& screen_info = screen_infos[screen_id];
            const bool has_override =
                (impl->override_top_texture != nil && screen_id == impl->override_top_screen_id);
            id<MTLTexture> display_tex =
                has_override ? impl->override_top_texture : screen_info.impl->display_texture;
            if (!display_tex) {
                return;
            }

            const auto [src_w, src_h] =
                has_override
                    ? std::make_pair(static_cast<u32>([display_tex width]),
                                     static_cast<u32>([display_tex height]))
                    : ComputeNormalizedScreenSize(display_tex, screen_info.texcoords, orientation);
            if (src_w < 16 || src_h < 16 || dst_w <= src_w || dst_h <= src_h || dst_w > 16384 ||
                dst_h > 16384) {
                return;
            }

            MetalFXSlot* slot = nullptr;
            for (auto& existing : impl->metalfx_slots) {
                if (existing.target_tag == target_tag && existing.screen_id == screen_id &&
                    existing.is_additional == is_additional) {
                    slot = &existing;
                    break;
                }
            }
            if (!slot) {
                impl->metalfx_slots.push_back(MetalFXSlot{
                    .target_tag = target_tag,
                    .screen_id = screen_id,
                    .is_additional = is_additional,
                });
                slot = &impl->metalfx_slots.back();
            }

            id<MTLDevice> mtl_device = device.GetDevice();
            bool want_mtl4_fx = false;
            if (@available(macOS 26.0, *)) {
                want_mtl4_fx = scheduler.SupportsMetal4() && device.SupportsMetal4FXSpatial();
            }
            if (slot->src_w != src_w || slot->src_h != src_h || slot->dst_w != dst_w ||
                slot->dst_h != dst_h || slot->is_mtl4 != want_mtl4_fx) {
                slot->src_w = src_w;
                slot->src_h = src_h;
                slot->dst_w = dst_w;
                slot->dst_h = dst_h;
                slot->failed = false;
                slot->is_mtl4 = false;
                slot->scaler = nil;
                if (slot->input_texture != nil) {
                    device.RemoveResidencyAllocation(slot->input_texture);
                    slot->input_texture = nil;
                }
                if (slot->output_texture != nil) {
                    device.RemoveResidencyAllocation(slot->output_texture);
                    slot->output_texture = nil;
                }

                MTLFXSpatialScalerDescriptor* desc = [[MTLFXSpatialScalerDescriptor alloc] init];
                desc.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
                desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
                desc.inputWidth = src_w;
                desc.inputHeight = src_h;
                desc.outputWidth = dst_w;
                desc.outputHeight = dst_h;
                desc.colorProcessingMode = MTLFXSpatialScalerColorProcessingModePerceptual;

                id new_scaler = nil;
                MTLTextureUsage color_usage = MTLTextureUsageUnknown;
                MTLTextureUsage out_usage = MTLTextureUsageUnknown;
                bool created_mtl4 = false;
                if (@available(macOS 26.0, *)) {
                    if (want_mtl4_fx) {
                        id<MTL4Compiler> compiler = device.GetMTL4FXCompiler();
                        if (compiler) {
                            id<MTL4FXSpatialScaler> s4 =
                                [desc newSpatialScalerWithDevice:mtl_device compiler:compiler];
                            if (s4) {
                                new_scaler = s4;
                                color_usage = s4.colorTextureUsage;
                                out_usage = s4.outputTextureUsage;
                                created_mtl4 = true;
                            }
                        }
                    }
                }
                if (!new_scaler) {
                    id<MTLFXSpatialScaler> s3 = [desc newSpatialScalerWithDevice:mtl_device];
                    if (s3) {
                        new_scaler = s3;
                        color_usage = s3.colorTextureUsage;
                        out_usage = s3.outputTextureUsage;
                    }
                }
                if (!new_scaler) {
                    LOG_WARNING(Render_Metal,
                                "MetalFX spatial scaler creation failed ({}x{} -> {}x{})", src_w,
                                src_h, dst_w, dst_h);
                    slot->failed = true;
                    return;
                }

                MTLTextureDescriptor* in_desc = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                 width:src_w
                                                height:src_h
                                             mipmapped:NO];
                in_desc.storageMode = MTLStorageModePrivate;
                in_desc.usage =
                    MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead | color_usage;
                id<MTLTexture> input_tex = [mtl_device newTextureWithDescriptor:in_desc];
                input_tex.label = @"MetalFXInput";

                MTLTextureDescriptor* out_desc = [MTLTextureDescriptor
                    texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                 width:dst_w
                                                height:dst_h
                                             mipmapped:NO];
                out_desc.storageMode = MTLStorageModePrivate;
                out_desc.usage = MTLTextureUsageShaderRead | out_usage;
                id<MTLTexture> output_tex = [mtl_device newTextureWithDescriptor:out_desc];
                output_tex.label = @"MetalFXOutput";

                if (!input_tex || !output_tex) {
                    LOG_WARNING(Render_Metal,
                                "MetalFX texture allocation failed ({}x{} -> {}x{})", src_w, src_h,
                                dst_w, dst_h);
                    slot->failed = true;
                    return;
                }

                slot->scaler = new_scaler;
                slot->is_mtl4 = created_mtl4;
                slot->input_texture = input_tex;
                slot->output_texture = output_tex;
                device.AddResidencyAllocation(input_tex);
                device.AddResidencyAllocation(output_tex);
            }

            if (slot->failed || !slot->scaler || !slot->input_texture || !slot->output_texture) {
                return;
            }

            MTLRenderPassDescriptor* norm_pass = [MTLRenderPassDescriptor renderPassDescriptor];
            norm_pass.colorAttachments[0].texture = slot->input_texture;
            norm_pass.colorAttachments[0].loadAction = MTLLoadActionDontCare;
            norm_pass.colorAttachments[0].storeAction = MTLStoreActionStore;

            const RenderPassKey norm_key{
                .color =
                    {
                        .texture = (__bridge void*)slot->input_texture,
                        .has_clear = false,
                    },
            };

            const bool push_debug =
                Settings::values.renderer_debug.GetValue() || device.IsCaptureInProgress();
            const auto norm_verts =
                has_override
                    ? BuildPreOrientedVertices(0.0f, 0.0f, static_cast<float>(src_w),
                                               static_cast<float>(src_h))
                    : BuildScreenVertices(screen_info.texcoords, 0.0f, 0.0f,
                                          static_cast<float>(src_w), static_cast<float>(src_h),
                                          orientation);
            PresentDrawInfo norm_uniforms{};
            norm_uniforms.modelview = MakeOrthographicMatrix(src_w, src_h, false);

            bool encoded_norm_mtl4 = false;
            if (@available(macOS 26.0, *)) {
                if (slot->is_mtl4 && scheduler.SupportsMetal4()) {
                    if (id<MTL4RenderCommandEncoder> enc4 =
                            scheduler.BeginMetal4RenderPass(norm_key, norm_pass, false)) {
                        if (push_debug) {
                            [enc4 pushDebugGroup:@"MetalFXNormalize"];
                        }
                        [enc4 setViewport:MTLViewport{0.0, 0.0, static_cast<double>(src_w),
                                                      static_cast<double>(src_h), 0.0, 1.0}];
                        [enc4 setScissorRect:MTLScissorRect{0, 0, src_w, src_h}];
                        [enc4 setRenderPipelineState:impl->normalize_pipeline];
                        id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                        id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                        [vt setAddress:scheduler.WriteMetal4InlineBytes(norm_verts.data(),
                                                                        sizeof(norm_verts))
                               atIndex:0];
                        [vt setAddress:scheduler.WriteMetal4InlineBytes(&norm_uniforms,
                                                                        sizeof(norm_uniforms))
                               atIndex:1];
                        [ft setTexture:display_tex.gpuResourceID atIndex:0];
                        [ft setSamplerState:impl->sampler_nearest.gpuResourceID atIndex:0];
                        [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                        [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                        [enc4 drawPrimitives:MTLPrimitiveTypeTriangleStrip
                                 vertexStart:0
                                 vertexCount:4];
                        if (push_debug) {
                            [enc4 popDebugGroup];
                        }
                        scheduler.EndEncoding();
                        encoded_norm_mtl4 = true;
                    }
                }
            }
            if (!encoded_norm_mtl4) {
                id<MTLRenderCommandEncoder> norm_enc =
                    scheduler.BeginRenderPass(norm_key, norm_pass, false);
                if (!norm_enc) {
                    return;
                }
                if (push_debug) {
                    [norm_enc pushDebugGroup:@"MetalFXNormalize"];
                }
                [norm_enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(src_w),
                                                  static_cast<double>(src_h), 0.0, 1.0}];
                [norm_enc setScissorRect:MTLScissorRect{0, 0, src_w, src_h}];
                [norm_enc setRenderPipelineState:impl->normalize_pipeline];
                [norm_enc setVertexBytes:norm_verts.data() length:sizeof(norm_verts) atIndex:0];
                [norm_enc setVertexBytes:&norm_uniforms length:sizeof(norm_uniforms) atIndex:1];
                [norm_enc setFragmentTexture:display_tex atIndex:0];
                [norm_enc setFragmentSamplerState:impl->sampler_nearest atIndex:0];
                [norm_enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                if (push_debug) {
                    [norm_enc popDebugGroup];
                }
                scheduler.EndEncoding();
            }

            if (@available(macOS 26.0, *)) {
                if (slot->is_mtl4 && scheduler.SupportsMetal4()) {
                    device.FlushResidencyChanges(scheduler.CompletedTick());
                    id<MTL4CommandBuffer> cmdbuf4 = scheduler.GetMetal4CommandBuffer();
                    if (!cmdbuf4) {
                        return;
                    }
                    id<MTL4FXSpatialScaler> typed_scaler =
                        static_cast<id<MTL4FXSpatialScaler>>(slot->scaler);
                    typed_scaler.colorTexture = slot->input_texture;
                    typed_scaler.inputContentWidth = src_w;
                    typed_scaler.inputContentHeight = src_h;
                    typed_scaler.outputTexture = slot->output_texture;
                    [typed_scaler encodeToCommandBuffer:cmdbuf4];
                } else {
                    id<MTLCommandBuffer> cmdbuf = scheduler.GetCommandBuffer();
                    if (!cmdbuf) {
                        return;
                    }
                    if (push_debug) {
                        [cmdbuf pushDebugGroup:@"MetalFXSpatialUpscale"];
                    }
                    id<MTLFXSpatialScaler> typed_scaler =
                        static_cast<id<MTLFXSpatialScaler>>(slot->scaler);
                    typed_scaler.colorTexture = slot->input_texture;
                    typed_scaler.inputContentWidth = src_w;
                    typed_scaler.inputContentHeight = src_h;
                    typed_scaler.outputTexture = slot->output_texture;
                    [typed_scaler encodeToCommandBuffer:cmdbuf];
                    if (push_debug) {
                        [cmdbuf popDebugGroup];
                    }
                }
            } else {
                id<MTLCommandBuffer> cmdbuf = scheduler.GetCommandBuffer();
                if (!cmdbuf) {
                    return;
                }
                if (push_debug) {
                    [cmdbuf pushDebugGroup:@"MetalFXSpatialUpscale"];
                }
                id<MTLFXSpatialScaler> typed_scaler =
                    static_cast<id<MTLFXSpatialScaler>>(slot->scaler);
                typed_scaler.colorTexture = slot->input_texture;
                typed_scaler.inputContentWidth = src_w;
                typed_scaler.inputContentHeight = src_h;
                typed_scaler.outputTexture = slot->output_texture;
                [typed_scaler encodeToCommandBuffer:cmdbuf];
                if (push_debug) {
                    [cmdbuf popDebugGroup];
                }
            }

            impl->current_upscales.push_back(ResolvedUpscale{
                .screen_id = screen_id,
                .dst_w = dst_w,
                .dst_h = dst_h,
                .orientation = orientation,
                .texture = slot->output_texture,
            });
        };

        const auto process_region = [&](const Common::Rectangle<u32>& rect, bool is_bottom,
                                        bool is_additional) {
            VisitScreenRegionDraws(
                layout, rect, is_bottom,
                [&](u32 screen_id_l, std::optional<u32> screen_id_r, float, float, float w, float h,
                    Layout::DisplayOrientation orientation, s32) {
                    upscale_screen(screen_id_l, w, h, orientation, is_additional);
                    if (screen_id_r.has_value()) {
                        upscale_screen(*screen_id_r, w, h, orientation, is_additional);
                    }
                });
        };

        if (layout.top_screen_enabled) {
            process_region(layout.top_screen, false, false);
        }
        if (layout.bottom_screen_enabled) {
            process_region(layout.bottom_screen, true, false);
        }
        if (layout.additional_screen_enabled) {
            process_region(layout.additional_screen, layout.additional_screen_is_bottom, true);
        }
    }
#else
    (void)layout;
    (void)target_tag;
#endif
}

void RendererMetal::RenderScreensToTexture(void* mtl_texture,
                                           const Layout::FramebufferLayout& layout, bool flipped,
                                           bool draw_cursor, u32 target_tag) {
    @autoreleasepool {
        id<MTLTexture> target = (__bridge id<MTLTexture>)mtl_texture;
        if (!target || !device.IsValid()) {
            return;
        }

        if (settings.bg_color_update_requested.exchange(false)) {
            // Color values read directly below.
        }
        if (settings.shader_update_requested.exchange(false)) {
            ReloadPipeline(layout.render_3d_mode);
        }

        PrepareUpscaledScreens(layout, target_tag);

        const u32 width = std::max(layout.width, 1u);
        const u32 height = std::max(layout.height, 1u);

        MTLRenderPassDescriptor* pass = [MTLRenderPassDescriptor renderPassDescriptor];
        pass.colorAttachments[0].texture = target;
        pass.colorAttachments[0].loadAction = MTLLoadActionClear;
        pass.colorAttachments[0].storeAction = MTLStoreActionStore;
        pass.colorAttachments[0].clearColor = MTLClearColorMake(
            Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
            Settings::values.bg_blue.GetValue(), 1.0);

        const RenderPassKey key{
            .color =
                {
                    .texture = mtl_texture,
                    .has_clear = true,
                },
        };

        impl->active_encoder = nil;
        impl->active_encoder_is_mtl4 = false;
        if (@available(macOS 26.0, *)) {
            if (scheduler.SupportsMetal4()) {
                impl->active_encoder = scheduler.BeginMetal4RenderPass(key, pass, false);
                impl->active_encoder_is_mtl4 = (impl->active_encoder != nil);
            }
        }
        if (!impl->active_encoder) {
            impl->active_encoder = scheduler.BeginRenderPass(key, pass, false);
            impl->active_encoder_is_mtl4 = false;
        }
        if (!impl->active_encoder) {
            impl->current_upscales.clear();
            return;
        }

        const bool push_debug =
            Settings::values.renderer_debug.GetValue() || device.IsCaptureInProgress();
        if (push_debug) {
            [impl->active_encoder pushDebugGroup:@"MetalPresentScreens"];
        }

        [impl->active_encoder setViewport:MTLViewport{0.0, 0.0, static_cast<double>(width),
                                                      static_cast<double>(height), 0.0, 1.0}];
        [impl->active_encoder setScissorRect:MTLScissorRect{0, 0, width, height}];

        draw_info.modelview = MakeOrthographicMatrix(width, height, flipped);
        draw_info.layer = 0;

        ApplySecondLayerOpacity(1.0f);

        if (!Settings::values.swap_screen.GetValue()) {
            DrawTopScreen(layout, layout.top_screen);
            draw_info.layer = 0;
            if (layout.bottom_opacity < 1.0f) {
                ApplySecondLayerOpacity(layout.bottom_opacity);
            }
            DrawBottomScreen(layout, layout.bottom_screen);
        } else {
            DrawBottomScreen(layout, layout.bottom_screen);
            draw_info.layer = 0;
            if (layout.top_opacity < 1.0f) {
                ApplySecondLayerOpacity(layout.top_opacity);
            }
            DrawTopScreen(layout, layout.top_screen);
        }

        if (layout.additional_screen_enabled) {
            if (!layout.additional_screen_is_bottom) {
                DrawTopScreen(layout, layout.additional_screen);
            } else {
                DrawBottomScreen(layout, layout.additional_screen);
            }
        }

        if (draw_cursor) {
            DrawCursor(layout);
        }

        if (push_debug) {
            [impl->active_encoder popDebugGroup];
        }
        impl->active_encoder = nil;
        impl->active_encoder_is_mtl4 = false;
        scheduler.EndEncoding();
        impl->current_upscales.clear();
    }
}

void RendererMetal::DrawScreens(PresentFrame* frame, const Layout::FramebufferLayout& layout,
                                bool flipped, u32 target_tag) {
    if (!frame || !frame->GetTexture()) {
        return;
    }
    RenderScreensToTexture((__bridge void*)frame->GetTexture(), layout, flipped, true, target_tag);
}

void RendererMetal::RenderToWindow(PresentWindow& present_window,
                                   const Layout::FramebufferLayout& layout, bool flipped,
                                   u32 target_tag, double min_duration_override) {
    const u32 width = std::max(layout.width, 1u);
    const u32 height = std::max(layout.height, 1u);
    PresentFrame* frame = present_window.GetRenderFrame(width, height);
    if (!frame) {
        return;
    }

    DrawScreens(frame, layout, flipped, target_tag);

    scheduler.Flush(false, true);
    frame->ready_event_value = scheduler.LatestSignalEventValue();
    present_window.Present(frame, min_duration_override);
}

void RendererMetal::RenderScreenshot() {
    if (!settings.screenshot_requested.exchange(false)) {
        return;
    }

    @autoreleasepool {
        const Layout::FramebufferLayout layout{settings.screenshot_framebuffer_layout};
        const u32 width = std::max(layout.width, 1u);
        const u32 height = std::max(layout.height, 1u);
        const u64 byte_size = static_cast<u64>(width) * height * 4;

        if (!device.IsValid() || !settings.screenshot_bits) {
            if (settings.screenshot_complete_callback) {
                settings.screenshot_complete_callback(false);
            }
            return;
        }

        MTLTextureDescriptor* desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                                               width:width
                                                              height:height
                                                           mipmapped:NO];
        desc.storageMode = MTLStorageModePrivate;
        desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> target = [device.GetDevice() newTextureWithDescriptor:desc];
        target.label = @"MetalScreenshotTarget";
        device.AddResidencyAllocation(target);

        if (!impl->screenshot_readback_buffer || impl->screenshot_readback_size < byte_size) {
            if (impl->screenshot_readback_buffer != nil) {
                device.RemoveResidencyAllocation(impl->screenshot_readback_buffer);
            }
            impl->screenshot_readback_buffer =
                [device.GetDevice() newBufferWithLength:byte_size
                                                options:MTLResourceStorageModeShared];
            impl->screenshot_readback_buffer.label = @"MetalScreenshotReadback";
            device.AddResidencyAllocation(impl->screenshot_readback_buffer);
            impl->screenshot_readback_size = byte_size;
        }

        RenderScreensToTexture((__bridge void*)target, layout, false, false, 2);

        if (id blit = AcquireBlitEncoder(scheduler)) {
            [blit copyFromTexture:target
                             sourceSlice:0
                             sourceLevel:0
                            sourceOrigin:MTLOriginMake(0, 0, 0)
                              sourceSize:MTLSizeMake(width, height, 1)
                                toBuffer:impl->screenshot_readback_buffer
                       destinationOffset:0
                  destinationBytesPerRow:width * 4
                destinationBytesPerImage:byte_size];
        }

        scheduler.Finish();
        device.RemoveResidencyAllocation(target, 0);
        ReleaseMetalFXSlots(2);
        std::memcpy(settings.screenshot_bits, [impl->screenshot_readback_buffer contents],
                    byte_size);
    }

    if (settings.screenshot_complete_callback) {
        // Metal textures are top-down (matching QImage::Format_RGB32), so invert_y = false.
        settings.screenshot_complete_callback(false);
    }
}

void RendererMetal::SwapBuffers() {
    @autoreleasepool {
        system.perf_stats->StartSwap();

        PrepareRenderTarget();
        RenderScreenshot();

        const bool fi_requested = Settings::values.enable_metalfx_frame_interpolation.GetValue();
        const DepthEnhancerConfig enhance_cfg = DepthEnhancerConfig::FromSettings();
        const bool enhance_requested = enhance_cfg.HasAnyActiveEffect();
        const Layout::FramebufferLayout& layout = render_window.GetFramebufferLayout();
        const bool is_separate_windows =
            Settings::values.layout_option.GetValue() == Settings::LayoutOption::SeparateWindows;
        const bool is_stereo = layout.render_3d_mode != Settings::StereoRenderOption::Off;
        const u32 top_screen_id =
            std::min<u32>(static_cast<u32>(Settings::values.mono_render_option.GetValue()), 1u);
        const bool fi_eligible = fi_requested && !is_separate_windows && !is_stereo &&
                                 layout.top_screen_enabled && impl->normalize_pipeline != nil &&
                                 screen_infos[top_screen_id].impl->display_texture != nil;
        const bool enhance_eligible = enhance_requested && !is_separate_windows && !is_stereo &&
                                      layout.top_screen_enabled &&
                                      impl->normalize_pipeline != nil &&
                                      screen_infos[top_screen_id].impl->display_texture != nil &&
                                      screen_infos[top_screen_id].impl->depth_texture != nil;

        if (!fi_requested && impl->frame_interpolator) {
            impl->frame_interpolator->ReleaseResources(scheduler.CurrentTick());
            impl->frame_interpolator.reset();
            rasterizer.ReleaseMotionVectorResources(scheduler.CurrentTick());
            impl->has_last_game_frame_time = false;
            impl->has_smoothed_fi_dt = false;
            impl->last_fi_dup_count = 0;
            impl->last_fi_mv_frame_id = 0;
        } else if (fi_requested && !impl->frame_interpolator) {
            impl->frame_interpolator = std::make_unique<FrameInterpolator>(device);
            impl->last_fi_dup_count = 0;
            impl->last_fi_mv_frame_id = 0;
        }

        if (!enhance_requested && impl->depth_enhancer) {
            impl->depth_enhancer->ReleaseResources(scheduler.CurrentTick());
            impl->depth_enhancer.reset();
        } else if (enhance_requested && !impl->depth_enhancer) {
            impl->depth_enhancer = std::make_unique<DepthEnhancer>(device);
        }

        const bool fi_active =
            fi_eligible && impl->frame_interpolator && impl->frame_interpolator->IsSupported();
        const bool enhance_active =
            enhance_eligible && impl->depth_enhancer && impl->depth_enhancer->IsSupported();
        const bool is_new_game_frame = Core::PerfStats::game_frames_updated || first_frame;
        const u64 current_draws = rasterizer.GetTotalDraws();
        const u64 draws_delta = current_draws - impl->last_swap_draws;
        impl->last_swap_draws = current_draws;
        ++impl->total_swaps;
        if (draws_delta > 0) {
            ++impl->unique_draw_swaps;
            impl->min_nonzero_draws = std::min(impl->min_nonzero_draws, draws_delta);
            impl->max_draws_per_swap = std::max(impl->max_draws_per_swap, draws_delta);
            ++impl->fps_window_unique_frames;
        } else {
            ++impl->zero_draw_swaps;
        }

        const bool fi_should_skip_dup = fi_active && !first_frame && (draws_delta == 0);
        if (fi_should_skip_dup) {
            ++impl->fi_zero_draw_skips;
        }
        const bool skip_dup =
            Settings::values.use_skip_duplicate_frames.GetValue() || fi_active;
        const bool present_to_screen = (!skip_dup || is_new_game_frame) && !fi_should_skip_dup;

        if (present_to_screen) {
            id<MTLTexture> mid_top_tex = nil;
            id<MTLTexture> enhanced_top_tex = nil;
            double pair_min_duration = -1.0;

            auto normalize_top_into = [&](id<MTLTexture> target, u32 src_w, u32 src_h,
                                          id<MTLTexture> top_tex,
                                          const Common::Rectangle<f32>& tc,
                                          Layout::DisplayOrientation top_orient) -> bool {
                MTLRenderPassDescriptor* np = [MTLRenderPassDescriptor renderPassDescriptor];
                np.colorAttachments[0].texture = target;
                np.colorAttachments[0].loadAction = MTLLoadActionDontCare;
                np.colorAttachments[0].storeAction = MTLStoreActionStore;
                const RenderPassKey nk{
                    .color = {.texture = (__bridge void*)target, .has_clear = false},
                };
                const auto nv = BuildScreenVertices(tc, 0.0f, 0.0f, static_cast<float>(src_w),
                                                    static_cast<float>(src_h), top_orient);
                PresentDrawInfo nu{};
                nu.modelview = MakeOrthographicMatrix(src_w, src_h, false);
                if (@available(macOS 26.0, *)) {
                    if (scheduler.SupportsMetal4()) {
                        if (id<MTL4RenderCommandEncoder> enc4 =
                                scheduler.BeginMetal4RenderPass(nk, np, false)) {
                            [enc4 setViewport:MTLViewport{0.0, 0.0, static_cast<double>(src_w),
                                                          static_cast<double>(src_h), 0.0, 1.0}];
                            [enc4 setScissorRect:MTLScissorRect{0, 0, src_w, src_h}];
                            [enc4 setRenderPipelineState:impl->normalize_pipeline];
                            id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                            id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                            [vt setAddress:scheduler.WriteMetal4InlineBytes(nv.data(), sizeof(nv))
                                   atIndex:0];
                            [vt setAddress:scheduler.WriteMetal4InlineBytes(&nu, sizeof(nu))
                                   atIndex:1];
                            [ft setTexture:top_tex.gpuResourceID atIndex:0];
                            [ft setSamplerState:impl->sampler_nearest.gpuResourceID atIndex:0];
                            [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                            [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                            [enc4 drawPrimitives:MTLPrimitiveTypeTriangleStrip
                                     vertexStart:0
                                     vertexCount:4];
                            scheduler.EndEncoding();
                            return true;
                        }
                    }
                }
                if (id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(nk, np, false)) {
                    [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(src_w),
                                                 static_cast<double>(src_h), 0.0, 1.0}];
                    [enc setScissorRect:MTLScissorRect{0, 0, src_w, src_h}];
                    [enc setRenderPipelineState:impl->normalize_pipeline];
                    [enc setVertexBytes:nv.data() length:sizeof(nv) atIndex:0];
                    [enc setVertexBytes:&nu length:sizeof(nu) atIndex:1];
                    [enc setFragmentTexture:top_tex atIndex:0];
                    [enc setFragmentSamplerState:impl->sampler_nearest atIndex:0];
                    [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                    scheduler.EndEncoding();
                    return true;
                }
                return false;
            };

            auto maybe_capture_top = [&](id<MTLTexture> mid_tex, id<MTLTexture> curr_tex,
                                         u32 src_w, u32 src_h) {
                PendingTopFrameCapture req{};
                {
                    std::lock_guard lock{g_top_capture_mutex};
                    if (g_top_capture.active &&
                        (!g_top_capture.capture_mid || mid_tex != nil)) {
                        req = std::move(g_top_capture);
                        g_top_capture = PendingTopFrameCapture{};
                    }
                }
                if (!req.active) {
                    return;
                }
                const NSUInteger bpr = static_cast<NSUInteger>(src_w) * 4u;
                const NSUInteger img_bytes = bpr * static_cast<NSUInteger>(src_h);
                const NSUInteger total_bytes =
                    img_bytes * ((req.capture_mid && req.capture_curr) ? 2u : 1u);
                if (!impl->screenshot_readback_buffer ||
                    impl->screenshot_readback_size < total_bytes) {
                    if (impl->screenshot_readback_buffer != nil) {
                        device.RemoveResidencyAllocation(impl->screenshot_readback_buffer);
                    }
                    impl->screenshot_readback_buffer =
                        [device.GetDevice() newBufferWithLength:total_bytes
                                                        options:MTLResourceStorageModeShared];
                    impl->screenshot_readback_buffer.label = @"MetalScreenshotReadback";
                    device.AddResidencyAllocation(impl->screenshot_readback_buffer);
                    impl->screenshot_readback_size = total_bytes;
                    device.FlushResidencyChanges(scheduler.CompletedTick());
                }
                if (impl->screenshot_readback_buffer == nil) {
                    return;
                }
                const NSUInteger mid_off = 0;
                const NSUInteger curr_off = req.capture_mid ? img_bytes : 0;
                bool copied = false;
                auto encode_copies = [&](id be) {
                    if (req.capture_mid && mid_tex != nil) {
                        [be copyFromTexture:mid_tex
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(src_w, src_h, 1)
                                    toBuffer:impl->screenshot_readback_buffer
                           destinationOffset:mid_off
                      destinationBytesPerRow:bpr
                    destinationBytesPerImage:img_bytes];
                    }
                    if (req.capture_curr && curr_tex != nil) {
                        [be copyFromTexture:curr_tex
                                 sourceSlice:0
                                 sourceLevel:0
                                sourceOrigin:MTLOriginMake(0, 0, 0)
                                  sourceSize:MTLSizeMake(src_w, src_h, 1)
                                    toBuffer:impl->screenshot_readback_buffer
                           destinationOffset:curr_off
                      destinationBytesPerRow:bpr
                    destinationBytesPerImage:img_bytes];
                    }
                };
                if (@available(macOS 26.0, *)) {
                    if (scheduler.SupportsMetal4()) {
                        if (id<MTL4ComputeCommandEncoder> be4 = scheduler.GetMetal4BlitEncoder()) {
                            encode_copies(be4);
                            scheduler.EndEncoding();
                            copied = true;
                        }
                    }
                }
                if (!copied) {
                    if (id<MTLBlitCommandEncoder> be3 = scheduler.GetBlitEncoder()) {
                        encode_copies(be3);
                        scheduler.EndEncoding();
                        copied = true;
                    }
                }
                if (copied) {
                    scheduler.Finish();
                    const u8* base =
                        static_cast<const u8*>([impl->screenshot_readback_buffer contents]);
                    if (req.capture_mid && req.mid_cb && mid_tex != nil) {
                        req.mid_cb(base + mid_off, src_w, src_h);
                    }
                    if (req.capture_curr && req.curr_cb && curr_tex != nil) {
                        req.curr_cb(base + curr_off, src_w, src_h);
                    }
                }
            };

            if (fi_active && is_new_game_frame) {
                const auto now = std::chrono::steady_clock::now();
                float dt_s = 1.0f / 30.0f;
                if (impl->has_last_game_frame_time) {
                    dt_s = static_cast<float>(
                        std::chrono::duration<double>(now - impl->last_game_frame_time).count());
                }
                impl->last_game_frame_time = now;
                impl->has_last_game_frame_time = true;

                const float display_hz = main_present_window.GetRefreshRateHz();
                const bool worth_interpolating = (dt_s >= 0.022f) || (display_hz >= 100.0f);
                if (!worth_interpolating || dt_s > 0.25f) {
                    impl->frame_interpolator->Reset();
                    impl->has_smoothed_fi_dt = false;
                } else {
                    if (!impl->has_smoothed_fi_dt || std::abs(dt_s - impl->smoothed_fi_dt_s) > 0.010f) {
                        impl->smoothed_fi_dt_s = dt_s;
                        impl->has_smoothed_fi_dt = true;
                    } else {
                        impl->smoothed_fi_dt_s = impl->smoothed_fi_dt_s * 0.90f + dt_s * 0.10f;
                    }
                    const ScreenInfo& top_info = screen_infos[top_screen_id];
                    id<MTLTexture> top_tex = top_info.impl->display_texture;
                    const Layout::DisplayOrientation top_orient =
                        layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                          : Layout::DisplayOrientation::Portrait;
                    const auto [src_w, src_h] =
                        ComputeNormalizedScreenSize(top_tex, top_info.texcoords, top_orient);
                    id<MTLTexture> curr_norm =
                        impl->frame_interpolator->AcquireCurrentColorTarget(scheduler, src_w, src_h);
                    if (curr_norm != nil) {
                        const bool norm_ok = normalize_top_into(
                            curr_norm, src_w, src_h, top_tex, top_info.texcoords, top_orient);
                        if (norm_ok) {
                            id<MTLTexture> curr_for_fi = curr_norm;
                            if (enhance_active) {
                                rasterizer.SetActiveTopDepthTexture(top_info.impl->depth_texture);
                                id<MTLTexture> sm_tex = nil;
                                ShadowMapParams sm_params{};
                                const bool want_sm =
                                    enhance_cfg.sun_shadows_enabled &&
                                    enhance_cfg.sun_shadow_strength > 0.001f &&
                                    enhance_cfg.shadow_mode == 1u;
                                if (want_sm) {
                                    sm_tex = rasterizer.GetShadowMapTexture(
                                        top_info.shadow_frame_id, sm_params);
                                    if (sm_tex == nil) {
                                        sm_params = rasterizer.BuildDefaultShadowMapParams(
                                            src_w, src_h, layout.is_rotated);
                                        u64 sm_fid = 0;
                                        sm_tex = rasterizer.RenderShadowMap(
                                            top_info.impl->depth_texture, sm_params, &sm_fid);
                                    }
                                }
                                DepthEnhancerConfig frame_enh_cfg = enhance_cfg;
                                if (sm_tex == nil) {
                                    float det_fov = 0.0f, det_k = 0.0f, det_n = 0.0f;
                                    if (rasterizer.GetDetectedProjection(det_fov, det_k, det_n)) {
                                        const char* fov_env = std::getenv("AZAHAR_METAL_ENHANCE_FOV");
                                        const char* fn_env = std::getenv("AZAHAR_METAL_ENHANCE_FAR_NEAR");
                                        if (!fov_env || fov_env[0] == '\0') {
                                            frame_enh_cfg.fov_deg = det_fov;
                                        }
                                        if (!fn_env || fn_env[0] == '\0') {
                                            frame_enh_cfg.far_near_ratio = det_k;
                                        }
                                    }
                                }
                                enhanced_top_tex = impl->depth_enhancer->Process(
                                    scheduler, curr_norm, src_w, src_h,
                                    top_info.impl->depth_texture, top_info.depth_texcoords,
                                    layout.is_rotated, frame_enh_cfg, sm_tex,
                                    sm_tex != nil ? &sm_params : nullptr);
                                if (want_sm) {
                                    float cz = 11.0f;
                                    float he = 19.0f;
                                    impl->depth_enhancer->GetSmoothedSceneBounds(cz, he);
                                    rasterizer.SetShadowSceneBounds(cz, he);
                                }
                                curr_for_fi = enhanced_top_tex;
                            }
                            bool mv_scene_cut = false;
                            id<MTLTexture> geo_mv_tex = nil;
                            if (top_info.impl->depth_texture != nil) {
                                if (!enhance_active) {
                                    rasterizer.SetActiveTopDepthTexture(
                                        top_info.impl->depth_texture);
                                }
                                u64 mv_fid = top_info.mv_frame_id;
                                if (mv_fid != 0) {
                                    geo_mv_tex = rasterizer.GetMotionVectorTexture(mv_fid);
                                    mv_scene_cut = top_info.mv_scene_cut;
                                }
                                if (geo_mv_tex == nil) {
                                    geo_mv_tex = rasterizer.RenderMotionVectors(
                                        top_info.impl->depth_texture, mv_scene_cut, &mv_fid);
                                }
                                if (mv_scene_cut && (mv_fid == 0 ||
                                                     mv_fid != impl->last_fi_mv_frame_id)) {
                                    impl->frame_interpolator->NotifySceneCut();
                                }
                                if (mv_fid != 0) {
                                    impl->last_fi_mv_frame_id = mv_fid;
                                }
                            }
                            mid_top_tex = impl->frame_interpolator->ProcessNormalizedFrame(
                                scheduler, curr_for_fi, src_w, src_h, dt_s,
                                top_info.impl->depth_texture, top_info.depth_texcoords,
                                layout.is_rotated, geo_mv_tex);
                            maybe_capture_top(mid_top_tex, curr_for_fi, src_w, src_h);
                            if (mid_top_tex != nil) {
                                // Snap the half-frame interval to an exact integer number of
                                // display refreshes (e.g. 4/240s = 16.667ms -> 60.00Hz) with a
                                // tight 0.5ms margin so wall-clock jitter never bounces between
                                // 3/240s (12.5ms), 4/240s (16.67ms), and 5/240s (20.83ms).
                                double target_half_s =
                                    static_cast<double>(impl->smoothed_fi_dt_s) * 0.5;
                                if (display_hz >= 50.0f) {
                                    const double refresh_s = 1.0 / static_cast<double>(display_hz);
                                    const double refreshes =
                                        std::max(1.0, std::round(target_half_s / refresh_s));
                                    target_half_s = refreshes * refresh_s;
                                }
                                pair_min_duration = std::clamp(target_half_s - 0.0005, 0.0, 0.030);
                                static bool logged_pacing = false;
                                if (!logged_pacing) {
                                    logged_pacing = true;
                                    LOG_INFO(Render_Metal,
                                             "MetalFX FI pacing active: display_hz={:.1f}, "
                                             "dt_ms={:.2f}, smoothed_dt_ms={:.2f}, "
                                             "target_half_ms={:.2f}, pair_min_dur_ms={:.2f}, "
                                             "top_tex={}x{} -> {}x{}, top_screen_id={}, "
                                             "is_rotated={}",
                                             display_hz, dt_s * 1000.0f,
                                             impl->smoothed_fi_dt_s * 1000.0f,
                                             target_half_s * 1000.0, pair_min_duration * 1000.0,
                                             [top_tex width], [top_tex height], src_w, src_h,
                                             top_screen_id, layout.is_rotated);
                                }
                            }
                        }
                    }
                }
            }

            if (enhance_active && enhanced_top_tex == nil) {
                const ScreenInfo& top_info = screen_infos[top_screen_id];
                id<MTLTexture> top_tex = top_info.impl->display_texture;
                const Layout::DisplayOrientation top_orient =
                    layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                      : Layout::DisplayOrientation::Portrait;
                const auto [src_w, src_h] =
                    ComputeNormalizedScreenSize(top_tex, top_info.texcoords, top_orient);
                id<MTLTexture> curr_target =
                    impl->depth_enhancer->AcquireColorTarget(scheduler, src_w, src_h);
                if (curr_target != nil &&
                    normalize_top_into(curr_target, src_w, src_h, top_tex, top_info.texcoords,
                                       top_orient)) {
                    rasterizer.SetActiveTopDepthTexture(top_info.impl->depth_texture);
                    id<MTLTexture> sm_tex = nil;
                    ShadowMapParams sm_params{};
                    const bool want_sm = enhance_cfg.sun_shadows_enabled &&
                                         enhance_cfg.sun_shadow_strength > 0.001f &&
                                         enhance_cfg.shadow_mode == 1u;
                    if (want_sm) {
                        sm_tex = rasterizer.GetShadowMapTexture(top_info.shadow_frame_id, sm_params);
                        if (sm_tex == nil) {
                            sm_params = rasterizer.BuildDefaultShadowMapParams(src_w, src_h,
                                                                               layout.is_rotated);
                            u64 sm_fid = 0;
                            sm_tex = rasterizer.RenderShadowMap(top_info.impl->depth_texture,
                                                                sm_params, &sm_fid);
                        }
                    }
                    DepthEnhancerConfig frame_enh_cfg = enhance_cfg;
                    if (sm_tex == nil) {
                        float det_fov = 0.0f, det_k = 0.0f, det_n = 0.0f;
                        if (rasterizer.GetDetectedProjection(det_fov, det_k, det_n)) {
                            const char* fov_env = std::getenv("AZAHAR_METAL_ENHANCE_FOV");
                            const char* fn_env = std::getenv("AZAHAR_METAL_ENHANCE_FAR_NEAR");
                            if (!fov_env || fov_env[0] == '\0') {
                                frame_enh_cfg.fov_deg = det_fov;
                            }
                            if (!fn_env || fn_env[0] == '\0') {
                                frame_enh_cfg.far_near_ratio = det_k;
                            }
                        }
                    }
                    enhanced_top_tex = impl->depth_enhancer->Process(
                        scheduler, curr_target, src_w, src_h, top_info.impl->depth_texture,
                        top_info.depth_texcoords, layout.is_rotated, frame_enh_cfg, sm_tex,
                        sm_tex != nil ? &sm_params : nullptr);
                    if (want_sm) {
                        float cz = 11.0f;
                        float he = 19.0f;
                        impl->depth_enhancer->GetSmoothedSceneBounds(cz, he);
                        rasterizer.SetShadowSceneBounds(cz, he);
                    }
                    maybe_capture_top(nil, enhanced_top_tex, src_w, src_h);
                }
            }

            const bool viz_only =
                mid_top_tex != nil && impl->frame_interpolator &&
                impl->frame_interpolator->IsVizActive();
            if (mid_top_tex != nil) {
                ++impl->fps_window_mid_frames;
                impl->override_top_texture = mid_top_tex;
                impl->override_top_screen_id = top_screen_id;
                RenderToWindow(main_present_window, layout, false, 0,
                               viz_only ? -1.0 : pair_min_duration);
                ++impl->fps_window_presented_frames;
                impl->override_top_texture = nil;
                impl->override_top_screen_id = ~0u;
            }
            if (!viz_only) {
                if (enhanced_top_tex != nil) {
                    impl->override_top_texture = enhanced_top_tex;
                    impl->override_top_screen_id = top_screen_id;
                }
                RenderToWindow(main_present_window, layout, false, 0, pair_min_duration);
                ++impl->fps_window_presented_frames;
                if (enhanced_top_tex != nil) {
                    impl->override_top_texture = nil;
                    impl->override_top_screen_id = ~0u;
                }
            }

#ifndef ANDROID
            if (is_separate_windows) {
                ASSERT(secondary_window);
                if (!secondary_present_window) {
                    secondary_present_window =
                        std::make_unique<PresentWindow>(device, *secondary_window, scheduler);
                }
                RenderToWindow(*secondary_present_window,
                               secondary_window->GetFramebufferLayout(), false, 1);
                secondary_window->PollEvents();
            } else {
                ReleaseMetalFXSlots(1);
            }
#endif
            Core::PerfStats::game_frames_updated = false;
            first_frame = false;
        } else {
            scheduler.Flush(false, false);
        }

        const auto fps_now = std::chrono::steady_clock::now();
        if (!impl->has_fps_window_start) {
            impl->fps_window_start = fps_now;
            impl->has_fps_window_start = true;
        } else {
            const double elapsed_s =
                std::chrono::duration<double>(fps_now - impl->fps_window_start).count();
            if (elapsed_s >= 0.5) {
                u64 unique_frames = impl->fps_window_unique_frames;
                if (impl->frame_interpolator) {
                    const u64 dup_now = impl->frame_interpolator->GetDetectedDupCount();
                    const u64 dup_delta =
                        dup_now >= impl->last_fi_dup_count ? (dup_now - impl->last_fi_dup_count) : 0;
                    impl->last_fi_dup_count = dup_now;
                    unique_frames = unique_frames > dup_delta ? (unique_frames - dup_delta) : 0;
                }
                Core::PerfStats::real_game_fps.store(
                    static_cast<double>(unique_frames) / elapsed_s,
                    std::memory_order_relaxed);
                Core::PerfStats::displayed_fps.store(
                    static_cast<double>(impl->fps_window_presented_frames) / elapsed_s,
                    std::memory_order_relaxed);
                Core::PerfStats::frame_interpolation_active.store(
                    fi_active && impl->fps_window_mid_frames > 0, std::memory_order_relaxed);
                impl->fps_window_unique_frames = 0;
                impl->fps_window_presented_frames = 0;
                impl->fps_window_mid_frames = 0;
                impl->fps_window_start = fps_now;
            }
        }
        system.perf_stats->EndSwap();
        rasterizer.TickFrame();
        device.EndFrameCaptureScope();
        device.BeginFrameCaptureScope();
        EndFrame();
    }
}

} // namespace Metal
