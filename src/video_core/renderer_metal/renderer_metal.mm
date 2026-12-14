// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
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
#include "video_core/renderer_metal/renderer_metal.h"

namespace Metal {

namespace {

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

} // namespace

struct ScreenInfo::Impl {
    id<MTLTexture> permanent_texture = nil;
    id<MTLTexture> fill_texture = nil;
    id<MTLTexture> display_texture = nil;
};

ScreenInfo::ScreenInfo() : impl{std::make_shared<Impl>()} {}

ScreenInfo::~ScreenInfo() = default;

void ScreenInfo::SetDisplayTexture(id<MTLTexture> tex) {
    if (impl) {
        impl->display_texture = tex;
    }
}

struct RendererMetal::Impl {
    std::array<id<MTLRenderPipelineState>, 3> present_pipelines{};
    id<MTLRenderPipelineState> cursor_pipeline = nil;
    id<MTLSamplerState> sampler_nearest = nil;
    id<MTLSamplerState> sampler_linear = nil;
    id<MTLRenderCommandEncoder> active_encoder = nil;
    id<MTLBuffer> screenshot_readback_buffer = nil;
    u64 screenshot_readback_size = 0;
    float current_blend_alpha = 1.0f;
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

        screen_info.impl->permanent_texture = [device.GetDevice() newTextureWithDescriptor:desc];
        screen_info.impl->permanent_texture.label = @"MetalScreenTexture";
        screen_info.impl->display_texture = screen_info.impl->permanent_texture;
        screen_info.width = safe_w;
        screen_info.height = safe_h;
        screen_info.format = format;
    }
}

void RendererMetal::ReloadPipeline(Settings::StereoRenderOption render_3d) {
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

        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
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
    for (u32 y = 0; y < height; ++y) {
        const u8* src_row = framebuffer_data + static_cast<std::size_t>(y) * framebuffer.stride;
        u8* dst_row = dest_ptr + static_cast<std::size_t>(y) * width * 4;
        for (u32 x = 0; x < width; ++x) {
            const u8* src = src_row + static_cast<std::size_t>(x) * bpp;
            Common::Vec4<u8> rgba;
            switch (framebuffer.color_format) {
            case Pica::PixelFormat::RGBA8:
                rgba = Common::Color::DecodeRGBA8(src);
                break;
            case Pica::PixelFormat::RGB8:
                rgba = Common::Color::DecodeRGB8(src);
                break;
            case Pica::PixelFormat::RGB565:
                rgba = Common::Color::DecodeRGB565(src);
                break;
            case Pica::PixelFormat::RGB5A1:
                rgba = Common::Color::DecodeRGB5A1(src);
                break;
            case Pica::PixelFormat::RGBA4:
                rgba = Common::Color::DecodeRGBA4(src);
                break;
            default:
                rgba = {0, 0, 0, 255};
                break;
            }
            std::memcpy(dst_row + static_cast<std::size_t>(x) * 4, rgba.AsArray(), 4);
        }
    }
    staging_buffer.Commit(upload_size);

    @autoreleasepool {
        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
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

        if (info.width != framebuffer.width || info.height != framebuffer.height ||
            info.format != framebuffer.color_format) {
            ConfigureScreenTexture(info, framebuffer.width, framebuffer.height,
                                   framebuffer.color_format);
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
    if (!impl->active_encoder || !impl->present_pipelines[current_pipeline_index]) {
        return;
    }

    const ScreenInfo& screen_info = screen_infos[screen_id];
    const auto vertices =
        BuildScreenVertices(screen_info.texcoords, x, y, w, h, orientation);
    if (orientation == Layout::DisplayOrientation::Portrait ||
        orientation == Layout::DisplayOrientation::PortraitFlipped) {
        std::swap(h, w);
    }

    const u64 size = sizeof(ScreenRectVertex) * vertices.size();
    auto [data, offset, _] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices.data(), size);
    vertex_buffer.Commit(size);

    const u32 scale_factor = GetResolutionScaleFactor();
    draw_info.i_resolution =
        Common::MakeVec(static_cast<f32>(screen_info.width * scale_factor),
                        static_cast<f32>(screen_info.height * scale_factor),
                        1.0f / static_cast<f32>(std::max(screen_info.width * scale_factor, 1u)),
                        1.0f / static_cast<f32>(std::max(screen_info.height * scale_factor, 1u)));
    draw_info.o_resolution = Common::MakeVec(h, w, 1.0f / h, 1.0f / w);
    draw_info.screen_id_l = static_cast<s32>(screen_id);

    id<MTLSamplerState> sampler =
        Settings::values.filter_mode.GetValue() ? impl->sampler_linear : impl->sampler_nearest;

    [impl->active_encoder setRenderPipelineState:impl->present_pipelines[current_pipeline_index]];
    [impl->active_encoder setBlendColorRed:0.0f
                                      green:0.0f
                                       blue:0.0f
                                      alpha:impl->current_blend_alpha];
    [impl->active_encoder setVertexBuffer:vertex_buffer.GetBuffer() offset:offset atIndex:0];
    [impl->active_encoder setVertexBytes:&draw_info length:sizeof(draw_info) atIndex:1];
    [impl->active_encoder setFragmentBytes:&draw_info length:sizeof(draw_info) atIndex:1];
    [impl->active_encoder setFragmentTexture:screen_info.impl->display_texture atIndex:0];
    [impl->active_encoder setFragmentSamplerState:sampler atIndex:0];
    [impl->active_encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
}

void RendererMetal::DrawSingleScreenStereo(u32 screen_id_l, u32 screen_id_r, float x, float y,
                                           float w, float h,
                                           Layout::DisplayOrientation orientation) {
    if (!impl->active_encoder || !impl->present_pipelines[current_pipeline_index]) {
        return;
    }

    const ScreenInfo& screen_info_l = screen_infos[screen_id_l];
    const ScreenInfo& screen_info_r = screen_infos[screen_id_r];
    const auto vertices =
        BuildScreenVertices(screen_info_l.texcoords, x, y, w, h, orientation);
    if (orientation == Layout::DisplayOrientation::Portrait ||
        orientation == Layout::DisplayOrientation::PortraitFlipped) {
        std::swap(h, w);
    }

    const u64 size = sizeof(ScreenRectVertex) * vertices.size();
    auto [data, offset, _] = vertex_buffer.Map(size, 16);
    std::memcpy(data, vertices.data(), size);
    vertex_buffer.Commit(size);

    const u32 scale_factor = GetResolutionScaleFactor();
    draw_info.i_resolution =
        Common::MakeVec(static_cast<f32>(screen_info_l.width * scale_factor),
                        static_cast<f32>(screen_info_l.height * scale_factor),
                        1.0f / static_cast<f32>(std::max(screen_info_l.width * scale_factor, 1u)),
                        1.0f / static_cast<f32>(std::max(screen_info_l.height * scale_factor, 1u)));
    draw_info.o_resolution = Common::MakeVec(h, w, 1.0f / h, 1.0f / w);
    draw_info.screen_id_l = static_cast<s32>(screen_id_l);
    draw_info.screen_id_r = static_cast<s32>(screen_id_r);

    id<MTLSamplerState> sampler =
        Settings::values.filter_mode.GetValue() ? impl->sampler_linear : impl->sampler_nearest;

    [impl->active_encoder setRenderPipelineState:impl->present_pipelines[current_pipeline_index]];
    [impl->active_encoder setBlendColorRed:0.0f
                                      green:0.0f
                                       blue:0.0f
                                      alpha:impl->current_blend_alpha];
    [impl->active_encoder setVertexBuffer:vertex_buffer.GetBuffer() offset:offset atIndex:0];
    [impl->active_encoder setVertexBytes:&draw_info length:sizeof(draw_info) atIndex:1];
    [impl->active_encoder setFragmentBytes:&draw_info length:sizeof(draw_info) atIndex:1];
    [impl->active_encoder setFragmentTexture:screen_info_l.impl->display_texture atIndex:0];
    [impl->active_encoder setFragmentTexture:screen_info_r.impl->display_texture atIndex:1];
    [impl->active_encoder setFragmentSamplerState:sampler atIndex:0];
    [impl->active_encoder drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
}

void RendererMetal::DrawTopScreen(const Layout::FramebufferLayout& layout,
                                  const Common::Rectangle<u32>& top_screen) {
    if (!layout.top_screen_enabled) {
        return;
    }

    const u32 leftside = Settings::values.swap_eyes_3d.GetValue() ? 1 : 0;
    const u32 rightside = Settings::values.swap_eyes_3d.GetValue() ? 0 : 1;
    const float top_screen_left = static_cast<float>(top_screen.left);
    const float top_screen_top = static_cast<float>(top_screen.top);
    const float top_screen_width = static_cast<float>(top_screen.GetWidth());
    const float top_screen_height = static_cast<float>(top_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;
    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        const u32 eye = static_cast<u32>(Settings::values.mono_render_option.GetValue());
        DrawSingleScreen(eye, top_screen_left, top_screen_top, top_screen_width, top_screen_height,
                         orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        DrawSingleScreen(leftside, top_screen_left / 2.f, top_screen_top, top_screen_width / 2.f,
                         top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(rightside,
                         static_cast<float>((top_screen_left / 2.f) + (layout.width / 2.f)),
                         top_screen_top, top_screen_width / 2.f, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(leftside, top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(rightside, top_screen_left + static_cast<float>(layout.width) / 2.f,
                         top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(leftside, top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            rightside,
            static_cast<float>(layout.cardboard.top_screen_right_eye + (layout.width / 2)),
            top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreenStereo(leftside, rightside, top_screen_left, top_screen_top,
                               top_screen_width, top_screen_height, orientation);
        break;
    }
    }
}

void RendererMetal::DrawBottomScreen(const Layout::FramebufferLayout& layout,
                                     const Common::Rectangle<u32>& bottom_screen) {
    if (!layout.bottom_screen_enabled) {
        return;
    }

    const float bottom_screen_left = static_cast<float>(bottom_screen.left);
    const float bottom_screen_top = static_cast<float>(bottom_screen.top);
    const float bottom_screen_width = static_cast<float>(bottom_screen.GetWidth());
    const float bottom_screen_height = static_cast<float>(bottom_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;

    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        DrawSingleScreen(2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                         bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        DrawSingleScreen(2, bottom_screen_left / 2.f, bottom_screen_top, bottom_screen_width / 2.f,
                         bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            2, static_cast<float>((bottom_screen_left / 2.f) + (layout.width / 2.f)),
            bottom_screen_top, bottom_screen_width / 2.f, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                         bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(2, bottom_screen_left + static_cast<float>(layout.width) / 2.f,
                         bottom_screen_top, bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                         bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            2, static_cast<float>(layout.cardboard.bottom_screen_right_eye + (layout.width / 2)),
            bottom_screen_top, bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreenStereo(2, 2, bottom_screen_left, bottom_screen_top, bottom_screen_width,
                               bottom_screen_height, orientation);
        break;
    }
    }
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

    [impl->active_encoder setRenderPipelineState:impl->cursor_pipeline];
    [impl->active_encoder setVertexBuffer:vertex_buffer.GetBuffer() offset:offset atIndex:0];
    [impl->active_encoder drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:12];
}

void RendererMetal::RenderScreensToTexture(void* mtl_texture,
                                           const Layout::FramebufferLayout& layout, bool flipped,
                                           bool draw_cursor) {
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

        impl->active_encoder = scheduler.BeginRenderPass(key, pass, false);
        if (!impl->active_encoder) {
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
        scheduler.EndEncoding();
    }
}

void RendererMetal::DrawScreens(PresentFrame* frame, const Layout::FramebufferLayout& layout,
                                bool flipped) {
    if (!frame || !frame->GetTexture()) {
        return;
    }
    RenderScreensToTexture((__bridge void*)frame->GetTexture(), layout, flipped, true);
}

void RendererMetal::RenderToWindow(PresentWindow& present_window,
                                   const Layout::FramebufferLayout& layout, bool flipped) {
    const u32 width = std::max(layout.width, 1u);
    const u32 height = std::max(layout.height, 1u);
    PresentFrame* frame = present_window.GetRenderFrame(width, height);
    if (!frame) {
        return;
    }

    DrawScreens(frame, layout, flipped);

    scheduler.Flush(false, true);
    frame->ready_event_value = scheduler.LatestSignalEventValue();
    present_window.Present(frame);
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

        if (!impl->screenshot_readback_buffer || impl->screenshot_readback_size < byte_size) {
            impl->screenshot_readback_buffer =
                [device.GetDevice() newBufferWithLength:byte_size
                                                options:MTLResourceStorageModeShared];
            impl->screenshot_readback_buffer.label = @"MetalScreenshotReadback";
            impl->screenshot_readback_size = byte_size;
        }

        RenderScreensToTexture((__bridge void*)target, layout, false, false);

        if (id<MTLBlitCommandEncoder> blit = scheduler.GetBlitEncoder()) {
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

        const bool present_to_screen = !Settings::values.use_skip_duplicate_frames.GetValue() ||
                                       Core::PerfStats::game_frames_updated || first_frame;

        if (present_to_screen) {
            const Layout::FramebufferLayout& layout = render_window.GetFramebufferLayout();
            RenderToWindow(main_present_window, layout, false);

#ifndef ANDROID
            if (Settings::values.layout_option.GetValue() ==
                Settings::LayoutOption::SeparateWindows) {
                ASSERT(secondary_window);
                if (!secondary_present_window) {
                    secondary_present_window =
                        std::make_unique<PresentWindow>(device, *secondary_window, scheduler);
                }
                RenderToWindow(*secondary_present_window,
                               secondary_window->GetFramebufferLayout(), false);
                secondary_window->PollEvents();
            }
#endif
            Core::PerfStats::game_frames_updated = false;
            first_frame = false;
        } else {
            scheduler.Flush(false, false);
        }

        system.perf_stats->EndSwap();
        rasterizer.TickFrame();
        device.EndFrameCaptureScope();
        device.BeginFrameCaptureScope();
        EndFrame();
    }
}

} // namespace Metal
