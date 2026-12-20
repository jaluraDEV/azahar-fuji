// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#ifdef ENABLE_METALFX
#import <MetalFX/MetalFX.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <string>
#include <fmt/format.h>
#include "common/logging/log.h"
#include "video_core/host_shaders/metal_optical_flow_metal.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_frame_interpolator.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {
namespace {

constexpr std::size_t kPyramidLevels = 4;

struct FlowLevelParams {
    u32 width = 0;
    u32 height = 0;
    u32 prev_width = 0;
    u32 prev_height = 0;
    u32 subpixel = 0;
    u32 pad0 = 0;
    u32 pad1 = 0;
    u32 pad2 = 0;
};

struct UpsampleParams {
    u32 full_w = 0;
    u32 full_h = 0;
    u32 flow_w = 0;
    u32 flow_h = 0;
    float mv_scale = 2.0f;
    float edge_sharpness = 24.0f;
    u32 pad0 = 0;
    u32 pad1 = 0;
};

struct SceneCutState {
    u32 cut_flag = 0;
    float mean_diff = 0.0f;
    u32 is_dup = 0;
    float frac_changed = 0.0f;
    float mid_vs_curr = 0.0f;
    float mid_vs_prev = 0.0f;
    float mean_abs_mv = 0.0f;
    float max_diff = 0.0f;
};

constexpr std::size_t kCutRingSize = 4;

MTLSize MakeThreadgroup2D() {
    return MTLSizeMake(16, 16, 1);
}

MTLSize MakeGrid2D(u32 w, u32 h) {
    return MTLSizeMake((std::max(w, 1u) + 15u) / 16u, (std::max(h, 1u) + 15u) / 16u, 1);
}

} // namespace

struct FrameInterpolator::Impl {
    bool pipelines_ready = false;
    bool failed = false;
    bool is_mtl4 = false;
    bool last_is_mtl4 = false;

    u32 width = 0;
    u32 height = 0;
    std::array<u32, kPyramidLevels> level_w{};
    std::array<u32, kPyramidLevels> level_h{};

    id<MTLComputePipelineState> pso_luma0 = nil;
    id<MTLComputePipelineState> pso_downsample = nil;
    id<MTLComputePipelineState> pso_scene_diff = nil;
    id<MTLComputePipelineState> pso_search_coarse = nil;
    id<MTLComputePipelineState> pso_search_refine = nil;
    id<MTLComputePipelineState> pso_median = nil;
    id<MTLComputePipelineState> pso_upsample = nil;
    id<MTLComputePipelineState> pso_select_out = nil;
    id<MTLComputePipelineState> pso_probe = nil;
    id<MTLRenderPipelineState> pso_depth_norm = nil;
    id<MTLDepthStencilState> dss_depth_norm = nil;

    id interpolator = nil;
    std::array<id<MTLTexture>, 2> color_slots{{nil, nil}};
    std::array<std::array<id<MTLTexture>, kPyramidLevels>, 2> luma_pyramids{};
    std::array<id<MTLTexture>, kPyramidLevels> flow_levels{};
    id<MTLTexture> flow_median_l0 = nil;
    id<MTLTexture> motion_texture = nil;
    id<MTLTexture> depth_texture = nil;
    id<MTLTexture> output_texture = nil;
    std::array<id<MTLBuffer>, kCutRingSize> cut_buffers{};
    std::array<u64, kCutRingSize> cut_ticks{};
    std::size_t cut_ring_idx = 0;

    u32 prev_slot = 0;
    u32 curr_slot = 1;
    bool has_prev_frame = false;
    bool history_warmed = false;
    bool depth_initialized = false;

    u64 frames_generated = 0;
    u64 frames_skipped = 0;
    u64 dup_frames = 0;
    u64 cut_frames = 0;
    u64 real_depth_frames = 0;
    u64 sampled_diffs = 0;
    double sum_diff = 0.0;
    double sum_frac_changed = 0.0;
    double sum_mid_curr = 0.0;
    double sum_mid_prev = 0.0;
    double sum_abs_mv = 0.0;
    float min_diff = 1.0f;
    float max_diff = 0.0f;
    std::array<u64, 6> diff_hist{}; // ==0, <0.0005, <0.002, <0.005, <0.02, >=0.02
    std::array<float, 16> recent_diffs{};
    std::size_t recent_diff_count = 0;
    std::size_t recent_diff_idx = 0;
    double total_cpu_encode_ms = 0.0;

    bool EnsurePipelines(const Device& device) {
        if (pipelines_ready) {
            return true;
        }
        if (failed || !device.IsValid()) {
            return false;
        }
        @autoreleasepool {
            id<MTLLibrary> lib =
                device.CompileShaderLibrary(HostShaders::METAL_OPTICAL_FLOW_METAL,
                                            "metal_optical_flow");
            if (!lib) {
                LOG_WARNING(Render_Metal, "Failed to compile metal_optical_flow library");
                failed = true;
                return false;
            }
            id<MTLDevice> mtl_dev = device.GetDevice();
            auto make_pso = [&](NSString* name) -> id<MTLComputePipelineState> {
                id<MTLFunction> fn = [lib newFunctionWithName:name];
                if (!fn) {
                    LOG_WARNING(Render_Metal, "Missing optical-flow function '{}'",
                                [name UTF8String]);
                    return nil;
                }
                NSError* err = nil;
                id<MTLComputePipelineState> pso =
                    [mtl_dev newComputePipelineStateWithFunction:fn error:&err];
                if (!pso) {
                    LOG_WARNING(Render_Metal, "Failed to build optical-flow PSO '{}': {}",
                                [name UTF8String],
                                err ? [[err localizedDescription] UTF8String] : "unknown");
                }
                return pso;
            };

            pso_luma0 = make_pso(@"of_luma_level0");
            pso_downsample = make_pso(@"of_downsample_luma");
            pso_scene_diff = make_pso(@"of_scene_diff");
            pso_search_coarse = make_pso(@"of_search_flow_coarse");
            pso_search_refine = make_pso(@"of_search_flow_refine");
            pso_median = make_pso(@"of_median_flow");
            pso_upsample = make_pso(@"of_upsample_smooth_flow");
            pso_select_out = make_pso(@"of_select_output");
            pso_probe = make_pso(@"of_probe_output");

            pipelines_ready = pso_luma0 && pso_downsample && pso_scene_diff && pso_search_coarse &&
                              pso_search_refine && pso_median && pso_upsample && pso_select_out &&
                              pso_probe;

            id<MTLFunction> dv = [lib newFunctionWithName:@"of_depth_norm_vs"];
            id<MTLFunction> df = [lib newFunctionWithName:@"of_depth_norm_fs"];
            if (dv && df) {
                MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
                rpd.label = @"MetalFXFIDepthNorm";
                rpd.vertexFunction = dv;
                rpd.fragmentFunction = df;
                rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                NSError* derr = nil;
                pso_depth_norm = [mtl_dev newRenderPipelineStateWithDescriptor:rpd error:&derr];
                if (!pso_depth_norm) {
                    LOG_WARNING(Render_Metal, "Failed to build depth norm PSO: {}",
                                derr ? [[derr localizedDescription] UTF8String] : "unknown");
                }
                MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
                dsd.depthCompareFunction = MTLCompareFunctionAlways;
                dsd.depthWriteEnabled = YES;
                dss_depth_norm = [mtl_dev newDepthStencilStateWithDescriptor:dsd];
            }
            if (!pipelines_ready) {
                failed = true;
            }
            return pipelines_ready;
        }
    }

    void ReleaseTexturesAndInterpolator(const Device& device, u64 retire_tick) {
        auto drop_alloc = [&](id<MTLAllocation> alloc) {
            if (alloc != nil) {
                device.RemoveResidencyAllocation(alloc, retire_tick);
            }
        };
        for (auto& c : color_slots) {
            drop_alloc(c);
            c = nil;
        }
        for (auto& pyr : luma_pyramids) {
            for (auto& lvl : pyr) {
                drop_alloc(lvl);
                lvl = nil;
            }
        }
        for (auto& fl : flow_levels) {
            drop_alloc(fl);
            fl = nil;
        }
        drop_alloc(flow_median_l0);
        flow_median_l0 = nil;
        drop_alloc(motion_texture);
        motion_texture = nil;
        drop_alloc(depth_texture);
        depth_texture = nil;
        drop_alloc(output_texture);
        output_texture = nil;
        for (auto& cb : cut_buffers) {
            drop_alloc(cb);
            cb = nil;
        }
        cut_ticks.fill(0);
        cut_ring_idx = 0;

        interpolator = nil;
        width = 0;
        height = 0;
        has_prev_frame = false;
        history_warmed = false;
        depth_initialized = false;
        is_mtl4 = false;
    }

    bool EnsureResources(const Device& device, Scheduler& scheduler, u32 w, u32 h) {
#ifdef ENABLE_METALFX
        if (w < 32 || h < 32 || w > 8192 || h > 8192) {
            return false;
        }
        if (!EnsurePipelines(device)) {
            return false;
        }
        bool want_mtl4 = false;
        if (@available(macOS 26.0, *)) {
            want_mtl4 = scheduler.SupportsMetal4() && device.SupportsMetal4FXFrameInterpolator();
        }
        if (interpolator != nil && width == w && height == h && is_mtl4 == want_mtl4) {
            return true;
        }

        ReleaseTexturesAndInterpolator(device, scheduler.CurrentTick());

        if (@available(macOS 26.0, *)) {
            @autoreleasepool {
                id<MTLDevice> mtl_dev = device.GetDevice();
                MTLFXFrameInterpolatorDescriptor* desc =
                    [[MTLFXFrameInterpolatorDescriptor alloc] init];
                desc.colorTextureFormat = MTLPixelFormatBGRA8Unorm;
                desc.outputTextureFormat = MTLPixelFormatBGRA8Unorm;
                desc.depthTextureFormat = MTLPixelFormatDepth32Float;
                desc.motionTextureFormat = MTLPixelFormatRG16Float;
                desc.inputWidth = w;
                desc.inputHeight = h;
                desc.outputWidth = w;
                desc.outputHeight = h;

                id created = nil;
                MTLTextureUsage color_usage = MTLTextureUsageUnknown;
                MTLTextureUsage out_usage = MTLTextureUsageUnknown;
                MTLTextureUsage depth_usage = MTLTextureUsageUnknown;
                MTLTextureUsage motion_usage = MTLTextureUsageUnknown;
                bool created_mtl4 = false;

                if (want_mtl4) {
                    id<MTL4Compiler> compiler = device.GetMTL4FXCompiler();
                    if (compiler) {
                        id<MTL4FXFrameInterpolator> fi4 =
                            [desc newFrameInterpolatorWithDevice:mtl_dev compiler:compiler];
                        if (fi4) {
                            created = fi4;
                            color_usage = fi4.colorTextureUsage;
                            out_usage = fi4.outputTextureUsage;
                            depth_usage = fi4.depthTextureUsage;
                            motion_usage = fi4.motionTextureUsage;
                            created_mtl4 = true;
                        }
                    }
                }
                if (!created && device.SupportsMetalFXFrameInterpolator()) {
                    id<MTLFXFrameInterpolator> fi3 =
                        [desc newFrameInterpolatorWithDevice:mtl_dev];
                    if (fi3) {
                        created = fi3;
                        color_usage = fi3.colorTextureUsage;
                        out_usage = fi3.outputTextureUsage;
                        depth_usage = fi3.depthTextureUsage;
                        motion_usage = fi3.motionTextureUsage;
                    }
                }
                if (!created) {
                    LOG_WARNING(Render_Metal,
                                "MetalFX frame interpolator creation failed ({}x{})", w, h);
                    failed = true;
                    return false;
                }

                auto make_tex = [&](MTLPixelFormat fmt, u32 tw, u32 th, MTLTextureUsage usage,
                                    NSString* label) -> id<MTLTexture> {
                    MTLTextureDescriptor* td =
                        [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:fmt
                                                                           width:std::max(tw, 1u)
                                                                          height:std::max(th, 1u)
                                                                       mipmapped:NO];
                    td.storageMode = MTLStorageModePrivate;
                    td.usage = usage;
                    id<MTLTexture> tex = [mtl_dev newTextureWithDescriptor:td];
                    if (tex) {
                        tex.label = label;
                        device.AddResidencyAllocation(tex);
                    }
                    return tex;
                };

                const MTLTextureUsage full_color_usage =
                    color_usage | MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
                color_slots[0] =
                    make_tex(MTLPixelFormatBGRA8Unorm, w, h, full_color_usage, @"MetalFXFIColor0");
                color_slots[1] =
                    make_tex(MTLPixelFormatBGRA8Unorm, w, h, full_color_usage, @"MetalFXFIColor1");
                motion_texture = make_tex(
                    MTLPixelFormatRG16Float, w, h,
                    motion_usage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                    @"MetalFXFIMotion");
                depth_texture = make_tex(MTLPixelFormatDepth32Float, w, h,
                                         depth_usage | MTLTextureUsageRenderTarget,
                                         @"MetalFXFIDepth");
                output_texture = make_tex(
                    MTLPixelFormatBGRA8Unorm, w, h,
                    out_usage | MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                    @"MetalFXFIOutput");

                for (std::size_t i = 0; i < kCutRingSize; ++i) {
                    cut_buffers[i] = [mtl_dev newBufferWithLength:sizeof(SceneCutState)
                                                          options:MTLResourceStorageModeShared];
                    if (cut_buffers[i]) {
                        cut_buffers[i].label =
                            [NSString stringWithFormat:@"MetalFXFICutState_%zu", i];
                        std::memset([cut_buffers[i] contents], 0, sizeof(SceneCutState));
                        device.AddResidencyAllocation(cut_buffers[i]);
                    }
                    cut_ticks[i] = 0;
                }

                u32 lw = std::max(w / 2u, 1u);
                u32 lh = std::max(h / 2u, 1u);
                for (std::size_t i = 0; i < kPyramidLevels; ++i) {
                    level_w[i] = lw;
                    level_h[i] = lh;
                    luma_pyramids[0][i] = make_tex(
                        MTLPixelFormatRGBA16Float, lw, lh,
                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                        [NSString stringWithFormat:@"MetalFXFIPyr0_L%zu", i]);
                    luma_pyramids[1][i] = make_tex(
                        MTLPixelFormatRGBA16Float, lw, lh,
                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                        [NSString stringWithFormat:@"MetalFXFIPyr1_L%zu", i]);
                    flow_levels[i] = make_tex(
                        MTLPixelFormatRG16Float, lw, lh,
                        MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                        [NSString stringWithFormat:@"MetalFXFIFlow_L%zu", i]);
                    lw = std::max(lw / 2u, 1u);
                    lh = std::max(lh / 2u, 1u);
                }
                flow_median_l0 = make_tex(
                    MTLPixelFormatRG16Float, level_w[0], level_h[0],
                    MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite,
                    @"MetalFXFIFlowMedian_L0");

                bool ok = color_slots[0] && color_slots[1] && motion_texture && depth_texture &&
                          output_texture && flow_median_l0;
                for (std::size_t i = 0; i < kCutRingSize; ++i) {
                    ok = ok && cut_buffers[i];
                }
                for (std::size_t i = 0; i < kPyramidLevels; ++i) {
                    ok = ok && luma_pyramids[0][i] && luma_pyramids[1][i] && flow_levels[i];
                }
                if (!ok) {
                    LOG_WARNING(Render_Metal,
                                "MetalFX frame interpolator allocation failed ({}x{})", w, h);
                    ReleaseTexturesAndInterpolator(device, scheduler.CurrentTick());
                    failed = true;
                    return false;
                }

                interpolator = created;
                is_mtl4 = created_mtl4;
                last_is_mtl4 = created_mtl4;
                width = w;
                height = h;
                prev_slot = 0;
                curr_slot = 1;
                has_prev_frame = false;
                history_warmed = false;
                depth_initialized = false;
                device.FlushResidencyChanges(scheduler.CompletedTick());
                LOG_INFO(Render_Metal,
                         "MetalFX frame interpolator ready ({}x{}, metal4={})", w, h, is_mtl4);
                return true;
            }
        }
#else
        (void)device;
        (void)scheduler;
        (void)w;
        (void)h;
#endif
        return false;
    }

    void EnsureNeutralDepth(Scheduler& scheduler) {
        if (depth_initialized || !depth_texture) {
            return;
        }
        MTLRenderPassDescriptor* dp = [MTLRenderPassDescriptor renderPassDescriptor];
        dp.depthAttachment.texture = depth_texture;
        dp.depthAttachment.loadAction = MTLLoadActionClear;
        dp.depthAttachment.storeAction = MTLStoreActionStore;
        dp.depthAttachment.clearDepth = 0.5;
        RenderPassKey dkey{};
        dkey.depth.texture = (__bridge void*)depth_texture;
        dkey.depth.has_clear = true;
        bool encoded = false;
        if (@available(macOS 26.0, *)) {
            if (is_mtl4 && scheduler.SupportsMetal4()) {
                if (scheduler.BeginMetal4RenderPass(dkey, dp, false) != nil) {
                    scheduler.EndEncoding();
                    encoded = true;
                }
            }
        }
        if (!encoded) {
            if (scheduler.BeginRenderPass(dkey, dp, false) != nil) {
                scheduler.EndEncoding();
                encoded = true;
            }
        }
        depth_initialized = encoded;
    }

    bool UpdateDepthFromSource(Scheduler& scheduler, id<MTLTexture> depth_src,
                               const Common::Rectangle<f32>& tc, bool landscape) {
        // Opt-in only until the real-game Metal 4 GPU timeout with Depth32Float_Stencil8 is resolved.
        static const bool enable_real_depth = [] {
            const char* env = std::getenv("AZAHAR_METAL_FI_REAL_DEPTH");
            return env != nullptr && env[0] == '1';
        }();
        if (!enable_real_depth || !depth_src || !depth_texture || !pso_depth_norm ||
            !dss_depth_norm || (depth_src.usage & MTLTextureUsageShaderRead) == 0) {
            return false;
        }
        struct DepthNormVert {
            float x, y, u, v;
        };
        std::array<DepthNormVert, 4> verts{};
        if (landscape) {
            verts = {{
                {-1.0f,  1.0f, tc.bottom, tc.left},
                { 1.0f,  1.0f, tc.bottom, tc.right},
                {-1.0f, -1.0f, tc.top,    tc.left},
                { 1.0f, -1.0f, tc.top,    tc.right},
            }};
        } else {
            verts = {{
                {-1.0f,  1.0f, tc.bottom, tc.right},
                { 1.0f,  1.0f, tc.top,    tc.right},
                {-1.0f, -1.0f, tc.bottom, tc.left},
                { 1.0f, -1.0f, tc.top,    tc.left},
            }};
        }

        MTLRenderPassDescriptor* dp = [MTLRenderPassDescriptor renderPassDescriptor];
        dp.depthAttachment.texture = depth_texture;
        dp.depthAttachment.loadAction = MTLLoadActionDontCare;
        dp.depthAttachment.storeAction = MTLStoreActionStore;
        RenderPassKey dkey{};
        dkey.depth.texture = (__bridge void*)depth_texture;
        dkey.depth.has_clear = false;

        if (@available(macOS 26.0, *)) {
            if (is_mtl4 && scheduler.SupportsMetal4()) {
                id<MTL4RenderCommandEncoder> enc4 =
                    scheduler.BeginMetal4RenderPass(dkey, dp, false);
                if (enc4 != nil) {
                    [enc4 setViewport:MTLViewport{0.0, 0.0, static_cast<double>(width),
                                                  static_cast<double>(height), 0.0, 1.0}];
                    [enc4 setScissorRect:MTLScissorRect{0, 0, width, height}];
                    [enc4 setRenderPipelineState:pso_depth_norm];
                    [enc4 setDepthStencilState:dss_depth_norm];
                    id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                    id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(verts.data(), sizeof(verts))
                           atIndex:0];
                    [ft setTexture:depth_src.gpuResourceID atIndex:0];
                    [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                    [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                    [enc4 drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
                    scheduler.EndEncoding();
                    depth_initialized = true;
                    return true;
                }
            }
        }
        id<MTLRenderCommandEncoder> enc = scheduler.BeginRenderPass(dkey, dp, false);
        if (enc != nil) {
            [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(width),
                                         static_cast<double>(height), 0.0, 1.0}];
            [enc setScissorRect:MTLScissorRect{0, 0, width, height}];
            [enc setRenderPipelineState:pso_depth_norm];
            [enc setDepthStencilState:dss_depth_norm];
            [enc setVertexBytes:verts.data() length:sizeof(verts) atIndex:0];
            [enc setFragmentTexture:depth_src atIndex:0];
            [enc drawPrimitives:MTLPrimitiveTypeTriangleStrip vertexStart:0 vertexCount:4];
            scheduler.EndEncoding();
            depth_initialized = true;
            return true;
        }
        return false;
    }

    void DispatchCompute(Scheduler& scheduler, id<MTLComputePipelineState> pso,
                         std::initializer_list<id<MTLTexture>> textures,
                         const void* buf0, std::size_t buf0_size,
                         id<MTLBuffer> gpu_buf0, id<MTLBuffer> gpu_buf1,
                         MTLSize grid, MTLSize tg) {
        if (@available(macOS 26.0, *)) {
            if (is_mtl4 && scheduler.SupportsMetal4()) {
                id<MTL4ComputeCommandEncoder> ce = scheduler.GetMetal4ComputeEncoder(true);
                if (!ce) {
                    return;
                }
                [ce setComputePipelineState:pso];
                id<MTL4ArgumentTable> ct = scheduler.GetMetal4ComputeArgTable();
                NSUInteger tex_idx = 0;
                for (id<MTLTexture> tex : textures) {
                    [ct setTexture:tex.gpuResourceID atIndex:tex_idx++];
                }
                if (buf0 && buf0_size > 0) {
                    [ct setAddress:scheduler.WriteMetal4InlineBytes(buf0, buf0_size) atIndex:0];
                } else if (gpu_buf0) {
                    [ct setAddress:gpu_buf0.gpuAddress atIndex:0];
                }
                if (gpu_buf1) {
                    [ct setAddress:gpu_buf1.gpuAddress atIndex:1];
                }
                [ce setArgumentTable:ct];
                [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
                scheduler.EndEncoding();
                return;
            }
        }
        id<MTLComputeCommandEncoder> ce = scheduler.GetComputeEncoder();
        if (!ce) {
            return;
        }
        [ce setComputePipelineState:pso];
        NSUInteger tex_idx = 0;
        for (id<MTLTexture> tex : textures) {
            [ce setTexture:tex atIndex:tex_idx++];
        }
        if (buf0 && buf0_size > 0) {
            [ce setBytes:buf0 length:buf0_size atIndex:0];
        } else if (gpu_buf0) {
            [ce setBuffer:gpu_buf0 offset:0 atIndex:0];
        }
        if (gpu_buf1) {
            [ce setBuffer:gpu_buf1 offset:0 atIndex:1];
        }
        [ce dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        scheduler.EndEncoding();
    }
};

FrameInterpolator::FrameInterpolator(const Device& device_)
    : impl{std::make_unique<Impl>()}, device{device_} {}

FrameInterpolator::~FrameInterpolator() {
    if (impl->frames_generated > 0 || impl->frames_skipped > 0) {
        const double total = static_cast<double>(impl->frames_generated + impl->frames_skipped);
        const double n = impl->sampled_diffs > 0 ? static_cast<double>(impl->sampled_diffs) : 1.0;
        LOG_INFO(Render_Metal,
                 "MetalFX FrameInterpolator summary: generated={}, skipped={}, dup_detected={}, "
                 "cuts_detected={}, diff=(min={:.5f}, avg={:.5f}, max={:.5f}, chg_frac={:.3f} over {}), "
                 "hist=[zero={}, lt0.5e-3={}, lt2e-3={}, lt5e-3={}, lt2e-2={}, ge2e-2={}], "
                 "probe=(mid_curr={:.5f}, mid_prev={:.5f}, mv_px={:.2f}), "
                 "real_depth_frames={}, avg_encode_ms={:.3f}, metal4={}",
                 impl->frames_generated, impl->frames_skipped, impl->dup_frames, impl->cut_frames,
                 impl->sampled_diffs > 0 ? impl->min_diff : 0.0f,
                 impl->sampled_diffs > 0 ? impl->sum_diff / n : 0.0,
                 impl->max_diff,
                 impl->sampled_diffs > 0 ? impl->sum_frac_changed / n : 0.0,
                 impl->sampled_diffs,
                 impl->diff_hist[0], impl->diff_hist[1], impl->diff_hist[2],
                 impl->diff_hist[3], impl->diff_hist[4], impl->diff_hist[5],
                 impl->sampled_diffs > 0 ? impl->sum_mid_curr / n : 0.0,
                 impl->sampled_diffs > 0 ? impl->sum_mid_prev / n : 0.0,
                 impl->sampled_diffs > 0 ? impl->sum_abs_mv / n : 0.0,
                 impl->real_depth_frames,
                 total > 0.0 ? impl->total_cpu_encode_ms / total : 0.0, impl->last_is_mtl4);
    }
    impl->ReleaseTexturesAndInterpolator(device, 0);
}

bool FrameInterpolator::IsSupported() const noexcept {
#ifdef ENABLE_METALFX
    if (@available(macOS 26.0, *)) {
        return device.SupportsMetalFXFrameInterpolator() ||
               (device.SupportsMetal4() && device.SupportsMetal4FXFrameInterpolator());
    }
#endif
    return false;
}

void FrameInterpolator::Reset() {
    impl->has_prev_frame = false;
    impl->history_warmed = false;
}

void FrameInterpolator::ReleaseResources(u64 retire_tick) {
    impl->ReleaseTexturesAndInterpolator(device, retire_tick);
}

u64 FrameInterpolator::GetDetectedDupCount() const noexcept {
    return impl->dup_frames;
}

id<MTLTexture> FrameInterpolator::AcquireCurrentColorTarget(Scheduler& scheduler,
                                                            u32 width, u32 height) {
    if (!IsSupported() || !impl->EnsureResources(device, scheduler, width, height)) {
        return nil;
    }
    return impl->color_slots[impl->curr_slot];
}

id<MTLTexture> FrameInterpolator::ProcessNormalizedFrame(
    Scheduler& scheduler, id<MTLTexture> curr_normalized, u32 width, u32 height, float dt_seconds,
    id<MTLTexture> depth_src, const Common::Rectangle<f32>& depth_texcoords,
    bool depth_landscape) {
#ifdef ENABLE_METALFX
    if (!IsSupported() || !curr_normalized || !impl->EnsureResources(device, scheduler, width, height)) {
        return nil;
    }
    if (@available(macOS 26.0, *)) {
        @autoreleasepool {
            const auto t0 = std::chrono::steady_clock::now();
            const u32 c_slot = impl->curr_slot;
            const u32 p_slot = impl->prev_slot;
            auto& curr_pyr = impl->luma_pyramids[c_slot];
            auto& prev_pyr = impl->luma_pyramids[p_slot];

            // Build current frame's 4-level luma pyramid.
            impl->DispatchCompute(scheduler, impl->pso_luma0, {curr_normalized, curr_pyr[0]},
                                  nullptr, 0, nil, nil,
                                  MakeGrid2D(impl->level_w[0], impl->level_h[0]),
                                  MakeThreadgroup2D());
            for (std::size_t lvl = 1; lvl < kPyramidLevels; ++lvl) {
                impl->DispatchCompute(scheduler, impl->pso_downsample,
                                      {curr_pyr[lvl - 1], curr_pyr[lvl]},
                                      nullptr, 0, nil, nil,
                                      MakeGrid2D(impl->level_w[lvl], impl->level_h[lvl]),
                                      MakeThreadgroup2D());
            }

            if (!impl->has_prev_frame) {
                impl->prev_slot = c_slot;
                impl->curr_slot = 1u - c_slot;
                impl->has_prev_frame = true;
                impl->history_warmed = false;
                ++impl->frames_skipped;
                return nil;
            }

            if (impl->UpdateDepthFromSource(scheduler, depth_src, depth_texcoords,
                                            depth_landscape)) {
                ++impl->real_depth_frames;
            } else {
                impl->EnsureNeutralDepth(scheduler);
            }

            const std::size_t cut_idx = impl->cut_ring_idx;
            impl->cut_ring_idx = (impl->cut_ring_idx + 1) % kCutRingSize;
            id<MTLBuffer> active_cut_buf = impl->cut_buffers[cut_idx];
            if (impl->cut_ticks[cut_idx] != 0 && scheduler.IsFree(impl->cut_ticks[cut_idx])) {
                const auto* prev_state = static_cast<const SceneCutState*>([active_cut_buf contents]);
                const float d = prev_state->mean_diff;
                impl->sum_diff += static_cast<double>(d);
                impl->sum_frac_changed += static_cast<double>(prev_state->frac_changed);
                impl->sum_mid_curr += static_cast<double>(prev_state->mid_vs_curr);
                impl->sum_mid_prev += static_cast<double>(prev_state->mid_vs_prev);
                impl->sum_abs_mv += static_cast<double>(prev_state->mean_abs_mv);
                impl->min_diff = std::min(impl->min_diff, d);
                impl->max_diff = std::max(impl->max_diff, d);
                if (d == 0.0f) {
                    ++impl->diff_hist[0];
                } else if (d < 0.0005f) {
                    ++impl->diff_hist[1];
                } else if (d < 0.002f) {
                    ++impl->diff_hist[2];
                } else if (d < 0.005f) {
                    ++impl->diff_hist[3];
                } else if (d < 0.02f) {
                    ++impl->diff_hist[4];
                } else {
                    ++impl->diff_hist[5];
                }
                impl->recent_diffs[impl->recent_diff_idx] = d;
                impl->recent_diff_idx = (impl->recent_diff_idx + 1) % impl->recent_diffs.size();
                if (impl->recent_diff_count < impl->recent_diffs.size()) {
                    ++impl->recent_diff_count;
                }
                ++impl->sampled_diffs;
                if (prev_state->is_dup != 0u) {
                    ++impl->dup_frames;
                }
                if (prev_state->cut_flag != 0u) {
                    ++impl->cut_frames;
                }
                static const bool fi_debug_log = [] {
                    const char* env = std::getenv("AZAHAR_METAL_FI_DEBUG");
                    return env != nullptr && env[0] != '\0' && env[0] != '0';
                }();
                if (fi_debug_log && (impl->sampled_diffs % 120) == 0) {
                    std::string seq;
                    const std::size_t cnt = impl->recent_diff_count;
                    for (std::size_t i = 0; i < cnt; ++i) {
                        const std::size_t idx =
                            (impl->recent_diff_idx + impl->recent_diffs.size() - cnt + i) %
                            impl->recent_diffs.size();
                        if (i != 0) {
                            seq += ',';
                        }
                        seq += fmt::format("{:.4f}", impl->recent_diffs[idx]);
                    }
                    LOG_INFO(Render_Metal,
                             "MetalFX FI live probe #{}: diff={:.5f} max={:.4f} chg={:.3f} "
                             "mid_curr={:.5f} mid_prev={:.5f} mv_px={:.2f} dt_ms={:.2f} seq=[{}]",
                             impl->sampled_diffs, d, prev_state->max_diff,
                             prev_state->frac_changed, prev_state->mid_vs_curr,
                             prev_state->mid_vs_prev, prev_state->mean_abs_mv, dt_seconds * 1000.0f,
                             seq);
                }
            }

            // Detect hard scene cuts / flashes / duplicates on coarsest pyramid level (GPU-only).
            impl->DispatchCompute(scheduler, impl->pso_scene_diff,
                                  {prev_pyr[kPyramidLevels - 1], curr_pyr[kPyramidLevels - 1]},
                                  nullptr, 0, active_cut_buf, nil,
                                  MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));

            // Coarse-to-fine block matching (L3 -> L2 -> L1 -> L0).
            const std::size_t coarsest = kPyramidLevels - 1;
            const FlowLevelParams coarse_params{
                .width = impl->level_w[coarsest],
                .height = impl->level_h[coarsest],
            };
            impl->DispatchCompute(scheduler, impl->pso_search_coarse,
                                  {prev_pyr[coarsest], curr_pyr[coarsest],
                                   impl->flow_levels[coarsest]},
                                  &coarse_params, sizeof(coarse_params), nil, nil,
                                  MakeGrid2D(impl->level_w[coarsest], impl->level_h[coarsest]),
                                  MakeThreadgroup2D());

            for (int lvl = static_cast<int>(coarsest) - 1; lvl >= 0; --lvl) {
                const auto u = static_cast<std::size_t>(lvl);
                const FlowLevelParams ref_params{
                    .width = impl->level_w[u],
                    .height = impl->level_h[u],
                    .prev_width = impl->level_w[u + 1],
                    .prev_height = impl->level_h[u + 1],
                    .subpixel = (u == 0) ? 1u : 0u,
                };
                impl->DispatchCompute(scheduler, impl->pso_search_refine,
                                      {prev_pyr[u], curr_pyr[u], impl->flow_levels[u + 1],
                                       impl->flow_levels[u]},
                                      &ref_params, sizeof(ref_params), nil, nil,
                                      MakeGrid2D(impl->level_w[u], impl->level_h[u]),
                                      MakeThreadgroup2D());
            }

            // 3x3 vector median filter on L0 flow to eliminate outlier speckle vectors.
            impl->DispatchCompute(scheduler, impl->pso_median,
                                  {impl->flow_levels[0], impl->flow_median_l0},
                                  nullptr, 0, nil, nil,
                                  MakeGrid2D(impl->level_w[0], impl->level_h[0]),
                                  MakeThreadgroup2D());

            // Bilateral RGB upsample to full-resolution RG16Float motionTexture (L0 -> full pixels).
            const UpsampleParams up_params{
                .full_w = impl->width,
                .full_h = impl->height,
                .flow_w = impl->level_w[0],
                .flow_h = impl->level_h[0],
                .mv_scale = 2.0f,
                .edge_sharpness = 20.0f,
            };
            impl->DispatchCompute(scheduler, impl->pso_upsample,
                                  {impl->flow_median_l0, curr_pyr[0], impl->motion_texture},
                                  &up_params, sizeof(up_params), nil, active_cut_buf,
                                  MakeGrid2D(impl->width, impl->height), MakeThreadgroup2D());

            const float clamped_dt = std::clamp(dt_seconds, 1.0f / 120.0f, 1.0f / 15.0f);
            const bool reset_history = !impl->history_warmed;

            auto configure = [&](id<MTLFXFrameInterpolatorBase> fi) {
                fi.prevColorTexture = impl->color_slots[p_slot];
                fi.colorTexture = curr_normalized;
                fi.depthTexture = impl->depth_texture;
                fi.motionTexture = impl->motion_texture;
                fi.outputTexture = impl->output_texture;
                fi.motionVectorScaleX = 1.0f;
                fi.motionVectorScaleY = 1.0f;
                fi.deltaTime = clamped_dt;
                fi.nearPlane = 0.1f;
                fi.farPlane = 100.0f;
                fi.fieldOfView = 60.0f;
                fi.aspectRatio = static_cast<float>(impl->width) / static_cast<float>(impl->height);
                fi.depthReversed = NO;
                fi.shouldResetHistory = reset_history ? YES : NO;
                if (@available(macOS 27.0, *)) {
                    fi.worldToViewMatrix = matrix_identity_float4x4;
                    fi.viewToClipMatrix = matrix_identity_float4x4;
                }
            };

            if (impl->is_mtl4 && scheduler.SupportsMetal4()) {
                device.FlushResidencyChanges(scheduler.CompletedTick());
                id<MTL4CommandBuffer> cb4 = scheduler.GetMetal4CommandBuffer();
                if (!cb4) {
                    ++impl->frames_skipped;
                    return nil;
                }
                id<MTL4FXFrameInterpolator> fi4 =
                    static_cast<id<MTL4FXFrameInterpolator>>(impl->interpolator);
                configure(fi4);
                [fi4 encodeToCommandBuffer:cb4];
            } else {
                id<MTLCommandBuffer> cb3 = scheduler.GetCommandBuffer();
                if (!cb3) {
                    ++impl->frames_skipped;
                    return nil;
                }
                id<MTLFXFrameInterpolator> fi3 =
                    static_cast<id<MTLFXFrameInterpolator>>(impl->interpolator);
                configure(fi3);
                [fi3 encodeToCommandBuffer:cb3];
            }

            // Replace midpoint with clean current frame on GPU-detected scene cuts or duplicates.
            impl->DispatchCompute(scheduler, impl->pso_select_out,
                                  {curr_normalized, impl->output_texture},
                                  nullptr, 0, active_cut_buf, nil,
                                  MakeGrid2D(impl->width, impl->height), MakeThreadgroup2D());
            // Probe actual midpoint separation and motion magnitude (single-threadgroup, zero stall).
            impl->DispatchCompute(scheduler, impl->pso_probe,
                                  {impl->color_slots[p_slot], curr_normalized,
                                   impl->output_texture, impl->motion_texture},
                                  nullptr, 0, active_cut_buf, nil,
                                  MTLSizeMake(1, 1, 1), MTLSizeMake(256, 1, 1));
            impl->cut_ticks[cut_idx] = scheduler.CurrentTick();

            impl->prev_slot = c_slot;
            impl->curr_slot = 1u - c_slot;
            impl->total_cpu_encode_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                    .count();

            if (!impl->history_warmed) {
                impl->history_warmed = true;
                ++impl->frames_skipped;
                return nil;
            }

            ++impl->frames_generated;
            return impl->output_texture;
        }
    }
#else
    (void)scheduler;
    (void)curr_normalized;
    (void)width;
    (void)height;
    (void)dt_seconds;
#endif
    return nil;
}

} // namespace Metal
