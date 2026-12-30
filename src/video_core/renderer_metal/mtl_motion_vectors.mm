// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>
#include "common/alignment.h"
#include "common/hash.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_motion_vectors.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/shader/generator/msl_shader_gen.h"

namespace Metal {
namespace {

constexpr std::size_t kPrevUniformRingSlots = 4;
constexpr std::size_t kMVTargetRingSlots = 4;
constexpr std::size_t kShadowTargetRingSlots = 4;
constexpr u32 kShadowMapResolution = 1536u;
constexpr NSUInteger kInitialPrevUniformBytes = 1024u * 1024u; // ~640 dynamic draws/frame

struct ShadowDrawParams {
    float light_right[4]{};
    float light_up[4]{};
    float light_fwd[4]{};
    float tan_half_fov[2]{};
    float far_near_ratio = 100.0f;
    float center_z = 11.0f;
    float inv_half_extent = 1.0f / 18.0f;
    float depth_half = 32.0f;
    float inv_depth_span = 1.0f / 64.0f;
    float depth_scale = -1.0f;
    float depth_offset = 0.0f;
    float sky_threshold = 0.9990f;
    u32 is_landscape = 1u;
    u32 use_hw_depth = 0u;
    u32 depth_w_buffering = 0u;
    u32 pad0 = 0u;
    u32 pad1 = 0u;
    u32 pad2 = 0u;
};
static_assert(sizeof(ShadowDrawParams) == 112);

struct ShadowAlphaParams {
    u32 func = 1u;
    s32 ref = 0;
    u32 flags = 0u;
    u32 alpha_scale = 1u;
};
static_assert(sizeof(ShadowAlphaParams) == 16);

struct MVKey {
    u64 prog_hash{};
    u64 geom_hash{};
    u32 ordinal{};
    bool operator==(const MVKey&) const noexcept = default;
};

struct MVKeyHash {
    std::size_t operator()(const MVKey& k) const noexcept {
        return static_cast<std::size_t>(
            Common::HashCombine(Common::HashCombine(k.prog_hash, k.geom_hash), k.ordinal));
    }
};

struct MVBaseKey {
    u64 prog_hash{};
    u64 geom_hash{};
    bool operator==(const MVBaseKey&) const noexcept = default;
};

struct MVBaseKeyHash {
    std::size_t operator()(const MVBaseKey& k) const noexcept {
        return static_cast<std::size_t>(Common::HashCombine(k.prog_hash, k.geom_hash));
    }
};

struct MVDrawParams {
    float vp_w{};
    float vp_h{};
    float rt_w{};
    float rt_h{};
    u32 has_prev{};
    u32 is_static{};
    u32 pad0{};
    u32 pad1{};
};

struct MVFragParams {
    float depth_scale{};
    float depth_offset{};
    u32 depth_w_buffering{};
    u32 pad0{};
};

bool ParseNoGeoMVEnv() noexcept {
    const char* env = std::getenv("AZAHAR_METAL_FI_NO_GEO_MV");
    return env != nullptr && env[0] == '1';
}

bool AreVSPicaUniformsEqual(const Pica::Shader::Generator::VSPicaUniformData& a,
                            const Pica::Shader::Generator::VSPicaUniformData& b) noexcept {
    return a.b == b.b &&
           std::memcmp(a.i.data(), b.i.data(), sizeof(a.i)) == 0 &&
           std::memcmp(a.f.data(), b.f.data(), sizeof(a.f)) == 0;
}

bool IsFIDebugLogEnabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("AZAHAR_METAL_FI_DEBUG");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

bool UseLessEqualForAlphaTest() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("AZAHAR_METAL_FI_ALPHA_LE");
        return env != nullptr && env[0] == '1';
    }();
    return enabled;
}

} // namespace

struct MotionVectorPass::Impl {
    bool enabled = !ParseNoGeoMVEnv();
    bool pipelines_ready = false;
    bool failed = false;
    bool frame_invalid = false;

    id<MTLRenderPipelineState> pso_noclip = nil;
    id<MTLRenderPipelineState> pso_clip = nil;
    id<MTLRenderPipelineState> pso_noclip_fd = nil;
    id<MTLRenderPipelineState> pso_clip_fd = nil;
    id<MTLRenderPipelineState> pso_shadow = nil;
    id<MTLRenderPipelineState> pso_shadow_alpha = nil;
    id<MTLDepthStencilState> dss_le = nil;
    id<MTLDepthStencilState> dss_eq = nil;
    id<MTLDepthStencilState> dss_shadow = nil;
    bool shadow_pipeline_failed = false;
    bool shadow_alpha_failed = false;

    struct TargetSlot {
        id<MTLTexture> tex = nil;
        u32 w = 0;
        u32 h = 0;
        u64 frame_id = 0;
    };
    struct ShadowSlot {
        id<MTLTexture> tex = nil;
        u64 frame_id = 0;
        ShadowMapParams params{};
    };
    std::array<TargetSlot, kMVTargetRingSlots> mv_slots{};
    std::size_t mv_slot_cursor = 0;
    u64 next_mv_frame_id = 1;
    std::array<ShadowSlot, kShadowTargetRingSlots> shadow_slots{};
    std::size_t shadow_slot_cursor = 0;
    u64 next_shadow_frame_id = 1;
    u64 total_shadow_replays = 0;
    u64 total_shadow_draws = 0;
    MTLPixelFormat mv_rt_depth_fmt = MTLPixelFormatInvalid;

    std::array<id<MTLBuffer>, kPrevUniformRingSlots> prev_uni_ring{};
    std::array<NSUInteger, kPrevUniformRingSlots> prev_uni_caps{};
    std::size_t ring_idx = 0;

    u64 frame_start_stream_cursor = 0;
    u64 frame_start_uni_cursor = 0;
    bool have_frame_cursors = false;

    struct PendingEntry {
        RecordedDraw draw{};
        MVKey key{};
        Pica::Shader::Generator::VSPicaUniformData curr_uni{};
    };
    std::vector<PendingEntry> pending_draws;
    std::unordered_map<MVBaseKey, u32, MVBaseKeyHash> frame_ordinals;
    std::unordered_map<MVBaseKey, std::vector<Pica::Shader::Generator::VSPicaUniformData>,
                       MVBaseKeyHash>
        prev_groups;
    std::unordered_map<MVBaseKey, std::vector<Pica::Shader::Generator::VSPicaUniformData>,
                       MVBaseKeyHash>
        curr_groups;
    std::unordered_map<MVBaseKey, std::vector<u32>, MVBaseKeyHash> curr_group_indices;

    u64 total_replays = 0;
    u64 total_draws_recorded = 0;
    u64 total_draws_replayed = 0;
    u64 total_matched_dynamic = 0;
    u64 total_matched_static = 0;
    u64 total_unmatched = 0;
    u64 total_scene_cuts = 0;
    u64 total_wraps = 0;
    u64 total_alpha_test_draws = 0;
    u64 total_frag_depth_draws = 0;

    bool EnsurePipelines(const Device& device, MTLPixelFormat depth_fmt) {
        if (pipelines_ready && mv_rt_depth_fmt == depth_fmt) {
            return true;
        }
        if (failed || !device.IsValid()) {
            return false;
        }
        @autoreleasepool {
            id<MTLDevice> mtl_dev = device.GetDevice();
            const MTLPixelFormat stencil_fmt =
                (depth_fmt == MTLPixelFormatDepth32Float_Stencil8)
                    ? MTLPixelFormatDepth32Float_Stencil8
                    : MTLPixelFormatInvalid;

            auto make_pso = [&](bool clip_planes, bool frag_depth,
                                NSString* label) -> id<MTLRenderPipelineState> {
                const std::string src =
                    Pica::Shader::Generator::MSL::GenerateMotionVectorShader(clip_planes,
                                                                             frag_depth);
                const char* lib_label = frag_depth
                                            ? (clip_planes ? "pica_mv_clip_fd" : "pica_mv_fd")
                                            : (clip_planes ? "pica_mv_clip" : "pica_mv");
                // Match PicaVS / PicaUberVS / PicaUberMeshVS math mode so depth equality matches.
                id<MTLLibrary> lib = device.CompileShaderLibrary(
                    src, lib_label,
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
                if (!lib) {
                    LOG_WARNING(Render_Metal,
                                "Failed to compile motion-vector shader (clip={}, frag_depth={})",
                                clip_planes, frag_depth);
                    return nil;
                }
                id<MTLFunction> vf = [lib newFunctionWithName:@"mv_vertex_main"];
                id<MTLFunction> ff = [lib newFunctionWithName:@"mv_fragment_main"];
                if (!vf || !ff) {
                    LOG_WARNING(Render_Metal,
                                "Missing motion-vector entry point (clip={}, frag_depth={})",
                                clip_planes, frag_depth);
                    return nil;
                }
                MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
                rpd.label = label;
                rpd.vertexFunction = vf;
                rpd.fragmentFunction = ff;
                rpd.colorAttachments[0].pixelFormat = MTLPixelFormatRGBA16Float;
                rpd.colorAttachments[0].blendingEnabled = NO;
                rpd.colorAttachments[0].writeMask = MTLColorWriteMaskAll;
                rpd.depthAttachmentPixelFormat = depth_fmt;
                rpd.stencilAttachmentPixelFormat = stencil_fmt;
                NSError* err = nil;
                id<MTLRenderPipelineState> pso =
                    [mtl_dev newRenderPipelineStateWithDescriptor:rpd error:&err];
                if (!pso) {
                    LOG_WARNING(Render_Metal,
                                "Failed to build motion-vector PSO (clip={}, frag_depth={}): {}",
                                clip_planes, frag_depth,
                                err ? [[err localizedDescription] UTF8String] : "unknown");
                }
                return pso;
            };

            pso_noclip = make_pso(false, false, @"AzaharGeoMVNoClip");
            pso_clip = make_pso(true, false, @"AzaharGeoMVClip");
            pso_noclip_fd = make_pso(false, true, @"AzaharGeoMVNoClipFD");
            pso_clip_fd = make_pso(true, true, @"AzaharGeoMVClipFD");

            if (!dss_le) {
                MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
                dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
                dsd.depthWriteEnabled = NO;
                dss_le = [mtl_dev newDepthStencilStateWithDescriptor:dsd];
            }
            if (!dss_eq) {
                MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
                dsd.depthCompareFunction = MTLCompareFunctionEqual;
                dsd.depthWriteEnabled = NO;
                dss_eq = [mtl_dev newDepthStencilStateWithDescriptor:dsd];
            }

            if (!pso_noclip || !pso_clip || !pso_noclip_fd || !pso_clip_fd || !dss_le || !dss_eq) {
                failed = true;
                pipelines_ready = false;
                return false;
            }
            mv_rt_depth_fmt = depth_fmt;
            pipelines_ready = true;
            return true;
        }
    }

    id<MTLTexture> AcquireTargetSlot(const Device& device, Scheduler& scheduler, u32 w, u32 h,
                                     std::size_t& out_slot_idx) {
        const u32 safe_w = std::max(w, 1u);
        const u32 safe_h = std::max(h, 1u);
        const std::size_t idx = mv_slot_cursor;
        TargetSlot& slot = mv_slots[idx];
        if (slot.tex != nil && slot.w == safe_w && slot.h == safe_h) {
            out_slot_idx = idx;
            return slot.tex;
        }
        if (slot.tex != nil) {
            device.RemoveResidencyAllocation(slot.tex, scheduler.CurrentTick());
            slot.tex = nil;
            slot.w = 0;
            slot.h = 0;
            slot.frame_id = 0;
        }
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA16Float
                                                               width:safe_w
                                                              height:safe_h
                                                           mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [device.GetDevice() newTextureWithDescriptor:td];
        if (!tex) {
            return nil;
        }
        tex.label = [NSString stringWithFormat:@"AzaharGeoMotionVectors_%zu", idx];
        device.AddResidencyAllocation(tex);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        slot.tex = tex;
        slot.w = safe_w;
        slot.h = safe_h;
        slot.frame_id = 0;
        out_slot_idx = idx;
        return tex;
    }

    id<MTLBuffer> EnsurePrevUniformBuffer(const Device& device, Scheduler& scheduler,
                                          std::size_t slot, NSUInteger needed_bytes) {
        if (prev_uni_ring[slot] != nil && prev_uni_caps[slot] >= needed_bytes) {
            return prev_uni_ring[slot];
        }
        if (prev_uni_ring[slot] != nil) {
            device.RemoveResidencyAllocation(prev_uni_ring[slot], scheduler.CurrentTick());
            prev_uni_ring[slot] = nil;
            prev_uni_caps[slot] = 0;
        }
        const NSUInteger alloc_bytes = std::max(kInitialPrevUniformBytes, needed_bytes);
        id<MTLBuffer> buf = [device.GetDevice() newBufferWithLength:alloc_bytes
                                                            options:MTLResourceStorageModeShared];
        if (!buf) {
            return nil;
        }
        buf.label = [NSString stringWithFormat:@"AzaharGeoMVPrevUni_%zu", slot];
        device.AddResidencyAllocation(buf);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        prev_uni_ring[slot] = buf;
        prev_uni_caps[slot] = alloc_bytes;
        return buf;
    }

    bool EnsureShadowPipeline(const Device& device) {
        if (pso_shadow != nil && dss_shadow != nil) {
            return true;
        }
        if (shadow_pipeline_failed || !device.IsValid()) {
            return false;
        }
        @autoreleasepool {
            id<MTLDevice> mtl_dev = device.GetDevice();
            const std::string src = Pica::Shader::Generator::MSL::GenerateShadowMapShader();
            id<MTLLibrary> lib = device.CompileShaderLibrary(
                src, "pica_shadow_map",
                Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
            if (!lib) {
                LOG_WARNING(Render_Metal, "Failed to compile directional shadow-map shader");
                shadow_pipeline_failed = true;
                return false;
            }
            id<MTLFunction> vf = [lib newFunctionWithName:@"shadow_vertex_main"];
            if (!vf) {
                LOG_WARNING(Render_Metal, "Missing shadow_vertex_main entry point");
                shadow_pipeline_failed = true;
                return false;
            }
            MTLRenderPipelineDescriptor* rpd = [[MTLRenderPipelineDescriptor alloc] init];
            rpd.label = @"AzaharDirectionalShadowMap";
            rpd.vertexFunction = vf;
            rpd.fragmentFunction = nil; // Pure hardware depth-only pass
            rpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
            NSError* err = nil;
            pso_shadow = [mtl_dev newRenderPipelineStateWithDescriptor:rpd error:&err];
            if (!pso_shadow) {
                LOG_WARNING(Render_Metal, "Failed to build shadow-map PSO: {}",
                            err ? [[err localizedDescription] UTF8String] : "unknown");
                shadow_pipeline_failed = true;
                return false;
            }
            MTLDepthStencilDescriptor* dsd = [[MTLDepthStencilDescriptor alloc] init];
            dsd.depthCompareFunction = MTLCompareFunctionLessEqual;
            dsd.depthWriteEnabled = YES;
            dss_shadow = [mtl_dev newDepthStencilStateWithDescriptor:dsd];

            if (!shadow_alpha_failed && pso_shadow_alpha == nil) {
                const std::string alpha_src =
                    Pica::Shader::Generator::MSL::GenerateShadowMapShader(true);
                id<MTLLibrary> alpha_lib = device.CompileShaderLibrary(
                    alpha_src, "pica_shadow_map_alpha",
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
                id<MTLFunction> avf =
                    alpha_lib ? [alpha_lib newFunctionWithName:@"shadow_alpha_vertex_main"] : nil;
                id<MTLFunction> aff =
                    alpha_lib ? [alpha_lib newFunctionWithName:@"shadow_alpha_fragment_main"] : nil;
                if (avf && aff) {
                    MTLRenderPipelineDescriptor* arpd = [[MTLRenderPipelineDescriptor alloc] init];
                    arpd.label = @"AzaharDirectionalShadowMapAlpha";
                    arpd.vertexFunction = avf;
                    arpd.fragmentFunction = aff;
                    arpd.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
                    NSError* aerr = nil;
                    pso_shadow_alpha =
                        [mtl_dev newRenderPipelineStateWithDescriptor:arpd error:&aerr];
                    if (!pso_shadow_alpha) {
                        LOG_WARNING(Render_Metal, "Failed to build alpha shadow-map PSO: {}",
                                    aerr ? [[aerr localizedDescription] UTF8String] : "unknown");
                        shadow_alpha_failed = true;
                    }
                } else {
                    LOG_WARNING(Render_Metal, "Failed to compile alpha shadow-map shader");
                    shadow_alpha_failed = true;
                }
            }
            return dss_shadow != nil;
        }
    }

    id<MTLTexture> AcquireShadowSlot(const Device& device, Scheduler& scheduler,
                                     std::size_t& out_slot_idx) {
        const std::size_t idx = shadow_slot_cursor;
        ShadowSlot& slot = shadow_slots[idx];
        if (slot.tex != nil) {
            out_slot_idx = idx;
            return slot.tex;
        }
        MTLTextureDescriptor* td =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                                               width:kShadowMapResolution
                                                              height:kShadowMapResolution
                                                           mipmapped:NO];
        td.storageMode = MTLStorageModePrivate;
        td.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
        id<MTLTexture> tex = [device.GetDevice() newTextureWithDescriptor:td];
        if (!tex) {
            return nil;
        }
        tex.label = [NSString stringWithFormat:@"AzaharShadowMap_%zu", idx];
        device.AddResidencyAllocation(tex);
        device.FlushResidencyChanges(scheduler.CompletedTick());
        slot.tex = tex;
        slot.frame_id = 0;
        out_slot_idx = idx;
        return tex;
    }

    void ClearFrame() noexcept {
        pending_draws.clear();
        frame_ordinals.clear();
        curr_groups.clear();
        curr_group_indices.clear();
        frame_invalid = false;
        have_frame_cursors = false;
        frame_start_stream_cursor = 0;
        frame_start_uni_cursor = 0;
    }

    void Release(const Device& device, u64 retire_tick) {
        for (auto& slot : mv_slots) {
            if (slot.tex != nil) {
                device.RemoveResidencyAllocation(slot.tex, retire_tick);
                slot.tex = nil;
            }
            slot.w = 0;
            slot.h = 0;
            slot.frame_id = 0;
        }
        mv_slot_cursor = 0;
        for (auto& slot : shadow_slots) {
            if (slot.tex != nil) {
                device.RemoveResidencyAllocation(slot.tex, retire_tick);
                slot.tex = nil;
            }
            slot.frame_id = 0;
        }
        shadow_slot_cursor = 0;
        for (std::size_t i = 0; i < kPrevUniformRingSlots; ++i) {
            if (prev_uni_ring[i] != nil) {
                device.RemoveResidencyAllocation(prev_uni_ring[i], retire_tick);
                prev_uni_ring[i] = nil;
                prev_uni_caps[i] = 0;
            }
        }
        pso_noclip = nil;
        pso_clip = nil;
        pso_noclip_fd = nil;
        pso_clip_fd = nil;
        pso_shadow = nil;
        pso_shadow_alpha = nil;
        dss_le = nil;
        dss_eq = nil;
        dss_shadow = nil;
        pipelines_ready = false;
        shadow_pipeline_failed = false;
        shadow_alpha_failed = false;
        mv_rt_depth_fmt = MTLPixelFormatInvalid;
        ClearFrame();
        prev_groups.clear();
    }
};

MotionVectorPass::MotionVectorPass(const Device& device_)
    : impl{std::make_unique<Impl>()}, device{device_} {}

MotionVectorPass::~MotionVectorPass() {
    if (impl->total_replays > 0 || impl->total_wraps > 0 || impl->total_draws_recorded > 0 ||
        impl->total_shadow_replays > 0) {
        LOG_INFO(Render_Metal,
                 "Geometry MV summary: replays={}, recorded={}, draws={}, dynamic={}, static={}, "
                 "unmatched={}, alpha_test={}, frag_depth={}, scene_cuts={}, wraps={}, "
                 "shadow_replays={}, shadow_draws={}",
                 impl->total_replays, impl->total_draws_recorded, impl->total_draws_replayed,
                 impl->total_matched_dynamic, impl->total_matched_static, impl->total_unmatched,
                 impl->total_alpha_test_draws, impl->total_frag_depth_draws,
                 impl->total_scene_cuts, impl->total_wraps,
                 impl->total_shadow_replays, impl->total_shadow_draws);
    }
    impl->Release(device, 0);
}

bool MotionVectorPass::IsEnabled() const noexcept {
    return impl->enabled && !impl->failed;
}

void MotionVectorPass::InvalidateCurrentFrame() noexcept {
    impl->frame_invalid = true;
}

void MotionVectorPass::Reset() noexcept {
    impl->ClearFrame();
    impl->prev_groups.clear();
    for (auto& slot : impl->mv_slots) {
        slot.frame_id = 0;
    }
}

void MotionVectorPass::ClearPendingDraws() noexcept {
    impl->ClearFrame();
}

bool MotionVectorPass::HasPendingDrawsForDepth(id<MTLTexture> depth_src) const noexcept {
    if (!impl->enabled || impl->failed || impl->frame_invalid || !depth_src) {
        return false;
    }
    for (const auto& entry : impl->pending_draws) {
        if (entry.draw.depth_tex == depth_src) {
            return true;
        }
    }
    return false;
}

id<MTLTexture> MotionVectorPass::GetMotionVectorTexture(u64 frame_id) const noexcept {
    if (!impl->enabled || impl->failed || frame_id == 0) {
        return nil;
    }
    for (const auto& slot : impl->mv_slots) {
        if (slot.frame_id == frame_id && slot.tex != nil) {
            return slot.tex;
        }
    }
    return nil;
}

void MotionVectorPass::ReleaseResources(u64 retire_tick) {
    impl->Release(device, retire_tick);
}

void MotionVectorPass::RecordDraw(
    const RecordedDraw& draw, const Pica::Shader::Generator::VSPicaUniformData& curr_vs_pica) {
    if (!impl->enabled || impl->failed || impl->frame_invalid) {
        return;
    }
    if (!draw.depth_tex || !draw.bytecode_buf || !draw.stream_buf || !draw.uni_buf) {
        return;
    }
    // Only invalidate if the monotonic cursor actually lapped the start of *this* frame (which
    // overwrites bytes referenced by earlier draws in pending_draws), not on harmless ring wraps.
    if (!impl->have_frame_cursors) {
        impl->have_frame_cursors = true;
        impl->frame_start_stream_cursor = draw.stream_cursor;
        impl->frame_start_uni_cursor = draw.uni_cursor;
    } else if ((draw.stream_buf_size > 0 &&
                draw.stream_cursor - impl->frame_start_stream_cursor >= draw.stream_buf_size) ||
               (draw.uni_buf_size > 0 &&
                draw.uni_cursor - impl->frame_start_uni_cursor >= draw.uni_buf_size)) {
        impl->frame_invalid = true;
        ++impl->total_wraps;
        return;
    }
    ++impl->total_draws_recorded;
    if (draw.uses_alpha_test) {
        ++impl->total_alpha_test_draws;
    }
    if (draw.use_frag_depth) {
        ++impl->total_frag_depth_draws;
    }

    const MVBaseKey base_key{.prog_hash = draw.prog_hash, .geom_hash = draw.geom_hash};
    const u32 ord = impl->frame_ordinals[base_key]++;
    const MVKey full_key{
        .prog_hash = draw.prog_hash,
        .geom_hash = draw.geom_hash,
        .ordinal = ord,
    };
    impl->pending_draws.push_back(Impl::PendingEntry{
        .draw = draw,
        .key = full_key,
        .curr_uni = curr_vs_pica,
    });
}

ShadowMapParams ShadowMapParams::Build(u32 width, u32 height, bool landscape, float fov_deg,
                                      float far_near_ratio, float azimuth_deg, float elevation_deg,
                                      float center_z, float half_extent,
                                      float sky_threshold) noexcept {
    constexpr float kDegToRad = 3.14159265359f / 180.0f;
    const float az = azimuth_deg * kDegToRad;
    const float el = std::clamp(elevation_deg, 8.0f, 82.0f) * kDegToRad;
    const float ce = std::cos(el);
    const float sun_x = ce * std::cos(az);
    const float sun_y = std::sin(el);
    const float sun_z = ce * std::sin(az);
    const float sun_len = std::max(std::sqrt(sun_x * sun_x + sun_y * sun_y + sun_z * sun_z), 1e-5f);
    const float sx = sun_x / sun_len;
    const float sy = sun_y / sun_len;
    const float sz = sun_z / sun_len;

    // light_fwd points from sun toward scene (-sun_dir); smaller z = closer to sun.
    const float fx = -sx, fy = -sy, fz = -sz;
    const float ux = (std::abs(sy) > 0.95f) ? 0.0f : 0.0f;
    const float uy = (std::abs(sy) > 0.95f) ? 0.0f : 1.0f;
    const float uz = (std::abs(sy) > 0.95f) ? 1.0f : 0.0f;
    float rx = uy * fz - uz * fy;
    float ry = uz * fx - ux * fz;
    float rz = ux * fy - uy * fx;
    const float rlen = std::max(std::sqrt(rx * rx + ry * ry + rz * rz), 1e-5f);
    rx /= rlen;
    ry /= rlen;
    rz /= rlen;
    const float upx = fy * rz - fz * ry;
    const float upy = fz * rx - fx * rz;
    const float upz = fx * ry - fy * rx;

    const float aspect = static_cast<float>(width) / static_cast<float>(std::max(height, 1u));
    const float tan_y = std::tan(std::clamp(fov_deg, 15.0f, 110.0f) * 0.5f * kDegToRad);
    const float safe_extent = std::clamp(half_extent, 4.0f, 80.0f);
    const float depth_half = safe_extent * 1.9f;
    const float cz = std::clamp(center_z, 2.0f, 60.0f);
    // Texel-snap light-space ortho origin to prevent shadow-edge swimming as center_z shifts.
    const float texel_size = (2.0f * safe_extent) / static_cast<float>(kShadowMapResolution);
    const float snapped_cx = std::round((cz * rz) / texel_size) * texel_size;
    const float snapped_cy = std::round((cz * upz) / texel_size) * texel_size;

    ShadowMapParams p{};
    p.light_right[0] = rx;
    p.light_right[1] = ry;
    p.light_right[2] = rz;
    p.light_right[3] = snapped_cx;
    p.light_up[0] = upx;
    p.light_up[1] = upy;
    p.light_up[2] = upz;
    p.light_up[3] = snapped_cy;
    p.light_fwd[0] = fx;
    p.light_fwd[1] = fy;
    p.light_fwd[2] = fz;
    p.light_fwd[3] = cz * fz;
    p.tan_half_fov[0] = tan_y * aspect;
    p.tan_half_fov[1] = tan_y;
    p.far_near_ratio = std::clamp(far_near_ratio, 1.5f, 5000.0f);
    p.center_z = cz;
    p.inv_half_extent = 1.0f / safe_extent;
    p.depth_half = depth_half;
    p.inv_depth_span = 1.0f / (2.0f * depth_half);
    p.sky_threshold = std::clamp(sky_threshold, 0.5f, 0.99999f);
    p.is_landscape = landscape ? 1u : 0u;
    return p;
}

id<MTLTexture> MotionVectorPass::GetShadowMapTexture(u64 frame_id,
                                                     ShadowMapParams& out_params) const noexcept {
    if (frame_id == 0) {
        return nil;
    }
    for (const auto& slot : impl->shadow_slots) {
        if (slot.frame_id == frame_id && slot.tex != nil) {
            out_params = slot.params;
            return slot.tex;
        }
    }
    return nil;
}

id<MTLTexture> MotionVectorPass::Replay(Scheduler& scheduler, id<MTLTexture> depth_src,
                                        bool& out_scene_cut, u64* out_frame_id,
                                        bool clear_pending) {
    out_scene_cut = false;
    if (out_frame_id != nullptr) {
        *out_frame_id = 0;
    }
    if (!impl->enabled || impl->failed) {
        impl->ClearFrame();
        return nil;
    }
    if (impl->pending_draws.empty()) {
        return nil;
    }
    if (impl->frame_invalid || !depth_src) {
        impl->ClearFrame();
        return nil;
    }
    if (depth_src.storageMode == MTLStorageModeMemoryless || depth_src.sampleCount != 1 ||
        depth_src.textureType != MTLTextureType2D) {
        impl->ClearFrame();
        return nil;
    }
    const MTLPixelFormat depth_fmt = depth_src.pixelFormat;
    if (depth_fmt != MTLPixelFormatDepth32Float &&
        depth_fmt != MTLPixelFormatDepth32Float_Stencil8 &&
        depth_fmt != MTLPixelFormatDepth16Unorm) {
        impl->ClearFrame();
        return nil;
    }
    if (!impl->EnsurePipelines(device, depth_fmt)) {
        impl->ClearFrame();
        return nil;
    }
    const u32 w = static_cast<u32>(depth_src.width);
    const u32 h = static_cast<u32>(depth_src.height);
    std::size_t mv_slot_idx = 0;
    id<MTLTexture> target_mv_rt = impl->AcquireTargetSlot(device, scheduler, w, h, mv_slot_idx);
    if (!target_mv_rt) {
        impl->ClearFrame();
        return nil;
    }

    @autoreleasepool {
        using VSPicaUniformData = Pica::Shader::Generator::VSPicaUniformData;
        constexpr NSUInteger kUniStride = Common::AlignUp<NSUInteger>(sizeof(VSPicaUniformData), 16u);

        struct ResolvedDraw {
            const Impl::PendingEntry* entry{};
            const VSPicaUniformData* prev_uni{};
            u32 has_prev{};
            u32 is_static{};
            NSUInteger prev_offset{};
        };
        std::vector<ResolvedDraw> resolved;
        resolved.reserve(impl->pending_draws.size());

        std::size_t dynamic_count = 0;
        std::size_t static_count = 0;
        std::size_t unmatched_count = 0;
        NSUInteger needed_bytes = kUniStride; // slot 0 reserved for fallback zero/unused

        impl->curr_groups.clear();
        impl->curr_group_indices.clear();

        for (const auto& entry : impl->pending_draws) {
            if (entry.draw.depth_tex != depth_src) {
                continue;
            }
            const MVBaseKey base_key{
                .prog_hash = entry.key.prog_hash,
                .geom_hash = entry.key.geom_hash,
            };
            const u32 r_idx = static_cast<u32>(resolved.size());
            resolved.push_back(ResolvedDraw{.entry = &entry});
            impl->curr_groups[base_key].push_back(entry.curr_uni);
            impl->curr_group_indices[base_key].push_back(r_idx);
        }

        if (resolved.empty()) {
            impl->ClearFrame();
            return nil;
        }

        constexpr float kMaxInstanceDelta = 24.0f;
        struct VarChannel {
            u16 reg{};
            u16 ch{};
        };
        struct MatchCandidate {
            float cost{};
            u32 ci{};
            u32 pj{};
        };
        std::vector<VarChannel> var_channels;
        std::vector<MatchCandidate> candidates;
        std::vector<u8> used_c;
        std::vector<u8> used_p;

        for (const auto& [base_key, c_indices] : impl->curr_group_indices) {
            const auto pit = impl->prev_groups.find(base_key);
            if (pit == impl->prev_groups.end() || pit->second.empty()) {
                continue;
            }
            const auto& p_list = pit->second;
            const auto& c_list = impl->curr_groups[base_key];
            const std::size_t nc = c_list.size();
            const std::size_t np = p_list.size();

            if (nc == 1 && np == 1) {
                resolved[c_indices[0]].prev_uni = &p_list[0];
                continue;
            }

            // Identify individual scalar channels that vary across instances in this group so
            // shared camera matrices and global frame counters (e.g. f[65]: -32->31) never
            // poison instance matching even when another component of the same float4 varies.
            var_channels.clear();
            const std::size_t n_regs = c_list[0].f.size();
            for (std::size_t fi = 0; fi < n_regs; ++fi) {
                for (u16 ch = 0; ch < 4; ++ch) {
                    float c_min = 1e30f;
                    float c_max = -1e30f;
                    float p_min = 1e30f;
                    float p_max = -1e30f;
                    bool finite_ok = true;
                    for (std::size_t k = 0; k < nc; ++k) {
                        const float v = c_list[k].f[fi][ch];
                        if (!std::isfinite(v)) {
                            finite_ok = false;
                            break;
                        }
                        c_min = std::min(c_min, v);
                        c_max = std::max(c_max, v);
                    }
                    if (!finite_ok) {
                        var_channels.push_back(VarChannel{.reg = static_cast<u16>(fi), .ch = ch});
                        continue;
                    }
                    for (std::size_t m = 0; m < np; ++m) {
                        const float v = p_list[m].f[fi][ch];
                        if (!std::isfinite(v)) {
                            finite_ok = false;
                            break;
                        }
                        p_min = std::min(p_min, v);
                        p_max = std::max(p_max, v);
                    }
                    if (!finite_ok) {
                        var_channels.push_back(VarChannel{.reg = static_cast<u16>(fi), .ch = ch});
                        continue;
                    }
                    const float c_spread = c_max - c_min;
                    const float p_spread = p_max - p_min;
                    const float spread = std::max(c_spread, p_spread);
                    if (spread <= 1e-4f) {
                        continue;
                    }
                    // Ignore global counter wraps / stale registers from unrelated previous draws:
                    // tiny intra-frame noise riding a large jump, or a channel nearly constant in
                    // one frame while jumping > 8 units across draws in the other (e.g. f[65]/f[34]).
                    if (spread <= 2.0f) {
                        const float interval_gap =
                            std::max({0.0f, c_min - p_max, p_min - c_max});
                        if (interval_gap > 8.0f) {
                            continue;
                        }
                    } else if (std::min(c_spread, p_spread) <= 2.0f && spread > 8.0f) {
                        continue;
                    }
                    var_channels.push_back(VarChannel{.reg = static_cast<u16>(fi), .ch = ch});
                }
            }

            auto pair_cost = [&](const VSPicaUniformData& c, const VSPicaUniformData& p,
                                 float& out_cost) -> bool {
                if (c.b != p.b || std::memcmp(c.i.data(), p.i.data(), sizeof(c.i)) != 0) {
                    return false;
                }
                float sum_l1 = 0.0f;
                for (const VarChannel vc : var_channels) {
                    const float cv = c.f[vc.reg][vc.ch];
                    const float pv = p.f[vc.reg][vc.ch];
                    if (!std::isfinite(cv) || !std::isfinite(pv)) {
                        return false;
                    }
                    const float d = std::fabs(cv - pv);
                    if (d > kMaxInstanceDelta) {
                        return false;
                    }
                    sum_l1 += d;
                }
                out_cost = sum_l1;
                return true;
            };

            // Fast path when instance order is already identical (static or pure camera move).
            if (nc == np) {
                bool all_near_exact = true;
                for (std::size_t k = 0; k < nc; ++k) {
                    float cost = 0.0f;
                    if (!pair_cost(c_list[k], p_list[k], cost) || cost > 1e-3f) {
                        all_near_exact = false;
                        break;
                    }
                }
                if (all_near_exact) {
                    for (std::size_t k = 0; k < nc; ++k) {
                        resolved[c_indices[k]].prev_uni = &p_list[k];
                    }
                    continue;
                }
            }

            used_c.assign(nc, 0u);
            used_p.assign(np, 0u);
            if (nc * np <= 16384u) {
                candidates.clear();
                for (std::size_t ci = 0; ci < nc; ++ci) {
                    for (std::size_t pj = 0; pj < np; ++pj) {
                        float cost = 0.0f;
                        if (pair_cost(c_list[ci], p_list[pj], cost)) {
                            cost += 0.001f * std::fabs(static_cast<float>(ci) -
                                                       static_cast<float>(pj));
                            candidates.push_back(MatchCandidate{
                                .cost = cost,
                                .ci = static_cast<u32>(ci),
                                .pj = static_cast<u32>(pj),
                            });
                        }
                    }
                }
                std::sort(candidates.begin(), candidates.end(),
                          [](const MatchCandidate& a, const MatchCandidate& b) {
                              return a.cost < b.cost;
                          });
                for (const auto& edge : candidates) {
                    if (used_c[edge.ci] != 0u || used_p[edge.pj] != 0u) {
                        continue;
                    }
                    used_c[edge.ci] = 1u;
                    used_p[edge.pj] = 1u;
                    resolved[c_indices[edge.ci]].prev_uni = &p_list[edge.pj];
                }
            } else {
                for (std::size_t ci = 0; ci < nc; ++ci) {
                    float best_cost = 1e30f;
                    std::size_t best_pj = np;
                    for (std::size_t pj = 0; pj < np; ++pj) {
                        if (used_p[pj] != 0u) {
                            continue;
                        }
                        float cost = 0.0f;
                        if (pair_cost(c_list[ci], p_list[pj], cost) && cost < best_cost) {
                            best_cost = cost;
                            best_pj = pj;
                        }
                    }
                    if (best_pj < np) {
                        used_p[best_pj] = 1u;
                        resolved[c_indices[ci]].prev_uni = &p_list[best_pj];
                    }
                }
            }
        }

        for (auto& r : resolved) {
            const auto& entry = *r.entry;
            if (r.prev_uni != nullptr) {
                r.has_prev = 1u;
                if (AreVSPicaUniformsEqual(*r.prev_uni, entry.curr_uni)) {
                    r.is_static = 1u;
                    ++static_count;
                } else {
                    r.is_static = 0u;
                    r.prev_offset = needed_bytes;
                    needed_bytes += kUniStride;
                    ++dynamic_count;
                }
            } else {
                r.has_prev = 0u;
                ++unmatched_count;
            }
        }

        const std::size_t matched = dynamic_count + static_count;
        if (!impl->prev_groups.empty() && resolved.size() >= 12 &&
            matched * 4u < resolved.size()) {
            out_scene_cut = true;
            ++impl->total_scene_cuts;
        }

        const std::size_t slot = impl->ring_idx;
        impl->ring_idx = (impl->ring_idx + 1) % kPrevUniformRingSlots;
        id<MTLBuffer> prev_buf = impl->EnsurePrevUniformBuffer(device, scheduler, slot, needed_bytes);
        if (!prev_buf) {
            impl->prev_groups.swap(impl->curr_groups);
            impl->ClearFrame();
            return nil;
        }
        u8* prev_base = static_cast<u8*>([prev_buf contents]);
        std::memset(prev_base, 0, sizeof(VSPicaUniformData));
        for (const auto& r : resolved) {
            if (r.has_prev != 0u && r.is_static == 0u && r.prev_uni != nullptr) {
                std::memcpy(prev_base + r.prev_offset, r.prev_uni, sizeof(VSPicaUniformData));
            }
        }

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.colorAttachments[0].texture = target_mv_rt;
        rp.colorAttachments[0].loadAction = MTLLoadActionClear;
        rp.colorAttachments[0].storeAction = MTLStoreActionStore;
        rp.colorAttachments[0].clearColor = MTLClearColorMake(0.0, 0.0, 0.0, 0.0);
        rp.depthAttachment.texture = depth_src;
        rp.depthAttachment.loadAction = MTLLoadActionLoad;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        const bool has_stencil = (depth_fmt == MTLPixelFormatDepth32Float_Stencil8);
        if (has_stencil) {
            rp.stencilAttachment.texture = depth_src;
            rp.stencilAttachment.loadAction = MTLLoadActionLoad;
            rp.stencilAttachment.storeAction = MTLStoreActionStore;
        }
        RenderPassKey rkey{};
        rkey.color.texture = (__bridge void*)target_mv_rt;
        rkey.color.has_clear = true;
        rkey.depth.texture = (__bridge void*)depth_src;
        if (has_stencil) {
            rkey.stencil.texture = (__bridge void*)depth_src;
        }

        auto encode_draw = [&](id enc, bool is_mtl4, const ResolvedDraw& r) {
            const RecordedDraw& d = r.entry->draw;
            [enc setViewport:MTLViewport{d.vp_x, d.vp_y, d.vp_w, d.vp_h, d.vp_znear, d.vp_zfar}];
            [enc setScissorRect:MTLScissorRect{d.sc_x, d.sc_y, d.sc_w, d.sc_h}];
            [enc setFrontFacingWinding:static_cast<MTLWinding>(d.winding)];
            [enc setCullMode:static_cast<MTLCullMode>(d.cull_mode)];
            id<MTLRenderPipelineState> pso =
                d.use_frag_depth ? (d.use_clip_planes ? impl->pso_clip_fd : impl->pso_noclip_fd)
                                 : (d.use_clip_planes ? impl->pso_clip : impl->pso_noclip);
            [enc setRenderPipelineState:pso];
            [enc setDepthStencilState:((d.uses_alpha_test && !UseLessEqualForAlphaTest())
                                          ? impl->dss_eq
                                          : impl->dss_le)];

            const MVDrawParams params{
                .vp_w = static_cast<float>(std::max(d.vp_w, 1.0)),
                .vp_h = static_cast<float>(std::max(d.vp_h, 1.0)),
                .rt_w = static_cast<float>(std::max(w, 1u)),
                .rt_h = static_cast<float>(std::max(h, 1u)),
                .has_prev = r.has_prev,
                .is_static = r.is_static,
            };
            const MVFragParams fs_params{
                .depth_scale = d.depth_scale,
                .depth_offset = d.depth_offset,
                .depth_w_buffering = d.depth_w_buffering ? 1u : 0u,
            };
            const u32 bind_cnt = std::min<u32>(d.binding_count, 13u);
            const NSUInteger prev_off = (r.has_prev != 0u && r.is_static == 0u) ? r.prev_offset : 0u;

            if (is_mtl4) {
                if (@available(macOS 26.0, *)) {
                    id<MTL4RenderCommandEncoder> enc4 =
                        static_cast<id<MTL4RenderCommandEncoder>>(enc);
                    id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                    for (u32 b = 0; b < bind_cnt; ++b) {
                        [vt setAddress:(d.stream_buf.gpuAddress + d.binding_offsets[b]) atIndex:b];
                    }
                    for (u32 b = bind_cnt; b < 13u; ++b) {
                        [vt setAddress:d.uni_buf.gpuAddress atIndex:b];
                    }
                    [vt setAddress:(d.uni_buf.gpuAddress + d.vs_uniform_offset) atIndex:16];
                    [vt setAddress:(d.uni_buf.gpuAddress + d.vs_pica_uniform_offset) atIndex:17];
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(&d.mesh_uniforms,
                                                                    sizeof(d.mesh_uniforms))
                           atIndex:18];
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(&d.uber_vs_uni,
                                                                    sizeof(d.uber_vs_uni))
                           atIndex:20];
                    [vt setAddress:d.bytecode_buf.gpuAddress atIndex:21];
                    [vt setAddress:(prev_buf.gpuAddress + prev_off) atIndex:22];
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(&params, sizeof(params))
                           atIndex:23];
                    [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                    if (d.use_frag_depth) {
                        id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                        [ft setAddress:scheduler.WriteMetal4InlineBytes(&fs_params,
                                                                        sizeof(fs_params))
                               atIndex:0];
                        [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                    }
                    if (d.is_indexed) {
                        const NSUInteger idx_bytes =
                            static_cast<NSUInteger>(d.index_count) *
                            (static_cast<MTLIndexType>(d.index_type) == MTLIndexTypeUInt16 ? 2u
                                                                                           : 4u);
                        [enc4 drawIndexedPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                                         indexCount:d.index_count
                                          indexType:static_cast<MTLIndexType>(d.index_type)
                                        indexBuffer:(d.stream_buf.gpuAddress + d.index_offset)
                                  indexBufferLength:idx_bytes
                                      instanceCount:1
                                         baseVertex:0
                                       baseInstance:0];
                    } else {
                        [enc4 drawPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                                 vertexStart:0
                                 vertexCount:d.index_count];
                    }
                }
            } else {
                id<MTLRenderCommandEncoder> enc3 = static_cast<id<MTLRenderCommandEncoder>>(enc);
                for (u32 b = 0; b < bind_cnt; ++b) {
                    [enc3 setVertexBuffer:d.stream_buf offset:d.binding_offsets[b] atIndex:b];
                }
                for (u32 b = bind_cnt; b < 13u; ++b) {
                    [enc3 setVertexBuffer:d.uni_buf offset:0 atIndex:b];
                }
                [enc3 setVertexBuffer:d.uni_buf offset:d.vs_uniform_offset atIndex:16];
                [enc3 setVertexBuffer:d.uni_buf offset:d.vs_pica_uniform_offset atIndex:17];
                [enc3 setVertexBytes:&d.mesh_uniforms length:sizeof(d.mesh_uniforms) atIndex:18];
                [enc3 setVertexBytes:&d.uber_vs_uni length:sizeof(d.uber_vs_uni) atIndex:20];
                [enc3 setVertexBuffer:d.bytecode_buf offset:0 atIndex:21];
                [enc3 setVertexBuffer:prev_buf offset:prev_off atIndex:22];
                [enc3 setVertexBytes:&params length:sizeof(params) atIndex:23];
                if (d.use_frag_depth) {
                    [enc3 setFragmentBytes:&fs_params length:sizeof(fs_params) atIndex:0];
                }
                if (d.is_indexed) {
                    [enc3 drawIndexedPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                                     indexCount:d.index_count
                                      indexType:static_cast<MTLIndexType>(d.index_type)
                                    indexBuffer:d.stream_buf
                              indexBufferOffset:d.index_offset
                                  instanceCount:1
                                     baseVertex:0
                                   baseInstance:0];
                } else {
                    [enc3 drawPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                             vertexStart:0
                             vertexCount:d.index_count];
                }
            }
        };

        bool encoded = false;
        if (@available(macOS 26.0, *)) {
            if (scheduler.SupportsMetal4()) {
                if (id<MTL4RenderCommandEncoder> enc4 =
                        scheduler.BeginMetal4RenderPass(rkey, rp, false)) {
                    for (const auto& r : resolved) {
                        encode_draw(enc4, true, r);
                    }
                    scheduler.EndEncoding();
                    encoded = true;
                }
            }
        }
        if (!encoded) {
            if (id<MTLRenderCommandEncoder> enc3 = scheduler.BeginRenderPass(rkey, rp, false)) {
                for (const auto& r : resolved) {
                    encode_draw(enc3, false, r);
                }
                scheduler.EndEncoding();
                encoded = true;
            }
        }

        impl->prev_groups.swap(impl->curr_groups);
        if (clear_pending) {
            impl->ClearFrame();
        }

        if (encoded) {
            ++impl->total_replays;
            impl->total_draws_replayed += resolved.size();
            impl->total_matched_dynamic += dynamic_count;
            impl->total_matched_static += static_count;
            impl->total_unmatched += unmatched_count;
            const u64 fid = impl->next_mv_frame_id++;
            if (impl->next_mv_frame_id == 0) {
                impl->next_mv_frame_id = 1;
            }
            impl->mv_slots[mv_slot_idx].frame_id = fid;
            impl->mv_slot_cursor = (mv_slot_idx + 1) % kMVTargetRingSlots;
            if (out_frame_id != nullptr) {
                *out_frame_id = fid;
            }
            if (IsFIDebugLogEnabled() &&
                (impl->total_replays == 1 || (impl->total_replays % 120) == 0)) {
                LOG_INFO(Render_Metal,
                         "Geometry MV replay #{}: draws={}, dyn={}, static={}, unmatched={}, "
                         "cut={}",
                         impl->total_replays, resolved.size(), dynamic_count, static_count,
                         unmatched_count, out_scene_cut);
            }
            return target_mv_rt;
        }
        return nil;
    }
}

id<MTLTexture> MotionVectorPass::ReplayShadowMap(Scheduler& scheduler, id<MTLTexture> depth_src,
                                                 const ShadowMapParams& params,
                                                 u64* out_frame_id, bool clear_pending) {
    if (out_frame_id != nullptr) {
        *out_frame_id = 0;
    }
    if (!impl->enabled || impl->failed) {
        if (clear_pending) {
            impl->ClearFrame();
        }
        return nil;
    }
    if (impl->pending_draws.empty()) {
        return nil;
    }
    if (impl->frame_invalid || !depth_src) {
        if (clear_pending) {
            impl->ClearFrame();
        }
        return nil;
    }
    if (!impl->EnsureShadowPipeline(device)) {
        if (clear_pending) {
            impl->ClearFrame();
        }
        return nil;
    }
    std::size_t slot_idx = 0;
    id<MTLTexture> shadow_tex = impl->AcquireShadowSlot(device, scheduler, slot_idx);
    if (!shadow_tex) {
        if (clear_pending) {
            impl->ClearFrame();
        }
        return nil;
    }

    @autoreleasepool {
        std::vector<const Impl::PendingEntry*> opaque_casters;
        std::vector<const Impl::PendingEntry*> alpha_casters;
        opaque_casters.reserve(impl->pending_draws.size());
        const bool can_alpha_test = (impl->pso_shadow_alpha != nil);
        for (const auto& entry : impl->pending_draws) {
            if (entry.draw.depth_tex == depth_src && entry.draw.writes_depth &&
                std::max(entry.draw.vp_w, entry.draw.vp_h) >= 300.0) {
                if (entry.draw.uses_alpha_test && entry.draw.alpha_test_func == 0u) {
                    continue; // CompareFunc::Never
                }
                if (can_alpha_test && entry.draw.shadow_alpha_ready &&
                    entry.draw.tex0_tex != nil && entry.draw.tex0_samp != nil) {
                    alpha_casters.push_back(&entry);
                } else {
                    opaque_casters.push_back(&entry);
                }
            }
        }
        const std::size_t total_casters = opaque_casters.size() + alpha_casters.size();
        if (total_casters == 0) {
            if (clear_pending) {
                impl->ClearFrame();
            }
            return nil;
        }

        MTLRenderPassDescriptor* rp = [MTLRenderPassDescriptor renderPassDescriptor];
        rp.depthAttachment.texture = shadow_tex;
        rp.depthAttachment.loadAction = MTLLoadActionClear;
        rp.depthAttachment.storeAction = MTLStoreActionStore;
        rp.depthAttachment.clearDepth = 1.0;

        RenderPassKey rkey{};
        rkey.depth.texture = (__bridge void*)shadow_tex;
        rkey.depth.has_clear = true;

        auto encode_caster = [&](id enc, bool is_mtl4, bool use_alpha,
                                 const Impl::PendingEntry* entry) {
            const RecordedDraw& d = entry->draw;
            ShadowDrawParams sp{};
            std::memcpy(sp.light_right, params.light_right, sizeof(sp.light_right));
            std::memcpy(sp.light_up, params.light_up, sizeof(sp.light_up));
            std::memcpy(sp.light_fwd, params.light_fwd, sizeof(sp.light_fwd));
            sp.tan_half_fov[0] = params.tan_half_fov[0];
            sp.tan_half_fov[1] = params.tan_half_fov[1];
            sp.far_near_ratio = params.far_near_ratio;
            sp.center_z = params.center_z;
            sp.inv_half_extent = params.inv_half_extent;
            sp.depth_half = params.depth_half;
            sp.inv_depth_span = params.inv_depth_span;
            sp.depth_scale = d.depth_scale;
            sp.depth_offset = d.depth_offset;
            sp.sky_threshold = params.sky_threshold;
            sp.is_landscape = params.is_landscape;
            sp.use_hw_depth = d.use_hw_depth ? 1u : 0u;
            sp.depth_w_buffering = d.depth_w_buffering ? 1u : 0u;

            ShadowAlphaParams ap{};
            ap.func = d.alpha_test_func;
            ap.ref = d.alpha_test_ref;
            ap.flags = d.tex0_flags;
            ap.alpha_scale = std::max(d.alpha_scale, 1u);

            const u32 bind_cnt = std::min<u32>(d.binding_count, 13u);
            if (is_mtl4) {
                if (@available(macOS 26.0, *)) {
                    id<MTL4RenderCommandEncoder> enc4 =
                        static_cast<id<MTL4RenderCommandEncoder>>(enc);
                    id<MTL4ArgumentTable> vt = scheduler.GetMetal4VertexArgTable();
                    for (u32 b = 0; b < bind_cnt; ++b) {
                        [vt setAddress:(d.stream_buf.gpuAddress + d.binding_offsets[b]) atIndex:b];
                    }
                    for (u32 b = bind_cnt; b < 13u; ++b) {
                        [vt setAddress:d.uni_buf.gpuAddress atIndex:b];
                    }
                    [vt setAddress:(d.uni_buf.gpuAddress + d.vs_uniform_offset) atIndex:16];
                    [vt setAddress:(d.uni_buf.gpuAddress + d.vs_pica_uniform_offset) atIndex:17];
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(&d.mesh_uniforms,
                                                                    sizeof(d.mesh_uniforms))
                           atIndex:18];
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(&d.uber_vs_uni,
                                                                    sizeof(d.uber_vs_uni))
                           atIndex:20];
                    [vt setAddress:d.bytecode_buf.gpuAddress atIndex:21];
                    [vt setAddress:scheduler.WriteMetal4InlineBytes(&sp, sizeof(sp)) atIndex:22];
                    [enc4 setArgumentTable:vt atStages:MTLRenderStageVertex];
                    if (use_alpha) {
                        id<MTL4ArgumentTable> ft = scheduler.GetMetal4FragArgTable();
                        [ft setTexture:d.tex0_tex.gpuResourceID atIndex:0];
                        [ft setSamplerState:d.tex0_samp.gpuResourceID atIndex:0];
                        [ft setAddress:scheduler.WriteMetal4InlineBytes(&ap, sizeof(ap)) atIndex:0];
                        [enc4 setArgumentTable:ft atStages:MTLRenderStageFragment];
                    }
                    if (d.is_indexed) {
                        const NSUInteger idx_bytes =
                            static_cast<NSUInteger>(d.index_count) *
                            (static_cast<MTLIndexType>(d.index_type) == MTLIndexTypeUInt16 ? 2u
                                                                                           : 4u);
                        [enc4 drawIndexedPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                                         indexCount:d.index_count
                                          indexType:static_cast<MTLIndexType>(d.index_type)
                                        indexBuffer:(d.stream_buf.gpuAddress + d.index_offset)
                                  indexBufferLength:idx_bytes
                                      instanceCount:1
                                         baseVertex:0
                                       baseInstance:0];
                    } else {
                        [enc4 drawPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                                 vertexStart:0
                                 vertexCount:d.index_count];
                    }
                }
            } else {
                id<MTLRenderCommandEncoder> enc3 = static_cast<id<MTLRenderCommandEncoder>>(enc);
                for (u32 b = 0; b < bind_cnt; ++b) {
                    [enc3 setVertexBuffer:d.stream_buf offset:d.binding_offsets[b] atIndex:b];
                }
                for (u32 b = bind_cnt; b < 13u; ++b) {
                    [enc3 setVertexBuffer:d.uni_buf offset:0 atIndex:b];
                }
                [enc3 setVertexBuffer:d.uni_buf offset:d.vs_uniform_offset atIndex:16];
                [enc3 setVertexBuffer:d.uni_buf offset:d.vs_pica_uniform_offset atIndex:17];
                [enc3 setVertexBytes:&d.mesh_uniforms length:sizeof(d.mesh_uniforms) atIndex:18];
                [enc3 setVertexBytes:&d.uber_vs_uni length:sizeof(d.uber_vs_uni) atIndex:20];
                [enc3 setVertexBuffer:d.bytecode_buf offset:0 atIndex:21];
                [enc3 setVertexBytes:&sp length:sizeof(sp) atIndex:22];
                if (use_alpha) {
                    [enc3 setFragmentTexture:d.tex0_tex atIndex:0];
                    [enc3 setFragmentSamplerState:d.tex0_samp atIndex:0];
                    [enc3 setFragmentBytes:&ap length:sizeof(ap) atIndex:0];
                }
                if (d.is_indexed) {
                    [enc3 drawIndexedPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                                     indexCount:d.index_count
                                      indexType:static_cast<MTLIndexType>(d.index_type)
                                    indexBuffer:d.stream_buf
                              indexBufferOffset:d.index_offset
                                  instanceCount:1
                                     baseVertex:0
                                   baseInstance:0];
                } else {
                    [enc3 drawPrimitives:static_cast<MTLPrimitiveType>(d.primitive_type)
                             vertexStart:0
                             vertexCount:d.index_count];
                }
            }
        };

        auto setup_state = [&](id enc) {
            [enc setViewport:MTLViewport{0.0, 0.0, static_cast<double>(kShadowMapResolution),
                                         static_cast<double>(kShadowMapResolution), 0.0, 1.0}];
            [enc setScissorRect:MTLScissorRect{0, 0, kShadowMapResolution, kShadowMapResolution}];
            [enc setDepthStencilState:impl->dss_shadow];
            [enc setCullMode:MTLCullModeNone];
            [enc setDepthBias:1.5f slopeScale:2.0f clamp:0.02f];
        };

        auto encode_all = [&](id enc, bool is_mtl4) {
            setup_state(enc);
            if (!opaque_casters.empty()) {
                [enc setRenderPipelineState:impl->pso_shadow];
                for (const auto* entry : opaque_casters) {
                    encode_caster(enc, is_mtl4, false, entry);
                }
            }
            if (!alpha_casters.empty()) {
                [enc setRenderPipelineState:impl->pso_shadow_alpha];
                for (const auto* entry : alpha_casters) {
                    encode_caster(enc, is_mtl4, true, entry);
                }
            }
        };

        bool encoded = false;
        if (@available(macOS 26.0, *)) {
            if (scheduler.SupportsMetal4()) {
                if (id<MTL4RenderCommandEncoder> enc4 =
                        scheduler.BeginMetal4RenderPass(rkey, rp, false)) {
                    encode_all(enc4, true);
                    scheduler.EndEncoding();
                    encoded = true;
                }
            }
        }
        if (!encoded) {
            if (id<MTLRenderCommandEncoder> enc3 = scheduler.BeginRenderPass(rkey, rp, false)) {
                encode_all(enc3, false);
                scheduler.EndEncoding();
                encoded = true;
            }
        }

        if (clear_pending) {
            impl->ClearFrame();
        }
        if (encoded) {
            ++impl->total_shadow_replays;
            impl->total_shadow_draws += total_casters;
            const u64 fid = impl->next_shadow_frame_id++;
            if (impl->next_shadow_frame_id == 0) {
                impl->next_shadow_frame_id = 1;
            }
            impl->shadow_slots[slot_idx].frame_id = fid;
            impl->shadow_slots[slot_idx].params = params;
            impl->shadow_slot_cursor = (slot_idx + 1) % kShadowTargetRingSlots;
            if (out_frame_id != nullptr) {
                *out_frame_id = fid;
            }
            return shadow_tex;
        }
        return nil;
    }
}

} // namespace Metal
