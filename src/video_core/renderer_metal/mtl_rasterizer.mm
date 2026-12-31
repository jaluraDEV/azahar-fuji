// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstdlib>
#include <cstring>
#include <list>
#include <unordered_map>
#include "common/alignment.h"
#include "common/bit_set.h"
#include "common/hash.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/loader/loader.h"
#include "core/memory.h"
#include "video_core/pica/pica_core.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_depth_enhancer.h"
#include "video_core/renderer_metal/mtl_motion_vectors.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/pica_to_mtl.h"
#include "video_core/renderer_metal/renderer_metal.h"
#include "video_core/shader/generator/msl_fs_shader_gen.h"
#include "video_core/texture/texture_decode.h"

namespace Metal {

namespace {

using TriangleTopology = Pica::PipelineRegs::TriangleTopology;
using VideoCore::SurfaceType;
using namespace Common::Literals;
using namespace Pica::Shader::Generator;

constexpr u64 STREAM_BUFFER_SIZE = 64_MiB;
constexpr u64 UNIFORM_BUFFER_SIZE = 24_MiB;
constexpr u64 TEXTURE_BUFFER_SIZE = 8_MiB;
constexpr u32 VERTEX_STRIDE_ALIGNMENT = 4u;

u64 ComputeAlignedLoaderBytes(u32 byte_count, u32 vertex_num) {
    const u32 aligned_stride = Common::AlignUp<u32>(byte_count, VERTEX_STRIDE_ALIGNMENT);
    return Common::AlignUp<u64>(static_cast<u64>(aligned_stride) * vertex_num, 4ull);
}

template <typename CacheT, typename RuntimeT, typename MetricsT>
void FlushVertexLoaderRegion(PAddr data_addr, u32 data_size, CacheT& res_cache, RuntimeT& runtime,
                             MetricsT& perf_metrics) {
    if (data_size == 0) {
        return;
    }
    ++perf_metrics.flush_from_upload_va;
    typename RuntimeT::DownloadCallerScope caller_scope{
        runtime, RuntimeT::DownloadCaller::UploadVertexArray};
    res_cache.FlushRegion(data_addr, data_size);
}

template <typename RegsT, typename VertexInfoT, typename CacheT, typename RuntimeT,
          typename MetricsT>
void FlushVertexArrayForFallback(const RegsT& regs, const VertexInfoT& vertex_info,
                                 CacheT& res_cache, RuntimeT& runtime, MetricsT& perf_metrics) {
    const u32 vs_input_index_min = vertex_info.vs_input_index_min;
    const u32 vs_input_index_max = vertex_info.vs_input_index_max;
    if (regs.pipeline.num_vertices == 0 || vs_input_index_max < vs_input_index_min) {
        return;
    }

    const u64 vertex_num_64 =
        static_cast<u64>(vs_input_index_max) - static_cast<u64>(vs_input_index_min) + 1ull;
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const PAddr base_address = vertex_attributes.GetPhysicalBaseAddress();

    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        const u64 offset_64 =
            static_cast<u64>(vs_input_index_min) * static_cast<u64>(loader.byte_count);
        const u64 data_addr_64 =
            static_cast<u64>(base_address) + static_cast<u64>(loader.data_offset) + offset_64;
        const u64 data_size_64 = static_cast<u64>(loader.byte_count) * vertex_num_64;
        constexpr u64 u32_limit = static_cast<u64>(~u32{0});
        if (data_size_64 == 0 || data_size_64 > u32_limit ||
            data_addr_64 > u32_limit - data_size_64) {
            continue;
        }

        FlushVertexLoaderRegion(static_cast<PAddr>(data_addr_64), static_cast<u32>(data_size_64),
                                res_cache, runtime, perf_metrics);
    }
}

struct IndexDrawParams {
    bool is_indexed{};
    u32 count{};
    u64 index_offset{};
    MTLIndexType index_type{MTLIndexTypeUInt16};
    MTLPrimitiveType primitive_type{MTLPrimitiveTypeTriangle};
    s32 base_vertex{};
};

enum class BufferStage {
    Fragment,
    Vertex,
    Mesh,
    Object,
};

template <BufferStage Stage, std::size_t N>
inline void BindBufferCached(id<MTLRenderCommandEncoder> encoder,
                             std::array<RenderEncoderStateCache::BufferSlot, N>& cache,
                             id<MTLBuffer> buf, u64 offset, u32 index) noexcept {
    const void* buf_ptr = (__bridge const void*)buf;
    auto& slot = cache[index];
    if (slot.valid && slot.buffer == buf_ptr) {
        if (slot.offset == offset) {
            return;
        }
        slot.offset = offset;
        if constexpr (Stage == BufferStage::Fragment) {
            [encoder setFragmentBufferOffset:offset atIndex:index];
        } else if constexpr (Stage == BufferStage::Vertex) {
            [encoder setVertexBufferOffset:offset atIndex:index];
        } else if constexpr (Stage == BufferStage::Mesh) {
            [encoder setMeshBufferOffset:offset atIndex:index];
        } else {
            [encoder setObjectBufferOffset:offset atIndex:index];
        }
        return;
    }
    slot.buffer = buf_ptr;
    slot.offset = offset;
    slot.valid = true;
    if constexpr (Stage == BufferStage::Fragment) {
        [encoder setFragmentBuffer:buf offset:offset atIndex:index];
    } else if constexpr (Stage == BufferStage::Vertex) {
        [encoder setVertexBuffer:buf offset:offset atIndex:index];
    } else if constexpr (Stage == BufferStage::Mesh) {
        [encoder setMeshBuffer:buf offset:offset atIndex:index];
    } else {
        [encoder setObjectBuffer:buf offset:offset atIndex:index];
    }
}

template <std::size_t N>
inline void BindBufferCachedMTL4(id<MTL4ArgumentTable> table,
                                 std::array<RenderEncoderStateCache::BufferSlot, N>& cache,
                                 id<MTLBuffer> buf, u64 offset, u32 index) noexcept
    API_AVAILABLE(macos(26.0)) {
    const void* buf_ptr = (__bridge const void*)buf;
    auto& slot = cache[index];
    if (slot.valid && slot.buffer == buf_ptr && slot.offset == offset) {
        return;
    }
    slot.buffer = buf_ptr;
    slot.offset = offset;
    slot.valid = true;
    [table setAddress:(buf.gpuAddress + offset) atIndex:index];
}

bool IsFIDebugLogEnabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("AZAHAR_METAL_FI_DEBUG");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

void ResolveSubdivSettings(u32& out_level, float& out_strength) noexcept {
    bool enabled = Settings::values.enable_metal_enhanced.GetValue() &&
                   Settings::values.enhanced_subdiv_enabled.GetValue();
    u32 level = std::clamp<u32>(Settings::values.enhanced_subdiv_level.GetValue(), 1u, 3u);
    float strength = std::clamp(Settings::values.enhanced_subdiv_strength.GetValue(), 0.0f, 1.0f);

    static const int env_level = []() -> int {
        const char* env = std::getenv("AZAHAR_METAL_SUBDIV_LEVEL");
        if (env == nullptr || env[0] == '\0') {
            return -1;
        }
        return std::clamp(std::atoi(env), 0, 3);
    }();
    static const float env_strength = []() -> float {
        const char* env = std::getenv("AZAHAR_METAL_SUBDIV_STRENGTH");
        if (env == nullptr || env[0] == '\0') {
            return -1.0f;
        }
        return std::clamp(static_cast<float>(std::atof(env)), 0.0f, 1.0f);
    }();

    if (env_level >= 0) {
        enabled = (env_level > 0);
        level = static_cast<u32>(env_level);
    }
    if (env_strength >= 0.0f) {
        strength = env_strength;
    }

    if (!enabled || level == 0u || strength <= 1e-4f) {
        out_level = 0u;
        out_strength = 0.0f;
        return;
    }
    out_level = level;
    out_strength = strength;
}

bool HasSubdivNormalAndViewSemantics(const Pica::RegsInternal& regs) noexcept {
    bool has_quat = false;
    bool has_view = false;
    const u32 vs_out_total = std::min<u32>(regs.rasterizer.vs_output_total & 7u, 7u);
    for (u32 s = 0; s < vs_out_total; ++s) {
        const auto& am = regs.rasterizer.vs_output_attributes[s];
        const std::array<u32, 4> sm{
            static_cast<u32>(am.map_x.Value()),
            static_cast<u32>(am.map_y.Value()),
            static_cast<u32>(am.map_z.Value()),
            static_cast<u32>(am.map_w.Value()),
        };
        for (u32 c : sm) {
            if (c >= 0x04u && c <= 0x07u) {
                has_quat = true;
            }
            if (c >= 0x12u && c <= 0x14u) {
                has_view = true;
            }
        }
    }
    return has_quat && has_view;
}

} // namespace

struct RasterizerMetal::Impl {
    id<MTLTexture> null_2d_tex = nil;
    id<MTLTexture> null_cube_tex = nil;
    id<MTLSamplerState> null_sampler = nil;
    id<MTLTexture> dummy_shadow_tex = nil;

    void RefreshNullObjects(RasterizerCache& res_cache, PipelineCache& pipeline_cache) {
        if (null_2d_tex == nil) {
            null_2d_tex = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Handle();
        }
        if (null_cube_tex == nil) {
            null_cube_tex = res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID).Handle();
        }
        if (dummy_shadow_tex == nil) {
            dummy_shadow_tex = (__bridge id<MTLTexture>)pipeline_cache.DummyShadowTexture();
        }
        null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID).Handle();
    }

    struct DepthLink {
        PAddr color_addr = 0;
        PAddr color_end = 0;
        __weak id<MTLTexture> depth_tex = nil;
        u32 width = 0;
        u32 height = 0;
        bool flip_y = false;
        bool has_depth_write = false;
        u64 mv_frame_id = 0;
        u64 shadow_frame_id = 0;
        bool mv_scene_cut = false;
    };
    std::unordered_map<PAddr, DepthLink> color_depth_links;
    __weak id<MTLTexture> active_top_depth_tex = nil;
    __weak id<MTLTexture> last_top_mv_depth_tex = nil;
    PAddr last_top_mv_src_addr = 0;
    u64 last_top_mv_frame_id = 0;
    u64 last_top_shadow_frame_id = 0;
    bool last_top_mv_scene_cut = false;
    bool top_mv_replayed_this_frame = false;
    float shadow_center_z = 11.0f;
    float shadow_half_extent = 19.0f;
    u32 depth_log_draw_count = 0;
    u32 depth_log_xfer_count = 0;
    u32 depth_log_disp_count = 0;
    std::unique_ptr<MotionVectorPass> motion_vectors;
    Pica::Shader::Generator::VSPicaUniformData last_vs_pica{};
    bool has_last_vs_pica = false;

    const DepthLink* FindDepthLink(PAddr addr) const noexcept {
        if (const auto it = color_depth_links.find(addr);
            it != color_depth_links.end() && it->second.depth_tex != nil) {
            return &it->second;
        }
        const DepthLink* best = nullptr;
        u32 best_delta = ~0u;
        for (const auto& [key, link] : color_depth_links) {
            if (addr >= link.color_addr && addr < link.color_end && link.depth_tex != nil) {
                const u32 delta = addr - link.color_addr;
                if (delta < best_delta) {
                    best = &link;
                    best_delta = delta;
                }
            }
        }
        return best;
    }

    const DepthLink* FindExactDepthLink(PAddr addr) const noexcept {
        if (const auto it = color_depth_links.find(addr);
            it != color_depth_links.end() && it->second.depth_tex != nil) {
            return &it->second;
        }
        return nullptr;
    }

    void InvalidateNullObjects() noexcept {
        null_2d_tex = nil;
        null_cube_tex = nil;
        null_sampler = nil;
        dummy_shadow_tex = nil;
        color_depth_links.clear();
    }

    struct BytecodeCacheEntry {
        id<MTLBuffer> buffer = nil;
        std::list<u64>::iterator lru_it;
    };
    static constexpr std::size_t kMaxBytecodeBuffers = 128;
    std::unordered_map<u64, BytecodeCacheEntry> bytecode_cache;
    const Device* device_ptr = nullptr;
    Scheduler* scheduler_ptr = nullptr;
    std::list<u64> bytecode_lru;

    id<MTLBuffer> GetOrCreateBytecodeBuffer(id<MTLDevice> dev, Pica::ShaderSetup& setup,
                                            u32& out_prog_size, u32& out_swiz_offset,
                                            u32& out_swiz_size) {
        out_prog_size = std::min<u32>(setup.GetBiggestProgramSize(), Pica::MAX_PROGRAM_CODE_LENGTH);
        out_swiz_size = std::min<u32>(setup.GetBiggestSwizzleSize(), Pica::MAX_SWIZZLE_DATA_LENGTH);
        out_swiz_offset = out_prog_size;
        const u64 key = Common::HashCombine(setup.GetProgramCodeHash(), setup.GetSwizzleDataHash());
        if (const auto it = bytecode_cache.find(key); it != bytecode_cache.end()) {
            bytecode_lru.splice(bytecode_lru.begin(), bytecode_lru, it->second.lru_it);
            return it->second.buffer;
        }
        const u32 total_words = std::max<u32>(out_prog_size + out_swiz_size, 4u);
        const NSUInteger byte_len = static_cast<NSUInteger>(total_words) * sizeof(u32);
        id<MTLBuffer> buf = [dev newBufferWithLength:byte_len options:MTLResourceStorageModeShared];
        if (buf == nil) {
            return nil;
        }
        auto* dst = static_cast<u32*>([buf contents]);
        std::memset(dst, 0, byte_len);
        if (out_prog_size > 0) {
            std::memcpy(dst, setup.GetProgramCode().data(), out_prog_size * sizeof(u32));
        }
        if (out_swiz_size > 0) {
            std::memcpy(dst + out_swiz_offset, setup.GetSwizzleData().data(),
                        out_swiz_size * sizeof(u32));
        }
        if (device_ptr != nullptr) {
            device_ptr->AddResidencyAllocation(buf);
        }
        if (bytecode_cache.size() >= kMaxBytecodeBuffers) {
            const u64 evict_key = bytecode_lru.back();
            bytecode_lru.pop_back();
            if (const auto ev_it = bytecode_cache.find(evict_key); ev_it != bytecode_cache.end()) {
                if (device_ptr != nullptr && ev_it->second.buffer != nil) {
                    const u64 retire_tick =
                        scheduler_ptr != nullptr ? scheduler_ptr->CurrentTick() : 0;
                    device_ptr->RemoveResidencyAllocation(ev_it->second.buffer, retire_tick);
                }
                bytecode_cache.erase(ev_it);
            }
        }
        bytecode_lru.push_front(key);
        bytecode_cache.emplace(key,
                               BytecodeCacheEntry{.buffer = buf, .lru_it = bytecode_lru.begin()});
        return buf;
    }
};

RasterizerMetal::RasterizerMetal(Memory::MemorySystem& memory_, Pica::PicaCore& pica_,
                                 VideoCore::CustomTexManager& custom_tex_manager,
                                 VideoCore::RendererBase& renderer, const Device& device_,
                                 Scheduler& scheduler_, TextureRuntime& runtime_)
    : RasterizerAccelerated{memory_, pica_}, device{device_}, scheduler{scheduler_},
      runtime{runtime_}, res_cache{memory_, custom_tex_manager, runtime_, regs, renderer},
      pipeline_cache{device_, scheduler_},
      stream_buffer{device_, scheduler_, STREAM_BUFFER_SIZE, "MetalVertexStream", false},
      uniform_buffer{device_, scheduler_, UNIFORM_BUFFER_SIZE, "MetalUniformStream", false},
      texture_buffer{device_, scheduler_, TEXTURE_BUFFER_SIZE, "MetalTextureBuffer", false},
      texture_lf_buffer{device_, scheduler_, TEXTURE_BUFFER_SIZE, "MetalTextureLFBuffer", false},
      impl{std::make_unique<Impl>()} {
    impl->device_ptr = &device;
    impl->scheduler_ptr = &scheduler;
    impl->motion_vectors = std::make_unique<MotionVectorPass>(device);
    uniform_buffer_alignment = device.GetUniformBufferAlignment();
    uniform_size_aligned_vs_pica =
        Common::AlignUp<u32>(sizeof(VSPicaUniformData), uniform_buffer_alignment);
    uniform_size_aligned_vs = Common::AlignUp<u32>(sizeof(VSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_fs = Common::AlignUp<u32>(sizeof(FSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_mesh =
        Common::AlignUp<u32>(sizeof(MSL::MeshDrawUniforms), uniform_buffer_alignment);
}

RasterizerMetal::~RasterizerMetal() {
    if (impl && impl->motion_vectors) {
        impl->motion_vectors->ReleaseResources(0);
        impl->motion_vectors.reset();
    }
    if (impl && impl->device_ptr != nullptr) {
        const u64 retire_tick = scheduler.CurrentTick();
        for (const auto& [key, entry] : impl->bytecode_cache) {
            if (entry.buffer != nil) {
                impl->device_ptr->RemoveResidencyAllocation(entry.buffer, retire_tick);
            }
        }
        impl->bytecode_cache.clear();
        impl->bytecode_lru.clear();
    }
    LOG_INFO(Render_Metal,
             "Metal Rasterizer perf summary: draws_total={} (hw_vs={}, mesh={}, mesh_gs={}, "
             "cpu_fallback={}), uber={} (hw_bridge={}, uber_vs={}), depth_mode=(early_z={}, "
             "frag_depth={}, no_depth_att={}), sb_stalls=(stream={}, uniform={}, texture={}), "
             "flushes=(region={}, invalidate={}, inv_reg={}, inv_le8={}, upload_va={}, var_prim={}, "
             "load_fb={}), sw_blitter_fallbacks=(display_transfer={}, texture_copy={})",
             perf_metrics.draws_total, perf_metrics.draws_hw_vs, perf_metrics.draws_mesh,
             perf_metrics.draws_mesh_gs, perf_metrics.draws_cpu_fallback, perf_metrics.draws_uber,
             perf_metrics.draws_hw_uber_bridge, perf_metrics.draws_uber_vs,
             perf_metrics.draws_early_z, perf_metrics.draws_frag_depth,
             perf_metrics.draws_no_depth_att, stream_buffer.GetWaitStalls(),
             uniform_buffer.GetWaitStalls(),
             texture_buffer.GetWaitStalls() + texture_lf_buffer.GetWaitStalls(),
             perf_metrics.flush_region_calls, perf_metrics.flush_invalidate_calls,
             perf_metrics.invalidate_region_calls, perf_metrics.invalidate_region_le8,
             perf_metrics.flush_from_upload_va, perf_metrics.flush_from_var_prim,
             perf_metrics.flush_from_load_fb, perf_metrics.display_transfer_sw_fallbacks,
             perf_metrics.texture_copy_sw_fallbacks);
}

void RasterizerMetal::TickFrame() {
    res_cache.TickFrame();
    pipeline_cache.TickFrame();
    impl->RefreshNullObjects(res_cache, pipeline_cache);
}

void RasterizerMetal::LoadDefaultDiskResources(const std::atomic_bool& stop_loading,
                                               const VideoCore::DiskResourceLoadCallback& callback) {
    u64 program_id{};
    if (Core::System::GetInstance().GetAppLoader().ReadProgramId(program_id) !=
        Loader::ResultStatus::Success) {
        program_id = 0;
    }

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Prepare, 0, 0, "");
    }

    pipeline_cache.SetAccurateMul(accurate_mul);
    pipeline_cache.SetAccurateColorTruncation(accurate_color_truncation);
    pipeline_cache.LoadCache(program_id, stop_loading, callback);

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Complete, 0, 0, "");
    }
}

void RasterizerMetal::SwitchDiskResources(u64 title_id) {
    pipeline_cache.SetAccurateMul(accurate_mul);
    pipeline_cache.SetAccurateColorTruncation(accurate_color_truncation);
    pipeline_cache.SwitchCache(title_id, switch_disk_resources_callback);
}

void RasterizerMetal::SyncPipelineState() {
    // Rasterization
    const bool is_flipped = regs.framebuffer.framebuffer.IsFlipped();
    pipeline_info.rasterization.cull_mode.Assign(regs.rasterizer.cull_mode);
    pipeline_info.rasterization.topology.Assign(regs.pipeline.triangle_topology);
    pipeline_info.rasterization.flip_viewport.Assign(is_flipped ? 1u : 0u);

    // Blending / LogicOp
    const auto& om = regs.framebuffer.output_merger;
    const auto& ab = om.alpha_blending;
    pipeline_info.blending.alphablend_enable = om.alphablend_enable != 0;
    pipeline_info.blending.logic_op = om.logic_op.Value();
    pipeline_info.blending.color_blend_eq = ab.blend_equation_rgb.Value();
    pipeline_info.blending.alpha_blend_eq = ab.blend_equation_a.Value();
    pipeline_info.blending.src_color_blend_factor = ab.factor_source_rgb.Value();
    pipeline_info.blending.dst_color_blend_factor = ab.factor_dest_rgb.Value();
    pipeline_info.blending.src_alpha_blend_factor = ab.factor_source_a.Value();
    pipeline_info.blending.dst_alpha_blend_factor = ab.factor_dest_a.Value();
    pipeline_info.blending.shader_blend_or_logic_op =
        pipeline_cache.NeedsShaderBlendOrLogicOp(regs);

    if (!pipeline_info.blending.alphablend_enable &&
        pipeline_info.blending.logic_op == Pica::FramebufferRegs::LogicOp::NoOp) {
        pipeline_info.blending.color_write_mask = 0;
        pipeline_info.blending.shader_blend_or_logic_op = false;
    } else {
        pipeline_info.blending.color_write_mask =
            regs.framebuffer.framebuffer.allow_color_write != 0
                ? ((om.depth_color_mask >> 8) & 0xFu)
                : 0u;
    }

    dynamic_info.blend_color = om.blend_const.raw;

    // Depth & Stencil
    const auto& stencil = om.stencil_test;
    const bool stencil_enable =
        stencil.enable != 0 &&
        regs.framebuffer.framebuffer.depth_format == Pica::FramebufferRegs::DepthFormat::D24S8;
    pipeline_info.depth_stencil.stencil_test_enable.Assign(stencil_enable ? 1u : 0u);
    pipeline_info.depth_stencil.stencil_fail_op.Assign(stencil.action_stencil_fail);
    pipeline_info.depth_stencil.stencil_pass_op.Assign(stencil.action_depth_pass);
    pipeline_info.depth_stencil.stencil_depth_fail_op.Assign(stencil.action_depth_fail);
    pipeline_info.depth_stencil.stencil_compare_op.Assign(stencil.func);
    pipeline_info.depth_stencil.stencil_compare_mask.Assign(stencil.input_mask);
    pipeline_info.depth_stencil.stencil_write_mask.Assign(
        regs.framebuffer.framebuffer.allow_depth_stencil_write != 0
            ? static_cast<u32>(stencil.write_mask)
            : 0u);
    dynamic_info.stencil_reference = stencil.reference_value;

    const bool depth_test_enabled = om.depth_test_enable == 1 || om.depth_write_enable == 1;
    const auto depth_compare_op =
        om.depth_test_enable == 1 ? om.depth_test_func.Value()
                                  : Pica::FramebufferRegs::CompareFunc::Always;
    const bool depth_write_enabled =
        regs.framebuffer.framebuffer.allow_depth_stencil_write != 0 && om.depth_write_enable != 0;
    pipeline_info.depth_stencil.depth_test_enable.Assign(depth_test_enabled ? 1u : 0u);
    pipeline_info.depth_stencil.depth_compare_op.Assign(depth_compare_op);
    pipeline_info.depth_stencil.depth_write_enable.Assign(depth_write_enabled ? 1u : 0u);
}

void RasterizerMetal::SyncDrawState() {
    SyncDrawUniforms();
    SyncPipelineState();
}

void RasterizerMetal::BuildVertexLayout() {
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    VertexLayout& layout = pipeline_info.vertex_layout;
    layout.binding_count = 0;
    layout.attribute_count = 16;
    enable_attributes.fill(false);

    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        u32 offset = 0;
        for (u32 comp = 0; comp < loader.component_count && comp < 12; ++comp) {
            const u32 attribute_index = loader.GetComponent(comp);
            if (attribute_index >= 12) {
                offset = Common::AlignUp(offset, 4u);
                offset += (attribute_index - 11u) * 4u;
                continue;
            }

            const u32 size = vertex_attributes.GetNumElements(attribute_index);
            if (size == 0) {
                continue;
            }

            offset =
                Common::AlignUp(offset, vertex_attributes.GetElementSizeInBytes(attribute_index));
            const u32 input_reg = regs.vs.GetRegisterForAttribute(attribute_index);
            const auto format = vertex_attributes.GetFormat(attribute_index);

            VertexAttribute& attribute = layout.attributes[input_reg];
            attribute.binding.Assign(layout.binding_count);
            attribute.location.Assign(input_reg);
            attribute.offset.Assign(offset);
            attribute.type.Assign(format);
            attribute.size.Assign(size);

            enable_attributes[input_reg] = true;
            offset += vertex_attributes.GetStride(attribute_index);
        }

        VertexBinding& binding = layout.bindings[layout.binding_count];
        binding.binding.Assign(layout.binding_count++);
        binding.fixed.Assign(0);
        binding.byte_count.Assign(loader.byte_count);
    }

    u32 fixed_offset = sizeof(Common::Vec4f);
    for (u32 i = 0; i < 16; ++i) {
        if (vertex_attributes.IsDefaultAttribute(i)) {
            const u32 reg = regs.vs.GetRegisterForAttribute(i);
            if (!enable_attributes[reg]) {
                VertexAttribute& attribute = layout.attributes[reg];
                attribute.binding.Assign(layout.binding_count);
                attribute.location.Assign(reg);
                attribute.offset.Assign(fixed_offset);
                attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
                attribute.size.Assign(4);

                fixed_offset += sizeof(Common::Vec4f);
                enable_attributes[reg] = true;
            }
        }
    }

    for (u32 i = 0; i < 16; ++i) {
        if (!enable_attributes[i]) {
            VertexAttribute& attribute = layout.attributes[i];
            attribute.binding.Assign(layout.binding_count);
            attribute.location.Assign(i);
            attribute.offset.Assign(0);
            attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
            attribute.size.Assign(4);
        }
    }

    VertexBinding& binding = layout.bindings[layout.binding_count];
    binding.binding.Assign(layout.binding_count++);
    binding.fixed.Assign(1);
    binding.byte_count.Assign(fixed_offset);

    std::fill(layout.bindings.begin() + layout.binding_count, layout.bindings.end(),
              VertexBinding{});
}

void RasterizerMetal::UploadVertexArray() {
    const u32 vs_input_index_min = vertex_info.vs_input_index_min;
    const u32 vs_input_index_max = vertex_info.vs_input_index_max;
    const u32 vertex_num = vs_input_index_max - vs_input_index_min + 1;

    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const PAddr base_address = vertex_attributes.GetPhysicalBaseAddress();

    u64 loader_bytes = 0;
    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }
        loader_bytes += ComputeAlignedLoaderBytes(loader.byte_count, vertex_num);
    }

    // Account for UploadFixedAttribs 16-byte alignment and up to 17 fixed Vec4f attributes.
    const u64 exact_alloc =
        Common::AlignUp<u64>(loader_bytes, 16ull) + 17ull * sizeof(Common::Vec4f);
    auto [array_ptr, array_offset, _] = stream_buffer.Map(exact_alloc, 16);

    u32 binding_index = 0;
    u64 buffer_offset = 0;
    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }

        const PAddr data_addr =
            base_address + loader.data_offset + (vs_input_index_min * loader.byte_count);
        const u32 data_size = loader.byte_count * vertex_num;
        FlushVertexLoaderRegion(data_addr, data_size, res_cache, runtime, perf_metrics);

        const MemoryRef src_ref = memory.GetPhysicalRef(data_addr);
        if (src_ref.GetSize() < data_size) {
            LOG_ERROR(Render_Metal,
                      "Vertex buffer size {} exceeds available space {} at {:#010X}", data_size,
                      src_ref.GetSize(), data_addr);
        }

        const u8* src_ptr = src_ref.GetPtr();
        const u32 copy_bytes = std::min<u32>(data_size, static_cast<u32>(src_ref.GetSize()));
        u8* dst_ptr = array_ptr + buffer_offset;

        const u32 aligned_stride = Common::AlignUp<u32>(loader.byte_count, VERTEX_STRIDE_ALIGNMENT);
        if (aligned_stride == loader.byte_count) {
            std::memcpy(dst_ptr, src_ptr, copy_bytes);
        } else {
            const u32 safe_vertices = copy_bytes / loader.byte_count;
            for (u32 v = 0; v < safe_vertices; ++v) {
                std::memcpy(dst_ptr + static_cast<std::size_t>(v) * aligned_stride,
                            src_ptr + static_cast<std::size_t>(v) * loader.byte_count,
                            loader.byte_count);
            }
        }

        binding_offsets[binding_index++] = array_offset + buffer_offset;
        buffer_offset += ComputeAlignedLoaderBytes(loader.byte_count, vertex_num);
    }

    binding_offsets[binding_index] = 0;
    UploadFixedAttribs(array_ptr, array_offset, buffer_offset);
    stream_buffer.Commit(buffer_offset);
}

void RasterizerMetal::UploadFixedAttribs(u8* mapped_base, u64 buffer_base_offset,
                                         u64& buffer_offset) {
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const VertexLayout& layout = pipeline_info.vertex_layout;
    const u32 fixed_binding_idx = layout.binding_count - 1u;

    buffer_offset = Common::AlignUp<u64>(buffer_offset, 16ull);
    u8* fixed_ptr = mapped_base + buffer_offset;
    binding_offsets[fixed_binding_idx] = buffer_base_offset + buffer_offset;

    static constexpr Common::Vec4f default_attrib{0.f, 0.f, 0.f, 1.f};
    std::memcpy(fixed_ptr, default_attrib.AsArray(), sizeof(Common::Vec4f));

    std::array<bool, 16> has_stream_attrib{};
    for (u32 i = 0; i < 16; ++i) {
        const auto& attr = layout.attributes[i];
        if (attr.binding.Value() < fixed_binding_idx) {
            has_stream_attrib[i] = true;
        }
    }

    u32 offset = sizeof(Common::Vec4f);
    for (u32 i = 0; i < 16; ++i) {
        if (vertex_attributes.IsDefaultAttribute(i)) {
            const u32 reg = regs.vs.GetRegisterForAttribute(i);
            if (!has_stream_attrib[reg]) {
                has_stream_attrib[reg] = true;
                const auto& attr = pica.input_default_attributes[i];
                const std::array data{attr.x.ToFloat32(), attr.y.ToFloat32(), attr.z.ToFloat32(),
                                      attr.w.ToFloat32()};
                std::memcpy(fixed_ptr + offset, data.data(), sizeof(data));
                offset += sizeof(data);
            }
        }
    }

    buffer_offset += offset;
}

void RasterizerMetal::SyncAndUploadLUTsLF() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 256 * Pica::LightingRegs::NumLightingSampler +
        sizeof(Common::Vec2f) * 128;

    if (!pica.lighting.lut_dirty && !pica.fog.lut_dirty) {
        return;
    }

    auto [buffer, offset, invalidate] = texture_lf_buffer.Map(max_size, 256);
    if (invalidate) {
        pica.lighting.lut_dirty = pica.lighting.LutAllDirty;
        pica.fog.lut_dirty = true;
    }

    std::size_t bytes_used = 0;
    while (pica.lighting.lut_dirty) {
        const u32 index = std::countr_zero(pica.lighting.lut_dirty);
        pica.lighting.lut_dirty &= ~(1u << index);

        auto* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        const auto& source_lut = pica.lighting.luts[index];
        for (u32 i = 0; i < source_lut.size(); ++i) {
            new_data[i] = {source_lut[i].ToFloat(), source_lut[i].DiffToFloat()};
        }
        fs_data.lighting_lut_offset[index / 4][index % 4] =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += source_lut.size() * sizeof(Common::Vec2f);
    }

    if (pica.fog.lut_dirty) {
        auto* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.fog.lut.size(); ++i) {
            new_data[i] = {pica.fog.lut[i].ToFloat(), pica.fog.lut[i].DiffToFloat()};
        }
        fs_data.fog_lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += pica.fog.lut.size() * sizeof(Common::Vec2f);
        pica.fog.lut_dirty = false;
    }

    texture_lf_buffer.Commit(bytes_used);
}

void RasterizerMetal::SyncAndUploadLUTs() {
    constexpr std::size_t max_size =
        sizeof(Common::Vec2f) * 128 * 3 + sizeof(Common::Vec4f) * 256 * 2;

    if (!pica.proctex.table_dirty) {
        return;
    }

    auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, 256);
    if (invalidate) {
        pica.proctex.table_dirty = pica.proctex.TableAllDirty;
    }

    std::size_t bytes_used = 0;
    const auto sync_value_lut = [&](const auto& lut, int& lut_offset) {
        auto* new_data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (u32 i = 0; i < lut.size(); ++i) {
            new_data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
        }
        lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        fs_data_dirty = true;
        bytes_used += lut.size() * sizeof(Common::Vec2f);
    };

    if (pica.proctex.noise_lut_dirty) {
        sync_value_lut(pica.proctex.noise_table, fs_data.proctex_noise_lut_offset);
    }
    if (pica.proctex.color_map_dirty) {
        sync_value_lut(pica.proctex.color_map_table, fs_data.proctex_color_map_offset);
    }
    if (pica.proctex.alpha_map_dirty) {
        sync_value_lut(pica.proctex.alpha_map_table, fs_data.proctex_alpha_map_offset);
    }

    if (pica.proctex.color_lut_dirty) {
        auto* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.proctex.color_table.size(); ++i) {
            new_data[i] = pica.proctex.color_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += pica.proctex.color_table.size() * sizeof(Common::Vec4f);
    }

    if (pica.proctex.color_diff_lut_dirty) {
        auto* new_data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (u32 i = 0; i < pica.proctex.color_diff_table.size(); ++i) {
            new_data[i] = pica.proctex.color_diff_table[i].ToVector() / 255.0f;
        }
        fs_data.proctex_diff_lut_offset =
            static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        fs_data_dirty = true;
        bytes_used += pica.proctex.color_diff_table.size() * sizeof(Common::Vec4f);
    }

    pica.proctex.table_dirty = 0;
    texture_buffer.Commit(bytes_used);
}

void RasterizerMetal::UploadUniforms(bool accelerate_draw, bool use_gs,
                                     const MSL::MeshDrawUniforms* mesh_uniforms) {
    const bool sync_vs_pica = accelerate_draw && pica.vs_setup.uniforms_dirty;
    const bool sync_gs_pica =
        accelerate_draw && use_gs && (pica.gs_setup.uniforms_dirty || gs_gpu_b15_uniform_dirty);
    if (!sync_vs_pica && !sync_gs_pica && !vs_data_dirty && !fs_data_dirty &&
        mesh_uniforms == nullptr) {
        return;
    }

    const u32 total_size =
        uniform_size_aligned_vs_pica + uniform_size_aligned_vs + uniform_size_aligned_fs +
        (use_gs ? uniform_size_aligned_vs_pica : 0u) +
        (mesh_uniforms != nullptr ? uniform_size_aligned_mesh : 0u);
    auto [uniforms, offset, invalidate] =
        uniform_buffer.Map(total_size, uniform_buffer_alignment);

    if (invalidate) {
        if (!accelerate_draw) {
            pica.vs_setup.uniforms_dirty = true;
        }
        if (!use_gs) {
            pica.gs_setup.uniforms_dirty = true;
        }
    }

    u32 used_bytes = 0;
    if (vs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &vs_data, sizeof(vs_data));
        vs_uniform_offset = offset + used_bytes;
        vs_data_dirty = false;
        used_bytes += uniform_size_aligned_vs;
    }

    if (fs_data_dirty || invalidate) {
        std::memcpy(uniforms + used_bytes, &fs_data, sizeof(fs_data));
        fs_uniform_offset = offset + used_bytes;
        fs_data_dirty = false;
        used_bytes += uniform_size_aligned_fs;
    }

    if (sync_vs_pica || (accelerate_draw && invalidate)) {
        VSPicaUniformData vs_uniforms{};
        vs_uniforms.SetFromRegs(pica.vs_setup);
        std::memcpy(uniforms + used_bytes, &vs_uniforms, sizeof(vs_uniforms));
        vs_pica_uniform_offset = offset + used_bytes;
        pica.vs_setup.uniforms_dirty = false;
        used_bytes += uniform_size_aligned_vs_pica;
        impl->last_vs_pica = vs_uniforms;
        impl->has_last_vs_pica = true;
    }

    if (sync_gs_pica || (use_gs && invalidate)) {
        VSPicaUniformData gs_uniforms;
        gs_uniforms.SetFromRegs(pica.gs_setup);
        // Track GPU b[15] seed state solely in the GPU uniform upload so CPU gs_setup stays clean.
        if (gs_gpu_b15_seeded) {
            gs_uniforms.b |= (1u << 15);
        }
        std::memcpy(uniforms + used_bytes, &gs_uniforms, sizeof(gs_uniforms));
        gs_pica_uniform_offset = offset + used_bytes;
        pica.gs_setup.uniforms_dirty = false;
        gs_gpu_b15_uniform_dirty = false;
        used_bytes += uniform_size_aligned_vs_pica;
    }

    if (mesh_uniforms != nullptr) {
        std::memcpy(uniforms + used_bytes, mesh_uniforms, sizeof(*mesh_uniforms));
        mesh_uniform_offset = offset + used_bytes;
        used_bytes += uniform_size_aligned_mesh;
    }

    uniform_buffer.Commit(used_bytes);
}

namespace {

u64 ComputeGSStaticUniformHash(const Pica::ShaderSetup& gs_setup, u32 skip_start,
                               u32 skip_count) {
    struct StaticGSUniforms {
        std::array<std::array<float, 4>, 96> f;
        std::array<Common::Vec4<u8>, 4> i;
        u32 bool_mask;
    } snap{};
    for (u32 k = 0; k < 96u; ++k) {
        if (k >= skip_start && k < skip_start + skip_count) {
            continue;
        }
        snap.f[k] = {
            gs_setup.uniforms.f[k].x.ToFloat32(),
            gs_setup.uniforms.f[k].y.ToFloat32(),
            gs_setup.uniforms.f[k].z.ToFloat32(),
            gs_setup.uniforms.f[k].w.ToFloat32(),
        };
    }
    snap.i = gs_setup.uniforms.i;
    for (u32 b = 0; b < 15u; ++b) {
        if (gs_setup.uniforms.b[b]) {
            snap.bool_mask |= (1u << b);
        }
    }
    return Common::ComputeHash64(&snap, sizeof(snap));
}

} // namespace

VideoCore::RasterizerAccelerated::VertexArrayInfo RasterizerMetal::ComputeVertexArrayInfoForRange(
    u32 vertex_min, u32 vertex_max, u32 stride_alignment) const {
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const u32 vertex_num = vertex_max - vertex_min + 1u;
    u32 vs_input_size = 0;
    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count != 0) {
            const u32 aligned_stride =
                Common::AlignUp(static_cast<u32>(loader.byte_count), stride_alignment);
            vs_input_size += Common::AlignUp(aligned_stride * vertex_num, 4u);
        }
    }
    vs_input_size = std::max<u32>(vs_input_size, 1u);
    return {vertex_min, vertex_max, vs_input_size};
}

bool RasterizerMetal::SupportsHardwareGeometryShaders() const {
    return pipeline_cache.SupportsMeshShaders();
}

bool RasterizerMetal::AccelerateDrawBatch(bool is_indexed) {
    pending_accelerated_fallback = false;
    if (regs.pipeline.num_vertices == 0) {
        return true;
    }

    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::Yes ||
            !pipeline_cache.SupportsMeshShaders()) {
            SetGSGpuB15Seeded(false);
            return false;
        }

        const auto gs_analysis = MSL::AnalyzeMeshGeometryShader(regs, pica.gs_setup);
        if (!gs_analysis.eligible) {
            const u64 gs_diag_key = Common::HashCombine(pica.gs_setup.GetProgramCodeHash(),
                                                        regs.gs.main_offset.Value(),
                                                        static_cast<u32>(regs.pipeline.gs_config.mode.Value()));
            if (logged_unsupported_gs.insert(gs_diag_key).second) {
                LOG_DEBUG(Render_Metal,
                          "CPU fallback for GS (mode={}, main=0x{:X}): {}",
                          static_cast<u32>(regs.pipeline.gs_config.mode.Value()),
                          regs.gs.main_offset.Value(),
                          gs_analysis.reject_reason ? gs_analysis.reject_reason : "ineligible");
            }
            SetGSGpuB15Seeded(false);
            return false;
        }

        const auto mode = regs.pipeline.gs_config.mode.Value();
        const u32 vs_output_num = regs.pipeline.vs_outmap_total_minus_1_a + 1u;
        const bool is_var_prim =
            (regs.pipeline.variable_primitive != 0 &&
             mode == Pica::PipelineRegs::GSMode::VariablePrimitive);

        u32 invocation_count = 0;
        u32 var_min_idx = 0;
        u32 var_max_idx = 0;
        u32 uniform_skip_start = 0;
        u32 uniform_skip_count = 0;

        if (is_var_prim) {
            if (!is_indexed) {
                SetGSGpuB15Seeded(false);
                return false;
            }
            const bool is_u16 = regs.pipeline.index_array.format != 0;
            const PAddr index_addr = regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                     regs.pipeline.index_array.offset;
            const u32 num_vertices = regs.pipeline.num_vertices;
            const u32 src_bytes = num_vertices * (is_u16 ? 2u : 1u);
            ++perf_metrics.flush_from_var_prim;
            res_cache.FlushRegion(index_addr, src_bytes);
            const MemoryRef idx_ref = memory.GetPhysicalRef(index_addr);
            const u8* src_ptr = idx_ref.GetPtr();
            if (src_ptr == nullptr || idx_ref.GetSize() < src_bytes) {
                SetGSGpuB15Seeded(false);
                return false;
            }

            const auto read_idx = [&](u32 pos) -> u32 {
                if (is_u16) {
                    u16 v = 0;
                    std::memcpy(&v, src_ptr + pos * 2u, 2u);
                    return v;
                }
                return src_ptr[pos];
            };

            scratch_var_indices.clear();
            scratch_var_descs.clear();
            const u32 main_verts = regs.pipeline.variable_vertex_main_num_minus_1 + 1u;
            u32 min_v = 0xFFFFu;
            u32 max_v = 0u;
            u32 max_slots = 0u;
            u32 pos = 0u;
            while (pos < num_vertices) {
                const u32 count = read_idx(pos++);
                if (count == 0u || pos + count > num_vertices) {
                    SetGSGpuB15Seeded(false);
                    return false;
                }
                const u32 main_chunk = std::min(count, main_verts);
                const u32 extra_chunk = count - main_chunk;
                const u64 slots = 1ull + static_cast<u64>(main_chunk) * vs_output_num + extra_chunk;
                if (slots > 96ull) {
                    SetGSGpuB15Seeded(false);
                    return false;
                }
                max_slots = std::max<u32>(max_slots, static_cast<u32>(slots));
                scratch_var_descs.push_back(MSL::VarPrimDesc{
                    .first_vertex_offset = static_cast<u32>(scratch_var_indices.size()),
                    .vertex_count = count,
                });
                for (u32 k = 0; k < count; ++k) {
                    const u16 v = static_cast<u16>(read_idx(pos++));
                    min_v = std::min<u32>(min_v, v);
                    max_v = std::max<u32>(max_v, v);
                    scratch_var_indices.push_back(v);
                }
            }
            if (scratch_var_descs.empty()) {
                return true;
            }
            invocation_count = static_cast<u32>(scratch_var_descs.size());
            var_min_idx = min_v;
            var_max_idx = max_v;
            uniform_skip_start = 0u;
            uniform_skip_count = max_slots;
        } else {
            const u32 verts_per_prim =
                (mode == Pica::PipelineRegs::GSMode::FixedPrimitive)
                    ? (regs.pipeline.gs_config.fixed_vertex_num_minus_1 + 1u)
                    : ((regs.gs.max_input_attribute_index + 1u) / vs_output_num);
            if (verts_per_prim == 0 || (regs.pipeline.num_vertices % verts_per_prim) != 0u) {
                SetGSGpuB15Seeded(false);
                return false;
            }
            invocation_count = regs.pipeline.num_vertices / verts_per_prim;
            if (mode == Pica::PipelineRegs::GSMode::FixedPrimitive) {
                uniform_skip_start = regs.pipeline.gs_config.start_index;
                uniform_skip_count = verts_per_prim * vs_output_num;
            }
        }

        u64 b15_prog_hash = 0;
        u64 b15_uni_hash = 0;
        if (gs_analysis.uses_b15_init) {
            b15_prog_hash = Common::HashCombine(pica.gs_setup.GetProgramCodeHash(),
                                                regs.gs.main_offset.Value());
            b15_uni_hash =
                ComputeGSStaticUniformHash(pica.gs_setup, uniform_skip_start, uniform_skip_count);
            if (gs_gpu_b15_seeded &&
                (gs_gpu_b15_program_hash != b15_prog_hash ||
                 gs_gpu_b15_uniforms_hash != b15_uni_hash)) {
                SetGSGpuB15Seeded(false);
            }
            if (pica.gs_setup.uniforms.b[15] && !gs_gpu_b15_seeded) {
                SetGSGpuB15Seeded(false);
                return false;
            }
        } else {
            SetGSGpuB15Seeded(false);
        }

        const bool uses_object = is_var_prim || gs_analysis.max_prims_per_inv > 32u;
        const u32 invocations_per_tg =
            uses_object ? 1u : std::clamp<u32>(32u / gs_analysis.max_prims_per_inv, 1u, 32u);
        return Draw(true, is_indexed,
                    MeshGSDispatchParams{
                        .enabled = true,
                        .is_variable_prim = is_var_prim,
                        .uses_object_shader = uses_object,
                        .uses_b15_init = gs_analysis.uses_b15_init,
                        .invocation_count = invocation_count,
                        .max_prims_per_inv = gs_analysis.max_prims_per_inv,
                        .invocations_per_tg = invocations_per_tg,
                        .var_min_idx = var_min_idx,
                        .var_max_idx = var_max_idx,
                        .b15_program_hash = b15_prog_hash,
                        .b15_uniforms_hash = b15_uni_hash,
                        .analysis = gs_analysis,
                    });
    }

    return Draw(true, is_indexed);
}

void RasterizerMetal::DrawTriangles() {
    const bool from_accel_fallback = pending_accelerated_fallback;
    pending_accelerated_fallback = false;
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        SetGSGpuB15Seeded(false);
    }
    if (vertex_batch.empty()) {
        return;
    }
    Draw(false, false, MeshGSDispatchParams{}, !from_accel_fallback);
}

bool RasterizerMetal::Draw(bool accelerate, bool is_indexed) {
    pending_accelerated_fallback = false;
    return Draw(accelerate, is_indexed, MeshGSDispatchParams{}, true);
}

bool RasterizerMetal::Draw(bool accelerate, bool is_indexed,
                           const MeshGSDispatchParams& gs_params,
                           bool queue_specialized_if_missing) {
    @autoreleasepool {
    const bool use_gs_mesh = accelerate && gs_params.enabled;
    const bool use_mesh =
        accelerate &&
        (use_gs_mesh || (regs.lighting.disable == 0 && pipeline_cache.SupportsMeshShaders()));
    u32 subdiv_level = 0u;
    float subdiv_strength = 0.0f;
    bool subdiv_has_semantics = false;
    if (use_mesh && !use_gs_mesh && !regs.framebuffer.IsShadowRendering()) {
        ResolveSubdivSettings(subdiv_level, subdiv_strength);
        if (subdiv_level > 0u) {
            subdiv_has_semantics = HasSubdivNormalAndViewSemantics(regs);
            if (!subdiv_has_semantics) {
                subdiv_level = 0u;
                subdiv_strength = 0.0f;
            }
        }
    }
    pipeline_info.is_hw_vs = accelerate;
    pipeline_info.is_mesh_shader = use_mesh;
    pipeline_info.is_mesh_gs = use_gs_mesh;
    pipeline_info.mesh_gs_uses_object = false;
    pipeline_info.mesh_subdiv_level = static_cast<u8>(subdiv_level);
    pipeline_info.mesh_gs_payload_bytes = 0;

    if (accelerate) {
        vertex_info = (use_gs_mesh && gs_params.is_variable_prim)
                          ? ComputeVertexArrayInfoForRange(gs_params.var_min_idx,
                                                           gs_params.var_max_idx,
                                                           VERTEX_STRIDE_ALIGNMENT)
                          : AnalyzeVertexArray(is_indexed, VERTEX_STRIDE_ALIGNMENT);
        if (vertex_info.Invalid()) {
            return true;
        }
    }

    SyncPipelineState();

    if (accelerate) {
        BuildVertexLayout();
    } else {
        pipeline_info.rasterization.topology.Assign(TriangleTopology::List);
        pipeline_info.vertex_layout = {};
    }

    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    const bool has_stencil = regs.framebuffer.HasStencil();
    const bool write_color_fb =
        shadow_rendering || (pipeline_info.blending.color_write_mask != 0);
    const bool write_depth_fb =
        (pipeline_info.depth_stencil.depth_test_enable.Value() != 0 &&
         pipeline_info.depth_stencil.depth_write_enable.Value() != 0) ||
        (has_stencil && pipeline_info.depth_stencil.stencil_test_enable.Value() != 0 &&
         pipeline_info.depth_stencil.stencil_write_mask.Value() != 0);

    const bool using_color_fb =
        regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress() != 0 && write_color_fb;
    const bool using_depth_fb =
        !shadow_rendering && regs.framebuffer.framebuffer.GetDepthBufferPhysicalAddress() != 0 &&
        (write_depth_fb || regs.framebuffer.output_merger.depth_test_enable != 0 ||
         (has_stencil && pipeline_info.depth_stencil.stencil_test_enable.Value() != 0));

    const auto fb_helper = res_cache.GetFramebufferSurfaces(using_color_fb, using_depth_fb);
    const Framebuffer* framebuffer = fb_helper.Framebuffer();
    if (framebuffer->shadow_rendering && framebuffer->color_id == VideoCore::SurfaceId{}) {
        if (!accelerate) {
            vertex_batch.clear();
        }
        return true;
    }

    const auto draw_rect = fb_helper.DrawRect();
    if (draw_rect.GetArea() == 0) {
        if (!accelerate) {
            vertex_batch.clear();
        }
        return true;
    }

    // Configure attachment formats on pipeline_info
    const bool has_color_att = !framebuffer->shadow_rendering && framebuffer->ColorTexture() != nil;
    const bool has_depth_att = !framebuffer->shadow_rendering && framebuffer->DepthTexture() != nil;
    pipeline_info.attachments.shadow_rendering = framebuffer->shadow_rendering;
    pipeline_info.attachments.color_pixel_format =
        has_color_att ? static_cast<u32>(framebuffer->ColorTexture().pixelFormat) : 0u;
    pipeline_info.attachments.depth_pixel_format =
        has_depth_att ? static_cast<u32>(framebuffer->DepthTexture().pixelFormat) : 0u;
    pipeline_info.attachments.sample_count =
        has_color_att ? static_cast<u8>(framebuffer->ColorTexture().sampleCount)
                      : (has_depth_att ? static_cast<u8>(framebuffer->DepthTexture().sampleCount)
                                       : 1u);

    const bool can_uber =
        pipeline_cache.CanUseUberFragmentShader(regs, has_color_att, has_depth_att);
    const MSL::HardwareDepthRange hw_depth = MSL::ComputeHardwareDepthRange(regs);
    PreparedPipeline prepared_pipeline{};

    if (use_gs_mesh) {
        if (!pipeline_cache.UseProgrammableMeshGeometryShader(regs, pica.vs_setup, pica.gs_setup,
                                                             gs_params.analysis)) {
            SetGSGpuB15Seeded(false);
            FlushVertexArrayForFallback(regs, vertex_info, res_cache, runtime, perf_metrics);
            return false;
        }
        pipeline_info.mesh_gs_uses_object = pipeline_cache.CurrentMeshGSUsesObjectShader();
        pipeline_info.mesh_gs_payload_bytes = pipeline_cache.CurrentMeshGSPayloadLength();
        pipeline_cache.UseFragmentShader(regs, has_color_att, has_depth_att);
        prepared_pipeline =
            pipeline_cache.PrepareAcceleratedPipeline(pipeline_info, regs, can_uber);
        if (!prepared_pipeline.ready) {
            SetGSGpuB15Seeded(false);
            pending_accelerated_fallback = true;
            FlushVertexArrayForFallback(regs, vertex_info, res_cache, runtime, perf_metrics);
            return false;
        }
    } else if (accelerate) {
        const bool vs_ready =
            use_mesh
                ? pipeline_cache.UseProgrammableMeshShader(regs, pica.vs_setup, subdiv_level)
                : pipeline_cache.UseProgrammableVertexShader(regs, pica.vs_setup,
                                                             pipeline_info.vertex_layout);
        if (!vs_ready) {
            FlushVertexArrayForFallback(regs, vertex_info, res_cache, runtime, perf_metrics);
            return false;
        }
        pipeline_cache.UseFragmentShader(regs, has_color_att, has_depth_att);
        prepared_pipeline =
            pipeline_cache.PrepareAcceleratedPipeline(pipeline_info, regs, can_uber);
        if (!prepared_pipeline.ready) {
            pending_accelerated_fallback = true;
            FlushVertexArrayForFallback(regs, vertex_info, res_cache, runtime, perf_metrics);
            return false;
        }
    } else {
        pipeline_cache.UseTrivialVertexShader();
        pipeline_cache.UseFragmentShader(regs, has_color_att, has_depth_att);
    }

    if (accelerate) {
        UploadVertexArray();
    }

    SyncDrawUniforms();

    // Update scissor uniform rect (top-down Metal coordinates match fb_helper left/bottom..right/top)
    const auto scissor = fb_helper.Scissor();
    if (fs_data.scissor_x1 != static_cast<int>(scissor.left) ||
        fs_data.scissor_y1 != static_cast<int>(scissor.bottom) ||
        fs_data.scissor_x2 != static_cast<int>(scissor.right) ||
        fs_data.scissor_y2 != static_cast<int>(scissor.top)) {
        fs_data.scissor_x1 = static_cast<int>(scissor.left);
        fs_data.scissor_y1 = static_cast<int>(scissor.bottom);
        fs_data.scissor_x2 = static_cast<int>(scissor.right);
        fs_data.scissor_y2 = static_cast<int>(scissor.top);
        fs_data_dirty = true;
    }

    // Resolve bound fragment textures & samplers cleanly before render pass starts
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    const auto pica_textures = regs.texturing.GetTextures();
    std::array<id<MTLTexture>, 3> tex_handles{};
    std::array<id<MTLSamplerState>, 3> samp_handles{};
    std::array<id<MTLTexture>, 6> shadow_handles{};
    u32 unflipped_tex_mask = 0;

    if (impl->null_2d_tex == nil || impl->null_sampler == nil) {
        impl->RefreshNullObjects(res_cache, pipeline_cache);
    }
    id<MTLTexture> null_2d_tex = impl->null_2d_tex;
    id<MTLTexture> null_cube_tex = impl->null_cube_tex;
    id<MTLSamplerState> null_sampler_obj = impl->null_sampler;
    id<MTLTexture> dummy_shadow = impl->dummy_shadow_tex;
    shadow_handles.fill(dummy_shadow != nil ? dummy_shadow : null_2d_tex);

    for (u32 i = 0; i < 3; ++i) {
        const auto& tex = pica_textures[i];
        if (!tex.enabled) {
            const bool is_cube = (i == 0 && tex.config.type == TextureType::TextureCube);
            tex_handles[i] = is_cube ? null_cube_tex : null_2d_tex;
            samp_handles[i] = null_sampler_obj;
            continue;
        }

        if (i == 0 && tex.config.type == TextureType::Shadow2D) {
            Surface& shadow_surf = res_cache.GetTextureSurface(tex);
            shadow_surf.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
            tex_handles[0] = null_2d_tex;
            samp_handles[0] = res_cache.GetSampler(tex.config).Handle();
            shadow_handles[0] = shadow_surf.Handle();
            continue;
        }

        if (i == 0 && tex.config.type == TextureType::ShadowCube) {
            using CubeFace = Pica::TexturingRegs::CubeFace;
            auto info = Pica::Texture::TextureInfo::FromPicaRegister(tex.config, tex.format);
            static constexpr std::array faces{
                CubeFace::PositiveX, CubeFace::NegativeX, CubeFace::PositiveY,
                CubeFace::NegativeY, CubeFace::PositiveZ, CubeFace::NegativeZ,
            };
            for (u32 f = 0; f < 6; ++f) {
                info.physical_address = regs.texturing.GetCubePhysicalAddress(faces[f]);
                Surface& face_surf = res_cache.GetSurface(res_cache.GetTextureSurface(info));
                face_surf.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
                shadow_handles[f] = face_surf.Handle();
            }
            tex_handles[0] = null_2d_tex;
            samp_handles[0] = res_cache.GetSampler(tex.config).Handle();
            continue;
        }

        if (i == 0 && tex.config.type == TextureType::TextureCube) {
            using CubeFace = Pica::TexturingRegs::CubeFace;
            const VideoCore::TextureCubeConfig cube_cfg{
                .px = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveX),
                .nx = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeX),
                .py = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveY),
                .ny = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeY),
                .pz = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveZ),
                .nz = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeZ),
                .width = tex.config.width,
                .levels = tex.config.lod.max_level + 1,
                .format = tex.format,
            };
            Surface& cube_surf = res_cache.GetTextureCube(cube_cfg);
            tex_handles[0] = cube_surf.Handle();
            samp_handles[0] = res_cache.GetSampler(tex.config).Handle();
            continue;
        }

        Surface& surf = res_cache.GetTextureSurface(tex);
        const bool is_feedback =
            !framebuffer->shadow_rendering &&
            (framebuffer->ColorTexture() == surf.Handle() ||
             framebuffer->ColorResolveTexture() == surf.Handle());
        if (!is_feedback && surf.GetSampleCount() > 1) {
            runtime.ResolveTexture(surf);
        }
        if (!is_feedback && surf.UsesUnflippedETC2()) {
            unflipped_tex_mask |= (1u << i);
        }
        tex_handles[i] = is_feedback ? surf.CopyHandle() : surf.Handle();
        samp_handles[i] = res_cache.GetSampler(tex.config).Handle();
    }

    if (framebuffer->shadow_rendering) {
        Surface& shadow_target = res_cache.GetSurface(framebuffer->color_id);
        shadow_handles[0] = shadow_target.Handle();
    }

    id<MTLTexture> color_copy_tex = null_2d_tex;
    if (!framebuffer->shadow_rendering && pipeline_info.blending.shader_blend_or_logic_op &&
        !pipeline_cache.UsesFramebufferFetch() && framebuffer->color_id != VideoCore::SurfaceId{}) {
        color_copy_tex = res_cache.GetSurface(framebuffer->color_id).CopyHandle();
    }

    SyncAndUploadLUTs();
    SyncAndUploadLUTsLF();

    // Prepare Index / Software Vertex Buffers and Mesh Uniforms before BeginRenderPass (no buffer allocs mid-pass)
    IndexDrawParams draw_params{};
    MSL::MeshDrawUniforms mesh_uniforms{};
    u64 var_desc_offset{};
    u64 sw_vbo_offset{};
    u32 sw_vertex_count{};
    if (accelerate) {
        const auto topology = regs.pipeline.triangle_topology.Value();
        const u32 num_vertices = regs.pipeline.num_vertices;
        if (use_gs_mesh && gs_params.is_variable_prim) {
            const u32 idx_bytes = static_cast<u32>(scratch_var_indices.size() * sizeof(u16));
            auto [idx_dst, idx_off, idx_inv] = stream_buffer.Map(std::max(idx_bytes, 4u), 4);
            if (idx_bytes > 0) {
                std::memcpy(idx_dst, scratch_var_indices.data(), idx_bytes);
            }
            stream_buffer.Commit(idx_bytes);

            const u32 desc_bytes =
                static_cast<u32>(scratch_var_descs.size() * sizeof(MSL::VarPrimDesc));
            auto [desc_dst, desc_off, desc_inv] = stream_buffer.Map(std::max(desc_bytes, 8u), 8);
            if (desc_bytes > 0) {
                std::memcpy(desc_dst, scratch_var_descs.data(), desc_bytes);
            }
            stream_buffer.Commit(desc_bytes);

            draw_params = {
                .is_indexed = true,
                .count = static_cast<u32>(scratch_var_indices.size()),
                .index_offset = idx_off,
                .index_type = MTLIndexTypeUInt16,
                .primitive_type = MTLPrimitiveTypeTriangle,
                .base_vertex = -static_cast<s32>(vertex_info.vs_input_index_min),
            };
            var_desc_offset = desc_off;
            mesh_uniforms.triangle_count = gs_params.invocation_count;
            mesh_uniforms.topology = 0;
            mesh_uniforms.gs_max_prims_per_inv = gs_params.max_prims_per_inv;
            mesh_uniforms.gs_invocations_per_tg = gs_params.invocations_per_tg;
            mesh_uniforms.is_indexed = 1;
            mesh_uniforms.base_vertex = vertex_info.vs_input_index_min;
        } else if (is_indexed) {
            const bool is_u16 = regs.pipeline.index_array.format != 0;
            const PAddr index_addr = regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                     regs.pipeline.index_array.offset;
            const u32 src_bytes = num_vertices * (is_u16 ? 2u : 1u);
            const MemoryRef idx_ref = memory.GetPhysicalRef(index_addr);
            const u8* src_ptr = idx_ref.GetPtr();

            if (topology == TriangleTopology::Fan) {
                if (num_vertices >= 3 && idx_ref.GetSize() >= src_bytes) {
                    const u32 index_count = (num_vertices - 2) * 3;
                    const u32 out_bytes = index_count * sizeof(u16);
                    auto [dst_ptr, out_off, _] = stream_buffer.Map(out_bytes, 4);
                    auto* out16 = reinterpret_cast<u16*>(dst_ptr);
                    const auto read_idx = [&](u32 pos) -> u16 {
                        u32 raw = 0;
                        if (is_u16) {
                            std::memcpy(&raw, src_ptr + pos * 2, 2);
                        } else {
                            raw = src_ptr[pos];
                        }
                        return static_cast<u16>(raw - vertex_info.vs_input_index_min);
                    };
                    const u16 v0 = read_idx(0);
                    u16 prev = read_idx(1);
                    for (u32 k = 2; k < num_vertices; ++k) {
                        const u16 cur = read_idx(k);
                        *out16++ = v0;
                        *out16++ = prev;
                        *out16++ = cur;
                        prev = cur;
                    }
                    stream_buffer.Commit(out_bytes);
                    draw_params = {
                        .is_indexed = true,
                        .count = index_count,
                        .index_offset = out_off,
                        .index_type = MTLIndexTypeUInt16,
                        .primitive_type = MTLPrimitiveTypeTriangle,
                        .base_vertex = 0,
                    };
                    mesh_uniforms.triangle_count = num_vertices - 2;
                    mesh_uniforms.topology = 0;
                    mesh_uniforms.is_indexed = 1;
                    mesh_uniforms.base_vertex = 0;
                }
            } else if (idx_ref.GetSize() >= src_bytes) {
                const u32 out_bytes = num_vertices * sizeof(u16);
                auto [dst_ptr, out_off, _] = stream_buffer.Map(out_bytes, 4);
                if (is_u16) {
                    std::memcpy(dst_ptr, src_ptr, out_bytes);
                } else {
                    auto* out16 = reinterpret_cast<u16*>(dst_ptr);
                    for (u32 k = 0; k < num_vertices; ++k) {
                        out16[k] = src_ptr[k];
                    }
                }
                stream_buffer.Commit(out_bytes);
                draw_params = {
                    .is_indexed = true,
                    .count = num_vertices,
                    .index_offset = out_off,
                    .index_type = MTLIndexTypeUInt16,
                    .primitive_type = PicaToMTL::PrimitiveTopology(topology),
                    .base_vertex = -static_cast<s32>(vertex_info.vs_input_index_min),
                };
                if (use_gs_mesh) {
                    mesh_uniforms.triangle_count = gs_params.invocation_count;
                    mesh_uniforms.topology = 0;
                    mesh_uniforms.gs_max_prims_per_inv = gs_params.max_prims_per_inv;
                    mesh_uniforms.gs_invocations_per_tg = gs_params.invocations_per_tg;
                } else if (topology == TriangleTopology::Strip) {
                    mesh_uniforms.triangle_count = num_vertices >= 3 ? (num_vertices - 2) : 0;
                    mesh_uniforms.topology = 1;
                } else {
                    mesh_uniforms.triangle_count = num_vertices / 3;
                    mesh_uniforms.topology = 0;
                }
                mesh_uniforms.is_indexed = 1;
                mesh_uniforms.base_vertex = vertex_info.vs_input_index_min;
            }
        } else if (topology == TriangleTopology::Fan) {
            if (num_vertices >= 3) {
                if (use_mesh) {
                    draw_params.count = num_vertices;
                    mesh_uniforms.triangle_count = num_vertices - 2;
                    mesh_uniforms.topology = 2;
                    mesh_uniforms.is_indexed = 0;
                    mesh_uniforms.base_vertex = 0;
                } else {
                    const u32 index_count = (num_vertices - 2) * 3;
                    const bool use_u32 = num_vertices > 0xFFFFu;
                    const u32 out_bytes = index_count * (use_u32 ? 4u : 2u);
                    auto [dst_ptr, out_off, _] = stream_buffer.Map(out_bytes, 4);
                    if (use_u32) {
                        auto* out32 = reinterpret_cast<u32*>(dst_ptr);
                        for (u32 k = 2; k < num_vertices; ++k) {
                            *out32++ = 0;
                            *out32++ = k - 1;
                            *out32++ = k;
                        }
                    } else {
                        auto* out16 = reinterpret_cast<u16*>(dst_ptr);
                        for (u16 k = 2; k < num_vertices; ++k) {
                            *out16++ = 0;
                            *out16++ = static_cast<u16>(k - 1);
                            *out16++ = k;
                        }
                    }
                    stream_buffer.Commit(out_bytes);
                    draw_params = {
                        .is_indexed = true,
                        .count = index_count,
                        .index_offset = out_off,
                        .index_type = use_u32 ? MTLIndexTypeUInt32 : MTLIndexTypeUInt16,
                        .primitive_type = MTLPrimitiveTypeTriangle,
                        .base_vertex = 0,
                    };
                }
            }
        } else {
            draw_params = {
                .is_indexed = false,
                .count = num_vertices,
                .index_offset = 0,
                .index_type = MTLIndexTypeUInt16,
                .primitive_type = PicaToMTL::PrimitiveTopology(topology),
                .base_vertex = 0,
            };
            if (use_gs_mesh) {
                mesh_uniforms.triangle_count = gs_params.invocation_count;
                mesh_uniforms.topology = 0;
                mesh_uniforms.gs_max_prims_per_inv = gs_params.max_prims_per_inv;
                mesh_uniforms.gs_invocations_per_tg = gs_params.invocations_per_tg;
            } else if (topology == TriangleTopology::Strip) {
                mesh_uniforms.triangle_count = num_vertices >= 3 ? (num_vertices - 2) : 0;
                mesh_uniforms.topology = 1;
            } else {
                mesh_uniforms.triangle_count = num_vertices / 3;
                mesh_uniforms.topology = 0;
            }
            mesh_uniforms.is_indexed = 0;
            mesh_uniforms.base_vertex = 0;
        }
    } else {
        sw_vertex_count = static_cast<u32>(vertex_batch.size());
        const u64 byte_size = static_cast<u64>(sw_vertex_count) * sizeof(HardwareVertex);
        auto [dst_ptr, out_off, _] = stream_buffer.Map(byte_size, 16);
        std::memcpy(dst_ptr, vertex_batch.data(), byte_size);
        stream_buffer.Commit(byte_size);
        sw_vbo_offset = out_off;
    }

    const bool empty_draw =
        accelerate ? (use_mesh ? (mesh_uniforms.triangle_count == 0) : (draw_params.count == 0))
                   : (sw_vertex_count == 0);
    if (empty_draw) {
        if (!accelerate) {
            vertex_batch.clear();
        }
        return true;
    }

    const DepthEnhancerConfig enh_cfg_draw = DepthEnhancerConfig::FromSettings();
    const bool want_shadow_map =
        enh_cfg_draw.enabled && enh_cfg_draw.sun_shadows_enabled &&
        enh_cfg_draw.sun_shadow_strength > 0.001f && enh_cfg_draw.shadow_mode == 1u;
    const bool mv_want_record =
        (Settings::values.enable_metalfx_frame_interpolation.GetValue() || want_shadow_map) &&
        impl->motion_vectors && impl->motion_vectors->IsEnabled() && accelerate && !use_gs_mesh &&
        !framebuffer->shadow_rendering && draw_params.count > 0 &&
        !(use_mesh && pipeline_info.rasterization.topology.Value() == TriangleTopology::Fan);
    const bool use_uber_vs = accelerate && !use_gs_mesh && prepared_pipeline.used_uber_vs;
    const bool need_mesh_pull = use_mesh || use_uber_vs || mv_want_record;

    if (need_mesh_pull) {
        mesh_uniforms.subdiv_strength = subdiv_strength;
        mesh_uniforms.subdiv_flags = (subdiv_level > 0u && subdiv_has_semantics) ? 1u : 0u;
        for (u32 i = 0; i < 16; ++i) {
            const auto& attr = pipeline_info.vertex_layout.attributes[i];
            const u32 bind_idx = attr.binding.Value();
            const auto& bind = pipeline_info.vertex_layout.bindings[bind_idx];
            const bool is_fixed = bind.fixed.Value() != 0;
            const u32 stride =
                is_fixed ? 16u
                         : Common::AlignUp<u32>(bind.byte_count.Value(), VERTEX_STRIDE_ALIGNMENT);
            mesh_uniforms.attribs[i] = MSL::MeshAttribDesc{
                .binding = bind_idx,
                .offset = attr.offset.Value(),
                .stride = stride,
                .format = static_cast<u32>(attr.type.Value()),
                .size = attr.size.Value(),
                .fixed = is_fixed ? 1u : 0u,
            };
        }
    }

    MSL::UberVSUniforms uber_vs_uni{};
    id<MTLBuffer> uber_bytecode_buf = nil;
    if (use_uber_vs || mv_want_record) {
        uber_bytecode_buf = impl->GetOrCreateBytecodeBuffer(
            device.GetDevice(), pica.vs_setup, uber_vs_uni.program_size,
            uber_vs_uni.swizzle_offset, uber_vs_uni.swizzle_size);
        uber_vs_uni.main_offset = regs.vs.main_offset;
        u32 active_mask = 0;
        for (u32 i = 0; i < 16; ++i) {
            if (enable_attributes[i]) {
                active_mask |= (1u << i);
            }
        }
        uber_vs_uni.active_attrib_mask = active_mask;
        uber_vs_uni.sanitize_mul = accurate_mul ? 1u : 0u;
        const u32 vs_out_total = std::min<u32>(regs.rasterizer.vs_output_total & 7u, 7u);
        u32 slot = 0;
        for (u32 reg : Common::BitSet<u32>(regs.vs.output_mask.Value() & 0xFFFFu)) {
            if (slot < 7u) {
                uber_vs_uni.output_reg_for_slot[slot++] = reg;
            }
        }
        uber_vs_uni.num_outputs = std::min<u32>(slot, vs_out_total);
        for (u32 s = 0; s < uber_vs_uni.num_outputs; ++s) {
            const auto& attr_map = regs.rasterizer.vs_output_attributes[s];
            uber_vs_uni.vs_output_semantics[s] = {
                static_cast<u32>(attr_map.map_x.Value()),
                static_cast<u32>(attr_map.map_y.Value()),
                static_cast<u32>(attr_map.map_z.Value()),
                static_cast<u32>(attr_map.map_w.Value()),
            };
        }
    }

    UploadUniforms(accelerate, use_gs_mesh, nullptr);

    // Prepare RenderPassKey without allocating MTLRenderPassDescriptor (built lazily on miss)
    RenderPassKey rp_key{};
    u32 rt_width = draw_rect.right;
    u32 rt_height = draw_rect.top;
    id<MTLTexture> rp_color_tex = nil;
    id<MTLTexture> rp_color_resolve_tex = nil;
    id<MTLTexture> rp_depth_tex = nil;
    id<MTLTexture> rp_depth_resolve_tex = nil;
    bool color_is_memoryless = false;
    bool depth_is_memoryless = false;
    bool rp_has_stencil = false;
    const bool allow_coalesce = !framebuffer->shadow_rendering;

    if (!framebuffer->shadow_rendering) {
        rp_color_tex = framebuffer->ColorTexture();
        rp_color_resolve_tex = framebuffer->ColorResolveTexture();
        if (rp_color_resolve_tex == rp_color_tex) {
            rp_color_resolve_tex = nil;
        }
        rp_depth_tex = framebuffer->DepthTexture();
        rp_depth_resolve_tex = framebuffer->DepthResolveTexture();
        if (rp_depth_resolve_tex == rp_depth_tex) {
            rp_depth_resolve_tex = nil;
        }
        color_is_memoryless =
            (rp_color_resolve_tex != nil && framebuffer->IsColorMSAAMemoryless());
        depth_is_memoryless =
            (rp_depth_resolve_tex != nil && framebuffer->IsDepthMSAAMemoryless());
        if (rp_color_tex != nil) {
            rp_key.color.texture = (__bridge const void*)rp_color_tex;
            rp_key.color.resolve_texture = (__bridge const void*)rp_color_resolve_tex;
            rp_key.color.level = framebuffer->color_level;
            rt_width = std::max<u32>(static_cast<u32>(rp_color_tex.width) >> framebuffer->color_level, 1u);
            rt_height = std::max<u32>(static_cast<u32>(rp_color_tex.height) >> framebuffer->color_level, 1u);
        }
        if (rp_depth_tex != nil) {
            rp_key.depth.texture = (__bridge const void*)rp_depth_tex;
            rp_key.depth.resolve_texture = (__bridge const void*)rp_depth_resolve_tex;
            rp_key.depth.level = framebuffer->depth_level;
            rt_width = std::max<u32>(static_cast<u32>(rp_depth_tex.width) >> framebuffer->depth_level, 1u);
            rt_height = std::max<u32>(static_cast<u32>(rp_depth_tex.height) >> framebuffer->depth_level, 1u);
            if (rp_depth_tex.pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
                rp_has_stencil = true;
                rp_key.stencil.texture = (__bridge const void*)rp_depth_tex;
                rp_key.stencil.resolve_texture = (__bridge const void*)rp_depth_resolve_tex;
                rp_key.stencil.level = framebuffer->depth_level;
            }
        }
    } else {
        Surface& shadow_surf = res_cache.GetSurface(framebuffer->color_id);
        rp_color_tex = shadow_surf.Handle();
        rt_width = static_cast<u32>(rp_color_tex.width);
        rt_height = static_cast<u32>(rp_color_tex.height);
        rp_key.color.texture = (__bridge const void*)rp_color_tex;
    }

    MSL::MetalFSDynamicUniforms fs_dyn =
        MSL::BuildFSDynamicUniforms(regs, has_color_att, has_depth_att, accurate_color_truncation);
    fs_dyn.tex_border_enable_mask |= (unflipped_tex_mask << 8u);
    MSL::MetalUberFSUniforms uber_uni{};
    bool uber_uni_built = false;

    const double vp_znear =
        hw_depth.use_hw_depth ? (static_cast<double>(hw_depth.znear) + 0.0) : 0.0;
    const double vp_zfar =
        hw_depth.use_hw_depth ? (static_cast<double>(hw_depth.zfar) + 0.0) : 1.0;

    bool gpu_mesh_gs_draw_enqueued = false;
    const bool push_debug =
        Settings::values.renderer_debug.GetValue() || device.IsCaptureInProgress();
    id<MTLBuffer> uni_mtl = uniform_buffer.GetBuffer();
    id<MTLBuffer> stream_mtl = stream_buffer.GetBuffer();
    id<MTLBuffer> lf_mtl = texture_lf_buffer.GetBuffer();
    id<MTLBuffer> lut_mtl = texture_buffer.GetBuffer();

    const bool scissor_include =
        regs.rasterizer.scissor_test.mode == Pica::RasterizerRegs::ScissorMode::Include;
    for (const auto& [viewport, rect] : fb_helper.Placements()) {
        u32 sc_x = std::min<u32>(rect.left, rt_width);
        u32 sc_y = std::min<u32>(rect.bottom, rt_height);
        u32 sc_w = std::min<u32>(rect.GetWidth(), rt_width - sc_x);
        u32 sc_h = std::min<u32>(rect.GetHeight(), rt_height - sc_y);
        if (sc_w == 0 || sc_h == 0) {
            continue;
        }
        if (scissor_include) {
            // ScissorTestMode::Include is enforced by the hardware scissor rectangle. Intersect
            // the placement rect with the helper's scissor rectangle (already flipped/scaled to
            // the attachment's top-down coordinate space) and skip empty intersections entirely
            // (also avoids an invalid 0x0 MTLScissorRect under the Metal API validation layer).
            const s32 sw = static_cast<s32>(rt_width);
            const s32 sh = static_cast<s32>(rt_height);
            const s32 s_left = std::clamp<s32>(scissor.left, 0, sw);
            const s32 s_bottom = std::clamp<s32>(scissor.bottom, 0, sh);
            const s32 s_right = std::clamp<s32>(scissor.right, 0, sw);
            const s32 s_top = std::clamp<s32>(scissor.top, 0, sh);
            const s32 i_left = std::max<s32>(static_cast<s32>(sc_x), s_left);
            const s32 i_bottom = std::max<s32>(static_cast<s32>(sc_y), s_bottom);
            const s32 i_right = std::min<s32>(static_cast<s32>(sc_x + sc_w), s_right);
            const s32 i_top = std::min<s32>(static_cast<s32>(sc_y + sc_h), s_top);
            if (i_right <= i_left || i_top <= i_bottom) {
                continue;
            }
            sc_x = static_cast<u32>(i_left);
            sc_y = static_cast<u32>(i_bottom);
            sc_w = static_cast<u32>(i_right - i_left);
            sc_h = static_cast<u32>(i_top - i_bottom);
        }

        const bool use_mtl4 = scheduler.SupportsMetal4();
        id<MTLRenderCommandEncoder> encoder = nil;
        id<MTL4RenderCommandEncoder> encoder4 API_AVAILABLE(macos(26.0)) = nil;
        if (use_mtl4) {
            if (@available(macOS 26.0, *)) {
                encoder4 = scheduler.TryReuseMetal4RenderPass(rp_key, allow_coalesce);
            }
        } else {
            encoder = scheduler.TryReuseRenderPass(rp_key, allow_coalesce);
        }
        if (encoder == nil && encoder4 == nil) {
            @autoreleasepool {
                MTLRenderPassDescriptor* rp_desc = [MTLRenderPassDescriptor renderPassDescriptor];
                bool need_seed_color = false;
                bool need_seed_depth = false;
                if (!framebuffer->shadow_rendering) {
                    if (rp_color_tex != nil) {
                        rp_desc.colorAttachments[0].texture = rp_color_tex;
                        rp_desc.colorAttachments[0].level = framebuffer->color_level;
                        if (rp_color_resolve_tex != nil) {
                            rp_desc.colorAttachments[0].resolveTexture = rp_color_resolve_tex;
                            rp_desc.colorAttachments[0].resolveLevel = framebuffer->color_level;
                            rp_desc.colorAttachments[0].loadAction =
                                color_is_memoryless ? MTLLoadActionDontCare : MTLLoadActionLoad;
                            rp_desc.colorAttachments[0].storeAction =
                                color_is_memoryless ? MTLStoreActionMultisampleResolve
                                                    : MTLStoreActionStoreAndMultisampleResolve;
                            need_seed_color = color_is_memoryless;
                        } else {
                            rp_desc.colorAttachments[0].loadAction = MTLLoadActionLoad;
                            rp_desc.colorAttachments[0].storeAction = MTLStoreActionStore;
                        }
                    }
                    if (rp_depth_tex != nil) {
                        rp_desc.depthAttachment.texture = rp_depth_tex;
                        rp_desc.depthAttachment.level = framebuffer->depth_level;
                        if (rp_depth_resolve_tex != nil) {
                            rp_desc.depthAttachment.resolveTexture = rp_depth_resolve_tex;
                            rp_desc.depthAttachment.resolveLevel = framebuffer->depth_level;
                            rp_desc.depthAttachment.depthResolveFilter =
                                MTLMultisampleDepthResolveFilterSample0;
                            rp_desc.depthAttachment.loadAction =
                                depth_is_memoryless ? MTLLoadActionDontCare : MTLLoadActionLoad;
                            rp_desc.depthAttachment.storeAction =
                                depth_is_memoryless ? MTLStoreActionMultisampleResolve
                                                    : MTLStoreActionStoreAndMultisampleResolve;
                            need_seed_depth = depth_is_memoryless;
                        } else {
                            rp_desc.depthAttachment.loadAction = MTLLoadActionLoad;
                            rp_desc.depthAttachment.storeAction = MTLStoreActionStore;
                        }
                        if (rp_has_stencil) {
                            rp_desc.stencilAttachment.texture = rp_depth_tex;
                            rp_desc.stencilAttachment.level = framebuffer->depth_level;
                            if (rp_depth_resolve_tex != nil) {
                                rp_desc.stencilAttachment.resolveTexture = rp_depth_resolve_tex;
                                rp_desc.stencilAttachment.resolveLevel = framebuffer->depth_level;
                                rp_desc.stencilAttachment.stencilResolveFilter =
                                    MTLMultisampleStencilResolveFilterSample0;
                                rp_desc.stencilAttachment.loadAction = MTLLoadActionLoad;
                                rp_desc.stencilAttachment.storeAction =
                                    MTLStoreActionStoreAndMultisampleResolve;
                            } else {
                                rp_desc.stencilAttachment.loadAction = MTLLoadActionLoad;
                                rp_desc.stencilAttachment.storeAction = MTLStoreActionStore;
                            }
                        }
                    }
                } else {
                    rp_desc.renderTargetWidth = rt_width;
                    rp_desc.renderTargetHeight = rt_height;
                    rp_desc.defaultRasterSampleCount = 1;
                }
                if (use_mtl4) {
                    if (@available(macOS 26.0, *)) {
                        encoder4 = scheduler.BeginMetal4RenderPass(rp_key, rp_desc, allow_coalesce);
                    }
                } else {
                    encoder = scheduler.BeginRenderPass(rp_key, rp_desc, allow_coalesce);
                }
                const bool has_enc = (encoder != nil || encoder4 != nil);
                if (has_enc && !framebuffer->shadow_rendering) {
                    if (color_is_memoryless || depth_is_memoryless) {
                        runtime.RecordMemorylessMSAAPass();
                    }
                    const MTLPixelFormat color_fmt =
                        rp_color_tex ? rp_color_tex.pixelFormat : MTLPixelFormatInvalid;
                    const MTLPixelFormat depth_fmt =
                        rp_depth_tex ? rp_depth_tex.pixelFormat : MTLPixelFormatInvalid;
                    const MTLPixelFormat stencil_fmt =
                        rp_has_stencil ? rp_depth_tex.pixelFormat : MTLPixelFormatInvalid;
                    const u32 samples =
                        rp_color_tex
                            ? static_cast<u32>(rp_color_tex.sampleCount)
                            : (rp_depth_tex ? static_cast<u32>(rp_depth_tex.sampleCount) : 1u);
                    if (need_seed_color) {
                        if (encoder4 != nil) {
                            if (@available(macOS 26.0, *)) {
                                runtime.GetBlitHelper().SeedAttachmentFromResolvedMTL4(
                                    encoder4, rp_color_resolve_tex, framebuffer->color_level, false,
                                    color_fmt, depth_fmt, stencil_fmt, samples, rt_width,
                                    rt_height);
                            }
                        } else {
                            runtime.GetBlitHelper().SeedAttachmentFromResolved(
                                encoder, rp_color_resolve_tex, framebuffer->color_level, false,
                                color_fmt, depth_fmt, stencil_fmt, samples, rt_width, rt_height);
                        }
                    }
                    if (need_seed_depth) {
                        if (encoder4 != nil) {
                            if (@available(macOS 26.0, *)) {
                                runtime.GetBlitHelper().SeedAttachmentFromResolvedMTL4(
                                    encoder4, rp_depth_resolve_tex, framebuffer->depth_level, true,
                                    color_fmt, depth_fmt, stencil_fmt, samples, rt_width,
                                    rt_height);
                            }
                        } else {
                            runtime.GetBlitHelper().SeedAttachmentFromResolved(
                                encoder, rp_depth_resolve_tex, framebuffer->depth_level, true,
                                color_fmt, depth_fmt, stencil_fmt, samples, rt_width, rt_height);
                        }
                    }
                }
            }
        }
        if (encoder == nil && encoder4 == nil) {
            continue;
        }
        id active_enc = encoder4 != nil ? static_cast<id>(encoder4) : static_cast<id>(encoder);

        const bool wait_built =
            (!accelerate && !can_uber) ||
            (accelerate && !use_gs_mesh && !can_uber && regs.pipeline.num_vertices <= 6);
        RenderEncoderStateCache& enc_state = scheduler.GetRenderEncoderState();
        bool used_uber = false;
        if (!pipeline_cache.BindPreparedPipeline((__bridge void*)active_enc, prepared_pipeline,
                                                 pipeline_info, dynamic_info, regs, wait_built,
                                                 queue_specialized_if_missing, can_uber,
                                                 &used_uber, &enc_state)) {
            continue;
        }

        ++perf_metrics.draws_total;
        scheduler.NoteDraw(used_uber);
        if (use_mesh) {
            ++perf_metrics.draws_mesh;
            if (use_gs_mesh) {
                ++perf_metrics.draws_mesh_gs;
            }
        } else if (accelerate) {
            ++perf_metrics.draws_hw_vs;
        } else {
            ++perf_metrics.draws_cpu_fallback;
        }
        if (used_uber) {
            ++perf_metrics.draws_uber;
        }
        if (prepared_pipeline.used_uber_bridge) {
            ++perf_metrics.draws_hw_uber_bridge;
        }
        if (prepared_pipeline.used_uber_vs) {
            ++perf_metrics.draws_uber_vs;
        }
        if (!has_depth_att || framebuffer->shadow_rendering) {
            ++perf_metrics.draws_no_depth_att;
        } else if (hw_depth.use_hw_depth) {
            ++perf_metrics.draws_early_z;
        } else {
            ++perf_metrics.draws_frag_depth;
        }

        if (push_debug) {
            NSString* label =
                framebuffer->shadow_rendering
                    ? (prepared_pipeline.used_uber_bridge
                           ? (use_gs_mesh ? @"PicaShadowBridgeMeshGSDraw"
                                          : (use_mesh ? @"PicaShadowBridgeMeshDraw"
                                                      : @"PicaShadowBridgeHWVSDraw"))
                           : (use_gs_mesh ? @"PicaShadowMeshGSDraw"
                                          : (use_mesh ? @"PicaShadowMeshDraw"
                                                      : (used_uber ? @"PicaShadowUberFSDraw"
                                                                   : @"PicaShadowDraw"))))
                    : (prepared_pipeline.used_uber_bridge
                           ? (use_gs_mesh ? @"PicaBridgeMeshGSDraw"
                                          : (use_mesh ? @"PicaBridgeMeshDraw"
                                                      : @"PicaBridgeHWVSDraw"))
                           : (used_uber
                                  ? @"PicaUberFSDraw"
                                  : (use_gs_mesh ? @"PicaMeshGSDraw"
                                                 : (use_mesh ? @"PicaMeshDraw"
                                                             : (accelerate ? @"PicaHWVSDraw"
                                                                           : @"PicaSWVSDraw")))));
            [active_enc pushDebugGroup:label];
        }

        const double vp_x = static_cast<double>(viewport.x) + 0.0;
        const double vp_y = static_cast<double>(viewport.y) + 0.0;
        const double vp_w = static_cast<double>(viewport.width) + 0.0;
        const double vp_h = static_cast<double>(viewport.height) + 0.0;
        if (!enc_state.has_viewport ||
            std::bit_cast<u64>(enc_state.vp_x) != std::bit_cast<u64>(vp_x) ||
            std::bit_cast<u64>(enc_state.vp_y) != std::bit_cast<u64>(vp_y) ||
            std::bit_cast<u64>(enc_state.vp_w) != std::bit_cast<u64>(vp_w) ||
            std::bit_cast<u64>(enc_state.vp_h) != std::bit_cast<u64>(vp_h) ||
            std::bit_cast<u64>(enc_state.vp_znear) != std::bit_cast<u64>(vp_znear) ||
            std::bit_cast<u64>(enc_state.vp_zfar) != std::bit_cast<u64>(vp_zfar)) {
            const MTLViewport mtl_viewport{
                .originX = vp_x,
                .originY = vp_y,
                .width = vp_w,
                .height = vp_h,
                .znear = vp_znear,
                .zfar = vp_zfar,
            };
            [active_enc setViewport:mtl_viewport];
            enc_state.vp_x = vp_x;
            enc_state.vp_y = vp_y;
            enc_state.vp_w = vp_w;
            enc_state.vp_h = vp_h;
            enc_state.vp_znear = vp_znear;
            enc_state.vp_zfar = vp_zfar;
            enc_state.has_viewport = true;
        }
        if (!enc_state.has_scissor || enc_state.sc_x != sc_x || enc_state.sc_y != sc_y ||
            enc_state.sc_w != sc_w || enc_state.sc_h != sc_h) {
            const MTLScissorRect mtl_scissor{sc_x, sc_y, sc_w, sc_h};
            [active_enc setScissorRect:mtl_scissor];
            enc_state.sc_x = sc_x;
            enc_state.sc_y = sc_y;
            enc_state.sc_w = sc_w;
            enc_state.sc_h = sc_h;
            enc_state.has_scissor = true;
        }

        // Bind UBOs, LUTs, dynamic FS state (+ Ubershader state on slot 5), Textures, Samplers
        if (encoder4 != nil) {
            if (@available(macOS 26.0, *)) {
                id<MTL4ArgumentTable> frag_tbl = scheduler.GetMetal4FragArgTable();
                id<MTL4ArgumentTable> vs_tbl = scheduler.GetMetal4VertexArgTable();
                id<MTL4ArgumentTable> mesh_tbl = scheduler.GetMetal4MeshArgTable();
                id<MTL4ArgumentTable> obj_tbl = scheduler.GetMetal4ObjectArgTable();

                BindBufferCachedMTL4(frag_tbl, enc_state.frag_buffers, uni_mtl, fs_uniform_offset,
                                     0);
                BindBufferCachedMTL4(frag_tbl, enc_state.frag_buffers, lf_mtl, 0, 1);
                BindBufferCachedMTL4(frag_tbl, enc_state.frag_buffers, lut_mtl, 0, 2);
                BindBufferCachedMTL4(frag_tbl, enc_state.frag_buffers, lut_mtl, 0, 3);

                static_assert(sizeof(fs_dyn) == sizeof(enc_state.frag_bytes4));
                if (!enc_state.has_frag_bytes4 ||
                    std::memcmp(enc_state.frag_bytes4.data(), &fs_dyn, sizeof(fs_dyn)) != 0) {
                    const MTLGPUAddress addr =
                        scheduler.WriteMetal4InlineBytes(&fs_dyn, sizeof(fs_dyn));
                    [frag_tbl setAddress:addr atIndex:4];
                    std::memcpy(enc_state.frag_bytes4.data(), &fs_dyn, sizeof(fs_dyn));
                    enc_state.has_frag_bytes4 = true;
                }
                if (used_uber) {
                    if (!uber_uni_built) {
                        uber_uni = MSL::BuildUberFSUniforms(
                            regs, pipeline_info.blending.color_write_mask, has_color_att,
                            has_depth_att);
                        uber_uni_built = true;
                    }
                    static_assert(sizeof(uber_uni) == sizeof(enc_state.frag_bytes5));
                    if (!enc_state.has_frag_bytes5 ||
                        std::memcmp(enc_state.frag_bytes5.data(), &uber_uni, sizeof(uber_uni)) !=
                            0) {
                        const MTLGPUAddress addr =
                            scheduler.WriteMetal4InlineBytes(&uber_uni, sizeof(uber_uni));
                        [frag_tbl setAddress:addr atIndex:5];
                        std::memcpy(enc_state.frag_bytes5.data(), &uber_uni, sizeof(uber_uni));
                        enc_state.has_frag_bytes5 = true;
                    }
                }
                for (u32 i = 0; i < 3; ++i) {
                    const void* t_ptr = (__bridge const void*)tex_handles[i];
                    if (enc_state.frag_textures[i] != t_ptr) {
                        [frag_tbl setTexture:tex_handles[i].gpuResourceID atIndex:i];
                        enc_state.frag_textures[i] = t_ptr;
                    }
                    const void* s_ptr = (__bridge const void*)samp_handles[i];
                    if (enc_state.frag_samplers[i] != s_ptr) {
                        [frag_tbl setSamplerState:samp_handles[i].gpuResourceID atIndex:i];
                        enc_state.frag_samplers[i] = s_ptr;
                    }
                }
                for (u32 f = 0; f < 6; ++f) {
                    const u32 slot = 3u + f;
                    const void* t_ptr = (__bridge const void*)shadow_handles[f];
                    if (enc_state.frag_textures[slot] != t_ptr) {
                        [frag_tbl setTexture:shadow_handles[f].gpuResourceID atIndex:slot];
                        enc_state.frag_textures[slot] = t_ptr;
                    }
                }
                if (!pipeline_cache.UsesFramebufferFetch()) {
                    const void* c_ptr = (__bridge const void*)color_copy_tex;
                    if (enc_state.frag_textures[9] != c_ptr) {
                        [frag_tbl setTexture:color_copy_tex.gpuResourceID atIndex:9];
                        enc_state.frag_textures[9] = c_ptr;
                    }
                }
                [encoder4 setArgumentTable:frag_tbl atStages:MTLRenderStageFragment];

                if (use_mesh) {
                    if (use_gs_mesh && gs_params.uses_object_shader) {
                        for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                            BindBufferCachedMTL4(obj_tbl, enc_state.object_buffers, stream_mtl,
                                                 binding_offsets[b], b);
                        }
                        for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                            BindBufferCachedMTL4(obj_tbl, enc_state.object_buffers, uni_mtl, 0, b);
                        }
                        BindBufferCachedMTL4(obj_tbl, enc_state.object_buffers, uni_mtl,
                                             vs_pica_uniform_offset, 17);
                        const MTLGPUAddress mu_addr = scheduler.WriteMetal4InlineBytes(
                            &mesh_uniforms, sizeof(mesh_uniforms));
                        [obj_tbl setAddress:mu_addr atIndex:18];
                        enc_state.object_buffers[18].valid = false;
                        BindBufferCachedMTL4(obj_tbl, enc_state.object_buffers,
                                             draw_params.is_indexed ? stream_mtl : uni_mtl,
                                             draw_params.is_indexed ? draw_params.index_offset : 0,
                                             19);
                        BindBufferCachedMTL4(obj_tbl, enc_state.object_buffers, uni_mtl,
                                             gs_pica_uniform_offset, 20);
                        BindBufferCachedMTL4(obj_tbl, enc_state.object_buffers,
                                             gs_params.is_variable_prim ? stream_mtl : uni_mtl,
                                             gs_params.is_variable_prim ? var_desc_offset : 0, 21);

                        BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, uni_mtl,
                                             vs_uniform_offset, 16);
                        [mesh_tbl setAddress:mu_addr atIndex:18];
                        enc_state.mesh_buffers[18].valid = false;
                        BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, uni_mtl,
                                             gs_pica_uniform_offset, 20);
                        [encoder4 setArgumentTable:obj_tbl atStages:MTLRenderStageObject];
                        [encoder4 setArgumentTable:mesh_tbl atStages:MTLRenderStageMesh];
                        [encoder4 drawMeshThreadgroups:MTLSizeMake(mesh_uniforms.triangle_count, 1, 1)
                            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
                        gpu_mesh_gs_draw_enqueued = true;
                    } else {
                        for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                            BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, stream_mtl,
                                                 binding_offsets[b], b);
                        }
                        for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                            BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, uni_mtl, 0, b);
                        }
                        BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, uni_mtl,
                                             vs_uniform_offset, 16);
                        BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, uni_mtl,
                                             vs_pica_uniform_offset, 17);
                        const MTLGPUAddress mu_addr = scheduler.WriteMetal4InlineBytes(
                            &mesh_uniforms, sizeof(mesh_uniforms));
                        [mesh_tbl setAddress:mu_addr atIndex:18];
                        enc_state.mesh_buffers[18].valid = false;
                        if (use_uber_vs) {
                            const MTLGPUAddress uv_addr = scheduler.WriteMetal4InlineBytes(
                                &uber_vs_uni, sizeof(uber_vs_uni));
                            [mesh_tbl setAddress:uv_addr atIndex:20];
                            enc_state.mesh_buffers[20].valid = false;
                            BindBufferCachedMTL4(
                                mesh_tbl, enc_state.mesh_buffers,
                                uber_bytecode_buf != nil ? uber_bytecode_buf : uni_mtl, 0, 21);
                        }
                        BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers,
                                             draw_params.is_indexed ? stream_mtl : uni_mtl,
                                             draw_params.is_indexed ? draw_params.index_offset : 0,
                                             19);
                        if (use_gs_mesh) {
                            BindBufferCachedMTL4(mesh_tbl, enc_state.mesh_buffers, uni_mtl,
                                                 gs_pica_uniform_offset, 20);
                        }
                        const u32 tris_per_tg = MSL::MeshSubdivTrisPerThreadgroup(subdiv_level);
                        const u32 tg_count =
                            use_gs_mesh
                                ? ((mesh_uniforms.triangle_count + gs_params.invocations_per_tg -
                                    1u) /
                                   gs_params.invocations_per_tg)
                                : ((mesh_uniforms.triangle_count + tris_per_tg - 1u) /
                                   tris_per_tg);
                        [encoder4 setArgumentTable:mesh_tbl atStages:MTLRenderStageMesh];
                        [encoder4 drawMeshThreadgroups:MTLSizeMake(tg_count, 1, 1)
                            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
                        if (use_gs_mesh) {
                            gpu_mesh_gs_draw_enqueued = true;
                        }
                    }
                } else if (accelerate) {
                    BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers, uni_mtl,
                                         vs_uniform_offset, 16);
                    BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers, uni_mtl,
                                         vs_pica_uniform_offset, 17);
                    for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                        BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers, stream_mtl,
                                             binding_offsets[b], b);
                    }
                    if (use_uber_vs) {
                        for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                            BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers, uni_mtl, 0, b);
                        }
                        [vs_tbl setAddress:scheduler.WriteMetal4InlineBytes(&mesh_uniforms,
                                                                            sizeof(mesh_uniforms))
                                   atIndex:18];
                        [vs_tbl setAddress:scheduler.WriteMetal4InlineBytes(&uber_vs_uni,
                                                                            sizeof(uber_vs_uni))
                                   atIndex:20];
                        enc_state.vertex_buffers[18].valid = false;
                        enc_state.vertex_buffers[20].valid = false;
                        BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers,
                                             uber_bytecode_buf != nil ? uber_bytecode_buf : uni_mtl,
                                             0, 21);
                    }
                    [encoder4 setArgumentTable:vs_tbl atStages:MTLRenderStageVertex];
                    if (draw_params.is_indexed) {
                        const NSUInteger idx_bytes =
                            static_cast<NSUInteger>(draw_params.count) *
                            (draw_params.index_type == MTLIndexTypeUInt16 ? 2u : 4u);
                        [encoder4
                            drawIndexedPrimitives:draw_params.primitive_type
                                       indexCount:draw_params.count
                                        indexType:draw_params.index_type
                                      indexBuffer:(stream_mtl.gpuAddress + draw_params.index_offset)
                                indexBufferLength:idx_bytes
                                    instanceCount:1
                                       baseVertex:(use_uber_vs ? 0 : draw_params.base_vertex)
                                     baseInstance:0];
                    } else {
                        [encoder4 drawPrimitives:draw_params.primitive_type
                                     vertexStart:0
                                     vertexCount:draw_params.count];
                    }
                } else {
                    BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers, uni_mtl,
                                         vs_uniform_offset, 16);
                    BindBufferCachedMTL4(vs_tbl, enc_state.vertex_buffers, stream_mtl, sw_vbo_offset,
                                         0);
                    [encoder4 setArgumentTable:vs_tbl atStages:MTLRenderStageVertex];
                    [encoder4 drawPrimitives:MTLPrimitiveTypeTriangle
                                 vertexStart:0
                                 vertexCount:sw_vertex_count];
                }
            }
        } else {
        BindBufferCached<BufferStage::Fragment>(encoder, enc_state.frag_buffers, uni_mtl,
                                                fs_uniform_offset, 0);
        BindBufferCached<BufferStage::Fragment>(encoder, enc_state.frag_buffers, lf_mtl, 0, 1);
        BindBufferCached<BufferStage::Fragment>(encoder, enc_state.frag_buffers, lut_mtl, 0, 2);
        BindBufferCached<BufferStage::Fragment>(encoder, enc_state.frag_buffers, lut_mtl, 0, 3);

        static_assert(sizeof(fs_dyn) == sizeof(enc_state.frag_bytes4));
        if (!enc_state.has_frag_bytes4 ||
            std::memcmp(enc_state.frag_bytes4.data(), &fs_dyn, sizeof(fs_dyn)) != 0) {
            [encoder setFragmentBytes:&fs_dyn length:sizeof(fs_dyn) atIndex:4];
            std::memcpy(enc_state.frag_bytes4.data(), &fs_dyn, sizeof(fs_dyn));
            enc_state.has_frag_bytes4 = true;
        }
        if (used_uber) {
            if (!uber_uni_built) {
                uber_uni = MSL::BuildUberFSUniforms(regs, pipeline_info.blending.color_write_mask,
                                                    has_color_att, has_depth_att);
                uber_uni_built = true;
            }
            static_assert(sizeof(uber_uni) == sizeof(enc_state.frag_bytes5));
            if (!enc_state.has_frag_bytes5 ||
                std::memcmp(enc_state.frag_bytes5.data(), &uber_uni, sizeof(uber_uni)) != 0) {
                [encoder setFragmentBytes:&uber_uni length:sizeof(uber_uni) atIndex:5];
                std::memcpy(enc_state.frag_bytes5.data(), &uber_uni, sizeof(uber_uni));
                enc_state.has_frag_bytes5 = true;
            }
        }

        for (u32 i = 0; i < 3; ++i) {
            const void* t_ptr = (__bridge const void*)tex_handles[i];
            if (enc_state.frag_textures[i] != t_ptr) {
                [encoder setFragmentTexture:tex_handles[i] atIndex:i];
                enc_state.frag_textures[i] = t_ptr;
            }
            const void* s_ptr = (__bridge const void*)samp_handles[i];
            if (enc_state.frag_samplers[i] != s_ptr) {
                [encoder setFragmentSamplerState:samp_handles[i] atIndex:i];
                enc_state.frag_samplers[i] = s_ptr;
            }
        }
        for (u32 f = 0; f < 6; ++f) {
            const u32 slot = 3u + f;
            const void* t_ptr = (__bridge const void*)shadow_handles[f];
            if (enc_state.frag_textures[slot] != t_ptr) {
                [encoder setFragmentTexture:shadow_handles[f] atIndex:slot];
                enc_state.frag_textures[slot] = t_ptr;
            }
        }
        if (!pipeline_cache.UsesFramebufferFetch()) {
            const void* c_ptr = (__bridge const void*)color_copy_tex;
            if (enc_state.frag_textures[9] != c_ptr) {
                [encoder setFragmentTexture:color_copy_tex atIndex:9];
                enc_state.frag_textures[9] = c_ptr;
            }
        }

        if (use_mesh) {
            if (use_gs_mesh && gs_params.uses_object_shader) {
                for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                    BindBufferCached<BufferStage::Object>(encoder, enc_state.object_buffers,
                                                          stream_mtl, binding_offsets[b], b);
                }
                for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                    BindBufferCached<BufferStage::Object>(encoder, enc_state.object_buffers,
                                                          uni_mtl, 0, b);
                }
                BindBufferCached<BufferStage::Object>(encoder, enc_state.object_buffers, uni_mtl,
                                                      vs_pica_uniform_offset, 17);
                [encoder setObjectBytes:&mesh_uniforms length:sizeof(mesh_uniforms) atIndex:18];
                enc_state.object_buffers[18].valid = false;
                BindBufferCached<BufferStage::Object>(
                    encoder, enc_state.object_buffers,
                    draw_params.is_indexed ? stream_mtl : uni_mtl,
                    draw_params.is_indexed ? draw_params.index_offset : 0, 19);
                BindBufferCached<BufferStage::Object>(encoder, enc_state.object_buffers, uni_mtl,
                                                      gs_pica_uniform_offset, 20);
                BindBufferCached<BufferStage::Object>(
                    encoder, enc_state.object_buffers,
                    gs_params.is_variable_prim ? stream_mtl : uni_mtl,
                    gs_params.is_variable_prim ? var_desc_offset : 0, 21);

                BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers, uni_mtl,
                                                    vs_uniform_offset, 16);
                [encoder setMeshBytes:&mesh_uniforms length:sizeof(mesh_uniforms) atIndex:18];
                enc_state.mesh_buffers[18].valid = false;
                BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers, uni_mtl,
                                                    gs_pica_uniform_offset, 20);
                [encoder drawMeshThreadgroups:MTLSizeMake(mesh_uniforms.triangle_count, 1, 1)
                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
                gpu_mesh_gs_draw_enqueued = true;
            } else {
                for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                    BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers,
                                                        stream_mtl, binding_offsets[b], b);
                }
                for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                    BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers, uni_mtl,
                                                        0, b);
                }
                BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers, uni_mtl,
                                                    vs_uniform_offset, 16);
                BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers, uni_mtl,
                                                    vs_pica_uniform_offset, 17);
                [encoder setMeshBytes:&mesh_uniforms length:sizeof(mesh_uniforms) atIndex:18];
                enc_state.mesh_buffers[18].valid = false;
                if (use_uber_vs) {
                    [encoder setMeshBytes:&uber_vs_uni length:sizeof(uber_vs_uni) atIndex:20];
                    enc_state.mesh_buffers[20].valid = false;
                    BindBufferCached<BufferStage::Mesh>(
                        encoder, enc_state.mesh_buffers,
                        uber_bytecode_buf != nil ? uber_bytecode_buf : uni_mtl, 0, 21);
                }
                BindBufferCached<BufferStage::Mesh>(
                    encoder, enc_state.mesh_buffers,
                    draw_params.is_indexed ? stream_mtl : uni_mtl,
                    draw_params.is_indexed ? draw_params.index_offset : 0, 19);
                if (use_gs_mesh) {
                    BindBufferCached<BufferStage::Mesh>(encoder, enc_state.mesh_buffers, uni_mtl,
                                                        gs_pica_uniform_offset, 20);
                }
                const u32 tris_per_tg = MSL::MeshSubdivTrisPerThreadgroup(subdiv_level);
                const u32 tg_count =
                    use_gs_mesh
                        ? ((mesh_uniforms.triangle_count + gs_params.invocations_per_tg - 1u) /
                           gs_params.invocations_per_tg)
                        : ((mesh_uniforms.triangle_count + tris_per_tg - 1u) / tris_per_tg);
                [encoder drawMeshThreadgroups:MTLSizeMake(tg_count, 1, 1)
                    threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
                      threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
                if (use_gs_mesh) {
                    gpu_mesh_gs_draw_enqueued = true;
                }
            }
        } else if (accelerate) {
            BindBufferCached<BufferStage::Vertex>(encoder, enc_state.vertex_buffers, uni_mtl,
                                                  vs_uniform_offset, 16);
            BindBufferCached<BufferStage::Vertex>(encoder, enc_state.vertex_buffers, uni_mtl,
                                                  vs_pica_uniform_offset, 17);
            for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                BindBufferCached<BufferStage::Vertex>(encoder, enc_state.vertex_buffers,
                                                      stream_mtl, binding_offsets[b], b);
            }
            if (use_uber_vs) {
                for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                    BindBufferCached<BufferStage::Vertex>(encoder, enc_state.vertex_buffers,
                                                          uni_mtl, 0, b);
                }
                [encoder setVertexBytes:&mesh_uniforms length:sizeof(mesh_uniforms) atIndex:18];
                [encoder setVertexBytes:&uber_vs_uni length:sizeof(uber_vs_uni) atIndex:20];
                [encoder setVertexBuffer:(uber_bytecode_buf != nil ? uber_bytecode_buf : uni_mtl)
                                  offset:0
                                 atIndex:21];
            }
            if (draw_params.is_indexed) {
                [encoder drawIndexedPrimitives:draw_params.primitive_type
                                    indexCount:draw_params.count
                                     indexType:draw_params.index_type
                                   indexBuffer:stream_mtl
                             indexBufferOffset:draw_params.index_offset
                                 instanceCount:1
                                    baseVertex:(use_uber_vs ? 0 : draw_params.base_vertex)
                                  baseInstance:0];
            } else {
                [encoder drawPrimitives:draw_params.primitive_type
                            vertexStart:0
                            vertexCount:draw_params.count];
            }
        } else {
            BindBufferCached<BufferStage::Vertex>(encoder, enc_state.vertex_buffers, uni_mtl,
                                                  vs_uniform_offset, 16);
            BindBufferCached<BufferStage::Vertex>(encoder, enc_state.vertex_buffers, stream_mtl,
                                                  sw_vbo_offset, 0);
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:sw_vertex_count];
        }
        } // end Metal 3 path

        if (push_debug) {
            [active_enc popDebugGroup];
        }

        if (mv_want_record && rp_depth_tex != nil && rp_color_tex != nil &&
            rp_depth_tex.sampleCount == 1 && rp_color_tex.sampleCount == 1 &&
            rt_width >= 200 && rt_height >= 200 && uber_bytecode_buf != nil &&
            impl->has_last_vs_pica) {
            const bool writes_depth =
                regs.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                regs.framebuffer.output_merger.depth_write_enable != 0;
            const bool is_blended = pipeline_info.blending.alphablend_enable != 0;
            if (!is_blended || writes_depth) {
                const auto& va = regs.pipeline.vertex_attributes;
                PAddr first_loader_off = 0;
                for (const auto& loader : va.attribute_loaders) {
                    if (loader.component_count != 0 && loader.byte_count != 0) {
                        first_loader_off = loader.data_offset;
                        break;
                    }
                }
                const PAddr vbo_phys = va.GetPhysicalBaseAddress() + first_loader_off;
                const PAddr idx_phys =
                    is_indexed ? (va.GetPhysicalBaseAddress() + regs.pipeline.index_array.offset)
                               : 0;
                const u64 prog_hash = Common::HashCombine(
                    pica.vs_setup.GetProgramCodeHash(),
                    Common::HashCombine(pica.vs_setup.GetSwizzleDataHash(),
                                        static_cast<u64>(regs.vs.main_offset.Value())));
                const u64 layout_hash = Common::ComputeHash64(
                    mesh_uniforms.attribs.data(), sizeof(mesh_uniforms.attribs));
                const u64 geom_hash = Common::HashCombine(
                    Common::HashCombine(static_cast<u64>(vbo_phys), static_cast<u64>(idx_phys)),
                    Common::HashCombine(
                        Common::HashCombine(static_cast<u64>(draw_params.count),
                                            static_cast<u64>(mesh_uniforms.base_vertex)),
                        layout_hash));
                const bool is_flipped = pipeline_info.rasterization.flip_viewport.Value() != 0;
                const auto cull = pipeline_info.rasterization.cull_mode.Value();
                const auto& alpha_test = regs.framebuffer.output_merger.alpha_test;
                const bool uses_alpha_test =
                    alpha_test.enable != 0 &&
                    alpha_test.func != Pica::FramebufferRegs::CompareFunc::Always;

                MotionVectorPass::RecordedDraw rec{};
                rec.prog_hash = prog_hash;
                rec.geom_hash = geom_hash;
                rec.vs_uniform_offset = vs_uniform_offset;
                rec.vs_pica_uniform_offset = vs_pica_uniform_offset;
                rec.index_offset = draw_params.index_offset;
                rec.index_count = draw_params.count;
                rec.binding_count = pipeline_info.vertex_layout.binding_count;
                rec.binding_offsets = binding_offsets;
                rec.mesh_uniforms = mesh_uniforms;
                rec.uber_vs_uni = uber_vs_uni;
                rec.vp_x = vp_x;
                rec.vp_y = vp_y;
                rec.vp_w = vp_w;
                rec.vp_h = vp_h;
                rec.vp_znear = vp_znear;
                rec.vp_zfar = vp_zfar;
                rec.sc_x = sc_x;
                rec.sc_y = sc_y;
                rec.sc_w = sc_w;
                rec.sc_h = sc_h;
                rec.rt_width = rt_width;
                rec.rt_height = rt_height;
                rec.cull_mode = static_cast<u32>(PicaToMTL::CullMode(cull, is_flipped));
                rec.winding = static_cast<u32>(PicaToMTL::FrontFacingWinding(cull));
                rec.index_type = static_cast<u32>(draw_params.index_type);
                rec.primitive_type = static_cast<u32>(draw_params.primitive_type);
                rec.is_indexed = draw_params.is_indexed;
                rec.use_clip_planes = true;
                rec.uses_alpha_test = uses_alpha_test;
                rec.use_frag_depth = !hw_depth.use_hw_depth;
                rec.use_hw_depth = hw_depth.use_hw_depth;
                rec.writes_depth = writes_depth;
                rec.depth_w_buffering = (regs.rasterizer.depthmap_enable ==
                                         Pica::RasterizerRegs::DepthBuffering::WBuffering);
                rec.alpha_test_func = static_cast<u32>(alpha_test.func.Value());
                rec.alpha_test_ref = static_cast<s32>(alpha_test.ref.Value());
                const bool tex0_is_2d =
                    pica_textures[0].enabled &&
                    (pica_textures[0].config.type == TextureType::Texture2D ||
                     pica_textures[0].config.type == TextureType::Projection2D) &&
                    tex_handles[0] != nil && tex_handles[0] != null_2d_tex &&
                    tex_handles[0].textureType == MTLTextureType2D &&
                    tex_handles[0].sampleCount == 1 &&
                    (tex_handles[0].usage & MTLTextureUsageShaderRead) != 0 &&
                    tex_handles[0].storageMode != MTLStorageModeMemoryless &&
                    samp_handles[0] != nil;
                auto tev_alpha_uses_tex0 = [](const Pica::TexturingRegs& tex_regs,
                                              u32& out_alpha_scale) noexcept {
                    using Tev = Pica::TexturingRegs::TevStageConfig;
                    const auto stages = tex_regs.GetTevStages();
                    bool prev_is_tex0 = false;
                    bool buf_is_tex0 = false;
                    bool next_buf_is_tex0 = false;
                    u32 prev_scale = 1u;
                    u32 buf_scale = 1u;
                    u32 next_buf_scale = 1u;
                    for (u32 s = 0; s < 6; ++s) {
                        const auto& st = stages[s];
                        auto src_scale = [&](Tev::Source src, Tev::AlphaModifier mod) noexcept -> u32 {
                            if (mod != Tev::AlphaModifier::SourceAlpha) {
                                return 0u;
                            }
                            if (src == Tev::Source::Texture0) {
                                return 1u;
                            }
                            if (src == Tev::Source::Previous && prev_is_tex0) {
                                return prev_scale;
                            }
                            if (src == Tev::Source::PreviousBuffer && buf_is_tex0) {
                                return buf_scale;
                            }
                            return 0u;
                        };
                        const auto op = st.alpha_op.Value();
                        u32 stage_in_scale = 0u;
                        if (op == Tev::Operation::Replace) {
                            stage_in_scale =
                                src_scale(st.alpha_source1.Value(), st.alpha_modifier1.Value());
                        } else if (op == Tev::Operation::Modulate) {
                            const u32 s1 =
                                src_scale(st.alpha_source1.Value(), st.alpha_modifier1.Value());
                            const u32 s2 =
                                src_scale(st.alpha_source2.Value(), st.alpha_modifier2.Value());
                            // Only trust tex0.a cutout when not modulated by another texture.
                            auto other_is_extra_tex = [](Tev::Source src) noexcept {
                                return src == Tev::Source::Texture1 ||
                                       src == Tev::Source::Texture2 ||
                                       src == Tev::Source::Texture3;
                            };
                            if (s1 > 0u && !other_is_extra_tex(st.alpha_source2.Value())) {
                                stage_in_scale = s1;
                            } else if (s2 > 0u && !other_is_extra_tex(st.alpha_source1.Value())) {
                                stage_in_scale = s2;
                            }
                        }
                        const bool next_is_tex0 = (stage_in_scale > 0u);
                        const u32 next_scale =
                            next_is_tex0 ? std::min<u32>(stage_in_scale * st.GetAlphaMultiplier(), 64u)
                                         : 1u;
                        prev_is_tex0 = next_is_tex0;
                        prev_scale = next_scale;
                        buf_is_tex0 = next_buf_is_tex0;
                        buf_scale = next_buf_scale;
                        if (s < 4 &&
                            tex_regs.tev_combiner_buffer_input.TevStageUpdatesCombinerBufferAlpha(
                                s)) {
                            next_buf_is_tex0 = next_is_tex0;
                            next_buf_scale = next_scale;
                        }
                    }
                    out_alpha_scale = prev_scale;
                    return prev_is_tex0;
                };
                u32 tev_alpha_scale = 1u;
                if (uses_alpha_test && tex0_is_2d &&
                    tev_alpha_uses_tex0(regs.texturing, tev_alpha_scale)) {
                    rec.shadow_alpha_ready = true;
                    rec.alpha_scale = tev_alpha_scale;
                    rec.tex0_flags =
                        ((pica_textures[0].config.type == TextureType::Projection2D) ? 1u : 0u) |
                        ((unflipped_tex_mask & 1u) != 0u ? 2u : 0u);
                    rec.tex0_tex = tex_handles[0];
                    rec.tex0_samp = samp_handles[0];
                }
                rec.depth_scale = fs_data.depth_scale;
                rec.depth_offset = fs_data.depth_offset;
                rec.stream_cursor = stream_buffer.GetCursor();
                rec.uni_cursor = uniform_buffer.GetCursor();
                rec.stream_buf_size = stream_buffer.GetSize();
                rec.uni_buf_size = uniform_buffer.GetSize();
                rec.depth_tex = rp_depth_tex;
                rec.bytecode_buf = uber_bytecode_buf;
                rec.stream_buf = stream_mtl;
                rec.uni_buf = uni_mtl;
                impl->motion_vectors->RecordDraw(rec, impl->last_vs_pica);
            }
        }
    }

    if (framebuffer->shadow_rendering) {
        // Flush shadow render-pass writes before subsequent lighting passes sample the shadow buffer
        scheduler.EndEncoding();
    }

    if (framebuffer->color_id != VideoCore::SurfaceId{}) {
        Surface& color_surface = res_cache.GetSurface(framebuffer->color_id);
        if (color_surface.GetSampleCount() > 1) {
            // Inline MSAA resolve runs on render-pass end, allowing consecutive MSAA draws to
            // stay resident on tile memory without an extra Load+Resolve pass per draw.
            color_surface.SetMSAANeedsResolve(false);
        }
    }
    if (framebuffer->depth_id != VideoCore::SurfaceId{}) {
        Surface& depth_surface = res_cache.GetSurface(framebuffer->depth_id);
        if (depth_surface.GetSampleCount() > 1) {
            depth_surface.SetMSAANeedsResolve(false);
        }
        if (framebuffer->color_id != VideoCore::SurfaceId{}) {
            const Surface& color_surface = res_cache.GetSurface(framebuffer->color_id);
            if (color_surface.GetSampleCount() == 1 && depth_surface.GetSampleCount() == 1 &&
                color_surface.width >= 200 && color_surface.height >= 200) {
                id<MTLTexture> dt = depth_surface.Handle();
                if (dt != nil && dt.textureType == MTLTextureType2D &&
                    dt.storageMode != MTLStorageModeMemoryless &&
                    (dt.usage & MTLTextureUsageShaderRead) != 0 &&
                    (dt.pixelFormat == MTLPixelFormatDepth32Float ||
                     dt.pixelFormat == MTLPixelFormatDepth32Float_Stencil8 ||
                     dt.pixelFormat == MTLPixelFormatDepth16Unorm)) {
                    const bool writes_depth =
                        regs.framebuffer.framebuffer.allow_depth_stencil_write != 0 &&
                        regs.framebuffer.output_merger.depth_write_enable != 0;
                    if (impl->color_depth_links.size() > 64) {
                        impl->color_depth_links.clear();
                    }
                    const auto existing_it = impl->color_depth_links.find(color_surface.addr);
                    const bool is_new = existing_it == impl->color_depth_links.end() ||
                                        existing_it->second.depth_tex == nil;
                    // Never let a read-only/UI draw overwrite an active 3D scene depth link.
                    const bool should_update =
                        is_new || writes_depth || !existing_it->second.has_depth_write ||
                        existing_it->second.depth_tex == dt;
                    if (should_update) {
                        impl->color_depth_links[color_surface.addr] =
                            RasterizerMetal::Impl::DepthLink{
                                .color_addr = color_surface.addr,
                                .color_end = color_surface.end,
                                .depth_tex = dt,
                                .width = static_cast<u32>(dt.width),
                                .height = static_cast<u32>(dt.height),
                                .flip_y = false,
                                .has_depth_write = writes_depth ||
                                                   (!is_new && existing_it->second.depth_tex == dt &&
                                                    existing_it->second.has_depth_write),
                            };
                    }
                    if (IsFIDebugLogEnabled() && should_update && is_new &&
                        impl->depth_log_draw_count < 6) {
                        ++impl->depth_log_draw_count;
                        LOG_INFO(Render_Metal,
                                 "DepthLink Draw #{}: color={:#x}..{:#x} ({}x{}), depth={}x{} "
                                 "fmt={} write={}",
                                 impl->depth_log_draw_count, color_surface.addr, color_surface.end,
                                 color_surface.width, color_surface.height,
                                 static_cast<u32>(dt.width), static_cast<u32>(dt.height),
                                 static_cast<u32>(dt.pixelFormat), writes_depth);
                    }
                }
            }
        }
    }

    if (use_gs_mesh && gs_params.invocation_count > 0 && gpu_mesh_gs_draw_enqueued &&
        gs_params.uses_b15_init) {
        SetGSGpuB15Seeded(true, gs_params.b15_program_hash, gs_params.b15_uniforms_hash);
    } else if (use_gs_mesh) {
        SetGSGpuB15Seeded(false);
    }

    if (!accelerate) {
        vertex_batch.clear();
    }
    return true;
    } // @autoreleasepool
}

void RasterizerMetal::FlushAll() {
    res_cache.FlushAll();
}

void RasterizerMetal::FlushRegion(PAddr addr, u32 size) {
    ++perf_metrics.flush_region_calls;
    TextureRuntime::DownloadCallerScope caller_scope{
        runtime, TextureRuntime::DownloadCaller::ExternalFlushRegion};
    res_cache.FlushRegion(addr, size);
}

void RasterizerMetal::InvalidateRegion(PAddr addr, u32 size) {
    ++perf_metrics.invalidate_region_calls;
    if (size <= 8) {
        ++perf_metrics.invalidate_region_le8;
    }
    TextureRuntime::DownloadCallerScope caller_scope{
        runtime, TextureRuntime::DownloadCaller::InvalidateRegion};
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    ++perf_metrics.flush_invalidate_calls;
    TextureRuntime::DownloadCallerScope caller_scope{
        runtime, TextureRuntime::DownloadCaller::FlushAndInvalidate};
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::ClearAll(bool flush) {
    pending_accelerated_fallback = false;
    SetGSGpuB15Seeded(false);
    impl->InvalidateNullObjects();
    if (impl->motion_vectors) {
        impl->motion_vectors->Reset();
    }
    impl->active_top_depth_tex = nil;
    impl->last_top_mv_depth_tex = nil;
    impl->last_top_mv_src_addr = 0;
    impl->last_top_mv_frame_id = 0;
    impl->last_top_shadow_frame_id = 0;
    impl->last_top_mv_scene_cut = false;
    impl->top_mv_replayed_this_frame = false;
    TextureRuntime::DownloadCallerScope caller_scope{runtime,
                                                     TextureRuntime::DownloadCaller::ClearAll};
    res_cache.ClearAll(flush);
}

void RasterizerMetal::SetActiveTopDepthTexture(id<MTLTexture> depth_tex) noexcept {
    if (impl) {
        impl->active_top_depth_tex = depth_tex;
        impl->top_mv_replayed_this_frame = false;
    }
}

id<MTLTexture> RasterizerMetal::GetMotionVectorTexture(u64 frame_id) const noexcept {
    if (!impl || !impl->motion_vectors) {
        return nil;
    }
    return impl->motion_vectors->GetMotionVectorTexture(frame_id);
}

id<MTLTexture> RasterizerMetal::RenderMotionVectors(id<MTLTexture> depth_src, bool& out_scene_cut,
                                                    u64* out_frame_id) {
    if (!impl || !impl->motion_vectors) {
        out_scene_cut = false;
        if (out_frame_id != nullptr) {
            *out_frame_id = 0;
        }
        return nil;
    }
    return impl->motion_vectors->Replay(scheduler, depth_src, out_scene_cut, out_frame_id);
}

id<MTLTexture> RasterizerMetal::GetShadowMapTexture(u64 frame_id,
                                                    ShadowMapParams& out_params) const noexcept {
    if (!impl || !impl->motion_vectors) {
        return nil;
    }
    return impl->motion_vectors->GetShadowMapTexture(frame_id, out_params);
}

id<MTLTexture> RasterizerMetal::RenderShadowMap(id<MTLTexture> depth_src,
                                                const ShadowMapParams& params,
                                                u64* out_frame_id) {
    if (!impl || !impl->motion_vectors) {
        if (out_frame_id != nullptr) {
            *out_frame_id = 0;
        }
        return nil;
    }
    return impl->motion_vectors->ReplayShadowMap(scheduler, depth_src, params, out_frame_id, true);
}

void RasterizerMetal::SetShadowSceneBounds(float center_z, float half_extent) noexcept {
    if (impl) {
        impl->shadow_center_z = std::clamp(center_z, 2.0f, 60.0f);
        impl->shadow_half_extent = std::clamp(half_extent, 4.0f, 80.0f);
    }
}

bool RasterizerMetal::GetDetectedProjection(float& out_fov_deg, float& out_far_near_ratio,
                                            float& out_near_plane) const noexcept {
    if (!impl || !impl->motion_vectors) {
        return false;
    }
    return impl->motion_vectors->GetDetectedProjection(out_fov_deg, out_far_near_ratio,
                                                       out_near_plane);
}

ShadowMapParams RasterizerMetal::BuildDefaultShadowMapParams(u32 out_w, u32 out_h,
                                                             bool is_landscape) const noexcept {
    const DepthEnhancerConfig cfg = DepthEnhancerConfig::FromSettings();
    const float cz = impl ? impl->shadow_center_z : 11.0f;
    const float he = impl ? impl->shadow_half_extent : 19.0f;
    float fov_deg = cfg.fov_deg;
    float far_near_ratio = cfg.far_near_ratio;
    float near_plane = 0.0f;
    float det_fov = 0.0f, det_k = 0.0f, det_n = 0.0f;
    if (GetDetectedProjection(det_fov, det_k, det_n)) {
        const char* fov_env = std::getenv("AZAHAR_METAL_ENHANCE_FOV");
        const char* fn_env = std::getenv("AZAHAR_METAL_ENHANCE_FAR_NEAR");
        const bool fov_override = (fov_env != nullptr && fov_env[0] != '\0');
        const bool fn_override = (fn_env != nullptr && fn_env[0] != '\0');
        if (!fov_override) {
            fov_deg = det_fov;
        }
        if (!fn_override) {
            far_near_ratio = det_k;
        }
        if (!fov_override && !fn_override) {
            near_plane = det_n;
        }
    }
    return ShadowMapParams::Build(out_w, out_h, is_landscape, fov_deg, far_near_ratio,
                                  cfg.sun_azimuth_deg, cfg.sun_elevation_deg, cz, he,
                                  cfg.sky_threshold, near_plane);
}

void RasterizerMetal::ReleaseMotionVectorResources(u64 retire_tick) {
    if (impl) {
        impl->active_top_depth_tex = nil;
        impl->last_top_mv_depth_tex = nil;
        impl->last_top_mv_src_addr = 0;
        impl->last_top_mv_frame_id = 0;
        impl->last_top_mv_scene_cut = false;
        impl->top_mv_replayed_this_frame = false;
        if (impl->motion_vectors) {
            impl->motion_vectors->ReleaseResources(retire_tick);
        }
    }
}

bool RasterizerMetal::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    if (!res_cache.AccelerateDisplayTransfer(config)) {
        ++perf_metrics.display_transfer_sw_fallbacks;
        return false;
    }
    const PAddr src_addr = config.GetPhysicalInputAddress();
    const PAddr dst_addr = config.GetPhysicalOutputAddress();
    const auto* link = impl->FindDepthLink(src_addr);
    if (link != nullptr) {
        const bool src_tiled = !config.input_linear;
        const bool dst_tiled = (config.input_linear != config.dont_swizzle);
        const bool flip_v = (src_tiled != dst_tiled) != (config.flip_vertically != 0);
        auto copy = *link;
        const u32 out_bpp = std::max<u32>(Pica::BytesPerPixel(config.output_format), 1u);
        const u32 out_bytes = std::max<u32>(config.output_width * config.output_height * out_bpp, 1u);
        copy.color_addr = dst_addr;
        copy.color_end = dst_addr + out_bytes;
        copy.flip_y = (copy.flip_y != flip_v);
        copy.mv_frame_id = 0;
        copy.shadow_frame_id = 0;
        copy.mv_scene_cut = false;
        id<MTLTexture> active_top_depth = impl->active_top_depth_tex;
        id<MTLTexture> link_depth = link->depth_tex;
        const bool is_top_transfer =
            std::max<u32>(config.output_width, config.output_height) >= 360u &&
            std::min<u32>(config.output_width, config.output_height) >= 200u;
        const bool matches_top_depth =
            link_depth != nil &&
            (active_top_depth == nil || link_depth == active_top_depth ||
             (link->width == static_cast<u32>(active_top_depth.width) &&
              link->height == static_cast<u32>(active_top_depth.height) &&
              link_depth.pixelFormat == active_top_depth.pixelFormat));
        const bool want_mv = Settings::values.enable_metalfx_frame_interpolation.GetValue();
        const DepthEnhancerConfig enh_cfg_xfer = DepthEnhancerConfig::FromSettings();
        const bool want_shadow =
            enh_cfg_xfer.enabled && enh_cfg_xfer.sun_shadows_enabled &&
            enh_cfg_xfer.sun_shadow_strength > 0.001f && enh_cfg_xfer.shadow_mode == 1u;
        if ((want_mv || want_shadow) &&
            impl->motion_vectors && impl->motion_vectors->IsEnabled() &&
            is_top_transfer && matches_top_depth) {
            id<MTLTexture> last_mv_depth = impl->last_top_mv_depth_tex;
            const bool is_new_depth_for_frame =
                impl->top_mv_replayed_this_frame && link_depth != last_mv_depth;
            if ((!impl->top_mv_replayed_this_frame || is_new_depth_for_frame) &&
                impl->motion_vectors->HasPendingDrawsForDepth(link_depth)) {
                bool mv_cut = false;
                u64 mv_fid = 0;
                u64 shadow_fid = 0;
                if (want_mv) {
                    (void)impl->motion_vectors->Replay(scheduler, link_depth, mv_cut, &mv_fid,
                                                       !want_shadow);
                }
                if (want_shadow) {
                    const u32 out_w = std::max<u32>(config.output_width, config.output_height);
                    const u32 out_h = std::min<u32>(config.output_width, config.output_height);
                    const u32 scale = std::max<u32>(1u, Settings::values.resolution_factor.GetValue());
                    const ShadowMapParams sp =
                        BuildDefaultShadowMapParams(out_w * scale, out_h * scale, true);
                    (void)impl->motion_vectors->ReplayShadowMap(scheduler, link_depth, sp,
                                                                &shadow_fid, true);
                }
                impl->last_top_mv_src_addr = src_addr;
                impl->last_top_mv_depth_tex = link_depth;
                impl->last_top_mv_frame_id = mv_fid;
                impl->last_top_shadow_frame_id = shadow_fid;
                impl->last_top_mv_scene_cut = mv_cut;
                impl->top_mv_replayed_this_frame = true;
                copy.mv_frame_id = mv_fid;
                copy.shadow_frame_id = shadow_fid;
                copy.mv_scene_cut = mv_cut;
            } else if (src_addr == impl->last_top_mv_src_addr && link_depth == last_mv_depth &&
                       (impl->last_top_mv_frame_id != 0 || impl->last_top_shadow_frame_id != 0)) {
                copy.mv_frame_id = impl->last_top_mv_frame_id;
                copy.shadow_frame_id = impl->last_top_shadow_frame_id;
                copy.mv_scene_cut = impl->last_top_mv_scene_cut;
                if (impl->top_mv_replayed_this_frame) {
                    impl->motion_vectors->ClearPendingDraws();
                }
            }
        }
        if (impl->color_depth_links.size() > 64) {
            impl->color_depth_links.clear();
        }
        impl->color_depth_links[dst_addr] = copy;
        if (IsFIDebugLogEnabled() && impl->depth_log_xfer_count < 6) {
            ++impl->depth_log_xfer_count;
            LOG_INFO(Render_Metal,
                     "DepthLink DisplayTransfer #{}: {:#x} -> {:#x} ({}x{}, flip_v={}, total_flip={})",
                     impl->depth_log_xfer_count, src_addr, dst_addr,
                     static_cast<u32>(config.output_width), static_cast<u32>(config.output_height),
                     flip_v, copy.flip_y);
        }
    } else if (IsFIDebugLogEnabled() && impl->depth_log_xfer_count < 6 &&
               config.output_width >= 200 && config.output_height >= 200) {
        ++impl->depth_log_xfer_count;
        LOG_INFO(Render_Metal,
                 "DepthLink DisplayTransfer MISS #{}: {:#x} -> {:#x} ({}x{}, links={})",
                 impl->depth_log_xfer_count, src_addr, dst_addr,
                 static_cast<u32>(config.output_width), static_cast<u32>(config.output_height),
                 impl->color_depth_links.size());
    }
    return true;
}

bool RasterizerMetal::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    if (!res_cache.AccelerateTextureCopy(config)) {
        ++perf_metrics.texture_copy_sw_fallbacks;
        return false;
    }
    const PAddr src_addr = config.GetPhysicalInputAddress();
    const PAddr dst_addr = config.GetPhysicalOutputAddress();
    if (const auto* link = impl->FindDepthLink(src_addr); link != nullptr) {
        auto copy = *link;
        const u32 out_bytes = std::max<u32>(config.texture_copy.size, 1u);
        copy.color_addr = dst_addr;
        copy.color_end = dst_addr + out_bytes;
        if (impl->color_depth_links.size() > 64) {
            impl->color_depth_links.clear();
        }
        impl->color_depth_links[dst_addr] = copy;
    }
    return true;
}

bool RasterizerMetal::AccelerateFill(const Pica::MemoryFillConfig& config) {
    return res_cache.AccelerateFill(config);
}

bool RasterizerMetal::AccelerateDisplay(const Pica::FramebufferConfig& config,
                                        PAddr framebuffer_addr, u32 pixel_stride,
                                        ScreenInfo& screen_info) {
    if (framebuffer_addr == 0) {
        return false;
    }

    @autoreleasepool {
        VideoCore::SurfaceParams src_params;
        src_params.addr = framebuffer_addr;
        src_params.width = std::min(config.width.Value(), pixel_stride);
        src_params.height = config.height.Value();
        src_params.stride = pixel_stride;
        src_params.is_tiled = false;
        src_params.pixel_format = VideoCore::PixelFormatFromGPUPixelFormat(config.color_format);
        src_params.UpdateParams();

        const auto [src_surface_id, src_rect] =
            res_cache.GetSurfaceSubRect(src_params, VideoCore::ScaleMatch::Ignore, true);
        if (!src_surface_id) {
            return false;
        }

        const Surface& src_surface = res_cache.GetSurface(src_surface_id);
        if (src_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(const_cast<Surface&>(src_surface));
        }
        const u32 scaled_width = src_surface.GetScaledWidth();
        const u32 scaled_height = src_surface.GetScaledHeight();

        screen_info.SetDisplayTexture(src_surface.Handle());
        const auto tc = Common::Rectangle<f32>{
            static_cast<f32>(src_rect.bottom) / static_cast<f32>(scaled_height),
            static_cast<f32>(src_rect.left) / static_cast<f32>(scaled_width),
            static_cast<f32>(src_rect.top) / static_cast<f32>(scaled_height),
            static_cast<f32>(src_rect.right) / static_cast<f32>(scaled_width),
        };
        screen_info.texcoords = tc;

        id<MTLTexture> linked_depth = nil;
        Common::Rectangle<f32> depth_tc = tc;
        const auto* link = impl->FindExactDepthLink(framebuffer_addr);
        if (link == nullptr) {
            link = impl->FindExactDepthLink(src_surface.addr);
        }
        if (link == nullptr) {
            link = impl->FindDepthLink(framebuffer_addr);
        }
        if (link == nullptr) {
            link = impl->FindDepthLink(src_surface.addr);
        }
        if (link != nullptr) {
            id<MTLTexture> dt = link->depth_tex;
            if (dt != nil && link->width >= src_rect.GetWidth() &&
                link->height >= src_rect.GetHeight()) {
                linked_depth = dt;
                // Sample depth_src in unflipped, horizontally matched PICA coordinates (0..size),
                // avoiding DisplayTransfer's flip/padding offset (e.g. 64px in 1024x1664).
                const f32 w_frac = std::clamp(
                    static_cast<f32>(src_rect.GetWidth()) / static_cast<f32>(link->width),
                    0.0f, 1.0f);
                const f32 h_frac = std::clamp(
                    static_cast<f32>(src_rect.GetHeight()) / static_cast<f32>(link->height),
                    0.0f, 1.0f);
                depth_tc = Common::Rectangle<f32>{h_frac, 0.0f, 0.0f, w_frac};
            }
        }
        if (IsFIDebugLogEnabled() && impl->depth_log_disp_count < 6 && src_rect.GetWidth() >= 200) {
            ++impl->depth_log_disp_count;
            LOG_INFO(Render_Metal,
                     "DepthLink Display #{}: fb={:#x} surf={:#x} src_rect=({},{},{},{}) "
                     "scaled={}x{} link={} linked={} link_sz={}x{} flip_y={} "
                     "color_tc=({:.3f},{:.3f},{:.3f},{:.3f}) depth_tc=({:.3f},{:.3f},{:.3f},{:.3f}) "
                     "links={} mv_fid={}",
                     impl->depth_log_disp_count, framebuffer_addr, src_surface.addr,
                     src_rect.left, src_rect.bottom, src_rect.right, src_rect.top,
                     scaled_width, scaled_height, link != nullptr, linked_depth != nil,
                     link ? link->width : 0, link ? link->height : 0,
                     link ? link->flip_y : false,
                     tc.left, tc.top, tc.right, tc.bottom,
                     depth_tc.left, depth_tc.top, depth_tc.right, depth_tc.bottom,
                     impl->color_depth_links.size(), link ? link->mv_frame_id : 0);
        }
        screen_info.SetDepthTexture(linked_depth, depth_tc);
        screen_info.mv_frame_id = (link != nullptr) ? link->mv_frame_id : 0;
        screen_info.shadow_frame_id = (link != nullptr) ? link->shadow_frame_id : 0;
        screen_info.mv_scene_cut = (link != nullptr) ? link->mv_scene_cut : false;
        return true;
    }
}

bool IsFIDebugLogEnabled() noexcept {
    static const bool enabled = [] {
        const char* env = std::getenv("AZAHAR_METAL_FI_DEBUG");
        return env != nullptr && env[0] != '\0' && env[0] != '0';
    }();
    return enabled;
}

void ResolveSubdivSettings(u32& out_level, float& out_strength) noexcept {
    bool enabled = Settings::values.enable_metal_enhanced.GetValue() &&
                   Settings::values.enhanced_subdiv_enabled.GetValue();
    u32 level = std::clamp<u32>(Settings::values.enhanced_subdiv_level.GetValue(), 1u, 3u);
    float strength = std::clamp(Settings::values.enhanced_subdiv_strength.GetValue(), 0.0f, 1.0f);

    static const int env_level = []() -> int {
        const char* env = std::getenv("AZAHAR_METAL_SUBDIV_LEVEL");
        if (env == nullptr || env[0] == '\0') {
            return -1;
        }
        return std::clamp(std::atoi(env), 0, 3);
    }();
    static const float env_strength = []() -> float {
        const char* env = std::getenv("AZAHAR_METAL_SUBDIV_STRENGTH");
        if (env == nullptr || env[0] == '\0') {
            return -1.0f;
        }
        return std::clamp(static_cast<float>(std::atof(env)), 0.0f, 1.0f);
    }();

    if (env_level >= 0) {
        enabled = (env_level > 0);
        level = static_cast<u32>(env_level);
    }
    if (env_strength >= 0.0f) {
        strength = env_strength;
    }

    if (!enabled || level == 0u || strength <= 1e-4f) {
        out_level = 0u;
        out_strength = 0.0f;
        return;
    }
    out_level = level;
    out_strength = strength;
}

bool HasSubdivNormalAndViewSemantics(const Pica::RegsInternal& regs) noexcept {
    bool has_quat = false;
    bool has_view = false;
    const u32 vs_out_total = std::min<u32>(regs.rasterizer.vs_output_total & 7u, 7u);
    for (u32 s = 0; s < vs_out_total; ++s) {
        const auto& am = regs.rasterizer.vs_output_attributes[s];
        const std::array<u32, 4> sm{
            static_cast<u32>(am.map_x.Value()),
            static_cast<u32>(am.map_y.Value()),
            static_cast<u32>(am.map_z.Value()),
            static_cast<u32>(am.map_w.Value()),
        };
        for (u32 c : sm) {
            if (c >= 0x04u && c <= 0x07u) {
                has_quat = true;
            }
            if (c >= 0x12u && c <= 0x14u) {
                has_view = true;
            }
        }
    }
    return has_quat && has_view;
}

} // namespace Metal
