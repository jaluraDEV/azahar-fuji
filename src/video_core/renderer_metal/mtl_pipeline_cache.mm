// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <future>
#include <mutex>
#include <optional>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif
#include <shared_mutex>
#include <thread>
#include <type_traits>
#include <utility>
#include <tsl/robin_map.h>
#include <unordered_map>
#include <unordered_set>
#include "common/alignment.h"
#include "common/hash.h"
#include "common/logging/log.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread_worker.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_shader_disk_cache.h"
#include "video_core/renderer_metal/pica_to_mtl.h"
#include "video_core/shader/generator/msl_fs_shader_gen.h"
#include "video_core/shader/generator/msl_shader_gen.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/profile.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Metal {

using namespace Pica::Shader::Generator;

namespace {

struct CompiledShader {
    id<MTLFunction> func = nil;
    u64 hash = 0;
};

struct CompiledMeshGS {
    id<MTLFunction> mesh_func = nil;
    id<MTLFunction> object_func = nil;
    u32 payload_bytes = 0;
    u64 hash = 0;
};

struct BuiltPipeline {
    id<MTLRenderPipelineState> pso = nil;
    id desc_copy = nil;
};

constexpr std::size_t kArchiveShardMaxPipelines = 64u;

u32 ComputeGameplayCompileConcurrency() {
    const u32 hw_cores = std::thread::hardware_concurrency();
    if (hw_cores == 0u) {
        return 4u;
    }
    return std::clamp<u32>(hw_cores / 2u, 4u, 6u);
}

u32 ComputePrewarmWorkerCount() {
    return std::clamp(std::thread::hardware_concurrency() / 2u, 2u, 4u);
}

bool IsCompiledShaderValid(id<MTLFunction> func) noexcept {
    return func != nil;
}

bool IsCompiledShaderValid(const CompiledMeshGS& gs) noexcept {
    return gs.mesh_func != nil;
}

class CompileGate {
public:
    explicit CompileGate(u32 initial_limit) : limit{std::max(initial_limit, 1u)} {}

    void SetLimit(u32 new_limit) {
        {
            std::lock_guard lock{mutex};
            limit = std::max(new_limit, 1u);
        }
        cv.notify_all();
    }

    u32 GetLimit() const noexcept {
        std::lock_guard lock{mutex};
        return limit;
    }

    void Acquire(bool track_gameplay_peak) {
        std::unique_lock lock{mutex};
        cv.wait(lock, [this] { return active < limit; });
        ++active;
        if (track_gameplay_peak) {
            u32 prev = max_gameplay_active.load(std::memory_order_relaxed);
            while (prev < active &&
                   !max_gameplay_active.compare_exchange_weak(
                       prev, active, std::memory_order_relaxed, std::memory_order_relaxed)) {
            }
        }
    }

    void Release() {
        {
            std::lock_guard lock{mutex};
            --active;
        }
        cv.notify_one();
    }

    u32 MaxGameplayActive() const noexcept {
        return max_gameplay_active.load(std::memory_order_relaxed);
    }

    void ResetGameplayPeak() noexcept {
        max_gameplay_active.store(0, std::memory_order_relaxed);
    }

    struct ScopedPermit {
        CompileGate& gate;
        explicit ScopedPermit(CompileGate& g, bool track_gameplay_peak) : gate{g} {
            gate.Acquire(track_gameplay_peak);
        }
        ~ScopedPermit() {
            gate.Release();
        }
        ScopedPermit(const ScopedPermit&) = delete;
        ScopedPermit& operator=(const ScopedPermit&) = delete;
    };

private:
    mutable std::mutex mutex;
    std::condition_variable cv;
    u32 active{0};
    u32 limit{4u};
    std::atomic<u32> max_gameplay_active{0};
};

struct AtomicCompileMetrics {
    std::atomic<u64> sync_library_compiles{0};
    std::atomic<u64> sync_pipeline_compiles{0};
    std::atomic<u64> async_library_compiles{0};
    std::atomic<u64> async_pipeline_compiles{0};
    std::atomic<u64> dedup_shader_hits{0};
    std::atomic<u64> mesh_gs_async_cpu_fallbacks{0};
    std::atomic<u64> accelerated_async_cpu_fallbacks{0};
    std::atomic<u64> uber_fallback_draws{0};
    std::atomic<u64> uber_ondemand_pso_compiles{0};
    std::atomic<u64> hw_uber_bridge_draws{0};
    std::atomic<u64> uber_vs_draws{0};

    void Reset() noexcept {
        sync_library_compiles.store(0, std::memory_order_relaxed);
        sync_pipeline_compiles.store(0, std::memory_order_relaxed);
        async_library_compiles.store(0, std::memory_order_relaxed);
        async_pipeline_compiles.store(0, std::memory_order_relaxed);
        dedup_shader_hits.store(0, std::memory_order_relaxed);
        mesh_gs_async_cpu_fallbacks.store(0, std::memory_order_relaxed);
        accelerated_async_cpu_fallbacks.store(0, std::memory_order_relaxed);
        uber_fallback_draws.store(0, std::memory_order_relaxed);
        uber_ondemand_pso_compiles.store(0, std::memory_order_relaxed);
        hw_uber_bridge_draws.store(0, std::memory_order_relaxed);
        uber_vs_draws.store(0, std::memory_order_relaxed);
    }
};

struct UberPipelineKey {
    u32 color_pixel_format{};
    u32 depth_pixel_format{};
    u8 sample_count{1};
    u8 is_cube{0};
    u8 shadow_rendering{0};
    u8 use_hw_depth{0};

    bool operator==(const UberPipelineKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<UberPipelineKey>);

struct UberKeyHash {
    std::size_t operator()(const UberPipelineKey& k) const {
        return static_cast<std::size_t>(Common::ComputeStructHash64(k));
    }
};

struct BridgePipelineKey {
    u64 vs_hash{};
    u64 vertex_layout_hash{};
    u32 color_pixel_format{};
    u32 depth_pixel_format{};
    u8 sample_count{1};
    u8 is_cube{0};
    u8 shadow_rendering{0};
    u8 use_hw_depth{0};
    u8 is_mesh_shader{0};
    u8 is_mesh_gs{0};
    u8 mesh_gs_uses_object{0};
    u8 _pad{0};
    u32 mesh_gs_payload_bytes{0};
    u32 _pad1{0};

    u64 Hash() const {
        return Common::ComputeStructHash64(*this);
    }

    bool operator==(const BridgePipelineKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<BridgePipelineKey>);

struct BridgeKeyHash {
    std::size_t operator()(const BridgePipelineKey& k) const {
        return static_cast<std::size_t>(k.Hash());
    }
};

struct PipelineHashKey {
    u64 vs_hash{};
    u64 fs_hash{};
    u64 vertex_layout_hash{};
    BlendingState blending{};
    AttachmentInfo attachments{};
    u8 is_hw_vs{};
    u8 is_mesh_shader{};
    u8 is_mesh_gs{};
    u8 mesh_gs_uses_object{0};
    u32 mesh_gs_payload_bytes{0};

    u64 Hash() const {
        return Common::ComputeStructHash64(*this);
    }

    bool operator==(const PipelineHashKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<PipelineHashKey>);

BlendingState NormalizeBlendingForPipeline(BlendingState b, const AttachmentInfo& att) {
    if (att.shadow_rendering != 0 || att.color_pixel_format == 0) {
        return BlendingState{};
    }
    b.logic_op = Pica::FramebufferRegs::LogicOp::Copy;
    if (b.shader_blend_or_logic_op != 0 || b.alphablend_enable == 0) {
        b.shader_blend_or_logic_op = 0;
        b.alphablend_enable = 0;
        b.color_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
        b.alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
        b.src_color_blend_factor = Pica::FramebufferRegs::BlendFactor::One;
        b.dst_color_blend_factor = Pica::FramebufferRegs::BlendFactor::Zero;
        b.src_alpha_blend_factor = Pica::FramebufferRegs::BlendFactor::One;
        b.dst_alpha_blend_factor = Pica::FramebufferRegs::BlendFactor::Zero;
    }
    return b;
}

DepthStencilState NormalizeDepthStencilState(DepthStencilState ds, const AttachmentInfo& att) {
    if (att.depth_pixel_format == 0 || att.shadow_rendering != 0) {
        ds.depth_test_enable.Assign(0);
        ds.depth_write_enable.Assign(0);
        ds.stencil_test_enable.Assign(0);
    } else if (att.depth_pixel_format !=
               static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8)) {
        ds.stencil_test_enable.Assign(0);
    }
    if (ds.depth_test_enable.Value() == 0) {
        ds.depth_compare_op.Assign(Pica::FramebufferRegs::CompareFunc::Always);
    }
    if (ds.stencil_test_enable.Value() == 0) {
        ds.stencil_fail_op.Assign(Pica::FramebufferRegs::StencilAction::Keep);
        ds.stencil_pass_op.Assign(Pica::FramebufferRegs::StencilAction::Keep);
        ds.stencil_depth_fail_op.Assign(Pica::FramebufferRegs::StencilAction::Keep);
        ds.stencil_compare_op.Assign(Pica::FramebufferRegs::CompareFunc::Always);
        ds.stencil_compare_mask.Assign(0);
        ds.stencil_write_mask.Assign(0);
    }
    return ds;
}

void NormalizeFSConfigForMetal(Pica::Shader::FSConfig& fs_cfg) {
    fs_cfg.Normalize();

    // 1. Alpha-test & Scissor-test (24 -> 2 variants): preserve Early-Z when neither discards.
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    if (fs_cfg.framebuffer.shadow_rendering != 0) {
        fs_cfg.framebuffer.alpha_test_func.Assign(CompareFunc::Always);
    }
    const bool needs_discard =
        (fs_cfg.framebuffer.alpha_test_func != CompareFunc::Always) ||
        (fs_cfg.framebuffer.scissor_test_mode != ScissorMode::Disabled);
    if (!needs_discard) {
        fs_cfg.framebuffer.alpha_test_func.Assign(CompareFunc::Always);
        fs_cfg.framebuffer.scissor_test_mode.Assign(ScissorMode::Disabled);
    } else {
        fs_cfg.framebuffer.alpha_test_func.Assign(CompareFunc::GreaterThan);
        fs_cfg.framebuffer.scissor_test_mode.Assign(ScissorMode::Include);
    }

    // 2. Color truncation, color format, and blend/logic-op state live in MetalFSDynamicUniforms
    // and MetalBlendConfig respectively rather than FSConfig.
    fs_cfg.framebuffer.truncate_color.Assign(0);
    fs_cfg.framebuffer.color_format.Assign(Pica::Shader::FramebufferConfig::NoColorFormat);
    fs_cfg.framebuffer.alphablend_enable.Assign(0);
    fs_cfg.framebuffer.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
    fs_cfg.framebuffer.requested_logic_op = Pica::FramebufferRegs::LogicOp::Copy;
    fs_cfg.framebuffer.requested_rgb_blend = {};
    fs_cfg.framebuffer.requested_alpha_blend = {};

    // 3. ProcTex width, mip level offsets, and unused LOD bounds
    fs_cfg.proctex.lut_width = 0;
    fs_cfg.proctex.lut_offset0 = 0;
    fs_cfg.proctex.lut_offset1 = 0;
    fs_cfg.proctex.lut_offset2 = 0;
    fs_cfg.proctex.lut_offset3 = 0;
    fs_cfg.proctex.lod_min = 0;
    fs_cfg.proctex.lod_max = 0;

    // 4. Fog: collapse None/Fog (leave Gas distinct) and move fog_flip into MetalFSDynamicUniforms.
    using FogMode = Pica::TexturingRegs::FogMode;
    fs_cfg.texture.fog_flip.Assign(0);
    if (fs_cfg.framebuffer.shadow_rendering != 0) {
        fs_cfg.texture.fog_mode.Assign(FogMode::None);
    } else if (fs_cfg.texture.fog_mode == FogMode::None ||
               fs_cfg.texture.fog_mode == FogMode::Fog) {
        fs_cfg.texture.fog_mode.Assign(FogMode::Fog);
    }

    // 5. Texture border color enable flags are passed in tex_border_enable_mask.
    using WrapMode = Pica::TexturingRegs::TextureConfig::WrapMode;
    fs_cfg.texture.texture_border_color = {};
    fs_cfg.texture.requested_wrap.fill({WrapMode::ClampToEdge, WrapMode::ClampToEdge});
}

struct PendingVSJob {
    bool active{false};
    bool is_mesh{false};
    bool is_mesh_gs{false};
    u64 hash{};
    PicaVSConfig config{};
    ExtraVSConfig extra{};
    MSL::MetalMeshGSConfig mesh_gs_config{};
    std::vector<u32> program_code;
    std::vector<u32> swizzle_data;
    std::vector<u32> gs_program_code;
    std::vector<u32> gs_swizzle_data;
    Pica::RegsInternal regs{};
};

std::vector<u32> SliceSetupCode(const Pica::ShaderSetup& setup) {
    const auto& code = setup.GetProgramCode();
    const u32 len = std::min<u32>(setup.GetBiggestProgramSize(), static_cast<u32>(code.size()));
    return std::vector<u32>(code.begin(), code.begin() + len);
}

std::vector<u32> SliceSetupSwizzle(const Pica::ShaderSetup& setup) {
    const auto& swizzle = setup.GetSwizzleData();
    const u32 len = std::min<u32>(setup.GetBiggestSwizzleSize(), static_cast<u32>(swizzle.size()));
    return std::vector<u32>(swizzle.begin(), swizzle.begin() + len);
}

void PopulateShaderSetup(Pica::ShaderSetup& setup, const std::vector<u32>& code_vec,
                         const std::vector<u32>& swizzle_vec) {
    Pica::ProgramCode code{};
    Pica::SwizzleData swizzle{};
    const u32 code_len = static_cast<u32>(std::min(code_vec.size(), code.size()));
    const u32 swizzle_len = static_cast<u32>(std::min(swizzle_vec.size(), swizzle.size()));
    std::copy_n(code_vec.begin(), code_len, code.begin());
    std::copy_n(swizzle_vec.begin(), swizzle_len, swizzle.begin());
    setup.UpdateProgramCode(code, code_len);
    setup.UpdateSwizzleData(swizzle, swizzle_len);
}

struct PendingFSJob {
    bool active{false};
    u64 raw_reg_hash{};
    u64 norm_hash{};
    std::optional<Pica::Shader::FSConfig> norm_fs_cfg;
    MSL::MetalBlendConfig norm_blend_cfg{};
    Pica::RegsInternal regs{};
};

struct PipelineKeyHash {
    std::size_t operator()(const PipelineHashKey& k) const {
        return static_cast<std::size_t>(k.Hash());
    }
};

struct PipelineKeyEq {
    bool operator()(const PipelineHashKey& a, const PipelineHashKey& b) const {
        return a == b;
    }
};

MSL::MetalBlendConfig ExtractMetalBlendConfig(const Pica::RegsInternal& regs,
                                               bool has_color_attachment = true,
                                               bool has_depth_attachment = true) {
    const auto& om = regs.framebuffer.output_merger;
    const bool is_shadow = regs.framebuffer.IsShadowRendering();
    const bool hw_depth = !is_shadow && MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
    return MSL::MetalBlendConfig{
        .alphablend_enable = static_cast<u8>(om.alphablend_enable != 0),
        .has_color_attachment = static_cast<u8>(has_color_attachment && !is_shadow),
        .has_depth_attachment = static_cast<u8>(has_depth_attachment && !is_shadow),
        .use_hw_depth = static_cast<u8>(hw_depth ? 1u : 0u),
        .logic_op = om.logic_op.Value(),
        .color_blend_eq = om.alpha_blending.blend_equation_rgb.Value(),
        .alpha_blend_eq = om.alpha_blending.blend_equation_a.Value(),
        .src_color_factor = om.alpha_blending.factor_source_rgb.Value(),
        .dst_color_factor = om.alpha_blending.factor_dest_rgb.Value(),
        .src_alpha_factor = om.alpha_blending.factor_source_a.Value(),
        .dst_alpha_factor = om.alpha_blending.factor_dest_a.Value(),
    };
}

} // namespace

struct PipelineCache::Impl {
    explicit Impl(const Device& device_)
        : device{device_},
          compile_gate{ComputeGameplayCompileConcurrency()},
          async_workers{
              std::max(ComputePrewarmWorkerCount(), ComputeGameplayCompileConcurrency()),
              "MetalShaderWorker",
              [](std::size_t) -> u8 {
#ifdef __APPLE__
                  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
                  return 0;
              }} {
        dispatch_queue_attr_t archive_attr = dispatch_queue_attr_make_with_qos_class(
            DISPATCH_QUEUE_SERIAL, QOS_CLASS_BACKGROUND, 0);
        archive_queue = dispatch_queue_create("org.azahar.metal.archive", archive_attr);

        profile = Pica::Shader::Profile{
            .has_separable_shaders = true,
            .has_clip_planes = true,
            .has_geometry_shader = false,
            .has_custom_border_color = false,
            .has_fragment_shader_interlock = device.SupportsRasterOrderGroups(),
            .has_fragment_shader_barycentric = device.SupportsBarycentricCoords(),
            .has_blend_minmax_factor = false,
            .has_minus_one_to_one_range = false,
            .has_logic_op = false,
            .has_gl_ext_framebuffer_fetch = device.SupportsFramebufferFetch(),
            .is_vulkan = false,
        };

        const std::string trivial_src = MSL::GenerateTrivialVertexShader(true);
        trivial_vs_library = device.CompileShaderLibrary(trivial_src, "PicaTrivialVS");
        if (trivial_vs_library != nil) {
            trivial_vs_func = [trivial_vs_library newFunctionWithName:@"vertex_main"];
        }

        // Allocate a 1x1 R32Uint dummy texture so unused shadow_texture_px..nz [[texture(3..8)]]
        // slots remain type-valid under MTL_DEBUG_LAYER=1 when PicaUberFS is bound.
        if (device.IsValid()) {
            MTLTextureDescriptor* sd =
                [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Uint
                                                                   width:1
                                                                  height:1
                                                               mipmapped:NO];
            sd.usage = MTLTextureUsageShaderRead;
            sd.storageMode = MTLStorageModeShared;
            dummy_shadow_tex = [device.GetDevice() newTextureWithDescriptor:sd];
            if (dummy_shadow_tex != nil) {
                const u32 zero = 0u;
                [dummy_shadow_tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                                    mipmapLevel:0
                                      withBytes:&zero
                                    bytesPerRow:4];
            }
        }

        if (device.SupportsFramebufferFetch() && trivial_vs_func != nil) {
            const bool supports_rog = device.SupportsRasterOrderGroups();
            const std::string uber_src = MSL::GenerateUberFragmentShader(supports_rog);
            uber_fs_library = device.CompileShaderLibrary(uber_src, "PicaUberFS");
            if (uber_fs_library != nil) {
                uber_fs_2d_color_depth =
                    [uber_fs_library newFunctionWithName:@"uber_fs_2d_color_depth"];
                uber_fs_2d_color = [uber_fs_library newFunctionWithName:@"uber_fs_2d_color"];
                uber_fs_2d_depth = [uber_fs_library newFunctionWithName:@"uber_fs_2d_depth"];
                uber_fs_2d_hwdepth = [uber_fs_library newFunctionWithName:@"uber_fs_2d_hwdepth"];
                uber_fs_cube_color_depth =
                    [uber_fs_library newFunctionWithName:@"uber_fs_cube_color_depth"];
                uber_fs_cube_color = [uber_fs_library newFunctionWithName:@"uber_fs_cube_color"];
                uber_fs_cube_depth = [uber_fs_library newFunctionWithName:@"uber_fs_cube_depth"];
                uber_fs_cube_hwdepth =
                    [uber_fs_library newFunctionWithName:@"uber_fs_cube_hwdepth"];
                if (supports_rog) {
                    uber_fs_2d_shadow = [uber_fs_library newFunctionWithName:@"uber_fs_2d_shadow"];
                    uber_fs_cube_shadow =
                        [uber_fs_library newFunctionWithName:@"uber_fs_cube_shadow"];
                }
                const std::string uber_vs_src = MSL::GenerateUberVertexShader(true);
                uber_vs_library = device.CompileShaderLibrary(uber_vs_src, "PicaUberVS");
                if (uber_vs_library != nil) {
                    uber_vs_func = [uber_vs_library newFunctionWithName:@"vertex_main"];
                }
                if (device.SupportsMeshShaders()) {
                    const std::string uber_mesh_src = MSL::GenerateUberMeshShader(true);
                    uber_mesh_vs_library =
                        device.CompileShaderLibrary(uber_mesh_src, "PicaUberMeshVS");
                    if (uber_mesh_vs_library != nil) {
                        uber_mesh_vs_func = [uber_mesh_vs_library newFunctionWithName:@"mesh_main"];
                    }
                }
                PrewarmUberPipelines();
            }
        }
    }

    ~Impl() {
        FlushArchiveSync(false);
        archive_queue = nil;
    }

    bool IsAsyncShaders() const {
        return Settings::values.metal_async_shader_compilation.GetValue();
    }

    static u64 ComputeVSKeyHash(const PicaVSConfig& config, const ExtraVSConfig& extra) {
        struct VSKey {
            u64 config_hash;
            std::array<AttribLoadFlags, 16> load_flags;
            u32 sanitize_mul;
            u32 _pad;
        };
        static_assert(std::has_unique_object_representations_v<VSKey>);
        const VSKey vs_key{
            .config_hash = config.Hash(),
            .load_flags = extra.load_flags,
            .sanitize_mul = extra.sanitize_mul ? 1u : 0u,
            ._pad = 0,
        };
        return Common::ComputeStructHash64(vs_key);
    }

    static u64 ComputeMeshKeyHash(const PicaVSConfig& config, bool sanitize_mul) {
        struct MeshKey {
            u64 config_hash;
            u32 sanitize_mul;
            u32 _pad;
        };
        static_assert(std::has_unique_object_representations_v<MeshKey>);
        const MeshKey mesh_key{
            .config_hash = config.Hash(),
            .sanitize_mul = sanitize_mul ? 1u : 0u,
            ._pad = 0,
        };
        return Common::ComputeStructHash64(mesh_key);
    }

    id<MTLFunction> FindVertexShader(u64 full_key_hash) {
        std::shared_lock lock{cache_mutex};
        if (const auto it = vs_map.find(full_key_hash); it != vs_map.end()) {
            return it->second;
        }
        return nil;
    }

    id<MTLFunction> FindMeshShader(u64 full_key_hash) {
        std::shared_lock lock{cache_mutex};
        if (const auto it = mesh_map.find(full_key_hash); it != mesh_map.end()) {
            return it->second;
        }
        return nil;
    }

    CompiledMeshGS FindMeshGeometryShader(u64 full_key_hash) {
        std::shared_lock lock{cache_mutex};
        if (const auto it = mesh_gs_map.find(full_key_hash); it != mesh_gs_map.end()) {
            return it->second;
        }
        return {};
    }

    id<MTLFunction> FindFragmentShader(u64 norm_hash) {
        std::shared_lock lock{cache_mutex};
        if (const auto it = fs_norm_cache.find(norm_hash); it != fs_norm_cache.end()) {
            return it->second;
        }
        return nil;
    }

    template <typename Fn>
    void QueueCompileWork(Fn&& fn) {
        async_workers.QueueWork([task = std::forward<Fn>(fn)](u8*) mutable { task(); });
    }

    void RecordLibraryCompileMetric(bool is_async, bool is_prewarm) noexcept {
        if (is_prewarm) {
            return;
        }
        if (is_async) {
            metrics.async_library_compiles.fetch_add(1, std::memory_order_relaxed);
        } else {
            metrics.sync_library_compiles.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void RecordPipelineCompileMetric(bool is_async, bool is_prewarm) noexcept {
        if (is_prewarm) {
            return;
        }
        if (is_async) {
            metrics.async_pipeline_compiles.fetch_add(1, std::memory_order_relaxed);
        } else {
            metrics.sync_pipeline_compiles.fetch_add(1, std::memory_order_relaxed);
        }
    }

    template <typename ValueT, typename SourceMapT, typename InflightMapT, typename CompileFn>
    ValueT CompileWithSourceDedup(SourceMapT& source_cache, InflightMapT& inflight_map,
                                  std::unordered_set<u64>& failed_sources, u64 src_hash,
                                  bool is_prewarm, CompileFn&& compile_fn) {
        std::shared_future<ValueT> wait_future;
        std::promise<ValueT> own_promise;
        bool is_leader = false;

        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = source_cache.find(src_hash); it != source_cache.end()) {
                if (!is_prewarm) {
                    metrics.dedup_shader_hits.fetch_add(1, std::memory_order_relaxed);
                }
                return it->second;
            }
            if (failed_sources.contains(src_hash)) {
                return ValueT{};
            }
            if (const auto it = inflight_map.find(src_hash); it != inflight_map.end()) {
                wait_future = it->second;
            } else {
                wait_future = own_promise.get_future().share();
                inflight_map.emplace(src_hash, wait_future);
                is_leader = true;
            }
        }

        if (!is_leader) {
            if (!is_prewarm) {
                metrics.dedup_shader_hits.fetch_add(1, std::memory_order_relaxed);
            }
            return wait_future.get();
        }

        bool promise_fulfilled = false;
        SCOPE_EXIT({
            if (!promise_fulfilled) {
                {
                    std::unique_lock lock{cache_mutex};
                    inflight_map.erase(src_hash);
                }
                own_promise.set_value(ValueT{});
            }
        });

        ValueT result{};
        {
            CompileGate::ScopedPermit permit{compile_gate, !is_prewarm};
            result = compile_fn();
        }

        {
            std::unique_lock lock{cache_mutex};
            if (IsCompiledShaderValid(result)) {
                auto [it, inserted] = source_cache.emplace(src_hash, result);
                if (!inserted) {
                    result = it->second;
                }
            } else {
                failed_sources.insert(src_hash);
            }
            inflight_map.erase(src_hash);
        }

        promise_fulfilled = true;
        own_promise.set_value(result);
        return result;
    }

    CompiledShader GetOrCompileVertexShader(const Pica::ShaderSetup& setup,
                                            const PicaVSConfig& config,
                                            const ExtraVSConfig& extra, bool save_to_disk,
                                            const Pica::RegsInternal* raw_regs,
                                            bool is_async = false, bool is_prewarm = false) {
        const u64 full_key_hash = ComputeVSKeyHash(config, extra);
        if (id<MTLFunction> existing = FindVertexShader(full_key_hash); existing != nil) {
            return {existing, full_key_hash};
        }

        const std::string src = MSL::GenerateVertexShader(setup, config, extra);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        id<MTLFunction> func = CompileWithSourceDedup<id<MTLFunction>>(
            vs_source_cache, inflight_vs_sources, failed_vs_sources, src_hash, is_prewarm,
            [&]() -> id<MTLFunction> {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                id<MTLLibrary> lib =
                    device.CompileShaderLibrary(src, fmt::format("PicaVS_{:016X}", src_hash));
                return lib != nil ? [lib newFunctionWithName:@"vertex_main"] : nil;
            });

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            auto [it, inserted] = vs_map.emplace(full_key_hash, func);
            if (!inserted) {
                func = it->second;
            }
        }

        if (save_to_disk && raw_regs != nullptr && func != nil) {
            SaveVSEntryToDisk(setup, full_key_hash, extra.load_flags, raw_regs);
        }

        return {func, full_key_hash};
    }

    void SaveVSEntryToDisk(const Pica::ShaderSetup& setup, u64 full_key_hash,
                           const std::array<AttribLoadFlags, 16>& load_flags,
                           const Pica::RegsInternal* raw_regs) {
        if (raw_regs == nullptr) {
            return;
        }
        std::lock_guard lock{disk_mutex};
        if (!recorded_vs_hashes.insert(full_key_hash).second) {
            return;
        }
        const auto& code = setup.GetProgramCode();
        const auto& swizzle = setup.GetSwizzleData();
        const u32 prog_size =
            std::min<u32>(setup.GetBiggestProgramSize(), static_cast<u32>(code.size()));
        const u32 swiz_size =
            std::min<u32>(setup.GetBiggestSwizzleSize(), static_cast<u32>(swizzle.size()));
        disk_cache.SaveEntry(CachedShaderEntry{
            .type = CachedShaderEntry::Type::VS,
            .regs = *raw_regs,
            .program_code = std::vector<u32>(code.begin(), code.begin() + prog_size),
            .swizzle_data = std::vector<u32>(swizzle.begin(), swizzle.begin() + swiz_size),
            .load_flags = load_flags,
        });
    }

    void SaveMeshEntryToDisk(const Pica::ShaderSetup& setup, u64 full_key_hash,
                             const Pica::RegsInternal* raw_regs) {
        if (raw_regs == nullptr) {
            return;
        }
        std::lock_guard lock{disk_mutex};
        if (!recorded_mesh_hashes.insert(full_key_hash).second) {
            return;
        }
        const auto& code = setup.GetProgramCode();
        const auto& swizzle = setup.GetSwizzleData();
        const u32 prog_size =
            std::min<u32>(setup.GetBiggestProgramSize(), static_cast<u32>(code.size()));
        const u32 swiz_size =
            std::min<u32>(setup.GetBiggestSwizzleSize(), static_cast<u32>(swizzle.size()));
        disk_cache.SaveEntry(CachedShaderEntry{
            .type = CachedShaderEntry::Type::Mesh,
            .regs = *raw_regs,
            .program_code = std::vector<u32>(code.begin(), code.begin() + prog_size),
            .swizzle_data = std::vector<u32>(swizzle.begin(), swizzle.begin() + swiz_size),
        });
    }

    CompiledShader GetOrCompileMeshShader(const Pica::ShaderSetup& setup,
                                          const PicaVSConfig& config, bool sanitize_mul,
                                          bool save_to_disk, const Pica::RegsInternal* raw_regs,
                                          bool is_async = false, bool is_prewarm = false) {
        const u64 full_key_hash = ComputeMeshKeyHash(config, sanitize_mul);
        if (id<MTLFunction> existing = FindMeshShader(full_key_hash); existing != nil) {
            return {existing, full_key_hash};
        }

        const std::string src = MSL::GenerateMeshShader(setup, config, true, sanitize_mul);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        id<MTLFunction> func = CompileWithSourceDedup<id<MTLFunction>>(
            mesh_source_cache, inflight_mesh_sources, failed_mesh_sources, src_hash, is_prewarm,
            [&]() -> id<MTLFunction> {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                id<MTLLibrary> lib =
                    device.CompileShaderLibrary(src, fmt::format("PicaMesh_{:016X}", src_hash));
                return lib != nil ? [lib newFunctionWithName:@"mesh_main"] : nil;
            });

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            auto [it, inserted] = mesh_map.emplace(full_key_hash, func);
            if (!inserted) {
                func = it->second;
            }
        }

        if (save_to_disk && raw_regs != nullptr && func != nil) {
            SaveMeshEntryToDisk(setup, full_key_hash, raw_regs);
        }

        return {func, full_key_hash};
    }

    void SaveMeshGSEntryToDisk(const Pica::ShaderSetup& vs_setup, const Pica::ShaderSetup& gs_setup,
                               u64 full_key_hash, const Pica::RegsInternal* raw_regs) {
        if (raw_regs == nullptr) {
            return;
        }
        std::lock_guard lock{disk_mutex};
        if (!recorded_mesh_gs_hashes.insert(full_key_hash).second) {
            return;
        }
        disk_cache.SaveEntry(CachedShaderEntry{
            .type = CachedShaderEntry::Type::MeshGS,
            .regs = *raw_regs,
            .program_code = SliceSetupCode(vs_setup),
            .swizzle_data = SliceSetupSwizzle(vs_setup),
            .gs_program_code = SliceSetupCode(gs_setup),
            .gs_swizzle_data = SliceSetupSwizzle(gs_setup),
            .gs_int_uniforms = gs_setup.uniforms.i,
        });
    }

    CompiledMeshGS GetOrCompileMeshGeometryShader(const Pica::ShaderSetup& vs_setup,
                                                  const Pica::ShaderSetup& gs_setup,
                                                  const MSL::MetalMeshGSConfig& config,
                                                  bool save_to_disk,
                                                  const Pica::RegsInternal* raw_regs,
                                                  bool is_async = false, bool is_prewarm = false) {
        const u64 full_key_hash = config.Hash();
        if (const auto existing = FindMeshGeometryShader(full_key_hash);
            existing.mesh_func != nil) {
            return existing;
        }

        const std::string src = MSL::GenerateMeshGeometryShader(vs_setup, gs_setup, config);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());
        const u32 payload_bytes = MSL::MeshGSPayloadLength(config);

        CompiledMeshGS compiled = CompileWithSourceDedup<CompiledMeshGS>(
            mesh_gs_source_cache, inflight_mesh_gs_sources, failed_mesh_gs_sources, src_hash,
            is_prewarm, [&]() -> CompiledMeshGS {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                CompiledMeshGS res{};
                id<MTLLibrary> lib =
                    device.CompileShaderLibrary(src, fmt::format("PicaMeshGS_{:016X}", src_hash));
                if (lib != nil) {
                    id<MTLFunction> mesh_fn = [lib newFunctionWithName:@"mesh_main"];
                    id<MTLFunction> obj_fn = config.uses_object_shader != 0
                                                 ? [lib newFunctionWithName:@"object_main"]
                                                 : nil;
                    if (mesh_fn != nil && (config.uses_object_shader == 0 || obj_fn != nil)) {
                        res.mesh_func = mesh_fn;
                        res.object_func = obj_fn;
                        res.payload_bytes = payload_bytes;
                    }
                }
                return res;
            });

        if (compiled.mesh_func != nil) {
            compiled.hash = full_key_hash;
            std::unique_lock lock{cache_mutex};
            auto [it, inserted] = mesh_gs_map.emplace(full_key_hash, compiled);
            if (!inserted) {
                compiled = it->second;
            }
        }

        if (save_to_disk && raw_regs != nullptr && compiled.mesh_func != nil) {
            SaveMeshGSEntryToDisk(vs_setup, gs_setup, full_key_hash, raw_regs);
        }

        return compiled;
    }

    id<MTLFunction> CompileAndCacheFragmentShader(const Pica::Shader::FSConfig& norm_fs_cfg,
                                                  const MSL::MetalBlendConfig& norm_blend_cfg,
                                                  u64 raw_reg_hash, u64 norm_hash,
                                                  bool save_to_disk,
                                                  const Pica::RegsInternal* raw_regs,
                                                  bool is_async = false, bool is_prewarm = false) {
        id<MTLFunction> func = nil;
        {
            std::shared_lock lock{cache_mutex};
            if (const auto it = fs_norm_cache.find(norm_hash); it != fs_norm_cache.end()) {
                func = it->second;
            }
        }
        if (func != nil) {
            if (raw_reg_hash != 0) {
                std::unique_lock lock{cache_mutex};
                fs_reg_hash_map.emplace(raw_reg_hash, CompiledShader{func, norm_hash});
            }
            return func;
        }

        const std::string src = MSL::GenerateFragmentShader(norm_fs_cfg, norm_blend_cfg, profile);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        func = CompileWithSourceDedup<id<MTLFunction>>(
            fs_source_cache, inflight_fs_sources, failed_fs_sources, src_hash, is_prewarm,
            [&]() -> id<MTLFunction> {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                id<MTLLibrary> lib =
                    device.CompileShaderLibrary(src, fmt::format("PicaFS_{:016X}", norm_hash));
                return lib != nil ? [lib newFunctionWithName:@"fragment_main"] : nil;
            });

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            auto [it, inserted] = fs_norm_cache.emplace(norm_hash, func);
            if (!inserted) {
                func = it->second;
            }
            if (raw_reg_hash != 0) {
                fs_reg_hash_map.emplace(raw_reg_hash, CompiledShader{func, norm_hash});
            }
        }

        if (save_to_disk && raw_regs != nullptr && func != nil) {
            std::lock_guard lock{disk_mutex};
            if (recorded_fs_hashes.insert(norm_hash).second) {
                disk_cache.SaveEntry(CachedShaderEntry{
                    .type = CachedShaderEntry::Type::FS,
                    .regs = *raw_regs,
                    .has_color_attachment = norm_blend_cfg.has_color_attachment,
                    .has_depth_attachment = norm_blend_cfg.has_depth_attachment,
                });
            }
        }

        return func;
    }

    CompiledShader GetOrCompileFragmentShader(const Pica::RegsInternal& regs,
                                              bool has_color_attachment,
                                              bool has_depth_attachment, bool save_to_disk,
                                              bool is_async = false, bool is_prewarm = false) {
        MSL::MetalBlendConfig blend_cfg =
            ExtractMetalBlendConfig(regs, has_color_attachment, has_depth_attachment);
        Pica::Shader::FSConfig raw_fs_cfg{regs, false, accurate_color_truncation};
        const u64 raw_reg_hash = Common::ComputeHash64(&raw_fs_cfg, sizeof(raw_fs_cfg)) ^
                                 Common::ComputeStructHash64(blend_cfg);

        {
            std::shared_lock lock{cache_mutex};
            if (const auto it = fs_reg_hash_map.find(raw_reg_hash);
                it != fs_reg_hash_map.end()) {
                return it->second;
            }
        }

        NormalizeFSConfigForMetal(raw_fs_cfg);
        blend_cfg.Normalize();
        const u64 norm_hash =
            raw_fs_cfg.Hash() ^ Common::ComputeStructHash64(blend_cfg);

        id<MTLFunction> func = CompileAndCacheFragmentShader(
            raw_fs_cfg, blend_cfg, raw_reg_hash, norm_hash, save_to_disk, &regs, is_async,
            is_prewarm);
        return {func, norm_hash};
    }

    CompiledMeshGS ResolvePendingMeshGS(const PendingVSJob& job, bool is_async, bool is_prewarm) {
        if (!job.active || !job.is_mesh_gs) {
            return {};
        }
        if (const auto existing = FindMeshGeometryShader(job.hash); existing.mesh_func != nil) {
            return existing;
        }
        Pica::ShaderSetup vs_setup;
        Pica::ShaderSetup gs_setup;
        PopulateShaderSetup(vs_setup, job.program_code, job.swizzle_data);
        PopulateShaderSetup(gs_setup, job.gs_program_code, job.gs_swizzle_data);
        return GetOrCompileMeshGeometryShader(vs_setup, gs_setup, job.mesh_gs_config, true,
                                              &job.regs, is_async, is_prewarm);
    }

    id<MTLFunction> ResolvePendingVS(const PendingVSJob& job, bool is_async, bool is_prewarm) {
        if (!job.active) {
            return nil;
        }
        if (job.is_mesh_gs) {
            return ResolvePendingMeshGS(job, is_async, is_prewarm).mesh_func;
        }
        if (id<MTLFunction> existing =
                job.is_mesh ? FindMeshShader(job.hash) : FindVertexShader(job.hash);
            existing != nil) {
            return existing;
        }
        Pica::ShaderSetup setup;
        PopulateShaderSetup(setup, job.program_code, job.swizzle_data);
        return job.is_mesh ? GetOrCompileMeshShader(setup, job.config, accurate_mul, true,
                                                    &job.regs, is_async, is_prewarm)
                                 .func
                           : GetOrCompileVertexShader(setup, job.config, job.extra, true, &job.regs,
                                                      is_async, is_prewarm)
                                 .func;
    }

    id<MTLFunction> ResolvePendingFS(const PendingFSJob& job, bool is_async, bool is_prewarm) {
        if (!job.active || !job.norm_fs_cfg.has_value()) {
            return nil;
        }
        return CompileAndCacheFragmentShader(*job.norm_fs_cfg, job.norm_blend_cfg,
                                             job.raw_reg_hash, job.norm_hash, true, &job.regs,
                                             is_async, is_prewarm);
    }

    MTLVertexDescriptor* BuildVertexDescriptor(const VertexLayout& layout) const {
        MTLVertexDescriptor* desc = [MTLVertexDescriptor vertexDescriptor];
        for (u32 i = 0; i < layout.attribute_count && i < 16; ++i) {
            const auto& attr = layout.attributes[i];
            const MTLVertexFormat mtl_fmt = device.ToMTLVertexFormat(attr.type.Value(), attr.size.Value());
            desc.attributes[attr.location.Value()].format = mtl_fmt;
            desc.attributes[attr.location.Value()].offset = attr.offset.Value();
            desc.attributes[attr.location.Value()].bufferIndex = attr.binding.Value();
        }
        for (u32 i = 0; i < layout.binding_count && i < 13; ++i) {
            const auto& binding = layout.bindings[i];
            const u32 stride =
                binding.fixed.Value() != 0
                    ? 0u
                    : Common::AlignUp<u32>(binding.byte_count.Value(), 4u);
            desc.layouts[binding.binding.Value()].stride =
                binding.fixed.Value() != 0 ? Common::AlignUp<u32>(
                                                 std::max(binding.byte_count.Value(), 16u), 4u)
                                           : std::max(stride, 4u);
            desc.layouts[binding.binding.Value()].stepFunction =
                binding.fixed.Value() != 0 ? MTLVertexStepFunctionConstant
                                           : MTLVertexStepFunctionPerVertex;
            desc.layouts[binding.binding.Value()].stepRate = binding.fixed.Value() != 0 ? 0u : 1u;
        }
        return desc;
    }

    template <typename PipelineDesc>
    void ConfigurePipelineAttachments(PipelineDesc* desc, const PipelineInfo& info,
                                      NSArray<id<MTLBinaryArchive>>* archives) const {
        desc.rasterSampleCount = info.attachments.sample_count;

        if (!info.attachments.shadow_rendering && info.attachments.color_pixel_format != 0) {
            MTLRenderPipelineColorAttachmentDescriptor* color0 = desc.colorAttachments[0];
            color0.pixelFormat = static_cast<MTLPixelFormat>(info.attachments.color_pixel_format);
            color0.writeMask = MTLColorWriteMaskNone;
            const u32 mask = info.blending.color_write_mask;
            if (mask & 0x1) color0.writeMask |= MTLColorWriteMaskRed;
            if (mask & 0x2) color0.writeMask |= MTLColorWriteMaskGreen;
            if (mask & 0x4) color0.writeMask |= MTLColorWriteMaskBlue;
            if (mask & 0x8) color0.writeMask |= MTLColorWriteMaskAlpha;

            if (info.blending.shader_blend_or_logic_op) {
                color0.blendingEnabled = NO;
            } else {
                color0.blendingEnabled = info.blending.alphablend_enable ? YES : NO;
                color0.rgbBlendOperation = PicaToMTL::BlendEquation(info.blending.color_blend_eq);
                color0.alphaBlendOperation = PicaToMTL::BlendEquation(info.blending.alpha_blend_eq);
                color0.sourceRGBBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.src_color_blend_factor);
                color0.destinationRGBBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.dst_color_blend_factor);
                color0.sourceAlphaBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.src_alpha_blend_factor);
                color0.destinationAlphaBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.dst_alpha_blend_factor);
            }
        } else {
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatInvalid;
        }

        const MTLPixelFormat depth_fmt =
            static_cast<MTLPixelFormat>(info.attachments.depth_pixel_format);
        desc.depthAttachmentPixelFormat = depth_fmt;
        desc.stencilAttachmentPixelFormat =
            (depth_fmt == MTLPixelFormatDepth32Float_Stencil8) ? MTLPixelFormatDepth32Float_Stencil8
                                                               : MTLPixelFormatInvalid;

        if (archives != nil && archives.count > 0) {
            if constexpr (std::is_same_v<PipelineDesc, MTLMeshRenderPipelineDescriptor>) {
                if (@available(macOS 15.0, *)) {
                    desc.binaryArchives = archives;
                }
            } else {
                desc.binaryArchives = archives;
            }
        }
    }

    NSArray<id<MTLBinaryArchive>>* GetReadOnlyBinaryArchives() {
        std::lock_guard lock{archive_handle_mutex};
        return read_only_archives;
    }

    void AppendReadOnlyArchive(id<MTLBinaryArchive> arch) {
        if (arch == nil) {
            return;
        }
        std::lock_guard lock{archive_handle_mutex};
        read_only_archives = [read_only_archives arrayByAddingObject:arch];
    }

    template <typename PipelineDesc>
    static void ClearDescriptorBinaryArchives(PipelineDesc* desc) {
        if (desc == nil) {
            return;
        }
        if constexpr (std::is_same_v<PipelineDesc, MTLMeshRenderPipelineDescriptor>) {
            if (@available(macOS 15.0, *)) {
                desc.binaryArchives = nil;
            }
        } else {
            desc.binaryArchives = nil;
        }
    }

    void QueueRecordPipelineInArchive(id desc_copy, bool is_mesh) {
        if (desc_copy == nil || !disk_cache.IsUsable() || archive_queue == nil) {
            return;
        }
        const u64 epoch = archive_epoch.load(std::memory_order_acquire);
        Impl* impl_ptr = this;
        dispatch_async(archive_queue, ^{
            @autoreleasepool {
                if (epoch != impl_ptr->archive_epoch.load(std::memory_order_acquire)) {
                    return;
                }
                impl_ptr->RecordPipelineInArchiveOnQueue(desc_copy, is_mesh);
            }
        });
    }

    void RecordPipelineInArchiveOnQueue(id desc_copy, bool is_mesh) {
        if (desc_copy == nil || !disk_cache.IsUsable()) {
            return;
        }
        if (is_mesh) {
            if (@available(macOS 15.0, *)) {
                ClearDescriptorBinaryArchives((MTLMeshRenderPipelineDescriptor*)desc_copy);
                staging_mesh_descs.push_back(desc_copy);
                mesh_archive_dirty = true;
            } else {
                return;
            }
        } else {
            ClearDescriptorBinaryArchives((MTLRenderPipelineDescriptor*)desc_copy);
            staging_render_descs.push_back(desc_copy);
            render_archive_dirty = true;
        }
        archive_record_successes.fetch_add(1, std::memory_order_relaxed);
        archive_generation.fetch_add(1, std::memory_order_relaxed);
    }

    void SavePipelineEntryToDisk(const PipelineHashKey& key, const PipelineInfo& info) {
        std::lock_guard lock{disk_mutex};
        if (!disk_cache.IsUsable() || !recorded_pipeline_keys.insert(key).second) {
            return;
        }
        disk_cache.SaveEntry(CachedShaderEntry{
            .type = CachedShaderEntry::Type::Pipeline,
            .vs_hash = key.vs_hash,
            .fs_hash = key.fs_hash,
            .vertex_layout =
                (info.is_hw_vs && !info.is_mesh_shader) ? info.vertex_layout : VertexLayout{},
            .blending = key.blending,
            .attachments = key.attachments,
            .is_hw_vs = key.is_hw_vs,
            .is_mesh_shader = key.is_mesh_shader,
            .is_mesh_gs = key.is_mesh_gs,
            .mesh_gs_uses_object = key.mesh_gs_uses_object,
            .mesh_gs_payload_bytes = key.mesh_gs_payload_bytes,
        });
    }

    template <typename PipelineDesc, typename CreateFn>
    BuiltPipeline BuildPipelineWithArchiveLookup(PipelineDesc* desc, const PipelineInfo& info,
                                                 bool can_lookup_archives, bool record_in_archive,
                                                 bool is_async, bool is_prewarm,
                                                 CreateFn&& create_fn, const char* kind_label) {
        NSArray<id<MTLBinaryArchive>>* archives = GetReadOnlyBinaryArchives();
        ConfigurePipelineAttachments(desc, info, archives);

        if (can_lookup_archives && archives != nil && archives.count > 0) {
            NSError* miss_error = nil;
            if (id<MTLRenderPipelineState> cached_pso =
                    create_fn(MTLPipelineOptionFailOnBinaryArchiveMiss, &miss_error);
                cached_pso != nil) {
                return {cached_pso, nil};
            }
        }

        NSError* error = nil;
        id<MTLRenderPipelineState> pso = nil;
        {
            CompileGate::ScopedPermit permit{compile_gate, !is_prewarm};
            RecordPipelineCompileMetric(is_async, is_prewarm);
            pso = create_fn(MTLPipelineOptionNone, &error);
        }
        if (pso == nil) {
            LOG_CRITICAL(Render_Metal, "Failed to create {} pipeline state: {}", kind_label,
                         error ? [[error localizedDescription] UTF8String] : "unknown");
            return {};
        }

        PipelineDesc* desc_copy = (record_in_archive && disk_cache.IsUsable()) ? [desc copy] : nil;
        ClearDescriptorBinaryArchives(desc_copy);
        return {pso, desc_copy};
    }

    BuiltPipeline BuildRenderPipeline(const PipelineInfo& info, id<MTLFunction> vs_func,
                                      id<MTLFunction> fs_func, bool record_in_archive = true,
                                      bool is_async = false, bool is_prewarm = false) {
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = @"AzaharPicaPipeline";
        desc.vertexFunction = vs_func;
        desc.fragmentFunction = fs_func;

        if (info.is_hw_vs) {
            desc.vertexDescriptor = BuildVertexDescriptor(info.vertex_layout);
        }

        return BuildPipelineWithArchiveLookup(
            desc, info, true, record_in_archive, is_async, is_prewarm,
            [&](MTLPipelineOption opts, NSError** err) {
                if (opts == MTLPipelineOptionNone) {
                    return [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:err];
                }
                return [device.GetDevice() newRenderPipelineStateWithDescriptor:desc
                                                                        options:opts
                                                                     reflection:nil
                                                                          error:err];
            },
            "render");
    }

    BuiltPipeline BuildMeshPipeline(const PipelineInfo& info, id<MTLFunction> mesh_func,
                                    id<MTLFunction> object_func, id<MTLFunction> fs_func,
                                    bool record_in_archive = true, bool is_async = false,
                                    bool is_prewarm = false) {
        MTLMeshRenderPipelineDescriptor* desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        desc.label = @"AzaharPicaMeshPipeline";
        desc.objectFunction = object_func;
        desc.meshFunction = mesh_func;
        desc.fragmentFunction = fs_func;
        desc.payloadMemoryLength = info.mesh_gs_uses_object ? info.mesh_gs_payload_bytes : 0u;
        if (object_func != nil) {
            desc.maxTotalThreadgroupsPerMeshGrid = 32;
        }

        bool can_lookup_mesh_archive = false;
        if (@available(macOS 15.0, *)) {
            can_lookup_mesh_archive = true;
        }

        return BuildPipelineWithArchiveLookup(
            desc, info, can_lookup_mesh_archive, record_in_archive, is_async, is_prewarm,
            [&](MTLPipelineOption opts, NSError** err) {
                return [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:desc
                                                                            options:opts
                                                                         reflection:nil
                                                                              error:err];
            },
            "mesh render");
    }

    id<MTLDepthStencilState> GetOrCreateDepthStencilState(const DepthStencilState& ds_state) {
        const u64 key = ds_state.Hash();
        if (last_ds_state != nil && last_ds_hash == key) {
            return last_ds_state;
        }
        if (const auto it = depth_stencil_cache.find(key); it != depth_stencil_cache.end()) {
            last_ds_hash = key;
            last_ds_state = it->second;
            return it->second;
        }

        id<MTLDepthStencilState> state = nil;
        @autoreleasepool {
            MTLDepthStencilDescriptor* desc = [[MTLDepthStencilDescriptor alloc] init];
            desc.depthCompareFunction =
                ds_state.depth_test_enable.Value() != 0
                    ? PicaToMTL::CompareFunc(ds_state.depth_compare_op.Value())
                    : MTLCompareFunctionAlways;
            desc.depthWriteEnabled = ds_state.depth_write_enable.Value() != 0 ? YES : NO;

            if (ds_state.stencil_test_enable.Value() != 0) {
                MTLStencilDescriptor* stencil = [[MTLStencilDescriptor alloc] init];
                stencil.stencilCompareFunction =
                    PicaToMTL::CompareFunc(ds_state.stencil_compare_op.Value());
                stencil.stencilFailureOperation =
                    PicaToMTL::StencilOp(ds_state.stencil_fail_op.Value());
                stencil.depthFailureOperation =
                    PicaToMTL::StencilOp(ds_state.stencil_depth_fail_op.Value());
                stencil.depthStencilPassOperation =
                    PicaToMTL::StencilOp(ds_state.stencil_pass_op.Value());
                stencil.readMask = static_cast<uint32_t>(ds_state.stencil_compare_mask.Value());
                stencil.writeMask = static_cast<uint32_t>(ds_state.stencil_write_mask.Value());
                desc.frontFaceStencil = stencil;
                desc.backFaceStencil = stencil;
            } else {
                desc.frontFaceStencil = nil;
                desc.backFaceStencil = nil;
            }

            state = [device.GetDevice() newDepthStencilStateWithDescriptor:desc];
        }
        depth_stencil_cache.emplace(key, state);
        last_ds_hash = key;
        last_ds_state = state;
        return state;
    }

    void ResetArchiveQueueState(u32 next_render_shard, u32 next_mesh_shard) {
        if (archive_queue == nil) {
            staging_render_descs.clear();
            staging_mesh_descs.clear();
            render_archive_dirty = false;
            mesh_archive_dirty = false;
            render_shard_index = next_render_shard;
            mesh_shard_index = next_mesh_shard;
            return;
        }
        Impl* impl_ptr = this;
        dispatch_sync(archive_queue, ^{
            @autoreleasepool {
                impl_ptr->staging_render_descs.clear();
                impl_ptr->staging_mesh_descs.clear();
                impl_ptr->render_archive_dirty = false;
                impl_ptr->mesh_archive_dirty = false;
                impl_ptr->render_shard_index = next_render_shard;
                impl_ptr->mesh_shard_index = next_mesh_shard;
            }
        });
    }

    void SealShardIntoReadOnlyLocked(const std::filesystem::path& path) {
        MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
        desc.url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        NSError* err = nil;
        id<MTLBinaryArchive> ro =
            [device.GetDevice() newBinaryArchiveWithDescriptor:desc error:&err];
        if (ro != nil) {
            AppendReadOnlyArchive(ro);
        } else {
            LOG_WARNING(Render_Metal, "Failed to open sealed MTLBinaryArchive shard {}: {}",
                        path.filename().string(),
                        err ? [[err localizedDescription] UTF8String] : "unknown");
        }
    }

    void ClearBinaryArchiveState() {
        ResetArchiveQueueState(0, 0);
        {
            std::lock_guard lock{archive_handle_mutex};
            read_only_archives = @[];
        }
        archive_loaded_from_disk.store(false, std::memory_order_relaxed);
    }

    bool OpenBinaryArchive() {
        ClearBinaryArchiveState();
        if (!disk_cache.IsUsable() || !disk_cache.ShouldLoadBinaryArchive()) {
            return false;
        }

        const auto inventory = disk_cache.DiscoverBinaryArchiveShards();
        NSMutableArray<id<MTLBinaryArchive>>* loaded = [[NSMutableArray alloc] init];
        for (const auto& path : inventory.files) {
            MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
            NSString* ns_path = [NSString stringWithUTF8String:path.c_str()];
            desc.url = [NSURL fileURLWithPath:ns_path];
            NSError* error = nil;
            id<MTLBinaryArchive> shard =
                [device.GetDevice() newBinaryArchiveWithDescriptor:desc error:&error];
            if (shard != nil) {
                [loaded addObject:shard];
            } else {
                LOG_WARNING(Render_Metal, "Failed to open MTLBinaryArchive {} ({}), skipping",
                            path.filename().string(),
                            error ? [[error localizedDescription] UTF8String] : "unknown");
            }
        }

        {
            std::lock_guard lock{archive_handle_mutex};
            read_only_archives = [loaded copy];
        }
        ResetArchiveQueueState(inventory.next_render_shard, inventory.next_mesh_shard);

        const bool has_loaded = loaded.count > 0;
        archive_loaded_from_disk.store(has_loaded, std::memory_order_relaxed);
        return has_loaded;
    }

    bool SaveStagingKindLocked(bool is_mesh, std::vector<id>& staging, bool& dirty,
                               u32& shard_index) {
        if (!dirty || staging.empty() || !disk_cache.IsUsable()) {
            return true;
        }

        MTLBinaryArchiveDescriptor* bdesc = [[MTLBinaryArchiveDescriptor alloc] init];
        NSError* error = nil;
        id<MTLBinaryArchive> fresh =
            [device.GetDevice() newBinaryArchiveWithDescriptor:bdesc error:&error];
        if (fresh == nil) {
            const char* err_cstr = error ? [[error localizedDescription] UTF8String] : "unknown";
            archive_save_failures.fetch_add(1, std::memory_order_relaxed);
            RecordArchiveDiagnostic(
                fmt::format("create({}): {}", is_mesh ? "mesh" : "render", err_cstr));
            LOG_WARNING(Render_Metal, "Failed to create fresh MTLBinaryArchive: {}", err_cstr);
            return false;
        }

        std::vector<id> valid_descs;
        valid_descs.reserve(staging.size());
        for (id d : staging) {
            NSError* add_err = nil;
            BOOL added = NO;
            if (is_mesh) {
                if (@available(macOS 15.0, *)) {
                    MTLMeshRenderPipelineDescriptor* md = (MTLMeshRenderPipelineDescriptor*)d;
                    md.binaryArchives = nil;
                    added = [fresh addMeshRenderPipelineFunctionsWithDescriptor:md error:&add_err];
                }
            } else {
                MTLRenderPipelineDescriptor* rd = (MTLRenderPipelineDescriptor*)d;
                rd.binaryArchives = nil;
                added = [fresh addRenderPipelineFunctionsWithDescriptor:rd error:&add_err];
            }
            if (added) {
                valid_descs.push_back(d);
            } else if (add_err != nil) {
                archive_record_failures.fetch_add(1, std::memory_order_relaxed);
                const char* msg = [[add_err localizedDescription] UTF8String];
                RecordArchiveDiagnostic(
                    fmt::format("record({}): {}", is_mesh ? "mesh" : "render", msg));
                LOG_WARNING(Render_Metal, "Failed to add pipeline to MTLBinaryArchive: {}", msg);
            }
        }
        staging = std::move(valid_descs);
        if (staging.empty()) {
            dirty = false;
            return true;
        }

        std::error_code ec;
        const auto archive_path = is_mesh ? disk_cache.GetMeshShardPath(shard_index)
                                          : disk_cache.GetRenderShardPath(shard_index);
        std::filesystem::create_directories(archive_path.parent_path(), ec);
        auto tmp_path = archive_path;
        tmp_path.replace_extension(".tmp.metallib");
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];

        if (![fresh serializeToURL:url error:&error]) {
            const char* err_cstr = error ? [[error localizedDescription] UTF8String] : "unknown";
            archive_save_failures.fetch_add(1, std::memory_order_relaxed);
            RecordArchiveDiagnostic(
                fmt::format("serialize({}): {}", is_mesh ? "mesh" : "render", err_cstr));
            LOG_WARNING(Render_Metal, "Failed to serialize MTLBinaryArchive ({}): {}",
                        archive_path.filename().string(), err_cstr);
            std::filesystem::remove(tmp_path, ec);
            if (std::filesystem::exists(archive_path, ec)) {
                SealShardIntoReadOnlyLocked(archive_path);
                ++shard_index;
            }
            staging.clear();
            dirty = false;
            return false;
        }

        std::filesystem::rename(tmp_path, archive_path, ec);
        if (ec) {
            archive_save_failures.fetch_add(1, std::memory_order_relaxed);
            RecordArchiveDiagnostic(fmt::format("rename: {}", ec.message()));
            LOG_WARNING(Render_Metal, "Failed to replace MTLBinaryArchive ({}): {}",
                        archive_path.string(), ec.message());
            std::filesystem::remove(tmp_path, ec);
            return false;
        }

        archive_save_successes.fetch_add(1, std::memory_order_relaxed);
        dirty = false;
        if (staging.size() >= kArchiveShardMaxPipelines) {
            SealShardIntoReadOnlyLocked(archive_path);
            staging.clear();
            ++shard_index;
        }
        return true;
    }

    void SaveArchiveLocked() {
        if (!disk_cache.IsUsable()) {
            return;
        }
        const bool r_done = SaveStagingKindLocked(false, staging_render_descs, render_archive_dirty,
                                                  render_shard_index);
        const bool m_done =
            SaveStagingKindLocked(true, staging_mesh_descs, mesh_archive_dirty, mesh_shard_index);
        if (r_done && m_done && !render_archive_dirty && !mesh_archive_dirty) {
            flushed_generation.store(archive_generation.load(std::memory_order_acquire),
                                     std::memory_order_release);
        }
    }

    void FlushArchiveSync(bool save_if_dirty) {
        if (archive_queue == nil) {
            return;
        }
        Impl* impl_ptr = this;
        dispatch_sync(archive_queue, ^{
            @autoreleasepool {
                if (save_if_dirty) {
                    impl_ptr->SaveArchiveLocked();
                }
            }
        });
    }

    static PipelineHashKey MakePipelineKey(const PipelineInfo& info, u64 vs_hash, u64 fs_hash) {
        return PipelineHashKey{
            .vs_hash = vs_hash,
            .fs_hash = fs_hash,
            .vertex_layout_hash =
                (info.is_hw_vs && !info.is_mesh_shader) ? info.vertex_layout.Hash() : 0u,
            .blending = NormalizeBlendingForPipeline(info.blending, info.attachments),
            .attachments = info.attachments,
            .is_hw_vs = static_cast<u8>(info.is_hw_vs),
            .is_mesh_shader = static_cast<u8>(info.is_mesh_shader),
            .is_mesh_gs = static_cast<u8>(info.is_mesh_gs),
            .mesh_gs_uses_object = static_cast<u8>(info.mesh_gs_uses_object),
            .mesh_gs_payload_bytes = info.mesh_gs_uses_object ? info.mesh_gs_payload_bytes : 0u,
        };
    }

    static BridgePipelineKey MakeBridgeKey(const PipelineInfo& info, u64 vs_hash,
                                           const Pica::RegsInternal& regs) {
        const bool is_cube =
            regs.texturing.texture0.type == Pica::TexturingRegs::TextureConfig::TextureCube;
        const bool is_shadow = info.attachments.shadow_rendering != 0;
        const bool use_hw_depth = !is_shadow && MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
        return BridgePipelineKey{
            .vs_hash = vs_hash,
            .vertex_layout_hash = !info.is_mesh_shader ? info.vertex_layout.Hash() : 0u,
            .color_pixel_format = is_shadow ? 0u : info.attachments.color_pixel_format,
            .depth_pixel_format = is_shadow ? 0u : info.attachments.depth_pixel_format,
            .sample_count = is_shadow ? u8{1} : std::max<u8>(info.attachments.sample_count, 1u),
            .is_cube = static_cast<u8>(is_cube ? 1u : 0u),
            .shadow_rendering = static_cast<u8>(is_shadow ? 1u : 0u),
            .use_hw_depth = static_cast<u8>(use_hw_depth ? 1u : 0u),
            .is_mesh_shader = static_cast<u8>(info.is_mesh_shader ? 1u : 0u),
            .is_mesh_gs = static_cast<u8>(info.is_mesh_gs ? 1u : 0u),
            .mesh_gs_uses_object = static_cast<u8>(info.mesh_gs_uses_object ? 1u : 0u),
            .mesh_gs_payload_bytes = info.mesh_gs_uses_object ? info.mesh_gs_payload_bytes : 0u,
        };
    }

    id<MTLRenderPipelineState> TryGetOrQueueAsyncBridgePipeline(const BridgePipelineKey& bkey,
                                                                const PipelineInfo& info,
                                                                id<MTLFunction> vs_func,
                                                                id<MTLFunction> obj_func) {
        if (vs_func == nil || (bkey.mesh_gs_uses_object != 0 && obj_func == nil)) {
            return nil;
        }
        if (bkey.shadow_rendering != 0 &&
            (!device.SupportsRasterOrderGroups() || bkey.sample_count > 1)) {
            return nil;
        }

        const UberPipelineKey uber_key{
            .color_pixel_format = bkey.color_pixel_format,
            .depth_pixel_format = bkey.depth_pixel_format,
            .sample_count = bkey.sample_count,
            .is_cube = bkey.is_cube,
            .shadow_rendering = bkey.shadow_rendering,
            .use_hw_depth = bkey.use_hw_depth,
        };
        id<MTLFunction> fs_func = SelectUberFragmentFunction(uber_key);
        if (fs_func == nil) {
            return nil;
        }

        bool should_queue = false;
        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = hw_uber_bridge_cache.find(bkey);
                it != hw_uber_bridge_cache.end()) {
                return it->second;
            }
            if (failed_bridge_pipelines.contains(bkey)) {
                return nil;
            }
            should_queue = pending_bridge_pipelines.insert(bkey).second;
        }
        if (!should_queue) {
            return nil;
        }

        PipelineInfo binfo = info;
        binfo.is_hw_vs = true;
        if (bkey.shadow_rendering != 0) {
            binfo.attachments.color_pixel_format = 0;
            binfo.attachments.depth_pixel_format = 0;
            binfo.attachments.sample_count = 1;
            binfo.attachments.shadow_rendering = 1;
            binfo.blending = {};
        } else {
            binfo.attachments.color_pixel_format = bkey.color_pixel_format;
            binfo.attachments.depth_pixel_format = bkey.depth_pixel_format;
            binfo.attachments.sample_count = bkey.sample_count;
            binfo.attachments.shadow_rendering = 0;
            binfo.blending.alphablend_enable = 0;
            binfo.blending.shader_blend_or_logic_op = 1;
            binfo.blending.color_write_mask = (bkey.color_pixel_format != 0) ? 0xFu : 0u;
        }

        Impl* impl_ptr = this;
        QueueCompileWork([impl_ptr, bkey, binfo, vs_func, obj_func, fs_func]() {
            @autoreleasepool {
                BuiltPipeline built =
                    bkey.is_mesh_shader != 0
                        ? impl_ptr->BuildMeshPipeline(binfo, vs_func, obj_func, fs_func,
                                                      /*record_in_archive=*/false,
                                                      /*is_async=*/true, /*is_prewarm=*/false)
                        : impl_ptr->BuildRenderPipeline(binfo, vs_func, fs_func,
                                                        /*record_in_archive=*/false,
                                                        /*is_async=*/true, /*is_prewarm=*/false);
                std::unique_lock lock{impl_ptr->cache_mutex};
                if (built.pso != nil) {
                    impl_ptr->hw_uber_bridge_cache.emplace(bkey, built.pso);
                    impl_ptr->failed_bridge_pipelines.erase(bkey);
                } else {
                    impl_ptr->failed_bridge_pipelines.insert(bkey);
                }
                impl_ptr->pending_bridge_pipelines.erase(bkey);
            }
        });
        return nil;
    }

    id<MTLRenderPipelineState> TryGetOrQueueAsyncPipeline(const PipelineInfo& info,
                                                          const PipelineHashKey& key) {
        bool should_queue = false;
        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = pipeline_cache.find(key); it != pipeline_cache.end()) {
                return it->second;
            }
            if (failed_pipelines.contains(key)) {
                return nil;
            }
            should_queue = pending_pipelines.insert(key).second;
        }
        if (!should_queue) {
            return nil;
        }

        id<MTLFunction> vs_func = current_vs_func;
        id<MTLFunction> obj_func = current_object_func;
        id<MTLFunction> fs_func = current_fs_func;
        PendingVSJob vs_job = (vs_func == nil) ? std::move(pending_vs_job) : PendingVSJob{};
        PendingFSJob fs_job = (fs_func == nil) ? std::move(pending_fs_job) : PendingFSJob{};
        if (vs_func == nil) {
            pending_vs_job.active = false;
        }
        if (fs_func == nil) {
            pending_fs_job.active = false;
        }

        Impl* impl_ptr = this;
        QueueCompileWork([impl_ptr, info, key, vs_func, obj_func, fs_func,
                          vs_job = std::move(vs_job), fs_job = std::move(fs_job)]() {
            @autoreleasepool {
                id<MTLFunction> resolved_vs = vs_func;
                id<MTLFunction> resolved_obj = obj_func;
                if (resolved_vs == nil) {
                    if (vs_job.is_mesh_gs) {
                        const auto gs_c = impl_ptr->ResolvePendingMeshGS(vs_job, true, false);
                        resolved_vs = gs_c.mesh_func;
                        resolved_obj = gs_c.object_func;
                    } else {
                        resolved_vs = impl_ptr->ResolvePendingVS(vs_job, true, false);
                    }
                }
                id<MTLFunction> resolved_fs =
                    (fs_func != nil) ? fs_func : impl_ptr->ResolvePendingFS(fs_job, true, false);
                BuiltPipeline built{};
                if (resolved_vs != nil && resolved_fs != nil &&
                    (!info.mesh_gs_uses_object || resolved_obj != nil)) {
                    built = info.is_mesh_shader
                                ? impl_ptr->BuildMeshPipeline(info, resolved_vs, resolved_obj,
                                                              resolved_fs, true, true, false)
                                : impl_ptr->BuildRenderPipeline(info, resolved_vs, resolved_fs,
                                                                true, true, false);
                }
                id<MTLRenderPipelineState> cached_pso = built.pso;
                {
                    std::unique_lock lock{impl_ptr->cache_mutex};
                    if (built.pso != nil) {
                        auto [it, inserted] = impl_ptr->pipeline_cache.emplace(key, built.pso);
                        if (!inserted) {
                            cached_pso = it->second;
                        }
                        impl_ptr->failed_pipelines.erase(key);
                    } else {
                        impl_ptr->failed_pipelines.insert(key);
                    }
                    impl_ptr->pending_pipelines.erase(key);
                }
                if (cached_pso != nil) {
                    impl_ptr->QueueRecordPipelineInArchive(built.desc_copy, info.is_mesh_shader);
                    impl_ptr->SavePipelineEntryToDisk(key, info);
                }
            }
        });
        return nil;
    }

    const Device& device;
    Pica::Shader::Profile profile{};
    bool accurate_mul{};
    bool accurate_color_truncation{};

    id<MTLFunction> SelectUberFragmentFunction(const UberPipelineKey& key) const noexcept {
        if (key.shadow_rendering != 0) {
            return (key.is_cube != 0) ? uber_fs_cube_shadow : uber_fs_2d_shadow;
        }
        const bool has_color = key.color_pixel_format != 0;
        const bool has_depth = key.depth_pixel_format != 0;
        if (!has_color && !has_depth) {
            return nil;
        }
        const bool write_frag_depth = has_depth && (key.use_hw_depth == 0);
        if (key.is_cube != 0) {
            if (has_color && write_frag_depth) return uber_fs_cube_color_depth;
            if (has_color) return uber_fs_cube_color;
            return write_frag_depth ? uber_fs_cube_depth : uber_fs_cube_hwdepth;
        }
        if (has_color && write_frag_depth) return uber_fs_2d_color_depth;
        if (has_color) return uber_fs_2d_color;
        return write_frag_depth ? uber_fs_2d_depth : uber_fs_2d_hwdepth;
    }

    static PipelineInfo MakeUberPipelineInfo(const UberPipelineKey& key, bool is_mesh_shader) {
        PipelineInfo uinfo{};
        uinfo.is_hw_vs = false;
        uinfo.is_mesh_shader = is_mesh_shader;
        if (key.shadow_rendering != 0) {
            uinfo.attachments.color_pixel_format = 0;
            uinfo.attachments.depth_pixel_format = 0;
            uinfo.attachments.sample_count = 1;
            uinfo.attachments.shadow_rendering = 1;
            uinfo.blending = {};
        } else {
            uinfo.attachments.color_pixel_format = key.color_pixel_format;
            uinfo.attachments.depth_pixel_format = key.depth_pixel_format;
            uinfo.attachments.sample_count = std::max<u8>(key.sample_count, 1u);
            uinfo.attachments.shadow_rendering = 0;
            // Hardware blending stays OFF and writeMask stays ALL because PicaUberFS evaluates
            // blending, LogicOp, and partial color_write_mask via framebuffer fetch.
            uinfo.blending.alphablend_enable = 0;
            uinfo.blending.shader_blend_or_logic_op = 1;
            uinfo.blending.color_write_mask = (key.color_pixel_format != 0) ? 0xFu : 0u;
        }
        return uinfo;
    }

    id<MTLRenderPipelineState> BuildUberRenderPipeline(const UberPipelineKey& key) {
        if (trivial_vs_func == nil || uber_fs_library == nil) {
            return nil;
        }
        id<MTLFunction> fs_func = SelectUberFragmentFunction(key);
        if (fs_func == nil) {
            return nil;
        }
        const PipelineInfo uinfo = MakeUberPipelineInfo(key, false);

        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = (key.shadow_rendering != 0) ? @"AzaharPicaUberShadowPipeline"
                                                 : @"AzaharPicaUberPipeline";
        desc.vertexFunction = trivial_vs_func;
        desc.fragmentFunction = fs_func;
        ConfigurePipelineAttachments(desc, uinfo, nil);

        NSError* error = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&error];
        if (pso == nil) {
            LOG_CRITICAL(Render_Metal, "Failed to create Uber pipeline state: {}",
                         error ? [[error localizedDescription] UTF8String] : "unknown");
        }
        return pso;
    }

    id<MTLRenderPipelineState> BuildUberVSRenderPipeline(const UberPipelineKey& key,
                                                         bool is_mesh_shader) {
        if (uber_fs_library == nil) {
            return nil;
        }
        id<MTLFunction> fs_func = SelectUberFragmentFunction(key);
        if (fs_func == nil) {
            return nil;
        }
        const PipelineInfo uinfo = MakeUberPipelineInfo(key, is_mesh_shader);
        NSError* error = nil;
        if (is_mesh_shader) {
            if (uber_mesh_vs_func == nil) {
                return nil;
            }
            MTLMeshRenderPipelineDescriptor* desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
            desc.label = (key.shadow_rendering != 0) ? @"AzaharPicaUberMeshShadowPipeline"
                                                     : @"AzaharPicaUberMeshPipeline";
            desc.meshFunction = uber_mesh_vs_func;
            desc.fragmentFunction = fs_func;
            desc.payloadMemoryLength = 0u;
            ConfigurePipelineAttachments(desc, uinfo, nil);
            id<MTLRenderPipelineState> pso =
                [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:desc
                                                                     options:MTLPipelineOptionNone
                                                                  reflection:nil
                                                                       error:&error];
            if (pso == nil) {
                LOG_CRITICAL(Render_Metal, "Failed to create UberMeshVS pipeline state: {}",
                             error ? [[error localizedDescription] UTF8String] : "unknown");
            }
            return pso;
        }
        if (uber_vs_func == nil) {
            return nil;
        }
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = (key.shadow_rendering != 0) ? @"AzaharPicaUberVSShadowPipeline"
                                                 : @"AzaharPicaUberVSPipeline";
        desc.vertexFunction = uber_vs_func;
        desc.fragmentFunction = fs_func;
        ConfigurePipelineAttachments(desc, uinfo, nil);
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&error];
        if (pso == nil) {
            LOG_CRITICAL(Render_Metal, "Failed to create UberVS pipeline state: {}",
                         error ? [[error localizedDescription] UTF8String] : "unknown");
        }
        return pso;
    }

    static UberPipelineKey MakeUberKeyFromPipelineInfo(const PipelineInfo& info, bool is_cube,
                                                       bool use_hw_depth,
                                                       bool supports_rog) noexcept {
        if (info.attachments.shadow_rendering != 0) {
            if (!supports_rog || info.attachments.sample_count > 1) {
                return UberPipelineKey{};
            }
            return UberPipelineKey{
                .color_pixel_format = 0,
                .depth_pixel_format = 0,
                .sample_count = 1,
                .is_cube = static_cast<u8>(is_cube ? 1 : 0),
                .shadow_rendering = 1,
                .use_hw_depth = 0,
            };
        }
        if (info.attachments.color_pixel_format == 0 && info.attachments.depth_pixel_format == 0) {
            return UberPipelineKey{};
        }
        return UberPipelineKey{
            .color_pixel_format = info.attachments.color_pixel_format,
            .depth_pixel_format = info.attachments.depth_pixel_format,
            .sample_count = std::max<u8>(info.attachments.sample_count, 1u),
            .is_cube = static_cast<u8>(is_cube ? 1 : 0),
            .shadow_rendering = 0,
            .use_hw_depth =
                (info.attachments.depth_pixel_format != 0 && use_hw_depth) ? u8{1} : u8{0},
        };
    }

    u8 ClampUberSampleCount(u8 requested) const noexcept {
        u8 clamped = std::max<u8>(requested, 1u);
        while (clamped > 1u && !device.SupportsSampleCount(clamped)) {
            clamped >>= 1;
        }
        return clamped;
    }

    void PrewarmUberPipelinesForSampleCount(u8 sample_count) {
        if (trivial_vs_func == nil || uber_fs_library == nil) {
            return;
        }
        sample_count = ClampUberSampleCount(sample_count);
        {
            std::shared_lock lock{cache_mutex};
            if (prewarmed_uber_sample_counts.contains(sample_count)) {
                return;
            }
        }

        const std::array<u32, 5> color_fmts{
            static_cast<u32>(MTLPixelFormatInvalid),
            static_cast<u32>(MTLPixelFormatRGBA8Unorm),
            static_cast<u32>(MTLPixelFormatB5G6R5Unorm),
            static_cast<u32>(MTLPixelFormatA1BGR5Unorm),
            static_cast<u32>(MTLPixelFormatABGR4Unorm),
        };
        const std::array<u32, 4> depth_fmts{
            static_cast<u32>(MTLPixelFormatInvalid),
            static_cast<u32>(MTLPixelFormatDepth16Unorm),
            static_cast<u32>(MTLPixelFormatDepth32Float),
            static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8),
        };
        for (const u32 cfmt : color_fmts) {
            if (cfmt != 0 && cfmt != static_cast<u32>(MTLPixelFormatRGBA8Unorm) &&
                !device.SupportsPacked16BitFormats()) {
                continue;
            }
            for (const u32 dfmt : depth_fmts) {
                if (cfmt == 0 && dfmt == 0) {
                    continue;
                }
                const std::array<u8, 2> hw_modes =
                    (dfmt != 0) ? std::array<u8, 2>{0u, 1u} : std::array<u8, 2>{0u, 0u};
                for (std::size_t m = 0; m < (dfmt != 0 ? 2u : 1u); ++m) {
                    const UberPipelineKey key{
                        .color_pixel_format = cfmt,
                        .depth_pixel_format = dfmt,
                        .sample_count = sample_count,
                        .is_cube = 0,
                        .shadow_rendering = 0,
                        .use_hw_depth = hw_modes[m],
                    };
                    bool already_cached = false;
                    {
                        std::shared_lock lock{cache_mutex};
                        already_cached = uber_pipeline_cache.contains(key);
                    }
                    if (!already_cached) {
                        if (id<MTLRenderPipelineState> pso = BuildUberRenderPipeline(key);
                            pso != nil) {
                            std::unique_lock lock{cache_mutex};
                            uber_pipeline_cache.emplace(key, pso);
                        }
                    }
                }
            }
        }

        const std::array<u32, 2> uber_vs_color_fmts{
            static_cast<u32>(MTLPixelFormatInvalid),
            static_cast<u32>(MTLPixelFormatRGBA8Unorm),
        };
        for (const u32 cfmt : uber_vs_color_fmts) {
            for (const u32 dfmt : depth_fmts) {
                if (cfmt == 0 && dfmt == 0) {
                    continue;
                }
                const std::size_t modes = (dfmt != 0) ? 2u : 1u;
                for (std::size_t m = 0; m < modes; ++m) {
                    const UberPipelineKey key{
                        .color_pixel_format = cfmt,
                        .depth_pixel_format = dfmt,
                        .sample_count = sample_count,
                        .is_cube = 0,
                        .shadow_rendering = 0,
                        .use_hw_depth = (dfmt != 0 && m == 1u) ? u8{1} : u8{0},
                    };
                    for (const bool is_mesh : {false, true}) {
                        if (is_mesh ? (uber_mesh_vs_func == nil) : (uber_vs_func == nil)) {
                            continue;
                        }
                        auto& map = is_mesh ? uber_mesh_vs_pipeline_cache : uber_vs_pipeline_cache;
                        bool cached = false;
                        {
                            std::shared_lock lock{cache_mutex};
                            cached = map.contains(key);
                        }
                        if (!cached) {
                            if (id<MTLRenderPipelineState> pso =
                                    BuildUberVSRenderPipeline(key, is_mesh);
                                pso != nil) {
                                std::unique_lock lock{cache_mutex};
                                map.emplace(key, pso);
                            }
                        }
                    }
                }
            }
        }

        std::unique_lock lock{cache_mutex};
        prewarmed_uber_sample_counts.insert(sample_count);
    }

    void PrewarmUberPipelines() {
        const auto t0 = std::chrono::steady_clock::now();
        PrewarmUberPipelinesForSampleCount(1);
        if (device.SupportsRasterOrderGroups()) {
            const UberPipelineKey shadow_key{
                .color_pixel_format = 0,
                .depth_pixel_format = 0,
                .sample_count = 1,
                .is_cube = 0,
                .shadow_rendering = 1,
                .use_hw_depth = 0,
            };
            bool already_cached = false;
            {
                std::shared_lock lock{cache_mutex};
                already_cached = uber_pipeline_cache.contains(shadow_key);
            }
            if (!already_cached) {
                if (id<MTLRenderPipelineState> pso = BuildUberRenderPipeline(shadow_key);
                    pso != nil) {
                    std::unique_lock lock{cache_mutex};
                    uber_pipeline_cache.emplace(shadow_key, pso);
                }
            }
            for (const bool is_mesh : {false, true}) {
                if (is_mesh ? (uber_mesh_vs_func == nil) : (uber_vs_func == nil)) {
                    continue;
                }
                auto& map = is_mesh ? uber_mesh_vs_pipeline_cache : uber_vs_pipeline_cache;
                bool cached = false;
                {
                    std::shared_lock lock{cache_mutex};
                    cached = map.contains(shadow_key);
                }
                if (!cached) {
                    if (id<MTLRenderPipelineState> pso =
                            BuildUberVSRenderPipeline(shadow_key, is_mesh);
                        pso != nil) {
                        std::unique_lock lock{cache_mutex};
                        map.emplace(shadow_key, pso);
                    }
                }
            }
        }
        const u8 configured_samples = ClampUberSampleCount(
            Settings::GetAntiAliasingSampleCount(Settings::values.antialiasing.GetValue()));
        if (configured_samples > 1u) {
            PrewarmUberPipelinesForSampleCount(configured_samples);
        }
        const double prewarm_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
                .count();
        LOG_INFO(Render_Metal,
                 "Metal Uber prewarm complete in {:.2f} ms (fs={}, uber_vs={}, uber_mesh_vs={})",
                 prewarm_ms, uber_pipeline_cache.size(), uber_vs_pipeline_cache.size(),
                 uber_mesh_vs_pipeline_cache.size());
    }

    id<MTLRenderPipelineState> GetOrBuildUberPipeline(const PipelineInfo& info, bool is_cube,
                                                      bool use_hw_depth) {
        const UberPipelineKey key = MakeUberKeyFromPipelineInfo(
            info, is_cube, use_hw_depth, device.SupportsRasterOrderGroups());
        if (key.color_pixel_format == 0 && key.depth_pixel_format == 0 &&
            key.shadow_rendering == 0) {
            return nil;
        }
        {
            std::shared_lock lock{cache_mutex};
            if (const auto it = uber_pipeline_cache.find(key); it != uber_pipeline_cache.end()) {
                return it->second;
            }
        }
        metrics.uber_ondemand_pso_compiles.fetch_add(1, std::memory_order_relaxed);
        id<MTLRenderPipelineState> built = nil;
        @autoreleasepool {
            built = BuildUberRenderPipeline(key);
        }
        if (built == nil) {
            return nil;
        }
        std::unique_lock lock{cache_mutex};
        auto [it, inserted] = uber_pipeline_cache.emplace(key, built);
        return inserted ? built : it->second;
    }

    id<MTLRenderPipelineState> GetOrBuildUberVSPipeline(const PipelineInfo& info, bool is_cube,
                                                        bool use_hw_depth, bool is_mesh_shader) {
        if (is_mesh_shader ? (uber_mesh_vs_func == nil) : (uber_vs_func == nil)) {
            return nil;
        }
        const UberPipelineKey key = MakeUberKeyFromPipelineInfo(
            info, is_cube, use_hw_depth, device.SupportsRasterOrderGroups());
        if (key.color_pixel_format == 0 && key.depth_pixel_format == 0 &&
            key.shadow_rendering == 0) {
            return nil;
        }
        auto& map = is_mesh_shader ? uber_mesh_vs_pipeline_cache : uber_vs_pipeline_cache;
        {
            std::shared_lock lock{cache_mutex};
            if (const auto it = map.find(key); it != map.end()) {
                return it->second;
            }
        }
        metrics.uber_ondemand_pso_compiles.fetch_add(1, std::memory_order_relaxed);
        id<MTLRenderPipelineState> built = nil;
        @autoreleasepool {
            built = BuildUberVSRenderPipeline(key, is_mesh_shader);
        }
        if (built == nil) {
            return nil;
        }
        std::unique_lock lock{cache_mutex};
        auto [it, inserted] = map.emplace(key, built);
        return inserted ? built : it->second;
    }

    id<MTLLibrary> trivial_vs_library = nil;
    id<MTLFunction> trivial_vs_func = nil;
    id<MTLLibrary> uber_vs_library = nil;
    id<MTLFunction> uber_vs_func = nil;
    id<MTLLibrary> uber_mesh_vs_library = nil;
    id<MTLFunction> uber_mesh_vs_func = nil;
    id<MTLLibrary> uber_fs_library = nil;
    id<MTLFunction> uber_fs_2d_color_depth = nil;
    id<MTLFunction> uber_fs_2d_color = nil;
    id<MTLFunction> uber_fs_2d_depth = nil;
    id<MTLFunction> uber_fs_2d_hwdepth = nil;
    id<MTLFunction> uber_fs_cube_color_depth = nil;
    id<MTLFunction> uber_fs_cube_color = nil;
    id<MTLFunction> uber_fs_cube_depth = nil;
    id<MTLFunction> uber_fs_cube_hwdepth = nil;
    id<MTLFunction> uber_fs_2d_shadow = nil;
    id<MTLFunction> uber_fs_cube_shadow = nil;
    id<MTLTexture> dummy_shadow_tex = nil;
    id<MTLFunction> current_vs_func = nil;
    id<MTLFunction> current_object_func = nil;
    id<MTLFunction> current_fs_func = nil;
    u64 current_vs_hash{};
    u64 current_fs_hash{};
    u32 current_payload_bytes{};

    std::shared_mutex cache_mutex;
    tsl::robin_map<u64, id<MTLFunction>> vs_map;
    tsl::robin_map<u64, id<MTLFunction>> vs_source_cache;
    tsl::robin_map<u64, std::shared_future<id<MTLFunction>>> inflight_vs_sources;
    tsl::robin_map<u64, id<MTLFunction>> mesh_map;
    tsl::robin_map<u64, id<MTLFunction>> mesh_source_cache;
    tsl::robin_map<u64, std::shared_future<id<MTLFunction>>> inflight_mesh_sources;
    tsl::robin_map<u64, CompiledMeshGS> mesh_gs_map;
    tsl::robin_map<u64, CompiledMeshGS> mesh_gs_source_cache;
    tsl::robin_map<u64, std::shared_future<CompiledMeshGS>> inflight_mesh_gs_sources;
    tsl::robin_map<u64, CompiledShader> fs_reg_hash_map;
    tsl::robin_map<u64, id<MTLFunction>> fs_norm_cache;
    tsl::robin_map<u64, id<MTLFunction>> fs_source_cache;
    tsl::robin_map<u64, std::shared_future<id<MTLFunction>>> inflight_fs_sources;

    std::unordered_map<PipelineHashKey, id<MTLRenderPipelineState>, PipelineKeyHash, PipelineKeyEq>
        pipeline_cache;
    std::unordered_map<UberPipelineKey, id<MTLRenderPipelineState>, UberKeyHash> uber_pipeline_cache;
    std::unordered_map<UberPipelineKey, id<MTLRenderPipelineState>, UberKeyHash>
        uber_vs_pipeline_cache;
    std::unordered_map<UberPipelineKey, id<MTLRenderPipelineState>, UberKeyHash>
        uber_mesh_vs_pipeline_cache;
    std::unordered_map<BridgePipelineKey, id<MTLRenderPipelineState>, BridgeKeyHash>
        hw_uber_bridge_cache;
    std::unordered_set<u8> prewarmed_uber_sample_counts;
    std::unordered_set<PipelineHashKey, PipelineKeyHash, PipelineKeyEq> pending_pipelines;
    std::unordered_set<PipelineHashKey, PipelineKeyHash, PipelineKeyEq> failed_pipelines;
    std::unordered_set<BridgePipelineKey, BridgeKeyHash> pending_bridge_pipelines;
    std::unordered_set<BridgePipelineKey, BridgeKeyHash> failed_bridge_pipelines;
    std::unordered_set<u64> failed_vs_sources;
    std::unordered_set<u64> failed_mesh_sources;
    std::unordered_set<u64> failed_mesh_gs_sources;
    std::unordered_set<u64> failed_fs_sources;
    tsl::robin_map<u64, id<MTLDepthStencilState>> depth_stencil_cache;
    u64 last_ds_hash{};
    id<MTLDepthStencilState> last_ds_state = nil;

    std::mutex disk_mutex;
    std::unordered_set<u64> recorded_vs_hashes;
    std::unordered_set<u64> recorded_mesh_hashes;
    std::unordered_set<u64> recorded_mesh_gs_hashes;
    std::unordered_set<u64> recorded_fs_hashes;
    std::unordered_set<PipelineHashKey, PipelineKeyHash, PipelineKeyEq> recorded_pipeline_keys;

    PendingVSJob pending_vs_job;
    PendingFSJob pending_fs_job;

    std::atomic<u64> archive_save_successes{};
    std::atomic<u64> archive_save_failures{};
    std::atomic<u64> archive_record_successes{};
    std::atomic<u64> archive_record_failures{};
    std::atomic<bool> archive_loaded_from_disk{};
    mutable std::mutex archive_diag_mutex;
    std::string archive_diag_log;

    void RecordArchiveDiagnostic(const std::string& msg) {
        std::lock_guard lock{archive_diag_mutex};
        if (archive_diag_log.size() < 4096) {
            if (!archive_diag_log.empty()) {
                archive_diag_log += " | ";
            }
            archive_diag_log += msg;
        }
    }

    ShaderDiskCache disk_cache;
    std::mutex archive_handle_mutex;
    NSArray<id<MTLBinaryArchive>>* read_only_archives = @[];
    std::vector<id> staging_render_descs;
    std::vector<id> staging_mesh_descs;
    dispatch_queue_t archive_queue = nil;
    bool render_archive_dirty{};
    bool mesh_archive_dirty{};
    u32 render_shard_index{};
    u32 mesh_shard_index{};
    std::atomic<u64> archive_epoch{0};
    std::atomic<u64> archive_generation{0};
    std::atomic<u64> flushed_generation{0};
    std::atomic<bool> save_in_flight{false};
    u64 last_seen_generation{};
    u32 quiet_archive_frames{};
    u32 dirty_archive_frames{};
    CompileGate compile_gate;
    AtomicCompileMetrics metrics;
    Common::StatefulThreadWorker<u8> async_workers;
};

PipelineCache::PipelineCache(const Device& device, Scheduler& /*scheduler*/)
    : impl{std::make_unique<Impl>(device)} {}

PipelineCache::~PipelineCache() {
    if (impl) {
        impl->async_workers.WaitForRequests();
        impl->FlushArchiveSync(true);
        const CompileMetrics m = GetCompileMetrics();
        LOG_INFO(Render_Metal,
                 "Metal PipelineCache gameplay metrics: sync_lib={}, sync_pso={}, async_lib={}, "
                 "async_pso={}, dedup_hits={}, mesh_gs_async_fallbacks={}, accel_fallbacks={}, "
                 "uber_fallbacks={}, uber_ondemand={}, hw_uber_bridge_draws={}, uber_vs_draws={}, "
                 "max_concurrent={}",
                 m.sync_library_compiles, m.sync_pipeline_compiles, m.async_library_compiles,
                 m.async_pipeline_compiles, m.dedup_shader_hits, m.mesh_gs_async_cpu_fallbacks,
                 m.accelerated_async_cpu_fallbacks, m.uber_fallback_draws,
                 m.uber_ondemand_pso_compiles, m.hw_uber_bridge_draws, m.uber_vs_draws,
                 m.max_concurrent_compiles);
        {
            std::unique_lock lock{impl->cache_mutex};
            impl->hw_uber_bridge_cache.clear();
            impl->pending_bridge_pipelines.clear();
            impl->failed_bridge_pipelines.clear();
        }
    }
}

void PipelineCache::SetAccurateMul(bool enable) {
    impl->accurate_mul = enable;
}

void PipelineCache::SetAccurateColorTruncation(bool enable) {
    impl->accurate_color_truncation = enable;
}

bool PipelineCache::UsesFramebufferFetch() const {
    return impl->profile.has_gl_ext_framebuffer_fetch;
}

bool PipelineCache::SupportsMeshShaders() const noexcept {
    return impl->device.SupportsMeshShaders();
}

bool PipelineCache::CurrentMeshGSUsesObjectShader() const noexcept {
    return impl->current_payload_bytes != 0;
}

u32 PipelineCache::CurrentMeshGSPayloadLength() const noexcept {
    return impl->current_payload_bytes;
}

u64 PipelineCache::CurrentFragmentShaderHash() const noexcept {
    return impl->current_fs_hash;
}

bool PipelineCache::CanUseUberFragmentShader(const Pica::RegsInternal& regs,
                                             bool has_color_attachment,
                                             bool has_depth_attachment) const noexcept {
    return impl->uber_fs_library != nil && impl->trivial_vs_func != nil &&
           MSL::CanUseUberFragmentShader(regs, impl->device.SupportsFramebufferFetch(),
                                         has_color_attachment, has_depth_attachment,
                                         impl->device.SupportsRasterOrderGroups());
}

void PipelineCache::EnsureUberPipelinesPrewarmed(u8 sample_count) {
    impl->PrewarmUberPipelinesForSampleCount(sample_count);
}

void* PipelineCache::DummyShadowTexture() const noexcept {
    return (__bridge void*)impl->dummy_shadow_tex;
}

bool PipelineCache::NeedsShaderBlendOrLogicOp(const Pica::RegsInternal& regs) const {
    return ExtractMetalBlendConfig(regs).NeedsShaderBlendOrLogicOp();
}

bool PipelineCache::UseProgrammableVertexShader(const Pica::RegsInternal& regs,
                                                Pica::ShaderSetup& setup,
                                                const VertexLayout& layout) {
    const PicaVSConfig config{regs, setup};
    ExtraVSConfig extra{};
    extra.use_clip_planes = true;
    extra.use_geometry_shader = false;
    extra.sanitize_mul = impl->accurate_mul;
    extra.separable_shader = true;
    for (u32 i = 0; i < 16; ++i) {
        extra.load_flags[i] = PicaToMTL::GetAttribLoadFlags(layout.attributes[i].type.Value());
    }

    const u64 full_key_hash = Impl::ComputeVSKeyHash(config, extra);
    if (id<MTLFunction> func = impl->FindVertexShader(full_key_hash); func != nil) {
        impl->current_vs_func = func;
        impl->current_object_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->current_payload_bytes = 0;
        impl->pending_vs_job.active = false;
        return true;
    }

    if (impl->IsAsyncShaders()) {
        impl->current_vs_func = nil;
        impl->current_object_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->current_payload_bytes = 0;
        impl->pending_vs_job = PendingVSJob{
            .active = true,
            .is_mesh = false,
            .is_mesh_gs = false,
            .hash = full_key_hash,
            .config = config,
            .extra = extra,
            .program_code = SliceSetupCode(setup),
            .swizzle_data = SliceSetupSwizzle(setup),
            .regs = regs,
        };
        return true;
    }

    CompiledShader compiled{};
    @autoreleasepool {
        compiled = impl->GetOrCompileVertexShader(setup, config, extra, true, &regs);
    }
    if (compiled.func == nil) {
        impl->pending_vs_job.active = false;
        return false;
    }

    impl->current_vs_func = compiled.func;
    impl->current_object_func = nil;
    impl->current_vs_hash = compiled.hash;
    impl->current_payload_bytes = 0;
    impl->pending_vs_job.active = false;
    return true;
}

bool PipelineCache::UseProgrammableMeshShader(const Pica::RegsInternal& regs,
                                              Pica::ShaderSetup& setup) {
    const PicaVSConfig config{regs, setup};
    const u64 full_key_hash = Impl::ComputeMeshKeyHash(config, impl->accurate_mul);
    if (id<MTLFunction> func = impl->FindMeshShader(full_key_hash); func != nil) {
        impl->current_vs_func = func;
        impl->current_object_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->current_payload_bytes = 0;
        impl->pending_vs_job.active = false;
        return true;
    }

    if (impl->IsAsyncShaders()) {
        impl->current_vs_func = nil;
        impl->current_object_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->current_payload_bytes = 0;
        impl->pending_vs_job = PendingVSJob{
            .active = true,
            .is_mesh = true,
            .is_mesh_gs = false,
            .hash = full_key_hash,
            .config = config,
            .extra = {},
            .program_code = SliceSetupCode(setup),
            .swizzle_data = SliceSetupSwizzle(setup),
            .regs = regs,
        };
        return true;
    }

    CompiledShader compiled{};
    @autoreleasepool {
        compiled = impl->GetOrCompileMeshShader(setup, config, impl->accurate_mul, true, &regs);
    }
    if (compiled.func == nil) {
        impl->pending_vs_job.active = false;
        return false;
    }

    impl->current_vs_func = compiled.func;
    impl->current_object_func = nil;
    impl->current_vs_hash = compiled.hash;
    impl->current_payload_bytes = 0;
    impl->pending_vs_job.active = false;
    return true;
}

bool PipelineCache::UseProgrammableMeshGeometryShader(const Pica::RegsInternal& regs,
                                                      Pica::ShaderSetup& vs_setup,
                                                      Pica::ShaderSetup& gs_setup) {
    const auto gs_analysis = MSL::AnalyzeMeshGeometryShader(regs, gs_setup);
    if (!gs_analysis.eligible) {
        return false;
    }
    return UseProgrammableMeshGeometryShader(regs, vs_setup, gs_setup, gs_analysis);
}

bool PipelineCache::UseProgrammableMeshGeometryShader(const Pica::RegsInternal& regs,
                                                      Pica::ShaderSetup& vs_setup,
                                                      Pica::ShaderSetup& gs_setup,
                                                      const MSL::GSAnalysisResult& gs_analysis) {
    MSL::MetalMeshGSConfig config{};
    config.Init(regs, vs_setup, gs_setup, gs_analysis, true, impl->accurate_mul);
    const u64 full_key_hash = config.Hash();
    const u32 payload_bytes = MSL::MeshGSPayloadLength(config);
    if (const auto existing = impl->FindMeshGeometryShader(full_key_hash);
        existing.mesh_func != nil) {
        impl->current_vs_func = existing.mesh_func;
        impl->current_object_func = existing.object_func;
        impl->current_vs_hash = full_key_hash;
        impl->current_payload_bytes = existing.payload_bytes;
        impl->pending_vs_job.active = false;
        return true;
    }

    if (impl->IsAsyncShaders()) {
        impl->current_vs_func = nil;
        impl->current_object_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->current_payload_bytes = payload_bytes;
        impl->pending_vs_job = PendingVSJob{
            .active = true,
            .is_mesh = true,
            .is_mesh_gs = true,
            .hash = full_key_hash,
            .mesh_gs_config = config,
            .program_code = SliceSetupCode(vs_setup),
            .swizzle_data = SliceSetupSwizzle(vs_setup),
            .gs_program_code = SliceSetupCode(gs_setup),
            .gs_swizzle_data = SliceSetupSwizzle(gs_setup),
            .regs = regs,
        };
        return true;
    }

    CompiledMeshGS compiled{};
    @autoreleasepool {
        compiled = impl->GetOrCompileMeshGeometryShader(vs_setup, gs_setup, config, true, &regs);
    }
    if (compiled.mesh_func == nil) {
        impl->pending_vs_job.active = false;
        impl->current_object_func = nil;
        impl->current_payload_bytes = 0;
        return false;
    }

    impl->current_vs_func = compiled.mesh_func;
    impl->current_object_func = compiled.object_func;
    impl->current_vs_hash = compiled.hash;
    impl->current_payload_bytes = compiled.payload_bytes;
    impl->pending_vs_job.active = false;
    return true;
}

void PipelineCache::UseTrivialVertexShader() {
    impl->current_vs_func = impl->trivial_vs_func;
    impl->current_object_func = nil;
    impl->current_vs_hash = 0;
    impl->current_payload_bytes = 0;
    impl->pending_vs_job.active = false;
}

void PipelineCache::UseFragmentShader(const Pica::RegsInternal& regs, bool has_color_attachment,
                                      bool has_depth_attachment) {
    MSL::MetalBlendConfig blend_cfg =
        ExtractMetalBlendConfig(regs, has_color_attachment, has_depth_attachment);
    Pica::Shader::FSConfig raw_fs_cfg{regs, false, impl->accurate_color_truncation};
    const u64 raw_reg_hash = Common::ComputeHash64(&raw_fs_cfg, sizeof(raw_fs_cfg)) ^
                             Common::ComputeStructHash64(blend_cfg);

    {
        std::shared_lock lock{impl->cache_mutex};
        if (const auto it = impl->fs_reg_hash_map.find(raw_reg_hash);
            it != impl->fs_reg_hash_map.end()) {
            impl->current_fs_func = it->second.func;
            impl->current_fs_hash = it->second.hash;
            impl->pending_fs_job.active = false;
            return;
        }
    }

    NormalizeFSConfigForMetal(raw_fs_cfg);
    blend_cfg.Normalize();
    const u64 norm_hash = raw_fs_cfg.Hash() ^ Common::ComputeStructHash64(blend_cfg);

    id<MTLFunction> existing = nil;
    {
        std::shared_lock lock{impl->cache_mutex};
        if (const auto it = impl->fs_norm_cache.find(norm_hash);
            it != impl->fs_norm_cache.end()) {
            existing = it->second;
        }
    }
    if (existing != nil) {
        {
            std::unique_lock lock{impl->cache_mutex};
            impl->fs_reg_hash_map.emplace(raw_reg_hash, CompiledShader{existing, norm_hash});
        }
        impl->current_fs_func = existing;
        impl->current_fs_hash = norm_hash;
        impl->pending_fs_job.active = false;
        return;
    }

    if (impl->IsAsyncShaders()) {
        impl->current_fs_func = nil;
        impl->current_fs_hash = norm_hash;
        impl->pending_fs_job = PendingFSJob{
            .active = true,
            .raw_reg_hash = raw_reg_hash,
            .norm_hash = norm_hash,
            .norm_fs_cfg = raw_fs_cfg,
            .norm_blend_cfg = blend_cfg,
            .regs = regs,
        };
        return;
    }

    @autoreleasepool {
        impl->current_fs_func = impl->CompileAndCacheFragmentShader(
            raw_fs_cfg, blend_cfg, raw_reg_hash, norm_hash, true, &regs);
    }
    impl->current_fs_hash = norm_hash;
    impl->pending_fs_job.active = false;
}

PreparedPipeline PipelineCache::PrepareAcceleratedPipeline(const PipelineInfo& info,
                                                           const Pica::RegsInternal& regs,
                                                           bool can_uber) {
    if ((impl->current_vs_func == nil && !impl->pending_vs_job.active) ||
        (impl->current_fs_func == nil && !impl->pending_fs_job.active)) {
        return {};
    }

    const PipelineHashKey key =
        Impl::MakePipelineKey(info, impl->current_vs_hash, impl->current_fs_hash);
    {
        std::shared_lock lock{impl->cache_mutex};
        if (const auto it = impl->pipeline_cache.find(key); it != impl->pipeline_cache.end()) {
            return PreparedPipeline{
                .pso = (__bridge void*)it->second,
                .ready = true,
                .used_uber_bridge = false,
            };
        }
        if (impl->failed_pipelines.contains(key)) {
            return {};
        }
    }

    if (!impl->IsAsyncShaders()) {
        return PreparedPipeline{.pso = nullptr, .ready = true, .used_uber_bridge = false};
    }

    if (!info.is_mesh_gs && !can_uber) {
        return PreparedPipeline{.pso = nullptr, .ready = true, .used_uber_bridge = false};
    }

    id<MTLFunction> cached_vs = impl->current_vs_func;
    id<MTLFunction> cached_obj = impl->current_object_func;
    const u64 cached_vs_hash = impl->current_vs_hash;

    if (id<MTLRenderPipelineState> pso = impl->TryGetOrQueueAsyncPipeline(info, key); pso != nil) {
        return PreparedPipeline{
            .pso = (__bridge void*)pso,
            .ready = true,
            .used_uber_bridge = false,
        };
    }

    if (can_uber && cached_vs != nil && (!info.mesh_gs_uses_object || cached_obj != nil)) {
        const BridgePipelineKey bkey = Impl::MakeBridgeKey(info, cached_vs_hash, regs);
        if (id<MTLRenderPipelineState> bridge_pso =
                impl->TryGetOrQueueAsyncBridgePipeline(bkey, info, cached_vs, cached_obj);
            bridge_pso != nil) {
            return PreparedPipeline{
                .pso = (__bridge void*)bridge_pso,
                .ready = true,
                .used_uber_bridge = true,
                .used_uber_vs = false,
            };
        }
    }

    if (can_uber && !info.is_mesh_gs) {
        const bool is_cube =
            regs.texturing.texture0.type == Pica::TexturingRegs::TextureConfig::TextureCube;
        const bool use_hw_depth = MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
        if (id<MTLRenderPipelineState> uber_vs_pso =
                impl->GetOrBuildUberVSPipeline(info, is_cube, use_hw_depth, info.is_mesh_shader);
            uber_vs_pso != nil) {
            return PreparedPipeline{
                .pso = (__bridge void*)uber_vs_pso,
                .ready = true,
                .used_uber_bridge = false,
                .used_uber_vs = true,
            };
        }
    }

    impl->metrics.accelerated_async_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (info.is_mesh_gs) {
        impl->metrics.mesh_gs_async_cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
    }
    return {};
}

bool PipelineCache::PrepareAcceleratedPipelineOrQueueAsync(const PipelineInfo& info,
                                                           const Pica::RegsInternal& regs) {
    const bool has_color =
        !info.attachments.shadow_rendering && info.attachments.color_pixel_format != 0;
    const bool has_depth =
        !info.attachments.shadow_rendering && info.attachments.depth_pixel_format != 0;
    const bool can_uber = CanUseUberFragmentShader(regs, has_color, has_depth);
    return PrepareAcceleratedPipeline(info, regs, can_uber).ready;
}

bool PipelineCache::BindPipeline(void* render_encoder, const PipelineInfo& info,
                                 const DynamicState& dynamic, bool wait_built) {
    return BindPipeline(render_encoder, info, dynamic, Pica::RegsInternal{}, wait_built, true,
                        nullptr);
}

bool PipelineCache::BindPipeline(void* render_encoder, const PipelineInfo& info,
                                 const DynamicState& dynamic, const Pica::RegsInternal& regs,
                                 bool wait_built, bool queue_specialized_if_missing,
                                 bool* out_used_uber) {
    if (out_used_uber != nullptr) {
        *out_used_uber = false;
    }
    if (render_encoder == nullptr ||
        (impl->current_vs_func == nil && !impl->pending_vs_job.active) ||
        (impl->current_fs_func == nil && !impl->pending_fs_job.active)) {
        return false;
    }
    return BindPreparedPipelineInternal(render_encoder, nullptr, false, false, info, dynamic, regs,
                                        wait_built, queue_specialized_if_missing, false, false,
                                        out_used_uber, nullptr);
}

bool PipelineCache::BindPreparedPipeline(void* render_encoder, void* pre_resolved_pso,
                                         const PipelineInfo& info, const DynamicState& dynamic,
                                         const Pica::RegsInternal& regs, bool wait_built,
                                         bool queue_specialized_if_missing, bool can_uber,
                                         bool* out_used_uber,
                                         RenderEncoderStateCache* encoder_state) {
    return BindPreparedPipeline(render_encoder,
                                PreparedPipeline{
                                    .pso = pre_resolved_pso,
                                    .ready = pre_resolved_pso != nullptr,
                                    .used_uber_bridge = false,
                                    .used_uber_vs = false,
                                },
                                info, dynamic, regs, wait_built, queue_specialized_if_missing,
                                can_uber, out_used_uber, encoder_state);
}

bool PipelineCache::BindPreparedPipeline(void* render_encoder, const PreparedPipeline& prepared,
                                         const PipelineInfo& info, const DynamicState& dynamic,
                                         const Pica::RegsInternal& regs, bool wait_built,
                                         bool queue_specialized_if_missing, bool can_uber,
                                         bool* out_used_uber,
                                         RenderEncoderStateCache* encoder_state) {
    if (out_used_uber != nullptr) {
        *out_used_uber = false;
    }
    if (render_encoder == nullptr ||
        (prepared.pso == nullptr &&
         ((impl->current_vs_func == nil && !impl->pending_vs_job.active) ||
          (impl->current_fs_func == nil && !impl->pending_fs_job.active)))) {
        return false;
    }
    return BindPreparedPipelineInternal(
        render_encoder, prepared.pso, prepared.used_uber_bridge, prepared.used_uber_vs, info,
        dynamic, regs, wait_built, queue_specialized_if_missing, true, can_uber, out_used_uber,
        encoder_state);
}

bool PipelineCache::BindPreparedPipelineInternal(void* render_encoder, void* pre_resolved_pso,
                                                 bool pre_resolved_used_uber,
                                                 bool pre_resolved_used_uber_vs,
                                                 const PipelineInfo& info,
                                                 const DynamicState& dynamic,
                                                 const Pica::RegsInternal& regs, bool wait_built,
                                                 bool queue_specialized_if_missing,
                                                 bool has_can_uber, bool can_uber_val,
                                                 bool* out_used_uber,
                                                 RenderEncoderStateCache* encoder_state) {
    id<MTLRenderPipelineState> pso = (__bridge id<MTLRenderPipelineState>)pre_resolved_pso;
    bool used_uber = (pso != nil) && (pre_resolved_used_uber || pre_resolved_used_uber_vs);
    if (pso != nil && pre_resolved_used_uber) {
        impl->metrics.uber_fallback_draws.fetch_add(1, std::memory_order_relaxed);
        impl->metrics.hw_uber_bridge_draws.fetch_add(1, std::memory_order_relaxed);
    } else if (pso != nil && pre_resolved_used_uber_vs) {
        impl->metrics.uber_fallback_draws.fetch_add(1, std::memory_order_relaxed);
        impl->metrics.uber_vs_draws.fetch_add(1, std::memory_order_relaxed);
    }

    if (pso == nil) {
        const PipelineHashKey key =
            Impl::MakePipelineKey(info, impl->current_vs_hash, impl->current_fs_hash);

        bool known_failed = false;
        {
            std::shared_lock lock{impl->cache_mutex};
            if (const auto it = impl->pipeline_cache.find(key); it != impl->pipeline_cache.end()) {
                pso = it->second;
            } else {
                known_failed = impl->failed_pipelines.contains(key);
            }
        }

        if (pso == nil && impl->IsAsyncShaders() && !info.is_hw_vs && out_used_uber != nullptr) {
            bool can_uber = can_uber_val;
            if (!has_can_uber) {
                const bool has_color =
                    !info.attachments.shadow_rendering && info.attachments.color_pixel_format != 0;
                const bool has_depth =
                    !info.attachments.shadow_rendering && info.attachments.depth_pixel_format != 0;
                can_uber = CanUseUberFragmentShader(regs, has_color, has_depth);
            }
            if (can_uber) {
                if (queue_specialized_if_missing && !known_failed) {
                    pso = impl->TryGetOrQueueAsyncPipeline(info, key);
                }
                if (pso == nil) {
                    const bool is_cube = regs.texturing.texture0.type ==
                                         Pica::TexturingRegs::TextureConfig::TextureCube;
                    const bool use_hw_depth = MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
                    pso = impl->GetOrBuildUberPipeline(info, is_cube, use_hw_depth);
                    if (pso != nil) {
                        used_uber = true;
                        impl->metrics.uber_fallback_draws.fetch_add(1, std::memory_order_relaxed);
                    }
                }
            }
        }

        if (pso == nil) {
            if (impl->IsAsyncShaders() && info.is_hw_vs && !wait_built) {
                if (known_failed) {
                    return false;
                }
                pso = impl->TryGetOrQueueAsyncPipeline(info, key);
                if (pso == nil) {
                    return false;
                }
            }
        }

        if (pso == nil) {
            if (known_failed) {
                return false;
            }
            @autoreleasepool {
                if (impl->current_vs_func == nil && impl->pending_vs_job.active) {
                    if (impl->pending_vs_job.is_mesh_gs) {
                        const auto gs_c =
                            impl->ResolvePendingMeshGS(impl->pending_vs_job, false, false);
                        impl->current_vs_func = gs_c.mesh_func;
                        impl->current_object_func = gs_c.object_func;
                        impl->current_payload_bytes = gs_c.payload_bytes;
                    } else {
                        impl->current_vs_func =
                            impl->ResolvePendingVS(impl->pending_vs_job, false, false);
                    }
                    impl->pending_vs_job.active = false;
                }
                if (impl->current_fs_func == nil && impl->pending_fs_job.active) {
                    impl->current_fs_func =
                        impl->ResolvePendingFS(impl->pending_fs_job, false, false);
                    impl->pending_fs_job.active = false;
                }
                if (impl->current_vs_func == nil || impl->current_fs_func == nil ||
                    (info.mesh_gs_uses_object && impl->current_object_func == nil)) {
                    std::unique_lock lock{impl->cache_mutex};
                    impl->failed_pipelines.insert(key);
                    return false;
                }

                BuiltPipeline built =
                    info.is_mesh_shader
                        ? impl->BuildMeshPipeline(info, impl->current_vs_func,
                                                  impl->current_object_func, impl->current_fs_func,
                                                  true, false, false)
                        : impl->BuildRenderPipeline(info, impl->current_vs_func,
                                                    impl->current_fs_func, true, false, false);
                if (built.pso == nil) {
                    std::unique_lock lock{impl->cache_mutex};
                    impl->failed_pipelines.insert(key);
                    return false;
                }
                pso = built.pso;
                {
                    std::unique_lock lock{impl->cache_mutex};
                    auto [it, inserted] = impl->pipeline_cache.emplace(key, built.pso);
                    if (!inserted) {
                        pso = it->second;
                    }
                    impl->failed_pipelines.erase(key);
                }
                impl->QueueRecordPipelineInArchive(built.desc_copy, info.is_mesh_shader);
                impl->SavePipelineEntryToDisk(key, info);
            }
        }
    }

    id<MTLRenderCommandEncoder> encoder = (__bridge id<MTLRenderCommandEncoder>)render_encoder;
    if (encoder == nil) {
        return false;
    }

    if (out_used_uber != nullptr) {
        *out_used_uber = used_uber;
    }

    const DepthStencilState ds_effective =
        NormalizeDepthStencilState(info.depth_stencil, info.attachments);
    id<MTLDepthStencilState> ds_state = impl->GetOrCreateDepthStencilState(ds_effective);
    const bool is_flipped = info.rasterization.flip_viewport.Value() != 0;
    const auto cull_mode = info.rasterization.cull_mode.Value();
    const MTLWinding mtl_winding = PicaToMTL::FrontFacingWinding(cull_mode);
    const MTLCullMode mtl_cull = PicaToMTL::CullMode(cull_mode, is_flipped);

    if (encoder_state != nullptr) {
        const void* pso_ptr = (__bridge const void*)pso;
        if (encoder_state->pipeline_state != pso_ptr) {
            [encoder setRenderPipelineState:pso];
            encoder_state->pipeline_state = pso_ptr;
        }
        const void* ds_ptr = (__bridge const void*)ds_state;
        if (encoder_state->depth_stencil_state != ds_ptr) {
            [encoder setDepthStencilState:ds_state];
            encoder_state->depth_stencil_state = ds_ptr;
        }
        if (!encoder_state->has_stencil_ref ||
            encoder_state->stencil_ref != dynamic.stencil_reference) {
            [encoder setStencilReferenceValue:dynamic.stencil_reference];
            encoder_state->stencil_ref = dynamic.stencil_reference;
            encoder_state->has_stencil_ref = true;
        }
        if (!encoder_state->has_cull_winding ||
            encoder_state->front_facing != static_cast<u32>(mtl_winding) ||
            encoder_state->cull_mode != static_cast<u32>(mtl_cull)) {
            [encoder setFrontFacingWinding:mtl_winding];
            [encoder setCullMode:mtl_cull];
            encoder_state->front_facing = static_cast<u32>(mtl_winding);
            encoder_state->cull_mode = static_cast<u32>(mtl_cull);
            encoder_state->has_cull_winding = true;
        }
        if (!encoder_state->has_blend_color ||
            encoder_state->blend_color_raw != dynamic.blend_color) {
            const Common::Vec4f blend_const = PicaToMTL::ColorRGBA8(dynamic.blend_color);
            [encoder setBlendColorRed:blend_const.r()
                                green:blend_const.g()
                                 blue:blend_const.b()
                                alpha:blend_const.a()];
            encoder_state->blend_color_raw = dynamic.blend_color;
            encoder_state->has_blend_color = true;
        }
        return true;
    }

    [encoder setRenderPipelineState:pso];
    [encoder setDepthStencilState:ds_state];
    [encoder setStencilReferenceValue:dynamic.stencil_reference];
    [encoder setFrontFacingWinding:mtl_winding];
    [encoder setCullMode:mtl_cull];

    const Common::Vec4f blend_const = PicaToMTL::ColorRGBA8(dynamic.blend_color);
    [encoder setBlendColorRed:blend_const.r()
                        green:blend_const.g()
                         blue:blend_const.b()
                        alpha:blend_const.a()];

    return true;
}

void PipelineCache::LoadCache(u64 title_id, const std::atomic_bool& stop_loading,
                              const VideoCore::DiskResourceLoadCallback& callback) {
    impl->async_workers.WaitForRequests();
    impl->FlushArchiveSync(true);
    impl->archive_epoch.fetch_add(1, std::memory_order_acq_rel);

    {
        std::unique_lock lock{impl->cache_mutex};
        impl->hw_uber_bridge_cache.clear();
        impl->pending_bridge_pipelines.clear();
        impl->failed_bridge_pipelines.clear();
        impl->pending_pipelines.clear();
        impl->failed_vs_sources.clear();
        impl->failed_mesh_sources.clear();
        impl->failed_mesh_gs_sources.clear();
        impl->failed_fs_sources.clear();
        impl->failed_pipelines.clear();
    }
    {
        std::lock_guard lock{impl->disk_mutex};
        impl->recorded_vs_hashes.clear();
        impl->recorded_mesh_hashes.clear();
        impl->recorded_mesh_gs_hashes.clear();
        impl->recorded_fs_hashes.clear();
        impl->recorded_pipeline_keys.clear();
    }
    impl->archive_generation.store(0, std::memory_order_relaxed);
    impl->flushed_generation.store(0, std::memory_order_relaxed);
    impl->last_seen_generation = 0;
    impl->quiet_archive_frames = 0;
    impl->dirty_archive_frames = 0;
    impl->ClearBinaryArchiveState();

    impl->disk_cache.SetTitleID(title_id);

    if (title_id == 0 || !impl->disk_cache.IsUsable()) {
        ResetCompileMetrics();
        return;
    }

    if (impl->disk_cache.LoadCacheCrashed(title_id)) {
        LOG_WARNING(Render_Metal,
                    "Previous Metal shader cache load crashed for title {:016X}, skipping load",
                    title_id);
        impl->disk_cache.EndLoadGuard();
        ResetCompileMetrics();
        return;
    }

    impl->disk_cache.BeginLoadGuard();
    const auto entries = impl->disk_cache.LoadEntries();
    [[maybe_unused]] const bool archive_loaded = impl->OpenBinaryArchive();

    impl->compile_gate.SetLimit(ComputePrewarmWorkerCount());
    SCOPE_EXIT({
        impl->compile_gate.SetLimit(ComputeGameplayCompileConcurrency());
        ResetCompileMetrics();
    });

    std::vector<const CachedShaderEntry*> shader_entries;
    std::vector<const CachedShaderEntry*> pipeline_entries;
    shader_entries.reserve(entries.size());
    for (const auto& entry : entries) {
        if (entry.type == CachedShaderEntry::Type::Pipeline) {
            pipeline_entries.push_back(&entry);
        } else {
            shader_entries.push_back(&entry);
        }
    }

    std::mutex callback_mutex;
    if (!shader_entries.empty()) {
        if (callback) {
            callback(VideoCore::LoadCallbackStage::Decompile, 0, shader_entries.size(), "");
        }

        std::atomic<std::size_t> decompiled{0};
        for (const CachedShaderEntry* entry : shader_entries) {
            impl->QueueCompileWork([this, entry, &stop_loading, &callback, &callback_mutex,
                                    &decompiled, total = shader_entries.size()]() {
                if (stop_loading) {
                    return;
                }
                @autoreleasepool {
                    if (entry->type == CachedShaderEntry::Type::VS ||
                        entry->type == CachedShaderEntry::Type::Mesh) {
                        Pica::ShaderSetup setup;
                        PopulateShaderSetup(setup, entry->program_code, entry->swizzle_data);

                        const PicaVSConfig vs_cfg{entry->regs, setup};
                        if (entry->type == CachedShaderEntry::Type::Mesh) {
                            if (impl->device.SupportsMeshShaders()) {
                                const auto compiled = impl->GetOrCompileMeshShader(
                                    setup, vs_cfg, impl->accurate_mul, false, nullptr, true, true);
                                if (compiled.func != nil) {
                                    std::lock_guard lock{impl->disk_mutex};
                                    impl->recorded_mesh_hashes.insert(compiled.hash);
                                }
                            }
                        } else {
                            ExtraVSConfig extra{};
                            extra.use_clip_planes = true;
                            extra.sanitize_mul = impl->accurate_mul;
                            extra.separable_shader = true;
                            extra.load_flags = entry->load_flags;
                            const auto compiled = impl->GetOrCompileVertexShader(
                                setup, vs_cfg, extra, false, nullptr, true, true);
                            if (compiled.func != nil) {
                                std::lock_guard lock{impl->disk_mutex};
                                impl->recorded_vs_hashes.insert(compiled.hash);
                            }
                        }
                    } else if (entry->type == CachedShaderEntry::Type::MeshGS) {
                        if (impl->device.SupportsMeshShaders()) {
                            Pica::ShaderSetup vs_setup;
                            Pica::ShaderSetup gs_setup;
                            PopulateShaderSetup(vs_setup, entry->program_code,
                                                entry->swizzle_data);
                            PopulateShaderSetup(gs_setup, entry->gs_program_code,
                                                entry->gs_swizzle_data);
                            gs_setup.uniforms.i = entry->gs_int_uniforms;
                            const auto gs_analysis =
                                MSL::AnalyzeMeshGeometryShader(entry->regs, gs_setup);
                            if (gs_analysis.eligible) {
                                MSL::MetalMeshGSConfig cfg{};
                                cfg.Init(entry->regs, vs_setup, gs_setup, gs_analysis, true,
                                         impl->accurate_mul);
                                const auto compiled = impl->GetOrCompileMeshGeometryShader(
                                    vs_setup, gs_setup, cfg, false, nullptr, true, true);
                                if (compiled.mesh_func != nil) {
                                    std::lock_guard lock{impl->disk_mutex};
                                    impl->recorded_mesh_gs_hashes.insert(compiled.hash);
                                }
                            }
                        }
                    } else if (entry->type == CachedShaderEntry::Type::FS) {
                        const auto compiled = impl->GetOrCompileFragmentShader(
                            entry->regs, entry->has_color_attachment != 0,
                            entry->has_depth_attachment != 0, false, true, true);
                        if (compiled.func != nil) {
                            std::lock_guard lock{impl->disk_mutex};
                            impl->recorded_fs_hashes.insert(compiled.hash);
                        }
                    }
                }
                const std::size_t done = ++decompiled;
                if (callback) {
                    std::lock_guard lock{callback_mutex};
                    callback(VideoCore::LoadCallbackStage::Decompile, done, total, "");
                }
            });
        }
        impl->async_workers.WaitForRequests();
    }

    if (!stop_loading && !pipeline_entries.empty()) {
        if (callback) {
            callback(VideoCore::LoadCallbackStage::Build, 0, pipeline_entries.size(), "");
        }

        const bool record_in_archive = true;
        std::atomic<std::size_t> built{0};
        for (const CachedShaderEntry* entry : pipeline_entries) {
            impl->QueueCompileWork([this, entry, record_in_archive, &stop_loading, &callback,
                                    &callback_mutex, &built, total = pipeline_entries.size()]() {
                if (stop_loading) {
                    return;
                }
                @autoreleasepool {
                    if (entry->is_mesh_shader == 0 || impl->device.SupportsMeshShaders()) {
                        id<MTLFunction> vs_func = nil;
                        id<MTLFunction> object_func = nil;
                        if (entry->vs_hash == 0) {
                            vs_func = impl->trivial_vs_func;
                        } else if (entry->is_mesh_gs != 0) {
                            const auto gs_c = impl->FindMeshGeometryShader(entry->vs_hash);
                            vs_func = gs_c.mesh_func;
                            object_func = gs_c.object_func;
                        } else if (entry->is_mesh_shader != 0) {
                            vs_func = impl->FindMeshShader(entry->vs_hash);
                        } else {
                            vs_func = impl->FindVertexShader(entry->vs_hash);
                        }
                        id<MTLFunction> fs_func = impl->FindFragmentShader(entry->fs_hash);

                        if (vs_func != nil && fs_func != nil &&
                            (entry->mesh_gs_uses_object == 0 || object_func != nil)) {
                            const PipelineInfo info{
                                .vertex_layout = entry->vertex_layout,
                                .rasterization = {},
                                .depth_stencil = {},
                                .blending = NormalizeBlendingForPipeline(entry->blending,
                                                                         entry->attachments),
                                .attachments = entry->attachments,
                                .is_hw_vs = entry->is_hw_vs != 0,
                                .is_mesh_shader = entry->is_mesh_shader != 0,
                                .is_mesh_gs = entry->is_mesh_gs != 0,
                                .mesh_gs_uses_object = entry->mesh_gs_uses_object != 0,
                                .mesh_gs_payload_bytes = entry->mesh_gs_payload_bytes,
                            };
                            const PipelineHashKey key =
                                Impl::MakePipelineKey(info, entry->vs_hash, entry->fs_hash);

                            {
                                std::lock_guard lock{impl->disk_mutex};
                                impl->recorded_pipeline_keys.insert(key);
                            }

                            bool already_cached = false;
                            {
                                std::shared_lock lock{impl->cache_mutex};
                                already_cached = impl->pipeline_cache.contains(key) ||
                                                 impl->failed_pipelines.contains(key);
                            }
                            if (!already_cached) {
                                BuiltPipeline built_pso =
                                    info.is_mesh_shader
                                        ? impl->BuildMeshPipeline(info, vs_func, object_func,
                                                                  fs_func, record_in_archive, true,
                                                                  true)
                                        : impl->BuildRenderPipeline(info, vs_func, fs_func,
                                                                    record_in_archive, true, true);
                                if (built_pso.pso != nil) {
                                    {
                                        std::unique_lock lock{impl->cache_mutex};
                                        impl->pipeline_cache.emplace(key, built_pso.pso);
                                    }
                                    impl->QueueRecordPipelineInArchive(built_pso.desc_copy,
                                                                       info.is_mesh_shader);
                                } else {
                                    std::unique_lock lock{impl->cache_mutex};
                                    impl->failed_pipelines.insert(key);
                                }
                            }
                        }
                    }
                }
                const std::size_t done = ++built;
                if (callback) {
                    std::lock_guard lock{callback_mutex};
                    callback(VideoCore::LoadCallbackStage::Build, done, total, "");
                }
            });
        }
        impl->async_workers.WaitForRequests();
        impl->FlushArchiveSync(!stop_loading);
    }

    impl->disk_cache.EndLoadGuard();
}

void PipelineCache::SwitchCache(u64 title_id,
                                const VideoCore::DiskResourceLoadCallback& callback) {
    if (impl->disk_cache.GetTitleID() == title_id) {
        return;
    }
    std::atomic_bool stop{false};
    LoadCache(title_id, stop, callback);
}

void PipelineCache::SaveArchive() {
    impl->FlushArchiveSync(true);
}

void PipelineCache::TickFrame() {
    if (!impl->disk_cache.IsUsable() || impl->archive_queue == nil) {
        return;
    }
    const u64 gen = impl->archive_generation.load(std::memory_order_acquire);
    if (gen == impl->flushed_generation.load(std::memory_order_acquire)) {
        impl->quiet_archive_frames = 0;
        impl->dirty_archive_frames = 0;
        return;
    }

    if (gen != impl->last_seen_generation) {
        impl->last_seen_generation = gen;
        impl->quiet_archive_frames = 0;
    } else {
        ++impl->quiet_archive_frames;
    }
    ++impl->dirty_archive_frames;

    if (impl->quiet_archive_frames < 120 && impl->dirty_archive_frames < 600) {
        return;
    }
    if (impl->save_in_flight.exchange(true, std::memory_order_acq_rel)) {
        return;
    }

    impl->quiet_archive_frames = 0;
    impl->dirty_archive_frames = 0;
    Impl* impl_ptr = impl.get();
    dispatch_async(impl_ptr->archive_queue, ^{
        @autoreleasepool {
            impl_ptr->SaveArchiveLocked();
        }
        impl_ptr->save_in_flight.store(false, std::memory_order_release);
    });
}

void PipelineCache::WaitForAsyncWorkers() {
    impl->async_workers.WaitForRequests();
}

CompileMetrics PipelineCache::GetCompileMetrics() const noexcept {
    return CompileMetrics{
        .sync_library_compiles =
            impl->metrics.sync_library_compiles.load(std::memory_order_relaxed),
        .sync_pipeline_compiles =
            impl->metrics.sync_pipeline_compiles.load(std::memory_order_relaxed),
        .async_library_compiles =
            impl->metrics.async_library_compiles.load(std::memory_order_relaxed),
        .async_pipeline_compiles =
            impl->metrics.async_pipeline_compiles.load(std::memory_order_relaxed),
        .dedup_shader_hits = impl->metrics.dedup_shader_hits.load(std::memory_order_relaxed),
        .mesh_gs_async_cpu_fallbacks =
            impl->metrics.mesh_gs_async_cpu_fallbacks.load(std::memory_order_relaxed),
        .accelerated_async_cpu_fallbacks =
            impl->metrics.accelerated_async_cpu_fallbacks.load(std::memory_order_relaxed),
        .uber_fallback_draws = impl->metrics.uber_fallback_draws.load(std::memory_order_relaxed),
        .uber_ondemand_pso_compiles =
            impl->metrics.uber_ondemand_pso_compiles.load(std::memory_order_relaxed),
        .hw_uber_bridge_draws =
            impl->metrics.hw_uber_bridge_draws.load(std::memory_order_relaxed),
        .uber_vs_draws = impl->metrics.uber_vs_draws.load(std::memory_order_relaxed),
        .max_concurrent_compiles = impl->compile_gate.MaxGameplayActive(),
    };
}

void PipelineCache::ResetCompileMetrics() noexcept {
    impl->metrics.Reset();
    impl->compile_gate.ResetGameplayPeak();
}

u32 PipelineCache::GetCompileConcurrencyLimit() const noexcept {
    return impl->compile_gate.GetLimit();
}

std::string PipelineCache::GetArchiveErrorLog() const {
    std::lock_guard lock{impl->archive_diag_mutex};
    return impl->archive_diag_log;
}

u64 PipelineCache::GetArchiveSaveSuccessCount() const noexcept {
    return impl->archive_save_successes.load(std::memory_order_relaxed);
}

u64 PipelineCache::GetArchiveSaveFailureCount() const noexcept {
    return impl->archive_save_failures.load(std::memory_order_relaxed);
}

u64 PipelineCache::GetArchiveRecordSuccessCount() const noexcept {
    return impl->archive_record_successes.load(std::memory_order_relaxed);
}

u64 PipelineCache::GetArchiveRecordFailureCount() const noexcept {
    return impl->archive_record_failures.load(std::memory_order_relaxed);
}

bool PipelineCache::WasArchiveLoadedFromDisk() const noexcept {
    return impl->archive_loaded_from_disk.load(std::memory_order_relaxed);
}

} // namespace Metal
