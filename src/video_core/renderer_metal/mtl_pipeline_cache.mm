// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <dispatch/dispatch.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <future>
#include <mutex>
#include <numeric>
#include <optional>
#include <span>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#endif
#include <shared_mutex>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>
#include <tsl/robin_map.h>
#include <unordered_map>
#include <unordered_set>
#include "common/alignment.h"
#include "common/hash.h"
#include "common/logging/log.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "common/unique_function.h"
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
    // Workers are USER_INITIATED (below the USER_INTERACTIVE emu thread), but may use free
    // P-cores while the emulator is waiting.
    return std::clamp<u32>(hw_cores / 2u, 2u, 6u);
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
    // Leave at least this many permits for foreground (MeshGS/MeshVS/Bridge) compiles.
    static constexpr u32 kBackgroundReserve = 2u;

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

    // Background prewarm must never take the last gameplay permit. It may only start while
    // fewer than (limit - kBackgroundReserve) compiles are active, leaving permits for
    // immediately arriving MeshGS/MeshVS work.
    void AcquireBackground(bool track_gameplay_peak) {
        std::unique_lock lock{mutex};
        cv.wait(lock, [this] { return active < BackgroundLimitLocked(); });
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
        // Foreground and background waiters use different predicates on the same counter;
        // wake all of them so an unmatched background notification cannot hide a free permit.
        cv.notify_all();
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

    struct ScopedBackgroundPermit {
        CompileGate& gate;
        explicit ScopedBackgroundPermit(CompileGate& g, bool track_gameplay_peak = false)
            : gate{g} {
            gate.AcquireBackground(track_gameplay_peak);
        }
        ~ScopedBackgroundPermit() {
            gate.Release();
        }
        ScopedBackgroundPermit(const ScopedBackgroundPermit&) = delete;
        ScopedBackgroundPermit& operator=(const ScopedBackgroundPermit&) = delete;
    };

private:
    u32 BackgroundLimitLocked() const noexcept {
        if (limit <= 1u) {
            return limit;
        }
        const u32 reserve = std::min(kBackgroundReserve, limit - 1u);
        return limit - reserve;
    }

    mutable std::mutex mutex;
    std::condition_variable cv;
    u32 active{0};
    u32 limit{4u};
    std::atomic<u32> max_gameplay_active{0};
};

enum class CompilePriority : u8 {
    MeshGS = 0,
    Specialized = 1,
    Bridge = 2,
    BackgroundPrewarm = 3,
};

class PriorityCompileQueue {
public:
    using Task = Common::UniqueFunction<void>;
    static constexpr std::size_t kNumPriorities = 4;
    static constexpr std::size_t kBackgroundPriority =
        static_cast<std::size_t>(CompilePriority::BackgroundPrewarm);
    // Never let background prewarm occupy more than two workers, so foreground MeshGS/MeshVS
    // work always has free workers to pick up immediately.
    static constexpr std::size_t kMaxBackgroundInFlight = 2;
    static constexpr std::size_t kBridgeAntiStarvationThreshold = 3;

    explicit PriorityCompileQueue(std::size_t num_workers, std::string_view name)
        : thread_name{name} {
        workers.reserve(num_workers);
        for (std::size_t i = 0; i < num_workers; ++i) {
            workers.emplace_back([this](std::stop_token stop_token) { WorkerLoop(stop_token); });
        }
    }

    ~PriorityCompileQueue() {
        Stop();
    }

    PriorityCompileQueue(const PriorityCompileQueue&) = delete;
    PriorityCompileQueue& operator=(const PriorityCompileQueue&) = delete;

    template <typename Fn>
    void QueueWork(CompilePriority priority, Fn&& fn) {
        {
            std::lock_guard lock{mutex};
            if (stopping) {
                return;
            }
            queues[static_cast<std::size_t>(priority)].emplace_back(std::forward<Fn>(fn));
        }
        cv.notify_one();
    }

    void CancelPriority(CompilePriority priority) {
        std::lock_guard lock{mutex};
        queues[static_cast<std::size_t>(priority)].clear();
        if (active_tasks == 0 && AllQueuesEmptyLocked()) {
            wait_cv.notify_all();
        }
    }

    void WaitForRequests() {
        std::unique_lock lock{mutex};
        wait_cv.wait(lock, [this] { return active_tasks == 0 && AllQueuesEmptyLocked(); });
    }

    void Stop() {
        {
            std::lock_guard lock{mutex};
            if (stopping) {
                return;
            }
            stopping = true;
            for (auto& q : queues) {
                q.clear();
            }
        }
        for (auto& worker : workers) {
            worker.request_stop();
        }
        cv.notify_all();
        workers.clear();
    }

private:
    bool AllQueuesEmptyLocked() const noexcept {
        for (const auto& q : queues) {
            if (!q.empty()) {
                return false;
            }
        }
        return true;
    }

    bool HasRunnableWorkLocked() const noexcept {
        for (std::size_t i = 0; i < kNumPriorities; ++i) {
            if (queues[i].empty()) {
                continue;
            }
            if (i == kBackgroundPriority &&
                background_in_flight.load(std::memory_order_relaxed) >= kMaxBackgroundInFlight) {
                continue;
            }
            return true;
        }
        return false;
    }

    bool PopHighestLocked(Task& out_task, bool& out_is_background) {
        constexpr std::size_t kMeshGsPriority = static_cast<std::size_t>(CompilePriority::MeshGS);
        constexpr std::size_t kSpecializedPriority =
            static_cast<std::size_t>(CompilePriority::Specialized);
        constexpr std::size_t kBridgePriority = static_cast<std::size_t>(CompilePriority::Bridge);

        std::size_t selected = kNumPriorities;
        if (queues[kMeshGsPriority].empty() && !queues[kBridgePriority].empty() &&
            consecutive_specialized_pops >= kBridgeAntiStarvationThreshold) {
            selected = kBridgePriority;
        } else {
            for (std::size_t i = 0; i < kNumPriorities; ++i) {
                if (i == kBackgroundPriority &&
                    background_in_flight.load(std::memory_order_relaxed) >=
                        kMaxBackgroundInFlight) {
                    continue;
                }
                if (!queues[i].empty()) {
                    selected = i;
                    break;
                }
            }
        }
        if (selected == kNumPriorities) {
            return false;
        }

        auto& q = queues[selected];
        out_task = std::move(q.front());
        q.pop_front();
        out_is_background = selected == kBackgroundPriority;
        if (out_is_background) {
            background_in_flight.fetch_add(1, std::memory_order_relaxed);
        }
        if (selected == kSpecializedPriority) {
            ++consecutive_specialized_pops;
        } else {
            consecutive_specialized_pops = 0;
        }
        return true;
    }

    void WorkerLoop(std::stop_token stop_token) {
        Common::SetCurrentThreadName(thread_name.c_str());
#ifdef __APPLE__
        // USER_INITIATED may use free P-cores, but stays below the USER_INTERACTIVE emulation
        // and audio threads; MTLCompilerService XPC work inherits this class as well.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
#endif
        while (!stop_token.stop_requested()) {
            Task task;
            bool is_background = false;
            {
                std::unique_lock lock{mutex};
                cv.wait(lock, [this, &stop_token] {
                    return stop_token.stop_requested() || stopping || HasRunnableWorkLocked();
                });
                if (stop_token.stop_requested() || stopping) {
                    break;
                }
                if (!PopHighestLocked(task, is_background)) {
                    continue;
                }
                ++active_tasks;
            }
            @autoreleasepool {
                task();
            }
            {
                std::lock_guard lock{mutex};
                --active_tasks;
                if (is_background) {
                    background_in_flight.fetch_sub(1, std::memory_order_relaxed);
                }
                if (active_tasks == 0 && AllQueuesEmptyLocked()) {
                    wait_cv.notify_all();
                }
            }
            if (is_background) {
                cv.notify_all();
            }
        }
    }

    std::string thread_name;
    std::mutex mutex;
    std::condition_variable cv;
    std::condition_variable wait_cv;
    std::array<std::deque<Task>, kNumPriorities> queues;
    std::atomic<std::size_t> background_in_flight{0};
    std::size_t consecutive_specialized_pops{0};
    std::size_t active_tasks{0};
    bool stopping{false};
    std::vector<std::jthread> workers;
};

enum class AsyncCompileKind : u8 {
    HwVs = 0,
    MeshVs = 1,
    MeshGs = 2,
    Bridge = 3,
    Count = 4,
};

constexpr std::array<const char*, static_cast<std::size_t>(AsyncCompileKind::Count)>
    kAsyncCompileKindNames{"HW-VS", "MeshVS", "MeshGS", "Bridge"};

struct AsyncCompileSample {
    AsyncCompileKind kind{};
    u64 vs_src_bytes{};
    u64 fs_src_bytes{};
    u64 queue_us{};
    u64 gate_us{};
    u64 vs_lib_us{};
    u64 fs_lib_us{};
    u64 pso_us{};
    u64 total_us{};
};

struct AsyncCompileTrace {
    u64 gate_us{};
    u64 vs_lib_us{};
    u64 fs_lib_us{};
    u64 pso_us{};
    u64 vs_src_bytes{};
    u64 fs_src_bytes{};
};

thread_local AsyncCompileTrace* tls_async_compile_trace = nullptr;

struct ScopedAsyncCompileTrace {
    explicit ScopedAsyncCompileTrace(AsyncCompileTrace* trace)
        : previous{tls_async_compile_trace} {
        tls_async_compile_trace = trace;
    }
    ~ScopedAsyncCompileTrace() {
        tls_async_compile_trace = previous;
    }
    ScopedAsyncCompileTrace(const ScopedAsyncCompileTrace&) = delete;
    ScopedAsyncCompileTrace& operator=(const ScopedAsyncCompileTrace&) = delete;

    AsyncCompileTrace* previous{};
};

enum class AsyncLibStage : u8 {
    Vs = 0,
    Fs = 1,
};

inline u64 ElapsedUs(std::chrono::steady_clock::time_point start,
                     std::chrono::steady_clock::time_point end) {
    return static_cast<u64>(
        std::chrono::duration_cast<std::chrono::microseconds>(end - start).count());
}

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
    std::atomic<u64> uber_fast_opaque_draws{0};
    std::atomic<u64> uber_fast_blend_draws{0};
    std::atomic<u64> uber_fast_hw_blend_draws{0};
    std::atomic<u64> uber_full_draws{0};
    std::atomic<u64> uber_fast_reject_shadow_or_depth{0};
    std::atomic<u64> uber_fast_reject_tex0{0};
    std::atomic<u64> uber_tex0_reject_cube{0};
    std::atomic<u64> uber_tex0_reject_shadow2d{0};
    std::atomic<u64> uber_tex0_reject_shadowcube{0};
    std::atomic<u64> uber_fast_reject_proctex{0};
    std::atomic<u64> uber_fast_reject_alpha{0};
    std::atomic<u64> uber_fast_reject_scissor{0};
    std::atomic<u64> uber_fast_reject_gas{0};
    std::atomic<u64> uber_fast_reject_blend_or_mask{0};
    std::atomic<u64> bg_prewarm_queued{0};
    std::atomic<u64> bg_prewarm_completed{0};
    std::atomic<u64> mesh_gs_compile_total_us{0};
    std::atomic<u64> mesh_gs_compile_count{0};
    std::atomic<u64> spec_compile_total_us{0};
    std::atomic<u64> spec_compile_count{0};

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
        uber_fast_opaque_draws.store(0, std::memory_order_relaxed);
        uber_fast_blend_draws.store(0, std::memory_order_relaxed);
        uber_fast_hw_blend_draws.store(0, std::memory_order_relaxed);
        uber_full_draws.store(0, std::memory_order_relaxed);
        uber_fast_reject_shadow_or_depth.store(0, std::memory_order_relaxed);
        uber_fast_reject_tex0.store(0, std::memory_order_relaxed);
        uber_tex0_reject_cube.store(0, std::memory_order_relaxed);
        uber_tex0_reject_shadow2d.store(0, std::memory_order_relaxed);
        uber_tex0_reject_shadowcube.store(0, std::memory_order_relaxed);
        uber_fast_reject_proctex.store(0, std::memory_order_relaxed);
        uber_fast_reject_alpha.store(0, std::memory_order_relaxed);
        uber_fast_reject_scissor.store(0, std::memory_order_relaxed);
        uber_fast_reject_gas.store(0, std::memory_order_relaxed);
        uber_fast_reject_blend_or_mask.store(0, std::memory_order_relaxed);
        mesh_gs_compile_total_us.store(0, std::memory_order_relaxed);
        mesh_gs_compile_count.store(0, std::memory_order_relaxed);
        spec_compile_total_us.store(0, std::memory_order_relaxed);
        spec_compile_count.store(0, std::memory_order_relaxed);
    }
};

struct UberPipelineKey {
    u32 color_pixel_format{};
    u32 depth_pixel_format{};
    u8 sample_count{1};
    u8 is_cube{0};
    u8 shadow_rendering{0};
    u8 use_hw_depth{0};
    u8 uber_fast_mode{0}; // 0=full, 1=fast_fb_blend, 2=fast_opaque, 3=fast_hw_blend
    u8 color_write_mask{0xF};
    u8 mesh_subdiv_level{0};
    u8 _pad{0};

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
    u8 uber_fast_mode{0};
    u8 color_write_mask{0xF};
    u8 use_hw_blend{0};
    u8 blend_rgb_eq{0};
    u8 blend_rgb_src{0};
    u8 blend_rgb_dst{0};
    u8 blend_a_eq{0};
    u8 blend_a_src{0};
    u8 blend_a_dst{0};
    u32 mesh_gs_payload_bytes{0};
    u8 mesh_subdiv_level{0};
    u8 _pad1_b[3]{};
    u32 _pad2{0};
    u32 _pad3{0};

    u64 Hash() const {
        return Common::ComputeStructHash64(*this);
    }

    bool operator==(const BridgePipelineKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<BridgePipelineKey>);
static_assert(sizeof(BridgePipelineKey) == 56);

struct BridgeKeyHash {
    std::size_t operator()(const BridgePipelineKey& k) const {
        return static_cast<std::size_t>(k.Hash());
    }
};

struct BoolMaskCacheKey {
    u64 program_hash{};
    u32 main_offset{};
    u16 preset_mask{};
    u16 preset_values{};
    bool include_structured_if_call{false};
    u8 _pad[7]{};

    bool operator==(const BoolMaskCacheKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<BoolMaskCacheKey>);

struct BoolMaskCacheKeyHash {
    std::size_t operator()(const BoolMaskCacheKey& k) const {
        return static_cast<std::size_t>(Common::ComputeStructHash64(k));
    }
};

struct BoolVariantCacheKey {
    u64 program_hash{};
    u64 swizzle_hash{};
    u32 main_offset{};
    bool is_gs{false};
    u8 _pad[3]{};

    bool operator==(const BoolVariantCacheKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<BoolVariantCacheKey>);

struct BoolVariantCacheKeyHash {
    std::size_t operator()(const BoolVariantCacheKey& k) const {
        return static_cast<std::size_t>(Common::ComputeStructHash64(k));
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
    u8 mesh_subdiv_level{0};
    u8 _pad_subdiv[3]{};
    u32 _pad_subdiv_end{0};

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
    //    ScissorTestMode::Include is enforced by the Metal hardware scissor rectangle, so only
    //    alpha testing and ScissorTestMode::Exclude need a shader-side discard.
    using CompareFunc = Pica::FramebufferRegs::CompareFunc;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    if (fs_cfg.framebuffer.shadow_rendering != 0) {
        fs_cfg.framebuffer.alpha_test_func.Assign(CompareFunc::Always);
    }
    const bool needs_discard =
        (fs_cfg.framebuffer.alpha_test_func != CompareFunc::Always) ||
        (fs_cfg.framebuffer.scissor_test_mode == ScissorMode::Exclude);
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
    u8 subdiv_level{0};
    u64 hash{};
    u16 const_bool_mask{};
    u16 const_bool_values{};
    u16 gs_live_bools{};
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

u8 ComputeUberFastMode(const Pica::RegsInternal& regs, const PipelineInfo& info,
                       UberFastReject* reject) noexcept {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using ScissorMode = Pica::RasterizerRegs::ScissorMode;
    using FogMode = Pica::TexturingRegs::FogMode;
    using LogicOp = Pica::FramebufferRegs::LogicOp;
    using BlendEquation = Pica::FramebufferRegs::BlendEquation;
    using BlendFactor = Pica::FramebufferRegs::BlendFactor;

    const auto reject_with = [reject](UberFastReject reason) -> u8 {
        if (reject != nullptr) {
            *reject = reason;
        }
        return 0;
    };
    if (reject != nullptr) {
        *reject = UberFastReject::None;
    }

    if (info.attachments.shadow_rendering != 0 || info.attachments.color_pixel_format == 0) {
        return reject_with(UberFastReject::ShadowOrDepth);
    }
    const auto texture0_type = regs.texturing.texture0.type.Value();
    // Shadow2D is sampled through shadow_texture_px [[texture(3)]] in the 2D fast entries now.
    // Only the cube-shaped tex0 types remain unsupported by the fast path.
    if (regs.texturing.main_config.texture0_enable != 0 &&
        MSL::IsTexture0ReadByTevOrLighting(regs) &&
        (texture0_type == TextureType::TextureCube ||
         texture0_type == TextureType::ShadowCube)) {
        return reject_with(UberFastReject::Tex0);
    }
    if (regs.texturing.main_config.texture3_enable != 0) {
        return reject_with(UberFastReject::ProcTex);
    }
    // enable=1 with func=Always is a no-op (FramebufferConfig::FramebufferConfig normalizes it
    // to Always, NormalizeFSConfigForMetal treats Always as discard-free and
    // BuildFSDynamicUniforms writes Always), so only a real compare rejects the fast path.
    if (regs.framebuffer.output_merger.alpha_test.enable != 0 &&
        regs.framebuffer.output_merger.alpha_test.func !=
            Pica::FramebufferRegs::CompareFunc::Always) {
        return reject_with(UberFastReject::Alpha);
    }
    if (regs.rasterizer.scissor_test.mode == ScissorMode::Exclude) {
        return reject_with(UberFastReject::Scissor);
    }
    if (regs.texturing.fog_mode == FogMode::Gas) {
        return reject_with(UberFastReject::Gas);
    }

    // Use the live PICA output-merger registers (the source of truth used to build the
    // framebuffer-fetch blend uniforms) for the effective blend mode.
    const auto& om = regs.framebuffer.output_merger;
    const auto& ab = om.alpha_blending;
    const bool alphablend = om.alphablend_enable != 0;
    const u32 write_mask = info.blending.color_write_mask;
    const bool rgba_mask = write_mask == 0xFu;
    const bool rgb_only_mask = write_mask == 0x7u;

    BlendingState blend_state{};
    blend_state.alphablend_enable = alphablend ? 1u : 0u;
    blend_state.color_blend_eq = ab.blend_equation_rgb.Value();
    blend_state.alpha_blend_eq = ab.blend_equation_a.Value();
    blend_state.src_color_blend_factor = ab.factor_source_rgb.Value();
    blend_state.dst_color_blend_factor = ab.factor_dest_rgb.Value();
    blend_state.src_alpha_blend_factor = ab.factor_source_a.Value();
    blend_state.dst_alpha_blend_factor = ab.factor_dest_a.Value();
    const bool no_op_blend = IsNoOpAlphaBlend(blend_state, static_cast<u8>(write_mask));

    const bool hw_rgb_blend =
        ab.blend_equation_rgb == BlendEquation::Add &&
        ab.factor_source_rgb == BlendFactor::SourceAlpha &&
        ab.factor_dest_rgb == BlendFactor::OneMinusSourceAlpha;
    const bool hw_alpha_blend =
        ab.blend_equation_a == BlendEquation::Add &&
        ab.factor_source_a == BlendFactor::SourceAlpha &&
        ab.factor_dest_a == BlendFactor::OneMinusSourceAlpha;
    if (rgba_mask || rgb_only_mask) {
        const bool opaque = no_op_blend || (!alphablend && om.logic_op == LogicOp::Copy);
        if (opaque) {
            return 2u;
        }
        if (alphablend && hw_rgb_blend && (rgb_only_mask || hw_alpha_blend)) {
            return 3u;
        }
    }
    if (alphablend) {
        return 1u;
    }
    return reject_with(UberFastReject::BlendOrMask);
}

struct PipelineCache::Impl {
    explicit Impl(const Device& device_)
        : device{device_},
          compile_gate{ComputeGameplayCompileConcurrency()},
          async_workers{ComputeGameplayCompileConcurrency() + 2u, "MetalShaderWorker"} {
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
                device.AddResidencyAllocation(dummy_shadow_tex);
            }
            if (@available(macOS 26.0, *)) {
                if (device.SupportsMetal4()) {
                    InitMTL4CompilerState();
                }
            }
        }

        const char* disable_fp16_env = std::getenv("AZAHAR_METAL_DISABLE_FP16");
        if (disable_fp16_env != nullptr && std::string_view{disable_fp16_env} == "1") {
            use_fp16_shaders = false;
        }

        const auto libs_t0 = std::chrono::steady_clock::now();
        const bool want_uber = device.SupportsFramebufferFetch();
        const bool supports_rog = want_uber && device.SupportsRasterOrderGroups();
        const bool want_uber_mesh = want_uber && device.SupportsMeshShaders();
        uber_supports_rog = supports_rog;

        std::promise<id<MTLLibrary>> trivial_prom;
        std::future<id<MTLLibrary>> trivial_fut = trivial_prom.get_future();
        QueueCompileWork(CompilePriority::Specialized, [this, &trivial_prom]() {
            const std::string trivial_src = MSL::GenerateTrivialVertexShader(true);
            trivial_prom.set_value(device.CompileShaderLibrary(
                trivial_src, "PicaTrivialVS",
                Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed}));
        });

        std::promise<id<MTLLibrary>> uber_fs_prom;
        std::future<id<MTLLibrary>> uber_fs_fut;
        std::promise<id<MTLLibrary>> uber_vs_prom;
        std::future<id<MTLLibrary>> uber_vs_fut;
        std::promise<id<MTLLibrary>> uber_mesh_prom;
        std::future<id<MTLLibrary>> uber_mesh_fut;

        if (want_uber) {
            uber_fs_fut = uber_fs_prom.get_future();
            QueueCompileWork(CompilePriority::Specialized, [this, supports_rog, &uber_fs_prom]() {
                const std::string uber_src = MSL::GenerateUberFragmentShader(supports_rog);
                uber_fs_prom.set_value(device.CompileShaderLibrary(
                    uber_src, "PicaUberFS",
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Fast}));
            });

            uber_vs_fut = uber_vs_prom.get_future();
            QueueCompileWork(CompilePriority::Specialized, [this, &uber_vs_prom]() {
                const std::string uber_vs_src = MSL::GenerateUberVertexShader(true);
                uber_vs_prom.set_value(device.CompileShaderLibrary(
                    uber_vs_src, "PicaUberVS",
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed}));
            });

            if (want_uber_mesh) {
                uber_mesh_fut = uber_mesh_prom.get_future();
                QueueCompileWork(CompilePriority::Specialized, [this, &uber_mesh_prom]() {
                    const std::string uber_mesh_src = MSL::GenerateUberMeshShader(true);
                    uber_mesh_prom.set_value(device.CompileShaderLibrary(
                        uber_mesh_src, "PicaUberMeshVS",
                        Device::ShaderCompileOptions{
                            .math_mode = Device::ShaderMathMode::Relaxed}));
                });
            }
        }

        trivial_vs_library = trivial_fut.get();
        if (trivial_vs_library != nil) {
            trivial_vs_func = [trivial_vs_library newFunctionWithName:@"vertex_main"];
            RegisterMTL4FuncMeta(trivial_vs_func, trivial_vs_library, "vertex_main", false);
        }

        if (want_uber) {
            uber_fs_library = uber_fs_fut.get();
            id<MTLLibrary> compiled_uber_vs = uber_vs_fut.get();
            id<MTLLibrary> compiled_uber_mesh = want_uber_mesh ? uber_mesh_fut.get() : nil;

            if (trivial_vs_func != nil && uber_fs_library != nil) {
                ResolveUberFSFunctions();
                uber_vs_library = compiled_uber_vs;
                if (uber_vs_library != nil) {
                    uber_vs_func = [uber_vs_library newFunctionWithName:@"vertex_main"];
                    RegisterMTL4FuncMeta(uber_vs_func, uber_vs_library, "vertex_main", false);
                }
                uber_mesh_vs_library = compiled_uber_mesh;
                if (uber_mesh_vs_library != nil) {
                    uber_mesh_vs_func = [uber_mesh_vs_library newFunctionWithName:@"mesh_main"];
                    RegisterMTL4FuncMeta(uber_mesh_vs_func, uber_mesh_vs_library, "mesh_main",
                                         false);
                }
                const double uber_libs_ms =
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                              libs_t0)
                        .count();
                PrewarmUberPipelines(uber_libs_ms);
            }
        }
    }

    ~Impl() {
        shutting_down.store(true, std::memory_order_release);
        async_workers.Stop();
        FlushArchiveSync(false);
        if (dummy_shadow_tex != nil) {
            device.RemoveResidencyAllocation(dummy_shadow_tex, 0);
            dummy_shadow_tex = nil;
        }
        archive_queue = nil;
    }

    bool IsAsyncShaders() const {
        return Settings::values.metal_async_shader_compilation.GetValue();
    }

    static u64 ComputeVSKeyHash(const PicaVSConfig& config, const ExtraVSConfig& extra,
                                u16 const_bool_mask, u16 const_bool_values) {
        struct VSKey {
            u64 config_hash;
            std::array<AttribLoadFlags, 16> load_flags;
            u32 sanitize_mul;
            u16 const_bool_mask;
            u16 const_bool_values;
        };
        static_assert(std::has_unique_object_representations_v<VSKey>);
        const VSKey vs_key{
            .config_hash = config.Hash(),
            .load_flags = extra.load_flags,
            .sanitize_mul = extra.sanitize_mul ? 1u : 0u,
            .const_bool_mask = const_bool_mask,
            .const_bool_values = const_bool_values,
        };
        return Common::ComputeStructHash64(vs_key);
    }

    static u64 ComputeMeshKeyHash(const PicaVSConfig& config, bool sanitize_mul,
                                  u16 const_bool_mask, u16 const_bool_values,
                                  u32 subdiv_level = 0) {
        if (subdiv_level == 0u) {
            struct MeshKey {
                u64 config_hash;
                u32 sanitize_mul;
                u16 const_bool_mask;
                u16 const_bool_values;
            };
            static_assert(std::has_unique_object_representations_v<MeshKey>);
            const MeshKey mesh_key{
                .config_hash = config.Hash(),
                .sanitize_mul = sanitize_mul ? 1u : 0u,
                .const_bool_mask = const_bool_mask,
                .const_bool_values = const_bool_values,
            };
            return Common::ComputeStructHash64(mesh_key);
        }
        struct MeshSubdivKey {
            u64 config_hash;
            u32 sanitize_mul;
            u16 const_bool_mask;
            u16 const_bool_values;
            u32 subdiv_level;
            u32 _pad;
        };
        static_assert(std::has_unique_object_representations_v<MeshSubdivKey>);
        const MeshSubdivKey mesh_key{
            .config_hash = config.Hash(),
            .sanitize_mul = sanitize_mul ? 1u : 0u,
            .const_bool_mask = const_bool_mask,
            .const_bool_values = const_bool_values,
            .subdiv_level = subdiv_level,
            ._pad = 0u,
        };
        return Common::ComputeStructHash64(mesh_key);
    }

    MSL::BoolSpecializationVariant ResolveBoolSpecialization(u64 program_hash, u64 swizzle_hash,
                                                           u32 main_offset,
                                                           std::span<const u32> program_code,
                                                           u16 live_bools, u16 preset_mask = 0,
                                                           u16 preset_values = 0,
                                                           bool is_gs = false,
                                                           bool include_structured_if_call = false) {
        const BoolMaskCacheKey mask_key{
            .program_hash = program_hash,
            .main_offset = main_offset,
            .preset_mask = preset_mask,
            .preset_values = preset_values,
            .include_structured_if_call = include_structured_if_call,
        };
        u16 mask = 0;
        bool have_mask = false;
        {
            std::lock_guard lock{bool_spec_mutex};
            if (const auto it = bool_mask_cache.find(mask_key);
                it != bool_mask_cache.end()) {
                mask = it->second;
                have_mask = true;
            }
        }
        if (!have_mask) {
            const u16 analyzed = MSL::AnalyzeSpecializableBoolMask(
                program_code, main_offset, preset_mask, preset_values,
                include_structured_if_call);
            std::lock_guard lock{bool_spec_mutex};
            const auto [it, inserted] = bool_mask_cache.emplace(mask_key, analyzed);
            mask = it->second;
        }
        if (mask == 0) {
            return {};
        }
        const BoolVariantCacheKey variant_key{
            .program_hash = program_hash,
            .swizzle_hash = swizzle_hash,
            .main_offset = main_offset,
            .is_gs = is_gs,
        };
        const u16 effective_live = static_cast<u16>((live_bools & ~preset_mask) |
                                                    (preset_values & preset_mask));
        std::lock_guard lock{bool_spec_mutex};
        auto& observed = bool_variant_cache[variant_key];
        return MSL::SelectBoolSpecializationVariant(mask, effective_live, observed);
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
    void QueueCompileWork(CompilePriority priority, Fn&& fn) {
        async_workers.QueueWork(priority, std::forward<Fn>(fn));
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

    void RecordUberFastReject(UberFastReject reject, const Pica::RegsInternal& regs) noexcept {
        switch (reject) {
        case UberFastReject::ShadowOrDepth:
            metrics.uber_fast_reject_shadow_or_depth.fetch_add(1, std::memory_order_relaxed);
            break;
        case UberFastReject::Tex0:
            metrics.uber_fast_reject_tex0.fetch_add(1, std::memory_order_relaxed);
            switch (regs.texturing.texture0.type.Value()) {
            case Pica::TexturingRegs::TextureConfig::TextureCube:
                metrics.uber_tex0_reject_cube.fetch_add(1, std::memory_order_relaxed);
                break;
            case Pica::TexturingRegs::TextureConfig::Shadow2D:
                metrics.uber_tex0_reject_shadow2d.fetch_add(1, std::memory_order_relaxed);
                break;
            case Pica::TexturingRegs::TextureConfig::ShadowCube:
                metrics.uber_tex0_reject_shadowcube.fetch_add(1, std::memory_order_relaxed);
                break;
            default:
                break;
            }
            break;
        case UberFastReject::ProcTex:
            metrics.uber_fast_reject_proctex.fetch_add(1, std::memory_order_relaxed);
            break;
        case UberFastReject::Alpha:
            metrics.uber_fast_reject_alpha.fetch_add(1, std::memory_order_relaxed);
            break;
        case UberFastReject::Scissor:
            metrics.uber_fast_reject_scissor.fetch_add(1, std::memory_order_relaxed);
            break;
        case UberFastReject::Gas:
            metrics.uber_fast_reject_gas.fetch_add(1, std::memory_order_relaxed);
            break;
        case UberFastReject::BlendOrMask:
            metrics.uber_fast_reject_blend_or_mask.fetch_add(1, std::memory_order_relaxed);
            break;
        case UberFastReject::None:
            break;
        }
    }

    void RecordAsyncCompileSample(const AsyncCompileSample& sample) {
        std::lock_guard lock{async_sample_mutex};
        async_samples.push_back(sample);
    }

    template <typename ValueT, typename SourceMapT, typename InflightMapT, typename CompileFn>
    ValueT CompileWithSourceDedup(SourceMapT& source_cache, InflightMapT& inflight_map,
                                  std::unordered_set<u64>& failed_sources, u64 src_hash,
                                  bool is_prewarm, AsyncLibStage lib_stage,
                                  CompileFn&& compile_fn) {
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
            const auto wait_t0 = std::chrono::steady_clock::now();
            ValueT waited = wait_future.get();
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->gate_us +=
                    ElapsedUs(wait_t0, std::chrono::steady_clock::now());
            }
            return waited;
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
            const auto gate_t0 = std::chrono::steady_clock::now();
            CompileGate::ScopedPermit permit{compile_gate, !is_prewarm};
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->gate_us +=
                    ElapsedUs(gate_t0, std::chrono::steady_clock::now());
            }
            const auto compile_t0 = std::chrono::steady_clock::now();
            result = compile_fn();
            if (tls_async_compile_trace != nullptr) {
                const u64 lib_us = ElapsedUs(compile_t0, std::chrono::steady_clock::now());
                if (lib_stage == AsyncLibStage::Vs) {
                    tls_async_compile_trace->vs_lib_us += lib_us;
                } else {
                    tls_async_compile_trace->fs_lib_us += lib_us;
                }
            }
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
                                            bool is_async = false, bool is_prewarm = false,
                                            u16 const_bool_mask = 0,
                                            u16 const_bool_values = 0) {
        const u64 full_key_hash =
            ComputeVSKeyHash(config, extra, const_bool_mask, const_bool_values);
        if (id<MTLFunction> existing = FindVertexShader(full_key_hash); existing != nil) {
            return {existing, full_key_hash};
        }

        const std::string src =
            MSL::GenerateVertexShader(setup, config, extra, const_bool_mask, const_bool_values);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());
        if (tls_async_compile_trace != nullptr) {
            tls_async_compile_trace->vs_src_bytes += src.size();
        }

        id<MTLFunction> func = CompileWithSourceDedup<id<MTLFunction>>(
            vs_source_cache, inflight_vs_sources, failed_vs_sources, src_hash, is_prewarm,
            AsyncLibStage::Vs,
            [&]() -> id<MTLFunction> {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                id<MTLLibrary> lib = device.CompileShaderLibrary(
                    src, fmt::format("PicaVS_{:016X}", src_hash),
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
                id<MTLFunction> fn = lib != nil ? [lib newFunctionWithName:@"vertex_main"] : nil;
                RegisterMTL4FuncMeta(fn, lib, "vertex_main", false);
                return fn;
            });

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            auto [it, inserted] = vs_map.emplace(full_key_hash, func);
            if (!inserted) {
                func = it->second;
            }
        }

        if (save_to_disk && raw_regs != nullptr && func != nil) {
            SaveVSEntryToDisk(setup, full_key_hash, extra.load_flags, raw_regs, const_bool_mask,
                              const_bool_values);
        }

        return {func, full_key_hash};
    }

    void SaveVSEntryToDisk(const Pica::ShaderSetup& setup, u64 full_key_hash,
                           const std::array<AttribLoadFlags, 16>& load_flags,
                           const Pica::RegsInternal* raw_regs, u16 const_bool_mask,
                           u16 const_bool_values) {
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
            .const_bool_mask = const_bool_mask,
            .const_bool_values = const_bool_values,
        });
    }

    void SaveMeshEntryToDisk(const Pica::ShaderSetup& setup, u64 full_key_hash,
                             const Pica::RegsInternal* raw_regs, u16 const_bool_mask,
                             u16 const_bool_values) {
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
            .const_bool_mask = const_bool_mask,
            .const_bool_values = const_bool_values,
        });
    }

    CompiledShader GetOrCompileMeshShader(const Pica::ShaderSetup& setup,
                                          const PicaVSConfig& config, bool sanitize_mul,
                                          bool save_to_disk, const Pica::RegsInternal* raw_regs,
                                          bool is_async = false, bool is_prewarm = false,
                                          u16 const_bool_mask = 0,
                                          u16 const_bool_values = 0, u32 subdiv_level = 0) {
        const u32 eff_subdiv = std::min<u32>(subdiv_level, 3u);
        const u64 full_key_hash = ComputeMeshKeyHash(config, sanitize_mul, const_bool_mask,
                                                     const_bool_values, eff_subdiv);
        if (id<MTLFunction> existing = FindMeshShader(full_key_hash); existing != nil) {
            return {existing, full_key_hash};
        }

        const std::string src = MSL::GenerateMeshShader(
            setup, config, true, sanitize_mul, const_bool_mask, const_bool_values, eff_subdiv);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());
        if (tls_async_compile_trace != nullptr) {
            tls_async_compile_trace->vs_src_bytes += src.size();
        }

        id<MTLFunction> func = CompileWithSourceDedup<id<MTLFunction>>(
            mesh_source_cache, inflight_mesh_sources, failed_mesh_sources, src_hash, is_prewarm,
            AsyncLibStage::Vs,
            [&]() -> id<MTLFunction> {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                id<MTLLibrary> lib = device.CompileShaderLibrary(
                    src, fmt::format("PicaMesh_{:016X}", src_hash),
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
                id<MTLFunction> fn = lib != nil ? [lib newFunctionWithName:@"mesh_main"] : nil;
                RegisterMTL4FuncMeta(fn, lib, "mesh_main", false);
                return fn;
            });

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            auto [it, inserted] = mesh_map.emplace(full_key_hash, func);
            if (!inserted) {
                func = it->second;
            }
        }

        if (save_to_disk && eff_subdiv == 0u && raw_regs != nullptr && func != nil) {
            SaveMeshEntryToDisk(setup, full_key_hash, raw_regs, const_bool_mask,
                                const_bool_values);
        }

        return {func, full_key_hash};
    }

    void SaveMeshGSEntryToDisk(const Pica::ShaderSetup& vs_setup, const Pica::ShaderSetup& gs_setup,
                               u64 full_key_hash, const Pica::RegsInternal* raw_regs,
                               const MSL::MetalMeshGSConfig& config) {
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
            .const_bool_mask = config.vs_const_bool_mask,
            .const_bool_values = config.vs_const_bool_values,
            .gs_const_bool_mask = config.gs_const_bool_mask,
            .gs_const_bool_values = config.gs_const_bool_values,
        });
    }

    CompiledMeshGS GetOrCompileMeshGeometryShader(const Pica::ShaderSetup& vs_setup,
                                                  const Pica::ShaderSetup& gs_setup,
                                                  const MSL::MetalMeshGSConfig& config,
                                                  bool save_to_disk,
                                                  const Pica::RegsInternal* raw_regs,
                                                  bool is_async = false, bool is_prewarm = false,
                                                  u16 gs_live_bools = 0) {
        const u64 full_key_hash = config.Hash();
        if (const auto existing = FindMeshGeometryShader(full_key_hash);
            existing.mesh_func != nil) {
            return existing;
        }

        const std::string src = MSL::GenerateMeshGeometryShader(vs_setup, gs_setup, config);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());
        const u32 payload_bytes = MSL::MeshGSPayloadLength(config);
        if (tls_async_compile_trace != nullptr) {
            tls_async_compile_trace->vs_src_bytes += src.size();
        }
        bool log_mesh_gs = false;
        {
            std::lock_guard lock{cache_mutex};
            log_mesh_gs = logged_mesh_gs_hashes.insert(full_key_hash).second;
        }
        if (log_mesh_gs) {
            // One-shot diagnostics for the bool-mask classification. Never runs in the draw
            // hot path, only when a new MeshGS library is compiled.
            MSL::BoolMaskAnalysisDiagnostics diagnostics{};
            MSL::AnalyzeSpecializableBoolMask(
                gs_setup.GetProgramCode(), config.gs_main_offset,
                config.gs_force_b15_false != 0 ? static_cast<u16>(1u << 15) : u16{0}, 0,
                /*include_structured_if_call=*/true, &diagnostics);
            LOG_INFO(Render_Metal,
                     "Metal MeshGS compiled: vs_mask=0x{:04x} vs_val=0x{:04x} "
                     "gs_mask=0x{:04x} gs_val=0x{:04x} gs_live=0x{:04x} uses_object={} "
                     "src_bytes={} gs_pcs={} gs_unstruct={} gs_jmpu_mask=0x{:04x} "
                     "gs_ifcall_mask=0x{:04x}",
                     config.vs_const_bool_mask, config.vs_const_bool_values,
                     config.gs_const_bool_mask, config.gs_const_bool_values, gs_live_bools,
                     config.uses_object_shader != 0 ? 1u : 0u, src.size(),
                     diagnostics.reachable_pcs, diagnostics.has_unstructured ? 1u : 0u,
                     diagnostics.jmpu_mask, diagnostics.ifcall_mask);
        }

        CompiledMeshGS compiled = CompileWithSourceDedup<CompiledMeshGS>(
            mesh_gs_source_cache, inflight_mesh_gs_sources, failed_mesh_gs_sources, src_hash,
            is_prewarm, AsyncLibStage::Vs, [&]() -> CompiledMeshGS {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                CompiledMeshGS res{};
                id<MTLLibrary> lib = device.CompileShaderLibrary(
                    src, fmt::format("PicaMeshGS_{:016X}", src_hash),
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
                if (lib != nil) {
                    id<MTLFunction> mesh_fn = [lib newFunctionWithName:@"mesh_main"];
                    id<MTLFunction> obj_fn = config.uses_object_shader != 0
                                                 ? [lib newFunctionWithName:@"object_main"]
                                                 : nil;
                    if (mesh_fn != nil && (config.uses_object_shader == 0 || obj_fn != nil)) {
                        RegisterMTL4FuncMeta(mesh_fn, lib, "mesh_main", false);
                        RegisterMTL4FuncMeta(obj_fn, lib, "object_main", false);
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
            SaveMeshGSEntryToDisk(vs_setup, gs_setup, full_key_hash, raw_regs, config);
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

        const std::string src =
            MSL::GenerateFragmentShader(norm_fs_cfg, norm_blend_cfg, profile, use_fp16_shaders);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());
        if (tls_async_compile_trace != nullptr) {
            tls_async_compile_trace->fs_src_bytes += src.size();
        }

        func = CompileWithSourceDedup<id<MTLFunction>>(
            fs_source_cache, inflight_fs_sources, failed_fs_sources, src_hash, is_prewarm,
            AsyncLibStage::Fs,
            [&]() -> id<MTLFunction> {
                RecordLibraryCompileMetric(is_async, is_prewarm);
                id<MTLLibrary> lib = device.CompileShaderLibrary(
                    src, fmt::format("PicaFS_{:016X}", norm_hash),
                    Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Fast});
                id<MTLFunction> fn = lib != nil ? [lib newFunctionWithName:@"fragment_main"] : nil;
                RegisterMTL4FuncMeta(fn, lib, "fragment_main", false);
                return fn;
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
                                              &job.regs, is_async, is_prewarm,
                                              job.gs_live_bools);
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
        return job.is_mesh
                   ? GetOrCompileMeshShader(setup, job.config, accurate_mul,
                                            job.subdiv_level == 0u, &job.regs, is_async, is_prewarm,
                                            job.const_bool_mask, job.const_bool_values,
                                            job.subdiv_level)
                         .func
                   : GetOrCompileVertexShader(setup, job.config, job.extra, true, &job.regs,
                                              is_async, is_prewarm, job.const_bool_mask,
                                              job.const_bool_values)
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
                // Add/One/Zero for RGB and alpha is bit-identical to fixed-function blending
                // disabled, but keeping blendingEnabled = NO lets Apple Silicon HSR treat the
                // fragment as opaque.
                color0.blendingEnabled =
                    (info.blending.alphablend_enable != 0 &&
                     !IsNoOpAlphaBlend(info.blending,
                                       static_cast<u8>(info.blending.color_write_mask)))
                        ? YES
                        : NO;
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
        if (key.mesh_subdiv_level != 0u) {
            return;
        }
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
            const auto lookup_t0 = std::chrono::steady_clock::now();
            id<MTLRenderPipelineState> cached_pso =
                create_fn(MTLPipelineOptionFailOnBinaryArchiveMiss, &miss_error);
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->pso_us +=
                    ElapsedUs(lookup_t0, std::chrono::steady_clock::now());
            }
            if (cached_pso != nil) {
                return {cached_pso, nil};
            }
        }

        NSError* error = nil;
        id<MTLRenderPipelineState> pso = nil;
        {
            const auto gate_t0 = std::chrono::steady_clock::now();
            CompileGate::ScopedPermit permit{compile_gate, !is_prewarm};
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->gate_us +=
                    ElapsedUs(gate_t0, std::chrono::steady_clock::now());
            }
            RecordPipelineCompileMetric(is_async, is_prewarm);
            const auto pso_t0 = std::chrono::steady_clock::now();
            pso = create_fn(MTLPipelineOptionNone, &error);
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->pso_us +=
                    ElapsedUs(pso_t0, std::chrono::steady_clock::now());
            }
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

    void InitMTL4CompilerState() API_AVAILABLE(macos(26.0)) {
        MTL4PipelineDataSetSerializerDescriptor* sdesc =
            [[MTL4PipelineDataSetSerializerDescriptor alloc] init];
        sdesc.configuration = MTL4PipelineDataSetSerializerConfigurationCaptureBinaries;
        id<MTL4PipelineDataSetSerializer> ser =
            [device.GetDevice() newPipelineDataSetSerializerWithDescriptor:sdesc];
        id<MTL4Compiler> comp = device.CreateMTL4Compiler(ser);
        if (ser != nil && comp != nil) {
            std::lock_guard lock{mtl4_archive_mutex};
            mtl4_serializer = ser;
            mtl4_compiler = comp;
            mtl4_archive_dirty = false;
        }
    }

    void RegisterMTL4FuncMeta(id<MTLFunction> fn, id<MTLLibrary> lib, const char* name,
                              bool uses_fp16_fc) {
        if (fn == nil || lib == nil || name == nullptr || !device.SupportsMetal4()) {
            return;
        }
        std::lock_guard lock{mtl4_func_meta_mutex};
        mtl4_func_meta_map[(__bridge const void*)fn] = MTL4FuncMeta{
            .library = lib,
            .name = name,
            .uses_fp16_fc = uses_fp16_fc,
            .fp16_value = uses_fp16_fc ? use_fp16_shaders : false,
        };
    }

    MTL4FunctionDescriptor* MakeMTL4FuncDesc(id<MTLFunction> fn) API_AVAILABLE(macos(26.0)) {
        if (fn == nil) {
            return nil;
        }
        MTL4FuncMeta meta{};
        {
            std::lock_guard lock{mtl4_func_meta_mutex};
            const auto it = mtl4_func_meta_map.find((__bridge const void*)fn);
            if (it == mtl4_func_meta_map.end()) {
                return nil;
            }
            meta = it->second;
        }
        MTL4LibraryFunctionDescriptor* base = [[MTL4LibraryFunctionDescriptor alloc] init];
        base.library = meta.library;
        base.name = [NSString stringWithUTF8String:meta.name.c_str()];
        if (!meta.uses_fp16_fc) {
            return base;
        }
        MTL4SpecializedFunctionDescriptor* spec = [[MTL4SpecializedFunctionDescriptor alloc] init];
        spec.functionDescriptor = base;
        MTLFunctionConstantValues* values = [[MTLFunctionConstantValues alloc] init];
        const bool fp16 = meta.fp16_value;
        [values setConstantValue:&fp16 type:MTLDataTypeBool atIndex:0];
        spec.constantValues = values;
        return spec;
    }

    void ConfigureMTL4ColorAttachment(MTL4RenderPipelineDescriptor* desc, const PipelineInfo& info)
        const API_AVAILABLE(macos(26.0)) {
        desc.rasterSampleCount = std::max<NSUInteger>(info.attachments.sample_count, 1u);
        if (!info.attachments.shadow_rendering && info.attachments.color_pixel_format != 0) {
            MTL4RenderPipelineColorAttachmentDescriptor* c0 = desc.colorAttachments[0];
            c0.pixelFormat = static_cast<MTLPixelFormat>(info.attachments.color_pixel_format);
            c0.writeMask = MTLColorWriteMaskNone;
            const u32 mask = info.blending.color_write_mask;
            if (mask & 0x1) c0.writeMask |= MTLColorWriteMaskRed;
            if (mask & 0x2) c0.writeMask |= MTLColorWriteMaskGreen;
            if (mask & 0x4) c0.writeMask |= MTLColorWriteMaskBlue;
            if (mask & 0x8) c0.writeMask |= MTLColorWriteMaskAlpha;
            if (info.blending.shader_blend_or_logic_op) {
                c0.blendingState = MTL4BlendStateDisabled;
            } else {
                const bool blend_on =
                    (info.blending.alphablend_enable != 0 &&
                     !IsNoOpAlphaBlend(info.blending,
                                       static_cast<u8>(info.blending.color_write_mask)));
                c0.blendingState = blend_on ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
                c0.rgbBlendOperation = PicaToMTL::BlendEquation(info.blending.color_blend_eq);
                c0.alphaBlendOperation = PicaToMTL::BlendEquation(info.blending.alpha_blend_eq);
                c0.sourceRGBBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.src_color_blend_factor);
                c0.destinationRGBBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.dst_color_blend_factor);
                c0.sourceAlphaBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.src_alpha_blend_factor);
                c0.destinationAlphaBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.dst_alpha_blend_factor);
            }
        } else {
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatInvalid;
        }
    }

    void ConfigureMTL4MeshColorAttachment(MTL4MeshRenderPipelineDescriptor* desc,
                                          const PipelineInfo& info) const
        API_AVAILABLE(macos(26.0)) {
        desc.rasterSampleCount = std::max<NSUInteger>(info.attachments.sample_count, 1u);
        if (!info.attachments.shadow_rendering && info.attachments.color_pixel_format != 0) {
            MTL4RenderPipelineColorAttachmentDescriptor* c0 = desc.colorAttachments[0];
            c0.pixelFormat = static_cast<MTLPixelFormat>(info.attachments.color_pixel_format);
            c0.writeMask = MTLColorWriteMaskNone;
            const u32 mask = info.blending.color_write_mask;
            if (mask & 0x1) c0.writeMask |= MTLColorWriteMaskRed;
            if (mask & 0x2) c0.writeMask |= MTLColorWriteMaskGreen;
            if (mask & 0x4) c0.writeMask |= MTLColorWriteMaskBlue;
            if (mask & 0x8) c0.writeMask |= MTLColorWriteMaskAlpha;
            if (info.blending.shader_blend_or_logic_op) {
                c0.blendingState = MTL4BlendStateDisabled;
            } else {
                const bool blend_on =
                    (info.blending.alphablend_enable != 0 &&
                     !IsNoOpAlphaBlend(info.blending,
                                       static_cast<u8>(info.blending.color_write_mask)));
                c0.blendingState = blend_on ? MTL4BlendStateEnabled : MTL4BlendStateDisabled;
                c0.rgbBlendOperation = PicaToMTL::BlendEquation(info.blending.color_blend_eq);
                c0.alphaBlendOperation = PicaToMTL::BlendEquation(info.blending.alpha_blend_eq);
                c0.sourceRGBBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.src_color_blend_factor);
                c0.destinationRGBBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.dst_color_blend_factor);
                c0.sourceAlphaBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.src_alpha_blend_factor);
                c0.destinationAlphaBlendFactor =
                    PicaToMTL::BlendFactor(info.blending.dst_alpha_blend_factor);
            }
        } else {
            desc.colorAttachments[0].pixelFormat = MTLPixelFormatInvalid;
        }
    }

    BuiltPipeline TryBuildMTL4Pipeline(MTL4PipelineDescriptor* desc4, bool record_in_archive,
                                       bool is_async, bool is_prewarm, const char* kind_label)
        API_AVAILABLE(macos(26.0)) {
        id<MTL4Compiler> comp = nil;
        NSArray<id<MTL4Archive>>* archs = nil;
        {
            std::lock_guard lock{mtl4_archive_mutex};
            comp = mtl4_compiler;
            archs = mtl4_archives;
        }
        if (comp == nil) {
            return {};
        }

        if (archs != nil && archs.count > 0) {
            const auto lookup_t0 = std::chrono::steady_clock::now();
            for (id<MTL4Archive> arch in archs) {
                NSError* miss_err = nil;
                id<MTLRenderPipelineState> hit =
                    [arch newRenderPipelineStateWithDescriptor:desc4 error:&miss_err];
                if (hit != nil) {
                    if (tls_async_compile_trace != nullptr) {
                        tls_async_compile_trace->pso_us +=
                            ElapsedUs(lookup_t0, std::chrono::steady_clock::now());
                    }
                    return {hit, nil};
                }
            }
        }

        MTL4CompilerTaskOptions* task_opts = [[MTL4CompilerTaskOptions alloc] init];
        if (archs != nil && archs.count > 0) {
            task_opts.lookupArchives = archs;
        }

        NSError* err = nil;
        id<MTLRenderPipelineState> pso = nil;
        {
            const auto gate_t0 = std::chrono::steady_clock::now();
            CompileGate::ScopedPermit permit{compile_gate, !is_prewarm};
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->gate_us +=
                    ElapsedUs(gate_t0, std::chrono::steady_clock::now());
            }
            RecordPipelineCompileMetric(is_async, is_prewarm);
            const auto pso_t0 = std::chrono::steady_clock::now();
            pso = [comp newRenderPipelineStateWithDescriptor:desc4
                                         compilerTaskOptions:task_opts
                                                       error:&err];
            if (tls_async_compile_trace != nullptr) {
                tls_async_compile_trace->pso_us +=
                    ElapsedUs(pso_t0, std::chrono::steady_clock::now());
            }
        }
        if (pso == nil) {
            LOG_WARNING(Render_Metal, "MTL4Compiler {} pipeline creation failed: {}", kind_label,
                        err ? [[err localizedDescription] UTF8String] : "unknown");
            return {};
        }
        if (record_in_archive && disk_cache.IsUsable()) {
            std::lock_guard lock{mtl4_archive_mutex};
            mtl4_archive_dirty = true;
            archive_record_successes.fetch_add(1, std::memory_order_relaxed);
            archive_generation.fetch_add(1, std::memory_order_relaxed);
        }
        return {pso, nil};
    }

    BuiltPipeline BuildRenderPipeline(const PipelineInfo& info, id<MTLFunction> vs_func,
                                      id<MTLFunction> fs_func, bool record_in_archive = true,
                                      bool is_async = false, bool is_prewarm = false) {
        if (@available(macOS 26.0, *)) {
            if (device.SupportsMetal4()) {
                MTL4FunctionDescriptor* vs4 = MakeMTL4FuncDesc(vs_func);
                MTL4FunctionDescriptor* fs4 =
                    fs_func != nil ? MakeMTL4FuncDesc(fs_func) : nil;
                if (vs4 != nil && (fs_func == nil || fs4 != nil)) {
                    MTL4RenderPipelineDescriptor* desc4 =
                        [[MTL4RenderPipelineDescriptor alloc] init];
                    desc4.label = @"AzaharPicaPipeline4";
                    desc4.vertexFunctionDescriptor = vs4;
                    desc4.fragmentFunctionDescriptor = fs4;
                    if (info.is_hw_vs) {
                        desc4.vertexDescriptor = BuildVertexDescriptor(info.vertex_layout);
                    }
                    ConfigureMTL4ColorAttachment(desc4, info);
                    BuiltPipeline built4 = TryBuildMTL4Pipeline(
                        desc4, record_in_archive, is_async, is_prewarm, "render");
                    if (built4.pso != nil) {
                        return built4;
                    }
                }
            }
        }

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
        if (@available(macOS 26.0, *)) {
            if (device.SupportsMetal4()) {
                MTL4FunctionDescriptor* mesh4 = MakeMTL4FuncDesc(mesh_func);
                MTL4FunctionDescriptor* obj4 =
                    object_func != nil ? MakeMTL4FuncDesc(object_func) : nil;
                MTL4FunctionDescriptor* fs4 =
                    fs_func != nil ? MakeMTL4FuncDesc(fs_func) : nil;
                if (mesh4 != nil && (object_func == nil || obj4 != nil) &&
                    (fs_func == nil || fs4 != nil)) {
                    MTL4MeshRenderPipelineDescriptor* desc4 =
                        [[MTL4MeshRenderPipelineDescriptor alloc] init];
                    desc4.label = @"AzaharPicaMeshPipeline4";
                    desc4.objectFunctionDescriptor = obj4;
                    desc4.meshFunctionDescriptor = mesh4;
                    desc4.fragmentFunctionDescriptor = fs4;
                    desc4.payloadMemoryLength =
                        info.mesh_gs_uses_object ? info.mesh_gs_payload_bytes : 0u;
                    if (object_func != nil) {
                        desc4.maxTotalThreadgroupsPerMeshGrid = 32;
                    }
                    ConfigureMTL4MeshColorAttachment(desc4, info);
                    BuiltPipeline built4 = TryBuildMTL4Pipeline(
                        desc4, record_in_archive, is_async, is_prewarm, "mesh render");
                    if (built4.pso != nil) {
                        return built4;
                    }
                }
            }
        }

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
        if (@available(macOS 26.0, *)) {
            std::lock_guard lock{mtl4_archive_mutex};
            mtl4_archives = @[];
            mtl4_session_shard_index = 0;
            mtl4_archive_dirty = false;
        }
        archive_loaded_from_disk.store(false, std::memory_order_relaxed);
    }

    bool OpenBinaryArchive() {
        ClearBinaryArchiveState();
        if (!disk_cache.IsUsable() || !disk_cache.ShouldLoadBinaryArchive()) {
            return false;
        }

        if (@available(macOS 26.0, *)) {
            if (device.SupportsMetal4()) {
                InitMTL4CompilerState();
                const auto inv4 = disk_cache.DiscoverMTL4ArchiveShards();
                NSMutableArray<id<MTL4Archive>>* loaded4 = [[NSMutableArray alloc] init];
                for (const auto& path : inv4.files) {
                    NSURL* url =
                        [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
                    id<MTL4Archive> arch = device.LoadMTL4Archive(url);
                    if (arch != nil) {
                        [loaded4 addObject:arch];
                    }
                }
                {
                    std::lock_guard lock{mtl4_archive_mutex};
                    mtl4_archives = [loaded4 copy];
                    mtl4_session_shard_index = inv4.next_render_shard;
                    mtl4_archive_dirty = false;
                }
                const bool has_loaded4 = loaded4.count > 0;
                archive_loaded_from_disk.store(has_loaded4, std::memory_order_relaxed);
                return has_loaded4;
            }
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
        if (@available(macOS 26.0, *)) {
            if (device.SupportsMetal4()) {
                id<MTL4PipelineDataSetSerializer> ser = nil;
                u32 shard_idx = 0;
                {
                    std::lock_guard lock{mtl4_archive_mutex};
                    if (!mtl4_archive_dirty || mtl4_serializer == nil) {
                        return;
                    }
                    ser = mtl4_serializer;
                    shard_idx = mtl4_session_shard_index;
                }
                std::error_code ec;
                const auto archive_path = disk_cache.GetMTL4ArchiveShardPath(shard_idx);
                std::filesystem::create_directories(archive_path.parent_path(), ec);
                auto tmp_path = archive_path;
                tmp_path.replace_extension(".tmp.mtl4archive");
                NSURL* url =
                    [NSURL fileURLWithPath:[NSString stringWithUTF8String:tmp_path.c_str()]];
                NSError* error = nil;
                if (![ser serializeAsArchiveAndFlushToURL:url error:&error]) {
                    const char* err_cstr =
                        error ? [[error localizedDescription] UTF8String] : "unknown";
                    archive_save_failures.fetch_add(1, std::memory_order_relaxed);
                    RecordArchiveDiagnostic(fmt::format("mtl4_serialize: {}", err_cstr));
                    LOG_WARNING(Render_Metal, "Failed to serialize MTL4Archive ({}): {}",
                                archive_path.filename().string(), err_cstr);
                    std::filesystem::remove(tmp_path, ec);
                    return;
                }
                std::filesystem::rename(tmp_path, archive_path, ec);
                if (ec) {
                    archive_save_failures.fetch_add(1, std::memory_order_relaxed);
                    RecordArchiveDiagnostic(fmt::format("mtl4_rename: {}", ec.message()));
                    LOG_WARNING(Render_Metal, "Failed to replace MTL4Archive ({}): {}",
                                archive_path.string(), ec.message());
                    std::filesystem::remove(tmp_path, ec);
                    return;
                }
                archive_save_successes.fetch_add(1, std::memory_order_relaxed);
                // serializeAsArchiveAndFlushToURL: drains the serializer buffer, so seal the
                // freshly written immutable shard into mtl4_archives and advance to the next index.
                NSURL* final_url =
                    [NSURL fileURLWithPath:[NSString stringWithUTF8String:archive_path.c_str()]];
                id<MTL4Archive> sealed = device.LoadMTL4Archive(final_url);
                {
                    std::lock_guard lock{mtl4_archive_mutex};
                    if (sealed != nil) {
                        mtl4_archives = [mtl4_archives arrayByAddingObject:sealed];
                    }
                    ++mtl4_session_shard_index;
                    mtl4_archive_dirty = false;
                }
                flushed_generation.store(archive_generation.load(std::memory_order_acquire),
                                         std::memory_order_release);
                return;
            }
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
            .mesh_subdiv_level = info.is_mesh_shader ? info.mesh_subdiv_level : u8{0},
        };
    }

    static BridgePipelineKey MakeBridgeKey(const PipelineInfo& info, u64 vs_hash,
                                           const Pica::RegsInternal& regs) {
        const bool is_cube =
            regs.texturing.texture0.type == Pica::TexturingRegs::TextureConfig::TextureCube;
        const bool is_shadow = info.attachments.shadow_rendering != 0;
        const bool use_hw_depth = !is_shadow && MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
        const u8 uber_fast_mode = ComputeUberFastMode(regs, info);
        const bool has_color = !is_shadow && info.attachments.color_pixel_format != 0;
        const auto& ab = regs.framebuffer.output_merger.alpha_blending;
        // Generic fixed-function blending on the bridge path: the opaque fast entrypoint has
        // no framebuffer fetch, so every PICA blend state representable by Metal's hardware
        // blend units is a valid candidate. States that need shader emulation (LogicOp or
        // weighted Min/Max) stay on the FB-fetch fast_blend path below.
        const bool use_hw_blend =
            (uber_fast_mode == 1u || uber_fast_mode == 3u) && has_color &&
            !ExtractMetalBlendConfig(regs).NeedsShaderBlendOrLogicOp();
        const u8 color_write_mask =
            (use_hw_blend || uber_fast_mode == 2u || uber_fast_mode == 3u)
                ? static_cast<u8>(info.blending.color_write_mask & 0xFu)
                : u8{0xF};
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
            .uber_fast_mode = uber_fast_mode,
            .color_write_mask = color_write_mask,
            .use_hw_blend = static_cast<u8>(use_hw_blend ? 1u : 0u),
            .blend_rgb_eq = use_hw_blend ? static_cast<u8>(ab.blend_equation_rgb.Value()) : u8{0},
            .blend_rgb_src =
                use_hw_blend ? static_cast<u8>(ab.factor_source_rgb.Value()) : u8{0},
            .blend_rgb_dst =
                use_hw_blend ? static_cast<u8>(ab.factor_dest_rgb.Value()) : u8{0},
            .blend_a_eq = use_hw_blend ? static_cast<u8>(ab.blend_equation_a.Value()) : u8{0},
            .blend_a_src = use_hw_blend ? static_cast<u8>(ab.factor_source_a.Value()) : u8{0},
            .blend_a_dst = use_hw_blend ? static_cast<u8>(ab.factor_dest_a.Value()) : u8{0},
            .mesh_gs_payload_bytes = info.mesh_gs_uses_object ? info.mesh_gs_payload_bytes : 0u,
            .mesh_subdiv_level = info.is_mesh_shader ? info.mesh_subdiv_level : u8{0},
        };
    }

    id<MTLRenderPipelineState> TryGetOrQueueAsyncBridgePipeline(const BridgePipelineKey& bkey,
                                                                const PipelineInfo& info,
                                                                id<MTLFunction> vs_func,
                                                                id<MTLFunction> obj_func,
                                                                bool allow_queue = true) {
        if (vs_func == nil || (bkey.mesh_gs_uses_object != 0 && obj_func == nil)) {
            return nil;
        }
        if (bkey.shadow_rendering != 0 &&
            (!device.SupportsRasterOrderGroups() || bkey.sample_count > 1)) {
            return nil;
        }

        // Hardware-blended bridge draws must use the opaque fast entrypoints: mode 1 usually
        // selects the FB-fetch fast_blend variants, so remap it to the opaque (mode 2) selector
        // for this key. Mode 3 already selects opaque entrypoints.
        const u8 fragment_fast_mode =
            bkey.use_hw_blend != 0 && bkey.uber_fast_mode == 1 ? u8{2} : bkey.uber_fast_mode;
        const UberPipelineKey uber_key{
            .color_pixel_format = bkey.color_pixel_format,
            .depth_pixel_format = bkey.depth_pixel_format,
            .sample_count = bkey.sample_count,
            .is_cube = bkey.is_cube,
            .shadow_rendering = bkey.shadow_rendering,
            .use_hw_depth = bkey.use_hw_depth,
            .uber_fast_mode = fragment_fast_mode,
            .color_write_mask = bkey.color_write_mask,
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
            if (!allow_queue || failed_bridge_pipelines.contains(bkey)) {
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
            binfo.blending.color_write_mask =
                (bkey.color_pixel_format != 0) ? bkey.color_write_mask : 0u;
            if (bkey.use_hw_blend != 0) {
                binfo.blending.alphablend_enable = 1;
                binfo.blending.shader_blend_or_logic_op = 0;
                binfo.blending.logic_op = Pica::FramebufferRegs::LogicOp::Copy;
                binfo.blending.color_blend_eq =
                    static_cast<Pica::FramebufferRegs::BlendEquation>(bkey.blend_rgb_eq);
                binfo.blending.alpha_blend_eq =
                    static_cast<Pica::FramebufferRegs::BlendEquation>(bkey.blend_a_eq);
                binfo.blending.src_color_blend_factor =
                    static_cast<Pica::FramebufferRegs::BlendFactor>(bkey.blend_rgb_src);
                binfo.blending.dst_color_blend_factor =
                    static_cast<Pica::FramebufferRegs::BlendFactor>(bkey.blend_rgb_dst);
                binfo.blending.src_alpha_blend_factor =
                    static_cast<Pica::FramebufferRegs::BlendFactor>(bkey.blend_a_src);
                binfo.blending.dst_alpha_blend_factor =
                    static_cast<Pica::FramebufferRegs::BlendFactor>(bkey.blend_a_dst);
            } else if (bkey.uber_fast_mode == 3) {
                binfo.blending.alphablend_enable = 1;
                binfo.blending.shader_blend_or_logic_op = 0;
                binfo.blending.color_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
                binfo.blending.alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
                binfo.blending.src_color_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::SourceAlpha;
                binfo.blending.dst_color_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::OneMinusSourceAlpha;
                binfo.blending.src_alpha_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::SourceAlpha;
                binfo.blending.dst_alpha_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::OneMinusSourceAlpha;
            } else {
                binfo.blending.alphablend_enable = 0;
                binfo.blending.shader_blend_or_logic_op = 1;
            }
        }

        Impl* impl_ptr = this;
        const auto enqueued_at = std::chrono::steady_clock::now();
        QueueCompileWork(CompilePriority::Bridge, [impl_ptr, bkey, binfo, vs_func, obj_func,
                                                   fs_func, enqueued_at]() {
            if (impl_ptr->shutting_down.load(std::memory_order_acquire)) {
                return;
            }
            const auto worker_started_at = std::chrono::steady_clock::now();
            AsyncCompileTrace trace{};
            const ScopedAsyncCompileTrace trace_scope{&trace};
            @autoreleasepool {
                BuiltPipeline built =
                    bkey.is_mesh_shader != 0
                        ? impl_ptr->BuildMeshPipeline(binfo, vs_func, obj_func, fs_func,
                                                      /*record_in_archive=*/false,
                                                      /*is_async=*/true, /*is_prewarm=*/false)
                        : impl_ptr->BuildRenderPipeline(binfo, vs_func, fs_func,
                                                        /*record_in_archive=*/false,
                                                        /*is_async=*/true, /*is_prewarm=*/false);
                {
                    std::unique_lock lock{impl_ptr->cache_mutex};
                    if (built.pso != nil) {
                        impl_ptr->hw_uber_bridge_cache.emplace(bkey, built.pso);
                        impl_ptr->failed_bridge_pipelines.erase(bkey);
                    } else {
                        impl_ptr->failed_bridge_pipelines.insert(bkey);
                    }
                    impl_ptr->pending_bridge_pipelines.erase(bkey);
                }
                if (built.pso != nil) {
                    impl_ptr->RecordAsyncCompileSample(AsyncCompileSample{
                        .kind = AsyncCompileKind::Bridge,
                        .vs_src_bytes = trace.vs_src_bytes,
                        .fs_src_bytes = trace.fs_src_bytes,
                        .queue_us = ElapsedUs(enqueued_at, worker_started_at),
                        .gate_us = trace.gate_us,
                        .vs_lib_us = trace.vs_lib_us,
                        .fs_lib_us = trace.fs_lib_us,
                        .pso_us = trace.pso_us,
                        .total_us = ElapsedUs(enqueued_at, std::chrono::steady_clock::now()),
                    });
                }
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

        const auto enqueued_at = std::chrono::steady_clock::now();
        const CompilePriority priority =
            info.is_mesh_gs ? CompilePriority::MeshGS : CompilePriority::Specialized;
        const AsyncCompileKind kind = info.is_mesh_gs
                                          ? AsyncCompileKind::MeshGs
                                          : (info.is_mesh_shader ? AsyncCompileKind::MeshVs
                                                                 : AsyncCompileKind::HwVs);
        Impl* impl_ptr = this;
        QueueCompileWork(priority, [impl_ptr, info, key, vs_func, obj_func, fs_func,
                                    vs_job = std::move(vs_job), fs_job = std::move(fs_job),
                                    enqueued_at, kind]() {
            if (impl_ptr->shutting_down.load(std::memory_order_acquire)) {
                return;
            }
            const auto worker_started_at = std::chrono::steady_clock::now();
            AsyncCompileTrace trace{};
            const ScopedAsyncCompileTrace trace_scope{&trace};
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
                    const auto finished_at = std::chrono::steady_clock::now();
                    const u64 elapsed_us = ElapsedUs(enqueued_at, finished_at);
                    if (info.is_mesh_gs) {
                        impl_ptr->metrics.mesh_gs_compile_total_us.fetch_add(
                            elapsed_us, std::memory_order_relaxed);
                        impl_ptr->metrics.mesh_gs_compile_count.fetch_add(
                            1, std::memory_order_relaxed);
                    } else {
                        impl_ptr->metrics.spec_compile_total_us.fetch_add(
                            elapsed_us, std::memory_order_relaxed);
                        impl_ptr->metrics.spec_compile_count.fetch_add(
                            1, std::memory_order_relaxed);
                    }
                    impl_ptr->RecordAsyncCompileSample(AsyncCompileSample{
                        .kind = kind,
                        .vs_src_bytes = trace.vs_src_bytes,
                        .fs_src_bytes = trace.fs_src_bytes,
                        .queue_us = ElapsedUs(enqueued_at, worker_started_at),
                        .gate_us = trace.gate_us,
                        .vs_lib_us = trace.vs_lib_us,
                        .fs_lib_us = trace.fs_lib_us,
                        .pso_us = trace.pso_us,
                        .total_us = elapsed_us,
                    });
                    if (info.mesh_subdiv_level == 0u) {
                        impl_ptr->QueueRecordPipelineInArchive(built.desc_copy, info.is_mesh_shader);
                    }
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
        if (key.uber_fast_mode != 0 && has_color && key.is_cube == 0) {
            // Mode 1 is the FB-fetch software blend; mode 3 reuses the opaque entrypoints with
            // fixed-function hardware blending.
            const bool fb_blend = key.uber_fast_mode == 1;
            if (write_frag_depth) {
                return fb_blend ? uber_fs_2d_fast_blend_color_depth
                                : uber_fs_2d_fast_opaque_color_depth;
            }
            if (has_depth) {
                return fb_blend ? uber_fs_2d_fast_blend_hwdepth : uber_fs_2d_fast_opaque_hwdepth;
            }
            return fb_blend ? uber_fs_2d_fast_blend_color : uber_fs_2d_fast_opaque_color;
        }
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
            // Hardware blending stays OFF for the full and FB-fetch fast variants because
            // PicaUberFS evaluates blending, LogicOp, and partial color_write_mask via
            // framebuffer fetch. uber_fast_mode == 3 uses the opaque fast entrypoints with
            // fixed-function blending for the common Add/SrcAlpha/OneMinusSrcAlpha state.
            uinfo.blending.color_write_mask =
                (key.color_pixel_format != 0) ? key.color_write_mask : 0u;
            if (key.uber_fast_mode == 3) {
                uinfo.blending.alphablend_enable = 1;
                uinfo.blending.shader_blend_or_logic_op = 0;
                uinfo.blending.color_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
                uinfo.blending.alpha_blend_eq = Pica::FramebufferRegs::BlendEquation::Add;
                uinfo.blending.src_color_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::SourceAlpha;
                uinfo.blending.dst_color_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::OneMinusSourceAlpha;
                uinfo.blending.src_alpha_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::SourceAlpha;
                uinfo.blending.dst_alpha_blend_factor =
                    Pica::FramebufferRegs::BlendFactor::OneMinusSourceAlpha;
            } else {
                uinfo.blending.alphablend_enable = 0;
                uinfo.blending.shader_blend_or_logic_op = 1;
            }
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

    id<MTLFunction> GetOrCompileUberMeshSubdivFunc(u32 subdiv_level) {
        if (subdiv_level == 0u || subdiv_level > 3u || !device.SupportsMeshShaders()) {
            return nil;
        }
        const u32 idx = subdiv_level - 1u;
        {
            std::lock_guard lock{uber_subdiv_mutex};
            if (uber_mesh_subdiv_funcs[idx] != nil) {
                return uber_mesh_subdiv_funcs[idx];
            }
        }
        const std::string src = MSL::GenerateUberMeshShader(true, subdiv_level);
        id<MTLLibrary> lib = device.CompileShaderLibrary(
            src, fmt::format("PicaUberMeshSubdivL{}", subdiv_level),
            Device::ShaderCompileOptions{.math_mode = Device::ShaderMathMode::Relaxed});
        id<MTLFunction> fn = lib != nil ? [lib newFunctionWithName:@"mesh_main"] : nil;
        if (fn != nil) {
            RegisterMTL4FuncMeta(fn, lib, "mesh_main", false);
        }
        std::lock_guard lock{uber_subdiv_mutex};
        if (uber_mesh_subdiv_funcs[idx] == nil) {
            uber_mesh_subdiv_libs[idx] = lib;
            uber_mesh_subdiv_funcs[idx] = fn;
        }
        return uber_mesh_subdiv_funcs[idx];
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
            id<MTLFunction> mesh_fn =
                (key.mesh_subdiv_level > 0u)
                    ? GetOrCompileUberMeshSubdivFunc(key.mesh_subdiv_level)
                    : uber_mesh_vs_func;
            if (mesh_fn == nil) {
                return nil;
            }
            MTLMeshRenderPipelineDescriptor* desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
            desc.label = (key.shadow_rendering != 0) ? @"AzaharPicaUberMeshShadowPipeline"
                                                     : @"AzaharPicaUberMeshPipeline";
            desc.meshFunction = mesh_fn;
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
                                                       bool use_hw_depth, bool supports_rog,
                                                       u8 uber_fast_mode = 0) noexcept {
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
            .uber_fast_mode = uber_fast_mode,
            .color_write_mask =
                (uber_fast_mode == 2u || uber_fast_mode == 3u)
                    ? static_cast<u8>(info.blending.color_write_mask & 0xFu)
                    : u8{0xF},
            .mesh_subdiv_level =
                info.is_mesh_shader ? std::min<u8>(info.mesh_subdiv_level, 3u) : u8{0},
        };
    }

    u8 ClampUberSampleCount(u8 requested) const noexcept {
        u8 clamped = std::max<u8>(requested, 1u);
        while (clamped > 1u && !device.SupportsSampleCount(clamped)) {
            clamped >>= 1;
        }
        return clamped;
    }

    struct PrewarmTaskSpec {
        enum class Kind : u8 {
            FS = 0,
            UberVS = 1,
            UberMeshVS = 2,
        };
        Kind kind{};
        UberPipelineKey key{};
    };

    static bool IsCoreUberCombination(u32 cfmt, u32 dfmt) noexcept {
        const bool core_color =
            (cfmt == static_cast<u32>(MTLPixelFormatInvalid)) ||
            (cfmt == static_cast<u32>(MTLPixelFormatRGBA8Unorm));
        const bool core_depth =
            (dfmt == static_cast<u32>(MTLPixelFormatInvalid)) ||
            (dfmt == static_cast<u32>(MTLPixelFormatDepth32Float)) ||
            (dfmt == static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8));
        return core_color && core_depth;
    }

    void CollectUberPrewarmTasksForSampleCount(u8 sample_count, bool include_core,
                                               bool include_non_core,
                                               std::vector<PrewarmTaskSpec>& out_tasks) const {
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
            if (cfmt != 0 && cfmt != static_cast<u32>(MTLPixelFormatRGBA8Unorm)) {
                // Stage-2 background prewarm stays on the RGBA8 color family: 16-bit color
                // formats (B5G6R5/A1BGR5/ABGR4) are compiled on demand instead.
                continue;
            }
            for (const u32 dfmt : depth_fmts) {
                if (cfmt == 0 && dfmt == 0) {
                    continue;
                }
                const bool is_core = IsCoreUberCombination(cfmt, dfmt);
                if (is_core ? !include_core : !include_non_core) {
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
                    out_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::FS, key});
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
                const bool is_core = IsCoreUberCombination(cfmt, dfmt);
                if (is_core ? !include_core : !include_non_core) {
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
                    if (uber_vs_func != nil) {
                        out_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::UberVS, key});
                    }
                    if (uber_mesh_vs_func != nil) {
                        out_tasks.push_back(
                            PrewarmTaskSpec{PrewarmTaskSpec::Kind::UberMeshVS, key});
                    }
                }
            }
        }
    }

    void CollectUberFastPrewarmTasksForSampleCount(u8 sample_count, bool include_core,
                                                   bool include_non_core,
                                                   std::vector<PrewarmTaskSpec>& out_tasks) const {
        constexpr u32 rgba8 = static_cast<u32>(MTLPixelFormatRGBA8Unorm);
        constexpr u32 invalid = static_cast<u32>(MTLPixelFormatInvalid);
        constexpr u32 d32s8 = static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8);
        constexpr u32 d32 = static_cast<u32>(MTLPixelFormatDepth32Float);
        const auto add = [&](u32 dfmt, bool use_hw_depth, u8 fast_mode,
                             u8 write_mask = 0xFu) {
            const UberPipelineKey key{
                .color_pixel_format = rgba8,
                .depth_pixel_format = dfmt,
                .sample_count = sample_count,
                .is_cube = 0,
                .shadow_rendering = 0,
                .use_hw_depth = use_hw_depth ? u8{1} : u8{0},
                .uber_fast_mode = fast_mode,
                .color_write_mask = write_mask,
            };
            out_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::FS, key});
            if (uber_vs_func != nil) {
                out_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::UberVS, key});
            }
            if (uber_mesh_vs_func != nil) {
                out_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::UberMeshVS, key});
            }
        };
        if (include_core) {
            // Keep the synchronous core prewarm lean but cover both write masks for the
            // main 3D format pair (RGBA8Unorm + hardware depth): FB blend, opaque (mode 2)
            // and hardware blend (mode 3) with and without alpha writes. Mode 2/3 keys are
            // per-write-mask; leaving 0x7 to the background queue causes synchronous
            // uber_ondemand builds as soon as the first RGB-only draw arrives.
            add(d32s8, true, 1);
            add(d32s8, true, 2);
            add(d32s8, true, 2, 0x7);
            add(d32s8, true, 3);
            add(d32s8, true, 3, 0x7);
        }
        if (include_non_core) {
            // Stage-2 background prewarm stays deliberately lean and RGBA8Unorm-only.
            // Cover all three fast modes for the no-depth path and the two main depth
            // formats; D16 and the remaining depth combinations compile on demand instead
            // of competing with emulation for P-cores.
            for (const u8 mode : {u8{1}, u8{2}, u8{3}}) {
                add(invalid, false, mode);
                add(d32s8, false, mode);
                add(d32, true, mode);
            }
            // Mirror the 0x7 write-mask variants for the remaining mode 2/3 slots. The
            // synchronous core prewarm already owns all (RGBA8Unorm, D32S8, hw_depth) fast
            // modes for both 0xF and 0x7, so no duplicates are queued here.
            for (const u8 mode : {u8{2}, u8{3}}) {
                add(invalid, false, mode, 0x7);
                add(d32s8, false, mode, 0x7);
                add(d32, true, mode, 0x7);
            }
        }
    }

    void BuildAndCacheUberPSO(const PrewarmTaskSpec& spec, bool count_bg_metric) {
        if (shutting_down.load(std::memory_order_acquire)) {
            return;
        }
        auto& map = (spec.kind == PrewarmTaskSpec::Kind::FS)
                        ? uber_pipeline_cache
                        : ((spec.kind == PrewarmTaskSpec::Kind::UberMeshVS)
                               ? uber_mesh_vs_pipeline_cache
                               : uber_vs_pipeline_cache);
        {
            std::shared_lock lock{cache_mutex};
            if (map.contains(spec.key)) {
                return;
            }
        }

        const auto build_pipeline = [this, &spec]() -> id<MTLRenderPipelineState> {
            id<MTLRenderPipelineState> built = nil;
            @autoreleasepool {
                if (spec.kind == PrewarmTaskSpec::Kind::FS) {
                    built = BuildUberRenderPipeline(spec.key);
                } else {
                    built = BuildUberVSRenderPipeline(
                        spec.key, spec.kind == PrewarmTaskSpec::Kind::UberMeshVS);
                }
            }
            return built;
        };

        id<MTLRenderPipelineState> pso = nil;
        if (count_bg_metric) {
            // BackgroundPrewarm goes through the same gate as every other compile, but with a
            // reserved background share so foreground MeshGS/MeshVS work is never blocked.
            CompileGate::ScopedBackgroundPermit permit{compile_gate};
            pso = build_pipeline();
        } else {
            // Synchronous core prewarm (and sample-count prewarm) is still gated so it cannot
            // overlap more than `limit` MTL compiler jobs either.
            CompileGate::ScopedPermit permit{compile_gate, false};
            pso = build_pipeline();
        }
        if (pso == nil || shutting_down.load(std::memory_order_acquire)) {
            return;
        }
        bool inserted_new = false;
        {
            std::unique_lock lock{cache_mutex};
            inserted_new = map.emplace(spec.key, pso).second;
        }
        if (count_bg_metric && inserted_new) {
            metrics.bg_prewarm_completed.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void RunParallelUberPrewarmSync(const std::vector<PrewarmTaskSpec>& tasks) {
        if (tasks.empty()) {
            return;
        }
        std::mutex done_mutex;
        std::condition_variable done_cv;
        std::size_t remaining = tasks.size();
        Impl* impl_ptr = this;
        for (const PrewarmTaskSpec& spec : tasks) {
            QueueCompileWork(CompilePriority::Specialized,
                             [impl_ptr, spec, &done_mutex, &done_cv, &remaining]() {
                                 impl_ptr->BuildAndCacheUberPSO(spec, false);
                                 std::lock_guard lock{done_mutex};
                                 if (--remaining == 0) {
                                     done_cv.notify_one();
                                 }
                             });
        }
        std::unique_lock lock{done_mutex};
        done_cv.wait(lock, [&remaining] { return remaining == 0; });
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

        std::vector<PrewarmTaskSpec> tasks;
        CollectUberPrewarmTasksForSampleCount(sample_count, true, true, tasks);
        CollectUberFastPrewarmTasksForSampleCount(sample_count, true, true, tasks);
        RunParallelUberPrewarmSync(tasks);

        std::unique_lock lock{cache_mutex};
        prewarmed_uber_sample_counts.insert(sample_count);
    }

    void PrewarmUberPipelines(double uber_libs_ms) {
        if (trivial_vs_func == nil || uber_fs_library == nil) {
            return;
        }

        const auto core_t0 = std::chrono::steady_clock::now();
        std::vector<PrewarmTaskSpec> core_tasks;
        CollectUberPrewarmTasksForSampleCount(1, true, false, core_tasks);
        CollectUberFastPrewarmTasksForSampleCount(1, true, false, core_tasks);
        RunParallelUberPrewarmSync(core_tasks);
        const double core_prewarm_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - core_t0)
                .count();

        std::vector<PrewarmTaskSpec> bg_tasks;
        CollectUberPrewarmTasksForSampleCount(1, false, true, bg_tasks);
        CollectUberFastPrewarmTasksForSampleCount(1, false, true, bg_tasks);
        if (device.SupportsRasterOrderGroups()) {
            const UberPipelineKey shadow_key{
                .color_pixel_format = 0,
                .depth_pixel_format = 0,
                .sample_count = 1,
                .is_cube = 0,
                .shadow_rendering = 1,
                .use_hw_depth = 0,
            };
            bg_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::FS, shadow_key});
            if (uber_vs_func != nil) {
                bg_tasks.push_back(PrewarmTaskSpec{PrewarmTaskSpec::Kind::UberVS, shadow_key});
            }
            if (uber_mesh_vs_func != nil) {
                bg_tasks.push_back(
                    PrewarmTaskSpec{PrewarmTaskSpec::Kind::UberMeshVS, shadow_key});
            }
        }

        const u8 configured_samples = ClampUberSampleCount(
            Settings::GetAntiAliasingSampleCount(Settings::values.antialiasing.GetValue()));
        if (configured_samples > 1u) {
            CollectUberPrewarmTasksForSampleCount(configured_samples, true, true, bg_tasks);
            CollectUberFastPrewarmTasksForSampleCount(configured_samples, true, true, bg_tasks);
            std::unique_lock lock{cache_mutex};
            prewarmed_uber_sample_counts.insert(configured_samples);
        }

        {
            std::unique_lock lock{cache_mutex};
            prewarmed_uber_sample_counts.insert(1);
        }

        const std::size_t bg_queued = bg_tasks.size();
        if (bg_queued > 0) {
            metrics.bg_prewarm_queued.fetch_add(bg_queued, std::memory_order_relaxed);
            Impl* impl_ptr = this;
            for (const PrewarmTaskSpec& spec : bg_tasks) {
                QueueCompileWork(CompilePriority::BackgroundPrewarm, [impl_ptr, spec]() {
                    impl_ptr->BuildAndCacheUberPSO(spec, true);
                });
            }
        }

        std::size_t fs_count = 0;
        std::size_t uvs_count = 0;
        std::size_t umvs_count = 0;
        {
            std::shared_lock lock{cache_mutex};
            fs_count = uber_pipeline_cache.size();
            uvs_count = uber_vs_pipeline_cache.size();
            umvs_count = uber_mesh_vs_pipeline_cache.size();
        }
        LOG_INFO(Render_Metal,
                 "Metal Uber prewarm complete: uber_libs_ms={:.2f}, core_prewarm_ms={:.2f} "
                 "(core_psos={}, fs={}, uber_vs={}, uber_mesh_vs={}), bg_prewarm_queued={}, "
                 "fp16_shaders={}, mtl4_compiler={}",
                 uber_libs_ms, core_prewarm_ms, core_tasks.size(), fs_count, uvs_count, umvs_count,
                 bg_queued, use_fp16_shaders ? 1u : 0u, device.SupportsMetal4() ? 1u : 0u);
    }

    id<MTLRenderPipelineState> GetOrBuildUberPipeline(const PipelineInfo& info, bool is_cube,
                                                      bool use_hw_depth, u8 uber_fast_mode) {
        const UberPipelineKey key = MakeUberKeyFromPipelineInfo(
            info, is_cube, use_hw_depth, device.SupportsRasterOrderGroups(), uber_fast_mode);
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
                                                        bool use_hw_depth, bool is_mesh_shader,
                                                        u8 uber_fast_mode) {
        const u8 subdiv_level =
            is_mesh_shader ? std::min<u8>(info.mesh_subdiv_level, 3u) : u8{0};
        if (is_mesh_shader) {
            if (subdiv_level == 0u && uber_mesh_vs_func == nil) {
                return nil;
            }
            if (subdiv_level > 0u && GetOrCompileUberMeshSubdivFunc(subdiv_level) == nil) {
                return nil;
            }
        } else if (uber_vs_func == nil) {
            return nil;
        }
        const UberPipelineKey key = MakeUberKeyFromPipelineInfo(
            info, is_cube, use_hw_depth, device.SupportsRasterOrderGroups(), uber_fast_mode);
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

    void ResolveUberFSFunctions() {
        if (uber_fs_library == nil) {
            return;
        }
        const std::array<Device::FunctionConstant, 1> fc{
            Device::FunctionConstant{.index = 0u, .bool_value = use_fp16_shaders},
        };
        auto spec = [&](std::string_view fn_name) -> id<MTLFunction> {
            id<MTLFunction> fn = device.SpecializeFunction(uber_fs_library, fn_name, fc);
            RegisterMTL4FuncMeta(fn, uber_fs_library, std::string{fn_name}.c_str(), true);
            return fn;
        };
        uber_fs_2d_color_depth = spec("uber_fs_2d_color_depth");
        uber_fs_2d_color = spec("uber_fs_2d_color");
        uber_fs_2d_depth = spec("uber_fs_2d_depth");
        uber_fs_2d_hwdepth = spec("uber_fs_2d_hwdepth");
        uber_fs_2d_fast_opaque_color = spec("uber_fs_2d_fast_opaque_color");
        uber_fs_2d_fast_opaque_color_depth = spec("uber_fs_2d_fast_opaque_color_depth");
        uber_fs_2d_fast_opaque_hwdepth = spec("uber_fs_2d_fast_opaque_hwdepth");
        uber_fs_2d_fast_blend_color = spec("uber_fs_2d_fast_blend_color");
        uber_fs_2d_fast_blend_color_depth = spec("uber_fs_2d_fast_blend_color_depth");
        uber_fs_2d_fast_blend_hwdepth = spec("uber_fs_2d_fast_blend_hwdepth");
        uber_fs_cube_color_depth = spec("uber_fs_cube_color_depth");
        uber_fs_cube_color = spec("uber_fs_cube_color");
        uber_fs_cube_depth = spec("uber_fs_cube_depth");
        uber_fs_cube_hwdepth = spec("uber_fs_cube_hwdepth");
        if (uber_supports_rog) {
            uber_fs_2d_shadow = spec("uber_fs_2d_shadow");
            uber_fs_cube_shadow = spec("uber_fs_cube_shadow");
        } else {
            uber_fs_2d_shadow = nil;
            uber_fs_cube_shadow = nil;
        }
    }

    bool use_fp16_shaders = true;
    bool uber_supports_rog = false;
    id<MTLLibrary> trivial_vs_library = nil;
    id<MTLFunction> trivial_vs_func = nil;
    id<MTLLibrary> uber_vs_library = nil;
    id<MTLFunction> uber_vs_func = nil;
    id<MTLLibrary> uber_mesh_vs_library = nil;
    id<MTLFunction> uber_mesh_vs_func = nil;
    std::mutex uber_subdiv_mutex;
    std::array<id<MTLLibrary>, 3> uber_mesh_subdiv_libs{nil, nil, nil};
    std::array<id<MTLFunction>, 3> uber_mesh_subdiv_funcs{nil, nil, nil};
    id<MTLLibrary> uber_fs_library = nil;
    id<MTLFunction> uber_fs_2d_color_depth = nil;
    id<MTLFunction> uber_fs_2d_color = nil;
    id<MTLFunction> uber_fs_2d_depth = nil;
    id<MTLFunction> uber_fs_2d_hwdepth = nil;
    id<MTLFunction> uber_fs_2d_fast_opaque_color = nil;
    id<MTLFunction> uber_fs_2d_fast_opaque_color_depth = nil;
    id<MTLFunction> uber_fs_2d_fast_opaque_hwdepth = nil;
    id<MTLFunction> uber_fs_2d_fast_blend_color = nil;
    id<MTLFunction> uber_fs_2d_fast_blend_color_depth = nil;
    id<MTLFunction> uber_fs_2d_fast_blend_hwdepth = nil;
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

    std::mutex bool_spec_mutex;
    std::unordered_map<BoolMaskCacheKey, u16, BoolMaskCacheKeyHash> bool_mask_cache;
    std::unordered_map<BoolVariantCacheKey, std::vector<u16>, BoolVariantCacheKeyHash>
        bool_variant_cache;
    std::unordered_set<u64> logged_mesh_gs_hashes;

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

    struct MTL4FuncMeta {
        id<MTLLibrary> library = nil;
        std::string name;
        bool uses_fp16_fc = false;
        bool fp16_value = false;
    };
    mutable std::mutex mtl4_func_meta_mutex;
    std::unordered_map<const void*, MTL4FuncMeta> mtl4_func_meta_map;
    mutable std::mutex mtl4_archive_mutex;
    id<MTL4PipelineDataSetSerializer> mtl4_serializer API_AVAILABLE(macos(26.0)) = nil;
    id<MTL4Compiler> mtl4_compiler API_AVAILABLE(macos(26.0)) = nil;
    NSArray<id<MTL4Archive>>* mtl4_archives API_AVAILABLE(macos(26.0)) = @[];
    u32 mtl4_session_shard_index{};
    bool mtl4_archive_dirty{};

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
    std::atomic<bool> shutting_down{false};
    PriorityCompileQueue async_workers;
    std::mutex async_sample_mutex;
    std::vector<AsyncCompileSample> async_samples;

    void LogAsyncCompileBreakdown() {
        std::vector<AsyncCompileSample> samples;
        {
            std::lock_guard lock{async_sample_mutex};
            samples = async_samples;
        }

        struct KindStats {
            u64 count{};
            u64 queue_us{};
            u64 gate_us{};
            u64 vs_lib_us{};
            u64 fs_lib_us{};
            u64 pso_us{};
            u64 total_us{};
            u64 max_queue_us{};
            u64 max_gate_us{};
            u64 max_vs_lib_us{};
            u64 max_fs_lib_us{};
            u64 max_pso_us{};
            u64 max_total_us{};
        };
        std::array<KindStats, static_cast<std::size_t>(AsyncCompileKind::Count)> stats{};
        for (const AsyncCompileSample& sample : samples) {
            const auto kind_index = static_cast<std::size_t>(sample.kind);
            if (kind_index >= stats.size()) {
                continue;
            }
            KindStats& st = stats[kind_index];
            ++st.count;
            st.queue_us += sample.queue_us;
            st.gate_us += sample.gate_us;
            st.vs_lib_us += sample.vs_lib_us;
            st.fs_lib_us += sample.fs_lib_us;
            st.pso_us += sample.pso_us;
            st.total_us += sample.total_us;
            st.max_queue_us = std::max(st.max_queue_us, sample.queue_us);
            st.max_gate_us = std::max(st.max_gate_us, sample.gate_us);
            st.max_vs_lib_us = std::max(st.max_vs_lib_us, sample.vs_lib_us);
            st.max_fs_lib_us = std::max(st.max_fs_lib_us, sample.fs_lib_us);
            st.max_pso_us = std::max(st.max_pso_us, sample.pso_us);
            st.max_total_us = std::max(st.max_total_us, sample.total_us);
        }
        for (std::size_t i = 0; i < stats.size(); ++i) {
            const KindStats& st = stats[i];
            const double divisor = st.count != 0 ? static_cast<double>(st.count) : 1.0;
            LOG_INFO(Render_Metal,
                     "Metal PipelineCache async phases [{}]: count={}, avg_queue_ms={:.2f}, "
                     "avg_gate_ms={:.2f}, avg_vs_lib_ms={:.2f}, avg_fs_lib_ms={:.2f}, "
                     "avg_pso_ms={:.2f}, avg_total_ms={:.2f}, max_total_ms={:.2f}, "
                     "max_queue_ms={:.2f}, max_gate_ms={:.2f}, max_vs_lib_ms={:.2f}, "
                     "max_fs_lib_ms={:.2f}, max_pso_ms={:.2f}",
                     kAsyncCompileKindNames[i], st.count,
                     static_cast<double>(st.queue_us) / 1000.0 / divisor,
                     static_cast<double>(st.gate_us) / 1000.0 / divisor,
                     static_cast<double>(st.vs_lib_us) / 1000.0 / divisor,
                     static_cast<double>(st.fs_lib_us) / 1000.0 / divisor,
                     static_cast<double>(st.pso_us) / 1000.0 / divisor,
                     static_cast<double>(st.total_us) / 1000.0 / divisor,
                     static_cast<double>(st.max_total_us) / 1000.0,
                     static_cast<double>(st.max_queue_us) / 1000.0,
                     static_cast<double>(st.max_gate_us) / 1000.0,
                     static_cast<double>(st.max_vs_lib_us) / 1000.0,
                     static_cast<double>(st.max_fs_lib_us) / 1000.0,
                     static_cast<double>(st.max_pso_us) / 1000.0);
        }

        std::vector<std::size_t> order(samples.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        const std::size_t top_count = std::min<std::size_t>(order.size(), 10u);
        std::partial_sort(order.begin(), order.begin() + top_count, order.end(),
                          [&samples](std::size_t a, std::size_t b) {
                              return samples[a].total_us > samples[b].total_us;
                          });
        if (top_count == 0) {
            LOG_INFO(Render_Metal,
                     "Metal PipelineCache async top-10: (no completed async tasks recorded)");
            return;
        }
        for (std::size_t i = 0; i < top_count; ++i) {
            const AsyncCompileSample& sample = samples[order[i]];
            LOG_INFO(Render_Metal,
                     "Metal PipelineCache async top-10 #{}: kind={}, vs_src_bytes={}, "
                     "fs_src_bytes={}, queue_ms={:.2f}, gate_ms={:.2f}, vs_lib_ms={:.2f}, "
                     "fs_lib_ms={:.2f}, pso_ms={:.2f}, total_ms={:.2f}",
                     i + 1, kAsyncCompileKindNames[static_cast<std::size_t>(sample.kind)],
                     sample.vs_src_bytes, sample.fs_src_bytes,
                     static_cast<double>(sample.queue_us) / 1000.0,
                     static_cast<double>(sample.gate_us) / 1000.0,
                     static_cast<double>(sample.vs_lib_us) / 1000.0,
                     static_cast<double>(sample.fs_lib_us) / 1000.0,
                     static_cast<double>(sample.pso_us) / 1000.0,
                     static_cast<double>(sample.total_us) / 1000.0);
        }
    }
};

PipelineCache::PipelineCache(const Device& device, Scheduler& /*scheduler*/)
    : impl{std::make_unique<Impl>(device)} {}

PipelineCache::~PipelineCache() {
    if (impl) {
        impl->shutting_down.store(true, std::memory_order_release);
        impl->async_workers.CancelPriority(CompilePriority::BackgroundPrewarm);
        impl->async_workers.WaitForRequests();
        impl->FlushArchiveSync(true);
        const CompileMetrics m = GetCompileMetrics();
        LOG_INFO(Render_Metal,
                 "Metal PipelineCache gameplay metrics: sync_lib={}, sync_pso={}, async_lib={}, "
                 "async_pso={}, dedup_hits={}, mesh_gs_async_fallbacks={}, accel_fallbacks={}, "
                 "uber_fallbacks={}, uber_ondemand={}, hw_uber_bridge_draws={}, uber_vs_draws={}, "
                 "uber_fast_draws=(opaque={}, hw_blend={}, fb_blend={}, full={}), "
                 "uber_fast_rejects=(shadow_or_depth={}, tex0={}, proctex={}, alpha={}, "
                 "scissor={}, gas={}, blend_or_mask={}), "
                 "uber_tex0_rejects=(cube={}, shadow2d={}, shadowcube={}), "
                 "bg_prewarm={}/{}, avg_mesh_gs_ms={:.2f}, avg_spec_ms={:.2f}, max_concurrent={}",
                 m.sync_library_compiles, m.sync_pipeline_compiles, m.async_library_compiles,
                 m.async_pipeline_compiles, m.dedup_shader_hits, m.mesh_gs_async_cpu_fallbacks,
                 m.accelerated_async_cpu_fallbacks, m.uber_fallback_draws,
                 m.uber_ondemand_pso_compiles, m.hw_uber_bridge_draws, m.uber_vs_draws,
                 m.uber_fast_opaque_draws, m.uber_fast_hw_blend_draws, m.uber_fast_blend_draws,
                 m.uber_full_draws,
                 impl->metrics.uber_fast_reject_shadow_or_depth.load(std::memory_order_relaxed),
                 impl->metrics.uber_fast_reject_tex0.load(std::memory_order_relaxed),
                 impl->metrics.uber_fast_reject_proctex.load(std::memory_order_relaxed),
                 impl->metrics.uber_fast_reject_alpha.load(std::memory_order_relaxed),
                 impl->metrics.uber_fast_reject_scissor.load(std::memory_order_relaxed),
                 impl->metrics.uber_fast_reject_gas.load(std::memory_order_relaxed),
                 impl->metrics.uber_fast_reject_blend_or_mask.load(std::memory_order_relaxed),
                 impl->metrics.uber_tex0_reject_cube.load(std::memory_order_relaxed),
                 impl->metrics.uber_tex0_reject_shadow2d.load(std::memory_order_relaxed),
                 impl->metrics.uber_tex0_reject_shadowcube.load(std::memory_order_relaxed),
                 m.bg_prewarm_completed, m.bg_prewarm_queued, m.avg_mesh_gs_compile_ms,
                 m.avg_spec_compile_ms, m.max_concurrent_compiles);
        impl->LogAsyncCompileBreakdown();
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

void PipelineCache::SetUseFP16Shaders(bool enable) noexcept {
    if (impl->use_fp16_shaders == enable) {
        return;
    }
    impl->async_workers.WaitForRequests();
    impl->use_fp16_shaders = enable;
    impl->ResolveUberFSFunctions();
    {
        std::unique_lock lock{impl->cache_mutex};
        impl->fs_reg_hash_map.clear();
        impl->fs_norm_cache.clear();
        impl->pipeline_cache.clear();
        impl->uber_pipeline_cache.clear();
        impl->uber_vs_pipeline_cache.clear();
        impl->uber_mesh_vs_pipeline_cache.clear();
        impl->hw_uber_bridge_cache.clear();
        impl->prewarmed_uber_sample_counts.clear();
        impl->pending_pipelines.clear();
        impl->failed_pipelines.clear();
        impl->pending_bridge_pipelines.clear();
        impl->failed_bridge_pipelines.clear();
    }
    impl->current_fs_func = nil;
    impl->current_fs_hash = 0;
}

bool PipelineCache::UsesFP16Shaders() const noexcept {
    return impl->use_fp16_shaders;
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

u64 PipelineCache::CurrentVertexShaderHash() const noexcept {
    return impl->current_vs_hash;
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

    const MSL::BoolSpecializationVariant bool_spec = impl->ResolveBoolSpecialization(
        config.state.program_hash, config.state.swizzle_hash, config.state.main_offset,
        setup.GetProgramCode(), static_cast<u16>(regs.vs.bool_uniforms.Value()));
    const u64 full_key_hash = Impl::ComputeVSKeyHash(config, extra, bool_spec.mask,
                                                      bool_spec.values);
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
            .const_bool_mask = bool_spec.mask,
            .const_bool_values = bool_spec.values,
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
        compiled = impl->GetOrCompileVertexShader(setup, config, extra, true, &regs, false, false,
                                                  bool_spec.mask, bool_spec.values);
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
                                              Pica::ShaderSetup& setup, u32 subdiv_level) {
    const u32 eff_subdiv = std::min<u32>(subdiv_level, 3u);
    const PicaVSConfig config{regs, setup};
    const MSL::BoolSpecializationVariant bool_spec = impl->ResolveBoolSpecialization(
        config.state.program_hash, config.state.swizzle_hash, config.state.main_offset,
        setup.GetProgramCode(), static_cast<u16>(regs.vs.bool_uniforms.Value()));
    const u64 full_key_hash = Impl::ComputeMeshKeyHash(
        config, impl->accurate_mul, bool_spec.mask, bool_spec.values, eff_subdiv);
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
            .subdiv_level = static_cast<u8>(eff_subdiv),
            .hash = full_key_hash,
            .const_bool_mask = bool_spec.mask,
            .const_bool_values = bool_spec.values,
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
        compiled = impl->GetOrCompileMeshShader(setup, config, impl->accurate_mul,
                                                eff_subdiv == 0u, &regs, false, false,
                                                bool_spec.mask, bool_spec.values, eff_subdiv);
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
    u16 gs_live_bools = 0;
    for (u32 i = 0; i < 16; ++i) {
        if (gs_setup.uniforms.b[i]) {
            gs_live_bools |= static_cast<u16>(1u << i);
        }
    }
    const u16 gs_preset_mask =
        config.gs_force_b15_false != 0 ? static_cast<u16>(1u << 15) : u16{0};
    const MSL::BoolSpecializationVariant vs_bool_spec = impl->ResolveBoolSpecialization(
        config.vs_program_hash, config.vs_swizzle_hash, config.vs_main_offset,
        vs_setup.GetProgramCode(), static_cast<u16>(regs.vs.bool_uniforms.Value()));
    const MSL::BoolSpecializationVariant gs_bool_spec = impl->ResolveBoolSpecialization(
        config.gs_program_hash, config.gs_swizzle_hash, config.gs_main_offset,
        gs_setup.GetProgramCode(), gs_live_bools, gs_preset_mask, 0, /*is_gs=*/true,
        /*include_structured_if_call=*/true);
    config.vs_const_bool_mask = vs_bool_spec.mask;
    config.vs_const_bool_values = vs_bool_spec.values;
    config.gs_const_bool_mask = gs_bool_spec.mask;
    config.gs_const_bool_values = gs_bool_spec.values;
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
            .gs_live_bools = gs_live_bools,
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
        compiled = impl->GetOrCompileMeshGeometryShader(vs_setup, gs_setup, config, true, &regs,
                                                        false, false, gs_live_bools);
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

    const u8 uber_fast_mode = can_uber ? ComputeUberFastMode(regs, info) : u8{0};

    // Queue a Bridge PSO (CompilePriority::Bridge, Prio 2) for every eligible accelerated draw.
    // MeshGS (Prio 0) and Specialized (Prio 1) always outrank it in PriorityCompileQueue.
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
                .used_hw_blend = bkey.use_hw_blend != 0,
                .uber_fast_mode = bkey.uber_fast_mode,
            };
        }
    }

    if (can_uber && !info.is_mesh_gs) {
        const bool is_cube =
            regs.texturing.texture0.type == Pica::TexturingRegs::TextureConfig::TextureCube;
        const bool use_hw_depth = MSL::ComputeHardwareDepthRange(regs).use_hw_depth;
        if (id<MTLRenderPipelineState> uber_vs_pso =
                impl->GetOrBuildUberVSPipeline(info, is_cube, use_hw_depth, info.is_mesh_shader,
                                               uber_fast_mode);
            uber_vs_pso != nil) {
            return PreparedPipeline{
                .pso = (__bridge void*)uber_vs_pso,
                .ready = true,
                .used_uber_bridge = false,
                .used_uber_vs = true,
                .uber_fast_mode = uber_fast_mode,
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
    return BindPreparedPipelineInternal(render_encoder, nullptr, false, false, false, 0, info,
                                        dynamic, regs, wait_built, queue_specialized_if_missing,
                                        false, false, out_used_uber, nullptr);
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
        render_encoder, prepared.pso, prepared.used_uber_bridge, prepared.used_uber_vs,
        prepared.used_hw_blend, prepared.uber_fast_mode, info, dynamic, regs, wait_built,
        queue_specialized_if_missing, true, can_uber, out_used_uber, encoder_state);
}

bool PipelineCache::BindPreparedPipelineInternal(void* render_encoder, void* pre_resolved_pso,
                                                 bool pre_resolved_used_uber,
                                                 bool pre_resolved_used_uber_vs,
                                                 bool pre_resolved_used_hw_blend,
                                                 u8 pre_resolved_uber_fast_mode,
                                                 const PipelineInfo& info,
                                                 const DynamicState& dynamic,
                                                 const Pica::RegsInternal& regs, bool wait_built,
                                                 bool queue_specialized_if_missing,
                                                 bool has_can_uber, bool can_uber_val,
                                                 bool* out_used_uber,
                                                 RenderEncoderStateCache* encoder_state) {
    id<MTLRenderPipelineState> pso = (__bridge id<MTLRenderPipelineState>)pre_resolved_pso;
    bool used_uber = (pso != nil) && (pre_resolved_used_uber || pre_resolved_used_uber_vs);
    u8 uber_fast_mode = used_uber ? pre_resolved_uber_fast_mode : u8{0};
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
                    const u8 fast_mode = ComputeUberFastMode(regs, info);
                    pso = impl->GetOrBuildUberPipeline(info, is_cube, use_hw_depth, fast_mode);
                    if (pso != nil) {
                        used_uber = true;
                        uber_fast_mode = fast_mode;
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
                if (info.mesh_subdiv_level == 0u) {
                    impl->QueueRecordPipelineInArchive(built.desc_copy, info.is_mesh_shader);
                }
                impl->SavePipelineEntryToDisk(key, info);
            }
        }
    }

    if (used_uber) {
        // Bridge HW-blend draws keep uber_fast_mode == 1 (their PICA classification) but use
        // the opaque fast FS plus fixed-function blending; count them as hw_blend so the
        // uber_fast_draws tuple reports the actual blend mechanism.
        const bool hw_blend_draw = pre_resolved_used_hw_blend || uber_fast_mode == 3;
        if (hw_blend_draw) {
            impl->metrics.uber_fast_hw_blend_draws.fetch_add(1, std::memory_order_relaxed);
        } else if (uber_fast_mode == 1) {
            impl->metrics.uber_fast_blend_draws.fetch_add(1, std::memory_order_relaxed);
        } else if (uber_fast_mode == 2) {
            impl->metrics.uber_fast_opaque_draws.fetch_add(1, std::memory_order_relaxed);
        } else {
            impl->metrics.uber_full_draws.fetch_add(1, std::memory_order_relaxed);
            // Only the (rare) full fallback pays for classifying why the fast path was rejected.
            UberFastReject reject = UberFastReject::None;
            ComputeUberFastMode(regs, info, &reject);
            impl->RecordUberFastReject(reject, regs);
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
            const CompilePriority prio = (entry->type == CachedShaderEntry::Type::MeshGS)
                                             ? CompilePriority::MeshGS
                                             : CompilePriority::Specialized;
            impl->QueueCompileWork(prio, [this, entry, &stop_loading, &callback, &callback_mutex,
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
                                    setup, vs_cfg, impl->accurate_mul, false, nullptr, true, true,
                                    entry->const_bool_mask, entry->const_bool_values);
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
                                setup, vs_cfg, extra, false, nullptr, true, true,
                                entry->const_bool_mask, entry->const_bool_values);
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
                                cfg.vs_const_bool_mask = entry->const_bool_mask;
                                cfg.vs_const_bool_values = entry->const_bool_values;
                                cfg.gs_const_bool_mask = entry->gs_const_bool_mask;
                                cfg.gs_const_bool_values = entry->gs_const_bool_values;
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
            const CompilePriority prio =
                (entry->is_mesh_gs != 0) ? CompilePriority::MeshGS : CompilePriority::Specialized;
            impl->QueueCompileWork(prio, [this, entry, record_in_archive, &stop_loading, &callback,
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
    const u64 mesh_gs_cnt = impl->metrics.mesh_gs_compile_count.load(std::memory_order_relaxed);
    const u64 mesh_gs_us = impl->metrics.mesh_gs_compile_total_us.load(std::memory_order_relaxed);
    const u64 spec_cnt = impl->metrics.spec_compile_count.load(std::memory_order_relaxed);
    const u64 spec_us = impl->metrics.spec_compile_total_us.load(std::memory_order_relaxed);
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
        .uber_fast_opaque_draws =
            impl->metrics.uber_fast_opaque_draws.load(std::memory_order_relaxed),
        .uber_fast_blend_draws =
            impl->metrics.uber_fast_blend_draws.load(std::memory_order_relaxed),
        .uber_fast_hw_blend_draws =
            impl->metrics.uber_fast_hw_blend_draws.load(std::memory_order_relaxed),
        .uber_full_draws = impl->metrics.uber_full_draws.load(std::memory_order_relaxed),
        .bg_prewarm_queued = impl->metrics.bg_prewarm_queued.load(std::memory_order_relaxed),
        .bg_prewarm_completed =
            impl->metrics.bg_prewarm_completed.load(std::memory_order_relaxed),
        .avg_mesh_gs_compile_ms =
            (mesh_gs_cnt > 0) ? (static_cast<double>(mesh_gs_us) / 1000.0) / mesh_gs_cnt : 0.0,
        .avg_spec_compile_ms =
            (spec_cnt > 0) ? (static_cast<double>(spec_us) / 1000.0) / spec_cnt : 0.0,
        .max_concurrent_compiles = impl->compile_gate.MaxGameplayActive(),
    };
}

std::vector<UberFastPrewarmCoverage> PipelineCache::GetUberFastPrewarmCoverage(
    u8 sample_count) const {
    std::vector<UberFastPrewarmCoverage> out;
    const auto append = [&out](const std::vector<Impl::PrewarmTaskSpec>& tasks, bool is_core) {
        for (const auto& spec : tasks) {
            out.push_back(UberFastPrewarmCoverage{
                .color_pixel_format = spec.key.color_pixel_format,
                .depth_pixel_format = spec.key.depth_pixel_format,
                .sample_count = spec.key.sample_count,
                .use_hw_depth = spec.key.use_hw_depth,
                .uber_fast_mode = spec.key.uber_fast_mode,
                .color_write_mask = spec.key.color_write_mask,
                .kind = static_cast<u8>(spec.kind),
                .is_core = is_core,
            });
        }
    };
    std::vector<Impl::PrewarmTaskSpec> core_tasks;
    impl->CollectUberFastPrewarmTasksForSampleCount(sample_count, true, false, core_tasks);
    append(core_tasks, true);
    std::vector<Impl::PrewarmTaskSpec> background_tasks;
    impl->CollectUberFastPrewarmTasksForSampleCount(sample_count, false, true, background_tasks);
    append(background_tasks, false);
    return out;
}

void PipelineCache::ResetCompileMetrics() noexcept {
    impl->metrics.Reset();
    impl->compile_gate.ResetGameplayPeak();
    {
        std::lock_guard lock{impl->async_sample_mutex};
        impl->async_samples.clear();
    }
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
