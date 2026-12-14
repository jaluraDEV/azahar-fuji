// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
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

struct PipelineHashKey {
    u64 vs_hash{};
    u64 fs_hash{};
    u64 vertex_layout_hash{};
    u64 depth_stencil_raw{};
    BlendingState blending{};
    AttachmentInfo attachments{};
    u32 raster_raw{};
    u8 is_hw_vs{};
    u8 is_mesh_shader{};
    u16 _pad{0};

    u64 Hash() const {
        return Common::ComputeStructHash64(*this);
    }

    bool operator==(const PipelineHashKey& other) const = default;
};
static_assert(std::has_unique_object_representations_v<PipelineHashKey>);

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
    return MSL::MetalBlendConfig{
        .alphablend_enable = static_cast<u8>(om.alphablend_enable != 0),
        .has_color_attachment = static_cast<u8>(has_color_attachment && !is_shadow),
        .has_depth_attachment = static_cast<u8>(has_depth_attachment && !is_shadow),
        ._pad = 0,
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
          async_workers{std::max(std::thread::hardware_concurrency() / 2u, 2u), "MetalShaderWorker"},
          async_shaders{Settings::values.async_shader_compilation.GetValue()} {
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
            .has_gl_ext_framebuffer_fetch = device.IsAppleSilicon(),
            .is_vulkan = false,
        };

        const std::string trivial_src = MSL::GenerateTrivialVertexShader(true);
        trivial_vs_library = device.CompileShaderLibrary(trivial_src, "PicaTrivialVS");
        if (trivial_vs_library != nil) {
            trivial_vs_func = [trivial_vs_library newFunctionWithName:@"vertex_main"];
        }
    }

    ~Impl() {
        async_workers.WaitForRequests();
        SaveArchiveLocked();
    }

    CompiledShader GetOrCompileVertexShader(const Pica::ShaderSetup& setup,
                                            const PicaVSConfig& config,
                                            const ExtraVSConfig& extra,
                                            bool save_to_disk,
                                            const Pica::RegsInternal* raw_regs) {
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
        const u64 full_key_hash = Common::ComputeStructHash64(vs_key);

        {
            std::shared_lock lock{cache_mutex};
            if (const auto it = vs_map.find(full_key_hash); it != vs_map.end()) {
                return {it->second, full_key_hash};
            }
        }

        const std::string src = MSL::GenerateVertexShader(setup, config, extra);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        id<MTLFunction> func = nil;
        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = vs_source_cache.find(src_hash); it != vs_source_cache.end()) {
                func = it->second;
            }
        }

        if (func == nil) {
            id<MTLLibrary> lib =
                device.CompileShaderLibrary(src, fmt::format("PicaVS_{:016X}", src_hash));
            if (lib != nil) {
                func = [lib newFunctionWithName:@"vertex_main"];
            }
            if (func != nil) {
                std::unique_lock lock{cache_mutex};
                vs_source_cache.emplace(src_hash, func);
            }
        }

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            vs_map.emplace(full_key_hash, func);
        }

        if (save_to_disk && raw_regs != nullptr && func != nil) {
            SaveVSEntryToDisk(setup, config.Hash(), raw_regs);
        }

        return {func, full_key_hash};
    }

    void SaveVSEntryToDisk(const Pica::ShaderSetup& setup, u64 vs_config_hash,
                           const Pica::RegsInternal* raw_regs) {
        if (raw_regs == nullptr || !recorded_vs_hashes.insert(vs_config_hash).second) {
            return;
        }
        const auto& code = setup.GetProgramCode();
        const auto& swizzle = setup.GetSwizzleData();
        disk_cache.SaveEntry(CachedShaderEntry{
            .type = CachedShaderEntry::Type::VS,
            .regs = *raw_regs,
            .program_code = std::vector<u32>(code.begin(), code.end()),
            .swizzle_data = std::vector<u32>(swizzle.begin(), swizzle.end()),
        });
    }

    CompiledShader GetOrCompileMeshShader(const Pica::ShaderSetup& setup,
                                          const PicaVSConfig& config, bool sanitize_mul,
                                          bool save_to_disk, const Pica::RegsInternal* raw_regs) {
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
        const u64 full_key_hash = Common::ComputeStructHash64(mesh_key);

        {
            std::shared_lock lock{cache_mutex};
            if (const auto it = mesh_map.find(full_key_hash); it != mesh_map.end()) {
                return {it->second, full_key_hash};
            }
        }

        const std::string src = MSL::GenerateMeshShader(setup, config, true, sanitize_mul);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        id<MTLFunction> func = nil;
        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = mesh_source_cache.find(src_hash); it != mesh_source_cache.end()) {
                func = it->second;
            }
        }

        if (func == nil) {
            id<MTLLibrary> lib =
                device.CompileShaderLibrary(src, fmt::format("PicaMesh_{:016X}", src_hash));
            if (lib != nil) {
                func = [lib newFunctionWithName:@"mesh_main"];
            }
            if (func != nil) {
                std::unique_lock lock{cache_mutex};
                mesh_source_cache.emplace(src_hash, func);
            }
        }

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            mesh_map.emplace(full_key_hash, func);
        }

        if (save_to_disk && raw_regs != nullptr && func != nil) {
            SaveVSEntryToDisk(setup, config.Hash(), raw_regs);
        }

        return {func, full_key_hash};
    }

    CompiledShader GetOrCompileFragmentShader(const Pica::RegsInternal& regs,
                                              bool has_color_attachment,
                                              bool has_depth_attachment, bool save_to_disk) {
        const MSL::MetalBlendConfig blend_cfg =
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

        raw_fs_cfg.Normalize();
        const u64 norm_hash =
            raw_fs_cfg.Hash() ^ Common::ComputeStructHash64(blend_cfg);

        id<MTLFunction> func = nil;
        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = fs_norm_cache.find(norm_hash); it != fs_norm_cache.end()) {
                func = it->second;
                const CompiledShader result{func, norm_hash};
                fs_reg_hash_map.emplace(raw_reg_hash, result);
                return result;
            }
        }

        const std::string src = MSL::GenerateFragmentShader(raw_fs_cfg, blend_cfg, profile);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        {
            std::unique_lock lock{cache_mutex};
            if (const auto it = fs_source_cache.find(src_hash); it != fs_source_cache.end()) {
                func = it->second;
            }
        }

        if (func == nil) {
            id<MTLLibrary> lib =
                device.CompileShaderLibrary(src, fmt::format("PicaFS_{:016X}", norm_hash));
            if (lib != nil) {
                func = [lib newFunctionWithName:@"fragment_main"];
            }
            if (func != nil) {
                std::unique_lock lock{cache_mutex};
                fs_source_cache.emplace(src_hash, func);
            }
        }

        if (func != nil) {
            std::unique_lock lock{cache_mutex};
            fs_norm_cache.emplace(norm_hash, func);
            fs_reg_hash_map.emplace(raw_reg_hash, CompiledShader{func, norm_hash});
        }

        if (save_to_disk && func != nil && recorded_fs_hashes.insert(norm_hash).second) {
            disk_cache.SaveEntry(CachedShaderEntry{
                .type = CachedShaderEntry::Type::FS,
                .regs = regs,
            });
        }

        return {func, norm_hash};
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
                                      id<MTLBinaryArchive> archive) const {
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

        if (archive != nil) {
            if constexpr (std::is_same_v<PipelineDesc, MTLMeshRenderPipelineDescriptor>) {
                if (@available(macOS 15.0, *)) {
                    desc.binaryArchives = @[ archive ];
                }
            } else {
                desc.binaryArchives = @[ archive ];
            }
        }
    }

    id<MTLBinaryArchive> GetBinaryArchive() {
        std::lock_guard lock{archive_mutex};
        return binary_archive;
    }

    template <typename PipelineDesc>
    void RecordPipelineInArchive(PipelineDesc* desc) {
        if (!disk_cache.IsUsable()) {
            return;
        }
        std::lock_guard lock{archive_mutex};
        if (binary_archive == nil) {
            return;
        }
        NSError* arch_err = nil;
        BOOL added = NO;
        if constexpr (std::is_same_v<PipelineDesc, MTLMeshRenderPipelineDescriptor>) {
            if (@available(macOS 15.0, *)) {
                added = [binary_archive addMeshRenderPipelineFunctionsWithDescriptor:desc
                                                                               error:&arch_err];
            } else {
                return;
            }
        } else {
            added = [binary_archive addRenderPipelineFunctionsWithDescriptor:desc error:&arch_err];
        }
        if (added) {
            archive_dirty = true;
        } else if (arch_err != nil) {
            LOG_WARNING(Render_Metal, "Failed to add pipeline to MTLBinaryArchive: {}",
                        [[arch_err localizedDescription] UTF8String]);
        }
    }

    id<MTLRenderPipelineState> BuildRenderPipeline(const PipelineInfo& info, id<MTLFunction> vs_func,
                                                   id<MTLFunction> fs_func) {
        MTLRenderPipelineDescriptor* desc = [[MTLRenderPipelineDescriptor alloc] init];
        desc.label = @"AzaharPicaPipeline";
        desc.vertexFunction = vs_func;
        desc.fragmentFunction = fs_func;

        if (info.is_hw_vs) {
            desc.vertexDescriptor = BuildVertexDescriptor(info.vertex_layout);
        }

        ConfigurePipelineAttachments(desc, info, GetBinaryArchive());

        NSError* error = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithDescriptor:desc error:&error];
        if (pso == nil) {
            LOG_CRITICAL(Render_Metal, "Failed to create render pipeline state: {}",
                         error ? [[error localizedDescription] UTF8String] : "unknown");
            return nil;
        }

        RecordPipelineInArchive(desc);

        return pso;
    }

    id<MTLRenderPipelineState> BuildMeshPipeline(const PipelineInfo& info,
                                                 id<MTLFunction> mesh_func,
                                                 id<MTLFunction> fs_func) {
        MTLMeshRenderPipelineDescriptor* desc = [[MTLMeshRenderPipelineDescriptor alloc] init];
        desc.label = @"AzaharPicaMeshPipeline";
        desc.meshFunction = mesh_func;
        desc.fragmentFunction = fs_func;
        desc.payloadMemoryLength = 0;

        ConfigurePipelineAttachments(desc, info, GetBinaryArchive());

        NSError* error = nil;
        id<MTLRenderPipelineState> pso =
            [device.GetDevice() newRenderPipelineStateWithMeshDescriptor:desc
                                                                 options:MTLPipelineOptionNone
                                                              reflection:nil
                                                                   error:&error];
        if (pso == nil) {
            LOG_CRITICAL(Render_Metal, "Failed to create mesh render pipeline state: {}",
                         error ? [[error localizedDescription] UTF8String] : "unknown");
            return nil;
        }

        RecordPipelineInArchive(desc);

        return pso;
    }

    id<MTLDepthStencilState> GetOrCreateDepthStencilState(const DepthStencilState& ds_state) {
        const u64 key = ds_state.Hash();
        if (const auto it = depth_stencil_cache.find(key); it != depth_stencil_cache.end()) {
            return it->second;
        }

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

        id<MTLDepthStencilState> state =
            [device.GetDevice() newDepthStencilStateWithDescriptor:desc];
        depth_stencil_cache.emplace(key, state);
        return state;
    }

    void OpenBinaryArchive() {
        std::lock_guard lock{archive_mutex};
        binary_archive = nil;
        archive_dirty = false;
        if (!disk_cache.IsUsable()) {
            return;
        }

        MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
        if (disk_cache.ShouldLoadBinaryArchive()) {
            NSString* path =
                [NSString stringWithUTF8String:disk_cache.GetBinaryArchivePath().c_str()];
            desc.url = [NSURL fileURLWithPath:path];
        }

        NSError* error = nil;
        binary_archive = [device.GetDevice() newBinaryArchiveWithDescriptor:desc error:&error];
        if (binary_archive == nil) {
            LOG_WARNING(Render_Metal, "Failed to open MTLBinaryArchive ({}), creating fresh archive",
                        error ? [[error localizedDescription] UTF8String] : "unknown");
            desc.url = nil;
            binary_archive = [device.GetDevice() newBinaryArchiveWithDescriptor:desc error:&error];
        }
    }

    void SaveArchiveLocked() {
        std::lock_guard lock{archive_mutex};
        if (!archive_dirty || binary_archive == nil || !disk_cache.IsUsable()) {
            return;
        }
        std::error_code ec;
        const auto archive_path = disk_cache.GetBinaryArchivePath();
        std::filesystem::create_directories(archive_path.parent_path(), ec);
        NSString* path = [NSString stringWithUTF8String:archive_path.c_str()];
        NSURL* url = [NSURL fileURLWithPath:path];
        NSError* error = nil;
        if (![binary_archive serializeToURL:url error:&error]) {
            LOG_WARNING(Render_Metal, "Failed to serialize MTLBinaryArchive: {}",
                        error ? [[error localizedDescription] UTF8String] : "unknown");
        } else {
            archive_dirty = false;
        }
    }

    const Device& device;
    Pica::Shader::Profile profile{};
    bool accurate_mul{};
    bool accurate_color_truncation{};

    id<MTLLibrary> trivial_vs_library = nil;
    id<MTLFunction> trivial_vs_func = nil;
    id<MTLFunction> current_vs_func = nil;
    id<MTLFunction> current_fs_func = nil;
    u64 current_vs_hash{};
    u64 current_fs_hash{};

    std::shared_mutex cache_mutex;
    tsl::robin_map<u64, id<MTLFunction>> vs_map;
    tsl::robin_map<u64, id<MTLFunction>> vs_source_cache;
    tsl::robin_map<u64, id<MTLFunction>> mesh_map;
    tsl::robin_map<u64, id<MTLFunction>> mesh_source_cache;
    tsl::robin_map<u64, CompiledShader> fs_reg_hash_map;
    tsl::robin_map<u64, id<MTLFunction>> fs_norm_cache;
    tsl::robin_map<u64, id<MTLFunction>> fs_source_cache;

    std::unordered_map<PipelineHashKey, id<MTLRenderPipelineState>, PipelineKeyHash, PipelineKeyEq>
        pipeline_cache;
    std::unordered_set<PipelineHashKey, PipelineKeyHash, PipelineKeyEq> pending_pipelines;
    tsl::robin_map<u64, id<MTLDepthStencilState>> depth_stencil_cache;

    std::unordered_set<u64> recorded_vs_hashes;
    std::unordered_set<u64> recorded_fs_hashes;

    Common::ThreadWorker async_workers;
    bool async_shaders{};
    ShaderDiskCache disk_cache;
    std::mutex archive_mutex;
    id<MTLBinaryArchive> binary_archive = nil;
    bool archive_dirty{};
};

PipelineCache::PipelineCache(const Device& device, Scheduler& /*scheduler*/)
    : impl{std::make_unique<Impl>(device)} {}

PipelineCache::~PipelineCache() = default;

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

    const CompiledShader compiled =
        impl->GetOrCompileVertexShader(setup, config, extra, true, &regs);
    if (compiled.func == nil) {
        return false;
    }

    impl->current_vs_func = compiled.func;
    impl->current_vs_hash = compiled.hash;
    return true;
}

bool PipelineCache::UseProgrammableMeshShader(const Pica::RegsInternal& regs,
                                              Pica::ShaderSetup& setup) {
    const PicaVSConfig config{regs, setup};
    const CompiledShader compiled =
        impl->GetOrCompileMeshShader(setup, config, impl->accurate_mul, true, &regs);
    if (compiled.func == nil) {
        return false;
    }

    impl->current_vs_func = compiled.func;
    impl->current_vs_hash = compiled.hash;
    return true;
}

void PipelineCache::UseTrivialVertexShader() {
    impl->current_vs_func = impl->trivial_vs_func;
    impl->current_vs_hash = 0;
}

void PipelineCache::UseFragmentShader(const Pica::RegsInternal& regs, bool has_color_attachment,
                                      bool has_depth_attachment) {
    const CompiledShader compiled = impl->GetOrCompileFragmentShader(
        regs, has_color_attachment, has_depth_attachment, true);
    impl->current_fs_func = compiled.func;
    impl->current_fs_hash = compiled.hash;
}

bool PipelineCache::BindPipeline(void* render_encoder, const PipelineInfo& info,
                                 const DynamicState& dynamic, bool wait_built) {
    if (impl->current_vs_func == nil || impl->current_fs_func == nil ||
        render_encoder == nullptr) {
        return false;
    }

    const PipelineHashKey key{
        .vs_hash = impl->current_vs_hash,
        .fs_hash = impl->current_fs_hash,
        .vertex_layout_hash =
            (info.is_hw_vs && !info.is_mesh_shader) ? info.vertex_layout.Hash() : 0u,
        .depth_stencil_raw = info.depth_stencil.raw,
        .blending = info.blending,
        .attachments = info.attachments,
        .raster_raw = info.rasterization.raw,
        .is_hw_vs = static_cast<u8>(info.is_hw_vs),
        .is_mesh_shader = static_cast<u8>(info.is_mesh_shader),
        ._pad = 0,
    };

    id<MTLRenderPipelineState> pso = nil;
    {
        std::shared_lock lock{impl->cache_mutex};
        if (const auto it = impl->pipeline_cache.find(key); it != impl->pipeline_cache.end()) {
            pso = it->second;
        }
    }

    if (pso == nil) {
        if (impl->async_shaders && info.is_hw_vs && !wait_built) {
            bool should_queue = false;
            {
                std::unique_lock lock{impl->cache_mutex};
                should_queue = impl->pending_pipelines.insert(key).second;
            }
            if (should_queue) {
                id<MTLFunction> vs_func = impl->current_vs_func;
                id<MTLFunction> fs_func = impl->current_fs_func;
                impl->async_workers.QueueWork(
                    [this, info, key, vs_func, fs_func]() {
                        @autoreleasepool {
                            id<MTLRenderPipelineState> compiled =
                                info.is_mesh_shader
                                    ? impl->BuildMeshPipeline(info, vs_func, fs_func)
                                    : impl->BuildRenderPipeline(info, vs_func, fs_func);
                            std::unique_lock lock{impl->cache_mutex};
                            if (compiled != nil) {
                                impl->pipeline_cache.emplace(key, compiled);
                            }
                            impl->pending_pipelines.erase(key);
                        }
                    });
            }
            return false;
        }

        pso = info.is_mesh_shader
                  ? impl->BuildMeshPipeline(info, impl->current_vs_func, impl->current_fs_func)
                  : impl->BuildRenderPipeline(info, impl->current_vs_func, impl->current_fs_func);
        if (pso == nil) {
            return false;
        }
        std::unique_lock lock{impl->cache_mutex};
        impl->pipeline_cache.emplace(key, pso);
    }

    id<MTLRenderCommandEncoder> encoder = (__bridge id<MTLRenderCommandEncoder>)render_encoder;
    if (encoder == nil) {
        return false;
    }

    [encoder setRenderPipelineState:pso];

    DepthStencilState ds_effective = info.depth_stencil;
    if (info.attachments.depth_pixel_format == 0 || info.attachments.shadow_rendering) {
        ds_effective.depth_test_enable.Assign(0);
        ds_effective.depth_write_enable.Assign(0);
        ds_effective.stencil_test_enable.Assign(0);
    } else if (info.attachments.depth_pixel_format !=
               static_cast<u32>(MTLPixelFormatDepth32Float_Stencil8)) {
        ds_effective.stencil_test_enable.Assign(0);
    }

    id<MTLDepthStencilState> ds_state = impl->GetOrCreateDepthStencilState(ds_effective);
    [encoder setDepthStencilState:ds_state];
    [encoder setStencilReferenceValue:dynamic.stencil_reference];

    const bool is_flipped = info.rasterization.flip_viewport.Value() != 0;
    const auto cull_mode = info.rasterization.cull_mode.Value();
    [encoder setFrontFacingWinding:PicaToMTL::FrontFacingWinding(cull_mode)];
    [encoder setCullMode:PicaToMTL::CullMode(cull_mode, is_flipped)];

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
    impl->SaveArchiveLocked();
    impl->disk_cache.SetTitleID(title_id);

    if (title_id == 0 || !impl->disk_cache.IsUsable()) {
        return;
    }

    if (impl->disk_cache.LoadCacheCrashed(title_id)) {
        LOG_WARNING(Render_Metal,
                    "Previous Metal shader cache load crashed for title {:016X}, skipping load",
                    title_id);
        impl->disk_cache.EndLoadGuard();
        return;
    }

    impl->disk_cache.BeginLoadGuard();
    const auto entries = impl->disk_cache.LoadEntries();
    impl->OpenBinaryArchive();

    if (callback) {
        callback(VideoCore::LoadCallbackStage::Decompile, 0, entries.size(), "");
    }

    std::size_t idx = 0;
    for (const auto& entry : entries) {
        if (stop_loading) {
            break;
        }
        if (entry.type == CachedShaderEntry::Type::VS) {
            Pica::ShaderSetup setup;
            Pica::ProgramCode code{};
            Pica::SwizzleData swizzle{};
            std::copy_n(entry.program_code.begin(),
                        std::min(entry.program_code.size(), code.size()), code.begin());
            std::copy_n(entry.swizzle_data.begin(),
                        std::min(entry.swizzle_data.size(), swizzle.size()), swizzle.begin());
            setup.UpdateProgramCode(code);
            setup.UpdateSwizzleData(swizzle);

            const PicaVSConfig vs_cfg{entry.regs, setup};
            if (impl->device.SupportsMeshShaders() && entry.regs.lighting.disable == 0) {
                impl->GetOrCompileMeshShader(setup, vs_cfg, impl->accurate_mul, false, nullptr);
            }
            ExtraVSConfig extra{};
            extra.use_clip_planes = true;
            extra.sanitize_mul = impl->accurate_mul;
            extra.separable_shader = true;
            extra.load_flags.fill(AttribLoadFlags::Float);
            impl->GetOrCompileVertexShader(setup, vs_cfg, extra, false, nullptr);
        } else {
            impl->GetOrCompileFragmentShader(entry.regs, true, true, false);
        }
        ++idx;
        if (callback) {
            callback(VideoCore::LoadCallbackStage::Build, idx, entries.size(), "");
        }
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
    impl->SaveArchiveLocked();
}

} // namespace Metal
