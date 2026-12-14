// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <optional>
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
    BlendingState blending{};
    AttachmentInfo attachments{};
    u8 is_hw_vs{};
    u8 is_mesh_shader{};
    u16 _pad0{0};
    u32 _pad1{0};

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
    // Metal handles blending/logic-op via MetalBlendConfig rather than FSConfig::framebuffer.
    // Only RGB5A1/RGBA4 color truncation checks framebuffer.alphablend_enable.
    using ColorFormat = Pica::FramebufferRegs::ColorFormat;
    const auto fmt = fs_cfg.framebuffer.color_format.Value();
    if (!fs_cfg.framebuffer.truncate_color ||
        (fmt != ColorFormat::RGB5A1 && fmt != ColorFormat::RGBA4)) {
        fs_cfg.framebuffer.alphablend_enable.Assign(0);
    }
    fs_cfg.framebuffer.logic_op.Assign(Pica::FramebufferRegs::LogicOp::Copy);
    fs_cfg.framebuffer.requested_logic_op = Pica::FramebufferRegs::LogicOp::Copy;
    fs_cfg.framebuffer.requested_rgb_blend = {};
    fs_cfg.framebuffer.requested_alpha_blend = {};
}

struct PendingVSJob {
    bool active{false};
    bool is_mesh{false};
    u64 hash{};
    PicaVSConfig config{};
    ExtraVSConfig extra{};
    Pica::ProgramCode program_code{};
    Pica::SwizzleData swizzle_data{};
    u32 biggest_program_size{};
    u32 biggest_swizzle_size{};
    Pica::RegsInternal regs{};
};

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
          async_workers{std::max(std::thread::hardware_concurrency() / 2u, 2u), "MetalShaderWorker"} {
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

    ~Impl() = default;

    bool IsAsyncShaders() const {
        return Settings::values.async_shader_compilation.GetValue();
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

    id<MTLFunction> FindFragmentShader(u64 norm_hash) {
        std::shared_lock lock{cache_mutex};
        if (const auto it = fs_norm_cache.find(norm_hash); it != fs_norm_cache.end()) {
            return it->second;
        }
        return nil;
    }

    CompiledShader GetOrCompileVertexShader(const Pica::ShaderSetup& setup,
                                            const PicaVSConfig& config,
                                            const ExtraVSConfig& extra, bool save_to_disk,
                                            const Pica::RegsInternal* raw_regs) {
        const u64 full_key_hash = ComputeVSKeyHash(config, extra);
        if (id<MTLFunction> existing = FindVertexShader(full_key_hash); existing != nil) {
            return {existing, full_key_hash};
        }

        const std::string src = MSL::GenerateVertexShader(setup, config, extra);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        id<MTLFunction> func = nil;
        {
            std::shared_lock lock{cache_mutex};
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
                auto [it, inserted] = vs_source_cache.emplace(src_hash, func);
                if (!inserted) {
                    func = it->second;
                }
            }
        }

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
                                          bool save_to_disk, const Pica::RegsInternal* raw_regs) {
        const u64 full_key_hash = ComputeMeshKeyHash(config, sanitize_mul);
        if (id<MTLFunction> existing = FindMeshShader(full_key_hash); existing != nil) {
            return {existing, full_key_hash};
        }

        const std::string src = MSL::GenerateMeshShader(setup, config, true, sanitize_mul);
        const u64 src_hash = Common::ComputeHash64(src.data(), src.size());

        id<MTLFunction> func = nil;
        {
            std::shared_lock lock{cache_mutex};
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
                auto [it, inserted] = mesh_source_cache.emplace(src_hash, func);
                if (!inserted) {
                    func = it->second;
                }
            }
        }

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

    id<MTLFunction> CompileAndCacheFragmentShader(const Pica::Shader::FSConfig& norm_fs_cfg,
                                                  const MSL::MetalBlendConfig& norm_blend_cfg,
                                                  u64 raw_reg_hash, u64 norm_hash,
                                                  bool save_to_disk,
                                                  const Pica::RegsInternal* raw_regs) {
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

        {
            std::shared_lock lock{cache_mutex};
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
                auto [it, inserted] = fs_source_cache.emplace(src_hash, func);
                if (!inserted) {
                    func = it->second;
                }
            }
        }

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
                                              bool has_depth_attachment, bool save_to_disk) {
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
            raw_fs_cfg, blend_cfg, raw_reg_hash, norm_hash, save_to_disk, &regs);
        return {func, norm_hash};
    }

    id<MTLFunction> ResolvePendingVS(const PendingVSJob& job) {
        if (!job.active) {
            return nil;
        }
        if (id<MTLFunction> existing =
                job.is_mesh ? FindMeshShader(job.hash) : FindVertexShader(job.hash);
            existing != nil) {
            return existing;
        }
        Pica::ShaderSetup setup;
        setup.UpdateProgramCode(job.program_code, job.biggest_program_size);
        setup.UpdateSwizzleData(job.swizzle_data, job.biggest_swizzle_size);
        return job.is_mesh
                   ? GetOrCompileMeshShader(setup, job.config, accurate_mul, true, &job.regs).func
                   : GetOrCompileVertexShader(setup, job.config, job.extra, true, &job.regs).func;
    }

    id<MTLFunction> ResolvePendingFS(const PendingFSJob& job) {
        if (!job.active || !job.norm_fs_cfg.has_value()) {
            return nil;
        }
        return CompileAndCacheFragmentShader(*job.norm_fs_cfg, job.norm_blend_cfg,
                                             job.raw_reg_hash, job.norm_hash, true, &job.regs);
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
            archive_generation.fetch_add(1, std::memory_order_relaxed);
        } else if (arch_err != nil) {
            LOG_WARNING(Render_Metal, "Failed to add pipeline to MTLBinaryArchive: {}",
                        [[arch_err localizedDescription] UTF8String]);
        }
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
        });
    }

    id<MTLRenderPipelineState> BuildRenderPipeline(const PipelineInfo& info, id<MTLFunction> vs_func,
                                                   id<MTLFunction> fs_func,
                                                   bool record_in_archive = true) {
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

        if (record_in_archive) {
            RecordPipelineInArchive(desc);
        }

        return pso;
    }

    id<MTLRenderPipelineState> BuildMeshPipeline(const PipelineInfo& info,
                                                 id<MTLFunction> mesh_func,
                                                 id<MTLFunction> fs_func,
                                                 bool record_in_archive = true) {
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

        if (record_in_archive) {
            RecordPipelineInArchive(desc);
        }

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

    bool OpenBinaryArchive() {
        std::lock_guard lock{archive_mutex};
        binary_archive = nil;
        archive_dirty = false;
        if (!disk_cache.IsUsable()) {
            return false;
        }

        bool loaded_from_disk = false;
        MTLBinaryArchiveDescriptor* desc = [[MTLBinaryArchiveDescriptor alloc] init];
        if (disk_cache.ShouldLoadBinaryArchive()) {
            NSString* path =
                [NSString stringWithUTF8String:disk_cache.GetBinaryArchivePath().c_str()];
            desc.url = [NSURL fileURLWithPath:path];
            loaded_from_disk = true;
        }

        NSError* error = nil;
        binary_archive = [device.GetDevice() newBinaryArchiveWithDescriptor:desc error:&error];
        if (binary_archive == nil) {
            LOG_WARNING(Render_Metal, "Failed to open MTLBinaryArchive ({}), creating fresh archive",
                        error ? [[error localizedDescription] UTF8String] : "unknown");
            desc.url = nil;
            loaded_from_disk = false;
            binary_archive = [device.GetDevice() newBinaryArchiveWithDescriptor:desc error:&error];
        }
        return loaded_from_disk && binary_archive != nil;
    }

    void SaveArchiveLocked() {
        std::lock_guard lock{archive_mutex};
        if (!archive_dirty || binary_archive == nil || !disk_cache.IsUsable()) {
            return;
        }
        std::error_code ec;
        const auto archive_path = disk_cache.GetBinaryArchivePath();
        std::filesystem::create_directories(archive_path.parent_path(), ec);
        auto tmp_path = archive_path;
        tmp_path.replace_extension(".tmp.metallib");
        NSString* path = [NSString stringWithUTF8String:tmp_path.c_str()];
        NSURL* url = [NSURL fileURLWithPath:path];
        NSError* error = nil;
        if (![binary_archive serializeToURL:url error:&error]) {
            LOG_WARNING(Render_Metal, "Failed to serialize MTLBinaryArchive: {}",
                        error ? [[error localizedDescription] UTF8String] : "unknown");
            std::filesystem::remove(tmp_path, ec);
            return;
        }
        std::filesystem::rename(tmp_path, archive_path, ec);
        if (ec) {
            LOG_WARNING(Render_Metal, "Failed to replace MTLBinaryArchive ({}): {}",
                        archive_path.string(), ec.message());
            std::filesystem::remove(tmp_path, ec);
            return;
        }
        archive_dirty = false;
        flushed_generation.store(archive_generation.load(std::memory_order_acquire),
                                 std::memory_order_release);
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

    std::mutex disk_mutex;
    std::unordered_set<u64> recorded_vs_hashes;
    std::unordered_set<u64> recorded_mesh_hashes;
    std::unordered_set<u64> recorded_fs_hashes;
    std::unordered_set<PipelineHashKey, PipelineKeyHash, PipelineKeyEq> recorded_pipeline_keys;

    PendingVSJob pending_vs_job;
    PendingFSJob pending_fs_job;

    ShaderDiskCache disk_cache;
    std::mutex archive_mutex;
    id<MTLBinaryArchive> binary_archive = nil;
    bool archive_dirty{};
    std::atomic<u64> archive_generation{0};
    std::atomic<u64> flushed_generation{0};
    std::atomic<bool> save_in_flight{false};
    u64 last_seen_generation{};
    u32 quiet_archive_frames{};
    u32 dirty_archive_frames{};
    Common::ThreadWorker async_workers;
};

PipelineCache::PipelineCache(const Device& device, Scheduler& /*scheduler*/)
    : impl{std::make_unique<Impl>(device)} {}

PipelineCache::~PipelineCache() {
    if (impl) {
        impl->async_workers.WaitForRequests();
        impl->SaveArchiveLocked();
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
        impl->current_vs_hash = full_key_hash;
        impl->pending_vs_job.active = false;
        return true;
    }

    if (impl->IsAsyncShaders()) {
        impl->current_vs_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->pending_vs_job = PendingVSJob{
            .active = true,
            .is_mesh = false,
            .hash = full_key_hash,
            .config = config,
            .extra = extra,
            .program_code = setup.GetProgramCode(),
            .swizzle_data = setup.GetSwizzleData(),
            .biggest_program_size = setup.GetBiggestProgramSize(),
            .biggest_swizzle_size = setup.GetBiggestSwizzleSize(),
            .regs = regs,
        };
        return true;
    }

    const CompiledShader compiled =
        impl->GetOrCompileVertexShader(setup, config, extra, true, &regs);
    if (compiled.func == nil) {
        impl->pending_vs_job.active = false;
        return false;
    }

    impl->current_vs_func = compiled.func;
    impl->current_vs_hash = compiled.hash;
    impl->pending_vs_job.active = false;
    return true;
}

bool PipelineCache::UseProgrammableMeshShader(const Pica::RegsInternal& regs,
                                              Pica::ShaderSetup& setup) {
    const PicaVSConfig config{regs, setup};
    const u64 full_key_hash = Impl::ComputeMeshKeyHash(config, impl->accurate_mul);
    if (id<MTLFunction> func = impl->FindMeshShader(full_key_hash); func != nil) {
        impl->current_vs_func = func;
        impl->current_vs_hash = full_key_hash;
        impl->pending_vs_job.active = false;
        return true;
    }

    if (impl->IsAsyncShaders()) {
        impl->current_vs_func = nil;
        impl->current_vs_hash = full_key_hash;
        impl->pending_vs_job = PendingVSJob{
            .active = true,
            .is_mesh = true,
            .hash = full_key_hash,
            .config = config,
            .extra = {},
            .program_code = setup.GetProgramCode(),
            .swizzle_data = setup.GetSwizzleData(),
            .biggest_program_size = setup.GetBiggestProgramSize(),
            .biggest_swizzle_size = setup.GetBiggestSwizzleSize(),
            .regs = regs,
        };
        return true;
    }

    const CompiledShader compiled =
        impl->GetOrCompileMeshShader(setup, config, impl->accurate_mul, true, &regs);
    if (compiled.func == nil) {
        impl->pending_vs_job.active = false;
        return false;
    }

    impl->current_vs_func = compiled.func;
    impl->current_vs_hash = compiled.hash;
    impl->pending_vs_job.active = false;
    return true;
}

void PipelineCache::UseTrivialVertexShader() {
    impl->current_vs_func = impl->trivial_vs_func;
    impl->current_vs_hash = 0;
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

    impl->current_fs_func = impl->CompileAndCacheFragmentShader(
        raw_fs_cfg, blend_cfg, raw_reg_hash, norm_hash, true, &regs);
    impl->current_fs_hash = norm_hash;
    impl->pending_fs_job.active = false;
}

bool PipelineCache::BindPipeline(void* render_encoder, const PipelineInfo& info,
                                 const DynamicState& dynamic, bool wait_built) {
    if (render_encoder == nullptr ||
        (impl->current_vs_func == nil && !impl->pending_vs_job.active) ||
        (impl->current_fs_func == nil && !impl->pending_fs_job.active)) {
        return false;
    }

    const PipelineHashKey key{
        .vs_hash = impl->current_vs_hash,
        .fs_hash = impl->current_fs_hash,
        .vertex_layout_hash =
            (info.is_hw_vs && !info.is_mesh_shader) ? info.vertex_layout.Hash() : 0u,
        .blending = NormalizeBlendingForPipeline(info.blending, info.attachments),
        .attachments = info.attachments,
        .is_hw_vs = static_cast<u8>(info.is_hw_vs),
        .is_mesh_shader = static_cast<u8>(info.is_mesh_shader),
        ._pad0 = 0,
        ._pad1 = 0,
    };

    id<MTLRenderPipelineState> pso = nil;
    {
        std::shared_lock lock{impl->cache_mutex};
        if (const auto it = impl->pipeline_cache.find(key); it != impl->pipeline_cache.end()) {
            pso = it->second;
        }
    }

    if (pso == nil) {
        if (impl->IsAsyncShaders() && info.is_hw_vs && !wait_built) {
            bool should_queue = false;
            {
                std::unique_lock lock{impl->cache_mutex};
                should_queue = impl->pending_pipelines.insert(key).second;
            }
            if (should_queue) {
                id<MTLFunction> vs_func = impl->current_vs_func;
                id<MTLFunction> fs_func = impl->current_fs_func;
                PendingVSJob vs_job =
                    (vs_func == nil) ? impl->pending_vs_job : PendingVSJob{};
                PendingFSJob fs_job =
                    (fs_func == nil) ? impl->pending_fs_job : PendingFSJob{};
                Impl* impl_ptr = impl.get();
                impl_ptr->async_workers.QueueWork(
                    [impl_ptr, info, key, vs_func, fs_func, vs_job = std::move(vs_job),
                     fs_job = std::move(fs_job)]() {
                        @autoreleasepool {
                            id<MTLFunction> resolved_vs =
                                (vs_func != nil) ? vs_func : impl_ptr->ResolvePendingVS(vs_job);
                            id<MTLFunction> resolved_fs =
                                (fs_func != nil) ? fs_func : impl_ptr->ResolvePendingFS(fs_job);
                            id<MTLRenderPipelineState> compiled = nil;
                            if (resolved_vs != nil && resolved_fs != nil) {
                                compiled = info.is_mesh_shader
                                               ? impl_ptr->BuildMeshPipeline(info, resolved_vs,
                                                                             resolved_fs)
                                               : impl_ptr->BuildRenderPipeline(info, resolved_vs,
                                                                               resolved_fs);
                            }
                            {
                                std::unique_lock lock{impl_ptr->cache_mutex};
                                if (compiled != nil) {
                                    impl_ptr->pipeline_cache.emplace(key, compiled);
                                }
                                impl_ptr->pending_pipelines.erase(key);
                            }
                            if (compiled != nil) {
                                impl_ptr->SavePipelineEntryToDisk(key, info);
                            }
                        }
                    });
            }
            return false;
        }

        if (impl->current_vs_func == nil && impl->pending_vs_job.active) {
            impl->current_vs_func = impl->ResolvePendingVS(impl->pending_vs_job);
            impl->pending_vs_job.active = false;
        }
        if (impl->current_fs_func == nil && impl->pending_fs_job.active) {
            impl->current_fs_func = impl->ResolvePendingFS(impl->pending_fs_job);
            impl->pending_fs_job.active = false;
        }
        if (impl->current_vs_func == nil || impl->current_fs_func == nil) {
            return false;
        }

        pso = info.is_mesh_shader
                  ? impl->BuildMeshPipeline(info, impl->current_vs_func, impl->current_fs_func)
                  : impl->BuildRenderPipeline(info, impl->current_vs_func, impl->current_fs_func);
        if (pso == nil) {
            return false;
        }
        {
            std::unique_lock lock{impl->cache_mutex};
            impl->pipeline_cache.emplace(key, pso);
        }
        impl->SavePipelineEntryToDisk(key, info);
    }

    id<MTLRenderCommandEncoder> encoder = (__bridge id<MTLRenderCommandEncoder>)render_encoder;
    if (encoder == nil) {
        return false;
    }

    [encoder setRenderPipelineState:pso];

    const DepthStencilState ds_effective =
        NormalizeDepthStencilState(info.depth_stencil, info.attachments);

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

    {
        std::lock_guard lock{impl->disk_mutex};
        impl->recorded_vs_hashes.clear();
        impl->recorded_mesh_hashes.clear();
        impl->recorded_fs_hashes.clear();
        impl->recorded_pipeline_keys.clear();
    }
    impl->archive_generation.store(0, std::memory_order_relaxed);
    impl->flushed_generation.store(0, std::memory_order_relaxed);
    impl->last_seen_generation = 0;
    impl->quiet_archive_frames = 0;
    impl->dirty_archive_frames = 0;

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
    const bool archive_loaded = impl->OpenBinaryArchive();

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
            impl->async_workers.QueueWork([this, entry, &stop_loading, &callback, &callback_mutex,
                                           &decompiled, total = shader_entries.size()]() {
                if (stop_loading) {
                    return;
                }
                @autoreleasepool {
                    if (entry->type == CachedShaderEntry::Type::VS ||
                        entry->type == CachedShaderEntry::Type::Mesh) {
                        Pica::ShaderSetup setup;
                        Pica::ProgramCode code{};
                        Pica::SwizzleData swizzle{};
                        const u32 code_len =
                            static_cast<u32>(std::min(entry->program_code.size(), code.size()));
                        const u32 swizzle_len =
                            static_cast<u32>(std::min(entry->swizzle_data.size(), swizzle.size()));
                        std::copy_n(entry->program_code.begin(), code_len, code.begin());
                        std::copy_n(entry->swizzle_data.begin(), swizzle_len, swizzle.begin());
                        setup.UpdateProgramCode(code, code_len);
                        setup.UpdateSwizzleData(swizzle, swizzle_len);

                        const PicaVSConfig vs_cfg{entry->regs, setup};
                        if (entry->type == CachedShaderEntry::Type::Mesh) {
                            if (impl->device.SupportsMeshShaders()) {
                                const auto compiled = impl->GetOrCompileMeshShader(
                                    setup, vs_cfg, impl->accurate_mul, false, nullptr);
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
                                setup, vs_cfg, extra, false, nullptr);
                            if (compiled.func != nil) {
                                std::lock_guard lock{impl->disk_mutex};
                                impl->recorded_vs_hashes.insert(compiled.hash);
                            }
                        }
                    } else if (entry->type == CachedShaderEntry::Type::FS) {
                        const auto compiled = impl->GetOrCompileFragmentShader(
                            entry->regs, entry->has_color_attachment != 0,
                            entry->has_depth_attachment != 0, false);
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

        const bool record_in_archive = !archive_loaded;
        std::atomic<std::size_t> built{0};
        for (const CachedShaderEntry* entry : pipeline_entries) {
            impl->async_workers.QueueWork([this, entry, record_in_archive, &stop_loading, &callback,
                                           &callback_mutex, &built,
                                           total = pipeline_entries.size()]() {
                if (stop_loading) {
                    return;
                }
                @autoreleasepool {
                    if (entry->is_mesh_shader == 0 || impl->device.SupportsMeshShaders()) {
                        id<MTLFunction> vs_func = nil;
                        if (entry->vs_hash == 0) {
                            vs_func = impl->trivial_vs_func;
                        } else if (entry->is_mesh_shader != 0) {
                            vs_func = impl->FindMeshShader(entry->vs_hash);
                        } else {
                            vs_func = impl->FindVertexShader(entry->vs_hash);
                        }
                        id<MTLFunction> fs_func = impl->FindFragmentShader(entry->fs_hash);

                        if (vs_func != nil && fs_func != nil) {
                            const PipelineInfo info{
                                .vertex_layout = entry->vertex_layout,
                                .rasterization = {},
                                .depth_stencil = {},
                                .blending = NormalizeBlendingForPipeline(entry->blending,
                                                                         entry->attachments),
                                .attachments = entry->attachments,
                                .is_hw_vs = entry->is_hw_vs != 0,
                                .is_mesh_shader = entry->is_mesh_shader != 0,
                            };
                            const PipelineHashKey key{
                                .vs_hash = entry->vs_hash,
                                .fs_hash = entry->fs_hash,
                                .vertex_layout_hash = (info.is_hw_vs && !info.is_mesh_shader)
                                                          ? info.vertex_layout.Hash()
                                                          : 0u,
                                .blending = info.blending,
                                .attachments = info.attachments,
                                .is_hw_vs = entry->is_hw_vs,
                                .is_mesh_shader = entry->is_mesh_shader,
                                ._pad0 = 0,
                                ._pad1 = 0,
                            };

                            {
                                std::lock_guard lock{impl->disk_mutex};
                                impl->recorded_pipeline_keys.insert(key);
                            }

                            bool already_cached = false;
                            {
                                std::shared_lock lock{impl->cache_mutex};
                                already_cached = impl->pipeline_cache.contains(key);
                            }
                            if (!already_cached) {
                                id<MTLRenderPipelineState> pso =
                                    info.is_mesh_shader
                                        ? impl->BuildMeshPipeline(info, vs_func, fs_func,
                                                                  record_in_archive)
                                        : impl->BuildRenderPipeline(info, vs_func, fs_func,
                                                                    record_in_archive);
                                if (pso != nil) {
                                    std::unique_lock lock{impl->cache_mutex};
                                    impl->pipeline_cache.emplace(key, pso);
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
        if (!archive_loaded && !stop_loading) {
            impl->SaveArchiveLocked();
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

void PipelineCache::TickFrame() {
    if (!impl->disk_cache.IsUsable()) {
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
    impl_ptr->async_workers.QueueWork([impl_ptr]() {
        @autoreleasepool {
            impl_ptr->SaveArchiveLocked();
        }
        impl_ptr->save_in_flight.store(false, std::memory_order_release);
    });
}

} // namespace Metal
