// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Metal/Metal.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include "common/alignment.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/loader/loader.h"
#include "core/memory.h"
#include "video_core/pica/pica_core.h"
#include "video_core/rasterizer_cache/utils.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/pica_to_mtl.h"
#include "video_core/renderer_metal/renderer_metal.h"
#include "video_core/texture/texture_decode.h"

namespace Metal {

namespace {

using TriangleTopology = Pica::PipelineRegs::TriangleTopology;
using VideoCore::SurfaceType;
using namespace Common::Literals;
using namespace Pica::Shader::Generator;

constexpr u64 STREAM_BUFFER_SIZE = 64_MiB;
constexpr u64 UNIFORM_BUFFER_SIZE = 8_MiB;
constexpr u64 TEXTURE_BUFFER_SIZE = 2_MiB;
constexpr u32 VERTEX_STRIDE_ALIGNMENT = 4u;

u64 ComputeAlignedLoaderBytes(u32 byte_count, u32 vertex_num) {
    const u32 aligned_stride = Common::AlignUp<u32>(byte_count, VERTEX_STRIDE_ALIGNMENT);
    return Common::AlignUp<u64>(static_cast<u64>(aligned_stride) * vertex_num, 4ull);
}

struct IndexDrawParams {
    bool is_indexed{};
    u32 count{};
    u64 index_offset{};
    MTLIndexType index_type{MTLIndexTypeUInt16};
    MTLPrimitiveType primitive_type{MTLPrimitiveTypeTriangle};
    s32 base_vertex{};
};

} // namespace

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
      texture_lf_buffer{device_, scheduler_, TEXTURE_BUFFER_SIZE, "MetalTextureLFBuffer", false} {
    uniform_buffer_alignment = device.GetUniformBufferAlignment();
    uniform_size_aligned_vs_pica =
        Common::AlignUp<u32>(sizeof(VSPicaUniformData), uniform_buffer_alignment);
    uniform_size_aligned_vs = Common::AlignUp<u32>(sizeof(VSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_fs = Common::AlignUp<u32>(sizeof(FSUniformData), uniform_buffer_alignment);
    uniform_size_aligned_mesh =
        Common::AlignUp<u32>(sizeof(MSL::MeshDrawUniforms), uniform_buffer_alignment);
}

RasterizerMetal::~RasterizerMetal() = default;

void RasterizerMetal::TickFrame() {
    res_cache.TickFrame();
    pipeline_cache.TickFrame();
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

void RasterizerMetal::SyncDrawState() {
    SyncDrawUniforms();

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

void RasterizerMetal::SetupVertexArray() {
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

    // Account for SetupFixedAttribs 16-byte alignment and up to 17 fixed Vec4f attributes.
    const u64 exact_alloc =
        Common::AlignUp<u64>(loader_bytes, 16ull) + 17ull * sizeof(Common::Vec4f);
    auto [array_ptr, array_offset, _] = stream_buffer.Map(exact_alloc, 16);

    VertexLayout& layout = pipeline_info.vertex_layout;
    layout.binding_count = 0;
    layout.attribute_count = 16;
    enable_attributes.fill(false);

    u64 buffer_offset = 0;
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

        const PAddr data_addr =
            base_address + loader.data_offset + (vs_input_index_min * loader.byte_count);
        const u32 data_size = loader.byte_count * vertex_num;
        res_cache.FlushRegion(data_addr, data_size);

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

        VertexBinding& binding = layout.bindings[layout.binding_count];
        binding.binding.Assign(layout.binding_count);
        binding.fixed.Assign(0);
        binding.byte_count.Assign(loader.byte_count);

        binding_offsets[layout.binding_count++] = array_offset + buffer_offset;
        buffer_offset += ComputeAlignedLoaderBytes(loader.byte_count, vertex_num);
    }

    SetupFixedAttribs(array_ptr, array_offset, buffer_offset);
    stream_buffer.Commit(buffer_offset);
}

void RasterizerMetal::SetupFixedAttribs(u8* mapped_base, u64 buffer_base_offset,
                                        u64& buffer_offset) {
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    VertexLayout& layout = pipeline_info.vertex_layout;

    buffer_offset = Common::AlignUp<u64>(buffer_offset, 16ull);
    u8* fixed_ptr = mapped_base + buffer_offset;
    binding_offsets[layout.binding_count] = buffer_base_offset + buffer_offset;

    static constexpr Common::Vec4f default_attrib{0.f, 0.f, 0.f, 1.f};
    std::memcpy(fixed_ptr, default_attrib.AsArray(), sizeof(Common::Vec4f));

    u32 offset = sizeof(Common::Vec4f);
    for (u32 i = 0; i < 16; ++i) {
        if (vertex_attributes.IsDefaultAttribute(i)) {
            const u32 reg = regs.vs.GetRegisterForAttribute(i);
            if (!enable_attributes[reg]) {
                const auto& attr = pica.input_default_attributes[i];
                const std::array data{attr.x.ToFloat32(), attr.y.ToFloat32(), attr.z.ToFloat32(),
                                      attr.w.ToFloat32()};
                std::memcpy(fixed_ptr + offset, data.data(), sizeof(data));

                VertexAttribute& attribute = layout.attributes[reg];
                attribute.binding.Assign(layout.binding_count);
                attribute.location.Assign(reg);
                attribute.offset.Assign(offset);
                attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
                attribute.size.Assign(4);

                offset += sizeof(data);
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
    binding.byte_count.Assign(offset);

    std::fill(layout.bindings.begin() + layout.binding_count, layout.bindings.end(),
              VertexBinding{});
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

void RasterizerMetal::UploadUniforms(bool accelerate_draw,
                                     const MSL::MeshDrawUniforms* mesh_uniforms) {
    const bool sync_vs_pica = accelerate_draw && pica.vs_setup.uniforms_dirty;
    if (!sync_vs_pica && !vs_data_dirty && !fs_data_dirty && mesh_uniforms == nullptr) {
        return;
    }

    const u32 total_size =
        uniform_size_aligned_vs_pica + uniform_size_aligned_vs + uniform_size_aligned_fs +
        (mesh_uniforms != nullptr ? uniform_size_aligned_mesh : 0u);
    auto [uniforms, offset, invalidate] =
        uniform_buffer.Map(total_size, uniform_buffer_alignment);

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

    if (sync_vs_pica || invalidate) {
        VSPicaUniformData vs_uniforms;
        vs_uniforms.SetFromRegs(pica.vs_setup);
        std::memcpy(uniforms + used_bytes, &vs_uniforms, sizeof(vs_uniforms));
        vs_pica_uniform_offset = offset + used_bytes;
        pica.vs_setup.uniforms_dirty = false;
        used_bytes += uniform_size_aligned_vs_pica;
    }

    if (mesh_uniforms != nullptr) {
        std::memcpy(uniforms + used_bytes, mesh_uniforms, sizeof(*mesh_uniforms));
        mesh_uniform_offset = offset + used_bytes;
        used_bytes += uniform_size_aligned_mesh;
    }

    uniform_buffer.Commit(used_bytes);
}

bool RasterizerMetal::AccelerateDrawBatch(bool is_indexed) {
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        if (regs.pipeline.gs_config.mode != Pica::PipelineRegs::GSMode::Point) {
            return false;
        }
        if (regs.pipeline.triangle_topology != TriangleTopology::Shader) {
            return false;
        }
    }

    return Draw(true, is_indexed);
}

void RasterizerMetal::DrawTriangles() {
    if (vertex_batch.empty()) {
        return;
    }
    Draw(false, false);
}

bool RasterizerMetal::Draw(bool accelerate, bool is_indexed) {
    const bool use_mesh =
        accelerate && regs.lighting.disable == 0 && pipeline_cache.SupportsMeshShaders();
    pipeline_info.is_hw_vs = accelerate;
    pipeline_info.is_mesh_shader = use_mesh;

    if (accelerate) {
        vertex_info = AnalyzeVertexArray(is_indexed, VERTEX_STRIDE_ALIGNMENT);
        if (vertex_info.Invalid()) {
            return true;
        }
        SetupVertexArray();
        const bool vs_ready =
            use_mesh ? pipeline_cache.UseProgrammableMeshShader(regs, pica.vs_setup)
                     : pipeline_cache.UseProgrammableVertexShader(regs, pica.vs_setup,
                                                                  pipeline_info.vertex_layout);
        if (!vs_ready) {
            return false;
        }
    } else {
        pipeline_cache.UseTrivialVertexShader();
    }

    SyncDrawState();

    if (!accelerate) {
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

    Surface& null_2d = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID);
    Surface& null_cube = res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID);
    Sampler& null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID);
    shadow_handles.fill(null_2d.Handle());

    for (u32 i = 0; i < 3; ++i) {
        const auto& tex = pica_textures[i];
        if (!tex.enabled) {
            const bool is_cube =
                (i == 0 && (tex.config.type == TextureType::TextureCube ||
                            tex.config.type == TextureType::ShadowCube));
            tex_handles[i] = is_cube ? null_cube.Handle() : null_2d.Handle();
            samp_handles[i] = null_sampler.Handle();
            continue;
        }

        if (i == 0 && tex.config.type == TextureType::Shadow2D) {
            Surface& shadow_surf = res_cache.GetTextureSurface(tex);
            shadow_surf.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
            tex_handles[0] = null_2d.Handle();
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
            tex_handles[0] = null_2d.Handle();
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
            !framebuffer->shadow_rendering && framebuffer->ColorTexture() == surf.Handle();
        tex_handles[i] = is_feedback ? surf.CopyHandle() : surf.Handle();
        samp_handles[i] = res_cache.GetSampler(tex.config).Handle();
    }

    if (framebuffer->shadow_rendering) {
        Surface& shadow_target = res_cache.GetSurface(framebuffer->color_id);
        shadow_handles[0] = shadow_target.Handle();
    }

    id<MTLTexture> color_copy_tex = null_2d.Handle();
    if (!framebuffer->shadow_rendering && pipeline_info.blending.shader_blend_or_logic_op &&
        !pipeline_cache.UsesFramebufferFetch() && framebuffer->color_id != VideoCore::SurfaceId{}) {
        color_copy_tex = res_cache.GetSurface(framebuffer->color_id).CopyHandle();
    }

    pipeline_cache.UseFragmentShader(regs, has_color_att, has_depth_att);
    SyncAndUploadLUTs();
    SyncAndUploadLUTsLF();

    // Prepare Index / Software Vertex Buffers and Mesh Uniforms before BeginRenderPass (no buffer allocs mid-pass)
    IndexDrawParams draw_params{};
    MSL::MeshDrawUniforms mesh_uniforms{};
    u64 sw_vbo_offset{};
    u32 sw_vertex_count{};
    if (accelerate) {
        const auto topology = regs.pipeline.triangle_topology.Value();
        const u32 num_vertices = regs.pipeline.num_vertices;
        if (is_indexed) {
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
                if (topology == TriangleTopology::Strip) {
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
            if (topology == TriangleTopology::Strip) {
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

    if (use_mesh) {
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

    UploadUniforms(accelerate, use_mesh ? &mesh_uniforms : nullptr);

    // Build Metal RenderPassDescriptor
    MTLRenderPassDescriptor* rp_desc = [MTLRenderPassDescriptor renderPassDescriptor];
    RenderPassKey rp_key{};
    u32 rt_width = draw_rect.right;
    u32 rt_height = draw_rect.top;

    if (!framebuffer->shadow_rendering) {
        if (framebuffer->ColorTexture() != nil) {
            rp_desc.colorAttachments[0].texture = framebuffer->ColorTexture();
            rp_desc.colorAttachments[0].loadAction = MTLLoadActionLoad;
            rp_desc.colorAttachments[0].storeAction = MTLStoreActionStore;
            rp_key.color.texture = (__bridge void*)framebuffer->ColorTexture();
            rt_width = static_cast<u32>(framebuffer->ColorTexture().width);
            rt_height = static_cast<u32>(framebuffer->ColorTexture().height);
        }
        if (framebuffer->DepthTexture() != nil) {
            rp_desc.depthAttachment.texture = framebuffer->DepthTexture();
            rp_desc.depthAttachment.loadAction = MTLLoadActionLoad;
            rp_desc.depthAttachment.storeAction = MTLStoreActionStore;
            rp_key.depth.texture = (__bridge void*)framebuffer->DepthTexture();
            rt_width = static_cast<u32>(framebuffer->DepthTexture().width);
            rt_height = static_cast<u32>(framebuffer->DepthTexture().height);
            if (framebuffer->DepthTexture().pixelFormat == MTLPixelFormatDepth32Float_Stencil8) {
                rp_desc.stencilAttachment.texture = framebuffer->DepthTexture();
                rp_desc.stencilAttachment.loadAction = MTLLoadActionLoad;
                rp_desc.stencilAttachment.storeAction = MTLStoreActionStore;
                rp_key.stencil.texture = (__bridge void*)framebuffer->DepthTexture();
            }
        }
    } else {
        Surface& shadow_surf = res_cache.GetSurface(framebuffer->color_id);
        rt_width = static_cast<u32>(shadow_surf.Handle().width);
        rt_height = static_cast<u32>(shadow_surf.Handle().height);
        rp_desc.renderTargetWidth = rt_width;
        rp_desc.renderTargetHeight = rt_height;
        rp_desc.defaultRasterSampleCount = 1;
        rp_key.color.texture = (__bridge void*)shadow_surf.Handle();
    }

    for (const auto& [viewport, rect] : fb_helper.Placements()) {
        const u32 sc_x = std::min<u32>(rect.left, rt_width);
        const u32 sc_y = std::min<u32>(rect.bottom, rt_height);
        const u32 sc_w = std::min<u32>(rect.GetWidth(), rt_width - sc_x);
        const u32 sc_h = std::min<u32>(rect.GetHeight(), rt_height - sc_y);
        if (sc_w == 0 || sc_h == 0) {
            continue;
        }

        id<MTLRenderCommandEncoder> encoder =
            scheduler.BeginRenderPass(rp_key, rp_desc, !framebuffer->shadow_rendering);
        if (encoder == nil) {
            continue;
        }

        const bool wait_built = !accelerate || regs.pipeline.num_vertices <= 6;
        if (!pipeline_cache.BindPipeline((__bridge void*)encoder, pipeline_info, dynamic_info,
                                         wait_built)) {
            continue;
        }

        const bool push_debug =
            Settings::values.renderer_debug.GetValue() || device.IsCaptureInProgress();
        if (push_debug) {
            NSString* label = framebuffer->shadow_rendering
                                  ? (use_mesh ? @"PicaShadowMeshDraw" : @"PicaShadowDraw")
                                  : (use_mesh ? @"PicaMeshDraw"
                                              : (accelerate ? @"PicaHWVSDraw" : @"PicaSWVSDraw"));
            [encoder pushDebugGroup:label];
        }

        const MTLViewport mtl_viewport{
            .originX = static_cast<double>(viewport.x),
            .originY = static_cast<double>(viewport.y),
            .width = static_cast<double>(viewport.width),
            .height = static_cast<double>(viewport.height),
            .znear = 0.0,
            .zfar = 1.0,
        };
        const MTLScissorRect mtl_scissor{sc_x, sc_y, sc_w, sc_h};
        [encoder setViewport:mtl_viewport];
        [encoder setScissorRect:mtl_scissor];

        // Bind UBOs, LUTs, Textures, Samplers
        [encoder setFragmentBuffer:uniform_buffer.GetBuffer() offset:fs_uniform_offset atIndex:0];
        [encoder setFragmentBuffer:texture_lf_buffer.GetBuffer() offset:0 atIndex:1];
        [encoder setFragmentBuffer:texture_buffer.GetBuffer() offset:0 atIndex:2];
        [encoder setFragmentBuffer:texture_buffer.GetBuffer() offset:0 atIndex:3];

        for (u32 i = 0; i < 3; ++i) {
            [encoder setFragmentTexture:tex_handles[i] atIndex:i];
            [encoder setFragmentSamplerState:samp_handles[i] atIndex:i];
        }
        for (u32 f = 0; f < 6; ++f) {
            [encoder setFragmentTexture:shadow_handles[f] atIndex:3 + f];
        }
        if (!pipeline_cache.UsesFramebufferFetch()) {
            [encoder setFragmentTexture:color_copy_tex atIndex:9];
        }

        if (use_mesh) {
            for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                [encoder setMeshBuffer:stream_buffer.GetBuffer()
                                offset:binding_offsets[b]
                               atIndex:b];
            }
            for (u32 b = pipeline_info.vertex_layout.binding_count; b < 13; ++b) {
                [encoder setMeshBuffer:uniform_buffer.GetBuffer() offset:0 atIndex:b];
            }
            [encoder setMeshBuffer:uniform_buffer.GetBuffer() offset:vs_uniform_offset atIndex:16];
            [encoder setMeshBuffer:uniform_buffer.GetBuffer()
                            offset:vs_pica_uniform_offset
                           atIndex:17];
            [encoder setMeshBuffer:uniform_buffer.GetBuffer()
                            offset:mesh_uniform_offset
                           atIndex:18];
            [encoder setMeshBuffer:draw_params.is_indexed ? stream_buffer.GetBuffer()
                                                          : uniform_buffer.GetBuffer()
                            offset:draw_params.is_indexed ? draw_params.index_offset : 0
                           atIndex:19];
            [encoder
                   drawMeshThreadgroups:MTLSizeMake((mesh_uniforms.triangle_count + 31u) / 32u, 1, 1)
            threadsPerObjectThreadgroup:MTLSizeMake(1, 1, 1)
              threadsPerMeshThreadgroup:MTLSizeMake(32, 1, 1)];
        } else if (accelerate) {
            [encoder setVertexBuffer:uniform_buffer.GetBuffer() offset:vs_uniform_offset atIndex:16];
            [encoder setVertexBuffer:uniform_buffer.GetBuffer()
                              offset:vs_pica_uniform_offset
                             atIndex:17];
            for (u32 b = 0; b < pipeline_info.vertex_layout.binding_count; ++b) {
                [encoder setVertexBuffer:stream_buffer.GetBuffer()
                                  offset:binding_offsets[b]
                                 atIndex:b];
            }
            if (draw_params.is_indexed) {
                [encoder drawIndexedPrimitives:draw_params.primitive_type
                                    indexCount:draw_params.count
                                     indexType:draw_params.index_type
                                   indexBuffer:stream_buffer.GetBuffer()
                             indexBufferOffset:draw_params.index_offset
                                 instanceCount:1
                                    baseVertex:draw_params.base_vertex
                                  baseInstance:0];
            } else {
                [encoder drawPrimitives:draw_params.primitive_type
                            vertexStart:0
                            vertexCount:draw_params.count];
            }
        } else {
            [encoder setVertexBuffer:uniform_buffer.GetBuffer() offset:vs_uniform_offset atIndex:16];
            [encoder setVertexBuffer:stream_buffer.GetBuffer() offset:sw_vbo_offset atIndex:0];
            [encoder drawPrimitives:MTLPrimitiveTypeTriangle
                        vertexStart:0
                        vertexCount:sw_vertex_count];
        }

        if (push_debug) {
            [encoder popDebugGroup];
        }
    }

    if (framebuffer->shadow_rendering) {
        // Flush shadow render-pass writes before subsequent lighting passes sample the shadow buffer
        scheduler.EndEncoding();
    }

    if (framebuffer->color_id != VideoCore::SurfaceId{}) {
        Surface& color_surface = res_cache.GetSurface(framebuffer->color_id);
        if (color_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(color_surface, framebuffer->color_level);
        }
    }
    if (framebuffer->depth_id != VideoCore::SurfaceId{}) {
        Surface& depth_surface = res_cache.GetSurface(framebuffer->depth_id);
        if (depth_surface.GetSampleCount() > 1) {
            runtime.ResolveTexture(depth_surface, framebuffer->depth_level);
        }
    }

    if (!accelerate) {
        vertex_batch.clear();
    }
    return true;
}

void RasterizerMetal::FlushAll() {
    res_cache.FlushAll();
}

void RasterizerMetal::FlushRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
}

void RasterizerMetal::InvalidateRegion(PAddr addr, u32 size) {
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::ClearAll(bool flush) {
    res_cache.ClearAll(flush);
}

bool RasterizerMetal::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateDisplayTransfer(config);
}

bool RasterizerMetal::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateTextureCopy(config);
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
    const u32 scaled_width = src_surface.GetScaledWidth();
    const u32 scaled_height = src_surface.GetScaledHeight();

    screen_info.SetDisplayTexture(src_surface.Handle());
    screen_info.width = src_rect.GetWidth();
    screen_info.height = src_rect.GetHeight();
    screen_info.texcoords = Common::Rectangle<f32>{
        static_cast<f32>(src_rect.bottom) / static_cast<f32>(scaled_height),
        static_cast<f32>(src_rect.left) / static_cast<f32>(scaled_width),
        static_cast<f32>(src_rect.top) / static_cast<f32>(scaled_height),
        static_cast<f32>(src_rect.right) / static_cast<f32>(scaled_width),
    };
    return true;
}

} // namespace Metal
