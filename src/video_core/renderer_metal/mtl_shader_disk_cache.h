// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <filesystem>
#include <functional>
#include <string>
#include <vector>
#include "common/common_types.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Metal {

struct CachedShaderEntry {
    enum class Type : u32 {
        VS = 0,
        FS = 1,
        Mesh = 2,
        Pipeline = 3,
        MeshGS = 4,
    };

    Type type{};
    Pica::RegsInternal regs{};
    std::vector<u32> program_code;
    std::vector<u32> swizzle_data;
    std::vector<u32> gs_program_code;
    std::vector<u32> gs_swizzle_data;
    std::array<Common::Vec4<u8>, 4> gs_int_uniforms{};
    std::array<Pica::Shader::Generator::AttribLoadFlags, 16> load_flags{};
    u8 has_color_attachment{1};
    u8 has_depth_attachment{1};
    // Compile-time constant bool-uniform specialization used for the VS / MeshVS shader.
    // Zero means the generic (unspecialized) shader.
    u16 const_bool_mask{};
    u16 const_bool_values{};
    u16 gs_const_bool_mask{};
    u16 gs_const_bool_values{};

    u64 vs_hash{};
    u64 fs_hash{};
    VertexLayout vertex_layout{};
    BlendingState blending{};
    AttachmentInfo attachments{};
    u8 is_hw_vs{};
    u8 is_mesh_shader{};
    u8 is_mesh_gs{};
    u8 mesh_gs_uses_object{};
    u32 mesh_gs_payload_bytes{};
};

/**
 * Manages disk persistence for Metal shader caches under `<ShaderDir>/metal/pipeline/`:
 *  - Per-title transferable shader metadata (`<title_id>.mtlc`) recording encountered
 *    PICA VS/FS configs for pre-warming on startup.
 *  - Per-title crash lock (`<title_id>.lock`) protecting against bad driver caches.
 *  - Native `MTLBinaryArchive` file path (`<title_id>.metallib`) for compiled GPU binaries.
 */
class ShaderDiskCache {
public:
    ShaderDiskCache() = default;

    void SetTitleID(u64 title_id);

    u64 GetTitleID() const {
        return title_id;
    }

    bool IsUsable() const;
    bool LoadCacheCrashed(u64 check_title_id) const;

    struct ArchiveShardInventory {
        std::vector<std::filesystem::path> files;
        u32 next_render_shard{};
        u32 next_mesh_shard{};
    };

    std::filesystem::path GetBinaryArchivePath() const;
    std::filesystem::path GetRenderShardPath(u32 shard_index) const;
    std::filesystem::path GetMeshShardPath(u32 shard_index) const;
    std::filesystem::path GetMTL4ArchiveShardPath(u32 shard_index) const;
    ArchiveShardInventory DiscoverBinaryArchiveShards() const;
    ArchiveShardInventory DiscoverMTL4ArchiveShards() const;
    void RemoveBinaryArchives() const;
    bool ShouldLoadBinaryArchive() const;

    std::vector<CachedShaderEntry> LoadEntries();
    void SaveEntry(const CachedShaderEntry& entry);

    void BeginLoadGuard() const;
    void EndLoadGuard() const;

private:
    std::filesystem::path GetCacheDir() const;
    std::filesystem::path GetMetadataPath() const;
    std::filesystem::path GetLockPath() const;

    u64 title_id{};
    bool validated{};
};

} // namespace Metal
