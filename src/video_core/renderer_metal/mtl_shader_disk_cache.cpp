// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <charconv>
#include <cstring>
#include <string_view>
#include <fmt/format.h>
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "video_core/renderer_metal/mtl_shader_disk_cache.h"

namespace Metal {

namespace {

constexpr u32 CACHE_MAGIC = 0x4C544D41; // 'AMTL'
constexpr u32 CACHE_VERSION = 10;

struct CacheHeader {
    u32 magic;
    u32 version;
    std::array<char, 64> scm_cache_version;
};

struct SerializedPipeline {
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
    u32 _pad0{};
};
static_assert(std::has_unique_object_representations_v<SerializedPipeline>);
static_assert(sizeof(CachedShaderEntry::load_flags) == 64);

bool ReadCodePair(FileUtil::IOFile& file, std::vector<u32>& code, std::vector<u32>& swizzle) {
    u32 code_len{};
    u32 swizzle_len{};
    if (file.ReadBytes(&code_len, sizeof(code_len)) != sizeof(code_len) ||
        file.ReadBytes(&swizzle_len, sizeof(swizzle_len)) != sizeof(swizzle_len) ||
        code_len > Pica::MAX_PROGRAM_CODE_LENGTH ||
        swizzle_len > Pica::MAX_SWIZZLE_DATA_LENGTH) {
        return false;
    }
    code.resize(code_len);
    swizzle.resize(swizzle_len);
    return (code_len == 0 || file.ReadArray(code.data(), code_len) == code_len) &&
           (swizzle_len == 0 || file.ReadArray(swizzle.data(), swizzle_len) == swizzle_len);
}

void WriteCodePair(FileUtil::IOFile& file, const std::vector<u32>& code,
                   const std::vector<u32>& swizzle) {
    const u32 code_len = static_cast<u32>(code.size());
    const u32 swizzle_len = static_cast<u32>(swizzle.size());
    file.WriteBytes(&code_len, sizeof(code_len));
    file.WriteBytes(&swizzle_len, sizeof(swizzle_len));
    if (code_len > 0) {
        file.WriteArray(code.data(), code_len);
    }
    if (swizzle_len > 0) {
        file.WriteArray(swizzle.data(), swizzle_len);
    }
}

std::array<char, 64> MakeScmCacheVersion() {
    std::array<char, 64> out{};
    const std::size_t len = std::min(std::strlen(Common::g_shader_cache_version), out.size() - 1);
    std::memcpy(out.data(), Common::g_shader_cache_version, len);
    return out;
}

} // namespace

void ShaderDiskCache::SetTitleID(u64 id) {
    title_id = id;
    validated = false;
}

bool ShaderDiskCache::IsUsable() const {
    return title_id != 0 && Settings::values.use_hw_shader && Settings::values.use_disk_shader_cache;
}

std::filesystem::path ShaderDiskCache::GetCacheDir() const {
    return FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir) + "metal/pipeline";
}

std::filesystem::path ShaderDiskCache::GetMetadataPath() const {
    return GetCacheDir() / fmt::format("{:016X}.mtlc", title_id);
}

std::filesystem::path ShaderDiskCache::GetBinaryArchivePath() const {
    return GetCacheDir() / fmt::format("{:016X}.metallib", title_id);
}

std::filesystem::path ShaderDiskCache::GetRenderShardPath(u32 shard_index) const {
    if (shard_index == 0) {
        return GetBinaryArchivePath();
    }
    return GetCacheDir() / fmt::format("{:016X}.part{}.metallib", title_id, shard_index);
}

std::filesystem::path ShaderDiskCache::GetMeshShardPath(u32 shard_index) const {
    if (shard_index == 0) {
        return GetCacheDir() / fmt::format("{:016X}.mesh.metallib", title_id);
    }
    return GetCacheDir() / fmt::format("{:016X}.mesh.part{}.metallib", title_id, shard_index);
}

std::filesystem::path ShaderDiskCache::GetMTL4ArchiveShardPath(u32 shard_index) const {
    if (shard_index == 0) {
        return GetCacheDir() / fmt::format("{:016X}.mtl4archive", title_id);
    }
    return GetCacheDir() / fmt::format("{:016X}.part{}.mtl4archive", title_id, shard_index);
}

ShaderDiskCache::ArchiveShardInventory ShaderDiskCache::DiscoverMTL4ArchiveShards() const {
    ArchiveShardInventory inv{};
    if (title_id == 0) {
        return inv;
    }
    std::error_code ec;
    const auto dir = GetCacheDir();
    if (!std::filesystem::exists(dir, ec)) {
        return inv;
    }

    const std::string prefix = fmt::format("{:016X}", title_id);
    constexpr std::string_view kExt = ".mtl4archive";
    constexpr std::string_view kTmpExt = ".tmp.mtl4archive";

    struct DiscoveredShard {
        u32 index{};
        std::filesystem::path path;
    };
    std::vector<DiscoveredShard> discovered;

    auto parse_u32 = [](std::string_view sv, u32& out) -> bool {
        if (sv.empty()) {
            return false;
        }
        const char* begin = sv.data();
        const char* end = begin + sv.size();
        const auto [ptr, parse_ec] = std::from_chars(begin, end, out);
        return parse_ec == std::errc{} && ptr == end;
    };

    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() < prefix.size() + kExt.size() || !fname.starts_with(prefix) ||
            !fname.ends_with(kExt)) {
            continue;
        }
        if (fname.ends_with(kTmpExt)) {
            std::filesystem::remove(entry.path(), ec);
            continue;
        }
        const std::string_view suffix{fname.data() + prefix.size(),
                                      fname.size() - prefix.size() - kExt.size()};
        if (suffix.empty()) {
            discovered.push_back({0, entry.path()});
            inv.next_render_shard = std::max(inv.next_render_shard, 1u);
        } else if (suffix.starts_with(".part")) {
            u32 idx = 0;
            if (parse_u32(suffix.substr(5), idx)) {
                discovered.push_back({idx, entry.path()});
                inv.next_render_shard = std::max(inv.next_render_shard, idx + 1);
            }
        }
    }

    std::sort(discovered.begin(), discovered.end(),
              [](const DiscoveredShard& a, const DiscoveredShard& b) {
                  return a.index < b.index;
              });
    inv.files.reserve(discovered.size());
    for (auto& d : discovered) {
        inv.files.push_back(std::move(d.path));
    }
    return inv;
}

ShaderDiskCache::ArchiveShardInventory ShaderDiskCache::DiscoverBinaryArchiveShards() const {
    ArchiveShardInventory inv{};
    if (title_id == 0) {
        return inv;
    }
    std::error_code ec;
    const auto dir = GetCacheDir();
    if (!std::filesystem::exists(dir, ec)) {
        return inv;
    }

    const std::string prefix = fmt::format("{:016X}", title_id);
    constexpr std::string_view kExt = ".metallib";
    constexpr std::string_view kTmpExt = ".tmp.metallib";

    struct DiscoveredShard {
        bool is_mesh{};
        u32 index{};
        std::filesystem::path path;
    };
    std::vector<DiscoveredShard> discovered;

    auto parse_u32 = [](std::string_view sv, u32& out) -> bool {
        if (sv.empty()) {
            return false;
        }
        const char* begin = sv.data();
        const char* end = begin + sv.size();
        const auto [ptr, parse_ec] = std::from_chars(begin, end, out);
        return parse_ec == std::errc{} && ptr == end;
    };

    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file(ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.size() < prefix.size() + kExt.size() || !fname.starts_with(prefix) ||
            !fname.ends_with(kExt)) {
            continue;
        }
        if (fname.ends_with(kTmpExt)) {
            std::filesystem::remove(entry.path(), ec);
            continue;
        }

        const std::string_view suffix{fname.data() + prefix.size(),
                                      fname.size() - prefix.size() - kExt.size()};
        if (suffix.empty()) {
            discovered.push_back({false, 0, entry.path()});
            inv.next_render_shard = std::max(inv.next_render_shard, 1u);
        } else if (suffix == ".mesh") {
            discovered.push_back({true, 0, entry.path()});
            inv.next_mesh_shard = std::max(inv.next_mesh_shard, 1u);
        } else if (suffix.starts_with(".part")) {
            u32 idx = 0;
            if (parse_u32(suffix.substr(5), idx)) {
                discovered.push_back({false, idx, entry.path()});
                inv.next_render_shard = std::max(inv.next_render_shard, idx + 1);
            }
        } else if (suffix.starts_with(".mesh.part")) {
            u32 idx = 0;
            if (parse_u32(suffix.substr(10), idx)) {
                discovered.push_back({true, idx, entry.path()});
                inv.next_mesh_shard = std::max(inv.next_mesh_shard, idx + 1);
            }
        }
    }

    std::sort(discovered.begin(), discovered.end(),
              [](const DiscoveredShard& a, const DiscoveredShard& b) {
                  if (a.is_mesh != b.is_mesh) {
                      return !a.is_mesh && b.is_mesh;
                  }
                  return a.index < b.index;
              });
    inv.files.reserve(discovered.size());
    for (auto& d : discovered) {
        inv.files.push_back(std::move(d.path));
    }
    return inv;
}

void ShaderDiskCache::RemoveBinaryArchives() const {
    if (title_id == 0) {
        return;
    }
    std::error_code ec;
    const auto dir = GetCacheDir();
    if (!std::filesystem::exists(dir, ec)) {
        return;
    }
    const std::string prefix = fmt::format("{:016X}", title_id);
    std::vector<std::filesystem::path> to_remove;
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        std::error_code type_ec;
        if (!entry.is_regular_file(type_ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (fname.starts_with(prefix) &&
            (fname.ends_with(".metallib") || fname.ends_with(".mtl4archive"))) {
            to_remove.push_back(entry.path());
        }
    }
    for (const auto& p : to_remove) {
        std::filesystem::remove(p, ec);
    }
}

std::filesystem::path ShaderDiskCache::GetLockPath() const {
    return GetCacheDir() / fmt::format("{:016X}_load.lock", title_id);
}

bool ShaderDiskCache::LoadCacheCrashed(u64 check_title_id) const {
    if (check_title_id == 0) {
        return false;
    }
    const auto lock_path = GetCacheDir() / fmt::format("{:016X}_load.lock", check_title_id);
    return std::filesystem::exists(lock_path);
}

void ShaderDiskCache::BeginLoadGuard() const {
    if (!IsUsable()) {
        return;
    }
    std::error_code ec;
    std::filesystem::create_directories(GetCacheDir(), ec);
    FileUtil::CreateEmptyFile(GetLockPath().string());
}

void ShaderDiskCache::EndLoadGuard() const {
    if (title_id == 0) {
        return;
    }
    std::error_code ec;
    std::filesystem::remove(GetLockPath(), ec);
}

bool ShaderDiskCache::ShouldLoadBinaryArchive() const {
    if (!IsUsable()) {
        return false;
    }
    return validated && (!DiscoverBinaryArchiveShards().files.empty() ||
                         !DiscoverMTL4ArchiveShards().files.empty());
}

std::vector<CachedShaderEntry> ShaderDiskCache::LoadEntries() {
    std::vector<CachedShaderEntry> entries;
    if (!IsUsable()) {
        return entries;
    }

    const auto path = GetMetadataPath();
    if (!std::filesystem::exists(path)) {
        RemoveBinaryArchives();
        validated = true;
        return entries;
    }

    FileUtil::IOFile file{path.string(), "rb"};
    if (!file.IsOpen()) {
        return entries;
    }

    auto invalidate_cache = [&]() {
        file.Close();
        std::error_code ec;
        std::filesystem::remove(path, ec);
        RemoveBinaryArchives();
        entries.clear();
        validated = true;
    };

    CacheHeader header{};
    if (file.ReadBytes(&header, sizeof(header)) != sizeof(header) || header.magic != CACHE_MAGIC ||
        header.version != CACHE_VERSION || header.scm_cache_version != MakeScmCacheVersion()) {
        LOG_INFO(Render_Metal, "Stale Metal shader cache for {:016X}, invalidating", title_id);
        invalidate_cache();
        return entries;
    }

    bool corrupt = false;
    while (true) {
        u32 type_raw{};
        const std::size_t type_read = file.ReadBytes(&type_raw, sizeof(type_raw));
        if (type_read == 0) {
            if (file.Tell() < file.GetSize()) {
                corrupt = true;
            }
            break;
        }
        if (type_read != sizeof(type_raw)) {
            corrupt = true;
            break;
        }
        CachedShaderEntry entry{};
        entry.type = static_cast<CachedShaderEntry::Type>(type_raw);

        if (entry.type == CachedShaderEntry::Type::Pipeline) {
            SerializedPipeline serialized{};
            if (file.ReadBytes(&serialized, sizeof(serialized)) != sizeof(serialized)) {
                corrupt = true;
                break;
            }
            entry.vs_hash = serialized.vs_hash;
            entry.fs_hash = serialized.fs_hash;
            entry.vertex_layout = serialized.vertex_layout;
            entry.blending = serialized.blending;
            entry.attachments = serialized.attachments;
            entry.is_hw_vs = serialized.is_hw_vs;
            entry.is_mesh_shader = serialized.is_mesh_shader;
            entry.is_mesh_gs = serialized.is_mesh_gs;
            entry.mesh_gs_uses_object = serialized.mesh_gs_uses_object;
            entry.mesh_gs_payload_bytes = serialized.mesh_gs_payload_bytes;
            entries.push_back(std::move(entry));
            continue;
        }

        if (entry.type != CachedShaderEntry::Type::VS &&
            entry.type != CachedShaderEntry::Type::FS &&
            entry.type != CachedShaderEntry::Type::Mesh &&
            entry.type != CachedShaderEntry::Type::MeshGS) {
            corrupt = true;
            break;
        }

        u32 reg_count{};
        if (file.ReadBytes(&reg_count, sizeof(reg_count)) != sizeof(reg_count) ||
            reg_count != Pica::RegsInternal::NUM_REGS) {
            corrupt = true;
            break;
        }
        if (file.ReadArray(entry.regs.reg_array.data(), reg_count) != reg_count) {
            corrupt = true;
            break;
        }

        if (entry.type == CachedShaderEntry::Type::FS) {
            if (file.ReadBytes(&entry.has_color_attachment, sizeof(entry.has_color_attachment)) !=
                    sizeof(entry.has_color_attachment) ||
                file.ReadBytes(&entry.has_depth_attachment, sizeof(entry.has_depth_attachment)) !=
                    sizeof(entry.has_depth_attachment)) {
                corrupt = true;
                break;
            }
        } else {
            if (file.ReadBytes(&entry.const_bool_mask, sizeof(entry.const_bool_mask)) !=
                    sizeof(entry.const_bool_mask) ||
                file.ReadBytes(&entry.const_bool_values, sizeof(entry.const_bool_values)) !=
                    sizeof(entry.const_bool_values)) {
                corrupt = true;
                break;
            }
            if (entry.type == CachedShaderEntry::Type::MeshGS) {
                if (file.ReadBytes(&entry.gs_const_bool_mask,
                                   sizeof(entry.gs_const_bool_mask)) !=
                        sizeof(entry.gs_const_bool_mask) ||
                    file.ReadBytes(&entry.gs_const_bool_values,
                                   sizeof(entry.gs_const_bool_values)) !=
                        sizeof(entry.gs_const_bool_values)) {
                    corrupt = true;
                    break;
                }
            }
            if (entry.type == CachedShaderEntry::Type::VS) {
                if (file.ReadBytes(entry.load_flags.data(), sizeof(entry.load_flags)) !=
                    sizeof(entry.load_flags)) {
                    corrupt = true;
                    break;
                }
            }
            if (!ReadCodePair(file, entry.program_code, entry.swizzle_data)) {
                corrupt = true;
                break;
            }
            if (entry.type == CachedShaderEntry::Type::MeshGS) {
                if (!ReadCodePair(file, entry.gs_program_code, entry.gs_swizzle_data) ||
                    file.ReadBytes(entry.gs_int_uniforms.data(), sizeof(entry.gs_int_uniforms)) !=
                        sizeof(entry.gs_int_uniforms)) {
                    corrupt = true;
                    break;
                }
            }
        }
        entries.push_back(std::move(entry));
    }

    if (corrupt) {
        LOG_WARNING(Render_Metal,
                    "Corrupt or truncated Metal shader cache body for {:016X}, invalidating",
                    title_id);
        invalidate_cache();
        return entries;
    }

    validated = true;
    LOG_INFO(Render_Metal, "Loaded {} cached Metal shader entries for {:016X}", entries.size(),
             title_id);
    return entries;
}

void ShaderDiskCache::SaveEntry(const CachedShaderEntry& entry) {
    if (!IsUsable()) {
        return;
    }

    std::error_code ec;
    std::filesystem::create_directories(GetCacheDir(), ec);

    const auto path = GetMetadataPath();
    const bool write_header = !std::filesystem::exists(path);
    FileUtil::IOFile file{path.string(), write_header ? "wb" : "ab"};
    if (!file.IsOpen()) {
        return;
    }

    if (write_header) {
        const CacheHeader header{
            .magic = CACHE_MAGIC,
            .version = CACHE_VERSION,
            .scm_cache_version = MakeScmCacheVersion(),
        };
        if (file.WriteBytes(&header, sizeof(header)) != sizeof(header)) {
            return;
        }
    }

    const u32 type_raw = static_cast<u32>(entry.type);
    file.WriteBytes(&type_raw, sizeof(type_raw));

    if (entry.type == CachedShaderEntry::Type::Pipeline) {
        const SerializedPipeline serialized{
            .vs_hash = entry.vs_hash,
            .fs_hash = entry.fs_hash,
            .vertex_layout = entry.vertex_layout,
            .blending = entry.blending,
            .attachments = entry.attachments,
            .is_hw_vs = entry.is_hw_vs,
            .is_mesh_shader = entry.is_mesh_shader,
            .is_mesh_gs = entry.is_mesh_gs,
            .mesh_gs_uses_object = entry.mesh_gs_uses_object,
            .mesh_gs_payload_bytes = entry.mesh_gs_payload_bytes,
            ._pad0 = 0,
        };
        file.WriteBytes(&serialized, sizeof(serialized));
        return;
    }

    const u32 reg_count = Pica::RegsInternal::NUM_REGS;
    file.WriteBytes(&reg_count, sizeof(reg_count));
    file.WriteArray(entry.regs.reg_array.data(), reg_count);

    if (entry.type == CachedShaderEntry::Type::FS) {
        file.WriteBytes(&entry.has_color_attachment, sizeof(entry.has_color_attachment));
        file.WriteBytes(&entry.has_depth_attachment, sizeof(entry.has_depth_attachment));
        return;
    }

    file.WriteBytes(&entry.const_bool_mask, sizeof(entry.const_bool_mask));
    file.WriteBytes(&entry.const_bool_values, sizeof(entry.const_bool_values));
    if (entry.type == CachedShaderEntry::Type::MeshGS) {
        file.WriteBytes(&entry.gs_const_bool_mask, sizeof(entry.gs_const_bool_mask));
        file.WriteBytes(&entry.gs_const_bool_values, sizeof(entry.gs_const_bool_values));
    }

    if (entry.type == CachedShaderEntry::Type::VS) {
        file.WriteBytes(entry.load_flags.data(), sizeof(entry.load_flags));
    }
    WriteCodePair(file, entry.program_code, entry.swizzle_data);
    if (entry.type == CachedShaderEntry::Type::MeshGS) {
        WriteCodePair(file, entry.gs_program_code, entry.gs_swizzle_data);
        file.WriteBytes(entry.gs_int_uniforms.data(), sizeof(entry.gs_int_uniforms));
    }
}

} // namespace Metal
