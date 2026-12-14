// Copyright 2026 Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <cstring>
#include <fmt/format.h>
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/scm_rev.h"
#include "common/settings.h"
#include "video_core/renderer_metal/mtl_shader_disk_cache.h"

namespace Metal {

namespace {

constexpr u32 CACHE_MAGIC = 0x4C544D41; // 'AMTL'
constexpr u32 CACHE_VERSION = 2;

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
    u16 _pad0{0};
};
static_assert(std::has_unique_object_representations_v<SerializedPipeline>);
static_assert(sizeof(CachedShaderEntry::load_flags) == 64);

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
    return validated && std::filesystem::exists(GetBinaryArchivePath());
}

std::vector<CachedShaderEntry> ShaderDiskCache::LoadEntries() {
    std::vector<CachedShaderEntry> entries;
    if (!IsUsable()) {
        return entries;
    }

    const auto path = GetMetadataPath();
    if (!std::filesystem::exists(path)) {
        validated = true;
        return entries;
    }

    FileUtil::IOFile file{path.string(), "rb"};
    if (!file.IsOpen()) {
        return entries;
    }

    CacheHeader header{};
    if (file.ReadBytes(&header, sizeof(header)) != sizeof(header) || header.magic != CACHE_MAGIC ||
        header.version != CACHE_VERSION || header.scm_cache_version != MakeScmCacheVersion()) {
        LOG_INFO(Render_Metal, "Stale Metal shader cache for {:016X}, invalidating", title_id);
        file.Close();
        std::error_code ec;
        std::filesystem::remove(path, ec);
        std::filesystem::remove(GetBinaryArchivePath(), ec);
        validated = true;
        return entries;
    }

    while (file.Tell() < file.GetSize()) {
        u32 type_raw{};
        if (file.ReadBytes(&type_raw, sizeof(type_raw)) != sizeof(type_raw)) {
            break;
        }
        CachedShaderEntry entry{};
        entry.type = static_cast<CachedShaderEntry::Type>(type_raw);

        if (entry.type == CachedShaderEntry::Type::Pipeline) {
            SerializedPipeline serialized{};
            if (file.ReadBytes(&serialized, sizeof(serialized)) != sizeof(serialized)) {
                break;
            }
            entry.vs_hash = serialized.vs_hash;
            entry.fs_hash = serialized.fs_hash;
            entry.vertex_layout = serialized.vertex_layout;
            entry.blending = serialized.blending;
            entry.attachments = serialized.attachments;
            entry.is_hw_vs = serialized.is_hw_vs;
            entry.is_mesh_shader = serialized.is_mesh_shader;
            entries.push_back(std::move(entry));
            continue;
        }

        if (entry.type != CachedShaderEntry::Type::VS &&
            entry.type != CachedShaderEntry::Type::FS &&
            entry.type != CachedShaderEntry::Type::Mesh) {
            break;
        }

        u32 reg_count{};
        if (file.ReadBytes(&reg_count, sizeof(reg_count)) != sizeof(reg_count) ||
            reg_count != Pica::RegsInternal::NUM_REGS) {
            break;
        }
        if (file.ReadArray(entry.regs.reg_array.data(), reg_count) != reg_count) {
            break;
        }

        if (entry.type == CachedShaderEntry::Type::FS) {
            if (file.ReadBytes(&entry.has_color_attachment, sizeof(entry.has_color_attachment)) !=
                    sizeof(entry.has_color_attachment) ||
                file.ReadBytes(&entry.has_depth_attachment, sizeof(entry.has_depth_attachment)) !=
                    sizeof(entry.has_depth_attachment)) {
                break;
            }
        } else {
            if (entry.type == CachedShaderEntry::Type::VS) {
                if (file.ReadBytes(entry.load_flags.data(), sizeof(entry.load_flags)) !=
                    sizeof(entry.load_flags)) {
                    break;
                }
            }
            u32 code_len{};
            u32 swizzle_len{};
            if (file.ReadBytes(&code_len, sizeof(code_len)) != sizeof(code_len) ||
                file.ReadBytes(&swizzle_len, sizeof(swizzle_len)) != sizeof(swizzle_len) ||
                code_len > Pica::MAX_PROGRAM_CODE_LENGTH ||
                swizzle_len > Pica::MAX_SWIZZLE_DATA_LENGTH) {
                break;
            }
            entry.program_code.resize(code_len);
            entry.swizzle_data.resize(swizzle_len);
            if ((code_len > 0 && file.ReadArray(entry.program_code.data(), code_len) != code_len) ||
                (swizzle_len > 0 &&
                 file.ReadArray(entry.swizzle_data.data(), swizzle_len) != swizzle_len)) {
                break;
            }
        }
        entries.push_back(std::move(entry));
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

    if (entry.type == CachedShaderEntry::Type::VS) {
        file.WriteBytes(entry.load_flags.data(), sizeof(entry.load_flags));
    }
    const u32 code_len = static_cast<u32>(entry.program_code.size());
    const u32 swizzle_len = static_cast<u32>(entry.swizzle_data.size());
    file.WriteBytes(&code_len, sizeof(code_len));
    file.WriteBytes(&swizzle_len, sizeof(swizzle_len));
    if (code_len > 0) {
        file.WriteArray(entry.program_code.data(), code_len);
    }
    if (swizzle_len > 0) {
        file.WriteArray(entry.swizzle_data.data(), swizzle_len);
    }
}

} // namespace Metal
