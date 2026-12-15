// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <unordered_set>
#include <utility>
#include <vector>
#include <fmt/format.h>
#include "azahar_fuji_mac/FujiBridgeInternal.h"
#include "common/common_paths.h"
#include "common/file_util.h"
#include "common/logging/log.h"
#include "common/string_util.h"
#include "core/hle/service/am/am.h"
#include "core/loader/loader.h"
#include "core/loader/smdh.h"

namespace {

bool IsSupportedROMExtension(std::string_view lower_ext) {
    static constexpr std::array<std::string_view, 15> kExtensions{
        ".3ds", ".3dsx", ".app", ".axf", ".bcci", ".bcia", ".bcxi", ".cci",
        ".cia", ".cxi",  ".elf", ".z3dsx", ".zcci", ".zcia", ".zcxi",
    };
    return std::ranges::find(kExtensions, lower_ext) != kExtensions.end();
}

bool IsCIAExtension(std::string_view lower_ext) {
    return lower_ext == ".cia" || lower_ext == ".zcia" || lower_ext == ".bcia";
}

std::string DecodeUtf16Field(std::span<const char16_t> chars) {
    const auto end = std::find(chars.begin(), chars.end(), u'\0');
    return Common::UTF16ToUTF8(std::u16string{chars.begin(), end});
}

void ExtractSMDHStrings(const Loader::SMDH& smdh, std::string& out_short_title,
                        std::string& out_long_title, std::string& out_publisher) {
    constexpr std::array<int, 12> kPreferredLangs{
        static_cast<int>(Loader::SMDH::TitleLanguage::English),
        static_cast<int>(Loader::SMDH::TitleLanguage::Japanese),
        static_cast<int>(Loader::SMDH::TitleLanguage::German),
        static_cast<int>(Loader::SMDH::TitleLanguage::French),
        static_cast<int>(Loader::SMDH::TitleLanguage::Spanish),
        static_cast<int>(Loader::SMDH::TitleLanguage::Italian),
        static_cast<int>(Loader::SMDH::TitleLanguage::Dutch),
        static_cast<int>(Loader::SMDH::TitleLanguage::Portuguese),
        static_cast<int>(Loader::SMDH::TitleLanguage::Russian),
        static_cast<int>(Loader::SMDH::TitleLanguage::Korean),
        static_cast<int>(Loader::SMDH::TitleLanguage::SimplifiedChinese),
        static_cast<int>(Loader::SMDH::TitleLanguage::TraditionalChinese),
    };

    for (const int lang : kPreferredLangs) {
        const auto& t = smdh.titles[static_cast<std::size_t>(lang)];
        if (out_short_title.empty()) {
            out_short_title = DecodeUtf16Field(t.short_title);
        }
        if (out_long_title.empty()) {
            out_long_title = DecodeUtf16Field(t.long_title);
        }
        if (out_publisher.empty()) {
            out_publisher = DecodeUtf16Field(t.publisher);
        }
        if (!out_short_title.empty() && !out_long_title.empty() && !out_publisher.empty()) {
            break;
        }
    }
}

NSString* FormatRegionString(const Loader::SMDH& smdh) {
    using GameRegion = Loader::SMDH::GameRegion;
    static constexpr std::array<std::pair<GameRegion, const char*>, 7> kRegionNames{{
        {GameRegion::Japan, "Japan"},
        {GameRegion::NorthAmerica, "North America"},
        {GameRegion::Europe, "Europe"},
        {GameRegion::Australia, "Australia"},
        {GameRegion::China, "China"},
        {GameRegion::Korea, "Korea"},
        {GameRegion::Taiwan, "Taiwan"},
    }};

    const auto regions = smdh.GetRegions();
    if (regions.empty()) {
        return @"Unknown";
    }
    if (regions.size() == kRegionNames.size()) {
        return @"Region Free";
    }

    std::string combined;
    for (const GameRegion r : regions) {
        for (const auto& [key, label] : kRegionNames) {
            if (key == r) {
                if (!combined.empty()) {
                    combined += ", ";
                }
                combined += label;
                break;
            }
        }
    }
    if (combined.empty()) {
        return @"Unknown";
    }
    return [NSString stringWithUTF8String:combined.c_str()] ?: @"Unknown";
}

NSData* ConvertSMDHIconToRGBA(const Loader::SMDH& smdh) {
    const std::vector<u16> rgb565 = smdh.GetIcon(true);
    if (rgb565.size() != 48u * 48u) {
        return nil;
    }

    std::vector<u8> rgba(48u * 48u * 4u);
    for (std::size_t i = 0; i < rgb565.size(); ++i) {
        const u16 px = rgb565[i];
        const u8 r5 = static_cast<u8>((px >> 11) & 0x1F);
        const u8 g6 = static_cast<u8>((px >> 5) & 0x3F);
        const u8 b5 = static_cast<u8>(px & 0x1F);
        rgba[i * 4 + 0] = static_cast<u8>((r5 << 3) | (r5 >> 2));
        rgba[i * 4 + 1] = static_cast<u8>((g6 << 2) | (g6 >> 4));
        rgba[i * 4 + 2] = static_cast<u8>((b5 << 3) | (b5 >> 2));
        rgba[i * 4 + 3] = 0xFF;
    }
    return [NSData dataWithBytes:rgba.data() length:rgba.size()];
}

NSString* ToNSString(const std::string& str, NSString* fallback = @"") {
    if (str.empty()) {
        return fallback;
    }
    NSString* ns = [NSString stringWithUTF8String:str.c_str()];
    return ns ? ns : fallback;
}

std::string NormalizePathKey(const std::string& raw_path) {
    std::error_code ec;
    const auto canonical = std::filesystem::weakly_canonical(std::filesystem::path(raw_path), ec);
    if (!ec) {
        return canonical.string();
    }
    return std::filesystem::path(raw_path).lexically_normal().string();
}

bool IsApplicationTitleID(u64 program_id) {
    const u32 high = static_cast<u32>((program_id >> 32) & 0xFFFFFFFFu);
    return high == 0x00040000u || high == 0x00040002u || high == 0x00040010u;
}

bool IsVisibleSystemTitle(u64 program_id, const Loader::SMDH* smdh) {
    const bool is_system_title = ((program_id >> 32) & 0xFFFFFFFFu) == 0x00040010u;
    if (!is_system_title) {
        return true;
    }
    return smdh != nullptr && smdh->flags.visible;
}

FujiGameMetadata* BuildMetadataFromSMDH(const std::string& file_path, const Loader::SMDH* smdh,
                                        u64 program_id, u64 extdata_id,
                                        std::string fallback_title, std::string file_type,
                                        u64 file_size, bool is_installed) {
    std::string short_title;
    std::string long_title;
    std::string publisher;
    NSData* icon_rgba = nil;
    NSString* region = @"Unknown";

    if (smdh && smdh->IsValid()) {
        ExtractSMDHStrings(*smdh, short_title, long_title, publisher);
        icon_rgba = ConvertSMDHIconToRGBA(*smdh);
        region = FormatRegionString(*smdh);
    }

    if (short_title.empty()) {
        short_title = !long_title.empty() ? long_title : std::move(fallback_title);
    }
    if (long_title.empty()) {
        long_title = short_title;
    }

    return [[FujiGameMetadata alloc]
        initWithPath:ToNSString(file_path)
               title:ToNSString(short_title, @"Unknown Title")
           longTitle:ToNSString(long_title, ToNSString(short_title, @"Unknown Title"))
           publisher:ToNSString(publisher)
              region:region
            fileType:ToNSString(file_type, @"Unknown")
             titleID:program_id
           extdataID:extdata_id
            fileSize:file_size
            iconRGBA:icon_rgba
         isInstalled:is_installed ? YES : NO
       isApplication:IsApplicationTitleID(program_id) ? YES : NO];
}

FujiGameMetadata* ExtractSingleROMMetadata(const std::string& physical_name, bool is_installed,
                                           bool skip_system_visibility_filter) {
    const std::string ext =
        Common::ToLower(std::filesystem::path(physical_name).extension().string());
    if (!IsSupportedROMExtension(ext)) {
        return nil;
    }

    const std::string stem = std::filesystem::path(physical_name).stem().string();
    const u64 file_size = FileUtil::GetSize(physical_name);

    if (IsCIAExtension(ext)) {
        bool is_compressed = false;
        bool is_bundled = false;
        Service::AM::CheckCIAToInstall(physical_name, is_compressed, is_bundled);
        auto cia_res = Service::AM::GetCIAInfos(physical_name);
        if (cia_res.Failed()) {
            return nil;
        }
        const auto& [title_info, cia_smdh] = cia_res.Unwrap();
        const u64 tid = static_cast<u64>(title_info.tid);
        if (!skip_system_visibility_filter && !IsVisibleSystemTitle(tid, cia_smdh.get())) {
            return nil;
        }
        const char* type_str =
            Loader::GetFileTypeString(Loader::FileType::CIA, is_compressed, is_bundled);
        return BuildMetadataFromSMDH(physical_name, cia_smdh.get(), tid, 0, stem, type_str,
                                     file_size, is_installed);
    }

    std::unique_ptr<Loader::AppLoader> loader = Loader::GetLoader(physical_name);
    if (!loader) {
        return nil;
    }

    bool executable = false;
    const auto exec_res = loader->IsExecutable(executable);
    if (!executable && exec_res != Loader::ResultStatus::ErrorEncrypted) {
        return nil;
    }

    u64 program_id = 0;
    if (loader->ReadProgramId(program_id) != Loader::ResultStatus::Success) {
        program_id = 0;
    }

    u64 extdata_id = 0;
    if (loader->ReadExtdataId(extdata_id) != Loader::ResultStatus::Success) {
        extdata_id = 0;
    }

    std::vector<u8> smdh_bytes;
    loader->ReadIcon(smdh_bytes, true);

    Loader::SMDH smdh_copy{};
    const Loader::SMDH* smdh_ptr = nullptr;
    if (Loader::IsValidSMDH(smdh_bytes)) {
        std::memcpy(&smdh_copy, smdh_bytes.data(), sizeof(Loader::SMDH));
        smdh_ptr = &smdh_copy;
    }

    if (!skip_system_visibility_filter && !IsVisibleSystemTitle(program_id, smdh_ptr)) {
        return nil;
    }

    std::string fallback_title;
    if (!smdh_ptr) {
        loader->ReadTitle(fallback_title, true);
    }
    if (fallback_title.empty()) {
        fallback_title =
            exec_res == Loader::ResultStatus::ErrorEncrypted
                ? fmt::format("{} (Encrypted)", stem)
                : stem;
    }

    const std::string file_type = Loader::GetFileTypeString(
        loader->GetFileType(), loader->IsFileCompressed(), loader->IsFileBundle());
    return BuildMetadataFromSMDH(physical_name, smdh_ptr, program_id, extdata_id, fallback_title,
                                 file_type, file_size, is_installed);
}

void ScanDirectoryRecursive(const std::string& dir_path, unsigned int depth, bool is_installed,
                            const std::atomic<bool>& emulation_busy,
                            std::unordered_set<std::string>& seen_paths,
                            NSMutableArray<FujiGameMetadata*>* results) {
    if (emulation_busy.load(std::memory_order_acquire) || !FileUtil::IsDirectory(dir_path)) {
        return;
    }

    const FileUtil::DirectoryEntryCallable callback =
        [depth, is_installed, &emulation_busy, &seen_paths, results](
            u64* /*num_entries_out*/, const std::string& directory,
            const std::string& virtual_name) -> bool {
        if (emulation_busy.load(std::memory_order_acquire)) {
            return false;
        }

        const std::string physical_name = directory + DIR_SEP + virtual_name;
        if (FileUtil::IsDirectory(physical_name)) {
            if (depth > 0) {
                ScanDirectoryRecursive(physical_name, depth - 1, is_installed, emulation_busy,
                                       seen_paths, results);
            }
            return true;
        }

        const std::string ext =
            Common::ToLower(std::filesystem::path(physical_name).extension().string());
        if (!IsSupportedROMExtension(ext)) {
            return true;
        }

        const std::string canonical_key = NormalizePathKey(physical_name);
        if (!seen_paths.insert(canonical_key).second) {
            return true;
        }

        @autoreleasepool {
            if (FujiGameMetadata* item = ExtractSingleROMMetadata(physical_name, is_installed, false)) {
                [results addObject:item];
            }
        }
        return true;
    };

    FileUtil::ForeachDirectoryEntry(nullptr, dir_path, callback);
}

} // namespace

namespace FujiInternal {

NSArray<FujiGameMetadata*>* ScanLibraryDirectories(NSArray<NSString*>* directories,
                                                   BOOL includeInstalled,
                                                   const std::atomic<bool>& emulationBusy) {
    if (emulationBusy.load(std::memory_order_acquire)) {
        return nil;
    }

    NSMutableArray<FujiGameMetadata*>* results = [[NSMutableArray alloc] init];
    std::unordered_set<std::string> seen_paths;

    if (includeInstalled) {
        const std::string sdmc_base =
            FileUtil::GetUserPath(FileUtil::UserPath::SDMCDir) +
            "Nintendo 3DS/00000000000000000000000000000000/00000000000000000000000000000000/"
            "title/";
        ScanDirectoryRecursive(sdmc_base + "00040000", 2, true, emulationBusy, seen_paths, results);
        ScanDirectoryRecursive(sdmc_base + "00040002", 2, true, emulationBusy, seen_paths, results);
    }

    for (NSString* dir in directories) {
        if (emulationBusy.load(std::memory_order_acquire)) {
            return nil;
        }
        const char* utf8 = [dir UTF8String];
        if (!utf8 || utf8[0] == '\0') {
            continue;
        }
        ScanDirectoryRecursive(std::string(utf8), 16, false, emulationBusy, seen_paths, results);
    }

    return [results copy];
}

FujiGameMetadata* ExtractMetadataForROMPath(NSString* path,
                                            const std::atomic<bool>& emulationBusy) {
    const std::string path_str = [path UTF8String] ? std::string([path UTF8String]) : "";
    const std::string stem = std::filesystem::path(path_str).stem().string();
    const std::string ext = Common::ToLower(std::filesystem::path(path_str).extension().string());

    if (!path_str.empty() && !emulationBusy.load(std::memory_order_acquire)) {
        if (FujiGameMetadata* extracted = ExtractSingleROMMetadata(path_str, false, true)) {
            return extracted;
        }
    }

    const u64 file_size = path_str.empty() ? 0 : FileUtil::GetSize(path_str);
    return BuildMetadataFromSMDH(path_str, nullptr, 0, 0, stem.empty() ? "Unknown Title" : stem,
                                 ext.empty() ? "ROM" : ext, file_size, false);
}

} // namespace FujiInternal
