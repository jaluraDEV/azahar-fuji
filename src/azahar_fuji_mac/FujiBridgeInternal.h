// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <atomic>
#import "azahar_fuji_mac/FujiBridge.h"

NS_ASSUME_NONNULL_BEGIN

@interface FujiGameMetadata (Internal)

- (instancetype)initWithPath:(NSString *)path
                       title:(NSString *)title
                   longTitle:(NSString *)longTitle
                   publisher:(NSString *)publisher
                      region:(NSString *)region
                    fileType:(NSString *)fileType
                     titleID:(uint64_t)titleID
                   extdataID:(uint64_t)extdataID
                    fileSize:(uint64_t)fileSize
                    iconRGBA:(nullable NSData *)iconRGBA
                 isInstalled:(BOOL)isInstalled
               isApplication:(BOOL)isApplication;

@end

namespace FujiInternal {

/// Scans the given directories (and optionally SDMC installed titles) sequentially on the caller
/// thread while holding/checking `emulation_busy` safety.
NSArray<FujiGameMetadata *> *ScanLibraryDirectories(NSArray<NSString *> *directories,
                                                    BOOL includeInstalled,
                                                    const std::atomic<bool> &emulationBusy);

/// Extracts metadata for a single ROM file, or returns filename fallback metadata when busy.
FujiGameMetadata *ExtractMetadataForROMPath(NSString *path,
                                            const std::atomic<bool> &emulationBusy);

} // namespace FujiInternal

NS_ASSUME_NONNULL_END
