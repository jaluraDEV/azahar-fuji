// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#import <Foundation/Foundation.h>
#import <QuartzCore/CAMetalLayer.h>

NS_ASSUME_NONNULL_BEGIN

/// Posted on the main queue when emulation terminates on its own (guest shutdown or runtime error).
/// `userInfo[@"error"]` contains an `NSString *` description if terminated due to an error.
FOUNDATION_EXPORT NSNotificationName const FujiEmulationDidStopNotification;

/// Immutable ROM/application metadata extracted Qt-freely via Loader / SMDH / Service::AM.
@interface FujiGameMetadata : NSObject

@property (nonatomic, copy, readonly) NSString *path;
@property (nonatomic, copy, readonly) NSString *title;
@property (nonatomic, copy, readonly) NSString *longTitle;
@property (nonatomic, copy, readonly) NSString *publisher;
@property (nonatomic, copy, readonly) NSString *region;
@property (nonatomic, copy, readonly) NSString *fileType;
@property (nonatomic, readonly) uint64_t titleID;
@property (nonatomic, readonly) uint64_t fileSize;
/// 48x48x4 RGBA8888 bitmap (9216 bytes), or nil if no valid SMDH icon is present.
@property (nonatomic, strong, readonly, nullable) NSData *iconRGBA;
@property (nonatomic, readonly) BOOL isInstalled;

@end

/// Snapshot of user-configurable core, renderer, audio, input, and system settings.
@interface FujiSettingsSnapshot : NSObject

/// 0 = Metal, 1 = Vulkan, 2 = Software.
@property (nonatomic) uint32_t graphicsAPI;
@property (nonatomic) uint32_t resolutionFactor;
@property (nonatomic) BOOL enableMetalFXUpscaling;
@property (nonatomic) uint32_t anisotropicFiltering;
@property (nonatomic) BOOL metalAsyncShaderCompilation;
@property (nonatomic) BOOL vulkanAsyncShaderCompilation;
@property (nonatomic) BOOL useDiskShaderCache;
@property (nonatomic) BOOL useVSync;
@property (nonatomic) uint32_t layoutOption;
@property (nonatomic) BOOL swapScreen;

@property (nonatomic) float volume;
@property (nonatomic) BOOL enableAudioStretching;

@property (nonatomic) BOOL isNew3DS;
@property (nonatomic) int32_t regionValue;
@property (nonatomic) BOOL useFrameLimit;
@property (nonatomic) double frameLimitPercent;

@property (nonatomic) BOOL preferGamepadInput;

@end

/// Structured representation of a single 3DS control's keyboard and gamepad bindings.
@interface FujiControlBinding : NSObject

@property (nonatomic, copy, readonly) NSString *controlID;
@property (nonatomic, copy, readonly) NSString *displayName;
@property (nonatomic, copy, readonly) NSString *keyDisplayName;
@property (nonatomic, copy, readonly) NSString *gamepadDisplayName;
@property (nonatomic, readonly) uint16_t macKeyCode;

@end

/// Pure Objective-C singleton bridging Azahar Fuji's C++ core and Metal renderer to SwiftUI/AppKit.
@interface FujiCoreController : NSObject

+ (instancetype)sharedController;

/// Performs one-time process initialization (`LC_ALL=C`, user paths, logging, audio/Metal
/// defaults, `InputCommon::Init()`, default applets, and mic permission callback).
- (void)initializeCore;

/// Scans ROM directories and optionally installed SDMC titles sequentially on a serial background
/// queue. Refuses/defers scanning while emulation is active because `Loader::GetLoader` touches
/// `Core::System::GetInstance()`. Completion is always invoked on the main queue.
- (void)scanDirectories:(NSArray<NSString *> *)directories
       includeInstalled:(BOOL)includeInstalled
             completion:(void (^)(NSArray<FujiGameMetadata *> *games))completion;

/// Extracts metadata for a single ROM path (falls back to filename if unreadable or busy).
- (FujiGameMetadata *)metadataForROMPath:(NSString *)path;

/// Captures the next rendered Metal frame and writes it as PNG to `url`.
/// Completion is always invoked on the main queue.
- (void)captureScreenshotToURL:(NSURL *)url
                    completion:(void (^)(BOOL success, NSString * _Nullable errorMessage))completion;

/// Loads the ROM at `path` bound to `metalLayer` and starts the dedicated emulation thread.
- (BOOL)startGameAtPath:(NSString *)path
             metalLayer:(CAMetalLayer *)metalLayer
             pixelWidth:(uint32_t)pixelWidth
            pixelHeight:(uint32_t)pixelHeight
           backingScale:(float)backingScale
                  error:(NSError *_Nullable *_Nullable)error;

/// Pauses or resumes the emulation loop.
- (void)setPaused:(BOOL)paused;

/// Requests clean shutdown and joins the emulation thread before returning. Must complete before
/// closing/deallocating the backing `NSWindow` or `CAMetalLayer`.
- (void)stopGameSync;

/// Stops any active emulation and shuts down InputCommon and logging on app termination.
- (void)shutdownApp;

/// Updates the framebuffer layout in physical pixels and notifies Metal if backing scale changed.
- (void)updateDrawableSizeWithPixelWidth:(uint32_t)pixelWidth
                             pixelHeight:(uint32_t)pixelHeight
                            backingScale:(float)backingScale;

/// Detaches the active `CAMetalLayer` pointer from `EmuWindow` safely.
- (void)detachSurface;

/// Touchscreen events in top-left physical framebuffer pixels.
- (void)touchBeganAtPixelX:(uint32_t)x pixelY:(uint32_t)y;
- (void)touchMovedAtPixelX:(uint32_t)x pixelY:(uint32_t)y;
- (void)touchEnded;

/// Keyboard input forwarding using macOS `NSEvent.keyCode` virtual key codes.
- (void)keyDownWithKeyCode:(uint16_t)macKeyCode;
- (void)keyUpWithKeyCode:(uint16_t)macKeyCode;

/// Samples `Core::System::GetAndResetPerfStats()` into cached FPS / emulation speed fields.
- (void)pollPerfStats;

/// Returns the last sampled game FPS.
- (double)currentFPS;

/// Returns the last sampled emulation speed percentage (100.0 = 100%).
- (double)currentEmulationSpeed;

- (BOOL)isRunning;
- (BOOL)isPaused;

/// Input profile selection between SDL2 GameController (when connected) and Keyboard defaults.
- (BOOL)hasConnectedGamepad;
- (nullable NSString *)connectedGamepadName;
@property (nonatomic) BOOL preferGamepadInput;

/// Structured 3DS control bindings, interactive keyboard/gamepad remapping, and SDL2 polling.
- (NSArray<FujiControlBinding *> *)controlBindings;
- (void)setKeyboardKeyCode:(uint16_t)macKeyCode forControlID:(NSString *)controlID;
- (void)beginGamepadInputCapture;
- (BOOL)pollGamepadCaptureForControlID:(NSString *)controlID;
- (void)cancelGamepadInputCapture;
- (void)resetControlBindingsToDefaults;

/// Reads, applies, persists (via `NSUserDefaults`), and resets core settings.
- (FujiSettingsSnapshot *)currentSettingsSnapshot;
- (void)applySettingsSnapshot:(FujiSettingsSnapshot *)snapshot;
- (FujiSettingsSnapshot *)resetSettingsToDefaults;

/// Returns the active Azahar user directory (`~/Library/Application Support/Azahar/`).
- (nullable NSString *)defaultUserDirectoryPath;

@end

NS_ASSUME_NONNULL_END
