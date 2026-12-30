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

/// Posted on the main queue whenever a native GameController connects, disconnects, or updates
/// its battery / capability status.
FOUNDATION_EXPORT NSNotificationName const FujiControllerDidChangeNotification;

/// Posted on the main queue whenever macOS audio output devices or the system default change.
FOUNDATION_EXPORT NSNotificationName const FujiAudioDevicesDidChangeNotification;

/// Error domain and structured codes for native screenshot capture failures.
FOUNDATION_EXPORT NSErrorDomain const FujiScreenshotErrorDomain;

typedef NS_ENUM(NSInteger, FujiScreenshotErrorCode) {
    FujiScreenshotErrorCodeNoRunningGame = 1,
    FujiScreenshotErrorCodePaused = 2,
    FujiScreenshotErrorCodeNotReady = 3,
    FujiScreenshotErrorCodeUnsupportedInSoftwareRenderer = 4,
    FujiScreenshotErrorCodeAlreadyInProgress = 5,
    FujiScreenshotErrorCodeBitmapBufferFailed = 6,
    FujiScreenshotErrorCodeWriteFailed = 7,
};

typedef NS_ENUM(NSInteger, FujiCIAInstallStatus) {
    FujiCIAInstallStatusSuccess = 0,
    FujiCIAInstallStatusFailedToOpenFile = 1,
    FujiCIAInstallStatusFileNotFound = 2,
    FujiCIAInstallStatusAborted = 3,
    FujiCIAInstallStatusInvalid = 4,
    FujiCIAInstallStatusEncrypted = 5,
    FujiCIAInstallStatusCannotCheckBundle = 6,
    FujiCIAInstallStatusBusy = 7,
};

/// Immutable ROM/application metadata extracted Qt-freely via Loader / SMDH / Service::AM.
@interface FujiGameMetadata : NSObject

@property (nonatomic, copy, readonly) NSString *path;
@property (nonatomic, copy, readonly) NSString *title;
@property (nonatomic, copy, readonly) NSString *longTitle;
@property (nonatomic, copy, readonly) NSString *publisher;
@property (nonatomic, copy, readonly) NSString *region;
@property (nonatomic, copy, readonly) NSString *fileType;
@property (nonatomic, readonly) uint64_t titleID;
@property (nonatomic, readonly) uint64_t extdataID;
@property (nonatomic, readonly) uint64_t fileSize;
/// 48x48x4 RGBA8888 bitmap (9216 bytes), or nil if no valid SMDH icon is present.
@property (nonatomic, strong, readonly, nullable) NSData *iconRGBA;
@property (nonatomic, readonly) BOOL isInstalled;
@property (nonatomic, readonly) BOOL isApplication;

@end

/// Resolved per-game directories and Metal disk shader cache statistics.
@interface FujiGamePathsInfo : NSObject

@property (nonatomic, copy, readonly) NSString *saveDataPath;
@property (nonatomic, readonly) BOOL saveDataExists;
@property (nonatomic, copy, readonly) NSString *extdataPath;
@property (nonatomic, readonly) BOOL extdataExists;
@property (nonatomic, copy, readonly) NSString *modsPath;
@property (nonatomic, readonly) BOOL modsExists;
@property (nonatomic, copy, readonly) NSString *customTexturesPath;
@property (nonatomic, readonly) BOOL customTexturesExists;
@property (nonatomic, copy, readonly) NSString *shaderCacheDirectory;
@property (nonatomic, readonly) uint64_t shaderCacheBytes;
@property (nonatomic, readonly) NSUInteger shaderCacheFileCount;

@end

/// Optional per-game setting overrides (`nil` = inherit global value).
@interface FujiPerGameOverrides : NSObject <NSCopying>

@property (nonatomic, strong, nullable) NSNumber *graphicsAPI;
@property (nonatomic, strong, nullable) NSNumber *resolutionFactor;
@property (nonatomic, strong, nullable) NSNumber *enableMetalFXUpscaling;
@property (nonatomic, strong, nullable) NSNumber *enableMetalFXFrameInterpolation;
@property (nonatomic, strong, nullable) NSNumber *anisotropicFiltering;
@property (nonatomic, strong, nullable) NSNumber *metalAsyncShaderCompilation;
@property (nonatomic, strong, nullable) NSNumber *vulkanAsyncShaderCompilation;
@property (nonatomic, strong, nullable) NSNumber *useDiskShaderCache;
@property (nonatomic, strong, nullable) NSNumber *useVSync;
@property (nonatomic, strong, nullable) NSNumber *layoutOption;
@property (nonatomic, strong, nullable) NSNumber *swapScreen;
@property (nonatomic, strong, nullable) NSNumber *isNew3DS;
@property (nonatomic, strong, nullable) NSNumber *regionValue;
@property (nonatomic, strong, nullable) NSNumber *useFrameLimit;
@property (nonatomic, strong, nullable) NSNumber *frameLimitPercent;
@property (nonatomic, strong, nullable) NSNumber *useCustomTextures;

@property (nonatomic, readonly) BOOL hasAnyOverride;

@end

/// Snapshot of user-configurable core, renderer, audio, input, and system settings.
@interface FujiSettingsSnapshot : NSObject <NSCopying>

/// 0 = Metal, 1 = Vulkan, 2 = Software.
@property (nonatomic) uint32_t graphicsAPI;
@property (nonatomic) uint32_t resolutionFactor;
@property (nonatomic) BOOL enableMetalFXUpscaling;
@property (nonatomic) BOOL enableMetalFXFrameInterpolation;
@property (nonatomic) BOOL enableMetalEnhanced;
@property (nonatomic) uint32_t enhancedPreset;
@property (nonatomic) BOOL enhancedSSAOEnabled;
@property (nonatomic) float enhancedSSAOStrength;
@property (nonatomic) float enhancedSSAORadius;
@property (nonatomic) BOOL enhancedSunShadowsEnabled;
@property (nonatomic) uint32_t enhancedShadowMode;
@property (nonatomic) float enhancedSunShadowStrength;
@property (nonatomic) float enhancedSunShadowLength;
@property (nonatomic) float enhancedSunAzimuth;
@property (nonatomic) float enhancedSunElevation;
@property (nonatomic) float enhancedFov;
@property (nonatomic) BOOL enhancedRelightEnabled;
@property (nonatomic) float enhancedRelightStrength;
@property (nonatomic) BOOL enhancedRimEnabled;
@property (nonatomic) float enhancedRimStrength;
@property (nonatomic) float enhancedRimAngle;
@property (nonatomic) float enhancedRimColorR;
@property (nonatomic) float enhancedRimColorG;
@property (nonatomic) float enhancedRimColorB;
@property (nonatomic) BOOL enhancedFogEnabled;
@property (nonatomic) float enhancedFogStart;
@property (nonatomic) float enhancedFogEnd;
@property (nonatomic) float enhancedFogStrength;
@property (nonatomic) float enhancedFogColorR;
@property (nonatomic) float enhancedFogColorG;
@property (nonatomic) float enhancedFogColorB;
@property (nonatomic) BOOL enhancedOutlineEnabled;
@property (nonatomic) float enhancedOutlineStrength;
@property (nonatomic) BOOL enhancedBloomEnabled;
@property (nonatomic) float enhancedBloomStrength;
@property (nonatomic) float enhancedBloomThreshold;
@property (nonatomic) BOOL enhancedDoFEnabled;
@property (nonatomic) float enhancedDoFStrength;
@property (nonatomic) float enhancedDoFFocus;
@property (nonatomic) float enhancedDoFRange;
@property (nonatomic) BOOL enhancedKuwaharaEnabled;
@property (nonatomic) float enhancedKuwaharaRadius;
@property (nonatomic) float enhancedGradeStrength;
@property (nonatomic) BOOL enhancedSplitEnabled;
@property (nonatomic) float enhancedSplitPos;
@property (nonatomic) BOOL enhancedSubdivEnabled;
@property (nonatomic) uint32_t enhancedSubdivLevel;
@property (nonatomic) float enhancedSubdivStrength;
@property (nonatomic) uint32_t anisotropicFiltering;
@property (nonatomic) BOOL metalAsyncShaderCompilation;
@property (nonatomic) BOOL vulkanAsyncShaderCompilation;
@property (nonatomic) BOOL useDiskShaderCache;
@property (nonatomic) BOOL useVSync;
@property (nonatomic) uint32_t layoutOption;
@property (nonatomic) BOOL swapScreen;

@property (nonatomic) float volume;
@property (nonatomic) BOOL enableAudioStretching;
/// 0 = Auto (Native CoreAudio), 1 = Cubeb fallback.
@property (nonatomic) uint32_t audioOutputBackend;
/// "Auto" to track the macOS default output device, or an explicit device name.
@property (nonatomic, copy) NSString *audioOutputDevice;

@property (nonatomic) BOOL isNew3DS;
@property (nonatomic) int32_t regionValue;
@property (nonatomic) NSInteger initClock;
@property (nonatomic) uint64_t initTime;
@property (nonatomic) int64_t initTimeOffset;
@property (nonatomic) BOOL useFrameLimit;
@property (nonatomic) double frameLimitPercent;

@property (nonatomic) BOOL preferGamepadInput;
@property (nonatomic) BOOL enableControllerMotion;
@property (nonatomic) BOOL enableDualSenseTouchpad;
@property (nonatomic) BOOL enableControllerHaptics;

@end

/// Valid 3DS country table entry exposed from `Service::CFG`.
@interface FujiCountryEntry : NSObject

@property (nonatomic, readonly) uint8_t code;
@property (nonatomic, copy, readonly) NSString *englishName;

@end

/// Snapshot of persistent 3DS NAND/PTM profile data (strictly separate from `NSUserDefaults`).
@interface FujiSystemProfile : NSObject <NSCopying>

@property (nonatomic, copy) NSString *username;
@property (nonatomic) NSInteger birthMonth;
@property (nonatomic) NSInteger birthDay;
@property (nonatomic) NSInteger systemLanguage;
@property (nonatomic) NSInteger countryCode;
@property (nonatomic) NSInteger soundOutputMode;
@property (nonatomic) NSInteger playCoins;

@end

/// Software keyboard type matching `Frontend::KeyboardType`.
typedef NS_ENUM(NSInteger, FujiKeyboardType) {
    FujiKeyboardTypeNormal = 0,
    FujiKeyboardTypeQWERTY = 1,
    FujiKeyboardTypeNumPad = 2,
    FujiKeyboardTypeWestern = 3,
};

/// Software keyboard button layout matching `Frontend::ButtonConfig`.
typedef NS_ENUM(NSInteger, FujiKeyboardButtonConfig) {
    FujiKeyboardButtonConfigSingle = 0,
    FujiKeyboardButtonConfigDual = 1,
    FujiKeyboardButtonConfigTriple = 2,
    FujiKeyboardButtonConfigNone = 3,
};

/// Software keyboard validation codes matching `Frontend::ValidationError`.
typedef NS_ENUM(NSInteger, FujiKeyboardValidationError) {
    FujiKeyboardValidationErrorNone = 0,
    FujiKeyboardValidationErrorButtonOutOfRange = 1,
    FujiKeyboardValidationErrorMaxDigitsExceeded = 2,
    FujiKeyboardValidationErrorAtSignNotAllowed = 3,
    FujiKeyboardValidationErrorPercentNotAllowed = 4,
    FujiKeyboardValidationErrorBackslashNotAllowed = 5,
    FujiKeyboardValidationErrorProfanityNotAllowed = 6,
    FujiKeyboardValidationErrorCallbackFailed = 7,
    FujiKeyboardValidationErrorFixedLengthRequired = 8,
    FujiKeyboardValidationErrorMaxLengthExceeded = 9,
    FujiKeyboardValidationErrorBlankInputNotAllowed = 10,
    FujiKeyboardValidationErrorEmptyInputNotAllowed = 11,
    FujiKeyboardValidationErrorUnknown = 12,
};

/// Immutable configuration DTO for a native SoftwareKeyboard prompt.
@interface FujiKeyboardRequest : NSObject

@property (nonatomic, readonly) uint64_t requestId;
@property (nonatomic, copy, readonly) NSString *title;
@property (nonatomic, copy, readonly) NSString *hintText;
@property (nonatomic, readonly) uint16_t maxTextLength;
@property (nonatomic, readonly) uint16_t maxDigits;
@property (nonatomic, readonly) BOOL multiline;
@property (nonatomic, readonly) BOOL preventDigit;
@property (nonatomic, readonly) FujiKeyboardType keyboardType;
@property (nonatomic, readonly) FujiKeyboardButtonConfig buttonConfig;
@property (nonatomic, copy, readonly) NSString *cancelLabel;
@property (nonatomic, copy, readonly) NSString *forgotLabel;
@property (nonatomic, copy, readonly) NSString *okLabel;

@end

/// Immutable configuration DTO for a SoftwareKeyboard callback error dialog.
@interface FujiKeyboardErrorRequest : NSObject

@property (nonatomic, readonly) uint64_t requestId;
@property (nonatomic, copy, readonly) NSString *message;

@end

/// Immutable Mii item displayed in the native MiiSelector sheet.
@interface FujiMiiEntry : NSObject

@property (nonatomic, readonly) NSInteger index;
@property (nonatomic, copy, readonly) NSString *name;
@property (nonatomic, copy, readonly) NSString *author;
@property (nonatomic, readonly) BOOL isStandard;

@end

/// Immutable configuration DTO for a native MiiSelector prompt.
@interface FujiMiiSelectorRequest : NSObject

@property (nonatomic, readonly) uint64_t requestId;
@property (nonatomic, copy, readonly) NSString *title;
@property (nonatomic, readonly) BOOL enableCancelButton;
@property (nonatomic, readonly) NSInteger initialIndex;
@property (nonatomic, copy, readonly) NSArray<FujiMiiEntry *> *miis;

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

/// Updates the active UI language code (`"de"` or `"en"`) used for core error descriptions.
- (void)setUILanguageCode:(NSString *)languageCode;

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
                    completion:(void (^)(BOOL success, NSError * _Nullable error))completion;

/// Queues a savestate save or load for `slot` (1..10) on the running core.
- (BOOL)saveStateToSlot:(uint32_t)slot;
- (BOOL)loadStateFromSlot:(uint32_t)slot;
- (BOOL)hasSaveStateInSlot:(uint32_t)slot forTitleID:(uint64_t)titleID;
- (nullable NSString *)saveStateBuildMismatchInSlot:(uint32_t)slot forTitleID:(uint64_t)titleID;
- (nullable NSDate *)saveStateTimestampInSlot:(uint32_t)slot forTitleID:(uint64_t)titleID;

/// Env-gated automated testing helpers (`AZAHAR_AUTO_ROM`, `AZAHAR_AUTO_STATE`, `AZAHAR_AUTO_SCRIPT`).
- (nullable FujiGameMetadata *)autoTestGameMetadata;
- (void)autoTestDidStartGame;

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

/// Returns the last sampled game FPS (true unique rendered frames/sec when available).
- (double)currentFPS;

/// Returns the last sampled displayed FPS (includes interpolated frames when active).
- (double)currentDisplayedFPS;

/// Returns YES while MetalFX frame interpolation is actively generating midpoint frames.
- (BOOL)isFrameInterpolationActive;

/// Returns the last sampled emulation speed percentage (100.0 = 100%).
- (double)currentEmulationSpeed;

- (BOOL)isRunning;
- (BOOL)isPaused;

/// Input profile selection preferring native `GameController.framework` with optional SDL2 fallback.
- (BOOL)hasConnectedGamepad;
- (nullable NSString *)connectedGamepadName;
- (BOOL)connectedGamepadIsNative;
- (float)connectedGamepadBatteryLevel;
/// -1 = unknown, 0 = discharging, 1 = charging, 2 = full.
- (NSInteger)connectedGamepadBatteryState;
- (BOOL)connectedGamepadSupportsMotion;
- (BOOL)connectedGamepadSupportsTouchpad;
- (BOOL)connectedGamepadSupportsHaptics;
- (void)testConnectedGamepadHaptics;
@property (nonatomic) BOOL preferGamepadInput;

/// Structured 3DS control bindings and interactive keyboard/gamepad remapping.
- (NSArray<FujiControlBinding *> *)controlBindings;
- (void)setKeyboardKeyCode:(uint16_t)macKeyCode forControlID:(NSString *)controlID;
- (void)beginGamepadInputCapture;
- (BOOL)pollGamepadCaptureForControlID:(NSString *)controlID;
- (void)cancelGamepadInputCapture;
- (void)resetControlBindingsToDefaults;

/// Live macOS audio output device enumeration and active CoreAudio status.
- (NSArray<NSString *> *)availableAudioOutputDevices;
- (NSString *)activeAudioBackendDisplayName;
- (NSString *)activeAudioDeviceSummary;

/// Reads, applies, persists (via `NSUserDefaults`), and resets core settings.
- (FujiSettingsSnapshot *)currentSettingsSnapshot;
- (void)applySettingsSnapshot:(FujiSettingsSnapshot *)snapshot;
- (FujiSettingsSnapshot *)resetSettingsToDefaults;

/// Persistent 3DS console profile (`Service::CFG` NAND savegame & `Service::PTM` play coins).
- (NSArray<FujiCountryEntry *> *)availableCountries;
- (BOOL)isCountryCode:(NSInteger)countryCode validForRegion:(NSInteger)regionValue;
- (FujiSystemProfile *)currentSystemProfile;
- (BOOL)applySystemProfile:(FujiSystemProfile *)profile
                     error:(NSError *_Nullable *_Nullable)error;

/// Returns the active Azahar user directory (`~/Library/Application Support/Azahar/`).
- (nullable NSString *)defaultUserDirectoryPath;

/// Resolves per-title save/extdata/mods/custom-textures directories and Metal shader cache stats.
- (FujiGamePathsInfo *)pathsInfoForTitleID:(uint64_t)titleID extdataID:(uint64_t)extdataID;

/// Creates `path` on disk if `createIfMissing` is YES and reveals it in Finder.
- (BOOL)ensureAndRevealDirectoryAtPath:(NSString *)path createIfMissing:(BOOL)createIfMissing;

/// Deletes all Metal disk shader cache files for `titleID` (refuses while that title is running).
- (NSUInteger)clearMetalShaderCacheForTitleID:(uint64_t)titleID;

/// Installs one or more `.cia` / `.bcia` / `.zcia` files (games, updates, DLC) asynchronously.
/// Both `progressHandler` and `completion` are invoked on the main queue.
- (void)installCIAFilesAtPaths:(NSArray<NSString *> *)paths
               progressHandler:(nullable void (^)(NSString *fileName, double progress))progressHandler
                    completion:(void (^)(FujiCIAInstallStatus status,
                                         NSArray<NSString *> *failedFiles))completion;

/// Reads, persists, checks, and clears per-game setting overrides keyed by 16-hex `titleID`.
- (FujiPerGameOverrides *)perGameOverridesForTitleID:(uint64_t)titleID;
- (void)savePerGameOverrides:(FujiPerGameOverrides *)overrides forTitleID:(uint64_t)titleID;
- (void)resetPerGameOverridesForTitleID:(uint64_t)titleID;
- (BOOL)hasPerGameOverridesForTitleID:(uint64_t)titleID;

/// Native 3DS applet request handlers (always invoked on the main queue).
@property (nonatomic, copy, nullable) void (^softwareKeyboardRequestHandler)(FujiKeyboardRequest *request);
@property (nonatomic, copy, nullable) void (^softwareKeyboardErrorHandler)(FujiKeyboardErrorRequest *request);
@property (nonatomic, copy, nullable) void (^miiSelectorRequestHandler)(FujiMiiSelectorRequest *request);

/// Synchronously validates software keyboard text against the active `Frontend::SoftwareKeyboard`
/// filters and `accept_mode`, returning a structured validation error code.
- (FujiKeyboardValidationError)validateSoftwareKeyboardInputCode:(NSString *)text
                                                       requestId:(uint64_t)requestId;

/// Submits the completed software keyboard result and unblocks the emulation thread.
- (void)submitSoftwareKeyboardRequestId:(uint64_t)requestId
                                   text:(NSString *)text
                                 button:(uint8_t)button;

/// Dismisses the active software keyboard callback error dialog and unblocks the emulation thread.
- (void)dismissSoftwareKeyboardErrorRequestId:(uint64_t)requestId;

/// Submits the MiiSelector choice and unblocks the emulation thread.
- (void)submitMiiSelectorRequestId:(uint64_t)requestId
                         cancelled:(BOOL)cancelled
                     selectedIndex:(NSInteger)selectedIndex;

@end

NS_ASSUME_NONNULL_END
