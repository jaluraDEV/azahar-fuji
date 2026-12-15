// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <AppKit/AppKit.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <clocale>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef HAVE_SDL2
#include <SDL.h>
#endif
#include "azahar_fuji_mac/FujiApplets.h"
#include "azahar_fuji_mac/FujiBridge.h"
#include "azahar_fuji_mac/FujiBridgeInternal.h"
#include "azahar_fuji_mac/FujiEmuWindow.h"
#include "common/apple_authorization.h"
#include "common/file_util.h"
#include "common/logging/backend.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/param_package.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/frontend/applets/default_applets.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/image_interface.h"
#include "core/hle/service/apt/applet_manager.h"
#include "core/hle/service/apt/apt.h"
#include "core/hle/service/hid/hid.h"
#include "core/hle/service/service.h"
#include "core/loader/loader.h"
#include "input_common/keyboard.h"
#include "input_common/main.h"
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"

NSNotificationName const FujiEmulationDidStopNotification = @"FujiEmulationDidStopNotification";

namespace {

// Normalized macOS ANSI virtual key codes matching `NSEvent.keyCode`.
constexpr int kMacKeyA = 0x00;
constexpr int kMacKeyS = 0x01;
constexpr int kMacKeyD = 0x02;
constexpr int kMacKeyF = 0x03;
constexpr int kMacKeyH = 0x04;
constexpr int kMacKeyG = 0x05;
constexpr int kMacKeyZ = 0x06;
constexpr int kMacKeyX = 0x07;
constexpr int kMacKeyQ = 0x0C;
constexpr int kMacKeyW = 0x0D;
constexpr int kMacKeyE = 0x0E;
constexpr int kMacKeyT = 0x11;
constexpr int kMacKey1 = 0x12;
constexpr int kMacKey2 = 0x13;
constexpr int kMacKeyI = 0x22;
constexpr int kMacKeyReturn = 0x24;
constexpr int kMacKeyL = 0x25;
constexpr int kMacKeyJ = 0x26;
constexpr int kMacKeyK = 0x28;
constexpr int kMacKeySpace = 0x31;
constexpr int kMacKeyShift = 0x38;
constexpr int kMacKeyRightShift = 0x3C;
constexpr int kMacKeyKeypadEnter = 0x4C;
constexpr int kMacKeyLeftArrow = 0x7B;
constexpr int kMacKeyRightArrow = 0x7C;
constexpr int kMacKeyDownArrow = 0x7D;
constexpr int kMacKeyUpArrow = 0x7E;

int TranslateMacKeyCode(uint16_t raw_key_code) {
    switch (raw_key_code) {
    case kMacKeyRightShift:
        return kMacKeyShift;
    case kMacKeyKeypadEnter:
        return kMacKeyReturn;
    default:
        return static_cast<int>(raw_key_code);
    }
}

struct ControlDescriptor {
    const char* control_id;
    const char* display_name;
    uint16_t default_key_code;
    Settings::NativeButton::Values native_button;
    const char* analog_dir; // Non-null only for Circle Pad directions
};

constexpr std::array<ControlDescriptor, 19> kControlDescriptors{{
    {"button_a", "A", kMacKeyX, Settings::NativeButton::A, nullptr},
    {"button_b", "B", kMacKeyZ, Settings::NativeButton::B, nullptr},
    {"button_x", "X", kMacKeyS, Settings::NativeButton::X, nullptr},
    {"button_y", "Y", kMacKeyA, Settings::NativeButton::Y, nullptr},
    {"button_l", "L", kMacKeyQ, Settings::NativeButton::L, nullptr},
    {"button_r", "R", kMacKeyE, Settings::NativeButton::R, nullptr},
    {"button_zl", "ZL", kMacKey1, Settings::NativeButton::ZL, nullptr},
    {"button_zr", "ZR", kMacKey2, Settings::NativeButton::ZR, nullptr},
    {"circle_up", "Circle Pad Hoch", kMacKeyUpArrow, Settings::NativeButton::NumButtons, "up"},
    {"circle_down", "Circle Pad Runter", kMacKeyDownArrow, Settings::NativeButton::NumButtons, "down"},
    {"circle_left", "Circle Pad Links", kMacKeyLeftArrow, Settings::NativeButton::NumButtons, "left"},
    {"circle_right", "Circle Pad Rechts", kMacKeyRightArrow, Settings::NativeButton::NumButtons, "right"},
    {"button_up", "D-Pad Hoch", kMacKeyI, Settings::NativeButton::Up, nullptr},
    {"button_down", "D-Pad Runter", kMacKeyK, Settings::NativeButton::Down, nullptr},
    {"button_left", "D-Pad Links", kMacKeyJ, Settings::NativeButton::Left, nullptr},
    {"button_right", "D-Pad Rechts", kMacKeyL, Settings::NativeButton::Right, nullptr},
    {"button_start", "Start", kMacKeyReturn, Settings::NativeButton::Start, nullptr},
    {"button_select", "Select", kMacKeyShift, Settings::NativeButton::Select, nullptr},
    {"button_home", "Home", kMacKeyW, Settings::NativeButton::Home, nullptr},
}};

const ControlDescriptor* FindControlDescriptor(std::string_view control_id) {
    for (const auto& desc : kControlDescriptors) {
        if (control_id == desc.control_id) {
            return &desc;
        }
    }
    return nullptr;
}

std::string MacKeyCodeToDisplayString(uint16_t raw_key_code) {
    const int code = TranslateMacKeyCode(raw_key_code);
    switch (code) {
    case 0x00: return "A";
    case 0x01: return "S";
    case 0x02: return "D";
    case 0x03: return "F";
    case 0x04: return "H";
    case 0x05: return "G";
    case 0x06: return "Z";
    case 0x07: return "X";
    case 0x08: return "C";
    case 0x09: return "V";
    case 0x0B: return "B";
    case 0x0C: return "Q";
    case 0x0D: return "W";
    case 0x0E: return "E";
    case 0x0F: return "R";
    case 0x10: return "Y";
    case 0x11: return "T";
    case 0x12: return "1";
    case 0x13: return "2";
    case 0x14: return "3";
    case 0x15: return "4";
    case 0x16: return "6";
    case 0x17: return "5";
    case 0x18: return "=";
    case 0x19: return "9";
    case 0x1A: return "7";
    case 0x1B: return "-";
    case 0x1C: return "8";
    case 0x1D: return "0";
    case 0x1E: return "]";
    case 0x1F: return "O";
    case 0x20: return "U";
    case 0x21: return "[";
    case 0x22: return "I";
    case 0x23: return "P";
    case 0x24: return "↩ Return";
    case 0x25: return "L";
    case 0x26: return "J";
    case 0x27: return "'";
    case 0x28: return "K";
    case 0x29: return ";";
    case 0x2A: return "\\";
    case 0x2B: return ",";
    case 0x2C: return "/";
    case 0x2D: return "N";
    case 0x2E: return "M";
    case 0x2F: return ".";
    case 0x30: return "⇥ Tab";
    case 0x31: return "␣ Space";
    case 0x32: return "`";
    case 0x33: return "⌫ Delete";
    case 0x35: return "Esc";
    case 0x38: return "⇧ Shift";
    case 0x39: return "⇪ Caps";
    case 0x3A:
    case 0x3D: return "⌥ Option";
    case 0x3B:
    case 0x3E: return "⌃ Ctrl";
    case 0x52: return "Num 0";
    case 0x53: return "Num 1";
    case 0x54: return "Num 2";
    case 0x55: return "Num 3";
    case 0x56: return "Num 4";
    case 0x57: return "Num 5";
    case 0x58: return "Num 6";
    case 0x59: return "Num 7";
    case 0x5B: return "Num 8";
    case 0x5C: return "Num 9";
    case 0x7A: return "F1";
    case 0x78: return "F2";
    case 0x63: return "F3";
    case 0x76: return "F4";
    case 0x60: return "F5";
    case 0x61: return "F6";
    case 0x62: return "F7";
    case 0x64: return "F8";
    case 0x65: return "F9";
    case 0x6D: return "F10";
    case 0x67: return "F11";
    case 0x6F: return "F12";
    case 0x7B: return "←";
    case 0x7C: return "→";
    case 0x7D: return "↓";
    case 0x7E: return "↑";
    default:
        return fmt::format("Key 0x{:02X}", code);
    }
}

std::string PrettifyGamepadText(std::string raw) {
    if (raw.empty() || raw == "[not set]" || raw == "[unknown]" || raw == "[unused]") {
        return "—";
    }
    if (raw == "LeftY-") return "L-Stick ↑";
    if (raw == "LeftY+") return "L-Stick ↓";
    if (raw == "LeftX-") return "L-Stick ←";
    if (raw == "LeftX+") return "L-Stick →";
    return raw;
}

uint16_t LookupKeyCode(const std::unordered_map<std::string, uint16_t>& key_bindings,
                       std::string_view control_id, uint16_t fallback) {
    if (const auto it = key_bindings.find(std::string(control_id)); it != key_bindings.end()) {
        return it->second;
    }
    return fallback;
}

Settings::InputProfile BuildKeyboardProfile(
    const std::unordered_map<std::string, uint16_t>& key_bindings) {
    Settings::InputProfile profile{};
    profile.name = "Keyboard";
    for (const auto& desc : kControlDescriptors) {
        if (desc.native_button < Settings::NativeButton::NumButtons) {
            const uint16_t key_code = LookupKeyCode(key_bindings, desc.control_id, desc.default_key_code);
            profile.buttons[desc.native_button] =
                InputCommon::GenerateKeyboardParam(TranslateMacKeyCode(key_code));
        }
    }

    const int up_key = TranslateMacKeyCode(LookupKeyCode(key_bindings, "circle_up", kMacKeyUpArrow));
    const int down_key = TranslateMacKeyCode(LookupKeyCode(key_bindings, "circle_down", kMacKeyDownArrow));
    const int left_key = TranslateMacKeyCode(LookupKeyCode(key_bindings, "circle_left", kMacKeyLeftArrow));
    const int right_key = TranslateMacKeyCode(LookupKeyCode(key_bindings, "circle_right", kMacKeyRightArrow));
    profile.analogs[Settings::NativeAnalog::CirclePad] = InputCommon::GenerateAnalogParamFromKeys(
        up_key, down_key, left_key, right_key, kMacKeySpace, 0.5f);
    profile.analogs[Settings::NativeAnalog::CStick] = InputCommon::GenerateAnalogParamFromKeys(
        kMacKeyT, kMacKeyG, kMacKeyF, kMacKeyH, kMacKeyD, 0.5f);

    profile.motion_device = "engine:motion_emu";
    profile.touch_device = "engine:emu_window";
    profile.use_touchpad = false;
    profile.use_touch_from_button = false;
    return profile;
}

#ifdef HAVE_SDL2
std::string MakeSDLAxisButtonParam(const std::string& guid, int axis, const char* direction,
                                   const char* threshold) {
    Common::ParamPackage param{
        {"engine", "sdl"},
        {"guid", guid},
        {"port", "0"},
        {"api", "controller"},
        {"axis", std::to_string(axis)},
        {"direction", direction},
        {"threshold", threshold},
    };
    return param.Serialize();
}
#endif

bool TryBuildSDLGamepadProfile(
    const std::unordered_map<std::string, std::string>& gamepad_overrides,
    Settings::InputProfile& out_profile) {
#ifdef HAVE_SDL2
    SDL_LockJoysticks();
    SCOPE_EXIT({ SDL_UnlockJoysticks(); });

    const int num_joysticks = SDL_NumJoysticks();
    for (int idx = 0; idx < num_joysticks; ++idx) {
        if (!SDL_IsGameController(idx)) {
            continue;
        }
        const SDL_JoystickGUID guid = SDL_JoystickGetDeviceGUID(idx);
        char guid_buf[33]{};
        SDL_JoystickGetGUIDString(guid, guid_buf, sizeof(guid_buf));
        const std::string guid_str(guid_buf);

        // Seed button query using right face button ('B' in Xbox layout = standard physical right
        // button mapping to 3DS 'A').
        Common::ParamPackage seed{
            {"engine", "sdl"},
            {"guid", guid_str},
            {"port", "0"},
            {"api", "controller"},
            {"button", std::to_string(SDL_CONTROLLER_BUTTON_B)},
        };

        out_profile = Settings::InputProfile{};
        out_profile.name = "SDL Gamepad";
        for (int b = 0; b < Settings::NativeButton::NumButtons; ++b) {
            const auto bound = InputCommon::GetControllerButtonBinds(seed, b);
            out_profile.buttons[static_cast<std::size_t>(b)] =
                bound.Has("engine") ? bound.Serialize() : std::string{};
        }
        for (int a = 0; a < Settings::NativeAnalog::NumAnalogs; ++a) {
            const auto bound = InputCommon::GetControllerAnalogBinds(seed, a);
            out_profile.analogs[static_cast<std::size_t>(a)] =
                bound.Has("engine") ? bound.Serialize() : std::string{};
        }

        // Apply custom gamepad button overrides if configured.
        bool has_circle_override = false;
        for (const auto& desc : kControlDescriptors) {
            const auto it = gamepad_overrides.find(desc.control_id);
            if (it == gamepad_overrides.end() || it->second.empty()) {
                continue;
            }
            if (desc.native_button < Settings::NativeButton::NumButtons) {
                out_profile.buttons[desc.native_button] = it->second;
            } else if (desc.analog_dir != nullptr) {
                has_circle_override = true;
            }
        }

        if (has_circle_override) {
            auto dir_param = [&](const char* cid, int fallback_axis, const char* fallback_dir,
                                 const char* fallback_threshold) -> std::string {
                if (const auto it = gamepad_overrides.find(cid);
                    it != gamepad_overrides.end() && !it->second.empty()) {
                    return it->second;
                }
                return MakeSDLAxisButtonParam(guid_str, fallback_axis, fallback_dir,
                                              fallback_threshold);
            };
            Common::ParamPackage circle_pkg{
                {"engine", "analog_from_button"},
                {"up", dir_param("circle_up", SDL_CONTROLLER_AXIS_LEFTY, "-", "-0.5")},
                {"down", dir_param("circle_down", SDL_CONTROLLER_AXIS_LEFTY, "+", "0.5")},
                {"left", dir_param("circle_left", SDL_CONTROLLER_AXIS_LEFTX, "-", "-0.5")},
                {"right", dir_param("circle_right", SDL_CONTROLLER_AXIS_LEFTX, "+", "0.5")},
                {"modifier_scale", "0.5"},
            };
            out_profile.analogs[Settings::NativeAnalog::CirclePad] = circle_pkg.Serialize();
        }

        out_profile.motion_device = "engine:motion_emu";
        out_profile.touch_device = "engine:emu_window";
        return true;
    }
#endif
    return false;
}

bool HasSDLGamepadConnected() {
#ifdef HAVE_SDL2
    SDL_LockJoysticks();
    SCOPE_EXIT({ SDL_UnlockJoysticks(); });

    const int num_joysticks = SDL_NumJoysticks();
    for (int idx = 0; idx < num_joysticks; ++idx) {
        if (SDL_IsGameController(idx)) {
            return true;
        }
    }
#endif
    return false;
}

NSString* ConnectedSDLGamepadName() {
#ifdef HAVE_SDL2
    SDL_LockJoysticks();
    SCOPE_EXIT({ SDL_UnlockJoysticks(); });

    const int num_joysticks = SDL_NumJoysticks();
    for (int idx = 0; idx < num_joysticks; ++idx) {
        if (!SDL_IsGameController(idx)) {
            continue;
        }
        const char* name = SDL_GameControllerNameForIndex(idx);
        if (name && name[0] != '\0') {
            NSString* ns_name = [NSString stringWithUTF8String:name];
            if (ns_name) {
                return ns_name;
            }
        }
        return @"SDL Gamepad";
    }
#endif
    return nil;
}

NSString* DescribeLoadFailure(Core::System::ResultStatus status, const std::string& path,
                              const std::string& details) {
    const std::string ext =
        std::filesystem::path(path).extension().string();
    if (status == Core::System::ResultStatus::ErrorGetLoader &&
        (ext == ".cia" || ext == ".zcia" || ext == ".bcia" || ext == ".CIA" || ext == ".ZCIA" ||
         ext == ".BCIA")) {
        return @"CIA archives must be installed to the SDMC before launching. "
               @"Select an installed app, .3ds, .cci, .cxi, or .3dsx file.";
    }

    switch (status) {
    case Core::System::ResultStatus::ErrorGetLoader:
        return @"Unsupported or unreadable ROM file format.";
    case Core::System::ResultStatus::ErrorLoader_ErrorEncrypted:
        return @"Encrypted ROMs are not supported. Use a decrypted ROM dump.";
    case Core::System::ResultStatus::ErrorLoader_ErrorInvalidFormat:
        return @"Invalid or corrupted ROM container format.";
    case Core::System::ResultStatus::ErrorLoader_ErrorGbaTitle:
        return @"GBA Virtual Console titles are not supported.";
    case Core::System::ResultStatus::ErrorN3DSApplication:
        return @"This title requires New 3DS mode.";
    case Core::System::ResultStatus::ErrorSystemFiles:
        return @"Missing required 3DS system files.";
    case Core::System::ResultStatus::ErrorArticDisconnected:
        return [NSString stringWithFormat:@"Artic server error: %s", details.c_str()];
    default:
        if (!details.empty()) {
            return [NSString stringWithFormat:@"Failed to load ROM (status %u): %s",
                                              static_cast<unsigned>(status), details.c_str()];
        }
        return [NSString stringWithFormat:@"Failed to load ROM (status %u).",
                                          static_cast<unsigned>(status)];
    }
}

struct FujiBridgeState {
    std::unique_ptr<FujiEmuWindow> emu_window;
    std::thread emu_thread;

    std::mutex emu_window_mutex;
    std::mutex state_mutex;
    std::condition_variable state_cv;

    std::atomic<bool> initialized{false};
    std::atomic<bool> emulation_busy{false};
    std::atomic_bool stop_requested{false};
    std::atomic<bool> stop_initiated_by_host{false};
    std::atomic<bool> paused{false};

    std::atomic<double> cached_fps{0.0};
    std::atomic<double> cached_speed{0.0};
    std::atomic<bool> prefer_gamepad{true};
    std::atomic<bool> use_frame_limit{true};
    std::atomic<double> frame_limit_percent{100.0};

    std::unordered_map<std::string, uint16_t> key_bindings;
    std::unordered_map<std::string, std::string> gamepad_overrides;
    std::vector<std::unique_ptr<InputCommon::Polling::DevicePoller>> active_pollers;

    dispatch_queue_t scanner_queue = nil;
    std::shared_ptr<FujiInternal::FujiAppletCoordinator> applet_coordinator =
        std::make_shared<FujiInternal::FujiAppletCoordinator>();
};

NSString* const kDefaultsGraphicsAPI = @"fuji.settings.graphicsAPI";
NSString* const kDefaultsResolutionFactor = @"fuji.settings.resolutionFactor";
NSString* const kDefaultsMetalFX = @"fuji.settings.enableMetalFXUpscaling";
NSString* const kDefaultsAnisotropic = @"fuji.settings.anisotropicFiltering";
NSString* const kDefaultsMetalAsync = @"fuji.settings.metalAsyncShaderCompilation";
NSString* const kDefaultsVulkanAsync = @"fuji.settings.vulkanAsyncShaderCompilation";
NSString* const kDefaultsDiskShaderCache = @"fuji.settings.useDiskShaderCache";
NSString* const kDefaultsVSync = @"fuji.settings.useVSync";
NSString* const kDefaultsLayoutOption = @"fuji.settings.layoutOption";
NSString* const kDefaultsSwapScreen = @"fuji.settings.swapScreen";
NSString* const kDefaultsVolume = @"fuji.settings.volume";
NSString* const kDefaultsAudioStretching = @"fuji.settings.enableAudioStretching";
NSString* const kDefaultsIsNew3DS = @"fuji.settings.isNew3DS";
NSString* const kDefaultsRegionValue = @"fuji.settings.regionValue";
NSString* const kDefaultsUseFrameLimit = @"fuji.settings.useFrameLimit";
NSString* const kDefaultsFrameLimitPercent = @"fuji.settings.frameLimitPercent";
NSString* const kDefaultsPreferGamepad = @"fuji.settings.preferGamepadInput";
NSString* const kDefaultsKeyboardPrefix = @"fuji.controls.keyboard.";
NSString* const kDefaultsGamepadPrefix = @"fuji.controls.gamepad.";

uint32_t SanitizeGraphicsAPI(uint32_t value) {
    return value <= 2u ? value : 0u;
}

Settings::GraphicsAPI GraphicsAPIFromSnapshot(uint32_t value) {
    switch (SanitizeGraphicsAPI(value)) {
    case 1u:
        return Settings::GraphicsAPI::Vulkan;
    case 2u:
        return Settings::GraphicsAPI::Software;
    case 0u:
    default:
        return Settings::GraphicsAPI::Metal;
    }
}

uint32_t SnapshotFromGraphicsAPI(Settings::GraphicsAPI api) {
    switch (api) {
    case Settings::GraphicsAPI::Vulkan:
        return 1u;
    case Settings::GraphicsAPI::Software:
        return 2u;
    case Settings::GraphicsAPI::Metal:
    default:
        return 0u;
    }
}

void LoadControlBindingsFromDefaults(FujiBridgeState& state) {
    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    state.key_bindings.clear();
    state.gamepad_overrides.clear();

    for (const auto& desc : kControlDescriptors) {
        NSString* cid = [NSString stringWithUTF8String:desc.control_id];
        NSString* kb_key = [kDefaultsKeyboardPrefix stringByAppendingString:cid];
        if ([defaults objectForKey:kb_key] != nil) {
            const NSInteger stored = [defaults integerForKey:kb_key];
            if (stored >= 0 && stored <= 0xFFFF) {
                state.key_bindings[desc.control_id] = static_cast<uint16_t>(stored);
            } else {
                state.key_bindings[desc.control_id] = desc.default_key_code;
            }
        } else {
            state.key_bindings[desc.control_id] = desc.default_key_code;
        }

        NSString* gp_key = [kDefaultsGamepadPrefix stringByAppendingString:cid];
        NSString* gp_val = [defaults stringForKey:gp_key];
        if (gp_val != nil && gp_val.length > 0) {
            const char* utf8 = [gp_val UTF8String];
            if (utf8 && utf8[0] != '\0') {
                state.gamepad_overrides[desc.control_id] = std::string(utf8);
            }
        }
    }
}

void PersistKeyBindingToDefaults(const std::string& control_id, uint16_t key_code) {
    NSString* cid = [NSString stringWithUTF8String:control_id.c_str()];
    NSString* kb_key = [kDefaultsKeyboardPrefix stringByAppendingString:cid];
    [[NSUserDefaults standardUserDefaults] setInteger:static_cast<NSInteger>(key_code)
                                               forKey:kb_key];
}

void PersistGamepadOverrideToDefaults(const std::string& control_id, const std::string& serialized) {
    NSString* cid = [NSString stringWithUTF8String:control_id.c_str()];
    NSString* gp_key = [kDefaultsGamepadPrefix stringByAppendingString:cid];
    NSString* val = [NSString stringWithUTF8String:serialized.c_str()];
    if (val) {
        [[NSUserDefaults standardUserDefaults] setObject:val forKey:gp_key];
    }
}

void ClearControlBindingsDefaults() {
    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    for (const auto& desc : kControlDescriptors) {
        NSString* cid = [NSString stringWithUTF8String:desc.control_id];
        [defaults removeObjectForKey:[kDefaultsKeyboardPrefix stringByAppendingString:cid]];
        [defaults removeObjectForKey:[kDefaultsGamepadPrefix stringByAppendingString:cid]];
    }
}

uint32_t SanitizeResolutionFactor(uint32_t value) {
    return std::min<uint32_t>(value, 6u);
}

uint32_t SanitizeAnisotropicFiltering(uint32_t value) {
    return std::min<uint32_t>(value, 4u);
}

uint32_t SanitizeLayoutOption(uint32_t value) {
    switch (static_cast<Settings::LayoutOption>(value)) {
    case Settings::LayoutOption::Default:
    case Settings::LayoutOption::SingleScreen:
    case Settings::LayoutOption::LargeScreen:
    case Settings::LayoutOption::SideScreen:
    case Settings::LayoutOption::HybridScreen:
        return value;
    default:
        return static_cast<uint32_t>(Settings::LayoutOption::Default);
    }
}

int32_t SanitizeRegionValue(int32_t value) {
    return std::clamp<int32_t>(value, Settings::REGION_VALUE_AUTO_SELECT, 6);
}

float SanitizeVolume(float value) {
    return std::clamp(value, 0.0f, 1.0f);
}

double SanitizeFrameLimitPercent(double value) {
    return std::clamp(value, 10.0, 400.0);
}

bool ReadBoolDefault(NSUserDefaults* defaults, NSString* key, bool fallback) {
    if ([defaults objectForKey:key] == nil) {
        return fallback;
    }
    return [defaults boolForKey:key] ? true : false;
}

NSInteger ReadIntDefault(NSUserDefaults* defaults, NSString* key, NSInteger fallback) {
    if ([defaults objectForKey:key] == nil) {
        return fallback;
    }
    return [defaults integerForKey:key];
}

double ReadDoubleDefault(NSUserDefaults* defaults, NSString* key, double fallback) {
    if ([defaults objectForKey:key] == nil) {
        return fallback;
    }
    return [defaults doubleForKey:key];
}

FujiSettingsSnapshot* MakeDefaultSnapshot() {
    FujiSettingsSnapshot* snapshot = [[FujiSettingsSnapshot alloc] init];
    snapshot.graphicsAPI = 0;
    snapshot.resolutionFactor = 0;
    snapshot.enableMetalFXUpscaling = NO;
    snapshot.anisotropicFiltering =
        static_cast<uint32_t>(Settings::AnisotropicFiltering::X16);
    snapshot.metalAsyncShaderCompilation = YES;
    snapshot.vulkanAsyncShaderCompilation = NO;
    snapshot.useDiskShaderCache = YES;
    snapshot.useVSync = YES;
    snapshot.layoutOption = static_cast<uint32_t>(Settings::LayoutOption::Default);
    snapshot.swapScreen = NO;
    snapshot.volume = 1.0f;
    snapshot.enableAudioStretching = NO;
    snapshot.isNew3DS = YES;
    snapshot.regionValue = Settings::REGION_VALUE_AUTO_SELECT;
    snapshot.useFrameLimit = YES;
    snapshot.frameLimitPercent = 100.0;
    snapshot.preferGamepadInput = YES;
    return snapshot;
}

void ApplySnapshotValuesToCore(FujiSettingsSnapshot* snapshot, FujiBridgeState& state,
                               bool allow_api_change) {
    const uint32_t resolution = SanitizeResolutionFactor(snapshot.resolutionFactor);
    const uint32_t af = SanitizeAnisotropicFiltering(snapshot.anisotropicFiltering);
    const uint32_t layout = SanitizeLayoutOption(snapshot.layoutOption);
    const float volume = SanitizeVolume(snapshot.volume);
    const int32_t region = SanitizeRegionValue(snapshot.regionValue);
    const bool use_limit = snapshot.useFrameLimit ? true : false;
    const double limit_pct = SanitizeFrameLimitPercent(snapshot.frameLimitPercent);

    if (allow_api_change) {
        const Settings::GraphicsAPI api = GraphicsAPIFromSnapshot(snapshot.graphicsAPI);
        Settings::values.graphics_api.SetValue(api);
        Settings::values.use_hw_shader.SetValue(api != Settings::GraphicsAPI::Software);
    }
    Settings::values.output_type.SetValue(AudioCore::SinkType::Auto);
    Settings::values.output_device.SetValue("Auto");
    Settings::values.async_presentation.SetValue(true);

    Settings::values.resolution_factor.SetValue(resolution);
    Settings::values.enable_metalfx_upscaling.SetValue(snapshot.enableMetalFXUpscaling ? true : false);
    Settings::values.metal_anisotropic_filtering.SetValue(
        static_cast<Settings::AnisotropicFiltering>(af));
    Settings::values.metal_async_shader_compilation.SetValue(
        snapshot.metalAsyncShaderCompilation ? true : false);
    Settings::values.async_shader_compilation.SetValue(
        snapshot.vulkanAsyncShaderCompilation ? true : false);
    Settings::values.use_disk_shader_cache.SetValue(snapshot.useDiskShaderCache ? true : false);
    Settings::values.use_vsync.SetValue(snapshot.useVSync ? true : false);
    Settings::values.layout_option.SetValue(static_cast<Settings::LayoutOption>(layout));
    Settings::values.swap_screen.SetValue(snapshot.swapScreen ? true : false);

    Settings::values.volume.SetValue(volume);
    Settings::values.enable_audio_stretching.SetValue(
        snapshot.enableAudioStretching ? true : false);

    Settings::values.is_new_3ds.SetValue(snapshot.isNew3DS ? true : false);
    Settings::values.region_value.SetValue(region);
    Settings::values.frame_limit.SetValue(use_limit ? limit_pct : 0.0);

    state.use_frame_limit.store(use_limit, std::memory_order_release);
    state.frame_limit_percent.store(limit_pct, std::memory_order_release);
    state.prefer_gamepad.store(snapshot.preferGamepadInput ? true : false, std::memory_order_release);
}

void PersistSnapshotToDefaults(FujiSettingsSnapshot* snapshot, bool persist_api) {
    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    if (persist_api) {
        [defaults setInteger:static_cast<NSInteger>(SanitizeGraphicsAPI(snapshot.graphicsAPI))
                      forKey:kDefaultsGraphicsAPI];
    }
    [defaults setInteger:static_cast<NSInteger>(SanitizeResolutionFactor(snapshot.resolutionFactor))
                  forKey:kDefaultsResolutionFactor];
    [defaults setBool:snapshot.enableMetalFXUpscaling forKey:kDefaultsMetalFX];
    [defaults
        setInteger:static_cast<NSInteger>(SanitizeAnisotropicFiltering(snapshot.anisotropicFiltering))
            forKey:kDefaultsAnisotropic];
    [defaults setBool:snapshot.metalAsyncShaderCompilation forKey:kDefaultsMetalAsync];
    [defaults setBool:snapshot.vulkanAsyncShaderCompilation forKey:kDefaultsVulkanAsync];
    [defaults setBool:snapshot.useDiskShaderCache forKey:kDefaultsDiskShaderCache];
    [defaults setBool:snapshot.useVSync forKey:kDefaultsVSync];
    [defaults setInteger:static_cast<NSInteger>(SanitizeLayoutOption(snapshot.layoutOption))
                  forKey:kDefaultsLayoutOption];
    [defaults setBool:snapshot.swapScreen forKey:kDefaultsSwapScreen];
    [defaults setDouble:static_cast<double>(SanitizeVolume(snapshot.volume))
                 forKey:kDefaultsVolume];
    [defaults setBool:snapshot.enableAudioStretching forKey:kDefaultsAudioStretching];
    [defaults setBool:snapshot.isNew3DS forKey:kDefaultsIsNew3DS];
    [defaults setInteger:static_cast<NSInteger>(SanitizeRegionValue(snapshot.regionValue))
                  forKey:kDefaultsRegionValue];
    [defaults setBool:snapshot.useFrameLimit forKey:kDefaultsUseFrameLimit];
    [defaults setDouble:SanitizeFrameLimitPercent(snapshot.frameLimitPercent)
                 forKey:kDefaultsFrameLimitPercent];
    [defaults setBool:snapshot.preferGamepadInput forKey:kDefaultsPreferGamepad];
}

FujiSettingsSnapshot* LoadSnapshotFromDefaults() {
    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    FujiSettingsSnapshot* snapshot = MakeDefaultSnapshot();

    const NSInteger raw_api = ReadIntDefault(defaults, kDefaultsGraphicsAPI, 0);
    snapshot.graphicsAPI = SanitizeGraphicsAPI(raw_api < 0 ? 0u : static_cast<uint32_t>(raw_api));

    const NSInteger raw_res = ReadIntDefault(defaults, kDefaultsResolutionFactor, 0);
    snapshot.resolutionFactor = SanitizeResolutionFactor(
        raw_res < 0 ? 0u : static_cast<uint32_t>(raw_res));
    snapshot.enableMetalFXUpscaling = ReadBoolDefault(defaults, kDefaultsMetalFX, false) ? YES : NO;

    const NSInteger raw_af = ReadIntDefault(
        defaults, kDefaultsAnisotropic, static_cast<NSInteger>(Settings::AnisotropicFiltering::X16));
    snapshot.anisotropicFiltering =
        SanitizeAnisotropicFiltering(raw_af < 0 ? 0u : static_cast<uint32_t>(raw_af));

    snapshot.metalAsyncShaderCompilation =
        ReadBoolDefault(defaults, kDefaultsMetalAsync, true) ? YES : NO;
    snapshot.vulkanAsyncShaderCompilation =
        ReadBoolDefault(defaults, kDefaultsVulkanAsync, false) ? YES : NO;
    snapshot.useDiskShaderCache =
        ReadBoolDefault(defaults, kDefaultsDiskShaderCache, true) ? YES : NO;
    snapshot.useVSync = ReadBoolDefault(defaults, kDefaultsVSync, true) ? YES : NO;

    const NSInteger raw_layout = ReadIntDefault(defaults, kDefaultsLayoutOption, 0);
    snapshot.layoutOption =
        SanitizeLayoutOption(raw_layout < 0 ? 0u : static_cast<uint32_t>(raw_layout));
    snapshot.swapScreen = ReadBoolDefault(defaults, kDefaultsSwapScreen, false) ? YES : NO;

    snapshot.volume = SanitizeVolume(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsVolume, 1.0)));
    snapshot.enableAudioStretching =
        ReadBoolDefault(defaults, kDefaultsAudioStretching, false) ? YES : NO;

    snapshot.isNew3DS = ReadBoolDefault(defaults, kDefaultsIsNew3DS, true) ? YES : NO;
    const NSInteger raw_region =
        ReadIntDefault(defaults, kDefaultsRegionValue, Settings::REGION_VALUE_AUTO_SELECT);
    snapshot.regionValue = SanitizeRegionValue(static_cast<int32_t>(raw_region));
    snapshot.useFrameLimit = ReadBoolDefault(defaults, kDefaultsUseFrameLimit, true) ? YES : NO;
    snapshot.frameLimitPercent =
        SanitizeFrameLimitPercent(ReadDoubleDefault(defaults, kDefaultsFrameLimitPercent, 100.0));
    snapshot.preferGamepadInput = ReadBoolDefault(defaults, kDefaultsPreferGamepad, true) ? YES : NO;

    return snapshot;
}

FujiSettingsSnapshot* BuildSnapshotFromCoreState(const FujiBridgeState& state) {
    FujiSettingsSnapshot* snapshot = [[FujiSettingsSnapshot alloc] init];
    snapshot.graphicsAPI = SnapshotFromGraphicsAPI(Settings::values.graphics_api.GetValue(true));
    snapshot.resolutionFactor =
        SanitizeResolutionFactor(Settings::values.resolution_factor.GetValue(true));
    snapshot.enableMetalFXUpscaling =
        Settings::values.enable_metalfx_upscaling.GetValue(true) ? YES : NO;
    snapshot.anisotropicFiltering = SanitizeAnisotropicFiltering(
        static_cast<uint32_t>(Settings::values.metal_anisotropic_filtering.GetValue(true)));
    snapshot.metalAsyncShaderCompilation =
        Settings::values.metal_async_shader_compilation.GetValue(true) ? YES : NO;
    snapshot.vulkanAsyncShaderCompilation =
        Settings::values.async_shader_compilation.GetValue(true) ? YES : NO;
    snapshot.useDiskShaderCache =
        Settings::values.use_disk_shader_cache.GetValue(true) ? YES : NO;
    snapshot.useVSync = Settings::values.use_vsync.GetValue(true) ? YES : NO;
    snapshot.layoutOption =
        SanitizeLayoutOption(static_cast<uint32_t>(Settings::values.layout_option.GetValue(true)));
    snapshot.swapScreen = Settings::values.swap_screen.GetValue(true) ? YES : NO;
    snapshot.volume = SanitizeVolume(Settings::values.volume.GetValue(true));
    snapshot.enableAudioStretching =
        Settings::values.enable_audio_stretching.GetValue(true) ? YES : NO;
    snapshot.isNew3DS = Settings::values.is_new_3ds.GetValue(true) ? YES : NO;
    snapshot.regionValue = SanitizeRegionValue(Settings::values.region_value.GetValue(true));

    const double core_limit = Settings::values.frame_limit.GetValue(true);
    snapshot.useFrameLimit = state.use_frame_limit.load(std::memory_order_acquire) && core_limit > 0.0
                                 ? YES
                                 : NO;
    snapshot.frameLimitPercent =
        core_limit > 0.0 ? SanitizeFrameLimitPercent(core_limit)
                         : state.frame_limit_percent.load(std::memory_order_acquire);
    snapshot.preferGamepadInput =
        state.prefer_gamepad.load(std::memory_order_acquire) ? YES : NO;
    return snapshot;
}

} // namespace

@implementation FujiGameMetadata

- (instancetype)initWithPath:(NSString*)path
                       title:(NSString*)title
                   longTitle:(NSString*)longTitle
                   publisher:(NSString*)publisher
                      region:(NSString*)region
                    fileType:(NSString*)fileType
                     titleID:(uint64_t)titleID
                    fileSize:(uint64_t)fileSize
                    iconRGBA:(NSData*)iconRGBA
                 isInstalled:(BOOL)isInstalled {
    self = [super init];
    if (self) {
        _path = [path copy];
        _title = [title copy];
        _longTitle = [longTitle copy];
        _publisher = [publisher copy];
        _region = [region copy];
        _fileType = [fileType copy];
        _titleID = titleID;
        _fileSize = fileSize;
        _iconRGBA = iconRGBA;
        _isInstalled = isInstalled;
    }
    return self;
}

@end

@implementation FujiSettingsSnapshot

- (instancetype)init {
    self = [super init];
    if (self) {
        _graphicsAPI = 0;
        _resolutionFactor = 0;
        _enableMetalFXUpscaling = NO;
        _anisotropicFiltering = static_cast<uint32_t>(Settings::AnisotropicFiltering::X16);
        _metalAsyncShaderCompilation = YES;
        _vulkanAsyncShaderCompilation = NO;
        _useDiskShaderCache = YES;
        _useVSync = YES;
        _layoutOption = static_cast<uint32_t>(Settings::LayoutOption::Default);
        _swapScreen = NO;
        _volume = 1.0f;
        _enableAudioStretching = NO;
        _isNew3DS = YES;
        _regionValue = Settings::REGION_VALUE_AUTO_SELECT;
        _useFrameLimit = YES;
        _frameLimitPercent = 100.0;
        _preferGamepadInput = YES;
    }
    return self;
}

@end

@implementation FujiControlBinding

- (instancetype)initWithControlID:(NSString*)controlID
                      displayName:(NSString*)displayName
                   keyDisplayName:(NSString*)keyDisplayName
               gamepadDisplayName:(NSString*)gamepadDisplayName
                       macKeyCode:(uint16_t)macKeyCode {
    self = [super init];
    if (self) {
        _controlID = [controlID copy];
        _displayName = [displayName copy];
        _keyDisplayName = [keyDisplayName copy];
        _gamepadDisplayName = [gamepadDisplayName copy];
        _macKeyCode = macKeyCode;
    }
    return self;
}

@end

@interface FujiCoreController () {
    std::unique_ptr<FujiBridgeState> _state;
    NSArray<FujiGameMetadata*>* _cachedGames;
}
@end

@implementation FujiCoreController

+ (instancetype)sharedController {
    static FujiCoreController* instance = nil;
    static dispatch_once_t onceToken;
    dispatch_once(&onceToken, ^{
        instance = [[FujiCoreController alloc] initPrivate];
    });
    return instance;
}

- (instancetype)initPrivate {
    self = [super init];
    if (self) {
        _state = std::make_unique<FujiBridgeState>();
        _state->scanner_queue =
            dispatch_queue_create("io.github.azahar-fuji.library-scanner", DISPATCH_QUEUE_SERIAL);
        _cachedGames = @[];
    }
    return self;
}

- (void)applyInputProfileLocked {
    Settings::InputProfile active = BuildKeyboardProfile(_state->key_bindings);
    Settings::values.input_profiles.clear();
    Settings::values.input_profiles.push_back(active);

    if (_state->prefer_gamepad.load(std::memory_order_acquire)) {
        Settings::InputProfile gamepad_profile{};
        if (TryBuildSDLGamepadProfile(_state->gamepad_overrides, gamepad_profile)) {
            Settings::values.input_profiles.push_back(gamepad_profile);
            active = std::move(gamepad_profile);
        }
    }

    Settings::values.current_input_profile = std::move(active);
    Settings::values.current_input_profile_index = 0;

    InputCommon::ReloadInputDevices();

    auto& system = Core::System::GetInstance();
    if (system.IsPoweredOn()) {
        if (auto hid = Service::HID::GetModule(system)) {
            hid->ReloadInputDevices();
        }
        if (auto apt = Service::APT::GetModule(system)) {
            apt->GetAppletManager()->ReloadInputDevices();
        }
    }
}

- (void)initializeCore {
    if (_state->initialized.exchange(true, std::memory_order_acq_rel)) {
        return;
    }

    std::setlocale(LC_ALL, "C");

    if (const auto bundle_dir = FileUtil::GetBundleDirectory()) {
        FileUtil::SetCurrentDir(bundle_dir.value() + "..");
    }

    const std::string default_user_dir = FileUtil::GetUserPath(FileUtil::UserPath::UserDir);
    FileUtil::SetUserPath(default_user_dir);

    Common::Log::Initialize();
    Common::Log::Start();

    for (const auto& service_module : Service::service_module_map) {
        Settings::values.lle_modules.emplace(service_module.name, false);
    }

    FujiSettingsSnapshot* loaded = LoadSnapshotFromDefaults();
    ApplySnapshotValuesToCore(loaded, *_state, true);
    LoadControlBindingsFromDefaults(*_state);

    InputCommon::Init();
    [self applyInputProfileLocked];

    auto& system = Core::System::GetInstance();
    system.RegisterImageInterface(std::make_shared<Frontend::ImageInterface>());
    Frontend::RegisterDefaultApplets(system);
    system.RegisterSoftwareKeyboard(
        std::make_shared<FujiInternal::FujiSoftwareKeyboard>(_state->applet_coordinator));
    system.RegisterMiiSelector(
        std::make_shared<FujiInternal::FujiMiiSelector>(_state->applet_coordinator));
    system.RegisterMicPermissionCheck(&AppleAuthorization::CheckAuthorizationForMicrophone);
}

- (void)scanDirectories:(NSArray<NSString*>*)directories
       includeInstalled:(BOOL)includeInstalled
             completion:(void (^)(NSArray<FujiGameMetadata*>* games))completion {
    [self initializeCore];

    NSArray<NSString*>* dirs_copy = [directories copy];
    void (^completion_copy)(NSArray<FujiGameMetadata*>*) = [completion copy];

    if (_state->emulation_busy.load(std::memory_order_acquire)) {
        NSArray<FujiGameMetadata*>* cached = _cachedGames ?: @[];
        dispatch_async(dispatch_get_main_queue(), ^{
            completion_copy(cached);
        });
        return;
    }

    dispatch_async(_state->scanner_queue, ^{
        NSArray<FujiGameMetadata*>* scanned = FujiInternal::ScanLibraryDirectories(
            dirs_copy, includeInstalled, _state->emulation_busy);
        dispatch_async(dispatch_get_main_queue(), ^{
            if (scanned != nil) {
                self->_cachedGames = scanned;
                completion_copy(scanned);
            } else {
                completion_copy(self->_cachedGames ?: @[]);
            }
        });
    });
}

- (FujiGameMetadata*)metadataForROMPath:(NSString*)path {
    [self initializeCore];
    return FujiInternal::ExtractMetadataForROMPath(path, _state->emulation_busy);
}

- (void)captureScreenshotToURL:(NSURL*)url
                    completion:(void (^)(BOOL success, NSString* _Nullable errorMessage))completion {
    void (^completion_copy)(BOOL, NSString*) = [completion copy];
    auto finish_on_main = [completion_copy](BOOL success, NSString* error_message) {
        if (!completion_copy) {
            return;
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            completion_copy(success, error_message);
        });
    };

    if (!url || !_state->emulation_busy.load(std::memory_order_acquire)) {
        finish_on_main(NO, @"Es läuft aktuell kein Spiel.");
        return;
    }

    if (_state->paused.load(std::memory_order_acquire)) {
        finish_on_main(NO, @"Während Pause ist kein Screenshot möglich.");
        return;
    }

    auto& system = Core::System::GetInstance();
    if (!system.IsPoweredOn()) {
        finish_on_main(NO, @"Emulation ist nicht bereit.");
        return;
    }

    if (Settings::GetWorkingGraphicsAPI() == Settings::GraphicsAPI::Software) {
        finish_on_main(NO, @"Screenshots werden im Software-Renderer derzeit nicht unterstützt.");
        return;
    }

    auto& renderer = system.GPU().Renderer();
    if (renderer.IsScreenshotPending()) {
        finish_on_main(NO, @"Ein Screenshot wird bereits erstellt.");
        return;
    }

    u32 res_scale = Settings::values.resolution_factor.GetValue();
    if (res_scale == 0) {
        res_scale = renderer.GetResolutionScaleFactor();
    }
    res_scale = std::max(res_scale, 1u);

    const Layout::FramebufferLayout layout =
        Layout::FrameLayoutFromResolutionScale(res_scale, false);
    const u32 width = std::max(layout.width, 1u);
    const u32 height = std::max(layout.height, 1u);

    auto pixels = std::make_shared<std::vector<u8>>(static_cast<std::size_t>(width) * height * 4u);
    NSURL* target_url = [url copy];

    renderer.RequestScreenshot(
        pixels->data(),
        [pixels, width, height, target_url, completion_copy](bool invert_y) {
            dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                @autoreleasepool {
                    NSBitmapImageRep* rep = [[NSBitmapImageRep alloc]
                        initWithBitmapDataPlanes:NULL
                                      pixelsWide:static_cast<NSInteger>(width)
                                      pixelsHigh:static_cast<NSInteger>(height)
                                   bitsPerSample:8
                                 samplesPerPixel:4
                                        hasAlpha:YES
                                        isPlanar:NO
                                  colorSpaceName:NSDeviceRGBColorSpace
                                     bytesPerRow:0
                                    bitsPerPixel:32];
                    unsigned char* dst_base = [rep bitmapData];
                    const NSInteger dst_stride = [rep bytesPerRow];
                    if (!rep || !dst_base) {
                        if (completion_copy) {
                            dispatch_async(dispatch_get_main_queue(), ^{
                                completion_copy(NO, @"Bitmap-Puffer konnte nicht erstellt werden.");
                            });
                        }
                        return;
                    }

                    for (u32 y = 0; y < height; ++y) {
                        const u32 src_y = invert_y ? (height - 1u - y) : y;
                        const u8* src =
                            pixels->data() + static_cast<std::size_t>(src_y) * width * 4u;
                        unsigned char* dst = dst_base + static_cast<std::size_t>(y) * dst_stride;
                        for (u32 x = 0; x < width; ++x) {
                            dst[x * 4u + 0u] = src[x * 4u + 2u];
                            dst[x * 4u + 1u] = src[x * 4u + 1u];
                            dst[x * 4u + 2u] = src[x * 4u + 0u];
                            dst[x * 4u + 3u] = 0xFF;
                        }
                    }

                    NSData* png_data = [rep representationUsingType:NSBitmapImageFileTypePNG
                                                         properties:@{}];
                    NSError* write_error = nil;
                    BOOL wrote = png_data != nil &&
                                 [png_data writeToURL:target_url
                                              options:NSDataWritingAtomic
                                                error:&write_error];
                    NSString* err_msg =
                        wrote ? nil
                              : (write_error.localizedDescription
                                     ?: @"Screenshot konnte nicht gespeichert werden.");
                    if (completion_copy) {
                        dispatch_async(dispatch_get_main_queue(), ^{
                            completion_copy(wrote, err_msg);
                        });
                    }
                }
            });
        },
        layout);
}

- (BOOL)startGameAtPath:(NSString*)path
             metalLayer:(CAMetalLayer*)metalLayer
             pixelWidth:(uint32_t)pixelWidth
            pixelHeight:(uint32_t)pixelHeight
           backingScale:(float)backingScale
                  error:(NSError* _Nullable* _Nullable)error {
    [self initializeCore];
    [self stopGameSync];

    // Prevent concurrent `Loader::GetLoader` calls against `Core::System::GetInstance()`
    // by marking emulation busy and draining any active scan on the serial scanner queue.
    _state->emulation_busy.store(true, std::memory_order_release);
    dispatch_sync(_state->scanner_queue, ^{});

    auto clear_busy_on_error = false;
    SCOPE_EXIT({
        if (clear_busy_on_error) {
            _state->emulation_busy.store(false, std::memory_order_release);
        }
    });

    const std::string path_str = [path UTF8String] ? std::string([path UTF8String]) : "";
    if (path_str.empty()) {
        clear_busy_on_error = true;
        if (error) {
            *error = [NSError errorWithDomain:@"io.github.azahar-fuji.core"
                                         code:1
                                     userInfo:@{NSLocalizedDescriptionKey : @"Empty ROM path."}];
        }
        return NO;
    }

    Settings::RestoreGlobalState(false);
    const bool is_software =
        Settings::values.graphics_api.GetValue() == Settings::GraphicsAPI::Software;
    Settings::values.use_hw_shader.SetValue(!is_software);
    Settings::values.output_type.SetValue(AudioCore::SinkType::Auto);
    Settings::values.output_device.SetValue("Auto");
    Settings::values.async_presentation.SetValue(true);
    [self applyInputProfileLocked];

    auto window = std::make_unique<FujiEmuWindow>();
    window->AttachSurface(metalLayer, pixelWidth, pixelHeight, backingScale, nullptr);

    auto& system = Core::System::GetInstance();
    system.ApplySettings();
    Settings::LogSettings();

    const Core::System::ResultStatus load_result = system.Load(*window, path_str, nullptr);
    if (load_result != Core::System::ResultStatus::Success) {
        clear_busy_on_error = true;
        window->DetachSurface(nullptr);
        if (error) {
            NSString* msg = DescribeLoadFailure(load_result, path_str, system.GetStatusDetails());
            *error = [NSError errorWithDomain:@"io.github.azahar-fuji.core"
                                         code:static_cast<NSInteger>(load_result)
                                     userInfo:@{NSLocalizedDescriptionKey : msg}];
        }
        return NO;
    }

    {
        std::lock_guard lock{_state->emu_window_mutex};
        _state->emu_window = std::move(window);
    }

    if (_state->applet_coordinator) {
        _state->applet_coordinator->ResetForNewSession();
    }

    _state->stop_requested.store(false, std::memory_order_release);
    _state->stop_initiated_by_host.store(false, std::memory_order_release);
    _state->paused.store(false, std::memory_order_release);
    _state->cached_fps.store(0.0, std::memory_order_relaxed);
    _state->cached_speed.store(0.0, std::memory_order_relaxed);

    FujiBridgeState* state_ptr = _state.get();
    _state->emu_thread = std::thread([state_ptr]() {
        Common::SetCurrentThreadName("EmuThread");
#if MICROPROFILE_ENABLED
        MicroProfileOnThreadCreate("EmuThread");
        SCOPE_EXIT({ MicroProfileOnThreadExit(); });
#endif

        std::unique_ptr<Frontend::GraphicsContext::Scoped> scope;
        {
            std::lock_guard lock{state_ptr->emu_window_mutex};
            if (state_ptr->emu_window) {
                scope = std::make_unique<Frontend::GraphicsContext::Scoped>(
                    state_ptr->emu_window->Acquire());
            }
        }

        auto& sys = Core::System::GetInstance();
        if (Settings::values.custom_textures && Settings::values.preload_textures) {
            sys.CustomTexManager().PreloadTextures(state_ptr->stop_requested, {});
        }

        u64 program_id = 0;
        sys.GetAppLoader().ReadProgramId(program_id);
        sys.GPU().ApplyPerProgramSettings(program_id);
        sys.GPU().Renderer().Rasterizer()->SetSwitchDiskResourcesCallback({});
        sys.GPU().Renderer().Rasterizer()->LoadDefaultDiskResources(state_ptr->stop_requested, {});
        sys.RegisterCoreLoopThreadId();

        std::string stop_error_message;
        while (!state_ptr->stop_requested.load(std::memory_order_acquire)) {
            if (state_ptr->paused.load(std::memory_order_acquire)) {
                std::unique_lock lock{state_ptr->state_mutex};
                state_ptr->state_cv.wait(lock, [state_ptr]() {
                    return !state_ptr->paused.load(std::memory_order_acquire) ||
                           state_ptr->stop_requested.load(std::memory_order_acquire);
                });
                continue;
            }

            const Core::System::ResultStatus run_result = sys.RunLoop();
            if (run_result == Core::System::ResultStatus::ShutdownRequested) {
                break;
            }
            if (run_result != Core::System::ResultStatus::Success) {
                stop_error_message = sys.GetStatusDetails();
                if (stop_error_message.empty()) {
                    stop_error_message =
                        fmt::format("Emulation stopped unexpectedly (status {})",
                                    static_cast<u32>(run_result));
                }
                break;
            }
        }

        scope.reset();
        sys.Shutdown();
        sys.EjectCartridge();
        Settings::RestoreGlobalState(false);

        const bool host_stopped = state_ptr->stop_initiated_by_host.load(std::memory_order_acquire);
        state_ptr->emulation_busy.store(false, std::memory_order_release);

        if (!host_stopped) {
            NSString* err_ns =
                !stop_error_message.empty()
                    ? [NSString stringWithUTF8String:stop_error_message.c_str()]
                    : nil;
            dispatch_async(dispatch_get_main_queue(), ^{
                NSDictionary* info = err_ns ? @{@"error" : err_ns} : nil;
                [[NSNotificationCenter defaultCenter]
                    postNotificationName:FujiEmulationDidStopNotification
                                  object:nil
                                userInfo:info];
            });
        }
    });

    return YES;
}

- (void)setPaused:(BOOL)paused {
    {
        std::lock_guard lock{_state->state_mutex};
        _state->paused.store(paused ? true : false, std::memory_order_release);
    }
    _state->state_cv.notify_all();
}

- (void)stopGameSync {
    _state->stop_initiated_by_host.store(true, std::memory_order_release);
    {
        std::lock_guard lock{_state->state_mutex};
        _state->stop_requested.store(true, std::memory_order_release);
        _state->paused.store(false, std::memory_order_release);
    }
    Core::System::GetInstance().frame_limiter.SetFrameAdvancing(false);
    _state->state_cv.notify_all();
    if (_state->applet_coordinator) {
        _state->applet_coordinator->CancelAll();
    }

    if (_state->emu_thread.joinable()) {
        _state->emu_thread.join();
    }

    {
        std::lock_guard lock{_state->emu_window_mutex};
        if (_state->emu_window) {
            _state->emu_window->DetachSurface(nullptr);
            _state->emu_window.reset();
        }
    }

    _state->emulation_busy.store(false, std::memory_order_release);
    _state->cached_fps.store(0.0, std::memory_order_relaxed);
    _state->cached_speed.store(0.0, std::memory_order_relaxed);
}

- (void)shutdownApp {
    [self cancelGamepadInputCapture];
    [self stopGameSync];
    if (_state->applet_coordinator) {
        _state->applet_coordinator->ClearHandlers();
    }
    if (_state->initialized.exchange(false, std::memory_order_acq_rel)) {
        InputCommon::Shutdown();
        Common::Log::Stop();
    }
}

- (void)updateDrawableSizeWithPixelWidth:(uint32_t)pixelWidth
                             pixelHeight:(uint32_t)pixelHeight
                            backingScale:(float)backingScale {
    std::lock_guard lock{_state->emu_window_mutex};
    if (_state->emu_window) {
        _state->emu_window->UpdateDrawableSize(pixelWidth, pixelHeight, backingScale,
                                               &Core::System::GetInstance());
    }
}

- (void)detachSurface {
    std::lock_guard lock{_state->emu_window_mutex};
    if (_state->emu_window) {
        _state->emu_window->DetachSurface(&Core::System::GetInstance());
    }
}

- (void)touchBeganAtPixelX:(uint32_t)x pixelY:(uint32_t)y {
    std::lock_guard lock{_state->emu_window_mutex};
    if (_state->emu_window) {
        _state->emu_window->TouchPressed(x, y);
    }
}

- (void)touchMovedAtPixelX:(uint32_t)x pixelY:(uint32_t)y {
    std::lock_guard lock{_state->emu_window_mutex};
    if (_state->emu_window) {
        _state->emu_window->TouchMoved(x, y);
    }
}

- (void)touchEnded {
    std::lock_guard lock{_state->emu_window_mutex};
    if (_state->emu_window) {
        _state->emu_window->TouchReleased();
    }
}

- (void)keyDownWithKeyCode:(uint16_t)macKeyCode {
    if (auto* keyboard = InputCommon::GetKeyboard()) {
        keyboard->PressKey(TranslateMacKeyCode(macKeyCode));
    }
}

- (void)keyUpWithKeyCode:(uint16_t)macKeyCode {
    if (auto* keyboard = InputCommon::GetKeyboard()) {
        keyboard->ReleaseKey(TranslateMacKeyCode(macKeyCode));
    }
}

- (void)pollPerfStats {
    if (!_state->emulation_busy.load(std::memory_order_acquire)) {
        _state->cached_fps.store(0.0, std::memory_order_relaxed);
        _state->cached_speed.store(0.0, std::memory_order_relaxed);
        return;
    }

    auto& system = Core::System::GetInstance();
    if (!system.IsPoweredOn()) {
        return;
    }
    const auto stats = system.GetAndResetPerfStats();
    _state->cached_fps.store(stats.game_fps, std::memory_order_relaxed);
    _state->cached_speed.store(stats.emulation_speed * 100.0, std::memory_order_relaxed);
}

- (double)currentFPS {
    return _state->cached_fps.load(std::memory_order_relaxed);
}

- (double)currentEmulationSpeed {
    return _state->cached_speed.load(std::memory_order_relaxed);
}

- (BOOL)isRunning {
    return _state->emulation_busy.load(std::memory_order_acquire) ? YES : NO;
}

- (BOOL)isPaused {
    return _state->paused.load(std::memory_order_acquire) ? YES : NO;
}

- (BOOL)hasConnectedGamepad {
    return HasSDLGamepadConnected() ? YES : NO;
}

- (nullable NSString*)connectedGamepadName {
    return ConnectedSDLGamepadName();
}

- (BOOL)preferGamepadInput {
    return _state->prefer_gamepad.load(std::memory_order_acquire) ? YES : NO;
}

- (void)setPreferGamepadInput:(BOOL)preferGamepadInput {
    const bool enabled = preferGamepadInput ? true : false;
    _state->prefer_gamepad.store(enabled, std::memory_order_release);
    [[NSUserDefaults standardUserDefaults] setBool:preferGamepadInput forKey:kDefaultsPreferGamepad];
    if (_state->initialized.load(std::memory_order_acquire)) {
        [self applyInputProfileLocked];
    }
}

- (NSArray<FujiControlBinding*>*)controlBindings {
    [self initializeCore];

    Settings::InputProfile gamepad_profile{};
    const bool has_gamepad_profile =
        TryBuildSDLGamepadProfile(_state->gamepad_overrides, gamepad_profile);

    NSMutableArray<FujiControlBinding*>* result =
        [[NSMutableArray alloc] initWithCapacity:kControlDescriptors.size()];

    for (const auto& desc : kControlDescriptors) {
        const uint16_t key_code =
            LookupKeyCode(_state->key_bindings, desc.control_id, desc.default_key_code);
        const std::string key_label = MacKeyCodeToDisplayString(key_code);

        std::string gp_raw;
        if (has_gamepad_profile) {
            if (desc.native_button < Settings::NativeButton::NumButtons) {
                gp_raw = InputCommon::ButtonToText(
                    Common::ParamPackage{gamepad_profile.buttons[desc.native_button]});
            } else if (desc.analog_dir != nullptr) {
                gp_raw = InputCommon::AnalogToText(
                    Common::ParamPackage{
                        gamepad_profile.analogs[Settings::NativeAnalog::CirclePad]},
                    desc.analog_dir);
            }
        } else if (const auto it = _state->gamepad_overrides.find(desc.control_id);
                   it != _state->gamepad_overrides.end() && !it->second.empty()) {
            gp_raw = InputCommon::ButtonToText(Common::ParamPackage{it->second});
        }
        const std::string gp_label = PrettifyGamepadText(std::move(gp_raw));

        NSString* cid = [NSString stringWithUTF8String:desc.control_id];
        NSString* name = [NSString stringWithUTF8String:desc.display_name];
        NSString* key_ns = [NSString stringWithUTF8String:key_label.c_str()] ?: @"?";
        NSString* gp_ns = [NSString stringWithUTF8String:gp_label.c_str()] ?: @"—";

        [result addObject:[[FujiControlBinding alloc] initWithControlID:cid
                                                            displayName:name
                                                         keyDisplayName:key_ns
                                                     gamepadDisplayName:gp_ns
                                                             macKeyCode:key_code]];
    }
    return [result copy];
}

- (void)setKeyboardKeyCode:(uint16_t)macKeyCode forControlID:(NSString*)controlID {
    [self initializeCore];
    const char* utf8 = [controlID UTF8String];
    if (!utf8 || !FindControlDescriptor(utf8)) {
        return;
    }

    const uint16_t normalized = static_cast<uint16_t>(TranslateMacKeyCode(macKeyCode));
    const std::string cid_str(utf8);
    _state->key_bindings[cid_str] = normalized;
    PersistKeyBindingToDefaults(cid_str, normalized);
    [self applyInputProfileLocked];
}

- (void)beginGamepadInputCapture {
    [self initializeCore];
    [self cancelGamepadInputCapture];
    _state->active_pollers =
        InputCommon::Polling::GetPollers(InputCommon::Polling::DeviceType::Button);
    for (auto& poller : _state->active_pollers) {
        poller->Start();
    }
}

- (BOOL)pollGamepadCaptureForControlID:(NSString*)controlID {
    if (_state->active_pollers.empty()) {
        return NO;
    }
    const char* utf8 = [controlID UTF8String];
    if (!utf8 || !FindControlDescriptor(utf8)) {
        return NO;
    }

    for (auto& poller : _state->active_pollers) {
        Common::ParamPackage param = poller->GetNextInput();
        if (!param.Has("engine") || !param.Has("down")) {
            continue;
        }
        param.Erase("down");
        const std::string serialized = param.Serialize();
        const std::string cid_str(utf8);
        _state->gamepad_overrides[cid_str] = serialized;
        PersistGamepadOverrideToDefaults(cid_str, serialized);
        [self cancelGamepadInputCapture];
        [self applyInputProfileLocked];
        return YES;
    }
    return NO;
}

- (void)cancelGamepadInputCapture {
    for (auto& poller : _state->active_pollers) {
        if (poller) {
            poller->Stop();
        }
    }
    _state->active_pollers.clear();
}

- (void)resetControlBindingsToDefaults {
    [self initializeCore];
    [self cancelGamepadInputCapture];
    ClearControlBindingsDefaults();
    LoadControlBindingsFromDefaults(*_state);
    [self applyInputProfileLocked];
}

- (FujiSettingsSnapshot*)currentSettingsSnapshot {
    [self initializeCore];
    return BuildSnapshotFromCoreState(*_state);
}

- (void)applySettingsSnapshot:(FujiSettingsSnapshot*)snapshot {
    if (!snapshot) {
        return;
    }
    [self initializeCore];

    auto& system = Core::System::GetInstance();
    const bool is_running =
        _state->emulation_busy.load(std::memory_order_acquire) || system.IsPoweredOn();
    const bool allow_api_change = !is_running;

    const bool old_prefer_gamepad = _state->prefer_gamepad.load(std::memory_order_acquire);
    const bool new_prefer_gamepad = snapshot.preferGamepadInput ? true : false;
    const bool input_changed = old_prefer_gamepad != new_prefer_gamepad;

    const uint32_t new_api = SanitizeGraphicsAPI(snapshot.graphicsAPI);
    const uint32_t old_api = SnapshotFromGraphicsAPI(Settings::values.graphics_api.GetValue(true));
    const uint32_t new_res = SanitizeResolutionFactor(snapshot.resolutionFactor);
    const bool new_metalfx = snapshot.enableMetalFXUpscaling ? true : false;
    const uint32_t new_af = SanitizeAnisotropicFiltering(snapshot.anisotropicFiltering);
    const bool new_metal_async = snapshot.metalAsyncShaderCompilation ? true : false;
    const bool new_vulkan_async = snapshot.vulkanAsyncShaderCompilation ? true : false;
    const bool new_disk_cache = snapshot.useDiskShaderCache ? true : false;
    const bool new_vsync = snapshot.useVSync ? true : false;
    const uint32_t new_layout = SanitizeLayoutOption(snapshot.layoutOption);
    const bool new_swap = snapshot.swapScreen ? true : false;
    const bool new_stretch = snapshot.enableAudioStretching ? true : false;
    const bool new_n3ds = snapshot.isNew3DS ? true : false;
    const int32_t new_region = SanitizeRegionValue(snapshot.regionValue);

    const bool layout_changed =
        static_cast<uint32_t>(Settings::values.layout_option.GetValue(true)) != new_layout ||
        Settings::values.swap_screen.GetValue(true) != new_swap;

    const bool discrete_settings_changed =
        (allow_api_change && old_api != new_api) ||
        Settings::values.resolution_factor.GetValue(true) != new_res ||
        Settings::values.enable_metalfx_upscaling.GetValue(true) != new_metalfx ||
        static_cast<uint32_t>(Settings::values.metal_anisotropic_filtering.GetValue(true)) !=
            new_af ||
        Settings::values.metal_async_shader_compilation.GetValue(true) != new_metal_async ||
        Settings::values.async_shader_compilation.GetValue(true) != new_vulkan_async ||
        Settings::values.use_disk_shader_cache.GetValue(true) != new_disk_cache ||
        Settings::values.use_vsync.GetValue(true) != new_vsync ||
        layout_changed ||
        Settings::values.enable_audio_stretching.GetValue(true) != new_stretch ||
        Settings::values.is_new_3ds.GetValue(true) != new_n3ds ||
        Settings::values.region_value.GetValue(true) != new_region;

    ApplySnapshotValuesToCore(snapshot, *_state, allow_api_change);
    PersistSnapshotToDefaults(snapshot, allow_api_change);

    if (input_changed) {
        [self applyInputProfileLocked];
    }

    if (discrete_settings_changed) {
        if (system.IsPoweredOn()) {
            system.ApplySettings();
            if (layout_changed) {
                std::lock_guard lock{_state->emu_window_mutex};
                if (_state->emu_window) {
                    _state->emu_window->RefreshLayout();
                }
            }
        }
        Settings::LogSettings();
    }
}

- (FujiSettingsSnapshot*)resetSettingsToDefaults {
    FujiSettingsSnapshot* defaults = MakeDefaultSnapshot();
    const bool is_running = _state->emulation_busy.load(std::memory_order_acquire) ||
                            Core::System::GetInstance().IsPoweredOn();
    if (is_running) {
        defaults.graphicsAPI =
            SnapshotFromGraphicsAPI(Settings::values.graphics_api.GetValue(true));
    }
    [self applySettingsSnapshot:defaults];
    return BuildSnapshotFromCoreState(*_state);
}

- (nullable NSString*)defaultUserDirectoryPath {
    [self initializeCore];
    const std::string path = FileUtil::GetUserPath(FileUtil::UserPath::UserDir);
    return path.empty() ? nil : [NSString stringWithUTF8String:path.c_str()];
}

- (void)setSoftwareKeyboardRequestHandler:(void (^)(FujiKeyboardRequest*))handler {
    if (_state->applet_coordinator) {
        _state->applet_coordinator->SetSoftwareKeyboardHandler(handler);
    }
}

- (void (^_Nullable)(FujiKeyboardRequest*))softwareKeyboardRequestHandler {
    if (_state->applet_coordinator) {
        return _state->applet_coordinator->SoftwareKeyboardHandler();
    }
    return nil;
}

- (void)setSoftwareKeyboardErrorHandler:(void (^)(FujiKeyboardErrorRequest*))handler {
    if (_state->applet_coordinator) {
        _state->applet_coordinator->SetSoftwareKeyboardErrorHandler(handler);
    }
}

- (void (^_Nullable)(FujiKeyboardErrorRequest*))softwareKeyboardErrorHandler {
    if (_state->applet_coordinator) {
        return _state->applet_coordinator->SoftwareKeyboardErrorHandler();
    }
    return nil;
}

- (void)setMiiSelectorRequestHandler:(void (^)(FujiMiiSelectorRequest*))handler {
    if (_state->applet_coordinator) {
        _state->applet_coordinator->SetMiiSelectorHandler(handler);
    }
}

- (void (^_Nullable)(FujiMiiSelectorRequest*))miiSelectorRequestHandler {
    if (_state->applet_coordinator) {
        return _state->applet_coordinator->MiiSelectorHandler();
    }
    return nil;
}

- (nullable NSString*)validateSoftwareKeyboardInput:(NSString*)text requestId:(uint64_t)requestId {
    if (!_state->applet_coordinator) {
        return nil;
    }
    const char* utf8 = text ? [text UTF8String] : "";
    const std::string_view sv = utf8 ? std::string_view(utf8) : std::string_view{};
    const auto err =
        _state->applet_coordinator->ValidateSoftwareKeyboardInput(sv, requestId);
    if (!err.has_value()) {
        return nil;
    }
    return [NSString stringWithUTF8String:err->c_str()] ?: @"Ungültige Eingabe.";
}

- (void)submitSoftwareKeyboardRequestId:(uint64_t)requestId
                                   text:(NSString*)text
                                 button:(uint8_t)button {
    if (!_state->applet_coordinator) {
        return;
    }
    const char* utf8 = text ? [text UTF8String] : "";
    std::string text_str = utf8 ? std::string(utf8) : std::string{};
    _state->applet_coordinator->SubmitSoftwareKeyboard(requestId, std::move(text_str), button);
}

- (void)dismissSoftwareKeyboardErrorRequestId:(uint64_t)requestId {
    if (_state->applet_coordinator) {
        _state->applet_coordinator->DismissSoftwareKeyboardError(requestId);
    }
}

- (void)submitMiiSelectorRequestId:(uint64_t)requestId
                         cancelled:(BOOL)cancelled
                     selectedIndex:(NSInteger)selectedIndex {
    if (_state->applet_coordinator) {
        _state->applet_coordinator->SubmitMiiSelector(
            requestId, cancelled ? true : false, static_cast<int32_t>(selectedIndex));
    }
}

@end
