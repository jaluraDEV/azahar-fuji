// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <AppKit/AppKit.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <clocale>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>
#ifdef HAVE_SDL2
#include <SDL.h>
#endif
#ifdef __APPLE__
#include <pthread/qos.h>
#endif
#include "azahar_fuji_mac/FujiApplets.h"
#include "azahar_fuji_mac/FujiBridge.h"
#include "azahar_fuji_mac/FujiBridgeInternal.h"
#include "azahar_fuji_mac/FujiEmuWindow.h"
#include "azahar_fuji_mac/FujiGameController.h"
#ifdef HAVE_COREAUDIO
#include <CoreAudio/CoreAudio.h>
#include "audio_core/coreaudio_sink.h"
#endif
#include "audio_core/sink_details.h"
#include "common/apple_authorization.h"
#include "common/file_util.h"
#include "common/logging/backend.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/param_package.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/file_sys/archive_extsavedata.h"
#include "core/file_sys/archive_source_sd_savedata.h"
#include "core/frontend/applets/default_applets.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/image_interface.h"
#include "core/hle/service/am/am.h"
#include "core/hle/service/apt/applet_manager.h"
#include "core/hle/service/apt/apt.h"
#include "core/hle/service/cfg/cfg.h"
#include "core/hle/service/hid/hid.h"
#include "core/hle/service/ptm/ptm.h"
#include "core/hle/service/service.h"
#include "core/loader/loader.h"
#include "core/savestate.h"
#include "input_common/keyboard.h"
#include "input_common/main.h"
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/gpu.h"
#include "video_core/renderer_base.h"

namespace Metal {
using TopFrameCaptureCallback = std::function<void(const u8* bgra, u32 width, u32 height)>;
void RequestTopFrameCapture(bool capture_mid, bool capture_curr, TopFrameCaptureCallback mid_cb,
                            TopFrameCaptureCallback curr_cb);
} // namespace Metal

NSNotificationName const FujiEmulationDidStopNotification = @"FujiEmulationDidStopNotification";
NSNotificationName const FujiAudioDevicesDidChangeNotification =
    @"FujiAudioDevicesDidChangeNotification";
NSErrorDomain const FujiScreenshotErrorDomain = @"io.github.azahar-fuji.screenshot";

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
    {"circle_up", "Circle Pad Up", kMacKeyUpArrow, Settings::NativeButton::NumButtons, "up"},
    {"circle_down", "Circle Pad Down", kMacKeyDownArrow, Settings::NativeButton::NumButtons, "down"},
    {"circle_left", "Circle Pad Left", kMacKeyLeftArrow, Settings::NativeButton::NumButtons, "left"},
    {"circle_right", "Circle Pad Right", kMacKeyRightArrow, Settings::NativeButton::NumButtons, "right"},
    {"button_up", "D-Pad Up", kMacKeyI, Settings::NativeButton::Up, nullptr},
    {"button_down", "D-Pad Down", kMacKeyK, Settings::NativeButton::Down, nullptr},
    {"button_left", "D-Pad Left", kMacKeyJ, Settings::NativeButton::Left, nullptr},
    {"button_right", "D-Pad Right", kMacKeyL, Settings::NativeButton::Right, nullptr},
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

NSError* MakeScreenshotError(FujiScreenshotErrorCode code, NSString* _Nullable detail) {
    NSDictionary* info = detail ? @{NSLocalizedDescriptionKey : detail} : nil;
    return [NSError errorWithDomain:FujiScreenshotErrorDomain code:code userInfo:info];
}

NSString* DescribeLoadFailure(Core::System::ResultStatus status, const std::string& path,
                              const std::string& details, bool is_german) {
    const std::string ext =
        std::filesystem::path(path).extension().string();
    if (status == Core::System::ResultStatus::ErrorGetLoader &&
        (ext == ".cia" || ext == ".zcia" || ext == ".bcia" || ext == ".CIA" || ext == ".ZCIA" ||
         ext == ".BCIA")) {
        return is_german
                   ? @"CIA-Archive müssen vor dem Start auf die SDMC installiert werden. "
                     @"Wähle eine installierte App oder eine .3ds-, .cci-, .cxi- bzw. .3dsx-Datei."
                   : @"CIA archives must be installed to the SDMC before launching. "
                     @"Select an installed app, .3ds, .cci, .cxi, or .3dsx file.";
    }

    switch (status) {
    case Core::System::ResultStatus::ErrorGetLoader:
        return is_german ? @"Nicht unterstütztes oder unlesbares ROM-Dateiformat."
                         : @"Unsupported or unreadable ROM file format.";
    case Core::System::ResultStatus::ErrorLoader_ErrorEncrypted:
        return is_german ? @"Verschlüsselte ROMs werden nicht unterstützt. Bitte einen entschlüsselten ROM-Dump verwenden."
                         : @"Encrypted ROMs are not supported. Use a decrypted ROM dump.";
    case Core::System::ResultStatus::ErrorLoader_ErrorInvalidFormat:
        return is_german ? @"Ungültiges oder beschädigtes ROM-Containerformat."
                         : @"Invalid or corrupted ROM container format.";
    case Core::System::ResultStatus::ErrorLoader_ErrorGbaTitle:
        return is_german ? @"GBA-Virtual-Console-Titel werden nicht unterstützt."
                         : @"GBA Virtual Console titles are not supported.";
    case Core::System::ResultStatus::ErrorN3DSApplication:
        return is_german ? @"Dieser Titel erfordert den New-3DS-Modus."
                         : @"This title requires New 3DS mode.";
    case Core::System::ResultStatus::ErrorSystemFiles:
        return is_german ? @"Erforderliche 3DS-Systemdateien fehlen."
                         : @"Missing required 3DS system files.";
    case Core::System::ResultStatus::ErrorArticDisconnected:
        return [NSString stringWithFormat:(is_german ? @"Artic-Serverfehler: %s" : @"Artic server error: %s"),
                                          details.c_str()];
    default:
        if (!details.empty()) {
            return [NSString
                stringWithFormat:(is_german ? @"ROM konnte nicht geladen werden (Status %u): %s"
                                            : @"Failed to load ROM (status %u): %s"),
                                 static_cast<unsigned>(status), details.c_str()];
        }
        return [NSString stringWithFormat:(is_german ? @"ROM konnte nicht geladen werden (Status %u)."
                                                     : @"Failed to load ROM (status %u)."),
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
    std::atomic<bool> auto_test_started{false};
    std::atomic_bool stop_requested{false};
    std::atomic<bool> stop_initiated_by_host{false};
    std::atomic<bool> paused{false};

    std::atomic<double> cached_fps{0.0};
    std::atomic<double> cached_displayed_fps{0.0};
    std::atomic<bool> cached_fi_active{false};
    std::atomic<double> cached_speed{0.0};
    std::atomic<bool> prefer_gamepad{true};
    std::atomic<bool> enable_controller_motion{true};
    std::atomic<bool> enable_dualsense_touchpad{true};
    std::atomic<bool> enable_controller_haptics{true};
    std::atomic<bool> ui_language_german{false};
    std::atomic<bool> use_frame_limit{true};
    std::atomic<double> frame_limit_percent{100.0};
    std::atomic<uint32_t> audio_output_backend{0};
    bool audio_listeners_installed = false;

    std::unordered_map<std::string, uint16_t> key_bindings;
    std::unordered_map<std::string, std::string> gamepad_overrides;
    std::vector<std::unique_ptr<InputCommon::Polling::DevicePoller>> active_pollers;
    bool active_capture_uses_gc = false;

    dispatch_queue_t scanner_queue = nil;
    std::shared_ptr<FujiInternal::FujiAppletCoordinator> applet_coordinator =
        std::make_shared<FujiInternal::FujiAppletCoordinator>();

    std::mutex settings_mutex;
    FujiSettingsSnapshot* global_snapshot = nil;
    FujiSystemProfile* cached_system_profile = nil;
    std::atomic<uint64_t> active_game_title_id{0};
    FujiPerGameOverrides* active_game_overrides = nil;
};

constexpr uint64_t kDefaultInitTime = 946681277ULL;
constexpr int64_t kMaxInitTimeOffsetSeconds = 36500LL * 86400LL + 86399LL;

constexpr std::array<u8, 12> kDaysInMonth = {
    31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31,
};

constexpr std::array<const char*, 187> kCountryNames = {
    "",
    "Japan",
    "",
    "",
    "",
    "",
    "",
    "",
    "Anguilla",
    "Antigua and Barbuda",
    "Argentina",
    "Aruba",
    "Bahamas",
    "Barbados",
    "Belize",
    "Bolivia",
    "Brazil",
    "British Virgin Islands",
    "Canada",
    "Cayman Islands",
    "Chile",
    "Colombia",
    "Costa Rica",
    "Dominica",
    "Dominican Republic",
    "Ecuador",
    "El Salvador",
    "French Guiana",
    "Grenada",
    "Guadeloupe",
    "Guatemala",
    "Guyana",
    "Haiti",
    "Honduras",
    "Jamaica",
    "Martinique",
    "Mexico",
    "Montserrat",
    "Netherlands Antilles",
    "Nicaragua",
    "Panama",
    "Paraguay",
    "Peru",
    "Saint Kitts and Nevis",
    "Saint Lucia",
    "Saint Vincent and the Grenadines",
    "Suriname",
    "Trinidad and Tobago",
    "Turks and Caicos Islands",
    "United States",
    "Uruguay",
    "US Virgin Islands",
    "Venezuela",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "Albania",
    "Australia",
    "Austria",
    "Belgium",
    "Bosnia and Herzegovina",
    "Botswana",
    "Bulgaria",
    "Croatia",
    "Cyprus",
    "Czech Republic",
    "Denmark",
    "Estonia",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "Hungary",
    "Iceland",
    "Ireland",
    "Italy",
    "Latvia",
    "Lesotho",
    "Liechtenstein",
    "Lithuania",
    "Luxembourg",
    "Macedonia",
    "Malta",
    "Montenegro",
    "Mozambique",
    "Namibia",
    "Netherlands",
    "New Zealand",
    "Norway",
    "Poland",
    "Portugal",
    "Romania",
    "Russia",
    "Serbia",
    "Slovakia",
    "Slovenia",
    "South Africa",
    "Spain",
    "Swaziland",
    "Sweden",
    "Switzerland",
    "Turkey",
    "United Kingdom",
    "Zambia",
    "Zimbabwe",
    "Azerbaijan",
    "Mauritania",
    "Mali",
    "Niger",
    "Chad",
    "Sudan",
    "Eritrea",
    "Djibouti",
    "Somalia",
    "Andorra",
    "Gibraltar",
    "Guernsey",
    "Isle of Man",
    "Jersey",
    "Monaco",
    "Taiwan",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "South Korea",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "Hong Kong",
    "Macau",
    "",
    "",
    "",
    "",
    "",
    "",
    "Indonesia",
    "Singapore",
    "Thailand",
    "Philippines",
    "Malaysia",
    "",
    "",
    "",
    "China",
    "",
    "",
    "",
    "",
    "",
    "",
    "",
    "United Arab Emirates",
    "India",
    "Egypt",
    "Oman",
    "Qatar",
    "Kuwait",
    "Saudi Arabia",
    "Syria",
    "Bahrain",
    "Jordan",
    "",
    "",
    "",
    "",
    "",
    "",
    "San Marino",
    "Vatican City",
    "Bermuda",
};
static_assert(kCountryNames.size() == 187, "kCountryNames must have 187 entries");

bool IsValidCountryCode(NSInteger code) {
    if (code < 0 || code >= static_cast<NSInteger>(kCountryNames.size())) {
        return false;
    }
    return !std::string_view(kCountryNames[static_cast<size_t>(code)]).empty();
}

std::u16string ClampAndSanitizeUsernameUTF16(NSString* _Nullable username) {
    if (!username || username.length == 0) {
        return u"AZAHAR";
    }
    const char* utf8 = [username UTF8String];
    if (!utf8 || utf8[0] == '\0') {
        return u"AZAHAR";
    }
    std::u16string u16 = Common::UTF8ToUTF16(utf8);
    if (u16.size() > 10) {
        size_t len = 10;
        if (len > 0 && u16[len - 1] >= 0xD800 && u16[len - 1] <= 0xDBFF) {
            --len;
        }
        u16.resize(len);
    }
    return u16.empty() ? std::u16string(u"AZAHAR") : u16;
}

NSString* const kDefaultsGraphicsAPI = @"fuji.settings.graphicsAPI";
NSString* const kDefaultsResolutionFactor = @"fuji.settings.resolutionFactor";
NSString* const kDefaultsMetalFX = @"fuji.settings.enableMetalFXUpscaling";
NSString* const kDefaultsMetalFXFrameInterp = @"fuji.settings.enableMetalFXFrameInterpolation";
NSString* const kDefaultsMetalEnhanced = @"fuji.settings.enableMetalEnhanced";
NSString* const kDefaultsEnhancedPreset = @"fuji.settings.enhancedPreset";
NSString* const kDefaultsEnhancedSSAOEnabled = @"fuji.settings.enhancedSSAOEnabled";
NSString* const kDefaultsEnhancedSSAOStrength = @"fuji.settings.enhancedSSAOStrength";
NSString* const kDefaultsEnhancedSSAORadius = @"fuji.settings.enhancedSSAORadius";
NSString* const kDefaultsEnhancedSunShadowsEnabled = @"fuji.settings.enhancedSunShadowsEnabled";
NSString* const kDefaultsEnhancedShadowMode = @"fuji.settings.enhancedShadowMode";
NSString* const kDefaultsEnhancedSunShadowStrength = @"fuji.settings.enhancedSunShadowStrength";
NSString* const kDefaultsEnhancedSunShadowLength = @"fuji.settings.enhancedSunShadowLength";
NSString* const kDefaultsEnhancedSunAzimuth = @"fuji.settings.enhancedSunAzimuth";
NSString* const kDefaultsEnhancedSunElevation = @"fuji.settings.enhancedSunElevation";
NSString* const kDefaultsEnhancedFov = @"fuji.settings.enhancedFov";
NSString* const kDefaultsEnhancedRelightEnabled = @"fuji.settings.enhancedRelightEnabled";
NSString* const kDefaultsEnhancedRelightStrength = @"fuji.settings.enhancedRelightStrength";
NSString* const kDefaultsEnhancedRimEnabled = @"fuji.settings.enhancedRimEnabled";
NSString* const kDefaultsEnhancedRimStrength = @"fuji.settings.enhancedRimStrength";
NSString* const kDefaultsEnhancedRimAngle = @"fuji.settings.enhancedRimAngle";
NSString* const kDefaultsEnhancedRimColorR = @"fuji.settings.enhancedRimColorR";
NSString* const kDefaultsEnhancedRimColorG = @"fuji.settings.enhancedRimColorG";
NSString* const kDefaultsEnhancedRimColorB = @"fuji.settings.enhancedRimColorB";
NSString* const kDefaultsEnhancedFogEnabled = @"fuji.settings.enhancedFogEnabled";
NSString* const kDefaultsEnhancedFogStart = @"fuji.settings.enhancedFogStart";
NSString* const kDefaultsEnhancedFogEnd = @"fuji.settings.enhancedFogEnd";
NSString* const kDefaultsEnhancedFogStrength = @"fuji.settings.enhancedFogStrength";
NSString* const kDefaultsEnhancedFogColorR = @"fuji.settings.enhancedFogColorR";
NSString* const kDefaultsEnhancedFogColorG = @"fuji.settings.enhancedFogColorG";
NSString* const kDefaultsEnhancedFogColorB = @"fuji.settings.enhancedFogColorB";
NSString* const kDefaultsEnhancedOutlineEnabled = @"fuji.settings.enhancedOutlineEnabled";
NSString* const kDefaultsEnhancedOutlineStrength = @"fuji.settings.enhancedOutlineStrength";
NSString* const kDefaultsEnhancedBloomEnabled = @"fuji.settings.enhancedBloomEnabled";
NSString* const kDefaultsEnhancedBloomStrength = @"fuji.settings.enhancedBloomStrength";
NSString* const kDefaultsEnhancedBloomThreshold = @"fuji.settings.enhancedBloomThreshold";
NSString* const kDefaultsEnhancedDoFEnabled = @"fuji.settings.enhancedDoFEnabled";
NSString* const kDefaultsEnhancedDoFStrength = @"fuji.settings.enhancedDoFStrength";
NSString* const kDefaultsEnhancedDoFFocus = @"fuji.settings.enhancedDoFFocus";
NSString* const kDefaultsEnhancedDoFRange = @"fuji.settings.enhancedDoFRange";
NSString* const kDefaultsEnhancedKuwaharaEnabled = @"fuji.settings.enhancedKuwaharaEnabled";
NSString* const kDefaultsEnhancedKuwaharaRadius = @"fuji.settings.enhancedKuwaharaRadius";
NSString* const kDefaultsEnhancedGradeStrength = @"fuji.settings.enhancedGradeStrength";
NSString* const kDefaultsEnhancedSplitEnabled = @"fuji.settings.enhancedSplitEnabled";
NSString* const kDefaultsEnhancedSplitPos = @"fuji.settings.enhancedSplitPos";
NSString* const kDefaultsEnhancedSubdivEnabled = @"fuji.settings.enhancedSubdivEnabled";
NSString* const kDefaultsEnhancedSubdivLevel = @"fuji.settings.enhancedSubdivLevel";
NSString* const kDefaultsEnhancedSubdivStrength = @"fuji.settings.enhancedSubdivStrength";
NSString* const kDefaultsAnisotropic = @"fuji.settings.anisotropicFiltering";
NSString* const kDefaultsMetalAsync = @"fuji.settings.metalAsyncShaderCompilation";
NSString* const kDefaultsVulkanAsync = @"fuji.settings.vulkanAsyncShaderCompilation";
NSString* const kDefaultsDiskShaderCache = @"fuji.settings.useDiskShaderCache";
NSString* const kDefaultsVSync = @"fuji.settings.useVSync";
NSString* const kDefaultsLayoutOption = @"fuji.settings.layoutOption";
NSString* const kDefaultsSwapScreen = @"fuji.settings.swapScreen";
NSString* const kDefaultsVolume = @"fuji.settings.volume";
NSString* const kDefaultsAudioStretching = @"fuji.settings.enableAudioStretching";
NSString* const kDefaultsAudioBackend = @"fuji.settings.audioOutputBackend";
NSString* const kDefaultsAudioDevice = @"fuji.settings.audioOutputDevice";
NSString* const kDefaultsIsNew3DS = @"fuji.settings.isNew3DS";
NSString* const kDefaultsRegionValue = @"fuji.settings.regionValue";
NSString* const kDefaultsInitClock = @"fuji.settings.initClock";
NSString* const kDefaultsInitTime = @"fuji.settings.initTime";
NSString* const kDefaultsInitTimeOffset = @"fuji.settings.initTimeOffset";
NSString* const kDefaultsUseFrameLimit = @"fuji.settings.useFrameLimit";
NSString* const kDefaultsFrameLimitPercent = @"fuji.settings.frameLimitPercent";
NSString* const kDefaultsPreferGamepad = @"fuji.settings.preferGamepadInput";
NSString* const kDefaultsEnableControllerMotion = @"fuji.settings.enableControllerMotion";
NSString* const kDefaultsEnableDualSenseTouchpad = @"fuji.settings.enableDualSenseTouchpad";
NSString* const kDefaultsEnableControllerHaptics = @"fuji.settings.enableControllerHaptics";
NSString* const kDefaultsKeyboardPrefix = @"fuji.controls.keyboard.";
NSString* const kDefaultsGamepadPrefix = @"fuji.controls.gamepad.";
NSString* const kDefaultsPerGamePrefix = @"fuji.pergame.";

NSString* PerGameDefaultsKey(uint64_t title_id) {
    return [NSString stringWithFormat:@"%@%016llX", kDefaultsPerGamePrefix, title_id];
}

uint64_t ComputeModID(uint64_t program_id) {
    constexpr uint64_t kUpdateMask = 0x0000000E00000000ULL;
    if ((program_id & 0x000000FF00000000ULL) == kUpdateMask) {
        return program_id & ~kUpdateMask;
    }
    return program_id;
}

bool IsAllDigits(std::string_view sv) {
    return !sv.empty() && std::all_of(sv.begin(), sv.end(), [](unsigned char c) {
        return std::isdigit(c) != 0;
    });
}

bool IsMetalCacheFilenameForTitle(std::string_view fname, std::string_view prefix) {
    if (fname.size() <= prefix.size() || !fname.starts_with(prefix)) {
        return false;
    }
    const std::string_view suffix = fname.substr(prefix.size());
    if (suffix == ".mtlc" || suffix == ".metallib" || suffix == ".mesh.metallib" ||
        suffix == "_load.lock" || suffix.ends_with(".tmp.metallib")) {
        return true;
    }
    constexpr std::string_view kExt = ".metallib";
    if (!suffix.ends_with(kExt)) {
        return false;
    }
    if (suffix.starts_with(".part")) {
        const std::string_view digits =
            suffix.substr(5, suffix.size() - 5 - kExt.size());
        return IsAllDigits(digits);
    }
    if (suffix.starts_with(".mesh.part")) {
        const std::string_view digits =
            suffix.substr(10, suffix.size() - 10 - kExt.size());
        return IsAllDigits(digits);
    }
    return false;
}

std::vector<std::filesystem::path> CollectMetalShaderCacheFiles(
    uint64_t title_id, std::filesystem::path& out_cache_dir) {
    out_cache_dir =
        std::filesystem::path(FileUtil::GetUserPath(FileUtil::UserPath::ShaderDir) + "metal/pipeline");
    std::vector<std::filesystem::path> files;
    if (title_id == 0) {
        return files;
    }
    std::error_code ec;
    if (!std::filesystem::exists(out_cache_dir, ec)) {
        return files;
    }
    const std::string prefix = fmt::format("{:016X}", title_id);
    for (const auto& entry : std::filesystem::directory_iterator(out_cache_dir, ec)) {
        std::error_code type_ec;
        if (!entry.is_regular_file(type_ec)) {
            continue;
        }
        const std::string fname = entry.path().filename().string();
        if (IsMetalCacheFilenameForTitle(fname, prefix)) {
            files.push_back(entry.path());
        }
    }
    return files;
}

NSString* ToNSStringOrEmpty(const std::string& str) {
    if (str.empty()) {
        return @"";
    }
    NSString* ns = [NSString stringWithUTF8String:str.c_str()];
    return ns ?: @"";
}

bool DirectoryExistsAtPath(const std::string& path) {
    if (path.empty()) {
        return false;
    }
    NSString* ns = ToNSStringOrEmpty(path);
    BOOL is_dir = NO;
    return [[NSFileManager defaultManager] fileExistsAtPath:ns isDirectory:&is_dir] && is_dir;
}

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

NSInteger SanitizeInitClock(NSInteger value) {
    return value == 1 ? 1 : 0;
}

int64_t SanitizeInitTimeOffset(int64_t value) {
    return std::clamp<int64_t>(value, -kMaxInitTimeOffsetSeconds, kMaxInitTimeOffsetSeconds);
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

uint64_t ReadUInt64Default(NSUserDefaults* defaults, NSString* key, uint64_t fallback) {
    id obj = [defaults objectForKey:key];
    if (![obj isKindOfClass:[NSNumber class]]) {
        return fallback;
    }
    return [static_cast<NSNumber*>(obj) unsignedLongLongValue];
}

int64_t ReadInt64Default(NSUserDefaults* defaults, NSString* key, int64_t fallback) {
    id obj = [defaults objectForKey:key];
    if (![obj isKindOfClass:[NSNumber class]]) {
        return fallback;
    }
    return [static_cast<NSNumber*>(obj) longLongValue];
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
    snapshot.enableMetalFXFrameInterpolation = NO;
    snapshot.enableMetalEnhanced = NO;
    snapshot.enhancedPreset = 2;
    snapshot.enhancedSSAOEnabled = YES;
    snapshot.enhancedSSAOStrength = 1.15f;
    snapshot.enhancedSSAORadius = 1.35f;
    snapshot.enhancedSunShadowsEnabled = YES;
    snapshot.enhancedShadowMode = 1;
    snapshot.enhancedSunShadowStrength = 0.65f;
    snapshot.enhancedSunShadowLength = 1.25f;
    snapshot.enhancedSunAzimuth = 215.0f;
    snapshot.enhancedSunElevation = 48.0f;
    snapshot.enhancedFov = 45.0f;
    snapshot.enhancedRelightEnabled = YES;
    snapshot.enhancedRelightStrength = 0.55f;
    snapshot.enhancedRimEnabled = YES;
    snapshot.enhancedRimStrength = 0.65f;
    snapshot.enhancedRimAngle = 130.0f;
    snapshot.enhancedRimColorR = 1.0f;
    snapshot.enhancedRimColorG = 0.94f;
    snapshot.enhancedRimColorB = 0.80f;
    snapshot.enhancedFogEnabled = YES;
    snapshot.enhancedFogStart = 0.14f;
    snapshot.enhancedFogEnd = 0.82f;
    snapshot.enhancedFogStrength = 0.16f;
    snapshot.enhancedFogColorR = 0.76f;
    snapshot.enhancedFogColorG = 0.85f;
    snapshot.enhancedFogColorB = 0.96f;
    snapshot.enhancedOutlineEnabled = NO;
    snapshot.enhancedOutlineStrength = 0.35f;
    snapshot.enhancedBloomEnabled = YES;
    snapshot.enhancedBloomStrength = 0.22f;
    snapshot.enhancedBloomThreshold = 0.84f;
    snapshot.enhancedDoFEnabled = YES;
    snapshot.enhancedDoFStrength = 0.35f;
    snapshot.enhancedDoFFocus = 0.08f;
    snapshot.enhancedDoFRange = 0.14f;
    snapshot.enhancedKuwaharaEnabled = NO;
    snapshot.enhancedKuwaharaRadius = 2.0f;
    snapshot.enhancedGradeStrength = 0.40f;
    snapshot.enhancedSplitEnabled = NO;
    snapshot.enhancedSplitPos = 0.50f;
    snapshot.enhancedSubdivEnabled = NO;
    snapshot.enhancedSubdivLevel = 2;
    snapshot.enhancedSubdivStrength = 0.70f;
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
    snapshot.audioOutputBackend = 0;
    snapshot.audioOutputDevice = @"Auto";
    snapshot.isNew3DS = YES;
    snapshot.regionValue = Settings::REGION_VALUE_AUTO_SELECT;
    snapshot.initClock = 0;
    snapshot.initTime = kDefaultInitTime;
    snapshot.initTimeOffset = 0;
    snapshot.useFrameLimit = YES;
    snapshot.frameLimitPercent = 100.0;
    snapshot.preferGamepadInput = YES;
    snapshot.enableControllerMotion = YES;
    snapshot.enableDualSenseTouchpad = YES;
    snapshot.enableControllerHaptics = YES;
    return snapshot;
}

void ApplySnapshotValuesToCore(FujiSettingsSnapshot* snapshot, FujiBridgeState& state,
                               bool allow_boot_change, bool use_custom_textures) {
    const uint32_t resolution = SanitizeResolutionFactor(snapshot.resolutionFactor);
    const uint32_t af = SanitizeAnisotropicFiltering(snapshot.anisotropicFiltering);
    const uint32_t layout = SanitizeLayoutOption(snapshot.layoutOption);
    const float volume = SanitizeVolume(snapshot.volume);
    const int32_t region = SanitizeRegionValue(snapshot.regionValue);
    const bool use_limit = snapshot.useFrameLimit ? true : false;
    const double limit_pct = SanitizeFrameLimitPercent(snapshot.frameLimitPercent);

    if (allow_boot_change) {
        const Settings::GraphicsAPI api = GraphicsAPIFromSnapshot(snapshot.graphicsAPI);
        Settings::values.graphics_api.SetValue(api);
        Settings::values.use_hw_shader.SetValue(api != Settings::GraphicsAPI::Software);

        const NSInteger init_clock = SanitizeInitClock(snapshot.initClock);
        Settings::values.init_clock.SetValue(init_clock == 1 ? Settings::InitClock::FixedTime
                                                             : Settings::InitClock::SystemTime);
        Settings::values.init_time.SetValue(snapshot.initTime);
        Settings::values.init_time_offset.SetValue(SanitizeInitTimeOffset(snapshot.initTimeOffset));
    }
    const uint32_t audio_backend = snapshot.audioOutputBackend == 1 ? 1u : 0u;
    AudioCore::SinkType sink_type = AudioCore::SinkType::Auto;
#ifdef HAVE_CUBEB
    if (audio_backend == 1) {
        sink_type = AudioCore::SinkType::Cubeb;
    }
#endif
    std::string audio_device = "Auto";
    if (snapshot.audioOutputDevice.length > 0) {
        audio_device = std::string([snapshot.audioOutputDevice UTF8String]);
    }
    Settings::values.output_type.SetValue(sink_type);
    Settings::values.output_device.SetValue(audio_device);
    state.audio_output_backend.store(audio_backend, std::memory_order_release);
    Settings::values.async_presentation.SetValue(true);

    Settings::values.resolution_factor.SetValue(resolution);
    Settings::values.enable_metalfx_upscaling.SetValue(snapshot.enableMetalFXUpscaling ? true : false);
    Settings::values.enable_metalfx_frame_interpolation.SetValue(
        snapshot.enableMetalFXFrameInterpolation ? true : false);
    Settings::values.enable_metal_enhanced.SetValue(snapshot.enableMetalEnhanced ? true : false);
    Settings::values.enhanced_preset.SetValue(std::min<uint32_t>(snapshot.enhancedPreset, 4u));
    Settings::values.enhanced_ssao_enabled.SetValue(snapshot.enhancedSSAOEnabled ? true : false);
    Settings::values.enhanced_ssao_strength.SetValue(
        std::clamp(snapshot.enhancedSSAOStrength, 0.0f, 2.0f));
    Settings::values.enhanced_ssao_radius.SetValue(
        std::clamp(snapshot.enhancedSSAORadius, 0.2f, 3.0f));
    Settings::values.enhanced_sun_shadows_enabled.SetValue(
        snapshot.enhancedSunShadowsEnabled ? true : false);
    Settings::values.enhanced_shadow_mode.SetValue(
        std::min<uint32_t>(snapshot.enhancedShadowMode, 1u));
    Settings::values.enhanced_sun_shadow_strength.SetValue(
        std::clamp(snapshot.enhancedSunShadowStrength, 0.0f, 1.0f));
    Settings::values.enhanced_sun_shadow_length.SetValue(
        std::clamp(snapshot.enhancedSunShadowLength, 0.2f, 3.0f));
    Settings::values.enhanced_sun_azimuth.SetValue(
        std::clamp(snapshot.enhancedSunAzimuth, 0.0f, 360.0f));
    Settings::values.enhanced_sun_elevation.SetValue(
        std::clamp(snapshot.enhancedSunElevation, 8.0f, 82.0f));
    Settings::values.enhanced_fov.SetValue(std::clamp(snapshot.enhancedFov, 20.0f, 85.0f));
    Settings::values.enhanced_relight_enabled.SetValue(
        snapshot.enhancedRelightEnabled ? true : false);
    Settings::values.enhanced_relight_strength.SetValue(
        std::clamp(snapshot.enhancedRelightStrength, 0.0f, 1.5f));
    Settings::values.enhanced_rim_enabled.SetValue(snapshot.enhancedRimEnabled ? true : false);
    Settings::values.enhanced_rim_strength.SetValue(
        std::clamp(snapshot.enhancedRimStrength, 0.0f, 2.0f));
    Settings::values.enhanced_rim_angle.SetValue(
        std::clamp(snapshot.enhancedRimAngle, 0.0f, 360.0f));
    Settings::values.enhanced_rim_color_r.SetValue(
        std::clamp(snapshot.enhancedRimColorR, 0.0f, 1.0f));
    Settings::values.enhanced_rim_color_g.SetValue(
        std::clamp(snapshot.enhancedRimColorG, 0.0f, 1.0f));
    Settings::values.enhanced_rim_color_b.SetValue(
        std::clamp(snapshot.enhancedRimColorB, 0.0f, 1.0f));
    Settings::values.enhanced_fog_enabled.SetValue(snapshot.enhancedFogEnabled ? true : false);
    Settings::values.enhanced_fog_start.SetValue(std::clamp(snapshot.enhancedFogStart, 0.0f, 1.0f));
    Settings::values.enhanced_fog_end.SetValue(std::clamp(snapshot.enhancedFogEnd, 0.0f, 1.0f));
    Settings::values.enhanced_fog_strength.SetValue(
        std::clamp(snapshot.enhancedFogStrength, 0.0f, 1.0f));
    Settings::values.enhanced_fog_color_r.SetValue(
        std::clamp(snapshot.enhancedFogColorR, 0.0f, 1.0f));
    Settings::values.enhanced_fog_color_g.SetValue(
        std::clamp(snapshot.enhancedFogColorG, 0.0f, 1.0f));
    Settings::values.enhanced_fog_color_b.SetValue(
        std::clamp(snapshot.enhancedFogColorB, 0.0f, 1.0f));
    Settings::values.enhanced_outline_enabled.SetValue(
        snapshot.enhancedOutlineEnabled ? true : false);
    Settings::values.enhanced_outline_strength.SetValue(
        std::clamp(snapshot.enhancedOutlineStrength, 0.0f, 1.0f));
    Settings::values.enhanced_bloom_enabled.SetValue(
        snapshot.enhancedBloomEnabled ? true : false);
    Settings::values.enhanced_bloom_strength.SetValue(
        std::clamp(snapshot.enhancedBloomStrength, 0.0f, 1.5f));
    Settings::values.enhanced_bloom_threshold.SetValue(
        std::clamp(snapshot.enhancedBloomThreshold, 0.3f, 0.98f));
    Settings::values.enhanced_dof_enabled.SetValue(snapshot.enhancedDoFEnabled ? true : false);
    Settings::values.enhanced_dof_strength.SetValue(
        std::clamp(snapshot.enhancedDoFStrength, 0.0f, 1.0f));
    Settings::values.enhanced_dof_focus.SetValue(std::clamp(snapshot.enhancedDoFFocus, 0.0f, 1.0f));
    Settings::values.enhanced_dof_range.SetValue(
        std::clamp(snapshot.enhancedDoFRange, 0.02f, 1.0f));
    Settings::values.enhanced_kuwahara_enabled.SetValue(
        snapshot.enhancedKuwaharaEnabled ? true : false);
    Settings::values.enhanced_kuwahara_radius.SetValue(
        std::clamp(snapshot.enhancedKuwaharaRadius, 1.0f, 4.0f));
    Settings::values.enhanced_grade_strength.SetValue(
        std::clamp(snapshot.enhancedGradeStrength, 0.0f, 1.0f));
    Settings::values.enhanced_split_enabled.SetValue(
        snapshot.enhancedSplitEnabled ? true : false);
    Settings::values.enhanced_split_pos.SetValue(std::clamp(snapshot.enhancedSplitPos, 0.0f, 1.0f));
    Settings::values.enhanced_subdiv_enabled.SetValue(snapshot.enhancedSubdivEnabled == YES);
    Settings::values.enhanced_subdiv_level.SetValue(
        std::clamp<u32>(snapshot.enhancedSubdivLevel, 1u, 3u));
    Settings::values.enhanced_subdiv_strength.SetValue(
        std::clamp(snapshot.enhancedSubdivStrength, 0.0f, 1.0f));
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
    Settings::values.custom_textures.SetValue(use_custom_textures);

    Settings::values.volume.SetValue(volume);
    Settings::values.enable_audio_stretching.SetValue(
        snapshot.enableAudioStretching ? true : false);

    Settings::values.is_new_3ds.SetValue(snapshot.isNew3DS ? true : false);
    Settings::values.region_value.SetValue(region);
    Settings::values.frame_limit.SetValue(use_limit ? limit_pct : 0.0);

    state.use_frame_limit.store(use_limit, std::memory_order_release);
    state.frame_limit_percent.store(limit_pct, std::memory_order_release);
    state.prefer_gamepad.store(snapshot.preferGamepadInput ? true : false, std::memory_order_release);
    state.enable_controller_motion.store(snapshot.enableControllerMotion ? true : false,
                                         std::memory_order_release);
    state.enable_dualsense_touchpad.store(snapshot.enableDualSenseTouchpad ? true : false,
                                          std::memory_order_release);
    state.enable_controller_haptics.store(snapshot.enableControllerHaptics ? true : false,
                                          std::memory_order_release);
    FujiGameController::SetHapticsEnabled(snapshot.enableControllerHaptics ? true : false);
}

void SyncControllerMotionState(const FujiBridgeState& state) {
    const bool active = state.prefer_gamepad.load(std::memory_order_acquire) &&
                        state.enable_controller_motion.load(std::memory_order_acquire) &&
                        state.emulation_busy.load(std::memory_order_acquire) &&
                        !state.paused.load(std::memory_order_acquire);
    FujiGameController::SetMotionSensorsActive(active);
}

FujiSettingsSnapshot* ResolveEffectiveSnapshot(FujiSettingsSnapshot* global_snapshot,
                                               FujiPerGameOverrides* _Nullable overrides,
                                               bool& out_use_custom_textures) {
    FujiSettingsSnapshot* resolved = [global_snapshot copy];
    if (!overrides) {
        out_use_custom_textures = false;
        return resolved;
    }
    if (overrides.graphicsAPI != nil) {
        resolved.graphicsAPI = SanitizeGraphicsAPI(overrides.graphicsAPI.unsignedIntValue);
    }
    if (overrides.resolutionFactor != nil) {
        resolved.resolutionFactor =
            SanitizeResolutionFactor(overrides.resolutionFactor.unsignedIntValue);
    }
    if (overrides.enableMetalFXUpscaling != nil) {
        resolved.enableMetalFXUpscaling = overrides.enableMetalFXUpscaling.boolValue;
    }
    if (overrides.enableMetalFXFrameInterpolation != nil) {
        resolved.enableMetalFXFrameInterpolation =
            overrides.enableMetalFXFrameInterpolation.boolValue;
    }
    if (overrides.anisotropicFiltering != nil) {
        resolved.anisotropicFiltering =
            SanitizeAnisotropicFiltering(overrides.anisotropicFiltering.unsignedIntValue);
    }
    if (overrides.metalAsyncShaderCompilation != nil) {
        resolved.metalAsyncShaderCompilation = overrides.metalAsyncShaderCompilation.boolValue;
    }
    if (overrides.vulkanAsyncShaderCompilation != nil) {
        resolved.vulkanAsyncShaderCompilation = overrides.vulkanAsyncShaderCompilation.boolValue;
    }
    if (overrides.useDiskShaderCache != nil) {
        resolved.useDiskShaderCache = overrides.useDiskShaderCache.boolValue;
    }
    if (overrides.useVSync != nil) {
        resolved.useVSync = overrides.useVSync.boolValue;
    }
    if (overrides.layoutOption != nil) {
        resolved.layoutOption = SanitizeLayoutOption(overrides.layoutOption.unsignedIntValue);
    }
    if (overrides.swapScreen != nil) {
        resolved.swapScreen = overrides.swapScreen.boolValue;
    }
    if (overrides.isNew3DS != nil) {
        resolved.isNew3DS = overrides.isNew3DS.boolValue;
    }
    if (overrides.regionValue != nil) {
        resolved.regionValue = SanitizeRegionValue(overrides.regionValue.intValue);
    }
    if (overrides.useFrameLimit != nil) {
        resolved.useFrameLimit = overrides.useFrameLimit.boolValue;
    }
    if (overrides.frameLimitPercent != nil) {
        resolved.frameLimitPercent =
            SanitizeFrameLimitPercent(overrides.frameLimitPercent.doubleValue);
    }
    out_use_custom_textures =
        overrides.useCustomTextures != nil && overrides.useCustomTextures.boolValue;
    return resolved;
}

FujiPerGameOverrides* SanitizeOverrides(FujiPerGameOverrides* _Nullable raw) {
    FujiPerGameOverrides* out = [[FujiPerGameOverrides alloc] init];
    if (!raw) {
        return out;
    }
    if (raw.graphicsAPI != nil) {
        out.graphicsAPI = @(SanitizeGraphicsAPI(raw.graphicsAPI.unsignedIntValue));
    }
    if (raw.resolutionFactor != nil) {
        out.resolutionFactor = @(SanitizeResolutionFactor(raw.resolutionFactor.unsignedIntValue));
    }
    if (raw.enableMetalFXUpscaling != nil) {
        out.enableMetalFXUpscaling = @(raw.enableMetalFXUpscaling.boolValue);
    }
    if (raw.enableMetalFXFrameInterpolation != nil) {
        out.enableMetalFXFrameInterpolation = @(raw.enableMetalFXFrameInterpolation.boolValue);
    }
    if (raw.anisotropicFiltering != nil) {
        out.anisotropicFiltering =
            @(SanitizeAnisotropicFiltering(raw.anisotropicFiltering.unsignedIntValue));
    }
    if (raw.metalAsyncShaderCompilation != nil) {
        out.metalAsyncShaderCompilation = @(raw.metalAsyncShaderCompilation.boolValue);
    }
    if (raw.vulkanAsyncShaderCompilation != nil) {
        out.vulkanAsyncShaderCompilation = @(raw.vulkanAsyncShaderCompilation.boolValue);
    }
    if (raw.useDiskShaderCache != nil) {
        out.useDiskShaderCache = @(raw.useDiskShaderCache.boolValue);
    }
    if (raw.useVSync != nil) {
        out.useVSync = @(raw.useVSync.boolValue);
    }
    if (raw.layoutOption != nil) {
        out.layoutOption = @(SanitizeLayoutOption(raw.layoutOption.unsignedIntValue));
    }
    if (raw.swapScreen != nil) {
        out.swapScreen = @(raw.swapScreen.boolValue);
    }
    if (raw.isNew3DS != nil) {
        out.isNew3DS = @(raw.isNew3DS.boolValue);
    }
    if (raw.regionValue != nil) {
        out.regionValue = @(SanitizeRegionValue(raw.regionValue.intValue));
    }
    if (raw.useFrameLimit != nil) {
        out.useFrameLimit = @(raw.useFrameLimit.boolValue);
    }
    if (raw.frameLimitPercent != nil) {
        out.frameLimitPercent = @(SanitizeFrameLimitPercent(raw.frameLimitPercent.doubleValue));
    }
    if (raw.useCustomTextures != nil) {
        out.useCustomTextures = @(raw.useCustomTextures.boolValue);
    }
    return out;
}

FujiPerGameOverrides* LoadPerGameOverridesFromDefaults(uint64_t title_id) {
    FujiPerGameOverrides* out = [[FujiPerGameOverrides alloc] init];
    if (title_id == 0) {
        return out;
    }
    NSDictionary* dict =
        [[NSUserDefaults standardUserDefaults] dictionaryForKey:PerGameDefaultsKey(title_id)];
    if (![dict isKindOfClass:[NSDictionary class]]) {
        return out;
    }
    auto num_for = [dict](NSString* key) -> NSNumber* _Nullable {
        id val = dict[key];
        return [val isKindOfClass:[NSNumber class]] ? (NSNumber*)val : nil;
    };
    out.graphicsAPI = num_for(@"graphicsAPI");
    out.resolutionFactor = num_for(@"resolutionFactor");
    out.enableMetalFXUpscaling = num_for(@"enableMetalFXUpscaling");
    out.enableMetalFXFrameInterpolation = num_for(@"enableMetalFXFrameInterpolation");
    out.anisotropicFiltering = num_for(@"anisotropicFiltering");
    out.metalAsyncShaderCompilation = num_for(@"metalAsyncShaderCompilation");
    out.vulkanAsyncShaderCompilation = num_for(@"vulkanAsyncShaderCompilation");
    out.useDiskShaderCache = num_for(@"useDiskShaderCache");
    out.useVSync = num_for(@"useVSync");
    out.layoutOption = num_for(@"layoutOption");
    out.swapScreen = num_for(@"swapScreen");
    out.isNew3DS = num_for(@"isNew3DS");
    out.regionValue = num_for(@"regionValue");
    out.useFrameLimit = num_for(@"useFrameLimit");
    out.frameLimitPercent = num_for(@"frameLimitPercent");
    out.useCustomTextures = num_for(@"useCustomTextures");
    return SanitizeOverrides(out);
}

void SavePerGameOverridesToDefaults(FujiPerGameOverrides* _Nullable overrides, uint64_t title_id) {
    if (title_id == 0) {
        return;
    }
    NSUserDefaults* defaults = [NSUserDefaults standardUserDefaults];
    NSString* key = PerGameDefaultsKey(title_id);
    FujiPerGameOverrides* clean = SanitizeOverrides(overrides);
    if (!clean.hasAnyOverride) {
        [defaults removeObjectForKey:key];
        return;
    }
    NSMutableDictionary<NSString*, NSNumber*>* dict = [[NSMutableDictionary alloc] init];
    if (clean.graphicsAPI) dict[@"graphicsAPI"] = clean.graphicsAPI;
    if (clean.resolutionFactor) dict[@"resolutionFactor"] = clean.resolutionFactor;
    if (clean.enableMetalFXUpscaling) dict[@"enableMetalFXUpscaling"] = clean.enableMetalFXUpscaling;
    if (clean.enableMetalFXFrameInterpolation) {
        dict[@"enableMetalFXFrameInterpolation"] = clean.enableMetalFXFrameInterpolation;
    }
    if (clean.anisotropicFiltering) dict[@"anisotropicFiltering"] = clean.anisotropicFiltering;
    if (clean.metalAsyncShaderCompilation) {
        dict[@"metalAsyncShaderCompilation"] = clean.metalAsyncShaderCompilation;
    }
    if (clean.vulkanAsyncShaderCompilation) {
        dict[@"vulkanAsyncShaderCompilation"] = clean.vulkanAsyncShaderCompilation;
    }
    if (clean.useDiskShaderCache) dict[@"useDiskShaderCache"] = clean.useDiskShaderCache;
    if (clean.useVSync) dict[@"useVSync"] = clean.useVSync;
    if (clean.layoutOption) dict[@"layoutOption"] = clean.layoutOption;
    if (clean.swapScreen) dict[@"swapScreen"] = clean.swapScreen;
    if (clean.isNew3DS) dict[@"isNew3DS"] = clean.isNew3DS;
    if (clean.regionValue) dict[@"regionValue"] = clean.regionValue;
    if (clean.useFrameLimit) dict[@"useFrameLimit"] = clean.useFrameLimit;
    if (clean.frameLimitPercent) dict[@"frameLimitPercent"] = clean.frameLimitPercent;
    if (clean.useCustomTextures) dict[@"useCustomTextures"] = clean.useCustomTextures;
    [defaults setObject:dict forKey:key];
}

void RestoreGlobalSettingsAfterGame(FujiBridgeState& state) {
    FujiSettingsSnapshot* global_copy = nil;
    {
        std::lock_guard lock{state.settings_mutex};
        state.active_game_title_id.store(0, std::memory_order_release);
        state.active_game_overrides = nil;
        if (state.global_snapshot) {
            global_copy = [state.global_snapshot copy];
        }
    }
    Settings::RestoreGlobalState(false);
    if (global_copy) {
        ApplySnapshotValuesToCore(global_copy, state, true, false);
    }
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
    [defaults setBool:snapshot.enableMetalFXFrameInterpolation forKey:kDefaultsMetalFXFrameInterp];
    [defaults setBool:snapshot.enableMetalEnhanced forKey:kDefaultsMetalEnhanced];
    [defaults setInteger:static_cast<NSInteger>(std::min<uint32_t>(snapshot.enhancedPreset, 4u))
                  forKey:kDefaultsEnhancedPreset];
    [defaults setBool:snapshot.enhancedSSAOEnabled forKey:kDefaultsEnhancedSSAOEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSSAOStrength, 0.0, 2.0)
                 forKey:kDefaultsEnhancedSSAOStrength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSSAORadius, 0.2, 3.0)
                 forKey:kDefaultsEnhancedSSAORadius];
    [defaults setBool:snapshot.enhancedSunShadowsEnabled forKey:kDefaultsEnhancedSunShadowsEnabled];
    [defaults setInteger:static_cast<NSInteger>(std::min<uint32_t>(snapshot.enhancedShadowMode, 1u))
                  forKey:kDefaultsEnhancedShadowMode];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSunShadowStrength, 0.0, 1.0)
                 forKey:kDefaultsEnhancedSunShadowStrength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSunShadowLength, 0.2, 3.0)
                 forKey:kDefaultsEnhancedSunShadowLength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSunAzimuth, 0.0, 360.0)
                 forKey:kDefaultsEnhancedSunAzimuth];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSunElevation, 8.0, 82.0)
                 forKey:kDefaultsEnhancedSunElevation];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFov, 20.0, 85.0)
                 forKey:kDefaultsEnhancedFov];
    [defaults setBool:snapshot.enhancedRelightEnabled forKey:kDefaultsEnhancedRelightEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedRelightStrength, 0.0, 1.5)
                 forKey:kDefaultsEnhancedRelightStrength];
    [defaults setBool:snapshot.enhancedRimEnabled forKey:kDefaultsEnhancedRimEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedRimStrength, 0.0, 2.0)
                 forKey:kDefaultsEnhancedRimStrength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedRimAngle, 0.0, 360.0)
                 forKey:kDefaultsEnhancedRimAngle];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedRimColorR, 0.0, 1.0)
                 forKey:kDefaultsEnhancedRimColorR];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedRimColorG, 0.0, 1.0)
                 forKey:kDefaultsEnhancedRimColorG];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedRimColorB, 0.0, 1.0)
                 forKey:kDefaultsEnhancedRimColorB];
    [defaults setBool:snapshot.enhancedFogEnabled forKey:kDefaultsEnhancedFogEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFogStart, 0.0, 1.0)
                 forKey:kDefaultsEnhancedFogStart];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFogEnd, 0.0, 1.0)
                 forKey:kDefaultsEnhancedFogEnd];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFogStrength, 0.0, 1.0)
                 forKey:kDefaultsEnhancedFogStrength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFogColorR, 0.0, 1.0)
                 forKey:kDefaultsEnhancedFogColorR];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFogColorG, 0.0, 1.0)
                 forKey:kDefaultsEnhancedFogColorG];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedFogColorB, 0.0, 1.0)
                 forKey:kDefaultsEnhancedFogColorB];
    [defaults setBool:snapshot.enhancedOutlineEnabled forKey:kDefaultsEnhancedOutlineEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedOutlineStrength, 0.0, 1.0)
                 forKey:kDefaultsEnhancedOutlineStrength];
    [defaults setBool:snapshot.enhancedBloomEnabled forKey:kDefaultsEnhancedBloomEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedBloomStrength, 0.0, 1.5)
                 forKey:kDefaultsEnhancedBloomStrength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedBloomThreshold, 0.3, 0.98)
                 forKey:kDefaultsEnhancedBloomThreshold];
    [defaults setBool:snapshot.enhancedDoFEnabled forKey:kDefaultsEnhancedDoFEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedDoFStrength, 0.0, 1.0)
                 forKey:kDefaultsEnhancedDoFStrength];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedDoFFocus, 0.0, 1.0)
                 forKey:kDefaultsEnhancedDoFFocus];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedDoFRange, 0.02, 1.0)
                 forKey:kDefaultsEnhancedDoFRange];
    [defaults setBool:snapshot.enhancedKuwaharaEnabled forKey:kDefaultsEnhancedKuwaharaEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedKuwaharaRadius, 1.0, 4.0)
                 forKey:kDefaultsEnhancedKuwaharaRadius];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedGradeStrength, 0.0, 1.0)
                 forKey:kDefaultsEnhancedGradeStrength];
    [defaults setBool:snapshot.enhancedSplitEnabled forKey:kDefaultsEnhancedSplitEnabled];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSplitPos, 0.0, 1.0)
                 forKey:kDefaultsEnhancedSplitPos];
    [defaults setBool:(snapshot.enhancedSubdivEnabled == YES)
               forKey:kDefaultsEnhancedSubdivEnabled];
    [defaults setInteger:std::clamp<NSInteger>(snapshot.enhancedSubdivLevel, 1, 3)
                  forKey:kDefaultsEnhancedSubdivLevel];
    [defaults setDouble:std::clamp<double>(snapshot.enhancedSubdivStrength, 0.0, 1.0)
                 forKey:kDefaultsEnhancedSubdivStrength];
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
    [defaults setInteger:static_cast<NSInteger>(snapshot.audioOutputBackend == 1 ? 1 : 0)
                  forKey:kDefaultsAudioBackend];
    [defaults setObject:(snapshot.audioOutputDevice.length > 0 ? snapshot.audioOutputDevice : @"Auto")
                 forKey:kDefaultsAudioDevice];
    [defaults setBool:snapshot.isNew3DS forKey:kDefaultsIsNew3DS];
    [defaults setInteger:static_cast<NSInteger>(SanitizeRegionValue(snapshot.regionValue))
                  forKey:kDefaultsRegionValue];
    if (persist_api) {
        [defaults setInteger:SanitizeInitClock(snapshot.initClock) forKey:kDefaultsInitClock];
        [defaults setObject:[NSNumber numberWithUnsignedLongLong:snapshot.initTime]
                     forKey:kDefaultsInitTime];
        [defaults setObject:[NSNumber numberWithLongLong:SanitizeInitTimeOffset(snapshot.initTimeOffset)]
                     forKey:kDefaultsInitTimeOffset];
    }
    [defaults setBool:snapshot.useFrameLimit forKey:kDefaultsUseFrameLimit];
    [defaults setDouble:SanitizeFrameLimitPercent(snapshot.frameLimitPercent)
                 forKey:kDefaultsFrameLimitPercent];
    [defaults setBool:snapshot.preferGamepadInput forKey:kDefaultsPreferGamepad];
    [defaults setBool:snapshot.enableControllerMotion forKey:kDefaultsEnableControllerMotion];
    [defaults setBool:snapshot.enableDualSenseTouchpad forKey:kDefaultsEnableDualSenseTouchpad];
    [defaults setBool:snapshot.enableControllerHaptics forKey:kDefaultsEnableControllerHaptics];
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
    snapshot.enableMetalFXFrameInterpolation =
        ReadBoolDefault(defaults, kDefaultsMetalFXFrameInterp, false) ? YES : NO;
    snapshot.enableMetalEnhanced =
        ReadBoolDefault(defaults, kDefaultsMetalEnhanced, false) ? YES : NO;
    snapshot.enhancedPreset = static_cast<uint32_t>(
        std::clamp<NSInteger>(ReadIntDefault(defaults, kDefaultsEnhancedPreset, 2), 0, 4));
    snapshot.enhancedSSAOEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedSSAOEnabled, true) ? YES : NO;
    snapshot.enhancedSSAOStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSSAOStrength, 1.15)),
                   0.0f, 2.0f);
    snapshot.enhancedSSAORadius =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSSAORadius, 1.35)),
                   0.2f, 3.0f);
    snapshot.enhancedSunShadowsEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedSunShadowsEnabled, true) ? YES : NO;
    snapshot.enhancedShadowMode = static_cast<uint32_t>(
        std::clamp<NSInteger>(ReadIntDefault(defaults, kDefaultsEnhancedShadowMode, 1), 0, 1));
    snapshot.enhancedSunShadowStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSunShadowStrength, 0.65)),
                   0.0f, 1.0f);
    snapshot.enhancedSunShadowLength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSunShadowLength, 1.25)),
                   0.2f, 3.0f);
    snapshot.enhancedSunAzimuth =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSunAzimuth, 215.0)),
                   0.0f, 360.0f);
    snapshot.enhancedSunElevation =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSunElevation, 48.0)),
                   8.0f, 82.0f);
    snapshot.enhancedFov =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFov, 45.0)),
                   20.0f, 85.0f);
    snapshot.enhancedRelightEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedRelightEnabled, true) ? YES : NO;
    snapshot.enhancedRelightStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedRelightStrength, 0.55)),
                   0.0f, 1.5f);
    snapshot.enhancedRimEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedRimEnabled, true) ? YES : NO;
    snapshot.enhancedRimStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedRimStrength, 0.65)),
                   0.0f, 2.0f);
    snapshot.enhancedRimAngle =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedRimAngle, 130.0)),
                   0.0f, 360.0f);
    snapshot.enhancedRimColorR =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedRimColorR, 1.0)),
                   0.0f, 1.0f);
    snapshot.enhancedRimColorG =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedRimColorG, 0.94)),
                   0.0f, 1.0f);
    snapshot.enhancedRimColorB =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedRimColorB, 0.80)),
                   0.0f, 1.0f);
    snapshot.enhancedFogEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedFogEnabled, true) ? YES : NO;
    snapshot.enhancedFogStart =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFogStart, 0.14)),
                   0.0f, 1.0f);
    snapshot.enhancedFogEnd =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFogEnd, 0.82)),
                   0.0f, 1.0f);
    snapshot.enhancedFogStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFogStrength, 0.16)),
                   0.0f, 1.0f);
    snapshot.enhancedFogColorR =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFogColorR, 0.76)),
                   0.0f, 1.0f);
    snapshot.enhancedFogColorG =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFogColorG, 0.85)),
                   0.0f, 1.0f);
    snapshot.enhancedFogColorB =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedFogColorB, 0.96)),
                   0.0f, 1.0f);
    snapshot.enhancedOutlineEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedOutlineEnabled, false) ? YES : NO;
    snapshot.enhancedOutlineStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedOutlineStrength, 0.35)),
                   0.0f, 1.0f);
    snapshot.enhancedBloomEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedBloomEnabled, true) ? YES : NO;
    snapshot.enhancedBloomStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedBloomStrength, 0.22)),
                   0.0f, 1.5f);
    snapshot.enhancedBloomThreshold =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedBloomThreshold, 0.84)),
                   0.3f, 0.98f);
    snapshot.enhancedDoFEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedDoFEnabled, true) ? YES : NO;
    snapshot.enhancedDoFStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedDoFStrength, 0.35)),
                   0.0f, 1.0f);
    snapshot.enhancedDoFFocus =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedDoFFocus, 0.08)),
                   0.0f, 1.0f);
    snapshot.enhancedDoFRange =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedDoFRange, 0.14)),
                   0.02f, 1.0f);
    snapshot.enhancedKuwaharaEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedKuwaharaEnabled, false) ? YES : NO;
    snapshot.enhancedKuwaharaRadius =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedKuwaharaRadius, 2.0)),
                   1.0f, 4.0f);
    snapshot.enhancedGradeStrength =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedGradeStrength, 0.40)),
                   0.0f, 1.0f);
    snapshot.enhancedSplitEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedSplitEnabled, false) ? YES : NO;
    snapshot.enhancedSplitPos =
        std::clamp(static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSplitPos, 0.50)),
                   0.0f, 1.0f);
    snapshot.enhancedSubdivEnabled =
        ReadBoolDefault(defaults, kDefaultsEnhancedSubdivEnabled, false) ? YES : NO;
    snapshot.enhancedSubdivLevel = static_cast<uint32_t>(
        std::clamp<NSInteger>(ReadIntDefault(defaults, kDefaultsEnhancedSubdivLevel, 2), 1, 3));
    snapshot.enhancedSubdivStrength = std::clamp(
        static_cast<float>(ReadDoubleDefault(defaults, kDefaultsEnhancedSubdivStrength, 0.70)),
        0.0f, 1.0f);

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
    const NSInteger raw_audio_backend = ReadIntDefault(defaults, kDefaultsAudioBackend, 0);
    snapshot.audioOutputBackend = raw_audio_backend == 1 ? 1u : 0u;
    NSString* stored_audio_device = [defaults stringForKey:kDefaultsAudioDevice];
    snapshot.audioOutputDevice =
        stored_audio_device.length > 0 ? stored_audio_device : @"Auto";

    snapshot.isNew3DS = ReadBoolDefault(defaults, kDefaultsIsNew3DS, true) ? YES : NO;
    const NSInteger raw_region =
        ReadIntDefault(defaults, kDefaultsRegionValue, Settings::REGION_VALUE_AUTO_SELECT);
    snapshot.regionValue = SanitizeRegionValue(static_cast<int32_t>(raw_region));
    snapshot.initClock = SanitizeInitClock(ReadIntDefault(defaults, kDefaultsInitClock, 0));
    snapshot.initTime = ReadUInt64Default(defaults, kDefaultsInitTime, kDefaultInitTime);
    snapshot.initTimeOffset =
        SanitizeInitTimeOffset(ReadInt64Default(defaults, kDefaultsInitTimeOffset, 0));
    snapshot.useFrameLimit = ReadBoolDefault(defaults, kDefaultsUseFrameLimit, true) ? YES : NO;
    snapshot.frameLimitPercent =
        SanitizeFrameLimitPercent(ReadDoubleDefault(defaults, kDefaultsFrameLimitPercent, 100.0));
    snapshot.preferGamepadInput = ReadBoolDefault(defaults, kDefaultsPreferGamepad, true) ? YES : NO;
    snapshot.enableControllerMotion =
        ReadBoolDefault(defaults, kDefaultsEnableControllerMotion, true) ? YES : NO;
    snapshot.enableDualSenseTouchpad =
        ReadBoolDefault(defaults, kDefaultsEnableDualSenseTouchpad, true) ? YES : NO;
    snapshot.enableControllerHaptics =
        ReadBoolDefault(defaults, kDefaultsEnableControllerHaptics, true) ? YES : NO;

    return snapshot;
}

FujiSettingsSnapshot* BuildSnapshotFromCoreState(const FujiBridgeState& state) {
    FujiSettingsSnapshot* snapshot = [[FujiSettingsSnapshot alloc] init];
    snapshot.graphicsAPI = SnapshotFromGraphicsAPI(Settings::values.graphics_api.GetValue(true));
    snapshot.resolutionFactor =
        SanitizeResolutionFactor(Settings::values.resolution_factor.GetValue(true));
    snapshot.enableMetalFXUpscaling =
        Settings::values.enable_metalfx_upscaling.GetValue(true) ? YES : NO;
    snapshot.enableMetalFXFrameInterpolation =
        Settings::values.enable_metalfx_frame_interpolation.GetValue(true) ? YES : NO;
    snapshot.enableMetalEnhanced =
        Settings::values.enable_metal_enhanced.GetValue(true) ? YES : NO;
    snapshot.enhancedPreset = Settings::values.enhanced_preset.GetValue(true);
    snapshot.enhancedSSAOEnabled =
        Settings::values.enhanced_ssao_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedSSAOStrength = Settings::values.enhanced_ssao_strength.GetValue(true);
    snapshot.enhancedSSAORadius = Settings::values.enhanced_ssao_radius.GetValue(true);
    snapshot.enhancedSunShadowsEnabled =
        Settings::values.enhanced_sun_shadows_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedShadowMode = Settings::values.enhanced_shadow_mode.GetValue(true);
    snapshot.enhancedSunShadowStrength =
        Settings::values.enhanced_sun_shadow_strength.GetValue(true);
    snapshot.enhancedSunShadowLength = Settings::values.enhanced_sun_shadow_length.GetValue(true);
    snapshot.enhancedSunAzimuth = Settings::values.enhanced_sun_azimuth.GetValue(true);
    snapshot.enhancedSunElevation = Settings::values.enhanced_sun_elevation.GetValue(true);
    snapshot.enhancedFov = Settings::values.enhanced_fov.GetValue(true);
    snapshot.enhancedRelightEnabled =
        Settings::values.enhanced_relight_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedRelightStrength = Settings::values.enhanced_relight_strength.GetValue(true);
    snapshot.enhancedRimEnabled =
        Settings::values.enhanced_rim_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedRimStrength = Settings::values.enhanced_rim_strength.GetValue(true);
    snapshot.enhancedRimAngle = Settings::values.enhanced_rim_angle.GetValue(true);
    snapshot.enhancedRimColorR = Settings::values.enhanced_rim_color_r.GetValue(true);
    snapshot.enhancedRimColorG = Settings::values.enhanced_rim_color_g.GetValue(true);
    snapshot.enhancedRimColorB = Settings::values.enhanced_rim_color_b.GetValue(true);
    snapshot.enhancedFogEnabled =
        Settings::values.enhanced_fog_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedFogStart = Settings::values.enhanced_fog_start.GetValue(true);
    snapshot.enhancedFogEnd = Settings::values.enhanced_fog_end.GetValue(true);
    snapshot.enhancedFogStrength = Settings::values.enhanced_fog_strength.GetValue(true);
    snapshot.enhancedFogColorR = Settings::values.enhanced_fog_color_r.GetValue(true);
    snapshot.enhancedFogColorG = Settings::values.enhanced_fog_color_g.GetValue(true);
    snapshot.enhancedFogColorB = Settings::values.enhanced_fog_color_b.GetValue(true);
    snapshot.enhancedOutlineEnabled =
        Settings::values.enhanced_outline_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedOutlineStrength = Settings::values.enhanced_outline_strength.GetValue(true);
    snapshot.enhancedBloomEnabled =
        Settings::values.enhanced_bloom_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedBloomStrength = Settings::values.enhanced_bloom_strength.GetValue(true);
    snapshot.enhancedBloomThreshold = Settings::values.enhanced_bloom_threshold.GetValue(true);
    snapshot.enhancedDoFEnabled =
        Settings::values.enhanced_dof_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedDoFStrength = Settings::values.enhanced_dof_strength.GetValue(true);
    snapshot.enhancedDoFFocus = Settings::values.enhanced_dof_focus.GetValue(true);
    snapshot.enhancedDoFRange = Settings::values.enhanced_dof_range.GetValue(true);
    snapshot.enhancedKuwaharaEnabled =
        Settings::values.enhanced_kuwahara_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedKuwaharaRadius = Settings::values.enhanced_kuwahara_radius.GetValue(true);
    snapshot.enhancedGradeStrength = Settings::values.enhanced_grade_strength.GetValue(true);
    snapshot.enhancedSplitEnabled =
        Settings::values.enhanced_split_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedSplitPos = Settings::values.enhanced_split_pos.GetValue(true);
    snapshot.enhancedSubdivEnabled = Settings::values.enhanced_subdiv_enabled.GetValue(true) ? YES : NO;
    snapshot.enhancedSubdivLevel = Settings::values.enhanced_subdiv_level.GetValue(true);
    snapshot.enhancedSubdivStrength = Settings::values.enhanced_subdiv_strength.GetValue(true);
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
    snapshot.audioOutputBackend = state.audio_output_backend.load(std::memory_order_acquire);
    const std::string active_dev = Settings::values.output_device.GetValue();
    snapshot.audioOutputDevice =
        !active_dev.empty() ? [NSString stringWithUTF8String:active_dev.c_str()] : @"Auto";
    snapshot.isNew3DS = Settings::values.is_new_3ds.GetValue(true) ? YES : NO;
    snapshot.regionValue = SanitizeRegionValue(Settings::values.region_value.GetValue(true));
    snapshot.initClock =
        Settings::values.init_clock.GetValue() == Settings::InitClock::FixedTime ? 1 : 0;
    snapshot.initTime = Settings::values.init_time.GetValue();
    snapshot.initTimeOffset =
        SanitizeInitTimeOffset(Settings::values.init_time_offset.GetValue());

    const double core_limit = Settings::values.frame_limit.GetValue(true);
    snapshot.useFrameLimit = state.use_frame_limit.load(std::memory_order_acquire) && core_limit > 0.0
                                 ? YES
                                 : NO;
    snapshot.frameLimitPercent =
        core_limit > 0.0 ? SanitizeFrameLimitPercent(core_limit)
                         : state.frame_limit_percent.load(std::memory_order_acquire);
    snapshot.preferGamepadInput =
        state.prefer_gamepad.load(std::memory_order_acquire) ? YES : NO;
    snapshot.enableControllerMotion =
        state.enable_controller_motion.load(std::memory_order_acquire) ? YES : NO;
    snapshot.enableDualSenseTouchpad =
        state.enable_dualsense_touchpad.load(std::memory_order_acquire) ? YES : NO;
    snapshot.enableControllerHaptics =
        state.enable_controller_haptics.load(std::memory_order_acquire) ? YES : NO;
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
                   extdataID:(uint64_t)extdataID
                    fileSize:(uint64_t)fileSize
                    iconRGBA:(NSData*)iconRGBA
                 isInstalled:(BOOL)isInstalled
               isApplication:(BOOL)isApplication {
    self = [super init];
    if (self) {
        _path = [path copy];
        _title = [title copy];
        _longTitle = [longTitle copy];
        _publisher = [publisher copy];
        _region = [region copy];
        _fileType = [fileType copy];
        _titleID = titleID;
        _extdataID = extdataID;
        _fileSize = fileSize;
        _iconRGBA = iconRGBA;
        _isInstalled = isInstalled;
        _isApplication = isApplication;
    }
    return self;
}

@end

@interface FujiGamePathsInfo ()

- (instancetype)initWithSaveDataPath:(NSString*)saveDataPath
                      saveDataExists:(BOOL)saveDataExists
                         extdataPath:(NSString*)extdataPath
                       extdataExists:(BOOL)extdataExists
                            modsPath:(NSString*)modsPath
                          modsExists:(BOOL)modsExists
                  customTexturesPath:(NSString*)customTexturesPath
                customTexturesExists:(BOOL)customTexturesExists
                shaderCacheDirectory:(NSString*)shaderCacheDirectory
                    shaderCacheBytes:(uint64_t)shaderCacheBytes
                shaderCacheFileCount:(NSUInteger)shaderCacheFileCount;

@end

@implementation FujiGamePathsInfo

- (instancetype)initWithSaveDataPath:(NSString*)saveDataPath
                      saveDataExists:(BOOL)saveDataExists
                         extdataPath:(NSString*)extdataPath
                       extdataExists:(BOOL)extdataExists
                            modsPath:(NSString*)modsPath
                          modsExists:(BOOL)modsExists
                  customTexturesPath:(NSString*)customTexturesPath
                customTexturesExists:(BOOL)customTexturesExists
                shaderCacheDirectory:(NSString*)shaderCacheDirectory
                    shaderCacheBytes:(uint64_t)shaderCacheBytes
                shaderCacheFileCount:(NSUInteger)shaderCacheFileCount {
    self = [super init];
    if (self) {
        _saveDataPath = [saveDataPath copy];
        _saveDataExists = saveDataExists;
        _extdataPath = [extdataPath copy];
        _extdataExists = extdataExists;
        _modsPath = [modsPath copy];
        _modsExists = modsExists;
        _customTexturesPath = [customTexturesPath copy];
        _customTexturesExists = customTexturesExists;
        _shaderCacheDirectory = [shaderCacheDirectory copy];
        _shaderCacheBytes = shaderCacheBytes;
        _shaderCacheFileCount = shaderCacheFileCount;
    }
    return self;
}

@end

@implementation FujiPerGameOverrides

- (id)copyWithZone:(NSZone*)zone {
    FujiPerGameOverrides* copy = [[[self class] allocWithZone:zone] init];
    copy.graphicsAPI = _graphicsAPI;
    copy.resolutionFactor = _resolutionFactor;
    copy.enableMetalFXUpscaling = _enableMetalFXUpscaling;
    copy.enableMetalFXFrameInterpolation = _enableMetalFXFrameInterpolation;
    copy.anisotropicFiltering = _anisotropicFiltering;
    copy.metalAsyncShaderCompilation = _metalAsyncShaderCompilation;
    copy.vulkanAsyncShaderCompilation = _vulkanAsyncShaderCompilation;
    copy.useDiskShaderCache = _useDiskShaderCache;
    copy.useVSync = _useVSync;
    copy.layoutOption = _layoutOption;
    copy.swapScreen = _swapScreen;
    copy.isNew3DS = _isNew3DS;
    copy.regionValue = _regionValue;
    copy.useFrameLimit = _useFrameLimit;
    copy.frameLimitPercent = _frameLimitPercent;
    copy.useCustomTextures = _useCustomTextures;
    return copy;
}

- (BOOL)hasAnyOverride {
    return _graphicsAPI != nil || _resolutionFactor != nil || _enableMetalFXUpscaling != nil ||
           _enableMetalFXFrameInterpolation != nil ||
           _anisotropicFiltering != nil || _metalAsyncShaderCompilation != nil ||
           _vulkanAsyncShaderCompilation != nil || _useDiskShaderCache != nil ||
           _useVSync != nil || _layoutOption != nil || _swapScreen != nil || _isNew3DS != nil ||
           _regionValue != nil || _useFrameLimit != nil || _frameLimitPercent != nil ||
           _useCustomTextures != nil;
}

@end

@implementation FujiSettingsSnapshot

- (id)copyWithZone:(NSZone*)zone {
    FujiSettingsSnapshot* copy = [[[self class] allocWithZone:zone] init];
    copy.graphicsAPI = _graphicsAPI;
    copy.resolutionFactor = _resolutionFactor;
    copy.enableMetalFXUpscaling = _enableMetalFXUpscaling;
    copy.enableMetalFXFrameInterpolation = _enableMetalFXFrameInterpolation;
    copy.enableMetalEnhanced = _enableMetalEnhanced;
    copy.enhancedPreset = _enhancedPreset;
    copy.enhancedSSAOEnabled = _enhancedSSAOEnabled;
    copy.enhancedSSAOStrength = _enhancedSSAOStrength;
    copy.enhancedSSAORadius = _enhancedSSAORadius;
    copy.enhancedSunShadowsEnabled = _enhancedSunShadowsEnabled;
    copy.enhancedShadowMode = _enhancedShadowMode;
    copy.enhancedSunShadowStrength = _enhancedSunShadowStrength;
    copy.enhancedSunShadowLength = _enhancedSunShadowLength;
    copy.enhancedSunAzimuth = _enhancedSunAzimuth;
    copy.enhancedSunElevation = _enhancedSunElevation;
    copy.enhancedFov = _enhancedFov;
    copy.enhancedRelightEnabled = _enhancedRelightEnabled;
    copy.enhancedRelightStrength = _enhancedRelightStrength;
    copy.enhancedRimEnabled = _enhancedRimEnabled;
    copy.enhancedRimStrength = _enhancedRimStrength;
    copy.enhancedRimAngle = _enhancedRimAngle;
    copy.enhancedRimColorR = _enhancedRimColorR;
    copy.enhancedRimColorG = _enhancedRimColorG;
    copy.enhancedRimColorB = _enhancedRimColorB;
    copy.enhancedFogEnabled = _enhancedFogEnabled;
    copy.enhancedFogStart = _enhancedFogStart;
    copy.enhancedFogEnd = _enhancedFogEnd;
    copy.enhancedFogStrength = _enhancedFogStrength;
    copy.enhancedFogColorR = _enhancedFogColorR;
    copy.enhancedFogColorG = _enhancedFogColorG;
    copy.enhancedFogColorB = _enhancedFogColorB;
    copy.enhancedOutlineEnabled = _enhancedOutlineEnabled;
    copy.enhancedOutlineStrength = _enhancedOutlineStrength;
    copy.enhancedBloomEnabled = _enhancedBloomEnabled;
    copy.enhancedBloomStrength = _enhancedBloomStrength;
    copy.enhancedBloomThreshold = _enhancedBloomThreshold;
    copy.enhancedDoFEnabled = _enhancedDoFEnabled;
    copy.enhancedDoFStrength = _enhancedDoFStrength;
    copy.enhancedDoFFocus = _enhancedDoFFocus;
    copy.enhancedDoFRange = _enhancedDoFRange;
    copy.enhancedKuwaharaEnabled = _enhancedKuwaharaEnabled;
    copy.enhancedKuwaharaRadius = _enhancedKuwaharaRadius;
    copy.enhancedGradeStrength = _enhancedGradeStrength;
    copy.enhancedSplitEnabled = _enhancedSplitEnabled;
    copy.enhancedSplitPos = _enhancedSplitPos;
    copy.enhancedSubdivEnabled = _enhancedSubdivEnabled;
    copy.enhancedSubdivLevel = _enhancedSubdivLevel;
    copy.enhancedSubdivStrength = _enhancedSubdivStrength;
    copy.anisotropicFiltering = _anisotropicFiltering;
    copy.metalAsyncShaderCompilation = _metalAsyncShaderCompilation;
    copy.vulkanAsyncShaderCompilation = _vulkanAsyncShaderCompilation;
    copy.useDiskShaderCache = _useDiskShaderCache;
    copy.useVSync = _useVSync;
    copy.layoutOption = _layoutOption;
    copy.swapScreen = _swapScreen;
    copy.volume = _volume;
    copy.enableAudioStretching = _enableAudioStretching;
    copy.audioOutputBackend = _audioOutputBackend;
    copy.audioOutputDevice = _audioOutputDevice ? [_audioOutputDevice copy] : @"Auto";
    copy.isNew3DS = _isNew3DS;
    copy.regionValue = _regionValue;
    copy.initClock = _initClock;
    copy.initTime = _initTime;
    copy.initTimeOffset = _initTimeOffset;
    copy.useFrameLimit = _useFrameLimit;
    copy.frameLimitPercent = _frameLimitPercent;
    copy.preferGamepadInput = _preferGamepadInput;
    copy.enableControllerMotion = _enableControllerMotion;
    copy.enableDualSenseTouchpad = _enableDualSenseTouchpad;
    copy.enableControllerHaptics = _enableControllerHaptics;
    return copy;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _graphicsAPI = 0;
        _resolutionFactor = 0;
        _enableMetalFXUpscaling = NO;
        _enableMetalFXFrameInterpolation = NO;
        _enableMetalEnhanced = NO;
        _enhancedPreset = 2;
        _enhancedSSAOEnabled = YES;
        _enhancedSSAOStrength = 1.15f;
        _enhancedSSAORadius = 1.35f;
        _enhancedSunShadowsEnabled = YES;
        _enhancedShadowMode = 1;
        _enhancedSunShadowStrength = 0.65f;
        _enhancedSunShadowLength = 1.25f;
        _enhancedSunAzimuth = 215.0f;
        _enhancedSunElevation = 48.0f;
        _enhancedFov = 45.0f;
        _enhancedRelightEnabled = YES;
        _enhancedRelightStrength = 0.55f;
        _enhancedRimEnabled = YES;
        _enhancedRimStrength = 0.65f;
        _enhancedRimAngle = 130.0f;
        _enhancedRimColorR = 1.0f;
        _enhancedRimColorG = 0.94f;
        _enhancedRimColorB = 0.80f;
        _enhancedFogEnabled = YES;
        _enhancedFogStart = 0.14f;
        _enhancedFogEnd = 0.82f;
        _enhancedFogStrength = 0.16f;
        _enhancedFogColorR = 0.76f;
        _enhancedFogColorG = 0.85f;
        _enhancedFogColorB = 0.96f;
        _enhancedOutlineEnabled = NO;
        _enhancedOutlineStrength = 0.35f;
        _enhancedBloomEnabled = YES;
        _enhancedBloomStrength = 0.22f;
        _enhancedBloomThreshold = 0.84f;
        _enhancedDoFEnabled = YES;
        _enhancedDoFStrength = 0.35f;
        _enhancedDoFFocus = 0.08f;
        _enhancedDoFRange = 0.14f;
        _enhancedKuwaharaEnabled = NO;
        _enhancedKuwaharaRadius = 2.0f;
        _enhancedGradeStrength = 0.40f;
        _enhancedSplitEnabled = NO;
        _enhancedSplitPos = 0.50f;
        _enhancedSubdivEnabled = NO;
        _enhancedSubdivLevel = 2;
        _enhancedSubdivStrength = 0.70f;
        _anisotropicFiltering = static_cast<uint32_t>(Settings::AnisotropicFiltering::X16);
        _metalAsyncShaderCompilation = YES;
        _vulkanAsyncShaderCompilation = NO;
        _useDiskShaderCache = YES;
        _useVSync = YES;
        _layoutOption = static_cast<uint32_t>(Settings::LayoutOption::Default);
        _swapScreen = NO;
        _volume = 1.0f;
        _enableAudioStretching = NO;
        _audioOutputBackend = 0;
        _audioOutputDevice = @"Auto";
        _isNew3DS = YES;
        _regionValue = Settings::REGION_VALUE_AUTO_SELECT;
        _initClock = 0;
        _initTime = kDefaultInitTime;
        _initTimeOffset = 0;
        _useFrameLimit = YES;
        _frameLimitPercent = 100.0;
        _preferGamepadInput = YES;
        _enableControllerMotion = YES;
        _enableDualSenseTouchpad = YES;
        _enableControllerHaptics = YES;
    }
    return self;
}

@end

@interface FujiCountryEntry ()

- (instancetype)initWithCode:(uint8_t)code englishName:(NSString*)englishName;

@end

@implementation FujiCountryEntry

- (instancetype)initWithCode:(uint8_t)code englishName:(NSString*)englishName {
    self = [super init];
    if (self) {
        _code = code;
        _englishName = [englishName copy];
    }
    return self;
}

@end

@implementation FujiSystemProfile

- (id)copyWithZone:(NSZone*)zone {
    FujiSystemProfile* copy = [[[self class] allocWithZone:zone] init];
    copy.username = _username;
    copy.birthMonth = _birthMonth;
    copy.birthDay = _birthDay;
    copy.systemLanguage = _systemLanguage;
    copy.countryCode = _countryCode;
    copy.soundOutputMode = _soundOutputMode;
    copy.playCoins = _playCoins;
    return copy;
}

- (instancetype)init {
    self = [super init];
    if (self) {
        _username = @"AZAHAR";
        _birthMonth = 11;
        _birthDay = 7;
        _systemLanguage = static_cast<NSInteger>(Service::CFG::LANGUAGE_EN);
        _countryCode = 49;
        _soundOutputMode = static_cast<NSInteger>(Service::CFG::SOUND_STEREO);
        _playCoins = 42;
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

    const char* auto_script = std::getenv("AZAHAR_AUTO_SCRIPT");
    const bool force_keyboard = (auto_script != nullptr && auto_script[0] != '\0');
    if (!force_keyboard && _state->prefer_gamepad.load(std::memory_order_acquire)) {
        Settings::InputProfile gamepad_profile{};
        const bool use_motion = _state->enable_controller_motion.load(std::memory_order_acquire);
        const bool use_touchpad = _state->enable_dualsense_touchpad.load(std::memory_order_acquire);
        if (FujiGameController::TryBuildInputProfile(_state->gamepad_overrides, use_motion,
                                                     use_touchpad, gamepad_profile) ||
            TryBuildSDLGamepadProfile(_state->gamepad_overrides, gamepad_profile)) {
            Settings::values.input_profiles.push_back(gamepad_profile);
            active = std::move(gamepad_profile);
        }
    }

    Settings::values.current_input_profile = std::move(active);
    Settings::values.current_input_profile_index = 0;

    SyncControllerMotionState(*_state);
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

#ifdef HAVE_COREAUDIO
static OSStatus GlobalAudioTopologyListener(AudioObjectID /*object_id*/,
                                            UInt32 /*num_addresses*/,
                                            const AudioObjectPropertyAddress* /*addresses*/,
                                            void* /*client_data*/) {
    dispatch_async(dispatch_get_main_queue(), ^{
        [[NSNotificationCenter defaultCenter]
            postNotificationName:FujiAudioDevicesDidChangeNotification
                          object:nil];
    });
    return noErr;
}
#endif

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
    {
        std::lock_guard lock{_state->settings_mutex};
        _state->global_snapshot = [loaded copy];
        _state->active_game_title_id.store(0, std::memory_order_release);
        _state->active_game_overrides = nil;
    }
    ApplySnapshotValuesToCore(loaded, *_state, true, false);
    LoadControlBindingsFromDefaults(*_state);

    InputCommon::Init();
    FujiGameController::SetHapticsEnabled(
        _state->enable_controller_haptics.load(std::memory_order_acquire));
    __weak FujiCoreController* weak_self = self;
    FujiGameController::Initialize(^{
        FujiCoreController* strong_self = weak_self;
        if (!strong_self) {
            return;
        }
        if (strong_self->_state->initialized.load(std::memory_order_acquire)) {
            [strong_self applyInputProfileLocked];
        }
    });
    [self applyInputProfileLocked];

    auto& system = Core::System::GetInstance();
    system.RegisterImageInterface(std::make_shared<Frontend::ImageInterface>());
    Frontend::RegisterDefaultApplets(system);
    system.RegisterSoftwareKeyboard(
        std::make_shared<FujiInternal::FujiSoftwareKeyboard>(_state->applet_coordinator));
    system.RegisterMiiSelector(
        std::make_shared<FujiInternal::FujiMiiSelector>(_state->applet_coordinator));
    system.RegisterMicPermissionCheck(&AppleAuthorization::CheckAuthorizationForMicrophone);
#ifdef HAVE_COREAUDIO
    if (!_state->audio_listeners_installed) {
        AudioObjectPropertyAddress devices_addr = {
            .mSelector = kAudioHardwarePropertyDevices,
            .mScope = kAudioObjectPropertyScopeGlobal,
            .mElement = kAudioObjectPropertyElementMain,
        };
        AudioObjectPropertyAddress default_addr = {
            .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
            .mScope = kAudioObjectPropertyScopeGlobal,
            .mElement = kAudioObjectPropertyElementMain,
        };
        AudioObjectAddPropertyListener(kAudioObjectSystemObject, &devices_addr,
                                       &GlobalAudioTopologyListener, nullptr);
        AudioObjectAddPropertyListener(kAudioObjectSystemObject, &default_addr,
                                       &GlobalAudioTopologyListener, nullptr);
        _state->audio_listeners_installed = true;
    }
#endif
}

- (void)setUILanguageCode:(NSString*)languageCode {
    const char* utf8 = languageCode ? [languageCode UTF8String] : "";
    const bool is_german =
        utf8 && (utf8[0] == 'd' || utf8[0] == 'D') && (utf8[1] == 'e' || utf8[1] == 'E');
    _state->ui_language_german.store(is_german, std::memory_order_release);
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
                    completion:(void (^)(BOOL success, NSError* _Nullable error))completion {
    void (^completion_copy)(BOOL, NSError*) = [completion copy];
    auto finish_on_main = [completion_copy](BOOL success, NSError* error_obj) {
        if (!completion_copy) {
            return;
        }
        dispatch_async(dispatch_get_main_queue(), ^{
            completion_copy(success, error_obj);
        });
    };

    if (!url || !_state->emulation_busy.load(std::memory_order_acquire)) {
        finish_on_main(NO, MakeScreenshotError(FujiScreenshotErrorCodeNoRunningGame, nil));
        return;
    }

    if (_state->paused.load(std::memory_order_acquire)) {
        finish_on_main(NO, MakeScreenshotError(FujiScreenshotErrorCodePaused, nil));
        return;
    }

    auto& system = Core::System::GetInstance();
    if (!system.IsPoweredOn()) {
        finish_on_main(NO, MakeScreenshotError(FujiScreenshotErrorCodeNotReady, nil));
        return;
    }

    if (Settings::GetWorkingGraphicsAPI() == Settings::GraphicsAPI::Software) {
        finish_on_main(
            NO, MakeScreenshotError(FujiScreenshotErrorCodeUnsupportedInSoftwareRenderer, nil));
        return;
    }

    auto& renderer = system.GPU().Renderer();
    if (renderer.IsScreenshotPending()) {
        finish_on_main(NO, MakeScreenshotError(FujiScreenshotErrorCodeAlreadyInProgress, nil));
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
                            NSError* err_obj =
                                MakeScreenshotError(FujiScreenshotErrorCodeBitmapBufferFailed, nil);
                            dispatch_async(dispatch_get_main_queue(), ^{
                                completion_copy(NO, err_obj);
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
                    NSError* result_error =
                        wrote ? nil
                              : MakeScreenshotError(FujiScreenshotErrorCodeWriteFailed,
                                                    write_error.localizedDescription);
                    if (completion_copy) {
                        dispatch_async(dispatch_get_main_queue(), ^{
                            completion_copy(wrote, result_error);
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
            const bool is_german = _state->ui_language_german.load(std::memory_order_acquire);
            *error = [NSError
                errorWithDomain:@"io.github.azahar-fuji.core"
                           code:1
                       userInfo:@{
                           NSLocalizedDescriptionKey :
                               (is_german ? @"Leerer ROM-Pfad." : @"Empty ROM path.")
                       }];
        }
        return NO;
    }

    u64 launch_program_id = 0;
    if (auto loader = Loader::GetLoader(path_str)) {
        if (loader->ReadProgramId(launch_program_id) != Loader::ResultStatus::Success) {
            launch_program_id = 0;
        }
    }

    FujiPerGameOverrides* launch_overrides =
        launch_program_id != 0 ? LoadPerGameOverridesFromDefaults(launch_program_id) : nil;
    if (launch_overrides && !launch_overrides.hasAnyOverride) {
        launch_overrides = nil;
    }

    bool use_custom_textures = false;
    FujiSettingsSnapshot* effective_snapshot = nil;
    {
        std::lock_guard lock{_state->settings_mutex};
        if (!_state->global_snapshot) {
            _state->global_snapshot = LoadSnapshotFromDefaults();
        }
        _state->active_game_title_id.store(launch_program_id, std::memory_order_release);
        _state->active_game_overrides = launch_overrides ? [launch_overrides copy] : nil;
        effective_snapshot = ResolveEffectiveSnapshot(
            _state->global_snapshot, _state->active_game_overrides, use_custom_textures);
    }

    Settings::RestoreGlobalState(false);
    ApplySnapshotValuesToCore(effective_snapshot, *_state, true, use_custom_textures);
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
        RestoreGlobalSettingsAfterGame(*_state);
        if (error) {
            const bool is_german = _state->ui_language_german.load(std::memory_order_acquire);
            NSString* msg =
                DescribeLoadFailure(load_result, path_str, system.GetStatusDetails(), is_german);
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
    SyncControllerMotionState(*_state);

    FujiBridgeState* state_ptr = _state.get();
    _state->emu_thread = std::thread([state_ptr]() {
        Common::SetCurrentThreadName("EmuThread");
#ifdef __APPLE__
        // The emulation loop must always outrank Metal shader worker threads so P-cores stay
        // available for emulation and audio during big shader-compile waves.
        pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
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

            Core::System::ResultStatus run_result = Core::System::ResultStatus::Success;
            @autoreleasepool {
                run_result = sys.RunLoop();
            }
            if (run_result == Core::System::ResultStatus::ShutdownRequested) {
                break;
            }
            if (run_result != Core::System::ResultStatus::Success) {
                const bool is_german =
                    state_ptr->ui_language_german.load(std::memory_order_acquire);
                if (run_result == Core::System::ResultStatus::ErrorSavestateBuildMismatch) {
                    const std::string saved_build = sys.GetStatusDetails();
                    if (is_german) {
                        stop_error_message =
                            saved_build.empty()
                                ? "Dieser Spielstand stammt von einer anderen Azahar-Fuji-Version "
                                  "und kann nicht geladen werden. Bitte speichere ihn in dieser "
                                  "Version neu."
                                : fmt::format("Dieser Spielstand stammt von Version „{}“ und ist "
                                              "nicht mit diesem Build kompatibel. Bitte speichere "
                                              "ihn in dieser Version neu.",
                                              saved_build);
                    } else {
                        stop_error_message =
                            saved_build.empty()
                                ? "This save state was created with a different Azahar Fuji "
                                  "version and cannot be loaded. Please re-save it in this version."
                                : fmt::format("This save state was created with version \"{}\" and "
                                              "is incompatible with this build. Please re-save it "
                                              "in this version.",
                                              saved_build);
                    }
                } else {
                    stop_error_message = sys.GetStatusDetails();
                    if (stop_error_message.empty()) {
                        stop_error_message =
                            is_german
                                ? fmt::format("Die Emulation wurde unerwartet beendet (Status {})",
                                              static_cast<u32>(run_result))
                                : fmt::format("Emulation stopped unexpectedly (status {})",
                                              static_cast<u32>(run_result));
                    }
                }
                break;
            }
        }

        scope.reset();
        sys.Shutdown();
        sys.EjectCartridge();
        RestoreGlobalSettingsAfterGame(*state_ptr);

        const bool host_stopped = state_ptr->stop_initiated_by_host.load(std::memory_order_acquire);
        state_ptr->emulation_busy.store(false, std::memory_order_release);
        FujiGameController::SetMotionSensorsActive(false);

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
    SyncControllerMotionState(*_state);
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

    RestoreGlobalSettingsAfterGame(*_state);

    _state->emulation_busy.store(false, std::memory_order_release);
    FujiGameController::SetMotionSensorsActive(false);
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
#ifdef HAVE_COREAUDIO
        if (_state->audio_listeners_installed) {
            AudioObjectPropertyAddress devices_addr = {
                .mSelector = kAudioHardwarePropertyDevices,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            AudioObjectPropertyAddress default_addr = {
                .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &devices_addr,
                                              &GlobalAudioTopologyListener, nullptr);
            AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &default_addr,
                                              &GlobalAudioTopologyListener, nullptr);
            _state->audio_listeners_installed = false;
        }
#endif
        FujiGameController::Shutdown();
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
    const double real_fps = Core::PerfStats::real_game_fps.load(std::memory_order_relaxed);
    const double disp_fps = Core::PerfStats::displayed_fps.load(std::memory_order_relaxed);
    const bool fi_on = Core::PerfStats::frame_interpolation_active.load(std::memory_order_relaxed);
    const double effective_fps = real_fps > 0.1 ? real_fps : stats.game_fps;
    _state->cached_fps.store(effective_fps, std::memory_order_relaxed);
    _state->cached_displayed_fps.store(disp_fps > 0.1 ? disp_fps : effective_fps,
                                       std::memory_order_relaxed);
    _state->cached_fi_active.store(fi_on, std::memory_order_relaxed);
    _state->cached_speed.store(stats.emulation_speed * 100.0, std::memory_order_relaxed);
}

- (double)currentDisplayedFPS {
    return _state->cached_displayed_fps.load(std::memory_order_relaxed);
}

- (BOOL)isFrameInterpolationActive {
    return _state->cached_fi_active.load(std::memory_order_relaxed) ? YES : NO;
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
    return (FujiGameController::HasConnectedController() || HasSDLGamepadConnected()) ? YES : NO;
}

- (nullable NSString*)connectedGamepadName {
    const auto gc_status = FujiGameController::GetStatus();
    if (gc_status.connected) {
        NSString* name = [NSString stringWithUTF8String:gc_status.name.c_str()];
        return name.length > 0 ? name : @"Game Controller";
    }
    return ConnectedSDLGamepadName();
}

- (BOOL)connectedGamepadIsNative {
    return FujiGameController::HasConnectedController() ? YES : NO;
}

- (float)connectedGamepadBatteryLevel {
    return FujiGameController::GetStatus().battery_level;
}

- (NSInteger)connectedGamepadBatteryState {
    return static_cast<NSInteger>(FujiGameController::GetStatus().battery_state);
}

- (BOOL)connectedGamepadSupportsMotion {
    return FujiGameController::GetStatus().has_motion ? YES : NO;
}

- (BOOL)connectedGamepadSupportsTouchpad {
    return FujiGameController::GetStatus().has_touchpad ? YES : NO;
}

- (BOOL)connectedGamepadSupportsHaptics {
    return FujiGameController::GetStatus().has_haptics ? YES : NO;
}

- (void)testConnectedGamepadHaptics {
    FujiGameController::PlayHapticPulse(0.75f, 0.55f, 0.14f);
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
    const bool use_motion = _state->enable_controller_motion.load(std::memory_order_acquire);
    const bool use_touchpad = _state->enable_dualsense_touchpad.load(std::memory_order_acquire);
    const bool using_gc = FujiGameController::TryBuildInputProfile(
        _state->gamepad_overrides, use_motion, use_touchpad, gamepad_profile);
    const bool has_gamepad_profile =
        using_gc || TryBuildSDLGamepadProfile(_state->gamepad_overrides, gamepad_profile);

    auto format_button = [](const Common::ParamPackage& pkg) -> std::string {
        if (pkg.Get("engine", "") == "gc") {
            return FujiGameController::ButtonToText(pkg);
        }
        return InputCommon::ButtonToText(pkg);
    };
    auto format_analog = [](const Common::ParamPackage& pkg, const std::string& dir) -> std::string {
        const std::string engine = pkg.Get("engine", "");
        if (engine == "gc") {
            return FujiGameController::AnalogToText(pkg, dir);
        }
        if (engine == "analog_from_button") {
            const Common::ParamPackage dir_pkg(pkg.Get(dir, ""));
            if (dir_pkg.Get("engine", "") == "gc") {
                return FujiGameController::ButtonToText(dir_pkg);
            }
        }
        return InputCommon::AnalogToText(pkg, dir);
    };

    NSMutableArray<FujiControlBinding*>* result =
        [[NSMutableArray alloc] initWithCapacity:kControlDescriptors.size()];

    for (const auto& desc : kControlDescriptors) {
        const uint16_t key_code =
            LookupKeyCode(_state->key_bindings, desc.control_id, desc.default_key_code);
        const std::string key_label = MacKeyCodeToDisplayString(key_code);

        std::string gp_raw;
        if (has_gamepad_profile) {
            if (desc.native_button < Settings::NativeButton::NumButtons) {
                gp_raw = format_button(
                    Common::ParamPackage{gamepad_profile.buttons[desc.native_button]});
            } else if (desc.analog_dir != nullptr) {
                gp_raw = format_analog(
                    Common::ParamPackage{
                        gamepad_profile.analogs[Settings::NativeAnalog::CirclePad]},
                    desc.analog_dir);
            }
        } else if (const auto it = _state->gamepad_overrides.find(desc.control_id);
                   it != _state->gamepad_overrides.end() && !it->second.empty()) {
            gp_raw = format_button(Common::ParamPackage{it->second});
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
    if (FujiGameController::HasConnectedController()) {
        _state->active_capture_uses_gc = true;
        FujiGameController::BeginInputCapture();
        return;
    }
    _state->active_capture_uses_gc = false;
    _state->active_pollers =
        InputCommon::Polling::GetPollers(InputCommon::Polling::DeviceType::Button);
    for (auto& poller : _state->active_pollers) {
        poller->Start();
    }
}

- (BOOL)pollGamepadCaptureForControlID:(NSString*)controlID {
    const char* utf8 = [controlID UTF8String];
    if (!utf8 || !FindControlDescriptor(utf8)) {
        return NO;
    }

    if (_state->active_capture_uses_gc) {
        Common::ParamPackage param = FujiGameController::PollInputCapture();
        if (!param.Has("engine") || !param.Has("down")) {
            return NO;
        }
        param.Erase("down");
        const std::string serialized = param.Serialize();
        const std::string cid_str(utf8);
        _state->gamepad_overrides[cid_str] = serialized;
        PersistGamepadOverrideToDefaults(cid_str, serialized);
        [self cancelGamepadInputCapture];
        FujiGameController::PlayConfirmationHaptic();
        [self applyInputProfileLocked];
        return YES;
    }

    if (_state->active_pollers.empty()) {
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
    if (_state->active_capture_uses_gc) {
        FujiGameController::CancelInputCapture();
        _state->active_capture_uses_gc = false;
    }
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

- (NSArray<NSString*>*)availableAudioOutputDevices {
    const uint32_t backend = _state->audio_output_backend.load(std::memory_order_acquire);
    AudioCore::SinkType sink_type = AudioCore::SinkType::Auto;
#ifdef HAVE_CUBEB
    if (backend == 1) {
        sink_type = AudioCore::SinkType::Cubeb;
    }
#endif
    const auto devices = AudioCore::GetSinkDetails(sink_type).list_devices();
    NSMutableArray<NSString*>* result = [[NSMutableArray alloc] initWithCapacity:devices.size()];
    for (const auto& dev : devices) {
        if (dev.empty()) {
            continue;
        }
        NSString* ns_dev = [NSString stringWithUTF8String:dev.c_str()];
        if (ns_dev && ![result containsObject:ns_dev]) {
            [result addObject:ns_dev];
        }
    }
    return [result copy];
}

- (NSString*)activeAudioBackendDisplayName {
    const uint32_t backend = _state->audio_output_backend.load(std::memory_order_acquire);
    AudioCore::SinkType sink_type = AudioCore::SinkType::Auto;
#ifdef HAVE_CUBEB
    if (backend == 1) {
        sink_type = AudioCore::SinkType::Cubeb;
    }
#endif
    const std::string_view name = AudioCore::GetSinkDetails(sink_type).name;
    return [NSString stringWithUTF8String:std::string(name).c_str()] ?: @"Auto";
}

- (NSString*)activeAudioDeviceSummary {
#ifdef HAVE_COREAUDIO
    const std::string configured = Settings::values.output_device.GetValue();
    const auto [name, rate] = AudioCore::GetCoreAudioDeviceInfo(configured);
    if (!name.empty()) {
        if (rate > 0.0) {
            return [NSString stringWithFormat:@"%s · %.1f kHz", name.c_str(), rate / 1000.0];
        }
        return [NSString stringWithUTF8String:name.c_str()] ?: @"Auto";
    }
#endif
    return @"Auto";
}

- (FujiSettingsSnapshot*)currentSettingsSnapshot {
    [self initializeCore];
    std::lock_guard lock{_state->settings_mutex};
    if (_state->global_snapshot) {
        return [_state->global_snapshot copy];
    }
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
    const bool old_motion = _state->enable_controller_motion.load(std::memory_order_acquire);
    const bool new_motion = snapshot.enableControllerMotion ? true : false;
    const bool old_touchpad = _state->enable_dualsense_touchpad.load(std::memory_order_acquire);
    const bool new_touchpad = snapshot.enableDualSenseTouchpad ? true : false;
    const bool input_changed = (old_prefer_gamepad != new_prefer_gamepad) ||
                               (old_motion != new_motion) || (old_touchpad != new_touchpad);

    bool use_custom_textures = false;
    FujiSettingsSnapshot* effective_snapshot = nil;
    {
        std::lock_guard lock{_state->settings_mutex};
        if (!_state->global_snapshot) {
            _state->global_snapshot = LoadSnapshotFromDefaults();
        }
        const uint32_t preserved_api = _state->global_snapshot.graphicsAPI;
        const NSInteger preserved_init_clock = _state->global_snapshot.initClock;
        const uint64_t preserved_init_time = _state->global_snapshot.initTime;
        const int64_t preserved_init_time_offset = _state->global_snapshot.initTimeOffset;
        _state->global_snapshot = [snapshot copy];
        if (!allow_api_change) {
            _state->global_snapshot.graphicsAPI = preserved_api;
            _state->global_snapshot.initClock = preserved_init_clock;
            _state->global_snapshot.initTime = preserved_init_time;
            _state->global_snapshot.initTimeOffset = preserved_init_time_offset;
        }
        PersistSnapshotToDefaults(_state->global_snapshot, allow_api_change);

        if (is_running && _state->active_game_overrides != nil) {
            effective_snapshot = ResolveEffectiveSnapshot(
                _state->global_snapshot, _state->active_game_overrides, use_custom_textures);
        } else {
            effective_snapshot = [_state->global_snapshot copy];
            use_custom_textures = false;
        }
    }

    const uint32_t new_api = SanitizeGraphicsAPI(effective_snapshot.graphicsAPI);
    const uint32_t old_api = SnapshotFromGraphicsAPI(Settings::values.graphics_api.GetValue(true));
    const uint32_t new_res = SanitizeResolutionFactor(effective_snapshot.resolutionFactor);
    const bool new_metalfx = effective_snapshot.enableMetalFXUpscaling ? true : false;
    const bool new_metalfx_fi = effective_snapshot.enableMetalFXFrameInterpolation ? true : false;
    const bool new_enhanced = effective_snapshot.enableMetalEnhanced ? true : false;
    const uint32_t new_af = SanitizeAnisotropicFiltering(effective_snapshot.anisotropicFiltering);
    const bool new_metal_async = effective_snapshot.metalAsyncShaderCompilation ? true : false;
    const bool new_vulkan_async = effective_snapshot.vulkanAsyncShaderCompilation ? true : false;
    const bool new_disk_cache = effective_snapshot.useDiskShaderCache ? true : false;
    const bool new_vsync = effective_snapshot.useVSync ? true : false;
    const uint32_t new_layout = SanitizeLayoutOption(effective_snapshot.layoutOption);
    const bool new_swap = effective_snapshot.swapScreen ? true : false;
    const bool new_stretch = effective_snapshot.enableAudioStretching ? true : false;
    const uint32_t new_audio_backend = effective_snapshot.audioOutputBackend == 1 ? 1u : 0u;
    AudioCore::SinkType new_sink_type = AudioCore::SinkType::Auto;
#ifdef HAVE_CUBEB
    if (new_audio_backend == 1) {
        new_sink_type = AudioCore::SinkType::Cubeb;
    }
#endif
    const std::string new_audio_device =
        effective_snapshot.audioOutputDevice.length > 0
            ? std::string([effective_snapshot.audioOutputDevice UTF8String])
            : std::string("Auto");
    const bool audio_sink_changed =
        Settings::values.output_type.GetValue() != new_sink_type ||
        Settings::values.output_device.GetValue() != new_audio_device;
    const bool new_n3ds = effective_snapshot.isNew3DS ? true : false;
    const int32_t new_region = SanitizeRegionValue(effective_snapshot.regionValue);
    const NSInteger new_init_clock = SanitizeInitClock(effective_snapshot.initClock);
    const NSInteger old_init_clock =
        Settings::values.init_clock.GetValue() == Settings::InitClock::FixedTime ? 1 : 0;
    const uint64_t new_init_time = effective_snapshot.initTime;
    const int64_t new_init_time_offset = SanitizeInitTimeOffset(effective_snapshot.initTimeOffset);

    const bool layout_changed =
        static_cast<uint32_t>(Settings::values.layout_option.GetValue(true)) != new_layout ||
        Settings::values.swap_screen.GetValue(true) != new_swap;

    const bool discrete_settings_changed =
        (allow_api_change &&
         (old_api != new_api || old_init_clock != new_init_clock ||
          Settings::values.init_time.GetValue() != new_init_time ||
          Settings::values.init_time_offset.GetValue() != new_init_time_offset)) ||
        Settings::values.resolution_factor.GetValue(true) != new_res ||
        Settings::values.enable_metalfx_upscaling.GetValue(true) != new_metalfx ||
        Settings::values.enable_metalfx_frame_interpolation.GetValue(true) != new_metalfx_fi ||
        Settings::values.enable_metal_enhanced.GetValue(true) != new_enhanced ||
        static_cast<uint32_t>(Settings::values.metal_anisotropic_filtering.GetValue(true)) !=
            new_af ||
        Settings::values.metal_async_shader_compilation.GetValue(true) != new_metal_async ||
        Settings::values.async_shader_compilation.GetValue(true) != new_vulkan_async ||
        Settings::values.use_disk_shader_cache.GetValue(true) != new_disk_cache ||
        Settings::values.use_vsync.GetValue(true) != new_vsync ||
        layout_changed ||
        Settings::values.enable_audio_stretching.GetValue(true) != new_stretch ||
        audio_sink_changed ||
        Settings::values.is_new_3ds.GetValue(true) != new_n3ds ||
        Settings::values.region_value.GetValue(true) != new_region;

    ApplySnapshotValuesToCore(effective_snapshot, *_state, allow_api_change, use_custom_textures);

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
        std::lock_guard lock{_state->settings_mutex};
        if (_state->global_snapshot) {
            defaults.graphicsAPI = _state->global_snapshot.graphicsAPI;
            defaults.initClock = _state->global_snapshot.initClock;
            defaults.initTime = _state->global_snapshot.initTime;
            defaults.initTimeOffset = _state->global_snapshot.initTimeOffset;
        }
    }
    [self applySettingsSnapshot:defaults];
    return [self currentSettingsSnapshot];
}

- (NSArray<FujiCountryEntry*>*)availableCountries {
    NSMutableArray<FujiCountryEntry*>* countries = [NSMutableArray array];
    for (size_t i = 0; i < kCountryNames.size(); ++i) {
        const char* raw_name = kCountryNames[i];
        if (!raw_name || raw_name[0] == '\0') {
            continue;
        }
        NSString* name = [NSString stringWithUTF8String:raw_name];
        if (name && name.length > 0) {
            [countries addObject:[[FujiCountryEntry alloc] initWithCode:static_cast<uint8_t>(i)
                                                            englishName:name]];
        }
    }
    [countries sortUsingComparator:^NSComparisonResult(FujiCountryEntry* a, FujiCountryEntry* b) {
        return [a.englishName caseInsensitiveCompare:b.englishName];
    }];
    return [countries copy];
}

- (BOOL)isCountryCode:(NSInteger)countryCode validForRegion:(NSInteger)regionValue {
    if (regionValue < 0) {
        return YES;
    }
    if (!IsValidCountryCode(countryCode) || regionValue > 6) {
        return NO;
    }
    return Service::CFG::Module::IsValidRegionCountry(static_cast<u32>(regionValue),
                                                      static_cast<u8>(countryCode))
               ? YES
               : NO;
}

- (FujiSystemProfile*)currentSystemProfile {
    [self initializeCore];

    std::lock_guard lock{_state->settings_mutex};
    auto& system = Core::System::GetInstance();
    const bool is_running =
        _state->emulation_busy.load(std::memory_order_acquire) || system.IsPoweredOn();
    if (is_running) {
        if (_state->cached_system_profile) {
            return [_state->cached_system_profile copy];
        }
        return [[FujiSystemProfile alloc] init];
    }

    auto cfg = Service::CFG::GetModule(system);
    FujiSystemProfile* profile = [[FujiSystemProfile alloc] init];

    const std::string username_utf8 = Common::UTF16ToUTF8(cfg->GetUsername());
    profile.username =
        username_utf8.empty() ? @"AZAHAR" : ToNSStringOrEmpty(username_utf8);

    const auto [raw_month, raw_day] = cfg->GetBirthday();
    const NSInteger month = std::clamp<NSInteger>(static_cast<NSInteger>(raw_month), 1, 12);
    const NSInteger max_day = static_cast<NSInteger>(kDaysInMonth[static_cast<size_t>(month - 1)]);
    const NSInteger day = std::clamp<NSInteger>(static_cast<NSInteger>(raw_day), 1, max_day);
    profile.birthMonth = month;
    profile.birthDay = day;

    profile.systemLanguage =
        std::clamp<NSInteger>(static_cast<NSInteger>(cfg->GetSystemLanguage()), 0, 11);

    const NSInteger raw_country = static_cast<NSInteger>(cfg->GetCountryCode());
    profile.countryCode = IsValidCountryCode(raw_country) ? raw_country : 49;

    profile.soundOutputMode =
        std::clamp<NSInteger>(static_cast<NSInteger>(cfg->GetSoundOutputMode()), 0, 2);

    profile.playCoins =
        std::clamp<NSInteger>(static_cast<NSInteger>(Service::PTM::Module::GetPlayCoins()), 0, 300);

    _state->cached_system_profile = [profile copy];
    return profile;
}

- (BOOL)applySystemProfile:(FujiSystemProfile*)profile error:(NSError* _Nullable* _Nullable)error {
    if (!profile) {
        if (error) {
            *error = [NSError errorWithDomain:@"io.github.azahar-fuji.core"
                                         code:1
                                     userInfo:@{
                                         NSLocalizedDescriptionKey : @"Missing system profile."
                                     }];
        }
        return NO;
    }

    [self initializeCore];

    std::lock_guard lock{_state->settings_mutex};
    auto& system = Core::System::GetInstance();
    const bool is_running =
        _state->emulation_busy.load(std::memory_order_acquire) || system.IsPoweredOn();
    if (is_running) {
        if (error) {
            *error = [NSError errorWithDomain:@"io.github.azahar-fuji.core"
                                         code:2
                                     userInfo:@{
                                         NSLocalizedDescriptionKey :
                                             @"System profile cannot be modified while a game is running."
                                     }];
        }
        return NO;
    }

    auto cfg = Service::CFG::GetModule(system);

    const std::u16string new_username = ClampAndSanitizeUsernameUTF16(profile.username);
    const u8 new_month =
        static_cast<u8>(std::clamp<NSInteger>(profile.birthMonth, 1, 12));
    const u8 max_day = kDaysInMonth[new_month - 1];
    const u8 new_day =
        static_cast<u8>(std::clamp<NSInteger>(profile.birthDay, 1, static_cast<NSInteger>(max_day)));
    const auto new_language =
        static_cast<Service::CFG::SystemLanguage>(std::clamp<NSInteger>(profile.systemLanguage, 0, 11));
    const auto new_sound_mode =
        static_cast<Service::CFG::SoundOutputMode>(std::clamp<NSInteger>(profile.soundOutputMode, 0, 2));

    const u8 existing_country = cfg->GetCountryCode();
    u8 new_country = IsValidCountryCode(existing_country) ? existing_country : 49;
    if (IsValidCountryCode(profile.countryCode)) {
        new_country = static_cast<u8>(profile.countryCode);
    }

    const u16 new_play_coins =
        static_cast<u16>(std::clamp<NSInteger>(profile.playCoins, 0, 300));

    bool cfg_modified = false;
    if (cfg->GetUsername() != new_username) {
        cfg->SetUsername(new_username);
        cfg_modified = true;
    }
    const auto [old_month, old_day] = cfg->GetBirthday();
    if (old_month != new_month || old_day != new_day) {
        cfg->SetBirthday(new_month, new_day);
        cfg_modified = true;
    }
    if (cfg->GetSystemLanguage() != new_language) {
        cfg->SetSystemLanguage(new_language);
        cfg_modified = true;
    }
    if (cfg->GetCountryCode() != new_country) {
        cfg->SetCountryCode(new_country);
        cfg_modified = true;
    }
    if (cfg->GetSoundOutputMode() != new_sound_mode) {
        cfg->SetSoundOutputMode(new_sound_mode);
        cfg_modified = true;
    }

    if (cfg_modified) {
        const Result save_res = cfg->UpdateConfigNANDSavegame();
        if (save_res.IsError()) {
            if (error) {
                *error = [NSError errorWithDomain:@"io.github.azahar-fuji.core"
                                             code:static_cast<NSInteger>(save_res.raw)
                                         userInfo:@{
                                             NSLocalizedDescriptionKey :
                                                 @"Failed to write 3DS NAND config savegame."
                                         }];
            }
            return NO;
        }
    }

    if (Service::PTM::Module::GetPlayCoins() != new_play_coins) {
        Service::PTM::Module::SetPlayCoins(new_play_coins);
    }

    FujiSystemProfile* applied = [[FujiSystemProfile alloc] init];
    applied.username = ToNSStringOrEmpty(Common::UTF16ToUTF8(new_username));
    applied.birthMonth = static_cast<NSInteger>(new_month);
    applied.birthDay = static_cast<NSInteger>(new_day);
    applied.systemLanguage = static_cast<NSInteger>(new_language);
    applied.countryCode = static_cast<NSInteger>(new_country);
    applied.soundOutputMode = static_cast<NSInteger>(new_sound_mode);
    applied.playCoins = static_cast<NSInteger>(new_play_coins);
    _state->cached_system_profile = applied;

    return YES;
}

- (nullable NSString*)defaultUserDirectoryPath {
    [self initializeCore];
    const std::string path = FileUtil::GetUserPath(FileUtil::UserPath::UserDir);
    return path.empty() ? nil : [NSString stringWithUTF8String:path.c_str()];
}

- (FujiGamePathsInfo*)pathsInfoForTitleID:(uint64_t)titleID extdataID:(uint64_t)extdataID {
    [self initializeCore];

    const std::string sdmc_dir = FileUtil::GetUserPath(FileUtil::UserPath::SDMCDir);
    const std::string load_dir = FileUtil::GetUserPath(FileUtil::UserPath::LoadDir);

    const std::string save_path =
        titleID != 0 ? FileSys::ArchiveSource_SDSaveData::GetSaveDataPathFor(sdmc_dir, titleID)
                     : std::string{};
    const bool save_exists = DirectoryExistsAtPath(save_path);

    const std::string extdata_path =
        extdataID != 0 ? FileSys::GetExtDataPathFromId(sdmc_dir, extdataID) : std::string{};
    const bool extdata_exists = DirectoryExistsAtPath(extdata_path);

    const std::string mods_path =
        titleID != 0 ? fmt::format("{}mods/{:016X}/", load_dir, ComputeModID(titleID))
                     : std::string{};
    const bool mods_exists = DirectoryExistsAtPath(mods_path);

    const std::string textures_path =
        titleID != 0 ? fmt::format("{}textures/{:016X}/", load_dir, titleID) : std::string{};
    const bool textures_exists = DirectoryExistsAtPath(textures_path);

    std::filesystem::path cache_dir;
    const std::vector<std::filesystem::path> cache_files =
        CollectMetalShaderCacheFiles(titleID, cache_dir);
    uint64_t cache_bytes = 0;
    for (const auto& f : cache_files) {
        std::error_code ec;
        const auto sz = std::filesystem::file_size(f, ec);
        if (!ec) {
            cache_bytes += static_cast<uint64_t>(sz);
        }
    }

    return [[FujiGamePathsInfo alloc]
        initWithSaveDataPath:ToNSStringOrEmpty(save_path)
              saveDataExists:save_exists ? YES : NO
                 extdataPath:ToNSStringOrEmpty(extdata_path)
               extdataExists:extdata_exists ? YES : NO
                    modsPath:ToNSStringOrEmpty(mods_path)
                  modsExists:mods_exists ? YES : NO
          customTexturesPath:ToNSStringOrEmpty(textures_path)
        customTexturesExists:textures_exists ? YES : NO
        shaderCacheDirectory:ToNSStringOrEmpty(cache_dir.string())
            shaderCacheBytes:cache_bytes
        shaderCacheFileCount:static_cast<NSUInteger>(cache_files.size())];
}

- (BOOL)ensureAndRevealDirectoryAtPath:(NSString*)path createIfMissing:(BOOL)createIfMissing {
    if (!path || path.length == 0) {
        return NO;
    }
    NSFileManager* fm = [NSFileManager defaultManager];
    if (createIfMissing) {
        NSError* dir_error = nil;
        if (![fm createDirectoryAtPath:path
                withIntermediateDirectories:YES
                                 attributes:nil
                                      error:&dir_error]) {
            return NO;
        }
    }
    BOOL is_dir = NO;
    if (![fm fileExistsAtPath:path isDirectory:&is_dir] || !is_dir) {
        return NO;
    }
    if ([[NSWorkspace sharedWorkspace] selectFile:nil inFileViewerRootedAtPath:path]) {
        return YES;
    }
    return [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:path isDirectory:YES]];
}

- (NSUInteger)clearMetalShaderCacheForTitleID:(uint64_t)titleID {
    [self initializeCore];
    if (titleID == 0) {
        return 0;
    }
    if (_state->emulation_busy.load(std::memory_order_acquire) &&
        _state->active_game_title_id.load(std::memory_order_acquire) == titleID) {
        return 0;
    }

    std::filesystem::path cache_dir;
    const std::vector<std::filesystem::path> files =
        CollectMetalShaderCacheFiles(titleID, cache_dir);
    NSUInteger deleted_count = 0;
    for (const auto& f : files) {
        std::error_code ec;
        if (std::filesystem::remove(f, ec) && !ec) {
            ++deleted_count;
        }
    }
    return deleted_count;
}

static FujiCIAInstallStatus MapCIAInstallStatus(Service::AM::InstallStatus status) {
    switch (status) {
    case Service::AM::InstallStatus::Success:
        return FujiCIAInstallStatusSuccess;
    case Service::AM::InstallStatus::ErrorFailedToOpenFile:
        return FujiCIAInstallStatusFailedToOpenFile;
    case Service::AM::InstallStatus::ErrorFileNotFound:
        return FujiCIAInstallStatusFileNotFound;
    case Service::AM::InstallStatus::ErrorAborted:
        return FujiCIAInstallStatusAborted;
    case Service::AM::InstallStatus::ErrorInvalid:
        return FujiCIAInstallStatusInvalid;
    case Service::AM::InstallStatus::ErrorEncrypted:
        return FujiCIAInstallStatusEncrypted;
    case Service::AM::InstallStatus::ErrorCannotCheckBundle:
        return FujiCIAInstallStatusCannotCheckBundle;
    }
    return FujiCIAInstallStatusAborted;
}

- (void)installCIAFilesAtPaths:(NSArray<NSString*>*)paths
               progressHandler:(void (^)(NSString* fileName, double progress))progressHandler
                    completion:(void (^)(FujiCIAInstallStatus status,
                                         NSArray<NSString*>* failedFiles))completion {
    [self initializeCore];
    if (_state->emulation_busy.load(std::memory_order_acquire)) {
        dispatch_async(dispatch_get_main_queue(), ^{
            completion(FujiCIAInstallStatusBusy, @[]);
        });
        return;
    }

    NSArray<NSString*>* copiedPaths = [paths copy];
    void (^progressCopy)(NSString*, double) = [progressHandler copy];
    void (^completionCopy)(FujiCIAInstallStatus, NSArray<NSString*>*) = [completion copy];
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        FujiCIAInstallStatus firstError = FujiCIAInstallStatusSuccess;
        NSMutableArray<NSString*>* failedFiles = [NSMutableArray array];

        for (NSString* path in copiedPaths) {
            NSString* fileName = [[path lastPathComponent] copy] ?: [path copy];
            const std::string stdPath = path ? std::string([path UTF8String]) : std::string{};
            int lastReportedPct = -1;
            auto lastReportTime = std::chrono::steady_clock::now();

            if (progressCopy) {
                dispatch_async(dispatch_get_main_queue(), ^{
                    progressCopy(fileName, 0.0);
                });
            }

            const auto status = Service::AM::InstallCIA(
                stdPath, [progressCopy, fileName, &lastReportedPct, &lastReportTime](
                             std::size_t written, std::size_t total) {
                    if (!progressCopy || total == 0) {
                        return;
                    }
                    const double frac =
                        std::clamp(static_cast<double>(written) / static_cast<double>(total), 0.0,
                                   1.0);
                    const int pct = static_cast<int>(frac * 100.0);
                    const auto now = std::chrono::steady_clock::now();
                    if (pct != lastReportedPct &&
                        (pct == 100 ||
                         std::chrono::duration_cast<std::chrono::milliseconds>(now - lastReportTime)
                                 .count() >= 50)) {
                        lastReportedPct = pct;
                        lastReportTime = now;
                        dispatch_async(dispatch_get_main_queue(), ^{
                            progressCopy(fileName, frac);
                        });
                    }
                });

            const FujiCIAInstallStatus mapped = MapCIAInstallStatus(status);
            if (mapped != FujiCIAInstallStatusSuccess) {
                if (firstError == FujiCIAInstallStatusSuccess) {
                    firstError = mapped;
                }
                [failedFiles addObject:fileName];
            }
        }

        NSArray<NSString*>* failedCopy = [failedFiles copy];
        dispatch_async(dispatch_get_main_queue(), ^{
            completionCopy(firstError, failedCopy);
        });
    });
}

- (FujiPerGameOverrides*)perGameOverridesForTitleID:(uint64_t)titleID {
    [self initializeCore];
    return LoadPerGameOverridesFromDefaults(titleID);
}

- (void)savePerGameOverrides:(FujiPerGameOverrides*)overrides forTitleID:(uint64_t)titleID {
    [self initializeCore];
    if (titleID == 0) {
        return;
    }
    SavePerGameOverridesToDefaults(overrides, titleID);

    auto& system = Core::System::GetInstance();
    const bool is_running =
        _state->emulation_busy.load(std::memory_order_acquire) || system.IsPoweredOn();
    if (!is_running) {
        return;
    }

    bool applies_to_active_game = false;
    bool use_custom_textures = false;
    FujiSettingsSnapshot* effective_snapshot = nil;
    {
        std::lock_guard lock{_state->settings_mutex};
        if (_state->active_game_title_id.load(std::memory_order_acquire) == titleID) {
            applies_to_active_game = true;
            FujiPerGameOverrides* sanitized = SanitizeOverrides(overrides);
            _state->active_game_overrides = sanitized.hasAnyOverride ? sanitized : nil;
            if (!_state->global_snapshot) {
                _state->global_snapshot = LoadSnapshotFromDefaults();
            }
            effective_snapshot = ResolveEffectiveSnapshot(
                _state->global_snapshot, _state->active_game_overrides, use_custom_textures);
        }
    }
    if (!applies_to_active_game || !effective_snapshot) {
        return;
    }

    const uint32_t new_layout = SanitizeLayoutOption(effective_snapshot.layoutOption);
    const bool new_swap = effective_snapshot.swapScreen ? true : false;
    const bool layout_changed =
        static_cast<uint32_t>(Settings::values.layout_option.GetValue(true)) != new_layout ||
        Settings::values.swap_screen.GetValue(true) != new_swap;

    ApplySnapshotValuesToCore(effective_snapshot, *_state, false, use_custom_textures);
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

- (void)resetPerGameOverridesForTitleID:(uint64_t)titleID {
    [self savePerGameOverrides:[[FujiPerGameOverrides alloc] init] forTitleID:titleID];
}

- (BOOL)hasPerGameOverridesForTitleID:(uint64_t)titleID {
    if (titleID == 0) {
        return NO;
    }
    return LoadPerGameOverridesFromDefaults(titleID).hasAnyOverride;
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

- (FujiKeyboardValidationError)validateSoftwareKeyboardInputCode:(NSString*)text
                                                       requestId:(uint64_t)requestId {
    if (!_state->applet_coordinator) {
        return FujiKeyboardValidationErrorNone;
    }
    const char* utf8 = text ? [text UTF8String] : "";
    const std::string_view sv = utf8 ? std::string_view(utf8) : std::string_view{};
    return _state->applet_coordinator->ValidateSoftwareKeyboardInputCode(sv, requestId);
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

namespace {

bool WriteBGRABufferToPNG(const u8* bgra, u32 width, u32 height, bool invert_y, NSURL* target_url) {
    if (!bgra || width == 0 || height == 0 || !target_url) {
        return false;
    }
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
            return false;
        }
        for (u32 y = 0; y < height; ++y) {
            const u32 src_y = invert_y ? (height - 1u - y) : y;
            const u8* src = bgra + static_cast<std::size_t>(src_y) * width * 4u;
            unsigned char* dst = dst_base + static_cast<std::size_t>(y) * dst_stride;
            for (u32 x = 0; x < width; ++x) {
                dst[x * 4u + 0u] = src[x * 4u + 2u];
                dst[x * 4u + 1u] = src[x * 4u + 1u];
                dst[x * 4u + 2u] = src[x * 4u + 0u];
                dst[x * 4u + 3u] = 0xFF;
            }
        }
        NSData* png_data = [rep representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
        NSError* write_error = nil;
        return png_data != nil && [png_data writeToURL:target_url
                                               options:NSDataWritingAtomic
                                                 error:&write_error];
    }
}

const char* MapAutoTestKeyToControlID(const std::string& token) {
    if (token == "a") return "button_a";
    if (token == "b") return "button_b";
    if (token == "x") return "button_x";
    if (token == "y") return "button_y";
    if (token == "l") return "button_l";
    if (token == "r") return "button_r";
    if (token == "zl") return "button_zl";
    if (token == "zr") return "button_zr";
    if (token == "up") return "circle_up";
    if (token == "down") return "circle_down";
    if (token == "left") return "circle_left";
    if (token == "right") return "circle_right";
    if (token == "dpad_up") return "button_up";
    if (token == "dpad_down") return "button_down";
    if (token == "dpad_left") return "button_left";
    if (token == "dpad_right") return "button_right";
    if (token == "start") return "button_start";
    if (token == "select") return "button_select";
    if (token == "home") return "button_home";
    return nullptr;
}

uint16_t DefaultKeyCodeForControlID(std::string_view control_id) {
    if (const auto* desc = FindControlDescriptor(control_id)) {
        return desc->default_key_code;
    }
    return kMacKeyX;
}

} // namespace

- (BOOL)saveStateToSlot:(uint32_t)slot {
    if (slot == 0 || slot > Core::SaveStateSlotCount ||
        !_state->emulation_busy.load(std::memory_order_acquire)) {
        return NO;
    }
    auto& system = Core::System::GetInstance();
    if (!system.IsPoweredOn()) {
        return NO;
    }
    return system.SendSignal(Core::System::Signal::Save, slot) ? YES : NO;
}

- (BOOL)loadStateFromSlot:(uint32_t)slot {
    if (slot == 0 || slot > Core::SaveStateSlotCount ||
        !_state->emulation_busy.load(std::memory_order_acquire)) {
        return NO;
    }
    auto& system = Core::System::GetInstance();
    if (!system.IsPoweredOn()) {
        return NO;
    }
    u64 title_id = 0;
    if (system.GetAppLoader().ReadProgramId(title_id) == Loader::ResultStatus::Success &&
        title_id != 0) {
        const auto info = Core::GetSaveStateInfo(title_id, 0, slot);
        if (info.slot == slot &&
            info.status == Core::SaveStateInfo::ValidationStatus::BuildMismatch) {
            LOG_WARNING(Frontend,
                        "Refusing to load savestate slot {} for {:016X}: build mismatch ('{}')",
                        slot, title_id, info.build_name);
            return NO;
        }
    }
    return system.SendSignal(Core::System::Signal::Load, slot) ? YES : NO;
}

- (nullable NSString*)saveStateBuildMismatchInSlot:(uint32_t)slot forTitleID:(uint64_t)titleID {
    if (slot == 0 || slot > Core::SaveStateSlotCount || titleID == 0) {
        return nil;
    }
    [self initializeCore];
    const auto info = Core::GetSaveStateInfo(titleID, 0, slot);
    if (info.slot == slot &&
        info.status == Core::SaveStateInfo::ValidationStatus::BuildMismatch) {
        return [NSString stringWithUTF8String:info.build_name.c_str()];
    }
    return nil;
}

- (BOOL)hasSaveStateInSlot:(uint32_t)slot forTitleID:(uint64_t)titleID {
    if (slot == 0 || slot > Core::SaveStateSlotCount || titleID == 0) {
        return NO;
    }
    [self initializeCore];
    const auto states = Core::ListSaveStates(titleID, 0);
    for (const auto& info : states) {
        if (info.slot == slot) {
            return YES;
        }
    }
    return NO;
}

- (nullable NSDate*)saveStateTimestampInSlot:(uint32_t)slot forTitleID:(uint64_t)titleID {
    if (slot == 0 || slot > Core::SaveStateSlotCount || titleID == 0) {
        return nil;
    }
    [self initializeCore];
    const auto states = Core::ListSaveStates(titleID, 0);
    for (const auto& info : states) {
        if (info.slot == slot && info.time > 0) {
            return [NSDate dateWithTimeIntervalSince1970:static_cast<NSTimeInterval>(info.time)];
        }
    }
    return nil;
}

- (nullable FujiGameMetadata*)autoTestGameMetadata {
    const char* env_rom = std::getenv("AZAHAR_AUTO_ROM");
    if (!env_rom || env_rom[0] == '\0') {
        return nil;
    }
    [self initializeCore];
    const std::string spec{env_rom};
    LOG_INFO(Frontend, "AutoTest resolving ROM: {}", spec);
    if (spec.rfind("installed:", 0) == 0) {
        const std::string hex = spec.substr(10);
        uint64_t target_tid = 0;
        try {
            target_tid = std::stoull(hex, nullptr, 16);
        } catch (...) {
            return nil;
        }
        NSArray<FujiGameMetadata*>* installed =
            FujiInternal::ScanLibraryDirectories(@[], YES, _state->emulation_busy);
        for (FujiGameMetadata* meta in installed) {
            if (meta.titleID == target_tid) {
                LOG_INFO(Frontend, "AutoTest resolved installed title {:016X} -> {}",
                         target_tid, [meta.path UTF8String]);
                return meta;
            }
        }
        LOG_WARNING(Frontend, "AutoTest installed title {:016X} not found", target_tid);
        return nil;
    }
    NSString* path = [NSString stringWithUTF8String:env_rom];
    FujiGameMetadata* meta = FujiInternal::ExtractMetadataForROMPath(path, _state->emulation_busy);
    LOG_INFO(Frontend, "AutoTest resolved ROM path '{}' (titleID={:016X})",
             meta ? [meta.path UTF8String] : "(nil)", meta ? meta.titleID : 0ull);
    return meta;
}

- (void)autoTestDidStartGame {
    const char* env_script = std::getenv("AZAHAR_AUTO_SCRIPT");
    const char* env_state = std::getenv("AZAHAR_AUTO_STATE");
    const bool has_script = (env_script != nullptr && env_script[0] != '\0');
    const bool has_state = (env_state != nullptr && env_state[0] != '\0');
    if (!has_script && !has_state) {
        return;
    }
    if (_state->auto_test_started.exchange(true)) {
        return;
    }
    std::string script_path = has_script ? std::string{env_script} : std::string{};
    std::string state_spec = has_state ? std::string{env_state} : std::string{};
    const char* env_out = std::getenv("AZAHAR_AUTO_OUT_DIR");
    std::string out_dir =
        (env_out != nullptr && env_out[0] != '\0') ? std::string{env_out} : std::string{"."};
    std::error_code ec;
    std::filesystem::create_directories(out_dir, ec);

    __weak FujiCoreController* weak_self = self;
    dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
        auto pending_writes = std::make_shared<std::atomic<int>>(0);
        auto wait_for_writes = [&pending_writes] {
            for (int i = 0; i < 200 && pending_writes->load() > 0; ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
        };
        auto capture_pair_sync = [&](const std::string& prefix, bool want_mid, bool want_curr) {
            const std::filesystem::path mid_path =
                std::filesystem::path(out_dir) / (prefix + (want_curr ? "_mid.png" : ".png"));
            const std::filesystem::path curr_path =
                std::filesystem::path(out_dir) / (prefix + "_curr.png");
            NSURL* mid_url =
                [NSURL fileURLWithPath:[NSString stringWithUTF8String:mid_path.c_str()]];
            NSURL* curr_url =
                [NSURL fileURLWithPath:[NSString stringWithUTF8String:curr_path.c_str()]];

            auto done = std::make_shared<std::atomic<bool>>(false);
            const bool fi_on = Settings::values.enable_metalfx_frame_interpolation.GetValue();
            const char* enh_env = std::getenv("AZAHAR_METAL_ENHANCE");
            const bool enh_on = (enh_env != nullptr && enh_env[0] != '\0')
                                    ? (enh_env[0] != '0')
                                    : Settings::values.enable_metal_enhanced.GetValue();
            if (!fi_on && !enh_on) {
                FujiCoreController* s = weak_self;
                if (!s) {
                    return;
                }
                pending_writes->fetch_add(1);
                NSURL* dst = want_curr ? curr_url : mid_url;
                [s captureScreenshotToURL:dst
                               completion:^(BOOL, NSError*) {
                                   pending_writes->fetch_sub(1);
                                   done->store(true);
                               }];
            } else {
                const bool cap_mid = fi_on && want_mid;
                const bool cap_curr = want_curr || !cap_mid;
                auto remaining = std::make_shared<std::atomic<int>>(
                    (cap_mid ? 1 : 0) + (cap_curr ? 1 : 0));
                auto make_cb = [pending_writes, remaining, done](NSURL* url) {
                    return [pending_writes, remaining, done, url](const u8* bgra, u32 w, u32 h) {
                        auto buf = std::make_shared<std::vector<u8>>(
                            bgra, bgra + static_cast<std::size_t>(w) * h * 4u);
                        pending_writes->fetch_add(1);
                        dispatch_async(dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^{
                            WriteBGRABufferToPNG(buf->data(), w, h, false, url);
                            pending_writes->fetch_sub(1);
                            if (remaining->fetch_sub(1) == 1) {
                                done->store(true);
                            }
                        });
                    };
                };
                Metal::RequestTopFrameCapture(
                    cap_mid, cap_curr,
                    cap_mid ? Metal::TopFrameCaptureCallback(make_cb(mid_url))
                            : Metal::TopFrameCaptureCallback{},
                    cap_curr ? Metal::TopFrameCaptureCallback(make_cb(curr_url))
                             : Metal::TopFrameCaptureCallback{});
            }
            for (int i = 0; i < 160 && !done->load(); ++i) {
                std::this_thread::sleep_for(std::chrono::milliseconds(25));
            }
            if (!done->load()) {
                LOG_WARNING(Frontend, "AutoTest capture timed out: {}", prefix);
            }
        };

        auto lookup_key = [&](const std::string& token, uint16_t& out_code) -> bool {
            const char* cid = MapAutoTestKeyToControlID(token);
            if (!cid) {
                return false;
            }
            FujiCoreController* s = weak_self;
            if (!s) {
                return false;
            }
            out_code = LookupKeyCode(s->_state->key_bindings, cid, DefaultKeyCodeForControlID(cid));
            return true;
        };

        if (!state_spec.empty() && script_path.empty()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(2500));
            uint32_t slot = static_cast<uint32_t>(std::strtoul(state_spec.c_str(), nullptr, 10));
            FujiCoreController* s = weak_self;
            if (s && slot > 0) {
                LOG_INFO(Frontend, "AutoTest loading savestate slot {}", slot);
                [s loadStateFromSlot:slot];
            }
            return;
        }

        std::ifstream ifs(script_path);
        if (!ifs) {
            LOG_ERROR(Frontend, "AutoTest failed to open script: {}", script_path);
            return;
        }
        LOG_INFO(Frontend, "AutoTest running script {} -> {}", script_path, out_dir);
        std::string line;
        while (std::getline(ifs, line)) {
            FujiCoreController* s = weak_self;
            if (!s || !s->_state->emulation_busy.load(std::memory_order_acquire)) {
                break;
            }
            if (const auto hash = line.find('#'); hash != std::string::npos) {
                line.erase(hash);
            }
            std::istringstream iss(line);
            std::string cmd;
            if (!(iss >> cmd)) {
                continue;
            }
            if (cmd == "wait") {
                double sec = 0.0;
                iss >> sec;
                if (sec > 0.0) {
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(static_cast<int>(sec * 1000.0)));
                }
            } else if (cmd == "load") {
                uint32_t slot = 1;
                iss >> slot;
                LOG_INFO(Frontend, "AutoTest load slot {}", slot);
                [s loadStateFromSlot:slot];
            } else if (cmd == "save") {
                uint32_t slot = 1;
                iss >> slot;
                LOG_INFO(Frontend, "AutoTest save slot {}", slot);
                [s saveStateToSlot:slot];
            } else if (cmd == "hold") {
                std::string key;
                uint16_t code = 0;
                if ((iss >> key) && lookup_key(key, code)) {
                    [s keyDownWithKeyCode:code];
                }
            } else if (cmd == "release") {
                std::string key;
                uint16_t code = 0;
                if ((iss >> key) && lookup_key(key, code)) {
                    [s keyUpWithKeyCode:code];
                }
            } else if (cmd == "press") {
                std::string key;
                double sec = 0.15;
                uint16_t code = 0;
                if ((iss >> key >> sec) && lookup_key(key, code)) {
                    [s keyDownWithKeyCode:code];
                    std::this_thread::sleep_for(
                        std::chrono::milliseconds(static_cast<int>(std::max(sec, 0.02) * 1000.0)));
                    [s keyUpWithKeyCode:code];
                }
            } else if (cmd == "shot") {
                std::string name = "shot";
                iss >> name;
                capture_pair_sync(name, true, false);
            } else if (cmd == "pair") {
                std::string prefix = "pair";
                iss >> prefix;
                capture_pair_sync(prefix, true, true);
            } else if (cmd == "burst") {
                double interval_s = 0.1;
                int count = 6;
                std::string prefix = "burst";
                iss >> interval_s >> count >> prefix;
                for (int i = 0; i < count; ++i) {
                    const std::string tag = fmt::format("{}_{:02d}", prefix, i);
                    capture_pair_sync(tag, true, true);
                    if (i + 1 < count && interval_s > 0.0) {
                        std::this_thread::sleep_for(
                            std::chrono::milliseconds(static_cast<int>(interval_s * 1000.0)));
                    }
                }
            } else if (cmd == "quit") {
                LOG_INFO(Frontend, "AutoTest quit requested");
                wait_for_writes();
                dispatch_async(dispatch_get_main_queue(), ^{
                    [NSApp terminate:nil];
                });
                break;
            }
        }
        wait_for_writes();
    });
}

@end
