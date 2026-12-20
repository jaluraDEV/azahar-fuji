// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#import <Foundation/Foundation.h>

#include <cstdint>
#include <string>
#include <unordered_map>

namespace Common {
class ParamPackage;
}

namespace Settings {
struct InputProfile;
}

/// Posted on the main queue whenever a native GameController connects, disconnects, or updates
/// its battery / capability status.
FOUNDATION_EXPORT NSNotificationName const FujiControllerDidChangeNotification;

namespace FujiGameController {

enum class BatteryState : int32_t {
    Unknown = -1,
    Discharging = 0,
    Charging = 1,
    Full = 2,
};

struct ControllerStatus {
    bool connected = false;
    std::string name;
    float battery_level = -1.0f; // 0.0..1.0, or -1.0 if unavailable
    BatteryState battery_state = BatteryState::Unknown;
    bool has_motion = false;
    bool has_touchpad = false;
    bool has_haptics = false;
};

/// Registers the `"gc"` button, analog, motion, and touch factories with `Input` and starts
/// listening to `GCControllerDidConnectNotification` / `GCControllerDidDisconnectNotification`.
/// `on_change` is invoked on the main queue whenever controller availability changes.
void Initialize(void (^on_change)(void));

/// Unregisters the `"gc"` factories, stops haptic engines, disables motion sensors, and removes
/// notification observers.
void Shutdown();

/// Returns whether a native `GCController` with an extended gamepad profile is connected.
bool HasConnectedController();

/// Returns status and capabilities of the active native controller.
ControllerStatus GetStatus();

/// Builds a 3DS `Settings::InputProfile` backed by the active native `GCController`.
/// Only overrides with `engine:gc` are applied so legacy SDL2 overrides never break native mapping.
bool TryBuildInputProfile(const std::unordered_map<std::string, std::string>& gamepad_overrides,
                          bool enable_motion, bool enable_touchpad,
                          Settings::InputProfile& out_profile);

/// Enables or disables controller motion sensors based on active emulation state and preference.
void SetMotionSensorsActive(bool active);

/// Enables or disables CoreHaptics feedback output.
void SetHapticsEnabled(bool enabled);

/// Plays a short native CoreHaptics feedback pulse (no-op if unsupported or disabled).
void PlayHapticPulse(float intensity, float sharpness, float duration_seconds);

/// Plays a subtle confirmation pulse (used on controller connect / successful button capture).
void PlayConfirmationHaptic();

/// Interactive button capture for remapping controls in ControllerSettingsView.
void BeginInputCapture();
Common::ParamPackage PollInputCapture();
void CancelInputCapture();

/// Human-readable display labels for `engine:gc` button and analog parameter packages.
std::string ButtonToText(const Common::ParamPackage& param);
std::string AnalogToText(const Common::ParamPackage& param, const std::string& dir);

} // namespace FujiGameController
