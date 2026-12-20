// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <CoreHaptics/CoreHaptics.h>
#import <Foundation/Foundation.h>
#import <GameController/GameController.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>

#include "azahar_fuji_mac/FujiGameController.h"
#include "common/logging/log.h"
#include "common/math_util.h"
#include "common/param_package.h"
#include "common/settings.h"
#include "core/frontend/input.h"

NSNotificationName const FujiControllerDidChangeNotification =
    @"FujiControllerDidChangeNotification";

namespace FujiGameController {
namespace {

constexpr float kStickDeadzone = 0.10f;
constexpr float kTriggerThreshold = 0.50f;
constexpr float kAxisButtonCaptureThreshold = 0.65f;
constexpr float kRadToDeg = 180.0f / Common::PI;

struct LiveButtonState {
    bool button_a = false;
    bool button_b = false;
    bool button_x = false;
    bool button_y = false;
    bool dpad_up = false;
    bool dpad_down = false;
    bool dpad_left = false;
    bool dpad_right = false;
    bool left_shoulder = false;
    bool right_shoulder = false;
    bool left_trigger = false;
    bool right_trigger = false;
    bool menu = false;
    bool options = false;
    bool home = false;
    bool left_thumbstick_button = false;
    bool right_thumbstick_button = false;
    bool touchpad_button = false;
};

struct LiveControllerState {
    bool connected = false;
    std::string name;
    bool is_playstation = false;
    bool is_nintendo = false;
    float battery_level = -1.0f;
    BatteryState battery_state = BatteryState::Unknown;
    bool has_motion = false;
    bool has_touchpad = false;
    bool has_haptics = false;

    LiveButtonState buttons{};
    float left_stick_x = 0.0f;
    float left_stick_y = 0.0f;
    float right_stick_x = 0.0f;
    float right_stick_y = 0.0f;
    Common::Vec3<float> accel{0.0f, -1.0f, 0.0f};
    Common::Vec3<float> gyro{0.0f, 0.0f, 0.0f};
    float touch_x = 0.0f;
    float touch_y = 0.0f;
    bool touch_pressed = false;
};

struct CaptureState {
    bool active = false;
    bool has_baseline = false;
    LiveButtonState baseline_buttons{};
    float baseline_lx = 0.0f;
    float baseline_ly = 0.0f;
    float baseline_rx = 0.0f;
    float baseline_ry = 0.0f;
    std::optional<Common::ParamPackage> pending;
};

struct ManagerState {
    std::mutex mutex;
    LiveControllerState live{};
    CaptureState capture{};
    std::atomic<bool> initialized{false};
    std::atomic<bool> motion_sensors_requested{false};
    std::atomic<bool> haptics_enabled{true};
    std::atomic<bool> haptic_engine_running{false};

    GCController* active_controller = nil;
    CHHapticEngine* haptic_engine = nil;
    id connect_observer = nil;
    id disconnect_observer = nil;
    NSTimer* battery_timer = nil;
    void (^on_change)(void) = nil;
};

ManagerState& GetManager() {
    static ManagerState manager;
    return manager;
}

std::tuple<float, float> ApplyRadialDeadzone(float x, float y, float deadzone = kStickDeadzone) {
    const float mag = std::hypot(x, y);
    if (mag <= deadzone) {
        return {0.0f, 0.0f};
    }
    const float scaled = std::min((mag - deadzone) / (1.0f - deadzone), 1.0f);
    const float factor = scaled / mag;
    return {x * factor, y * factor};
}

bool HasTouchpad(GCExtendedGamepad* gamepad) {
    if (!gamepad) {
        return false;
    }
    return [gamepad isKindOfClass:[GCDualSenseGamepad class]] ||
           [gamepad isKindOfClass:[GCDualShockGamepad class]];
}

bool IsPlayStationController(GCController* controller, GCExtendedGamepad* gamepad) {
    if ([gamepad isKindOfClass:[GCDualSenseGamepad class]] ||
        [gamepad isKindOfClass:[GCDualShockGamepad class]]) {
        return true;
    }
    NSString* category = controller.productCategory ?: @"";
    NSString* vendor = controller.vendorName ?: @"";
    return [category rangeOfString:@"DualSense" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [category rangeOfString:@"DualShock" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [vendor rangeOfString:@"DualSense" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [vendor rangeOfString:@"DualShock" options:NSCaseInsensitiveSearch].location !=
               NSNotFound;
}

bool IsNintendoController(GCController* controller) {
    NSString* category = controller.productCategory ?: @"";
    NSString* vendor = controller.vendorName ?: @"";
    return [category rangeOfString:@"Switch" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [category rangeOfString:@"Joy-Con" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [vendor rangeOfString:@"Nintendo" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [vendor rangeOfString:@"Pro Controller" options:NSCaseInsensitiveSearch].location !=
               NSNotFound ||
           [vendor rangeOfString:@"Joy-Con" options:NSCaseInsensitiveSearch].location != NSNotFound;
}

std::string ControllerDisplayName(GCController* controller) {
    if (controller.vendorName.length > 0) {
        return std::string([controller.vendorName UTF8String]);
    }
    if (controller.productCategory.length > 0) {
        return std::string([controller.productCategory UTF8String]);
    }
    return "Game Controller";
}

BatteryState ConvertBatteryState(GCDeviceBatteryState state) {
    switch (state) {
    case GCDeviceBatteryStateDischarging:
        return BatteryState::Discharging;
    case GCDeviceBatteryStateCharging:
        return BatteryState::Charging;
    case GCDeviceBatteryStateFull:
        return BatteryState::Full;
    case GCDeviceBatteryStateUnknown:
    default:
        return BatteryState::Unknown;
    }
}

void ReadBatteryInfo(GCController* controller, float& out_level, BatteryState& out_state) {
    GCDeviceBattery* battery = controller.battery;
    if (!battery || battery.batteryState == GCDeviceBatteryStateUnknown) {
        out_level = -1.0f;
        out_state = BatteryState::Unknown;
        return;
    }
    out_level = std::clamp(battery.batteryLevel, 0.0f, 1.0f);
    out_state = ConvertBatteryState(battery.batteryState);
}

bool GetButtonValue(const LiveButtonState& b, std::string_view key) {
    if (key == "button_a") return b.button_a;
    if (key == "button_b") return b.button_b;
    if (key == "button_x") return b.button_x;
    if (key == "button_y") return b.button_y;
    if (key == "dpad_up") return b.dpad_up;
    if (key == "dpad_down") return b.dpad_down;
    if (key == "dpad_left") return b.dpad_left;
    if (key == "dpad_right") return b.dpad_right;
    if (key == "left_shoulder") return b.left_shoulder;
    if (key == "right_shoulder") return b.right_shoulder;
    if (key == "left_trigger") return b.left_trigger;
    if (key == "right_trigger") return b.right_trigger;
    if (key == "menu") return b.menu;
    if (key == "options") return b.options;
    if (key == "home") return b.home;
    if (key == "left_thumbstick_button") return b.left_thumbstick_button;
    if (key == "right_thumbstick_button") return b.right_thumbstick_button;
    if (key == "touchpad_button") return b.touchpad_button;
    return false;
}

std::string MakeButtonParam(const char* button_name) {
    Common::ParamPackage param{
        {"engine", "gc"},
        {"button", button_name},
    };
    return param.Serialize();
}

std::string MakeAnalogParam(const char* stick_name) {
    Common::ParamPackage param{
        {"engine", "gc"},
        {"stick", stick_name},
    };
    return param.Serialize();
}

void CheckCaptureTransitionLocked(ManagerState& manager, const LiveControllerState& current) {
    CaptureState& cap = manager.capture;
    if (!cap.active || cap.pending.has_value()) {
        return;
    }
    if (!cap.has_baseline) {
        cap.baseline_buttons = current.buttons;
        cap.baseline_lx = current.left_stick_x;
        cap.baseline_ly = current.left_stick_y;
        cap.baseline_rx = current.right_stick_x;
        cap.baseline_ry = current.right_stick_y;
        cap.has_baseline = true;
        return;
    }

    constexpr std::array<const char*, 18> kCaptureButtons{{
        "button_a",
        "button_b",
        "button_x",
        "button_y",
        "dpad_up",
        "dpad_down",
        "dpad_left",
        "dpad_right",
        "left_shoulder",
        "right_shoulder",
        "left_trigger",
        "right_trigger",
        "menu",
        "options",
        "home",
        "left_thumbstick_button",
        "right_thumbstick_button",
        "touchpad_button",
    }};

    for (const char* name : kCaptureButtons) {
        const bool now_pressed = GetButtonValue(current.buttons, name);
        const bool was_pressed = GetButtonValue(cap.baseline_buttons, name);
        if (now_pressed && !was_pressed) {
            cap.pending = Common::ParamPackage{
                {"engine", "gc"},
                {"button", name},
                {"down", "1"},
            };
            return;
        }
    }

    auto check_axis = [&](const char* axis, float now_val, float base_val) -> bool {
        if (now_val >= kAxisButtonCaptureThreshold && base_val < kAxisButtonCaptureThreshold) {
            cap.pending = Common::ParamPackage{
                {"engine", "gc"},
                {"axis", axis},
                {"direction", "+"},
                {"threshold", std::to_string(kTriggerThreshold)},
                {"down", "1"},
            };
            return true;
        }
        if (now_val <= -kAxisButtonCaptureThreshold && base_val > -kAxisButtonCaptureThreshold) {
            cap.pending = Common::ParamPackage{
                {"engine", "gc"},
                {"axis", axis},
                {"direction", "-"},
                {"threshold", std::to_string(kTriggerThreshold)},
                {"down", "1"},
            };
            return true;
        }
        return false;
    };

    if (check_axis("left_stick_x", current.left_stick_x, cap.baseline_lx)) return;
    if (check_axis("left_stick_y", current.left_stick_y, cap.baseline_ly)) return;
    if (check_axis("right_stick_x", current.right_stick_x, cap.baseline_rx)) return;
    if (check_axis("right_stick_y", current.right_stick_y, cap.baseline_ry)) return;
}

void SnapshotGamepadLocked(LiveControllerState& state, GCExtendedGamepad* gamepad) {
    if (!gamepad) {
        state.buttons = {};
        state.left_stick_x = 0.0f;
        state.left_stick_y = 0.0f;
        state.right_stick_x = 0.0f;
        state.right_stick_y = 0.0f;
        state.touch_x = 0.0f;
        state.touch_y = 0.0f;
        state.touch_pressed = false;
        return;
    }

    state.buttons.button_a = gamepad.buttonA.isPressed;
    state.buttons.button_b = gamepad.buttonB.isPressed;
    state.buttons.button_x = gamepad.buttonX.isPressed;
    state.buttons.button_y = gamepad.buttonY.isPressed;
    state.buttons.dpad_up = gamepad.dpad.up.isPressed;
    state.buttons.dpad_down = gamepad.dpad.down.isPressed;
    state.buttons.dpad_left = gamepad.dpad.left.isPressed;
    state.buttons.dpad_right = gamepad.dpad.right.isPressed;
    state.buttons.left_shoulder = gamepad.leftShoulder.isPressed;
    state.buttons.right_shoulder = gamepad.rightShoulder.isPressed;
    state.buttons.left_trigger = gamepad.leftTrigger.value >= kTriggerThreshold;
    state.buttons.right_trigger = gamepad.rightTrigger.value >= kTriggerThreshold;
    state.buttons.menu = gamepad.buttonMenu.isPressed;
    state.buttons.options = gamepad.buttonOptions ? gamepad.buttonOptions.isPressed : false;
    state.buttons.home = gamepad.buttonHome ? gamepad.buttonHome.isPressed : false;
    state.buttons.left_thumbstick_button =
        gamepad.leftThumbstickButton ? gamepad.leftThumbstickButton.isPressed : false;
    state.buttons.right_thumbstick_button =
        gamepad.rightThumbstickButton ? gamepad.rightThumbstickButton.isPressed : false;

    std::tie(state.left_stick_x, state.left_stick_y) =
        ApplyRadialDeadzone(gamepad.leftThumbstick.xAxis.value, gamepad.leftThumbstick.yAxis.value);
    std::tie(state.right_stick_x, state.right_stick_y) = ApplyRadialDeadzone(
        gamepad.rightThumbstick.xAxis.value, gamepad.rightThumbstick.yAxis.value);

    GCControllerDirectionPad* touchpad = nil;
    bool touchpad_btn = false;
    if ([gamepad isKindOfClass:[GCDualSenseGamepad class]]) {
        GCDualSenseGamepad* ds = static_cast<GCDualSenseGamepad*>(gamepad);
        touchpad = ds.touchpadPrimary;
        touchpad_btn = ds.touchpadButton.isPressed;
    } else if ([gamepad isKindOfClass:[GCDualShockGamepad class]]) {
        GCDualShockGamepad* ds4 = static_cast<GCDualShockGamepad*>(gamepad);
        touchpad = ds4.touchpadPrimary;
        touchpad_btn = ds4.touchpadButton.isPressed;
    }
    state.buttons.touchpad_button = touchpad_btn;
    if (touchpad) {
        const float tx = touchpad.xAxis.value;
        const float ty = touchpad.yAxis.value;
        const bool finger_down = touchpad_btn || std::abs(tx) > 1e-4f || std::abs(ty) > 1e-4f;
        if (finger_down) {
            state.touch_x = std::clamp((tx + 1.0f) * 0.5f, 0.0f, 1.0f);
            state.touch_y = std::clamp((1.0f - ty) * 0.5f, 0.0f, 1.0f);
            state.touch_pressed = true;
        } else {
            state.touch_pressed = false;
        }
    } else {
        state.touch_pressed = false;
    }
}

void SnapshotMotionLocked(LiveControllerState& state, GCMotion* motion) {
    if (!motion) {
        state.accel = {0.0f, -1.0f, 0.0f};
        state.gyro = {0.0f, 0.0f, 0.0f};
        return;
    }

    GCAcceleration acc{};
    if (motion.hasGravityAndUserAcceleration) {
        const GCAcceleration g = motion.gravity;
        const GCAcceleration u = motion.userAcceleration;
        acc = {g.x + u.x, g.y + u.y, g.z + u.z};
    } else {
        acc = motion.acceleration;
    }

    // Proper SO(3) transform (det = +1) from Apple GCMotion frame
    // (+x right, +y forward/up, +z outward from face)
    // to 3DS HID frame (+x left, +y outward from touchscreen, +z up).
    state.accel = {
        static_cast<float>(-acc.x),
        static_cast<float>(acc.z),
        static_cast<float>(acc.y),
    };

    if (motion.hasRotationRate) {
        const GCRotationRate r = motion.rotationRate;
        state.gyro = {
            static_cast<float>(-r.x * kRadToDeg),
            static_cast<float>(r.z * kRadToDeg),
            static_cast<float>(r.y * kRadToDeg),
        };
    } else {
        state.gyro = {0.0f, 0.0f, 0.0f};
    }
}

void NotifyChangeOnMain() {
    auto dispatch = ^{
        [[NSNotificationCenter defaultCenter] postNotificationName:FujiControllerDidChangeNotification
                                                            object:nil];
        void (^cb)(void) = GetManager().on_change;
        if (cb) {
            cb();
        }
    };
    if ([NSThread isMainThread]) {
        dispatch();
    } else {
        dispatch_async(dispatch_get_main_queue(), dispatch);
    }
}

void ApplyMotionSensorState(GCController* controller) {
    if (!controller || !controller.motion) {
        return;
    }
    GCMotion* motion = controller.motion;
    if (motion.sensorsRequireManualActivation) {
        motion.sensorsActive =
            GetManager().motion_sensors_requested.load(std::memory_order_acquire) ? YES : NO;
    }
}

void StopHapticEngineLocked(ManagerState& manager) {
    if (manager.haptic_engine) {
        [manager.haptic_engine stopWithCompletionHandler:nil];
        manager.haptic_engine = nil;
    }
    manager.haptic_engine_running.store(false, std::memory_order_release);
}

CHHapticEngine* EnsureHapticEngine(ManagerState& manager) {
    if (!manager.haptics_enabled.load(std::memory_order_acquire)) {
        return nil;
    }
    GCController* controller = nil;
    CHHapticEngine* existing = nil;
    {
        std::lock_guard lock{manager.mutex};
        controller = manager.active_controller;
        existing = manager.haptic_engine;
    }
    if (!controller || !controller.haptics) {
        return nil;
    }
    if (!existing) {
        existing = [controller.haptics createEngineWithLocality:GCHapticsLocalityDefault];
        if (!existing) {
            LOG_WARNING(Input, "GameController: Failed to create CHHapticEngine for {}",
                        ControllerDisplayName(controller));
            return nil;
        }
        existing.autoShutdownEnabled = YES;
        existing.stoppedHandler = ^(CHHapticEngineStoppedReason reason) {
            LOG_DEBUG(Input, "GameController: CHHapticEngine stopped (reason={})",
                      static_cast<int>(reason));
            GetManager().haptic_engine_running.store(false, std::memory_order_release);
        };
        existing.resetHandler = ^{
            LOG_DEBUG(Input, "GameController: CHHapticEngine reset");
            GetManager().haptic_engine_running.store(false, std::memory_order_release);
        };
        {
            std::lock_guard lock{manager.mutex};
            if (manager.active_controller != controller) {
                return nil;
            }
            manager.haptic_engine = existing;
        }
    }

    if (!manager.haptic_engine_running.load(std::memory_order_acquire)) {
        NSError* start_error = nil;
        if (![existing startAndReturnError:&start_error]) {
            LOG_WARNING(Input, "GameController: CHHapticEngine start failed: {}",
                        start_error ? start_error.localizedDescription.UTF8String : "unknown");
            return nil;
        }
        manager.haptic_engine_running.store(true, std::memory_order_release);
    }
    return existing;
}

void DetachController(GCController* controller) {
    if (!controller) {
        return;
    }
    if (controller.extendedGamepad) {
        controller.extendedGamepad.valueChangedHandler = nil;
    }
    if (controller.motion) {
        controller.motion.valueChangedHandler = nil;
        if (controller.motion.sensorsRequireManualActivation) {
            controller.motion.sensorsActive = NO;
        }
    }
}

void AttachController(GCController* controller, bool play_connect_haptic) {
    ManagerState& manager = GetManager();
    GCController* previous = nil;
    {
        std::lock_guard lock{manager.mutex};
        if (manager.active_controller == controller) {
            return;
        }
        previous = manager.active_controller;
        StopHapticEngineLocked(manager);
        manager.active_controller = controller;
    }

    DetachController(previous);

    if (!controller || !controller.extendedGamepad) {
        {
            std::lock_guard lock{manager.mutex};
            manager.live = {};
            manager.capture.has_baseline = false;
        }
        NotifyChangeOnMain();
        return;
    }

    GCExtendedGamepad* gamepad = controller.extendedGamepad;
    gamepad.valueChangedHandler = ^(GCExtendedGamepad* gp, GCControllerElement* /*element*/) {
        ManagerState& m = GetManager();
        std::lock_guard lock{m.mutex};
        SnapshotGamepadLocked(m.live, gp);
        CheckCaptureTransitionLocked(m, m.live);
    };

    if (controller.motion) {
        controller.motion.valueChangedHandler = ^(GCMotion* motion) {
            ManagerState& m = GetManager();
            std::lock_guard lock{m.mutex};
            SnapshotMotionLocked(m.live, motion);
        };
        ApplyMotionSensorState(controller);
    }

    {
        std::lock_guard lock{manager.mutex};
        LiveControllerState next{};
        next.connected = true;
        next.name = ControllerDisplayName(controller);
        next.is_playstation = IsPlayStationController(controller, gamepad);
        next.is_nintendo = IsNintendoController(controller);
        ReadBatteryInfo(controller, next.battery_level, next.battery_state);
        next.has_motion = controller.motion != nil;
        next.has_touchpad = HasTouchpad(gamepad);
        next.has_haptics = controller.haptics != nil;
        SnapshotGamepadLocked(next, gamepad);
        SnapshotMotionLocked(next, controller.motion);
        manager.live = std::move(next);
        manager.capture.has_baseline = false;
    }

    LOG_INFO(Input,
             "GameController connected: {} (motion={}, touchpad={}, haptics={})",
             ControllerDisplayName(controller), controller.motion != nil, HasTouchpad(gamepad),
             controller.haptics != nil);

    if (play_connect_haptic) {
        PlayConfirmationHaptic();
    }
    NotifyChangeOnMain();
}

GCController* FindBestController() {
    for (GCController* controller in [GCController controllers]) {
        if (controller.extendedGamepad != nil) {
            return controller;
        }
    }
    return nil;
}

void PollBatteryStatus() {
    ManagerState& manager = GetManager();
    bool changed = false;
    {
        std::lock_guard lock{manager.mutex};
        if (!manager.active_controller) {
            return;
        }
        float level = -1.0f;
        BatteryState state = BatteryState::Unknown;
        ReadBatteryInfo(manager.active_controller, level, state);
        const bool level_changed = std::abs(level - manager.live.battery_level) >= 0.01f;
        const bool state_changed = state != manager.live.battery_state;
        if (level_changed || state_changed) {
            manager.live.battery_level = level;
            manager.live.battery_state = state;
            changed = true;
        }
    }
    if (changed) {
        NotifyChangeOnMain();
    }
}

class GCButtonDevice final : public Input::ButtonDevice {
public:
    GCButtonDevice(std::string button_name, std::string axis_name, bool axis_positive,
                   float threshold)
        : button_name(std::move(button_name)), axis_name(std::move(axis_name)),
          axis_positive(axis_positive), threshold(threshold) {}

    bool GetStatus() const override {
        ManagerState& manager = GetManager();
        std::lock_guard lock{manager.mutex};
        if (!manager.live.connected) {
            return false;
        }
        if (!button_name.empty()) {
            return GetButtonValue(manager.live.buttons, button_name);
        }
        float value = 0.0f;
        if (axis_name == "left_stick_x") value = manager.live.left_stick_x;
        else if (axis_name == "left_stick_y") value = manager.live.left_stick_y;
        else if (axis_name == "right_stick_x") value = manager.live.right_stick_x;
        else if (axis_name == "right_stick_y") value = manager.live.right_stick_y;
        return axis_positive ? (value >= threshold) : (value <= -threshold);
    }

private:
    std::string button_name;
    std::string axis_name;
    bool axis_positive = true;
    float threshold = kTriggerThreshold;
};

class GCButtonFactory final : public Input::Factory<Input::ButtonDevice> {
public:
    std::unique_ptr<Input::ButtonDevice> Create(const Common::ParamPackage& params) override {
        return std::make_unique<GCButtonDevice>(params.Get("button", ""), params.Get("axis", ""),
                                                params.Get("direction", "+") != "-",
                                                params.Get("threshold", kTriggerThreshold));
    }
};

class GCAnalogDevice final : public Input::AnalogDevice {
public:
    explicit GCAnalogDevice(bool right_stick) : right_stick(right_stick) {}

    std::tuple<float, float> GetStatus() const override {
        ManagerState& manager = GetManager();
        std::lock_guard lock{manager.mutex};
        if (!manager.live.connected) {
            return {0.0f, 0.0f};
        }
        if (right_stick) {
            return {manager.live.right_stick_x, manager.live.right_stick_y};
        }
        return {manager.live.left_stick_x, manager.live.left_stick_y};
    }

private:
    bool right_stick = false;
};

class GCAnalogFactory final : public Input::Factory<Input::AnalogDevice> {
public:
    std::unique_ptr<Input::AnalogDevice> Create(const Common::ParamPackage& params) override {
        const bool is_right = params.Get("stick", "left_stick") == "right_stick";
        return std::make_unique<GCAnalogDevice>(is_right);
    }
};

class GCMotionDevice final : public Input::MotionDevice {
public:
    std::tuple<Common::Vec3<float>, Common::Vec3<float>> GetStatus() const override {
        ManagerState& manager = GetManager();
        std::lock_guard lock{manager.mutex};
        if (!manager.live.connected || !manager.live.has_motion) {
            return {Common::Vec3<float>{0.0f, -1.0f, 0.0f}, Common::Vec3<float>{0.0f, 0.0f, 0.0f}};
        }
        return {manager.live.accel, manager.live.gyro};
    }
};

class GCMotionFactory final : public Input::Factory<Input::MotionDevice> {
public:
    std::unique_ptr<Input::MotionDevice> Create(const Common::ParamPackage& /*params*/) override {
        return std::make_unique<GCMotionDevice>();
    }
};

class GCTouchDevice final : public Input::TouchDevice {
public:
    std::tuple<float, float, bool> GetStatus() const override {
        ManagerState& manager = GetManager();
        std::lock_guard lock{manager.mutex};
        if (!manager.live.connected || !manager.live.has_touchpad) {
            return {0.0f, 0.0f, false};
        }
        return {manager.live.touch_x, manager.live.touch_y, manager.live.touch_pressed};
    }
};

class GCTouchFactory final : public Input::Factory<Input::TouchDevice> {
public:
    std::unique_ptr<Input::TouchDevice> Create(const Common::ParamPackage& /*params*/) override {
        return std::make_unique<GCTouchDevice>();
    }
};

} // namespace

void Initialize(void (^on_change)(void)) {
    ManagerState& manager = GetManager();
    if (manager.initialized.exchange(true, std::memory_order_acq_rel)) {
        return;
    }

    manager.on_change = [on_change copy];

    Input::RegisterFactory<Input::ButtonDevice>("gc", std::make_shared<GCButtonFactory>());
    Input::RegisterFactory<Input::AnalogDevice>("gc", std::make_shared<GCAnalogFactory>());
    Input::RegisterFactory<Input::MotionDevice>("gc", std::make_shared<GCMotionFactory>());
    Input::RegisterFactory<Input::TouchDevice>("gc", std::make_shared<GCTouchFactory>());

    NSNotificationCenter* center = [NSNotificationCenter defaultCenter];
    manager.connect_observer =
        [center addObserverForName:GCControllerDidConnectNotification
                            object:nil
                             queue:[NSOperationQueue mainQueue]
                        usingBlock:^(NSNotification* note) {
                            GCController* controller = note.object;
                            if (![controller isKindOfClass:[GCController class]] ||
                                !controller.extendedGamepad) {
                                return;
                            }
                            const bool has_active = HasConnectedController();
                            if (!has_active) {
                                AttachController(controller, true);
                            }
                        }];

    manager.disconnect_observer =
        [center addObserverForName:GCControllerDidDisconnectNotification
                            object:nil
                             queue:[NSOperationQueue mainQueue]
                        usingBlock:^(NSNotification* note) {
                            GCController* controller = note.object;
                            if (![controller isKindOfClass:[GCController class]]) {
                                return;
                            }
                            bool was_active = false;
                            {
                                std::lock_guard lock{GetManager().mutex};
                                was_active = (GetManager().active_controller == controller);
                            }
                            if (was_active) {
                                LOG_INFO(Input, "GameController disconnected: {}",
                                         ControllerDisplayName(controller));
                                DetachController(controller);
                                GCController* replacement = FindBestController();
                                AttachController(replacement, false);
                            }
                        }];

    dispatch_async(dispatch_get_main_queue(), ^{
        ManagerState& m = GetManager();
        if (!m.initialized.load(std::memory_order_acquire)) {
            return;
        }
        m.battery_timer = [NSTimer scheduledTimerWithTimeInterval:30.0
                                                          repeats:YES
                                                            block:^(__unused NSTimer* timer) {
                                                                PollBatteryStatus();
                                                            }];
    });

    if (GCController* existing = FindBestController()) {
        AttachController(existing, false);
    }
}

void Shutdown() {
    ManagerState& manager = GetManager();
    if (!manager.initialized.exchange(false, std::memory_order_acq_rel)) {
        return;
    }

    NSNotificationCenter* center = [NSNotificationCenter defaultCenter];
    if (manager.connect_observer) {
        [center removeObserver:manager.connect_observer];
        manager.connect_observer = nil;
    }
    if (manager.disconnect_observer) {
        [center removeObserver:manager.disconnect_observer];
        manager.disconnect_observer = nil;
    }
    if (manager.battery_timer) {
        [manager.battery_timer invalidate];
        manager.battery_timer = nil;
    }

    GCController* controller = nil;
    {
        std::lock_guard lock{manager.mutex};
        controller = manager.active_controller;
        manager.active_controller = nil;
        StopHapticEngineLocked(manager);
        manager.live = {};
        manager.capture = {};
        manager.on_change = nil;
    }
    DetachController(controller);

    Input::UnregisterFactory<Input::ButtonDevice>("gc");
    Input::UnregisterFactory<Input::AnalogDevice>("gc");
    Input::UnregisterFactory<Input::MotionDevice>("gc");
    Input::UnregisterFactory<Input::TouchDevice>("gc");
}

bool HasConnectedController() {
    ManagerState& manager = GetManager();
    std::lock_guard lock{manager.mutex};
    return manager.live.connected;
}

ControllerStatus GetStatus() {
    ManagerState& manager = GetManager();
    std::lock_guard lock{manager.mutex};
    ControllerStatus status{};
    status.connected = manager.live.connected;
    status.name = manager.live.name;
    status.battery_level = manager.live.battery_level;
    status.battery_state = manager.live.battery_state;
    status.has_motion = manager.live.has_motion;
    status.has_touchpad = manager.live.has_touchpad;
    status.has_haptics = manager.live.has_haptics;
    return status;
}

bool TryBuildInputProfile(const std::unordered_map<std::string, std::string>& gamepad_overrides,
                          bool enable_motion, bool enable_touchpad,
                          Settings::InputProfile& out_profile) {
    bool connected = false;
    bool has_motion = false;
    bool has_touchpad = false;
    std::string controller_name;
    {
        ManagerState& manager = GetManager();
        std::lock_guard lock{manager.mutex};
        connected = manager.live.connected;
        has_motion = manager.live.has_motion;
        has_touchpad = manager.live.has_touchpad;
        controller_name = manager.live.name;
    }
    if (!connected) {
        return false;
    }

    out_profile = Settings::InputProfile{};
    out_profile.name = controller_name.empty() ? "Game Controller" : controller_name;

    // Positional mapping matches the 3DS diamond across DualSense, DualShock 4, Xbox, and Switch Pro.
    out_profile.buttons[Settings::NativeButton::A] = MakeButtonParam("button_b");
    out_profile.buttons[Settings::NativeButton::B] = MakeButtonParam("button_a");
    out_profile.buttons[Settings::NativeButton::X] = MakeButtonParam("button_y");
    out_profile.buttons[Settings::NativeButton::Y] = MakeButtonParam("button_x");
    out_profile.buttons[Settings::NativeButton::Up] = MakeButtonParam("dpad_up");
    out_profile.buttons[Settings::NativeButton::Down] = MakeButtonParam("dpad_down");
    out_profile.buttons[Settings::NativeButton::Left] = MakeButtonParam("dpad_left");
    out_profile.buttons[Settings::NativeButton::Right] = MakeButtonParam("dpad_right");
    out_profile.buttons[Settings::NativeButton::L] = MakeButtonParam("left_shoulder");
    out_profile.buttons[Settings::NativeButton::R] = MakeButtonParam("right_shoulder");
    out_profile.buttons[Settings::NativeButton::ZL] = MakeButtonParam("left_trigger");
    out_profile.buttons[Settings::NativeButton::ZR] = MakeButtonParam("right_trigger");
    out_profile.buttons[Settings::NativeButton::Start] = MakeButtonParam("menu");
    out_profile.buttons[Settings::NativeButton::Select] = MakeButtonParam("options");
    out_profile.buttons[Settings::NativeButton::Home] = MakeButtonParam("home");

    out_profile.analogs[Settings::NativeAnalog::CirclePad] = MakeAnalogParam("left_stick");
    out_profile.analogs[Settings::NativeAnalog::CStick] = MakeAnalogParam("right_stick");

    auto find_gc_override = [&](const char* cid) -> std::string {
        const auto it = gamepad_overrides.find(cid);
        if (it == gamepad_overrides.end() || it->second.empty()) {
            return {};
        }
        const Common::ParamPackage pkg(it->second);
        if (pkg.Get("engine", "") != "gc") {
            return {};
        }
        return it->second;
    };

    constexpr std::array<std::pair<const char*, Settings::NativeButton::Values>, 15> kButtonIDs{{
        {"button_a", Settings::NativeButton::A},
        {"button_b", Settings::NativeButton::B},
        {"button_x", Settings::NativeButton::X},
        {"button_y", Settings::NativeButton::Y},
        {"button_l", Settings::NativeButton::L},
        {"button_r", Settings::NativeButton::R},
        {"button_zl", Settings::NativeButton::ZL},
        {"button_zr", Settings::NativeButton::ZR},
        {"button_up", Settings::NativeButton::Up},
        {"button_down", Settings::NativeButton::Down},
        {"button_left", Settings::NativeButton::Left},
        {"button_right", Settings::NativeButton::Right},
        {"button_start", Settings::NativeButton::Start},
        {"button_select", Settings::NativeButton::Select},
        {"button_home", Settings::NativeButton::Home},
    }};
    for (const auto& [cid, native_btn] : kButtonIDs) {
        if (std::string ov = find_gc_override(cid); !ov.empty()) {
            out_profile.buttons[native_btn] = std::move(ov);
        }
    }

    const std::string c_up = find_gc_override("circle_up");
    const std::string c_down = find_gc_override("circle_down");
    const std::string c_left = find_gc_override("circle_left");
    const std::string c_right = find_gc_override("circle_right");
    if (!c_up.empty() || !c_down.empty() || !c_left.empty() || !c_right.empty()) {
        auto make_axis_fallback = [](const char* axis, const char* dir) {
            return Common::ParamPackage{
                {"engine", "gc"},
                {"axis", axis},
                {"direction", dir},
                {"threshold", std::to_string(kTriggerThreshold)},
            }
                .Serialize();
        };
        Common::ParamPackage circle_pkg{
            {"engine", "analog_from_button"},
            {"up", !c_up.empty() ? c_up : make_axis_fallback("left_stick_y", "+")},
            {"down", !c_down.empty() ? c_down : make_axis_fallback("left_stick_y", "-")},
            {"left", !c_left.empty() ? c_left : make_axis_fallback("left_stick_x", "-")},
            {"right", !c_right.empty() ? c_right : make_axis_fallback("left_stick_x", "+")},
            {"modifier_scale", "0.5"},
        };
        out_profile.analogs[Settings::NativeAnalog::CirclePad] = circle_pkg.Serialize();
    }

    out_profile.motion_device = (enable_motion && has_motion) ? "engine:gc" : "engine:motion_emu";
    out_profile.touch_device = "engine:emu_window";
    if (enable_touchpad && has_touchpad) {
        out_profile.controller_touch_device = "engine:gc";
        out_profile.use_touchpad = true;
    } else {
        out_profile.controller_touch_device.clear();
        out_profile.use_touchpad = false;
    }
    return true;
}

void SetMotionSensorsActive(bool active) {
    ManagerState& manager = GetManager();
    manager.motion_sensors_requested.store(active, std::memory_order_release);
    GCController* controller = nil;
    {
        std::lock_guard lock{manager.mutex};
        controller = manager.active_controller;
    }
    ApplyMotionSensorState(controller);
}

void SetHapticsEnabled(bool enabled) {
    ManagerState& manager = GetManager();
    manager.haptics_enabled.store(enabled, std::memory_order_release);
    if (!enabled) {
        std::lock_guard lock{manager.mutex};
        StopHapticEngineLocked(manager);
    }
}

void PlayHapticPulse(float intensity, float sharpness, float duration_seconds) {
    ManagerState& manager = GetManager();
    CHHapticEngine* engine = EnsureHapticEngine(manager);
    if (!engine) {
        return;
    }
    const float clamped_intensity = std::clamp(intensity, 0.0f, 1.0f);
    const float clamped_sharpness = std::clamp(sharpness, 0.0f, 1.0f);
    const NSTimeInterval clamped_duration = std::clamp(static_cast<double>(duration_seconds), 0.02, 1.0);

    CHHapticEventParameter* p_intensity =
        [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticIntensity
                                                      value:clamped_intensity];
    CHHapticEventParameter* p_sharpness =
        [[CHHapticEventParameter alloc] initWithParameterID:CHHapticEventParameterIDHapticSharpness
                                                      value:clamped_sharpness];
    CHHapticEvent* event =
        [[CHHapticEvent alloc] initWithEventType:CHHapticEventTypeHapticContinuous
                                      parameters:@[p_intensity, p_sharpness]
                                    relativeTime:0.0
                                        duration:clamped_duration];
    NSError* error = nil;
    CHHapticPattern* pattern = [[CHHapticPattern alloc] initWithEvents:@[event]
                                                            parameters:@[]
                                                                 error:&error];
    if (!pattern) {
        LOG_WARNING(Input, "GameController: Failed to build haptic pattern: {}",
                    error ? error.localizedDescription.UTF8String : "unknown");
        return;
    }
    id<CHHapticPatternPlayer> player = [engine createPlayerWithPattern:pattern error:&error];
    if (!player) {
        LOG_WARNING(Input, "GameController: Failed to create haptic player: {}",
                    error ? error.localizedDescription.UTF8String : "unknown");
        return;
    }
    [player startAtTime:CHHapticTimeImmediate error:&error];
    if (error) {
        LOG_WARNING(Input, "GameController: Failed to play haptic pulse: {}",
                    error.localizedDescription.UTF8String);
    }
}

void PlayConfirmationHaptic() {
    PlayHapticPulse(0.45f, 0.70f, 0.08f);
}

void BeginInputCapture() {
    ManagerState& manager = GetManager();
    std::lock_guard lock{manager.mutex};
    manager.capture = {};
    manager.capture.active = true;
    if (manager.live.connected) {
        manager.capture.baseline_buttons = manager.live.buttons;
        manager.capture.baseline_lx = manager.live.left_stick_x;
        manager.capture.baseline_ly = manager.live.left_stick_y;
        manager.capture.baseline_rx = manager.live.right_stick_x;
        manager.capture.baseline_ry = manager.live.right_stick_y;
        manager.capture.has_baseline = true;
    }
}

Common::ParamPackage PollInputCapture() {
    ManagerState& manager = GetManager();
    std::lock_guard lock{manager.mutex};
    if (!manager.capture.active || !manager.capture.pending.has_value()) {
        return {};
    }
    Common::ParamPackage result = std::move(*manager.capture.pending);
    manager.capture.pending.reset();
    return result;
}

void CancelInputCapture() {
    ManagerState& manager = GetManager();
    std::lock_guard lock{manager.mutex};
    manager.capture = {};
}

std::string ButtonToText(const Common::ParamPackage& param) {
    bool is_ps = false;
    bool is_nintendo = false;
    {
        ManagerState& manager = GetManager();
        std::lock_guard lock{manager.mutex};
        is_ps = manager.live.is_playstation;
        is_nintendo = manager.live.is_nintendo;
    }

    if (param.Has("button")) {
        const std::string btn = param.Get("button", "");
        if (btn == "button_a") return is_ps ? "✕" : (is_nintendo ? "B" : "A");
        if (btn == "button_b") return is_ps ? "○" : (is_nintendo ? "A" : "B");
        if (btn == "button_x") return is_ps ? "□" : (is_nintendo ? "Y" : "X");
        if (btn == "button_y") return is_ps ? "△" : (is_nintendo ? "X" : "Y");
        if (btn == "dpad_up") return "D-Pad ↑";
        if (btn == "dpad_down") return "D-Pad ↓";
        if (btn == "dpad_left") return "D-Pad ←";
        if (btn == "dpad_right") return "D-Pad →";
        if (btn == "left_shoulder") return is_ps ? "L1" : (is_nintendo ? "L" : "LB");
        if (btn == "right_shoulder") return is_ps ? "R1" : (is_nintendo ? "R" : "RB");
        if (btn == "left_trigger") return is_ps ? "L2" : (is_nintendo ? "ZL" : "LT");
        if (btn == "right_trigger") return is_ps ? "R2" : (is_nintendo ? "ZR" : "RT");
        if (btn == "menu") return is_ps ? "Options" : (is_nintendo ? "+" : "Menu");
        if (btn == "options") return is_ps ? "Create" : (is_nintendo ? "−" : "View");
        if (btn == "home") return is_ps ? "PS" : (is_nintendo ? "Home" : "Guide");
        if (btn == "left_thumbstick_button") return "L3";
        if (btn == "right_thumbstick_button") return "R3";
        if (btn == "touchpad_button") return "Touchpad";
        return btn;
    }

    if (param.Has("axis")) {
        const std::string axis = param.Get("axis", "");
        const std::string dir = param.Get("direction", "+");
        if (axis == "left_stick_y") return dir == "-" ? "L-Stick ↓" : "L-Stick ↑";
        if (axis == "left_stick_x") return dir == "-" ? "L-Stick ←" : "L-Stick →";
        if (axis == "right_stick_y") return dir == "-" ? "R-Stick ↓" : "R-Stick ↑";
        if (axis == "right_stick_x") return dir == "-" ? "R-Stick ←" : "R-Stick →";
        return axis + dir;
    }

    return "[unknown]";
}

std::string AnalogToText(const Common::ParamPackage& param, const std::string& dir) {
    if (param.Get("engine", "") == "analog_from_button") {
        return ButtonToText(Common::ParamPackage{param.Get(dir, "")});
    }
    const std::string stick = param.Get("stick", "left_stick");
    const bool is_right = (stick == "right_stick");
    if (dir == "up") return is_right ? "R-Stick ↑" : "L-Stick ↑";
    if (dir == "down") return is_right ? "R-Stick ↓" : "L-Stick ↓";
    if (dir == "left") return is_right ? "R-Stick ←" : "L-Stick ←";
    if (dir == "right") return is_right ? "R-Stick →" : "L-Stick →";
    if (dir == "modifier") return "[unused]";
    return "[unknown]";
}

} // namespace FujiGameController
