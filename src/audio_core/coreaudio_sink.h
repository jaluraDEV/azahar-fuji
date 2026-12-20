// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#pragma once

#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>
#include "audio_core/sink.h"

namespace AudioCore {

/// Native macOS audio sink backed directly by AudioToolbox (`kAudioUnitSubType_DefaultOutput` /
/// `kAudioUnitSubType_HALOutput`) with automatic system-default switching and device hot-plugging.
class CoreAudioSink final : public Sink {
public:
    explicit CoreAudioSink(std::string_view device_name);
    ~CoreAudioSink() override;

    unsigned int GetNativeSampleRate() const override;

    void SetCallback(std::function<void(s16*, std::size_t)> cb) override;

    void SetPaused(bool paused) override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl;
};

/// Lists currently available macOS audio output devices by friendly name.
std::vector<std::string> ListCoreAudioSinkDevices();

/// Returns the friendly name and nominal sample rate (Hz) of the current default output device
/// (or the named device if found). Returns `{ "", 0.0 }` on failure.
std::pair<std::string, double> GetCoreAudioDeviceInfo(std::string_view target_device_name);

} // namespace AudioCore
