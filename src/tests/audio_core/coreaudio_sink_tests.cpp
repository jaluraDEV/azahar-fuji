// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <catch2/catch_test_macros.hpp>

#include "audio_core/audio_types.h"
#include "audio_core/coreaudio_sink.h"
#include "audio_core/sink_details.h"

TEST_CASE("CoreAudio sink is selected by Auto and exposes output info", "[audio][coreaudio]") {
    const auto& details = AudioCore::GetSinkDetails(AudioCore::SinkType::Auto);
    REQUIRE(details.type == AudioCore::SinkType::CoreAudio);
    REQUIRE(details.name == "CoreAudio");

    const auto devices = AudioCore::ListCoreAudioSinkDevices();
    if (devices.empty()) {
        SUCCEED("No audio output devices available on host; skipping live stream check.");
        return;
    }

    const auto [name, sample_rate] = AudioCore::GetCoreAudioDeviceInfo("Auto");
    REQUIRE(!name.empty());
    REQUIRE(sample_rate > 0.0);
}

TEST_CASE("CoreAudio sink streams silence cleanly and supports pause/resume",
          "[audio][coreaudio]") {
    if (AudioCore::ListCoreAudioSinkDevices().empty()) {
        SUCCEED("No audio output devices available on host; skipping live stream check.");
        return;
    }

    std::atomic<std::size_t> callback_calls{0};
    std::atomic<std::size_t> frames_pulled{0};

    {
        AudioCore::CoreAudioSink sink("Auto");
        REQUIRE(sink.GetNativeSampleRate() == static_cast<unsigned int>(AudioCore::native_sample_rate));

        sink.SetCallback([&](s16* buffer, std::size_t num_frames) {
            std::memset(buffer, 0, num_frames * 2 * sizeof(s16));
            frames_pulled.fetch_add(num_frames, std::memory_order_relaxed);
            callback_calls.fetch_add(1, std::memory_order_relaxed);
        });

        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (callback_calls.load(std::memory_order_acquire) == 0 &&
               std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }

        REQUIRE(callback_calls.load(std::memory_order_acquire) > 0);
        REQUIRE(frames_pulled.load(std::memory_order_acquire) > 0);

        sink.SetPaused(true);
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        const std::size_t paused_count = callback_calls.load(std::memory_order_acquire);
        std::this_thread::sleep_for(std::chrono::milliseconds(120));
        REQUIRE(callback_calls.load(std::memory_order_acquire) == paused_count);

        sink.SetPaused(false);
        const auto resume_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
        while (callback_calls.load(std::memory_order_acquire) == paused_count &&
               std::chrono::steady_clock::now() < resume_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        REQUIRE(callback_calls.load(std::memory_order_acquire) > paused_count);
    }
}
