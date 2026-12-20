// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv3 or any later version
// Refer to the LICENSE.txt file included.

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <AudioToolbox/AudioToolbox.h>
#include <CoreAudio/CoreAudio.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dispatch/dispatch.h>

#include "audio_core/audio_types.h"
#include "audio_core/coreaudio_sink.h"
#include "common/logging/log.h"

namespace AudioCore {
namespace {

constexpr UInt32 kChannels = 2;
constexpr UInt32 kBytesPerFrame = kChannels * sizeof(s16);

std::string CFStringToUTF8(CFStringRef str) {
    if (!str) {
        return {};
    }
    const char* cstr = CFStringGetCStringPtr(str, kCFStringEncodingUTF8);
    if (cstr) {
        return std::string(cstr);
    }
    const CFIndex length = CFStringGetLength(str);
    const CFIndex max_size = CFStringGetMaximumSizeForEncoding(length, kCFStringEncodingUTF8) + 1;
    std::string result(static_cast<std::size_t>(max_size), '\0');
    if (CFStringGetCString(str, result.data(), max_size, kCFStringEncodingUTF8)) {
        result.resize(std::strlen(result.c_str()));
        return result;
    }
    return {};
}

bool DeviceHasOutputStreams(AudioObjectID device_id) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioDevicePropertyStreams,
        .mScope = kAudioObjectPropertyScopeOutput,
        .mElement = kAudioObjectPropertyElementMain,
    };
    UInt32 data_size = 0;
    const OSStatus status = AudioObjectGetPropertyDataSize(device_id, &addr, 0, nullptr, &data_size);
    return status == noErr && data_size > 0;
}

std::string GetDeviceName(AudioObjectID device_id) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioObjectPropertyName,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    CFStringRef name_ref = nullptr;
    UInt32 data_size = sizeof(name_ref);
    const OSStatus status =
        AudioObjectGetPropertyData(device_id, &addr, 0, nullptr, &data_size, &name_ref);
    if (status != noErr || !name_ref) {
        return {};
    }
    std::string name = CFStringToUTF8(name_ref);
    CFRelease(name_ref);
    return name;
}

double GetDeviceSampleRate(AudioObjectID device_id) {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioDevicePropertyNominalSampleRate,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    Float64 sample_rate = 0.0;
    UInt32 data_size = sizeof(sample_rate);
    const OSStatus status =
        AudioObjectGetPropertyData(device_id, &addr, 0, nullptr, &data_size, &sample_rate);
    if (status != noErr) {
        return 0.0;
    }
    return static_cast<double>(sample_rate);
}

AudioObjectID GetDefaultOutputDeviceID() {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    AudioObjectID device_id = kAudioObjectUnknown;
    UInt32 data_size = sizeof(device_id);
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size,
                                   &device_id) != noErr) {
        return kAudioObjectUnknown;
    }
    return device_id;
}

std::vector<AudioObjectID> EnumerateOutputDeviceIDs() {
    AudioObjectPropertyAddress addr = {
        .mSelector = kAudioHardwarePropertyDevices,
        .mScope = kAudioObjectPropertyScopeGlobal,
        .mElement = kAudioObjectPropertyElementMain,
    };
    UInt32 data_size = 0;
    if (AudioObjectGetPropertyDataSize(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size) !=
            noErr ||
        data_size == 0) {
        return {};
    }
    const std::size_t count = data_size / sizeof(AudioObjectID);
    std::vector<AudioObjectID> all_devices(count);
    if (AudioObjectGetPropertyData(kAudioObjectSystemObject, &addr, 0, nullptr, &data_size,
                                   all_devices.data()) != noErr) {
        return {};
    }
    std::vector<AudioObjectID> output_devices;
    output_devices.reserve(all_devices.size());
    for (AudioObjectID id : all_devices) {
        if (DeviceHasOutputStreams(id)) {
            output_devices.push_back(id);
        }
    }
    return output_devices;
}

AudioObjectID FindOutputDeviceByName(std::string_view target_name) {
    if (target_name.empty() || target_name == auto_device_name) {
        return kAudioObjectUnknown;
    }
    for (AudioObjectID id : EnumerateOutputDeviceIDs()) {
        if (GetDeviceName(id) == target_name) {
            return id;
        }
    }
    return kAudioObjectUnknown;
}

AudioStreamBasicDescription MakeClientStreamFormat() {
    AudioStreamBasicDescription desc{};
    desc.mSampleRate = static_cast<Float64>(native_sample_rate);
    desc.mFormatID = kAudioFormatLinearPCM;
    desc.mFormatFlags = kAudioFormatFlagIsSignedInteger | kAudioFormatFlagIsPacked;
    desc.mFramesPerPacket = 1;
    desc.mChannelsPerFrame = kChannels;
    desc.mBitsPerChannel = 16;
    desc.mBytesPerFrame = kBytesPerFrame;
    desc.mBytesPerPacket = kBytesPerFrame;
    return desc;
}

} // namespace

struct CoreAudioSink::Impl {
    std::string target_device_name;
    bool use_auto_device = true;

    std::mutex lifecycle_mutex;
    AudioComponentInstance audio_unit = nullptr;
    AudioObjectID bound_device_id = kAudioObjectUnknown;
    bool is_using_default_unit = true;
    bool unit_running = false;
    bool paused = false;

    // Wait-free callback publishing for the real-time CoreAudio IOProc.
    std::function<void(s16*, std::size_t)> callback;
    std::atomic<bool> callback_ready{false};
    std::atomic<bool> shutting_down{false};

    dispatch_queue_t reconfig_queue = nullptr;
    bool devices_listener_installed = false;
    bool default_device_listener_installed = false;
    std::atomic<bool> shutting_down_listeners{false};

    static void NoopDrain(void* /*ctx*/) {}

    static void ReconfigDevicesWork(void* ctx) {
        auto* raw_self = static_cast<Impl*>(ctx);
        if (raw_self->shutting_down_listeners.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard lock{raw_self->lifecycle_mutex};
        if (raw_self->shutting_down.load(std::memory_order_acquire)) {
            return;
        }
        const AudioObjectID found = FindOutputDeviceByName(raw_self->target_device_name);
        const bool need_switch =
            (found != kAudioObjectUnknown && found != raw_self->bound_device_id) ||
            (found == kAudioObjectUnknown && !raw_self->is_using_default_unit);
        if (need_switch) {
            LOG_INFO(Audio_Sink, "CoreAudio: Output device topology changed, rebinding '{}'",
                     raw_self->target_device_name);
            raw_self->CreateAndStartAudioUnitLocked();
        }
    }

    static void ReconfigDefaultWork(void* ctx) {
        auto* raw_self = static_cast<Impl*>(ctx);
        if (raw_self->shutting_down_listeners.load(std::memory_order_acquire)) {
            return;
        }
        std::lock_guard lock{raw_self->lifecycle_mutex};
        if (raw_self->shutting_down.load(std::memory_order_acquire)) {
            return;
        }
        const AudioObjectID new_default = GetDefaultOutputDeviceID();
        if (new_default != raw_self->bound_device_id) {
            raw_self->bound_device_id = new_default;
            LOG_INFO(Audio_Sink, "CoreAudio: Default output switched to '{}' ({:.0f}Hz)",
                     GetDeviceName(new_default), GetDeviceSampleRate(new_default));
        }
    }

    static OSStatus DevicesListenerProc(AudioObjectID /*object_id*/,
                                        UInt32 /*num_addresses*/,
                                        const AudioObjectPropertyAddress* /*addresses*/,
                                        void* client_data) {
        auto* raw_self = static_cast<Impl*>(client_data);
        if (!raw_self || raw_self->shutting_down_listeners.load(std::memory_order_acquire)) {
            return noErr;
        }
        if (raw_self->reconfig_queue) {
            dispatch_async_f(raw_self->reconfig_queue, raw_self, &Impl::ReconfigDevicesWork);
        }
        return noErr;
    }

    static OSStatus DefaultDeviceListenerProc(AudioObjectID /*object_id*/,
                                              UInt32 /*num_addresses*/,
                                              const AudioObjectPropertyAddress* /*addresses*/,
                                              void* client_data) {
        auto* raw_self = static_cast<Impl*>(client_data);
        if (!raw_self || raw_self->shutting_down_listeners.load(std::memory_order_acquire)) {
            return noErr;
        }
        if (raw_self->reconfig_queue) {
            dispatch_async_f(raw_self->reconfig_queue, raw_self, &Impl::ReconfigDefaultWork);
        }
        return noErr;
    }

    static OSStatus RenderCallback(void* in_ref_con,
                                   AudioUnitRenderActionFlags* io_action_flags,
                                   const AudioTimeStamp* in_time_stamp,
                                   UInt32 in_bus_number,
                                   UInt32 in_number_frames,
                                   AudioBufferList* io_data) {
        auto* self = static_cast<Impl*>(in_ref_con);
        if (!io_data || io_data->mNumberBuffers == 0) {
            return noErr;
        }

        const bool ready = self && !self->shutting_down.load(std::memory_order_acquire) &&
                           self->callback_ready.load(std::memory_order_acquire);

        if (!ready) {
            for (UInt32 i = 0; i < io_data->mNumberBuffers; ++i) {
                if (io_data->mBuffers[i].mData && io_data->mBuffers[i].mDataByteSize > 0) {
                    std::memset(io_data->mBuffers[i].mData, 0, io_data->mBuffers[i].mDataByteSize);
                }
            }
            if (io_action_flags) {
                *io_action_flags |= kAudioUnitRenderAction_OutputIsSilence;
            }
            return noErr;
        }

        auto& out_buf = io_data->mBuffers[0];
        if (!out_buf.mData || out_buf.mDataByteSize < in_number_frames * kBytesPerFrame) {
            if (out_buf.mData && out_buf.mDataByteSize > 0) {
                std::memset(out_buf.mData, 0, out_buf.mDataByteSize);
            }
            if (io_action_flags) {
                *io_action_flags |= kAudioUnitRenderAction_OutputIsSilence;
            }
            return noErr;
        }

        self->callback(static_cast<s16*>(out_buf.mData), static_cast<std::size_t>(in_number_frames));

        for (UInt32 i = 1; i < io_data->mNumberBuffers; ++i) {
            if (io_data->mBuffers[i].mData && io_data->mBuffers[i].mDataByteSize > 0) {
                std::memset(io_data->mBuffers[i].mData, 0, io_data->mBuffers[i].mDataByteSize);
            }
        }
        return noErr;
    }

    void DestroyAudioUnitLocked() {
        if (audio_unit) {
            if (unit_running) {
                AudioOutputUnitStop(audio_unit);
                unit_running = false;
            }
            AudioUnitUninitialize(audio_unit);
            AudioComponentInstanceDispose(audio_unit);
            audio_unit = nullptr;
        }
        bound_device_id = kAudioObjectUnknown;
    }

    bool CreateAndStartAudioUnitLocked() {
        DestroyAudioUnitLocked();

        const AudioObjectID desired_device =
            use_auto_device ? kAudioObjectUnknown : FindOutputDeviceByName(target_device_name);
        const bool bind_specific_device = (desired_device != kAudioObjectUnknown);

        AudioComponentDescription comp_desc{};
        comp_desc.componentType = kAudioUnitType_Output;
        comp_desc.componentSubType =
            bind_specific_device ? kAudioUnitSubType_HALOutput : kAudioUnitSubType_DefaultOutput;
        comp_desc.componentManufacturer = kAudioUnitManufacturer_Apple;

        AudioComponent component = AudioComponentFindNext(nullptr, &comp_desc);
        if (!component) {
            LOG_CRITICAL(Audio_Sink, "CoreAudio: AudioComponentFindNext failed");
            return false;
        }

        AudioComponentInstance unit = nullptr;
        OSStatus status = AudioComponentInstanceNew(component, &unit);
        if (status != noErr || !unit) {
            LOG_CRITICAL(Audio_Sink, "CoreAudio: AudioComponentInstanceNew failed ({})", status);
            return false;
        }

        if (bind_specific_device) {
            UInt32 enable_output = 1;
            status = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_EnableIO,
                                          kAudioUnitScope_Output, 0, &enable_output,
                                          sizeof(enable_output));
            if (status != noErr) {
                LOG_WARNING(Audio_Sink, "CoreAudio: EnableIO(output) failed ({})", status);
            }
            UInt32 disable_input = 0;
            status = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_EnableIO,
                                          kAudioUnitScope_Input, 1, &disable_input,
                                          sizeof(disable_input));
            if (status != noErr) {
                LOG_WARNING(Audio_Sink, "CoreAudio: EnableIO(input=0) failed ({})", status);
            }
            AudioDeviceID device_id = desired_device;
            status = AudioUnitSetProperty(unit, kAudioOutputUnitProperty_CurrentDevice,
                                          kAudioUnitScope_Global, 0, &device_id, sizeof(device_id));
            if (status != noErr) {
                LOG_WARNING(Audio_Sink,
                            "CoreAudio: Failed to bind device '{}' ({}), falling back to default",
                            target_device_name, status);
                AudioComponentInstanceDispose(unit);
                comp_desc.componentSubType = kAudioUnitSubType_DefaultOutput;
                component = AudioComponentFindNext(nullptr, &comp_desc);
                if (!component || AudioComponentInstanceNew(component, &unit) != noErr || !unit) {
                    LOG_CRITICAL(Audio_Sink, "CoreAudio: Fallback DefaultOutput creation failed");
                    return false;
                }
                is_using_default_unit = true;
                bound_device_id = GetDefaultOutputDeviceID();
            } else {
                is_using_default_unit = false;
                bound_device_id = desired_device;
            }
        } else {
            is_using_default_unit = true;
            bound_device_id = GetDefaultOutputDeviceID();
        }

        const AudioStreamBasicDescription format = MakeClientStreamFormat();
        status = AudioUnitSetProperty(unit, kAudioUnitProperty_StreamFormat, kAudioUnitScope_Input,
                                      0, &format, sizeof(format));
        if (status != noErr) {
            LOG_CRITICAL(Audio_Sink, "CoreAudio: Failed to set S16 stereo {}Hz format ({})",
                         native_sample_rate, status);
            AudioComponentInstanceDispose(unit);
            return false;
        }

        AURenderCallbackStruct cb_struct{};
        cb_struct.inputProc = &Impl::RenderCallback;
        cb_struct.inputProcRefCon = this;
        status = AudioUnitSetProperty(unit, kAudioUnitProperty_SetRenderCallback,
                                      kAudioUnitScope_Input, 0, &cb_struct, sizeof(cb_struct));
        if (status != noErr) {
            LOG_CRITICAL(Audio_Sink, "CoreAudio: Failed to set render callback ({})", status);
            AudioComponentInstanceDispose(unit);
            return false;
        }

        status = AudioUnitInitialize(unit);
        if (status != noErr) {
            LOG_CRITICAL(Audio_Sink, "CoreAudio: AudioUnitInitialize failed ({})", status);
            AudioComponentInstanceDispose(unit);
            return false;
        }

        audio_unit = unit;
        if (!paused) {
            status = AudioOutputUnitStart(audio_unit);
            if (status != noErr) {
                LOG_CRITICAL(Audio_Sink, "CoreAudio: AudioOutputUnitStart failed ({})", status);
                DestroyAudioUnitLocked();
                return false;
            }
            unit_running = true;
        }

        const std::string active_name =
            bound_device_id != kAudioObjectUnknown ? GetDeviceName(bound_device_id) : "Default";
        const double active_rate =
            bound_device_id != kAudioObjectUnknown ? GetDeviceSampleRate(bound_device_id) : 0.0;
        LOG_INFO(Audio_Sink,
                 "CoreAudio Audio Stream Started (device='{}', hw_rate={:.0f}Hz, client_rate={}Hz, auto={})",
                 active_name, active_rate, native_sample_rate, is_using_default_unit);
        return true;
    }

    void InstallListeners() {
        reconfig_queue =
            dispatch_queue_create("io.github.azahar-fuji.coreaudio-reconfig", DISPATCH_QUEUE_SERIAL);

        if (!use_auto_device) {
            AudioObjectPropertyAddress devices_addr = {
                .mSelector = kAudioHardwarePropertyDevices,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            if (AudioObjectAddPropertyListener(kAudioObjectSystemObject, &devices_addr,
                                               &Impl::DevicesListenerProc, this) == noErr) {
                devices_listener_installed = true;
            }
        } else {
            AudioObjectPropertyAddress default_addr = {
                .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            if (AudioObjectAddPropertyListener(kAudioObjectSystemObject, &default_addr,
                                               &Impl::DefaultDeviceListenerProc, this) == noErr) {
                default_device_listener_installed = true;
            }
        }
    }

    void RemoveListeners() {
        shutting_down_listeners.store(true, std::memory_order_release);
        if (devices_listener_installed) {
            AudioObjectPropertyAddress devices_addr = {
                .mSelector = kAudioHardwarePropertyDevices,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &devices_addr,
                                              &Impl::DevicesListenerProc, this);
            devices_listener_installed = false;
        }
        if (default_device_listener_installed) {
            AudioObjectPropertyAddress default_addr = {
                .mSelector = kAudioHardwarePropertyDefaultOutputDevice,
                .mScope = kAudioObjectPropertyScopeGlobal,
                .mElement = kAudioObjectPropertyElementMain,
            };
            AudioObjectRemovePropertyListener(kAudioObjectSystemObject, &default_addr,
                                              &Impl::DefaultDeviceListenerProc, this);
            default_device_listener_installed = false;
        }
        if (reconfig_queue) {
            dispatch_sync_f(reconfig_queue, nullptr, &Impl::NoopDrain);
            dispatch_release(reconfig_queue);
            reconfig_queue = nullptr;
        }
    }
};

CoreAudioSink::CoreAudioSink(std::string_view device_name) : impl(std::make_unique<Impl>()) {
    impl->target_device_name = std::string(device_name);
    impl->use_auto_device =
        impl->target_device_name.empty() || impl->target_device_name == auto_device_name;
    {
        std::lock_guard lock{impl->lifecycle_mutex};
        impl->CreateAndStartAudioUnitLocked();
    }
    impl->InstallListeners();
}

CoreAudioSink::~CoreAudioSink() {
    impl->shutting_down.store(true, std::memory_order_release);
    impl->RemoveListeners();
    std::lock_guard lock{impl->lifecycle_mutex};
    impl->DestroyAudioUnitLocked();
    impl->callback_ready.store(false, std::memory_order_release);
    LOG_INFO(Audio_Sink, "CoreAudio Audio Stream Stopped");
}

unsigned int CoreAudioSink::GetNativeSampleRate() const {
    return native_sample_rate;
}

void CoreAudioSink::SetCallback(std::function<void(s16*, std::size_t)> cb) {
    impl->callback = std::move(cb);
    impl->callback_ready.store(static_cast<bool>(impl->callback), std::memory_order_release);
}

void CoreAudioSink::SetPaused(bool paused) {
    std::lock_guard lock{impl->lifecycle_mutex};
    if (impl->paused == paused) {
        return;
    }
    impl->paused = paused;
    if (!impl->audio_unit) {
        return;
    }
    if (paused) {
        if (impl->unit_running) {
            const OSStatus status = AudioOutputUnitStop(impl->audio_unit);
            if (status != noErr) {
                LOG_ERROR(Audio_Sink, "CoreAudio: AudioOutputUnitStop failed ({})", status);
            }
            impl->unit_running = false;
        }
    } else if (!impl->unit_running) {
        const OSStatus status = AudioOutputUnitStart(impl->audio_unit);
        if (status != noErr) {
            LOG_ERROR(Audio_Sink, "CoreAudio: AudioOutputUnitStart failed ({})", status);
        } else {
            impl->unit_running = true;
        }
    }
}

std::vector<std::string> ListCoreAudioSinkDevices() {
    std::vector<std::string> result;
    for (AudioObjectID id : EnumerateOutputDeviceIDs()) {
        std::string name = GetDeviceName(id);
        if (!name.empty()) {
            result.push_back(std::move(name));
        }
    }
    return result;
}

std::pair<std::string, double> GetCoreAudioDeviceInfo(std::string_view target_device_name) {
    AudioObjectID device_id = kAudioObjectUnknown;
    if (!target_device_name.empty() && target_device_name != auto_device_name) {
        device_id = FindOutputDeviceByName(target_device_name);
    }
    if (device_id == kAudioObjectUnknown) {
        device_id = GetDefaultOutputDeviceID();
    }
    if (device_id == kAudioObjectUnknown) {
        return {};
    }
    return {GetDeviceName(device_id), GetDeviceSampleRate(device_id)};
}

} // namespace AudioCore
