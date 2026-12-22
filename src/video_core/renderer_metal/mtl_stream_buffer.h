// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <deque>
#include <memory>
#include <string_view>
#include <tuple>
#include "common/common_types.h"

#ifdef __OBJC__
#import <Metal/Metal.h>
#endif

namespace Metal {

class Device;
class Scheduler;

class StreamBuffer {
public:
    explicit StreamBuffer(const Device& device, Scheduler& scheduler, u64 size,
                          std::string_view debug_name = "StreamBuffer", bool cpu_cached = false);
    ~StreamBuffer();

    StreamBuffer(const StreamBuffer&) = delete;
    StreamBuffer& operator=(const StreamBuffer&) = delete;

    /// Reserves `size` bytes aligned to `alignment`, returning {mapped_ptr, gpu_offset, wrapped}.
    [[nodiscard]] std::tuple<u8*, u64, bool> Map(u64 size, u64 alignment = 0);

    /// Commits `used_size` bytes from the most recent Map() call and records a GPU watch.
    void Commit(u64 used_size);

    [[nodiscard]] u64 GetSize() const noexcept {
        return buffer_size;
    }

    [[nodiscard]] u64 GetWaitStalls() const noexcept {
        return wait_stalls;
    }

    [[nodiscard]] u64 GetWrapCount() const noexcept {
        return wrap_count;
    }

    [[nodiscard]] u64 GetCursor() const noexcept {
        return cursor;
    }

#ifdef __OBJC__
    [[nodiscard]] id<MTLBuffer> GetBuffer() const noexcept;
#endif

private:
    struct Watch {
        u64 tick;
        u64 start;
        u64 end;
    };

    struct Impl;
    std::unique_ptr<Impl> impl;

    const Device* device_ptr = nullptr;
    Scheduler& scheduler;
    u64 buffer_size = 0;
    u8* mapped_ptr = nullptr;
    u64 cursor = 0;
    u64 pending_cursor = 0;
    u64 pending_max_size = 0;
    u64 wait_stalls = 0;
    u64 wrap_count = 0;
    std::deque<Watch> watches;
};

} // namespace Metal
