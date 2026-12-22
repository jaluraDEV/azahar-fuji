// Copyright 2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_device.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"

namespace Metal {

struct StreamBuffer::Impl {
    id<MTLBuffer> buffer = nil;
};

StreamBuffer::StreamBuffer(const Device& device, Scheduler& scheduler_, u64 size,
                           std::string_view debug_name, bool cpu_cached)
    : impl{std::make_unique<Impl>()}, device_ptr{&device}, scheduler{scheduler_},
      buffer_size{Common::AlignUp(std::max<u64>(size, 4096), 4096)} {
    @autoreleasepool {
        if (!device.IsValid()) {
            return;
        }
        const MTLResourceOptions options =
            MTLResourceStorageModeShared |
            (cpu_cached ? MTLResourceCPUCacheModeDefaultCache : MTLResourceCPUCacheModeWriteCombined);
        impl->buffer = [device.GetDevice() newBufferWithLength:buffer_size options:options];
        if (!impl->buffer) {
            LOG_CRITICAL(Render_Metal, "Failed to allocate Metal StreamBuffer ({} bytes)",
                         buffer_size);
            return;
        }
        impl->buffer.label = [[NSString alloc] initWithBytes:debug_name.data()
                                                      length:debug_name.size()
                                                    encoding:NSUTF8StringEncoding];
        device.AddResidencyAllocation(impl->buffer);
        mapped_ptr = static_cast<u8*>([impl->buffer contents]);
    }
}

StreamBuffer::~StreamBuffer() {
    if (!watches.empty()) {
        scheduler.Wait(watches.back().tick);
        watches.clear();
    }
    if (device_ptr != nullptr && impl->buffer != nil) {
        device_ptr->RemoveResidencyAllocation(impl->buffer, 0);
    }
}

id<MTLBuffer> StreamBuffer::GetBuffer() const noexcept {
    return impl->buffer;
}

std::tuple<u8*, u64, bool> StreamBuffer::Map(u64 size, u64 alignment) {
    ASSERT_MSG(size <= buffer_size, "Requested StreamBuffer allocation {} exceeds buffer size {}",
               size, buffer_size);
    ASSERT(mapped_ptr != nullptr);

    const u64 align = std::max<u64>(alignment, 4);
    const u64 prev_offset = cursor % buffer_size;
    u64 aligned_cursor = Common::AlignUp(cursor, align);
    u64 offset = aligned_cursor % buffer_size;
    bool wrapped = false;

    if (offset + size > buffer_size) {
        // Advance monotonic cursor to the next page boundary (physical offset 0).
        aligned_cursor = (aligned_cursor - offset) + buffer_size;
        offset = 0;
        wrapped = true;
    } else if (offset < prev_offset) {
        wrapped = true;
    }

    while (!watches.empty()) {
        const Watch& front = watches.front();
        if (scheduler.IsFree(front.tick)) {
            watches.pop_front();
            continue;
        }
        if (aligned_cursor + size > front.start + buffer_size) {
            ++wait_stalls;
            scheduler.Wait(front.tick);
            watches.pop_front();
            wrapped = true;
            continue;
        }
        break;
    }

    if (wrapped) {
        ++wrap_count;
    }
    pending_cursor = aligned_cursor;
    pending_max_size = size;
    return {mapped_ptr + offset, offset, wrapped};
}

void StreamBuffer::Commit(u64 used_size) {
    ASSERT(used_size <= pending_max_size);
    if (used_size == 0) {
        return;
    }

    const u64 end_cursor = pending_cursor + used_size;
    const u64 tick = scheduler.CurrentTick();

    if (!watches.empty() && watches.back().tick == tick) {
        watches.back().end = end_cursor;
    } else {
        watches.push_back(Watch{
            .tick = tick,
            .start = pending_cursor,
            .end = end_cursor,
        });
    }

    cursor = end_cursor;
    pending_max_size = 0;
}

} // namespace Metal
