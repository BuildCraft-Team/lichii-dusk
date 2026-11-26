// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <bit>
#include <climits>
#include <unordered_map>
#include <vector>

#include "common/alignment.h"
#include "common/common_types.h"

#include "video_core/vulkan_common/vulkan_memory_allocator.h"
#include "video_core/vulkan_common/vulkan_wrapper.h"

namespace Vulkan {

class Device;
class Scheduler;

struct StagingBufferRef {
    VkBuffer buffer;
    VkDeviceAddress device_address;
    VkDeviceSize offset;
    std::span<u8> mapped_span;
    MemoryUsage usage;
    u32 log2_level;
    u64 index;
};

class StagingBufferPool {
public:
    static constexpr size_t NUM_SYNCS = 16;
    static constexpr VkDeviceSize MAX_ALIGNMENT = 256;

    explicit StagingBufferPool(const Device& device, MemoryAllocator& memory_allocator,
                               Scheduler& scheduler);
    ~StagingBufferPool();

    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    StagingBufferRef Request(size_t size, MemoryUsage usage, bool deferred = false) {
        if (!deferred && usage == MemoryUsage::Upload) [[likely]] {
            const size_t next = iterator + size;
            if (next < region_end_limit) [[likely]] {
                const size_t offset = iterator;
                used_iterator = offset;
                free_iterator = (std::max)(free_iterator, next);
                iterator = Common::AlignUp(next, static_cast<size_t>(MAX_ALIGNMENT));
                return StagingBufferRef{
                    .buffer = stream_buffer_handle,
                    .device_address = stream_buffer_address,
                    .offset = static_cast<VkDeviceSize>(offset),
                    .mapped_span = stream_pointer.subspan(offset, size),
                    .usage{},
                    .log2_level{},
                    .index{},
                };
            }
            if (size <= region_size) [[likely]] {
                return GetStreamBufferSlow(size);
            }
        }
        return GetStagingBuffer(size, usage, deferred);
    }
    void FreeDeferred(StagingBufferRef& ref);

    [[nodiscard]] VkBuffer StreamBuf() const noexcept {
        return stream_buffer_handle;
    }

    void TickFrame();

    /// Out of device memory: waits for the submitted work without submitting, then frees every
    /// staging buffer the GPU is done with. Those handed out since the last submit stay.
    void ReleaseMemory();

    /// Bytes of the cached staging buffers of a kind, idle or in use (EDEN_NX2_MEM_TRACE).
    [[nodiscard]] u64 CachedBytes(MemoryUsage usage);

private:
    struct StreamBufferCommit {
        size_t upper_bound;
        u64 tick;
    };

    struct StagingBuffer {
        vk::Buffer buffer;
        VkDeviceAddress device_address;
        std::span<u8> mapped_span;
        MemoryUsage usage;
        u32 log2_level;
        u64 index;
        u64 tick = 0;

        StagingBufferRef Ref() const noexcept {
            return {
                .buffer = *buffer,
                .device_address = device_address,
                .offset = 0,
                .mapped_span = mapped_span,
                .usage = usage,
                .log2_level = log2_level,
                .index = index,
            };
        }
    };

    struct StagingBuffers {
        std::vector<StagingBuffer> entries;
        /// Handed out deferred, by index, until FreeDeferred: lookups don't scan them. Tens of
        /// thousands of copies of GPU-written command list pages stay held in Hyrule Warriors:
        /// Age of Imprisonment fights, which made each dispatch's copies scan them all.
        std::unordered_map<u64, StagingBuffer> deferred;
        size_t delete_index = 0;
        size_t iterate_index = 0;
    };

    static constexpr size_t NUM_LEVELS = sizeof(size_t) * CHAR_BIT;
    using StagingBuffersCache = std::array<StagingBuffers, NUM_LEVELS>;

    StagingBufferRef GetStreamBufferSlow(size_t size);

    bool AreRegionsActive(size_t region_begin, size_t region_end) const;

    StagingBufferRef GetStagingBuffer(size_t size, MemoryUsage usage, bool deferred = false);

    std::optional<StagingBufferRef> TryGetReservedBuffer(size_t size, MemoryUsage usage,
                                                         bool deferred);

    StagingBufferRef CreateStagingBuffer(size_t size, MemoryUsage usage, bool deferred);

    StagingBuffersCache& GetCache(MemoryUsage usage);

    void ReleaseCache(MemoryUsage usage);

    /// Frees every staging buffer the GPU is done with, of every kind (out of memory).
    void ReleaseIdleBuffers();

    void ReleaseLevel(StagingBuffersCache& cache, size_t log2);
    size_t Region(size_t iter) const noexcept {
        return region_is_pow2 ? (iter >> region_shift) : (iter / region_size);
    }
    void UpdateRegionEndLimit() noexcept {
        const size_t limit = (Region(used_iterator) + 1) * static_cast<size_t>(region_size);
        region_end_limit = (std::min)(limit, static_cast<size_t>(stream_buffer_size));
    }

    const Device& device;
    MemoryAllocator& memory_allocator;
    Scheduler& scheduler;

    vk::Buffer stream_buffer;
    VkBuffer stream_buffer_handle{VK_NULL_HANDLE};
    VkDeviceAddress stream_buffer_address{};
    std::span<u8> stream_pointer;
    VkDeviceSize stream_buffer_size;
    VkDeviceSize region_size;
    size_t region_end_limit = 0;
    u32 region_shift = 0;
    bool region_is_pow2 = false;

    size_t iterator = 0;
    size_t used_iterator = 0;
    size_t free_iterator = 0;
    std::array<u64, NUM_SYNCS> sync_ticks{};

    StagingBuffersCache device_local_cache;
    StagingBuffersCache upload_cache;
    StagingBuffersCache download_cache;

    size_t current_delete_level = 0;
    u64 buffer_index = 0;
    u64 unique_ids{};
};

} // namespace Vulkan
