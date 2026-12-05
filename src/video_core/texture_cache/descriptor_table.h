// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <cstring>
#include <span>
#include <vector>
#if defined(__AVX2__)
#include <immintrin.h>
#endif

#include "common/alignment.h"
#include "common/common_types.h"
#include "common/div_ceil.h"
#include "common/assert.h"
#include "core/memory.h"
#include "video_core/memory_manager.h"
#include "video_core/rasterizer_interface.h"

namespace VideoCommon {

template <typename T, typename Id = u32>
class DescriptorTable {
public:
    [[nodiscard]] bool Synchronize(GPUVAddr gpu_addr, u32 limit) noexcept {
        bool ret = !(current_gpu_addr == gpu_addr && current_limit == limit);
        if (ret) {
            Refresh(gpu_addr, limit);
        }
        return ret;
    }

    void Invalidate() noexcept {
        // Cleared on the next read: the texture cache invalidates every channel's tables for
        // each image it deletes, dozens of times a frame while its collector runs.
        invalidated = true;
        ++changes;
    }

    std::span<Id> LiveBoundIds() noexcept {
        return std::span{bound_ids}.first(
            (std::min)(bound_ids.size(), size_t{current_limit} + 1));
    }

    [[nodiscard]] bool ContainsIndex(u32 index) const noexcept {
        return index <= current_limit && index < bound_ids.size();
    }

    void Retry(u32 index) noexcept {
        read_descriptors[index / 64] &= ~(1ULL << (index % 64));
    }

    template <class MemoryManager>
    void SyncHostSerial(const MemoryManager& gpu_memory) noexcept {
        if constexpr (requires {
                          gpu_memory.HostPointerSerial();
                          gpu_memory.GetID();
                      }) {
            const size_t mm_id = gpu_memory.GetID() + 1;
            const u64 serial = gpu_memory.HostPointerSerial();
            if (cached_mm_id != mm_id || cached_host_serial != serial) [[unlikely]] {
                cached_mm_id = mm_id;
                cached_host_serial = serial;
                page_cache.fill(PageSlot{});
            }
        }
    }

    /// Zero-copy fast path for draw-time descriptor checks after SyncHostSerial().
    /// Returns true iff descriptors[index] was first-read or changed (updated in place).
    template <class MemoryManager>
    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool ReadIfChanged(const MemoryManager& gpu_memory, u32 index) noexcept {
        DEBUG_ASSERT(ContainsIndex(index));
        const GPUVAddr gpu_addr = current_gpu_addr + static_cast<GPUVAddr>(index) * sizeof(T);
        const u32 page_off = static_cast<u32>(gpu_addr & Core::Memory::LICHII_PAGEMASK);
        const bool one_page = page_off + sizeof(T) <= Core::Memory::LICHII_PAGESIZE;
        const u8* host = nullptr;
        if (one_page) [[likely]] {
            if constexpr (requires {
                              gpu_memory.HostPointerSerial();
                              gpu_memory.GetID();
                          }) {
                if (cached_mm_id == 0) [[unlikely]] {
                    SyncHostSerial(gpu_memory);
                }
                const GPUVAddr page = gpu_addr & ~GPUVAddr{Core::Memory::LICHII_PAGEMASK};
                auto& slot =
                    page_cache[(page >> Core::Memory::LICHII_PAGEBITS) & (PAGE_CACHE_SLOTS - 1)];
                if (slot.gpu_page != page) [[unlikely]] {
                    slot.gpu_page = page;
                    slot.host_ptr = gpu_memory.GetPointer(page);
                }
                host = slot.host_ptr ? (slot.host_ptr + page_off) : nullptr;
            } else {
                host = gpu_memory.GetPointer(gpu_addr);
            }
        }
        const size_t word_idx = index >> 6;
        const u64 bit = 1ULL << (index & 63);
        if (!invalidated && host != nullptr && (read_descriptors[word_idx] & bit) != 0) [[likely]] {
#if defined(__AVX2__)
            if constexpr (sizeof(T) == 32) {
                const __m256i cur = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host));
                const __m256i old = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(std::addressof(descriptors[index])));
                const __m256i diff = _mm256_xor_si256(cur, old);
                if (_mm256_testz_si256(diff, diff)) [[likely]] {
                    return false;
                }
                _mm256_storeu_si256(
                    reinterpret_cast<__m256i*>(std::addressof(descriptors[index])), cur);
                return true;
            }
#endif
            if (std::memcmp(host, std::addressof(descriptors[index]), sizeof(T)) == 0) [[likely]] {
                return false;
            }
            std::memcpy(std::addressof(descriptors[index]), host, sizeof(T));
            return true;
        }
        if (invalidated) {
            ClearReadDescriptors();
            invalidated = false;
        }
        T value;
        if (host != nullptr) [[likely]] {
            std::memcpy(std::addressof(value), host, sizeof(T));
        } else {
            gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(value), sizeof(T));
        }
        if ((read_descriptors[word_idx] & bit) != 0) {
            if (value == descriptors[index]) {
                return false;
            }
            descriptors[index] = value;
            return true;
        }
        read_descriptors[word_idx] |= bit;
        bound_ids[index] = Id{0};
        descriptors[index] = value;
        return true;
    }

    template <class MemoryManager>
    [[nodiscard]] std::pair<T, bool> Read(const MemoryManager& gpu_memory, u32 index) noexcept {
        DEBUG_ASSERT(ContainsIndex(index));
        if (invalidated) {
            ClearReadDescriptors();
            invalidated = false;
        }
        const GPUVAddr gpu_addr = current_gpu_addr + static_cast<GPUVAddr>(index) * sizeof(T);
        std::pair<T, bool> result;
        // This runs for every texture and sampler of every draw. An entry within one page is
        // contiguous in host memory, so a direct-mapped host page cache replaces repeated lookups.
        const u32 page_off = static_cast<u32>(gpu_addr & Core::Memory::LICHII_PAGEMASK);
        const bool one_page = page_off + sizeof(T) <= Core::Memory::LICHII_PAGESIZE;
        const u8* host = nullptr;
        if (one_page) [[likely]] {
            if constexpr (requires {
                              gpu_memory.HostPointerSerial();
                              gpu_memory.GetID();
                          }) {
                const size_t mm_id = gpu_memory.GetID() + 1;
                const u64 serial = gpu_memory.HostPointerSerial();
                if (cached_mm_id != mm_id || cached_host_serial != serial) [[unlikely]] {
                    cached_mm_id = mm_id;
                    cached_host_serial = serial;
                    page_cache.fill(PageSlot{});
                }
                const GPUVAddr page = gpu_addr & ~GPUVAddr{Core::Memory::LICHII_PAGEMASK};
                auto& slot =
                    page_cache[(page >> Core::Memory::LICHII_PAGEBITS) & (PAGE_CACHE_SLOTS - 1)];
                if (slot.gpu_page != page) [[unlikely]] {
                    slot.gpu_page = page;
                    slot.host_ptr = gpu_memory.GetPointer(page);
                }
                host = slot.host_ptr ? (slot.host_ptr + page_off) : nullptr;
            } else {
                host = gpu_memory.GetPointer(gpu_addr);
            }
        }
        if (host != nullptr) [[likely]] {
            std::memcpy(std::addressof(result.first), host, sizeof(T));
        } else {
            gpu_memory.ReadBlockUnsafe(gpu_addr, std::addressof(result.first), sizeof(T));
        }
        if ((read_descriptors[index / 64] & (1ULL << (index % 64))) != 0) {
            result.second = result.first != descriptors[index];
        } else {
            read_descriptors[index / 64] |= 1ULL << (index % 64);
            bound_ids[index] = Id{0};
            result.second = true;
        }
        if (result.second) {
            descriptors[index] = result.first;
        }
        return result;
    }

    void Refresh(GPUVAddr gpu_addr, u32 limit) noexcept {
        current_gpu_addr = gpu_addr;
        current_limit = limit;
        ++changes;
        cached_mm_id = 0;
        cached_host_serial = ~u64{0};
        // Mario Brothership reallocates a lot of times, so use aggressive pre-alloc sizes
        // std::vector<T> by default uses quadratic growth, but that isn't even enough to satisfy brothership
        const size_t num_descriptors = ((limit + 0x80000) & (~0x7ffff)) + 1;
        read_descriptors.resize(Common::DivCeil(num_descriptors, 64U));
        ClearReadDescriptors();
        invalidated = false;
        //
        descriptors.resize(num_descriptors);
        bound_ids.resize(num_descriptors, Id{0});
        const size_t ids = (std::min)(bound_ids.size(), size_t{current_limit} + 1);
        std::fill_n(bound_ids.begin(), ids, Id{0});
    }

    std::vector<u64> read_descriptors;
    std::vector<T> descriptors;
    std::vector<Id> bound_ids;
    GPUVAddr current_gpu_addr{};
    u32 current_limit{};
    bool invalidated{}; ///< read_descriptors is to be cleared before the next read
    /// Bumped by every Invalidate and Refresh: the ids and descriptors read before are only good
    /// while it stays the same.
    u64 changes{};

private:
    static constexpr size_t PAGE_CACHE_SLOTS = 16;
    struct PageSlot {
        GPUVAddr gpu_page{~GPUVAddr{0}};
        const u8* host_ptr{};
    };
    mutable size_t cached_mm_id{};
    mutable u64 cached_host_serial{~u64{0}};
    mutable std::array<PageSlot, PAGE_CACHE_SLOTS> page_cache{};

    void ClearReadDescriptors() noexcept {
        // Reserved capacity is not addressable. A later limit increase clears its new range.
        // bound_ids[i] is never read before read_descriptors marks slot i as read, and Read()
        // resets bound_ids[i] on first read after invalidation.
        const size_t words = (std::min)(read_descriptors.size(), size_t{current_limit} / 64 + 1);
        if (words != 0) {
            std::memset(read_descriptors.data(), 0, words * sizeof(u64));
        }
    }
};

} // namespace VideoCommon
