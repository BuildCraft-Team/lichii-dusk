// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <deque>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>
#include "common/container/unordered_set.h"
#include <utility>

#include "common/alignment.h"
#include "common/common_types.h"
#include "video_core/buffer_cache/word_manager.h"
#include "video_core/nx2_perf.h"
#include "video_core/page_filter.h"

namespace VideoCommon {

template <typename DeviceTracker>
class MemoryTrackerBase {
    static constexpr size_t MAX_CPU_PAGE_BITS = 36; // device addresses (MaxwellDeviceTraits)
    static constexpr size_t HIGHER_PAGE_BITS = 22;
    static constexpr size_t HIGHER_PAGE_SIZE = 1ULL << HIGHER_PAGE_BITS;
    static constexpr size_t HIGHER_PAGE_MASK = HIGHER_PAGE_SIZE - 1ULL;
    static constexpr size_t NUM_HIGH_PAGES = 1ULL << (MAX_CPU_PAGE_BITS - HIGHER_PAGE_BITS);
    static constexpr size_t MANAGERS_PER_WORD = std::numeric_limits<u64>::digits;
    static constexpr size_t MANAGER_POOL_SIZE = 32;
    static constexpr size_t WORDS_STACK_NEEDED = HIGHER_PAGE_SIZE / BYTES_PER_WORD;
    static constexpr size_t EPOCH_BUCKET_BITS = 22; // 4 MiB per fine bucket
    static constexpr size_t NUM_EPOCH_BUCKETS = 1ULL << (MAX_CPU_PAGE_BITS - EPOCH_BUCKET_BITS);
    static constexpr size_t MID_EPOCH_SHIFT = 4; // 16 fine buckets = 64 MiB per mid bucket
    static constexpr size_t NUM_MID_EPOCH_BUCKETS = NUM_EPOCH_BUCKETS >> MID_EPOCH_SHIFT;
    static constexpr size_t SUPER_EPOCH_SHIFT = 8; // 256 fine buckets = 1 GiB per super bucket
    static constexpr size_t NUM_SUPER_EPOCH_BUCKETS = NUM_EPOCH_BUCKETS >> SUPER_EPOCH_SHIFT;
    using Manager = WordManager<DeviceTracker, WORDS_STACK_NEEDED, HIGHER_PAGE_SIZE>;

public:
    MemoryTrackerBase(DeviceTracker& device_tracker_) : device_tracker{&device_tracker_} {}
    ~MemoryTrackerBase() = default;

    void EnableTrackedPagesBitmap() {
        if (!tracked_pages) {
            tracked_pages = std::make_unique<TrackedPagesBitmap>();
        }
    }

    /// Lock-free atomic claim of one tracked 4 KiB page's -1 untrack ownership.
    [[nodiscard]] bool TryClaimTrackedPage(VAddr page_addr) noexcept {
        return tracked_pages != nullptr && tracked_pages->TestAndClearPage(page_addr);
    }

    /// Applies an async CPU write for a 4 KiB page under the buffer cache lock. If the page was
    /// re-tracked in the race window before this drain, appends it to `to_untrack` so the caller
    /// applies the matching -1 update to `device_tracker`.
    void MarkPageCpuModifiedAsync(VAddr page_addr,
                                  std::vector<std::pair<VAddr, size_t>>& to_untrack) noexcept {
        ForgetSynchronized(page_addr, BYTES_PER_PAGE);
        BumpCpuModifyEpoch(page_addr, BYTES_PER_PAGE);
        const size_t page_index = page_addr >> HIGHER_PAGE_BITS;
        if (page_index >= NUM_HIGH_PAGES) [[unlikely]] {
            return;
        }
        if (auto* const manager = top_tier[page_index]; manager != nullptr) {
            MarkManagerDirty(page_index);
            manager->MarkPageCpuModifiedAlreadyUntracked(page_addr);
        }
        if (tracked_pages != nullptr && tracked_pages->TestAndClearPage(page_addr)) {
            to_untrack.emplace_back(page_addr, BYTES_PER_PAGE);
        }
    }

    /// Applies an async CPU write for up to 64 pages in one 256 KiB word (`leaf_idx = page >> 6`)
    /// under the buffer cache lock without per-page ForgetSynchronized or BumpCpuModifyEpoch
    /// (caller invokes both once per coalesced contiguous run). Any pages re-tracked in the race
    /// window before this drain are appended to `to_untrack` in ascending order.
    void MarkWordCpuModifiedAsync(size_t leaf_idx, u64 dirty_mask,
                                  std::vector<std::pair<VAddr, size_t>>& to_untrack) noexcept {
        static_assert(HIGHER_PAGE_SIZE == 16 * BYTES_PER_WORD,
                      "leaf_idx >> 4 must map 1:1 to top_tier index");
        const size_t page_index = leaf_idx >> 4;
        if (page_index >= NUM_HIGH_PAGES || dirty_mask == 0) [[unlikely]] {
            return;
        }
        if (auto* const manager = top_tier[page_index]; manager != nullptr) {
            MarkManagerDirty(page_index);
            manager->MarkWordCpuModifiedAlreadyUntracked(leaf_idx & 15, dirty_mask);
        }
        if (tracked_pages != nullptr) {
            u64 retracked = tracked_pages->TestAndClearWord(leaf_idx, dirty_mask);
            if (retracked != 0) [[unlikely]] {
                const u64 word_base_page = static_cast<u64>(leaf_idx) << 6;
                size_t offset = 0;
                while (retracked != 0) {
                    const size_t empty_bits = static_cast<size_t>(std::countr_zero(retracked));
                    offset += empty_bits;
                    retracked >>= empty_bits;
                    const size_t ones = static_cast<size_t>(std::countr_one(retracked));
                    to_untrack.emplace_back((word_base_page + offset) << Core::DEVICE_PAGEBITS,
                                            ones * BYTES_PER_PAGE);
                    retracked = ones < 64 ? (retracked >> ones) : 0;
                    offset += ones;
                }
            }
        }
    }

    /// Current monotonic CPU-modify epoch (bumped on every CPU-dirty state mutation).
    [[nodiscard]] u64 CurrentCpuModifyEpoch() const noexcept {
        return cpu_modify_epoch;
    }

    /// Bumps the 3-level (4 MiB / 64 MiB / 1 GiB) CPU-modify epochs covering [addr, addr + size).
    void BumpCpuModifyEpoch(VAddr addr, u64 size) noexcept {
        if (size == 0) {
            return;
        }
        const u64 next = ++cpu_modify_epoch;
        const size_t first = static_cast<size_t>(addr >> EPOCH_BUCKET_BITS);
        if (first >= NUM_EPOCH_BUCKETS) [[unlikely]] {
            return;
        }
        const size_t last =
            (std::min<size_t>)(static_cast<size_t>((addr + size - 1) >> EPOCH_BUCKET_BITS),
                               NUM_EPOCH_BUCKETS - 1);
        for (size_t b = first; b <= last; ++b) {
            bucket_cpu_epoch[b] = next;
        }
        const size_t m_first = first >> MID_EPOCH_SHIFT;
        const size_t m_last = last >> MID_EPOCH_SHIFT;
        for (size_t m = m_first; m <= m_last; ++m) {
            mid_cpu_epoch[m] = next;
        }
        const size_t s_first = first >> SUPER_EPOCH_SHIFT;
        const size_t s_last = last >> SUPER_EPOCH_SHIFT;
        for (size_t s = s_first; s <= s_last; ++s) {
            super_cpu_epoch[s] = next;
        }
    }

    /// Bumps the global CPU-modify epoch (invalidates all clean-sync epochs).
    void BumpGlobalCpuModifyEpoch() noexcept {
        global_cpu_modify_epoch = ++cpu_modify_epoch;
    }

    /// True iff no CPU-dirty mutation overlapped any 4 MiB bucket covering [addr, addr + size)
    /// since `since_epoch`. Uses exact 3-level (1 GiB -> 64 MiB -> 4 MiB) max-epoch summaries so
    /// large 128 MiB - 1 GiB SSBOs finish in O(1) comparisons instead of scanning 256 fine buckets.
    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool IsRangeCpuUnmodifiedSince(VAddr addr, u64 size, u64 since_epoch) const noexcept {
        if (since_epoch < global_cpu_modify_epoch || size == 0) [[unlikely]] {
            return false;
        }
        if (cpu_modify_epoch <= since_epoch) [[likely]] {
            return (addr >> MAX_CPU_PAGE_BITS) == 0;
        }
        const size_t first = static_cast<size_t>(addr >> EPOCH_BUCKET_BITS);
        if (first >= NUM_EPOCH_BUCKETS) [[unlikely]] {
            return false;
        }
        const size_t last =
            (std::min<size_t>)(static_cast<size_t>((addr + size - 1) >> EPOCH_BUCKET_BITS),
                               NUM_EPOCH_BUCKETS - 1);
        if (first == last) [[likely]] {
            return bucket_cpu_epoch[first] <= since_epoch;
        }
        const size_t m_first = first >> MID_EPOCH_SHIFT;
        const size_t m_last = last >> MID_EPOCH_SHIFT;
        if (m_first == m_last) {
            if (mid_cpu_epoch[m_first] <= since_epoch) [[likely]] {
                return true;
            }
            for (size_t b = first; b <= last; ++b) {
                if (bucket_cpu_epoch[b] > since_epoch) {
                    return false;
                }
            }
            return true;
        }
        const size_t s_first = first >> SUPER_EPOCH_SHIFT;
        const size_t s_last = last >> SUPER_EPOCH_SHIFT;
        for (size_t s = s_first; s <= s_last; ++s) {
            if (super_cpu_epoch[s] <= since_epoch) [[likely]] {
                continue;
            }
            const size_t s_b_begin = s << SUPER_EPOCH_SHIFT;
            const size_t s_b_end = s_b_begin + ((size_t{1} << SUPER_EPOCH_SHIFT) - 1);
            if (s_b_begin >= first && s_b_end <= last) {
                return false;
            }
            const size_t m_lo =
                (std::max)(m_first, s << (SUPER_EPOCH_SHIFT - MID_EPOCH_SHIFT));
            const size_t m_hi = (std::min)(
                m_last, (s << (SUPER_EPOCH_SHIFT - MID_EPOCH_SHIFT)) +
                            ((size_t{1} << (SUPER_EPOCH_SHIFT - MID_EPOCH_SHIFT)) - 1));
            for (size_t m = m_lo; m <= m_hi; ++m) {
                if (mid_cpu_epoch[m] <= since_epoch) [[likely]] {
                    continue;
                }
                const size_t m_b_begin = m << MID_EPOCH_SHIFT;
                const size_t m_b_end = m_b_begin + ((size_t{1} << MID_EPOCH_SHIFT) - 1);
                if (m_b_begin >= first && m_b_end <= last) {
                    return false;
                }
                const size_t b_lo = (std::max)(first, m_b_begin);
                const size_t b_hi = (std::min)(last, m_b_end);
                for (size_t b = b_lo; b <= b_hi; ++b) {
                    if (bucket_cpu_epoch[b] > since_epoch) {
                        return false;
                    }
                }
            }
        }
        return true;
    }

    /// True iff every 4 MiB manager overlapping [addr, addr + size) is created and clean.
    /// clean_managers is 256 x u64 = 2 KiB total (L1-resident), covering all 64 GiB.
    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool AreAllManagersClean(VAddr addr, u64 size) const noexcept {
        if (size == 0) [[unlikely]] {
            return true;
        }
        const size_t first = static_cast<size_t>(addr >> HIGHER_PAGE_BITS);
        const size_t last = static_cast<size_t>((addr + size - 1) >> HIGHER_PAGE_BITS);
        if (last >= NUM_HIGH_PAGES) [[unlikely]] {
            return false;
        }
        if (first == last) [[likely]] {
            return IsManagerClean(first);
        }
        size_t word = first / MANAGERS_PER_WORD;
        const size_t last_word = last / MANAGERS_PER_WORD;
        const u64 first_mask = ~u64{0} << (first % MANAGERS_PER_WORD);
        const u64 last_mask = ~u64{0} >> (MANAGERS_PER_WORD - 1 - (last % MANAGERS_PER_WORD));
        if (word == last_word) [[likely]] {
            const u64 mask = first_mask & last_mask;
            return (clean_managers[word] & mask) == mask;
        }
        if ((clean_managers[word] & first_mask) != first_mask) {
            return false;
        }
        for (++word; word < last_word; ++word) {
            if (clean_managers[word] != ~u64{0}) {
                return false;
            }
        }
        return (clean_managers[last_word] & last_mask) == last_mask;
    }

    /// Exact zero-false-positive clean check: checks 4 MiB clean_managers bitmap (2 KiB L1),
    /// and for single-manager ranges overlapping a dirty manager, checks the manager's 256 KiB
    /// DirtyWords bitmask directly.
    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool IsRangeCleanFast(VAddr addr, u64 size) const noexcept {
        if (size == 0) [[unlikely]] {
            return true;
        }
        const size_t first = static_cast<size_t>(addr >> HIGHER_PAGE_BITS);
        const size_t last = static_cast<size_t>((addr + size - 1) >> HIGHER_PAGE_BITS);
        if (last >= NUM_HIGH_PAGES) [[unlikely]] {
            return false;
        }
        if (first == last) [[likely]] {
            if (IsManagerClean(first)) [[likely]] {
                return true;
            }
            if (const Manager* const manager = top_tier[first]; manager != nullptr) [[likely]] {
                const u64 offset = addr & HIGHER_PAGE_MASK;
                return manager->DirtyWords(offset / BYTES_PER_WORD,
                                           (offset + size - 1) / BYTES_PER_WORD) == 0;
            }
            return false;
        }
        return AreAllManagersClean(addr, size);
    }

    /// The tracker marks whole pages: a write next to a range on one of its pages reaches it.
    void ForgetSynchronized(VAddr cpu_addr, u64 size) noexcept {
        if (synchronized_mask == 0) [[likely]] {
            return;
        }
        const VAddr write_begin = Common::AlignDown(cpu_addr, BYTES_PER_PAGE);
        const VAddr write_end = Common::AlignUp(cpu_addr + size, BYTES_PER_PAGE);
        if (write_end <= sync_min_addr || write_begin >= sync_max_end) [[likely]] {
            return;
        }
        VAddr new_min = ~VAddr{0};
        VAddr new_max = 0;
        for (u64 mask = synchronized_mask; mask != 0; mask &= mask - 1) {
            const u32 slot = static_cast<u32>(std::countr_zero(mask));
            const auto [begin, end] = synchronized_ranges[slot];
            if (write_begin < end && begin < write_end) {
                synchronized_mask &= ~(u64{1} << slot);
            } else {
                new_min = (std::min)(new_min, begin);
                new_max = (std::max)(new_max, end);
            }
        }
        sync_min_addr = new_min;
        sync_max_end = new_max;
    }

    /// Returns the inclusive CPU modified range in a begin end pair
    [[nodiscard]] std::pair<u64, u64> ModifiedCpuRegion(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePairs<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->ModifiedRegion(Type::CPU, offset, size);
        });
    }

    /// Returns the inclusive GPU modified range in a begin end pair
    [[nodiscard]] std::pair<u64, u64> ModifiedGpuRegion(VAddr query_cpu_addr, u64 query_size) noexcept {
        if (!AnyManagerGpuDirty(query_cpu_addr, query_size)) [[likely]] {
            return {0ULL, 0ULL};
        }
        return IteratePairs<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->ModifiedRegion(Type::GPU, offset, size);
        });
    }

    /// Returns true if a region has been modified from the CPU
    [[nodiscard]] bool IsRegionCpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<true>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::CPU, offset, size);
        });
    }

    /// Returns true if a region has been modified from the GPU
    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool IsRegionGpuModified(VAddr query_cpu_addr, u64 query_size) noexcept {
        if (!AnyManagerGpuDirty(query_cpu_addr, query_size)) [[likely]] {
            return false;
        }
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::GPU, offset, size);
        });
    }

    /// Returns true if a region has been marked as Preflushable
    [[nodiscard]] bool IsRegionPreflushable(VAddr query_cpu_addr, u64 query_size) noexcept {
        return IteratePages<false>(query_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            return manager->IsRegionModified(Type::Preflushable, offset, size);
        });
    }

    /// Mark region as CPU modified, notifying the device_tracker about this change
    void MarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        ForgetSynchronized(dirty_cpu_addr, query_size);
        BumpCpuModifyEpoch(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            MarkManagerDirty(manager->cpu_addr >> HIGHER_PAGE_BITS);
            manager->ChangeRegionState(Type::CPU, true, manager->cpu_addr + offset, size);
        });
    }

    /// As MarkRegionAsCpuModified, for data the GPU's own engines wrote to guest memory (inline
    /// constant buffer data): the pages stay tracked, as no guest CPU write needs to be let
    /// through, and the next upload has nothing to track again.
    void MarkRegionAsWrittenTracked(VAddr dirty_cpu_addr, u64 query_size) {
        ForgetSynchronized(dirty_cpu_addr, query_size);
        BumpCpuModifyEpoch(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            MarkManagerDirty(manager->cpu_addr >> HIGHER_PAGE_BITS);
            manager->MarkWrittenTracked(manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as CPU modified, notifying the device_tracker about this change
    void UnmarkRegionAsCpuModified(VAddr dirty_cpu_addr, u64 query_size) {
        ever_synchronized_pages.Mark(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::CPU, false, manager->cpu_addr + offset, size);
            MarkManagerCleanIfEmpty(manager);
        });
    }

    /// Mark region as modified from the host GPU
    void MarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        ever_synchronized_pages.Mark(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::GPU, true, manager->cpu_addr + offset, size);
            if (manager->HasGpuModifiedWords()) {
                MarkManagerGpuDirty(manager->cpu_addr >> HIGHER_PAGE_BITS);
            }
        });
    }

    /// Mark region as modified from the host GPU
    void MarkRegionAsPreflushable(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        ever_synchronized_pages.Mark(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::Preflushable, true, manager->cpu_addr + offset, size);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsGpuModified(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::GPU, false, manager->cpu_addr + offset, size);
            RefreshManagerGpuDirty(manager);
        });
    }

    /// Unmark region as modified from the host GPU
    void UnmarkRegionAsPreflushable(VAddr dirty_cpu_addr, u64 query_size) noexcept {
        IteratePages<true>(dirty_cpu_addr, query_size, [](Manager* manager, u64 offset, size_t size) {
            manager->ChangeRegionState(Type::Preflushable, false, manager->cpu_addr + offset, size);
        });
    }

    /// Mark region as modified from the CPU
    /// but don't mark it as modified until FlusHCachedWrites is called.
    void CachedCpuWrite(VAddr dirty_cpu_addr, u64 query_size) {
        ForgetSynchronized(dirty_cpu_addr, query_size);
        BumpCpuModifyEpoch(dirty_cpu_addr, query_size);
        IteratePages<true>(dirty_cpu_addr, query_size, [this](Manager* manager, u64 offset, size_t size) {
            const VAddr cpu_address = manager->cpu_addr + offset;
            MarkManagerDirty(cpu_address >> HIGHER_PAGE_BITS);
            manager->ChangeRegionState(Type::CachedCPU, true, cpu_address, size);
            cached_pages.insert(u32(cpu_address >> HIGHER_PAGE_BITS));
        });
    }

    /// Flushes cached CPU writes, and notify the device_tracker about the deltas
    void FlushCachedWrites(VAddr query_cpu_addr, u64 query_size) noexcept {
        // Each manager flushes all of its cached writes.
        const VAddr first = Common::AlignDown(query_cpu_addr, HIGHER_PAGE_SIZE);
        const VAddr last = Common::AlignUp(query_cpu_addr + query_size, HIGHER_PAGE_SIZE);
        ForgetSynchronized(first, last - first);
        BumpCpuModifyEpoch(query_cpu_addr, query_size);
        IteratePages<false>(query_cpu_addr, query_size, [this](Manager* manager, u64, size_t) {
            MarkManagerDirty(manager->cpu_addr >> HIGHER_PAGE_BITS);
            manager->FlushCachedWrites();
        });
    }

    void FlushCachedWrites() noexcept {
        if (!cached_pages.empty()) {
            // Only the watched ranges in pages whose cached writes become CPU writes now.
            for (auto id : cached_pages) {
                ForgetSynchronized(VAddr{id} << HIGHER_PAGE_BITS, HIGHER_PAGE_SIZE);
            }
            BumpGlobalCpuModifyEpoch();
        }
        for (auto id : cached_pages) {
            MarkManagerDirty(id);
            top_tier[id]->FlushCachedWrites();
        }
        cached_pages.clear();
    }

    /// A range an upload scan just cleared (BufferCache::SynchronizeGeometryBuffer). Only a CPU
    /// mark or a cached-write flush sets CPU or Untracked bits again, so until one reaches its
    /// pages another scan would find and change nothing.
    void WatchSynchronized(u32 slot, VAddr cpu_addr, u64 size) noexcept {
        const VAddr begin = Common::AlignDown(cpu_addr, BYTES_PER_PAGE);
        const VAddr end = Common::AlignUp(cpu_addr + size, BYTES_PER_PAGE);
        synchronized_ranges[slot] = {begin, end};
        if (synchronized_mask == 0) {
            sync_min_addr = begin;
            sync_max_end = end;
        } else {
            sync_min_addr = (std::min)(sync_min_addr, begin);
            sync_max_end = (std::max)(sync_max_end, end);
        }
        synchronized_mask |= u64{1} << slot;
    }

    [[nodiscard]] bool IsSynchronized(u32 slot) const noexcept {
        return ((synchronized_mask >> slot) & 1) != 0;
    }

    /// Call 'func' for each CPU modified range and unmark those pages as CPU modified
    template <typename Func>
    void ForEachUploadRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        const auto upload = [this, &func](VAddr address, u64 size) {
            ever_synchronized_pages.Mark(address, size);
            func(address, size);
        };
        typename Manager::CollectedRanges collected_ranges;
        IteratePages<true>(
            query_cpu_range, query_size,
            [this, &upload, &collected_ranges](Manager* manager, u64 offset, size_t size) {
                manager->ForEachModifiedRange(Type::CPU, true, manager->cpu_addr + offset, size,
                                              upload, &collected_ranges);
                MarkManagerCleanIfEmpty(manager);
            });
        if (!collected_ranges.empty()) {
            Manager::ApplyRanges(device_tracker, tracked_pages.get(), collected_ranges, 1);
        }
    }

    /// Call 'func' for each range marked as Preflushable
    template <typename Func>
    void ForEachPreflushableRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        IteratePages<false>(query_cpu_range, query_size, [&func](Manager* manager, u64 offset, size_t size) {
            manager->ForEachModifiedRange(Type::Preflushable, false, manager->cpu_addr + offset, size, func);
        });
    }

    /// Call 'func' for each GPU modified range and unmark those pages as GPU modified
    template <typename Func>
    void ForEachDownloadRange(VAddr query_cpu_range, u64 query_size, bool clear, Func&& func) {
        if (!AnyManagerGpuDirty(query_cpu_range, query_size)) [[likely]] {
            return;
        }
        IteratePages<false>(query_cpu_range, query_size,
                            [this, &func, clear](Manager* manager, u64 offset, size_t size) {
                                manager->ForEachModifiedRange(Type::GPU, clear,
                                                              manager->cpu_addr + offset, size,
                                                              func);
                                if (clear) {
                                    RefreshManagerGpuDirty(manager);
                                }
                            });
    }

    template <typename Func>
    void ForEachDownloadRangeAndClear(VAddr query_cpu_range, u64 query_size, Func&& func) {
        if (!AnyManagerGpuDirty(query_cpu_range, query_size)) [[likely]] {
            return;
        }
        IteratePages<false>(query_cpu_range, query_size,
                            [this, &func](Manager* manager, u64 offset, size_t size) {
                                manager->ForEachModifiedRange(Type::GPU, true,
                                                              manager->cpu_addr + offset, size,
                                                              func);
                                RefreshManagerGpuDirty(manager);
                            });
    }

    /// ForEachUploadRange without the clean words (word_manager.h) at either end of each manager's
    /// part of the range: they have nothing to find or change. A per-word form of PR #161's skip.
    template <typename Func>
    void ForEachDirtyUploadRange(VAddr query_cpu_range, u64 query_size, Func&& func) {
        if (query_size == 0) [[unlikely]] {
            return;
        }
        const bool fast_clean_mgr = !Nx2Perf::Slow(Nx2Perf::Site::CleanManagers);
        if (fast_clean_mgr && query_size < HIGHER_PAGE_SIZE) {
            const size_t first = static_cast<size_t>(query_cpu_range >> HIGHER_PAGE_BITS);
            const size_t last =
                static_cast<size_t>((query_cpu_range + query_size - 1) >> HIGHER_PAGE_BITS);
            if (first == last) [[likely]] {
                if (first < NUM_HIGH_PAGES && IsManagerClean(first)) [[likely]] {
                    return;
                }
            } else if (last < NUM_HIGH_PAGES && IsManagerClean(first) && IsManagerClean(last))
                [[likely]] {
                return;
            }
        }
        const auto upload = [this, &func](VAddr address, u64 size) {
            ever_synchronized_pages.Mark(address, size);
            func(address, size);
        };
        typename Manager::CollectedRanges collected_ranges;
        const auto scan = [this, &upload, &collected_ranges](Manager* manager, u64 offset,
                                                             size_t size) {
            const u64 dirty =
                manager->DirtyWords(offset / BYTES_PER_WORD, (offset + size - 1) / BYTES_PER_WORD);
            if (dirty == 0) {
                MarkManagerCleanIfEmpty(manager);
                return;
            }
            const u64 begin = (std::max<u64>)(offset, std::countr_zero(dirty) * BYTES_PER_WORD);
            const u64 end =
                (std::min<u64>)(offset + size, (64 - std::countl_zero(dirty)) * BYTES_PER_WORD);
            manager->ForEachModifiedRange(Type::CPU, true, manager->cpu_addr + begin,
                                          static_cast<s64>(end - begin), upload, &collected_ranges);
            MarkManagerCleanIfEmpty(manager);
        };
        if (query_size < HIGHER_PAGE_SIZE || !fast_clean_mgr) {
            IteratePages<true>(query_cpu_range, query_size, scan);
        } else {
            IterateDirtyManagers(query_cpu_range, query_size, scan);
        }
        if (!collected_ranges.empty()) {
            Manager::ApplyRanges(device_tracker, tracked_pages.get(), collected_ranges, 1);
        }
    }
    /// Whether a page of the range ever left the CPU-modified state (an upload or an unmark) or
    /// was marked GPU-modified or preflushable. Pages without any are CPU-modified as their
    /// managers were created. Any thread, without a lock.
    [[nodiscard]] bool IsRegionEverSynchronized(VAddr query_cpu_addr, u64 query_size) const noexcept {
        return ever_synchronized_pages.Any(query_cpu_addr, query_size);
    }

    PageFilter ever_synchronized_pages;

    /// Verify mode: true when the clean words of the managers over a range match a recount.
    [[nodiscard]] bool CleanWordsHold(VAddr query_cpu_addr, u64 query_size) const noexcept {
        const size_t first = query_cpu_addr >> HIGHER_PAGE_BITS;
        const size_t last = (query_cpu_addr + (std::max<u64>)(query_size, 1) - 1) >> HIGHER_PAGE_BITS;
        for (size_t page_index = first; page_index <= last; ++page_index) {
            const auto* manager = top_tier[page_index];
            const u64 bit = u64{1} << (page_index % MANAGERS_PER_WORD);
            const bool marked_clean = (clean_managers[page_index / MANAGERS_PER_WORD] & bit) != 0;
            if ((manager && !manager->CleanWordsHold()) ||
                (marked_clean && (!manager || manager->DirtyWords(0, WORDS_STACK_NEEDED - 1)))) {
                return false;
            }
        }
        return true;
    }

private:
    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool IsManagerClean(size_t index) const noexcept {
        return (clean_managers[index / MANAGERS_PER_WORD] &
                (u64{1} << (index % MANAGERS_PER_WORD))) != 0;
    }

    void MarkManagerCleanIfEmpty(const Manager* manager) noexcept {
        if (manager->DirtyWords(0, WORDS_STACK_NEEDED - 1) == 0) {
            const size_t index = manager->cpu_addr >> HIGHER_PAGE_BITS;
            clean_managers[index / MANAGERS_PER_WORD] |= u64{1} << (index % MANAGERS_PER_WORD);
        }
    }

    void MarkManagerDirty(size_t index) noexcept {
        clean_managers[index / MANAGERS_PER_WORD] &= ~(u64{1} << (index % MANAGERS_PER_WORD));
    }

    void MarkManagerGpuDirty(size_t index) noexcept {
        gpu_dirty_managers[index / MANAGERS_PER_WORD] |= u64{1} << (index % MANAGERS_PER_WORD);
    }

    void RefreshManagerGpuDirty(const Manager* manager) noexcept {
        const size_t index = manager->cpu_addr >> HIGHER_PAGE_BITS;
        const u64 bit = u64{1} << (index % MANAGERS_PER_WORD);
        if (manager->HasGpuModifiedWords()) {
            gpu_dirty_managers[index / MANAGERS_PER_WORD] |= bit;
        } else {
            gpu_dirty_managers[index / MANAGERS_PER_WORD] &= ~bit;
        }
    }

    [[nodiscard]]
#if defined(__clang__) || defined(__GNUC__)
    [[gnu::always_inline]] inline
#elif defined(_MSC_VER)
    __forceinline
#endif
    bool AnyManagerGpuDirty(VAddr query_cpu_addr, u64 query_size) const noexcept {
        if (query_size == 0) [[unlikely]] {
            return false;
        }
        const size_t first = static_cast<size_t>(query_cpu_addr >> HIGHER_PAGE_BITS);
        const size_t last = static_cast<size_t>((query_cpu_addr + query_size - 1) >> HIGHER_PAGE_BITS);
        if (last >= NUM_HIGH_PAGES) [[unlikely]] {
            return false;
        }
        if (first == last) [[likely]] {
            return (gpu_dirty_managers[first / MANAGERS_PER_WORD] &
                    (u64{1} << (first % MANAGERS_PER_WORD))) != 0;
        }
        size_t word = first / MANAGERS_PER_WORD;
        const size_t last_word = last / MANAGERS_PER_WORD;
        const u64 first_mask = ~u64{0} << (first % MANAGERS_PER_WORD);
        const u64 last_mask = ~u64{0} >> (MANAGERS_PER_WORD - 1 - (last % MANAGERS_PER_WORD));
        if (word == last_word) [[likely]] {
            return (gpu_dirty_managers[word] & (first_mask & last_mask)) != 0;
        }
        if ((gpu_dirty_managers[word] & first_mask) != 0) {
            return true;
        }
        for (++word; word < last_word; ++word) {
            if (gpu_dirty_managers[word] != 0) {
                return true;
            }
        }
        return (gpu_dirty_managers[last_word] & last_mask) != 0;
    }

    // Large storage bindings often span many clean managers. Read their summary before
    // following pointers to each manager's per-word state. A missing manager starts dirty.
    template <typename Func>
    void IterateDirtyManagers(VAddr address, u64 size, Func&& func) {
        const VAddr end = address + size;
        const size_t last = (end - 1) >> HIGHER_PAGE_BITS;
        size_t index = address >> HIGHER_PAGE_BITS;
        while (index <= last) {
            const size_t word = index / MANAGERS_PER_WORD;
            const u64 candidates = ~clean_managers[word];
            const u64 mask = ~u64{0} << (index % MANAGERS_PER_WORD);
            const size_t first_dirty = std::countr_zero(candidates & mask);
            index = word * MANAGERS_PER_WORD + first_dirty;
            if (first_dirty == MANAGERS_PER_WORD) {
                continue;
            }
            if (index > last) {
                break;
            }
            if (!top_tier[index]) {
                CreateRegion(index);
            }
            Manager* manager = top_tier[index];
            const VAddr base = manager->cpu_addr;
            const VAddr begin = (std::max)(base, address);
            func(manager, begin - base, (std::min)(end, base + HIGHER_PAGE_SIZE) - begin);
            if (manager->DirtyWords(0, WORDS_STACK_NEEDED - 1) == 0) {
                clean_managers[word] |= u64{1} << first_dirty;
            }
            ++index;
        }
    }

    template <bool create_region_on_fail, typename Func>
    bool IteratePages(VAddr cpu_address, size_t size, Func&& func) {
        using FuncReturn = typename std::invoke_result<Func, Manager*, u64, size_t>::type;
        static constexpr bool BOOL_BREAK = std::is_same_v<FuncReturn, bool>;
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            if (manager) {
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                if constexpr (BOOL_BREAK) {
                    if (func(manager, page_offset, copy_amount)) {
                        return true;
                    }
                } else {
                    func(manager, page_offset, copy_amount);
                }
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        return false;
    }

    template <bool create_region_on_fail, typename Func>
    std::pair<u64, u64> IteratePairs(VAddr cpu_address, size_t size, Func&& func) {
        std::size_t remaining_size{size};
        std::size_t page_index{cpu_address >> HIGHER_PAGE_BITS};
        u64 page_offset{cpu_address & HIGHER_PAGE_MASK};
        u64 begin = (std::numeric_limits<u64>::max)();
        u64 end = 0;
        while (remaining_size > 0) {
            const std::size_t copy_amount{
                std::min<std::size_t>(HIGHER_PAGE_SIZE - page_offset, remaining_size)};
            auto* manager{top_tier[page_index]};
            const auto execute = [&] {
                auto [new_begin, new_end] = func(manager, page_offset, copy_amount);
                if (new_begin != 0 || new_end != 0) {
                    const u64 base_address = page_index << HIGHER_PAGE_BITS;
                    begin = (std::min)(new_begin + base_address, begin);
                    end = (std::max)(new_end + base_address, end);
                }
            };
            if (manager) {
                execute();
            } else if constexpr (create_region_on_fail) {
                CreateRegion(page_index);
                manager = top_tier[page_index];
                execute();
            }
            page_index++;
            page_offset = 0;
            remaining_size -= copy_amount;
        }
        if (begin < end) {
            return std::make_pair(begin, end);
        } else {
            return std::make_pair(0ULL, 0ULL);
        }
    }

    void CreateRegion(std::size_t page_index) {
        const VAddr base_cpu_addr = page_index << HIGHER_PAGE_BITS;
        top_tier[page_index] = GetNewManager(base_cpu_addr);
    }

    Manager* GetNewManager(VAddr base_cpu_address) {
        if (free_managers.empty()) {
            manager_pool.emplace_back();
            auto& last_pool = manager_pool.back();
            for (size_t i = 0; i < MANAGER_POOL_SIZE; i++) {
                new (&last_pool[i]) Manager(0, *device_tracker, tracked_pages.get());
                free_managers.push_back(&last_pool[i]);
            }
        }
        Manager* new_manager = free_managers.front();
        new_manager->cpu_addr = base_cpu_address;
        free_managers.pop_front();
        return new_manager;
    }

    std::array<Manager*, NUM_HIGH_PAGES> top_tier{};
    std::array<u64, NUM_HIGH_PAGES / MANAGERS_PER_WORD> clean_managers{};
    std::array<u64, NUM_HIGH_PAGES / MANAGERS_PER_WORD> gpu_dirty_managers{};
    std::deque<std::array<Manager, MANAGER_POOL_SIZE>> manager_pool;
    std::deque<Manager*> free_managers;
    ::Common::unordered_set<u32> cached_pages;
    std::array<std::pair<VAddr, VAddr>, 64> synchronized_ranges{};
    u64 synchronized_mask{};
    VAddr sync_min_addr{~VAddr{0}};
    VAddr sync_max_end{0};
    u64 cpu_modify_epoch{1};
    u64 global_cpu_modify_epoch{1};
    std::array<u64, NUM_SUPER_EPOCH_BUCKETS> super_cpu_epoch{};
    std::array<u64, NUM_MID_EPOCH_BUCKETS> mid_cpu_epoch{};
    std::array<u64, NUM_EPOCH_BUCKETS> bucket_cpu_epoch{};
    std::unique_ptr<TrackedPagesBitmap> tracked_pages;
    DeviceTracker* device_tracker = nullptr;
};

} // namespace VideoCommon
