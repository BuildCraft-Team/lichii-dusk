// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <memory>

#include "common/common_types.h"

namespace VideoCommon {

/// The 4 KiB device pages a cache has ever registered objects on. Bits are never cleared, so a
/// clear bit proves the cache holds nothing there and an invalidation of those pages does nothing.
/// Ranges past the 36-bit space aren't tracked: Any reports them as possibly holding objects
/// (such as stand-in addresses of images without CPU backing).
class PageFilter {
public:
    PageFilter() : words{std::make_unique<std::atomic<u64>[]>(NumWords)} {}

    void SetOnMarkEpoch(std::atomic<u64>* epoch) noexcept {
        on_mark_epoch = epoch;
    }

    /// Records that the cache holds objects on [address, address + size).
    void Mark(u64 address, u64 size) noexcept {
        if (size == 0) {
            return;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (last >= NumWords * 64) {
            return;
        }
        bool newly_marked = false;
        for (u64 page = first; page <= last;) {
            const u64 bit = page % 64;
            const u64 count = (std::min<u64>)(64 - bit, last - page + 1);
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            auto& word = words[page / 64];
            if ((word.load(std::memory_order_relaxed) & mask) != mask) {
                const u64 prev = word.fetch_or(mask, std::memory_order_relaxed);
                if ((prev & mask) != mask) [[unlikely]] {
                    newly_marked = true;
                }
            }
            page += count;
        }
        if (newly_marked && on_mark_epoch != nullptr) [[unlikely]] {
            on_mark_epoch->fetch_add(1, std::memory_order_release);
        }
    }

    /// Whether the cache may hold objects on [address, address + size).
    [[nodiscard]] bool Any(u64 address, u64 size) const noexcept {
        if (size == 0) {
            return false;
        }
        const u64 first = address >> PageBits;
        const u64 last = (address + size - 1) >> PageBits;
        if (last >= NumWords * 64) [[unlikely]] {
            return true;
        }
        if (first == last) [[likely]] {
            return (words[first >> 6].load(std::memory_order_relaxed) &
                    (u64{1} << (first & 63))) != 0;
        }
        for (u64 page = first; page <= last;) {
            const u64 bit = page % 64;
            const u64 count = (std::min<u64>)(64 - bit, last - page + 1);
            const u64 mask = (count == 64 ? ~u64{0} : (u64{1} << count) - 1) << bit;
            if (words[page / 64].load(std::memory_order_relaxed) & mask) {
                return true;
            }
            page += count;
        }
        return false;
    }

private:
    static constexpr u64 PageBits = 12;
    static constexpr u64 NumWords = (u64{1} << (36 - PageBits)) / 64; // 2 MiB of bits
    std::unique_ptr<std::atomic<u64>[]> words;
    std::atomic<u64>* on_mark_epoch{nullptr};
};

} // namespace VideoCommon
