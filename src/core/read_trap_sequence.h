// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"

namespace Core::Memory {

/**
 * Lets the GPU thread uncache a page without a lock while other threads arm read traps.
 *
 * Arming reads a page's table entry and, if the rasterizer caches the page, takes its host access
 * away. Uncaching writes that entry. If arming acted on the entry from before that write, the page
 * would stay inaccessible with nothing left to trap for.
 *
 * Arming, one thread at a time (under the read trap lock):
 *     Arming scope{sequence};   // odd from here
 *     read entries, set armed bits, protect
 * Uncaching:
 *     const u64 begun = sequence.Begin();
 *     if (Quiet(begun) && nothing in the range is armed) {
 *         write entries;
 *         if (sequence.Unchanged(begun)) done;
 *     }
 *     take the locks and uncache as if nothing was done yet
 *
 * Why one of the two always sees the other: both have a sequentially consistent fence between
 * their store (the entries; the sequence) and their load (the sequence; the entries). So either
 * Unchanged sees the new sequence, or the arming thread sees the new entries and leaves the pages
 * alone. An arming that ended before Begin is seen in the armed bits, which its scope's end
 * releases. One that is still going shows as an odd sequence.
 */
class ReadTrapSequence {
public:
    class [[nodiscard]] Arming {
    public:
        explicit Arming(ReadTrapSequence& sequence_) noexcept : sequence{sequence_} {
            sequence.value.fetch_add(1, std::memory_order_seq_cst);
            std::atomic_thread_fence(std::memory_order_seq_cst);
        }
        ~Arming() {
            sequence.value.fetch_add(1, std::memory_order_release);
        }
        Arming(const Arming&) = delete;
        Arming& operator=(const Arming&) = delete;

    private:
        ReadTrapSequence& sequence;
    };

    [[nodiscard]] u64 Begin() const noexcept {
        return value.load(std::memory_order_acquire);
    }

    /// Whether no arming was under way at Begin.
    [[nodiscard]] static constexpr bool Quiet(u64 begun) noexcept {
        return (begun & 1) == 0;
    }

    /// Whether no arming began since Begin that can have missed the entries written in between.
    [[nodiscard]] bool Unchanged(u64 begun) const noexcept {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        return value.load(std::memory_order_acquire) == begun;
    }

private:
    alignas(64) std::atomic<u64> value{};
};

} // namespace Core::Memory
