// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <cstddef>
#include <mutex>
#include <optional>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "common/common_types.h"
#include "core/read_trap_sequence.h"

namespace {

using Core::Memory::ReadTrapSequence;

/// What RasterizerMarkRegionCached and RasterizerArmReadTraps do to a page, without host memory.
/// The host page stays read-only throughout (sticky), so `denied` is the read trap's protection.
struct Pages {
    static constexpr std::size_t Count = 8;

    struct Page {
        std::atomic<bool> cached{};
        std::atomic<bool> armed{};
        std::atomic<bool> denied{};
    };

    std::array<Page, Count> pages{};
    std::mutex trap_mutex;
    ReadTrapSequence sequence;
    std::atomic<u64> traps_set{};
    std::atomic<u64> lock_free{};
    std::atomic<u64> repaired{};

    void Arm(std::size_t begin, std::size_t end) {
        std::scoped_lock lock{trap_mutex};
        const ReadTrapSequence::Arming arming{sequence};
        for (std::size_t i = begin; i < end; ++i) {
            Page& page = pages[i];
            if (!page.cached.load(std::memory_order_relaxed) ||
                page.armed.load(std::memory_order_relaxed)) {
                continue;
            }
            page.armed.store(true, std::memory_order_release);
            page.denied.store(true, std::memory_order_relaxed);
            traps_set.fetch_add(1, std::memory_order_relaxed);
        }
    }

    void Cache(std::size_t begin, std::size_t end) {
        for (std::size_t i = begin; i < end; ++i) {
            pages[i].cached.store(true, std::memory_order_relaxed);
        }
    }

    void Uncache(std::size_t begin, std::size_t end) {
        const auto write_entries = [&] {
            for (std::size_t i = begin; i < end; ++i) {
                pages[i].cached.store(false, std::memory_order_release);
            }
        };
        const auto any_armed = [&] {
            for (std::size_t i = begin; i < end; ++i) {
                if (pages[i].armed.load(std::memory_order_acquire)) {
                    return true;
                }
            }
            return false;
        };
        const u64 begun = sequence.Begin();
        if (ReadTrapSequence::Quiet(begun) && !any_armed()) {
            write_entries();
            if (sequence.Unchanged(begun)) {
                lock_free.fetch_add(1, std::memory_order_relaxed);
                return;
            }
            repaired.fetch_add(1, std::memory_order_relaxed);
        }
        std::scoped_lock lock{trap_mutex};
        for (std::size_t i = begin; i < end; ++i) {
            pages[i].denied.store(false, std::memory_order_relaxed);
            pages[i].armed.store(false, std::memory_order_release);
        }
        write_entries();
    }
};

} // Anonymous namespace

TEST_CASE("ReadTrapSequence tells an uncache about each arming around it",
          "[core][read_trap_sequence]") {
    ReadTrapSequence sequence;
    const u64 before = sequence.Begin();
    REQUIRE(ReadTrapSequence::Quiet(before));
    REQUIRE(sequence.Unchanged(before));
    {
        std::optional<ReadTrapSequence::Arming> arming{std::in_place, sequence};
        // Began after Begin: may have read the old entries.
        REQUIRE_FALSE(sequence.Unchanged(before));
        const u64 during = sequence.Begin();
        REQUIRE_FALSE(ReadTrapSequence::Quiet(during));
        arming.reset();
        REQUIRE_FALSE(sequence.Unchanged(during));
    }
    REQUIRE_FALSE(sequence.Unchanged(before));
    const u64 after = sequence.Begin();
    REQUIRE(ReadTrapSequence::Quiet(after));
    REQUIRE(sequence.Unchanged(after));
}

TEST_CASE("An uncached page never keeps a read trap's protection", "[core][read_trap_sequence]") {
    // The caller serializes caching and uncaching of one page (the device memory manager's counter
    // stripes), so each page has one owner here. Arming comes from another thread at any time.
    constexpr int Rounds = 200000;
    Pages memory;
    std::atomic<bool> stop{};
    std::atomic<u64> stuck{};

    std::vector<std::thread> arming;
    for (std::size_t offset = 0; offset < 2; ++offset) {
        arming.emplace_back([&, offset] {
            for (std::size_t i = offset; !stop.load(std::memory_order_relaxed); ++i) {
                const std::size_t begin = i % Pages::Count;
                memory.Arm(begin, i % 3 == 0 ? Pages::Count : begin + 1);
                if (i % 7 == 0) {
                    std::this_thread::yield();
                }
            }
        });
    }
    std::vector<std::thread> owners;
    // One owner takes single pages, the other a run, whose entries change one at a time.
    for (const auto& [begin, end, step] : {std::array<std::size_t, 3>{0, 4, 1}, {4, 8, 4}}) {
        owners.emplace_back([&, begin, end, step] {
            for (int round = 0; round < Rounds; ++round) {
                const std::size_t first = begin + (static_cast<std::size_t>(round) * step) %
                                                      (end - begin);
                const std::size_t last = first + step;
                memory.Cache(first, last);
                memory.Uncache(first, last);
                // Nothing may arm an uncached page, so what holds now holds until it is cached.
                for (int look = 0; look < 4; ++look) {
                    for (std::size_t i = first; i < last; ++i) {
                        if (memory.pages[i].denied.load(std::memory_order_acquire)) {
                            stuck.fetch_add(1, std::memory_order_relaxed);
                        }
                    }
                }
            }
        });
    }
    for (auto& thread : owners) {
        thread.join();
    }
    stop.store(true, std::memory_order_relaxed);
    for (auto& thread : arming) {
        thread.join();
    }
    INFO("traps " << memory.traps_set.load() << ", lock-free " << memory.lock_free.load()
                  << ", repaired " << memory.repaired.load());
    CHECK(memory.lock_free.load() != 0);
    REQUIRE(stuck.load() == 0);
    for (const auto& page : memory.pages) {
        REQUIRE_FALSE(page.denied.load());
        REQUIRE_FALSE(page.armed.load());
    }
}
