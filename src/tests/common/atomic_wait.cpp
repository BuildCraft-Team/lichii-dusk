// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <array>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>

#include "common/atomic_wait.h"

TEST_CASE("AtomicWait returns at once when the value already differs", "[common][atomic_wait]") {
    std::atomic<std::uint32_t> value{1};
    Common::AtomicWait(value, 0);
    Common::AtomicWait(value, 2, std::memory_order_acquire);
    // Nobody waits.
    Common::AtomicNotifyOne(value);
    Common::AtomicNotifyAll(value);
    REQUIRE(value.load() == 1);
}

TEMPLATE_TEST_CASE("AtomicWait compares the whole value", "[common][atomic_wait]", std::uint8_t,
                   std::uint16_t, std::uint32_t, std::uint64_t) {
    // Only the top bit changes, so a wait on too few bytes would never return.
    constexpr TestType top = static_cast<TestType>(TestType{1}
                                                   << (std::numeric_limits<TestType>::digits - 1));
    std::array<std::atomic<TestType>, 3> values{};
    std::atomic<bool> woken{};
    std::thread waiter{[&] {
        Common::AtomicWait(values[1], TestType{0}, std::memory_order_acquire);
        woken.store(true, std::memory_order_release);
    }};
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    REQUIRE_FALSE(woken.load(std::memory_order_acquire));
    // A wake without a change must not end the wait, nor one for its neighbours.
    Common::AtomicNotifyAll(values[1]);
    values[0].store(top);
    values[2].store(top);
    Common::AtomicNotifyAll(values[0]);
    Common::AtomicNotifyAll(values[2]);
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    REQUIRE_FALSE(woken.load(std::memory_order_acquire));

    values[1].store(top, std::memory_order_release);
    Common::AtomicNotifyOne(values[1]);
    waiter.join();
    REQUIRE(woken.load());
}

TEST_CASE("AtomicNotifyAll wakes every waiter", "[common][atomic_wait]") {
    std::atomic<std::uint64_t> value{};
    std::vector<std::thread> waiters;
    for (int i = 0; i < 6; ++i) {
        waiters.emplace_back([&] { Common::AtomicWait(value, 0, std::memory_order_acquire); });
    }
    std::this_thread::sleep_for(std::chrono::milliseconds{20});
    value.store(1, std::memory_order_release);
    Common::AtomicNotifyAll(value);
    for (auto& waiter : waiters) {
        waiter.join();
    }
    SUCCEED();
}

TEST_CASE("AtomicWait loses no wake between threads that take turns", "[common][atomic_wait]") {
    // GpuSplit's two sides: a lost wake hangs this. Several pairs, as the guest cores, the GPU
    // threads and the copier wait at the same time.
    constexpr std::uint32_t Rounds = 20000;
    constexpr std::size_t Pairs = 4;
    struct Pair {
        std::atomic<std::uint32_t> ping{};
        std::atomic<std::uint32_t> pong{};
    };
    std::array<Pair, Pairs> pairs{};
    std::vector<std::thread> threads;
    for (Pair& pair : pairs) {
        threads.emplace_back([&pair] {
            for (std::uint32_t i = 0; i < Rounds; ++i) {
                pair.ping.store(i + 1, std::memory_order_seq_cst);
                Common::AtomicNotifyOne(pair.ping);
                Common::AtomicWait(pair.pong, i, std::memory_order_acquire);
            }
        });
        threads.emplace_back([&pair] {
            for (std::uint32_t i = 0; i < Rounds; ++i) {
                Common::AtomicWait(pair.ping, i, std::memory_order_acquire);
                pair.pong.store(i + 1, std::memory_order_seq_cst);
                Common::AtomicNotifyOne(pair.pong);
            }
        });
    }
    for (auto& thread : threads) {
        thread.join();
    }
    for (const Pair& pair : pairs) {
        REQUIRE(pair.ping.load() == Rounds);
        REQUIRE(pair.pong.load() == Rounds);
    }
}
