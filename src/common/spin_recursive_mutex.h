// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

#include "common/assert.h"
#include "common/atomic_wait.h"

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace Common {

inline void SpinPause() noexcept {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

/// Acquires two mutexes in canonical order (first, then second) and releases in reverse order,
/// avoiding std::lock livelock retries and try_lock loops when a global lock order holds.
template <typename M1, typename M2>
class OrderedDualLock {
public:
    explicit OrderedDualLock(M1& first, M2& second) noexcept : m_first{first}, m_second{second} {
        m_first.lock();
        m_second.lock();
    }

    ~OrderedDualLock() noexcept {
        m_second.unlock();
        m_first.unlock();
    }

    OrderedDualLock(const OrderedDualLock&) = delete;
    OrderedDualLock& operator=(const OrderedDualLock&) = delete;
    OrderedDualLock(OrderedDualLock&&) = delete;
    OrderedDualLock& operator=(OrderedDualLock&&) = delete;

private:
    M1& m_first;
    M2& m_second;
};

/// EDEN_NX2_GPU_PROFILE: contended SpinRecursiveMutex acquisitions, their wait and how many slept.
struct SpinMutexContention {
    std::uint64_t count{};
    std::uint64_t ns{};
    std::uint64_t sleeps{};
};
struct SharedSpinMutexContention {
    std::atomic<std::uint64_t> count{};
    std::atomic<std::uint64_t> ns{};
    std::atomic<std::uint64_t> sleeps{};
};
inline bool g_count_spin_contention{};
inline thread_local SpinMutexContention t_spin_contention{};
inline SharedSpinMutexContention g_spin_contention{};

/// A recursive mutex that spins briefly before sleeping. The GPU caches' locks are taken tens of
/// thousands of times a second by the GPU thread, the fencing thread and CPU write traps, and
/// held for microseconds: std::recursive_mutex put a waiting thread to sleep at once, and its
/// wake-up took longer than the critical section (title 1's GPU thread spent ~8% asleep there).
class alignas(64) SpinRecursiveMutex {
public:
    void lock() {
        const std::uint32_t self = FastThreadId();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) [[unlikely]] {
            LockContended();
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
    }

    bool try_lock() {
        const std::uint32_t self = FastThreadId();
        if (owner.load(std::memory_order_relaxed) == self) {
            ++depth;
            return true;
        }
        std::uint32_t expected = 0;
        if (!state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                           std::memory_order_relaxed)) {
            return false;
        }
        owner.store(self, std::memory_order_relaxed);
        depth = 1;
        return true;
    }

    [[nodiscard]] bool HeldByCurrentThread() const noexcept {
        return owner.load(std::memory_order_relaxed) == FastThreadId();
    }

    void unlock() {
        if (--depth != 0) {
            return;
        }
        owner.store(0, std::memory_order_relaxed);
        if (state.exchange(0, std::memory_order_release) == 2) [[unlikely]] {
            AtomicNotifyOne(state);
        }
    }

private:
    // ~4.5 microseconds on Alder Lake (140-cycle _mm_pause) before sleeping.
    static constexpr int SpinCount = 128;

    [[nodiscard]] static inline std::uint32_t FastThreadId() noexcept {
#if defined(_WIN32) && defined(__x86_64__) && !defined(_MSC_VER)
        // Win64 TEB->ClientId.UniqueThread at gs:[0x48]: single 1-cycle mov, always non-zero.
        std::uint32_t tid;
        asm("movl %%gs:0x48, %0" : "=r"(tid));
        return tid;
#elif defined(_WIN32) && defined(_M_X64) && defined(_MSC_VER)
        return static_cast<std::uint32_t>(__readgsdword(0x48));
#else
        static std::atomic<std::uint32_t> next_id{1};
        static thread_local const std::uint32_t tid =
            next_id.fetch_add(1, std::memory_order_relaxed);
        return tid;
#endif
    }

    static void Pause() noexcept {
        SpinPause();
    }

    LICHII_COLD_NO_INLINE void LockContended() {
        if (g_count_spin_contention) {
            const auto start = std::chrono::steady_clock::now();
            const bool slept = Acquire();
            const auto ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start)
                    .count());
            ++t_spin_contention.count;
            t_spin_contention.ns += ns;
            t_spin_contention.sleeps += slept ? 1 : 0;
            g_spin_contention.count.fetch_add(1, std::memory_order_relaxed);
            g_spin_contention.ns.fetch_add(ns, std::memory_order_relaxed);
            g_spin_contention.sleeps.fetch_add(slept ? 1 : 0, std::memory_order_relaxed);
            return;
        }
        Acquire();
    }

    /// Returns whether it slept.
    bool Acquire() {
        for (int spin = 0; spin < SpinCount; ++spin) {
            Pause();
            if (state.load(std::memory_order_relaxed) == 0) {
                std::uint32_t expected = 0;
                if (state.compare_exchange_weak(expected, 1, std::memory_order_acquire,
                                                std::memory_order_relaxed)) {
                    return false;
                }
            }
        }
        // 2: held with (possible) sleepers; taken this way it stays marked, so its unlock wakes
        // the next sleeper.
        while (state.exchange(2, std::memory_order_acquire) != 0) {
            AtomicWait(state, 2, std::memory_order_relaxed);
        }
        return true;
    }

    std::atomic<std::uint32_t> state{0}; ///< 0 free, 1 held, 2 held with sleepers
    std::atomic<std::uint32_t> owner{0}; ///< Non-zero owning thread ID, or 0 when unowned
    std::uint32_t depth{};               ///< Recursion depth, touched only by the owner
};

} // namespace Common
