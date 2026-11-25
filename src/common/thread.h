// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: 2013 Dolphin Emulator Project
// SPDX-FileCopyrightText: 2014 Citra Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <mutex>
#include <thread>
#include "common/common_types.h"
#include "common/polyfill_thread.h"

#ifdef _WIN32
struct _RTL_SRWLOCK;
#if !defined(_SYNCHAPI_H_) && !defined(SRWLOCK_INIT)
extern "C" {
#if defined(_MSC_VER)
__declspec(dllimport) void __stdcall AcquireSRWLockExclusive(_RTL_SRWLOCK* SRWLock);
__declspec(dllimport) void __stdcall ReleaseSRWLockExclusive(_RTL_SRWLOCK* SRWLock);
__declspec(dllimport) unsigned char __stdcall TryAcquireSRWLockExclusive(_RTL_SRWLOCK* SRWLock);
#else
void __stdcall AcquireSRWLockExclusive(_RTL_SRWLOCK* SRWLock);
void __stdcall ReleaseSRWLockExclusive(_RTL_SRWLOCK* SRWLock);
__declspec(dllimport) unsigned char __stdcall TryAcquireSRWLockExclusive(_RTL_SRWLOCK* SRWLock);
#endif
}
#endif
#endif

namespace Common {

/// Lightweight native mutex (Win32 SRWLOCK on Windows, std::mutex elsewhere).
/// Avoids cross-DLL libwinpthread mutex overhead on MSYS2/MinGW without pulling <windows.h>
/// into public headers.
class NativeMutex {
public:
    constexpr NativeMutex() noexcept = default;
    ~NativeMutex() = default;

    NativeMutex(const NativeMutex&) = delete;
    NativeMutex& operator=(const NativeMutex&) = delete;

#ifdef _WIN32
    void lock() noexcept {
        ::AcquireSRWLockExclusive(reinterpret_cast<::_RTL_SRWLOCK*>(&handle));
    }
    void unlock() noexcept {
        ::ReleaseSRWLockExclusive(reinterpret_cast<::_RTL_SRWLOCK*>(&handle));
    }
    [[nodiscard]] bool try_lock() noexcept {
        return ::TryAcquireSRWLockExclusive(reinterpret_cast<::_RTL_SRWLOCK*>(&handle)) != 0;
    }

private:
    void* handle{nullptr};
#else
    void lock() {
        mutex.lock();
    }
    void unlock() {
        mutex.unlock();
    }
    [[nodiscard]] bool try_lock() {
        return mutex.try_lock();
    }

private:
    std::mutex mutex;
#endif
};

class Event {
public:
#ifdef _WIN32
    ~Event();

    void Set();
    void Wait();
    void Reset();
#else
    void Set() {
        std::scoped_lock lk{mutex};
        if (!is_set) {
            is_set = true;
            condvar.notify_one();
        }
    }

    void Wait() {
        std::unique_lock lk{mutex};
        condvar.wait(lk, [&] { return is_set.load(); });
        is_set = false;
    }

    void Reset() {
        std::unique_lock lk{mutex};
        // no other action required, since wait loops on the predicate and any lingering signal will
        // get cleared on the first iteration
        is_set = false;
    }
#endif

    bool WaitFor(const std::chrono::nanoseconds time);

    /// Like WaitFor, but always blocks in the OS. On Windows, WaitFor keeps the thread running
    /// in a hardware wait; this sleeps on a high-resolution waitable timer instead.
    bool SleepFor(const std::chrono::nanoseconds time);

    /// Like WaitFor, but never blocks in the OS: waits in WaitForFlag, so a wake ends within
    /// microseconds of the deadline. For short waits; the thread counts as running throughout.
    bool SpinFor(const std::chrono::nanoseconds time);

    template<class Clock, class Duration>
    bool WaitUntil(const std::chrono::time_point<Clock, Duration> time) {
#ifdef _WIN32
        while (true) {
            const auto now = Clock::now();
            if (now >= time) {
                return TryConsume();
            }
            const auto remaining_ms =
                std::chrono::ceil<std::chrono::milliseconds>(time - now).count();
            if (remaining_ms <= 0) {
                return TryConsume();
            }
            const u32 wait_ms = static_cast<u32>((std::min<s64>)(remaining_ms, 0x7FFFFFFFLL));
            if (WaitForCvMs(wait_ms)) {
                return true;
            }
        }
#else
        std::unique_lock lk{mutex};
        if (!condvar.wait_until(lk, time, [this] { return is_set.load(); }))
            return false;
        is_set = false;
        return true;
#endif
    }

    [[nodiscard]] bool IsSet() const {
        return is_set;
    }

private:
#ifdef _WIN32
    void WakeSleeper();
    bool TryConsume();
    bool WaitForCvMs(u32 timeout_ms);
#endif

    alignas(64) std::atomic<bool> is_set{false};
#ifdef _WIN32
    void* srwlock{nullptr};
    void* condvar{nullptr};
    void* sleep_wake{nullptr};
    u32 sleepers{};
    u32 cv_waiters{};
#else
    std::condition_variable condvar;
    std::mutex mutex;
#endif
};

class Barrier {
public:
    explicit Barrier(std::size_t count_) : count(count_) {}

    /// Blocks until all "count" threads have called Sync()
    bool Sync(std::stop_token token = {}) {
        std::unique_lock lk{mutex};
        const std::size_t current_generation = generation;

        if (++waiting == count) {
            generation++;
            waiting = 0;
            condvar.notify_all();
            return true;
        } else {
            condvar.wait(lk, token,
                        [this, current_generation] { return current_generation != generation; });
            return !token.stop_requested();
        }
    }

private:
    std::condition_variable_any condvar;
    std::mutex mutex;
    std::size_t count;
    std::size_t waiting = 0;
    std::size_t generation = 0; // Incremented once each time the barrier is used
};

enum class ThreadPriority : u32 {
    Low = 0,
    Normal = 1,
    High = 2,
    VeryHigh = 3,
    Critical = 4,
};

enum class ThreadPlacement : u32 {
    Default = 0,
    Background = 1,
    Efficiency = 2,
};

void SetCurrentThreadPriority(ThreadPriority new_priority);
void SetCurrentThreadName(const char* name);
void SetCurrentThreadToPerformanceCores();
void SetCurrentThreadToEfficiencyCores();
void SetCurrentThreadToBackgroundWork();
void SetCurrentThreadToAllCores();

enum class PinnedRole : u32 { GpuFront, GpuBack, GuestCore };

/// The experimental pin_gpu_threads setting (Windows and Linux): the split GPU thread's front and
/// back each get a physical performance core of their own and the guest cores keep off those two.
/// Skipped, with one log line, on CPUs with too few cores, with EDEN_HYBRID_CORES=0 (Windows), and
/// on other hosts.
void PinCurrentThread(PinnedRole role);

enum class SmartPinRole : u32 {
    GuestCore0,
    GuestCore1,
    GuestCore2,
    GuestCore3,
    GuestCore4,
    GuestCore5,
    GpuFront,
    GpuBack,
    VulkanWorker,
    HostTiming,
    Auxiliary,
};

/// Smart 6-core (6..7 P-core) pinning: dedicates P1 to GuestCore0 so no SMT sibling shares its
/// L2/ROB, while keeping all other heavy threads on {P0, P2..P(N-1)}. Controlled by
/// EDEN_NX2_SMART_PIN (default 1 = 1+5, 2 = 1+5 strict 1:1 guests, 3 = 1+1+4, 0 = off).
void ApplySmartThreadPinning(SmartPinRole role);

/// Number of physical cores of the host's fastest class (e.g. 6 on i5-12400F).
std::size_t PhysicalPerformanceCores();

/// Logical processors of the host's fastest class (CountFastLogical), or EDEN_NX2_FAST_CPUS=N to
/// test the decisions that depend on it. Logged once.
std::size_t FastLogicalProcessors();

void RefreshThreadPolicies();
void PollThreadPolicies();

/// How long to poll before blocking next time, after a wait of `waited` that polled `poll`, with
/// `limit` the longest poll. This is the cpuidle-haltpoll governor's rule (Linux,
/// drivers/cpuidle/governors/haltpoll.c): a wait a longer poll would have caught doubles the poll,
/// and one longer than the limit, which no poll catches, halves it. The poll never drops below an
/// eighth of the limit, so the quickest wake-ups stay cheap.
constexpr std::chrono::nanoseconds NextPollWindow(std::chrono::nanoseconds poll,
                                                  std::chrono::nanoseconds waited,
                                                  std::chrono::nanoseconds limit) {
    if (waited <= poll) {
        return poll;
    }
    if (waited <= limit) {
        return std::min(poll * 2, limit);
    }
    return std::max(poll / 2, limit / 8);
}

/// Waits until flag is true or the deadline passes, and returns the flag. Where the CPU has a
/// user-mode wait on an address (MWAITX on AMD, UMWAIT on Intel) the thread waits in it: a store to
/// the flag's cache line ends the wait within a few hundred nanoseconds, and the core neither
/// issues instructions nor enters the OS meanwhile. Other CPUs yield until then.
bool WaitForFlag(const std::atomic<bool>& flag, std::chrono::steady_clock::time_point deadline);
bool WaitForFlag(const std::atomic<bool>& flag, std::chrono::nanoseconds duration);

/// Waits until `word.load(acquire) == target` or the deadline/duration passes. When `out_start_tsc`
/// and `out_end_tsc` are provided on x86-64 with invariant TSC, exports the start/end TSC ticks
/// already sampled internally so callers can compute elapsed wait time without extra RDTSC flushes.
bool WaitForFlagEquals(const std::atomic<u32>& word, u32 target,
                       std::chrono::steady_clock::time_point deadline);
bool WaitForFlagEquals(const std::atomic<u32>& word, u32 target, std::chrono::nanoseconds duration,
                       u64* out_start_tsc = nullptr, u64* out_end_tsc = nullptr);

} // namespace Common
