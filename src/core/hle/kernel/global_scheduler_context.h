// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <boost/container/small_vector.hpp>

#include "common/common_types.h"
#include "core/hardware_properties.h"
#include "core/hle/kernel/k_priority_queue.h"
#include "core/hle/kernel/k_scheduler_lock.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/svc_types.h"

namespace Kernel {

class KernelCore;
class SchedulerLock;

using KSchedulerPriorityQueue =
    KPriorityQueue<KThread, Core::Hardware::NUM_CPU_CORES, Svc::LowestThreadPriority,
                   Svc::HighestThreadPriority>;

static constexpr s32 HighestCoreMigrationAllowedPriority = 2;
static_assert(Svc::LowestThreadPriority >= HighestCoreMigrationAllowedPriority);
static_assert(Svc::HighestThreadPriority <= HighestCoreMigrationAllowedPriority);

class GlobalSchedulerContext final {
    friend class KScheduler;

public:
    static constexpr size_t MAX_THREADS = 256;
    using LockType = KAbstractSchedulerLock<KScheduler>;
    using ThreadList = boost::container::small_vector<KThread*, MAX_THREADS>;

    explicit GlobalSchedulerContext(KernelCore& kernel);
    ~GlobalSchedulerContext();

    /// @brief Returns a list of all threads managed by the scheduler
    /// This is only safe to iterate while holding the scheduler lock
    ThreadList const& GetThreadList() const noexcept {
        return m_thread_list;
    }
    LockType& SchedulerLock() noexcept {
        return m_scheduler_lock;
    }
    void AddThread(KThread* thread) noexcept;
    void RemoveThread(KThread* thread) noexcept;
    void PreemptThreads(KernelCore& kernel) noexcept;
    bool IsLocked() const noexcept;
    void UnregisterDummyThreadForWakeup(KThread* thread) noexcept;
    void RegisterDummyThreadForWakeup(KThread* thread) noexcept;
    /// Marks woken dummy threads runnable under KSpinLock and queues sleeping ones for
    /// post-unlock notification. Returns true iff NotifyDeferredDummyThreads() must run.
    bool WakeupWaitingDummyThreads(KernelCore& kernel) noexcept;
    static void NotifyDeferredDummyThreads() noexcept;

    void IncrementPinnedThreadCount() noexcept {
        ++m_pinned_thread_count;
    }
    void DecrementPinnedThreadCount() noexcept {
        DEBUG_ASSERT(m_pinned_thread_count > 0);
        --m_pinned_thread_count;
    }

private:
    friend class KScopedSchedulerLock;
    friend class KScopedSchedulerLockAndSleep;

    static constexpr u64 AllCoresMask = (1ULL << Core::Hardware::NUM_CPU_CORES) - 1;
    static constexpr u64 DummyUpdateBit = 1ULL << 63;

    u64 m_dirty_core_mask{};
    u64 m_idle_scan_mask{};
    u64 m_idle_core_mask{AllCoresMask};
    u32 m_pinned_thread_count{0};
    s64 m_schedule_sequence{0};
    KSchedulerPriorityQueue m_priority_queue;
    LockType m_scheduler_lock;
    alignas(64) std::mutex m_global_list_guard;
    /// Lists dummy threads pending wakeup on lock release
    ThreadList m_woken_dummy_threads;
    /// Lists all thread ids that aren't deleted/etc.
    ThreadList m_thread_list;
};

} // namespace Kernel
