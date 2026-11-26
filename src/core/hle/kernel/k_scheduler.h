// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>

#include "common/common_types.h"
#include "core/hle/kernel/global_scheduler_context.h"
#include "core/hle/kernel/k_priority_queue.h"
#include "core/hle/kernel/k_scheduler_lock.h"
#include "core/hle/kernel/k_scoped_lock.h"
#include "core/hle/kernel/k_spin_lock.h"
#include "core/hle/kernel/k_thread.h"

namespace Common {
class Fiber;
}

namespace Core {
class System;
}

namespace Kernel {

class KernelCore;
class KInterruptTaskManager;
class KProcess;
class KThread;
class KScopedDisableDispatch;
class KScopedSchedulerLock;
class KScopedSchedulerLockAndSleep;

class alignas(64) KScheduler final {
public:
    LICHII_NON_COPYABLE(KScheduler);
    LICHII_NON_MOVEABLE(KScheduler);

    using LockType = KAbstractSchedulerLock<KScheduler>;

    explicit KScheduler(KernelCore& kernel);
    ~KScheduler();

    void Initialize(KernelCore& kernel, KThread* main_thread, KThread* idle_thread, s32 core_id);
    void Activate(KernelCore& kernel);
    void OnThreadStart(KernelCore& kernel);
    void Unload(KernelCore& kernel, KThread* thread);
    void Reload(KernelCore& kernel, KThread* thread);

    void SetInterruptTaskRunnable(KernelCore& kernel);
    void RequestScheduleOnInterrupt(KernelCore& kernel);
    void PreemptSingleCore(KernelCore& kernel);

    u64 GetIdleCount() {
        return m_state.idle_count;
    }

    KThread* GetIdleThread() const {
        return m_idle_thread;
    }

    bool IsIdle() const {
        return m_current_thread.load(std::memory_order_acquire) == m_idle_thread;
    }

    KThread* GetPreviousThread() const {
        return m_state.prev_thread.load(std::memory_order_acquire);
    }

    KThread* GetSchedulerCurrentThread() const {
        return m_current_thread.load(std::memory_order_acquire);
    }

    KThread* GetHighestPriorityThread() const {
        return m_state.highest_priority_thread;
    }

    s64 GetLastContextSwitchTime() const {
        return m_last_context_switch_time;
    }

    s32 GetCoreId() const {
        return m_core_id;
    }

    bool NeedsScheduling() const {
        return m_state.needs_scheduling.load(std::memory_order_acquire);
    }

    bool NeedsSchedulingRelaxed() const {
        return m_state.needs_scheduling.load(std::memory_order_relaxed);
    }

    void RescheduleCurrentCoreImpl(KernelCore& kernel);
    void RescheduleCurrentCoreImpl(KernelCore& kernel, KThread* cur_thread);

    // Static public API.
    static bool CanSchedule(KernelCore& kernel) {
        return GetCurrentThread(kernel).GetDisableDispatchCount() == 0;
    }
    static bool IsSchedulerLockedByCurrentThread(KernelCore& kernel) {
        return kernel.GlobalSchedulerContext().m_scheduler_lock.IsLockedByCurrentThread();
    }

    static bool IsSchedulerUpdateNeeded(KernelCore& kernel) {
        const auto& ctx = kernel.GlobalSchedulerContext();
        return (ctx.m_dirty_core_mask | ctx.m_idle_scan_mask) != 0;
    }
    static void SetSchedulerUpdateNeeded(KernelCore& kernel) {
        auto& ctx = kernel.GlobalSchedulerContext();
        ctx.m_dirty_core_mask |=
            GlobalSchedulerContext::AllCoresMask | GlobalSchedulerContext::DummyUpdateBit;
        ctx.m_idle_scan_mask |= ctx.m_idle_core_mask;
    }
    static void MarkCoresDirty(KernelCore& kernel, u64 mask) {
        kernel.GlobalSchedulerContext().m_dirty_core_mask |= mask;
    }
    static void MarkIdleCoresForScan(KernelCore& kernel, u64 mask) {
        kernel.GlobalSchedulerContext().m_idle_scan_mask |= mask;
    }
    static void ClearSchedulerUpdateNeeded(KernelCore& kernel) {
        auto& ctx = kernel.GlobalSchedulerContext();
        ctx.m_dirty_core_mask = 0;
        ctx.m_idle_scan_mask = 0;
    }

    static void DisableScheduling(KernelCore& kernel);
    static void EnableScheduling(KernelCore& kernel, u64 cores_needing_scheduling);
    static void EnableScheduling(KernelCore& kernel, u64 cores_needing_scheduling,
                                 KThread* cur_thread);

    static u64 UpdateHighestPriorityThreads(KernelCore& kernel);
    static u64 UpdateHighestPriorityThreads(KernelCore& kernel, KThread* cur_thread);

    static void ClearPreviousThread(KernelCore& kernel, KThread* thread);

    static void OnThreadStateChanged(KernelCore& kernel, KThread* thread, ThreadState old_state);
    static void OnThreadPriorityChanged(KernelCore& kernel, KThread* thread, s32 old_priority);
    static void OnThreadAffinityMaskChanged(KernelCore& kernel, KThread* thread,
                                            const KAffinityMask& old_affinity, s32 old_core);

    static void RotateScheduledQueue(KernelCore& kernel, s32 core_id, s32 priority);
    static void RescheduleCores(KernelCore& kernel, u64 cores_needing_scheduling);

    static void YieldWithoutCoreMigration(KernelCore& kernel);
    static void YieldWithCoreMigration(KernelCore& kernel);
    static void YieldToAnyThread(KernelCore& kernel);
    static bool TryFastYieldInJit(KernelCore& kernel, s64 ns);
    static bool TryFastYieldInJit(KernelCore& kernel, KThread* cur_thread,
                                  KScheduler* cur_scheduler, s64 ns);

private:
    // Static private API.
    static KSchedulerPriorityQueue& GetPriorityQueue(KernelCore& kernel) {
        return kernel.GlobalSchedulerContext().m_priority_queue;
    }
    static u64 UpdateHighestPriorityThreadsImpl(KernelCore& kernel, KThread* cur_thread);

    static void RescheduleCurrentHLEThread(KernelCore& kernel);
    static void RescheduleCurrentHLEThread(KernelCore& kernel, KThread* cur_thread);

    // Instanced private API.
    bool ScheduleImpl(KernelCore& kernel, KThread* cur_thread);
    void ScheduleImplFiber(KernelCore& kernel);
    void SwitchThread(KernelCore& kernel, KThread* cur_thread, KThread* next_thread);

    bool Schedule(KernelCore& kernel, KThread* cur_thread);
    void ScheduleOnInterrupt(KernelCore& kernel);

    void RescheduleOtherCores(KernelCore& kernel, u64 cores_needing_scheduling);
    void RescheduleCurrentCore(KernelCore& kernel);
    void RescheduleCurrentCore(KernelCore& kernel, KThread* cur_thread);

    u64 UpdateHighestPriorityThread(KernelCore& kernel, KThread* thread);

private:
    friend class KScopedDisableDispatch;

    struct SchedulingState {
        std::atomic<bool> needs_scheduling{false};
        bool interrupt_task_runnable{false};
        bool should_count_idle{false};
        u64 idle_count{0};
        KThread* highest_priority_thread{nullptr};
        void* idle_thread_stack{nullptr};
        std::atomic<KThread*> prev_thread{nullptr};
        KInterruptTaskManager* interrupt_task_manager{nullptr};
    };

    SchedulingState m_state;
    bool m_is_active{false};
    s32 m_core_id{0};
    s64 m_last_context_switch_time{0};
    KThread* m_idle_thread{nullptr};
    std::atomic<KThread*> m_current_thread{nullptr};
    std::shared_ptr<Common::Fiber> m_switch_fiber{};
    KThread* m_switch_cur_thread{};
    KThread* m_switch_highest_priority_thread{};
    bool m_switch_from_schedule{};
};

class KScopedSchedulerLock {
public:
    explicit KScopedSchedulerLock(KernelCore& kernel)
        : m_lock(kernel.GlobalSchedulerContext().m_scheduler_lock),
          m_cur_thread(GetCurrentThreadPointer(kernel)) {
        m_lock.Lock(m_cur_thread);
    }
    explicit KScopedSchedulerLock(KernelCore& kernel, KThread* cur_thread)
        : m_lock(kernel.GlobalSchedulerContext().m_scheduler_lock), m_cur_thread(cur_thread) {
        m_lock.Lock(m_cur_thread);
    }
    ~KScopedSchedulerLock() {
        m_lock.Unlock(m_cur_thread);
    }

    KScopedSchedulerLock(const KScopedSchedulerLock&) = delete;
    KScopedSchedulerLock& operator=(const KScopedSchedulerLock&) = delete;
    KScopedSchedulerLock(KScopedSchedulerLock&&) = delete;
    KScopedSchedulerLock& operator=(KScopedSchedulerLock&&) = delete;

private:
    KScheduler::LockType& m_lock;
    KThread* m_cur_thread;
};

} // namespace Kernel
