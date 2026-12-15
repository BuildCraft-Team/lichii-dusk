// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include "common/assert.h"
#include "core/hle/kernel/k_interrupt_manager.h"
#include "core/hle/kernel/k_spin_lock.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/physical_core.h"

namespace Kernel {

class KernelCore;
class GlobalSchedulerContext;

template <typename SchedulerType>
class KAbstractSchedulerLock {
public:
    explicit KAbstractSchedulerLock(KernelCore& kernel) : m_kernel{kernel} {}

    bool IsLockedByCurrentThread() const {
        return m_owner_thread.load(std::memory_order_relaxed) == GetCurrentThreadPointer(m_kernel);
    }

    bool IsLockedByThread(const KThread* thread) const {
        return m_owner_thread.load(std::memory_order_relaxed) == thread;
    }

    void Lock(KThread* cur_thread) {
        DEBUG_ASSERT(cur_thread == GetCurrentThreadPointer(m_kernel));
        if (m_owner_thread.load(std::memory_order_relaxed) == cur_thread) {
            // If we already own the lock, the lock count should be > 0.
            // For debug, ensure this is true.
            DEBUG_ASSERT(m_lock_count > 0);
        } else {
            // Otherwise, we want to disable scheduling and acquire the spinlock.
            DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() >= 0);
            cur_thread->DisableDispatch(m_kernel);
            m_spin_lock.Lock();

            DEBUG_ASSERT(m_lock_count == 0);
            DEBUG_ASSERT(m_owner_thread.load(std::memory_order_relaxed) == nullptr);

            // Take ownership of the lock.
            m_owner_thread.store(cur_thread, std::memory_order_relaxed);
        }

        // Increment the lock count.
        m_lock_count++;
    }

    void Lock() {
        this->Lock(GetCurrentThreadPointer(m_kernel));
    }

    void Unlock(KThread* cur_thread) {
        DEBUG_ASSERT(cur_thread == GetCurrentThreadPointer(m_kernel));
        DEBUG_ASSERT(m_owner_thread.load(std::memory_order_relaxed) == cur_thread);
        DEBUG_ASSERT(m_lock_count > 0);

        // Release an instance of the lock.
        if ((--m_lock_count) == 0) {
#if !defined(__x86_64__) && !defined(_M_X64)
            // Perform a memory barrier here. (On x86-64 TSO, m_spin_lock.Unlock() uses xchg.)
            std::atomic_thread_fence(std::memory_order_seq_cst);
#endif

            // We're no longer going to hold the lock. Take note of what cores need scheduling.
            const u64 cores_needing_scheduling =
                SchedulerType::UpdateHighestPriorityThreads(m_kernel, cur_thread);

            // Note that we no longer hold the lock, and unlock the spinlock.
            m_owner_thread.store(nullptr, std::memory_order_relaxed);
            m_spin_lock.Unlock();

            // Enable scheduling, and perform a rescheduling operation.
            SchedulerType::EnableScheduling(m_kernel, cores_needing_scheduling, cur_thread);
        }
    }

    void Unlock() {
        this->Unlock(GetCurrentThreadPointer(m_kernel));
    }

    /// Release the scheduler lock from inside a JIT SVC callback without yielding the fiber
    /// directly. Sends IPIs to any other cores that need scheduling, re-enables dispatch, and
    /// returns true iff the current core needs a reschedule (caller must HaltExecution(BreakLoop)).
    bool UnlockInJit(KThread* cur_thread, SchedulerType* cur_scheduler) {
        DEBUG_ASSERT(m_owner_thread.load(std::memory_order_relaxed) == cur_thread);
        DEBUG_ASSERT(m_lock_count > 0);

        if ((--m_lock_count) != 0) [[unlikely]] {
            return false;
        }

#if !defined(__x86_64__) && !defined(_M_X64)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif

        const u64 cores_needing =
            SchedulerType::UpdateHighestPriorityThreads(m_kernel, cur_thread);
        m_owner_thread.store(nullptr, std::memory_order_relaxed);
        m_spin_lock.Unlock();

        const u64 self_bit = 1ULL << cur_scheduler->GetCoreId();
        if (const u64 others = cores_needing & ~self_bit; others != 0) {
            SchedulerType::RescheduleCores(m_kernel, others);
        }

        DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() == 1);
        cur_thread->EnableDispatch(m_kernel);

        return ((cores_needing & self_bit) != 0) || cur_scheduler->NeedsScheduling();
    }

    /// Acquire/release the underlying scheduler spinlock without triggering a reschedule on unlock.
    /// Caller must NOT modify scheduler state or make any thread runnable while held.
    void LockRaw() {
        m_spin_lock.Lock();
    }
    void UnlockRaw() {
        m_spin_lock.Unlock();
    }
    /// Promote an already-held LockRaw() acquisition to full scheduler lock ownership.
    /// Caller must hold m_spin_lock via LockRaw() with GetDisableDispatchCount() == 0.
    void PromoteRaw(KThread* cur_thread) {
        DEBUG_ASSERT(cur_thread == GetCurrentThreadPointer(m_kernel));
        DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() == 0);
        DEBUG_ASSERT(m_lock_count == 0);
        DEBUG_ASSERT(m_owner_thread.load(std::memory_order_relaxed) == nullptr);
        cur_thread->DisableDispatch(m_kernel);
        m_owner_thread.store(cur_thread, std::memory_order_relaxed);
        m_lock_count = 1;
    }

private:
    friend class GlobalSchedulerContext;

    KernelCore& m_kernel;
    alignas(64) KAlignedSpinLock m_spin_lock{};
    s32 m_lock_count{};
    std::atomic<KThread*> m_owner_thread{};
};

} // namespace Kernel
