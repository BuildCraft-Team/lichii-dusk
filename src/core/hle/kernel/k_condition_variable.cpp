// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <atomic>

#include "common/alignment.h"
#include "common/page_table.h"
#include "common/settings.h"
#include "core/arm/exclusive_monitor.h"
#include "core/core.h"
#include "core/hle/kernel/k_condition_variable.h"
#include "core/hle/kernel/k_memory_layout.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_scoped_scheduler_lock_and_sleep.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/k_thread_queue.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/svc_common.h"
#include "core/hle/kernel/svc_results.h"
#include "core/memory.h"

namespace Kernel {

namespace {

/// Returns a direct aligned host u32* ONLY when `vaddr` is 4-byte aligned, mapped, and plain
/// `Common::PageType::Memory` (not RasterizerCachedMemory, DebugMemory, or Unmapped).
/// Never bypasses HandleRasterizerWrite / HandleRasterizerDownload!
[[nodiscard]]
#if defined(__GNUC__) || defined(__clang__)
__attribute__((always_inline)) inline
#elif defined(_MSC_VER)
__forceinline
#else
inline
#endif
u32* TryGetPlainMemoryU32(const KProcess& process, u64 vaddr) noexcept {
    vaddr &= 0xffffffffffffULL;
    if ((vaddr & 3) != 0) [[unlikely]] {
        return nullptr;
    }
    const auto& pt = process.GetPageTable().GetImpl();
    const size_t page = static_cast<size_t>(vaddr >> Core::Memory::LICHII_PAGEBITS);
    if (page >= pt.entries.size()) [[unlikely]] {
        return nullptr;
    }
    const auto raw = pt.entries.data()[page].Raw();
    if (static_cast<Common::PageType>(raw.type) != Common::PageType::Memory) [[unlikely]] {
        return nullptr;
    }
    const uintptr_t pointer = Common::PageTable::PageEntryData::ExtractPointer(raw);
    if (pointer == 0) [[unlikely]] {
        return nullptr;
    }
    return reinterpret_cast<u32*>(pointer + vaddr);
}

bool ReadFromUserFast(KProcess& process, u32* out, KProcessAddress address) {
    const u64 addr = GetInteger(address);
    if (u32* const cell_ptr = TryGetPlainMemoryU32(process, addr); cell_ptr != nullptr) [[likely]] {
        *out = std::atomic_ref<u32>{*cell_ptr}.load(std::memory_order_relaxed);
        return true;
    }
    *out = process.GetMemory().Read32(addr);
    return true;
}

bool WriteToUserFast(KProcess& process, KProcessAddress address, u32 val) {
    const u64 addr = GetInteger(address);
    if (u32* const cell_ptr = TryGetPlainMemoryU32(process, addr); cell_ptr != nullptr) [[likely]] {
        std::atomic_ref<u32>{*cell_ptr}.store(val, std::memory_order_release);
        return true;
    }
    process.GetMemory().Write32(addr, val);
    return true;
}

void ClearHasWaiterFlag(KProcess& process, u64 cv_key) {
    constexpr u32 HasNoWaiterFlag = 0;
    if (u32* const cell_ptr = TryGetPlainMemoryU32(process, cv_key); cell_ptr != nullptr)
        [[likely]] {
        std::atomic_ref<u32> cell{*cell_ptr};
        if (cell.load(std::memory_order_relaxed) != HasNoWaiterFlag) {
            cell.store(HasNoWaiterFlag, std::memory_order_release);
        }
        return;
    }
    auto& memory = process.GetMemory();
    if (memory.Read32(cv_key) != HasNoWaiterFlag) {
        memory.Write32(cv_key, HasNoWaiterFlag);
    }
}

bool UpdateLockAtomic(KernelCore& kernel, KProcess& process, u32* out, KProcessAddress address,
                      u32 if_zero, u32 new_orr_mask, bool ignore_global_monitor,
                      u32* pre_resolved_cell = nullptr) {
    if (ignore_global_monitor) [[likely]] {
        const Common::ProcessAddress addr = GetInteger(address);
        u32* const cell_ptr = pre_resolved_cell != nullptr
                                  ? pre_resolved_cell
                                  : TryGetPlainMemoryU32(process, GetInteger(addr));
        if (cell_ptr != nullptr) [[likely]] {
            std::atomic_ref<u32> cell{*cell_ptr};
            u32 expected = cell.load(std::memory_order_acquire);
            if (expected != 0 && (expected & new_orr_mask) == new_orr_mask) [[unlikely]] {
                // HandleWaitMask is already set while we hold KScopedSchedulerLock, so no legal
                // unlock/handoff can clear *cell until we unlock KSpinLock; skip idempotent CAS.
                *out = expected;
                return true;
            }
            while (true) {
                const u32 value = expected ? (expected | new_orr_mask) : if_zero;
                if (cell.compare_exchange_weak(expected, value, std::memory_order_acq_rel,
                                               std::memory_order_relaxed)) [[likely]] {
                    *out = expected;
                    return true;
                }
                if (expected != 0 && (expected & new_orr_mask) == new_orr_mask) {
                    *out = expected;
                    return true;
                }
            }
        }
        auto& memory = process.GetMemory();
        u32 expected = memory.Read32(addr);
        if (expected != 0 && (expected & new_orr_mask) == new_orr_mask) {
            *out = expected;
            return true;
        }
        while (true) {
            const u32 value = expected ? (expected | new_orr_mask) : if_zero;
            if (memory.WriteExclusive32(addr, value, expected)) [[likely]] {
                *out = expected;
                return true;
            }
            expected = memory.Read32(addr);
            if (expected != 0 && (expected & new_orr_mask) == new_orr_mask) {
                *out = expected;
                return true;
            }
        }
    }

    auto& monitor = process.GetExclusiveMonitor();
    const auto current_core = kernel.CurrentPhysicalCoreIndex();

    u32 expected{};

    while (true) {
        // Load the value from the address.
        expected = monitor.ExclusiveRead32(current_core, GetInteger(address));

        // Orr in the new mask.
        u32 value = expected | new_orr_mask;

        // If the value is zero, use the if_zero value, otherwise use the newly orr'd value.
        if (!expected) {
            value = if_zero;
        }

        // Try to store.
        if (monitor.ExclusiveWrite32(current_core, GetInteger(address), value)) {
            break;
        }

        // If we failed to store, try again.
    }

    // We're done.
    *out = expected;
    return true;
}

class ThreadQueueImplForKConditionVariableWaitForAddress final : public KThreadQueue {
public:
    explicit ThreadQueueImplForKConditionVariableWaitForAddress(KernelCore& kernel)
        : KThreadQueue(kernel)
    {}

    virtual void CancelWait(KernelCore& kernel, KThread* waiting_thread, Result wait_result, bool cancel_timer_task) override {
        // Remove the thread as a waiter from its owner.
        if (KThread* owner = waiting_thread->GetLockOwner(kernel); owner != nullptr) {
            owner->RemoveWaiter(kernel, waiting_thread);
        }

        // Invoke the base cancel wait handler.
        KThreadQueue::CancelWait(kernel, waiting_thread, wait_result, cancel_timer_task);
    }
};

class ThreadQueueImplForKConditionVariableWaitConditionVariable final : public KThreadQueue {
private:
    KConditionVariable::ThreadTree* m_tree;

public:
    explicit ThreadQueueImplForKConditionVariableWaitConditionVariable(KernelCore& kernel, KConditionVariable::ThreadTree* t)
        : KThreadQueue(kernel)
        , m_tree(t)
    {}

    void CancelWait(KernelCore& kernel, KThread* waiting_thread, Result wait_result, bool cancel_timer_task) override {
        // Remove the thread as a waiter from its owner.
        if (KThread* owner = waiting_thread->GetLockOwner(kernel); owner != nullptr) {
            owner->RemoveWaiter(kernel, waiting_thread);
        }

        // If the thread is waiting on a condvar, remove it from the tree.
        if (waiting_thread->IsWaitingForConditionVariable()) {
            m_tree->erase(m_tree->iterator_to(*waiting_thread));
            waiting_thread->ClearConditionVariable();
        }

        // Invoke the base cancel wait handler.
        KThreadQueue::CancelWait(kernel, waiting_thread, wait_result, cancel_timer_task);
    }
};

} // namespace

KConditionVariable::KConditionVariable(Core::System& system) : m_system{system} {
    const auto accuracy = Settings::values.cpu_accuracy.GetValue();
    m_ignore_global_monitor = accuracy == Settings::CpuAccuracy::Auto ||
                              (accuracy == Settings::CpuAccuracy::Unsafe &&
                               Settings::values.cpuopt_unsafe_ignore_global_monitor);
}

KConditionVariable::~KConditionVariable() = default;

Result KConditionVariable::SignalToAddress(KernelCore& kernel, KProcessAddress addr) {
    KThread* owner_thread = GetCurrentThreadPointer(kernel);
    KProcess& cur_process = *owner_thread->GetOwnerProcess();

    // Signal the address.
    {
        KScopedSchedulerLock sl(kernel, owner_thread);

        // Remove waiter thread.
        bool has_waiters{};
        KThread* const next_owner_thread = owner_thread->RemoveUserWaiterByKey(kernel, std::addressof(has_waiters), addr);

        // Determine the next tag.
        u32 next_value{};
        if (next_owner_thread != nullptr) {
            next_value = next_owner_thread->GetAddressKeyValue();
            if (has_waiters) {
                next_value |= Svc::HandleWaitMask;
            }
        }

#if !defined(__x86_64__) && !defined(_M_X64)
        // Synchronize memory before proceeding. (x86-64 TSO + scheduler lock xchg orders writes.)
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif

        // Write the value to userspace.
        Result result{ResultSuccess};
        if (WriteToUserFast(cur_process, addr, next_value)) {
            result = ResultSuccess;
        } else {
            result = ResultInvalidCurrentMemory;
        }

        // If necessary, signal the next owner thread.
        if (next_owner_thread != nullptr) {
            next_owner_thread->EndWaitLocked(kernel, result);
        }

        R_RETURN(result);
    }
}

bool KConditionVariable::SignalToAddressInJit(KernelCore& kernel, KProcessAddress addr,
                                              Result& out_result, bool& out_needs_resched) {
    if (!kernel.IsMulticore()) [[unlikely]] {
        return false;
    }
    return SignalToAddressInJit(kernel, GetCurrentThreadPointer(kernel), kernel.CurrentScheduler(),
                                addr, out_result, out_needs_resched);
}

bool KConditionVariable::SignalToAddressInJit(KernelCore& kernel, KThread* owner_thread,
                                              KScheduler* cur_scheduler, KProcessAddress addr,
                                              Result& out_result, bool& out_needs_resched) {
    if (owner_thread == nullptr || cur_scheduler == nullptr ||
        owner_thread->GetDisableDispatchCount() != 0 || owner_thread->IsTerminationRequested())
        [[unlikely]] {
        return false;
    }

    const u64 raw_addr = GetInteger(addr);
    if (IsKernelAddress(raw_addr)) [[unlikely]] {
        out_result = ResultInvalidCurrentMemory;
        out_needs_resched = cur_scheduler->NeedsScheduling();
        return true;
    }
    if (!Common::IsAligned(raw_addr, sizeof(u32))) [[unlikely]] {
        out_result = ResultInvalidAddress;
        out_needs_resched = cur_scheduler->NeedsScheduling();
        return true;
    }

    KProcess& cur_process = *owner_thread->GetOwnerProcess();
    u32* const cell_ptr = TryGetPlainMemoryU32(cur_process, raw_addr);
    auto& lock = kernel.GlobalSchedulerContext().SchedulerLock();
    if (cell_ptr != nullptr) [[likely]] {
        lock.LockRaw();
        if (!owner_thread->HasAnyWaiter()) [[likely]] {
#if !defined(__x86_64__) && !defined(_M_X64)
            std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
            std::atomic_ref<u32>{*cell_ptr}.store(0, std::memory_order_release);
            lock.UnlockRaw();
            out_result = ResultSuccess;
            out_needs_resched = cur_scheduler->NeedsScheduling();
            return true;
        }
        lock.PromoteRaw(owner_thread);
    } else {
        lock.Lock(owner_thread);
    }

    // Remove waiter thread.
    bool has_waiters{};
    KThread* const next_owner_thread =
        owner_thread->RemoveUserWaiterByKey(kernel, std::addressof(has_waiters), addr);

    // Determine the next tag.
    u32 next_value{};
    if (next_owner_thread != nullptr) {
        next_value = next_owner_thread->GetAddressKeyValue();
        if (has_waiters) {
            next_value |= Svc::HandleWaitMask;
        }
    }

#if !defined(__x86_64__) && !defined(_M_X64)
    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif

    // Write the value to userspace.
    Result result{ResultSuccess};
    if (cell_ptr != nullptr) [[likely]] {
        std::atomic_ref<u32>{*cell_ptr}.store(next_value, std::memory_order_release);
    } else if (!WriteToUserFast(cur_process, addr, next_value)) {
        result = ResultInvalidCurrentMemory;
    }

    // If necessary, signal the next owner thread.
    if (next_owner_thread != nullptr) {
        next_owner_thread->EndWaitLocked(kernel, result);
    }

    out_result = result;
    out_needs_resched = lock.UnlockInJit(owner_thread, cur_scheduler);
    return true;
}

Result KConditionVariable::WaitForAddress(KernelCore& kernel, Handle handle, KProcessAddress addr, u32 value) {
    KThread* cur_thread = GetCurrentThreadPointer(kernel);
    KProcess& cur_process = *cur_thread->GetOwnerProcess();
    // Lockless fast-path bailout: userspace already set HandleWaitMask before entering the SVC,
    // so if the tag no longer matches (owner unlocked or handed off), return ResultSuccess
    // without contending on KScopedSchedulerLock.
    if (!cur_thread->IsTerminationRequested()) [[likely]] {
        u32 fast_tag{};
        if (ReadFromUserFast(cur_process, std::addressof(fast_tag), addr) &&
            fast_tag != (handle | Svc::HandleWaitMask)) {
            R_SUCCEED();
        }
    }
    ThreadQueueImplForKConditionVariableWaitForAddress wait_queue(kernel);

    // Wait for the address.
    {
        KScopedSchedulerLock sl(kernel, cur_thread);

        // Check if the thread should terminate.
        R_UNLESS(!cur_thread->IsTerminationRequested(), ResultTerminationRequested);

        // Read the tag from userspace.
        u32 test_tag{};
        R_UNLESS(ReadFromUserFast(cur_process, std::addressof(test_tag), addr), ResultInvalidCurrentMemory);

        // If the tag isn't the handle (with wait mask), we're done.
        R_SUCCEED_IF(test_tag != (handle | Svc::HandleWaitMask));

        // Borrow the lock owner thread under the handle table's per-core reader slot to avoid
        // Open/Close refcount RMWs; Remove() cannot close owner_thread while AddWaiter runs.
        const bool found = cur_process.GetHandleTable().WithObjectWithoutPseudoHandle<KThread>(
            kernel, handle, [&](KThread* owner_thread) {
                cur_thread->SetUserAddressKey(addr, value);
                owner_thread->AddWaiter(kernel, cur_thread);
            });
        R_UNLESS(found, ResultInvalidHandle);

        // Begin waiting.
        cur_thread->BeginWait(kernel, std::addressof(wait_queue));
        cur_thread->SetWaitReasonForDebugging(ThreadWaitReasonForDebugging::ConditionVar);
    }

    // Get the wait result.
    R_RETURN(cur_thread->GetWaitResult());
}

void KConditionVariable::SignalImpl(KernelCore& kernel, KProcess& cur_process, KThread* cur_thread,
                                    KThread* thread, u64& last_lock_addr, u32*& last_lock_cell) {
    // Check pre-conditions.
    DEBUG_ASSERT(KScheduler::IsSchedulerLockedByCurrentThread(kernel));

    // Update the tag.
    KProcessAddress address = thread->GetAddressKey();
    u32 own_tag = thread->GetAddressKeyValue();

    u32 prev_tag{};
    bool can_access{};
    {
        // NOTE: If scheduler lock is not held here, interrupt disable is required.
        // KScopedInterruptDisable di;

        // TODO(bunnei): We should call CanAccessAtomic(..) here.
        can_access = true;
        if (can_access) {
            u32* cell_ptr = nullptr;
            if (m_ignore_global_monitor) [[likely]] {
                const u64 addr = GetInteger(address);
                if (addr == last_lock_addr && last_lock_cell != nullptr) [[likely]] {
                    cell_ptr = last_lock_cell;
                } else {
                    cell_ptr = TryGetPlainMemoryU32(cur_process, addr);
                    last_lock_addr = addr;
                    last_lock_cell = cell_ptr;
                }
            }
            UpdateLockAtomic(kernel, cur_process, std::addressof(prev_tag), address, own_tag,
                             Svc::HandleWaitMask, m_ignore_global_monitor, cell_ptr);
        }
    }

    if (can_access) {
        if (prev_tag == Svc::InvalidHandle) {
            // If nobody held the lock previously, we're all good.
            thread->EndWaitLocked(kernel, ResultSuccess);
        } else {
            const Handle owner_handle = static_cast<Handle>(prev_tag & ~Svc::HandleWaitMask);
            if (owner_handle != Svc::InvalidHandle &&
                owner_handle == cur_thread->GetCachedSelfHandle()) [[likely]] {
                cur_thread->AddWaiter(kernel, thread);
            } else {
                // Borrow the previous owner under the per-core reader slot (zero Open/Close RMWs).
                const bool found =
                    cur_process.GetHandleTable().WithObjectWithoutPseudoHandle<KThread>(
                        kernel, owner_handle, [&](KThread* owner_thread) {
                            if (owner_thread == cur_thread) {
                                cur_thread->SetCachedSelfHandle(owner_handle);
                            }
                            owner_thread->AddWaiter(kernel, thread);
                        });
                if (!found) [[unlikely]] {
                    // The lock was tagged with a thread that doesn't exist.
                    thread->EndWaitLocked(kernel, ResultInvalidState);
                }
            }
        }
    } else {
        // If the address wasn't accessible, note so.
        thread->EndWaitLocked(kernel, ResultInvalidCurrentMemory);
    }
}

void KConditionVariable::Signal(u64 cv_key, s32 count) {
    // Perform signaling.
    s32 num_waiters{};
    {
        auto& kernel = m_system.Kernel();
        KThread* const cur_thread = GetCurrentThreadPointer(kernel);
        KProcess& cur_process = *cur_thread->GetOwnerProcess();
        KScopedSchedulerLock sl(kernel, cur_thread);

        auto& bucket = m_buckets[BucketIndex(cv_key)];
        auto it = bucket.end();
        u64 last_lock_addr = 0;
        u32* last_lock_cell = nullptr;
        if (!bucket.empty()) {
            it = bucket.nfind_key({cv_key, -1});
            while ((it != bucket.end()) && (count <= 0 || num_waiters < count) &&
                   (it->GetConditionVariableKey() == cv_key)) {
                KThread* target_thread = std::addressof(*it);

                it = bucket.erase(it);
                target_thread->ClearConditionVariable();

                this->SignalImpl(kernel, cur_process, cur_thread, target_thread, last_lock_addr,
                                 last_lock_cell);

                ++num_waiters;
            }
        }

        // If we have no waiters, clear the has waiter flag (avoid dirtying cache line if already 0).
        if (it == bucket.end() || it->GetConditionVariableKey() != cv_key) {
            ClearHasWaiterFlag(cur_process, cv_key);
        }
    }
}

bool KConditionVariable::SignalInJit(KernelCore& kernel, u64 cv_key, s32 count,
                                     bool& out_needs_resched) {
    if (!kernel.IsMulticore()) [[unlikely]] {
        return false;
    }
    return SignalInJit(kernel, GetCurrentThreadPointer(kernel), kernel.CurrentScheduler(), cv_key,
                       count, out_needs_resched);
}

bool KConditionVariable::SignalInJit(KernelCore& kernel, KThread* cur_thread,
                                     KScheduler* cur_scheduler, u64 cv_key, s32 count,
                                     bool& out_needs_resched) {
    if (cur_thread == nullptr || cur_scheduler == nullptr ||
        cur_thread->GetDisableDispatchCount() != 0 || cur_thread->IsTerminationRequested())
        [[unlikely]] {
        return false;
    }

    cv_key = Common::AlignDown(cv_key, sizeof(u32));

    KProcess& cur_process = *cur_thread->GetOwnerProcess();
    u32* const cv_cell = TryGetPlainMemoryU32(cur_process, cv_key);
    auto& lock = kernel.GlobalSchedulerContext().SchedulerLock();
    auto& bucket = m_buckets[BucketIndex(cv_key)];
    if (cv_cell != nullptr) [[likely]] {
        lock.LockRaw();
        auto it = bucket.empty() ? bucket.end() : bucket.nfind_key({cv_key, -1});
        if (it == bucket.end() || it->GetConditionVariableKey() != cv_key) [[likely]] {
            std::atomic_ref<u32> cell{*cv_cell};
            if (cell.load(std::memory_order_relaxed) != 0) {
                cell.store(0, std::memory_order_release);
            }
            lock.UnlockRaw();
            out_needs_resched = cur_scheduler->NeedsScheduling();
            return true;
        }
        lock.PromoteRaw(cur_thread);
        s32 num_waiters{};
        u64 last_lock_addr = 0;
        u32* last_lock_cell = nullptr;
        while ((it != bucket.end()) && (count <= 0 || num_waiters < count) &&
               (it->GetConditionVariableKey() == cv_key)) {
            KThread* target_thread = std::addressof(*it);

            it = bucket.erase(it);
            target_thread->ClearConditionVariable();

            this->SignalImpl(kernel, cur_process, cur_thread, target_thread, last_lock_addr,
                             last_lock_cell);

            ++num_waiters;
        }
        if (it == bucket.end() || it->GetConditionVariableKey() != cv_key) {
            std::atomic_ref<u32> cell{*cv_cell};
            if (cell.load(std::memory_order_relaxed) != 0) {
                cell.store(0, std::memory_order_release);
            }
        }
        out_needs_resched = lock.UnlockInJit(cur_thread, cur_scheduler);
        return true;
    }

    lock.Lock(cur_thread);

    s32 num_waiters{};
    auto it = bucket.end();
    u64 last_lock_addr = 0;
    u32* last_lock_cell = nullptr;
    if (!bucket.empty()) {
        it = bucket.nfind_key({cv_key, -1});
        while ((it != bucket.end()) && (count <= 0 || num_waiters < count) &&
               (it->GetConditionVariableKey() == cv_key)) {
            KThread* target_thread = std::addressof(*it);

            it = bucket.erase(it);
            target_thread->ClearConditionVariable();

            this->SignalImpl(kernel, cur_process, cur_thread, target_thread, last_lock_addr,
                             last_lock_cell);

            ++num_waiters;
        }
    }

    // If we have no waiters, clear the has waiter flag (avoid dirtying cache line if already 0).
    if (it == bucket.end() || it->GetConditionVariableKey() != cv_key) {
        ClearHasWaiterFlag(cur_process, cv_key);
    }

    out_needs_resched = lock.UnlockInJit(cur_thread, cur_scheduler);
    return true;
}

Result KConditionVariable::Wait(KProcessAddress addr, u64 key, u32 value, s64 timeout) {
    // Prepare to wait.
    auto& kernel = m_system.Kernel();
    KThread* cur_thread = GetCurrentThreadPointer(kernel);
    KProcess& cur_process = *cur_thread->GetOwnerProcess();
    KHardwareTimer* timer{};
    auto& bucket = m_buckets[BucketIndex(key)];
    ThreadQueueImplForKConditionVariableWaitConditionVariable wait_queue(kernel,
                                                                         std::addressof(bucket));

    {
        KScopedSchedulerLockAndSleep slp(kernel, std::addressof(timer), cur_thread, timeout);

        // Check that the thread isn't terminating.
        if (cur_thread->IsTerminationRequested()) {
            slp.CancelSleep();
            R_THROW(ResultTerminationRequested);
        }

        // Update the value and process for the next owner.
        {
            // Remove waiter thread.
            bool has_waiters{};
            KThread* next_owner_thread =
                cur_thread->RemoveUserWaiterByKey(kernel, std::addressof(has_waiters), addr);

            // Update for the next owner thread.
            u32 next_value{};
            if (next_owner_thread != nullptr) {
                // Get the next tag value.
                next_value = next_owner_thread->GetAddressKeyValue();
                if (has_waiters) {
                    next_value |= Svc::HandleWaitMask;
                }

                // Wake up the next owner.
                next_owner_thread->EndWaitLocked(kernel, ResultSuccess);
            }

            // Write to the cv key and mutex address, reusing the page-table lookup when both
            // live on the same 4 KiB page.
            {
                constexpr u32 HasWaiterFlag = 1;
                const u64 key_addr = key & 0xffffffffffffULL;
                const u64 mutex_addr = GetInteger(addr) & 0xffffffffffffULL;
                if (u32* const key_ptr = TryGetPlainMemoryU32(cur_process, key_addr);
                    key_ptr != nullptr) [[likely]] {
                    std::atomic_ref<u32>{*key_ptr}.store(HasWaiterFlag, std::memory_order_release);
#if defined(__x86_64__) || defined(_M_X64)
                    // x86-64 TSO guarantees Store-Store ordering between key and addr writes.
                    std::atomic_thread_fence(std::memory_order_release);
#else
                    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
                    if ((key_addr >> Core::Memory::LICHII_PAGEBITS) ==
                            (mutex_addr >> Core::Memory::LICHII_PAGEBITS) &&
                        (mutex_addr & 3) == 0) [[likely]] {
                        const auto byte_delta =
                            static_cast<std::ptrdiff_t>(mutex_addr & Core::Memory::LICHII_PAGEMASK) -
                            static_cast<std::ptrdiff_t>(key_addr & Core::Memory::LICHII_PAGEMASK);
                        auto* const mutex_ptr =
                            reinterpret_cast<u32*>(reinterpret_cast<u8*>(key_ptr) + byte_delta);
                        std::atomic_ref<u32>{*mutex_ptr}.store(next_value,
                                                               std::memory_order_release);
                    } else if (!WriteToUserFast(cur_process, addr, next_value)) {
                        slp.CancelSleep();
                        R_THROW(ResultInvalidCurrentMemory);
                    }
                } else {
                    cur_process.GetMemory().Write32(key, HasWaiterFlag);
#if defined(__x86_64__) || defined(_M_X64)
                    std::atomic_thread_fence(std::memory_order_release);
#else
                    std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
                    if (!WriteToUserFast(cur_process, addr, next_value)) {
                        slp.CancelSleep();
                        R_THROW(ResultInvalidCurrentMemory);
                    }
                }
            }
        }

        // If timeout is zero, time out.
        R_UNLESS(timeout != 0, ResultTimedOut);

        // Update condition variable tracking.
        cur_thread->SetConditionVariable(std::addressof(bucket), addr, key, value);
        bucket.insert(*cur_thread);

        // Begin waiting.
        wait_queue.SetHardwareTimer(timer);
        cur_thread->BeginWait(kernel, std::addressof(wait_queue));
        cur_thread->SetWaitReasonForDebugging(ThreadWaitReasonForDebugging::ConditionVar);
    }

    // Get the wait result.
    R_RETURN(cur_thread->GetWaitResult());
}

} // namespace Kernel
