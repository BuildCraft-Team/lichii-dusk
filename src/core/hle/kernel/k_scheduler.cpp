// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <utility>

#include "common/assert.h"
#include "common/bit_util.h"
#include "common/fiber.h"
#include "common/logging.h"
#include "core/arm/arm_interface.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/cpu_manager.h"
#include "core/hle/kernel/k_interrupt_manager.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_scoped_scheduler_lock_and_sleep.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/nx2_thread_stats.h"
#include "core/hle/kernel/physical_core.h"

namespace Kernel {

static void IncrementScheduledCount(Kernel::KThread* thread) {
    if (auto process = thread->GetOwnerProcess(); process) {
        process->IncrementScheduledCount();
    }
}

KScheduler::KScheduler(KernelCore& kernel) {
    m_switch_fiber = std::make_shared<Common::Fiber>([this, &kernel] {
        while (true) {
            ScheduleImplFiber(kernel);
        }
    });
    m_state.needs_scheduling = true;
}

KScheduler::~KScheduler() = default;

void KScheduler::SetInterruptTaskRunnable(KernelCore& kernel) {
    m_state.interrupt_task_runnable = true;
    m_state.needs_scheduling = true;
}

void KScheduler::RequestScheduleOnInterrupt(KernelCore& kernel) {
    m_state.needs_scheduling = true;
    if (CanSchedule(kernel)) {
        ScheduleOnInterrupt(kernel);
    }
}

void KScheduler::DisableScheduling(KernelCore& kernel) {
    KThread* const cur_thread = GetCurrentThreadPointer(kernel);
    DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() >= 0);
    cur_thread->DisableDispatch(kernel);
}

void KScheduler::EnableScheduling(KernelCore& kernel, u64 cores_needing_scheduling) {
    EnableScheduling(kernel, cores_needing_scheduling, GetCurrentThreadPointer(kernel));
}

void KScheduler::EnableScheduling(KernelCore& kernel, u64 cores_needing_scheduling,
                                  KThread* cur_thread) {
    DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() >= 1);

    auto* scheduler{kernel.CurrentScheduler()};

    if (!scheduler || kernel.IsPhantomModeForSingleCore()) {
        KScheduler::RescheduleCores(kernel, cores_needing_scheduling);
        KScheduler::RescheduleCurrentHLEThread(kernel, cur_thread);
        return;
    }

    scheduler->RescheduleOtherCores(kernel, cores_needing_scheduling);

    if (cur_thread->GetDisableDispatchCount() > 1) {
        cur_thread->EnableDispatch(kernel);
    } else {
        scheduler->RescheduleCurrentCore(kernel, cur_thread);
    }
}

void KScheduler::RescheduleCurrentHLEThread(KernelCore& kernel) {
    RescheduleCurrentHLEThread(kernel, GetCurrentThreadPointer(kernel));
}

void KScheduler::RescheduleCurrentHLEThread(KernelCore& kernel, KThread* cur_thread) {
    // HACK: we cannot schedule from this thread, it is not a core thread
    DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() == 1);

    // Ensure dummy threads that are waiting block.
    cur_thread->DummyThreadBeginWait(kernel);

    DEBUG_ASSERT(cur_thread->GetState() != ThreadState::Waiting);
    cur_thread->EnableDispatch(kernel);
}

u64 KScheduler::UpdateHighestPriorityThreads(KernelCore& kernel) {
    return UpdateHighestPriorityThreads(kernel, GetCurrentThreadPointer(kernel));
}

u64 KScheduler::UpdateHighestPriorityThreads(KernelCore& kernel, KThread* cur_thread) {
    if (IsSchedulerUpdateNeeded(kernel)) {
        return UpdateHighestPriorityThreadsImpl(kernel, cur_thread);
    } else {
        return 0;
    }
}

bool KScheduler::Schedule(KernelCore& kernel, KThread* cur_thread) {
    DEBUG_ASSERT(cur_thread == GetCurrentThreadPointer(kernel));
    DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() == 1);
    DEBUG_ASSERT(m_core_id == cur_thread->GetCurrentCore());

    return ScheduleImpl(kernel, cur_thread);
}

void KScheduler::ScheduleOnInterrupt(KernelCore& kernel) {
    KThread* const cur_thread = GetCurrentThreadPointer(kernel);
    cur_thread->DisableDispatch(kernel);
    if (Schedule(kernel, cur_thread)) {
        GetCurrentThread(kernel).EnableDispatch(kernel);
    } else {
        cur_thread->EnableDispatch(kernel);
    }
}

void KScheduler::PreemptSingleCore(KernelCore& kernel) {
    KThread* const thread = GetCurrentThreadPointer(kernel);
    thread->DisableDispatch(kernel);

    auto& previous_scheduler = kernel.Scheduler(thread->GetCurrentCore());
    previous_scheduler.Unload(kernel, thread);

    Common::Fiber::YieldTo(thread->GetHostContext(), *m_switch_fiber);

    GetCurrentThread(kernel).EnableDispatch(kernel);
}

void KScheduler::RescheduleCurrentCore(KernelCore& kernel) {
    RescheduleCurrentCore(kernel, GetCurrentThreadPointer(kernel));
}

void KScheduler::RescheduleCurrentCore(KernelCore& kernel, KThread* cur_thread) {
    DEBUG_ASSERT(!kernel.IsPhantomModeForSingleCore());
    DEBUG_ASSERT(cur_thread->GetDisableDispatchCount() == 1);

    cur_thread->EnableDispatch(kernel);

    if (m_state.needs_scheduling.load(std::memory_order_acquire)) {
        // Disable interrupts, and then check again if rescheduling is needed.
        // KScopedInterruptDisable intr_disable;

        this->RescheduleCurrentCoreImpl(kernel, cur_thread);
    }
}

void KScheduler::RescheduleCurrentCoreImpl(KernelCore& kernel) {
    // Check that scheduling is needed.
    if (m_state.needs_scheduling.load(std::memory_order_acquire)) [[likely]] {
        RescheduleCurrentCoreImpl(kernel, GetCurrentThreadPointer(kernel));
    }
}

void KScheduler::RescheduleCurrentCoreImpl(KernelCore& kernel, KThread* cur_thread) {
    // Check that scheduling is needed.
    if (m_state.needs_scheduling.load(std::memory_order_acquire)) [[likely]] {
        cur_thread->DisableDispatch(kernel);
        if (Schedule(kernel, cur_thread)) {
            GetCurrentThread(kernel).EnableDispatch(kernel);
        } else {
            cur_thread->EnableDispatch(kernel);
        }
    }
}

void KScheduler::Initialize(KernelCore& kernel, KThread* main_thread, KThread* idle_thread, s32 core_id) {
    // Set core ID/idle thread/interrupt task manager.
    m_core_id = core_id;
    m_idle_thread = idle_thread;
    // m_state.idle_thread_stack = m_idle_thread->GetStackTop();
    // m_state.interrupt_task_manager = std::addressof(kernel.GetInterruptTaskManager());

    // Insert the main thread into the priority queue.
    // {
    //     KScopedSchedulerLock lk{kernel};
    //     GetPriorityQueue(kernel).PushBack(GetCurrentThreadPointer(kernel));
    //     SetSchedulerUpdateNeeded(kernel);
    // }

    // Bind interrupt handler.
    // kernel.GetInterruptManager().BindHandler(
    //     GetSchedulerInterruptHandler(kernel), KInterruptName::Scheduler, m_core_id,
    //     KInterruptController::PriorityLevel::Scheduler, false, false);

    // Set the current thread.
    m_current_thread = main_thread;
}

void KScheduler::Activate(KernelCore& kernel) {
    DEBUG_ASSERT(GetCurrentThread(kernel).GetDisableDispatchCount() == 1);

    // m_state.should_count_idle = KTargetSystem::IsDebugMode();
    m_is_active = true;
    RescheduleCurrentCore(kernel);
}

void KScheduler::OnThreadStart(KernelCore& kernel) {
    GetCurrentThread(kernel).EnableDispatch(kernel);
}

u64 KScheduler::UpdateHighestPriorityThread(KernelCore& kernel, KThread* highest_thread) {
    if (KThread* prev_highest_thread = m_state.highest_priority_thread;
        prev_highest_thread != highest_thread) [[unlikely]] {
        if (prev_highest_thread != nullptr) [[likely]] {
            IncrementScheduledCount(prev_highest_thread);
            prev_highest_thread->SetLastScheduledTick(
                ++kernel.GlobalSchedulerContext().m_schedule_sequence);
        }
        if (m_state.should_count_idle) {
            if (highest_thread != nullptr) [[likely]] {
                if (KProcess* process = highest_thread->GetOwnerProcess(); process != nullptr) {
                    process->SetRunningThread(m_core_id, highest_thread, m_state.idle_count, 0);
                }
            } else {
                m_state.idle_count++;
            }
        }

        m_state.highest_priority_thread = highest_thread;
        m_state.needs_scheduling.store(true, std::memory_order_release);
        return (1ULL << m_core_id);
    } else {
        return 0;
    }
}

u64 KScheduler::UpdateHighestPriorityThreadsImpl(KernelCore& kernel, KThread* cur_thread) {
    auto& ctx = kernel.GlobalSchedulerContext();
    DEBUG_ASSERT(ctx.m_scheduler_lock.IsLockedByThread(cur_thread));

    // Take and clear dirty and idle-scan masks.
    const u64 dirty = std::exchange(ctx.m_dirty_core_mask, 0);
    u64 idle_cores = std::exchange(ctx.m_idle_scan_mask, 0) & ctx.m_idle_core_mask;
    const bool has_pinned = ctx.m_pinned_thread_count != 0;

    u64 cores_needing_scheduling = 0;
    KThread* top_threads[Core::Hardware::NUM_CPU_CORES];
    auto& priority_queue = ctx.m_priority_queue;

    // Pass 1: Recompute highest priority thread only for dirty cores (never already-idle cores).
    u64 dirty_cores = dirty & GlobalSchedulerContext::AllCoresMask;
    const u64 updated_cores = dirty_cores;
    while (dirty_cores != 0) {
        const size_t core_id = static_cast<size_t>(std::countr_zero(dirty_cores));
        dirty_cores &= dirty_cores - 1;

        KThread* top_thread = priority_queue.GetScheduledFront(static_cast<s32>(core_id));
        if (top_thread != nullptr) {
            if (has_pinned) [[unlikely]] {
                // We need to check if the thread's process has a pinned thread.
                if (KProcess* parent = top_thread->GetOwnerProcess()) {
                    // Check that there's a pinned thread other than the current top thread.
                    if (KThread* pinned = parent->GetPinnedThread(static_cast<s32>(core_id));
                        pinned != nullptr && pinned != top_thread) {
                        // We need to prefer threads with kernel waiters to the pinned thread.
                        if (top_thread->GetNumKernelWaiters() ==
                            0 /* && top_thread != parent->GetExceptionThread() */) {
                            // If the pinned thread is runnable, use it.
                            if (pinned->GetRawState() == ThreadState::Runnable) {
                                top_thread = pinned;
                            } else {
                                top_thread = nullptr;
                            }
                        }
                    }
                }
            }
            ctx.m_idle_core_mask &= ~(1ULL << core_id);
            idle_cores &= ~(1ULL << core_id);
        } else {
            ctx.m_idle_core_mask |= (1ULL << core_id);
            idle_cores |= (1ULL << core_id);
        }

        top_threads[core_id] = top_thread;
        auto& sched = kernel.Scheduler(core_id);
        if (sched.m_state.highest_priority_thread != top_thread) [[unlikely]] {
            cores_needing_scheduling |= sched.UpdateHighestPriorityThread(kernel, top_thread);
        }
    }

    // Pass 2: Idle cores are bad. Try to migrate threads to each idle core in turn.
    // Short-circuit completely when no core has >= 2 runnable threads, no unassigned threads
    // exist, and no threads are pinned: zero migrations are mathematically possible.
    const u64 initial_multi_mask = priority_queue.GetMultiRunnableMask();
    const bool can_migrate_any =
        (initial_multi_mask != 0) || (priority_queue.GetUnassignedCount() != 0) || has_pinned;
    if (idle_cores != 0 && can_migrate_any) {
        // Populate top_threads[] for non-dirty cores directly from their cached
        // highest_priority_thread (no priority_queue/pinned lookup needed).
        u64 non_dirty = GlobalSchedulerContext::AllCoresMask & ~updated_cores;
        while (non_dirty != 0) {
            const size_t core_id = static_cast<size_t>(std::countr_zero(non_dirty));
            non_dirty &= non_dirty - 1;
            top_threads[core_id] = kernel.Scheduler(core_id).m_state.highest_priority_thread;
        }

        // Prefer migrating onto higher-indexed worker cores (5 -> 0) before Core 0 so higher-
        // priority multi-core threads do not steal Core 0 from Core-0-bound main threads.
        static const bool migrate_desc = [] {
            const char* v = std::getenv("EDEN_NX2_IDLE_MIGRATE_DESC");
            return v == nullptr || v[0] != '0';
        }();

        while (idle_cores != 0) {
            const s32 core_id = migrate_desc
                                    ? static_cast<s32>(63 - std::countl_zero(idle_cores))
                                    : static_cast<s32>(std::countr_zero(idle_cores));

            if (KThread* suggested = priority_queue.GetSuggestedFront(core_id);
                suggested != nullptr) {
                s32 migration_candidates[Core::Hardware::NUM_CPU_CORES];
                size_t num_candidates = 0;
                const u64 cur_multi_mask = priority_queue.GetMultiRunnableMask();

                // While we have a suggested thread, try to migrate it!
                while (suggested != nullptr) {
                    // Check if the suggested thread is the top thread on its core.
                    const s32 suggested_core = suggested->GetActiveCore();
                    if (KThread* top_thread =
                            (suggested_core >= 0) ? top_threads[suggested_core] : nullptr;
                        top_thread != suggested) {
                        // Make sure we're not dealing with threads too high priority for migration.
                        if (top_thread != nullptr &&
                            top_thread->GetPriority() < HighestCoreMigrationAllowedPriority) {
                            break;
                        }

                        // The suggested thread isn't bound to its core, so we can migrate it!
                        suggested->SetActiveCore(core_id);
                        priority_queue.ChangeCore(suggested_core, suggested);
                        top_threads[core_id] = suggested;
                        ctx.m_idle_core_mask &= ~(1ULL << core_id);
                        cores_needing_scheduling |=
                            kernel.Scheduler(core_id).UpdateHighestPriorityThread(
                                kernel, top_threads[core_id]);
                        break;
                    }

                    // Note this core as a candidate for fallback migration only if it can have
                    // another runnable thread behind its top thread.
                    if (suggested_core >= 0 &&
                        (((cur_multi_mask & (1ULL << suggested_core)) != 0) || has_pinned)) {
                        DEBUG_ASSERT(num_candidates < Core::Hardware::NUM_CPU_CORES);
                        migration_candidates[num_candidates++] = suggested_core;
                    }
                    suggested = priority_queue.GetSuggestedNext(core_id, suggested);
                }

                // If suggested is nullptr, we failed to migrate a specific thread. So let's try all
                // our candidate cores' top threads.
                if (suggested == nullptr) {
                    for (size_t i = 0; i < num_candidates; i++) {
                        // Check if there's some other thread that can run on the candidate core.
                        const s32 candidate_core = migration_candidates[i];
                        suggested = top_threads[candidate_core];
                        if (KThread* next_on_candidate_core =
                                priority_queue.GetScheduledNext(candidate_core, suggested);
                            next_on_candidate_core != nullptr) {
                            // The candidate core can run some other thread! We'll migrate its
                            // current top thread to us.
                            top_threads[candidate_core] = next_on_candidate_core;
                            cores_needing_scheduling |=
                                kernel.Scheduler(candidate_core).UpdateHighestPriorityThread(
                                    kernel, top_threads[candidate_core]);

                            // Perform the migration.
                            suggested->SetActiveCore(core_id);
                            priority_queue.ChangeCore(candidate_core, suggested);
                            top_threads[core_id] = suggested;
                            ctx.m_idle_core_mask &= ~(1ULL << core_id);
                            cores_needing_scheduling |=
                                kernel.Scheduler(core_id).UpdateHighestPriorityThread(
                                    kernel, top_threads[core_id]);
                            break;
                        }
                    }
                }
            }

            idle_cores &= ~(1ULL << core_id);
            if (idle_cores != 0 && !has_pinned && priority_queue.GetMultiRunnableMask() == 0 &&
                priority_queue.GetUnassignedCount() == 0) {
                break;
            }
        }
    }

    // HACK: any waiting dummy threads can wake up now, or current dummy thread may need to wait.
    if ((dirty & GlobalSchedulerContext::DummyUpdateBit) != 0) [[unlikely]] {
        if (ctx.WakeupWaitingDummyThreads(kernel)) {
            cores_needing_scheduling |= GlobalSchedulerContext::DummyUpdateBit;
        }

        if (cur_thread->IsDummyThread() && cur_thread->GetState() != ThreadState::Runnable) {
            cur_thread->RequestDummyThreadWait(kernel);
        }
    } else {
        DEBUG_ASSERT(ctx.m_woken_dummy_threads.empty());
    }

    return cores_needing_scheduling;
}

void KScheduler::SwitchThread(KernelCore& kernel, KThread* cur_thread, KThread* next_thread) {
    DEBUG_ASSERT(cur_thread == GetCurrentThreadPointer(kernel));
    KProcess* const cur_process = cur_thread->GetOwnerProcess();

    // We never want to schedule a null thread, so use the idle thread if we don't have a next.
    if (next_thread == nullptr) {
        next_thread = m_idle_thread;
    }

    if (next_thread->GetCurrentCore() != m_core_id) {
        next_thread->SetCurrentCore(m_core_id);
    }

    // If we're not actually switching thread, there's nothing to do.
    if (next_thread == cur_thread) {
        return;
    }

    // Next thread is now known not to be nullptr, and must not be dispatchable.
    DEBUG_ASSERT(next_thread->GetDisableDispatchCount() == 1);
    DEBUG_ASSERT(!next_thread->IsDummyThread());

    // Update the CPU time tracking variables.
    const s64 prev_tick = m_last_context_switch_time;
    const s64 cur_tick = kernel.System().CoreTiming().GetClockTicksUnfenced();
    const s64 tick_diff = (std::max)(s64{0}, cur_tick - prev_tick);
    cur_thread->AddCpuTime(m_core_id, tick_diff);
    if (cur_process != nullptr) {
        cur_process->AddCpuTime(m_core_id, tick_diff);
    }
    const s64 mono_tick = (std::max)(prev_tick, cur_tick);
    m_last_context_switch_time = mono_tick;
    if (Nx2ThreadStats::g_enabled) {
        Nx2ThreadStats::OnSwitch(cur_thread, next_thread, mono_tick, tick_diff);
    }

    // Update our previous thread.
    if (cur_process != nullptr) {
        if (!cur_thread->IsTerminationRequested() && cur_thread->GetActiveCore() == m_core_id)
            [[likely]] {
            m_state.prev_thread.store(cur_thread, std::memory_order_release);
        } else {
            m_state.prev_thread.store(nullptr, std::memory_order_release);
        }
    }

    // Switch the current process, if we're switching processes.
    // if (KProcess *next_process = next_thread->GetOwnerProcess(); next_process != cur_process) {
    //     KProcess::Switch(cur_process, next_process);
    // }

    // Set the new thread (keep seq_cst on m_current_thread for Dekker pair with SetCoreMask).
    SetCurrentThread(kernel, next_thread);
    m_current_thread.store(next_thread, std::memory_order_seq_cst);

    // Set the new Thread Local region.
    // cpu::SwitchThreadLocalRegion(GetInteger(next_thread->GetThreadLocalRegionAddress()));

    // Update the thread's cpu time differential in TLS, if relevant.
    next_thread->UpdateTlsThreadCpuTime(kernel, mono_tick);
}

bool KScheduler::ScheduleImpl(KernelCore& kernel, KThread* cur_thread) {
    // First, clear the needs scheduling bool (single atomic exchange on x86-64).
    m_state.needs_scheduling.exchange(false, std::memory_order_seq_cst);

    // Load the appropriate thread pointers for scheduling.
    KThread* highest_priority_thread{m_state.highest_priority_thread};

    // Check whether there are runnable interrupt tasks.
    if (m_state.interrupt_task_runnable) {
        // The interrupt task is runnable.
        // We want to switch to the interrupt task/idle thread.
        highest_priority_thread = nullptr;
    }

    // If there aren't, we want to check if the highest priority thread is the same as the current
    // thread.
    if (highest_priority_thread == cur_thread) {
        // If they're the same, then we can just issue a memory barrier and return.
#if defined(__x86_64__) || defined(_M_X64)
        std::atomic_thread_fence(std::memory_order_acquire);
#else
        std::atomic_thread_fence(std::memory_order_seq_cst);
#endif
        return false;
    }

    // Clear any deferred fast-SVC physical core context before yielding away from this core.
    kernel.PhysicalCore(m_core_id).ExitActiveContext();

    // The highest priority thread is not the same as the current thread.
    // Jump to the switcher and continue executing from there.
    m_switch_cur_thread = cur_thread;
    m_switch_highest_priority_thread = highest_priority_thread;
    m_switch_from_schedule = true;
    Common::Fiber::YieldToFast(*cur_thread->m_host_context, *m_switch_fiber);

    // Returning from ScheduleImpl occurs after this thread has been scheduled again.
    return true;
}

void KScheduler::ScheduleImplFiber(KernelCore& kernel) {
    KThread* active_thread =
        m_switch_from_schedule ? m_switch_cur_thread : GetCurrentThreadPointer(kernel);
    KThread* highest_priority_thread{m_switch_highest_priority_thread};
    const bool is_multicore = kernel.IsMulticore();

    // If we're not coming from scheduling (i.e., we came from SC preemption),
    // we should restart the scheduling loop directly. Not accurate to HOS.
    if (!m_switch_from_schedule) {
        goto retry;
    }

    // Mark that we are not coming from scheduling anymore.
    m_switch_from_schedule = false;

    // Save the original thread context.
    Unload(kernel, active_thread);

    // The current thread's context has been entirely taken care of.
    // Now we want to loop until we successfully switch the thread context.
    while (true) {
        // We're starting to try to do the context switch.
        // Check if the highest priority thread is null.
        if (!highest_priority_thread) {
            if (is_multicore) [[likely]] {
                // Multicore idle-fiber bypass: wait directly on m_switch_fiber instead of
                // round-tripping through m_idle_thread's fiber just to call PhysicalCore::Idle().
                if (active_thread != m_idle_thread) {
                    SwitchThread(kernel, active_thread, m_idle_thread);
                    active_thread = m_idle_thread;
                }
                auto& core = kernel.PhysicalCore(m_core_id);
                if (!m_state.needs_scheduling.load(std::memory_order_acquire) &&
                    !core.IsInterrupted()) {
                    core.Idle(kernel);
                }
                if (core.IsInterrupted()) {
                    core.ClearInterrupt();
                }
                goto retry;
            }

            // Single-core fallback: switch to the idle thread fiber so SingleCoreRunIdleThread
            // advances CoreTiming and handles single-core preemption.
            highest_priority_thread = m_idle_thread;
        }

        // We want to try to lock the highest priority thread's context.
        // Use TTAS to avoid MESI write-invalidation storms while spinning.
        while (highest_priority_thread->IsContextLocked() ||
               !highest_priority_thread->TryLockContext()) {
            // The highest priority thread's context is already locked.
            // Check if we need scheduling. If we don't, we can retry directly.
            if (m_state.needs_scheduling.load(std::memory_order_acquire)) {
                // If we do, another core is interfering, and we must start again.
                goto retry;
            }
#if defined(__x86_64__) || defined(_M_X64)
            __builtin_ia32_pause();
#endif
        }

        // It's time to switch the thread.
        // Switch to the highest priority thread.
        SwitchThread(kernel, active_thread, highest_priority_thread);
        active_thread = highest_priority_thread;

        // Check if we need scheduling. If we do, then we can't complete the switch and should
        // retry.
        if (m_state.needs_scheduling.load(std::memory_order_acquire)) {
            DEBUG_ASSERT(highest_priority_thread->m_context_locked.load(std::memory_order_relaxed));

            // Our switch failed.
            // We should unlock the thread context, and then retry.
            highest_priority_thread->UnlockContext();
            goto retry;
        } else {
            break;
        }

    retry:

        // We failed to successfully do the context switch, and need to retry.
        // Clear needs_scheduling.
        m_state.needs_scheduling.exchange(false, std::memory_order_seq_cst);

        // Refresh the highest priority thread.
        highest_priority_thread = m_state.highest_priority_thread;
    }

    // Reload the guest thread context.
    Reload(kernel, highest_priority_thread);

    // Reload the host thread.
    Common::Fiber::YieldToFast(*m_switch_fiber, *highest_priority_thread->m_host_context);
}

void KScheduler::Unload(KernelCore& kernel, KThread* thread) {
    kernel.PhysicalCore(m_core_id).SaveContext(thread);

    // Check if the thread is terminated by checking the DPC flags.
    if ((thread->GetStackParameters().dpc_flags & static_cast<u32>(DpcFlag::Terminated)) == 0) {
        DEBUG_ASSERT(thread->m_context_locked.load(std::memory_order_relaxed));

        // The thread isn't terminated, so we want to unlock it.
        thread->UnlockContext();
    }
}

void KScheduler::Reload(KernelCore& kernel, KThread* thread) {
    kernel.PhysicalCore(m_core_id).LoadContext(thread);
}

void KScheduler::ClearPreviousThread(KernelCore& kernel, KThread* thread) {
    DEBUG_ASSERT(IsSchedulerLockedByCurrentThread(kernel));
    for (size_t i = 0; i < Core::Hardware::NUM_CPU_CORES; ++i) {
        // Get an atomic reference to the core scheduler's previous thread.
        auto& prev_thread{kernel.Scheduler(i).m_state.prev_thread};

        // Atomically clear the previous thread if it's our target.
        KThread* compare = thread;
        prev_thread.compare_exchange_strong(compare, nullptr, std::memory_order_seq_cst);
    }
}

void KScheduler::OnThreadStateChanged(KernelCore& kernel, KThread* thread, ThreadState old_state) {
    DEBUG_ASSERT(IsSchedulerLockedByCurrentThread(kernel));
    // Check if the state has changed, because if it hasn't there's nothing to do.
    if (const ThreadState cur_state = thread->GetRawState(); cur_state != old_state) {
        if (Nx2ThreadStats::g_enabled) {
            Nx2ThreadStats::OnStateChanged(
                thread, kernel.System().CoreTiming().GetClockTicks(),
                (old_state & ThreadState::Mask) == ThreadState::Waiting,
                cur_state == ThreadState::Runnable,
                (cur_state & ThreadState::Mask) == ThreadState::Waiting);
        }
        auto& ctx = kernel.GlobalSchedulerContext();
        // Update the priority queues.
        if (old_state == ThreadState::Runnable) {
            // If we were previously runnable, then we're not runnable now, and we should remove.
            ctx.m_priority_queue.Remove(thread);
            IncrementScheduledCount(thread);
            if (thread->IsDummyThread()) [[unlikely]] {
                MarkCoresDirty(kernel, GlobalSchedulerContext::DummyUpdateBit);
                // HACK: if this is a dummy thread, it should no longer wake up when the
                // scheduler lock is released.
                ctx.UnregisterDummyThreadForWakeup(thread);
            } else {
                if (const s32 active_core = thread->GetActiveCore(); active_core >= 0) [[likely]] {
                    MarkCoresDirty(kernel, 1ULL << active_core);
                }
                if (thread->GetPriority() < HighestCoreMigrationAllowedPriority) [[unlikely]] {
                    MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
                }
            }
        } else if (cur_state == ThreadState::Runnable) {
            // If we're now runnable, then we weren't previously, and we should add.
            ctx.m_priority_queue.PushBack(thread);
            IncrementScheduledCount(thread);
            if (thread->IsDummyThread()) [[unlikely]] {
                MarkCoresDirty(kernel, GlobalSchedulerContext::DummyUpdateBit);
                // HACK: if this is a dummy thread, it should wake up when the scheduler
                // lock is released.
                ctx.RegisterDummyThreadForWakeup(thread);
            } else {
                const s32 active_core = thread->GetActiveCore();
                if (active_core >= 0) [[likely]] {
                    MarkCoresDirty(kernel, 1ULL << active_core);
                    const u64 other_idle = ctx.m_idle_core_mask & ~(1ULL << active_core);
                    if (other_idle != 0) {
                        const u32 count = ctx.m_priority_queue.GetScheduledCount(active_core);
                        if (ctx.m_pinned_thread_count != 0 || count >= 3) [[unlikely]] {
                            MarkIdleCoresForScan(kernel, other_idle);
                        } else if (count == 2) {
                            KThread* const first =
                                ctx.m_priority_queue.GetScheduledFront(active_core);
                            KThread* const other =
                                (first == thread)
                                    ? ctx.m_priority_queue.GetScheduledNext(active_core, first)
                                    : first;
                            const u64 relevant_affinity =
                                thread->GetAffinityMask().GetAffinityMask() |
                                (other != nullptr ? other->GetAffinityMask().GetAffinityMask()
                                                  : GlobalSchedulerContext::AllCoresMask);
                            MarkIdleCoresForScan(kernel, other_idle & relevant_affinity);
                        }
                    }
                } else {
                    MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
                }
            }
        }
    }
}

void KScheduler::OnThreadPriorityChanged(KernelCore& kernel, KThread* thread, s32 old_priority) {
    DEBUG_ASSERT(IsSchedulerLockedByCurrentThread(kernel));

    // If the thread is runnable, we want to change its priority in the queue.
    if (thread->GetRawState() == ThreadState::Runnable) {
        auto& ctx = kernel.GlobalSchedulerContext();
        ctx.m_priority_queue.ChangePriority(old_priority,
                                            thread == GetCurrentThreadPointer(kernel), thread);
        IncrementScheduledCount(thread);
        if (thread->IsDummyThread()) [[unlikely]] {
            MarkCoresDirty(kernel, GlobalSchedulerContext::DummyUpdateBit);
        } else {
            if (const s32 active_core = thread->GetActiveCore(); active_core >= 0) [[likely]] {
                MarkCoresDirty(kernel, 1ULL << active_core);
            }
            if (ctx.m_idle_core_mask != 0 &&
                (ctx.m_priority_queue.GetMultiRunnableMask() != 0 ||
                 ctx.m_priority_queue.GetUnassignedCount() != 0 ||
                 ctx.m_pinned_thread_count != 0)) {
                MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
            }
        }
    }
}

void KScheduler::OnThreadAffinityMaskChanged(KernelCore& kernel, KThread* thread,
                                             const KAffinityMask& old_affinity, s32 old_core) {
    DEBUG_ASSERT(IsSchedulerLockedByCurrentThread(kernel));

    // If the thread is runnable, we want to change its affinity in the queue.
    if (thread->GetRawState() == ThreadState::Runnable) {
        auto& ctx = kernel.GlobalSchedulerContext();
        ctx.m_priority_queue.ChangeAffinityMask(old_core, old_affinity, thread);
        IncrementScheduledCount(thread);
        if (thread->IsDummyThread()) [[unlikely]] {
            MarkCoresDirty(kernel, GlobalSchedulerContext::DummyUpdateBit);
        } else {
            u64 mask = 0;
            if (old_core >= 0) {
                mask |= (1ULL << old_core);
            }
            if (const s32 new_core = thread->GetActiveCore(); new_core >= 0) {
                mask |= (1ULL << new_core);
            }
            if (mask != 0) {
                MarkCoresDirty(kernel, mask);
            }
            if (ctx.m_idle_core_mask != 0) {
                MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
            }
        }
    }
}

void KScheduler::RotateScheduledQueue(KernelCore& kernel, s32 core_id, s32 priority) {
    DEBUG_ASSERT(IsSchedulerLockedByCurrentThread(kernel));

    // Get a reference to the priority queue.
    auto& ctx = kernel.GlobalSchedulerContext();
    auto& priority_queue = ctx.m_priority_queue;
    u64 dirty_mask = (1ULL << core_id);

    // Rotate the front of the queue to the end.
    KThread* top_thread = priority_queue.GetScheduledFront(core_id, priority);
    KThread* next_thread = nullptr;
    if (top_thread != nullptr) {
        next_thread = priority_queue.MoveToScheduledBack(top_thread);
        if (next_thread != top_thread) {
            IncrementScheduledCount(top_thread);
            IncrementScheduledCount(next_thread);
        }
    }

    // While we have a suggested thread, try to migrate it!
    {
        KThread* suggested = priority_queue.GetSuggestedFront(core_id, priority);
        while (suggested != nullptr) {
            // Check if the suggested thread is the top thread on its core.
            const s32 suggested_core = suggested->GetActiveCore();
            if (KThread* top_on_suggested_core =
                    (suggested_core >= 0) ? priority_queue.GetScheduledFront(suggested_core)
                                          : nullptr;
                top_on_suggested_core != suggested) {
                // If the next thread is a new thread that has been waiting longer than our
                // suggestion, we prefer it to our suggestion.
                if (top_thread != next_thread && next_thread != nullptr &&
                    next_thread->GetLastScheduledTick() < suggested->GetLastScheduledTick()) {
                    suggested = nullptr;
                    break;
                }

                // If we're allowed to do a migration, do one.
                // NOTE: Unlike migrations in UpdateHighestPriorityThread, this moves the suggestion
                // to the front of the queue.
                if (top_on_suggested_core == nullptr ||
                    top_on_suggested_core->GetPriority() >= HighestCoreMigrationAllowedPriority) {
                    suggested->SetActiveCore(core_id);
                    priority_queue.ChangeCore(suggested_core, suggested, true);
                    if (suggested_core >= 0) {
                        dirty_mask |= (1ULL << suggested_core);
                    }
                    IncrementScheduledCount(suggested);
                    break;
                }
            }

            // Get the next suggestion.
            suggested = priority_queue.GetSamePriorityNext(core_id, suggested);
        }
    }

    // Now that we might have migrated a thread with the same priority, check if we can do better.
    {
        KThread* best_thread = priority_queue.GetScheduledFront(core_id);
        if (best_thread == GetCurrentThreadPointer(kernel)) {
            best_thread = priority_queue.GetScheduledNext(core_id, best_thread);
        }

        // If the best thread we can choose has a priority the same or worse than ours, try to
        // migrate a higher priority thread.
        if (best_thread != nullptr && best_thread->GetPriority() >= priority) {
            KThread* suggested = priority_queue.GetSuggestedFront(core_id);
            while (suggested != nullptr) {
                // If the suggestion's priority is the same as ours, don't bother.
                if (suggested->GetPriority() >= best_thread->GetPriority()) {
                    break;
                }

                // Check if the suggested thread is the top thread on its core.
                const s32 suggested_core = suggested->GetActiveCore();
                if (KThread* top_on_suggested_core =
                        (suggested_core >= 0) ? priority_queue.GetScheduledFront(suggested_core)
                                              : nullptr;
                    top_on_suggested_core != suggested) {
                    // If we're allowed to do a migration, do one.
                    // NOTE: Unlike migrations in UpdateHighestPriorityThread, this moves the
                    // suggestion to the front of the queue.
                    if (top_on_suggested_core == nullptr ||
                        top_on_suggested_core->GetPriority() >=
                            HighestCoreMigrationAllowedPriority) {
                        suggested->SetActiveCore(core_id);
                        priority_queue.ChangeCore(suggested_core, suggested, true);
                        if (suggested_core >= 0) {
                            dirty_mask |= (1ULL << suggested_core);
                        }
                        IncrementScheduledCount(suggested);
                        break;
                    }
                }

                // Get the next suggestion.
                suggested = priority_queue.GetSuggestedNext(core_id, suggested);
            }
        }
    }

    // After a rotation, we need a scheduler update.
    MarkCoresDirty(kernel, dirty_mask);
    if (ctx.m_idle_core_mask != 0) {
        MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
    }
}

void KScheduler::YieldWithoutCoreMigration(KernelCore& kernel) {
    // Get the current thread and process.
    KThread& cur_thread = GetCurrentThread(kernel);
    DEBUG_ASSERT(cur_thread.GetDisableDispatchCount() == 0);
    KProcess* const cur_process_ptr = cur_thread.GetOwnerProcess();
    DEBUG_ASSERT(cur_process_ptr != nullptr);
    KProcess& cur_process = *cur_process_ptr;

    // If the thread's yield count matches, there's nothing for us to do.
    if (cur_thread.GetYieldScheduleCount() == cur_process.GetScheduledCount()) {
        return;
    }

    // Get a reference to the priority queue.
    auto& ctx = kernel.GlobalSchedulerContext();
    auto& priority_queue = ctx.m_priority_queue;

    // Perform the yield.
    {
        KScopedSchedulerLock sl{kernel, std::addressof(cur_thread)};

        const auto cur_state = cur_thread.GetRawState();
        if (cur_state == ThreadState::Runnable) {
            // Put the current thread at the back of the queue.
            KThread* next_thread = priority_queue.MoveToScheduledBack(std::addressof(cur_thread));
            IncrementScheduledCount(std::addressof(cur_thread));

            // If the next thread is different, we have an update to perform.
            if (next_thread != std::addressof(cur_thread)) {
                if (const s32 active_core = cur_thread.GetActiveCore(); active_core >= 0)
                    [[likely]] {
                    MarkCoresDirty(kernel, 1ULL << active_core);
                }
                if (cur_thread.GetPriority() < HighestCoreMigrationAllowedPriority) [[unlikely]] {
                    MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
                }
            } else {
                // Otherwise, set the thread's yield count so that we won't waste work until the
                // process is scheduled again.
                cur_thread.SetYieldScheduleCount(cur_process.GetScheduledCount());
            }
        }
    }
}

void KScheduler::YieldWithCoreMigration(KernelCore& kernel) {
    // Get the current thread and process.
    KThread& cur_thread = GetCurrentThread(kernel);
    DEBUG_ASSERT(cur_thread.GetDisableDispatchCount() == 0);
    KProcess* const cur_process_ptr = cur_thread.GetOwnerProcess();
    DEBUG_ASSERT(cur_process_ptr != nullptr);
    KProcess& cur_process = *cur_process_ptr;

    // If the thread's yield count matches, there's nothing for us to do.
    if (cur_thread.GetYieldScheduleCount() == cur_process.GetScheduledCount()) {
        return;
    }

    // Get a reference to the priority queue.
    auto& ctx = kernel.GlobalSchedulerContext();
    auto& priority_queue = ctx.m_priority_queue;

    // Perform the yield.
    {
        KScopedSchedulerLock sl{kernel, std::addressof(cur_thread)};

        const auto cur_state = cur_thread.GetRawState();
        if (cur_state == ThreadState::Runnable) {
            // Get the current active core.
            const s32 core_id = cur_thread.GetActiveCore();
            u64 dirty_mask = (core_id >= 0) ? (1ULL << core_id) : 0;

            // Put the current thread at the back of the queue.
            KThread* next_thread = priority_queue.MoveToScheduledBack(std::addressof(cur_thread));
            IncrementScheduledCount(std::addressof(cur_thread));

            // While we have a suggested thread, try to migrate it!
            bool recheck = false;
            KThread* suggested = priority_queue.GetSuggestedFront(core_id);
            while (suggested != nullptr) {
                // Check if the suggested thread is the thread running on its core.
                const s32 suggested_core = suggested->GetActiveCore();

                if (KThread* running_on_suggested_core =
                        (suggested_core >= 0)
                            ? kernel.Scheduler(suggested_core).m_state.highest_priority_thread
                            : nullptr;
                    running_on_suggested_core != suggested) {
                    // If the current thread's priority is higher than our suggestion's we prefer
                    // the next thread to the suggestion. We also prefer the next thread when the
                    // current thread's priority is equal to the suggestions, but the next thread
                    // has been waiting longer.
                    if ((suggested->GetPriority() > cur_thread.GetPriority()) ||
                        (suggested->GetPriority() == cur_thread.GetPriority() &&
                         next_thread != std::addressof(cur_thread) &&
                         next_thread->GetLastScheduledTick() < suggested->GetLastScheduledTick())) {
                        suggested = nullptr;
                        break;
                    }

                    // If we're allowed to do a migration, do one.
                    // NOTE: Unlike migrations in UpdateHighestPriorityThread, this moves the
                    // suggestion to the front of the queue.
                    if (running_on_suggested_core == nullptr ||
                        running_on_suggested_core->GetPriority() >=
                            HighestCoreMigrationAllowedPriority) {
                        suggested->SetActiveCore(core_id);
                        priority_queue.ChangeCore(suggested_core, suggested, true);
                        if (suggested_core >= 0) {
                            dirty_mask |= (1ULL << suggested_core);
                        }
                        IncrementScheduledCount(suggested);
                        break;
                    } else {
                        // We couldn't perform a migration, but we should check again on a future
                        // yield.
                        recheck = true;
                    }
                }

                // Get the next suggestion.
                suggested = priority_queue.GetSuggestedNext(core_id, suggested);
            }

            // If we still have a suggestion or the next thread is different, we have an update to
            // perform.
            if (suggested != nullptr || next_thread != std::addressof(cur_thread)) {
                if (dirty_mask != 0) {
                    MarkCoresDirty(kernel, dirty_mask);
                }
                if (ctx.m_idle_core_mask != 0) {
                    MarkIdleCoresForScan(kernel, ctx.m_idle_core_mask);
                }
            } else if (!recheck) {
                // Otherwise if we don't need to re-check, set the thread's yield count so that we
                // won't waste work until the process is scheduled again.
                cur_thread.SetYieldScheduleCount(cur_process.GetScheduledCount());
            }
        }
    }
}

void KScheduler::YieldToAnyThread(KernelCore& kernel) {
    // Get the current thread and process.
    KThread& cur_thread = GetCurrentThread(kernel);
    DEBUG_ASSERT(cur_thread.GetDisableDispatchCount() == 0);
    KProcess* const cur_process_ptr = cur_thread.GetOwnerProcess();
    DEBUG_ASSERT(cur_process_ptr != nullptr);
    KProcess& cur_process = *cur_process_ptr;

    // If the thread's yield count matches, there's nothing for us to do.
    if (cur_thread.GetYieldScheduleCount() == cur_process.GetScheduledCount()) {
        return;
    }

    // Get a reference to the priority queue.
    auto& priority_queue = GetPriorityQueue(kernel);

    // Perform the yield.
    {
        KScopedSchedulerLock sl{kernel, std::addressof(cur_thread)};

        const auto cur_state = cur_thread.GetRawState();
        if (cur_state == ThreadState::Runnable) {
            // Get the current active core.
            const s32 core_id = cur_thread.GetActiveCore();

            // Migrate the current thread to core -1.
            cur_thread.SetActiveCore(-1);
            priority_queue.ChangeCore(core_id, std::addressof(cur_thread));
            IncrementScheduledCount(std::addressof(cur_thread));

            // If there's nothing scheduled, we can try to perform a migration.
            if (priority_queue.GetScheduledFront(core_id) == nullptr) {
                // While we have a suggested thread, try to migrate it!
                KThread* suggested = priority_queue.GetSuggestedFront(core_id);
                while (suggested != nullptr) {
                    // Check if the suggested thread is the top thread on its core.
                    const s32 suggested_core = suggested->GetActiveCore();
                    if (KThread* top_on_suggested_core =
                            (suggested_core >= 0) ? priority_queue.GetScheduledFront(suggested_core)
                                                  : nullptr;
                        top_on_suggested_core != suggested) {
                        // If we're allowed to do a migration, do one.
                        if (top_on_suggested_core == nullptr ||
                            top_on_suggested_core->GetPriority() >=
                                HighestCoreMigrationAllowedPriority) {
                            suggested->SetActiveCore(core_id);
                            priority_queue.ChangeCore(suggested_core, suggested);
                            IncrementScheduledCount(suggested);
                        }

                        // Regardless of whether we migrated, we had a candidate, so we're done.
                        break;
                    }

                    // Get the next suggestion.
                    suggested = priority_queue.GetSuggestedNext(core_id, suggested);
                }

                // If the suggestion is different from the current thread, we need to perform an
                // update.
                if (suggested != std::addressof(cur_thread)) {
                    SetSchedulerUpdateNeeded(kernel);
                } else {
                    // Otherwise, set the thread's yield count so that we won't waste work until the
                    // process is scheduled again.
                    cur_thread.SetYieldScheduleCount(cur_process.GetScheduledCount());
                }
            } else {
                // Otherwise, we have an update to perform.
                SetSchedulerUpdateNeeded(kernel);
            }
        }
    }
}

void KScheduler::RescheduleOtherCores(KernelCore& kernel, u64 cores_needing_scheduling) {
    if (const u64 core_mask = cores_needing_scheduling & ~(1ULL << m_core_id); core_mask != 0) {
        RescheduleCores(kernel, core_mask);
    }
}

void KScheduler::RescheduleCores(KernelCore& kernel, u64 core_mask) {
    // Send IPI only to set bits.
    u64 mask = core_mask & GlobalSchedulerContext::AllCoresMask;
    while (mask != 0) {
        const size_t i = static_cast<size_t>(std::countr_zero(mask));
        mask &= mask - 1;
        kernel.PhysicalCore(i).Interrupt();
    }
    if ((core_mask & GlobalSchedulerContext::DummyUpdateBit) != 0) [[unlikely]] {
        GlobalSchedulerContext::NotifyDeferredDummyThreads();
    }
}

bool KScheduler::TryFastYieldInJit(KernelCore& kernel, s64 ns) {
    if (ns > 0) {
        return false;
    }
    const auto yield_type = static_cast<Svc::YieldType>(ns);
    if (yield_type != Svc::YieldType::WithoutCoreMigration &&
        yield_type != Svc::YieldType::WithCoreMigration &&
        yield_type != Svc::YieldType::ToAnyThread) {
        // HOS ignores any other negative value (no-op).
        return true;
    }
    if (!kernel.IsMulticore()) {
        return false;
    }
    return TryFastYieldInJit(kernel, GetCurrentThreadPointer(kernel), kernel.CurrentScheduler(),
                             ns);
}

bool KScheduler::TryFastYieldInJit(KernelCore& kernel, KThread* cur_thread_ptr,
                                   KScheduler* cur_scheduler, s64 ns) {
    if (ns > 0) {
        return false;
    }
    const auto yield_type = static_cast<Svc::YieldType>(ns);
    if (yield_type != Svc::YieldType::WithoutCoreMigration &&
        yield_type != Svc::YieldType::WithCoreMigration &&
        yield_type != Svc::YieldType::ToAnyThread) {
        // HOS ignores any other negative value (no-op).
        return true;
    }
    if (cur_thread_ptr == nullptr || cur_scheduler == nullptr) {
        return false;
    }
    KThread& cur_thread = *cur_thread_ptr;
    KProcess* const cur_process = cur_thread.GetOwnerProcess();
    if (cur_process == nullptr) {
        return false;
    }
    if (cur_thread.GetYieldScheduleCount() == cur_process->GetScheduledCount()) {
        return true;
    }
    if (cur_thread.GetDisableDispatchCount() != 0) {
        return false;
    }
    if (cur_scheduler->m_state.needs_scheduling.load(std::memory_order_acquire)) {
        return false;
    }
    if (yield_type == Svc::YieldType::ToAnyThread) {
        return false;
    }

    auto& lock = kernel.GlobalSchedulerContext().m_scheduler_lock;
    cur_thread.DisableDispatch(kernel);
    lock.LockRaw();
    bool handled = false;
    if (!cur_scheduler->m_state.needs_scheduling.load(std::memory_order_relaxed) &&
        !IsSchedulerUpdateNeeded(kernel) &&
        cur_thread.GetRawState() == ThreadState::Runnable) {
        auto& priority_queue = GetPriorityQueue(kernel);
        const s32 core_id = cur_thread.GetActiveCore();
        if (core_id == cur_scheduler->m_core_id &&
            priority_queue.GetScheduledFront(core_id) == std::addressof(cur_thread) &&
            priority_queue.GetSamePriorityNext(core_id, std::addressof(cur_thread)) == nullptr) {
            if (yield_type == Svc::YieldType::WithoutCoreMigration) {
                cur_thread.SetYieldScheduleCount(cur_process->GetScheduledCount());
                handled = true;
            } else {
                bool can_migrate = false;
                bool recheck = false;
                KThread* suggested = priority_queue.GetSuggestedFront(core_id);
                while (suggested != nullptr) {
                    const s32 suggested_core = suggested->GetActiveCore();
                    KThread* const running_on_suggested_core =
                        (suggested_core >= 0)
                            ? kernel.Scheduler(suggested_core).m_state.highest_priority_thread
                            : nullptr;
                    if (running_on_suggested_core != suggested) {
                        if (suggested->GetPriority() > cur_thread.GetPriority()) {
                            break;
                        }
                        if (running_on_suggested_core == nullptr ||
                            running_on_suggested_core->GetPriority() >=
                                HighestCoreMigrationAllowedPriority) {
                            can_migrate = true;
                            break;
                        }
                        recheck = true;
                    }
                    suggested = priority_queue.GetSuggestedNext(core_id, suggested);
                }
                if (!can_migrate) {
                    if (!recheck) {
                        cur_thread.SetYieldScheduleCount(cur_process->GetScheduledCount());
                    }
                    handled = true;
                }
            }
        }
    }
    lock.UnlockRaw();
    cur_thread.EnableDispatch(kernel);
    return handled;
}

} // namespace Kernel
