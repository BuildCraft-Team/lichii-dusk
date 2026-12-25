// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>
#include "common/atomic_wait.h"
#include "common/cpu_features.h"
#include "common/logging.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/core.h"
#include "core/debugger/debugger.h"
#include "core/hle/kernel/k_process.h"
#include "core/hle/kernel/k_scheduler.h"
#include "core/hle/kernel/k_thread.h"
#include "core/hle/kernel/kernel.h"
#include "core/hle/kernel/nx2_thread_stats.h"
#include "core/hle/kernel/physical_core.h"
#include "core/hle/kernel/svc.h"

namespace Kernel {

PhysicalCore::PhysicalCore(KernelCore& kernel, std::size_t core_index)
    : m_system{kernel.System()}, m_core_index{core_index},
      m_idle_stats{std::getenv("EDEN_NX2_IDLE_STATS") != nullptr} {
    m_is_single_core = !kernel.IsMulticore();
}
PhysicalCore::~PhysicalCore() = default;

void PhysicalCore::ExitActiveContext() {
    if (!m_in_fast_context) {
        return;
    }
    m_in_fast_context = false;
    m_arm_interface.store(nullptr, std::memory_order_seq_cst);
    while (m_active_interrupts.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
#if defined(__x86_64__) || defined(_M_X64)
        __builtin_ia32_pause();
#endif
    }
    m_current_thread.store(nullptr, std::memory_order_relaxed);
}

void PhysicalCore::RunThread(KernelCore& kernel, Kernel::KThread* thread) {
    auto* process = thread->GetOwnerProcess();
    auto& system = kernel.System();
    auto* interface = process->GetArmInterface(m_core_index);

    interface->Initialize();

    const bool use_lock_free = !interface->NeedsThreadLock();
    const bool defer_exit = use_lock_free && !m_is_single_core && !system.DebuggerEnabled();

    SCOPE_EXIT {
        // Only clear this core's context if this fiber is still executing on this core;
        // if it migrated inside Svc::Call, KScheduler::ScheduleImpl already exited this core's
        // context before yielding the fiber.
        if (defer_exit && &kernel.CurrentPhysicalCore() == this) {
            ExitActiveContext();
        }
    };

    const auto EnterContext = [&]() {
        if (use_lock_free) [[likely]] {
            m_current_thread.store(thread, std::memory_order_relaxed);
            m_arm_interface.store(interface, std::memory_order_seq_cst);
            if (m_interrupt_state.load(std::memory_order_seq_cst) == InterruptSignaled)
                [[unlikely]] {
                m_arm_interface.store(nullptr, std::memory_order_seq_cst);
                while (m_active_interrupts.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
#if defined(__x86_64__) || defined(_M_X64)
                    __builtin_ia32_pause();
#endif
                }
                m_current_thread.store(nullptr, std::memory_order_relaxed);
                return false;
            }
            if (defer_exit) [[likely]] {
                m_in_fast_context = true;
            }
            return true;
        }

        // Lock the core context.
        std::scoped_lock lk{m_thread_lock_guard};

        // Check if we are already interrupted. If we are, we can just stop immediately.
        if (m_interrupt_state.load(std::memory_order_seq_cst) == InterruptSignaled) {
            return false;
        }

        // Mark that we are running.
        m_current_thread.store(thread, std::memory_order_relaxed);
        m_arm_interface.store(interface, std::memory_order_release);

        // Acquire the lock on the thread parameters.
        // This allows us to force synchronization with Interrupt.
        interface->LockThread(thread);

        return true;
    };

    const auto ExitContext = [&]() {
        // Save the JIT context back to the thread so the debugger can
        // read the current register state. Debug halt paths (step,
        // breakpoint, watchpoint) return from RunThread without going
        // through the scheduler's Unload/SaveContext.
        if (system.DebuggerEnabled()) [[unlikely]] {
            interface->GetContext(thread->GetContext());
            m_loaded_thread = nullptr;
        }

        if (use_lock_free) [[likely]] {
            m_in_fast_context = false;
            m_arm_interface.store(nullptr, std::memory_order_seq_cst);
            while (m_active_interrupts.load(std::memory_order_seq_cst) != 0) [[unlikely]] {
#if defined(__x86_64__) || defined(_M_X64)
                __builtin_ia32_pause();
#endif
            }
            m_current_thread.store(nullptr, std::memory_order_relaxed);
            return;
        }

        // Unlock the thread.
        interface->UnlockThread(thread);

        // Lock the core context.
        std::scoped_lock lk{m_thread_lock_guard};

        // On exit, we no longer are running.
        m_arm_interface.store(nullptr, std::memory_order_release);
        m_current_thread.store(nullptr, std::memory_order_relaxed);
    };

    while (true) {
        // If the thread is scheduled for termination, exit.
        if (thread->HasDpc() && thread->IsTerminationRequested()) {
            ExitActiveContext();
            thread->Exit(kernel);
        }

        // Notify the debugger and go to sleep if a step was performed
        // and this thread has been scheduled again.
        if (thread->GetStepState() == StepState::StepPerformed) {
            ExitActiveContext();
            m_loaded_thread = nullptr;
            system.GetDebugger().NotifyThreadStopped(thread);
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Otherwise, run the thread.
        Core::HaltReason hr{};
        {
            if (defer_exit && m_in_fast_context) {
                if (m_interrupt_state.load(std::memory_order_acquire) == InterruptSignaled)
                    [[unlikely]] {
                    ExitActiveContext();
                    return;
                }
            } else if (!EnterContext()) {
                return;
            }

            if (thread->GetStepState() == StepState::StepPending) {
                m_loaded_thread = nullptr;
                hr = interface->StepThread(thread);

                if (True(hr & Core::HaltReason::StepThread)) {
                    thread->SetStepState(StepState::StepPerformed);
                }
            } else {
                hr = interface->RunThread(thread);
            }

            if (!defer_exit) {
                ExitContext();
            }
        }

        // Determine why we stopped.
        // If a step completed successfully, skip other halt reason handlers
        // the step takes priority (e.g. step may also set InstructionBreakpoint
        // if the next instruction happens to be a breakpoint).
        const bool step_completed = True(hr & Core::HaltReason::StepThread)
                                    && thread->GetStepState() == StepState::StepPerformed;
        const bool supervisor_call = !step_completed && True(hr & Core::HaltReason::SupervisorCall);
        const bool prefetch_abort = !step_completed && True(hr & Core::HaltReason::PrefetchAbort);
        const bool breakpoint = !step_completed && True(hr & Core::HaltReason::InstructionBreakpoint);
        const bool data_abort = !step_completed && True(hr & Core::HaltReason::DataAbort);
        const bool interrupt = !step_completed && True(hr & Core::HaltReason::BreakLoop);

        // Since scheduling may occur here, we cannot use any cached
        // state after returning from calls we make.

        // Handle system calls (keep fast context active across non-yielding SVCs).
        if (supervisor_call) [[likely]] {
            if (Nx2ThreadStats::TakeStackDump()) [[unlikely]] {
                Nx2ThreadStats::DumpStacks(kernel, process);
            }
            // Perform call.
            Svc::Call(system, interface->GetSvcNumber());
            if (!m_is_single_core &&
                m_interrupt_state.load(std::memory_order_acquire) != InterruptSignaled &&
                &kernel.CurrentPhysicalCore() == this) {
                continue;
            }
            return;
        }

        if (defer_exit) {
            ExitActiveContext();
        }

        // Notify the debugger and go to sleep if a breakpoint was hit,
        // or if the thread is unable to continue for any reason.
        if (breakpoint || prefetch_abort) {
            m_loaded_thread = nullptr;
            if (breakpoint) {
                interface->RewindBreakpointInstruction();
                // RewindBreakpointInstruction sets the JIT state to the
                // saved breakpoint context. Update the thread context to
                // match, since ExitContext already saved the post-execution
                // state.
                interface->GetContext(thread->GetContext());
            }
            if (system.DebuggerEnabled()) {
                system.GetDebugger().NotifyThreadStopped(thread);
            } else {
                interface->LogBacktrace(process);
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Notify the debugger and go to sleep on data abort.
        if (data_abort) {
            m_loaded_thread = nullptr;
            if (system.DebuggerEnabled()) {
                if (const auto* watchpoint = interface->HaltedWatchpoint()) {
                    system.GetDebugger().NotifyThreadWatchpoint(thread, *watchpoint);
                } else {
                    system.GetDebugger().NotifyThreadStopped(thread);
                }
            }
            thread->RequestSuspend(kernel, SuspendType::Debug);
            return;
        }

        // Handle external interrupt sources (or deferred in-JIT reschedule).
        if (interrupt || m_is_single_core) {
            if (!m_is_single_core &&
                m_interrupt_state.load(std::memory_order_acquire) != InterruptSignaled) {
                if (auto* scheduler = kernel.CurrentScheduler();
                    scheduler != nullptr && scheduler->NeedsScheduling()) {
                    scheduler->RescheduleCurrentCoreImpl(kernel, thread);
                }
            }
            return;
        }
    }
}

void PhysicalCore::LoadContext(const KThread* thread) {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        // Kernel threads do not run on emulated CPU cores.
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        const u64 thread_id = thread->GetThreadId();
        const u64 epoch = thread->GetContextEpoch();
        if (!m_system.DebuggerEnabled() && !interface->NeedsThreadLock() &&
            m_loaded_thread == thread && m_loaded_thread_id == thread_id &&
            m_loaded_process == process && m_loaded_epoch == epoch) [[likely]] {
            return;
        }
        interface->SetContext(thread->GetContext());
        interface->SetTpidrroEl0(GetInteger(thread->GetTlsAddress()));
        if (m_system.DebuggerEnabled()) [[unlikely]] {
            interface->SetWatchpointArray(&process->GetWatchpoints());
        }
        m_loaded_thread = thread;
        m_loaded_thread_id = thread_id;
        m_loaded_process = process;
        m_loaded_epoch = epoch;
    }
}

void PhysicalCore::LoadSvcArguments(const KProcess& process, std::span<const uint64_t, 8> args) {
    process.GetArmInterface(m_core_index)->SetSvcArguments(args);
}

void PhysicalCore::SaveContext(KThread* thread) {
    auto* const process = thread->GetOwnerProcess();
    if (!process) {
        // Kernel threads do not run on emulated CPU cores.
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->GetContext(thread->GetContext());
        m_loaded_thread = thread;
        m_loaded_thread_id = thread->GetThreadId();
        m_loaded_process = process;
        m_loaded_epoch = thread->GetContextEpoch();
    }
}

void PhysicalCore::SaveSvcArguments(KProcess& process, std::span<uint64_t, 8> args) const {
    process.GetArmInterface(m_core_index)->GetSvcArguments(args);
}

u64* PhysicalCore::GetSvcRegistersPtr(const KProcess& process) const noexcept {
    return process.GetArmInterface(m_core_index)->GetSvcRegistersPtr();
}

void PhysicalCore::SetSvcReturn0(const KProcess& process, u64 value) {
    process.GetArmInterface(m_core_index)->SetSvcReturn0(value);
}

void PhysicalCore::CloneFpuStatus(KThread* dst) const {
    auto* process = dst->GetOwnerProcess();

    Svc::ThreadContext ctx{};
    process->GetArmInterface(m_core_index)->GetContext(ctx);

    dst->GetContext().fpcr = ctx.fpcr;
    dst->GetContext().fpsr = ctx.fpsr;
}

void PhysicalCore::LogBacktrace(KernelCore& kernel) {
    auto* process = GetCurrentProcessPointer(kernel);
    if (!process) {
        return;
    }

    auto* interface = process->GetArmInterface(m_core_index);
    if (interface) {
        interface->LogBacktrace(process);
    }
}

void PhysicalCore::Idle(KernelCore& kernel) {
    if (!m_idle_stats && m_interrupt_state.load(std::memory_order_acquire) == InterruptSignaled) {
        return;
    }
    // Guest job systems hand work between cores many times per frame; blocking at once adds the
    // host's thread wake-up latency to every handoff. EDEN_NX2_IDLE_SPIN_US=<n>: poll for up to
    // that many microseconds before blocking. Switch 2 titles poll 100 us by default outside Android
    // (title 1's frames: 42 ms without, 35 ms with 50 us, 34 ms with 100 us, 36 ms with 300 us).
    static const long long spin_setting = [] {
        const char* text = std::getenv("EDEN_NX2_IDLE_SPIN_US");
        return text ? std::strtoll(text, nullptr, 10) : -1LL;
    }();
    static const long long spin_other_setting = [] {
        const char* text = std::getenv("EDEN_NX2_IDLE_SPIN_OTHER_US");
        return text ? std::strtoll(text, nullptr, 10) : -1LL;
    }();
    static const std::chrono::nanoseconds poll_floor = [] {
        const char* text = std::getenv("EDEN_NX2_IDLE_POLL_FLOOR_US");
        const long long us = text ? std::strtoll(text, nullptr, 10) : 0LL;
        return us > 0 ? std::chrono::microseconds{us} : std::chrono::nanoseconds{0};
    }();
    long long spin_us = spin_setting;
    if (spin_us < 0) {
#ifdef __ANDROID__
        spin_us = 0;
#else
        const KProcess* process = kernel.ApplicationProcess();
        if (process != nullptr && process->IsSwitch2()) {
            if (m_core_index == 0 || Common::PhysicalPerformanceCores() >= 8) {
                spin_us = 100;
            } else {
                // Keep 100 us hardware wait by default: A/B proved 0 us adds worker wakeup latency.
                // Override with EDEN_NX2_IDLE_SPIN_OTHER_US for A/B tests.
                spin_us = spin_other_setting >= 0 ? spin_other_setting : 100;
            }
        } else {
            spin_us = 0;
        }
#endif
    }
    const auto sleep_until_interrupted = [this]() {
        u32 expected = InterruptClear;
        if (m_interrupt_state.compare_exchange_strong(expected, InterruptSleeping,
                                                      std::memory_order_seq_cst,
                                                      std::memory_order_acquire)) {
            while (m_interrupt_state.load(std::memory_order_acquire) == InterruptSleeping) {
                Common::AtomicWait(m_interrupt_state, InterruptSleeping,
                                   std::memory_order_relaxed);
            }
        }
    };
    // That poll is a hardware wait on the interrupt state (Common::WaitForFlagEquals) rather than
    // a spin of yields, and only as long as recent idle periods suggest it pays
    // (Common::NextPollWindow): a core that keeps idling past the limit polls less, and blocks
    // sooner.
    const std::chrono::nanoseconds limit = std::chrono::microseconds{spin_us};
#ifdef ARCHITECTURE_x86_64
    if (!m_idle_stats && limit.count() > 0 && Common::g_wall_clock.IsNative()) [[likely]] {
        if (m_idle_poll.count() <= 0 || m_idle_poll > limit) {
            m_idle_poll = limit;
        }
        u64 start_tsc = 0;
        u64 end_tsc = 0;
        const bool polled = Common::WaitForFlagEquals(m_interrupt_state, InterruptSignaled,
                                                      m_idle_poll, &start_tsc, &end_tsc);
        if (!polled) {
            sleep_until_interrupted();
            end_tsc = Common::X64::UnfencedRDTSC();
        }
        const u64 elapsed_ticks = end_tsc > start_tsc ? (end_tsc - start_tsc) : 0;
        const std::chrono::nanoseconds waited{
            Common::MultiplyHigh(elapsed_ticks, Common::g_wall_clock.ns_rdtsc_factor)};
        m_idle_poll = Common::NextPollWindow(m_idle_poll, waited, limit);
        if (poll_floor.count() > 0 && m_idle_poll < poll_floor) {
            m_idle_poll = (std::min)(poll_floor, limit);
        }
        return;
    }
#endif
    const auto start =
        (limit.count() > 0 || m_idle_stats) ? std::chrono::steady_clock::now()
                                            : std::chrono::steady_clock::time_point{};
    bool polled = false;
    std::chrono::steady_clock::rep interrupt_time{};
    if (limit.count() > 0) {
        if (m_idle_poll.count() <= 0 || m_idle_poll > limit) {
            m_idle_poll = limit;
        }
        polled =
            Common::WaitForFlagEquals(m_interrupt_state, InterruptSignaled, start + m_idle_poll);
    }
    if (!polled) {
        sleep_until_interrupted();
        interrupt_time = m_interrupt_time.load(std::memory_order_acquire);
    }
    if (limit.count() == 0 && !m_idle_stats) {
        return;
    }
    const auto end = std::chrono::steady_clock::now();
    const auto poll = m_idle_poll;
    if (limit.count() > 0) {
        m_idle_poll = Common::NextPollWindow(m_idle_poll, end - start, limit);
        if (poll_floor.count() > 0 && m_idle_poll < poll_floor) {
            m_idle_poll = (std::min)(poll_floor, limit);
        }
    }

    if (!m_idle_stats) {
        return;
    }
    if (m_stats_start == std::chrono::steady_clock::time_point{}) {
        m_stats_start = end;
    }
    ++m_stats_idles;
    m_stats_poll_sum += std::min<std::chrono::nanoseconds>(poll, end - start);
    if (polled) {
        ++m_stats_polled;
    } else {
        const std::chrono::steady_clock::time_point interrupt{
            std::chrono::steady_clock::duration{interrupt_time}};
        m_stats_blocked_wakes.push_back(end - std::max(interrupt, start));
    }
    if (end - m_stats_start < std::chrono::seconds{10}) {
        return;
    }
    auto& wakes = m_stats_blocked_wakes;
    const auto percentile = [&wakes](size_t percent) {
        if (wakes.empty()) {
            return 0.0;
        }
        const auto it = wakes.begin() + (wakes.size() - 1) * percent / 100;
        std::nth_element(wakes.begin(), it, wakes.end());
        return std::chrono::duration<double, std::micro>{*it}.count();
    };
    const double p50 = percentile(50);
    const double p99 = percentile(99);
    LOG_INFO(Core_ARM,
             "Guest core {} idle over {:.1f} s: {} periods, {} woken while polling, {:.1f} us "
             "polled on average; {} blocked, woken {:.1f} us (p50) {:.1f} us (p99) after the "
             "interrupt; poll now {:.1f} us",
             m_core_index, std::chrono::duration<double>{end - m_stats_start}.count(),
             m_stats_idles, m_stats_polled,
             std::chrono::duration<double, std::micro>{m_stats_poll_sum}.count() /
                 static_cast<double>(m_stats_idles),
             wakes.size(), p50, p99,
             std::chrono::duration<double, std::micro>{m_idle_poll}.count());
    m_stats_start = end;
    m_stats_idles = 0;
    m_stats_polled = 0;
    m_stats_poll_sum = {};
    wakes.clear();
}

bool PhysicalCore::IsInterrupted() const {
    return m_interrupt_state.load(std::memory_order_acquire) == InterruptSignaled;
}

void PhysicalCore::Interrupt() {
    if (m_idle_stats) [[unlikely]] {
        m_interrupt_time.store(std::chrono::steady_clock::now().time_since_epoch().count(),
                               std::memory_order_release);
    }

    // Atomically transition Clear/Sleeping -> Signaled with seq_cst ordering (Dekker pair with
    // both Idle() CAS Clear->Sleeping and EnterContext() m_arm_interface store).
    const u32 prev = m_interrupt_state.exchange(InterruptSignaled, std::memory_order_seq_cst);
    m_active_interrupts.fetch_add(1, std::memory_order_seq_cst);

    // Only the first interrupter observing Sleeping wakes WaitOnAddress (zero redundant wakes).
    if (prev == InterruptSleeping) [[unlikely]] {
        Common::AtomicNotifyOne(m_interrupt_state);
    }

    // Signal the running ARM interface if one is active.
    if (auto* arm_interface = m_arm_interface.load(std::memory_order_acquire)) {
        auto* thread = m_current_thread.load(std::memory_order_relaxed);
        if (arm_interface->NeedsThreadLock()) [[unlikely]] {
            std::scoped_lock lk{m_thread_lock_guard};
            if (auto* locked_iface = m_arm_interface.load(std::memory_order_relaxed)) {
                locked_iface->SignalInterrupt(m_current_thread.load(std::memory_order_relaxed));
            }
        } else {
            arm_interface->SignalInterrupt(thread);
        }
    }

    m_active_interrupts.fetch_sub(1, std::memory_order_release);
}

void PhysicalCore::ClearInterrupt() {
    m_interrupt_state.store(InterruptClear, std::memory_order_seq_cst);
}

} // namespace Kernel
