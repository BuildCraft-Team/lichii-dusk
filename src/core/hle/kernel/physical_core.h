// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <memory>
#include <vector>

#include "common/thread.h"
#include "core/arm/arm_interface.h"

namespace Kernel {
class KernelCore;
} // namespace Kernel

namespace Core {
class ExclusiveMonitor;
class System;
} // namespace Core

namespace Kernel {

class alignas(64) PhysicalCore {
public:
    PhysicalCore(KernelCore& kernel, std::size_t core_index);
    ~PhysicalCore();

    LICHII_NON_COPYABLE(PhysicalCore);
    LICHII_NON_MOVEABLE(PhysicalCore);

    // Execute guest code running on the given thread.
    void RunThread(KernelCore& kernel, KThread* thread);

    // Copy context from thread to current core.
    void LoadContext(const KThread* thread);
    void LoadSvcArguments(const KProcess& process, std::span<const uint64_t, 8> args);

    // Copy context from current core to thread.
    void SaveContext(KThread* thread);
    void SaveSvcArguments(KProcess& process, std::span<uint64_t, 8> args) const;

    // Zero-copy SVC register helpers (used by Svc::Call fast dispatch).
    u64* GetSvcRegistersPtr(const KProcess& process) const noexcept;
    void SetSvcReturn0(const KProcess& process, u64 value);

    // Copy floating point status registers to the target thread.
    void CloneFpuStatus(KThread* dst) const;

    // Log backtrace of current processor state.
    void LogBacktrace(KernelCore& kernel);

    // Wait for an interrupt.
    void Idle(KernelCore& kernel);

    // Interrupt this core.
    void Interrupt();

    // Clear this core's interrupt.
    void ClearInterrupt();

    // Check if this core is interrupted.
    bool IsInterrupted() const;

    // Clear deferred fast-SVC context on this core before switching fibers away.
    void ExitActiveContext();

    std::size_t CoreIndex() const {
        return m_core_index;
    }

private:
    enum InterruptState : u32 {
        InterruptClear = 0,
        InterruptSleeping = 1,
        InterruptSignaled = 2,
    };

    Core::System& m_system;
    const std::size_t m_core_index;
    // EDEN_NX2_IDLE_STATS=1: every 10 s, each core logs how often it went idle, how many of those
    // periods its poll caught, and how long blocked periods took to wake after the interrupt.
    const bool m_idle_stats;
    Common::NativeMutex m_thread_lock_guard;
    alignas(64) std::atomic<Core::ArmInterface*> m_arm_interface{};
    std::atomic<KThread*> m_current_thread{};
    std::atomic<u32> m_active_interrupts{};
    alignas(64) std::atomic<u32> m_interrupt_state{InterruptClear};
    const KThread* m_loaded_thread{};
    u64 m_loaded_thread_id{};
    const KProcess* m_loaded_process{};
    u64 m_loaded_epoch{};
    bool m_is_single_core{};
    bool m_in_fast_context{};

    std::chrono::nanoseconds m_idle_poll{};
    // EDEN_NX2_IDLE_STATS: when Interrupt last ran, and this core's idle periods since m_stats_start.
    std::atomic<std::chrono::steady_clock::rep> m_interrupt_time{};
    std::chrono::steady_clock::time_point m_stats_start{};
    u64 m_stats_idles{};
    u64 m_stats_polled{};
    std::chrono::nanoseconds m_stats_poll_sum{};
    std::vector<std::chrono::nanoseconds> m_stats_blocked_wakes;
};

} // namespace Kernel
