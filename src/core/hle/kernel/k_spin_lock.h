// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <atomic>
#include <mutex> // Kernel headers that use std::mutex get it through this one

#include "common/assert.h"
#include "common/common_funcs.h"
#include "common/common_types.h"
#include "core/hle/kernel/k_scoped_lock.h"

namespace Kernel {

class KSpinLock {
public:
    constexpr explicit KSpinLock() = default;

    LICHII_NON_COPYABLE(KSpinLock);
    LICHII_NON_MOVEABLE(KSpinLock);

    inline void Lock() {
        if (m_state.load(std::memory_order_relaxed) == 0) [[likely]] {
            u32 expected = 0;
            if (m_state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                                std::memory_order_relaxed)) [[likely]] {
                return;
            }
        }
        LockSlow();
    }

    inline void Unlock() {
        if (m_state.exchange(0, std::memory_order_release) == 2) [[unlikely]] {
            UnlockSlow();
        }
    }

    inline bool TryLock() {
        if (m_state.load(std::memory_order_relaxed) != 0) {
            return false;
        }
        u32 expected = 0;
        return m_state.compare_exchange_strong(expected, 1, std::memory_order_acquire,
                                               std::memory_order_relaxed);
    }

private:
    void LockSlow();
    void UnlockSlow();

    // 0 free, 1 held, 2 held with (possible) sleepers. The scheduler lock is taken by every
    // core thousands of times a frame and held for microseconds: a contended Lock spins briefly
    // before sleeping, instead of putting the host thread to sleep at once and paying its
    // wake-up latency (std::mutex did).
    std::atomic<u32> m_state{0};
};

// TODO(bunnei): Alias for now, in case we want to implement these accurately in the future.
using KAlignedSpinLock = KSpinLock;
using KNotAlignedSpinLock = KSpinLock;

using KScopedSpinLock = KScopedLock<KSpinLock>;
using KScopedAlignedSpinLock = KScopedLock<KAlignedSpinLock>;
using KScopedNotAlignedSpinLock = KScopedLock<KNotAlignedSpinLock>;

} // namespace Kernel
