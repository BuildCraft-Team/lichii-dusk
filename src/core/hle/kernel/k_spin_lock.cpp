// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>

#include "common/atomic_wait.h"
#include "core/hle/kernel/k_spin_lock.h"

#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif

namespace Kernel {

namespace {

// Spins of about 30-140 cycles each before a contended Lock sleeps (a few microseconds).
constexpr int SpinCount = 128;

void Pause() {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(__aarch64__)
    asm volatile("yield");
#endif
}

} // Anonymous namespace

LICHII_COLD_NO_INLINE void KSpinLock::LockSlow() {
    // Mild capped backoff (1 -> 2 -> 4 pauses per poll, keeping total pause budget == SpinCount)
    // to reduce MESI RFO cache-line traffic when multiple cores contend on m_state.
    int total_pauses = 0;
    for (int iter = 0; total_pauses < SpinCount; ++iter) {
        const int pause_count = (std::min)(1 << (std::min)(iter >> 3, 2), 4);
        for (int p = 0; p < pause_count; ++p) {
            Pause();
        }
        total_pauses += pause_count;
        if (m_state.load(std::memory_order_relaxed) == 0) {
            u32 expected = 0;
            if (m_state.compare_exchange_weak(expected, 1, std::memory_order_acquire,
                                              std::memory_order_relaxed)) {
                return;
            }
        }
    }
    // Mark the lock contended and sleep until it is released; taken this way it stays marked,
    // so its Unlock wakes the next sleeper.
    while (m_state.exchange(2, std::memory_order_acquire) != 0) {
        Common::AtomicWait(m_state, 2, std::memory_order_relaxed);
    }
}

LICHII_COLD_NO_INLINE void KSpinLock::UnlockSlow() {
    Common::AtomicNotifyOne(m_state);
}

} // namespace Kernel
