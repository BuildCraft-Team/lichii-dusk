// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <atomic>
#include <cstddef>
#include <type_traits>

// std::atomic::wait for the waits on the emulator's hot paths.
//
// libstdc++ has no address wait on Windows: every atomic in the process shares 16 mutex and
// condition variable pairs there, so a wake takes a mutex, wakes the waiters of unrelated atomics
// too, and gets slower with each thread that waits. These call WaitOnAddress instead, as MSVC's
// library does by itself. Everywhere else they are the std:: calls.
//
// An atomic waited on with AtomicWait must be notified with AtomicNotifyOne/AtomicNotifyAll and the
// other way around: the two do not see each other's waiters. Unlike libstdc++'s, AtomicNotifyOne
// wakes one thread only, so it needs waiters that can each take the wake.

#if defined(_WIN32) && !defined(_MSC_VER)
#define LICHII_WAIT_ON_ADDRESS 1
#else
#define LICHII_WAIT_ON_ADDRESS 0
#endif

namespace Common {

#if LICHII_WAIT_ON_ADDRESS
namespace Detail {
/// Returns once woken, spuriously, or at once if the `size` bytes at `address` differ from
/// `expected`.
void WaitOnAddress(const void* address, const void* expected, std::size_t size) noexcept;
void WakeByAddressSingle(const void* address) noexcept;
void WakeByAddressAll(const void* address) noexcept;
} // namespace Detail
#endif

/// Blocks while `atomic` holds `old`. `order` is that of the loads, as for std::atomic::wait.
template <typename T>
void AtomicWait(const std::atomic<T>& atomic, std::type_identity_t<T> old,
                std::memory_order order = std::memory_order_seq_cst) noexcept {
#if LICHII_WAIT_ON_ADDRESS
    static_assert(sizeof(T) == 1 || sizeof(T) == 2 || sizeof(T) == 4 || sizeof(T) == 8);
    static_assert(sizeof(std::atomic<T>) == sizeof(T) && std::atomic<T>::is_always_lock_free);
    // The kernel compares bytes, so equal values must have equal bytes.
    static_assert(std::has_unique_object_representations_v<T>);
    while (atomic.load(order) == old) {
        Detail::WaitOnAddress(&atomic, &old, sizeof(T));
    }
#else
    atomic.wait(old, order);
#endif
}

template <typename T>
void AtomicNotifyOne(std::atomic<T>& atomic) noexcept {
#if LICHII_WAIT_ON_ADDRESS
    Detail::WakeByAddressSingle(&atomic);
#else
    atomic.notify_one();
#endif
}

template <typename T>
void AtomicNotifyAll(std::atomic<T>& atomic) noexcept {
#if LICHII_WAIT_ON_ADDRESS
    Detail::WakeByAddressAll(&atomic);
#else
    atomic.notify_all();
#endif
}

} // namespace Common
