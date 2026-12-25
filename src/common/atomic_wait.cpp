// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include "common/atomic_wait.h"

#if LICHII_WAIT_ON_ADDRESS

#include <windows.h>

namespace Common::Detail {

void WaitOnAddress(const void* address, const void* expected, std::size_t size) noexcept {
    // It only reads both; the parameters are not const for historical reasons.
    ::WaitOnAddress(const_cast<void*>(address), const_cast<void*>(expected), size, INFINITE);
}

void WakeByAddressSingle(const void* address) noexcept {
    ::WakeByAddressSingle(const_cast<void*>(address));
}

void WakeByAddressAll(const void* address) noexcept {
    ::WakeByAddressAll(const_cast<void*>(address));
}

} // namespace Common::Detail

#endif
