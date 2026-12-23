// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#ifdef _MSC_VER
#include <intrin.h>
#endif

#include "common/common_types.h"

namespace Common::X64 {

#ifdef _MSC_VER
__forceinline static u64 FencedRDTSC() noexcept {
    _mm_lfence();
    _ReadWriteBarrier();
    return __rdtsc();
}

__forceinline static u64 UnfencedRDTSC() noexcept {
    return __rdtsc();
}
#else
static inline u64 FencedRDTSC() noexcept {
    u64 eax;
    u64 edx;
    asm volatile("lfence\n\t"
                 "rdtsc\n\t"
                 : "=a"(eax), "=d"(edx));
    return (edx << 32) | eax;
}

static inline u64 UnfencedRDTSC() noexcept {
    u64 eax;
    u64 edx;
    asm volatile("rdtsc" : "=a"(eax), "=d"(edx));
    return (edx << 32) | eax;
}
#endif

u64 EstimateRDTSCFrequency();

} // namespace Common::X64
