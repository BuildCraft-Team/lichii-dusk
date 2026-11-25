// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include "common/common_types.h"

namespace Core {

constexpr size_t NUM_TRACKED_GEN_STRIPES = 64;
constexpr size_t TRACKED_GEN_VPAGE_SHIFT = 4; // 64 KiB buckets (16 guest pages per stripe)
constexpr u64 TRACKED_GEN_MULTI_STRIPE_SENTINEL = ~u64{0};

struct alignas(64) TrackedPageGenerationStripe {
    std::atomic<u64> gen{0};
};

/// Changes per-vpage-stripe before a cache reads newly tracked pages. A CPU store that races
/// with that read checks its stripe's generation after storing, so it can notify the cache of
/// the completed write.
inline std::array<TrackedPageGenerationStripe, NUM_TRACKED_GEN_STRIPES>
    g_pages_tracked_generations{};

[[nodiscard]] inline size_t TrackedGenerationStripeForVPage(u64 vpage) noexcept {
    return static_cast<size_t>((vpage >> TRACKED_GEN_VPAGE_SHIFT) &
                               (NUM_TRACKED_GEN_STRIPES - 1));
}

[[nodiscard]] inline size_t TrackedGenerationStripeForVAddr(u64 vaddr) noexcept {
    return TrackedGenerationStripeForVPage((vaddr & 0xffffffffffffULL) >> 12);
}

inline void BumpTrackedPageGenerationForVPage(u64 vpage) noexcept {
    g_pages_tracked_generations[TrackedGenerationStripeForVPage(vpage)].gen.fetch_add(
        1, std::memory_order_seq_cst);
}

inline void BumpTrackedPageGenerationStripes(u64 stripe_mask) noexcept {
    while (stripe_mask != 0) {
        const size_t s = static_cast<size_t>(std::countr_zero(stripe_mask));
        stripe_mask &= stripe_mask - 1;
        g_pages_tracked_generations[s].gen.fetch_add(1, std::memory_order_seq_cst);
    }
}

} // namespace Core
