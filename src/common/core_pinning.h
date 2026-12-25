// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

#include "common/common_types.h"

namespace Common {

/// One logical processor as the host reports it.
struct LogicalProcessor {
    /// What the host's affinity call takes (a CPU set id on Windows).
    u32 id;
    /// The physical core: equal for SMT siblings.
    u32 core;
    /// Higher is faster. Equal on every processor of a CPU that is not hybrid.
    u8 efficiency_class;
    /// Last-level cache domain (e.g. an AMD Zen CCD). Equal when shared or unknown.
    u32 cache_domain = 0;
};

/// Which physical cores the GPU threads get.
enum class GpuCorePlacement : u8 {
    /// The second and third core.
    AfterFirst,
    /// The last two cores. Windows core parking (also in the Best Performance power mode) parks
    /// from the last core down. With the second and third core reserved, a lightly loaded 6-core
    /// CPU had cores 3-5 parked, which left all six guest cores on core 0's logical processors.
    Last,
};

/// Threads that are busy most of a Switch 2 frame: six guest cores, the GPU front and back, the
/// Vulkan worker, HostTiming, fencing and audio.
constexpr std::size_t BusyThreads = 12;

/// Logical processors of the fastest class (all of them on a CPU that is not hybrid).
[[nodiscard]] std::size_t CountFastLogical(std::span<const LogicalProcessor> processors);

/// With fewer fast logical processors than busy threads, keeping the threads on the fast ones,
/// pinning the GPU threads or spinning HostTiming crowds them: a Core Ultra 9 275HX (8 P cores
/// without SMT) ran slower than with Windows placing them freely.
constexpr bool FitsBusyThreads(std::size_t fast_logical) {
    return fast_logical >= BusyThreads;
}

/// Physical cores of the fastest class needed before the GPU threads are pinned.
constexpr std::size_t MinCoresForGpuThreadPinning = 6;

/// A CPU with exactly this many physical cores, all of one class and each with two SMT siblings
/// (4 cores, 8 threads, as the Steam Deck), gets a smaller plan: only the back gets a whole core,
/// and every other thread of the process is kept off it (see ReserveGpuBackCore in thread.h).
constexpr std::size_t CoresForGpuBackCorePinning = 4;

/// Logical processor ids for each pinned role. All three are empty when the host has fewer than
/// MinCoresForGpuThreadPinning performance cores and does not get the four-core plan.
struct GpuThreadPinning {
    std::size_t performance_cores{};
    std::vector<u32> front;
    std::vector<u32> back;
    std::vector<u32> guest;
    /// Set by the four-core plan: only the back is pinned, and while it runs every other thread
    /// of the process is kept off its core (ReserveGpuBackCore). front and guest list those other
    /// processors; on Linux they are not pinned on this plan, and Windows skips it.
    bool back_core_reserved{};
};

/// The split GPU thread's front and back each get a whole physical performance core, so no SMT
/// sibling shares it, and the guest cores get the remaining performance cores. Core 0 takes most
/// interrupts, so the GPU threads never get it: `placement` picks the two they do get. Last stays
/// within core 0's last-level cache when that has MinCoresForGpuThreadPinning cores or more. On a
/// CPU of CoresForGpuBackCorePinning cores with SMT, only the back gets a core (the second one),
/// and front and guest get the rest.
[[nodiscard]] GpuThreadPinning PlanGpuThreadPinning(
    std::span<const LogicalProcessor> processors,
    GpuCorePlacement placement = GpuCorePlacement::AfterFirst);

/// Smart 6-core (i5-12400F / 6..7 P-core) pinning plan: dedicates P1 (avoiding P0 OS interrupts)
/// to CPUCore_0 (the serial main-thread critical path) so no SMT sibling shares its L2/ROB, while
/// placing all other busy threads on the remaining P-cores.
struct SmartThreadPinning {
    std::size_t performance_cores{};
    std::vector<u32> core0;                  // P1 (both SMT siblings)
    std::vector<u32> shared_pool;            // P0, P2..P(N-1)
    std::vector<u32> gpu_back;               // P2 (for mode 3: 1+1+4)
    std::vector<u32> pool_4core;             // P0, P3..P(N-1) (for mode 3: 1+1+4)
    std::vector<std::vector<u32>> other_one; // 1:1 per-core sets for CPUCore_1..5 (mode 2)
};

[[nodiscard]] SmartThreadPinning PlanSmartThreadPinning(
    std::span<const LogicalProcessor> processors);

/// The CPUs of a Linux sysfs CPU list such as "0-3,8,10-11", in order. Empty for an empty or
/// malformed list.
[[nodiscard]] std::vector<u32> ParseCpuList(std::string_view list);

} // namespace Common
