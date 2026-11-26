// SPDX-License-Identifier: GPL-2.0-or-later

#ifdef _WIN32
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <mutex>
#include <new>

#include "common/logging.h"
#include "common/memory_detect.h"
#include "common/thread.h"
#endif

#ifdef HAS_NCE
#include "common/logging.h"
#include "common/settings.h"
#endif

#include "core/device_memory.h"
#include "hle/kernel/board/nintendo/nx/k_system_control.h"

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
// clang-format off
#include <windows.h>
#include <sysinfoapi.h>
// clang-format on
#endif

namespace Core {

#ifdef HAS_NCE
constexpr size_t VirtualReserveSize = 1ULL << 38;
#else
constexpr size_t VirtualReserveSize = 1ULL << 39;
#endif

DeviceMemory::DeviceMemory()
    : buffer{Kernel::Board::Nintendo::Nx::KSystemControl::Init::GetIntendedMemorySize(),
             VirtualReserveSize} {
#ifdef _WIN32
    zero_trim_thread = std::jthread{[this](std::stop_token stop) { TrimZeroPages(stop); }};
#endif
}

DeviceMemory::~DeviceMemory() = default;

#ifdef HAS_NCE
u64 DeviceMemory::PrepareNativeExecution(bool has_39bit_address_space) {
    const bool requested = Settings::values.cpu_backend.GetValue() == Settings::CpuBackend::Nce;
#ifndef __ANDROID__
    if (requested && (!Settings::values.use_multi_core.GetValue() ||
                      Settings::values.cpu_clock.GetValue() != Settings::CpuClock::Normal ||
                      Settings::values.sync_core_speed.GetValue() ||
                      Settings::values.use_gdbstub.GetValue())) {
        Settings::SetNceEnabled(false);
        LOG_WARNING(Core, "NCE requires multicore, the normal CPU clock, independent speed "
                          "control, and no debugger; falling back to Dynarmic");
        return 0;
    }
#endif
    const bool enabled = requested && has_39bit_address_space && Settings::IsFastmemEnabled() &&
                         buffer.EnableDirectMappedAddress();
    Settings::SetNceEnabled(enabled);
    if (requested && !enabled) {
        LOG_WARNING(Core, "NCE requires a 64-bit program and a shared 4 KiB fastmem arena inside "
                          "the 39-bit address space; falling back to Dynarmic");
    }
    return enabled ? reinterpret_cast<u64>(buffer.VirtualBasePointer()) : 0;
}
#endif

#ifdef _WIN32
namespace {
enum class TrimPressure {
    None,
    Low,
    Critical,
};

// Active-gameplay ZeroTrim guard: on 32 GiB+ hosts only trim when free physical RAM drops below
// 1.5 GiB, avoiding multi-second working-set scans and VirtualUnlock TLB shootdowns during active
// gameplay. VirtualUnlock trims the working set (physical RAM) and frees zero bytes of Windows
// virtual commit (ullAvailPageFile), so never wake ZeroTrim solely for commit pressure.
// Critical physical RAM pressure (< 1.0 GiB free RAM) bypasses cooldown backoff.
constexpr u64 LowPhysThreshold = u64{1536} << 20;      // 1.5 GiB free RAM
constexpr u64 CriticalPhysThreshold = u64{1024} << 20; // 1.0 GiB free RAM

TrimPressure QueryTrimPressure(u64& out_avail_phys) noexcept {
    out_avail_phys = 0;
    MEMORYSTATUSEX status{};
    status.dwLength = sizeof(status);
    if (!GlobalMemoryStatusEx(&status)) {
        return Common::IsHostLowOnMemory() ? TrimPressure::Low : TrimPressure::None;
    }
    out_avail_phys = status.ullAvailPhys;
    constexpr u64 LargeHostThreshold = u64{28} << 30;
    // VirtualUnlock trims the working set (physical RAM) and cannot reduce Windows commit
    // (ullAvailPageFile); never wake ZeroTrim solely for commit pressure.
    if (status.ullAvailPhys < CriticalPhysThreshold) {
        return TrimPressure::Critical;
    }
    if (status.ullTotalPhys >= LargeHostThreshold) {
        return status.ullAvailPhys < LowPhysThreshold ? TrimPressure::Low : TrimPressure::None;
    }
    return Common::IsLowOnMemory(status.ullAvailPhys, status.ullTotalPhys) ? TrimPressure::Low
                                                                            : TrimPressure::None;
}
} // namespace

// Windows can't punch holes in the guest memory section, so pages holding only zeros (games clear
// their heaps while booting: Ocarina leaves ~7 GB) stay resident until they leave the working set.
// A pass comes every 5 s while they keep turning up, backing off to once every 5 minutes: after
// boot most passes trim 1-2 MiB for about a second of work. It waits out bulk mapping (loads,
// spawns), whose map calls stalled 10-14 ms while a pass ran.
void DeviceMemory::TrimZeroPages(std::stop_token stop) {
    using namespace std::chrono_literals;
    Common::SetCurrentThreadName("ZeroTrim");
    Common::SetCurrentThreadPriority(Common::ThreadPriority::Low);
    const char* env_trim = std::getenv("EDEN_ZERO_TRIM");
    const bool force_off = env_trim != nullptr && env_trim[0] == '0';
    const bool force_on = env_trim != nullptr && env_trim[0] == '1';
    if (force_off) {
        return;
    }
    constexpr size_t Busy = size_t{64} << 20;
    std::mutex mutex;
    std::condition_variable_any wake;
    std::chrono::seconds interval = force_on ? 5s : 30s;
    std::chrono::steady_clock::time_point cooldown_until{};
    std::chrono::seconds cooldown_duration = 120s;
    while (true) {
        {
            std::unique_lock lock{mutex};
            wake.wait_for(lock, stop, interval, [] { return false; });
        }
        if (stop.stop_requested()) {
            return;
        }
        // Only trim when free physical RAM is genuinely low (unless explicitly forced via
        // EDEN_ZERO_TRIM=1). Avoids multi-second K32QueryWorkingSet + 6 GB page scans and
        // VirtualUnlock TLB shootdowns during active gameplay on systems with ample free RAM.
        if (!force_on) {
            u64 avail_phys = 0;
            const TrimPressure pressure = QueryTrimPressure(avail_phys);
            if (pressure == TrimPressure::None) {
                interval = 30s;
                continue;
            }
            if (pressure != TrimPressure::Critical &&
                std::chrono::steady_clock::now() < cooldown_until) {
                interval = 30s;
                continue;
            }
        }
        // Busy: over 32 MiB mapped, unmapped or protected in the last half second. At most 10
        // waits (5 s), then the pass runs anyway.
        for (int wait = 0; wait < 10; ++wait) {
            const u64 before = Common::HostMemory::MappedBytes();
            {
                std::unique_lock lock{mutex};
                wake.wait_for(lock, stop, 500ms, [] { return false; });
            }
            if (stop.stop_requested()) {
                return;
            }
            if (Common::HostMemory::MappedBytes() - before < (u64{32} << 20)) {
                break;
            }
        }
        const auto start = std::chrono::steady_clock::now();
        std::pair<size_t, size_t> result;
        try {
            result = buffer.TrimZeroPages();
        } catch (const std::bad_alloc&) {
            // A pass needs 32 MiB and more of scratch. When Windows runs out of commit, the
            // exception leaving this thread ended the emulator (#1346); the pass is only a saving.
            interval = std::chrono::seconds{60};
            const Common::ProcessMemoryUsage usage = Common::GetProcessMemoryUsage();
            LOG_WARNING(HW_Memory,
                        "Skipped trimming all-zero guest pages: out of memory. Windows commit is "
                        "{} of {} MiB (this process {} MiB); the limit is RAM plus the page file",
                        usage.system_commit >> 20, usage.system_commit_limit >> 20,
                        usage.commit >> 20);
            continue;
        }
        const auto [resident, trimmed] = result;
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - start)
                            .count();
        if (trimmed < Busy) {
            if (force_on) {
                interval = (std::min)(interval * 2, std::chrono::seconds{300});
            } else {
                u64 post_avail_phys = 0;
                const TrimPressure post_pressure = QueryTrimPressure(post_avail_phys);
                if (post_pressure != TrimPressure::Critical &&
                    post_avail_phys >= LowPhysThreshold) {
                    cooldown_until = std::chrono::steady_clock::now() + cooldown_duration;
                    cooldown_duration =
                        (std::min)(cooldown_duration * 2, std::chrono::seconds{300});
                    interval = 30s;
                } else {
                    interval = (std::min)((std::max)(interval * 2, std::chrono::seconds{30}),
                                          std::chrono::seconds{120});
                }
            }
            continue;
        }
        cooldown_until = {};
        cooldown_duration = 120s;
        interval = 5s;
        LOG_INFO(HW_Memory,
                 "Trimmed {} MiB of all-zero guest pages out of {} MiB resident in {} ms; the kernel "
                 "zero-filled {} MiB so far",
                 trimmed >> 20, resident >> 20, ms, Common::HostMemory::ZeroFilledBytes() >> 20);
    }
}
#endif

} // namespace Core
