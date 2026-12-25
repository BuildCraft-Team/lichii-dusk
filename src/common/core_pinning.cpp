// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <charconv>

#include "common/core_pinning.h"

namespace Common {

GpuThreadPinning PlanGpuThreadPinning(std::span<const LogicalProcessor> processors,
                                      GpuCorePlacement placement) {
    GpuThreadPinning plan;
    if (processors.empty()) {
        return plan;
    }
    const u8 fastest =
        std::ranges::max(processors, {}, &LogicalProcessor::efficiency_class).efficiency_class;
    std::vector<u32> cores;
    for (const LogicalProcessor& processor : processors) {
        if (processor.efficiency_class == fastest) {
            cores.push_back(processor.core);
        }
    }
    std::ranges::sort(cores);
    cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
    plan.performance_cores = cores.size();
    if (cores.size() == CoresForGpuBackCorePinning) {
        // Only on a CPU of one class whose every core has two SMT siblings: the back's speed comes
        // from its sibling staying idle, which a 4-thread CPU cannot afford.
        const bool uniform = std::ranges::all_of(processors, [fastest](const auto& processor) {
            return processor.efficiency_class == fastest;
        });
        const bool smt = std::ranges::all_of(cores, [&processors](u32 core) {
            return std::ranges::count(processors, core, &LogicalProcessor::core) == 2;
        });
        if (!uniform || !smt) {
            return plan;
        }
        const u32 back_core = cores[1];
        for (const LogicalProcessor& processor : processors) {
            if (processor.core == back_core) {
                plan.back.push_back(processor.id);
            } else {
                plan.front.push_back(processor.id);
                plan.guest.push_back(processor.id);
            }
        }
        plan.back_core_reserved = true;
        return plan;
    }
    if (cores.size() < MinCoresForGpuThreadPinning) {
        return plan;
    }
    u32 front_core = cores[1];
    u32 back_core = cores[2];
    if (placement == GpuCorePlacement::Last) {
        const u32 domain =
            std::ranges::find(processors, cores[0], &LogicalProcessor::core)->cache_domain;
        std::vector<u32> same_cache;
        for (const u32 core : cores) {
            if (std::ranges::find(processors, core, &LogicalProcessor::core)->cache_domain ==
                domain) {
                same_cache.push_back(core);
            }
        }
        const std::vector<u32>& from =
            same_cache.size() >= MinCoresForGpuThreadPinning ? same_cache : cores;
        front_core = from[from.size() - 2];
        back_core = from[from.size() - 1];
    }
    for (const LogicalProcessor& processor : processors) {
        if (processor.efficiency_class != fastest) {
            continue;
        }
        if (processor.core == front_core) {
            plan.front.push_back(processor.id);
        } else if (processor.core == back_core) {
            plan.back.push_back(processor.id);
        } else {
            plan.guest.push_back(processor.id);
        }
    }
    return plan;
}

SmartThreadPinning PlanSmartThreadPinning(std::span<const LogicalProcessor> processors) {
    SmartThreadPinning plan;
    if (processors.empty()) {
        return plan;
    }
    const u8 fastest =
        std::ranges::max(processors, {}, &LogicalProcessor::efficiency_class).efficiency_class;
    std::vector<u32> cores;
    for (const LogicalProcessor& processor : processors) {
        if (processor.efficiency_class == fastest) {
            cores.push_back(processor.core);
        }
    }
    std::ranges::sort(cores);
    cores.erase(std::unique(cores.begin(), cores.end()), cores.end());
    plan.performance_cores = cores.size();
    if (cores.size() < 6 || cores.size() >= 8) {
        return plan;
    }
    const u32 core0_phys = cores[1];
    const u32 back_phys = cores[2];
    std::vector<u32> other_phys;
    other_phys.reserve(cores.size() - 1);
    for (u32 c : cores) {
        if (c != core0_phys) {
            other_phys.push_back(c);
        }
    }
    plan.other_one.resize(other_phys.size());
    for (const LogicalProcessor& processor : processors) {
        if (processor.efficiency_class != fastest) {
            continue;
        }
        if (processor.core == core0_phys) {
            plan.core0.push_back(processor.id);
        } else {
            plan.shared_pool.push_back(processor.id);
            if (processor.core == back_phys) {
                plan.gpu_back.push_back(processor.id);
            } else {
                plan.pool_4core.push_back(processor.id);
            }
            for (std::size_t i = 0; i < other_phys.size(); ++i) {
                if (processor.core == other_phys[i]) {
                    plan.other_one[i].push_back(processor.id);
                    break;
                }
            }
        }
    }
    return plan;
}

std::size_t CountFastLogical(std::span<const LogicalProcessor> processors) {
    if (processors.empty()) {
        return 0;
    }
    const u8 fastest =
        std::ranges::max(processors, {}, &LogicalProcessor::efficiency_class).efficiency_class;
    return static_cast<std::size_t>(std::ranges::count(processors, fastest,
                                                        &LogicalProcessor::efficiency_class));
}

std::vector<u32> ParseCpuList(std::string_view list) {
    std::vector<u32> cpus;
    while (!list.empty() && (list.back() == '\n' || list.back() == ' ')) {
        list.remove_suffix(1);
    }
    const auto number = [](std::string_view text, u32& value) {
        const auto [end, error] = std::from_chars(text.data(), text.data() + text.size(), value);
        return error == std::errc{} && end == text.data() + text.size();
    };
    while (!list.empty()) {
        const size_t comma = list.find(',');
        const std::string_view range = list.substr(0, comma);
        list = comma == std::string_view::npos ? std::string_view{} : list.substr(comma + 1);
        const size_t dash = range.find('-');
        u32 first{};
        u32 last{};
        if (!number(range.substr(0, dash), first) ||
            !number(dash == std::string_view::npos ? range.substr(0, dash) : range.substr(dash + 1),
                    last) ||
            last < first || last - first >= 4096) {
            return {};
        }
        // 64-bit, so a range ending at the largest u32 doesn't wrap to 0 and loop forever.
        for (u64 cpu = first; cpu <= last; ++cpu) {
            cpus.push_back(static_cast<u32>(cpu));
        }
    }
    return cpus;
}

} // namespace Common
