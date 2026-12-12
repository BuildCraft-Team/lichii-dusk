// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <array>
#include <atomic>
#include <concepts>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <span>
#include <type_traits>

#include "common/common_types.h"
#include "video_core/nx2_backx.h"

namespace VideoCommon {

/// Bumped whenever ResetUniformStreamReuse() is called (including externally from
/// RasterizerVulkan::TickFrame), so per-BufferCache inline UniformStreamReuse state stays synced.
inline std::atomic<u64> g_uniform_stream_reuse_reset_epoch{0};

/// Reads up to 4 KiB of guest uniform bytes using direct host pointer memcpy when the range lies
/// within a single 4 KiB device page (the common case for Maxwell UBOs), falling back to
/// ReadBlockUnsafe across page boundaries or unmapped/mock memory.
template <class DeviceMemory>
inline void ReadSmallUniformBytes(DeviceMemory& device_memory, u64 device_addr, u8* dst,
                                  u32 size) {
    if constexpr (requires { device_memory.template GetPointer<u8>(device_addr); }) {
        if (((device_addr & 0xFFFULL) + size) <= 0x1000ULL) [[likely]] {
            if (const u8* const ptr = device_memory.template GetPointer<u8>(device_addr);
                ptr != nullptr) [[likely]] {
                std::memcpy(dst, ptr, size);
                return;
            }
        }
    }
    device_memory.ReadBlockUnsafe(device_addr, dst, size);
}

/// What a buffer cache runtime offers for stream uniform reuse.
///  - StreamUniformRef: a small trivially copyable description of one stream allocation (the
///    host buffer, its offset and whatever else the runtime needs to add it to a descriptor
///    payload again, e.g. the device address of the descriptor buffer path).
///  - LastStreamUniformRef(): the allocation made by the latest BindMappedUniformBuffer call.
///  - RebindStreamUniform(ref, size): adds `ref` to the descriptor payload exactly as
///    BindMappedUniformBuffer added the allocation the first time.
template <class R>
concept StreamUniformReusable = requires(R& runtime, u32 size) {
    typename R::StreamUniformRef;
    requires std::is_trivially_copyable_v<typename R::StreamUniformRef>;
    { runtime.LastStreamUniformRef() } -> std::same_as<typename R::StreamUniformRef>;
    runtime.RebindStreamUniform(runtime.LastStreamUniformRef(), size);
    { runtime.CurrentTick() } -> std::convertible_to<u64>;
};

/// EDEN_NX2_UBOREUSE=0 turns the reuse off (every small uniform buffer is copied, as before).
/// The debug server's perf_flip uboreuse overrides it at a frame end, which also resets the slots
/// (RasterizerVulkan::TickFrame), so no kept bind outlives a flip.
[[nodiscard]] inline bool UniformStreamReuseEnabled() noexcept {
    static const bool enabled = [] {
        const char* const value = std::getenv("EDEN_NX2_UBOREUSE");
        return value == nullptr || value[0] != '0';
    }();
    return Nx2Perf::LiveOr(Nx2Perf::g_uboreuse, enabled);
}

template <class Ref>
class UniformStreamReuse {
public:
    static constexpr u32 MaxBytes = 4096; // BufferCache's DEFAULT_SKIP_CACHE_SIZE
    static constexpr size_t NumStages = 5;
    static constexpr size_t NumSlots = 18; // Maxwell constant buffers per stage
    /// After this many binds in a row with other bytes than the slot's last, the slot's next
    /// DirectBinds binds skip the compare (per-draw matrices change every bind).
    static constexpr u16 MissStreak = 8;
    static constexpr u16 DirectBinds = 64;

    struct Slot {
        Ref ref{};
        u64 tick{};
        u64 device_addr{}; ///< Where `bytes` were last read
        const u8* direct_span{};
        const u8* mapped_ptr{};
        u32 size{};        // 0: nothing streamed yet
        u16 misses{};      ///< Binds in a row whose bytes differed from the slot's last
        u16 direct{};      ///< Binds left that copy without comparing
        bool bytes_valid{};
        std::array<u8, MaxBytes> bytes{};
    };

    static constexpr size_t RecentSize = 256;
    static constexpr size_t RecentMask = RecentSize - 1;
    struct RecentEntry {
        Ref ref{};
        u64 tick{};
        u64 device_addr{};
        const u8* mapped_ptr{};
        u32 size{};
        u32 gen{};
    };

    [[nodiscard]] static constexpr size_t RecentIndex(u64 device_addr, u32 size) noexcept {
        return static_cast<size_t>(((device_addr >> 6) ^ (device_addr >> 14) ^
                                    (u64{size} * 0x9e3779b9U)) &
                                   RecentMask);
    }

    void ClearRecent() noexcept {
        if (recent_populated == 0) {
            return;
        }
        if (++recent_gen == 0) [[unlikely]] {
            for (auto& entry : recent) {
                entry.gen = 0;
            }
            recent_gen = 1;
        }
        recent_populated = 0;
        recent_min_addr = ~u64{0};
        recent_max_addr = 0;
    }

    void InvalidateRecentRange(u64 write_begin, u64 write_end) noexcept {
        if (recent_populated == 0 || write_end <= recent_min_addr ||
            write_begin >= recent_max_addr) [[likely]] {
            return;
        }
        const u32 gen = recent_gen;
        for (auto& entry : recent) {
            if (entry.gen == gen && write_begin < entry.device_addr + entry.size &&
                entry.device_addr < write_end) {
                entry.gen = 0;
            }
        }
    }

    void NoteRecent(u64 device_addr, u32 size, u64 tick, const Ref& ref,
                    const u8* mapped_ptr) noexcept {
        if (size == 0 || size > MaxBytes) {
            return;
        }
        auto& entry = recent[RecentIndex(device_addr, size)];
        if (entry.gen != recent_gen) {
            ++recent_populated;
        }
        entry.ref = ref;
        entry.tick = tick;
        entry.device_addr = device_addr;
        entry.mapped_ptr = mapped_ptr;
        entry.size = size;
        entry.gen = recent_gen;
        recent_min_addr = (std::min)(recent_min_addr, device_addr);
        recent_max_addr = (std::max)(recent_max_addr, device_addr + size);
    }

    void Reset() noexcept {
        for (auto& stage : slots) {
            for (Slot& slot : stage) {
                slot.size = 0;
                slot.tick = 0;
                slot.misses = 0;
                slot.direct = 0;
                slot.direct_span = nullptr;
                slot.mapped_ptr = nullptr;
                slot.bytes_valid = false;
            }
        }
        ClearRecent();
        dev_page_cache.Reset();
    }

    struct DevPageCache {
        const void* owner{};
        u64 gen{~u64{0}};
        u64 dev_page{~u64{0}};
        const u8* host_ptr{};

        void Reset() noexcept {
            owner = nullptr;
            gen = ~u64{0};
            dev_page = ~u64{0};
            host_ptr = nullptr;
        }

        template <class DeviceMemory>
        [[nodiscard]] const u8* Resolve(DeviceMemory& device_memory, u64 device_addr,
                                        u32 size) noexcept {
            if constexpr (requires {
                              device_memory.TranslationGeneration();
                              device_memory.template GetPointer<u8>(device_addr);
                          }) {
                const u32 page_off = static_cast<u32>(device_addr & 0xFFFULL);
                if (page_off + size <= 0x1000U) [[likely]] {
                    const u64 page = device_addr & ~0xFFFULL;
                    const u64 cur_gen = device_memory.TranslationGeneration();
                    if (page == dev_page && cur_gen == gen && owner == &device_memory) [[likely]] {
                        return host_ptr ? (host_ptr + page_off) : nullptr;
                    }
                    owner = &device_memory;
                    gen = cur_gen;
                    dev_page = page;
                    host_ptr = device_memory.template GetPointer<u8>(page);
                    return host_ptr ? (host_ptr + page_off) : nullptr;
                }
                if constexpr (requires { device_memory.GetSpan(device_addr, size); }) {
                    return device_memory.GetSpan(device_addr, size);
                }
            }
            return nullptr;
        }
    };

    std::array<std::array<Slot, NumSlots>, NumStages> slots{};
    std::array<RecentEntry, RecentSize> recent{};
    u32 recent_gen{1};
    u32 recent_populated{};
    u64 recent_min_addr{~u64{0}};
    u64 recent_max_addr{0};
    std::array<u8, MaxBytes> scratch{};
    DevPageCache dev_page_cache{};
    bool opt_ubo_direct{[] {
        const char* const value = std::getenv("EDEN_NX2_OPT_UBO_DIRECT");
        return value == nullptr || value[0] != '0';
    }()};
};

struct EmptyUniformStreamReuse {};

template <class Runtime, bool Reusable = StreamUniformReusable<Runtime>>
struct InlineUniformStreamReuseTrait {
    using Type = EmptyUniformStreamReuse;
};

template <class Runtime>
struct InlineUniformStreamReuseTrait<Runtime, true> {
    using Type = UniformStreamReuse<typename Runtime::StreamUniformRef>;
};

template <class Ref>
[[nodiscard]] inline UniformStreamReuse<Ref>& UniformStreamReuseState() noexcept {
    static UniformStreamReuse<Ref> state;
    return state;
}

/// Forgets every slot. Call it when a buffer cache (and so its runtime, scheduler and stream
/// buffer) is created: ticks restart with a new scheduler and the old references are dead.
template <class Runtime>
inline void ResetUniformStreamReuse() noexcept {
    if constexpr (StreamUniformReusable<Runtime>) {
        g_uniform_stream_reuse_reset_epoch.fetch_add(1, std::memory_order_release);
        UniformStreamReuseState<typename Runtime::StreamUniformRef>().Reset();
    }
}

/// Binds the small uniform buffer at `device_addr` for (stage, cbuf `index`) through the stream
/// buffer, reusing the slot's previous allocation when the bytes and the command buffer are the
/// same. Returns false (nothing bound) when the buffer does not qualify, so the caller binds it
/// the classic way.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool BindSmallUniformReusing(
    UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    DeviceMemory& device_memory, size_t stage, u32 index, u32 binding_index, u64 device_addr,
    u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    typename Reuse::Slot& slot = reuse.slots[stage][index];
    slot.device_addr = device_addr;
    const u8* const direct_src = reuse.dev_page_cache.Resolve(device_memory, device_addr, size);
    if (slot.direct != 0) {
        // A slot whose bytes change every bind: skip the compare (from skolvolt 9267908a3d).
        // Read straight into the mapped stream span while more direct binds remain, avoiding the
        // double copy (device_memory -> slot.bytes -> span). Populate slot.bytes on the final
        // direct bind so the next compare has the exact last bytes.
        --slot.direct;
        slot.size = size;
        const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
        if (reuse.opt_ubo_direct && slot.direct != 0) {
            if (direct_src != nullptr) [[likely]] {
                std::memcpy(span.data(), direct_src, size);
            } else {
                ReadSmallUniformBytes(device_memory, device_addr, span.data(), size);
            }
            slot.direct_span = span.data();
            slot.mapped_ptr = span.data();
            slot.bytes_valid = false;
        } else {
            if (direct_src != nullptr) [[likely]] {
                std::memcpy(slot.bytes.data(), direct_src, size);
            } else {
                ReadSmallUniformBytes(device_memory, device_addr, slot.bytes.data(), size);
            }
            std::memcpy(span.data(), slot.bytes.data(), size);
            slot.direct_span = nullptr;
            slot.mapped_ptr = span.data();
            slot.bytes_valid = true;
        }
        slot.ref = runtime.LastStreamUniformRef();
        slot.tick = runtime.CurrentTick();
        return true;
    }
    if (direct_src != nullptr) [[likely]] {
        const bool same_bytes = slot.bytes_valid && slot.size == size &&
                                std::memcmp(slot.bytes.data(), direct_src, size) == 0;
        if (same_bytes && slot.tick == runtime.CurrentTick()) [[likely]] {
            slot.misses = 0;
            runtime.RebindStreamUniform(slot.ref, size);
            return true;
        }
        const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
        if (same_bytes) {
            std::memcpy(span.data(), slot.bytes.data(), size);
            slot.ref = runtime.LastStreamUniformRef();
            slot.mapped_ptr = span.data();
            slot.tick = runtime.CurrentTick();
            slot.misses = 0;
        } else {
            std::memcpy(slot.bytes.data(), direct_src, size);
            std::memcpy(span.data(), slot.bytes.data(), size);
            slot.ref = runtime.LastStreamUniformRef();
            slot.mapped_ptr = span.data();
            slot.tick = runtime.CurrentTick();
            slot.size = size;
            slot.direct_span = nullptr;
            slot.bytes_valid = true;
            // The Duskbloods (before #1586): no streaks, every bind compares.
            if (!BackX::DuskOff(BackX::DuskPiece::UboStreak) &&
                ++slot.misses >= Reuse::MissStreak) {
                slot.misses = 0;
                slot.direct = Reuse::DirectBinds;
            }
        }
        return true;
    }
    u8* const scratch = reuse.scratch.data();
    ReadSmallUniformBytes(device_memory, device_addr, scratch, size);

    const bool same_bytes =
        slot.bytes_valid && slot.size == size && std::memcmp(slot.bytes.data(), scratch, size) == 0;
    if (same_bytes && slot.tick == runtime.CurrentTick()) {
        slot.misses = 0;
        runtime.RebindStreamUniform(slot.ref, size);
        return true;
    }
    const std::span<u8> span = runtime.BindMappedUniformBuffer(stage, binding_index, size);
    std::memcpy(span.data(), scratch, size);
    slot.ref = runtime.LastStreamUniformRef();
    slot.mapped_ptr = span.data();
    // After the allocation: the tick the stream region is tagged with is the one current now.
    slot.tick = runtime.CurrentTick();
    if (same_bytes) {
        slot.misses = 0;
    } else {
        slot.size = size;
        slot.direct_span = nullptr;
        slot.bytes_valid = true;
        std::memcpy(slot.bytes.data(), scratch, size);
        // The Duskbloods (before #1586): no streaks, every bind compares.
        if (!BackX::DuskOff(BackX::DuskPiece::UboStreak) && ++slot.misses >= Reuse::MissStreak) {
            slot.misses = 0;
            slot.direct = Reuse::DirectBinds;
        }
    }
    return true;
}

template <class Runtime, class DeviceMemory>
[[nodiscard]] bool BindSmallUniformReusing(Runtime& runtime, DeviceMemory& device_memory,
                                           size_t stage, u32 index, u32 binding_index,
                                           u64 device_addr, u32 size) {
    return BindSmallUniformReusing(UniformStreamReuseState<typename Runtime::StreamUniformRef>(),
                                   runtime, device_memory, stage, index, binding_index, device_addr,
                                   size);
}

/// Whether RebindKeptUniform binds the slot's last allocation again for this range: the slot's
/// last bind read the same range in the command buffer that is current now.
template <class Runtime>
[[nodiscard]] bool KeptUniformMatches(
    const UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    size_t stage, u32 index, u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    const typename Reuse::Slot& slot = reuse.slots[stage][index];
    return slot.size == size && slot.device_addr == device_addr &&
           slot.tick == runtime.CurrentTick();
}

template <class Runtime>
[[nodiscard]] bool KeptUniformMatches(Runtime& runtime, size_t stage, u32 index, u64 device_addr,
                                      u32 size) {
    return KeptUniformMatches(UniformStreamReuseState<typename Runtime::StreamUniformRef>(),
                              runtime, stage, index, device_addr, size);
}

/// Uniform keeps: binds the slot's last allocation again without reading guest memory,
/// when that bind read the same range in this command buffer. The caller guarantees that nothing
/// ordered before this draw wrote the range since that bind (the previous draw's). Returns false
/// (nothing bound) otherwise.
template <class Runtime>
[[nodiscard]] bool RebindKeptUniform(
    const UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    size_t stage, u32 index, u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    const typename Reuse::Slot& slot = reuse.slots[stage][index];
    if (slot.size != size || slot.device_addr != device_addr ||
        slot.tick != runtime.CurrentTick()) {
        return false;
    }
    runtime.RebindStreamUniform(slot.ref, size);
    return true;
}

template <class Runtime>
[[nodiscard]] bool RebindKeptUniform(Runtime& runtime, size_t stage, u32 index, u64 device_addr,
                                     u32 size) {
    return RebindKeptUniform(UniformStreamReuseState<typename Runtime::StreamUniformRef>(), runtime,
                             stage, index, device_addr, size);
}

/// Rebinds a small uniform streamed earlier in this command buffer (possibly on another stage or
/// before a slot swap) when nothing since has written [device_addr, device_addr + size).
template <class Runtime>
[[nodiscard]] bool RebindRecentUniform(
    UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime, size_t stage,
    u32 index, u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (reuse.recent_populated == 0 || size == 0 || size > Reuse::MaxBytes ||
        stage >= Reuse::NumStages || index >= Reuse::NumSlots) {
        return false;
    }
    const auto& entry = reuse.recent[Reuse::RecentIndex(device_addr, size)];
    if (entry.gen != reuse.recent_gen || entry.device_addr != device_addr || entry.size != size ||
        entry.tick != runtime.CurrentTick()) {
        return false;
    }
    runtime.RebindStreamUniform(entry.ref, size);
    auto& slot = reuse.slots[stage][index];
    slot.ref = entry.ref;
    slot.tick = entry.tick;
    slot.device_addr = device_addr;
    slot.size = size;
    slot.direct_span = entry.mapped_ptr;
    slot.mapped_ptr = entry.mapped_ptr;
    slot.bytes_valid = false;
    return true;
}

template <class Runtime>
[[nodiscard]] bool RecentUniformMatches(
    const UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, Runtime& runtime,
    u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (reuse.recent_populated == 0 || size == 0 || size > Reuse::MaxBytes) {
        return false;
    }
    const auto& entry = reuse.recent[Reuse::RecentIndex(device_addr, size)];
    return entry.gen == reuse.recent_gen && entry.device_addr == device_addr &&
           entry.size == size && entry.tick == runtime.CurrentTick() &&
           entry.mapped_ptr != nullptr;
}

template <class Runtime, class DeviceMemory>
[[nodiscard]] bool RecentUniformHolds(
    UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse, DeviceMemory& device_memory,
    u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (reuse.recent_populated == 0 || size == 0 || size > Reuse::MaxBytes) {
        return false;
    }
    const auto& entry = reuse.recent[Reuse::RecentIndex(device_addr, size)];
    if (entry.gen != reuse.recent_gen || entry.device_addr != device_addr || entry.size != size ||
        entry.mapped_ptr == nullptr) {
        return false;
    }
    ReadSmallUniformBytes(device_memory, device_addr, reuse.scratch.data(), size);
    return std::memcmp(entry.mapped_ptr, reuse.scratch.data(), size) == 0;
}

/// EDEN_NX2_UBO_KEEP_VERIFY: whether guest memory still holds the bytes the slot's last
/// bind read from the range RebindKeptUniform would reuse.
template <class Runtime, class DeviceMemory>
[[nodiscard]] bool KeptUniformHolds(UniformStreamReuse<typename Runtime::StreamUniformRef>& reuse,
                                    DeviceMemory& device_memory, size_t stage, u32 index,
                                    u64 device_addr, u32 size) {
    using Reuse = UniformStreamReuse<typename Runtime::StreamUniformRef>;
    if (size == 0 || size > Reuse::MaxBytes || stage >= Reuse::NumStages ||
        index >= Reuse::NumSlots) {
        return false;
    }
    const typename Reuse::Slot& slot = reuse.slots[stage][index];
    if (slot.size != size || slot.device_addr != device_addr) {
        return false;
    }
    ReadSmallUniformBytes(device_memory, device_addr, reuse.scratch.data(), size);
    const u8* const ref_bytes =
        (!slot.bytes_valid && slot.direct_span != nullptr) ? slot.direct_span : slot.bytes.data();
    return std::memcmp(ref_bytes, reuse.scratch.data(), size) == 0;
}

template <class Runtime, class DeviceMemory>
[[nodiscard]] bool KeptUniformHolds(DeviceMemory& device_memory, size_t stage, u32 index,
                                    u64 device_addr, u32 size) {
    return KeptUniformHolds<Runtime>(UniformStreamReuseState<typename Runtime::StreamUniformRef>(),
                                     device_memory, stage, index, device_addr, size);
}

} // namespace VideoCommon
